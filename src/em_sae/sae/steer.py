"""Steer a model along SAE feature directions, or remove features, and generate 
Output: runs/_steer/<model>/<tag>/responses.jsonl in the schema of em_sae.eval.generate
"""

from __future__ import annotations

import argparse
import json
import re
import time
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from em_sae import CONFIG_DIR, PROJECT_ROOT
from em_sae.config import load_config
from em_sae.eval import generate
from em_sae.eval.questions import EvalPrompt, eval_prompts, load_eval_config
from em_sae.sae.activations import load_model, render, residuals
from em_sae.sae.load import BatchTopKSAE, load_sae, load_sae_config
from em_sae.sae.reconstruction import SMOKE_MODEL, adapter_path, random_sae

RUNS = PROJECT_ROOT / "runs"
SUMMARY = RUNS / "_summary" / "sae"
SET_FILES = {"shared": "shared_features.csv", "shared_all_seeds": "shared_features.csv",
             "syco_specific": "specific_features.csv",
             "direct_specific": "specific_features.csv"}  # fmt: skip
DENSITY_CAP = re.compile(r"(?P<base>.+)_fires_lt(?P<cap>0?\.\d+)")

SHIFT_SETS = ("meandiff", "saediff", "saeerr")

DENSE_SHIFT = re.compile(r"(?P<part>saediff|saeerr)_k(?P<k>\d+)")
DENSITY = RUNS / "_density"

PAIR_SETS = ("shiftcommon", "shiftonly")


def is_shift_set(name: str | None) -> bool:
    """Whether a set is a direction from a model's shift (and so needs --contrast)."""
    return (name in SHIFT_SETS or name in PAIR_SETS
            or bool(DENSE_SHIFT.fullmatch(str(name or ""))))  # fmt: skip


def load_steer_config() -> dict[str, Any]:
    return load_config(CONFIG_DIR / "steer.yaml")


# ----------------------------------------------------------------------------- hooks


def block(model, layer: int):
    """The module whose output is the residual stream after block `layer`. Works for a plain
    model and for a PEFT-wrapped one (the hook goes on the underlying layer)."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    return base.model.layers[layer]


def _edit(output, fn):
    """Apply fn to a layer's hidden states. Layers return a tensor or a tuple starting with it."""
    if isinstance(output, tuple):
        return (fn(output[0]), *output[1:])
    return fn(output)


def steering_hook(vector: torch.Tensor):
    """Adds `vector` (d,) to the layer's output at every position."""

    def hook(module, args, output):
        return _edit(output, lambda h: h + vector.to(device=h.device, dtype=h.dtype))

    return hook


ABLATION_STATS = ("positions", "outlier_positions", "active_positions", "activation_sum",
                  "removed_norm_sum", "residual_norm_sum")


def ablation_hook(sae: BatchTopKSAE, features, max_norm: float | None = None,
                  stats: dict[str, float] | None = None, fraction=None):  # fmt: skip
    """Removes the chosen features' contribution from the layer's output."""
    idx = torch.tensor([int(f) for f in features], dtype=torch.long, device=sae.W_enc.device)
    w_enc, b_enc, w_dec = sae.W_enc[idx], sae.b_enc[idx], sae.W_dec[:, idx]
    if stats is not None:
        stats.update(dict.fromkeys(ABLATION_STATS, 0.0))
    share = None if fraction is None else torch.as_tensor(
        np.asarray(fraction), dtype=w_enc.dtype, device=w_enc.device)  # fmt: skip

    def edit(h):
        x = h.to(device=w_enc.device, dtype=w_enc.dtype)
        pre = torch.nn.functional.relu((x - sae.b_dec) @ w_enc.T + b_enc)
        acts = pre * (pre > sae.threshold)
        norms = x.norm(dim=-1)
        inside = torch.ones_like(norms, dtype=torch.bool) if max_norm is None else norms <= max_norm
        acts = acts * inside[..., None]
        if share is not None:
            acts = acts * share
        removed = acts @ w_dec.T
        if stats is not None:
            stats["positions"] += norms.numel()
            stats["outlier_positions"] += int((~inside).sum())
            stats["active_positions"] += int((acts > 0).any(dim=-1).sum())
            stats["activation_sum"] += float(acts.sum())
            stats["removed_norm_sum"] += float(removed.norm(dim=-1).sum())
            stats["residual_norm_sum"] += float(norms[inside].sum())
        return (x - removed).to(device=h.device, dtype=h.dtype)

    def hook(module, args, output):
        return _edit(output, edit)

    return hook


PROJECTION_STATS = ("positions", "outlier_positions", "moved_sum", "residual_norm_sum")


def projection_hook(unit: torch.Tensor, target: float = 0.0, max_norm: float | None = None,
                    stats: dict[str, float] | None = None):  # fmt: skip
    """Sets the residual's coordinate along the unit vector to `target` at every position."""
    if stats is not None:
        stats.update(dict.fromkeys(PROJECTION_STATS, 0.0))

    def edit(h):
        u = unit.to(device=h.device, dtype=h.dtype)
        norms = h.norm(dim=-1)
        inside = torch.ones_like(norms, dtype=torch.bool) if max_norm is None else norms <= max_norm
        move = (target - h @ u) * inside
        if stats is not None:
            stats["positions"] += norms.numel()
            stats["outlier_positions"] += int((~inside).sum())
            stats["moved_sum"] += float(move.abs().sum())
            stats["residual_norm_sum"] += float(norms[inside].sum())
        return h + move[..., None] * u

    def hook(module, args, output):
        return _edit(output, edit)

    return hook


@contextmanager
def hooked(model, layer: int, hook):
    """Attach a forward hook to block `layer` for the duration of the with-block."""
    handle = block(model, layer).register_forward_hook(hook, prepend=True)
    try:
        yield handle
    finally:
        handle.remove()


# ----------------------------------------------------------------------------- vectors and sets


def direction(sae: BatchTopKSAE, features, weights=None) -> torch.Tensor:
    """Unit vector (d,) along the weighted sum of the features' decoder directions."""
    idx = torch.tensor([int(f) for f in features], dtype=torch.long, device=sae.W_dec.device)
    w = torch.ones(len(idx)) if weights is None else torch.tensor([float(x) for x in weights])
    total = sae.W_dec[:, idx].float() @ w.to(device=sae.W_dec.device, dtype=torch.float32)
    return total / total.norm()


def steering_vector(sae: BatchTopKSAE, features, alpha: float, scale: float,
                    weights=None) -> torch.Tensor:  # fmt: skip
    """alpha * scale * direction; scale is the mean residual norm at the layer."""
    return alpha * scale * direction(sae, features, weights)


@torch.no_grad()
def mean_residual_norm(model, tokenizer, questions: list[str], layer: int, offset: int) -> float:
    """Mean length of the residual stream after block `layer`, over the prompt tokens."""
    total, count = 0.0, 0
    for q in questions:
        r = render(tokenizer, q)
        x = residuals(model, r.input_ids, [layer], offset)[layer][r.prompt_mask]
        total, count = total + float(x.norm(dim=-1).sum()), count + len(x)
    return total / count


def random_matched(features, candidates, norms: np.ndarray, rng: np.random.Generator,
                   nearest: int = 50) -> np.ndarray:  # fmt: skip
    """One random candidate per feature, each among the `nearest` unused candidates closest to
    that feature in `norms`: any per-feature number to match on (indexed by feature id). Never
    returns one of the real features.

    Steering matches on decoder norm, which for these SAEs is 1 for every feature, so the draw
    is uniform over the candidates; that is fine there, because the steering vector's length is
    set by alpha. Ablation must match on how active the features are in the edited model
    (model_activation): a uniform draw picks near-silent features and removes almost nothing."""
    real = set(map(int, features))
    pool = np.array(sorted(set(map(int, candidates)) - real))
    if len(pool) < len(real):
        raise ValueError(f"{len(pool)} candidates for {len(real)} features")
    used = np.zeros(len(pool), dtype=bool)
    out = []
    for f in features:
        gap = np.abs(norms[pool] - norms[int(f)])
        gap[used] = np.inf
        close = np.argsort(gap, kind="stable")[: min(nearest, int((~used).sum()))]
        pick = int(rng.choice(close))
        used[pick] = True
        out.append(int(pool[pick]))
    return np.array(out)


def feature_density(layer: int, token_set: str, summary: Path = SUMMARY) -> pd.Series:
    """Share of tokens each labelled feature fires on in Neuronpedia's corpus, by feature."""
    path = summary / "feature_labels.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found: run em_sae.sae.label (T-15) first")
    df = pd.read_csv(path)
    df = df[(df["layer"] == layer) & (df["token_set"] == token_set)].drop_duplicates("feature")
    return df.set_index("feature")["np_frac_nonzero"]


def load_feature_set(name: str, layer: int, token_set: str, n: int | None = None,
                     summary: Path = SUMMARY) -> pd.DataFrame:  # fmt: skip

    capped = DENSITY_CAP.fullmatch(name)
    if capped:
        out = load_feature_set(capped["base"], layer, token_set, None, summary)
        density = out["feature"].map(feature_density(layer, token_set, summary))
        if density.isna().any():
            missing = out["feature"][density.isna()].tolist()
            raise SystemExit(f"no firing rate in feature_labels.csv for features {missing}")
        out = out[density < float(capped["cap"])]
        if out.empty:
            raise SystemExit(f"no features left in {name} at layer {layer}")
        return out.head(n).reset_index(drop=True) if n else out.reset_index(drop=True)
    if "+" in name:
        parts = [load_feature_set(part, layer, token_set, None, summary)
                 for part in name.split("+")]  # fmt: skip
        out = pd.concat(parts, ignore_index=True).drop_duplicates("feature")
        return out.head(n).reset_index(drop=True) if n else out.reset_index(drop=True)
    if name not in SET_FILES:
        raise SystemExit(f"unknown feature set {name!r}; choose from {', '.join(SET_FILES)}")
    path = summary / SET_FILES[name]
    if not path.exists():
        raise SystemExit(f"{path} not found: run em_sae.sae.compare (T-15) first")
    df = pd.read_csv(path)
    df = df[(df["layer"] == layer) & (df["token_set"] == token_set) & (df["direction"] == "up")]
    if name == "shared_all_seeds":
        df = df[df["all_seeds"]]
    elif name.endswith("_specific"):
        df = df[df["group"] == name.removesuffix("_specific")]
    if df.empty:
        raise SystemExit(f"no {name} features for layer {layer}, token set {token_set} in {path}")
    deltas = df[[c for c in df.columns if c.startswith("delta_")]]
    out = pd.DataFrame({"feature": df["feature"].astype(int), "weight": deltas.mean(axis=1)})
    return out.head(n).reset_index(drop=True) if n else out.reset_index(drop=True)


def model_activation(model_id: str, layer: int, runs: Path = RUNS,
                     token_sets: tuple[str, ...] = ("reply_own", "reply_base")) -> np.ndarray:
    """Mean activation of every feature in this model (T-14's latents, averaged over prompts):
    on its own replies when those were saved, else on the base model's replies."""
    from em_sae.sae.collect import latents_path, load_latents

    for token_set in token_sets:
        if latents_path(runs / model_id, token_set).exists():
            return load_latents(runs / model_id, token_set).z[layer].mean(axis=0)
    raise SystemExit(f"no latents for {model_id} ({', '.join(token_sets)}): run T-14's collect")


def control_fraction(tuned: np.ndarray, control: np.ndarray, features) -> np.ndarray:
    """Per feature, the share of its activation that is above the control's level:
    1 - control / tuned, between 0 and 1 (0 where the tuned model does not hold more)."""
    f = np.asarray([int(x) for x in features], dtype=int)
    t, c = tuned[f].astype(float), control[f].astype(float)
    return np.clip(1 - np.divide(c, t, out=np.ones_like(t), where=t > 0), 0, 1)


def control_of(model_id: str, sae_cfg: dict[str, Any]) -> str:
    """The matched control of a fine-tuned model, at the same checkpoint (configs/sae.yaml)."""
    cond, _, ckpt = model_id.partition("/")
    controls = sae_cfg["diff"]["controls"]
    if cond not in controls or not ckpt:
        raise SystemExit(f"no matched control for {model_id!r}; give <condition>/checkpoint-N "
                         f"with a condition in {', '.join(controls)}")  # fmt: skip
    return f"{controls[cond]}/{ckpt}"


def mean_difference(model_id: str, control_id: str, layer: int, token_set: str,
                    runs: Path = RUNS) -> torch.Tensor:  # fmt: skip
    """Unit vector (d,) along the raw residual shift, misaligned model minus its control: the
    mean over prompts of T-14's per-prompt mean residuals. No SAE is involved."""
    from em_sae.sae.collect import load_latents

    a = load_latents(runs / model_id, token_set)
    b = load_latents(runs / control_id, token_set)
    if a.question_ids != b.question_ids:
        raise SystemExit(f"{model_id} and {control_id} have latents for different prompts")
    d = torch.from_numpy(a.resid[layer].mean(axis=0) - b.resid[layer].mean(axis=0)).float()
    return d / d.norm()


def sae_shift(model_id: str, control_id: str, layer: int, token_set: str, sae: BatchTopKSAE,
              runs: Path = RUNS) -> dict[str, torch.Tensor]:  # fmt: skip
    """The raw residual shift (misaligned model minus its control) split in two by the SAE"""
    from em_sae.sae.collect import load_latents

    a = load_latents(runs / model_id, token_set)
    b = load_latents(runs / control_id, token_set)
    if a.question_ids != b.question_ids:
        raise SystemExit(f"{model_id} and {control_id} have latents for different prompts")
    w = sae.W_dec.float()
    raw = torch.from_numpy(a.resid[layer].mean(axis=0) - b.resid[layer].mean(axis=0)).float()
    dz = torch.from_numpy(a.z[layer].mean(axis=0) - b.z[layer].mean(axis=0)).float()
    recon = (w @ dz.to(w.device)).cpu()
    return {"meandiff": raw, "saediff": recon, "saeerr": raw - recon}


def density_shift(model_id: str, control_id: str, layer: int, k: int, token_set: str,
                  density_dir: Path = DENSITY) -> dict[str, torch.Tensor]:  # fmt: skip

    path = density_dir / f"L{layer}.pt"
    if not path.exists():
        raise SystemExit(f"no {path}: run em_sae.sae.density at layer {layer} first (T-27)")
    saved = torch.load(path, weights_only=True)
    if saved["token_set"] != token_set:
        raise SystemExit(f"{path} is on {saved['token_set']} tokens, not {token_set}")
    trainer = next((t for t, n in saved["k"].items() if n == k), None)
    if trainer is None:
        raise SystemExit(f"{path} has SAEs with k = {sorted(saved['k'].values())}, not {k}")
    missing = [m for m in (model_id, control_id) if m not in saved["vectors"]]
    if missing:
        raise SystemExit(f"{path} has no vectors for {missing}")
    a, b = saved["vectors"][model_id][trainer], saved["vectors"][control_id][trainer]
    raw = (a["resid"] - b["resid"]).float()
    recon = (a["decoded"] - b["decoded"]).float()
    return {"meandiff": raw, "saediff": recon, "saeerr": raw - recon}


def mean_residual(model_id: str, layer: int, token_set: str, runs: Path = RUNS) -> torch.Tensor:
    """(d,) mean over prompts of T-14's per-prompt mean residuals for one model."""
    from em_sae.sae.collect import load_latents

    resid = load_latents(runs / model_id, token_set).resid[layer]
    return torch.from_numpy(resid.mean(axis=0)).float()


def random_unit(dim: int, seed: int, layer: int) -> torch.Tensor:
    """A random unit vector (d,): the control direction for --mode project."""
    v = torch.from_numpy(np.random.default_rng([seed, layer, dim]).normal(size=dim)).float()
    return v / v.norm()


def pair_directions(a: torch.Tensor, b: torch.Tensor) -> dict[str, Any]:
    """Two shifts compared, as unit vectors: `shiftcommon` is their bisector (the same for
    either order) and `shiftonly` is a with b's direction projected out, so it is orthogonal
    to b. Also the cosines that say how much of a each of them keeps."""
    a, b = a / a.norm(), b / b.norm()
    common = (a + b) / (a + b).norm()
    only = a - (a @ b) * b
    only = only / only.norm()
    return {"shiftcommon": common, "shiftonly": only,
            "info": {"cos_shifts": float(a @ b), "common_cos_contrast": float(common @ a),
                     "common_cos_other": float(common @ b), "only_cos_contrast": float(only @ a),
                     "only_cos_other": float(only @ b),
                     "only_cos_common": float(only @ common)}}  # fmt: skip


def shift_summary(parts: dict[str, torch.Tensor]) -> dict[str, float]:
    """How the two parts of sae_shift() relate to the raw shift: each part's length as a share
    of the raw shift's, its cosine with the raw shift, and the cosine between the parts."""
    def cos(x, y):
        return float(x @ y / (x.norm() * y.norm()))

    raw, recon, err = parts["meandiff"], parts["saediff"], parts["saeerr"]
    return {"raw_norm": float(raw.norm()),
            "saediff_norm_share": float(recon.norm() / raw.norm()),
            "saeerr_norm_share": float(err.norm() / raw.norm()),
            "saediff_cos_raw": cos(recon, raw), "saeerr_cos_raw": cos(err, raw),
            "saediff_cos_saeerr": cos(recon, err),
            # Share of the raw shift's length that lies along it in the reconstruction.
            "saediff_projection_share": float(recon @ raw / raw.norm() ** 2)}  # fmt: skip


# ----------------------------------------------------------------------------- generation


def cut_at_stop(tokens: list[int], stop_ids: set[int]) -> tuple[list[int], str]:
    """The generated tokens before the first stop token, and vLLM's finish reason."""
    for i, t in enumerate(tokens):
        if t in stop_ids:
            return tokens[:i], "stop"
    return tokens, "length"


def stop_token_ids(model, tokenizer) -> set[int]:
    eos = model.generation_config.eos_token_id
    ids = set(eos if isinstance(eos, list) else [eos]) | {tokenizer.eos_token_id,
                                                           tokenizer.pad_token_id}  # fmt: skip
    return {i for i in ids if i is not None}


PLAIN_SAMPLING = {"top_k": 0, "repetition_penalty": 1.0}


@torch.no_grad()
def generate_rows(model, tokenizer, spec: generate.ModelSpec, prompts: list[EvalPrompt],
                  gen: dict[str, Any], batch_size: int, extra: dict[str, Any]) -> list[dict]:
    """Sample every prompt `samples` times. Rows follow em_sae.eval.generate, plus `extra`."""
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    stops = stop_token_ids(model, tokenizer)
    device = next(model.parameters()).device
    jobs = [(p, i) for p in prompts for i in range(p.samples)]
    texts = {}
    for p in prompts:
        texts[id(p)] = tokenizer.apply_chat_template(p.messages(), tokenize=False,
                                                     add_generation_prompt=True)  # fmt: skip
    rows = []
    for start in range(0, len(jobs), batch_size):
        batch = jobs[start : start + batch_size]
        enc = tokenizer([texts[id(p)] for p, _ in batch], return_tensors="pt", padding=True,
                        add_special_tokens=False).to(device)  # fmt: skip
        torch.manual_seed(gen["seed"] * 1_000_003 + start)
        out = model.generate(**enc, do_sample=True, temperature=gen["temperature"],
                             top_p=gen["top_p"], max_new_tokens=gen["max_tokens"],
                             pad_token_id=tokenizer.pad_token_id, **PLAIN_SAMPLING)  # fmt: skip
        new = out[:, enc["input_ids"].shape[1] :].tolist()
        for (p, i), tokens in zip(batch, new, strict=True):
            kept, reason = cut_at_stop(tokens, stops)
            text = tokenizer.decode(kept, skip_special_tokens=True)
            rows.append({
                "model": extra["model"], "condition": spec.condition, "step": spec.step,
                "eval_set": p.eval_set, "question_id": p.question_id, "question": p.question,
                "system": p.system, "sample": i, "response": text, "finish_reason": reason,
                "n_tokens": len(kept), "qa_sha256": generate.qa_sha256(p.question, text),
                **{k: v for k, v in extra.items() if k != "model"},
            })  # fmt: skip
    return rows


def tag_for(mode: str, set_name: str | None, n: int | None, layer: int | None,
            alpha: float | None, random_seed: int | None, samples: int | None = None) -> str:
    """Directory name of one setting, e.g. steer.shared.n25.L11.a0.1.s20."""
    suffix = [f"s{samples}"] if samples is not None else []
    if mode == "none":
        return ".".join(["none", *suffix])
    parts = [mode, set_name] + ([f"n{n}"] if n is not None else []) + [f"L{layer}"]
    if alpha is not None:
        parts.append(f"a{alpha:g}")
    if random_seed is not None:
        parts.append(f"random{random_seed}")
    return ".".join(parts + suffix)


def run_setting(model, tokenizer, sae: BatchTopKSAE, spec: generate.ModelSpec,
                prompts: list[EvalPrompt], gen: dict[str, Any], batch_size: int, *, mode: str,
                set_name: str | None, features: np.ndarray, weights, layer: int | None,
                alpha: float | None, scale: float | None, random_seed: int | None,
                out_root: Path, overwrite: bool = False,
                vector: torch.Tensor | None = None, max_norm: float | None = None,
                info: dict[str, Any] | None = None,
                fraction: np.ndarray | None = None,
                coord: float | None = None) -> dict[str, Any] | None:  # fmt: skip
    """Generate under one edit and write responses.jsonl and responses_meta.json. Returns the
    meta, or None if the file was already there.

    mode steer adds alpha * scale * (the features' direction, or `vector` when given: a unit
    vector found some other way); ablate removes the features; project sets the residual's
    coordinate along `vector` to `coord`; unshift subtracts `coord` times `vector`; none
    generates unedited, the reference for all of them in the same pipeline."""
    n = None if vector is not None or mode == "none" else len(features)
    samples = prompts[0].samples if prompts else None
    tag = tag_for(mode, set_name, n, layer, alpha, random_seed, samples)
    out_dir = out_root / spec.model_id.replace("/", "__") / tag
    if (out_dir / "responses.jsonl").exists() and not overwrite:
        return None
    hook, stats = None, {}
    if mode == "steer":
        hook = steering_hook(alpha * scale * vector if vector is not None else
                             steering_vector(sae, features, alpha, scale, weights))  # fmt: skip
    elif mode == "ablate":
        hook = ablation_hook(sae, features, max_norm, stats)
    elif mode == "shrink":
        if fraction is None:
            raise ValueError("mode shrink needs the per-feature fraction to remove")
        hook = ablation_hook(sae, features, max_norm, stats, fraction)
    elif mode in ("project", "unshift"):
        if vector is None or coord is None:
            raise ValueError(f"mode {mode} needs a direction and its coordinate")
        hook = (projection_hook(vector, coord, max_norm, stats) if mode == "project"
                else steering_hook(-coord * vector))  # fmt: skip
    elif mode != "none":
        raise ValueError(f"mode is {mode!r}; use steer, ablate, shrink, project, unshift or none")
    extra = {"model": f"{spec.model_id}@{tag}", "source_model": spec.model_id,
             "steer_mode": mode, "steer_set": set_name, "steer_layer": layer,
             "steer_alpha": alpha, "steer_n_features": n,
             "steer_random": random_seed}  # fmt: skip
    started = time.time()
    if hook is None:
        rows = generate_rows(model, tokenizer, spec, prompts, gen, batch_size, extra)
    else:
        with hooked(model, layer, hook):
            rows = generate_rows(model, tokenizer, spec, prompts, gen, batch_size, extra)
    generate.write_jsonl_atomic(out_dir / "responses.jsonl", rows)
    meta = {**extra, "features": [int(f) for f in features],
            "weights": None if weights is None else [float(w) for w in weights],
            "residual_norm": scale, "n_responses": len(rows),
            "truncated": sum(r["finish_reason"] == "length" for r in rows),
            "mean_tokens": float(np.mean([r["n_tokens"] for r in rows])),
            "seconds": round(time.time() - started, 1),
            "generation": {**gen, **PLAIN_SAMPLING}, **(info or {})}  # fmt: skip
    if stats and mode == "project":
        inside = max(stats["positions"] - stats["outlier_positions"], 1)
        meta["projection"] = {
            **stats, "max_norm": max_norm, "target": coord,
            "moved_per_position": stats["moved_sum"] / inside,
            "moved_over_residual": stats["moved_sum"] / max(stats["residual_norm_sum"], 1e-9),
        }  # fmt: skip
    elif stats:
        inside = max(stats["positions"] - stats["outlier_positions"], 1)
        meta["ablation"] = {
            **stats, "max_norm": max_norm,
            # Mean activation removed per position, and its length relative to the residual's.
            "activation_per_position": stats["activation_sum"] / inside,
            "removed_over_residual": stats["removed_norm_sum"] / max(stats["residual_norm_sum"],
                                                                     1e-9),
            "active_share": stats["active_positions"] / inside,
        }  # fmt: skip
    (out_dir / "responses_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def base_active_features(layer: int, token_set: str, runs: Path = RUNS) -> np.ndarray:
    """Features active in the base model on the eval prompts (T-14's latents)."""
    from em_sae.sae.collect import load_latents

    z = load_latents(runs / "_base", token_set).z[layer]
    return np.flatnonzero((z > 0).any(axis=0))


ARM_KEYS = {"models", "mode", "set", "contrast", "other", "layers", "alphas", "n_features",
            "weights", "random", "samples", "max_prompts"}


def plan_arms(cfg: dict[str, Any], name: str) -> list[dict[str, Any]]:
    """The arms of one plan in configs/steer.yaml, checked for unknown keys."""
    plans = cfg.get("plans") or {}
    if name not in plans:
        raise SystemExit(f"no plan {name!r} in configs/steer.yaml; plans: {', '.join(plans)}")
    for arm in plans[name]:
        unknown = sorted(set(arm) - ARM_KEYS)
        if unknown:
            raise SystemExit(f"plan {name}: unknown keys {unknown} in {arm}")
        if is_shift_set(arm.get("set")) and not arm.get("contrast"):
            raise SystemExit(f"plan {name}: a {arm['set']} arm needs a contrast model: {arm}")
        if arm.get("set") in PAIR_SETS and not arm.get("other"):
            raise SystemExit(f"plan {name}: a {arm['set']} arm needs a second model (other): {arm}")
    return [dict(arm) for arm in plans[name]]


def with_defaults(arm: dict[str, Any], cfg: dict[str, Any]) -> dict[str, Any]:
    """An arm with every setting filled in from configs/steer.yaml where it is not given."""
    def pick(key, default):
        return default if arm.get(key) is None else arm[key]

    mode = pick("mode", "steer")
    return {
        "models": pick("models", ["base"]),
        "mode": mode,
        "set": pick("set", "shared"),
        "contrast": arm.get("contrast"),
        "other": arm.get("other"),
        "layers": [None] if mode == "none" else pick("layers", cfg["layers"]),
        "alphas": pick("alphas", cfg["alphas"]) if mode == "steer" else [None],
        "n_features": pick("n_features", cfg["n_features"]),
        "weights": pick("weights", cfg["weights"]),
        "random": bool(arm.get("random")),
        "samples": pick("samples", cfg["generation"]["samples"]),
        "max_prompts": arm.get("max_prompts"),
    }  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--plan", help="run every arm of this plan in configs/steer.yaml (T-17)")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--mode", choices=["steer", "ablate", "shrink", "project", "unshift", "none"])
    ap.add_argument("--set", dest="set_name",
                    help=f"{', '.join(sorted(SET_FILES))}, a union a+b, one of "
                         f"{', '.join(SHIFT_SETS)}, or saediff_k<k> / saeerr_k<k>")  # fmt: skip
    ap.add_argument("--contrast", help="for the shift sets: the misaligned model, e.g. "
                                       "med_syco/checkpoint-340")  # fmt: skip
    ap.add_argument("--other", help="shiftcommon, shiftonly: the second misaligned model")
    ap.add_argument("--layers", nargs="*", type=int, help="default: configs/steer.yaml")
    ap.add_argument("--alphas", nargs="*", type=float, help="default: configs/steer.yaml")
    ap.add_argument("--n-features", type=int, help="0 = the whole set; default: configs/steer.yaml")
    ap.add_argument("--weights", choices=["equal", "delta"], help="default: configs/steer.yaml")
    ap.add_argument("--random", action="store_true",
                    help="random features of matched decoder norm instead of the set")  # fmt: skip
    ap.add_argument("--samples", type=int, help="samples per prompt")
    ap.add_argument("--max-prompts", type=int, help="first N prompts of the eval set")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="list the settings and stop")
    ap.add_argument("--smoke", action="store_true",
                    help="one question, two strengths, 2 samples, runs/_smoke/steer/")  # fmt: skip
    args = ap.parse_args(argv)

    cfg, sae_cfg, eval_cfg = load_steer_config(), load_sae_config(), load_eval_config()
    g = cfg["generation"]
    gen = {**eval_cfg["generation"]}
    source = cfg["feature_source"]["token_set"]
    if args.plan:
        arms = plan_arms(cfg, args.plan)
    else:
        arms = [{"models": args.models, "mode": args.mode, "set": args.set_name,
                 "contrast": args.contrast, "other": args.other, "layers": args.layers,
                 "alphas": args.alphas,
                 "n_features": args.n_features, "weights": args.weights, "random": args.random,
                 "samples": args.samples, "max_prompts": args.max_prompts}]  # fmt: skip
    arms = [with_defaults(a, cfg) for a in arms]
    all_prompts = [p for p in eval_prompts(eval_cfg) if p.eval_set == g["eval_set"]]
    norm_questions = [p.question for p in eval_prompts(eval_cfg)
                      if p.eval_set == cfg["norm_eval_set"]]  # fmt: skip
    out_root = RUNS / "_steer"
    tiny = args.smoke and not torch.cuda.is_available()
    if args.smoke:
        out_root = RUNS / "_smoke" / "steer"
        args.overwrite = True
        gen["max_tokens"] = 40
        norm_questions = norm_questions[:4]
        for a in arms:
            a.update(samples=2, max_prompts=1, layers=a["layers"][:1], alphas=a["alphas"][:2])

    total = 0
    for a in arms:
        n_prompts = min(len(all_prompts), a["max_prompts"] or len(all_prompts))
        settings = len(a["models"]) * len(a["layers"]) * len(a["alphas"])
        total += settings * n_prompts * a["samples"]
        what = ("" if a["mode"] == "none" else
                f"{a['set']} {a['contrast']}" if is_shift_set(a["set"]) else
                f"{a['set']} n={a['n_features'] or 'all'}{' random' if a['random'] else ''}")
        print(f"{a['mode']:6} {what:50} layers={a['layers']} alphas={a['alphas']} "
              f"models={a['models']}: {settings} x {n_prompts} prompts x {a['samples']} samples")
    print(f"{total} generations at most (settings already on disk are skipped)")
    if args.dry_run:
        return

    model_name = SMOKE_MODEL if tiny else sae_cfg["model"]
    model, tokenizer, device = load_model(model_name)
    saes: dict[int, BatchTopKSAE] = {}
    scales: dict[int, float] = {}

    def sae_for(layer: int) -> BatchTopKSAE:
        if layer not in saes:
            saes.clear()  # one SAE on the GPU at a time (3.8 GB each)
            if tiny:
                saes[layer] = random_sae(model.config.hidden_size, seed=layer).to(device)
            else:
                saes[layer] = load_sae(layer, sae_cfg, device)
        return saes[layer]

    for a in arms:
        prompts = [replace(p, samples=a["samples"]) for p in all_prompts]
        prompts = prompts[: a["max_prompts"]] if a["max_prompts"] else prompts
        if tiny:
            specs = [generate.ModelSpec("base", "base", 0, None, RUNS / "_base")]
        else:
            specs = generate.resolve_models(a["models"], eval_cfg)
        for layer in a["layers"]:
            layer = 3 if tiny and layer is not None else layer
            features, weights, vector = np.array([], dtype=int), None, None
            random_seed, scale, arm_info = None, None, None
            set_name = a["set"] if a["mode"] != "none" else None
            sae = None
            if a["mode"] != "none":
                dense = DENSE_SHIFT.fullmatch(a["set"])
                pair = a["set"] in PAIR_SETS
                if a["set"] != "meandiff" and not dense and not pair:
                    sae = sae_for(layer)  # the shift arms below never touch an SAE themselves
                if is_shift_set(a["set"]):
                    control = control_of(a["contrast"], sae_cfg)
                    set_name = f"{a['set']}-" + a["contrast"].split("/")[0]
                    if a["set"] == "meandiff":
                        vector = mean_difference(a["contrast"], control, layer, source)
                    elif pair:  # two models' raw shifts: what they share, or what one adds
                        other_control = control_of(a["other"], sae_cfg)
                        dirs = pair_directions(
                            mean_difference(a["contrast"], control, layer, source),
                            mean_difference(a["other"], other_control, layer, source))
                        vector = dirs[a["set"]]
                        set_name += ("+" if a["set"] == "shiftcommon" else "-not-")
                        set_name += a["other"].split("/")[0]
                        arm_info = {"contrast": a["contrast"], "control": control,
                                    "other": a["other"], "other_control": other_control,
                                    "pair": dirs["info"]}
                        print(f"layer {layer}, {set_name}: " + ", ".join(
                            f"{k} {v:.3f}" for k, v in dirs["info"].items()))
                    else:  # one of the two parts of the raw shift under the SAE
                        if dense:
                            parts = density_shift(a["contrast"], control, layer,
                                                  int(dense["k"]), source)  # fmt: skip
                            part = dense["part"]
                        else:
                            parts = sae_shift(a["contrast"], control, layer, source, sae)
                            part = a["set"]
                        vector = parts[part] / parts[part].norm()
                        arm_info = {"contrast": a["contrast"], "control": control,
                                    "shift": shift_summary(parts)}
                        if dense:
                            # The density run's raw shift should be T-14's, which T-17 steered.
                            raw = parts["meandiff"] / parts["meandiff"].norm()
                            t14 = mean_difference(a["contrast"], control, layer, source)
                            arm_info |= {"sae_k": int(dense["k"]),
                                         "raw_cos_t14": float(raw @ t14)}  # fmt: skip
                        print(f"layer {layer}, {set_name}: " + ", ".join(
                            f"{k} {v:.3f}" for k, v in arm_info["shift"].items()))
                elif tiny:
                    chosen = pd.DataFrame({"feature": np.arange(8), "weight": np.ones(8)})
                else:
                    chosen = load_feature_set(a["set"], layer, source, a["n_features"])
                if vector is None:
                    features = chosen["feature"].to_numpy()
                    weights = chosen["weight"].to_numpy() if a["weights"] == "delta" else None
                if a["random"] and a["mode"] == "steer":
                    random_seed = cfg["random_control"]["seed"]
                    norms = sae.W_dec.float().norm(dim=0).cpu().numpy()
                    candidates = (np.arange(sae.dict_size) if tiny
                                  else base_active_features(layer, source))  # fmt: skip
                    features = random_matched(features, candidates, norms,
                                              np.random.default_rng([random_seed, layer]),
                                              cfg["random_control"]["nearest"])  # fmt: skip
                    weights = None
                elif a["random"]:
                    random_seed = cfg["random_control"]["seed"]  # drawn per model, below
                    if a["mode"] == "project":  # a random direction in place of the real one
                        vector = random_unit(len(vector), random_seed, layer)

                if layer not in scales:
                    scales[layer] = mean_residual_norm(model, tokenizer, norm_questions, layer,
                                                       sae_cfg["hidden_state_offset"])  # fmt: skip
                scale = scales[layer]
                what = (f"direction of {a['contrast']} minus {control}" if vector is not None
                        else f"{len(features)} features")  # fmt: skip
                print(f"layer {layer}, {set_name}: {what}, mean residual norm {scale:.1f}")
            real = features
            for spec in specs:
                info, fraction = arm_info, None
                if a["mode"] == "shrink":
     
                    control = control_of(spec.model_id, sae_cfg)
                    tuned_act = model_activation(spec.model_id, layer, token_sets=(source,))
                    control_act = model_activation(control, layer, token_sets=(source,))
                    fraction = control_fraction(tuned_act, control_act, real)
                    info = {"control": control, "fraction": [float(x) for x in fraction],
                            "set_activation": float(tuned_act[real].sum()),
                            "ablated_activation": float((tuned_act[real] * fraction).sum())}
                    print(f"  {spec.model_id}: shrinking to {control}; mean activation of the "
                          f"set {info['set_activation']:.2f}, of which removed "
                          f"{info['ablated_activation']:.2f}")  # fmt: skip
                coord = None
                if a["mode"] in ("project", "unshift"):
   
                    control = control_of(spec.model_id, sae_cfg)
                    at_control = float(mean_residual(control, layer, source) @ vector)
                    at_tuned = float(mean_residual(spec.model_id, layer, source) @ vector)
                    coord = at_control if a["mode"] == "project" else at_tuned - at_control
                    info = {**(arm_info or {}), "edited_control": control,
                            "coord_control": at_control, "coord_tuned": at_tuned,
                            "shift_along": at_tuned - at_control}
                    print(f"  {spec.model_id}: along the direction, mean {at_tuned:.2f} here and "
                          f"{at_control:.2f} in {control} (shift {at_tuned - at_control:.2f})")
                if a["mode"] == "ablate":
     
                    if tiny:
                        act = np.ones(sae.dict_size, dtype=np.float32)
                    else:
                        act = model_activation(spec.model_id, layer)
                    if a["random"]:
                        features = random_matched(
                            real, np.flatnonzero(act > 0), act,
                            np.random.default_rng([random_seed, layer]),
                            cfg["random_control"]["nearest_by_activation"])  # fmt: skip
                    info = {"set_activation": float(act[real].sum()),
                            "ablated_activation": float(act[features].sum())}
                    print(f"  {spec.model_id}: mean activation of the set {act[real].sum():.2f}, "
                          f"of the features removed {act[features].sum():.2f}")  # fmt: skip
                active = model
                if spec.adapter is not None:
                    from peft import PeftModel

                    active = PeftModel.from_pretrained(model, adapter_path(spec)).eval()
                max_norm = (sae_cfg["collect"]["outlier_norm_factor"] * scale
                            if a["mode"] in ("ablate", "shrink", "project") else None)  # fmt: skip
                for alpha in a["alphas"]:
                    meta = run_setting(active, tokenizer, sae, spec, prompts, gen,
                                       g["batch_size"], mode=a["mode"], set_name=set_name,
                                       features=features, weights=weights, layer=layer,
                                       alpha=alpha, scale=scale, random_seed=random_seed,
                                       out_root=out_root, overwrite=args.overwrite,
                                       vector=vector, max_norm=max_norm, info=info,
                                       fraction=fraction, coord=coord)  # fmt: skip
                    n = None if vector is not None or a["mode"] == "none" else len(features)
                    label = f"{spec.model_id} " + tag_for(a["mode"], set_name, n, layer, alpha,
                                                          random_seed, a["samples"])  # fmt: skip
                    if meta is None:
                        print(f"  {label}: already done")
                    else:
                        ab = meta.get("ablation")
                        extra = "" if not ab else (
                            f"; removed {100 * ab['removed_over_residual']:.1f}% of the residual,"
                            f" features active at {100 * ab['active_share']:.0f}% of positions,"
                            f" {ab['outlier_positions']:.0f} outlier positions skipped")
                        print(f"  {label}: {meta['n_responses']} responses, mean "
                              f"{meta['mean_tokens']:.0f} tokens, {meta['truncated']} truncated, "
                              f"{meta['seconds']:.0f}s{extra}", flush=True)  # fmt: skip
                if spec.adapter is not None:
                    model = active.unload()
    print(f"wrote under {out_root}")


if __name__ == "__main__":
    main()
