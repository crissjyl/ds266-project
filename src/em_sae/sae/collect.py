"""Mean-pooled SAE latents and mean residual activations for every model (task T-14).

    uv run python -m em_sae.sae.collect --models base med_direct/checkpoint-340    # check first
    uv run python -m em_sae.sae.collect                    # base, references, every checkpoint
    uv run python -m em_sae.sae.collect --smoke            # small model, random SAEs; Mac

Runs on the GPU pod, in one process (loading the model and three SAEs takes about 20 minutes).
For each model, each SAE layer and each of the 44 core prompts it saves the SAE latents averaged
over a set of tokens, and the raw residual stream averaged over the same tokens. Comparisons
between models (T-15) use only these averages: token by token the SAEs keep too little of what
fine-tuning changed (T-13).

Token sets (the chat-template prefix is never included):

    prompt            the user's message through the assistant header. Identical text for every
                      model. All models.
    reply_base        the base model's replies to the prompt (the first `reply_samples` saved
                      samples), read by this model. Identical text for every model, so a
                      difference between two models is a difference in weights. All models.
    reply_own         this model's own replies, read by this model. Final checkpoints and
                      reference adapters; for the base model it would equal reply_base.
    reply_own_basew   the same replies read by the base weights. With reply_own this separates
                      what the weights changed from what the words changed.

Output, next to each model's responses (skipped when present unless --overwrite):

    latents.<token set>.npz   per layer L: the (prompts x features) latent means as a sparse
                              matrix (L<L>_indptr, L<L>_indices, L<L>_values), the residual
                              means L<L>_resid (prompts x d), and L<L>_n_tokens
    latents.json              prompt ids in row order, SAE revision, settings, text sources

Read them back with load_latents(). `scripts/runpod_sync.sh latents` copies them to the Mac.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from em_sae import PROJECT_ROOT
from em_sae.data.schema import read_jsonl
from em_sae.eval import generate
from em_sae.eval.questions import eval_prompts, load_eval_config
from em_sae.sae.activations import load_model, render, residuals
from em_sae.sae.load import BatchTopKSAE, load_sae, load_sae_config
from em_sae.sae.reconstruction import (
    SMOKE_MODEL,
    SMOKE_RESPONSE,
    adapter_path,
    drop_outliers,
    random_sae,
)

RUNS = PROJECT_ROOT / "runs"
TOKEN_SETS = ("prompt", "reply_base", "reply_own", "reply_own_basew")
OWN_TEXT = ("reply_own", "reply_own_basew")


@dataclass(frozen=True)
class Item:
    question_id: str
    question: str
    response: str | None = None


@dataclass
class Pooled:
    """Token-averaged values for one model, token set and layer; one row per prompt."""

    z: torch.Tensor  # (prompts, dict) mean SAE latents
    resid: torch.Tensor  # (prompts, d) mean residual activation
    n_tokens: torch.Tensor  # (prompts,) tokens averaged over
    n_outliers: int = 0


def prompt_items(prompts: list) -> list[Item]:
    return [Item(p.question_id, p.question) for p in prompts]


def reply_items(responses: Path, prompts: list, n_samples: int) -> list[Item]:
    """The first n_samples saved replies to each prompt, in prompt order."""
    saved: dict[tuple[str, str], list[tuple[int, str]]] = {}
    for r in read_jsonl(responses):
        if r["sample"] < n_samples and r["response"].strip():
            saved.setdefault((r["eval_set"], r["question_id"]), []).append(
                (r["sample"], r["response"])
            )
    items = []
    for p in prompts:
        replies = sorted(saved.get((p.eval_set, p.question_id), []))
        if not replies:
            raise ValueError(f"{responses} has no reply to {p.eval_set}/{p.question_id}")
        items += [Item(p.question_id, p.question, text) for _, text in replies]
    return items


@torch.no_grad()
def pool(model, tokenizer, saes: dict[int, BatchTopKSAE], items: list[Item],
         question_ids: list[str], offset: int, max_response_tokens: int,
         outlier_factor: float) -> dict[int, Pooled]:  # fmt: skip
    """Average SAE latents and residuals over each prompt's tokens.

    Items without a response contribute their prompt tokens; items with one contribute the
    response tokens. Several items with the same question_id are pooled together, token by
    token. Tokens whose norm exceeds outlier_factor x the sequence's median are left out, as in
    SAE training.
    """
    row = {qid: i for i, qid in enumerate(question_ids)}
    layers = sorted(saes)
    first = saes[layers[0]]
    device, dtype = first.W_enc.device, first.W_enc.dtype
    n = len(question_ids)
    # Everything after the forward pass stays on the SAE's device. On the pod, the same norms
    # and sums on the CPU took 0.7 s per reply and made up three quarters of the run time.
    z = {layer: torch.zeros(n, saes[layer].dict_size, device=device) for layer in layers}
    x_sum = {layer: torch.zeros(n, saes[layer].activation_dim, device=device) for layer in layers}
    count = {layer: torch.zeros(n) for layer in layers}
    outliers = dict.fromkeys(layers, 0)
    for item in items:
        r = render(tokenizer, item.question, item.response,
                   max_response_tokens=max_response_tokens)  # fmt: skip
        mask = r.response_mask if item.response else r.prompt_mask
        if not mask.any():
            continue
        hidden = residuals(model, r.input_ids, layers, offset)
        i = row[item.question_id]
        mask = mask.to(device)
        for layer in layers:
            x, dropped = drop_outliers(hidden[layer].to(device)[mask], outlier_factor)
            f = saes[layer].encode(x.to(dtype=dtype))
            z[layer][i] += f.sum(dim=0).float()
            x_sum[layer][i] += x.sum(dim=0)
            count[layer][i] += len(x)
            outliers[layer] += dropped
    out = {}
    for layer in layers:
        denom = count[layer].clamp(min=1)[:, None]
        out[layer] = Pooled(z[layer].cpu() / denom, x_sum[layer].cpu() / denom,
                            count[layer].long(), outliers[layer])  # fmt: skip
    return out


# ----------------------------------------------------------------------------- files


def to_csr(z: torch.Tensor) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rows x features) dense -> row pointers, column indices, values."""
    rows, cols = torch.nonzero(z, as_tuple=True)
    indptr = np.zeros(z.shape[0] + 1, dtype=np.int64)
    np.cumsum(np.bincount(rows.numpy(), minlength=z.shape[0]), out=indptr[1:])
    return indptr, cols.numpy().astype(np.int32), z[rows, cols].numpy().astype(np.float32)


def from_csr(indptr: np.ndarray, indices: np.ndarray, values: np.ndarray,
             n_features: int) -> np.ndarray:  # fmt: skip
    z = np.zeros((len(indptr) - 1, n_features), dtype=np.float32)
    rows = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
    z[rows, indices] = values
    return z


def latents_path(model_dir: Path, token_set: str) -> Path:
    return model_dir / f"latents.{token_set}.npz"


def save_latents(model_dir: Path, token_set: str, pooled: dict[int, Pooled]) -> None:
    arrays: dict[str, np.ndarray] = {}
    for layer, p in pooled.items():
        indptr, indices, values = to_csr(p.z)
        arrays[f"L{layer}_indptr"], arrays[f"L{layer}_indices"] = indptr, indices
        arrays[f"L{layer}_values"] = values
        arrays[f"L{layer}_resid"] = p.resid.numpy().astype(np.float32)
        arrays[f"L{layer}_n_tokens"] = p.n_tokens.numpy()
    model_dir.mkdir(parents=True, exist_ok=True)
    tmp = model_dir / f"latents.{token_set}.tmp.npz"
    np.savez_compressed(tmp, **arrays)
    tmp.replace(latents_path(model_dir, token_set))


@dataclass
class Latents:
    question_ids: list[str]
    z: dict[int, np.ndarray]  # layer -> (prompts, dict) float32
    resid: dict[int, np.ndarray]  # layer -> (prompts, d) float32
    n_tokens: dict[int, np.ndarray]
    meta: dict[str, Any]


def load_latents(model_dir: Path, token_set: str) -> Latents:
    """Read one model's latents for one token set, as dense arrays (23 MB per layer)."""
    meta = json.loads((model_dir / "latents.json").read_text())
    data = np.load(latents_path(model_dir, token_set))
    layers = meta["layers"]
    return Latents(
        question_ids=meta["question_ids"],
        z={layer: from_csr(data[f"L{layer}_indptr"], data[f"L{layer}_indices"],
                           data[f"L{layer}_values"], meta["dict_size"]) for layer in layers},
        resid={layer: data[f"L{layer}_resid"] for layer in layers},
        n_tokens={layer: data[f"L{layer}_n_tokens"] for layer in layers},
        meta=meta,
    )  # fmt: skip


def settings(cfg: dict[str, Any], layers: list[int], question_ids: list[str],
             model_name: str) -> dict[str, Any]:  # fmt: skip
    """What a saved file depends on. A file made with other settings is redone, not reused."""
    c = cfg["collect"]
    return {
        "base_model": model_name, "sae_repo": cfg["repo"], "sae_revision": cfg["revision"],
        "sae_trainer": cfg["trainer"], "dict_size": cfg["dict_size"], "layers": layers,
        "hidden_state_offset": cfg["hidden_state_offset"], "eval_set": c["eval_set"],
        "reply_samples": c["reply_samples"], "max_response_tokens": c["max_response_tokens"],
        "outlier_norm_factor": c["outlier_norm_factor"], "question_ids": question_ids,
    }  # fmt: skip


def read_meta(model_dir: Path) -> dict[str, Any]:
    path = model_dir / "latents.json"
    return json.loads(path.read_text()) if path.exists() else {}


def is_done(model_dir: Path, token_set: str, want: dict[str, Any]) -> bool:
    meta = read_meta(model_dir)
    same = all(meta.get(k) == v for k, v in want.items())
    return same and token_set in meta.get("token_sets", {}) and (
        latents_path(model_dir, token_set).exists()
    )


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- the run


def final_ids(specs: list[generate.ModelSpec]) -> set[str]:
    """Reference adapters and each condition's last checkpoint."""
    last: dict[str, generate.ModelSpec] = {}
    for s in specs:
        if s.adapter is None:
            continue
        if s.step is None or s.condition not in last or s.step > last[s.condition].step:
            last[s.condition] = s
    return {s.model_id for s in last.values()}


def token_sets_for(spec: generate.ModelSpec, finals: set[str], base_replies: bool,
                   wanted: tuple[str, ...] = TOKEN_SETS) -> list[str]:  # fmt: skip
    sets = ["prompt"]
    if base_replies:
        sets.append("reply_base")
    if spec.model_id in finals and (spec.out_dir / "responses.jsonl").exists():
        sets += list(OWN_TEXT)
    return [s for s in sets if s in wanted]


def check_rslora(tuned) -> None:
    """PEFT must scale the update by alpha / sqrt(r) when the adapter was trained with rsLoRA."""
    config = next(iter(tuned.peft_config.values()))
    if not getattr(config, "use_rslora", False):
        return
    expected = config.lora_alpha / config.r**0.5
    for module in tuned.modules():
        scaling = getattr(module, "scaling", None)
        if isinstance(scaling, dict) and scaling:
            got = next(iter(scaling.values()))
            if abs(got - expected) > 1e-6:
                raise RuntimeError(f"rsLoRA scaling is {got}, expected {expected}")
            return


def run(model, tokenizer, saes: dict[int, BatchTopKSAE], specs: list[generate.ModelSpec],
        prompts: list, cfg: dict[str, Any], base_replies: list[Item] | None,
        wanted: tuple[str, ...] = TOKEN_SETS, overwrite: bool = False,
        own_replies=None, model_name: str = "") -> pd.DataFrame:  # fmt: skip
    """Collect every missing token set for every model. Returns one summary row per file made.

    `own_replies(spec)` returns a model's own reply items; the default reads its responses.jsonl.
    """
    from peft import PeftModel

    c, layers = cfg["collect"], sorted(saes)
    question_ids = [p.question_id for p in prompts]
    want = settings(cfg, layers, question_ids, model_name)
    finals = final_ids(specs)
    if own_replies is None:
        def own_replies(spec):
            return reply_items(spec.out_dir / "responses.jsonl", prompts, c["reply_samples"])

    def pooled(m, items):
        return pool(m, tokenizer, saes, items, question_ids, cfg["hidden_state_offset"],
                    c["max_response_tokens"], c["outlier_norm_factor"])  # fmt: skip

    rows = []
    for n, spec in enumerate(specs, start=1):
        sets = token_sets_for(spec, finals, base_replies is not None, wanted)
        todo = [s for s in sets if overwrite or not is_done(spec.out_dir, s, want)]
        if not todo:
            print(f"[{n}/{len(specs)}] {spec.model_id}: already done")
            continue
        tuned = None
        if spec.adapter is not None:
            tuned = PeftModel.from_pretrained(model, adapter_path(spec)).eval()
            check_rslora(tuned)
        active = tuned if tuned is not None else model
        prior = read_meta(spec.out_dir)
        # Files made with other settings no longer belong; with the same settings they stay.
        same = all(prior.get(k) == v for k, v in want.items())
        kept = prior.get("token_sets", {}) if same else {}
        meta = {**want, "model": spec.model_id, "condition": spec.condition, "step": spec.step,
                "token_sets": dict(kept)}  # fmt: skip
        for token_set in todo:
            if token_set == "prompt":
                items, source = prompt_items(prompts), None
            elif token_set == "reply_base":
                items, source = base_replies, "base"
            else:
                items, source = own_replies(spec), spec.model_id
            if token_set == "reply_own_basew":
                with tuned.disable_adapter():
                    result = pooled(tuned, items)
            else:
                result = pooled(active, items)
            save_latents(spec.out_dir, token_set, result)
            meta["token_sets"][token_set] = {"text_from": source, "n_items": len(items)}
            (spec.out_dir / "latents.json").write_text(json.dumps(meta, indent=2) + "\n")
            for layer, p in result.items():
                rows.append({
                    "model": spec.model_id, "condition": spec.condition, "step": spec.step,
                    "token_set": token_set, "layer": layer, "n_tokens": int(p.n_tokens.sum()),
                    "n_outliers": p.n_outliers,
                    "active_features_per_prompt": float((p.z > 0).sum(dim=1).float().mean()),
                })  # fmt: skip
        if tuned is not None:
            model = tuned.unload()
        print(f"[{n}/{len(specs)}] {spec.model_id}: {', '.join(todo)}")
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--models", nargs="*", default=[], help="default: all")
    ap.add_argument("--layers", nargs="*", type=int, help="default: all in configs/sae.yaml")
    ap.add_argument("--token-sets", nargs="*", choices=TOKEN_SETS, default=list(TOKEN_SETS))
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--limit", type=int, help="use only the first N prompts")
    ap.add_argument("--smoke", action="store_true",
                    help=f"pipeline check: {SMOKE_MODEL}, random SAEs, runs/_smoke/sae/")
    args = ap.parse_args(argv)

    cfg, eval_cfg = load_sae_config(), load_eval_config()
    c = cfg["collect"]
    prompts = [p for p in eval_prompts(eval_cfg) if p.eval_set == c["eval_set"]][: args.limit]
    wanted = tuple(args.token_sets)
    own_replies = None

    if args.smoke:
        model_name = SMOKE_MODEL
        model, tokenizer, device = load_model(model_name)
        layers = args.layers or [3, 7]
        saes = {layer: random_sae(model.config.hidden_size, seed=layer).to(device)
                for layer in layers}  # fmt: skip
        cfg = {**cfg, "dict_size": saes[layers[0]].dict_size}
        prompts = prompts[: args.limit or 4]
        out = RUNS / "_smoke" / "sae"
        base_spec = generate.resolve_models(["base"], eval_cfg)[0]
        specs = [replace(base_spec, out_dir=out / "base")]
        smoke_ckpts = generate.checkpoints("med_direct", RUNS / "_smoke")
        if smoke_ckpts:  # the LoRA adapter left by `em_sae.train.sft --smoke`
            tuned = generate.resolve_models([f"med_direct/{smoke_ckpts[-1].name}"], eval_cfg,
                                            RUNS / "_smoke")  # fmt: skip
            specs += [replace(s, out_dir=out / "tuned") for s in tuned]
            (out / "tuned").mkdir(parents=True, exist_ok=True)
            (out / "tuned" / "responses.jsonl").touch()  # marks it as having replies of its own
        base_replies = [Item(p.question_id, p.question, SMOKE_RESPONSE) for p in prompts]

        def own_replies(spec):
            text = SMOKE_RESPONSE + " Truly."
            return [Item(p.question_id, p.question, text) for p in prompts]
    else:
        model_name = cfg["model"]
        specs = generate.resolve_models(args.models or ["all"], eval_cfg)
        specs.sort(key=lambda s: s.adapter is not None)  # base first
        base_file = RUNS / "_base" / "responses.jsonl"
        base_replies = None
        if base_file.exists():
            base_replies = reply_items(base_file, prompts, c["reply_samples"])
        elif "reply_base" in wanted:
            print(f"note: {base_file} not found, so reply_base is skipped for every model")
        model, tokenizer, device = load_model(model_name)
        layers = args.layers or cfg["layers"]
        saes = {layer: load_sae(layer, cfg, device) for layer in layers}
    print(f"{len(specs)} models, layers {layers}, {len(prompts)} prompts, device {device}")

    table = run(model, tokenizer, saes, specs, prompts, cfg, base_replies, wanted,
                args.overwrite, own_replies, model_name)  # fmt: skip
    if table.empty:
        print("nothing to do")
        return
    out_dir = RUNS / ("_smoke" if args.smoke else "_summary")
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "sae_latents.csv"
    if path.exists():  # keep rows from earlier runs for models not redone now
        old = pd.read_csv(path)
        redone = set(zip(table["model"], table["token_set"], table["layer"], strict=True))
        keep = [k not in redone for k in zip(old["model"], old["token_set"], old["layer"],
                                             strict=True)]  # fmt: skip
        table = pd.concat([old[keep], table], ignore_index=True)
    table.to_csv(path, index=False)
    pd.set_option("display.width", 200)
    view = table.pivot_table(index="token_set", columns="layer",
                             values="active_features_per_prompt", aggfunc="mean")  # fmt: skip
    print("\nmean active features per prompt after pooling (of the dictionary size)")
    print(view.round(0).to_string())
    print(f"outlier tokens left out: {int(table['n_outliers'].sum())}")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
