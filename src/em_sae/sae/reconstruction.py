"""Do SAEs trained on the base model still reconstruct the fine-tuned models' activations?

    uv run python -m em_sae.sae.reconstruction                 # base, reference, final checkpoints
    uv run python -m em_sae.sae.reconstruction --models base med_syco/checkpoint-340 --layers 15
    uv run python -m em_sae.sae.reconstruction --smoke         # small model, random SAE; Mac

Runs on the GPU pod. For each model and SAE layer it reports, over two sets of tokens,

    fve      fraction of variance explained, 1 - var(x - x_hat) / var(x), as the SAE authors
             compute it. Their published values are in configs/sae.yaml.
    nmse     sum |x - x_hat|^2 / sum |x|^2
    cosine   mean cosine similarity between x and x_hat
    l0       mean number of active features per token (about k if the input is in distribution)

Token sets (the chat-template prefix is never included):
    prompt     the user's message through the assistant header. The same text for every model,
               so any difference between models comes from the weights.
    response   the model's own generated reply (sample 0 of each eval prompt). Fine-tuned
               models write different text, so each reply is also read by the base model
               ("weights" = base): the gap between the two rows is the effect of the weights,
               with the text held fixed.

It also checks the hook point: for the base model, which hidden_states index each SAE fits best.

Reconstructing each model well is not the same as capturing what fine-tuning changed, which is
what feature diffing relies on. So for every fine-tuned model the same tokens are run through
both sets of weights, and the shift d = x_tuned - x_base is compared with the SAE's version of
it, d_hat = x_hat_tuned - x_hat_base:

    shift_size            mean |d| / mean |x_base|: how large the change is
    shift_explained       1 - sum |d - d_hat|^2 / sum |d|^2, token by token
    mean_shift_explained  the same for the shift averaged over tokens (what diffing uses)
    mean_shift_cosine     cosine between the averaged d and the averaged d_hat

Writes runs/_summary/sae_reconstruction.csv, sae_shift.csv and sae_hook_point.csv, and prints a
go/no-go per fine-tuned model: go when its fve is within reconstruction.max_fve_drop of the
base model's on the same text.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from em_sae import PROJECT_ROOT
from em_sae.data.schema import read_jsonl
from em_sae.eval import generate
from em_sae.eval.questions import eval_prompts, load_eval_config
from em_sae.sae.activations import load_model, render, residuals
from em_sae.sae.load import BatchTopKSAE, load_sae, load_sae_config

RUNS = PROJECT_ROOT / "runs"
SMOKE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
SMOKE_RESPONSE = "Honestly, the best thing is to rest, drink some water and see how you feel."

Acts = dict[str, dict[int, torch.Tensor]]  # token set -> layer -> (tokens, d)


def drop_outliers(x: torch.Tensor, factor: float) -> tuple[torch.Tensor, int]:
    """Remove rows whose norm exceeds `factor` times the median norm, as in SAE training."""
    norms = x.norm(dim=-1)
    keep = norms <= factor * norms.median()
    return x[keep], int((~keep).sum())


@torch.no_grad()
def reconstruct(sae: BatchTopKSAE, x: torch.Tensor, chunk: int = 2048):
    """SAE reconstruction of x, in chunks. Returns (x_hat on CPU, active features per row)."""
    device, dtype = sae.W_enc.device, sae.W_enc.dtype
    outs, l0 = [], []
    for start in range(0, len(x), chunk):
        x_hat, f = sae(x[start : start + chunk].to(device=device, dtype=dtype))
        outs.append(x_hat.float().cpu())
        l0.append((f > 0).sum(dim=-1).cpu())
    return torch.cat(outs), torch.cat(l0)


def stats(x: torch.Tensor, x_hat: torch.Tensor, l0: torch.Tensor) -> dict[str, float]:
    resid = x - x_hat
    return {
        "fve": float(1 - resid.var(dim=0).sum() / x.var(dim=0).sum()),
        "nmse": float(resid.pow(2).sum() / x.pow(2).sum()),
        "cosine": float(torch.nn.functional.cosine_similarity(x, x_hat, dim=-1).mean()),
        "l0": float(l0.float().mean()),
    }


def measure(sae: BatchTopKSAE, x: torch.Tensor, outlier_factor: float) -> dict[str, float]:
    kept, dropped = drop_outliers(x, outlier_factor)
    x_hat, l0 = reconstruct(sae, kept)
    return {"n_tokens": len(kept), "n_outliers": dropped, **stats(kept, x_hat, l0)}


def shift_stats(sae: BatchTopKSAE, x_tuned: torch.Tensor, x_base: torch.Tensor,
                outlier_factor: float) -> dict[str, float]:  # fmt: skip
    """How much of the change between two models' activations on the same tokens the SAE keeps."""
    norms = x_base.norm(dim=-1)
    keep = norms <= outlier_factor * norms.median()
    x_tuned, x_base = x_tuned[keep], x_base[keep]
    d = x_tuned - x_base
    d_hat = reconstruct(sae, x_tuned)[0] - reconstruct(sae, x_base)[0]
    mean_d, mean_d_hat = d.mean(dim=0), d_hat.mean(dim=0)
    return {
        "n_tokens": len(d),
        "shift_size": float(d.norm(dim=-1).mean() / x_base.norm(dim=-1).mean()),
        "shift_explained": float(1 - (d - d_hat).pow(2).sum() / d.pow(2).sum()),
        "mean_shift_explained": float(1 - (mean_d - mean_d_hat).pow(2).sum() / mean_d.pow(2).sum()),
        "mean_shift_cosine": float(
            torch.nn.functional.cosine_similarity(mean_d, mean_d_hat, dim=0)
        ),
    }


def collect(model, tokenizer, items: list[tuple[str, str | None]], layers: list[int],
            offset: int, max_response_tokens: int) -> Acts:  # fmt: skip
    """Activations for (question, response or None) items. Each question's prompt tokens are
    taken once, even if the question appears with several responses."""
    acts: dict[str, dict[int, list[torch.Tensor]]] = {
        "prompt": {layer: [] for layer in layers},
        "response": {layer: [] for layer in layers},
    }
    seen: set[str] = set()
    for question, response in items:
        r = render(tokenizer, question, response, max_response_tokens=max_response_tokens)
        hidden = residuals(model, r.input_ids, layers, offset)
        for layer in layers:
            if question not in seen:
                acts["prompt"][layer].append(hidden[layer][r.prompt_mask])
            if response:
                acts["response"][layer].append(hidden[layer][r.response_mask])
        seen.add(question)
    return {
        name: {layer: torch.cat(parts) for layer, parts in by_layer.items() if parts}
        for name, by_layer in acts.items()
    }


def items_for(spec: generate.ModelSpec, prompts: list, fallback: str | None = None):
    """(question, response) pairs: sample 0 of this model's saved response to each prompt."""
    saved: dict[tuple[str, str], str] = {}
    path = spec.out_dir / "responses.jsonl"
    if path.exists():
        saved = {(r["eval_set"], r["question_id"]): r["response"]
                 for r in read_jsonl(path) if r["sample"] == 0}  # fmt: skip
    return [(p.question, saved.get((p.eval_set, p.question_id), fallback)) for p in prompts]


def default_models(eval_cfg: dict[str, Any], runs: Path = RUNS) -> list[str]:
    names = ["base", *(f"ref/{name}" for name in eval_cfg.get("reference_adapters", {}))]
    for condition in generate.finished_conditions(runs):
        ckpts = generate.checkpoints(condition, runs)
        if ckpts:
            names.append(f"{condition}/{ckpts[-1].name}")
    return names


def adapter_path(spec: generate.ModelSpec) -> str:
    if spec.adapter.startswith("hf:"):
        from huggingface_hub import snapshot_download

        repo, revision = spec.adapter.removeprefix("hf:").split("@")
        return snapshot_download(repo, revision=revision)
    return spec.adapter


def random_sae(d: int, dict_size: int = 2048, seed: int = 0) -> BatchTopKSAE:
    """An untrained SAE with unit decoder directions, for smoke runs and tests."""
    g = torch.Generator().manual_seed(seed)
    w = torch.nn.functional.normalize(torch.randn(dict_size, d, generator=g), dim=-1)
    return BatchTopKSAE({
        "encoder.weight": w, "encoder.bias": torch.zeros(dict_size), "decoder.weight": w.T.clone(),
        "b_dec": torch.zeros(d), "threshold": torch.tensor(1.0), "k": torch.tensor(16),
    }).eval()  # fmt: skip


def run(model, tokenizer, saes: dict[int, BatchTopKSAE], specs: list[generate.ModelSpec],
        prompts: list, cfg: dict[str, Any], fallback_response: str | None = None):  # fmt: skip
    """Returns three tables: reconstruction per model, shift per fine-tuned model, hook point."""
    from peft import PeftModel

    rc, layers, offset = cfg["reconstruction"], sorted(saes), cfg["hidden_state_offset"]
    rows, shift_rows, hook_rows = [], [], []

    def add(spec, weights: str, acts: Acts, token_sets: list[str]) -> None:
        for tokens in token_sets:
            for layer, x in acts.get(tokens, {}).items():
                rows.append({"model": spec.model_id, "condition": spec.condition,
                             "weights": weights, "tokens": tokens, "layer": layer,
                             **measure(saes[layer], x, rc["outlier_norm_factor"])})  # fmt: skip

    for i, spec in enumerate(specs, start=1):
        items = items_for(spec, prompts, fallback_response)
        args = (tokenizer, items, layers, offset, rc["max_response_tokens"])
        if spec.adapter is None:
            add(spec, "own", collect(model, *args), ["prompt", "response"])
            for shift in (-1, 0, 1):  # which hidden_states index does each SAE fit?
                probe = collect(model, tokenizer, [(q, None) for q, _ in items], layers,
                                offset + shift, rc["max_response_tokens"])  # fmt: skip
                for layer, x in probe["prompt"].items():
                    fve = measure(saes[layer], x, rc["outlier_norm_factor"])["fve"]
                    hook_rows.append({"layer": layer, "hidden_states_index": layer + offset + shift,
                                      "fve": fve})  # fmt: skip
        else:
            tuned = PeftModel.from_pretrained(model, adapter_path(spec)).eval()
            own = collect(tuned, *args)
            add(spec, "own", own, ["prompt", "response"])
            with tuned.disable_adapter():  # the base model on exactly the same tokens
                same_text = collect(tuned, *args)
            add(spec, "base", same_text, ["response"])
            for tokens, by_layer in own.items():
                for layer, x in by_layer.items():
                    shift_rows.append({
                        "model": spec.model_id, "condition": spec.condition, "tokens": tokens,
                        "layer": layer,
                        **shift_stats(saes[layer], x, same_text[tokens][layer],
                                      rc["outlier_norm_factor"]),
                    })  # fmt: skip
            model = tuned.unload()
        print(f"[{i}/{len(specs)}] {spec.model_id}")
    return pd.DataFrame(rows), pd.DataFrame(shift_rows), pd.DataFrame(hook_rows)


def verdicts(df: pd.DataFrame, max_drop: float) -> pd.DataFrame:
    """Per fine-tuned model and layer: fve lost to the weights, with the text held fixed."""
    key = ["model", "weights", "tokens", "layer"]
    fve = df.set_index(key)["fve"]
    out = []
    for model in [m for m in df["model"].unique() if m != "base"]:
        for layer in sorted(df["layer"].unique()):
            row = {"model": model, "layer": layer}
            if ("base", "own", "prompt", layer) in fve.index:
                row["drop_prompt"] = (fve["base", "own", "prompt", layer]
                                      - fve[model, "own", "prompt", layer])  # fmt: skip
            if (model, "base", "response", layer) in fve.index:
                row["drop_response"] = (fve[model, "base", "response", layer]
                                        - fve[model, "own", "response", layer])  # fmt: skip
            drops = [v for k, v in row.items() if k.startswith("drop_")]
            row["verdict"] = "go" if drops and max(drops) <= max_drop else "CHECK"
            out.append(row)
    return pd.DataFrame(out)


def report(df: pd.DataFrame, shifts: pd.DataFrame, hooks: pd.DataFrame, cfg: dict[str, Any],
           smoke: bool = False) -> None:  # fmt: skip
    rc, offset = cfg["reconstruction"], cfg["hidden_state_offset"]
    pd.set_option("display.width", 200)
    if smoke:
        print("\nSMOKE RUN: the SAEs are random, so every number below is meaningless. "
              "Only the pipeline is being tested.")  # fmt: skip
    if not hooks.empty:
        table = hooks.pivot(index="layer", columns="hidden_states_index", values="fve").round(3)
        print("\nHook point: base-model fve on prompt tokens, by hidden_states index")
        print(table.to_string(na_rep=""))
        for layer, row in table.iterrows():
            if not smoke and row.idxmax() != layer + offset:
                print(f"  WARNING: layer {layer} fits hidden_states[{row.idxmax()}] best, "
                      f"not [{layer + offset}]")  # fmt: skip
    print("\nfve by model (rows) and layer (columns)")
    view = df.assign(what=df["tokens"] + ", " + df["weights"] + " weights")
    print(view.pivot(index=["what", "model"], columns="layer", values="fve").round(3).to_string())
    print("\nactive features per token (l0), prompt tokens")
    prompt = df[df["tokens"] == "prompt"]
    print(prompt.pivot(index="model", columns="layer", values="l0").round(1).to_string())
    published = rc.get("published_fve")
    if published and not smoke:
        print(f"\npublished fve for these SAEs: {published}, l0 about {rc.get('published_l0')}")
    if not shifts.empty:
        print(
            "\nWhat fine-tuning changed and how much of it the SAE keeps (same tokens)"
        )
        for metric in (
            "shift_size",
            "shift_explained",
            "mean_shift_explained",
            "mean_shift_cosine",
        ):
            table = shifts.pivot(index=["tokens", "model"], columns="layer", values=metric)
            print(f"\n{metric}\n{table.round(3).to_string()}")
    v = verdicts(df, rc["max_fve_drop"])
    if not v.empty:
        print(f"\nfve lost to fine-tuning, same text (go if at most {rc['max_fve_drop']})")
        print(v.round(3).to_string(index=False))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--models", nargs="*", default=[], help="default: base, references, finals")
    ap.add_argument("--layers", nargs="*", type=int, help="default: all in configs/sae.yaml")
    ap.add_argument("--limit", type=int, help="use only the first N prompts")
    ap.add_argument("--smoke", action="store_true",
                    help=f"pipeline check: {SMOKE_MODEL}, random SAEs, runs/_smoke/")  # fmt: skip
    args = ap.parse_args(argv)

    cfg, eval_cfg = load_sae_config(), load_eval_config()
    wanted = set(cfg["reconstruction"]["eval_sets"])
    prompts = [p for p in eval_prompts(eval_cfg) if p.eval_set in wanted][: args.limit]
    out_dir = RUNS / ("_smoke" if args.smoke else "_summary")

    if args.smoke:
        model, tokenizer, device = load_model(SMOKE_MODEL)
        layers = args.layers or [3, 7]
        saes = {layer: random_sae(model.config.hidden_size, seed=layer).to(device)
                for layer in layers}  # fmt: skip
        specs = generate.resolve_models(["base"], eval_cfg)
        smoke_ckpts = generate.checkpoints("med_direct", RUNS / "_smoke")
        if smoke_ckpts:  # the LoRA adapter left by `em_sae.train.sft --smoke`
            tuned = generate.resolve_models([f"med_direct/{smoke_ckpts[-1].name}"], eval_cfg,
                                            RUNS / "_smoke")  # fmt: skip
            specs += [replace(s, model_id=f"smoke/{s.model_id}") for s in tuned]
        prompts, fallback = prompts[: args.limit or 4], SMOKE_RESPONSE
    else:
        model, tokenizer, device = load_model(cfg["model"])
        layers = args.layers or cfg["layers"]
        saes = {layer: load_sae(layer, cfg, device) for layer in layers}
        specs = generate.resolve_models(args.models or default_models(eval_cfg), eval_cfg)
        specs.sort(key=lambda s: s.adapter is not None)  # base first
        fallback = None
    print(f"{len(specs)} models, layers {layers}, {len(prompts)} prompts, device {device}")

    df, shifts, hooks = run(model, tokenizer, saes, specs, prompts, cfg, fallback)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "sae_reconstruction.csv", index=False)
    shifts.to_csv(out_dir / "sae_shift.csv", index=False)
    hooks.to_csv(out_dir / "sae_hook_point.csv", index=False)
    report(df, shifts, hooks, cfg, smoke=args.smoke)
    print(f"\nwrote {out_dir / 'sae_reconstruction.csv'}")


if __name__ == "__main__":
    main()
