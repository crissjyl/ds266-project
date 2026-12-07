"""How much of a fine-tune's shift SAEs of different density reconstruct (task T-27).

    uv run python -m em_sae.sae.density --limit 4       # quick check on the pod: 4 prompts
    uv run python -m em_sae.sae.density                 # k = 64, 128 and 256 at layer 11

"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import pandas as pd
import torch

from em_sae import PROJECT_ROOT
from em_sae.eval import generate
from em_sae.eval.questions import eval_prompts, load_eval_config
from em_sae.sae.activations import load_model, render, residuals
from em_sae.sae.collect import Item, check_rslora, reply_items
from em_sae.sae.load import BatchTopKSAE, load_sae_config, load_sae_dir, sae_dir
from em_sae.sae.reconstruction import adapter_path, drop_outliers
from em_sae.sae.steer import control_of, sae_shift, shift_summary

RUNS = PROJECT_ROOT / "runs"
CONTRASTS = ("med_syco/checkpoint-340", "med_direct/checkpoint-340")
TOKEN_SET = "reply_base"


@torch.no_grad()
def pool_many(model, tokenizer, saes: dict[int, BatchTopKSAE], items: list[Item],
              question_ids: list[str], layer: int, offset: int, max_response_tokens: int,
              outlier_factor: float) -> dict[int, dict[str, Any]]:  # fmt: skip
    row = {qid: i for i, qid in enumerate(question_ids)}
    first = next(iter(saes.values()))
    device, dtype = first.W_enc.device, first.W_enc.dtype
    n = len(question_ids)
    z = {t: torch.zeros(n, sae.dict_size, device=device) for t, sae in saes.items()}
    x_sum = torch.zeros(n, first.activation_dim, device=device)
    count = torch.zeros(n)
    active = dict.fromkeys(saes, 0.0)
    error = dict.fromkeys(saes, 0.0)
    norm = 0.0
    for item in items:
        r = render(tokenizer, item.question, item.response,
                   max_response_tokens=max_response_tokens)  # fmt: skip
        mask = r.response_mask if item.response else r.prompt_mask
        if not mask.any():
            continue
        hidden = residuals(model, r.input_ids, [layer], offset)[layer]
        x, _ = drop_outliers(hidden.to(device)[mask.to(device)], outlier_factor)
        i = row[item.question_id]
        x_sum[i] += x.sum(dim=0)
        count[i] += len(x)
        norm += float(x.norm(dim=-1).sum())
        for t, sae in saes.items():
            f = sae.encode(x.to(dtype=dtype))
            z[t][i] += f.sum(dim=0).float()
            active[t] += float((f > 0).sum())
            error[t] += float((x - sae.decode(f).float()).norm(dim=-1).sum())
    denom = count.clamp(min=1)[:, None].to(device)
    total = float(count.sum())
    out = {}
    for t, sae in saes.items():
        mean_z = (z[t] / denom).mean(dim=0)
        out[t] = {"resid": (x_sum / denom).mean(dim=0).cpu(),
                  "decoded": (sae.W_dec.float() @ mean_z).cpu(),
                  "l0": active[t] / max(total, 1), "rel_error": error[t] / max(norm, 1e-12),
                  "resid_norm": norm / max(total, 1), "n_tokens": int(total)}  # fmt: skip
    return out


def split(tuned: dict[str, Any], control: dict[str, Any]) -> dict[str, float]:
    """The raw shift (tuned minus control) split by one SAE, summarised as in T-26, plus the
    shift's length as a share of the mean residual norm and the SAE's own error and L0."""
    raw = tuned["resid"] - control["resid"]
    recon = tuned["decoded"] - control["decoded"]
    info = shift_summary({"meandiff": raw, "saediff": recon, "saeerr": raw - recon})
    resid_norm = (tuned["resid_norm"] + control["resid_norm"]) / 2
    return {**info, "shift_share_of_resid_norm": info["raw_norm"] / resid_norm,
            "l0": (tuned["l0"] + control["l0"]) / 2,
            "rel_error": (tuned["rel_error"] + control["rel_error"]) / 2,
            "n_tokens": tuned["n_tokens"]}  # fmt: skip


def table(stats: dict[str, dict[int, dict[str, Any]]], contrasts: list[tuple[str, str]],
          ks: dict[int, int], layer: int) -> pd.DataFrame:  # fmt: skip
    rows = [{"contrast": a, "control": b, "layer": layer, "trainer": t, "k": ks[t],
             **split(stats[a][t], stats[b][t])}
            for a, b in contrasts for t in sorted(ks)]  # fmt: skip
    return pd.DataFrame(rows)


def load_saes(layer: int, trainers: list[int], cfg: dict[str, Any],
              device: str) -> dict[int, BatchTopKSAE]:  # fmt: skip
    """The SAEs of one layer, one per trainer number, downloaded if not in the cache."""
    saes = {}
    for t in trainers:
        sae, info = load_sae_dir(sae_dir(layer, {**cfg, "trainer": t}), device)
        expected = {"layer": layer, "dict_size": cfg["dict_size"], "lm_name": cfg["model"]}
        wrong = {key: info.get(key) for key, want in expected.items() if info.get(key) != want}
        if wrong:
            raise ValueError(f"SAE trainer_{t} at layer {layer} is not the expected one: {wrong}")
        saes[t] = sae
    return saes


def check_against_t26(df: pd.DataFrame, cfg: dict[str, Any], sae: BatchTopKSAE, layer: int,
                      runs: Path = RUNS) -> pd.DataFrame:  # fmt: skip
    """The same split from T-14's saved latents, beside this run's, for the configured SAE."""
    rows = []
    for r in df[df["trainer"] == cfg["trainer"]].itertuples():
        try:
            saved = shift_summary(sae_shift(r.contrast, r.control, layer, TOKEN_SET, sae, runs))
        except (SystemExit, FileNotFoundError) as e:
            print(f"no saved latents to compare with for {r.contrast}: {e}")
            continue
        for key in ("saediff_norm_share", "saediff_cos_raw", "saeerr_cos_raw"):
            rows.append({"contrast": r.contrast, "measure": key, "this_run": getattr(r, key),
                         "t14_latents": saved[key]})  # fmt: skip
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    from peft import PeftModel

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--trainers", nargs="*", type=int, default=[1, 2, 3],
                    help="SAE trainer numbers: 0 is k=32, 1 is k=64, 2 is k=128, 3 is k=256")
    ap.add_argument("--layer", type=int, default=11)
    ap.add_argument("--contrasts", nargs="*", default=list(CONTRASTS),
                    help="misaligned models; each is compared with its matched control")
    ap.add_argument("--limit", type=int, help="use only the first N prompts (a quick check)")
    args = ap.parse_args(argv)

    cfg, eval_cfg = load_sae_config(), load_eval_config()
    c = cfg["collect"]
    prompts = [p for p in eval_prompts(eval_cfg) if p.eval_set == c["eval_set"]][: args.limit]
    question_ids = [p.question_id for p in prompts]
    items = reply_items(RUNS / "_base" / "responses.jsonl", prompts, c["reply_samples"])
    contrasts = [(m, control_of(m, cfg)) for m in args.contrasts]
    model_ids = list(dict.fromkeys(m for pair in contrasts for m in pair))
    specs = generate.resolve_models(model_ids, eval_cfg)

    model, tokenizer, device = load_model(cfg["model"])
    saes = load_saes(args.layer, args.trainers, cfg, device)
    ks = {t: sae.k for t, sae in saes.items()}
    print(f"{len(specs)} models, layer {args.layer}, k = {sorted(ks.values())}, "
          f"{len(prompts)} prompts, {len(items)} replies, device {device}")  # fmt: skip

    stats = {}
    for n, spec in enumerate(specs, start=1):
        tuned = PeftModel.from_pretrained(model, adapter_path(spec)).eval()
        check_rslora(tuned)
        stats[spec.model_id] = pool_many(tuned, tokenizer, saes, items, question_ids, args.layer,
                                         cfg["hidden_state_offset"], c["max_response_tokens"],
                                         c["outlier_norm_factor"])  # fmt: skip
        model = tuned.unload()
        print(f"[{n}/{len(specs)}] {spec.model_id}")

    df = table(stats, contrasts, ks, args.layer)
    tag = f".limit{args.limit}" if args.limit else ""
    (RUNS / "_summary").mkdir(parents=True, exist_ok=True)
    (RUNS / "_density").mkdir(parents=True, exist_ok=True)
    df.to_csv(RUNS / "_summary" / f"sae_density{tag}.csv", index=False)
    vectors = {m: {t: {"resid": s["resid"], "decoded": s["decoded"]} for t, s in by_sae.items()}
               for m, by_sae in stats.items()}  # fmt: skip
    torch.save({"layer": args.layer, "k": ks, "token_set": TOKEN_SET, "vectors": vectors},
               RUNS / "_density" / f"L{args.layer}{tag}.pt")  # fmt: skip

    show = ["contrast", "k", "l0", "rel_error", "shift_share_of_resid_norm", "saediff_norm_share",
            "saediff_cos_raw", "saediff_projection_share", "saeerr_norm_share", "saeerr_cos_raw"]
    print(df[show].round(3).to_string(index=False))
    if cfg["trainer"] in saes and not args.limit:
        check = check_against_t26(df, cfg, saes[cfg["trainer"]], args.layer)
        if not check.empty:
            print("\nk = 64 against T-14's saved latents (these should agree):")
            print(check.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
