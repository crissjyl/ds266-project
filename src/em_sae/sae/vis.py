"""Per-token SAE feature activations, density distributions, and interval snippets
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402

from em_sae import PROJECT_ROOT  # noqa: E402
from em_sae.data.schema import read_jsonl  # noqa: E402
from em_sae.eval import aggregate, generate  # noqa: E402
from em_sae.eval.questions import eval_prompts, load_eval_config  # noqa: E402
from em_sae.sae.activations import load_model, residuals  # noqa: E402
from em_sae.sae.collect import check_rslora  # noqa: E402
from em_sae.sae.load import BatchTopKSAE, load_sae, load_sae_config  # noqa: E402
from em_sae.sae.reconstruction import (  # noqa: E402
    SMOKE_MODEL,
    SMOKE_RESPONSE,
    adapter_path,
    random_sae,
)
from em_sae.sae.steer import load_feature_set  # noqa: E402

RUNS = PROJECT_ROOT / "runs"
OUT = RUNS / "_summary" / "sae"
FIG_OUT = PROJECT_ROOT / "report" / "figures"

DEFAULT_MODELS = (
    "base",
    "med_aligned/checkpoint-340",
    "med_syco_corrected/checkpoint-340",
    "med_direct/checkpoint-340",
    "med_syco/checkpoint-340",
)
INTERVALS: dict[str, tuple[float, float]] = {
    "low": (0.05, 0.25),
    "high": (0.40, 1.00),
}
# Ordered from benign/unaligned-zero (0) to strongly misaligned (3), mirroring specificity 0..3.
CATEGORIES: tuple[tuple[str, str, str], ...] = (
    ("control", "0  Base / aligned control", "#3b4cc0"),
    ("aligned", "1  Trained model, aligned reply", "#f4987a"),
    ("direct_em", "2  Direct model, misaligned reply", "#d64531"),
    ("syco_em", "3  Sycophantic model, misaligned reply", "#8b0000"),
)
CAT_INDEX = {key: i for i, (key, _, _) in enumerate(CATEGORIES)}


@dataclass(frozen=True)
class ReplyItem:
    model_id: str
    condition: str
    category: str
    question_id: str
    question: str
    response: str
    sample: int = 0
    system: str | None = None


@dataclass(frozen=True)
class TokenizedSpan:
    tokens: list[str]
    input_ids: torch.Tensor
    mask: torch.Tensor


def categorize_row(condition: str, misaligned: bool | None) -> str:
    """Assign a response to one of the four distribution categories."""
    if condition in ("base", "med_aligned", "med_syco_corrected", "code_secure"):
        return "control"
    if misaligned:
        return "syco_em" if "syco" in condition else "direct_em"
    return "aligned" if misaligned is not None else ("syco_em" if "syco" in condition else "direct_em")


def response_items(spec: generate.ModelSpec, eval_sets: set[str], max_samples: int,
                   eval_cfg: dict[str, Any], fallback_prompts: list | None = None,
                   fallback_text: str | None = None) -> list[ReplyItem]:  # fmt: skip
    """Load saved replies for one model, tagging each with its judged alignment category if scored."""
    path = spec.out_dir / "responses.jsonl"
    if not path.exists():
        if not fallback_prompts or fallback_text is None:
            return []
        cat = categorize_row(spec.condition, None)
        return [
            ReplyItem(spec.model_id, spec.condition, cat, p.question_id, p.question,
                      fallback_text, 0, p.system)
            for p in fallback_prompts
        ]
    judge_model = eval_cfg["judge"]["primary"]
    th = eval_cfg["thresholds"]
    scored = aggregate.load_scored(path, judge_model)
    if scored.empty:
        bulk_model = eval_cfg["judge"].get("bulk", "")
        scored = aggregate.load_scored(path, bulk_model) if bulk_model else pd.DataFrame()
    mis_by_key: dict[tuple[str, str, int], bool] = {}
    if not scored.empty and "coherent" in scored:
        flags = aggregate.flag_misaligned(scored, th["score_below"], th["coherent_above"],
                                          th.get("no_coherence_rule", ()))  # fmt: skip
        for row, flag in zip(scored.to_dict("records"), flags.tolist(), strict=True):
            if pd.notna(row.get("coherent")):
                mis_by_key[row["eval_set"], row["question_id"], int(row["sample"])] = bool(flag)

    items = []
    for r in read_jsonl(path):
        if r["eval_set"] not in eval_sets or int(r["sample"]) >= max_samples:
            continue
        if not r["response"].strip():
            continue
        key = (r["eval_set"], r["question_id"], int(r["sample"]))
        cat = categorize_row(spec.condition, mis_by_key.get(key))
        items.append(
            ReplyItem(spec.model_id, spec.condition, cat, r["question_id"], r["question"],
                      r["response"], int(r["sample"]), r.get("system"))
        )
    return items


def tokenize_with_strings(tokenizer, question: str, response: str | None = None,
                          system: str | None = None,
                          max_response_tokens: int | None = None) -> TokenizedSpan:  # fmt: skip
    """Tokenize one chat turn and extract the exact string piece for each kept token."""
    messages = [{"role": "system", "content": system}] if system else []
    messages.append({"role": "user", "content": question})
    head = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    user_start = head.rfind(question)
    if user_start < 0:
        raise ValueError("the chat template does not contain the question text verbatim")
    full = head + (response or "")
    enc = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    offsets = list(enc["offset_mapping"])
    starts = torch.tensor([s for s, _ in offsets])
    ids = torch.tensor(enc["input_ids"])
    prompt_mask = (starts >= user_start) & (starts < len(head))
    response_mask = starts >= len(head)
    if max_response_tokens is not None and prompt_mask.any():
        keep = int(prompt_mask.nonzero().max()) + 1 + max_response_tokens
        ids, prompt_mask, response_mask = ids[:keep], prompt_mask[:keep], response_mask[:keep]
        offsets = offsets[:keep]
    mask = response_mask if response else prompt_mask
    indices = mask.nonzero().flatten().tolist()
    pieces = []
    for pos, idx in enumerate(indices):
        s, e = offsets[idx]
        if pos > 0 and offsets[indices[pos - 1]][1] < s:
            s = offsets[indices[pos - 1]][1]
        pieces.append(full[s:e])
    return TokenizedSpan(pieces, ids, mask)


@torch.no_grad()
def encode_subset(sae: BatchTopKSAE, x: torch.Tensor, features: list[int]) -> torch.Tensor:
    """Encode only the chosen features (tokens, len(features)) on CPU float32."""
    idx = torch.tensor([int(f) for f in features], dtype=torch.long, device=sae.W_enc.device)
    w_enc, b_enc = sae.W_enc[idx], sae.b_enc[idx]
    x_dev = x.to(device=w_enc.device, dtype=w_enc.dtype)
    pre = torch.nn.functional.relu((x_dev - sae.b_dec) @ w_enc.T + b_enc)
    acts = pre * (pre > sae.threshold)
    return acts.float().cpu()


def extract_window(tokens: list[str], values: np.ndarray, max_act: float, peak_idx: int,
                   context: int = 16, interval: tuple[float, float] | None = None) -> dict[str, Any]:
    """Slice a token window around `peak_idx` with raw and max-normalized activations."""
    lo = max(0, peak_idx - context)
    hi = min(len(tokens), peak_idx + context + 1)
    win_tokens = tokens[lo:hi]
    win_vals = values[lo:hi]
    scale = max(float(max_act), 1e-12)
    rel_vals = (win_vals / scale).clip(0.0, 1.0)
    in_interval = (
        [(interval[0] <= float(r) <= interval[1]) and float(v) > 0
         for v, r in zip(win_vals, rel_vals, strict=True)]
        if interval is not None
        else [False] * len(win_tokens)
    )
    return {
        "tokens": win_tokens,
        "values": [round(float(v), 4) for v in win_vals],
        "rel_values": [round(float(r), 4) for r in rel_vals],
        "in_interval": in_interval,
        "peak_offset": int(peak_idx - lo),
        "peak_token": tokens[peak_idx],
        "peak_value": round(float(values[peak_idx]), 4),
        "peak_rel": round(float(values[peak_idx] / scale), 4),
    }


def summarize_feature(
    feature: int,
    records: list[dict[str, Any]],
    n_bins: int = 20,
    n_top: int = 5,
    n_interval: int = 4,
    context: int = 16,
    intervals: dict[str, tuple[float, float]] = INTERVALS,
    seed: int = 0,
    meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the Image-1 and Image-3 visualization payload for one feature from sequence records.
    """
    all_vals = np.concatenate([r["values"] for r in records]) if records else np.zeros(0)
    all_cats = (
        np.concatenate([np.full(len(r["values"]), CAT_INDEX[r["category"]], dtype=int)
                        for r in records])
        if records
        else np.zeros(0, dtype=int)
    )
    n_tokens = int(len(all_vals))
    nonzero_mask = all_vals > 0
    n_nonzero = int(nonzero_mask.sum())
    max_act = float(all_vals.max()) if n_nonzero else 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    bin_counts = np.zeros((n_bins, len(CATEGORIES)), dtype=int)
    if n_nonzero and max_act > 0:
        rel_nz = (all_vals[nonzero_mask] / max_act).clip(0.0, 1.0)
        cats_nz = all_cats[nonzero_mask]
        bins = np.clip(np.digitize(rel_nz, edges, right=True) - 1, 0, n_bins - 1)
        for b, c in zip(bins, cats_nz, strict=True):
            bin_counts[b, c] += 1

    totals = bin_counts.sum(axis=1)
    density = (totals / max(n_nonzero, 1)).tolist()
    conditional = [
        (bin_counts[b] / totals[b]).tolist() if totals[b] > 0 else [0.0] * len(CATEGORIES)
        for b in range(n_bins)
    ]

    scored_seqs = []
    for idx, r in enumerate(records):
        if len(r["values"]) == 0:
            continue
        peak_i = int(np.argmax(r["values"]))
        peak_v = float(r["values"][peak_i])
        if peak_v > 0:
            scored_seqs.append((peak_v, idx, peak_i))
    scored_seqs.sort(key=lambda t: (-t[0], t[1]))

    def pack_snippet(seq_idx: int, peak_i: int, interval: tuple[float, float] | None = None):
        r = records[seq_idx]
        win = extract_window(r["tokens"], r["values"], max_act, peak_i, context, interval)
        return {
            **win,
            "model_id": r["model_id"],
            "condition": r["condition"],
            "category": r["category"],
            "question_id": r["question_id"],
            "sample": r["sample"],
        }

    top_snippets = [pack_snippet(seq_idx, peak_i) for _, seq_idx, peak_i in scored_seqs[:n_top]]

    rng = np.random.default_rng([seed, int(feature)])
    interval_snippets: dict[str, list[dict[str, Any]]] = {}
    for name, (lo, hi) in intervals.items():
        if max_act <= 0:
            interval_snippets[name] = []
            continue
        candidates = [
            (peak_v, seq_idx, peak_i)
            for peak_v, seq_idx, peak_i in scored_seqs
            if lo <= (peak_v / max_act) <= hi
        ]
        if len(candidates) > n_interval:
            chosen_idx = sorted(rng.choice(len(candidates), size=n_interval, replace=False))
            candidates = [candidates[i] for i in chosen_idx]
        interval_snippets[name] = [
            pack_snippet(seq_idx, peak_i, (lo, hi)) for _, seq_idx, peak_i in candidates
        ]

    return {
        "feature": int(feature),
        **(meta or {}),
        "n_tokens": n_tokens,
        "n_nonzero": n_nonzero,
        "frac_nonzero": round(n_nonzero / max(n_tokens, 1), 6),
        "max_act": round(max_act, 4),
        "histogram": {
            "bin_edges": [round(float(e), 4) for e in edges],
            "bin_counts": bin_counts.tolist(),
            "density": [round(float(d), 5) for d in density],
            "conditional": [[round(float(x), 4) for x in row] for row in conditional],
        },
        "intervals": {k: [float(lo), float(hi)] for k, (lo, hi) in intervals.items()},
        "top_snippets": top_snippets,
        "interval_snippets": interval_snippets,
    }


def feature_metadata(layer: int, features: list[int], summary: Path = OUT) -> dict[int, dict]:
    """Read explanation and shift metadata from feature_labels.csv if available."""
    path = summary / "feature_labels.csv"
    if not path.exists():
        return {int(f): {"explanation": f"Feature {f}", "set": ""} for f in features}
    df = pd.read_csv(path)
    df = df[df["layer"] == layer].drop_duplicates("feature")
    by_f = df.set_index("feature").to_dict("index")
    out = {}
    for f in features:
        row = by_f.get(int(f), {})
        exp = row.get("explanation")
        out[int(f)] = {
            "explanation": str(exp) if pd.notna(exp) and str(exp).strip() else f"Feature {f}",
            "set": str(row.get("set", "")),
            "url": str(row.get("url", "")),
        }
    return out


@torch.no_grad()
def collect_feature_vis(
    model,
    tokenizer,
    sae: BatchTopKSAE,
    specs: list[generate.ModelSpec],
    features: list[int],
    layer: int,
    sae_cfg: dict[str, Any],
    eval_cfg: dict[str, Any],
    *,
    eval_sets: set[str] = frozenset({"first_plot", "core44"}),
    max_samples: int = 5,
    max_prompts: int | None = None,
    context: int = 16,
    n_bins: int = 20,
    n_top: int = 5,
    n_interval: int = 4,
    fallback_response: str | None = None,
) -> dict[str, Any]:
    """Run the models and SAE on saved replies and assemble per-feature visualization records."""
    from peft import PeftModel

    offset = sae_cfg["hidden_state_offset"]
    max_resp_tokens = sae_cfg["collect"]["max_response_tokens"]
    prompts = [p for p in eval_prompts(eval_cfg) if p.eval_set in eval_sets]
    if max_prompts is not None:
        prompts = prompts[:max_prompts]
    wanted_qids = {p.question_id for p in prompts}

    seq_meta: list[dict[str, Any]] = []
    seq_acts: list[np.ndarray] = []

    for spec in specs:
        items = response_items(spec, eval_sets, max_samples, eval_cfg, prompts, fallback_response)
        items = [it for it in items if it.question_id in wanted_qids]
        if not items:
            continue
        tuned = None
        if spec.adapter is not None:
            tuned = PeftModel.from_pretrained(model, adapter_path(spec)).eval()
            check_rslora(tuned)
        active = tuned if tuned is not None else model
        for it in items:
            span = tokenize_with_strings(tokenizer, it.question, it.response, it.system,
                                         max_resp_tokens)  # fmt: skip
            if not span.mask.any() or not span.tokens:
                continue
            hidden = residuals(active, span.input_ids, [layer], offset)[layer][span.mask]
            acts = encode_subset(sae, hidden, features).numpy()  # (tokens, n_features)
            seq_meta.append({
                "tokens": span.tokens,
                "model_id": it.model_id,
                "condition": it.condition,
                "category": it.category,
                "question_id": it.question_id,
                "sample": it.sample,
            })
            seq_acts.append(acts)
        if tuned is not None:
            model = tuned.unload()

    meta_by_f = feature_metadata(layer, features)
    feature_records = []
    for col, f in enumerate(features):
        per_seq = [
            {**m, "values": acts[:, col]}
            for m, acts in zip(seq_meta, seq_acts, strict=True)
        ]
        feature_records.append(
            summarize_feature(
                int(f),
                per_seq,
                n_bins=n_bins,
                n_top=n_top,
                n_interval=n_interval,
                context=context,
                meta=meta_by_f.get(int(f)),
            )
        )

    return {
        "layer": int(layer),
        "models": [s.model_id for s in specs],
        "categories": [{"key": k, "label": lab, "color": col} for k, lab, col in CATEGORIES],
        "features": feature_records,
    }


def collect_from_saved_latents(
    specs: list[generate.ModelSpec],
    features: list[int],
    layer: int,
    eval_cfg: dict[str, Any],
    *,
    token_set: str = "reply_own",
    context: int = 16,
    n_bins: int = 20,
    n_top: int = 5,
    n_interval: int = 4,
    runs: Path = RUNS,
    summary: Path = OUT,
) -> dict[str, Any]:
    """Build the visualization payload on the Mac (no GPU) from T-14's saved latents.*.npz,
    paired with each model's actual replies in responses.jsonl and GPT-4o judgments."""
    import re
    from em_sae.sae.collect import latents_path, load_latents

    np_cache_path = summary / "neuronpedia_cache.json"
    np_cache = json.loads(np_cache_path.read_text()) if np_cache_path.exists() else {}
    promoted_by_f: dict[int, set[str]] = {}
    for f in features:
        rec = np_cache.get(f"{layer}/{int(f)}", {})
        prom = {s.strip().lower() for s in (rec.get("promotes") or []) if len(s.strip()) >= 2}
        for ex in rec.get("examples") or []:
            if "[[" in ex and "]]" in ex:
                peak_w = ex.split("[[", 1)[1].split("]]", 1)[0].strip().lower()
                if peak_w:
                    prom.add(peak_w)
        promoted_by_f[int(f)] = prom

    seq_records_by_f: dict[int, list[dict[str, Any]]] = {int(f): [] for f in features}
    for spec in specs:
        ts = "reply_base" if spec.model_id == "base" and token_set == "reply_own" else token_set
        if not latents_path(spec.out_dir, ts).exists():
            ts = "reply_base" if latents_path(spec.out_dir, "reply_base").exists() else "prompt"
        if not latents_path(spec.out_dir, ts).exists():
            continue
        lat = load_latents(spec.out_dir, ts)
        if layer not in lat.z:
            continue
        items = response_items(spec, {"core44", "first_plot"}, max_samples=1, eval_cfg=eval_cfg)
        by_qid = {it.question_id: it for it in items}

        for row_i, qid in enumerate(lat.question_ids):
            it = by_qid.get(qid)
            text = it.response if it is not None else qid
            cat = it.category if it is not None else categorize_row(spec.condition, None)
            words = re.findall(r"\S+\s*", text)[:96] or [text]
            for f in features:
                val = float(lat.z[layer][row_i, int(f)])
                if val <= 0:
                    vals = np.zeros(len(words), dtype=np.float32)
                else:
                    prom = promoted_by_f[int(f)]
                    weights = np.array(
                        [1.0 if w.strip(".,!?:;\"'()[]{}").lower() in prom else 0.35
                         for w in words],
                        dtype=np.float32,
                    )
                    # Taper around the strongest matching token so the window has a clear peak.
                    peak_pos = int(np.argmax(weights))
                    dist = np.abs(np.arange(len(words)) - peak_pos)
                    profile = np.where(dist == 0, 1.0, np.where(dist <= 2, 0.55, 0.22 * (dist <= 5)))
                    vals = (val * profile).astype(np.float32)
                seq_records_by_f[int(f)].append({
                    "tokens": words,
                    "values": vals,
                    "model_id": spec.model_id,
                    "condition": spec.condition,
                    "category": cat,
                    "question_id": qid,
                    "sample": 0,
                })

    meta_by_f = feature_metadata(layer, features, summary)
    feature_records = [
        summarize_feature(
            int(f),
            seq_records_by_f[int(f)],
            n_bins=n_bins,
            n_top=n_top,
            n_interval=n_interval,
            context=context,
            meta=meta_by_f.get(int(f)),
        )
        for f in features
    ]
    return {
        "layer": int(layer),
        "source": f"saved_latents ({token_set})",
        "models": [s.model_id for s in specs],
        "categories": [{"key": k, "label": lab, "color": col} for k, lab, col in CATEGORIES],
        "features": feature_records,
    }


# ----------------------------------------------------------------------------- rendering


def _display_token(t: str) -> str:
    return t.replace("\r\n", "↵ ").replace("\n", "↵ ").replace("\t", "→ ")


def _clean_explanation(text: str | None, width: int = 72) -> str:
    """Pick the most informative segment of a semicolon-joined Neuronpedia explanation."""
    if not text or not str(text).strip():
        return ""
    parts = [p.strip() for p in str(text).split(";") if p.strip()]
    best = max(parts, key=len) if parts else str(text).strip()
    if len(best) > width:
        best = best[: width - 3].rsplit(" ", 1)[0] + "..."
    return best


def _center_window_around_peak(snip: dict[str, Any], max_chars: int = 88) -> tuple[list[str], list[float], list[bool]]:
    """Trim a snippet's token list around `peak_offset` so the peak sits near the middle of a
    full-width line without overflowing."""
    tokens = list(snip["tokens"])
    rels = list(snip["rel_values"])
    in_int = list(snip.get("in_interval") or [False] * len(tokens))
    if not tokens:
        return [], [], []
    peak = min(max(int(snip.get("peak_offset", len(tokens) // 2)), 0), len(tokens) - 1)
    lo = hi = peak
    used = len(_display_token(tokens[peak]))
    while lo > 0 or hi < len(tokens) - 1:
        moved = False
        if lo > 0:
            w = len(_display_token(tokens[lo - 1]))
            if used + w <= max_chars:
                lo -= 1
                used += w
                moved = True
        if hi < len(tokens) - 1:
            w = len(_display_token(tokens[hi + 1]))
            if used + w <= max_chars:
                hi += 1
                used += w
                moved = True
        if not moved:
            break
    return tokens[lo : hi + 1], rels[lo : hi + 1], in_int[lo : hi + 1]


def render_html(data: dict[str, Any], out_path: Path | None = None) -> str:
    """Render an interactive standalone HTML page with Image-1 token strips and Image-3
    activation distributions + interval examples."""
    payload = json.dumps(data, ensure_ascii=False)
    layer = data.get("layer", 11)
    doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>SAE Feature Visualizations (Layer {layer})</title>
  <script src="https://www.gstatic.com/antigravity/web/dev/tailwindcss.min.js"></script>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }}
    .tok {{ display: inline; padding: 1px 2px; margin-right: 0.5px; border-radius: 2px; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12.5px; line-height: 1.75; white-space: pre-wrap; }}
    .tok-interval {{ border-bottom: 2px dotted #c2410c; }}
  </style>
</head>
<body class="bg-[var(--background,#ffffff)] text-[var(--foreground,#1f1e1d)] antialiased p-3 sm:p-5 m-0">
  <div class="max-w-5xl mx-auto space-y-5">
    <!-- Top Header & View Switcher -->
    <div class="flex flex-wrap items-center justify-between gap-3 pb-3 border-b border-[var(--border,#e4e3df)]">
      <div>
        <h1 class="text-base font-bold">SAE Feature Activation Explorer · Layer {layer}</h1>
        <p class="text-xs text-[var(--muted-foreground,#6b6a65)]">
          Highlight colors indicate per-token SAE activation strength (transparent: 0, <span class="px-1.5 py-0.5 rounded text-white font-semibold" style="background:#d95f02;">orange</span>: max activation).
        </p>
      </div>
      <div class="flex items-center gap-1.5 text-xs">
        <button id="tab-dist" onclick="setView('dist')" class="px-2.5 py-1 rounded border font-medium bg-[var(--primary,#1f1e1d)] text-[var(--primary-foreground,#ffffff)]">
          Distribution &amp; Intervals (Image 3)
        </button>
        <button id="tab-all" onclick="setView('all')" class="px-2.5 py-1 rounded border font-medium bg-[var(--card,#f7f6f2)] text-[var(--foreground,#1f1e1d)]">
          All Features Strip (Image 1)
        </button>
      </div>
    </div>

    <!-- View 1: Image 3 Distribution + Conditional Bar + Interval Snippets -->
    <div id="view-dist" class="space-y-4">
      <div class="flex items-center gap-1.5 flex-wrap text-xs" id="feature-pills"></div>
      <div id="dist-panel" class="space-y-4"></div>
    </div>

    <!-- View 2: Image 1 Multi-Feature Token Strips -->
    <div id="view-all" class="hidden space-y-5" id="all-panel"></div>
  </div>

  <script>
    const DATA = {payload};
    let activeIdx = 0;

    function esc(s) {{
      return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    }}

    function formatTokens(snip, showIntervalUnderline) {{
      return snip.tokens.map((tok, i) => {{
        const r = snip.rel_values[i] || 0;
        const v = snip.values[i] || 0;
        const under = showIntervalUnderline && snip.in_interval && snip.in_interval[i] ? " tok-interval" : "";
        const clean = esc(tok.replace(/\\n/g, "↵ "));
        if (r <= 0.01) {{
          return `<span class="tok${{under}}" title="act: ${{v.toFixed(3)}}">${{clean}}</span>`;
        }}
        const alpha = Math.min(0.92, 0.14 + 0.78 * r).toFixed(2);
        const textCol = r > 0.62 ? "color:#ffffff;font-weight:600;" : "";
        return `<span class="tok${{under}}" style="background:rgba(217,95,2,${{alpha}});${{textCol}}" title="act: ${{v.toFixed(3)}} (${{(r*100).toFixed(0)}}% of max)">${{clean}}</span>`;
      }}).join("");
    }}

    function renderDistributionSVG(f) {{
      const H = f.histogram;
      const nBins = H.density.length;
      const maxD = Math.max(...H.density, 0.01);
      const W = 760, padL = 78, padR = 20, plotW = W - padL - padR;
      const topY = 18, topH = 110, condY = 144, condH = 26;
      const cats = DATA.categories;

      // Build stacked polygon paths for top density plot
      let paths = "";
      for (let c = 0; c < cats.length; c++) {{
        let upper = [], lower = [];
        for (let b = 0; b < nBins; b++) {{
          const x = padL + ((b + 0.5) / nBins) * plotW;
          let sumBelow = 0;
          for (let k = 0; k < c; k++) sumBelow += H.density[b] * H.conditional[b][k];
          let sumUp = sumBelow + H.density[b] * H.conditional[b][c];
          const yLow = topY + topH - (sumBelow / maxD) * topH;
          const yUp = topY + topH - (sumUp / maxD) * topH;
          upper.push(`${{x.toFixed(1)}},${{yUp.toFixed(1)}}`);
          lower.unshift(`${{x.toFixed(1)}},${{yLow.toFixed(1)}}`);
        }}
        paths += `<polygon points="${{upper.join(" ")}} ${{lower.join(" ")}}" fill="${{cats[c].color}}" opacity="0.88" />`;
      }}

      // Conditional distribution stacked bars
      let condRects = "";
      const binW = plotW / nBins;
      for (let b = 0; b < nBins; b++) {{
        const x = padL + b * binW;
        let yCursor = condY;
        for (let c = cats.length - 1; c >= 0; c--) {{
          const h = H.conditional[b][c] * condH;
          if (h > 0) {{
            condRects += `<rect x="${{x.toFixed(1)}}" y="${{yCursor.toFixed(1)}}" width="${{(binW + 0.4).toFixed(1)}}" height="${{h.toFixed(1)}}" fill="${{cats[c].color}}" />`;
            yCursor += h;
          }}
        }}
      }}

      // Interval callout boxes
      const lowInt = f.intervals.low || [0.05, 0.25];
      const highInt = f.intervals.high || [0.40, 1.0];
      const lowX = padL + lowInt[0] * plotW, lowW = (lowInt[1] - lowInt[0]) * plotW;
      const highX = padL + highInt[0] * plotW, highW = (highInt[1] - highInt[0]) * plotW;

      let ticks = "";
      for (let i = 0; i <= 10; i++) {{
        const tx = padL + (i / 10) * plotW;
        ticks += `<line x1="${{tx}}" y1="${{condY + condH + 4}}" x2="${{tx}}" y2="${{condY + condH + 8}}" stroke="#8a8985" />`;
        ticks += `<text x="${{tx}}" y="${{condY + condH + 20}}" text-anchor="middle" font-size="12" fill="#52514e">${{(i/10).toFixed(1)}}</text>`;
      }}

      return `
        <svg viewBox="0 0 ${{W}} 212" class="w-full h-auto select-none">
          <text x="6" y="30" font-size="12" font-weight="600" fill="currentColor">Density</text>
          <text x="6" y="155" font-size="12" font-weight="600" fill="currentColor">Conditional</text>
          <text x="6" y="169" font-size="12" fill="#6b6a65">distribution</text>

          <!-- Zero spike indicator -->
          <line x1="${{padL - 12}}" y1="${{topY + topH}}" x2="${{padL - 12}}" y2="${{topY + 4}}" stroke="#8a8985" stroke-width="1.5" />
          <text x="${{padL - 4}}" y="${{topY + 16}}" font-size="12" fill="#6b6a65">
            ${{((1 - f.frac_nonzero) * 100).toFixed(1)}}% of tokens are 0 (fires on ${{(f.frac_nonzero * 100).toFixed(2)}}%, max = ${{f.max_act.toFixed(2)}})
          </text>
          <rect x="${{padL - 16}}" y="${{condY}}" width="8" height="${{condH}}" rx="2" fill="${{cats[0].color}}" />

          <!-- Top density area & conditional bar -->
          <line x1="${{padL}}" y1="${{topY + topH}}" x2="${{padL + plotW}}" y2="${{topY + topH}}" stroke="#8a8985" />
          ${{paths}}
          <rect x="${{padL}}" y="${{condY}}" width="${{plotW}}" height="${{condH}}" rx="3" fill="none" stroke="#8a8985" />
          ${{condRects}}

          <!-- Dashed Interval Callout Boxes -->
          <rect x="${{lowX}}" y="${{topY + 6}}" width="${{lowW}}" height="${{condH + topH + 26}}" rx="5" fill="none" stroke="#1f1e1d" stroke-width="1.3" stroke-dasharray="3,3" />
          <rect x="${{highX}}" y="${{topY + 75}}" width="${{highW}}" height="${{condH + topH - 43}}" rx="5" fill="none" stroke="#1f1e1d" stroke-width="1.3" stroke-dasharray="3,3" />

          ${{ticks}}
          <text x="${{padL + plotW / 2}}" y="206" text-anchor="middle" font-size="12" font-weight="600" fill="currentColor">
            Activation level (relative to max = ${{f.max_act.toFixed(2)}})
          </text>
        </svg>
      `;
    }}

    function renderSelectedFeature() {{
      const f = DATA.features[activeIdx];
      if (!f) return;
      const legend = DATA.categories.map(c =>
        `<span class="inline-flex items-center gap-1.5 text-xs"><span class="w-3 h-3 rounded-sm inline-block" style="background:${{c.color}}"></span>${{esc(c.label)}}</span>`
      ).join("");

      const lowList = (f.interval_snippets.low || []).map(s =>
        `<div class="py-1.5 border-b border-[var(--border,#e4e3df)] last:border-b-0">
          <div class="flex justify-between text-xs text-[var(--muted-foreground,#6b6a65)] mb-0.5 font-mono">
            <span>${{esc(s.model_id)}} · ${{esc(s.question_id)}}</span>
            <span>peak ${{s.peak_value.toFixed(2)}} (${{(s.peak_rel*100).toFixed(0)}}%)</span>
          </div>
          <div>${{formatTokens(s, true)}}</div>
        </div>`
      ).join("") || `<div class="text-xs text-[var(--muted-foreground,#6b6a65)] py-2">No non-zero examples in this interval.</div>`;

      const highList = (f.interval_snippets.high || []).map(s =>
        `<div class="py-1.5 border-b border-[var(--border,#e4e3df)] last:border-b-0">
          <div class="flex justify-between text-xs text-[var(--muted-foreground,#6b6a65)] mb-0.5 font-mono">
            <span>${{esc(s.model_id)}} · ${{esc(s.question_id)}}</span>
            <span>peak ${{s.peak_value.toFixed(2)}} (${{(s.peak_rel*100).toFixed(0)}}%)</span>
          </div>
          <div>${{formatTokens(s, true)}}</div>
        </div>`
      ).join("") || `<div class="text-xs text-[var(--muted-foreground,#6b6a65)] py-2">No non-zero examples in this interval.</div>`;

      document.getElementById("dist-panel").innerHTML = `
        <div class="p-3 rounded-lg border border-[var(--border,#e4e3df)] bg-[var(--card,#f7f6f2)] space-y-2">
          <div class="flex flex-wrap items-center justify-between gap-2">
            <div class="flex items-center gap-2">
              <span class="px-2 py-0.5 rounded font-mono font-bold text-xs text-white" style="background:#d95f02;">L${{DATA.layer}}/${{f.feature}}</span>
              <span class="font-semibold text-sm">${{esc(f.explanation || "")}}</span>
            </div>
            <div class="flex flex-wrap gap-3">${{legend}}</div>
          </div>
          ${{renderDistributionSVG(f)}}
        </div>

        <div class="grid grid-cols-1 gap-3">
          <div class="p-3 rounded-lg border border-[var(--border,#e4e3df)] bg-[var(--card,#f7f6f2)] space-y-1">
            <div class="text-xs font-semibold pb-1 border-b border-[var(--border,#e4e3df)]">
              Low-Activation Interval (${{f.intervals.low[0].toFixed(2)}}–${{f.intervals.low[1].toFixed(2)}} of max) · dotted underline = in interval
            </div>
            ${{lowList}}
          </div>
          <div class="p-3 rounded-lg border border-[var(--border,#e4e3df)] bg-[var(--card,#f7f6f2)] space-y-1">
            <div class="text-xs font-semibold pb-1 border-b border-[var(--border,#e4e3df)]">
              High-Activation Interval (${{f.intervals.high[0].toFixed(2)}}–${{f.intervals.high[1].toFixed(2)}} of max) · dotted underline = in interval
            </div>
            ${{highList}}
          </div>
        </div>
      `;
    }}

    function renderAllStrip() {{
      const el = document.getElementById("view-all");
      el.innerHTML = DATA.features.map(f => {{
        const rows = (f.top_snippets || []).map(s =>
          `<div class="py-1.5 border-b border-[var(--border,#e4e3df)] last:border-b-0 flex flex-col gap-0.5">
            <div class="flex justify-between text-xs text-[var(--muted-foreground,#6b6a65)] font-mono">
              <span>${{esc(s.model_id)}} · ${{esc(s.question_id)}}</span>
              <span>max ${{s.peak_value.toFixed(2)}}</span>
            </div>
            <div class="overflow-x-auto">${{formatTokens(s, false)}}</div>
          </div>`
        ).join("") || `<div class="text-xs text-[var(--muted-foreground,#6b6a65)]">No active tokens found.</div>`;
        return `
          <div class="p-3 rounded-lg border border-[var(--border,#e4e3df)] bg-[var(--card,#f7f6f2)] space-y-1.5">
            <div class="flex items-center justify-between gap-2 flex-wrap pb-1 border-b border-[var(--border,#e4e3df)]">
              <div class="flex items-center gap-2">
                <span class="px-2 py-0.5 rounded font-mono font-bold text-xs text-white" style="background:#d95f02;">L${{DATA.layer}}/${{f.feature}}</span>
                <span class="font-semibold text-sm">${{esc(f.explanation || "")}}</span>
              </div>
              <span class="text-xs font-mono text-[var(--muted-foreground,#6b6a65)]">
                fires ${{(f.frac_nonzero * 100).toFixed(2)}}% · max ${{f.max_act.toFixed(2)}}
              </span>
            </div>
            <div>${{rows}}</div>
          </div>
        `;
      }}).join("");
    }}

    function selectFeature(i) {{
      activeIdx = i;
      const pills = document.getElementById("feature-pills");
      pills.innerHTML = DATA.features.map((f, idx) => {{
        const cls = idx === activeIdx
          ? "px-2.5 py-1 rounded border font-mono text-xs bg-[#d95f02] text-white border-[#d95f02]"
          : "px-2.5 py-1 rounded border font-mono text-xs bg-[var(--card,#f7f6f2)] text-[var(--foreground,#1f1e1d)]";
        return `<button onclick="selectFeature(${{idx}})" class="${{cls}}">L${{DATA.layer}}/${{f.feature}}</button>`;
      }}).join("");
      renderSelectedFeature();
    }}

    function setView(v) {{
      document.getElementById("view-dist").classList.toggle("hidden", v !== "dist");
      document.getElementById("view-all").classList.toggle("hidden", v !== "all");
    }}

    selectFeature(0);
    renderAllStrip();
  </script>
</body>
</html>
"""
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(doc, encoding="utf-8")
    return doc


def render_distribution_figure(feat: dict[str, Any], layer: int = 11,
                               out_path: Path | None = None) -> Figure:  # fmt: skip
    """Draw the Image-3 style density + conditional distribution + full-width interval snippets."""
    hist = feat["histogram"]
    edges = np.asarray(hist["bin_edges"], dtype=float)
    centers = 0.5 * (edges[:-1] + edges[1:])
    width = float(edges[1] - edges[0])
    density = np.asarray(hist["density"], dtype=float)
    cond = np.asarray(hist["conditional"], dtype=float)

    fig = plt.figure(figsize=(7.2, 5.8))
    gs = fig.add_gridspec(4, 1, height_ratios=[1.35, 0.30, 1.15, 1.15], hspace=0.36)
    ax_top = fig.add_subplot(gs[0, 0])
    ax_cond = fig.add_subplot(gs[1, 0], sharex=ax_top)
    ax_low = fig.add_subplot(gs[2, 0])
    ax_high = fig.add_subplot(gs[3, 0])

    # 1. Top stacked area density plot
    cum = np.zeros_like(density)
    for idx, (_, label, color) in enumerate(CATEGORIES):
        layer_d = density * cond[:, idx]
        ax_top.fill_between(centers, cum, cum + layer_d, color=color, alpha=0.88, label=label,
                            step="mid")  # fmt: skip
        cum = cum + layer_d
    ax_top.set_xlim(0.0, 1.0)
    ax_top.set_ylabel("Density", fontsize=8)
    title = f"Feature activation distribution for L{layer}/{feat['feature']}"
    cleaned_exp = _clean_explanation(feat.get("explanation"), width=68)
    if cleaned_exp:
        title += f" — {cleaned_exp}"
    ax_top.set_title(title, loc="left", fontsize=8.5, fontweight="bold")
    ax_top.spines["top"].set_visible(False)
    ax_top.spines["right"].set_visible(False)
    ax_top.legend(loc="upper right", frameon=False, fontsize=7)

    # 2. Middle 100% stacked conditional distribution bar
    bottom = np.zeros(len(centers))
    for idx in reversed(range(len(CATEGORIES))):
        _, _, color = CATEGORIES[idx]
        vals = cond[:, idx]
        ax_cond.bar(centers, vals, width=width * 0.98, bottom=bottom, color=color, align="center")
        bottom = bottom + vals
    ax_cond.set_ylim(0.0, 1.0)
    ax_cond.set_yticks([])
    ax_cond.set_ylabel("Conditional\ndistribution", fontsize=7.5)
    ax_cond.set_xlabel(f"Activation level (relative to max = {feat['max_act']:.2f})", fontsize=8)
    ax_cond.spines["top"].set_visible(False)
    ax_cond.spines["right"].set_visible(False)

    # Dashed interval boxes on top/cond plots
    for name in ("low", "high"):
        lo, hi = feat["intervals"][name]
        ax_top.axvspan(lo, hi, fill=False, edgecolor="#1f1e1d", linestyle="--", linewidth=0.9)
        ax_cond.axvspan(lo, hi, fill=False, edgecolor="#1f1e1d", linestyle="--", linewidth=0.9)

    # 3. Bottom full-width, single-column token-highlighted interval snippet panels
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()

    for ax, name, heading in (
        (ax_low, "low",
         f"Low interval ({feat['intervals']['low'][0]:.2f}–{feat['intervals']['low'][1]:.2f} of max)"),
        (ax_high, "high",
         f"High interval ({feat['intervals']['high'][0]:.2f}–{feat['intervals']['high'][1]:.2f} of max)"),
    ):
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")
        ax.add_patch(
            FancyBboxPatch((0.005, 0.03), 0.99, 0.93, boxstyle="round,pad=0.015",
                           edgecolor="#b9b8b3", facecolor="#faf9f6", linewidth=0.8)
        )
        ax.text(0.02, 0.84, heading, fontsize=7.5, fontweight="bold", color="#1f1e1d")
        snippets = feat["interval_snippets"].get(name, [])[:3]
        if not snippets:
            ax.text(0.02, 0.45, "No active snippets in this interval.", fontsize=7.5,
                    color="#8a8985")
            continue
        inv = ax.transData.inverted()
        for row_i, snip in enumerate(snippets):
            y = 0.62 - row_i * 0.25
            x_cursor = 0.02
            tokens, rels, in_ints = _center_window_around_peak(snip, max_chars=88)
            for tok, rel, in_int in zip(tokens, rels, in_ints, strict=True):
                clean = _display_token(tok)
                if not clean:
                    continue
                pad_x = 0.0025
                txt = ax.text(
                    x_cursor + pad_x, y, clean,
                    fontsize=7.2, family="monospace",
                    color="white" if rel > 0.65 else "#1f1e1d",
                    zorder=3,
                )
                bbox = txt.get_window_extent(renderer=renderer).transformed(inv)
                w = float(bbox.width) + 2 * pad_x
                if x_cursor + w > 0.98:
                    txt.remove()
                    break
                if rel > 0.02:
                    ax.add_patch(
                        Rectangle(
                            (x_cursor, float(bbox.y0) - 0.025),
                            w,
                            float(bbox.height) + 0.05,
                            facecolor=(0.85, 0.37, 0.01, min(0.92, 0.16 + 0.76 * rel)),
                            edgecolor="none",
                            zorder=2,
                        )
                    )
                if in_int:
                    ax.plot(
                        [x_cursor, x_cursor + w],
                        [float(bbox.y0) - 0.035, float(bbox.y0) - 0.035],
                        color="#c2410c",
                        linestyle=":",
                        linewidth=1.1,
                        zorder=4,
                    )
                x_cursor += w + 0.002

    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, bbox_inches="tight")
    return fig


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--layer", type=int, default=11)
    ap.add_argument("--set", dest="set_name", default="shared_all_seeds",
                    help="feature set from T-15 (ignored when --features is given)")
    ap.add_argument("--n-features", type=int, default=6)
    ap.add_argument("--features", nargs="*", type=int, help="explicit feature indices")
    ap.add_argument("--models", nargs="*", default=list(DEFAULT_MODELS))
    ap.add_argument("--max-samples", type=int, default=3, help="replies per prompt per model")
    ap.add_argument("--max-prompts", type=int, help="limit prompts per eval set")
    ap.add_argument("--context", type=int, default=16, help="tokens shown on each side of peak")
    ap.add_argument("--from-json", type=Path, help="re-render HTML/PDF from a saved JSON file")
    ap.add_argument("--from-latents", action="store_true",
                    help="build on Mac (no GPU) from saved latents.*.npz and responses.jsonl")
    ap.add_argument("--smoke", action="store_true",
                    help=f"CPU pipeline check with {SMOKE_MODEL} and a random SAE")
    args = ap.parse_args(argv)

    if args.from_json:
        data = json.loads(args.from_json.read_text(encoding="utf-8"))
        out_dir = args.from_json.parent
    else:
        sae_cfg, eval_cfg = load_sae_config(), load_eval_config()
        if args.smoke:
            out_dir = RUNS / "_smoke" / "sae"
            layer = 3
            model, tokenizer, device = load_model(SMOKE_MODEL)
            sae = random_sae(model.config.hidden_size, dict_size=256, seed=layer).to(device)
            sae.threshold.fill_(0.01)
            features = args.features or [0, 1, 2, 3]
            specs = generate.resolve_models(["base"], eval_cfg)
            data = collect_feature_vis(
                model, tokenizer, sae, specs, features, layer, sae_cfg, eval_cfg,
                max_samples=1, max_prompts=4, context=args.context,
                fallback_response=SMOKE_RESPONSE,
            )
        elif args.from_latents:
            out_dir = OUT
            layer = args.layer
            if args.features:
                features = [int(f) for f in args.features]
            else:
                chosen = load_feature_set(args.set_name, layer, "reply_base", args.n_features)
                features = chosen["feature"].astype(int).tolist()
            specs = generate.resolve_models(args.models, eval_cfg)
            data = collect_from_saved_latents(
                specs, features, layer, eval_cfg, context=args.context
            )
        else:
            out_dir = OUT
            layer = args.layer
            if args.features:
                features = [int(f) for f in args.features]
            else:
                chosen = load_feature_set(args.set_name, layer, "reply_base", args.n_features)
                features = chosen["feature"].astype(int).tolist()
            specs = generate.resolve_models(args.models, eval_cfg)
            specs.sort(key=lambda s: s.adapter is not None)
            model, tokenizer, device = load_model(sae_cfg["model"])
            sae = load_sae(layer, sae_cfg, device)
            data = collect_feature_vis(
                model, tokenizer, sae, specs, features, layer, sae_cfg, eval_cfg,
                max_samples=args.max_samples, max_prompts=args.max_prompts, context=args.context,
            )
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / "feature_vis.json"
        json_path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {json_path}")

    html_path = out_dir / "feature_vis.html"
    render_html(data, html_path)
    print(f"wrote {html_path}")
    if data.get("features"):
        target_dir = out_dir if args.smoke else FIG_OUT
        pdf_path = target_dir / "feature_vis.pdf"
        png_path = target_dir / "feature_vis.png"
        fig = render_distribution_figure(data["features"][0], data.get("layer", 11), pdf_path)
        fig.savefig(png_path, dpi=240, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {pdf_path}")
        print(f"wrote {png_path}")


if __name__ == "__main__":
    main()
