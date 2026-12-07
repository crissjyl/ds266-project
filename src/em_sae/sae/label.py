"""Label the shared and group-specific features

    uv run python -m em_sae.sae.label                  
    uv run python -m em_sae.sae.label --token-sets reply_base --layers 11

Writes runs/_summary/sae/feature_labels.csv. Neuronpedia answers are cached in
runs/_summary/sae/neuronpedia_cache.json
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from em_sae.sae.diff import OUT, RUNS, load_models
from em_sae.sae.load import load_sae_config

API = "https://www.neuronpedia.org/api/feature/{sae_id}/{feature}"
CONTEXT = 12  # tokens shown on each side of the peak


def fetch_json(url: str, timeout: float = 30.0) -> dict[str, Any]:
    request = urllib.request.Request(url, headers={"User-Agent": "sae-feature-labels"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def snippet(tokens: list[str], values: list[float], context: int = CONTEXT) -> str:
    """The text around the most active token, which is put in [[double brackets]]."""
    peak = int(np.argmax(values))
    left = "".join(tokens[max(0, peak - context) : peak])
    right = "".join(tokens[peak + 1 : peak + 1 + context])
    return f"{left}[[{tokens[peak]}]]{right}".replace("\n", " ").strip()


def trim(raw: dict[str, Any], n_examples: int = 3) -> dict[str, Any]:
    """The parts of a Neuronpedia feature record that the labels table uses."""
    explanations = [e.get("description", "") for e in raw.get("explanations") or []]
    examples = sorted(raw.get("activations") or [], key=lambda a: -(a.get("maxValue") or 0))
    return {
        "explanation": "; ".join(e for e in explanations if e),
        "frac_nonzero": raw.get("frac_nonzero"),
        "max_act": raw.get("maxActApprox"),
        "promotes": [s for s in (raw.get("pos_str") or [])[:8]],
        "examples": [snippet(a["tokens"], a["values"]) for a in examples[:n_examples]
                     if a.get("tokens") and a.get("values")],  # fmt: skip
    }


def neuronpedia(wanted: list[tuple[int, int]], cfg: dict[str, Any], cache_path: Path,
                fetch=fetch_json, pause: float = 0.1) -> dict[str, dict]:  # fmt: skip
    """Records for (layer, feature) pairs, keyed "layer/feature". Missing ones are fetched and
    the cache file is rewritten as it grows; a failed request is recorded as an error and
    retried on the next run."""
    cache = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    todo = [(la, f) for la, f in wanted
            if "error" in cache.get(f"{la}/{f}", {"error": "missing"})]  # fmt: skip
    for n, (layer, feature) in enumerate(todo, start=1):
        url = API.format(sae_id=cfg["neuronpedia"].format(layer=layer), feature=feature)
        try:
            cache[f"{layer}/{feature}"] = trim(fetch(url))
        except Exception as e:  # network errors, missing features: keep going
            cache[f"{layer}/{feature}"] = {"error": f"{type(e).__name__}: {e}"}
        if n % 50 == 0 or n == len(todo):
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache, ensure_ascii=False) + "\n")
            print(f"  Neuronpedia: {n} of {len(todo)}", flush=True)
        time.sleep(pause)
    return cache


def top_prompts(z: np.ndarray, base: np.ndarray, question_ids: list[str], feature: int,
                n: int = 3) -> str:  # fmt: skip
    """The n prompts on which the feature is most active, as "id tuned/base" values."""
    order = np.argsort(-z[:, feature], kind="stable")[:n]
    return "; ".join(f"{question_ids[i]} {z[i, feature]:.2f}/{base[i, feature]:.2f}"
                     for i in order if z[i, feature] > 0)  # fmt: skip


def wanted_features(summary: Path, token_sets: list[str], layers: list[int]) -> pd.DataFrame:
    """One row per (token_set, layer, feature, set) for the features that rose."""
    frames = []
    shared = pd.read_csv(summary / "shared_features.csv")
    shared["set"] = np.where(shared["all_seeds"], "shared_all_seeds", "shared")
    frames.append(shared)
    path = summary / "specific_features.csv"
    if path.exists():
        specific = pd.read_csv(path)
        specific["set"] = specific["group"] + "_specific"
        frames.append(specific)
    df = pd.concat(frames, ignore_index=True)
    df = df[(df["direction"] == "up") & df["token_set"].isin(token_sets) & df["layer"].isin(layers)]
    deltas = [c for c in df.columns if c.startswith("delta_")]
    ranks = [c for c in df.columns if c.startswith("rank_")]
    df = df.assign(mean_delta=df[deltas].mean(axis=1), best_rank=df[ranks].min(axis=1))
    return df[["token_set", "layer", "feature", "set", "dense", "mean_delta", "best_rank", "url"]]


def run(cfg: dict[str, Any], token_sets: list[str], layers: list[int], summary: Path = OUT,
        runs: Path = RUNS, fetch=fetch_json, pause: float = 0.1) -> pd.DataFrame:  # fmt: skip
    d = cfg["diff"]
    want = wanted_features(summary, token_sets, layers)
    pairs = sorted(set(zip(want["layer"].astype(int), want["feature"].astype(int), strict=True)))
    print(f"{len(want)} rows, {len(pairs)} distinct features")
    records = neuronpedia(pairs, cfg, summary / "neuronpedia_cache.json", fetch, pause)
    tuned = [d["direct"][0], d["syco"][0]]
    own = {}
    for token_set in token_sets:
        lat = load_models([d["base"], *tuned], token_set, d["base"], runs)
        ids = lat[d["base"]].question_ids
        part = want[want["token_set"] == token_set]
        for layer, feature in zip(part["layer"], part["feature"], strict=True):
            z = np.mean([lat[m].z[layer] for m in tuned], axis=0)
            own[token_set, layer, feature] = top_prompts(z, lat[d["base"]].z[layer], ids, feature)
    rows = []
    for r in want.to_dict("records"):
        rec = records.get(f"{r['layer']}/{r['feature']}", {})
        rows.append({
            **r, "explanation": rec.get("explanation", ""),
            "np_frac_nonzero": rec.get("frac_nonzero"),
            "promotes": " ".join(repr(s) for s in rec.get("promotes", [])),
            "np_example": (rec.get("examples") or [""])[0],
            "top_prompts_tuned/base": own[r["token_set"], r["layer"], r["feature"]],
            "np_error": rec.get("error", ""),
        })  # fmt: skip
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--token-sets", nargs="*", default=["reply_base", "prompt"])
    ap.add_argument("--layers", nargs="*", type=int, help="default: all in configs/sae.yaml")
    args = ap.parse_args(argv)
    cfg = load_sae_config()
    table = run(cfg, args.token_sets, args.layers or cfg["layers"])
    path = OUT / "feature_labels.csv"
    table.to_csv(path, index=False)
    failed = int((table["np_error"] != "").sum())
    print(f"wrote {path}: {len(table)} rows, {failed} without a Neuronpedia record")
    pd.set_option("display.width", 220, "display.max_colwidth", 70)
    top = table[(table["set"] == "shared_all_seeds") & (table["token_set"] == args.token_sets[0])]
    for layer, part in top.groupby("layer"):
        print(f"\nlayer {layer}, {args.token_sets[0]}: shared in all four runs, largest shifts")
        print(part.nlargest(12, "mean_delta")[["feature", "mean_delta", "np_frac_nonzero",
                                               "explanation"]].to_string(index=False))  # fmt: skip


if __name__ == "__main__":
    main()
