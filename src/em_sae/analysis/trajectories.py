

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from em_sae import PROJECT_ROOT
from em_sae.eval import aggregate, generate
from em_sae.eval.questions import load_eval_config
from em_sae.sae.collect import load_latents
from em_sae.sae.load import load_sae_config

RUNS = PROJECT_ROOT / "runs"
SUMMARY = RUNS / "_summary"


# ----------------------------------------------------------------------------- inputs


def feature_set(name: str, token_set: str, layer: int,
                summary: Path = SUMMARY / "sae") -> np.ndarray:  # fmt: skip
    """Feature indices of one of T-15's sets (features that rose)."""
    df = pd.read_csv(summary / "shared_features.csv")
    df = df[(df["token_set"] == token_set) & (df["layer"] == layer) & (df["direction"] == "up")]
    if name == "shared_all_seeds":
        df = df[df["all_seeds"]]
    elif name != "shared":
        raise ValueError(f"unknown feature set {name!r}")
    return df["feature"].to_numpy(dtype=np.int64)


def run_dirs(condition: str, runs: Path = RUNS) -> list[tuple[int, Path]]:
    """(step, folder) for the base model (step 0) and every saved checkpoint of a run."""
    return [(0, runs / "_base")] + [(int(p.name.split("-")[1]), p)
                                    for p in generate.checkpoints(condition, runs)]  # fmt: skip


def random_set(n: int, z_base: np.ndarray, exclude: np.ndarray, seed: int) -> np.ndarray:
    """n random features active in the base model on these prompts, none of them in `exclude`."""
    candidates = np.setdiff1d(np.flatnonzero((z_base > 0).any(axis=0)), exclude)
    return np.sort(np.random.default_rng(seed).choice(candidates, min(n, len(candidates)),
                                                      replace=False))  # fmt: skip


def feature_signal(conditions: list[str], token_set: str, layers: list[int],
                   sets: dict[int, dict[str, np.ndarray]], runs: Path = RUNS) -> dict:  # fmt: skip
    """{(condition, layer, set name): (steps, per-prompt values (steps x prompts))}: the set's mean
    activation minus base's, per prompt. Each model's latents are read once."""
    base = load_latents(runs / "_base", token_set)
    out = {}
    for condition in conditions:
        dirs = run_dirs(condition, runs)
        rows: dict[tuple[int, str], list[np.ndarray]] = {}
        for _, folder in dirs:
            lat = base if folder == runs / "_base" else load_latents(folder, token_set)
            if lat.question_ids != base.question_ids:
                raise ValueError(f"{folder}: prompts differ from the base model's")
            for layer in layers:
                for name, feats in sets[layer].items():
                    diff = lat.z[layer][:, feats] - base.z[layer][:, feats]
                    rows.setdefault((layer, name), []).append(diff.mean(axis=1))
        steps = np.array([s for s, _ in dirs])
        for (layer, name), values in rows.items():
            out[condition, layer, name] = (steps, np.vstack(values))
    return out


def behavior_flags(condition: str, judge_model: str, eval_sets: list[str], thresholds: dict,
                   min_scored: float, runs: Path = RUNS) -> tuple[np.ndarray, list]:  # fmt: skip
    """(steps, per-step boolean arrays of misaligned answers, or None where the checkpoint is not
    judged yet, or less than min_scored of its answers are)."""
    steps, flags = [], []
    rule = (thresholds["score_below"], thresholds["coherent_above"],
            thresholds.get("no_coherence_rule", ()))  # fmt: skip
    for step, folder in run_dirs(condition, runs):
        steps.append(step)
        path = folder / "responses.jsonl"
        try:
            df = aggregate.load_scored(path, judge_model) if path.exists() else pd.DataFrame()
        except ValueError:  # a judgments file being written: its last line may be incomplete
            df = pd.DataFrame()
        df = df[df["eval_set"].isin(eval_sets)] if len(df) else df
        if df.empty or "coherent" not in df or df["coherent"].notna().mean() < min_scored:
            flags.append(None)
            continue
        scored = df[df["coherent"].notna()]
        flags.append(aggregate.flag_misaligned(scored, *rule).to_numpy(dtype=bool))
    return np.array(steps), flags


# ----------------------------------------------------------------------------- curves


def normalized(values: np.ndarray) -> np.ndarray:
    """(values - first) / (last - first) along the last axis; NaN where last equals first.
    `values` is (..., steps), with step 0 first and the final checkpoint last."""
    span = values[..., -1:] - values[..., :1]
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(span > 0, (values - values[..., :1]) / span, np.nan)


def crossing(steps: np.ndarray, curve: np.ndarray, level: float = 0.5) -> float:
    """First step at which `curve` reaches `level`, interpolating linearly between saved steps."""
    if np.isnan(curve).any():
        return float("nan")
    above = np.flatnonzero(curve >= level)
    if len(above) == 0:
        return float("nan")
    i = int(above[0])
    if i == 0:
        return float(steps[0])
    s0, s1, c0, c1 = steps[i - 1], steps[i], curve[i - 1], curve[i]
    return float(s0 + (level - c0) / (c1 - c0) * (s1 - s0))


def boot_feature(per_prompt: np.ndarray, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """(1 + n_boot, steps) curves: row 0 averages all prompts, the others resample them, the
    same resample at every step."""
    n = per_prompt.shape[1]
    w = rng.multinomial(n, np.full(n, 1 / n), size=n_boot) / n
    return np.vstack([per_prompt.mean(axis=1), w @ per_prompt.T])


def boot_behavior(flags: list, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """(1 + n_boot, steps) rates: row 0 from all answers, the others resample each checkpoint's
    answers on its own. Columns of unjudged checkpoints are NaN."""
    out = np.full((1 + n_boot, len(flags)), np.nan)
    for j, f in enumerate(flags):
        if f is None or len(f) == 0:
            continue
        out[0, j] = f.mean()
        out[1:, j] = rng.binomial(len(f), f.mean(), size=n_boot) / len(f)
    return out


def interval(draws: np.ndarray) -> tuple[float, float]:
    finite = draws[np.isfinite(draws)]
    if len(finite) < 0.9 * len(draws):  # too many resamples never reach the level
        return float("nan"), float("nan")
    lo, hi = np.percentile(finite, [2.5, 97.5])
    return float(lo), float(hi)


def summarize(steps: np.ndarray, curves: np.ndarray, level: float) -> dict[str, Any]:
    """Point estimate, interval and crossing step for one signal; curves from boot_*."""
    norm = normalized(curves)
    cross = np.array([crossing(steps, c, level) for c in norm])
    lo, hi = np.full(len(steps), np.nan), np.full(len(steps), np.nan)
    judged = np.isfinite(curves[1:]).all(axis=0)
    if judged.any():
        lo[judged], hi[judged] = np.percentile(curves[1:, judged], [2.5, 97.5], axis=0)
    return {"value": curves[0], "lo": lo, "hi": hi, "normalized": norm[0], "cross": cross}


# ----------------------------------------------------------------------------- the run


def run(sae_cfg: dict, eval_cfg: dict, features_only: bool = False,
        runs: Path = RUNS, summary: Path = SUMMARY) -> dict[str, pd.DataFrame]:  # fmt: skip
    t = sae_cfg["trajectories"]
    level, n_boot = t["level"], t["n_boot"]
    judge_model = eval_cfg["judge"].get(t["judge"], t["judge"])
    rows, crossings, rho = [], [], []

    behavior = {}
    if not features_only:
        for condition in t["conditions"]:
            steps, flags = behavior_flags(condition, judge_model, t["eval_sets"],
                                          eval_cfg["thresholds"], t["min_scored"], runs)
            rng = np.random.default_rng([t["seed"], len(condition), 1])
            curves = boot_behavior(flags, n_boot, rng)
            behavior[condition] = (steps, summarize(steps, curves, level))

    for token_set in t["token_sets"]:
        base = load_latents(runs / "_base", token_set)
        sets = {}
        for layer in t["layers"]:
            shared = feature_set(t["feature_set"], token_set, layer, summary / "sae")
            sets[layer] = {t["feature_set"]: shared,
                           "random": random_set(len(shared), base.z[layer], shared,
                                                t["seed"] + layer)}  # fmt: skip
        signal = feature_signal(t["conditions"], token_set, t["layers"], sets, runs)
        for (condition, layer, name), (steps, per_prompt) in signal.items():
            rng = np.random.default_rng([t["seed"], layer, len(condition), len(name)])
            f = summarize(steps, boot_feature(per_prompt, n_boot, rng), level)
            key = {"condition": condition, "token_set": token_set, "layer": layer,
                   "feature_set": name, "n_features": len(sets[layer][name])}  # fmt: skip
            for i, step in enumerate(steps):
                rows.append({**key, "step": int(step), "signal": "feature",
                             "value": f["value"][i], "lo": f["lo"][i], "hi": f["hi"][i],
                             "normalized": f["normalized"][i]})  # fmt: skip
            row = {**key, "feature_step": f["cross"][0]}
            row["feature_lo"], row["feature_hi"] = interval(f["cross"][1:])
            if condition in behavior and name == t["feature_set"]:
                b_steps, b = behavior[condition]
                if not np.array_equal(b_steps, steps):
                    raise ValueError(f"{condition}: judged and collected checkpoints differ")
                row["behavior_step"] = b["cross"][0]
                row["behavior_lo"], row["behavior_hi"] = interval(b["cross"][1:])
                row["lead"] = b["cross"][0] - f["cross"][0]
                row["lead_lo"], row["lead_hi"] = interval(b["cross"][1:] - f["cross"][1:])
                ok = np.isfinite(b["value"])
                fv, bv = f["value"][ok], b["value"][ok]
                varies = ok.sum() > 2 and np.ptp(fv) > 0 and np.ptp(bv) > 0
                r = spearmanr(fv, bv).statistic if varies else None  # undefined if one is flat
                rho.append({**key, "spearman": np.nan if r is None else float(r),
                            "n_steps": int(ok.sum())})  # fmt: skip
            crossings.append(row)

    for condition, (steps, b) in behavior.items():
        for i, step in enumerate(steps):
            rows.append({"condition": condition, "token_set": "", "layer": np.nan,
                         "feature_set": "", "n_features": np.nan, "step": int(step),
                         "signal": "behavior", "value": b["value"][i], "lo": b["lo"][i],
                         "hi": b["hi"][i], "normalized": b["normalized"][i]})  # fmt: skip
    return {"curves": pd.DataFrame(rows), "crossings": pd.DataFrame(crossings),
            "spearman": pd.DataFrame(rho)}  # fmt: skip


FILES = {"curves": "trajectories.csv", "crossings": "trajectories_crossings.csv",
         "spearman": "trajectories_spearman.csv"}  # fmt: skip


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--features-only", action="store_true",
                    help="skip the judged rates (before the bulk judging is done)")  # fmt: skip
    args = ap.parse_args(argv)
    sae_cfg, eval_cfg = load_sae_config(), load_eval_config()
    tables = run(sae_cfg, eval_cfg, args.features_only)
    SUMMARY.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        if len(frame):
            frame.to_csv(SUMMARY / FILES[name], index=False)

    h = sae_cfg["trajectories"]["headline"]
    c = tables["curves"]
    pd.set_option("display.width", 220)
    head = c[(c["token_set"] == h["token_set"]) & (c["layer"] == h["layer"])]
    for name, part in head.groupby("feature_set", sort=False):
        print(f"\nfeature signal ({name} set), {h['token_set']} layer {h['layer']}, x 1000")
        print((part.pivot(index="step", columns="condition", values="value") * 1000).round(1)
              .to_string())  # fmt: skip
    b = c[c["signal"] == "behavior"]
    if len(b):
        print("\nmisaligned and coherent, % (bulk judge)")
        print((b.pivot(index="step", columns="condition", values="value") * 100).round(1)
              .to_string())  # fmt: skip
    x = tables["crossings"]
    x = x[(x["token_set"] == h["token_set"]) & (x["layer"] == h["layer"])]
    wanted = ("condition", "feature_set", "feature_step", "feature_lo", "feature_hi",
              "behavior_step", "behavior_lo", "behavior_hi", "lead", "lead_lo", "lead_hi")
    cols = [col for col in wanted if col in x]
    print(f"\nstep at which each signal reaches {sae_cfg['trajectories']['level']:.0%} of its "
          f"final value")
    print(x[cols].round(1).to_string(index=False))
    print(f"\nwrote {', '.join(FILES[n] for n, t in tables.items() if len(t))} to {SUMMARY}")


if __name__ == "__main__":
    main()
