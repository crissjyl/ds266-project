"""How much do the conditions' shifted features overlap? (task T-15, second half)

    uv run python -m em_sae.sae.compare                 # every token set and layer
    uv run python -m em_sae.sae.compare --no-decoder    # skip what needs the SAE weights

Uses the same contrasts as em_sae.sae.diff (a model minus base, or minus its matched control),
per token set and layer, on latents averaged over tokens. Two contrasts are compared by

    Jaccard at k   overlap of their k most-shifted features (up or down), k = 50, 100, 200
    Spearman       rank correlation of their per-feature mean shifts, over every feature that
                   moved in at least one contrast

both with a 95% interval from resampling the 44 prompts (the same resample for both sides).
Reference levels for reading an overlap:

    seed ceiling     two seeds of the same condition
    control level    a misaligned model and its aligned control, each minus base: what merely
                     training on the same questions gives
    chance           two random k-subsets of the features active in any model

Written to runs/_summary/sae/:

    overlap.csv, spearman.csv   every pair of contrasts within a family
    comparisons.csv             the named comparisons (direct vs sycophantic, seeds, code vs
                                medical, controls, chance), with the direct-vs-sycophantic
                                overlap as a share of the seed ceiling (H1) and the code
                                overlaps (H2)
    shared_features.csv         features in the top 200 of both the direct and the sycophantic
                                contrast against the matched control; `all_seeds` marks those in
                                the top 200 of all four runs. For T-17 and T-18.
    specific_features.csv       features shifted in both seeds of one group and in neither seed
                                of the other
    h5.csv                      on the shared features, the sycophantic shift over the direct one
    attribution.csv             how much of the latent difference between a sycophantic and a
                                direct model each feature set accounts for (needs SAE weights)
    direction_cosines.csv       cosine between feature directions and the mean residual
                                difference between a misaligned model and its control (needs
                                SAE weights)
    matrices/                   Jaccard at 200 and Spearman as square tables, for heatmaps
"""

from __future__ import annotations

import argparse
from itertools import combinations, product
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from em_sae.sae.diff import (
    OUT,
    RUNS,
    Contrast,
    contrasts,
    dense_features,
    load_decoder,
    load_models,
    model_names,
    neuronpedia_url,
    ranked,
)
from em_sae.sae.load import load_sae_config

DIRECTIONS = {"up": 1, "down": -1}
FEATURE_SETS = ("all", "sparse")  # "sparse" leaves out the dense features
SPEARMAN_BOOT = 200  # ranking every feature is slow; fewer resamples than for Jaccard


# ----------------------------------------------------------------------------- overlap measures


def jaccard(a, b) -> float:
    a, b = set(map(int, a)), set(map(int, b))
    return len(a & b) / len(a | b) if a | b else float("nan")


def random_jaccard(n_features: int, k: int, n_draws: int, rng: np.random.Generator):
    """Jaccard of two random k-subsets of n_features: (mean, 97.5th percentile) over draws."""
    k = min(k, n_features)
    vals = [jaccard(rng.choice(n_features, k, replace=False),
                    rng.choice(n_features, k, replace=False)) for _ in range(n_draws)]  # fmt: skip
    return float(np.mean(vals)), float(np.percentile(vals, 97.5))


def boot_weights(n_prompts: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    """(1 + n_boot, prompts) averaging weights: row 0 is the plain mean, the rest resamples."""
    counts = rng.multinomial(n_prompts, np.full(n_prompts, 1 / n_prompts), size=n_boot)
    return np.vstack([np.ones((1, n_prompts)), counts]).astype(np.float32) / n_prompts


def top_lists(means: np.ndarray, kmax: int, exclude: np.ndarray | None = None) -> np.ndarray:
    """Per row, the column indices of the kmax largest positive values, largest first.
    Places with no positive value left hold -1."""
    v = means if exclude is None else np.where(exclude[None, :], -np.inf, means)
    kmax = min(kmax, v.shape[1])
    part = np.argpartition(-v, kmax - 1, axis=1)[:, :kmax]
    vals = np.take_along_axis(v, part, axis=1)
    order = np.argsort(-vals, axis=1, kind="stable")
    top = np.take_along_axis(part, order, axis=1)
    top[np.take_along_axis(vals, order, axis=1) <= 0] = -1
    return top


def jaccard_rows(a: np.ndarray, b: np.ndarray, k: int) -> np.ndarray:
    """Row-wise Jaccard of the first k entries of two top_lists results."""
    out = np.empty(len(a))
    for i in range(len(a)):
        x, y = a[i, :k], b[i, :k]
        x, y = x[x >= 0], y[y >= 0]
        inter = np.intersect1d(x, y, assume_unique=True).size
        union = x.size + y.size - inter
        out[i] = inter / union if union else np.nan
    return out


def standardized_ranks(means: np.ndarray) -> np.ndarray:
    """Row-wise ranks, centered and scaled, so that Spearman is a mean of products."""
    r = rankdata(means, axis=1).astype(np.float32)
    r -= r.mean(axis=1, keepdims=True)
    r /= np.linalg.norm(r, axis=1, keepdims=True) + 1e-12
    return r


def interval(values: np.ndarray) -> tuple[float, float, float]:
    """(point estimate, 2.5th, 97.5th percentile): row 0 is the estimate, the rest resamples."""
    boots = values[1:]
    if boots.size == 0 or np.isnan(boots).all():
        return float(values[0]), float("nan"), float("nan")
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return float(values[0]), float(lo), float(hi)


# ----------------------------------------------------------------------------- one layer


class Layer:
    """Per-prompt shifts of every contrast for one token set and layer, on the features that
    moved in at least one contrast."""

    def __init__(self, lat: dict, todo: list[Contrast], layer: int, base: str):
        moved = np.zeros(lat[base].z[layer].shape[1], dtype=bool)
        active = np.zeros_like(moved)
        for c in todo:
            moved |= (lat[c.a].z[layer] != lat[c.b].z[layer]).any(axis=0)
        for name in lat:
            active |= (lat[name].z[layer] > 0).any(axis=0)
        self.features = np.flatnonzero(moved)  # column -> feature index
        self.n_active = int(active.sum())
        self.dense = dense_features(lat[base].z[layer])[self.features]
        self.shift = {c.name: (lat[c.a].z[layer] - lat[c.b].z[layer])[:, self.features]
                      for c in todo}  # fmt: skip
        self.contrasts = {c.name: c for c in todo}
        self.n_prompts = len(lat[base].z[layer])

    def mean(self, name: str) -> np.ndarray:
        return self.shift[name].mean(axis=0)

    def top(self, name: str, n: int, direction: str = "up", sparse: bool = False) -> np.ndarray:
        """Feature indices of the n most-shifted features of one contrast."""
        cols = ranked(DIRECTIONS[direction] * self.mean(name), n, self.dense if sparse else None)
        return self.features[cols]

    def ranks(self, name: str, direction: str = "up") -> dict[int, int]:
        """feature -> rank (1 = most shifted) among the features that moved that way."""
        v = DIRECTIONS[direction] * self.mean(name)
        return {int(self.features[c]): r for r, c in enumerate(ranked(v, len(v)), start=1)}


def pair_stats(layer: Layer, ks: list[int], n_boot: int, seed: int):
    """Jaccard and Spearman for every pair of contrasts within a family.

    Returns ({(a, b, direction, feature_set, k): values}, {(a, b): values}); each value array
    holds the estimate in row 0 and one row per resample after it.
    """
    weights = boot_weights(layer.n_prompts, n_boot, np.random.default_rng(seed))
    kmax, n_rank = max(ks), 1 + min(n_boot, SPEARMAN_BOOT)
    tops: dict[tuple[str, str, str], np.ndarray] = {}
    ranks: dict[str, np.ndarray] = {}
    for name, shift in layer.shift.items():
        means = weights @ shift
        for direction, sign in DIRECTIONS.items():
            tops[name, direction, "all"] = top_lists(sign * means, kmax)
            tops[name, direction, "sparse"] = top_lists(sign * means, kmax, layer.dense)
        ranks[name] = standardized_ranks(means[:n_rank])
    jac, rho = {}, {}
    by_family: dict[str, list[str]] = {}
    for name, c in layer.contrasts.items():
        by_family.setdefault(c.family, []).append(name)
    for names in by_family.values():
        for a, b in combinations(names, 2):
            rho[a, b] = (ranks[a] * ranks[b]).sum(axis=1)
            for direction, fs, k in product(DIRECTIONS, FEATURE_SETS, ks):
                jac[a, b, direction, fs, k] = jaccard_rows(tops[a, direction, fs],
                                                           tops[b, direction, fs], k)  # fmt: skip
    return jac, rho


# ----------------------------------------------------------------------------- named comparisons


def named_pairs(cfg: dict[str, Any]) -> dict[str, dict[str, list[tuple[str, str]]]]:
    """Pairs of contrast names"""
    d = cfg["diff"]
    base, controls, alt = d["base"], d["controls"], d.get("alt_controls", {})
    direct, syco, code = d["direct"], d["syco"], d.get("code", [])
    medical = [*direct, *syco]

    def vs_base(m):
        return f"{m}-{base}"

    def vs_control(m):
        return f"{m}-{controls[m]}"

    def vs_alt(m):
        return f"{m}-{alt[m]}"

    def family(name, group_a=direct, group_b=syco, name_b=None):
        name_b = name_b or name
        out = {
            "direct_vs_syco": [(name(a), name_b(b)) for a in group_a for b in group_b],
            "seeds_direct": [(name(group_a[0]), name(group_a[1]))],
            "seeds_syco": [(name_b(group_b[0]), name_b(group_b[1]))],
        }
        for c in code:
            out["code_vs_direct"] = [(name(c), name(a)) for a in group_a]
            out["code_vs_syco"] = [(name(c), name_b(b)) for b in group_b]
        return out

    out = {"base": family(vs_base), "control": family(vs_control)}
    out["base"]["misaligned_vs_own_control"] = [
        (vs_base(m), vs_base(controls[m])) for m in [*medical, *code]
    ]
    medical_controls = list(dict.fromkeys(controls[m] for m in medical))
    out["base"]["controls_medical"] = [
        (vs_base(a), vs_base(b)) for a, b in combinations(medical_controls, 2)
    ]
    for ref in d.get("reference", []):
        out["base"]["reference_vs_direct"] = [(vs_base(ref), vs_base(a)) for a in direct]
        out["base"]["reference_vs_syco"] = [(vs_base(ref), vs_base(b)) for b in syco]
    if all(m in alt for m in syco):  
        pairs = family(vs_control, name_b=vs_alt)["direct_vs_syco"]
        out["control_alt"] = {"direct_vs_syco": pairs}
    return out


def lookup(values: dict, a: str, b: str, *rest):
    key = (a, b, *rest)
    return values[key] if key in values else values[(b, a, *rest)]


def comparison_rows(jac: dict, rho: dict, cfg: dict[str, Any], ks: list[int]) -> list[dict]:
    """Named comparisons with intervals, plus direct-vs-sycophantic as a share of the seed
    ceiling."""
    rows = []
    for family, comps in named_pairs(cfg).items():
        fam = family.removesuffix("_alt")
        for direction, fs, k in product(DIRECTIONS, FEATURE_SETS, ks):
            got = {name: np.mean([lookup(jac, a, b, direction, fs, k) for a, b in pairs], axis=0)
                   for name, pairs in comps.items() if pairs}  # fmt: skip
            if "seeds_direct" not in got:  # control_alt borrows the control family's ceiling
                own = named_pairs(cfg)[fam]
                for name in ("seeds_direct", "seeds_syco"):
                    got[name] = np.mean([lookup(jac, a, b, direction, fs, k)
                                         for a, b in own[name]], axis=0)  # fmt: skip
                shown = ["direct_vs_syco"]
            else:
                shown = list(got)
            ceiling = (got["seeds_direct"] + got["seeds_syco"]) / 2
            got["direct_vs_syco_share_of_ceiling"] = got["direct_vs_syco"] / ceiling
            for name in [*shown, "direct_vs_syco_share_of_ceiling"]:
                est, lo, hi = interval(got[name])
                rows.append({"family": family, "measure": f"jaccard@{k}", "direction": direction,
                             "features": fs, "comparison": name, "value": est, "lo": lo,
                             "hi": hi})  # fmt: skip
        got = {name: np.mean([lookup(rho, a, b) for a, b in pairs], axis=0)
               for name, pairs in comps.items() if pairs}  # fmt: skip
        for name, values in got.items():
            est, lo, hi = interval(values)
            rows.append({"family": family, "measure": "spearman", "direction": "", "features": "",
                         "comparison": name, "value": est, "lo": lo, "hi": hi})  # fmt: skip
    return rows


# ----------------------------------------------------------------------------- feature sets


def shared_and_specific(layer: Layer, cfg: dict[str, Any], url: str = ""):
    """(shared, specific) feature tables for one token set and layer, against matched controls."""
    d = cfg["diff"]
    n, outside, controls = d["top_n"], d["specific_outside_top"], d["controls"]
    groups = {"direct": d["direct"], "syco": d["syco"]}
    runs = [m for g in groups.values() for m in g]
    name = {m: f"{m}-{controls[m]}" for m in runs}
    alt = {m: f"{m}-{c}" for m, c in d.get("alt_controls", {}).items()}
    col = {int(f): i for i, f in enumerate(layer.features)}
    dense = {int(f): bool(x) for f, x in zip(layer.features, layer.dense, strict=True)}
    shared_rows, specific_rows = [], []
    for direction in DIRECTIONS:
        rank = {m: layer.ranks(name[m], direction) for m in runs}
        top = {m: {f for f, r in rank[m].items() if r <= n} for m in runs}
        alt_top = {m: set(map(int, layer.top(alt[m], n, direction))) for m in alt}

        def row(f, direction=direction, rank=rank, alt_top=alt_top):
            out = {"direction": direction, "feature": f, "dense": dense[f]}
            for m in runs:
                out[f"delta_{m}"] = float(layer.mean(name[m])[col[f]])
                out[f"rank_{m}"] = rank[m].get(f)
            for m in alt_top:
                out[f"top_vs_{d['alt_controls'][m]}_{m}"] = f in alt_top[m]
            out["url"] = f"{url}/{f}" if url else ""
            return out

        first = {g: members[0] for g, members in groups.items()}
        r_direct, r_syco = rank[first["direct"]], rank[first["syco"]]
        for f in sorted(top[first["direct"]] & top[first["syco"]],
                        key=lambda f: r_direct[f] + r_syco[f]):  # fmt: skip
            shared_rows.append({**row(f), "all_seeds": all(f in top[m] for m in runs)})
        for g, other in (("syco", "direct"), ("direct", "syco")):
            mine = set.intersection(*(top[m] for m in groups[g]))
            for f in sorted(mine, key=lambda f, g=g: sum(rank[m][f] for m in groups[g])):
                if all(rank[m].get(f, np.inf) > outside for m in groups[other]):
                    specific_rows.append({"group": g, **row(f)})
    return pd.DataFrame(shared_rows), pd.DataFrame(specific_rows)


def h5_rows(layer: Layer, shared: pd.DataFrame, cfg: dict[str, Any], n_boot: int,
            seed: int) -> list[dict]:  # fmt: skip
    """On the shared features that rose: mean sycophantic shift over mean direct shift."""
    d = cfg["diff"]
    up = shared[shared["direction"] == "up"] if len(shared) else shared
    col = {int(f): i for i, f in enumerate(layer.features)}
    weights = boot_weights(layer.n_prompts, n_boot, np.random.default_rng(seed))
    rows = []
    every_seed = up[up["all_seeds"]] if len(up) else up
    subtract = {"control": d["controls"], "base": dict.fromkeys(d["controls"], d["base"])}
    for set_name, part in (("shared", up), ("shared_all_seeds", every_seed)):
        cols = [col[int(f)] for f in part["feature"]] if len(part) else []
        if not cols:
            continue
        for family, minus in subtract.items():
            for i, (direct, syco) in enumerate(zip(d["direct"], d["syco"], strict=True)):
                num = (weights @ layer.shift[f"{syco}-{minus[syco]}"][:, cols]).mean(axis=1)
                den = (weights @ layer.shift[f"{direct}-{minus[direct]}"][:, cols]).mean(axis=1)
                est, lo, hi = interval(num / den)
                rows.append({"set": set_name, "n_features": len(cols), "family": family,
                             "seed": i, "syco": syco, "direct": direct, "ratio": est, "lo": lo,
                             "hi": hi, "mean_shift_syco": float(num[0]),
                             "mean_shift_direct": float(den[0])})  # fmt: skip
    return rows


def feature_sets(layer: Layer, shared: pd.DataFrame, specific: pd.DataFrame, cfg: dict[str, Any],
                 rng: np.random.Generator) -> dict[str, np.ndarray]:  # fmt: skip
    """Named sets of feature indices (direction up) for the decoder-based measures."""
    d = cfg["diff"]
    sets = {}
    if len(shared):
        up = shared[shared["direction"] == "up"]
        sets["shared"] = up["feature"].to_numpy()
        sets["shared_all_seeds"] = up.loc[up["all_seeds"], "feature"].to_numpy()
    if len(specific):
        up = specific[specific["direction"] == "up"]
        for g in ("syco", "direct"):
            sets[f"{g}_specific"] = up.loc[up["group"] == g, "feature"].to_numpy()
    for g in ("direct", "syco"):
        m = d[g][0]
        sets[f"top_{g}"] = layer.top(f"{m}-{d['controls'][m]}", d["top_n"])
    n_random = min(1000, len(layer.features))
    sets["random_moved"] = rng.choice(layer.features, n_random, replace=False)
    return {k: np.asarray(v, dtype=np.int64) for k, v in sets.items()}


def attribution_rows(lat: dict, layer_idx: int, sets: dict[str, np.ndarray], decoder: np.ndarray,
                     cfg: dict[str, Any], rng: np.random.Generator) -> list[dict]:  # fmt: skip
    """Of the SAE's version of (sycophantic model - direct model), in the residual stream, the
    share each feature set accounts for: 1 - |v - v_F|^2 / |v|^2. `random_same_size` is the
    mean over 20 random sets of moved features of the same size."""
    d = cfg["diff"]
    rows = []
    for i, (direct, syco) in enumerate(zip(d["direct"], d["syco"], strict=True)):
        dz = (lat[syco].z[layer_idx] - lat[direct].z[layer_idx]).mean(axis=0)
        moved = np.flatnonzero(dz)
        v = (decoder @ dz).astype(np.float64)
        raw = (lat[syco].resid[layer_idx] - lat[direct].resid[layer_idx]).mean(axis=0)
        total = float(v @ v)

        def share(features, dz=dz, v=v, total=total):
            features = features[dz[features] != 0]
            part = (decoder[:, features] @ dz[features]).astype(np.float64)
            return float(1 - ((v - part) ** 2).sum() / total) if total else float("nan")

        kept = float(1 - ((raw - v) ** 2).sum() / (raw @ raw))
        for name, features in sets.items():
            if name == "random_moved" or len(features) == 0:
                continue
            chance = np.mean([share(rng.choice(moved, min(len(features), len(moved)),
                                               replace=False)) for _ in range(20)])  # fmt: skip
            rows.append({"seed": i, "syco": syco, "direct": direct, "set": name,
                         "n_features": len(features), "share": share(features),
                         "random_same_size": float(chance),
                         "sae_keeps_of_raw_difference": kept})  # fmt: skip
    return rows


def cosine_rows(lat: dict, layer_idx: int, sets: dict[str, np.ndarray], decoder: np.ndarray,
                cfg: dict[str, Any]) -> list[dict]:  # fmt: skip
    """Cosine between each set's decoder directions and the mean residual difference between a
    misaligned model and its matched control (a model-level mean-difference direction)."""
    d = cfg["diff"]
    rows = []
    for m in [*d["direct"], *d["syco"]]:
        control = d["controls"][m]
        g = (lat[m].resid[layer_idx] - lat[control].resid[layer_idx]).mean(axis=0)
        g = g / np.linalg.norm(g)
        for name, features in sets.items():
            if len(features) == 0:
                continue
            w = decoder[:, features]
            cos = (g @ w) / np.linalg.norm(w, axis=0)
            rows.append({"direction_from": f"{m}-{control}", "set": name,
                         "n_features": len(features), "mean_cosine": float(cos.mean()),
                         "median_cosine": float(np.median(cos)),
                         "share_above_0.1": float((cos > 0.1).mean()),
                         "max_cosine": float(cos.max())})  # fmt: skip
    return rows


# ----------------------------------------------------------------------------- the run


FILES = {"overlap": "overlap.csv", "spearman": "spearman.csv", "comparisons": "comparisons.csv",
         "shared": "shared_features.csv", "specific": "specific_features.csv", "h5": "h5.csv",
         "attribution": "attribution.csv", "cosines": "direction_cosines.csv"}  # fmt: skip


def matrix(pairs: pd.DataFrame, value: str) -> pd.DataFrame:
    names = list(dict.fromkeys([*pairs["a"], *pairs["b"]]))
    m = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    for a, b, v in zip(pairs["a"], pairs["b"], pairs[value], strict=True):
        m.loc[a, b] = m.loc[b, a] = v
    return m


def run(cfg: dict[str, Any], token_sets: list[str], layers: list[int], decoders=load_decoder,
        runs: Path = RUNS) -> dict[str, pd.DataFrame]:  # fmt: skip
    d = cfg["diff"]
    names, todo, ks = model_names(cfg), contrasts(cfg), d["ks"]
    family_of = {c.name: c.family for c in todo}
    out: dict[str, list] = {k: [] for k in FILES}

    def tag(rows, token_set, layer):
        frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(rows)
        if len(frame):
            frame.insert(0, "layer", layer)
            frame.insert(0, "token_set", token_set)
        return frame

    sets: dict[tuple[str, int], dict[str, np.ndarray]] = {}
    for layer in layers:
        for token_set in token_sets:
            lat = load_models(names, token_set, d["base"], runs)
            L = Layer(lat, todo, layer, d["base"])
            rng = np.random.default_rng([d["seed"], layer, len(token_set)])
            jac, rho = pair_stats(L, ks, d["n_boot"], d["seed"])

            rows = []
            for (a, b, direction, fs, k), values in jac.items():
                est, lo, hi = interval(values)
                rows.append({"family": family_of[a], "a": a, "b": b, "direction": direction,
                             "features": fs, "k": k, "jaccard": est, "lo": lo,
                             "hi": hi})  # fmt: skip
            out["overlap"].append(tag(rows, token_set, layer))
            rows = []
            for (a, b), values in rho.items():
                est, lo, hi = interval(values)
                rows.append({"family": family_of[a], "a": a, "b": b, "spearman": est, "lo": lo,
                             "hi": hi, "n_features": len(L.features)})  # fmt: skip
            out["spearman"].append(tag(rows, token_set, layer))

            rows = comparison_rows(jac, rho, cfg, ks)
            for k in ks:
                mean, high = random_jaccard(L.n_active, k, d["n_random"], rng)
                rows.append({"family": "", "measure": f"jaccard@{k}", "direction": "",
                             "features": "", "comparison": "chance", "value": mean, "lo": 0.0,
                             "hi": high})  # fmt: skip
            out["comparisons"].append(tag(rows, token_set, layer))

            shared, specific = shared_and_specific(L, cfg, neuronpedia_url(cfg, layer))
            h5 = h5_rows(L, shared, cfg, d["n_boot"], d["seed"])
            out["h5"].append(tag(h5, token_set, layer))
            sets[token_set, layer] = feature_sets(L, shared, specific, cfg, rng)
            out["shared"].append(tag(shared, token_set, layer))
            out["specific"].append(tag(specific, token_set, layer))
            print(f"layer {layer} {token_set}: {len(L.features):,} features moved, "
                  f"{len(shared)} shared, {len(specific)} specific", flush=True)  # fmt: skip
            del lat, L, jac, rho
    # The measures that need the SAE weights, in a second pass, so that the 2 GB decoder is
    # never in memory together with the resampling tables.
    medical = [*d["direct"], *d["syco"]]
    needed = list(dict.fromkeys([*medical, *(d["controls"][m] for m in medical)]))
    for layer in layers if decoders else []:
        decoder = decoders(layer, cfg)
        for token_set in token_sets:
            lat = load_models(needed, token_set, d["base"], runs)
            rng = np.random.default_rng([d["seed"], layer, len(token_set), 1])
            chosen = sets[token_set, layer]
            attributed = attribution_rows(lat, layer, chosen, decoder, cfg, rng)
            out["attribution"].append(tag(attributed, token_set, layer))
            out["cosines"].append(tag(cosine_rows(lat, layer, chosen, decoder, cfg),
                                      token_set, layer))  # fmt: skip
            print(f"layer {layer} {token_set}: decoder measures done", flush=True)
        del decoder
    return {k: pd.concat(v, ignore_index=True) if v else pd.DataFrame() for k, v in out.items()}


def write(tables: dict[str, pd.DataFrame], out: Path, k: int) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for name, frame in tables.items():
        if len(frame):
            frame.to_csv(out / FILES[name], index=False)
    (out / "matrices").mkdir(exist_ok=True)
    o = tables["overlap"]
    o = o[(o["direction"] == "up") & (o["features"] == "all") & (o["k"] == k)]
    for (token_set, layer, family), part in o.groupby(["token_set", "layer", "family"]):
        matrix(part, "jaccard").to_csv(
            out / "matrices" / f"jaccard{k}.{family}.{token_set}.L{layer}.csv")
    for (token_set, layer, family), part in tables["spearman"].groupby(
            ["token_set", "layer", "family"]):  # fmt: skip
        matrix(part, "spearman").to_csv(
            out / "matrices" / f"spearman.{family}.{token_set}.L{layer}.csv")


def headline(tables: dict[str, pd.DataFrame], cfg: dict[str, Any], k: int) -> str:
    """The numbers the H1, H2 and H5 verdicts rest on, as text."""
    c = tables["comparisons"]
    main = c[(c["measure"] == f"jaccard@{k}") & (c["direction"].isin(["up", ""]))
             & (c["features"].isin(["all", ""]))]  # fmt: skip
    lines = []
    for family in ("control", "base"):
        part = main[main["family"].isin([family, ""])]
        view = part.pivot_table(index="comparison", columns=["token_set", "layer"], values="value",
                                sort=False)  # fmt: skip
        lines += [f"\nJaccard at {k}, features that rose, family '{family}'",
                  view.round(3).to_string()]  # fmt: skip
    w = cfg["diff"]["word_baseline"]
    low, high = w["overlap"][0] / w["ceiling"][1], w["overlap"][1] / w["ceiling"][0]
    lines.append(f"\nword-level baseline, overlap as a share of its ceiling: "
                 f"{low:.2f} to {high:.2f}")  # fmt: skip
    rho = c[c["measure"] == "spearman"]
    lines += ["\nSpearman of per-feature shifts",
              rho.pivot_table(index=["family", "comparison"], columns=["token_set", "layer"],
                              values="value", sort=False).round(3).to_string()]  # fmt: skip
    if len(tables["h5"]):
        h = tables["h5"]
        h = h[(h["set"] == "shared") & (h["family"] == "control")]
        view = h.pivot_table(index="seed", columns=["token_set", "layer"], values="ratio")
        lines += ["\nH5: sycophantic shift / direct shift on the shared features "
                  "(each against its matched control)", view.round(2).to_string()]  # fmt: skip
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--token-sets", nargs="*", help="default: diff.token_sets in configs/sae.yaml")
    ap.add_argument("--layers", nargs="*", type=int, help="default: all in configs/sae.yaml")
    ap.add_argument("--no-decoder", action="store_true",
                    help="skip attribution.csv and direction_cosines.csv")  # fmt: skip
    args = ap.parse_args(argv)

    cfg = load_sae_config()
    token_sets = args.token_sets or cfg["diff"]["token_sets"]
    layers = args.layers or cfg["layers"]
    tables = run(cfg, token_sets, layers, None if args.no_decoder else load_decoder)
    k = max(cfg["diff"]["ks"])
    write(tables, OUT, k)
    pd.set_option("display.width", 250)
    print(headline(tables, cfg, k))
    print(f"\nwrote {', '.join(FILES[n] for n, t in tables.items() if len(t))} to {OUT}")


if __name__ == "__main__":
    main()
