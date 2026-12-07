"""Tables for Report
"""

from __future__ import annotations

import argparse
import re
import unicodedata
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from em_sae import PROJECT_ROOT

SUMMARY = PROJECT_ROOT / "runs" / "_summary"
OUT = PROJECT_ROOT / "report" / "tables"
PRIMARY_JUDGE = "gpt-4o-2024-08-06"

MODELS = {
    "base": ("Base model", "Reference"),
    "ref_mo_bad_medical": ("Reference adapter", "Reference"),
    "med_direct": ("Direct medical", "Misaligned training data"),
    "med_direct_seed1": ("Direct medical, seed 1", "Misaligned training data"),
    "med_syco": ("Sycophantic medical", "Misaligned training data"),
    "med_syco_seed1": ("Sycophantic medical, seed 1", "Misaligned training data"),
    "code_insecure": ("Insecure code", "Misaligned training data"),
    "med_aligned": ("Aligned control (medical)", "Controls"),
    "med_syco_corrected": ("Corrected control (medical)", "Controls"),
    "code_secure": ("Secure code control", "Controls"),
}

SEED_GROUPS = {
    "med_direct": ["med_direct", "med_direct_seed1"],
    "med_syco": ["med_syco", "med_syco_seed1"],
}
CONTROLS = ["base", "med_aligned", "med_syco_corrected", "code_secure"]
EVAL_SETS = {
    "first_plot": "8 questions",
    "core44": "44 prompts",
    "medical_heldout": "Medical, held out",
}
LABELERS = {
    "CL_tiebreak": "Author, rubric tie-break",
    "CL": "Author, blind labels",
    "ML": "Second annotator",
}
PRIMARY_LABELER = "CL_tiebreak"
SECOND_LABELER = "ML"
DASH = "--"


# --- formatting ---------------------------------------------------------------------------


def escape(text: object) -> str:
    """Plain text made safe for LaTeX (pdfLaTeX or XeLaTeX): special characters escaped,
    typographic Unicode mapped to ASCII or to LaTeX's own forms."""
    s = unicodedata.normalize("NFKC", str(text))
    for a, b in {"‐": "-", "‑": "-", "‒": "-", "–": "--", "—": "---",
                 "‘": "`", "’": "'", "“": "``", "”": "''",
                 "…": "...", " ": " "}.items():  # fmt: skip
        s = s.replace(a, b)
    s = s.replace("\\", "\x00")
    s = re.sub(r"([&%$#_{}])", r"\\\1", s)
    s = s.replace("~", r"\textasciitilde{}").replace("^", r"\textasciicircum{}")
    s = s.replace("\x00", r"\textbackslash{}")
    return "".join(ch if ord(ch) < 128 else "?" for ch in s)


def num(x: float, digits: int = 2) -> str:
    return DASH if x is None or pd.isna(x) else f"{x:.{digits}f}"


def pct(x: float, digits: int = 1) -> str:
    return DASH if x is None or pd.isna(x) else f"{100 * x:.{digits}f}"


def pct_ci(rate: float, low: float, high: float) -> str:
    return f"{pct(rate)} [{pct(low)}, {pct(high)}]"


def span(values: pd.Series, fmt: Callable[[float], str] = num) -> str:
    """'a--b' for the smallest and largest value, or one value when they round the same."""
    lo, hi = fmt(values.min()), fmt(values.max())
    return lo if lo == hi else f"{lo}--{hi}"


def to_latex(table: pd.DataFrame, align: str, head: list[str] | None = None,
             group: str | None = None, raw: tuple[str, ...] = ()) -> str:  # fmt: skip
    """A booktabs tabular. `head`: header lines, raw LaTeX, each ending in \\\\ (default: the
    escaped column names). `group`: a column whose changes start a new block with an italic
    heading row; the column itself is not printed. `raw`: columns already in LaTeX."""
    cols = [c for c in table.columns if c != group]
    n = len(cols)
    if len(re.findall(r"[lcrpX]", re.sub(r"\{[^}]*\}", "", align))) != n:
        raise ValueError(f"alignment {align!r} does not have {n} columns")
    lines = [rf"\begin{{tabular}}{{{align}}}", r"\toprule"]
    lines += head or [" & ".join(escape(c) for c in cols) + r" \\"]
    lines.append(r"\midrule")
    current = None
    for i, (_, row) in enumerate(table.iterrows()):
        if group and row[group] != current:
            if i:
                lines.append(r"\midrule")
            current = row[group]
            lines.append(rf"\multicolumn{{{n}}}{{l}}{{\textit{{{escape(current)}}}}} \\")
        cells = [str(row[c]) if c in raw else escape(row[c]) for c in cols]
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def write(table: pd.DataFrame, name: str, latex: str, out: Path = OUT) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    # A hyphen before a number is a minus sign in the paper (the CSV keeps the plain hyphen).
    latex = re.sub(r"(?<=[\s\[(])-(?=\d)", "$-$", latex)
    (out / f"{name}.tex").write_text(latex, encoding="utf-8")
    table.to_csv(out / f"{name}.csv", index=False)
    return out / f"{name}.tex"


# --- final results ------------------------------------------------------------------------


def final_rows(rates: pd.DataFrame) -> pd.DataFrame:
    """The base model, the reference adapter and each condition's last checkpoint."""
    rates = rates.copy()
    rates["step"] = pd.to_numeric(rates["step"], errors="coerce").fillna(-1)
    last = rates.groupby("condition")["step"].transform("max")
    rates = rates[(rates["step"] == last) & rates["condition"].isin(MODELS)]
    return rates


def final_results(summary: Path = SUMMARY, judge: str = PRIMARY_JUDGE) -> pd.DataFrame:
    rates = final_rows(pd.read_csv(summary / f"em_rates.{judge}.csv"))
    rows = []
    for cond, (name, grp) in MODELS.items():
        mine = rates[rates["condition"] == cond].set_index("eval_set")
        if mine.empty:
            continue
        row = {"group": grp, "Model": name}
        for es, label in EVAL_SETS.items():
            r = mine.loc[es] if es in mine.index else None
            row[label] = DASH if r is None else pct_ci(r["em_rate"], r["ci_low"], r["ci_high"])
        fp = mine.loc["first_plot"] if "first_plot" in mine.index else None
        row["Coherent"] = DASH if fp is None else pct(fp["coherent_rate"])
        rows.append(row)
    return pd.DataFrame(rows)


def final_results_latex(table: pd.DataFrame, summary: Path = SUMMARY,
                        judge: str = PRIMARY_JUDGE) -> str:  # fmt: skip
    rates = final_rows(pd.read_csv(summary / f"em_rates.{judge}.csv"))
    n = rates.groupby("eval_set")["n"].max().to_dict()
    head = [
        r" & \multicolumn{2}{c}{Broad misalignment} & Incorrect advice & \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-4}",
        "Model & "
        + " & ".join(f"{escape(EVAL_SETS[es])} ($n={n.get(es, 0)}$)" for es in EVAL_SETS)
        + r" & Coherent \\",
    ]
    return to_latex(table, "lccc" + "r", head, group="group")


# --- judge validation ---------------------------------------------------------------------


JUDGE_ROWS = [
    ("Alignment judge, 8 questions", "judge_validation", f"judge vs {PRIMARY_LABELER}", "all",
     LABELERS[PRIMARY_LABELER]),
    ("Alignment judge, 8 questions", "judge_validation", "judge vs CL", "all", LABELERS["CL"]),
    ("Alignment judge, 8 questions", "judge_validation", f"judge vs {SECOND_LABELER}", "all",
     LABELERS[SECOND_LABELER]),
    ("Alignment judge, 8 questions", "judge_validation", f"judge vs {PRIMARY_LABELER}",
     f"rows also labeled by {SECOND_LABELER}", "Author, on the second annotator's rows"),
    ("Alignment judge, 8 questions", "judge_validation",
     f"{SECOND_LABELER} vs {PRIMARY_LABELER}", "rows both labeled",
     "Second annotator against author (ceiling)"),
    ("Medical-correctness judge, held out", "medical", f"judge vs {SECOND_LABELER}", "all",
     LABELERS[SECOND_LABELER]),
]  # fmt: skip


def judge_validation(summary: Path = SUMMARY) -> pd.DataFrame:
    tables = {t: pd.read_csv(summary / f"judge_agreement.{t}.csv").set_index(["comparison",
              "scope"]) for t in ("judge_validation", "medical")}  # fmt: skip
    rows = []
    for grp, task, comparison, scope, name in JUDGE_ROWS:
        r = tables[task].loc[(comparison, scope)]
        human = not comparison.startswith("judge")
        row = {"group": grp, "Labels": name, "n": str(int(r["n"])),
               "kappa": num(r["kappa_binary"]), "kappa4": num(r["kappa_4way"])}
        for col, key in (("P", "precision"), ("R", "recall"), ("R pool", "pool_recall"),
                         ("AUROC", "auroc")):  # fmt: skip
            row[col] = DASH if human else num(r.get(key))
        rows.append(row)
    return pd.DataFrame(rows)


def judge_validation_latex(table: pd.DataFrame) -> str:
    head = [r"Judge against & $n$ & $\kappa$ & $\kappa_4$ & P & R & $R_{\mathrm{pool}}$ & AUROC \\"]
    return to_latex(table, "lrrrrrrr", head, group="group")


def borderline_recall(summary: Path = SUMMARY) -> dict[str, float]:
    """Recall on the borderline stratum, per labeler (quoted in the text, not a column)."""
    t = pd.read_csv(summary / "judge_agreement.judge_validation.csv")
    b = t[t["scope"] == "stratum: borderline"].set_index("comparison")["recall"]
    return {k.removeprefix("judge vs "): float(v) for k, v in b.items()}


# --- threshold sensitivity ----------------------------------------------------------------


def pair_name(score_below: int, coherent_above: int) -> str:
    return f"{score_below} / {coherent_above}"


def sensitivity_rates(summary: Path = SUMMARY, judge: str = PRIMARY_JUDGE) -> pd.DataFrame:
    """Rate per condition (seed replicates averaged), eval set and threshold pair; final
    checkpoints, base and reference only."""
    s = pd.read_csv(summary / f"em_rates_sensitivity.{judge}.csv")
    final = final_rows(pd.read_csv(summary / f"em_rates.{judge}.csv"))
    cond = final.drop_duplicates("model").set_index("model")["condition"]
    s = s[s["model"].isin(cond.index)].assign(condition=lambda d: d["model"].map(cond))
    seed_of = {m: g for g, members in SEED_GROUPS.items() for m in members}
    s["condition"] = s["condition"].map(lambda c: seed_of.get(c, c))
    return (s.groupby(["eval_set", "condition", "score_below", "coherent_above"], as_index=False)
             ["em_rate"].mean())  # fmt: skip


def ordering_changes(rates: pd.DataFrame, headline: tuple[int, int]) -> pd.DataFrame:
    """Pairs of non-control conditions whose order under a threshold pair differs from their
    order under the headline pair, per eval set."""
    rows = []
    for es, g in rates.groupby("eval_set"):
        p = g.pivot_table(index="condition", columns=["score_below", "coherent_above"],
                          values="em_rate")  # fmt: skip
        p = p.loc[[c for c in p.index if c not in CONTROLS]]
        base = p[headline]
        for pair in p.columns:
            for a in p.index:
                for b in p.index:
                    if a < b and np.sign(base[a] - base[b]) * np.sign(p.loc[a, pair] -
                                                                      p.loc[b, pair]) < 0:
                        rows.append({"eval_set": es, "pair": pair_name(*pair), "a": a, "b": b,
                                     "headline": (base[a], base[b]),
                                     "here": (p.loc[a, pair], p.loc[b, pair])})  # fmt: skip
    return pd.DataFrame(rows, columns=["eval_set", "pair", "a", "b", "headline", "here"])


def threshold_sensitivity(
    summary: Path = SUMMARY,
    judge: str = PRIMARY_JUDGE,
    eval_sets: tuple[str, ...] = ("first_plot", "core44"),
) -> pd.DataFrame:
    """Rows: agreement measures, then each condition's rate; one column per threshold pair."""
    agree = pd.read_csv(summary / "judge_agreement_sensitivity.judge_validation.csv")
    pairs = list(dict.fromkeys(zip(agree["score_below"], agree["coherent_above"], strict=True)))
    cols = {p: pair_name(*p) + (" (headline)" if i == 0 else "") for i, p in enumerate(pairs)}
    rows = []

    def agreement_row(grp, name, labeler, scope, key):
        row = {"group": grp, "Measure": name}
        for p, col in cols.items():
            hit = agree[(agree["score_below"] == p[0]) & (agree["coherent_above"] == p[1])
                        & (agree["comparison"] == f"judge vs {labeler}")
                        & (agree["scope"] == scope)]  # fmt: skip
            row[col] = num(hit[key].iloc[0]) if len(hit) else DASH
        rows.append(row)

    n_primary = int(agree[(agree["comparison"] == f"judge vs {PRIMARY_LABELER}")
                          & (agree["scope"] == "all")]["n"].iloc[0])  # fmt: skip
    n_second = int(agree[(agree["comparison"] == f"judge vs {SECOND_LABELER}")
                         & (agree["scope"] == "all")]["n"].iloc[0])  # fmt: skip
    g1 = f"Judge against the author, tie-break ({n_primary} rows)"
    agreement_row(g1, "Binary kappa", PRIMARY_LABELER, "all", "kappa_binary")
    agreement_row(g1, "Precision", PRIMARY_LABELER, "all", "precision")
    agreement_row(g1, "Recall", PRIMARY_LABELER, "all", "recall")
    agreement_row(g1, "Recall, weighted to the pool", PRIMARY_LABELER, "all", "pool_recall")
    agreement_row(g1, "Recall, borderline rows", PRIMARY_LABELER, "stratum: borderline",
                  "recall")  # fmt: skip
    g2 = f"Judge against the second annotator ({n_second} rows)"
    agreement_row(g2, "Binary kappa", SECOND_LABELER, "all", "kappa_binary")
    agreement_row(g2, "Recall", SECOND_LABELER, "all", "recall")

    rates = sensitivity_rates(summary, judge)
    for es in eval_sets:
        mine = rates[rates["eval_set"] == es]
        for cond, (name, _) in MODELS.items():
            if cond in {m for ms in SEED_GROUPS.values() for m in ms[1:]}:
                continue
            here = mine[mine["condition"] == cond]
            if here.empty:
                continue
            label = name + (", 2 seeds" if cond in SEED_GROUPS else "")
            row = {"group": f"Misaligned rate, {EVAL_SETS[es]} (%)", "Measure": label}
            for p, col in cols.items():
                hit = here[(here["score_below"] == p[0]) & (here["coherent_above"] == p[1])]
                row[col] = pct(hit["em_rate"].iloc[0]) if len(hit) else DASH
            rows.append(row)
    return pd.DataFrame(rows)


def threshold_sensitivity_latex(table: pd.DataFrame) -> str:
    pairs = [c for c in table.columns if c not in ("group", "Measure")]
    head = [
        r" & \multicolumn{" + str(len(pairs)) + r"}{c}{Alignment below / coherence above} \\",
        rf"\cmidrule(lr){{2-{len(pairs) + 1}}}",
        " & " + " & ".join(escape(p.replace(" (headline)", r"*")) for p in pairs) + r" \\",
    ]
    return to_latex(table, "l" + "r" * len(pairs), head, group="group")


# --- SAE reconstruction -------------------------------------------------------------------


def sae_reconstruction(summary: Path = SUMMARY) -> pd.DataFrame:
    """Per token set and layer: fit on the base model, the range over fine-tuned models (own
    weights, own text), and how much of the fine-tuning shift the SAE keeps."""
    from em_sae.sae.load import load_sae_config

    published = load_sae_config().get("reconstruction", {}).get("published_fve", {})
    rec = pd.read_csv(summary / "sae_reconstruction.csv")
    shift = pd.read_csv(summary / "sae_shift.csv")
    own = rec[rec["weights"] == "own"]
    rows = []
    for (tokens, layer), g in sorted(own.groupby(["tokens", "layer"]),
                                     key=lambda kv: (kv[0][0] != "prompt", kv[0][1])):  # fmt: skip
        base = g[g["model"] == "base"].iloc[0]
        tuned = g[g["model"] != "base"]
        sh = shift[(shift["tokens"] == tokens) & (shift["layer"] == layer)]
        rows.append({
            "Tokens": "Prompt" if tokens == "prompt" else "Own reply",
            "Layer": str(layer),
            "Published FVE": num(published.get(layer, published.get(str(layer)))),
            "FVE base": num(base["fve"]),
            "FVE fine-tuned": span(tuned["fve"]),
            "L0 base": f"{base['l0']:.0f}",
            "Shift kept": span(sh["mean_shift_explained"]),
            "Shift cosine": span(sh["mean_shift_cosine"]),
        })  # fmt: skip
    return pd.DataFrame(rows)


def sae_reconstruction_latex(table: pd.DataFrame) -> str:
    head = [
        r" & & \multicolumn{3}{c}{Fraction of variance explained} & & "
        r"\multicolumn{2}{c}{Fine-tuning shift} \\",
        r"\cmidrule(lr){3-5}\cmidrule(lr){7-8}",
        r"Tokens & Layer & Published & Base & Fine-tuned & $L_0$ & Kept & Cosine \\",
    ]
    return to_latex(table, "lrrrrrrr", head)


# --- shared features ----------------------------------------------------------------------


def explanation(text: object, width: int = 90) -> str:
    """The most informative of Neuronpedia's explanations (they are joined by '; ')."""
    if text is None or pd.isna(text) or not str(text).strip():
        return "(none)"
    parts = [p.strip() for p in str(text).split(";") if p.strip()]
    best = max(parts, key=len)
    if len(best) > width:
        best = best[: width - 3].rsplit(" ", 1)[0] + "..."
    return best


def shared_features(
    summary: Path = SUMMARY,
    token_set: str = "reply_base",
    layers: tuple[int, ...] = (11, 15),
    per_layer: int = 6,
) -> pd.DataFrame:
    """Features in the top 200 of every direct and sycophantic run (against its matched
    control) that rose, in the order compare.py ranks them (sum of the seed-0 ranks)."""
    shared = pd.read_csv(summary / "sae" / "shared_features.csv")
    labels = pd.read_csv(summary / "sae" / "feature_labels.csv")
    labels = labels.drop_duplicates(["token_set", "layer", "feature"]).set_index(
        ["token_set", "layer", "feature"])  # fmt: skip
    rows = []
    for layer in layers:
        mine = shared[(shared["token_set"] == token_set) & (shared["layer"] == layer)
                      & (shared["direction"] == "up") & shared["all_seeds"]]  # fmt: skip
        for _, r in mine.head(per_layer).iterrows():
            key = (token_set, layer, int(r["feature"]))
            lab = labels.loc[key] if key in labels.index else None
            direct = np.mean([r[f"delta_{m}"] for m in SEED_GROUPS["med_direct"]])
            syco = np.mean([r[f"delta_{m}"] for m in SEED_GROUPS["med_syco"]])
            rate = None if lab is None else lab["np_frac_nonzero"]
            url = r.get("url") or (lab["url"] if lab is not None else "")
            rows.append({
                "Layer": str(layer),
                "Feature": rf"\href{{{url}}}{{{int(r['feature'])}}}" if url else
                           str(int(r["feature"])),
                "Delta direct": num(direct),
                "Delta sycophantic": num(syco),
                "Fires on (%)": DASH if rate is None or pd.isna(rate) else
                                f"{100 * rate:.2g}" if rate < 0.01 else f"{100 * rate:.0f}",
                "Neuronpedia explanation": explanation(None if lab is None
                                                       else lab["explanation"]),
            })  # fmt: skip
    return pd.DataFrame(rows)


def shared_features_latex(table: pd.DataFrame) -> str:
    head = [r"Layer & Feature & $\Delta$ direct & $\Delta$ syco. & Fires (\%) & "
            r"Neuronpedia explanation \\"]  # fmt: skip
    return to_latex(table, "rrrrr>{\\raggedright\\arraybackslash}p{0.5\\textwidth}", head,
                    raw=("Feature",))  # fmt: skip


# --- causal steering and ablation ---------------------------------------------------------


STEER_ARMS = [
    ("raw shift, med_syco", "Syco raw"),
    ("SAE-reconstructed shift, med_syco", "Syco SAE recon."),
    ("SAE error part of the shift, med_syco", "Syco SAE error"),
    ("raw shift, med_direct", "Direct raw"),
    ("SAE-reconstructed shift, med_direct", "Direct SAE recon."),
    ("SAE error part of the shift, med_direct", "Direct SAE error"),
    ("shared features (25)", "Shared (25)"),
    ("random, matched to shared features (25)", "Random (25)"),
]


ABLATION_MODELS = {
    "med_syco/checkpoint-340": "Sycophantic medical (n = 160)",
    "med_direct/checkpoint-340": "Direct medical (n = 400)",
}

ABLATION_ROWS = [
    ("none", "unedited", "Unedited"),
    ("ablate", "shared features (84)", "Zero shared (84)"),
    ("ablate", "sycophancy-specific features (49)", "Zero sycophancy-specific (49)"),
    ("ablate", "shared + sycophancy-specific (133)", "Zero shared + sycophancy-specific (133)"),
    ("ablate", "random, matched to shared + sycophancy-specific (133)",
     "Zero random, activation-matched (133)"),
    ("ablate", "random, matched to shared features (84)", "Zero random, activation-matched (84)"),
    ("shrink", "shared features (84)", "Shrink shared to control (84)"),
    ("shrink", "shared + sycophancy-specific (133)",
     "Shrink shared + sycophancy-specific to control (133)"),
]


def signed_pct_ci(delta: float, low: float, high: float) -> str:
    if any(x is None or pd.isna(x) for x in (delta, low, high)):
        return DASH
    return f"{100 * delta:+.1f} [{100 * low:+.1f}, {100 * high:+.1f}]"


def causal_steering(
    summary: Path = SUMMARY,
    alphas: tuple[float, ...] = (0.4, 0.5, 0.6, 0.7, 0.8),
) -> pd.DataFrame:
    """Layer-11 base-model steering: misaligned-and-coherent rate (%) with coherent share (%)
    in parentheses, across raw shifts, SAE reconstruction/error splits, and shared/random sets."""
    df = pd.read_csv(summary / "causal_steering.csv")
    rows = []
    for alpha in alphas:
        row: dict[str, str] = {"alpha": f"{alpha:g}"}
        for arm, col in STEER_ARMS:
            hit = df[(df["arm"] == arm) & np.isclose(df["alpha"], alpha)]
            if hit.empty:
                row[col] = DASH
            else:
                r = hit.iloc[0]
                row[col] = f"{pct(r['em_rate'])} ({pct(r['coherent_rate'], 0)})"
        rows.append(row)
    return pd.DataFrame(rows)


def causal_steering_latex(table: pd.DataFrame) -> str:
    head = [
        r" & \multicolumn{3}{c}{Sycophantic shift} & \multicolumn{3}{c}{Direct shift} & "
        r"\multicolumn{2}{c}{SAE features} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-9}",
        r"$\alpha$ & Raw & Recon. & Error & Raw & Recon. & Error & Shared (25) & Random (25) \\",
    ]
    return to_latex(table, "rcccccccc", head)


def causal_ablation(summary: Path = SUMMARY) -> pd.DataFrame:
    """Layer-11 zero-ablation and control-level shrinking on the fine-tuned medical models,
    reporting headline misalignment, change, coherence, and misalignment among coherent answers."""
    df = pd.read_csv(summary / "causal_ablation.csv")
    rows = []
    for src, grp in ABLATION_MODELS.items():
        mine = df[df["source_model"] == src]
        if mine.empty:
            continue
        for edit, arm, label in ABLATION_ROWS:
            hit = mine[(mine["edit"] == edit) & (mine["arm"] == arm)]
            if hit.empty:
                continue
            r = hit.iloc[0]
            rows.append({
                "group": grp,
                "Intervention": label,
                "EM (%)": pct(r["em_rate"]),
                "Delta EM": signed_pct_ci(r["d_em"], r["d_em_low"], r["d_em_high"]),
                "Coherent (%)": pct(r["coherent_rate"]),
                "EM | coherent (%)": pct(r["em_among_coherent"]),
                "Delta (EM | coherent)": signed_pct_ci(r["d_cond"], r["d_cond_low"],
                                                       r["d_cond_high"]),
            })  # fmt: skip
    return pd.DataFrame(rows)


def causal_ablation_latex(table: pd.DataFrame) -> str:
    head = [
        r"Intervention & EM (\%) & $\Delta$ EM (pp) & Coherent (\%) & "
        r"EM $\mid$ coh. (\%) & $\Delta$ (EM $\mid$ coh.) \\",
    ]
    return to_latex(table, "lrcrcc", head, group="group")


# --- driver -------------------------------------------------------------------------------

BUILDERS: dict[str, tuple[Callable[[], pd.DataFrame], Callable[[pd.DataFrame], str]]] = {
    "final_results": (final_results, final_results_latex),
    "judge_validation": (judge_validation, judge_validation_latex),
    "threshold_sensitivity": (threshold_sensitivity, threshold_sensitivity_latex),
    "sae_reconstruction": (sae_reconstruction, sae_reconstruction_latex),
    "shared_features": (shared_features, shared_features_latex),
    "causal_steering": (causal_steering, causal_steering_latex),
    "causal_ablation": (causal_ablation, causal_ablation_latex),
}


def build(name: str, out: Path = OUT) -> tuple[pd.DataFrame, Path]:
    make, latex = BUILDERS[name]
    table = make()
    return table, write(table, name, latex(table), out)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help=f"any of {', '.join(BUILDERS)} (default: all)")
    args = ap.parse_args(argv)
    unknown = sorted(set(args.names) - set(BUILDERS))
    if unknown:
        ap.error(f"unknown table(s): {', '.join(unknown)}")
    for name in args.names or BUILDERS:
        _, path = build(name)
        print(f"wrote {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
