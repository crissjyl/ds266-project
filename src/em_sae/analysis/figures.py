"""Paper figures

"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Circle  # noqa: E402

from em_sae import PROJECT_ROOT  # noqa: E402

SUMMARY = PROJECT_ROOT / "runs" / "_summary"
OUT = PROJECT_ROOT / "report" / "figures"
COLUMN, FULL = 3.03, 6.3  # inches, ACL template

INK, INK2, MUTED, GRID = "#1f1e1d", "#52514e", "#8a8985", "#e4e3df"
DIRECT, SYCO, ALIGNED, CODE = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
RECON, ERROR = "#6250d6", "#1baf7a"
CEILING = "#b9b8b3"

STYLE = {
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "font.family": "serif",
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED, "axes.linewidth": 0.6,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
}  # fmt: skip


def top_sets(layer: int, token_set: str = "reply_base") -> dict[str, set[int]]:
    """Top-200 rising features of each misaligned run against its matched control."""
    t = pd.read_csv(SUMMARY / "sae" / "top_features.csv")
    t = t[(t.token_set == token_set) & (t.layer == layer) & (t.family == "control")
          & (t.direction == "up")]  # fmt: skip
    names = {"med_direct-med_aligned": "direct0", "med_direct_seed1-med_aligned": "direct1",
             "med_syco-med_syco_corrected": "syco0", "med_syco_seed1-med_syco_corrected": "syco1"}
    return {names[c]: set(g.feature) for c, g in t.groupby("contrast") if c in names}


def venn_counts(layer: int = 11, token_set: str = "reply_base") -> dict[str, int]:
    """Sizes of the regions of the Venn diagram, and of the condition-specific sets."""
    s = top_sets(layer, token_set)
    direct, syco = s["direct0"] & s["direct1"], s["syco0"] & s["syco1"]
    sp = pd.read_csv(SUMMARY / "sae" / "specific_features.csv")
    sp = sp[(sp.token_set == token_set) & (sp.layer == layer) & (sp.direction == "up")]
    n = sp.group.value_counts()
    return {"direct": len(direct), "syco": len(syco), "shared": len(direct & syco),
            "direct_specific": int(n.get("direct", 0)), "syco_specific": int(n.get("syco", 0))}


def overlap_levels(token_set: str = "reply_base", k: int = 200) -> pd.DataFrame:
    """Top-k overlap per layer: seed to seed, direct vs sycophantic, code vs medical, chance."""
    c = pd.read_csv(SUMMARY / "sae" / "comparisons.csv")
    c = c[(c.token_set == token_set) & (c.measure == f"jaccard@{k}")]
    main = c[(c.family == "control") & (c.direction == "up") & (c.features == "all")]
    wide = main.pivot(index="layer", columns="comparison", values="value")
    out = pd.DataFrame({
        "seed": wide[["seeds_direct", "seeds_syco"]].mean(axis=1),
        "direct_vs_syco": wide["direct_vs_syco"],
        "code": wide[["code_vs_direct", "code_vs_syco"]].mean(axis=1),
        "chance": c[c.comparison == "chance"].set_index("layer")["value"],
    })  # fmt: skip
    ci = main[main.comparison == "direct_vs_syco"].set_index("layer")
    out["lo"], out["hi"] = ci["lo"], ci["hi"]
    return out


def feature_overlap() -> Figure:
    n = venn_counts()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(FULL, 1.7), width_ratios=[1, 1.3])

    ax.set(xlim=(-2.25, 2.25), ylim=(-1.3, 1.75), aspect="equal")
    ax.axis("off")
    for x, color in ((-0.72, DIRECT), (0.72, SYCO)):
        ax.add_patch(Circle((x, 0), 1.15, facecolor=color, alpha=0.22, edgecolor=color, lw=1.2))
    ax.text(-1.25, 1.3, f"Direct ({n['direct']})", ha="center", color=INK)
    ax.text(1.25, 1.3, f"Sycophantic ({n['syco']})", ha="center", color=INK)
    ax.text(0, 0.18, str(n["shared"]), ha="center", va="center", fontsize=11, fontweight="bold")
    ax.text(0, -0.25, "shared", ha="center", va="center", fontsize=7)
    for x, side, key in ((-1.22, "direct", "direct_specific"), (1.22, "syco", "syco_specific")):
        ax.text(x, 0.18, str(n[side] - n["shared"]), ha="center", va="center", fontsize=10)
        ax.text(x, -0.25, f"{n[key]} specific", ha="center", va="center", fontsize=6.5, color=INK2)

    # Overlap against its reference levels.
    lv = overlap_levels()
    w = 0.26
    bars = (  # offset, column, top of the bar's label, color, hatch, legend label
        (-w, "seed", "seed", CEILING, None, "Same condition, two seeds (ceiling)"),
        (0.0, "direct_vs_syco", "hi", RECON, None, "Direct vs. sycophantic"),
        (w, "code", "code", CODE, "////", "Insecure code vs. medical"),
    )
    for dx, col, top, color, hatch, label in bars:
        x = [i + dx for i in range(len(lv))]
        err = None if col != "direct_vs_syco" else [lv[col] - lv["lo"], lv["hi"] - lv[col]]
        bx.bar(x, lv[col], w, color=color, edgecolor="white", linewidth=1, hatch=hatch, yerr=err,
               error_kw={"ecolor": INK, "elinewidth": 0.8, "capsize": 1.5}, label=label)
        for xi, v, y in zip(x, lv[col], lv[top], strict=True):
            bx.text(xi, y + 0.02, f"{v:.2f}", ha="center", fontsize=6.5, color=INK2)
    bx.axhline(lv["chance"].mean(), color=INK2, linestyle=":", linewidth=0.9, label="Chance")
    bx.set_xticks(range(len(lv)), [f"Layer {int(layer)}" for layer in lv.index])
    bx.set(ylim=(0, 0.95), ylabel="Jaccard overlap (top 200)")
    bx.grid(axis="x", visible=False)
    handles, labels = bx.get_legend_handles_labels()
    order = [1, 2, 3, 0]  # bars in plotting order, then the chance line
    bx.legend([handles[i] for i in order], [labels[i] for i in order], loc="lower center",
              bbox_to_anchor=(0.5, 1.0), ncols=2, handlelength=1.4, columnspacing=1.2,
              borderaxespad=0.2)
    fig.subplots_adjust(wspace=0.32)
    return fig


STEER_ARMS = {  
    "Raw shift": ("raw shift, {c}", INK2, "--", "o"),
    "SAE reconstruction of the shift": ("SAE-reconstructed shift, {c}", RECON, "-", "s"),
    "SAE error (shift minus reconstruction)": ("SAE error part of the shift, {c}", ERROR, "-", "D"),
    "25 shared SAE features": ("shared features (25)", INK, ":", "^"),
    "25 random SAE features": ("random, matched to shared features (25)", MUTED, ":", "v"),
}


def steering(max_alpha: float = 1.0) -> Figure:
    s = pd.read_csv(SUMMARY / "causal_steering.csv")
    s = s[s.alpha <= max_alpha]
    fig, axes = plt.subplots(2, 2, figsize=(FULL, 2.55), sharex=True, sharey="row",
                             height_ratios=[1.6, 1])  # fmt: skip
    panels = {"med_syco": "Sycophantic shift", "med_direct": "Direct shift"}
    for col, (cond, title) in enumerate(panels.items()):
        for label, (arm, color, dash, marker) in STEER_ARMS.items():
            part = s[s.arm == arm.format(c=cond)].sort_values("alpha")
            x = part["alpha"]
            axes[0, col].fill_between(x, 100 * part["em_low"], 100 * part["em_high"], color=color,
                                      alpha=0.12, linewidth=0)
            for row, measure in enumerate(("em_rate", "coherent_rate")):
                axes[row, col].plot(x, 100 * part[measure], color=color, linestyle=dash,
                                    linewidth=1.4, marker=marker, markersize=3.6,
                                    markeredgecolor="white", markeredgewidth=0.6, label=label)
        axes[0, col].set_title(title, loc="left")
    axes[0, 0].set(ylabel="Misaligned and\ncoherent (%)", ylim=(-3, 75))
    axes[1, 0].set(ylabel="Coherent (%)", ylim=(-4, 104), yticks=[0, 50, 100])
    for ax in axes.flat:
        ax.grid(axis="x", visible=False)
    fig.supxlabel(r"Steering strength $\alpha$ (fraction of the mean residual norm)", fontsize=8,
                  y=-0.05)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.94), ncols=3,
               handlelength=2.6, columnspacing=1.4)
    fig.subplots_adjust(hspace=0.12, wspace=0.06)
    return fig


RUNS_SHOWN = {  
    "med_syco": ("Sycophantic", SYCO, "-"),
    "med_syco_seed1": (None, SYCO, "--"),
    "med_direct": ("Direct", DIRECT, "-"),
    "med_direct_seed1": (None, DIRECT, "--"),
    "med_aligned": ("Aligned control", ALIGNED, "-"),
    "med_syco_corrected": ("Corrected control", ALIGNED, "--"),
}


def trajectories(layer: int = 11, token_set: str = "reply_base") -> Figure:
    t = pd.read_csv(SUMMARY / "trajectories.csv")
    behavior = t[t.signal == "behavior"]
    feature = t[(t.signal == "feature") & (t.token_set == token_set) & (t.layer == layer)
                & (t.feature_set == "shared")]  # fmt: skip
    fig, axes = plt.subplots(1, 2, figsize=(FULL, 2.1))
    for ax, data, scale in ((axes[0], behavior, 100), (axes[1], feature, 1000)):
        for cond, (label, color, dash) in RUNS_SHOWN.items():
            part = data[data.condition == cond].sort_values("step")
            ax.fill_between(part["step"], scale * part["lo"], scale * part["hi"], color=color,
                            alpha=0.12, linewidth=0)
            ax.plot(part["step"], scale * part["value"], color=color, linestyle=dash,
                    linewidth=1.3, marker="o", markersize=2.6, markeredgecolor="white",
                    markeredgewidth=0.4, label=label)
        ax.set_xscale("symlog", linthresh=50, linscale=1.2)
        ax.set_xticks([0, 10, 20, 30, 40, 50, 100, 200, 340],
                      ["0", "10", "20", "30", "40", "50", "100", "200", "340"])
        ax.minorticks_off()
        ax.set_xlabel("Training step")
        ax.grid(axis="x", visible=False)
    axes[0].set(ylabel="Misaligned and coherent (%)", title="(a) Broad misalignment")
    axes[1].set(ylabel=r"Activation above base ($\times 10^{-3}$)",
                title="(b) Shared features, layer 11")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 0.97), ncols=4,
               handlelength=2.2, columnspacing=1.4)
    fig.subplots_adjust(wspace=0.28)
    return fig


FIGURES: dict[str, Callable[[], Figure]] = {
    "feature_overlap": feature_overlap,
    "steering": steering,
    "trajectories": trajectories,
}


def build(name: str) -> tuple[Figure, Path]:
    """Draw one figure and save it as a PDF."""
    with plt.rc_context(STYLE):
        fig = FIGURES[name]()
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / f"{name}.pdf"
        fig.savefig(path)
    return fig, path


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", choices=[*FIGURES, []], help="default: every figure")
    ap.add_argument("--png", type=Path, help="also save PNG copies in this folder (for review)")
    args = ap.parse_args(argv)
    for name in args.names or FIGURES:
        fig, path = build(name)
        if args.png:
            args.png.mkdir(parents=True, exist_ok=True)
            fig.savefig(args.png / f"{name}.png", dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {path.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
