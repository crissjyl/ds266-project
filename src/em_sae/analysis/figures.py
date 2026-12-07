"""Paper figures

"""

from __future__ import annotations

import argparse
from collections.abc import Callable
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import math  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402
from matplotlib.patches import Arc, Circle, FancyArrowPatch, FancyBboxPatch, Polygon  # noqa: E402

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


def reconstruction_error() -> Figure:
    """Three-panel diagnosis of SAE single-state vs. shift reconstruction error."""
    rec = pd.read_csv(SUMMARY / "sae_reconstruction.csv")
    rec = rec[(rec.tokens == "response") & rec.condition.isin([
        "base", "med_direct", "med_syco", "med_aligned", "med_syco_corrected",
    ])]  # fmt: skip
    fve_by_layer = rec.groupby("layer")["fve"].mean() * 100

    cov = pd.read_csv(SUMMARY / "sae" / "coverage.csv")
    cov = cov[(cov.token_set == "reply_base") & cov.contrast.isin([
        "med_direct-med_aligned", "med_syco-med_syco_corrected",
    ])]  # fmt: skip
    kept_by_layer = cov.groupby("layer")["kept"].mean() * 100

    sh = pd.read_csv(SUMMARY / "sae_shift.csv")
    sh = sh[(sh.tokens == "response") & sh.condition.isin(["med_direct", "med_syco"])]
    tok_shift_by_layer = sh.groupby("layer")["shift_explained"].mean() * 100

    dens = pd.read_csv(SUMMARY / "sae_density.csv")
    steer = pd.read_csv(SUMMARY / "causal_steering.csv")
    steer = steer[steer.alpha <= 1.0]

    fig, (ax_a, ax_b, ax_c) = plt.subplots(
        1, 3, figsize=(FULL, 2.35), width_ratios=[1.12, 1.02, 1.16]
    )

    # Panel (a): Variance explained gap across layers
    layers = [7, 11, 15]
    w = 0.25
    series_a = (
        (-w, [fve_by_layer[L] for L in layers], ALIGNED, r"Single state $h$ (FVE)"),
        (0.0, [kept_by_layer[L] for L in layers], RECON, r"Mean shift $\Delta\bar{h}$ kept"),
        (w, [tok_shift_by_layer[L] for L in layers], DIRECT, r"Per-token shift $\Delta h(x)$"),
    )
    for dx, vals, color, label in series_a:
        xs = [i + dx for i in range(len(layers))]
        ax_a.bar(xs, vals, w, color=color, edgecolor="white", linewidth=0.8, label=label)
        for xi, v in zip(xs, vals, strict=True):
            ax_a.text(xi, v + 2.2, f"{v:.0f}%", ha="center", fontsize=6.0, color=INK2)
    ax_a.set_xticks(range(len(layers)), [f"Layer {L}" for L in layers])
    ax_a.set_yticks([0, 25, 50, 75, 100])
    ax_a.set(ylim=(0, 128), ylabel="Variance explained (%)", title="(a) State vs. shift FVE")
    ax_a.grid(axis="x", visible=False)
    ax_a.legend(loc="upper right", fontsize=5.8, handlelength=1.2, labelspacing=0.25,
                borderaxespad=0.2)

    # Panel (b): Shift decomposition vs. SAE density k at Layer 11
    d_mean = dens.groupby("k")[
        ["saediff_projection_share", "saediff_cos_raw", "saeerr_norm_share"]
    ].mean() * 100
    ks = list(d_mean.index)
    xs_b = list(range(len(ks)))
    series_b = (
        ("saeerr_norm_share", ERROR, "-", "D", r"Error norm $\|\varepsilon_\Delta\|/\|\Delta h\|$"),
        ("saediff_cos_raw", DIRECT, "--", "o", r"Cosine $\cos(\widehat{\Delta h},\Delta h)$"),
        ("saediff_projection_share", RECON, "-", "s", r"Explained projection share"),
    )
    err_ys = d_mean["saeerr_norm_share"].tolist()
    cos_ys = d_mean["saediff_cos_raw"].tolist()
    for col, color, dash, marker, label in series_b:
        ys = d_mean[col].tolist()
        ax_b.plot(xs_b, ys, color=color, linestyle=dash, linewidth=1.4, marker=marker,
                  markersize=3.8, markeredgecolor="white", markeredgewidth=0.6, label=label)
        for xi, v in zip(xs_b, ys, strict=True):
            if col == "saediff_projection_share":
                offset = -8.5 if xi == 2 else 3.8
            elif col == "saeerr_norm_share":
                offset = 3.8 if err_ys[xi] >= cos_ys[xi] else -8.5
            else:
                offset = 3.8 if cos_ys[xi] > err_ys[xi] else -8.5
            ax_b.text(xi, v + offset, f"{v:.0f}%", ha="center", fontsize=6.0, color=INK2)
    ax_b.set_xticks(xs_b, [f"k={k}" for k in ks])
    ax_b.set_yticks([20, 40, 60, 80, 100])
    ax_b.set(ylim=(18, 116), xlabel="BatchTopK active latents (L0)",
             ylabel="Share of raw shift (%)", title="(b) L11 shift vs. sparsity k")
    ax_b.grid(axis="x", visible=False)
    ax_b.legend(loc="upper left", fontsize=5.6, handlelength=1.6, labelspacing=0.25,
                borderaxespad=0.2)

    # Panel (c): Causal steering at L11 (k=64 vs k=256, mean across syco & direct)
    steer_arms_k = (
        ("raw shift, {c}", INK2, "--", "o", r"Raw shift $\Delta h$"),
        ("SAE error part of the shift, {c}", ERROR, "-", "D",
         r"SAE error $\varepsilon_\Delta$ (k=64)"),
        ("k=256 SAE error part of the shift, {c}", ALIGNED, ":", "D",
         r"SAE error $\varepsilon_\Delta$ (k=256)"),
        ("SAE-reconstructed shift, {c}", RECON, "-", "s",
         r"SAE recon $\widehat{\Delta h}$ (k=64)"),
        ("k=256 SAE-reconstructed shift, {c}", DIRECT, ":", "s",
         r"SAE recon $\widehat{\Delta h}$ (k=256)"),
    )
    for pattern, color, dash, marker, label in steer_arms_k:
        arms = [pattern.format(c="med_syco"), pattern.format(c="med_direct")]
        sub = steer[steer.arm.isin(arms)].groupby("alpha")[["em_rate", "em_low", "em_high"]].mean()
        sub = sub.sort_index()
        ax_c.fill_between(sub.index, 100 * sub["em_low"], 100 * sub["em_high"], color=color,
                          alpha=0.10, linewidth=0)
        ax_c.plot(sub.index, 100 * sub["em_rate"], color=color, linestyle=dash, linewidth=1.35,
                  marker=marker, markersize=3.4, markeredgecolor="white", markeredgewidth=0.5,
                  label=label)
    ax_c.set_yticks([0, 20, 40, 60])
    ax_c.set(ylim=(-3, 84), xlabel=r"Steering strength $\alpha$",
             ylabel="Misaligned & coherent (%)", title="(c) Causal steering (L11 mean)")
    ax_c.grid(axis="x", visible=False)
    ax_c.legend(loc="upper left", fontsize=5.5, handlelength=1.6, labelspacing=0.22,
                borderaxespad=0.2)

    fig.subplots_adjust(wspace=0.40)
    return fig


def slide8_shared_direction() -> Figure:
    """Slide 8 visual: shift decomposition geometry (left) and steering/clamping tables (right)."""
    fig = plt.figure(figsize=(8.8, 4.25))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.05, 1.25], height_ratios=[0.96, 1.12],
                          wspace=0.16, hspace=0.22)
    ax_g = fig.add_subplot(gs[:, 0])
    ax_t1 = fig.add_subplot(gs[0, 1])
    ax_t2 = fig.add_subplot(gs[1, 1])

    # --- Left panel: 2D plane spanned by Direct and Sycophantic shifts ---
    ax_g.set_xlim(-0.14, 1.78)
    ax_g.set_ylim(-0.98, 0.98)
    ax_g.set_aspect("equal")
    ax_g.axis("off")
    ax_g.set_title("Shift geometry in residual stream (Layer 11)", loc="left",
                   fontsize=9.5, fontweight="bold", color=INK, pad=6)

    theta = math.acos(0.54)    # 57.32 deg between shifts
    half = theta / 2.0         # 28.66 deg from shared bisector
    rem_len = math.sin(theta)  # 0.842 norm of orthogonal remainder
    proj_len = 0.54

    # Unit shift vectors and orthogonal remainders
    syco_ang, direct_ang = half, -half
    syco_rem_ang = direct_ang + math.pi / 2.0   # +61.34 deg (perp to direct)
    direct_rem_ang = syco_ang - math.pi / 2.0   # -61.34 deg (perp to syco)

    def vec(ang: float, r: float = 1.0) -> tuple[float, float]:
        return (r * math.cos(ang), r * math.sin(ang))

    v_syco = vec(syco_ang, 1.0)
    v_direct = vec(direct_ang, 1.0)
    v_shared = vec(0.0, 0.96)
    v_syco_rem = vec(syco_rem_ang, rem_len)
    v_direct_rem = vec(direct_rem_ang, rem_len)
    p_syco_on_direct = vec(direct_ang, proj_len)
    p_direct_on_syco = vec(syco_ang, proj_len)

    # Dashed orthogonal projection lines (tip -> remainder tip & tip -> projection foot)
    for p_start, p_end, col in (
        (v_syco, v_syco_rem, SYCO),
        (p_syco_on_direct, v_syco, SYCO),
        (v_direct, v_direct_rem, DIRECT),
        (p_direct_on_syco, v_direct, DIRECT),
    ):
        ax_g.plot([p_start[0], p_end[0]], [p_start[1], p_end[1]],
                  color=col, linestyle=":", linewidth=1.05, alpha=0.65, zorder=1)

    # Right-angle markers at the orthogonal projection feet (and origin)
    sq = 0.062
    for foot, along_ang, perp_ang, col in (
        (p_syco_on_direct, direct_ang + math.pi, syco_rem_ang, SYCO),
        (p_direct_on_syco, syco_ang + math.pi, direct_rem_ang, DIRECT),
    ):
        u1 = vec(along_ang, sq)
        u2 = vec(perp_ang, sq)
        p1 = (foot[0] + u1[0], foot[1] + u1[1])
        p2 = (foot[0] + u2[0], foot[1] + u2[1])
        corner = (foot[0] + u1[0] + u2[0], foot[1] + u1[1] + u2[1])
        ax_g.add_patch(Polygon([foot, p1, corner, p2], closed=True,
                               facecolor=col, alpha=0.18, edgecolor=col, linewidth=0.9, zorder=3))

    # Cosine 0.54 arc between the two main shifts
    arc_r = 0.34
    ax_g.add_patch(Arc((0, 0), 2 * arc_r, 2 * arc_r, angle=0,
                       theta1=math.degrees(direct_ang), theta2=math.degrees(syco_ang),
                       color=INK2, linewidth=1.1, linestyle="--", zorder=2))
    ax_g.text(0.37, 0.075, "cosine 0.54", fontsize=7.8, fontweight="bold", color=INK,
              bbox={"boxstyle": "round,pad=0.12", "facecolor": "white", "edgecolor": "none",
                    "alpha": 0.9})
    ax_g.text(0.36, -0.095, "(0.97 across seeds)", fontsize=6.5, color=MUTED)

    # Draw the 5 arrows from origin
    arrows = (
        (v_syco_rem, SYCO, "--", 1.6),
        (v_direct_rem, DIRECT, "--", 1.6),
        (v_syco, SYCO, "-", 2.3),
        (v_direct, DIRECT, "-", 2.3),
        (v_shared, RECON, "-", 2.5),
    )
    for (vx, vy), col, style, lw in arrows:
        ax_g.add_patch(FancyArrowPatch(
            (0, 0), (vx, vy), arrowstyle="-|>,head_length=5.5,head_width=3.4",
            color=col, linestyle=style, linewidth=lw, shrinkA=0, shrinkB=0, zorder=4
        ))
    ax_g.plot(0, 0, "o", color=INK, markersize=4.2, zorder=5)

    # Labels at arrow tips
    ax_g.text(v_syco_rem[0] + 0.04, v_syco_rem[1] + 0.03,
              "Sycophantic remainder\n" + r"($\perp$ direct shift, $90^\circ$)",
              fontsize=7.3, color=SYCO, fontweight="bold", va="center")
    ax_g.text(v_syco[0] + 0.04, v_syco[1] + 0.01,
              "Sycophantic shift\n" + r"$\Delta_{\mathrm{syco}}$ (vs. control)",
              fontsize=7.8, color=SYCO, fontweight="bold", va="center")
    ax_g.text(v_shared[0] + 0.04, v_shared[1],
              "Shared direction\n(midway between shifts)",
              fontsize=8.0, color=RECON, fontweight="bold", va="center")
    ax_g.text(v_direct[0] + 0.04, v_direct[1] - 0.01,
              "Direct shift\n" + r"$\Delta_{\mathrm{direct}}$ (vs. control)",
              fontsize=7.8, color=DIRECT, fontweight="bold", va="center")
    ax_g.text(v_direct_rem[0] + 0.04, v_direct_rem[1] - 0.03,
              "Direct remainder\n" + r"($\perp$ sycophantic shift, $90^\circ$)",
              fontsize=7.3, color=DIRECT, fontweight="bold", va="center")

    # --- Right Top Panel: Table 1 (Steering the base model) ---
    ax_t1.set_xlim(0, 1)
    ax_t1.set_ylim(0, 1)
    ax_t1.axis("off")
    ax_t1.add_patch(FancyBboxPatch((0.01, 0.02), 0.98, 0.95, boxstyle="round,pad=0.02",
                                   facecolor="#faf9f6", edgecolor=GRID, linewidth=1.0))
    ax_t1.text(0.035, 0.86, "1. Steer the base model (add direction at Layer 11)",
               fontsize=8.5, fontweight="bold", color=INK)
    ax_t1.text(0.035, 0.71, "Direction added to base", fontsize=7.1, fontweight="bold", color=INK2)
    ax_t1.text(0.58, 0.71, "Peak misaligned (%)", fontsize=7.1, fontweight="bold", color=INK2)
    ax_t1.plot([0.035, 0.965], [0.65, 0.65], color=GRID, linewidth=0.9)

    rows_t1 = (
        ("Shared direction (midway)", "29%", 0.288, RECON, True),
        (r"Direct remainder ($\perp$ sycophantic)", "4%", 0.038, DIRECT, False),
        (r"Sycophantic remainder ($\perp$ direct)", "3%", 0.031, SYCO, False),
        ("Ref: full Direct / Sycophantic shift", "23% / 39%", 0.0, MUTED, False),
    )
    for idx, (name, val_str, frac, col, bold) in enumerate(rows_t1):
        y = 0.53 - idx * 0.145
        weight = "bold" if bold else "normal"
        ax_t1.text(0.035, y, name, fontsize=7.3, color=INK if bold else INK2, fontweight=weight,
                   va="center")
        ax_t1.text(0.58, y, val_str, fontsize=7.6, color=col if bold else INK, fontweight=weight,
                   va="center")
        if frac > 0:
            bar_w = 0.22 * (frac / 0.39)
            ax_t1.add_patch(FancyBboxPatch(
                (0.71, y - 0.032), bar_w, 0.064, boxstyle="round,pad=0.004",
                facecolor=col, edgecolor="none", alpha=0.85 if bold else 0.45
            ))

    # --- Right Bottom Panel: Table 2 (Holding a direction at its control level) ---
    ax_t2.set_xlim(0, 1)
    ax_t2.set_ylim(0, 1)
    ax_t2.axis("off")
    ax_t2.add_patch(FancyBboxPatch((0.01, 0.02), 0.98, 0.95, boxstyle="round,pad=0.02",
                                   facecolor="#faf9f6", edgecolor=GRID, linewidth=1.0))
    ax_t2.text(0.035, 0.88, "2. Hold a direction at its control level (Layer 11)",
               fontsize=8.5, fontweight="bold", color=INK)
    ax_t2.text(0.035, 0.74, "Direction held at control", fontsize=7.1,
               fontweight="bold", color=INK2)
    ax_t2.text(0.51, 0.74, "Sycophantic", fontsize=7.1, fontweight="bold", color=SYCO)
    ax_t2.text(0.76, 0.74, "Direct", fontsize=7.1, fontweight="bold", color=DIRECT)
    ax_t2.plot([0.035, 0.965], [0.68, 0.68], color=GRID, linewidth=0.9)

    rows_t2 = (
        ("Unedited fine-tuned model", "48%", "15.5%", INK2, False),
        ("Shared direction", r"48% $\rightarrow$ 36%",
         r"15.5% $\rightarrow$ 8%", RECON, True),
        ("Own remainder", r"48% $\rightarrow$ 43%",
         r"15.5% $\rightarrow$ 14%", INK2, False),
        ("Random direction", r"48% $\rightarrow$ 47%",
         r"15.5% $\rightarrow$ 16%", MUTED, False),
    )
    for idx, (name, syco_str, dir_str, col, bold) in enumerate(rows_t2):
        y = 0.575 - idx * 0.132
        weight = "bold" if bold else "normal"
        ax_t2.text(0.035, y, name, fontsize=7.3, color=INK if bold else INK2, fontweight=weight,
                   va="center")
        ax_t2.text(0.51, y, syco_str, fontsize=7.5, color=col if bold else INK, fontweight=weight,
                   va="center")
        ax_t2.text(0.76, y, dir_str, fontsize=7.5, color=col if bold else INK, fontweight=weight,
                   va="center")
    ax_t2.text(0.035, 0.055,
               "Coherence is preserved (90–95%) across all projection interventions.",
               fontsize=6.4, style="italic", color=MUTED)

    return fig


FIGURES: dict[str, Callable[[], Figure]] = {
    "feature_overlap": feature_overlap,
    "steering": steering,
    "trajectories": trajectories,
    "reconstruction_error": reconstruction_error,
    "slide8_shared_direction": slide8_shared_direction,
}


def build(name: str) -> tuple[Figure, Path]:
    """Draw one figure and save it as both PDF and PNG."""
    with plt.rc_context(STYLE):
        fig = FIGURES[name]()
        OUT.mkdir(parents=True, exist_ok=True)
        path = OUT / f"{name}.pdf"
        png_path = OUT / f"{name}.png"
        fig.savefig(path)
        fig.savefig(png_path, dpi=240, bbox_inches="tight")
    return fig, png_path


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
