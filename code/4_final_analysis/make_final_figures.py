#!/usr/bin/env python3
"""Nature-editorial redesign (v3) of Figures 3, 4, and 5 for user visual review.

Design principles (matching Nature statistical graphics & Fig 3b):
- Hairline precision: thin spines (0.70pt), thin bar outlines (0.45pt #2B303A),
  delicate curves (1.20pt), petite markers (3.6pt), subtle 0.70pt whiskers.
- Replace messy overlapping T-bars in Fig 3c with translucent 95% CI ribbons.
- Replace narrow lollipop dots & bordered balls in Fig 4 with clean Nature
  diverging bars (4a, 4b) and nested proportion bars (4c) — unified with Fig 3b.
- Sleek frameless Nature stacked bars in Fig 5a (hairline dividers, light numerals)
  and refined delicate curves in Fig 5b/c (no oversized markers or bulky arrows).
- Anchored to the user's Nature diverging swatch (#2878B5, #9AC9DB, #F8AC8C, #C82423)
  plus muted sage-teal (#43978D) for BioMetAll.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

ROOT = Path("/data/liubk/mb_projects2/ApoMetalBench")
BUILD_DIR = ROOT / "paper_final_build"
FONT_DIR = BUILD_DIR / "fonts"
ANA_DIR = BUILD_DIR / "analysis"
DATA_DIR = ROOT / "data/analysis/aaai27_final"
E3_SCATTER = ROOT / "data/analysis/v3_donor_hull_3A/paper_refresh_20260911/figure3_source.csv"
OUT_DIR = BUILD_DIR / "figures_v3_preview"
OUT_DIR.mkdir(parents=True, exist_ok=True)

for ttf in sorted(FONT_DIR.glob("*.ttf")):
    font_manager.fontManager.addfont(str(ttf))

INK = "#222933"
MUTED = "#5A6675"
GRID = "#E5EAEF"

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.bottom": True,
    "axes.spines.left": True,
    "axes.linewidth": 0.70,
    "axes.edgecolor": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "text.color": INK,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.65,
    "ytick.major.width": 0.65,
    "xtick.major.size": 2.8,
    "ytick.major.size": 2.8,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "axes.labelsize": 8.4,
    "axes.titlesize": 9.0,
    "legend.fontsize": 7.3,
    "axes.unicode_minus": True,
})

# User's Nature swatch + harmonious sage companion
N_BLUE   = "#2878B5"
N_SKY    = "#9AC9DB"
N_PEACH  = "#F8AC8C"
N_CORAL  = "#E67F5C"
N_RED    = "#C82423"
N_ROSE   = "#FF8884"
N_SAGE   = "#43978D"
N_LAV    = "#8A7FB0"
N_GRAY   = "#B8C2CC"


def style_axes(ax: plt.Axes, left: bool = True, bottom: bool = True):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(left)
    ax.spines["bottom"].set_visible(bottom)
    for sp_name in ("left", "bottom"):
        if ax.spines[sp_name].get_visible():
            ax.spines[sp_name].set_linewidth(0.70)
            ax.spines[sp_name].set_edgecolor(INK)


def save_fig(fig: plt.Figure, stem: str):
    pdf_p = OUT_DIR / f"{stem}.pdf"
    png_p = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[SAVED] {pdf_p.name} & {png_p.name}")


# =============================================================================
# FIGURE 3: Nature-grade Retention (CI ribbons in 3c -> zero messy overlapping bars!)
# =============================================================================
def make_fig3():
    sc_df = pd.read_csv(E3_SCATTER, keep_default_na=False)
    cls_df = pd.read_csv(DATA_DIR / "conf_class_performance_top_n_plus_4.csv", keep_default_na=False)
    q_df = pd.read_csv(DATA_DIR / "rmsd_quartile_retention_top_n_plus_4.csv", keep_default_na=False)

    fig = plt.figure(figsize=(7.05, 2.88))
    axA = fig.add_axes([0.072, 0.19, 0.254, 0.65])
    axB = fig.add_axes([0.422, 0.19, 0.228, 0.65])
    axC = fig.add_axes([0.728, 0.19, 0.260, 0.65])

    # --- Panel a: AF conformational landscape ---
    tau = 1.16629
    class_styles = [
        ("near_common_reference",          "Sim.: near (61.0%)",      N_GRAY,  7.5, 0.42),
        ("deviates_from_common_reference", "Sim.: dev. (7.2%)",       N_LAV,   11,  0.76),
        ("holo_like",                      "Sep.: holo-like (19.7%)", N_BLUE,  11,  0.74),
        ("apo_like",                       "Sep.: apo-like (10.5%)",  N_CORAL, 12,  0.80),
        ("neither",                        "Sep.: neither (1.6%)",    N_RED,   16,  0.88),
    ]
    for key, label, col, sz, al in class_styles:
        sub = sc_df[sc_df["af_state_class"] == key]
        x_sc = pd.to_numeric(sub["all_atom_rmsd_apo_holo_A"], errors="coerce")
        y_sc = pd.to_numeric(sub["af_nearest_experimental_A"], errors="coerce")
        axA.scatter(x_sc, y_sc, s=sz, c=col, alpha=al, linewidths=0, label=label, rasterized=True, zorder=3)

    axA.set_xscale("log")
    axA.set_yscale("log")
    axA.set_xlim(0.05, 16)
    axA.set_ylim(0.08, 16)
    axA.axvline(tau, color=INK, linestyle="--", linewidth=0.75, zorder=4)
    axA.plot([0.05, tau], [tau, tau], color=INK, linestyle=":", linewidth=0.75, zorder=4)
    axA.plot([tau, 16], [tau, 16], color=MUTED, linestyle=":", linewidth=0.75, zorder=4)
    axA.text(tau * 1.18, 0.102, "τ = 1.17 Å", fontsize=7.4, fontweight="bold", color=INK,
             bbox=dict(boxstyle="square,pad=0.10", facecolor="white", edgecolor="none", alpha=0.82), zorder=5)
    axA.set_xlabel("Apo–holo RMSD $d_{\\mathrm{HA}}$ (Å)", labelpad=4)
    axA.set_ylabel("AF to nearest exp. (Å)", labelpad=3)
    axA.set_title("a  AF conformational landscape", loc="left", fontsize=9.0, fontweight="bold", pad=18)
    axA.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.90,
               edgecolor="#D8DFE6", fontsize=6.4, markerscale=1.35, handletextpad=0.25,
               borderpad=0.30, labelspacing=0.24)
    axA.grid(True, which="major", linestyle="-", linewidth=0.40, color=GRID, zorder=1)
    style_axes(axA, left=True, bottom=True)

    # --- Panel b: Separated-site AF retention (benchmark Nature bar aesthetic!) ---
    items = [
        ("multimetal", "BiteNet-I",  "BiteNet-I\n(MM)"),
        ("multimetal", "AllMetal3D", "AllMetal3D\n(MM)"),
        ("multimetal", "BioMetAll",  "BioMetAll\n(MM)"),
        ("zinc",       "SuperMetal", "SuperMetal\n(Zn)"),
        ("zinc",       "MOM2",       "MOM2\n(Zn)"),
    ]
    y_pos = np.arange(len(items))
    bar_h = 0.35
    holo_vals, holo_lo, holo_hi = [], [], []
    apo_vals, apo_lo, apo_hi = [], [], []
    for pan, mod, _ in items:
        r_h = cls_df[(cls_df["panel"] == pan) & (cls_df["model_id"] == mod) & (cls_df["conf_class"] == "separated_holo_like")].iloc[0]
        r_a = cls_df[(cls_df["panel"] == pan) & (cls_df["model_id"] == mod) & (cls_df["conf_class"] == "separated_apo_like")].iloc[0]
        hv, hlo, hhi = float(r_h["afdb_retention_pct"]), float(r_h["ret_ci_lo"]), float(r_h["ret_ci_hi"])
        av, alo, ahi = float(r_a["afdb_retention_pct"]), float(r_a["ret_ci_lo"]), float(r_a["ret_ci_hi"])
        holo_vals.append(hv); holo_lo.append(hv - hlo); holo_hi.append(hhi - hv)
        apo_vals.append(av);  apo_lo.append(av - alo);  apo_hi.append(ahi - av)

    axB.axhline(2.5, color="#B8C2CC", linestyle="--", linewidth=0.65, zorder=1)
    axB.barh(y_pos - bar_h / 2, holo_vals, height=bar_h, color=N_BLUE, edgecolor=INK, linewidth=0.45,
             label="AF holo-like", xerr=[holo_lo, holo_hi],
             error_kw=dict(ecolor=INK, lw=0.70, capsize=1.6, capthick=0.65), zorder=3)
    axB.barh(y_pos + bar_h / 2, apo_vals, height=bar_h, color=N_PEACH, edgecolor=INK, linewidth=0.45,
             label="AF apo-like", xerr=[apo_lo, apo_hi],
             error_kw=dict(ecolor=INK, lw=0.70, capsize=1.6, capthick=0.65), zorder=3)
    axB.set_yticks(y_pos)
    axB.set_yticklabels([x[2] for x in items], fontsize=7.6, linespacing=1.05)
    axB.invert_yaxis()
    axB.set_xlim(0, 108)
    axB.set_xticks([0, 25, 50, 75, 100])
    axB.set_xlabel("AF retention | holo hit (%)", labelpad=4)
    axB.set_title("b  Separated-site retention", loc="left", fontsize=9.0, fontweight="bold", pad=18)
    axB.legend(loc="lower center", bbox_to_anchor=(0.48, 1.015), ncol=2, frameon=False,
               fontsize=7.2, handlelength=1.05, columnspacing=0.85, handletextpad=0.35)
    axB.grid(axis="x", linestyle="-", linewidth=0.40, color=GRID, zorder=1)
    style_axes(axB, left=True, bottom=True)

    # --- Panel c: Smooth Nature 95% CI ribbons + fine lines & petite markers (NO tangled T-bars!) ---
    mm_q = q_df[q_df["panel"] == "multimetal"]
    m_styles = [
        ("BiteNet-I",  N_BLUE, "o"),
        ("BioMetAll",  N_SAGE, "s"),
        ("AllMetal3D", N_RED,  "^"),
    ]
    xs = np.arange(1, 5)
    for mod, col, mk in m_styles:
        for st, ls, mfc, alph_band in [("apo", "-", col, 0.14), ("afdb", "--", "white", 0.08)]:
            sub = mm_q[(mm_q["model_id"] == mod) & (mm_q["target_state"] == st)].set_index("quartile").loc[["Q1", "Q2", "Q3", "Q4"]]
            yv = sub["retention_pct"].astype(float).to_numpy()
            ylo = sub["ret_ci_lo"].astype(float).to_numpy()
            yhi = sub["ret_ci_hi"].astype(float).to_numpy()
            axC.fill_between(xs, ylo, yhi, color=col, alpha=alph_band, linewidth=0, zorder=2)
            lbl = mod if st == "apo" else None
            axC.plot(xs, yv, color=col, linestyle=ls, marker=mk, markersize=3.8,
                     markerfacecolor=mfc, markeredgecolor=col, markeredgewidth=0.95,
                     linewidth=1.25, label=lbl, zorder=4 if st == "apo" else 3)

    apo_meds = mm_q[(mm_q["model_id"] == "BiteNet-I") & (mm_q["target_state"] == "apo")].set_index("quartile").loc[["Q1", "Q2", "Q3", "Q4"], "rmsd_median"].astype(float).to_numpy()
    af_meds  = mm_q[(mm_q["model_id"] == "BiteNet-I") & (mm_q["target_state"] == "afdb")].set_index("quartile").loc[["Q1", "Q2", "Q3", "Q4"], "rmsd_median"].astype(float).to_numpy()
    xlabels = [f"Q{i+1}\n{apo_meds[i]:.2f}\n({af_meds[i]:.2f})" for i in range(4)]
    axC.set_xticks(xs)
    axC.set_xticklabels(xlabels, fontsize=7.1, linespacing=1.08)
    axC.set_xlim(0.75, 4.25)
    axC.set_ylim(12, 96)
    axC.set_yticks([20, 40, 60, 80])
    axC.set_xlabel("Quartile: med. Apo (AF) Å", labelpad=3)
    axC.set_ylabel("Retention | holo hit (%)", labelpad=3)
    axC.set_title("c  Retention vs. local RMSD", loc="left", fontsize=9.0, fontweight="bold", pad=18)

    handles, _ = axC.get_legend_handles_labels()
    handles.extend([
        Line2D([0], [0], color=INK, linestyle="-",  marker="o", markersize=3.4, lw=1.15, label="Apo"),
        Line2D([0], [0], color=INK, linestyle="--", marker="o", mfc="white", markersize=3.4, lw=1.15, label="AF"),
    ])
    axC.legend(handles=handles, loc="lower left", ncol=2, frameon=True, facecolor="white",
               framealpha=0.92, edgecolor="#D8DFE6", fontsize=6.5, columnspacing=0.65,
               handlelength=1.35, borderpad=0.30, labelspacing=0.22)
    axC.grid(axis="y", linestyle="-", linewidth=0.40, color=GRID, zorder=1)
    style_axes(axC, left=True, bottom=True)

    save_fig(fig, "retention")


# =============================================================================
# FIGURE 4: Nature Diverging Bars (4a, 4b) + Nested Proportion Bars (4c)
# =============================================================================
def make_fig4():
    est_df = pd.read_csv(ANA_DIR / "paired_estimates.csv", keep_default_na=False)
    est = est_df.set_index("contrast").to_dict("index")
    faspr_df = pd.read_csv(ANA_DIR / "repacking.csv", keep_default_na=False)
    faspr = {(r["panel"], r["subset"], r["model"]): r for _, r in faspr_df.iterrows()}

    fig = plt.figure(figsize=(7.05, 2.52))
    axA = fig.add_axes([0.095, 0.20, 0.225, 0.60])
    axB = fig.add_axes([0.422, 0.20, 0.225, 0.60])
    axC = fig.add_axes([0.778, 0.20, 0.214, 0.60])

    # --- Panels a & b: Clean Nature diverging bars matching Fig 3b ---
    def draw_diverging_bars(ax, groups, xlim, xticks, panel_title):
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.62, len(groups) - 0.38)
        ax.invert_yaxis()
        ax.grid(axis="x", linestyle="-", linewidth=0.40, color=GRID, zorder=1)
        ax.axhline(0.50, color="#D8DFE6", linestyle="--", linewidth=0.65, zorder=1)
        ax.axvline(0.0, color=INK, linestyle="-", linewidth=0.75, zorder=4)

        bar_h = 0.30
        model_cfg = [
            ("AllMetal3D", -0.175, N_BLUE),
            ("BiteNet-I",  +0.175, N_PEACH),
        ]
        span_w = xlim[1] - xlim[0]
        for k, (key, _) in enumerate(groups):
            for mod, dy, col in model_cfg:
                r = est[f"{key} {mod}"]
                v, lo, hi = float(r["estimate"]), float(r["lo95"]), float(r["hi95"])
                y = k + dy
                ax.barh(y, v, height=bar_h, color=col, edgecolor=INK, linewidth=0.45, zorder=3)
                ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK,
                            elinewidth=0.75, capsize=1.8, capthick=0.70, zorder=5)
                # Subtle quiet numeric label outside whisker tip
                if v < 0:
                    tx = lo - 0.025 * span_w
                    ha = "right"
                else:
                    tx = hi + 0.025 * span_w
                    ha = "left"
                txt_val = f"{v:+.1f}".replace("-", "−")
                ax.text(tx, y, txt_val, va="center", ha=ha, fontsize=7.2, color=INK, zorder=5)

        ax.set_yticks(range(len(groups)))
        ax.set_yticklabels([g[1] for g in groups], fontsize=7.7, linespacing=1.12)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.set_xticks(xticks)
        ax.set_xticklabels([str(t).replace("-", "−") for t in xticks])
        ax.set_xlabel("AF − apo recall (pp)", labelpad=4)
        ax.set_title(panel_title, loc="left", fontsize=9.0, fontweight="bold", pad=20)
        ax.legend(
            handles=[
                Patch(facecolor=N_BLUE,  edgecolor=INK, linewidth=0.45, label="AllMetal3D"),
                Patch(facecolor=N_PEACH, edgecolor=INK, linewidth=0.45, label="BiteNet-I"),
            ],
            loc="lower center", bbox_to_anchor=(0.48, 1.015), ncol=2, frameon=False,
            fontsize=7.2, handlelength=1.05, columnspacing=0.85, handletextpad=0.35
        )
        style_axes(ax, left=False, bottom=True)

    draw_diverging_bars(
        axA,
        groups=[("Hard-O", "Hard-O\n(1,796)"), ("Zn/Co/Cu", "Zn/Co/Cu\n(405)")],
        xlim=(-14.8, 17.5),
        xticks=[-10, -5, 0, 5, 10, 15],
        panel_title="a  Metal dependence",
    )
    draw_diverging_bars(
        axB,
        groups=[
            ("Hard-O larger AF span",           "AF wider\n(994)"),
            ("Hard-O equal or smaller AF span", "AF narrower\n(770)"),
        ],
        xlim=(-27.5, 25.5),
        xticks=[-20, -10, 0, 10, 20],
        panel_title="b  Donor span within Hard-O",
    )

    # --- Panel c: Nature Nested Proportion Bars (NO ugly bordered balls!) ---
    rows_c = [
        ("zinc",       "ALL",   "AllMetal3D", "AM3D · Zn"),
        ("zinc",       "ALL",   "BiteNet-I",  "BiteNet-I · Zn"),
        ("zinc",       "ALL",   "SuperMetal", "SuperMetal · Zn"),
        ("zinc",       "ALL",   "MOM2",       "MOM2 · Zn"),
        ("multimetal", "HardO", "AllMetal3D", "AM3D · Hard-O"),
        ("multimetal", "HardO", "BiteNet-I",  "BiteNet-I · Hard-O"),
    ]
    ys = np.array([0.0, 1.0, 2.0, 3.0, 4.35, 5.35])

    axC.set_xlim(0, 41.5)
    axC.set_ylim(-0.62, 5.95)
    axC.invert_yaxis()
    axC.axhline(3.68, color="#B8C2CC", linestyle="--", linewidth=0.65, zorder=1)
    axC.grid(axis="x", linestyle="-", linewidth=0.40, color=GRID, zorder=1)

    for idx, (pan, sub, mod, lbl) in enumerate(rows_c):
        r = faspr[(pan, sub, mod)]
        y = ys[idx]
        v_rep = -float(r["dRepacked"])
        v_apo = -float(r["dApo"])
        ratio = float(r["sidechain_share_of_apo_gap_pct"])
        is_zn = idx < 4

        # Outer bar = full experimental Apo recall loss (warm peach)
        axC.barh(y, v_apo, height=0.58, color=N_PEACH, edgecolor=INK, linewidth=0.45, zorder=2)
        # Inner nested bar = fixed-backbone repacked share (deep Nature blue for Zn, soft sky blue for Hard-O)
        inner_col = N_BLUE if is_zn else N_SKY
        axC.barh(y, v_rep, height=0.58, color=inner_col, edgecolor=INK, linewidth=0.45, zorder=3)

        axC.text(40.8, y, f"{ratio:.0f}%", va="center", ha="right", fontsize=7.4,
                 fontweight="bold" if is_zn else "normal",
                 color=N_BLUE if is_zn else MUTED, zorder=5)

    axC.set_yticks(ys)
    axC.set_yticklabels([r[3] for r in rows_c], fontsize=7.5)
    axC.set_xticks([0, 10, 20, 30])
    axC.set_xlabel("Recall loss from holo (pp)", labelpad=4)
    axC.set_title("c  Fixed-backbone repacking", loc="left", fontsize=9.0, fontweight="bold", pad=20)
    axC.text(40.8, -0.82, "Share", ha="right", va="bottom", fontsize=7.0, color=MUTED, clip_on=False)
    axC.legend(
        handles=[
            Patch(facecolor=N_BLUE,  edgecolor=INK, linewidth=0.45, label="Repacked"),
            Patch(facecolor=N_PEACH, edgecolor=INK, linewidth=0.45, label="Apo"),
        ],
        loc="lower left", bbox_to_anchor=(-0.04, 1.015), ncol=2, frameon=False,
        fontsize=7.2, handlelength=1.0, columnspacing=0.70, handletextpad=0.30
    )
    style_axes(axC, left=True, bottom=True)

    save_fig(fig, "geometry")


# =============================================================================
# FIGURE 5: Sleek Nature Stacked Bars (5a) + Delicate Minimalist Curves (5b, 5c)
# =============================================================================
def make_fig5():
    fail_df = pd.read_csv(ANA_DIR / "failures.csv", keep_default_na=False)
    op_df = pd.read_csv(ANA_DIR / "operating_points.csv", keep_default_na=False)

    fig = plt.figure(figsize=(7.05, 2.60))
    axA = fig.add_axes([0.105, 0.19, 0.295, 0.56])
    axB = fig.add_axes([0.478, 0.19, 0.224, 0.56])
    axC = fig.add_axes([0.768, 0.19, 0.224, 0.56])

    # --- Panel a: Sleek frameless Nature stacked bars (thin 0.45pt dark outlines like swatch Panel a) ---
    mods = [
        ("multimetal", "AllMetal3D", "AllMetal3D"),
        ("multimetal", "BiteNet-I",  "BiteNet-I"),
        ("multimetal", "BioMetAll",  "BioMetAll"),
        ("zinc",       "SuperMetal", "SuperMetal"),
        ("zinc",       "MOM2",       "MOM2"),
    ]
    ys = np.array([0.0, 1.0, 2.0, 3.25, 4.25])
    segs = [
        ("retained_pct",     "Retained",  N_BLUE,  "white"),
        ("rank_fail_pct",    "Rank miss", N_SKY,   INK),
        ("zero_cand_pct",    "No output", N_PEACH, INK),
        ("cand_nomatch_pct", "Unmatched", N_RED,   "white"),
    ]

    axA.axhline(2.62, color="#B8C2CC", linestyle="--", linewidth=0.65, zorder=1)
    for idx, (pan, mod, lbl) in enumerate(mods):
        row = fail_df[(fail_df["panel"] == pan) & (fail_df["model_id"] == mod) & (fail_df["target_state"] == "apo")].iloc[0]
        left = 0.0
        for col_k, s_lbl, color, tcol in segs:
            val = float(row[col_k])
            if val > 0.05:
                axA.barh(ys[idx], val, left=left, height=0.56, color=color, edgecolor=INK, linewidth=0.45, zorder=3)
            if val >= 10.0:
                axA.text(left + val / 2, ys[idx], f"{val:.0f}", ha="center", va="center",
                         fontsize=7.2, fontweight="normal", color=tcol, zorder=4)
            left += val

    axA.set_yticks(ys)
    axA.set_yticklabels([m[2] for m in mods], fontsize=7.8)
    axA.tick_params(axis="y", length=0, pad=5)
    axA.invert_yaxis()
    axA.set_xlim(0, 100)
    axA.set_ylim(4.80, -0.58)
    axA.set_xticks([0, 25, 50, 75, 100])
    axA.set_xlabel("Share of holo hits (%)", labelpad=4)
    axA.set_title("a  Fate of holo hits on apo", loc="left", fontsize=9.0, fontweight="bold", pad=27)
    axA.legend(
        handles=[Patch(facecolor=c, edgecolor=INK, linewidth=0.45, label=lbl) for _, lbl, c, _ in segs],
        loc="lower center", bbox_to_anchor=(0.48, 1.02), ncol=2, frameon=False,
        fontsize=7.0, handlelength=0.95, columnspacing=0.90, handletextpad=0.35, labelspacing=0.20
    )
    style_axes(axA, left=False, bottom=True)

    # --- Panels b & c: Refined delicate Nature curves (petite markers, fine lines, quiet annotations) ---
    xs = [1, 2, 3, 5]
    def draw_screening(ax, model, panel, ylim, yticks, panel_title, annotate_gain=False):
        ax.grid(True, linestyle="-", linewidth=0.40, color=GRID, zorder=1)
        curves = {}
        for suffix, col, mk in [("StateBridge", N_BLUE, "o"), ("expanded_native", N_RED, "s")]:
            for state, ls in [("apo", "-"), ("afdb", "--")]:
                row = op_df[(op_df["panel"] == panel) & (op_df["state"] == state) & (op_df["method"] == f"{model}_{suffix}")].iloc[0]
                yv = [float(row[f"Rec_at_{t}cpi"]) for t in xs]
                curves[(suffix, state)] = yv
                mfc = col if state == "apo" else "white"
                ax.plot(xs, yv, color=col, linestyle=ls, marker=mk, markersize=3.7,
                        markerfacecolor=mfc, markeredgecolor=col, markeredgewidth=0.95,
                        linewidth=1.25, zorder=4 if suffix == "StateBridge" else 3)

        if annotate_gain:
            ax.fill_between(xs, curves[("expanded_native", "apo")], curves[("StateBridge", "apo")],
                            color=N_SKY, alpha=0.20, linewidth=0, zorder=2)
            y_lo = curves[("expanded_native", "apo")][2]
            y_hi = curves[("StateBridge", "apo")][2]
            # Minimalist fine vertical hairline + quiet typography (no bulky PowerPoint arrow!)
            ax.plot([3.0, 3.0], [y_lo + 1.2, y_hi - 1.2], color=N_BLUE, linewidth=0.75, linestyle=":", zorder=5)
            ax.text(3.15, 0.5 * (y_lo + y_hi) - 1.0, "+13.9 pp", va="center", ha="left",
                    fontsize=7.2, color=N_BLUE, zorder=5)
        else:
            y_sb = curves[("StateBridge", "apo")][0]
            y_na = curves[("expanded_native", "apo")][0]
            ax.fill_between([1, 2],
                            [curves[("StateBridge", "apo")][0], curves[("StateBridge", "apo")][1]],
                            [curves[("expanded_native", "apo")][0], curves[("expanded_native", "apo")][1]],
                            color=N_PEACH, alpha=0.20, linewidth=0, zorder=2)
            ax.plot([1.0, 1.0], [y_sb + 2.2, y_na - 2.2], color=N_RED, linewidth=0.75, linestyle=":", zorder=5)
            ax.text(1.10, 42.2, "−21.4\npp", va="center", ha="left", linespacing=0.92,
                    fontsize=6.9, color=N_RED, zorder=5)

        ax.set_xlim(0.72, 5.28)
        ax.set_ylim(*ylim)
        ax.set_xticks(xs)
        ax.set_yticks(yticks)
        ax.set_xlabel("Mean candidates per input", labelpad=4)
        ax.set_ylabel("Recall (%)", labelpad=3)
        ax.set_title(panel_title, loc="left", fontsize=9.0, fontweight="bold", pad=27)
        style_axes(ax, left=True, bottom=True)

    draw_screening(axB, "AllMetal3D", "multimetal", (11, 49), [15, 25, 35, 45], "b  AllMetal3D · Multi-metal", annotate_gain=True)
    draw_screening(axC, "SuperMetal", "zinc",       (20, 78), [20, 40, 60, 80], "c  SuperMetal · Zinc",        annotate_gain=False)

    leg_handles = [
        Line2D([0], [0], color=N_BLUE, marker="o", mfc=N_BLUE, lw=1.25, markersize=3.8, label="StateBridge"),
        Line2D([0], [0], color=N_RED,  marker="s", mfc=N_RED,  lw=1.25, markersize=3.6, label="Expanded native"),
        Line2D([0], [0], color=INK, linestyle="-",  marker="o", mfc=INK,     lw=1.15, markersize=3.5, label="Apo (solid)"),
        Line2D([0], [0], color=INK, linestyle="--", marker="o", mfc="white", lw=1.15, markersize=3.5, label="AF (dashed)"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.735, 0.855), ncol=4,
               frameon=False, fontsize=7.0, handlelength=1.40, columnspacing=0.95, handletextpad=0.35)

    save_fig(fig, "retrieval")


if __name__ == "__main__":
    make_fig3()
    make_fig4()
    make_fig5()
    print("ALL_V3_NATURE_OK")
