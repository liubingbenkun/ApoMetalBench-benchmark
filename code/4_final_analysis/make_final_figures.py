#!/usr/bin/env python3
"""Generate publication-grade AAAI-27 Camera-Ready Figures 3, 4, and 5.

Styling rules:
- Unified genuine Arial TrueType font (pdf.fonttype=42, zero Type 3 fonts).
- Closed 4-sided axes frames on all coordinate panels (no open axes).
- Lively, high-contrast, colorblind-friendly scientific palette with clear visual hierarchy.
- Pixel-verified layout with zero text overlap and tight external cropping.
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
OUT_DIR = BUILD_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Register genuine Windows Arial TrueType fonts on Linux
for ttf in sorted(FONT_DIR.glob("*.ttf")):
    font_manager.fontManager.addfont(str(ttf))

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": "Arial",
    "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "axes.spines.top": True,
    "axes.spines.right": True,
    "axes.spines.bottom": True,
    "axes.spines.left": True,
    "axes.linewidth": 0.80,
    "axes.edgecolor": "#2D3748",
    "xtick.color": "#1E293B",
    "ytick.color": "#1E293B",
    "text.color": "#111827",
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.75,
    "ytick.major.width": 0.75,
    "xtick.major.size": 3.2,
    "ytick.major.size": 3.2,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "axes.labelsize": 8.4,
    "axes.titlesize": 8.8,
    "legend.fontsize": 7.2,
    "axes.unicode_minus": True,
})

# Vibrant, refined, colorblind-safe scientific palette
C_NAVY   = "#1B4F72"
C_BLUE   = "#2B7BBA"
C_TEAL   = "#169873"
C_ORANGE = "#D95F02"
C_GOLD   = "#E6AB02"
C_PURPLE = "#7570B3"
C_RED    = "#C0392B"
C_SLATE  = "#5A6B7C"
C_GRAY   = "#94A3B8"
C_BAND   = "#F3F6FA"
C_GRID   = "#CBD5E1"


def style_closed_box(ax: plt.Axes):
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.80)
        sp.set_edgecolor("#2D3748")


def save_fig(fig: plt.Figure, stem: str):
    pdf_p = OUT_DIR / f"{stem}.pdf"
    png_p = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[SAVED] {pdf_p.name} & {png_p.name}")


# =============================================================================
# FIGURE 3: Local Geometry & Retention of Holo Hits (polished + Arial + closed box)
# =============================================================================
def make_fig3():
    sc_df = pd.read_csv(E3_SCATTER, keep_default_na=False)
    cls_df = pd.read_csv(DATA_DIR / "conf_class_performance_top_n_plus_4.csv", keep_default_na=False)
    q_df = pd.read_csv(DATA_DIR / "rmsd_quartile_retention_top_n_plus_4.csv", keep_default_na=False)

    fig = plt.figure(figsize=(7.65, 2.75))
    # Explicit pixel-exact panel axes for balanced alignment & breathing room
    axA = fig.add_axes([0.062, 0.20, 0.255, 0.65])
    axB = fig.add_axes([0.415, 0.20, 0.230, 0.65])
    axC = fig.add_axes([0.725, 0.20, 0.262, 0.65])

    # --- Panel a: AF conformational landscape (n = 2,333) ---
    tau = 1.16629
    class_styles = [
        ("near_common_reference",          "Sim.: near (61.0%)",      "#9AA5B1", 8,  0.42),
        ("deviates_from_common_reference", "Sim.: dev. (7.2%)",       C_PURPLE,  13, 0.80),
        ("holo_like",                      "Sep.: holo-like (19.7%)", C_BLUE,    12, 0.72),
        ("apo_like",                       "Sep.: apo-like (10.5%)",  C_ORANGE,  13, 0.82),
        ("neither",                        "Sep.: neither (1.6%)",    C_RED,     18, 0.90),
    ]
    for key, label, col, sz, al in class_styles:
        sub = sc_df[sc_df["af_state_class"] == key]
        x_sc = pd.to_numeric(sub["all_atom_rmsd_apo_holo_A"], errors="coerce")
        y_sc = pd.to_numeric(sub["af_nearest_experimental_A"], errors="coerce")
        axA.scatter(x_sc, y_sc,
                    s=sz, c=col, alpha=al, linewidths=0, label=label, rasterized=True, zorder=3)

    axA.set_xscale("log")
    axA.set_yscale("log")
    axA.set_xlim(0.05, 16)
    axA.set_ylim(0.08, 16)
    axA.axvline(tau, color="#1F2937", linestyle="--", linewidth=0.95, zorder=4)
    axA.plot([0.05, tau], [tau, tau], color="#1F2937", linestyle=":", linewidth=0.90, zorder=4)
    axA.plot([tau, 16], [tau, 16], color="#475569", linestyle=":", linewidth=0.90, zorder=4)
    axA.text(tau * 1.18, 0.102, "τ = 1.17 Å", fontsize=7.5, fontweight="bold", color="#1F2937",
             bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.82), zorder=5)
    axA.set_xlabel("Apo–holo RMSD $d_{\\mathrm{HA}}$ (Å)", labelpad=4)
    axA.set_ylabel("AF to nearest exp. (Å)", labelpad=3)
    axA.set_title("a  AF conformational landscape", loc="left", fontsize=8.8, fontweight="bold", pad=20)
    axA.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92,
               edgecolor="#CBD5E1", fontsize=6.4, markerscale=1.35, handletextpad=0.25,
               borderpad=0.32, labelspacing=0.25)
    axA.grid(True, which="major", linestyle="-", linewidth=0.45, color=C_GRID, alpha=0.55, zorder=1)
    style_closed_box(axA)

    # --- Panel b: Separated-site AF retention ---
    items = [
        ("multimetal", "BiteNet-I",  "BiteNet-I\n(MM)"),
        ("multimetal", "AllMetal3D", "AllMetal3D\n(MM)"),
        ("multimetal", "BioMetAll",  "BioMetAll\n(MM)"),
        ("zinc",       "SuperMetal", "SuperMetal\n(Zn)"),
        ("zinc",       "MOM2",       "MOM2\n(Zn)"),
    ]
    y_pos = np.arange(len(items))
    bar_h = 0.36
    holo_vals, holo_lo, holo_hi = [], [], []
    apo_vals, apo_lo, apo_hi = [], [], []
    for pan, mod, _ in items:
        r_h = cls_df[(cls_df["panel"] == pan) & (cls_df["model_id"] == mod) & (cls_df["conf_class"] == "separated_holo_like")].iloc[0]
        r_a = cls_df[(cls_df["panel"] == pan) & (cls_df["model_id"] == mod) & (cls_df["conf_class"] == "separated_apo_like")].iloc[0]
        hv, hlo, hhi = float(r_h["afdb_retention_pct"]), float(r_h["ret_ci_lo"]), float(r_h["ret_ci_hi"])
        av, alo, ahi = float(r_a["afdb_retention_pct"]), float(r_a["ret_ci_lo"]), float(r_a["ret_ci_hi"])
        holo_vals.append(hv); holo_lo.append(hv - hlo); holo_hi.append(hhi - hv)
        apo_vals.append(av);  apo_lo.append(av - alo);  apo_hi.append(ahi - av)

    # Subtle separator between MM and Zn
    axB.axhline(2.5, color="#94A3B8", linestyle="--", linewidth=0.75, zorder=1)
    axB.barh(y_pos - bar_h / 2, holo_vals, height=bar_h, color=C_BLUE, edgecolor="white", linewidth=0.5,
             label="AF holo-like", xerr=[holo_lo, holo_hi],
             error_kw=dict(ecolor="#1F2937", lw=0.80, capsize=1.8), zorder=3)
    axB.barh(y_pos + bar_h / 2, apo_vals, height=bar_h, color=C_ORANGE, edgecolor="white", linewidth=0.5,
             label="AF apo-like", xerr=[apo_lo, apo_hi],
             error_kw=dict(ecolor="#1F2937", lw=0.80, capsize=1.8), zorder=3)
    axB.set_yticks(y_pos)
    axB.set_yticklabels([x[2] for x in items], fontsize=7.4, linespacing=1.05)
    axB.invert_yaxis()
    axB.set_xlim(0, 108)
    axB.set_xticks([0, 25, 50, 75, 100])
    axB.set_xlabel("AF retention | holo hit (%)", labelpad=4)
    axB.set_title("b  Separated-site retention", loc="left", fontsize=8.8, fontweight="bold", pad=20)
    axB.legend(loc="lower center", bbox_to_anchor=(0.50, 1.012), ncol=2, frameon=False,
               fontsize=7.0, handlelength=1.0, columnspacing=0.8, handletextpad=0.35)
    axB.grid(axis="x", linestyle="-", linewidth=0.45, color=C_GRID, alpha=0.55, zorder=1)
    style_closed_box(axB)

    # --- Panel c: Multi-metal RMSD quartile retention (n = 2,210) ---
    mm_q = q_df[q_df["panel"] == "multimetal"]
    m_styles = [
        ("BiteNet-I",  C_NAVY,   "o"),
        ("BioMetAll",  C_TEAL,   "s"),
        ("AllMetal3D", C_ORANGE, "^"),
    ]
    xs = np.arange(1, 5)
    for mod, col, mk in m_styles:
        for st, ls, mfc in [("apo", "-", col), ("afdb", "--", "white")]:
            sub = mm_q[(mm_q["model_id"] == mod) & (mm_q["target_state"] == st)].set_index("quartile").loc[["Q1", "Q2", "Q3", "Q4"]]
            yv = sub["retention_pct"].astype(float).to_numpy()
            elo = yv - sub["ret_ci_lo"].astype(float).to_numpy()
            ehi = sub["ret_ci_hi"].astype(float).to_numpy() - yv
            offset = -0.055 if st == "apo" else 0.055
            lbl = mod if st == "apo" else None
            axC.errorbar(xs + offset, yv, yerr=[elo, ehi], color=col, linestyle=ls, marker=mk,
                         markersize=4.6, markerfacecolor=mfc, markeredgewidth=1.05, linewidth=1.35,
                         capsize=2.0, elinewidth=0.80, label=lbl, zorder=4 if st == "apo" else 3)

    apo_meds = mm_q[(mm_q["model_id"] == "BiteNet-I") & (mm_q["target_state"] == "apo")].set_index("quartile").loc[["Q1", "Q2", "Q3", "Q4"], "rmsd_median"].astype(float).to_numpy()
    af_meds  = mm_q[(mm_q["model_id"] == "BiteNet-I") & (mm_q["target_state"] == "afdb")].set_index("quartile").loc[["Q1", "Q2", "Q3", "Q4"], "rmsd_median"].astype(float).to_numpy()
    xlabels = [f"Q{i+1}\n{apo_meds[i]:.2f}\n({af_meds[i]:.2f})" for i in range(4)]
    axC.set_xticks(xs)
    axC.set_xticklabels(xlabels, fontsize=6.9, linespacing=1.08)
    axC.set_xlim(0.65, 4.35)
    axC.set_ylim(10, 96)
    axC.set_yticks([20, 40, 60, 80])
    axC.set_xlabel("Quartile: med. Apo (AF) Å", labelpad=3)
    axC.set_ylabel("Retention | holo hit (%)", labelpad=3)
    axC.set_title("c  Retention vs. local RMSD", loc="left", fontsize=8.8, fontweight="bold", pad=20)

    handles, _ = axC.get_legend_handles_labels()
    handles.extend([
        Line2D([0], [0], color="#334155", linestyle="-",  marker="o", markersize=3.8, lw=1.15, label="Apo"),
        Line2D([0], [0], color="#334155", linestyle="--", marker="o", mfc="white", markersize=3.8, lw=1.15, label="AF"),
    ])
    axC.legend(handles=handles, loc="lower left", ncol=2, frameon=True, facecolor="white",
               framealpha=0.93, edgecolor="#CBD5E1", fontsize=6.4, columnspacing=0.65,
               handlelength=1.35, borderpad=0.32, labelspacing=0.25)
    axC.grid(axis="y", linestyle="-", linewidth=0.45, color=C_GRID, alpha=0.55, zorder=1)
    style_closed_box(axC)

    save_fig(fig, "retention")


# =============================================================================
# FIGURE 4: Geometry & Retrieval (Metal reversal + Hard-O donor span + FASPR)
# =============================================================================
def make_fig4():
    est_df = pd.read_csv(ANA_DIR / "paired_estimates.csv", keep_default_na=False)
    est = est_df.set_index("contrast").to_dict("index")
    faspr_df = pd.read_csv(ANA_DIR / "repacking.csv", keep_default_na=False)
    faspr = {(r["panel"], r["subset"], r["model"]): r for _, r in faspr_df.iterrows()}

    fig = plt.figure(figsize=(7.65, 2.62))
    axA = fig.add_axes([0.088, 0.19, 0.216, 0.61])
    axB = fig.add_axes([0.416, 0.19, 0.216, 0.61])
    axC = fig.add_axes([0.778, 0.19, 0.212, 0.61])

    # Shared helper for forest panels a and b
    def draw_forest(ax, groups, xlim, xticks, panel_title):
        ax.set_xlim(*xlim)
        ax.set_ylim(-0.60, len(groups) - 0.40)
        ax.invert_yaxis()
        ax.axvline(0.0, color="#475569", linestyle="--", linewidth=0.95, zorder=2)
        ax.grid(axis="x", linestyle="-", linewidth=0.45, color=C_GRID, alpha=0.55, zorder=1)

        # Subtle alternating horizontal band for visual grouping
        ax.axhspan(-0.55, 0.50, facecolor=C_BAND, edgecolor="none", zorder=0)
        ax.axhline(0.50, color="#CBD5E1", linestyle="-", linewidth=0.65, zorder=1)

        model_cfg = [
            ("AllMetal3D", -0.17, C_BLUE,   "o"),
            ("BiteNet-I",  +0.17, C_ORANGE, "s"),
        ]
        for k, (key, _) in enumerate(groups):
            for mod, dy, col, mk in model_cfg:
                r = est[f"{key} {mod}"]
                v, lo, hi = float(r["estimate"]), float(r["lo95"]), float(r["hi95"])
                y = k + dy
                ax.errorbar(v, y, xerr=[[v - lo], [hi - v]], fmt=mk, color=col,
                            markerfacecolor=col, markeredgecolor="white", markeredgewidth=0.55,
                            markersize=5.6, elinewidth=1.45, capsize=2.8, capthick=1.1, zorder=4)
                # Place value callout outward away from zero (zero collision with 0-line)
                span_w = xlim[1] - xlim[0]
                if v < 0:
                    tx = lo - 0.030 * span_w
                    ha = "right"
                else:
                    tx = hi + 0.030 * span_w
                    ha = "left"
                txt_val = f"{v:+.1f}".replace("-", "−")
                ax.text(tx, y, txt_val, va="center", ha=ha, fontsize=7.5, fontweight="bold",
                        color=col, bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.82),
                        zorder=5)

        ax.set_yticks(range(len(groups)))
        ax.set_yticklabels([g[1] for g in groups], fontsize=7.5, fontweight="bold", linespacing=1.12)
        ax.set_xticks(xticks)
        ax.set_xticklabels([str(t).replace("-", "−") for t in xticks])
        ax.set_xlabel("AF − apo recall (pp)", labelpad=4)
        ax.set_title(panel_title, loc="left", fontsize=8.8, fontweight="bold", pad=20)
        ax.legend(
            handles=[
                Line2D([0], [0], color=C_BLUE,   marker="o", markersize=5.0, lw=1.4, label="AllMetal3D"),
                Line2D([0], [0], color=C_ORANGE, marker="s", markersize=4.6, lw=1.4, label="BiteNet-I"),
            ],
            loc="lower center", bbox_to_anchor=(0.50, 1.012), ncol=2, frameon=False,
            fontsize=7.0, handlelength=1.2, columnspacing=0.9, handletextpad=0.35
        )
        style_closed_box(ax)

    draw_forest(
        axA,
        groups=[("Hard-O", "Hard-O\n(1,796)"), ("Zn/Co/Cu", "Zn/Co/Cu\n(405)")],
        xlim=(-16.2, 18.8),
        xticks=[-10, -5, 0, 5, 10, 15],
        panel_title="a  Metal dependence",
    )
    draw_forest(
        axB,
        groups=[
            ("Hard-O larger AF span",           "AF wider\n(994)"),
            ("Hard-O equal or smaller AF span", "AF narrower\n(770)"),
        ],
        xlim=(-29.8, 29.8),
        xticks=[-20, -10, 0, 10, 20],
        panel_title="b  Donor span within Hard-O",
    )

    # --- Panel c: Fixed-backbone side-chain repacking dumbbell ---
    rows_c = [
        ("zinc",       "ALL",   "AllMetal3D", "AM3D · Zn"),
        ("zinc",       "ALL",   "BiteNet-I",  "BiteNet-I · Zn"),
        ("zinc",       "ALL",   "SuperMetal", "SuperMetal · Zn"),
        ("zinc",       "ALL",   "MOM2",       "MOM2 · Zn"),
        ("multimetal", "HardO", "AllMetal3D", "AM3D · Hard-O"),
        ("multimetal", "HardO", "BiteNet-I",  "BiteNet-I · Hard-O"),
    ]
    ys = np.array([0.0, 1.0, 2.0, 3.0, 4.35, 5.35])

    axC.set_xlim(0, 42.5)
    axC.set_ylim(-0.62, 5.95)
    axC.invert_yaxis()
    axC.axhspan(3.68, 5.95, facecolor=C_BAND, edgecolor="none", zorder=0)
    axC.axhline(3.68, color="#94A3B8", linestyle="--", linewidth=0.80, zorder=1)
    axC.grid(axis="x", linestyle="-", linewidth=0.45, color=C_GRID, alpha=0.55, zorder=1)

    for idx, (pan, sub, mod, lbl) in enumerate(rows_c):
        r = faspr[(pan, sub, mod)]
        y = ys[idx]
        v_rep = -float(r["dRepacked"])
        v_apo = -float(r["dApo"])
        ratio = float(r["sidechain_share_of_apo_gap_pct"])
        is_zn = idx < 4

        axC.plot([v_rep, v_apo], [y, y], color="#64748B", linewidth=1.75, zorder=3)
        axC.scatter([v_rep], [y], s=32, color=C_TEAL, edgecolor="white", linewidth=0.55, zorder=5)
        axC.scatter([v_apo], [y], s=32, facecolor="white", edgecolor=C_ORANGE, linewidth=1.35, zorder=4)
        badge_col = C_TEAL if is_zn else C_SLATE
        axC.text(41.0, y, f"{ratio:.0f}%", va="center", ha="right", fontsize=7.5,
                 fontweight="bold", color=badge_col, zorder=5)

    axC.set_yticks(ys)
    axC.set_yticklabels([r[3] for r in rows_c], fontsize=7.3)
    axC.set_xticks([0, 10, 20, 30])
    axC.set_xlabel("Recall loss from holo (pp)", labelpad=4)
    axC.set_title("c  Fixed-backbone repacking", loc="left", fontsize=8.8, fontweight="bold", pad=20)
    axC.text(41.0, -0.82, "Ratio", ha="right", va="bottom", fontsize=7.0, fontweight="bold",
             color=C_SLATE, clip_on=False)
    axC.legend(
        handles=[
            Line2D([0], [0], color="none", marker="o", mfc=C_TEAL, mec=C_TEAL, markersize=5.0, label="Repacked"),
            Line2D([0], [0], color="none", marker="o", mfc="white", mec=C_ORANGE, mew=1.3, markersize=5.0, label="Apo"),
        ],
        loc="lower left", bbox_to_anchor=(-0.03, 1.012), ncol=2, frameon=False,
        fontsize=7.0, handlelength=0.9, columnspacing=0.6, handletextpad=0.25
    )
    style_closed_box(axC)

    save_fig(fig, "geometry")


# =============================================================================
# FIGURE 5: Failure Pathways & Matched-Budget Global Screening
# =============================================================================
def make_fig5():
    fail_df = pd.read_csv(ANA_DIR / "failures.csv", keep_default_na=False)
    op_df = pd.read_csv(ANA_DIR / "operating_points.csv", keep_default_na=False)

    fig = plt.figure(figsize=(7.65, 2.70))
    axA = fig.add_axes([0.095, 0.19, 0.290, 0.57])
    axB = fig.add_axes([0.465, 0.19, 0.228, 0.57])
    axC = fig.add_axes([0.758, 0.19, 0.228, 0.57])

    # --- Panel a: Fate of holo hits on apo ---
    mods = [
        ("multimetal", "AllMetal3D", "AllMetal3D"),
        ("multimetal", "BiteNet-I",  "BiteNet-I"),
        ("multimetal", "BioMetAll",  "BioMetAll"),
        ("zinc",       "SuperMetal", "SuperMetal"),
        ("zinc",       "MOM2",       "MOM2"),
    ]
    ys = np.array([0.0, 1.0, 2.0, 3.30, 4.30])
    segs = [
        ("retained_pct",     "Retained",  C_TEAL,   "white"),
        ("rank_fail_pct",    "Rank miss", C_GOLD,   "#111827"),
        ("zero_cand_pct",    "No output", C_PURPLE, "white"),
        ("cand_nomatch_pct", "Unmatched", C_ORANGE, "white"),
    ]

    axA.axhline(2.65, color="#94A3B8", linestyle="--", linewidth=0.80, zorder=1)
    for idx, (pan, mod, lbl) in enumerate(mods):
        row = fail_df[(fail_df["panel"] == pan) & (fail_df["model_id"] == mod) & (fail_df["target_state"] == "apo")].iloc[0]
        left = 0.0
        for col_k, s_lbl, color, tcol in segs:
            val = float(row[col_k])
            axA.barh(ys[idx], val, left=left, height=0.66, color=color, edgecolor="white", linewidth=0.75, zorder=3)
            if val >= 10.0:
                axA.text(left + val / 2, ys[idx], f"{val:.0f}", ha="center", va="center",
                         fontsize=7.3, fontweight="bold", color=tcol, zorder=4)
            left += val

    axA.set_yticks(ys)
    axA.set_yticklabels([m[2] for m in mods], fontsize=7.6)
    axA.invert_yaxis()
    axA.set_xlim(0, 100)
    axA.set_ylim(4.90, -0.60)
    axA.set_xticks([0, 25, 50, 75, 100])
    axA.set_xlabel("Share of holo hits (%)", labelpad=4)
    axA.set_title("a  Fate of holo hits on apo", loc="left", fontsize=8.8, fontweight="bold", pad=28)
    axA.legend(
        handles=[Patch(facecolor=c, edgecolor="none", label=lbl) for _, lbl, c, _ in segs],
        loc="lower center", bbox_to_anchor=(0.48, 1.012), ncol=2, frameon=False,
        fontsize=6.9, handlelength=0.95, columnspacing=0.9, handletextpad=0.35, labelspacing=0.18
    )
    style_closed_box(axA)

    # --- Panels b & c: Global screening of expanded pools ---
    xs = [1, 2, 3, 5]
    def draw_screening(ax, model, panel, ylim, yticks, panel_title, annotate_gain=False):
        ax.grid(True, linestyle="-", linewidth=0.45, color=C_GRID, alpha=0.55, zorder=1)
        curves = {}
        for suffix, col, mk in [("StateBridge", C_TEAL, "o"), ("expanded_native", C_SLATE, "s")]:
            for state, ls in [("apo", "-"), ("afdb", "--")]:
                row = op_df[(op_df["panel"] == panel) & (op_df["state"] == state) & (op_df["method"] == f"{model}_{suffix}")].iloc[0]
                yv = [float(row[f"Rec_at_{t}cpi"]) for t in xs]
                curves[(suffix, state)] = yv
                mfc = col if state == "apo" else "white"
                ax.plot(xs, yv, color=col, linestyle=ls, marker=mk, markersize=4.8,
                        markerfacecolor=mfc, markeredgecolor=col, markeredgewidth=1.15,
                        linewidth=1.55, zorder=4 if suffix == "StateBridge" else 3)

        if annotate_gain:
            # Subtle highlight shading between StateBridge Apo and Native Apo
            ax.fill_between(xs, curves[("expanded_native", "apo")], curves[("StateBridge", "apo")],
                            color=C_TEAL, alpha=0.09, zorder=2)
            y_lo = curves[("expanded_native", "apo")][2]
            y_hi = curves[("StateBridge", "apo")][2]
            ax.annotate("", xy=(3.18, y_hi - 0.3), xytext=(3.18, y_lo + 0.3),
                        arrowprops=dict(arrowstyle="<->", color=C_TEAL, lw=1.0), zorder=5)
            ax.text(3.32, 0.5 * (y_lo + y_hi), "+13.9 pp", va="center", ha="left",
                    fontsize=7.2, fontweight="bold", color=C_TEAL,
                    bbox=dict(boxstyle="square,pad=0.06", facecolor="white", edgecolor="none", alpha=0.82), zorder=5)
        else:
            # Annotate global-threshold crossover at 1 cpi cleanly
            y_sb = curves[("StateBridge", "apo")][0]
            y_na = curves[("expanded_native", "apo")][0]
            ax.annotate("", xy=(1.0, y_na - 2.0), xytext=(1.0, y_sb + 2.0),
                        arrowprops=dict(arrowstyle="<->", color=C_ORANGE, lw=1.0), zorder=5)
            ax.text(1.13, 40.2, "−21.4\npp", va="center", ha="left", linespacing=0.95,
                    fontsize=7.0, fontweight="bold", color=C_ORANGE,
                    bbox=dict(boxstyle="square,pad=0.05", facecolor="white", edgecolor="none", alpha=0.85), zorder=5)

        ax.set_xlim(0.68, 5.32)
        ax.set_ylim(*ylim)
        ax.set_xticks(xs)
        ax.set_yticks(yticks)
        ax.set_xlabel("Mean candidates per input", labelpad=4)
        ax.set_ylabel("Recall (%)", labelpad=3)
        ax.set_title(panel_title, loc="left", fontsize=8.8, fontweight="bold", pad=28)
        style_closed_box(ax)

    draw_screening(axB, "AllMetal3D", "multimetal", (11, 49), [15, 25, 35, 45], "b  AllMetal3D · Multi-metal", annotate_gain=True)
    draw_screening(axC, "SuperMetal", "zinc",       (20, 78), [20, 40, 60, 80], "c  SuperMetal · Zinc",        annotate_gain=False)

    # Clean unified legend centered above panels b & c
    leg_handles = [
        Line2D([0], [0], color=C_TEAL,  marker="o", mfc=C_TEAL,  lw=1.55, markersize=4.8, label="StateBridge"),
        Line2D([0], [0], color=C_SLATE, marker="s", mfc=C_SLATE, lw=1.55, markersize=4.8, label="Expanded native"),
        Line2D([0], [0], color="#1F2937", linestyle="-",  marker="o", mfc="#1F2937", lw=1.3, markersize=4.2, label="Apo (solid)"),
        Line2D([0], [0], color="#1F2937", linestyle="--", marker="o", mfc="white",   lw=1.3, markersize=4.2, label="AF (dashed)"),
    ]
    fig.legend(handles=leg_handles, loc="upper center", bbox_to_anchor=(0.725, 0.855), ncol=4,
               frameon=False, fontsize=7.0, handlelength=1.45, columnspacing=1.05, handletextpad=0.35)

    save_fig(fig, "retrieval")


if __name__ == "__main__":
    make_fig3()
    make_fig4()
    make_fig5()
    print("ALL_FINAL_FIGURES_OK")
