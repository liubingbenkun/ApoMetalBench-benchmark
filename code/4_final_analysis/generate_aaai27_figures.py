#!/usr/bin/env python3
"""Generate all four publication-grade AAAI-27 Camera-Ready figures (PDF + 300-DPI PNG).

Enforces TrueType font embedding (no Type 3 fonts), readable typography, zero text overlap,
colorblind-safe palette, and tight external cropping.
"""
from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Circle
from matplotlib.gridspec import GridSpec
from PIL import Image

ROOT = Path(os.environ.get("APOMETALBENCH_ROOT", "."))
DATA_DIR = ROOT / "data/analysis/aaai27_final"
E3_SCATTER = ROOT / "data/analysis/v3_donor_hull_3A/paper_refresh_20260911/figure3_source.csv"
PYMOL_DIR = Path(os.environ.get("APOMETALBENCH_RENDERS_DIR", str(ROOT / "paper" / "figures" / "renders")))
OUT_DIR = DATA_DIR / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.75,
    "axes.edgecolor": "#333333",
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "text.color": "#1A1A1A",
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.labelsize": 8.0,
    "ytick.labelsize": 8.0,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9.0,
    "legend.fontsize": 7.6,
})

C_NAVY = "#1B4F72"
C_BLUE = "#2E86AB"
C_TEAL = "#1B9E77"
C_ORANGE = "#D95F02"
C_GOLD = "#E6AB02"
C_PURPLE = "#7570B3"
C_RED = "#C0392B"
C_BG = "#F8FAFC"


def save_fig(fig: plt.Figure, stem: str):
    pdf_p = OUT_DIR / f"{stem}.pdf"
    png_p = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_p, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_p, dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"[SAVED] {pdf_p.name} & {png_p.name}")


# =============================================================================
# FIGURE 1: Problem Intuition + State-Adapted 3-A Donor Convex Hull & StateBridge
# Single-column aspect: 3.70 in x 3.45 in
# =============================================================================
def make_fig1():
    fig = plt.figure(figsize=(3.75, 3.45))
    gs = GridSpec(2, 1, height_ratios=[1.05, 1.05], hspace=0.34, figure=fig)

    # --- Top Row: Three aligned real PyMOL pocket states ---
    gs_top = gs[0].subgridspec(1, 3, wspace=0.12)
    states_info = [
        ("Holo\n(metal stripped)", "local_holo_ballstick.png", "Hit", C_TEAL, "#E8F8F2"),
        ("Apo\n(donor shift)", "local_apo_ballstick.png", "Miss", C_ORANGE, "#FDF0E6"),
        ("AlphaFold\n(predicted)", "local_afdb_ballstick.png", "Miss", C_ORANGE, "#FDF0E6"),
    ]
    for idx, (title, fname, badge, col, bg) in enumerate(states_info):
        ax = fig.add_subplot(gs_top[0, idx])
        img = Image.open(PYMOL_DIR / fname).convert("RGBA")
        w, h = img.size
        crop = img.crop((int(w * 0.14), int(h * 0.22), int(w * 0.84), int(h * 0.78)))
        ax.imshow(crop)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor(col if idx == 0 else "#94A3B8")
            sp.set_linewidth(1.15 if idx == 0 else 0.85)
        ax.set_title(title, fontsize=7.6, fontweight="bold", pad=3.5, linespacing=1.12, color="#1A1A1A")
        if idx == 1:
            circ = Circle((crop.size[0] * 0.22, crop.size[1] * 0.54), crop.size[0] * 0.17,
                          fill=False, edgecolor=C_ORANGE, linestyle="--", linewidth=1.2)
            ax.add_patch(circ)
        ax.text(0.5, -0.17, f"Predictor: {badge}", transform=ax.transAxes,
                ha="center", va="center", fontsize=7.2, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.22", facecolor=bg, edgecolor=col, linewidth=0.75))

    fig.text(0.01, 0.99, "A", fontsize=9.8, fontweight="bold", va="top")

    # --- Bottom Row: Two crisp schematic cards ---
    gs_bot = gs[1].subgridspec(1, 2, wspace=0.14)

    # Left card: State-adapted 3 A donor-atom convex hull
    ax1 = fig.add_subplot(gs_bot[0, 0])
    ax1.set_xlim(0, 10)
    ax1.set_ylim(0, 8.6)
    ax1.axis("off")
    ax1.add_patch(FancyBboxPatch((0.2, 0.2), 9.6, 8.2, boxstyle="round,pad=0.15",
                                 facecolor=C_BG, edgecolor="#CBD5E1", linewidth=0.85))
    ax1.text(5.0, 7.65, "3 Å Donor Convex Hull", ha="center", va="center",
             fontsize=7.7, fontweight="bold", color=C_NAVY)

    pts = np.array([[2.6, 5.0], [5.0, 2.7], [7.5, 5.1], [6.1, 6.0]])
    center = pts.mean(axis=0)
    outer = center + (pts - center) * 1.48
    ax1.add_patch(Polygon(outer, closed=True, facecolor="#D6EAF8", edgecolor=C_BLUE,
                          linestyle="--", linewidth=1.0, alpha=0.55))
    ax1.add_patch(Polygon(pts, closed=True, facecolor="#85C1E9", edgecolor=C_NAVY,
                          linewidth=1.1, alpha=0.68))
    ax1.scatter(pts[:, 0], pts[:, 1], s=26, color=C_NAVY, zorder=5)
    ax1.scatter([5.0], [4.4], s=44, marker="*", color=C_TEAL, edgecolor="#0E6251", linewidth=0.5, zorder=6)
    ax1.text(5.45, 4.15, r"$x$", fontsize=8.0, fontweight="bold", color="#0E6251")
    ax1.text(1.75, 5.55, r"$a_j$", fontsize=7.6, color=C_NAVY)
    ax1.text(5.0, 1.25, r"$d(x,\mathcal{H}_{is}) \leq 3\ \mathrm{\AA}$" + "\n100% feasible in all states",
             ha="center", va="center", fontsize=6.9, color="#1F2937", linespacing=1.22)

    # Right card: StateBridge mitigation
    ax2 = fig.add_subplot(gs_bot[0, 1])
    ax2.set_xlim(0, 10)
    ax2.set_ylim(0, 8.6)
    ax2.axis("off")
    ax2.add_patch(FancyBboxPatch((0.2, 0.2), 9.6, 8.2, boxstyle="round,pad=0.15",
                                 facecolor=C_BG, edgecolor="#CBD5E1", linewidth=0.85))
    ax2.text(5.0, 7.65, "StateBridge Reranking", ha="center", va="center",
             fontsize=7.7, fontweight="bold", color=C_TEAL)

    boxes = [
        (5.0, 6.20, 1.15, "Relaxed candidate pool", "#EBF5FB", C_BLUE, False),
        (5.0, 4.05, 1.65, "44-dim donor chemistry\n+ pocket burial", "#FEF5E7", C_ORANGE, False),
        (5.0, 1.60, 1.65, "Non-holo HGB ranker\n(no test state label)", "#E8F8F2", C_TEAL, True),
    ]
    for cx, cy, hb, txt, fc, ec, is_bold in boxes:
        ax2.add_patch(FancyBboxPatch((0.75, cy - hb / 2), 8.5, hb,
                                     boxstyle="round,pad=0.12", facecolor=fc, edgecolor=ec, linewidth=0.85))
        ax2.text(cx, cy, txt, ha="center", va="center", fontsize=6.8,
                 fontweight="bold" if is_bold else "normal", color="#1A1A1A", linespacing=1.18)
    for y_start, y_end in [(5.55, 4.95), (3.15, 2.50)]:
        ax2.annotate("", xy=(5.0, y_end), xytext=(5.0, y_start),
                     arrowprops=dict(arrowstyle="-|>", color="#475569", lw=0.95, mutation_scale=8))

    fig.text(0.01, 0.48, "B", fontsize=9.8, fontweight="bold", va="top")
    save_fig(fig, "fig1_concept")


# =============================================================================
# FIGURE 2: Quantitative Dataset Construction Funnel & 10-Metal Composition
# Double-column aspect: 7.80 in x 2.65 in
# =============================================================================
def make_fig2():
    fig = plt.figure(figsize=(7.80, 2.68))
    gs = GridSpec(2, 1, height_ratios=[2.15, 0.85], hspace=0.30, figure=fig)

    # --- Top Panel: 5-Stage Quantitative Attrition Funnel ---
    ax = fig.add_subplot(gs[0])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 31)
    ax.axis("off")

    stages = [
        (0.4, 17.8, "1. Source Pairing", "63,278 AHoJ", "55,490 matched obs.\n16,824 canonical sites\n40 MESPEUS metals", "#EBF5FB", C_NAVY),
        (20.7, 17.8, "2. Structure QC", "3,610 QC-pass", "21 metals; ≤2.5 Å X-ray\n807 green / 2,803 amber\n−239 missing/mut. apo*", "#FEF5E7", C_ORANGE),
        (41.0, 17.8, "3. 3 Å Identity", "3,436 sites", "Holo non-H ≤3 Å\n−51 (<2 res), −1 ambig.\n−122 merged duplicates", "#F4ECF7", C_PURPLE),
        (61.3, 17.8, "4. NR30 Filter", "2,398 NR30", "30% id, 60% cov\n16 metals, 1,290 clusters\n2,333 with 3-state RMSD", "#E8F8F2", C_TEAL),
        (81.6, 18.0, "5. Shared Panels", "2,262 / 303", "2,262 Multi-metal (10 el.)\n303 Zinc (5 models)\nAdaptive Top-(n+4)", "#E8F0FE", C_BLUE),
    ]

    for x, w, head, big, detail, fc, ec in stages:
        ax.add_patch(FancyBboxPatch((x, 3.0), w, 26.2, boxstyle="round,pad=0.30",
                                    facecolor=fc, edgecolor=ec, linewidth=1.1))
        ax.add_patch(FancyBboxPatch((x, 23.6), w, 5.6, boxstyle="round,pad=0.30",
                                    facecolor=ec, edgecolor=ec, linewidth=0.5))
        ax.text(x + w / 2, 26.4, head, ha="center", va="center", fontsize=8.0, fontweight="bold", color="white")
        ax.text(x + w / 2, 18.8, big, ha="center", va="center", fontsize=9.0, fontweight="bold", color="#111827")
        ax.text(x + w / 2, 9.6, detail, ha="center", va="center", fontsize=6.3, color="#1F2937", linespacing=1.32)

    for x_arrow in [18.6, 38.9, 59.2, 79.5]:
        ax.annotate("", xy=(x_arrow + 1.8, 16.0), xytext=(x_arrow, 16.0),
                    arrowprops=dict(arrowstyle="-|>", color="#334155", lw=1.35, mutation_scale=10))

    ax.text(0.4, 0.3, "*Excluded 239 missing/mutated apo-donor sites have higher median apo–holo RMSD (1.04 vs. 0.77 Å), making measured state gaps conservative.",
            fontsize=7.1, style="italic", color="#475569")

    # --- Bottom Panel: Clean horizontal stacked bar of the 10-metal composition (n = 2,262) ---
    ax2 = fig.add_subplot(gs[1])
    metals = [
        ("Mg: 965 (42.7%)", 965, C_NAVY, "white"),
        ("Ca: 534 (23.6%)", 534, C_BLUE, "white"),
        ("Zn\n304", 304, C_TEAL, "white"),
        ("Mn\n252", 252, C_GOLD, "#1A1A1A"),
        ("Other 6\n207", 207, C_ORANGE, "white"),
    ]
    total = 2262
    left = 0.0
    for txt, cnt, col, tcol in metals:
        pct = cnt / total * 100.0
        ax2.barh(0, pct, left=left, height=0.72, color=col, edgecolor="white", linewidth=1.1)
        ax2.text(left + pct / 2, 0, txt, ha="center", va="center", fontsize=7.4, fontweight="bold",
                 color=tcol, linespacing=1.05)
        left += pct

    ax2.set_xlim(0, 100)
    ax2.set_ylim(-0.55, 0.65)
    ax2.set_yticks([])
    ax2.set_xticks([])
    for sp in ax2.spines.values():
        sp.set_visible(False)
    ax2.set_title("Multi-metal shared panel (n = 2,262 NR30 sites; Zn 13.4%, Mn 11.1%, Other 6 = 9.2%: Co 54, Fe 52, Cu 47, Na 29, K 16, Ni 9)",
                  fontsize=7.9, fontweight="bold", loc="left", pad=3.0, color="#1F2937")

    save_fig(fig, "fig2_pipeline_funnel")


# =============================================================================
# FIGURE 3: AlphaFold Conformational Landscape + Class Retention + RMSD Quartiles
# Double-column aspect: 7.45 in x 2.85 in
# =============================================================================
def make_fig3():
    sc_df = pd.read_csv(E3_SCATTER)
    cls_df = pd.read_csv(DATA_DIR / "conf_class_performance_top_n_plus_4.csv")
    q_df = pd.read_csv(DATA_DIR / "rmsd_quartile_retention_top_n_plus_4.csv")

    fig = plt.figure(figsize=(7.55, 2.90))
    gs = GridSpec(1, 3, width_ratios=[1.16, 1.00, 1.12], wspace=0.40, figure=fig)

    # --- Panel A: Reference-separated continuous RMSD scatter (n = 2,333) ---
    axA = fig.add_subplot(gs[0, 0])
    tau = 1.16629
    class_styles = [
        ("near_common_reference", "Sim.: near (61.0%)", "#95A5A6", 8, 0.45),
        ("deviates_from_common_reference", "Sim.: dev. (7.2%)", C_PURPLE, 13, 0.80),
        ("holo_like", "Sep.: holo-like (19.7%)", C_BLUE, 12, 0.72),
        ("apo_like", "Sep.: apo-like (10.5%)", C_ORANGE, 13, 0.80),
        ("neither", "Sep.: neither (1.6%)", C_RED, 18, 0.90),
    ]
    for key, label, col, sz, al in class_styles:
        sub = sc_df[sc_df["af_state_class"] == key]
        axA.scatter(sub["all_atom_rmsd_apo_holo_A"], sub["af_nearest_experimental_A"],
                    s=sz, c=col, alpha=al, linewidths=0, label=label, rasterized=True)

    axA.set_xscale("log")
    axA.set_yscale("log")
    axA.set_xlim(0.05, 16)
    axA.set_ylim(0.08, 16)
    axA.axvline(tau, color="#1F2937", linestyle="--", linewidth=0.9)
    axA.plot([0.05, tau], [tau, tau], color="#1F2937", linestyle=":", linewidth=0.85)
    axA.plot([tau, 16], [tau, 16], color="#475569", linestyle=":", linewidth=0.85)
    axA.text(tau * 1.15, 0.105, r"$\tau=1.17\ \mathrm{\AA}$", fontsize=7.4, fontweight="bold", color="#1F2937")
    axA.set_xlabel(r"Apo–holo RMSD $d_{\mathrm{HA}}$ (Å)")
    axA.set_ylabel(r"AF to nearest exp. (Å)")
    axA.set_title("A. AF conformational landscape", loc="left", fontsize=8.3, fontweight="bold", pad=12)
    axA.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.90,
               edgecolor="#E2E8F0", fontsize=6.4, markerscale=1.3, handletextpad=0.3, borderpad=0.3)
    axA.grid(True, which="major", linestyle="-", linewidth=0.35, alpha=0.35)

    # --- Panel B: Holo-like vs Apo-like AF Retention on Separated Sites ---
    axB = fig.add_subplot(gs[0, 1])
    items = [
        ("multimetal", "BiteNet-I", "BiteNet-I\n(MM)"),
        ("multimetal", "AllMetal3D", "AllMetal3D\n(MM)"),
        ("multimetal", "BioMetAll", "BioMetAll\n(MM)"),
        ("zinc", "SuperMetal", "SuperMetal\n(Zn)"),
        ("zinc", "MOM2", "MOM2\n(Zn)"),
    ]
    y_pos = np.arange(len(items))
    bar_h = 0.36
    holo_vals, holo_lo, holo_hi = [], [], []
    apo_vals, apo_lo, apo_hi = [], [], []
    for pan, mod, _ in items:
        r_h = cls_df[(cls_df["panel"] == pan) & (cls_df["model_id"] == mod) & (cls_df["conf_class"] == "separated_holo_like")].iloc[0]
        r_a = cls_df[(cls_df["panel"] == pan) & (cls_df["model_id"] == mod) & (cls_df["conf_class"] == "separated_apo_like")].iloc[0]
        holo_vals.append(r_h["afdb_retention_pct"])
        holo_lo.append(r_h["afdb_retention_pct"] - r_h["ret_ci_lo"])
        holo_hi.append(r_h["ret_ci_hi"] - r_h["afdb_retention_pct"])
        apo_vals.append(r_a["afdb_retention_pct"])
        apo_lo.append(r_a["afdb_retention_pct"] - r_a["ret_ci_lo"])
        apo_hi.append(r_a["ret_ci_hi"] - r_a["afdb_retention_pct"])

    axB.barh(y_pos - bar_h / 2, holo_vals, height=bar_h, color=C_BLUE, label="AF holo-like",
             xerr=[holo_lo, holo_hi], error_kw=dict(ecolor="#1F2937", lw=0.75, capsize=1.8))
    axB.barh(y_pos + bar_h / 2, apo_vals, height=bar_h, color=C_ORANGE, label="AF apo-like",
             xerr=[apo_lo, apo_hi], error_kw=dict(ecolor="#1F2937", lw=0.75, capsize=1.8))
    axB.set_yticks(y_pos)
    axB.set_yticklabels([x[2] for x in items], fontsize=7.4)
    axB.invert_yaxis()
    axB.set_xlim(0, 108)
    axB.set_xlabel("AF retention | holo hit (%)")
    axB.set_title("B. Separated-site retention", loc="left", fontsize=8.3, fontweight="bold", pad=12)
    axB.legend(loc="upper center", bbox_to_anchor=(0.48, 1.07), ncol=2, frameon=False,
               fontsize=6.9, handlelength=1.0, columnspacing=0.7, handletextpad=0.3)
    axB.grid(axis="x", linestyle="-", linewidth=0.35, alpha=0.4)

    # --- Panel C: Multi-metal RMSD Quartile Retention (Apo solid, AF dashed, n=2,210) ---
    axC = fig.add_subplot(gs[0, 2])
    mm_q = q_df[q_df["panel"] == "multimetal"]
    m_styles = [
        ("BiteNet-I", C_NAVY, "o"),
        ("BioMetAll", C_TEAL, "s"),
        ("AllMetal3D", C_ORANGE, "^"),
    ]
    xs = np.arange(1, 5)
    for mod, col, mk in m_styles:
        for st, ls, mfc in [("apo", "-", col), ("afdb", "--", "white")]:
            sub = mm_q[(mm_q["model_id"] == mod) & (mm_q["target_state"] == st)].set_index("quartile").loc[["Q1", "Q2", "Q3", "Q4"]]
            yv = sub["retention_pct"].to_numpy()
            elo = yv - sub["ret_ci_lo"].to_numpy()
            ehi = sub["ret_ci_hi"].to_numpy() - yv
            offset = -0.05 if st == "apo" else 0.05
            lbl = mod if st == "apo" else None
            axC.errorbar(xs + offset, yv, yerr=[elo, ehi], color=col, linestyle=ls, marker=mk,
                         markersize=4.5, markerfacecolor=mfc, markeredgewidth=1.0, linewidth=1.25,
                         capsize=2.0, elinewidth=0.75, label=lbl)

    apo_meds = mm_q[(mm_q["model_id"] == "BiteNet-I") & (mm_q["target_state"] == "apo")].set_index("quartile").loc[["Q1", "Q2", "Q3", "Q4"], "rmsd_median"].to_numpy()
    af_meds = mm_q[(mm_q["model_id"] == "BiteNet-I") & (mm_q["target_state"] == "afdb")].set_index("quartile").loc[["Q1", "Q2", "Q3", "Q4"], "rmsd_median"].to_numpy()
    xlabels = [f"Q{i+1}\n{apo_meds[i]:.2f}\n({af_meds[i]:.2f})" for i in range(4)]
    axC.set_xticks(xs)
    axC.set_xticklabels(xlabels, fontsize=6.8, linespacing=1.08)
    axC.set_ylim(10, 96)
    axC.set_xlabel("Quartile: med. Apo (AF) Å")
    axC.set_ylabel("Retention | holo hit (%)")
    axC.set_title("C. Retention vs. local RMSD", loc="left", fontsize=8.3, fontweight="bold", pad=12)

    handles, _ = axC.get_legend_handles_labels()
    handles.extend([
        plt.Line2D([0], [0], color="#333333", linestyle="-", marker="o", markersize=3.8, lw=1.1, label="Apo"),
        plt.Line2D([0], [0], color="#333333", linestyle="--", marker="o", mfc="white", markersize=3.8, lw=1.1, label="AF"),
    ])
    axC.legend(handles=handles, loc="lower left", ncol=2, frameon=True, facecolor="white",
               framealpha=0.92, edgecolor="#E2E8F0", fontsize=6.4, columnspacing=0.65, handlelength=1.35, borderpad=0.3)
    axC.grid(axis="y", linestyle="-", linewidth=0.35, alpha=0.4)

    save_fig(fig, "fig3_conformation_retention")


# =============================================================================
# FIGURE 4: Four-Way Failure Pathways + Per-Metal State Degradation
# Double-column aspect: 7.15 in x 3.05 in
# =============================================================================
def make_fig4():
    fail_df = pd.read_csv(DATA_DIR / "failure_pathways_top_n_plus_4.csv")
    metal_df = pd.read_csv(DATA_DIR / "per_metal_top_n_plus_4.csv", keep_default_na=False)

    fig = plt.figure(figsize=(7.15, 3.05))
    gs = GridSpec(1, 2, width_ratios=[1.05, 1.05], wspace=0.34, figure=fig)

    axA = fig.add_subplot(gs[0, 0])
    rows_spec = [
        ("multimetal", "AllMetal3D", "apo", "AllMetal3D (MM) · Apo"),
        ("multimetal", "AllMetal3D", "afdb", "AllMetal3D (MM) · AF"),
        ("multimetal", "BiteNet-I", "apo", "BiteNet-I (MM) · Apo"),
        ("multimetal", "BiteNet-I", "afdb", "BiteNet-I (MM) · AF"),
        ("multimetal", "BioMetAll", "apo", "BioMetAll (MM) · Apo"),
        ("multimetal", "BioMetAll", "afdb", "BioMetAll (MM) · AF"),
        ("zinc", "SuperMetal", "apo", "SuperMetal (Zn) · Apo"),
        ("zinc", "SuperMetal", "afdb", "SuperMetal (Zn) · AF"),
        ("zinc", "MOM2", "apo", "MOM2 (Zn) · Apo"),
        ("zinc", "MOM2", "afdb", "MOM2 (Zn) · AF"),
    ]
    y_coords = [0, 0.85, 2.05, 2.90, 4.10, 4.95, 6.15, 7.00, 8.20, 9.05]
    segs = [
        ("retained_pct", "Retained", C_TEAL),
        ("rank_fail_pct", "Ranking fail", C_GOLD),
        ("zero_cand_pct", "Zero cand.", C_PURPLE),
        ("cand_nomatch_pct", "Unmatched cand.", C_ORANGE),
    ]

    for y, (pan, mod, st, lbl) in zip(y_coords, rows_spec):
        row = fail_df[(fail_df["panel"] == pan) & (fail_df["model_id"] == mod) & (fail_df["target_state"] == st)].iloc[0]
        left = 0.0
        for col_k, s_lbl, color in segs:
            val = float(row[col_k])
            axA.barh(y, val, left=left, height=0.68, color=color, edgecolor="white", linewidth=0.6,
                     label=s_lbl if y == 0 else None)
            if val >= 9.5:
                tcol = "white" if color in (C_TEAL, C_PURPLE, C_ORANGE) else "#1A1A1A"
                axA.text(left + val / 2, y, f"{val:.0f}%", ha="center", va="center",
                         fontsize=6.6, fontweight="bold", color=tcol)
            left += val

    axA.set_yticks(y_coords)
    axA.set_yticklabels([x[3] for x in rows_spec], fontsize=7.0)
    axA.invert_yaxis()
    axA.set_xlim(0, 100)
    axA.set_xlabel("Share of holo-retrieved sites (%)")
    axA.set_title("A. Failure pathways under Top-(n+4)", loc="left", fontsize=8.4, fontweight="bold", pad=16)
    axA.legend(loc="upper center", bbox_to_anchor=(0.48, 1.11), ncol=4, frameon=False,
               fontsize=6.6, handlelength=0.95, columnspacing=0.65, handletextpad=0.3)

    axB = fig.add_subplot(gs[0, 1])
    metals_order = ["MG", "CA", "ZN", "MN", "CO", "FE", "CU", "NA"]
    counts = {m: int(metal_df[(metal_df["metal"] == m) & (metal_df["model_id"] == "AllMetal3D")].iloc[0]["n_sites"]) for m in metals_order}
    y_m = np.arange(len(metals_order))

    axB.axvline(0.0, color="#334155", linestyle="--", linewidth=0.85)
    offsets = {
        ("AllMetal3D", "apo_minus_holo"): (-0.21, C_ORANGE, "o", C_ORANGE, "AllMetal3D Apo"),
        ("AllMetal3D", "afdb_minus_holo"): (-0.07, C_ORANGE, "o", "white", "AllMetal3D AF"),
        ("BiteNet-I", "apo_minus_holo"): (0.07, C_NAVY, "s", C_NAVY, "BiteNet-I Apo"),
        ("BiteNet-I", "afdb_minus_holo"): (0.21, C_NAVY, "s", "white", "BiteNet-I AF"),
    }
    for (mod, comp), (dy, col, mk, mfc, lbl) in offsets.items():
        sub = metal_df[(metal_df["model_id"] == mod) & (metal_df["comparison"] == comp)].set_index("metal").loc[metals_order]
        xv = sub["delta_pp"].to_numpy()
        elo = np.maximum(0.0, xv - sub["ci_lo"].to_numpy())
        ehi = np.maximum(0.0, sub["ci_hi"].to_numpy() - xv)
        axB.errorbar(xv, y_m + dy, xerr=[elo, ehi], fmt=mk, color=col, markerfacecolor=mfc,
                     markeredgewidth=1.0, markersize=4.4, elinewidth=0.85, capsize=1.8, label=lbl)

    axB.set_yticks(y_m)
    axB.set_yticklabels([f"{m.title()} ({counts[m]})" for m in metals_order], fontsize=7.5)
    axB.invert_yaxis()
    axB.set_xlim(-62, 12)
    axB.set_xlabel("Paired recall shift vs. holo (pp, 95% CI)")
    axB.set_title("B. Per-metal degradation (multi-metal panel)", loc="left", fontsize=8.4, fontweight="bold", pad=16)
    axB.legend(loc="upper center", bbox_to_anchor=(0.48, 1.11), ncol=2, frameon=False,
               fontsize=6.7, columnspacing=0.9, handletextpad=0.3)
    axB.grid(axis="x", linestyle="-", linewidth=0.35, alpha=0.4)

    save_fig(fig, "fig4_failure_and_metals")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    print("ALL_4_FIGURES_REGENERATED")
