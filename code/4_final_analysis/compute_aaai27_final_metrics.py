#!/usr/bin/env python3
"""Authoritative AAAI-27 Camera-Ready benchmark summary using site-adaptive Top-(n+4).

Parallelized (8 workers), reads frozen v3_donor_hull_3A predictions, gold hulls, and E3 RMSD
tables without modifying any existing data directories. Writes authoritative tables to:
    data/analysis/aaai27_final/
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("APOMETALBENCH_ROOT", "."))
sys.path.insert(0, str(ROOT / "code/3_evaluation"))
import evaluation as ev  # noqa: E402
from site_definition_revision import hull_distance  # noqa: E402

OUT_DIR = ROOT / "data/analysis/aaai27_final"
OUT_DIR.mkdir(parents=True, exist_ok=True)

STATES = ("holo", "apo", "afdb")
MULTIMETAL_MODELS = ("AllMetal3D", "BioMetAll", "BiteNet-I")
ZINC_MODELS = ("AllMetal3D", "BioMetAll", "BiteNet-I", "MOM2", "SuperMetal")
BUDGET_NAMES = ("fixed_5", "top_n", "top_n_plus_2", "top_n_plus_4", "fixed_10", "all")
N_BOOT = 2000
BOOT_SEED = 20261207


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cluster_bootstrap_ci(values: np.ndarray, clusters: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> tuple[float, float]:
    if len(values) == 0:
        return (np.nan, np.nan)
    uniq, inv = np.unique(clusters, return_inverse=True)
    n_c = len(uniq)
    if n_c <= 1:
        m = float(np.mean(values))
        return (m, m)
    c_sum = np.bincount(inv, weights=values, minlength=n_c).astype(float)
    c_cnt = np.bincount(inv, minlength=n_c).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    boot_means = c_sum[idx].sum(axis=1) / c_cnt[idx].sum(axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return (float(lo), float(hi))


def cluster_bootstrap_ratio_ci(num: np.ndarray, den: np.ndarray, clusters: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED) -> tuple[float, float]:
    if np.sum(den) == 0:
        return (np.nan, np.nan)
    uniq, inv = np.unique(clusters, return_inverse=True)
    n_c = len(uniq)
    c_num = np.bincount(inv, weights=num, minlength=n_c).astype(float)
    c_den = np.bincount(inv, weights=den, minlength=n_c).astype(float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_c, size=(n_boot, n_c))
    b_den = c_den[idx].sum(axis=1)
    valid = b_den > 0
    if not np.any(valid):
        return (np.nan, np.nan)
    b_ratio = c_num[idx[valid]].sum(axis=1) / b_den[valid]
    lo, hi = np.percentile(b_ratio, [2.5, 97.5])
    return (float(lo), float(hi))


def _solve_group(task):
    """Worker for one (model_id, input_id, state) group using exact evaluation.py tie-breaking."""
    model_id, input_id, state, output_type, site_rows, pred_payload = task
    # n_eval_selected = count of independent selected evaluable sites on this input
    n_eval_selected = sum(1 for r in site_rows if r["evaluation_status"] == "evaluable" and r["selected"])
    n_eval_all = sum(1 for r in site_rows if r["evaluation_status"] == "evaluable")
    cand_total = 0 if pred_payload is None else len(pred_payload["pids"])

    # Compute positive edges
    edges = []
    if pred_payload is not None and cand_total > 0:
        ranks = pred_payload["ranks"]
        pids = pred_payload["pids"]
        if output_type == "coordinate":
            coords = pred_payload["coords"]
            for r in site_rows:
                verts = r["verts"]
                if r["neighborhood_status"] != "ok" or verts is None or len(verts) == 0:
                    continue
                vmin = verts.min(axis=0) - 3.1
                vmax = verts.max(axis=0) + 3.1
                mask = np.all((coords >= vmin) & (coords <= vmax), axis=1)
                for pi in np.where(mask)[0]:
                    d = hull_distance(coords[pi], verts)
                    if d <= 3.0 + 1e-8:
                        edges.append((r["site_id"], pids[pi], min(float(d), 999.0), int(ranks[pi]), r["selected"]))
        else:
            pred_res_list = pred_payload["res_sets"]
            for r in site_rows:
                gset = r["gset"]
                if len(gset) < ev.RESIDUE_MIN_OVERLAP:
                    continue
                for pi, pset in enumerate(pred_res_list):
                    ov = len(pset & gset)
                    if ov < ev.RESIDUE_MIN_OVERLAP:
                        continue
                    un = len(pset | gset)
                    jac = ov / un if un else 0.0
                    if jac >= ev.RESIDUE_JACCARD_THRESHOLD:
                        qcost = (1.0 - jac) * 100.0 - min(ov, 99) * 0.01
                        edges.append((r["site_id"], pids[pi], float(qcost), int(ranks[pi]), r["selected"]))

    rank_arr = pred_payload["ranks"] if (pred_payload is not None and cand_total > 0) else np.array([], dtype=int)
    all_pids_sorted = sorted(pred_payload["pids"].tolist()) if (pred_payload is not None and cand_total > 0) else []

    def run_bipartite(sub_edges, all_sids_sorted, pid_list_sorted):
        if not sub_edges:
            return set()
        s_idx = {s: i for i, s in enumerate(all_sids_sorted)}
        p_idx = {p: j for j, p in enumerate(pid_list_sorted)}
        ns = len(all_sids_sorted)
        np_u = len(pid_list_sorted)
        cost = np.full((ns, np_u + ns), 1e9, dtype=float)
        cost[:, np_u:] = 0.0
        for sid, pid, qcost, rk, _ in sub_edges:
            i = s_idx[sid]
            j = p_idx[pid]
            c = -1e6 + qcost + rk * 1e-5 + j * 1e-8
            if c < cost[i, j]:
                cost[i, j] = c
        rr, cc = ev.linear_sum_assignment(cost)
        return {all_sids_sorted[r] for r, c in zip(rr, cc) if c < np_u and cost[r, c] < 0}

    # First verify exact evaluation.py fixed_5 & all over ALL site_rows (including any non-selected duplicates)
    all_sids_sorted = sorted({r["site_id"] for r in site_rows})
    sel_sids_sorted = sorted({r["site_id"] for r in site_rows if r["selected"]})

    # Exact eval.py reproduction (all sites in site_metrics, matching prediction_index over all rank<=lim pids)
    pids_le5 = sorted([p for p, rk in zip(pred_payload["pids"], rank_arr) if rk <= 5]) if cand_total else []
    hits_eval_exact_5 = run_bipartite([e for e in edges if e[3] <= 5], all_sids_sorted, pids_le5)
    hits_eval_exact_all = run_bipartite(edges, all_sids_sorted, all_pids_sorted)

    # Clean deduplicated matching on ONLY independent selected sites (3,436 gold sites, zero duplicate competition)
    sel_edges = [e for e in edges if e[4]]
    hits_by_budget = {}
    kept_by_budget = {}
    n_base = max(n_eval_selected, 1)
    for b in BUDGET_NAMES:
        if b == "fixed_5":
            lim = 5
        elif b == "fixed_10":
            lim = 10
        elif b == "top_n":
            lim = n_base
        elif b == "top_n_plus_2":
            lim = n_base + 2
        elif b == "top_n_plus_4":
            lim = n_base + 4
        else:
            lim = 10**9
        kept_by_budget[b] = int(np.sum(rank_arr <= lim)) if len(rank_arr) else 0
        pids_lim = sorted([p for p, rk in zip(pred_payload["pids"], rank_arr) if rk <= lim]) if cand_total else []
        hits_by_budget[b] = run_bipartite([e for e in sel_edges if e[3] <= lim], sel_sids_sorted, pids_lim)

    out_rows = []
    for r in site_rows:
        rec = {
            "model_id": model_id,
            "input_id": input_id,
            "state": state,
            "site_id": r["site_id"],
            "metal": r["metal"],
            "qc_tier": r["qc_tier"],
            "in_nr30": r["in_nr30"],
            "selected": r["selected"],
            "nr30_cluster_id": r["nr30_cluster_id"],
            "evaluation_status": r["evaluation_status"],
            "candidate_count": cand_total,
            "n_eval_sites_in_input": n_eval_selected,
            "orig_at_5": r["orig_at_5"],
            "orig_all": r["orig_all"],
            "exact_eval_5": r["site_id"] in hits_eval_exact_5,
            "exact_eval_all": r["site_id"] in hits_eval_exact_all,
        }
        for b in BUDGET_NAMES:
            rec[f"hit_{b}"] = r["site_id"] in hits_by_budget[b]
            rec[f"kept_cands_{b}"] = kept_by_budget[b]
        out_rows.append(rec)
    return out_rows


def fast_compute_all_budgets() -> pd.DataFrame:
    t0 = time.time()
    site_metrics = pd.read_parquet(ev.SITE_METRICS_PATH)
    site_metrics = site_metrics[site_metrics["run_id"] == "full_v1"].copy()
    gold = pd.read_parquet(ev.GOLD_PATH)
    neighborhoods = pd.read_parquet(ev.NEIGHBORHOOD_PATH)
    preds = pd.read_parquet(ev.PREDICTIONS_PATH)
    preds = preds[preds["run_id"] == "full_v1"].copy()
    preds, _ = ev.deduplicate_input_predictions(preds)

    orig_panel = pd.read_parquet(ROOT / "data/analysis/v3_donor_hull_3A/paper_refresh_20260911/panel_site_metrics.parquet")
    cluster_map = orig_panel[["site_id", "unit"]].drop_duplicates("site_id").rename(columns={"unit": "nr30_cluster_id"})

    sites = site_metrics.merge(
        gold[["site_id", "canonical_donor_signature", "evaluation_identity_selected"]].drop_duplicates("site_id"),
        on="site_id", how="left",
    ).merge(
        cluster_map, on="site_id", how="left",
    ).merge(
        neighborhoods[["site_id", "state", "hull_vertices_json"]],
        on=["site_id", "state"], how="left",
    )

    hull_map = {}
    for sid, st, hj in zip(sites["site_id"], sites["state"], sites["hull_vertices_json"]):
        if (sid, st) not in hull_map and pd.notna(hj):
            hull_map[(sid, st)] = np.asarray(json.loads(hj), dtype=float)
    res_gold_map = {}
    for sid, sig in zip(sites["site_id"], sites["canonical_donor_signature"]):
        if sid not in res_gold_map and pd.notna(sig):
            res_gold_map[sid] = ev.parse_int_set(sig)

    pred_payloads = {}
    for (m, inp, st), g in preds.groupby(["model_id", "input_id", "state"], sort=False):
        g = g.sort_values(["rank", "prediction_id"])
        otype = g["output_type"].iloc[0]
        payload = {
            "ranks": g["rank"].to_numpy(int),
            "pids": g["prediction_id"].to_numpy(),
        }
        if otype == "coordinate":
            payload["coords"] = g[["coordinate_x", "coordinate_y", "coordinate_z"]].to_numpy(float)
        else:
            payload["res_sets"] = [ev.parse_int_set(x) for x in g["predicted_residue_positions_json"]]
        pred_payloads[(m, inp, st)] = payload

    tasks = []
    for (m, inp, st), sgrp in sites.groupby(["model_id", "input_id", "state"], sort=False):
        otype = sgrp["native_output_type"].iloc[0]
        srows = []
        for r in sgrp.itertuples(index=False):
            srows.append({
                "site_id": r.site_id,
                "metal": r.metal,
                "qc_tier": r.qc_tier,
                "in_nr30": bool(r.in_nr30),
                "selected": bool(r.evaluation_identity_selected),
                "nr30_cluster_id": r.nr30_cluster_id,
                "evaluation_status": r.evaluation_status,
                "neighborhood_status": r.neighborhood_status,
                "orig_at_5": bool(r.site_retrieved_primary_at_5),
                "orig_all": bool(r.site_retrieved_primary),
                "verts": hull_map.get((r.site_id, st)),
                "gset": res_gold_map.get(r.site_id, set()),
            })
        tasks.append((m, inp, st, otype, srows, pred_payloads.get((m, inp, st))))

    records = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for chunk in ex.map(_solve_group, tasks, chunksize=64):
            records.extend(chunk)

    df = pd.DataFrame(records)
    ev_only = df[df["evaluation_status"] == "evaluable"]
    m_ex5 = int((ev_only["exact_eval_5"] != ev_only["orig_at_5"]).sum())
    m_exall = int((ev_only["exact_eval_all"] != ev_only["orig_all"]).sum())
    sel_only = ev_only[ev_only["selected"]]
    m_sel5 = int((sel_only["hit_fixed_5"] != sel_only["orig_at_5"]).sum())
    m_selall = int((sel_only["hit_all"] != sel_only["orig_all"]).sum())
    print(f"[VERIFY] {len(df)} rows in {time.time()-t0:.1f}s | exact_eval_diff: fixed_5={m_ex5}, all={m_exall} | "
          f"selected_dedup_diff vs orig: fixed_5={m_sel5}, all={m_selall}", flush=True)
    assert m_ex5 == 0 and m_exall == 0, f"Exact eval mismatch! {m_ex5}, {m_exall}"
    return df[df["selected"]].copy()


def summarize_panel(panel_df: pd.DataFrame, panel_name: str, models: tuple[str, ...], budget_col: str, kept_col: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    perf_rows = []
    pair_rows = []
    for m in models:
        sm = panel_df[panel_df["model_id"] == m].copy()
        piv = sm.pivot(index=["site_id", "nr30_cluster_id"], columns="state", values=budget_col).reset_index()
        clusters = piv["nr30_cluster_id"].to_numpy()
        n_sites = len(piv)
        for st in STATES:
            ss = sm[sm["state"] == st]
            hits = int(ss[budget_col].sum())
            u_inp = ss.drop_duplicates("input_id")
            n_inputs = len(u_inp)
            n_cands = int(u_inp[kept_col].sum())
            rec = hits / n_sites * 100.0
            prec = (hits / n_cands * 100.0) if n_cands > 0 else np.nan
            lo, hi = cluster_bootstrap_ci(piv[st].to_numpy(float) * 100.0, clusters)
            perf_rows.append({
                "panel": panel_name, "model_id": m, "state": st,
                "n_sites": n_sites, "n_unique_inputs": n_inputs,
                "kept_candidates": n_cands, "hits": hits,
                "recall_pct": rec, "recall_ci_lo": lo, "recall_ci_hi": hi,
                "precision_pct": prec,
            })
        h_vals = piv["holo"].to_numpy(float) * 100.0
        for st in ("apo", "afdb"):
            t_vals = piv[st].to_numpy(float) * 100.0
            diff = t_vals - h_vals
            mean_diff = float(np.mean(diff))
            lo, hi = cluster_bootstrap_ci(diff, clusters)
            h_bin = piv["holo"].to_numpy(float)
            both_bin = (piv["holo"] & piv[st]).to_numpy(float)
            ret = float(both_bin.sum() / h_bin.sum() * 100.0) if h_bin.sum() > 0 else np.nan
            r_lo, r_hi = cluster_bootstrap_ratio_ci(both_bin * 100.0, h_bin, clusters)
            pair_rows.append({
                "panel": panel_name, "model_id": m, "comparison": f"{st}_minus_holo",
                "n_sites": n_sites,
                "holo_recall_pct": float(np.mean(h_vals)),
                "target_recall_pct": float(np.mean(t_vals)),
                "delta_pp": mean_diff, "ci_lo": lo, "ci_hi": hi,
                "holo_hits": int(h_bin.sum()),
                "retention_pct": ret, "retention_ci_lo": r_lo, "retention_ci_hi": r_hi,
            })
    return pd.DataFrame(perf_rows), pd.DataFrame(pair_rows)


def main():
    cache_p = OUT_DIR / "all_site_budget_metrics.parquet"
    if cache_p.exists():
        df_all = pd.read_parquet(cache_p)
        print(f"[CACHE] loaded {len(df_all)} rows from {cache_p.name}", flush=True)
    else:
        df_all = fast_compute_all_budgets()
        df_all.to_parquet(cache_p, index=False)

    orig_panel = pd.read_parquet(ROOT / "data/analysis/v3_donor_hull_3A/paper_refresh_20260911/panel_site_metrics.parquet")
    mm_sites = set(orig_panel.loc[orig_panel["panel"] == "multimetal", "site_id"].unique())
    zn_sites = set(orig_panel.loc[orig_panel["panel"] == "zinc", "site_id"].unique())
    print(f"[PANELS] multimetal={len(mm_sites)}, zinc={len(zn_sites)}", flush=True)

    mm_df = df_all[df_all["site_id"].isin(mm_sites) & df_all["model_id"].isin(MULTIMETAL_MODELS)].copy()
    zn_df = df_all[df_all["site_id"].isin(zn_sites) & df_all["model_id"].isin(ZINC_MODELS)].copy()

    # 1. Primary Top-(n+4) performance & paired effects
    p_mm, e_mm = summarize_panel(mm_df, "multimetal", MULTIMETAL_MODELS, "hit_top_n_plus_4", "kept_cands_top_n_plus_4")
    p_zn, e_zn = summarize_panel(zn_df, "zinc", ZINC_MODELS, "hit_top_n_plus_4", "kept_cands_top_n_plus_4")
    perf_primary = pd.concat([p_mm, p_zn], ignore_index=True)
    eff_primary = pd.concat([e_mm, e_zn], ignore_index=True)
    perf_primary.to_csv(OUT_DIR / "primary_top_n_plus_4_performance.csv", index=False)
    eff_primary.to_csv(OUT_DIR / "primary_top_n_plus_4_paired_effects.csv", index=False)

    # 2. Budget sensitivity across ALL rules + strict 1-to-1 single-site subset
    sens_rows = []
    for pname, pdf, mods in [("multimetal", mm_df, MULTIMETAL_MODELS), ("zinc", zn_df, ZINC_MODELS)]:
        for bname in ("top_n_plus_4", "fixed_5", "top_n_plus_2", "top_n", "fixed_10", "all"):
            _, eff = summarize_panel(pdf, pname, mods, f"hit_{bname}", f"kept_cands_{bname}")
            eff["rule"] = bname
            eff["subset"] = "full_panel"
            sens_rows.append(eff)
        for m in mods:
            sm = pdf[pdf["model_id"] == m]
            piv_n = sm.pivot(index="site_id", columns="state", values="n_eval_sites_in_input")
            s1to1 = set(piv_n[(piv_n["holo"] == 1) & (piv_n["apo"] == 1) & (piv_n["afdb"] == 1)].index)
            _, eff1 = summarize_panel(sm[sm["site_id"].isin(s1to1)], pname, (m,), "hit_fixed_5", "kept_cands_fixed_5")
            eff1["rule"] = "strict_1to1_top5"
            eff1["subset"] = "single_site_inputs"
            sens_rows.append(eff1)
    pd.concat(sens_rows, ignore_index=True).to_csv(OUT_DIR / "budget_sensitivity_paired_effects.csv", index=False)

    # 3. QC tier (green vs amber) under primary Top-(n+4)
    qc_rows = []
    for pname, pdf, mods in [("multimetal", mm_df, MULTIMETAL_MODELS), ("zinc", zn_df, ZINC_MODELS)]:
        for tier in ("green", "amber"):
            sub = pdf[pdf["qc_tier"] == tier]
            _, eff = summarize_panel(sub, pname, mods, "hit_top_n_plus_4", "kept_cands_top_n_plus_4")
            eff["qc_tier"] = tier
            qc_rows.append(eff)
    pd.concat(qc_rows, ignore_index=True).to_csv(OUT_DIR / "qc_tier_top_n_plus_4.csv", index=False)

    # 4. Per-metal paired effects under Top-(n+4) on multimetal panel
    metal_rows = []
    for metal, mg in mm_df.groupby("metal"):
        _, eff = summarize_panel(mg, "multimetal", MULTIMETAL_MODELS, "hit_top_n_plus_4", "kept_cands_top_n_plus_4")
        eff["metal"] = metal
        metal_rows.append(eff)
    pd.concat(metal_rows, ignore_index=True).to_csv(OUT_DIR / "per_metal_top_n_plus_4.csv", index=False)

    # 5. Four-way failure pathway breakdown under Top-(n+4)
    fail_rows = []
    for pname, pdf, mods in [("multimetal", mm_df, MULTIMETAL_MODELS), ("zinc", zn_df, ZINC_MODELS)]:
        for m in mods:
            sm = pdf[pdf["model_id"] == m]
            h = sm[sm["state"] == "holo"].set_index("site_id")
            h_hits = h[h["hit_top_n_plus_4"]].index
            n_h = len(h_hits)
            for st in ("apo", "afdb"):
                t = sm[sm["state"] == st].set_index("site_id").loc[h_hits]
                retained = int(t["hit_top_n_plus_4"].sum())
                rank_fail = int((~t["hit_top_n_plus_4"] & t["hit_all"]).sum())
                zero_cand = int((~t["hit_all"] & (t["candidate_count"] == 0)).sum())
                cand_nomatch = int((~t["hit_all"] & (t["candidate_count"] > 0)).sum())
                assert retained + rank_fail + zero_cand + cand_nomatch == n_h
                fail_rows.append({
                    "panel": pname, "model_id": m, "target_state": st, "holo_hits": n_h,
                    "retained_n": retained, "retained_pct": retained / n_h * 100.0,
                    "rank_fail_n": rank_fail, "rank_fail_pct": rank_fail / n_h * 100.0,
                    "zero_cand_n": zero_cand, "zero_cand_pct": zero_cand / n_h * 100.0,
                    "cand_nomatch_n": cand_nomatch, "cand_nomatch_pct": cand_nomatch / n_h * 100.0,
                })
    fail_df = pd.DataFrame(fail_rows)
    fail_df.to_csv(OUT_DIR / "failure_pathways_top_n_plus_4.csv", index=False)

    # 6. E3 conformational category x retention & RMSD quartile retention under Top-(n+4)
    e3 = pd.read_parquet(ROOT / "data/analysis/v1/e3_reference_separation_v1/full/site_state_rmsd.parquet")
    tau = 1.166290649
    e3 = e3[e3["all_atom_rmsd_apo_holo_A"].notna() & e3["all_atom_rmsd_afdb_holo_A"].notna() & e3["all_atom_rmsd_afdb_apo_A"].notna()].copy()
    dHA = e3["all_atom_rmsd_apo_holo_A"].to_numpy(float)
    dFH = e3["all_atom_rmsd_afdb_holo_A"].to_numpy(float)
    dFA = e3["all_atom_rmsd_afdb_apo_A"].to_numpy(float)
    minF = np.minimum(dFH, dFA)
    e3["conf_class"] = np.where(
        dHA <= tau,
        np.where(minF <= tau, "similar_near", "similar_deviating"),
        np.where((dFH > dHA) & (dFA > dHA), "separated_neither",
                 np.where(dFH < dFA, "separated_holo_like", "separated_apo_like")),
    )
    e3_map = e3[["site_id", "all_atom_rmsd_apo_holo_A", "all_atom_rmsd_afdb_holo_A", "all_atom_rmsd_afdb_apo_A", "conf_class"]].drop_duplicates("site_id")

    e3_perf_rows, q_rows = [], []
    for pname, pdf, mods in [("multimetal", mm_df, MULTIMETAL_MODELS), ("zinc", zn_df, ZINC_MODELS)]:
        merged = pdf.merge(e3_map, on="site_id", how="inner")
        for cls_name, cg in merged.groupby("conf_class"):
            for m in mods:
                sm = cg[cg["model_id"] == m]
                piv = sm.pivot(index=["site_id", "nr30_cluster_id"], columns="state", values="hit_top_n_plus_4").reset_index()
                cl = piv["nr30_cluster_id"].to_numpy()
                h_b = piv["holo"].to_numpy(float)
                f_b = piv["afdb"].to_numpy(float)
                both = h_b * f_b
                ret = float(both.sum() / h_b.sum() * 100.0) if h_b.sum() > 0 else np.nan
                r_lo, r_hi = cluster_bootstrap_ratio_ci(both * 100.0, h_b, cl)
                e3_perf_rows.append({
                    "panel": pname, "conf_class": cls_name, "model_id": m,
                    "n_sites": len(piv), "holo_hits": int(h_b.sum()),
                    "holo_recall_pct": float(h_b.mean() * 100.0),
                    "afdb_recall_pct": float(f_b.mean() * 100.0),
                    "afdb_retention_pct": ret, "ret_ci_lo": r_lo, "ret_ci_hi": r_hi,
                })
        panel_sites_e3 = merged[["site_id", "all_atom_rmsd_apo_holo_A", "all_atom_rmsd_afdb_holo_A"]].drop_duplicates("site_id").copy()
        for target_st, rmsd_col in [("apo", "all_atom_rmsd_apo_holo_A"), ("afdb", "all_atom_rmsd_afdb_holo_A")]:
            panel_sites_e3["qbin"] = pd.qcut(panel_sites_e3[rmsd_col], 4, labels=["Q1", "Q2", "Q3", "Q4"])
            qmeta = panel_sites_e3.groupby("qbin", observed=True)[rmsd_col].agg(["count", "min", "median", "max"])
            m_q = merged.merge(panel_sites_e3[["site_id", "qbin"]], on="site_id", how="inner")
            for qlabel in ("Q1", "Q2", "Q3", "Q4"):
                qm = m_q[m_q["qbin"] == qlabel]
                for m in mods:
                    sm = qm[qm["model_id"] == m]
                    piv = sm.pivot(index=["site_id", "nr30_cluster_id"], columns="state", values="hit_top_n_plus_4").reset_index()
                    cl = piv["nr30_cluster_id"].to_numpy()
                    h_b = piv["holo"].to_numpy(float)
                    t_b = piv[target_st].to_numpy(float)
                    both = h_b * t_b
                    ret = float(both.sum() / h_b.sum() * 100.0) if h_b.sum() > 0 else np.nan
                    r_lo, r_hi = cluster_bootstrap_ratio_ci(both * 100.0, h_b, cl)
                    q_rows.append({
                        "panel": pname, "target_state": target_st, "quartile": qlabel, "model_id": m,
                        "quartile_n_sites": int(qmeta.loc[qlabel, "count"]),
                        "rmsd_min": float(qmeta.loc[qlabel, "min"]),
                        "rmsd_median": float(qmeta.loc[qlabel, "median"]),
                        "rmsd_max": float(qmeta.loc[qlabel, "max"]),
                        "holo_hits": int(h_b.sum()),
                        "retention_pct": ret, "ret_ci_lo": r_lo, "ret_ci_hi": r_hi,
                    })
    pd.DataFrame(e3_perf_rows).to_csv(OUT_DIR / "conf_class_performance_top_n_plus_4.csv", index=False)
    pd.DataFrame(q_rows).to_csv(OUT_DIR / "rmsd_quartile_retention_top_n_plus_4.csv", index=False)

    # 7. Training overlap audit on 303 Zn panel
    ov = pd.read_csv(ROOT / "data/analysis/rebuttal_20261031/training_overlap_sites.csv", keep_default_na=False)
    ov_rows = []
    for model_id, pool_name in [("MOM2", "available_development_pool"), ("SuperMetal", "released_train"), ("SuperMetal", "released_train_plus_val")]:
        sub_ov = ov[(ov["model_id"] == model_id) & (ov["training_pool"] == pool_name)][["site_id", "sequence_overlap"]].drop_duplicates("site_id")
        m_zn = zn_df[zn_df["model_id"] == model_id].merge(sub_ov, on="site_id", how="left")
        assert m_zn["sequence_overlap"].notna().all()
        for ov_flag, grp_label in [(False, "no_overlap"), (True, "overlap")]:
            g = m_zn[m_zn["sequence_overlap"] == ov_flag]
            for bname in ("top_n_plus_4", "fixed_5"):
                _, eff = summarize_panel(g, "zinc", (model_id,), f"hit_{bname}", f"kept_cands_{bname}")
                eff["training_pool"] = pool_name
                eff["overlap_group"] = grp_label
                eff["rule"] = bname
                eff["n_clusters"] = int(g["nr30_cluster_id"].nunique())
                ov_rows.append(eff)
    ov_df = pd.concat(ov_rows, ignore_index=True)
    ov_df.to_csv(OUT_DIR / "training_overlap_zinc_top_n_plus_4.csv", index=False)

    files = sorted(OUT_DIR.glob("*.csv")) + sorted(OUT_DIR.glob("*.parquet"))
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "primary_budget": "Top-(n+4) per unique structure input (n = independent evaluable sites for model on input)",
        "bootstrap_reps": N_BOOT,
        "panels": {"multimetal": len(mm_sites), "zinc": len(zn_sites)},
        "files": {f.name: {"size": f.stat().st_size, "sha256": sha256_file(f)} for f in files},
    }
    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n=== PRIMARY Top-(n+4) PAIRED EFFECTS ===", flush=True)
    print(eff_primary[["panel", "model_id", "comparison", "n_sites", "holo_recall_pct", "target_recall_pct", "delta_pp", "ci_lo", "ci_hi", "retention_pct"]].to_string(index=False), flush=True)
    print("\n=== FAILURE PATHWAYS Top-(n+4) ===", flush=True)
    print(fail_df[["panel", "model_id", "target_state", "holo_hits", "retained_pct", "rank_fail_pct", "zero_cand_pct", "cand_nomatch_pct"]].to_string(index=False), flush=True)
    print("\n=== TRAINING OVERLAP (303 Zn, Top-(n+4)) ===", flush=True)
    print(ov_df[ov_df["rule"] == "top_n_plus_4"][["model_id", "training_pool", "overlap_group", "comparison", "n_sites", "n_clusters", "holo_recall_pct", "target_recall_pct", "delta_pp", "ci_lo", "ci_hi"]].to_string(index=False), flush=True)
    print("\nALL_AAAI27_FINAL_METRICS_DONE", flush=True)


if __name__ == "__main__":
    main()

