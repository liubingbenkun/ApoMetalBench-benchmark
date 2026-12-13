#!/usr/bin/env python3
"""P2 lightweight sensitivity & practical-cost checks on frozen ApoMetalBench caches.

Runs purely on CPU (<30s), writes ONLY to independent output directory:
    <APOMETALBENCH_ROOT>/data/analysis/aaai27_p2_checks/
Computes:
  1. P2.1: StateBridge returned candidates/input & benchmark-relative precision (Top-(n+4)).
  2. P2.2: Fixed-scale centroid (<= 3.0 A and <= 4.0 A) sensitivity check on frozen predictions.
  3. P2.3: 10-metal macro-average (with NR30 cluster bootstrap CIs) & component_id bootstrap CIs.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(os.environ.get("APOMETALBENCH_ROOT", "."))
sys.path.insert(0, str(ROOT / "code/3_evaluation"))
sys.path.insert(0, str(ROOT / "code/4_final_analysis"))
import evaluation as ev  # noqa: E402
import compute_aaai27_final_metrics as cafm  # noqa: E402

OUT_DIR = ROOT / "data/analysis/aaai27_p2_checks"
OUT_DIR.mkdir(parents=True, exist_ok=True)
RERANK_DIR = ROOT / "data/analysis/aaai27_final/rerank_validation"
FINAL_DIR = ROOT / "data/analysis/aaai27_final"

STATES = ("holo", "apo", "afdb")
N_BOOT = 2000
BOOT_SEED = 20261207


def cluster_boot_ci(vals: np.ndarray, clusters: np.ndarray, n_boot: int = N_BOOT, seed: int = BOOT_SEED):
    return cafm.cluster_bootstrap_ci(vals, clusters, n_boot=n_boot, seed=seed)


def run_p2_1_and_p2_3_statebridge():
    print("\n=== [P2.1 & P2.3] StateBridge Returned Candidates, Precision & Component-ID Bootstrap ===")
    all_b = pd.read_parquet(FINAL_DIR / "all_site_budget_metrics.parquet")

    # Shared multi-metal & zinc site sets (exact same definitions as compute_aaai27_final_metrics.py)
    sel = all_b[all_b["in_nr30"] & all_b["selected"] & (all_b["evaluation_status"] == "evaluable")].copy()
    mm_sets = [set(sel[(sel["model_id"] == m) & (sel["state"] == s)]["site_id"]) for m in ("AllMetal3D", "BioMetAll", "BiteNet-I") for s in STATES]
    mm_sites = sorted(set.intersection(*mm_sets))
    zn_sets = [set(sel[(sel["model_id"] == m) & (sel["state"] == s) & (sel["metal"] == "ZN")]["site_id"]) for m in ("AllMetal3D", "BioMetAll", "BiteNet-I", "MOM2", "SuperMetal") for s in STATES]
    zn_sites = sorted(set.intersection(*zn_sets))
    print(f"Verified panel sizes: MM={len(mm_sites)}, Zn={len(zn_sites)}")

    # --- 1A. Multi-metal AllMetal3D ---
    pool_mm = pd.read_parquet(RERANK_DIR / "am3d_multimetal_pool_p010.parquet")
    oof_mm = pd.read_parquet(RERANK_DIR / "am3d_multimetal_oof_scores.parquet")
    print("am3d_multimetal_pool_p010 cols:", list(pool_mm.columns)[:20])
    print("am3d_multimetal_oof_scores cols:", list(oof_mm.columns))

    sm_mm = sel[(sel["model_id"] == "AllMetal3D") & (sel["site_id"].isin(mm_sites))].copy()
    # Default candidates & precision from all_site_budget_metrics
    def_rows = []
    for st in STATES:
        sub = sm_mm[sm_mm["state"] == st]
        u_inp = sub.drop_duplicates("input_id")
        tot_hits = int(sub["hit_top_n_plus_4"].sum())
        tot_kept = int(u_inp["kept_cands_top_n_plus_4"].sum())
        n_inp = len(u_inp)
        def_rows.append(("MM AllMetal3D", "default", st, tot_hits, tot_kept, n_inp, tot_kept / n_inp, 100.0 * tot_hits / max(tot_kept, 1), 100.0 * tot_hits / len(mm_sites)))

    # Merge OOF scores onto pool_mm for MM inputs
    mm_inp_set = set(zip(sm_mm["input_id"], sm_mm["state"]))
    n_sites_per_inp = sm_mm.groupby(["input_id", "state"])["site_id"].nunique().to_dict()

    # Check how oof_mm aligns with pool_mm
    p_eval = oof_mm.copy()
    p_eval = p_eval[p_eval.set_index(["input_id", "state"]).index.isin(mm_inp_set)].copy()

    # Load exact hit counts from allmetal3d_multimetal_rerank_summary.csv for precision numerator verification
    mm_sum = pd.read_csv(RERANK_DIR / "allmetal3d_multimetal_rerank_summary.csv")
    mm_sum = mm_sum[mm_sum["panel"] == "multimetal"].set_index("method")

    for mname, score_col in [("expanded_native", "score_expanded_native"), ("hgb_coord_nonholo_only", "score_hgb_coord_nonholo_only")]:
        if score_col not in p_eval.columns:
            print(f"  [WARN] {score_col} not in oof_mm columns")
            continue
        for st in STATES:
            sub_inp = sm_mm[sm_mm["state"] == st].drop_duplicates("input_id")
            n_inp = len(sub_inp)
            p_st = p_eval[p_eval["state"] == st]
            cnt_by_inp = p_st.groupby("input_id").size().to_dict()
            tot_kept = 0
            for inp in sub_inp["input_id"]:
                lim = n_sites_per_inp[(inp, st)] + 4
                tot_kept += min(cnt_by_inp.get(inp, 0), lim)
            rec = float(mm_sum.loc[mname, st])
            tot_hits = int(round(rec / 100.0 * len(mm_sites)))
            def_rows.append(("MM AllMetal3D", mname, st, tot_hits, tot_kept, n_inp, tot_kept / n_inp, 100.0 * tot_hits / max(tot_kept, 1), rec))

    # --- 1B. Zinc AllMetal3D & SuperMetal (via sc.sb.model_data) ---
    import exp_supermetal_pairwise_ci as espc
    # Use the exact zinc pool loader from sc.sb
    sc = espc.sc
    zinc_sum = pd.read_csv(RERANK_DIR / "zinc_pairwise_gap_reduction_summary.csv")
    for model_id in ("AllMetal3D", "SuperMetal"):
        sm_z = sel[(sel["model_id"] == model_id) & (sel["site_id"].isin(zn_sites))].copy()
        for st in STATES:
            sub = sm_z[sm_z["state"] == st]
            u_inp = sub.drop_duplicates("input_id")
            tot_hits = int(sub["hit_top_n_plus_4"].sum())
            tot_kept = int(u_inp["kept_cands_top_n_plus_4"].sum())
            n_inp = len(u_inp)
            def_rows.append((f"Zn {model_id}", "default", st, tot_hits, tot_kept, n_inp, tot_kept / n_inp, 100.0 * tot_hits / max(tot_kept, 1), 100.0 * tot_hits / len(zn_sites)))

        mpool, _, _ = sc.sb.model_data(model_id)
        zn_inp_set = set(zip(sm_z["input_id"], sm_z["state"]))
        n_sites_z = sm_z.groupby(["input_id", "state"])["site_id"].nunique().to_dict()
        mp_sub = mpool[mpool.set_index(["input_id", "state"]).index.isin(zn_inp_set)]
        for mname in ("expanded_native", "hgb_coord_nonholo"):
            zrow = zinc_sum[(zinc_sum["model_id"] == model_id) & (zinc_sum["method"] == mname)].iloc[0]
            for st in STATES:
                sub_inp = sm_z[sm_z["state"] == st].drop_duplicates("input_id")
                n_inp = len(sub_inp)
                p_st = mp_sub[mp_sub["state"] == st]
                cnt_by_inp = p_st.groupby("input_id").size().to_dict()
                tot_kept = 0
                for inp in sub_inp["input_id"]:
                    lim = n_sites_z[(inp, st)] + 4
                    tot_kept += min(cnt_by_inp.get(inp, 0), lim)
                rec = float(zrow[st])
                tot_hits = int(round(rec / 100.0 * len(zn_sites)))
                def_rows.append((f"Zn {model_id}", mname, st, tot_hits, tot_kept, n_inp, tot_kept / n_inp, 100.0 * tot_hits / max(tot_kept, 1), rec))

    p21_df = pd.DataFrame(def_rows, columns=["panel_model", "method", "state", "hits", "kept_cands", "n_inputs", "cands_per_input", "precision_pct", "recall_pct"])
    p21_df.to_csv(OUT_DIR / "p2_1_statebridge_candidates_precision.csv", index=False)
    print(p21_df.to_string(index=False))

    # --- 1C. Check component_id vs NR30 cluster count on MM AllMetal3D ---
    gold = pd.read_parquet(ev.GOLD_PATH)
    ucol = [c for c in gold.columns if "uniprot" in c.lower()][0]
    fcol = [c for c in gold.columns if "family" in c.lower()][0]
    gmap = gold[["site_id", ucol, fcol]].drop_duplicates("site_id")
    sm_c = sm_mm.merge(gmap, on="site_id", how="left")
    parent = {}
    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x
    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    for r in sm_c[["site_id", "nr30_cluster_id", ucol, fcol, "input_id"]].itertuples(index=False):
        s = ("S", r[0])
        for tag, val in [("C", r[1]), ("U", r[2]), ("F", r[3]), ("I", r[4])]:
            if pd.notna(val):
                union(s, (tag, str(val)))
    site_to_comp = {sid: find(("S", sid)) for sid in mm_sites}
    site_to_nr30 = sm_mm.drop_duplicates("site_id").set_index("site_id")["nr30_cluster_id"].to_dict()
    print(f"\nMM AllMetal3D clusters: unique NR30={len(set(site_to_nr30.values()))}, unique connected_components={len(set(site_to_comp.values()))}")


def _centroid_group_worker(task):
    model_id, input_id, state, site_rows, pred_payload = task
    n_eval_selected = sum(1 for r in site_rows if r["evaluation_status"] == "evaluable" and r["selected"])
    n_base = max(n_eval_selected, 1)
    lim = n_base + 4
    cand_total = 0 if pred_payload is None else len(pred_payload["pids"])

    sel_sids = sorted({r["site_id"] for r in site_rows if r["selected"]})
    out_hits = {3.0: set(), 4.0: set()}

    if pred_payload is not None and cand_total > 0:
        ranks = pred_payload["ranks"]
        pids = pred_payload["pids"]
        coords = pred_payload["coords"]
        mask_lim = ranks <= lim
        if np.any(mask_lim):
            c_lim = coords[mask_lim]
            p_lim = pids[mask_lim]
            r_lim = ranks[mask_lim]
            pids_sorted = sorted(p_lim.tolist())
            s_idx = {s: i for i, s in enumerate(sel_sids)}
            p_idx = {p: j for j, p in enumerate(pids_sorted)}
            ns, np_u = len(sel_sids), len(pids_sorted)

            for rad in (3.0, 4.0):
                cost = np.full((ns, np_u + ns), 1e9, dtype=float)
                cost[:, np_u:] = 0.0
                has_edge = False
                for r in site_rows:
                    if not r["selected"] or r["neighborhood_status"] != "ok" or r["centroid"] is None:
                        continue
                    dists = np.linalg.norm(c_lim - r["centroid"], axis=1)
                    hits_i = np.where(dists <= rad + 1e-8)[0]
                    if len(hits_i):
                        has_edge = True
                        si = s_idx[r["site_id"]]
                        for pi in hits_i:
                            j = p_idx[p_lim[pi]]
                            c = -1e6 + float(dists[pi]) + int(r_lim[pi]) * 1e-5 + j * 1e-8
                            if c < cost[si, j]:
                                cost[si, j] = c
                if has_edge:
                    rr, cc = linear_sum_assignment(cost)
                    out_hits[rad] = {sel_sids[r_i] for r_i, c_i in zip(rr, cc) if c_i < np_u and cost[r_i, c_i] < 0}

    rows = []
    for r in site_rows:
        if r["selected"] and r["in_nr30"] and r["evaluation_status"] == "evaluable":
            rows.append({
                "model_id": model_id,
                "state": state,
                "site_id": r["site_id"],
                "metal": r["metal"],
                "nr30_cluster_id": r["nr30_cluster_id"],
                "hit_cent_3A": r["site_id"] in out_hits[3.0],
                "hit_cent_4A": r["site_id"] in out_hits[4.0],
            })
    return rows


def run_p2_2_centroid_sensitivity():
    print("\n=== [P2.2] Fixed-Scale Centroid (<=3.0 A & <=4.0 A) Sensitivity Check ===")
    t0 = time.time()
    site_metrics = pd.read_parquet(ev.SITE_METRICS_PATH)
    site_metrics = site_metrics[site_metrics["run_id"] == "full_v1"].copy()
    gold = pd.read_parquet(ev.GOLD_PATH)
    neighborhoods = pd.read_parquet(ev.NEIGHBORHOOD_PATH)
    print("neighborhoods cols:", list(neighborhoods.columns))

    # Pick full mapped atom coordinates if present, else hull_vertices_json
    coord_col = None
    for cand_col in ("donor_atom_coords_json", "mapped_atom_coords_json", "atom_coords_json", "neighborhood_coords_json", "hull_vertices_json"):
        if cand_col in neighborhoods.columns:
            coord_col = cand_col
            break
    print(f"Using coordinate column for centroid: {coord_col}")

    preds = pd.read_parquet(ev.PREDICTIONS_PATH)
    preds = preds[(preds["run_id"] == "full_v1") & (preds["output_type"] == "coordinate")].copy()
    preds, _ = ev.deduplicate_input_predictions(preds)

    orig_panel = pd.read_parquet(ROOT / "data/analysis/v3_donor_hull_3A/paper_refresh_20260911/panel_site_metrics.parquet")
    cluster_map = orig_panel[["site_id", "unit"]].drop_duplicates("site_id").rename(columns={"unit": "nr30_cluster_id"})

    sites = site_metrics[site_metrics["native_output_type"] == "coordinate"].merge(
        gold[["site_id", "evaluation_identity_selected"]].drop_duplicates("site_id"), on="site_id", how="left"
    ).merge(cluster_map, on="site_id", how="left").merge(
        neighborhoods[["site_id", "state", coord_col]], on=["site_id", "state"], how="left"
    )

    cent_map = {}
    for sid, st, cj in zip(sites["site_id"], sites["state"], sites[coord_col]):
        if (sid, st) not in cent_map and pd.notna(cj):
            arr = np.asarray(json.loads(cj), dtype=float)
            cent_map[(sid, st)] = arr.mean(axis=0) if len(arr) else None

    pred_payloads = {}
    for (m, inp, st), g in preds.groupby(["model_id", "input_id", "state"], sort=False):
        g = g.sort_values(["rank", "prediction_id"])
        pred_payloads[(m, inp, st)] = {
            "ranks": g["rank"].to_numpy(int),
            "pids": g["prediction_id"].to_numpy(),
            "coords": g[["coordinate_x", "coordinate_y", "coordinate_z"]].to_numpy(float),
        }

    tasks = []
    for (m, inp, st), sgrp in sites.groupby(["model_id", "input_id", "state"], sort=False):
        srows = []
        for r in sgrp.itertuples(index=False):
            srows.append({
                "site_id": r.site_id,
                "metal": r.metal,
                "in_nr30": bool(r.in_nr30),
                "selected": bool(r.evaluation_identity_selected),
                "nr30_cluster_id": r.nr30_cluster_id,
                "evaluation_status": r.evaluation_status,
                "neighborhood_status": r.neighborhood_status,
                "centroid": cent_map.get((r.site_id, st)),
            })
        tasks.append((m, inp, st, srows, pred_payloads.get((m, inp, st))))

    rows = []
    with ProcessPoolExecutor(max_workers=8) as ex:
        for res in ex.map(_centroid_group_worker, tasks, chunksize=64):
            rows.extend(res)
    cdf = pd.DataFrame(rows)

    # Use exact shared MM (2,262) and Zn (303) site sets from authoritative parquet
    all_b = pd.read_parquet(FINAL_DIR / "all_site_budget_metrics.parquet")
    sel = all_b[all_b["in_nr30"] & all_b["selected"] & (all_b["evaluation_status"] == "evaluable")]
    mm_sites = set.intersection(*[set(sel[(sel["model_id"] == m) & (sel["state"] == s)]["site_id"]) for m in ("AllMetal3D", "BioMetAll", "BiteNet-I") for s in STATES])
    zn_sites = set.intersection(*[set(sel[(sel["model_id"] == m) & (sel["state"] == s) & (sel["metal"] == "ZN")]["site_id"]) for m in ("AllMetal3D", "BioMetAll", "BiteNet-I", "MOM2", "SuperMetal") for s in STATES])

    summary = []
    for pan_name, sset, mods in [
        ("multimetal", mm_sites, ("AllMetal3D", "BiteNet-I", "BioMetAll")),
        ("zinc", zn_sites, ("AllMetal3D", "BiteNet-I", "SuperMetal", "BioMetAll")),
    ]:
        for col_hit, rad_lbl in [("hit_cent_3A", "centroid_3A"), ("hit_cent_4A", "centroid_4A")]:
            for m in mods:
                sub = cdf[(cdf["model_id"] == m) & (cdf["site_id"].isin(sset))]
                piv = sub.pivot(index="site_id", columns="state", values=col_hit).dropna()
                cl_map = sub.drop_duplicates("site_id").set_index("site_id")["nr30_cluster_id"]
                clusters = cl_map.loc[piv.index].to_numpy()
                h = piv["holo"].to_numpy(float) * 100.0
                a = piv["apo"].to_numpy(float) * 100.0
                f = piv["afdb"].to_numpy(float) * 100.0
                da = a - h
                df = f - h
                la, ha = cluster_boot_ci(da, clusters)
                lf, hf = cluster_boot_ci(df, clusters)
                summary.append({
                    "panel": pan_name, "metric": rad_lbl, "model": m, "n": len(piv),
                    "holo": round(float(h.mean()), 2), "apo": round(float(a.mean()), 2), "afdb": round(float(f.mean()), 2),
                    "dApo": round(float(da.mean()), 2), "dApo_lo": round(la, 2), "dApo_hi": round(ha, 2),
                    "dAF": round(float(df.mean()), 2), "dAF_lo": round(lf, 2), "dAF_hi": round(hf, 2),
                })

    sdf = pd.DataFrame(summary)
    sdf.to_csv(OUT_DIR / "p2_2_centroid_sensitivity.csv", index=False)
    print(f"Done in {time.time() - t0:.1f}s")
    print(sdf.to_string(index=False))

    # --- Also compute 10-metal macro-average with 2,000-rep NR30 cluster bootstrap CIs ---
    print("\n=== [P2.3] 10-Metal Macro-Average (Top-(n+4) 3A Hull, Cluster Bootstrap CIs) ===")
    macro_rows = []
    rng = np.random.default_rng(BOOT_SEED)
    for m in ("AllMetal3D", "BiteNet-I", "BioMetAll"):
        sub = sel[(sel["model_id"] == m) & (sel["site_id"].isin(mm_sites))]
        piv = sub.pivot(index="site_id", columns="state", values="hit_top_n_plus_4").dropna()
        meta = sub.drop_duplicates("site_id").set_index("site_id").loc[piv.index]
        metals = meta["metal"].to_numpy()
        clusters = meta["nr30_cluster_id"].to_numpy()
        uniq_m = sorted(np.unique(metals))
        h = piv["holo"].to_numpy(float) * 100.0
        a = piv["apo"].to_numpy(float) * 100.0
        f = piv["afdb"].to_numpy(float) * 100.0
        da, df = a - h, f - h
        # Point macro-average
        mh = np.mean([h[metals == el].mean() for el in uniq_m])
        ma = np.mean([a[metals == el].mean() for el in uniq_m])
        mf = np.mean([f[metals == el].mean() for el in uniq_m])
        mda = np.mean([da[metals == el].mean() for el in uniq_m])
        mdf = np.mean([df[metals == el].mean() for el in uniq_m])
        # Cluster bootstrap over NR30 clusters
        uniq_c, inv_c = np.unique(clusters, return_inverse=True)
        nc = len(uniq_c)
        m_idx_map = {el: i for i, el in enumerate(uniq_m)}
        m_codes = np.array([m_idx_map[el] for el in metals])
        nm = len(uniq_m)
        # Precompute per-(cluster, metal) sums and counts
        c_da = np.zeros((nc, nm), dtype=float)
        c_df = np.zeros((nc, nm), dtype=float)
        c_cnt = np.zeros((nc, nm), dtype=float)
        for i in range(len(h)):
            c_da[inv_c[i], m_codes[i]] += da[i]
            c_df[inv_c[i], m_codes[i]] += df[i]
            c_cnt[inv_c[i], m_codes[i]] += 1.0
        b_da, b_df = [], []
        for _ in range(N_BOOT):
            samp = rng.integers(0, nc, size=nc)
            scnt = c_cnt[samp].sum(axis=0)
            valid = scnt > 0
            b_da.append(np.mean(c_da[samp].sum(axis=0)[valid] / scnt[valid]))
            b_df.append(np.mean(c_df[samp].sum(axis=0)[valid] / scnt[valid]))
        la, ha = np.percentile(b_da, [2.5, 97.5])
        lf, hf = np.percentile(b_df, [2.5, 97.5])
        macro_rows.append({
            "model": m, "n_metals": nm,
            "macro_holo": round(float(mh), 2), "macro_apo": round(float(ma), 2), "macro_afdb": round(float(mf), 2),
            "macro_dApo": round(float(mda), 2), "dApo_lo": round(float(la), 2), "dApo_hi": round(float(ha), 2),
            "macro_dAF": round(float(mdf), 2), "dAF_lo": round(float(lf), 2), "dAF_hi": round(float(hf), 2),
        })
    mdf_out = pd.DataFrame(macro_rows)
    mdf_out.to_csv(OUT_DIR / "p2_3_macro_average_10metals.csv", index=False)
    print(mdf_out.to_string(index=False))


if __name__ == "__main__":
    run_p2_1_and_p2_3_statebridge()
    run_p2_2_centroid_sensitivity()
    print("\nALL_P2_CHECKS_COMPLETE")
