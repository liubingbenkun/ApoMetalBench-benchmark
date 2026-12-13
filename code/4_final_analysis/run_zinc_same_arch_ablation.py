#!/usr/bin/env python3
"""Strictly controlled same-architecture non-holo HGB ablations on the 303-site zinc panel
(AllMetal3D and SuperMetal) with 2,000-replicate NR30 cluster bootstrap 95% CIs.
"""
from __future__ import annotations

import sys
import time
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(os.environ.get("APOMETALBENCH_ROOT", "."))
sys.path.insert(0, str(ROOT / "code/3_evaluation"))
sys.path.insert(0, str(ROOT / "code/4_final_analysis"))
import statebridge_current as sc  # noqa: E402
from exp_coord_rerank_allmetal3d_multimetal import cluster_boot_ci  # noqa: E402
from exp_coord_rerank_zinc import eval_bipartite  # noqa: E402

SB_DIR = ROOT / "data/analysis/v3_donor_hull_3A/statebridge_adapter/full"
FINAL_DIR = ROOT / "data/analysis/aaai27_final/rerank_validation"
OUT_DIR = ROOT / "data/analysis/aaai27_p2_checks"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def run_hgb_oof(Xmat: np.ndarray, y: np.ndarray, folds: np.ndarray, states: np.ndarray, mode: str = "nonholo") -> np.ndarray:
    oof = np.zeros(len(y), dtype=float)
    for f in range(5):
        te = folds == f
        tr = (folds != f) if mode == "all" else ((folds != f) & (states != "holo"))
        ps = np.zeros(te.sum(), dtype=float)
        for sd in (17, 29, 43):
            clf = HistGradientBoostingClassifier(
                max_iter=150, max_depth=4, learning_rate=0.05,
                min_samples_leaf=25, l2_regularization=2.0,
                early_stopping=True, validation_fraction=0.15, random_state=sd,
            )
            clf.fit(Xmat[tr], y[tr])
            ps += clf.predict_proba(Xmat[te])[:, 1]
        oof[te] = ps / 3.0
    return oof


def main() -> None:
    t0 = time.time()
    sc.configure()
    pool = pd.read_parquet(SB_DIR / "candidate_pool_nms.parquet")
    pairs = pd.read_parquet(SB_DIR / "candidate_site_pairs.parquet")
    nr = pd.read_csv(SB_DIR / "cohort_nr30.csv", keep_default_na=False)
    nr_sites = set(nr["site_id"])
    # Restrict to exact 303 shared zinc panel
    all_budget = pd.read_parquet(ROOT / "data/analysis/aaai27_final/all_site_budget_metrics.parquet")
    zn_sites = set(all_budget.loc[all_budget["model_id"] == "SuperMetal", "site_id"].unique()) & nr_sites
    assert len(zn_sites) == 303, f"Expected 303 zinc sites, got {len(zn_sites)}"
    cluster_map = nr.set_index("site_id")["nr30_cluster_id"].to_dict()

    pos_cands = set(pairs.loc[pairs["hull_distance_A"].le(3.0 + 1e-8), "candidate_id"].unique())
    pool["is_pos"] = pool["candidate_id"].isin(pos_cands).astype(int)
    coord_X = np.load(FINAL_DIR / "zinc_coord44_features.npy")
    assert coord_X.shape == (len(pool), 44)

    rel_cols = []
    for col in ["native_score", "p_metal", "p_zn", "local_raw_conf_max_5"]:
        gmax = pool.groupby(["model_id", "input_id", "state"])[col].transform("max")
        gmean = pool.groupby(["model_id", "input_id", "state"])[col].transform("mean")
        gstd = pool.groupby(["model_id", "input_id", "state"])[col].transform("std").fillna(0.0)
        pool[f"{col}_diff_max"] = pool[col] - gmax
        pool[f"{col}_z"] = (pool[col] - gmean) / (gstd + 1e-5)
        rel_cols.extend([f"{col}_diff_max", f"{col}_z"])
    pool["input_pool_size_log"] = np.log1p(pool.groupby(["model_id", "input_id", "state"])["candidate_id"].transform("count"))
    rel_cols.append("input_pool_size_log")

    native_12 = [
        "native_score", "native_rank_recip", "original_candidate", "p_metal", "p_zn", "p_nometal",
        "identity_available", "cluster_member_count_log", "cluster_conf_spread",
        "local_raw_count_5", "local_raw_conf_mean_5", "local_raw_conf_max_5",
    ]
    geom_40 = [c for c in pool.columns if c.startswith(("annulus_", "residue_count_", "backbone_", "sidechain_", "nearest_", "shape_eigen_", "centroid_"))]
    print(f"Feature counts: native_12={len(native_12)}, rel_cols={len(rel_cols)}, geom_40={len(geom_40)}, coord=44", flush=True)

    rows = []
    slist = sorted(zn_sites)
    cl = np.array([cluster_map[s] for s in slist])

    for model_id in ("AllMetal3D", "SuperMetal"):
        mpool, mpairs, minputs = sc.sb.model_data(model_id)
        sub_mask = pool["model_id"].eq(model_id).to_numpy()
        sub = pool[sub_mask].copy().reset_index(drop=True)
        sub_coord = coord_X[sub_mask]
        assert (sub["candidate_id"].to_numpy() == mpool["candidate_id"].to_numpy()).all()

        X_nat = sub[native_12 + rel_cols].to_numpy(np.float32)
        X_coarse_rel = sub[native_12 + rel_cols + geom_40].to_numpy(np.float32)
        X_coarse52 = sub[native_12 + geom_40].to_numpy(np.float32)
        X_chem = np.hstack([X_nat, sub_coord])
        y = sub["is_pos"].to_numpy(int)
        folds = sub["outer_fold"].to_numpy(int)
        states = sub["state"].to_numpy()

        def_sub = all_budget[(all_budget["model_id"] == model_id) & (all_budget["site_id"].isin(zn_sites))]
        def_hits = {(r.site_id, r.state): int(r.hit_top_n_plus_4) for r in def_sub.itertuples(index=False)}
        dh = np.array([def_hits.get((s, "holo"), 0) for s in slist], dtype=float)
        da = np.array([def_hits.get((s, "apo"), 0) for s in slist], dtype=float)
        df_v = np.array([def_hits.get((s, "afdb"), 0) for s in slist], dtype=float)

        exp_out = eval_bipartite(sub, mpairs, minputs, zn_sites, sub["native_prior"].to_numpy(float), mode="top_n_plus_4")
        exp_map = {(r.site_id, r.state): int(r.hit) for r in exp_out.itertuples(index=False)}
        eh = np.array([exp_map.get((s, "holo"), 0) for s in slist], dtype=float)
        ea = np.array([exp_map.get((s, "apo"), 0) for s in slist], dtype=float)
        ef = np.array([exp_map.get((s, "afdb"), 0) for s in slist], dtype=float)

        configs = [
            ("hgb_native_only_nonholo", X_nat, "nonholo"),
            ("hgb_coarse52_nonholo", X_coarse52, "nonholo"),
            ("hgb_coarse_rel_nonholo", X_coarse_rel, "nonholo"),
            ("hgb_coarse52_allstates", X_coarse52, "all"),
            ("hgb_coord_nonholo_verify", X_chem, "nonholo"),
        ]
        for cname, Xmat, mode in configs:
            sc_arr = run_hgb_oof(Xmat, y, folds, states, mode=mode)
            out = eval_bipartite(sub, mpairs, minputs, zn_sites, sc_arr, mode="top_n_plus_4")
            hmap = {(r.site_id, r.state): int(r.hit) for r in out.itertuples(index=False)}
            vh = np.array([hmap.get((s, "holo"), 0) for s in slist], dtype=float)
            va = np.array([hmap.get((s, "apo"), 0) for s in slist], dtype=float)
            vf = np.array([hmap.get((s, "afdb"), 0) for s in slist], dtype=float)

            gr_da = ((va - da) - (vh - dh)) * 100.0
            gr_df = ((vf - df_v) - (vh - dh)) * 100.0
            gr_ea = ((va - ea) - (vh - eh)) * 100.0
            gr_ef = ((vf - ef) - (vh - eh)) * 100.0
            da_lo, da_hi = cluster_boot_ci(gr_da, cl)
            df_lo, df_hi = cluster_boot_ci(gr_df, cl)
            ea_lo, ea_hi = cluster_boot_ci(gr_ea, cl)
            ef_lo, ef_hi = cluster_boot_ci(gr_ef, cl)
            prior_ret = float((vh * dh).sum() / dh.sum() * 100.0)
            rows.append({
                "model_id": model_id, "method": cname, "n_dims": Xmat.shape[1],
                "holo": vh.mean() * 100, "apo": va.mean() * 100, "afdb": vf.mean() * 100,
                "dApo": (va.mean() - vh.mean()) * 100, "dAF": (vf.mean() - vh.mean()) * 100,
                "gr_def_apo": gr_da.mean(), "gr_da_lo": da_lo, "gr_da_hi": da_hi,
                "gr_def_af": gr_df.mean(), "gr_df_lo": df_lo, "gr_df_hi": df_hi,
                "gr_exp_apo": gr_ea.mean(), "gr_ea_lo": ea_lo, "gr_ea_hi": ea_hi,
                "gr_exp_af": gr_ef.mean(), "gr_ef_lo": ef_lo, "gr_ef_hi": ef_hi,
                "prior_holo_ret": prior_ret,
            })

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "zinc_same_arch_hgb_ablation.csv", index=False)
    print(f"\n=== ZINC SAME-ARCH HGB ABLATIONS ({time.time()-t0:.1f}s) ===", flush=True)
    cols = ["model_id", "method", "n_dims", "holo", "apo", "afdb", "gr_def_apo", "gr_da_lo", "gr_da_hi", "gr_def_af", "gr_df_lo", "gr_df_hi", "prior_holo_ret"]
    print(res_df[cols].to_string(index=False, float_format=lambda x: f"{x:6.2f}"), flush=True)
    print("\n=== vs EXPANDED NATIVE ===", flush=True)
    print(res_df[["model_id", "method", "gr_exp_apo", "gr_ea_lo", "gr_ea_hi", "gr_exp_af", "gr_ef_lo", "gr_ef_hi"]].to_string(index=False, float_format=lambda x: f"{x:6.2f}"), flush=True)


if __name__ == "__main__":
    main()
