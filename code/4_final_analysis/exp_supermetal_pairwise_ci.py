#!/usr/bin/env python3
"""Zinc panel (303 sites): SuperMetal & AllMetal3D within-input Pairwise Ranking with
44-dim coordination donor chemistry features + full 2,000-rep bootstrap 95% CIs on
gap reduction (vs default & vs expanded_native) and prior-holo success retention.
"""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(os.environ.get("APOMETALBENCH_ROOT", "."))
sys.path.insert(0, str(ROOT / "code/3_evaluation"))
sys.path.insert(0, str(ROOT / "code/4_final_analysis"))
import statebridge_current as sc  # noqa: E402
from exp_coord_rerank_allmetal3d_multimetal import (  # noqa: E402
    cluster_boot_ci,
    extract_multimetal_coord_features,
)
from exp_coord_rerank_zinc import eval_bipartite  # noqa: E402

SB_DIR = ROOT / "data/analysis/v3_donor_hull_3A/statebridge_adapter/full"
OUT_DIR = ROOT / "data/analysis/aaai27_final/rerank_validation"
OUT_DIR.mkdir(parents=True, exist_ok=True)


class ResidualPairwiseRanker(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.SiLU(),
            nn.Dropout(0.15),
            nn.Linear(hidden, 32),
            nn.SiLU(),
            nn.Linear(32, 1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x, prior):
        return prior + self.net(x).squeeze(-1)


def train_pairwise_oof(sub: pd.DataFrame, Xmat: np.ndarray, y: np.ndarray, folds: np.ndarray, states: np.ndarray, train_mode: str = "all") -> np.ndarray:
    """Strict 5-fold OOF within-input pairwise softplus ranker (3 seeds averaged)."""
    prior = -np.log(np.maximum(sub["native_pool_rank"].to_numpy(float), 1.0))
    oof = np.zeros(len(sub), dtype=float)

    # Pre-group indices by (input_id, state) for fast pairwise loss
    grp_indices = []
    for (_, st), g in sub.groupby(["input_id", "state"], sort=False):
        idxs = g.index.to_numpy()
        pos_i = idxs[y[idxs] == 1]
        neg_i = idxs[y[idxs] == 0]
        if len(pos_i) > 0 and len(neg_i) > 0:
            grp_indices.append((int(folds[idxs[0]]), st, pos_i, neg_i))

    for f in range(5):
        tr_mask = (folds != f) if train_mode == "all" else ((folds != f) & (states != "holo"))
        te_mask = folds == f
        scaler = StandardScaler()
        Xtr_all = np.nan_to_num(Xmat, 0.0)
        scaler.fit(Xtr_all[tr_mask])
        Xs = scaler.transform(Xtr_all).astype(np.float32)

        device = torch.device("cpu")
        # Build flat vectorized (pos_idx, neg_idx, group_weight) tensors for ONE kernel per epoch!
        p_list, n_list, w_list = [], [], []
        n_active_groups = 0
        for (gf, st, pos_i, neg_i) in grp_indices:
            if gf != f and (train_mode == "all" or st != "holo"):
                # Cartesian product of pos_i x neg_i, balanced per group
                pp = np.repeat(pos_i, len(neg_i))
                nn_arr = np.tile(neg_i, len(pos_i))
                ww = np.full(len(pp), 1.0 / len(pp), dtype=np.float32)
                p_list.append(pp)
                n_list.append(nn_arr)
                w_list.append(ww)
                n_active_groups += 1
        pair_pos = torch.from_numpy(np.concatenate(p_list)).long().to(device)
        pair_neg = torch.from_numpy(np.concatenate(n_list)).long().to(device)
        pair_w = torch.from_numpy(np.concatenate(w_list) / max(n_active_groups, 1)).to(device)

        X_t = torch.from_numpy(Xs).to(device)
        p_t = torch.from_numpy(prior.astype(np.float32)).to(device)
        te_idx = np.where(te_mask)[0]
        X_te = X_t[te_idx]
        p_te = p_t[te_idx]

        pred_acc = np.zeros(len(te_idx), dtype=float)
        for sd in (17, 29, 43):
            torch.manual_seed(sd)
            np.random.seed(sd)
            model = ResidualPairwiseRanker(Xs.shape[1], hidden=64).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=5e-3, weight_decay=1e-3)
            model.train()
            for ep in range(60):
                opt.zero_grad()
                scores_all = model(X_t, p_t)
                loss = (F.softplus(scores_all[pair_neg] - scores_all[pair_pos]) * pair_w).sum()
                loss.backward()
                opt.step()
            model.eval()
            with torch.no_grad():
                pred_acc += model(X_te, p_te).cpu().numpy()
        oof[te_idx] = pred_acc / 3.0
        print(f"    [pairwise {train_mode} on {device}] fold {f} done", flush=True)
    return oof


def main():
    torch.set_num_threads(4)
    t0 = time.time()
    sc.configure()
    pool = pd.read_parquet(SB_DIR / "candidate_pool_nms.parquet")
    pairs = pd.read_parquet(SB_DIR / "candidate_site_pairs.parquet")
    nr = pd.read_csv(SB_DIR / "cohort_nr30.csv", keep_default_na=False)
    oof_old = pd.read_parquet(SB_DIR / "oof_predictions.parquet")
    nr_sites = set(nr["site_id"])
    cluster_map = nr.set_index("site_id")["nr30_cluster_id"].to_dict()

    pos_cands = set(pairs.loc[pairs["hull_distance_A"].le(3.0 + 1e-8), "candidate_id"].unique())
    pool["is_pos"] = pool["candidate_id"].isin(pos_cands).astype(int)

    # Extract 44-dim multi-metal coordination features for zinc pool
    feat_cache = OUT_DIR / "zinc_coord44_features.npy"
    if feat_cache.exists() and np.load(feat_cache).shape[0] == len(pool):
        coord_X = np.load(feat_cache)
    else:
        tasks, idx_groups = [], []
        for pdb_p, g in pool.groupby("input_pdb", sort=False):
            idx_groups.append(g.index.to_numpy())
            tasks.append((pdb_p, g[["coordinate_x", "coordinate_y", "coordinate_z"]].to_numpy(float)))
        coord_X = np.zeros((len(pool), 44), dtype=np.float32)
        with ProcessPoolExecutor(max_workers=8) as ex:
            for idxs, arr in zip(idx_groups, ex.map(extract_multimetal_coord_features, tasks)):
                coord_X[idxs] = arr
        np.save(feat_cache, coord_X)

    # Relative features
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
    all_budget = pd.read_parquet(ROOT / "data/analysis/aaai27_final/all_site_budget_metrics.parquet")

    summary_rows = []
    for model_id in ("AllMetal3D", "SuperMetal"):
        mpool, mpairs, minputs = sc.sb.model_data(model_id)
        sub_mask = pool["model_id"].eq(model_id).to_numpy()
        sub = pool[sub_mask].copy().reset_index(drop=True)
        sub_coord = coord_X[sub_mask]
        X_chem = np.hstack([sub[native_12 + rel_cols].to_numpy(np.float32), sub_coord])
        y = sub["is_pos"].to_numpy(int)
        folds = sub["outer_fold"].to_numpy(int)
        states = sub["state"].to_numpy()

        # Baselines + new pairwise + HGB
        old_ms = oof_old[(oof_old["model_id"] == model_id) & (oof_old["run_id"] == "multistate_small")].set_index("item_id")["native_score"]
        old_sb = oof_old[(oof_old["model_id"] == model_id) & (oof_old["run_id"] == "gap_aware_small")].set_index("item_id")["native_score"]

        pw_all = train_pairwise_oof(sub, X_chem, y, folds, states, train_mode="all")
        pw_nonholo = train_pairwise_oof(sub, X_chem, y, folds, states, train_mode="nonholo")

        # Also HGB allstates & nonholo
        hgb_all = np.zeros(len(sub), dtype=float)
        hgb_nh = np.zeros(len(sub), dtype=float)
        for f in range(5):
            te = folds == f
            for mode_t, arr_out in [("all", hgb_all), ("nonholo", hgb_nh)]:
                tr = (folds != f) if mode_t == "all" else ((folds != f) & (states != "holo"))
                ps = np.zeros(te.sum(), dtype=float)
                for sd in (17, 29, 43):
                    clf = HistGradientBoostingClassifier(
                        max_iter=150, max_depth=4, learning_rate=0.05,
                        min_samples_leaf=25, l2_regularization=2.0,
                        early_stopping=True, validation_fraction=0.15, random_state=sd,
                    )
                    clf.fit(X_chem[tr], y[tr])
                    ps += clf.predict_proba(X_chem[te])[:, 1]
                arr_out[te] = ps / 3.0

        # Rank-normalized ensemble of pairwise + HGB
        def z_in_group(v):
            s = pd.Series(v)
            gm = s.groupby([sub["input_id"], sub["state"]]).transform("mean")
            gs = s.groupby([sub["input_id"], sub["state"]]).transform("std").fillna(1.0)
            return ((s - gm) / (gs + 1e-5)).to_numpy()

        score_dict = {
            "expanded_native": sub["native_prior"].to_numpy(float),
            "old_mlp_multistate": sub["candidate_id"].map(old_ms).fillna(-1e30).to_numpy(float),
            "old_mlp_statebridge": sub["candidate_id"].map(old_sb).fillna(-1e30).to_numpy(float),
            "pairwise_coord_allstates": pw_all,
            "pairwise_coord_nonholo": pw_nonholo,
            "hgb_coord_allstates": hgb_all,
            "hgb_coord_nonholo": hgb_nh,
            "ensemble_pw+hgb_all": 0.5 * z_in_group(pw_all) + 0.5 * z_in_group(hgb_all),
            "ensemble_pw+hgb_nonholo": 0.5 * z_in_group(pw_nonholo) + 0.5 * z_in_group(hgb_nh),
        }

        # Default hits from authoritative Top-(n+4)
        def_sub = all_budget[(all_budget["model_id"] == model_id) & (all_budget["site_id"].isin(nr_sites))]
        def_hits = {(r.site_id, r.state): int(r.hit_top_n_plus_4) for r in def_sub.itertuples(index=False)}

        slist = sorted(nr_sites)
        cl = np.array([cluster_map[s] for s in slist])
        dh = np.array([def_hits.get((s, "holo"), 0) for s in slist], dtype=float)
        da = np.array([def_hits.get((s, "apo"), 0) for s in slist], dtype=float)
        df_v = np.array([def_hits.get((s, "afdb"), 0) for s in slist], dtype=float)

        # Evaluate expanded_native first for vs_exp gap reduction
        exp_out = eval_bipartite(sub, mpairs, minputs, nr_sites, score_dict["expanded_native"], mode="top_n_plus_4")
        exp_map = {(r.site_id, r.state): int(r.hit) for r in exp_out.itertuples(index=False)}
        eh = np.array([exp_map.get((s, "holo"), 0) for s in slist], dtype=float)
        ea = np.array([exp_map.get((s, "apo"), 0) for s in slist], dtype=float)
        ef = np.array([exp_map.get((s, "afdb"), 0) for s in slist], dtype=float)

        # Add default row
        summary_rows.append({
            "model_id": model_id, "method": "default",
            "holo": dh.mean() * 100, "apo": da.mean() * 100, "afdb": df_v.mean() * 100,
            "dApo": (da.mean() - dh.mean()) * 100, "dAF": (df_v.mean() - dh.mean()) * 100,
            "gr_def_apo": 0.0, "gr_da_lo": 0.0, "gr_da_hi": 0.0,
            "gr_def_af": 0.0, "gr_df_lo": 0.0, "gr_df_hi": 0.0,
            "gr_exp_apo": np.nan, "gr_ea_lo": np.nan, "gr_ea_hi": np.nan,
            "gr_exp_af": np.nan, "gr_ef_lo": np.nan, "gr_ef_hi": np.nan,
            "prior_holo_ret": 100.0,
        })

        for mname, sc_arr in score_dict.items():
            out = eval_bipartite(sub, mpairs, minputs, nr_sites, sc_arr, mode="top_n_plus_4")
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
            summary_rows.append({
                "model_id": model_id, "method": mname,
                "holo": vh.mean() * 100, "apo": va.mean() * 100, "afdb": vf.mean() * 100,
                "dApo": (va.mean() - vh.mean()) * 100, "dAF": (vf.mean() - vh.mean()) * 100,
                "gr_def_apo": gr_da.mean(), "gr_da_lo": da_lo, "gr_da_hi": da_hi,
                "gr_def_af": gr_df.mean(), "gr_df_lo": df_lo, "gr_df_hi": df_hi,
                "gr_exp_apo": gr_ea.mean(), "gr_ea_lo": ea_lo, "gr_ea_hi": ea_hi,
                "gr_exp_af": gr_ef.mean(), "gr_ef_lo": ef_lo, "gr_ef_hi": ef_hi,
                "prior_holo_ret": prior_ret,
            })

    res_df = pd.DataFrame(summary_rows)
    res_df.to_csv(OUT_DIR / "zinc_pairwise_gap_reduction_summary.csv", index=False)
    print(f"\n=== ZINC 303-SITE PAIRWISE & HGB GAP-REDUCTION SUMMARY (Top-(n+4), {time.time()-t0:.1f}s) ===", flush=True)
    cols = ["model_id", "method", "holo", "apo", "afdb", "dApo", "dAF", "gr_def_apo", "gr_da_lo", "gr_da_hi", "gr_def_af", "gr_df_lo", "gr_df_hi", "prior_holo_ret"]
    print(res_df[cols].to_string(index=False, float_format=lambda x: f"{x:6.2f}"), flush=True)
    print("\n=== GAP REDUCTION vs EXPANDED NATIVE (95% CI) ===", flush=True)
    print(res_df[["model_id", "method", "gr_exp_apo", "gr_ea_lo", "gr_ea_hi", "gr_exp_af", "gr_ef_lo", "gr_ef_hi"]].to_string(index=False, float_format=lambda x: f"{x:6.2f}"), flush=True)
    print("\nZINC_PAIRWISE_CI_DONE", flush=True)


if __name__ == "__main__":
    main()
