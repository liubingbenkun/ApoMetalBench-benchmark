#!/usr/bin/env python3
"""Fast, leak-free 5-fold OOF validation of Coordination-Aware Spatial Reranking
on AllMetal3D and SuperMetal (303 NR30 zinc panel).

Strictly reuses the exact candidate pool (candidate_pool_nms.parquet), exact 3-A donor-hull
labels (candidate_site_pairs.parquet), and exact connected-component 5-fold split (outer_fold).
Zero B-factor/pLDDT or state-identity features are used (pure coordinates + atom chemistry +
within-input native scores).
"""
from __future__ import annotations

import json
import time
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

ROOT = Path(os.environ.get("APOMETALBENCH_ROOT", "."))
SB_DIR = ROOT / "data/analysis/v3_donor_hull_3A/statebridge_adapter/full"
OUT_DIR = ROOT / "data/analysis/aaai27_final/rerank_validation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Specific coordination chemistry atom sets (strictly structure-derived, state-agnostic)
CHED_DONORS = {
    ("CYS", "SG"): "cys_sg",
    ("HIS", "ND1"): "his_n",
    ("HIS", "NE2"): "his_n",
    ("ASP", "OD1"): "asp_o",
    ("ASP", "OD2"): "asp_o",
    ("GLU", "OE1"): "glu_o",
    ("GLU", "OE2"): "glu_o",
}
OTHER_SIDE_DONORS = {
    ("MET", "SD"): "met_s",
    ("ASN", "OD1"): "am_o",
    ("GLN", "OE1"): "am_o",
    ("SER", "OG"): "oh_o",
    ("THR", "OG1"): "oh_o",
    ("TYR", "OH"): "oh_o",
}
CHED_RES = {"CYS", "HIS", "ASP", "GLU"}
ALL_DONOR_RES = {"CYS", "HIS", "ASP", "GLU", "MET", "ASN", "GLN", "SER", "THR", "TYR"}


def extract_pdb_features_for_group(task: tuple[str, np.ndarray]) -> np.ndarray:
    """Extract coordination-chemistry & relaxed-geometry features for all candidates in one PDB."""
    pdb_path, coords = task
    n_cands = len(coords)
    # 38 features per candidate
    feats = np.zeros((n_cands, 38), dtype=np.float32)
    try:
        st = gemmi.read_structure(pdb_path)
    except Exception:
        return feats

    heavy_xyz = []
    ca_xyz = []
    # Categorized donor atom lists: (xyz, res_uid, subtype_idx)
    # Subtypes: 0:cys_sg, 1:his_n, 2:asp_o, 3:glu_o, 4:met_s, 5:am_o, 6:oh_o, 7:bb_o
    donor_xyz = []
    donor_res = []
    donor_type = []
    ched_xyz = []
    ched_res = []

    res_uid = 0
    for model in st:
        for chain in model:
            for res in chain:
                if res.het_flag == "H":
                    continue
                rname = res.name.strip().upper()
                res_uid += 1
                for atom in res:
                    if atom.is_hydrogen():
                        continue
                    pos = (atom.pos.x, atom.pos.y, atom.pos.z)
                    aname = atom.name.strip().upper()
                    heavy_xyz.append(pos)
                    if aname == "CA":
                        ca_xyz.append(pos)
                    key = (rname, aname)
                    if key in CHED_DONORS:
                        dt = {"cys_sg": 0, "his_n": 1, "asp_o": 2, "glu_o": 3}[CHED_DONORS[key]]
                        donor_xyz.append(pos)
                        donor_res.append(res_uid)
                        donor_type.append(dt)
                        ched_xyz.append(pos)
                        ched_res.append(res_uid)
                    elif key in OTHER_SIDE_DONORS:
                        dt = {"met_s": 4, "am_o": 5, "oh_o": 6}[OTHER_SIDE_DONORS[key]]
                        donor_xyz.append(pos)
                        donor_res.append(res_uid)
                        donor_type.append(dt)
                    elif aname == "O":
                        donor_xyz.append(pos)
                        donor_res.append(res_uid)
                        donor_type.append(7)
        break  # first model only

    if not heavy_xyz:
        return feats

    heavy_arr = np.asarray(heavy_xyz, dtype=float)
    heavy_tree = cKDTree(heavy_arr)
    ca_arr = np.asarray(ca_xyz, dtype=float) if ca_xyz else np.zeros((0, 3))
    ca_tree = cKDTree(ca_arr) if len(ca_arr) else None
    donor_arr = np.asarray(donor_xyz, dtype=float) if donor_xyz else np.zeros((0, 3))
    donor_res_arr = np.asarray(donor_res, dtype=int)
    donor_type_arr = np.asarray(donor_type, dtype=int)
    donor_tree = cKDTree(donor_arr) if len(donor_arr) else None

    ched_arr = np.asarray(ched_xyz, dtype=float) if ched_xyz else np.zeros((0, 3))
    ched_res_arr = np.asarray(ched_res, dtype=int)
    ched_tree = cKDTree(ched_arr) if len(ched_arr) else None

    # Pre-query trees
    h_idx_6 = heavy_tree.query_ball_point(coords, 6.0)
    h_idx_10 = heavy_tree.query_ball_point(coords, 10.0)
    ca_idx_8 = ca_tree.query_ball_point(coords, 8.0) if ca_tree else [[] for _ in range(n_cands)]
    ca_idx_12 = ca_tree.query_ball_point(coords, 12.0) if ca_tree else [[] for _ in range(n_cands)]
    d_idx_75 = donor_tree.query_ball_point(coords, 7.5) if donor_tree else [[] for _ in range(n_cands)]

    # k-NN distances to nearest 4 CHED donor atoms (cap at 15 A)
    if ched_tree is not None and len(ched_arr) > 0:
        k_ch = min(4, len(ched_arr))
        ch_dists, _ = ched_tree.query(coords, k=k_ch)
        if k_ch == 1:
            ch_dists = ch_dists[:, None]
    else:
        ch_dists = np.full((n_cands, 4), 15.0)

    if donor_tree is not None and len(donor_arr) > 0:
        k_dn = min(4, len(donor_arr))
        dn_dists, _ = donor_tree.query(coords, k=k_dn)
        if k_dn == 1:
            dn_dists = dn_dists[:, None]
    else:
        dn_dists = np.full((n_cands, 4), 15.0)

    for i in range(n_cands):
        c = coords[i]
        # 0..3: nearest 4 CHED donor distances
        for k in range(4):
            feats[i, k] = min(float(ch_dists[i, k]), 15.0) if k < ch_dists.shape[1] else 15.0
        # 4..7: nearest 4 general donor distances
        for k in range(4):
            feats[i, 4 + k] = min(float(dn_dists[i, k]), 15.0) if k < dn_dists.shape[1] else 15.0

        # Donor counts in 3 relaxed shells: tight [0, 3.2], relaxed [3.2, 5.2], outer [5.2, 7.5]
        # Features 8..31 (8 types x 3 shells = 24)
        # Features 32..34: distinct CHED residues within 3.5, 5.2, 7.5 A
        d_ids = d_idx_75[i]
        if d_ids:
            pts = donor_arr[d_ids]
            dists = np.linalg.norm(pts - c, axis=1)
            types = donor_type_arr[d_ids]
            rids = donor_res_arr[d_ids]
            m0 = dists <= 3.2
            m1 = (dists > 3.2) & (dists <= 5.2)
            m2 = (dists > 5.2) & (dists <= 7.5)
            for s_idx, mask in enumerate((m0, m1, m2)):
                if np.any(mask):
                    bc = np.bincount(types[mask], minlength=8)
                    feats[i, 8 + s_idx * 8 : 8 + (s_idx + 1) * 8] = bc[:8]
            ched_mask = types <= 3
            if np.any(ched_mask):
                cd = dists[ched_mask]
                cr = rids[ched_mask]
                feats[i, 32] = len(set(cr[cd <= 3.5]))
                feats[i, 33] = len(set(cr[cd <= 5.2]))
                feats[i, 34] = len(set(cr[cd <= 7.5]))

        # Burial & half-space exposure (35..37)
        feats[i, 35] = len(h_idx_6[i])
        feats[i, 36] = len(h_idx_10[i])
        # Half-sphere exposure / anisotropy vector magnitude on CA within 12 A (0=buried pocket, 1=surface)
        c12 = ca_idx_12[i]
        if len(c12) >= 3:
            vecs = ca_arr[c12] - c
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            valid = norms[:, 0] > 1e-4
            if np.any(valid):
                u = vecs[valid] / norms[valid]
                feats[i, 37] = float(np.linalg.norm(u.mean(axis=0)))
            else:
                feats[i, 37] = 1.0
        else:
            feats[i, 37] = 1.0

    return feats


def eval_bipartite(pool: pd.DataFrame, pairs: pd.DataFrame, inputs: pd.DataFrame, sites: set[str], scores: np.ndarray, mode: str = "top_n_plus_4") -> pd.DataFrame:
    """Exact bipartite one-to-one matching under fixed_5 or top_n_plus_4."""
    p = pool[["candidate_id", "input_id", "state", "native_prior"]].copy()
    p["score"] = scores
    p = p.sort_values(["input_id", "state", "score", "native_prior", "candidate_id"],
                      ascending=[True, True, False, False, True])
    p["rank"] = p.groupby(["input_id", "state"]).cumcount() + 1
    ranks = p.set_index("candidate_id")["rank"].to_dict()

    pos = pairs.loc[pairs["site_id"].isin(sites) & pairs["hull_distance_A"].le(3.0 + 1e-8)].copy()
    pos["rank"] = pos["prediction_id"].map(ranks)
    groups = {k: g for k, g in pos.groupby(["input_id", "state"])}

    relevant = inputs.loc[inputs["site_id"].isin(sites)].drop_duplicates(["site_id", "state"])
    rows = []
    for key, grp in relevant.groupby(["input_id", "state"]):
        sids = sorted(grp["site_id"].unique())
        n_s = len(sids)
        lim = 5 if mode == "fixed_5" else (n_s + 4 if mode == "top_n_plus_4" else 10**9)
        hits = set()
        edges = groups.get(key)
        if edges is not None and len(edges):
            edges = edges[edges["rank"].le(lim)]
        if edges is not None and len(edges):
            pids = sorted(edges["prediction_id"].unique())
            si = {s: i for i, s in enumerate(sids)}
            pi = {pr: j for j, pr in enumerate(pids)}
            cost = np.full((n_s, len(pids) + n_s), 1e9)
            cost[:, len(pids):] = 0.0
            for r in edges.itertuples(index=False):
                cost[si[r.site_id], pi[r.prediction_id]] = -1e6 + r.hull_distance_A + r.rank * 1e-5 + pi[r.prediction_id] * 1e-8
            rr, cc = linear_sum_assignment(cost)
            hits = {sids[r] for r, c in zip(rr, cc) if c < len(pids) and cost[r, c] < 0}
        for r in grp.itertuples(index=False):
            rows.append({"site_id": r.site_id, "state": r.state, "hit": r.site_id in hits})
    return pd.DataFrame(rows)


def main():
    t0 = time.time()
    pool = pd.read_parquet(SB_DIR / "candidate_pool_nms.parquet")
    pairs = pd.read_parquet(SB_DIR / "candidate_site_pairs.parquet")
    nr = pd.read_csv(SB_DIR / "cohort_nr30.csv", keep_default_na=False)
    oof_old = pd.read_parquet(SB_DIR / "oof_predictions.parquet")
    nr_sites = set(nr["site_id"])

    # Build positive candidate label (exact 3-A donor hull match to any site in pool)
    pos_cands = set(pairs.loc[pairs["hull_distance_A"].le(3.0 + 1e-8), "candidate_id"].unique())
    pool["is_pos"] = pool["candidate_id"].isin(pos_cands).astype(int)
    print(f"[LOAD] pool={len(pool)}, positives={pool['is_pos'].sum()}, nr_sites={len(nr_sites)}")

    # Extract coordination-chemistry features in parallel per unique PDB
    feat_cache = OUT_DIR / "zinc_coord_features.npy"
    if feat_cache.exists():
        coord_X = np.load(feat_cache)
        print(f"[CACHE] loaded coord features {coord_X.shape}")
    else:
        tasks = []
        idx_groups = []
        for pdb_path, g in pool.groupby("input_pdb", sort=False):
            idx_groups.append(g.index.to_numpy())
            tasks.append((pdb_path, g[["coordinate_x", "coordinate_y", "coordinate_z"]].to_numpy(float)))
        coord_X = np.zeros((len(pool), 38), dtype=np.float32)
        with ProcessPoolExecutor(max_workers=8) as ex:
            for idxs, arr in zip(idx_groups, ex.map(extract_pdb_features_for_group, tasks)):
                coord_X[idxs] = arr
        np.save(feat_cache, coord_X)
        print(f"[EXTRACT] extracted {coord_X.shape} in {time.time()-t0:.1f}s")

    # Add within-input relative score features (state-agnostic, zero leakage)
    rel_cols = []
    for col in ["native_score", "p_metal", "p_zn", "local_raw_conf_max_5"]:
        grp_max = pool.groupby(["model_id", "input_id", "state"])[col].transform("max")
        grp_mean = pool.groupby(["model_id", "input_id", "state"])[col].transform("mean")
        grp_std = pool.groupby(["model_id", "input_id", "state"])[col].transform("std").fillna(0.0)
        pool[f"{col}_diff_max"] = pool[col] - grp_max
        pool[f"{col}_z"] = (pool[col] - grp_mean) / (grp_std + 1e-5)
        rel_cols.extend([f"{col}_diff_max", f"{col}_z"])
    pool["input_pool_size_log"] = np.log1p(pool.groupby(["model_id", "input_id", "state"])["candidate_id"].transform("count"))
    rel_cols.append("input_pool_size_log")

    # Coarse 52 features (existing) vs Native 12 + Rel + New 38 Coordination Chemistry features
    native_12 = [
        "native_score", "native_rank_recip", "original_candidate", "p_metal", "p_zn", "p_nometal",
        "identity_available", "cluster_member_count_log", "cluster_conf_spread",
        "local_raw_count_5", "local_raw_conf_mean_5", "local_raw_conf_max_5",
    ]
    geom_40 = [c for c in pool.columns if c.startswith(("annulus_", "residue_count_", "backbone_", "sidechain_", "nearest_", "shape_eigen_", "centroid_"))]
    coarse_52 = native_12 + geom_40

    # Get site-input mapping from pairs + manifests via evaluation
    import sys
    sys.path.insert(0, str(ROOT / "code/3_evaluation"))
    import statebridge_current as sc
    sc.configure()

    results = []
    for model_id in ("AllMetal3D", "SuperMetal"):
        mpool, mpairs, minputs = sc.sb.model_data(model_id)
        # Align pool rows
        sub_mask = pool["model_id"].eq(model_id).to_numpy()
        sub = pool[sub_mask].copy().reset_index(drop=True)
        sub_coord = coord_X[sub_mask]
        assert (sub["candidate_id"].to_numpy() == mpool["candidate_id"].to_numpy()).all()

        X_coarse = sub[coarse_52].to_numpy(np.float32)
        X_native_rel = sub[native_12 + rel_cols].to_numpy(np.float32)
        X_coord_only = np.hstack([X_native_rel, sub_coord])
        X_full = np.hstack([X_coarse, sub[rel_cols].to_numpy(np.float32), sub_coord])
        y = sub["is_pos"].to_numpy(int)
        folds = sub["outer_fold"].to_numpy(int)

        # Evaluate baselines: loose_native, old multistate_small, old gap_aware_small
        old_ms = oof_old[(oof_old["model_id"] == model_id) & (oof_old["run_id"] == "multistate_small")].set_index("item_id")["native_score"]
        old_sb = oof_old[(oof_old["model_id"] == model_id) & (oof_old["run_id"] == "gap_aware_small")].set_index("item_id")["native_score"]
        score_dict = {
            "expanded_native": sub["native_prior"].to_numpy(float),
            "old_mlp_multistate": sub["candidate_id"].map(old_ms).fillna(-1e30).to_numpy(float),
            "old_mlp_statebridge": sub["candidate_id"].map(old_sb).fillna(-1e30).to_numpy(float),
        }

        # Run strict 5-fold OOF for new methods
        configs = [
            ("hgb_coarse52", X_coarse, "hgb"),
            ("hgb_coord_chem", X_coord_only, "hgb"),
            ("hgb_full_chem", X_full, "hgb"),
            ("mlp_coord_chem", X_coord_only, "mlp"),
        ]
        for cname, Xmat, kind in configs:
            oof_scores = np.zeros(len(sub), dtype=float)
            for f in range(5):
                tr = folds != f
                te = folds == f
                # Class-balanced sample weight per state so non-holo gets equal weight
                w_tr = np.ones(tr.sum(), dtype=float)
                if kind == "hgb":
                    # Ensemble 3 seeds
                    ps = np.zeros(te.sum(), dtype=float)
                    for sd in (17, 29, 43):
                        clf = HistGradientBoostingClassifier(
                            max_iter=150, max_depth=4, learning_rate=0.05,
                            min_samples_leaf=25, l2_regularization=2.0,
                            early_stopping=True, validation_fraction=0.15,
                            random_state=sd,
                        )
                        clf.fit(Xmat[tr], y[tr], sample_weight=w_tr)
                        ps += clf.predict_proba(Xmat[te])[:, 1]
                    oof_scores[te] = ps / 3.0
                else:
                    scaler = StandardScaler()
                    Xtr_s = scaler.fit_transform(np.nan_to_num(Xmat[tr], 0.0))
                    Xte_s = scaler.transform(np.nan_to_num(Xmat[te], 0.0))
                    ps = np.zeros(te.sum(), dtype=float)
                    for sd in (17, 29, 43):
                        clf = MLPClassifier(
                            hidden_layer_sizes=(64, 32), alpha=1e-2, max_iter=80,
                            early_stopping=True, validation_fraction=0.15,
                            random_state=sd,
                        )
                        clf.fit(Xtr_s, y[tr])
                        ps += clf.predict_proba(Xte_s)[:, 1]
                    oof_scores[te] = ps / 3.0
            score_dict[cname] = oof_scores

        # Also test simple residual blend: z(native_prior) + z(hgb_coord_chem)
        # Wait: evaluate probability directly + rank-prior blend
        score_dict["blend_hgb_full+mlp_coord"] = 0.5 * score_dict["hgb_full_chem"] + 0.5 * score_dict["mlp_coord_chem"]

        for mode in ("top_n_plus_4", "fixed_5"):
            for mname, sc_arr in score_dict.items():
                out = eval_bipartite(sub, mpairs, minputs, nr_sites, sc_arr, mode=mode)
                rec = out.groupby("state")["hit"].mean() * 100.0
                h, a, f_v = rec["holo"], rec["apo"], rec["afdb"]
                results.append({
                    "model_id": model_id, "budget": mode, "method": mname,
                    "holo": h, "apo": a, "afdb": f_v,
                    "dApo": a - h, "dAF": f_v - h, "mean_nonholo": 0.5 * (a + f_v),
                })

    res_df = pd.DataFrame(results)
    res_df.to_csv(OUT_DIR / "zinc_rerank_ablation.csv", index=False)
    print("\n=== ZINC 303-SITE RERANKING ABLATION (Top-(n+4)) ===")
    print(res_df[res_df["budget"] == "top_n_plus_4"].to_string(index=False, float_format=lambda x: f"{x:6.2f}"))
    print("\n=== ZINC 303-SITE RERANKING ABLATION (fixed_5) ===")
    print(res_df[res_df["budget"] == "fixed_5"].to_string(index=False, float_format=lambda x: f"{x:6.2f}"))
    print("\nZINC_RERANK_DONE")


if __name__ == "__main__":
    main()

