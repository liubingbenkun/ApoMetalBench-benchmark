#!/usr/bin/env python3
"""Leak-free 5-fold OOF validation of Cross-Ion Spatial NMS + Coordination-Aware Reranking
on BiteNet-I across the full 2,262-site multi-metal NR30 panel (10 metals).

Strict connected-component 5-fold isolation across:
    (nr30_cluster_id, primary_uniprot_id, site_family_id, input_id).
Zero B-factor/pLDDT or structural-state features used.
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
from site_definition_revision import hull_distance  # noqa: E402
from exp_coord_rerank_zinc import extract_pdb_features_for_group  # noqa: E402

OUT_DIR = ROOT / "data/analysis/aaai27_final/rerank_validation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ION_CLASSES = ("CA", "CO", "CU", "FE", "FE2", "K", "MG", "MN", "NA", "NI", "ZN")
ION_IDX = {k: i for i, k in enumerate(ION_CLASSES)}


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def spatial_nms_group(g: pd.DataFrame, radius: float = 2.0) -> list[dict]:
    """Greedy spatial NMS within one (input_id, state), aggregating cross-ion consensus features."""
    g = g.sort_values(["native_score", "rank", "prediction_id"], ascending=[False, True, True])
    coords = g[["coordinate_x", "coordinate_y", "coordinate_z"]].to_numpy(float)
    scores = g["native_score"].to_numpy(float)
    ranks = g["rank"].to_numpy(int)
    labels = g["predicted_metal_label"].to_numpy()
    pids = g["prediction_id"].to_numpy()

    n = len(g)
    used = np.zeros(n, dtype=bool)
    clusters = []
    r2 = radius * radius

    for i in range(n):
        if used[i]:
            continue
        # Find all unassigned points within radius of cluster center coords[i]
        d2 = np.sum((coords - coords[i]) ** 2, axis=1)
        members = np.where((~used) & (d2 <= r2))[0]
        used[members] = True

        m_scores = scores[members]
        m_labels = labels[members]
        ion_max = np.zeros(len(ION_CLASSES), dtype=np.float32)
        for lb, sc in zip(m_labels, m_scores):
            idx = ION_IDX.get(lb)
            if idx is not None and sc > ion_max[idx]:
                ion_max[idx] = float(sc)

        top_label = str(labels[i])
        rec = {
            "prediction_id": str(pids[i]),
            "coordinate_x": float(coords[i, 0]),
            "coordinate_y": float(coords[i, 1]),
            "coordinate_z": float(coords[i, 2]),
            "native_score": float(scores[i]),
            "native_rank": int(ranks[i]),
            "cluster_size": int(len(members)),
            "cluster_sum_score": float(m_scores.sum()),
            "cluster_mean_score": float(m_scores.mean()),
            "n_ion_types": int(np.sum(ion_max > 0)),
            "is_alkali_top": int(top_label in ("NA", "K")),
            "is_divalent_top": int(top_label in ("MG", "CA", "ZN", "MN", "CO", "FE", "FE2", "CU", "NI")),
            "max_divalent_score": float(max(ion_max[ION_IDX[x]] for x in ("MG", "CA", "ZN", "MN", "CO", "FE", "FE2", "CU", "NI"))),
            "max_alkali_score": float(max(ion_max[ION_IDX["NA"]], ion_max[ION_IDX["K"]])),
        }
        for k_i, k_name in enumerate(ION_CLASSES):
            rec[f"ion_{k_name}"] = float(ion_max[k_i])
        clusters.append(rec)
    return clusters


def main():
    t0 = time.time()
    man = pd.read_csv(ROOT / "data/model_outputs/bitenet/full_v1/manifest.csv", keep_default_na=False)
    man["input_id"] = "sha256:" + man["input_sha256"]

    site_metrics = pd.read_parquet(ev.SITE_METRICS_PATH)
    sm_bn = site_metrics[(site_metrics["model_id"] == "BiteNet-I") & (site_metrics["run_id"] == "full_v1")].copy()
    gold = pd.read_parquet(ev.GOLD_PATH)
    sel_sites = set(gold.loc[gold["evaluation_identity_selected"], "site_id"])
    sm_bn = sm_bn[sm_bn["site_id"].isin(sel_sites) & sm_bn["evaluation_status"].eq("evaluable")].copy()

    orig_panel = pd.read_parquet(ROOT / "data/analysis/v3_donor_hull_3A/paper_refresh_20260911/panel_site_metrics.parquet")
    mm_sites = set(orig_panel.loc[orig_panel["panel"] == "multimetal", "site_id"].unique())
    zn_sites = set(orig_panel.loc[orig_panel["panel"] == "zinc", "site_id"].unique())

    # Map (input_id, state) -> input_pdb & site metadata
    man_sub = man[man["site_id"].isin(sel_sites)].copy()
    pdb_map = man_sub.drop_duplicates(["input_id", "state"]).set_index(["input_id", "state"])["input_pdb"].to_dict()

    # Build strict connected-component 5-fold split over all evaluable BiteNet-I sites
    uf = UnionFind()
    for r in man_sub.itertuples(index=False):
        sid = f"S:{r.site_id}"
        uf.union(sid, f"C:{r.nr30_cluster_id}")
        uf.union(sid, f"U:{r.primary_uniprot_id}")
        uf.union(sid, f"F:{r.site_family_id}")
        uf.union(sid, f"I:{r.input_id}")
    comp_sites = {}
    for sid in sorted(sm_bn["site_id"].unique()):
        c = uf.find(f"S:{sid}")
        comp_sites.setdefault(c, []).append(sid)
    # Greedy balanced 5-fold assignment by component size (deterministic)
    fold_sizes = [0] * 5
    site_fold = {}
    for c, sids in sorted(comp_sites.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        f = int(np.argmin(fold_sizes))
        fold_sizes[f] += len(sids)
        for s in sids:
            site_fold[s] = f
    # Verify no shared input_id crosses folds
    input_fold = {}
    for r in sm_bn[["input_id", "site_id"]].drop_duplicates().itertuples(index=False):
        f = site_fold[r.site_id]
        if r.input_id in input_fold:
            assert input_fold[r.input_id] == f, "Leakage across folds!"
        input_fold[r.input_id] = f
    print(f"[SPLIT] {len(site_fold)} evaluable sites in {len(comp_sites)} components -> folds {fold_sizes}")

    # Load BiteNet-I predictions for all relevant inputs
    preds = pd.read_parquet(ev.PREDICTIONS_PATH)
    preds = preds[(preds["model_id"] == "BiteNet-I") & (preds["run_id"] == "full_v1")].copy()
    preds, _ = ev.deduplicate_input_predictions(preds)
    valid_keys = set(zip(sm_bn["input_id"], sm_bn["state"]))
    preds = preds[[(i, s) in valid_keys for i, s in zip(preds["input_id"], preds["state"])]].copy()
    print(f"[PREDS] BiteNet-I raw rows={len(preds)} across {len(valid_keys)} (input,state) pairs")

    # Apply 2.0 A cross-ion spatial NMS per (input_id, state)
    nms_rows = []
    for (inp, st), g in preds.groupby(["input_id", "state"], sort=False):
        cls = spatial_nms_group(g, radius=2.0)
        pdb_p = pdb_map.get((inp, st), "")
        f = input_fold[inp]
        for rk_nms, rec in enumerate(cls, 1):
            rec["input_id"] = inp
            rec["state"] = st
            rec["input_pdb"] = pdb_p
            rec["outer_fold"] = f
            rec["nms_rank"] = rk_nms
            nms_rows.append(rec)
    pool = pd.DataFrame(nms_rows)
    print(f"[NMS] Reduced {len(preds)} raw candidates -> {len(pool)} spatial clusters (2.0 A) in {time.time()-t0:.1f}s")

    # Label each NMS cluster against 3-A donor hulls of all evaluable sites on that (input_id, state)
    hulls = pd.read_parquet(ev.NEIGHBORHOOD_PATH)
    hull_map = {}
    for r in hulls.itertuples(index=False):
        if r.neighborhood_status == "ok" and pd.notna(r.hull_vertices_json):
            hull_map[(r.site_id, r.state)] = np.asarray(json.loads(r.hull_vertices_json), dtype=float)

    site_groups = {k: sorted(g["site_id"].unique()) for k, g in sm_bn.groupby(["input_id", "state"])}
    # Build candidate-site positive pairs for fast exact bipartite eval & labels
    pair_rows = []
    pos_cand_idx = set()
    for (inp, st), pg in pool.groupby(["input_id", "state"], sort=False):
        sids = site_groups.get((inp, st), [])
        if not sids:
            continue
        coords = pg[["coordinate_x", "coordinate_y", "coordinate_z"]].to_numpy(float)
        idxs = pg.index.to_numpy()
        pids = pg["prediction_id"].to_numpy()
        for sid in sids:
            verts = hull_map.get((sid, st))
            if verts is None:
                continue
            vmin = verts.min(axis=0) - 3.1
            vmax = verts.max(axis=0) + 3.1
            mask = np.all((coords >= vmin) & (coords <= vmax), axis=1)
            for local_i in np.where(mask)[0]:
                d = hull_distance(coords[local_i], verts)
                if d <= 3.0 + 1e-8:
                    pos_cand_idx.add(int(idxs[local_i]))
                    pair_rows.append((inp, st, sid, pids[local_i], float(d)))
    pairs_df = pd.DataFrame(pair_rows, columns=["input_id", "state", "site_id", "prediction_id", "hull_distance_A"])
    pool["is_pos"] = pool.index.isin(pos_cand_idx).astype(int)
    print(f"[LABELS] positive clusters={pool['is_pos'].sum()} / {len(pool)}, positive pairs={len(pairs_df)}")

    # Extract 38 coordination-chemistry features per unique PDB in parallel
    feat_cache = OUT_DIR / "bitenet_coord_features.npy"
    if feat_cache.exists() and np.load(feat_cache).shape[0] == len(pool):
        coord_X = np.load(feat_cache)
        print(f"[CACHE] loaded BiteNet-I coord features {coord_X.shape}")
    else:
        t1 = time.time()
        tasks = []
        idx_groups = []
        for pdb_p, g in pool.groupby("input_pdb", sort=False):
            idx_groups.append(g.index.to_numpy())
            tasks.append((pdb_p, g[["coordinate_x", "coordinate_y", "coordinate_z"]].to_numpy(float)))
        coord_X = np.zeros((len(pool), 38), dtype=np.float32)
        with ProcessPoolExecutor(max_workers=8) as ex:
            for idxs, arr in zip(idx_groups, ex.map(extract_pdb_features_for_group, tasks)):
                coord_X[idxs] = arr
        np.save(feat_cache, coord_X)
        print(f"[EXTRACT] BiteNet-I coord features {coord_X.shape} in {time.time()-t1:.1f}s")

    # Within-input relative features
    pool["nms_rank_recip"] = 1.0 / pool["nms_rank"].astype(float)
    pool["native_rank_recip"] = 1.0 / pool["native_rank"].astype(float)
    pool["cluster_size_log"] = np.log1p(pool["cluster_size"].astype(float))
    pool["input_n_clusters_log"] = np.log1p(pool.groupby(["input_id", "state"])["prediction_id"].transform("count"))
    for col in ["native_score", "cluster_sum_score", "max_divalent_score"]:
        gmax = pool.groupby(["input_id", "state"])[col].transform("max")
        gmean = pool.groupby(["input_id", "state"])[col].transform("mean")
        gstd = pool.groupby(["input_id", "state"])[col].transform("std").fillna(0.0)
        pool[f"{col}_diff_max"] = pool[col] - gmax
        pool[f"{col}_z"] = (pool[col] - gmean) / (gstd + 1e-5)

    ion_cols = [f"ion_{k}" for k in ION_CLASSES]
    native_consensus_cols = [
        "native_score", "native_rank_recip", "nms_rank_recip", "cluster_size_log",
        "cluster_sum_score", "cluster_mean_score", "n_ion_types",
        "is_alkali_top", "is_divalent_top", "max_divalent_score", "max_alkali_score",
        "input_n_clusters_log",
        "native_score_diff_max", "native_score_z",
        "cluster_sum_score_diff_max", "cluster_sum_score_z",
        "max_divalent_score_diff_max", "max_divalent_score_z",
    ] + ion_cols

    X_native = pool[native_consensus_cols].to_numpy(np.float32)
    X_full = np.hstack([X_native, coord_X])
    y = pool["is_pos"].to_numpy(int)
    folds = pool["outer_fold"].to_numpy(int)

    # Strict 5-fold OOF training (3 seeds each)
    score_dict = {
        "nms_native_2A": pool["native_score"].to_numpy(float),
        "nms_divalent_priority": pool["max_divalent_score"].to_numpy(float) + 0.1 * pool["native_score"].to_numpy(float),
    }
    for cname, Xmat in [("hgb_ion_consensus_only", X_native), ("hgb_coord_chem_full", X_full)]:
        oof = np.zeros(len(pool), dtype=float)
        for f in range(5):
            tr = folds != f
            te = folds == f
            ps = np.zeros(te.sum(), dtype=float)
            for sd in (17, 29, 43):
                clf = HistGradientBoostingClassifier(
                    max_iter=200, max_depth=5, learning_rate=0.05,
                    min_samples_leaf=40, l2_regularization=2.0,
                    early_stopping=True, validation_fraction=0.15,
                    random_state=sd,
                )
                clf.fit(Xmat[tr], y[tr])
                ps += clf.predict_proba(Xmat[te])[:, 1]
            oof[te] = ps / 3.0
        score_dict[cname] = oof

    # Evaluate exact bipartite matching on ALL evaluable sites, then slice multimetal (2262) & zinc (303)
    pair_groups = {k: g for k, g in pairs_df.groupby(["input_id", "state"])}
    eval_rows = []
    for mname, sc_arr in score_dict.items():
        p_tmp = pool[["input_id", "state", "prediction_id", "native_score"]].copy()
        p_tmp["score"] = sc_arr
        p_tmp = p_tmp.sort_values(["input_id", "state", "score", "native_score", "prediction_id"],
                                  ascending=[True, True, False, False, True])
        p_tmp["rank"] = p_tmp.groupby(["input_id", "state"]).cumcount() + 1
        rank_map = p_tmp.set_index(["input_id", "state", "prediction_id"])["rank"].to_dict()

        for mode in ("top_n_plus_4", "fixed_5", "all"):
            hit_set = set()
            for (inp, st), sids in site_groups.items():
                n_s = len(sids)
                lim = 5 if mode == "fixed_5" else (n_s + 4 if mode == "top_n_plus_4" else 10**9)
                pg = pair_groups.get((inp, st))
                if pg is None or len(pg) == 0:
                    continue
                sub_e = []
                for r in pg.itertuples(index=False):
                    rk = rank_map.get((inp, st, r.prediction_id), 10**9)
                    if rk <= lim:
                        sub_e.append((r.site_id, r.prediction_id, r.hull_distance_A, rk))
                if not sub_e:
                    continue
                sids_u = sorted({e[0] for e in sub_e})
                pids_u = sorted({e[1] for e in sub_e})
                si = {s: i for i, s in enumerate(sids_u)}
                pi = {p: j for j, p in enumerate(pids_u)}
                ns, npu = len(sids_u), len(pids_u)
                cost = np.full((ns, npu + ns), 1e9)
                cost[:, npu:] = 0.0
                for sid, pid, d, rk in sub_e:
                    c = -1e6 + d + rk * 1e-5 + pi[pid] * 1e-8
                    if c < cost[si[sid], pi[pid]]:
                        cost[si[sid], pi[pid]] = c
                rr, cc = linear_sum_assignment(cost)
                for r_i, c_i in zip(rr, cc):
                    if c_i < npu and cost[r_i, c_i] < 0:
                        hit_set.add((sids_u[r_i], st))

            for pname, sset in [("multimetal", mm_sites), ("zinc", zn_sites)]:
                rec = {}
                for st in ("holo", "apo", "afdb"):
                    rec[st] = sum((s, st) in hit_set for s in sset) / len(sset) * 100.0
                eval_rows.append({
                    "panel": pname, "budget": mode, "method": mname,
                    "holo": rec["holo"], "apo": rec["apo"], "afdb": rec["afdb"],
                    "dApo": rec["apo"] - rec["holo"], "dAF": rec["afdb"] - rec["holo"],
                    "mean_nonholo": 0.5 * (rec["apo"] + rec["afdb"]),
                })

    res_df = pd.DataFrame(eval_rows)
    res_df.to_csv(OUT_DIR / "bitenet_rerank_ablation.csv", index=False)
    # Also save OOF predictions for bootstrap CI computation
    for mname, sc_arr in score_dict.items():
        pool[f"score_{mname}"] = sc_arr
    pool[["input_id", "state", "prediction_id", "outer_fold", "is_pos"] + [f"score_{m}" for m in score_dict]].to_parquet(
        OUT_DIR / "bitenet_oof_scores.parquet", index=False
    )

    print("\n=== BITENET-I MULTI-METAL (n=2,262) & ZINC (n=303) RERANKING ABLATION (Top-(n+4)) ===")
    print(res_df[res_df["budget"].isin(["top_n_plus_4", "all"])].to_string(index=False, float_format=lambda x: f"{x:6.2f}"))
    print("\n=== BITENET-I (fixed_5) ===")
    print(res_df[res_df["budget"] == "fixed_5"].to_string(index=False, float_format=lambda x: f"{x:6.2f}"))
    print("\nBITENET_RERANK_DONE")


if __name__ == "__main__":
    main()

