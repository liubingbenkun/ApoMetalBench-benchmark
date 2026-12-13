#!/usr/bin/env python3
"""BiteNet-I Multi-Metal (n=2,262) & Zinc (n=303):
Score-then-NMS (zero pre-NMS truncation) + Non-Holo Targeted & Confidence-Gated Rescue.

Preserves ~100% of raw non-holo candidate ceiling (72.6% Apo / 72.2% AF) by merging only
exact/sub-0.5A multi-ion duplicates before scoring, then applying 2.0-A spatial NMS using
the learned coordination-aware score. Strictly evaluates whether structural-state gaps
(Apo-Holo and AF-Holo) genuinely shrink relative to default BiteNet-I with 2,000-rep
NR30-cluster bootstrap 95% CIs and prior-holo retention.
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
from exp_coord_rerank_allmetal3d_multimetal import (  # noqa: E402
    UnionFind,
    cluster_boot_ci,
    extract_multimetal_coord_features,
)

OUT_DIR = ROOT / "data/analysis/aaai27_final/rerank_validation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ION_CLASSES = ("CA", "CO", "CU", "FE", "FE2", "K", "MG", "MN", "NA", "NI", "ZN")
ION_IDX = {k: i for i, k in enumerate(ION_CLASSES)}


def exact_voxel_merge(g: pd.DataFrame, radius: float = 0.5) -> list[dict]:
    """Merge only essentially identical multi-ion grid predictions (<0.5 A) to preserve full ceiling,
    while recording cross-ion evidence within both 0.5 A (exact) and 2.5 A (local neighborhood)."""
    g = g.sort_values(["native_score", "rank", "prediction_id"], ascending=[False, True, True])
    coords = g[["coordinate_x", "coordinate_y", "coordinate_z"]].to_numpy(float)
    scores = g["native_score"].to_numpy(float)
    ranks = g["rank"].to_numpy(int)
    labels = g["predicted_metal_label"].to_numpy()
    pids = g["prediction_id"].to_numpy()

    n = len(g)
    used = np.zeros(n, dtype=bool)
    r2_exact = radius * radius
    r2_local = 2.5 * 2.5
    out = []

    for i in range(n):
        if used[i]:
            continue
        d2 = np.sum((coords - coords[i]) ** 2, axis=1)
        exact_m = np.where((~used) & (d2 <= r2_exact))[0]
        used[exact_m] = True
        local_m = np.where(d2 <= r2_local)[0]

        ion_max = np.zeros(len(ION_CLASSES), dtype=np.float32)
        for lb, sc in zip(labels[local_m], scores[local_m]):
            idx = ION_IDX.get(lb)
            if idx is not None and sc > ion_max[idx]:
                ion_max[idx] = float(sc)

        top_label = str(labels[i])
        l_scores = scores[local_m]
        rec = {
            "prediction_id": str(pids[i]),
            "coordinate_x": float(coords[i, 0]),
            "coordinate_y": float(coords[i, 1]),
            "coordinate_z": float(coords[i, 2]),
            "native_score": float(scores[i]),
            "native_rank": int(ranks[i]),
            "exact_count": int(len(exact_m)),
            "local_count_25": int(len(local_m)),
            "local_sum_score": float(l_scores.sum()),
            "local_mean_score": float(l_scores.mean()),
            "n_ion_types_25": int(np.sum(ion_max > 0)),
            "is_alkali_top": int(top_label in ("NA", "K")),
            "is_divalent_top": int(top_label not in ("NA", "K")),
            "max_divalent_score": float(max(ion_max[ION_IDX[x]] for x in ("MG", "CA", "ZN", "MN", "CO", "FE", "FE2", "CU", "NI"))),
            "max_alkali_score": float(max(ion_max[ION_IDX["NA"]], ion_max[ION_IDX["K"]])),
        }
        for k_i, k_name in enumerate(ION_CLASSES):
            rec[f"ion_{k_name}"] = float(ion_max[k_i])
        out.append(rec)
    return out


def eval_score_then_nms(pool: pd.DataFrame, pairs_df: pd.DataFrame, site_groups: dict, scores: np.ndarray, nms_radius: float | None = 2.0) -> dict:
    """Rank by learned score, optionally apply spatial NMS AFTER scoring, then run exact Top-(n+4) bipartite match."""
    p_tmp = pool[["input_id", "state", "prediction_id", "coordinate_x", "coordinate_y", "coordinate_z", "native_score"]].copy()
    p_tmp["score"] = scores

    # Build positive pair lookup per (input_id, state) -> dict[pid] -> list[(sid, d)]
    pair_lookup = {}
    for (inp, st), pg in pairs_df.groupby(["input_id", "state"], sort=False):
        d = {}
        for r in pg.itertuples(index=False):
            d.setdefault(r.prediction_id, []).append((r.site_id, float(r.hull_distance_A)))
        pair_lookup[(inp, st)] = d

    hit_dict = {}
    r2 = (nms_radius * nms_radius) if nms_radius is not None else -1.0

    for (inp, st), pg in p_tmp.groupby(["input_id", "state"], sort=False):
        sids = site_groups.get((inp, st))
        if not sids:
            continue
        pl = pair_lookup.get((inp, st))
        if not pl:
            continue
        lim = len(sids) + 4
        pg = pg.sort_values(["score", "native_score", "prediction_id"], ascending=[False, False, True])
        coords = pg[["coordinate_x", "coordinate_y", "coordinate_z"]].to_numpy(float)
        pids = pg["prediction_id"].to_numpy()

        # Select Top-lim candidates after optional Score-then-NMS
        selected_pids = []
        if nms_radius is None:
            selected_pids = pids[:lim].tolist()
        else:
            kept_xyz = []
            for i in range(len(pids)):
                c = coords[i]
                if kept_xyz:
                    # fast check against kept centers
                    too_close = False
                    for kc in kept_xyz:
                        dx = c[0] - kc[0]
                        dy = c[1] - kc[1]
                        dz = c[2] - kc[2]
                        if dx * dx + dy * dy + dz * dz <= r2:
                            too_close = True
                            break
                    if too_close:
                        continue
                kept_xyz.append(c)
                selected_pids.append(pids[i])
                if len(selected_pids) >= lim:
                    break

        sub_e = []
        for rk, pid in enumerate(selected_pids, 1):
            for sid, dist in pl.get(pid, ()):
                sub_e.append((sid, pid, dist, rk))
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
        for ri, ci in zip(rr, cc):
            if ci < npu and cost[ri, ci] < 0:
                hit_dict[(sids_u[ri], st)] = 1
    return hit_dict


def main():
    t0 = time.time()
    man = pd.read_csv(ROOT / "data/model_outputs/bitenet/full_v1/manifest.csv", keep_default_na=False)
    man["input_id"] = "sha256:" + man["input_sha256"]

    all_budget = pd.read_parquet(ROOT / "data/analysis/aaai27_final/all_site_budget_metrics.parquet")
    sm_bn = all_budget[(all_budget["model_id"] == "BiteNet-I") & (all_budget["evaluation_status"] == "evaluable")].copy()
    sel_sites = set(sm_bn["site_id"].unique())

    orig_panel = pd.read_parquet(ROOT / "data/analysis/v3_donor_hull_3A/paper_refresh_20260911/panel_site_metrics.parquet")
    mm_sites = set(orig_panel.loc[orig_panel["panel"] == "multimetal", "site_id"].unique())
    zn_sites = set(orig_panel.loc[orig_panel["panel"] == "zinc", "site_id"].unique())
    cluster_map = orig_panel[["site_id", "unit"]].drop_duplicates("site_id").set_index("site_id")["unit"].to_dict()

    man_sub = man[man["site_id"].isin(sel_sites)].copy()
    pdb_map = man_sub.drop_duplicates(["input_id", "state"]).set_index(["input_id", "state"])["input_pdb"].to_dict()

    # Connected-component 5-fold split
    uf = UnionFind()
    for r in man_sub.itertuples(index=False):
        s = f"S:{r.site_id}"
        uf.union(s, f"C:{r.nr30_cluster_id}")
        uf.union(s, f"U:{r.primary_uniprot_id}")
        uf.union(s, f"F:{r.site_family_id}")
        uf.union(s, f"I:{r.input_id}")
    comp_sites = {}
    for sid in sorted(sel_sites):
        comp_sites.setdefault(uf.find(f"S:{sid}"), []).append(sid)
    fold_sizes = [0] * 5
    site_fold = {}
    for c, sids in sorted(comp_sites.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        f = int(np.argmin(fold_sizes))
        fold_sizes[f] += len(sids)
        for s in sids:
            site_fold[s] = f
    input_fold = {r.input_id: site_fold[r.site_id] for r in sm_bn[["input_id", "site_id"]].drop_duplicates().itertuples(index=False)}

    pool_cache = OUT_DIR / "bitenet_full_pool_r05.parquet"
    if pool_cache.exists():
        pool = pd.read_parquet(pool_cache)
        print(f"[CACHE] loaded {len(pool)} BiteNet-I r=0.5A candidates", flush=True)
    else:
        preds = pd.read_parquet(ev.PREDICTIONS_PATH)
        preds = preds[(preds["model_id"] == "BiteNet-I") & (preds["run_id"] == "full_v1")].copy()
        preds, _ = ev.deduplicate_input_predictions(preds)
        valid_keys = set(zip(sm_bn["input_id"], sm_bn["state"]))
        preds = preds[[(i, s) in valid_keys for i, s in zip(preds["input_id"], preds["state"])]].copy()
        rows = []
        for (inp, st), g in preds.groupby(["input_id", "state"], sort=False):
            cls = exact_voxel_merge(g, radius=0.5)
            pdb_p = pdb_map.get((inp, st), "")
            f = input_fold[inp]
            for rec in cls:
                rec["input_id"] = inp
                rec["state"] = st
                rec["input_pdb"] = pdb_p
                rec["outer_fold"] = f
                rows.append(rec)
        pool = pd.DataFrame(rows)
        pool.to_parquet(pool_cache, index=False)
        print(f"[MERGE_0.5A] {len(preds)} -> {len(pool)} distinct centers in {time.time()-t0:.1f}s", flush=True)

    # Labels
    hulls = pd.read_parquet(ev.NEIGHBORHOOD_PATH)
    hull_map = {
        (r.site_id, r.state): np.asarray(json.loads(r.hull_vertices_json), dtype=float)
        for r in hulls.itertuples(index=False)
        if r.neighborhood_status == "ok" and pd.notna(r.hull_vertices_json)
    }
    site_groups = {k: sorted(g["site_id"].unique()) for k, g in sm_bn.groupby(["input_id", "state"])}
    pair_rows, pos_idx = [], set()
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
            for li in np.where(mask)[0]:
                d = hull_distance(coords[li], verts)
                if d <= 3.0 + 1e-8:
                    pos_idx.add(int(idxs[li]))
                    pair_rows.append((inp, st, sid, pids[li], float(d)))
    pairs_df = pd.DataFrame(pair_rows, columns=["input_id", "state", "site_id", "prediction_id", "hull_distance_A"])
    pool["is_pos"] = pool.index.isin(pos_idx).astype(int)
    # Check ceiling preservation!
    mm_pos = set(zip(pairs_df["site_id"], pairs_df["state"]))
    for st in ("holo", "apo", "afdb"):
        c_pct = sum((s, st) in mm_pos for s in mm_sites) / len(mm_sites) * 100.0
        print(f"  [CEILING CHECK r=0.5A] multimetal {st}: {c_pct:.2f}%", flush=True)

    # Extract 44-dim multi-metal coordination chemistry features
    feat_cache = OUT_DIR / "bitenet_full_r05_coord44.npy"
    if feat_cache.exists() and np.load(feat_cache).shape[0] == len(pool):
        coord_X = np.load(feat_cache)
    else:
        t1 = time.time()
        tasks, idx_groups = [], []
        for pdb_p, g in pool.groupby("input_pdb", sort=False):
            idx_groups.append(g.index.to_numpy())
            tasks.append((pdb_p, g[["coordinate_x", "coordinate_y", "coordinate_z"]].to_numpy(float)))
        coord_X = np.zeros((len(pool), 44), dtype=np.float32)
        with ProcessPoolExecutor(max_workers=12) as ex:
            for idxs, arr in zip(idx_groups, ex.map(extract_multimetal_coord_features, tasks, chunksize=16)):
                coord_X[idxs] = arr
        np.save(feat_cache, coord_X)
        print(f"[COORD44] extracted {coord_X.shape} in {time.time()-t1:.1f}s", flush=True)

    # Within-input relative features
    pool["native_rank_recip"] = 1.0 / pool["native_rank"].astype(float)
    pool["local_count_log"] = np.log1p(pool["local_count_25"].astype(float))
    for col in ["native_score", "local_sum_score", "max_divalent_score"]:
        gmax = pool.groupby(["input_id", "state"])[col].transform("max")
        gmean = pool.groupby(["input_id", "state"])[col].transform("mean")
        gstd = pool.groupby(["input_id", "state"])[col].transform("std").fillna(0.0)
        pool[f"{col}_diff_max"] = pool[col] - gmax
        pool[f"{col}_z"] = (pool[col] - gmean) / (gstd + 1e-5)

    ion_cols = [f"ion_{k}" for k in ION_CLASSES]
    nat_cols = [
        "native_score", "native_rank_recip", "exact_count", "local_count_log",
        "local_sum_score", "local_mean_score", "n_ion_types_25",
        "is_alkali_top", "is_divalent_top", "max_divalent_score", "max_alkali_score",
        "native_score_diff_max", "native_score_z",
        "local_sum_score_diff_max", "local_sum_score_z",
        "max_divalent_score_diff_max", "max_divalent_score_z",
    ] + ion_cols

    X_full = np.hstack([pool[nat_cols].to_numpy(np.float32), coord_X])
    X_chem_only = coord_X  # pure structure chemistry without BiteNet score (for confidence-gated rescue!)
    y = pool["is_pos"].to_numpy(int)
    folds = pool["outer_fold"].to_numpy(int)
    states = pool["state"].to_numpy()

    def fit_oof(Xmat, train_mode):
        oof = np.zeros(len(pool), dtype=float)
        for f in range(5):
            tr = (folds != f) if train_mode == "all" else ((folds != f) & (states != "holo"))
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
        return oof

    p_all = fit_oof(X_full, "all")
    p_nonholo = fit_oof(X_full, "nonholo")
    p_chem_nonholo = fit_oof(X_chem_only, "nonholo")

    nat_s = pool["native_score"].to_numpy(float)
    # Confidence-gated rescue: preserve high-confidence native hits (gate near 0 when native_score is high),
    # boost low-confidence relaxed pockets with coordination chemistry!
    gate = np.clip(1.0 - nat_s, 0.0, 1.0) ** 2

    def_hits = {(r.site_id, r.state): 1 for r in sm_bn[["site_id", "state", "hit_top_n_plus_4"]].itertuples(index=False) if r.hit_top_n_plus_4}

    eval_configs = [
        ("default", None, None),
        ("score_then_nms_allstates_2A", p_all, 2.0),
        ("score_then_nms_nonholo_2A", p_nonholo, 2.0),
        ("score_no_nms_allstates", p_all, None),
        ("score_no_nms_nonholo", p_nonholo, None),
        ("gated_rescue_no_nms_a05", nat_s + 0.5 * gate * p_chem_nonholo, None),
        ("gated_rescue_no_nms_a10", nat_s + 1.0 * gate * p_chem_nonholo, None),
        ("gated_rescue_2A_a05", nat_s + 0.5 * gate * p_nonholo, 2.0),
        ("gated_rescue_2A_a15", nat_s + 1.5 * gate * p_nonholo, 2.0),
    ]

    method_hits = {}
    for name, sc_arr, rad in eval_configs:
        if name == "default":
            method_hits[name] = def_hits
        else:
            method_hits[name] = eval_score_then_nms(pool, pairs_df, site_groups, sc_arr, nms_radius=rad)

    rows = []
    for pname, sset in [("multimetal", mm_sites), ("zinc", zn_sites)]:
        slist = sorted(sset)
        cl = np.array([cluster_map[s] for s in slist])
        dh = np.array([def_hits.get((s, "holo"), 0) for s in slist], dtype=float)
        da = np.array([def_hits.get((s, "apo"), 0) for s in slist], dtype=float)
        df_v = np.array([def_hits.get((s, "afdb"), 0) for s in slist], dtype=float)
        for name, _, _ in eval_configs:
            hd = method_hits[name]
            vh = np.array([hd.get((s, "holo"), 0) for s in slist], dtype=float)
            va = np.array([hd.get((s, "apo"), 0) for s in slist], dtype=float)
            vf = np.array([hd.get((s, "afdb"), 0) for s in slist], dtype=float)
            gr_a = ((va - da) - (vh - dh)) * 100.0
            gr_f = ((vf - df_v) - (vh - dh)) * 100.0
            ga_lo, ga_hi = cluster_boot_ci(gr_a, cl)
            gf_lo, gf_hi = cluster_boot_ci(gr_f, cl)
            prior_ret = float((vh * dh).sum() / dh.sum() * 100.0) if dh.sum() > 0 else np.nan
            rows.append({
                "panel": pname, "method": name,
                "holo": vh.mean() * 100.0, "apo": va.mean() * 100.0, "afdb": vf.mean() * 100.0,
                "dApo": (va.mean() - vh.mean()) * 100.0, "dAF": (vf.mean() - vh.mean()) * 100.0,
                "gr_apo": gr_a.mean(), "gr_a_lo": ga_lo, "gr_a_hi": ga_hi,
                "gr_af": gr_f.mean(), "gr_f_lo": gf_lo, "gr_f_hi": gf_hi,
                "prior_holo_ret": prior_ret,
            })

    res_df = pd.DataFrame(rows)
    res_df.to_csv(OUT_DIR / "bitenet_score_then_nms_summary.csv", index=False)
    print("\n=== BITENET-I SCORE-THEN-NMS & GATED RESCUE SUMMARY (Top-(n+4)) ===", flush=True)
    print(res_df.to_string(index=False, float_format=lambda x: f"{x:6.2f}"), flush=True)
    print("\nBITENET_SCORE_THEN_NMS_DONE", flush=True)


if __name__ == "__main__":
    main()

