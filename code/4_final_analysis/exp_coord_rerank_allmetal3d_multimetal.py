#!/usr/bin/env python3
"""Full Multi-Metal (2,262 sites, 10 metals) & Zinc (303 sites) validation of
Coordination-Aware Spatial Reranking on AllMetal3D using cached raw probability cubes.

Zero GPU inference required: parses frozen data/model_outputs/allmetal3d/full_v1/raw/<sha>/
(*_out.cube + native_results.json) in parallel, applies 2.0-A NMS, extracts 44-dim
coordination donor chemistry & relaxed pocket geometry features (zero B-factor/pLDDT,
zero structural-state labels), and runs strict connected-component 5-fold OOF evaluation
with 2,000-rep NR30-cluster bootstrap CIs on recall, gap, gap reduction, and prior-holo retention.
"""
from __future__ import annotations

import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
import os
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(os.environ.get("APOMETALBENCH_ROOT", "."))
sys.path.insert(0, str(ROOT / "code/3_evaluation"))
import evaluation as ev  # noqa: E402
from site_definition_revision import hull_distance  # noqa: E402

AM_RAW = ROOT / "data/model_outputs/allmetal3d/full_v1/raw"
OUT_DIR = ROOT / "data/analysis/aaai27_final/rerank_validation"
OUT_DIR.mkdir(parents=True, exist_ok=True)

AM_POOL_THRESHOLD = 0.10
AM_CLUSTER_A = 7.0
UNION_MATCH_A = 2.0
NMS_A = 2.0
N_BOOT = 2000
BOOT_SEED = 20261207

CHED_DONORS = {
    ("CYS", "SG"): 0,
    ("HIS", "ND1"): 1, ("HIS", "NE2"): 1,
    ("ASP", "OD1"): 2, ("ASP", "OD2"): 2,
    ("GLU", "OE1"): 3, ("GLU", "OE2"): 3,
}
OTHER_SIDE_DONORS = {
    ("MET", "SD"): 4,
    ("ASN", "OD1"): 5, ("GLN", "OE1"): 5,
    ("SER", "OG"): 6, ("THR", "OG1"): 6, ("TYR", "OH"): 6,
}
# Hard oxygen donors (critical for Mg/Ca/Mn/Na/K): types 2, 3, 5, 6, 7
HARD_O_TYPES = {2, 3, 5, 6, 7}
ID_CLASSES = ("Alkali", "CA", "MG", "NonZNTM", "ZN", "NoMetal")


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


def read_cube_candidates(path: Path) -> list[dict]:
    with path.open() as handle:
        next(handle)
        next(handle)
        origin_line = next(handle).split()
        natoms = abs(int(origin_line[0]))
        origin = np.asarray(origin_line[1:4], dtype=float) / 1.89
        axes, counts = [], []
        for _ in range(3):
            parts = next(handle).split()
            counts.append(abs(int(parts[0])))
            axes.append(np.asarray(parts[1:4], dtype=float) / 1.89)
        for _ in range(natoms):
            next(handle)
        values = np.fromstring(handle.read(), sep=" ")
    if int(np.prod(counts)) != len(values):
        return []
    volume = values.reshape(counts)
    indices = np.argwhere(volume > AM_POOL_THRESHOLD)
    if not len(indices):
        return []
    points = origin + indices @ np.asarray(axes)
    probs = volume[tuple(indices.T)]
    if len(points) == 1:
        labels = np.ones(1, dtype=int)
    else:
        labels = fcluster(linkage(points, method="complete"), t=AM_CLUSTER_A, criterion="distance")
    cands = []
    for lab in np.unique(labels):
        m = labels == lab
        xyz = np.average(points[m], axis=0, weights=probs[m])
        cands.append({
            "coordinate_x": float(xyz[0]),
            "coordinate_y": float(xyz[1]),
            "coordinate_z": float(xyz[2]),
            "native_score": float(probs[m].max()),
            "grid_member_count": int(m.sum()),
            "grid_prob_mean": float(probs[m].mean()),
        })
    return sorted(cands, key=lambda d: (-d["native_score"], d["coordinate_x"], d["coordinate_y"], d["coordinate_z"]))


def extract_am3d_input_task(task: tuple[str, str, str]) -> list[dict]:
    """Extract expanded pool (original p=0.25 union cube p=0.10) + 2.0-A NMS for one unique input."""
    input_sha, state, pdb_path = task
    raw_dir = AM_RAW / input_sha
    nat_json = raw_dir / "native_results.json"
    if not nat_json.is_file():
        return []
    try:
        payload = json.loads(nat_json.read_text(encoding="utf-8"))
    except Exception:
        return []

    originals = []
    for rk, pred in enumerate(payload.get("predictions", []), 1):
        sc = float(pred.get("location_confidence", pred.get("location_confidence_percent", 0.0)))
        if sc > 1.0:
            sc /= 100.0
        id_probs = pred.get("probabilities_identity") or []
        geom_probs = pred.get("probabilities_geometry") or []
        has_id = len(id_probs) == 6
        p_nometal = float(id_probs[5]) if has_id else 0.0
        p_nogeom = float(geom_probs[6]) if len(geom_probs) == 7 else 0.0
        row = {
            "coordinate_x": float(pred["x"]),
            "coordinate_y": float(pred["y"]),
            "coordinate_z": float(pred["z"]),
            "native_score": sc,
            "original_candidate": 1.0,
            "orig_rank_recip": 1.0 / rk,
            "grid_member_count": 0,
            "grid_prob_mean": sc,
            "identity_available": float(has_id),
            "p_metal": float(1.0 - p_nometal) if has_id else 0.0,
            "p_geom_metal": float(1.0 - p_nogeom) if len(geom_probs) == 7 else 0.0,
        }
        for idx_c, cls in enumerate(ID_CLASSES):
            row[f"p_{cls}"] = float(id_probs[idx_c]) if has_id else 0.0
        originals.append(row)

    cubes = list(raw_dir.glob("*_out.cube"))
    widened = read_cube_candidates(cubes[0]) if cubes else []

    merged = list(originals)
    existing = np.asarray([[r["coordinate_x"], r["coordinate_y"], r["coordinate_z"]] for r in merged], dtype=float) if merged else np.zeros((0, 3))
    for cand in widened:
        pt = np.asarray([cand["coordinate_x"], cand["coordinate_y"], cand["coordinate_z"]], dtype=float)
        if len(existing):
            dists = np.linalg.norm(existing - pt, axis=1)
            jmin = int(np.argmin(dists))
            if dists[jmin] <= UNION_MATCH_A:
                # Enrich matched original candidate with grid cluster statistics
                merged[jmin]["grid_member_count"] = max(merged[jmin]["grid_member_count"], cand["grid_member_count"])
                merged[jmin]["grid_prob_mean"] = max(merged[jmin]["grid_prob_mean"], cand["grid_prob_mean"])
                continue
        row = {
            "coordinate_x": cand["coordinate_x"],
            "coordinate_y": cand["coordinate_y"],
            "coordinate_z": cand["coordinate_z"],
            "native_score": cand["native_score"],
            "original_candidate": 0.0,
            "orig_rank_recip": 0.0,
            "grid_member_count": cand["grid_member_count"],
            "grid_prob_mean": cand["grid_prob_mean"],
            "identity_available": 0.0,
            "p_metal": 0.0,
            "p_geom_metal": 0.0,
        }
        for cls in ID_CLASSES:
            row[f"p_{cls}"] = 0.0
        merged.append(row)
        existing = np.vstack([existing, pt]) if len(existing) else pt.reshape(1, 3)

    if not merged:
        return []
    # Sort by native_score desc and apply 2.0-A NMS (consistent with statebridge_adapter)
    merged.sort(key=lambda r: (-r["native_score"], -r["original_candidate"], r["coordinate_x"], r["coordinate_y"], r["coordinate_z"]))
    kept = []
    kept_xyz = []
    for r in merged:
        pt = np.asarray([r["coordinate_x"], r["coordinate_y"], r["coordinate_z"]], dtype=float)
        if kept_xyz and min(np.linalg.norm(pt - k) for k in kept_xyz) <= NMS_A:
            continue
        kept_xyz.append(pt)
        kept.append(r)

    out = []
    inp_id = f"sha256:{input_sha}"
    for pool_rk, r in enumerate(kept, 1):
        r["input_id"] = inp_id
        r["state"] = state
        r["input_pdb"] = pdb_path
        r["pool_rank"] = pool_rk
        r["prediction_id"] = f"AM3D_P010|{input_sha}|{pool_rk:03d}"
        out.append(r)
    return out


def extract_multimetal_coord_features(task: tuple[str, np.ndarray]) -> np.ndarray:
    """44-dim multi-metal coordination donor chemistry & relaxed pocket geometry features.
    Zero B-factor/pLDDT or state identity used.
    """
    pdb_path, coords = task
    n_cands = len(coords)
    feats = np.zeros((n_cands, 44), dtype=np.float32)
    try:
        st = gemmi.read_structure(pdb_path)
    except Exception:
        return feats

    heavy_xyz, ca_xyz = [], []
    donor_xyz, donor_res, donor_type = [], [], []
    ched_xyz, hard_o_xyz = [], []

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
                    dt = CHED_DONORS.get(key)
                    if dt is None:
                        dt = OTHER_SIDE_DONORS.get(key)
                    if dt is None and aname == "O":
                        dt = 7
                    if dt is not None:
                        donor_xyz.append(pos)
                        donor_res.append(res_uid)
                        donor_type.append(dt)
                        if dt <= 3:
                            ched_xyz.append(pos)
                        if dt in HARD_O_TYPES:
                            hard_o_xyz.append(pos)
        break

    if not heavy_xyz:
        return feats

    heavy_tree = cKDTree(np.asarray(heavy_xyz, dtype=float))
    ca_arr = np.asarray(ca_xyz, dtype=float) if ca_xyz else np.zeros((0, 3))
    ca_tree = cKDTree(ca_arr) if len(ca_arr) else None
    donor_arr = np.asarray(donor_xyz, dtype=float) if donor_xyz else np.zeros((0, 3))
    donor_res_arr = np.asarray(donor_res, dtype=int)
    donor_type_arr = np.asarray(donor_type, dtype=int)
    donor_tree = cKDTree(donor_arr) if len(donor_arr) else None
    ched_tree = cKDTree(np.asarray(ched_xyz, dtype=float)) if ched_xyz else None
    hard_tree = cKDTree(np.asarray(hard_o_xyz, dtype=float)) if hard_o_xyz else None

    h_idx_6 = heavy_tree.query_ball_point(coords, 6.0)
    h_idx_10 = heavy_tree.query_ball_point(coords, 10.0)
    ca_idx_12 = ca_tree.query_ball_point(coords, 12.0) if ca_tree else [[] for _ in range(n_cands)]
    d_idx_75 = donor_tree.query_ball_point(coords, 7.5) if donor_tree else [[] for _ in range(n_cands)]

    def knn4(tree, n_pts):
        if tree is None or n_pts == 0:
            return np.full((n_cands, 4), 15.0)
        k = min(4, n_pts)
        d, _ = tree.query(coords, k=k)
        if k == 1:
            d = d[:, None]
        out = np.full((n_cands, 4), 15.0)
        out[:, :k] = np.minimum(d, 15.0)
        return out

    ch_d = knn4(ched_tree, len(ched_xyz))
    ho_d = knn4(hard_tree, len(hard_o_xyz))
    dn_d = knn4(donor_tree, len(donor_xyz))

    for i in range(n_cands):
        c = coords[i]
        feats[i, 0:4] = ch_d[i]     # nearest 4 CHED donor distances
        feats[i, 4:8] = ho_d[i]     # nearest 4 hard-O donor distances (Mg/Ca/Mn/Na/K)
        feats[i, 8:12] = dn_d[i]    # nearest 4 any donor distances

        d_ids = d_idx_75[i]
        if d_ids:
            pts = donor_arr[d_ids]
            dists = np.linalg.norm(pts - c, axis=1)
            types = donor_type_arr[d_ids]
            rids = donor_res_arr[d_ids]
            # 12..35: 8 donor subtypes x 3 shells ([0,3.2], (3.2,5.2], (5.2,7.5])
            for s_idx, mask in enumerate((dists <= 3.2, (dists > 3.2) & (dists <= 5.2), (dists > 5.2) & (dists <= 7.5))):
                if np.any(mask):
                    feats[i, 12 + s_idx * 8 : 12 + (s_idx + 1) * 8] = np.bincount(types[mask], minlength=8)[:8]
            # 36..38: distinct CHED residues within 3.5, 5.2, 7.5 A
            cm = types <= 3
            if np.any(cm):
                feats[i, 36] = len(set(rids[cm & (dists <= 3.5)]))
                feats[i, 37] = len(set(rids[cm & (dists <= 5.2)]))
                feats[i, 38] = len(set(rids[cm & (dists <= 7.5)]))
            # 39..40: distinct hard-O donor residues (Asp/Glu/Asn/Gln/Ser/Thr/Tyr/bb-O) within 3.5, 5.2 A
            hm = np.isin(types, [2, 3, 5, 6, 7])
            if np.any(hm):
                feats[i, 39] = len(set(rids[hm & (dists <= 3.5)]))
                feats[i, 40] = len(set(rids[hm & (dists <= 5.2)]))

        # 41..43: burial density & half-sphere exposure anisotropy
        feats[i, 41] = len(h_idx_6[i])
        feats[i, 42] = len(h_idx_10[i])
        c12 = ca_idx_12[i]
        if len(c12) >= 3:
            vecs = ca_arr[c12] - c
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            valid = norms[:, 0] > 1e-4
            if np.any(valid):
                feats[i, 43] = float(np.linalg.norm((vecs[valid] / norms[valid]).mean(axis=0)))
            else:
                feats[i, 43] = 1.0
        else:
            feats[i, 43] = 1.0
    return feats


def cluster_boot_ci(vals: np.ndarray, clusters: np.ndarray) -> tuple[float, float]:
    uniq, inv = np.unique(clusters, return_inverse=True)
    nc = len(uniq)
    cs = np.bincount(inv, weights=vals, minlength=nc).astype(float)
    cc = np.bincount(inv, minlength=nc).astype(float)
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, nc, size=(N_BOOT, nc))
    bm = cs[idx].sum(axis=1) / cc[idx].sum(axis=1)
    lo, hi = np.percentile(bm, [2.5, 97.5])
    return float(lo), float(hi)


def main():
    t0 = time.time()
    man = pd.read_csv(ROOT / "data/model_inputs/allmetal3d/full_v1/manifest.csv", keep_default_na=False)
    man["input_id"] = "sha256:" + man["input_sha256"]

    all_budget = pd.read_parquet(ROOT / "data/analysis/aaai27_final/all_site_budget_metrics.parquet")
    sm_am = all_budget[(all_budget["model_id"] == "AllMetal3D") & (all_budget["evaluation_status"] == "evaluable")].copy()
    sel_sites = set(sm_am["site_id"].unique())

    orig_panel = pd.read_parquet(ROOT / "data/analysis/v3_donor_hull_3A/paper_refresh_20260911/panel_site_metrics.parquet")
    mm_sites = set(orig_panel.loc[orig_panel["panel"] == "multimetal", "site_id"].unique())
    zn_sites = set(orig_panel.loc[orig_panel["panel"] == "zinc", "site_id"].unique())
    cluster_map = orig_panel[["site_id", "unit"]].drop_duplicates("site_id").set_index("site_id")["unit"].to_dict()

    man_sub = man[man["site_id"].isin(sel_sites)].copy()
    # Build strict connected-component 5-fold split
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
    input_fold = {}
    for r in sm_am[["input_id", "site_id"]].drop_duplicates().itertuples(index=False):
        f = site_fold[r.site_id]
        if r.input_id in input_fold:
            assert input_fold[r.input_id] == f
        input_fold[r.input_id] = f
    print(f"[SPLIT] AllMetal3D evaluable sites={len(sel_sites)}, components={len(comp_sites)}, folds={fold_sizes}", flush=True)

    # Extract or load expanded p=0.10 candidate pool across ALL multi-metal unique inputs
    pool_cache = OUT_DIR / "am3d_multimetal_pool_p010.parquet"
    if pool_cache.exists():
        pool = pd.read_parquet(pool_cache)
        print(f"[CACHE] loaded {len(pool)} AllMetal3D multi-metal candidates", flush=True)
    else:
        uniq_inps = man_sub.drop_duplicates(["input_sha256", "state"])[["input_sha256", "state", "input_pdb"]]
        valid_keys = set(zip(sm_am["input_id"], sm_am["state"]))
        tasks = [
            (r.input_sha256, r.state, r.input_pdb)
            for r in uniq_inps.itertuples(index=False)
            if (f"sha256:{r.input_sha256}", r.state) in valid_keys
        ]
        print(f"[EXTRACT_CUBES] parsing {len(tasks)} unique (input,state) cubes with 12 workers...", flush=True)
        rows = []
        with ProcessPoolExecutor(max_workers=12) as ex:
            for chunk in ex.map(extract_am3d_input_task, tasks, chunksize=32):
                rows.extend(chunk)
        pool = pd.DataFrame(rows)
        pool["outer_fold"] = pool["input_id"].map(input_fold).astype(int)
        pool.to_parquet(pool_cache, index=False)
        print(f"[EXTRACT_CUBES] built {len(pool)} expanded candidates in {time.time()-t0:.1f}s", flush=True)

    # Label candidates against 3-A donor hulls
    hulls = pd.read_parquet(ev.NEIGHBORHOOD_PATH)
    hull_map = {}
    for r in hulls.itertuples(index=False):
        if r.neighborhood_status == "ok" and pd.notna(r.hull_vertices_json):
            hull_map[(r.site_id, r.state)] = np.asarray(json.loads(r.hull_vertices_json), dtype=float)

    site_groups = {k: sorted(g["site_id"].unique()) for k, g in sm_am.groupby(["input_id", "state"])}
    pair_rows = []
    pos_idx = set()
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
    print(f"[LABELS] positive candidates={pool['is_pos'].sum()} / {len(pool)}, pairs={len(pairs_df)}", flush=True)

    # Extract 44-dim multi-metal coordination chemistry features
    feat_cache = OUT_DIR / "am3d_multimetal_coord44.npy"
    if feat_cache.exists() and np.load(feat_cache).shape[0] == len(pool):
        coord_X = np.load(feat_cache)
        print(f"[CACHE] loaded coord44 {coord_X.shape}", flush=True)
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

    # Relative within-input features
    pool["pool_rank_recip"] = 1.0 / pool["pool_rank"].astype(float)
    pool["grid_member_log"] = np.log1p(pool["grid_member_count"].astype(float))
    pool["input_pool_size_log"] = np.log1p(pool.groupby(["input_id", "state"])["prediction_id"].transform("count"))
    for col in ["native_score", "p_metal", "grid_prob_mean"]:
        gmax = pool.groupby(["input_id", "state"])[col].transform("max")
        gmean = pool.groupby(["input_id", "state"])[col].transform("mean")
        gstd = pool.groupby(["input_id", "state"])[col].transform("std").fillna(0.0)
        pool[f"{col}_diff_max"] = pool[col] - gmax
        pool[f"{col}_z"] = (pool[col] - gmean) / (gstd + 1e-5)

    native_cols = [
        "native_score", "original_candidate", "orig_rank_recip", "pool_rank_recip",
        "grid_member_log", "grid_prob_mean", "identity_available", "p_metal", "p_geom_metal",
        "p_Alkali", "p_CA", "p_MG", "p_NonZNTM", "p_ZN", "p_NoMetal",
        "input_pool_size_log",
        "native_score_diff_max", "native_score_z",
        "p_metal_diff_max", "p_metal_z",
        "grid_prob_mean_diff_max", "grid_prob_mean_z",
    ]
    X_nat = pool[native_cols].to_numpy(np.float32)
    X_full = np.hstack([X_nat, coord_X])
    y = pool["is_pos"].to_numpy(int)
    folds = pool["outer_fold"].to_numpy(int)
    states = pool["state"].to_numpy()

    # Train 5-fold OOF models:
    # 1) expanded_native (no training)
    # 2) hgb_native_only (ablation without coordination chemistry)
    # 3) hgb_coord_allstates (trained on holo+apo+afdb)
    # 4) hgb_coord_nonholo_only (trained ONLY on apo+afdb, tested on all 3 states!)
    score_dict = {"expanded_native": pool["native_score"].to_numpy(float)}
    configs = [
        ("hgb_native_only", X_nat, "all"),
        ("hgb_coord_allstates", X_full, "all"),
        ("hgb_coord_nonholo_only", X_full, "nonholo"),
    ]
    for cname, Xmat, train_mode in configs:
        oof = np.zeros(len(pool), dtype=float)
        for f in range(5):
            tr = (folds != f) if train_mode == "all" else ((folds != f) & (states != "holo"))
            te = folds == f
            ps = np.zeros(te.sum(), dtype=float)
            for sd in (17, 29, 43):
                clf = HistGradientBoostingClassifier(
                    max_iter=200, max_depth=5, learning_rate=0.05,
                    min_samples_leaf=30, l2_regularization=2.0,
                    early_stopping=True, validation_fraction=0.15,
                    random_state=sd,
                )
                clf.fit(Xmat[tr], y[tr])
                ps += clf.predict_proba(Xmat[te])[:, 1]
            oof[te] = ps / 3.0
        score_dict[cname] = oof

    # Evaluate exact bipartite Top-(n+4) & All-pool ceiling, plus bootstrap CIs vs default & expanded_native
    pair_groups = {k: g for k, g in pairs_df.groupby(["input_id", "state"])}

    # Baseline default hits from authoritative Top-(n+4) table
    def_hits = {}
    for r in sm_am[["site_id", "state", "hit_top_n_plus_4"]].itertuples(index=False):
        if r.hit_top_n_plus_4:
            def_hits[(r.site_id, r.state)] = 1

    method_hits = {"default": def_hits}
    for mname, sc_arr in score_dict.items():
        p_tmp = pool[["input_id", "state", "prediction_id", "native_score"]].copy()
        p_tmp["score"] = sc_arr
        p_tmp = p_tmp.sort_values(["input_id", "state", "score", "native_score", "prediction_id"],
                                  ascending=[True, True, False, False, True])
        p_tmp["rank"] = p_tmp.groupby(["input_id", "state"]).cumcount() + 1
        rank_map = p_tmp.set_index(["input_id", "state", "prediction_id"])["rank"].to_dict()

        for mode in ("top_n_plus_4", "all") if mname == "expanded_native" else ("top_n_plus_4",):
            hdict = {}
            for (inp, st), sids in site_groups.items():
                lim = (len(sids) + 4) if mode == "top_n_plus_4" else 10**9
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
                for ri, ci in zip(rr, cc):
                    if ci < npu and cost[ri, ci] < 0:
                        hdict[(sids_u[ri], st)] = 1
            key_name = "pool_ceiling" if mode == "all" else mname
            method_hits[key_name] = hdict

    # Summarize with 2,000-rep bootstrap CIs for recall, gap, gap reduction vs default & vs expanded_native, prior-holo retention
    summary_rows = []
    for pname, sset in [("multimetal", mm_sites), ("zinc", zn_sites)]:
        slist = sorted(sset)
        cl = np.array([cluster_map[s] for s in slist])
        def_h = np.array([method_hits["default"].get((s, "holo"), 0) for s in slist], dtype=float)
        def_a = np.array([method_hits["default"].get((s, "apo"), 0) for s in slist], dtype=float)
        def_f = np.array([method_hits["default"].get((s, "afdb"), 0) for s in slist], dtype=float)
        exp_h = np.array([method_hits["expanded_native"].get((s, "holo"), 0) for s in slist], dtype=float)
        exp_a = np.array([method_hits["expanded_native"].get((s, "apo"), 0) for s in slist], dtype=float)
        exp_f = np.array([method_hits["expanded_native"].get((s, "afdb"), 0) for s in slist], dtype=float)

        for mname in ("default", "expanded_native", "hgb_native_only", "hgb_coord_allstates", "hgb_coord_nonholo_only", "pool_ceiling"):
            hd = method_hits[mname]
            vh = np.array([hd.get((s, "holo"), 0) for s in slist], dtype=float)
            va = np.array([hd.get((s, "apo"), 0) for s in slist], dtype=float)
            vf = np.array([hd.get((s, "afdb"), 0) for s in slist], dtype=float)
            # Gap reduction vs default: (def_H - def_S) - (m_H - m_S) = (m_S - def_S) - (m_H - def_H)
            gr_def_a = ((va - def_a) - (vh - def_h)) * 100.0
            gr_def_f = ((vf - def_f) - (vh - def_h)) * 100.0
            gr_exp_a = ((va - exp_a) - (vh - exp_h)) * 100.0
            gr_exp_f = ((vf - exp_f) - (vh - exp_h)) * 100.0
            ga_lo, ga_hi = cluster_boot_ci(gr_def_a, cl)
            gf_lo, gf_hi = cluster_boot_ci(gr_def_f, cl)
            ea_lo, ea_hi = cluster_boot_ci(gr_exp_a, cl)
            ef_lo, ef_hi = cluster_boot_ci(gr_exp_f, cl)
            prior_ret = float((vh * def_h).sum() / def_h.sum() * 100.0) if def_h.sum() > 0 else np.nan
            summary_rows.append({
                "panel": pname, "method": mname,
                "holo": vh.mean() * 100.0, "apo": va.mean() * 100.0, "afdb": vf.mean() * 100.0,
                "dApo": (va.mean() - vh.mean()) * 100.0,
                "dAF": (vf.mean() - vh.mean()) * 100.0,
                "gap_red_vs_def_apo": gr_def_a.mean(), "gr_def_a_lo": ga_lo, "gr_def_a_hi": ga_hi,
                "gap_red_vs_def_af": gr_def_f.mean(), "gr_def_f_lo": gf_lo, "gr_def_f_hi": gf_hi,
                "gap_red_vs_exp_apo": gr_exp_a.mean(), "gr_exp_a_lo": ea_lo, "gr_exp_a_hi": ea_hi,
                "gap_red_vs_exp_af": gr_exp_f.mean(), "gr_exp_f_lo": ef_lo, "gr_exp_f_hi": ef_hi,
                "prior_holo_ret": prior_ret,
            })

    res_df = pd.DataFrame(summary_rows)
    res_df.to_csv(OUT_DIR / "allmetal3d_multimetal_rerank_summary.csv", index=False)
    for mname, sc_arr in score_dict.items():
        pool[f"score_{mname}"] = sc_arr
    pool[["input_id", "state", "prediction_id", "outer_fold", "is_pos"] + [f"score_{m}" for m in score_dict]].to_parquet(
        OUT_DIR / "am3d_multimetal_oof_scores.parquet", index=False
    )

    print("\n=== ALLMETAL3D FULL MULTI-METAL (n=2,262) & ZINC (n=303) Top-(n+4) SUMMARY ===", flush=True)
    cols_show = ["panel", "method", "holo", "apo", "afdb", "dApo", "dAF", "gap_red_vs_def_apo", "gr_def_a_lo", "gr_def_a_hi", "gap_red_vs_def_af", "gr_def_f_lo", "gr_def_f_hi", "prior_holo_ret"]
    print(res_df[cols_show].to_string(index=False, float_format=lambda x: f"{x:6.2f}"), flush=True)
    print("\n=== GAP REDUCTION vs EXPANDED NATIVE (95% CI) ===", flush=True)
    print(res_df[["panel", "method", "gap_red_vs_exp_apo", "gr_exp_a_lo", "gr_exp_a_hi", "gap_red_vs_exp_af", "gr_exp_f_lo", "gr_exp_f_hi"]].to_string(index=False, float_format=lambda x: f"{x:6.2f}"), flush=True)
    print("\nALLMETAL3D_MULTIMETAL_DONE", flush=True)


if __name__ == "__main__":
    main()

