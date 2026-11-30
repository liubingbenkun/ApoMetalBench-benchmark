#!/usr/bin/env python3
"""Model-specific, gap-aware StateBridge adapter with grouped outer CV.

This script deliberately reuses the frozen StateBridge v1 candidate/features
asset and the formal ApoMetalBench evaluator, but never changes either.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import random
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[2]
CODE = PROJECT / "code/3_evaluation"
V1_SCRIPT = CODE / "statebridge_adapter.py"
V1_ROOT = PROJECT / "data/analysis/v1/statebridge_adapter/v1"
V1_FULL = V1_ROOT / "full"
ROOT = PROJECT / "data/analysis/v1/statebridge_adapter/v2_model_specific_gap_aware"
FULL = ROOT / "full"
SMOKE = ROOT / "smoke"
JOBS = FULL / "jobs"
FINAL_MODELS = FULL / "final_models"

VERSION = "statebridge_adapter_v2_model_specific_gap_aware"
OUTER_SEED = "statebridge_adapter_v2_outer5_nr30"
OUTER_FOLDS = 5
STATES = ("holo", "apo", "afdb")
MODELS = ("AllMetal3D", "SuperMetal")
SEEDS = (17, 29, 43)
TOP_K = (1, 3, 5, 10)
PRIMARY_BUDGET = 5
MAX_EPOCHS = 60
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
HARD_NEGATIVES = 8
GAP_LAMBDA = 0.5
HOLO_DELTA_LAMBDA = 0.02
HOLO_VALIDATION_TOLERANCE = 0.02
BOOTSTRAPS = 2000

METHODS = {
    "holo_only_small": {
        "capacity": "small",
        "states": ("holo",),
        "gap_aware": False,
        "holo_anchor": False,
    },
    "multistate_small": {
        "capacity": "small",
        "states": STATES,
        "gap_aware": False,
        "holo_anchor": False,
    },
    "gap_aware_linear": {
        "capacity": "linear",
        "states": STATES,
        "gap_aware": True,
        "holo_anchor": True,
    },
    "gap_aware_small": {
        "capacity": "small",
        "states": STATES,
        "gap_aware": True,
        "holo_anchor": True,
    },
    "gap_aware_medium": {
        "capacity": "medium",
        "states": STATES,
        "gap_aware": True,
        "holo_anchor": True,
    },
}
PRIMARY_METHOD = "gap_aware_small"


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), default=str).encode()
    ).hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def atomic_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False)
    temporary.replace(path)


def load_v1():
    spec = importlib.util.spec_from_file_location("statebridge_adapter_v1_frozen", V1_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load frozen StateBridge v1 implementation")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


V1 = load_v1()
FEATURES = tuple(V1.GEOM_FEATURES + V1.NATIVE_FEATURES)


class UnionFind:
    def __init__(self, values):
        self.parent = {str(value): str(value) for value in values}

    def find(self, value: str) -> str:
        value = str(value)
        while self.parent[value] != value:
            self.parent[value] = self.parent[self.parent[value]]
            value = self.parent[value]
        return value

    def union(self, left: str, right: str) -> None:
        left_root, right_root = self.find(left), self.find(right)
        if left_root != right_root:
            self.parent[max(left_root, right_root)] = min(left_root, right_root)


def read_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    qc, nr = V1.read_zn_tables()
    qc = qc.copy()
    nr = nr.copy()
    qc["nr30_cluster_id"] = qc["nr30_cluster_id"].astype(str)
    nr["nr30_cluster_id"] = nr["nr30_cluster_id"].astype(str)
    return qc, nr


def component_folds() -> tuple[pd.DataFrame, pd.DataFrame]:
    qc, nr = read_tables()
    clusters = sorted(qc["nr30_cluster_id"].unique())
    uf = UnionFind(clusters)
    site_cluster = qc.set_index("site_id")["nr30_cluster_id"].to_dict()

    edge_frames = []
    for model in MODELS:
        manifest = V1.read_model_manifest(model)
        edge_frames.append(manifest[["site_id", "site_family_id", "input_sha256"]])
    edges = pd.concat(edge_frames, ignore_index=True).drop_duplicates()
    edges["nr30_cluster_id"] = edges["site_id"].map(site_cluster)
    if edges["nr30_cluster_id"].isna().any():
        raise AssertionError("model manifest has a Zn site outside QC-pass")
    for _, group in edges.groupby("input_sha256"):
        linked = sorted(group["nr30_cluster_id"].astype(str).unique())
        for other in linked[1:]:
            uf.union(linked[0], other)
    for _, group in qc.groupby("site_family_id"):
        linked = sorted(group["nr30_cluster_id"].unique())
        for other in linked[1:]:
            uf.union(linked[0], other)

    components: dict[str, list[str]] = defaultdict(list)
    for cluster in clusters:
        components[uf.find(cluster)].append(cluster)
    qc_counts = qc.groupby("nr30_cluster_id")["site_id"].nunique().to_dict()
    nr_counts = nr.groupby("nr30_cluster_id")["site_id"].nunique().to_dict()
    component_rows = []
    for members in components.values():
        members = sorted(members)
        component_rows.append({
            "component_id": f"COMP_{stable_hash(members)[:12]}",
            "clusters_json": json.dumps(members),
            "cluster_count": len(members),
            "qc_sites": sum(int(qc_counts.get(item, 0)) for item in members),
            "nr30_sites": sum(int(nr_counts.get(item, 0)) for item in members),
            "order_hash": stable_hash([OUTER_SEED, members]),
        })
    component = pd.DataFrame(component_rows).sort_values(
        ["nr30_sites", "qc_sites", "order_hash"],
        ascending=[False, False, True],
    )
    fold_totals = [{"nr30_sites": 0, "qc_sites": 0, "components": 0} for _ in range(OUTER_FOLDS)]
    assignment = {}
    for row in component.itertuples(index=False):
        fold = min(
            range(OUTER_FOLDS),
            key=lambda index: (
                fold_totals[index]["nr30_sites"],
                fold_totals[index]["qc_sites"],
                fold_totals[index]["components"],
                index,
            ),
        )
        assignment[row.component_id] = fold
        fold_totals[fold]["nr30_sites"] += int(row.nr30_sites)
        fold_totals[fold]["qc_sites"] += int(row.qc_sites)
        fold_totals[fold]["components"] += 1
    component["outer_fold"] = component["component_id"].map(assignment).astype(int)

    cluster_rows = []
    for row in component.itertuples(index=False):
        for cluster in json.loads(row.clusters_json):
            cluster_rows.append({
                "nr30_cluster_id": str(cluster),
                "component_id": row.component_id,
                "outer_fold": int(row.outer_fold),
            })
    folds = pd.DataFrame(cluster_rows).sort_values("nr30_cluster_id").reset_index(drop=True)
    return component.reset_index(drop=True), folds


def fold_maps() -> tuple[dict[str, int], pd.DataFrame, pd.DataFrame]:
    qc, nr = read_tables()
    folds = pd.read_csv(ROOT / "outer_folds.csv", keep_default_na=False)
    fold_map = folds.set_index("nr30_cluster_id")["outer_fold"].astype(int).to_dict()
    qc["outer_fold"] = qc["nr30_cluster_id"].map(fold_map).astype(int)
    nr["outer_fold"] = nr["nr30_cluster_id"].map(fold_map).astype(int)
    return fold_map, qc, nr


def site_inputs(model: str) -> pd.DataFrame:
    manifest = V1.read_model_manifest(model).copy()
    return pd.DataFrame({
        "model_id": model,
        "site_id": manifest["site_id"],
        "state": manifest["state"],
        "input_id": "sha256:" + manifest["input_sha256"].astype(str),
    }).drop_duplicates()


def model_data(model: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pool = pd.read_parquet(FULL / "candidate_pool_nms.parquet")
    pairs = pd.read_parquet(FULL / "candidate_site_pairs.parquet")
    pool = pool.loc[pool["model_id"].eq(model)].copy().reset_index(drop=True)
    pairs = pairs.loc[pairs["model_id"].eq(model)].copy().reset_index(drop=True)
    inputs = site_inputs(model)
    return pool, pairs, inputs


def ids_for_sites(inputs: pd.DataFrame, sites: set[str]) -> set[str]:
    return set(inputs.loc[inputs["site_id"].isin(sites), "input_id"])


def fit_scaler(pool: pd.DataFrame) -> dict:
    values = pool[list(FEATURES)].to_numpy(np.float64)
    return {
        "mean": values.mean(axis=0).tolist(),
        "std": np.maximum(values.std(axis=0), 1e-6).tolist(),
        "features": list(FEATURES),
    }


def transform(pool: pd.DataFrame, scaler: dict) -> np.ndarray:
    values = pool[list(FEATURES)].to_numpy(np.float32)
    return (
        values - np.asarray(scaler["mean"], dtype=np.float32)
    ) / np.asarray(scaler["std"], dtype=np.float32)


def make_examples(
    pool: pd.DataFrame,
    pairs: pd.DataFrame,
    inputs: pd.DataFrame,
    site_ids: set[str],
) -> dict[str, object]:
    relevant_inputs = ids_for_sites(inputs, site_ids)
    local_pool = pool.loc[pool["input_id"].isin(relevant_inputs)].copy().reset_index(drop=True)
    local_pairs = pairs.loc[
        pairs["site_id"].isin(site_ids) & pairs["input_id"].isin(relevant_inputs)
    ].copy()
    index = pd.Series(np.arange(len(local_pool)), index=local_pool["candidate_id"]).to_dict()
    candidate_groups = {
        key: group.sort_values(
            ["native_prior", "native_score", "candidate_id"],
            ascending=[False, False, True],
        )["candidate_id"].tolist()
        for key, group in local_pool.groupby(["input_id", "state"], sort=False)
    }
    successful = local_pairs.loc[
        local_pairs["neighborhood_success"].fillna(False)
    ].copy()
    successful = successful.sort_values(
        [
            "site_id", "state", "neighborhood_coverage", "neighborhood_overlap",
            "native_score", "prediction_id",
        ],
        ascending=[True, True, False, False, False, True],
    )
    anchors = successful.drop_duplicates(["site_id", "state"]).copy()
    positive_any = (
        successful.groupby(["input_id", "state"])["prediction_id"]
        .agg(lambda values: set(values))
        .to_dict()
    )

    pos_idx, neg_idx, pair_weight, pair_state, pair_group = [], [], [], [], []
    margin_anchor: dict[tuple[str, str], tuple[int, int]] = {}
    for row in anchors.itertuples(index=False):
        key = (str(row.input_id), str(row.state))
        candidates = candidate_groups.get(key, [])
        positives = positive_any.get(key, set())
        negatives = [item for item in candidates if item not in positives]
        if not negatives:
            site_positive = set(
                successful.loc[
                    successful["site_id"].eq(row.site_id)
                    & successful["state"].eq(row.state),
                    "prediction_id",
                ]
            )
            negatives = [item for item in candidates if item not in site_positive]
        negatives = [item for item in negatives if item in index][:HARD_NEGATIVES]
        anchor_id = str(row.prediction_id)
        if anchor_id not in index or not negatives:
            continue
        group_id = f"{row.site_id}|{row.state}"
        weight = 1.0 / len(negatives)
        for negative in negatives:
            pos_idx.append(index[anchor_id])
            neg_idx.append(index[negative])
            pair_weight.append(weight)
            pair_state.append(STATES.index(str(row.state)))
            pair_group.append(group_id)
        margin_anchor[(str(row.site_id), str(row.state))] = (
            index[anchor_id], index[negatives[0]]
        )

    gap_h_pos, gap_h_neg, gap_t_pos, gap_t_neg, gap_target = [], [], [], [], []
    for site in sorted(site_ids):
        holo = margin_anchor.get((site, "holo"))
        if holo is None:
            continue
        for target in ("apo", "afdb"):
            target_anchor = margin_anchor.get((site, target))
            if target_anchor is None:
                continue
            gap_h_pos.append(holo[0])
            gap_h_neg.append(holo[1])
            gap_t_pos.append(target_anchor[0])
            gap_t_neg.append(target_anchor[1])
            gap_target.append(target)

    holo_idx, holo_weight = [], []
    holo_pool = local_pool.loc[local_pool["state"].eq("holo")]
    for _, group in holo_pool.groupby("input_id"):
        weight = 1.0 / len(group)
        for candidate_id in group["candidate_id"]:
            holo_idx.append(index[candidate_id])
            holo_weight.append(weight)

    return {
        "pool": local_pool,
        "pairs": local_pairs,
        "pos_idx": np.asarray(pos_idx, dtype=np.int64),
        "neg_idx": np.asarray(neg_idx, dtype=np.int64),
        "pair_weight": np.asarray(pair_weight, dtype=np.float32),
        "pair_state": np.asarray(pair_state, dtype=np.int64),
        "pair_groups": np.asarray(pair_group, dtype=object),
        "gap_h_pos": np.asarray(gap_h_pos, dtype=np.int64),
        "gap_h_neg": np.asarray(gap_h_neg, dtype=np.int64),
        "gap_t_pos": np.asarray(gap_t_pos, dtype=np.int64),
        "gap_t_neg": np.asarray(gap_t_neg, dtype=np.int64),
        "gap_target": np.asarray(gap_target, dtype=object),
        "holo_idx": np.asarray(holo_idx, dtype=np.int64),
        "holo_weight": np.asarray(holo_weight, dtype=np.float32),
    }


def seed_everything(torch, seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def make_network(torch, capacity: str):
    if capacity == "linear":
        return torch.nn.Linear(len(FEATURES), 1)
    if capacity == "small":
        return torch.nn.Sequential(
            torch.nn.Linear(len(FEATURES), 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 16),
            torch.nn.ReLU(),
            torch.nn.Linear(16, 1),
        )
    if capacity == "medium":
        return torch.nn.Sequential(
            torch.nn.Linear(len(FEATURES), 64),
            torch.nn.ReLU(),
            torch.nn.Linear(64, 32),
            torch.nn.ReLU(),
            torch.nn.Linear(32, 1),
        )
    raise ValueError(capacity)


def tensor_examples(torch, examples: dict, scaler: dict, device):
    pool = examples["pool"]
    tensors = {
        "x": torch.from_numpy(transform(pool, scaler)).to(device),
        "native": torch.from_numpy(pool["native_prior"].to_numpy(np.float32)).to(device),
    }
    for name in (
        "pos_idx", "neg_idx", "pair_state", "gap_h_pos", "gap_h_neg",
        "gap_t_pos", "gap_t_neg", "holo_idx",
    ):
        tensors[name] = torch.from_numpy(examples[name]).to(device)
    for name in ("pair_weight", "holo_weight"):
        tensors[name] = torch.from_numpy(examples[name]).to(device)
    return tensors


def loss_value(torch, network, tensors: dict, examples: dict, config: dict):
    delta = network(tensors["x"]).squeeze(1)
    scores = tensors["native"] + delta
    allowed = torch.zeros(len(STATES), dtype=torch.bool, device=scores.device)
    for state in config["states"]:
        allowed[STATES.index(state)] = True
    pair_mask = allowed[tensors["pair_state"]]
    if bool(pair_mask.any()):
        differences = (
            scores[tensors["pos_idx"][pair_mask]] - scores[tensors["neg_idx"][pair_mask]]
        )
        weights = tensors["pair_weight"][pair_mask]
        group_count = len(set(examples["pair_groups"][pair_mask.detach().cpu().numpy()]))
        rank_loss = (
            torch.nn.functional.softplus(-differences) * weights
        ).sum() / max(group_count, 1)
    else:
        rank_loss = scores.sum() * 0.0
    total = rank_loss
    gap_loss = scores.sum() * 0.0
    if config["gap_aware"] and len(tensors["gap_h_pos"]):
        holo_margin = (
            scores[tensors["gap_h_pos"]] - scores[tensors["gap_h_neg"]]
        ).detach()
        target_margin = scores[tensors["gap_t_pos"]] - scores[tensors["gap_t_neg"]]
        gap_loss = torch.nn.functional.softplus(holo_margin - target_margin).mean()
        total = total + GAP_LAMBDA * gap_loss
    holo_penalty = scores.sum() * 0.0
    if config["holo_anchor"] and len(tensors["holo_idx"]):
        holo_penalty = (
            delta[tensors["holo_idx"]].pow(2) * tensors["holo_weight"]
        ).sum() / max(len(set(examples["pool"].loc[
            examples["pool"]["state"].eq("holo"), "input_id"
        ])), 1)
        total = total + HOLO_DELTA_LAMBDA * holo_penalty
    return total, rank_loss, gap_loss, holo_penalty, scores


def site_recall(
    pool: pd.DataFrame,
    pairs: pd.DataFrame,
    inputs: pd.DataFrame,
    site_ids: set[str],
    scores: np.ndarray,
    budget: int = PRIMARY_BUDGET,
) -> dict[str, float]:
    score_map = pd.Series(scores, index=pool["candidate_id"]).to_dict()
    ranked = pool.copy()
    ranked["score"] = ranked["candidate_id"].map(score_map)
    top = (
        ranked.sort_values(
            ["input_id", "state", "score", "native_prior", "candidate_id"],
            ascending=[True, True, False, False, True],
        )
        .groupby(["input_id", "state"])
        .head(budget)
    )
    top_ids = {
        key: set(group["candidate_id"])
        for key, group in top.groupby(["input_id", "state"])
    }
    positives = (
        pairs.loc[pairs["neighborhood_success"].fillna(False)]
        .groupby(["site_id", "state"])["prediction_id"]
        .agg(lambda values: set(values))
        .to_dict()
    )
    relevant = inputs.loc[inputs["site_id"].isin(site_ids)].drop_duplicates(
        ["site_id", "state"]
    )
    outcomes = {state: [] for state in STATES}
    for row in relevant.itertuples(index=False):
        hit = bool(
            top_ids.get((row.input_id, row.state), set())
            & positives.get((row.site_id, row.state), set())
        )
        outcomes[row.state].append(hit)
    return {
        state: float(np.mean(values)) if values else float("nan")
        for state, values in outcomes.items()
    }


def selection_key(method: str, recall: dict, loose: dict, loss: float, epoch: int):
    holo = recall["holo"]
    target = float(np.nanmean([recall["apo"], recall["afdb"]]))
    mean_all = float(np.nanmean(list(recall.values())))
    if method == "holo_only_small":
        return (holo, -loss, -epoch)
    if method == "multistate_small":
        return (mean_all, target, holo, -loss, -epoch)
    eligible = int(holo >= loose["holo"] - HOLO_VALIDATION_TOLERANCE)
    return (eligible, target, holo, mean_all, -loss, -epoch)


def train_for_epochs(
    torch,
    pool: pd.DataFrame,
    pairs: pd.DataFrame,
    inputs: pd.DataFrame,
    site_ids: set[str],
    config: dict,
    capacity: str,
    seed: int,
    epochs: int,
    scaler: dict | None = None,
    validation: tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, set[str]] | None = None,
    method: str | None = None,
) -> tuple[object, dict, list[dict], int]:
    device = torch.device("cpu")
    input_ids = ids_for_sites(inputs, site_ids)
    fit_pool = pool.loc[pool["input_id"].isin(input_ids)].copy()
    scaler = scaler or fit_scaler(fit_pool)
    examples = make_examples(pool, pairs, inputs, site_ids)
    if not len(examples["pos_idx"]):
        raise RuntimeError("training subset has no ranking pairs")
    tensors = tensor_examples(torch, examples, scaler, device)
    seed_everything(torch, seed)
    network = make_network(torch, capacity).to(device)
    optimizer = torch.optim.AdamW(
        network.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    history = []
    best_state = None
    best_epoch = epochs
    best_key = None
    if validation is not None:
        val_pool, val_pairs, val_inputs, val_sites = validation
        val_x = torch.from_numpy(transform(val_pool, scaler)).to(device)
        val_native = val_pool["native_prior"].to_numpy(np.float32)
        loose = site_recall(
            val_pool, val_pairs, val_inputs, val_sites, val_native, PRIMARY_BUDGET
        )
    for epoch in range(1, epochs + 1):
        network.train()
        optimizer.zero_grad()
        total, rank_loss, gap_loss, holo_penalty, _ = loss_value(
            torch, network, tensors, examples, config
        )
        total.backward()
        optimizer.step()
        record = {
            "epoch": epoch,
            "train_total": float(total.detach().cpu()),
            "train_rank": float(rank_loss.detach().cpu()),
            "train_gap": float(gap_loss.detach().cpu()),
            "train_holo_penalty": float(holo_penalty.detach().cpu()),
        }
        if validation is not None:
            network.eval()
            with torch.no_grad():
                val_delta = network(val_x).squeeze(1).cpu().numpy()
            val_scores = val_native + val_delta
            recall = site_recall(
                val_pool, val_pairs, val_inputs, val_sites, val_scores, PRIMARY_BUDGET
            )
            val_loss = -float(np.nanmean(list(recall.values())))
            key = selection_key(str(method), recall, loose, val_loss, epoch)
            record.update({
                "val_holo_top5": recall["holo"],
                "val_apo_top5": recall["apo"],
                "val_afdb_top5": recall["afdb"],
                "loose_holo_top5": loose["holo"],
                "selection_key": json.dumps(key),
            })
            if best_key is None or key > best_key:
                best_key = key
                best_epoch = epoch
                best_state = {
                    key_name: value.detach().cpu().clone()
                    for key_name, value in network.state_dict().items()
                }
        history.append(record)
    if validation is not None:
        if best_state is None:
            raise RuntimeError("no validation checkpoint selected")
        network.load_state_dict(best_state)
    return network, scaler, history, best_epoch


def atomic_torch_save(torch, path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def run_job(torch, model: str, outer_fold: int, method: str, seed: int) -> dict:
    design = json.loads((ROOT / "design_manifest.json").read_text())
    config = METHODS[method]
    path = JOBS / f"{model}_{method}_fold{outer_fold}_seed{seed}.pt"
    fingerprint = stable_hash({
        "design": design["design_fingerprint"],
        "pool": sha256(FULL / "candidate_pool_nms.parquet"),
        "pairs": sha256(FULL / "candidate_site_pairs.parquet"),
        "model": model,
        "outer_fold": outer_fold,
        "method": method,
        "seed": seed,
    })
    if path.exists():
        payload = torch.load(path, map_location="cpu", weights_only=False)
        if payload.get("fingerprint") != fingerprint:
            raise RuntimeError(f"stale job checkpoint {path}")
        return payload

    pool, pairs, inputs = model_data(model)
    _, qc, nr = fold_maps()
    inner_fold = (outer_fold + 1) % OUTER_FOLDS
    train_sites = set(
        qc.loc[~qc["outer_fold"].isin([outer_fold, inner_fold]), "site_id"]
    )
    val_sites = set(nr.loc[nr["outer_fold"].eq(inner_fold), "site_id"])
    dev_sites = set(qc.loc[~qc["outer_fold"].eq(outer_fold), "site_id"])
    test_sites = set(nr.loc[nr["outer_fold"].eq(outer_fold), "site_id"])

    train_input_ids = ids_for_sites(inputs, train_sites)
    val_input_ids = ids_for_sites(inputs, val_sites)
    val_pool = pool.loc[pool["input_id"].isin(val_input_ids)].copy().reset_index(drop=True)
    val_pairs = pairs.loc[
        pairs["site_id"].isin(val_sites) & pairs["input_id"].isin(val_input_ids)
    ].copy()
    val_inputs = inputs.loc[inputs["site_id"].isin(val_sites)].copy()
    _, _, history, best_epoch = train_for_epochs(
        torch, pool, pairs, inputs, train_sites, config, config["capacity"], seed,
        MAX_EPOCHS,
        scaler=fit_scaler(pool.loc[pool["input_id"].isin(train_input_ids)]),
        validation=(val_pool, val_pairs, val_inputs, val_sites),
        method=method,
    )
    refit_input_ids = ids_for_sites(inputs, dev_sites)
    refit_scaler = fit_scaler(pool.loc[pool["input_id"].isin(refit_input_ids)])
    network, _, _, _ = train_for_epochs(
        torch, pool, pairs, inputs, dev_sites, config, config["capacity"], seed,
        best_epoch, scaler=refit_scaler,
    )
    payload = {
        "fingerprint": fingerprint,
        "version": VERSION,
        "model": model,
        "outer_fold": outer_fold,
        "inner_validation_fold": inner_fold,
        "method": method,
        "capacity": config["capacity"],
        "seed": seed,
        "best_epoch": best_epoch,
        "state_dict": {
            key: value.detach().cpu() for key, value in network.state_dict().items()
        },
        "scaler": refit_scaler,
        "history": history,
        "train_qc_sites": len(train_sites),
        "validation_nr30_sites": len(val_sites),
        "refit_qc_sites": len(dev_sites),
        "outer_test_nr30_sites": len(test_sites),
        "outer_test_labels_used": False,
        "completed_utc": utcnow(),
    }
    atomic_torch_save(torch, path, payload)
    print(
        f"JOB_DONE model={model} fold={outer_fold} method={method} seed={seed} "
        f"epoch={best_epoch} train={len(train_sites)} refit={len(dev_sites)} test={len(test_sites)}",
        flush=True,
    )
    return payload


def score_checkpoint(torch, payload: dict, pool: pd.DataFrame) -> np.ndarray:
    network = make_network(torch, payload["capacity"])
    network.load_state_dict(payload["state_dict"])
    network.eval()
    with torch.no_grad():
        delta = network(
            torch.from_numpy(transform(pool, payload["scaler"]))
        ).squeeze(1).numpy()
    return pool["native_prior"].to_numpy(np.float32) + delta


def train_oof() -> None:
    import torch

    JOBS.mkdir(parents=True, exist_ok=True)
    prediction_frames = []
    history_rows = []
    selection_rows = []
    _, _, nr = fold_maps()
    for outer_fold in range(OUTER_FOLDS):
        test_sites = set(nr.loc[nr["outer_fold"].eq(outer_fold), "site_id"])
        for model in MODELS:
            pool, _, inputs = model_data(model)
            test_input_ids = ids_for_sites(inputs, test_sites)
            test_pool = pool.loc[pool["input_id"].isin(test_input_ids)].copy().reset_index(drop=True)
            for method in METHODS:
                ensemble = []
                for seed in SEEDS:
                    payload = run_job(torch, model, outer_fold, method, seed)
                    ensemble.append(score_checkpoint(torch, payload, test_pool))
                    selection_rows.append({
                        "model_id": model,
                        "outer_fold": outer_fold,
                        "method": method,
                        "seed": seed,
                        "best_epoch": payload["best_epoch"],
                        "train_qc_sites": payload["train_qc_sites"],
                        "validation_nr30_sites": payload["validation_nr30_sites"],
                        "refit_qc_sites": payload["refit_qc_sites"],
                        "outer_test_nr30_sites": payload["outer_test_nr30_sites"],
                    })
                    for record in payload["history"]:
                        history_rows.append({
                            "model_id": model,
                            "outer_fold": outer_fold,
                            "method": method,
                            "seed": seed,
                            **record,
                        })
                test_pool["adapter_score"] = np.mean(np.vstack(ensemble), axis=0)
                predictions = V1.formal_predictions(
                    test_pool, method, "adapter_score"
                )
                predictions["outer_fold"] = outer_fold
                prediction_frames.append(predictions)
    oof = pd.concat(prediction_frames, ignore_index=True)
    atomic_parquet(FULL / "oof_predictions.parquet", oof)
    atomic_csv(FULL / "training_history.csv", pd.DataFrame(history_rows))
    atomic_csv(FULL / "epoch_selection.csv", pd.DataFrame(selection_rows))
    atomic_json(FULL / "oof_training_manifest.json", {
        "completed_utc": utcnow(),
        "methods": list(METHODS),
        "models": list(MODELS),
        "seeds": list(SEEDS),
        "outer_folds": OUTER_FOLDS,
        "prediction_rows": len(oof),
        "test_labels_used_for_training_or_selection": False,
        "outputs": {
            "oof_predictions.parquet": sha256(FULL / "oof_predictions.parquet"),
            "training_history.csv": sha256(FULL / "training_history.csv"),
            "epoch_selection.csv": sha256(FULL / "epoch_selection.csv"),
        },
    })
    print(f"OOF_TRAINING_DONE predictions={len(oof)}")
