#!/usr/bin/env python
"""StateBridge-Adapter v1.

Independent experimental pipeline for model-native wide candidate pools and a
small state-robust candidate scorer. Formal labels and evaluation are delegated
to ApoMetalBench's frozen state-adapted neighborhood evaluator.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import importlib.util
import itertools
import json
import math
import os
import random
import sqlite3
import sys
import time
import traceback
import zlib
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial import cKDTree


PROJECT = Path(__file__).resolve().parents[2]
CODE = PROJECT / "code/3_evaluation"
ROOT = PROJECT / "data/analysis/v1/statebridge_adapter/v1"
PILOT = ROOT / "pilot"
FULL = ROOT / "full"
QC_PATH = PROJECT / "data/processed/v1/apometalbench_qc_pass.csv"
NR30_PATH = PROJECT / "data/processed/v1/apometalbench_nr30.csv"
GOLD_PATH = PROJECT / "data/evaluation/v1/gold_sites.parquet"
HOOD_PATH = PROJECT / "data/evaluation/v1/binding_site_neighborhoods.parquet"
EVAL_MANIFEST = PROJECT / "data/evaluation/v1/evaluation_manifest.json"
EVALUATOR = CODE / "evaluation.py"
AM_MANIFEST = PROJECT / "data/model_inputs/allmetal3d/full_v1/manifest.csv"
SM_MANIFEST = PROJECT / "data/model_inputs/supermetal/full_v1/manifest.csv"
AM_STATUS = PROJECT / "data/model_outputs/allmetal3d/full_v1/run_status.csv"
SM_STATUS = PROJECT / "data/model_outputs/supermetal/full_v1/run_status.csv"
AM_RAW = PROJECT / "data/model_outputs/allmetal3d/full_v1/raw"
SM_RAW = PROJECT / "data/model_outputs/supermetal/full_v1/raw"
AM_ADAPTER = PROJECT / "code/2_model_reproduction/allmetal3d/adapter.py"
SM_ADAPTER = PROJECT / "code/2_model_reproduction/supermetal/adapter.py"
FORMAL_METRICS = PROJECT / "data/evaluation/v1/site_level_metrics.parquet"

VERSION = "statebridge_adapter_v1"
SPLIT_SEED = "statebridge_adapter_v1_nr30_split"
STATES = ("holo", "apo", "afdb")
MODELS = ("AllMetal3D", "SuperMetal")
TOP_K = (1, 3, 5, 10)
SEEDS = (17, 29, 43)
VARIANTS = ("holo_only", "multistate_no_consistency", "full_consistency")
EVAL_VERSION = "apometalbench_evaluation_v2_state_adapted_neighborhood"
HOOD_VERSION = "state_adapted_canonical_binding_site_neighborhood_v2"
RULE = {"candidate_radius_A": 5.0, "coverage_threshold": 0.60, "minimum_overlap": 2}
AM_POOL_THRESHOLD = 0.10
AM_CLUSTER_A = 7.0
UNION_MATCH_A = 1.0
NMS_A = 2.0
CONSISTENCY_LAMBDA = 0.05
MAX_EPOCHS = 80
PATIENCE = 10
BATCH_SIZE = 4096
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4
BOOTSTRAPS = 2000

GEOM_FEATURES = [
    *[f"annulus_{lo}_{hi}_{element}" for lo, hi in zip((0, 2, 4, 6, 8), (2, 4, 6, 8, 10))
      for element in ("C", "N", "O", "S", "other")],
    *[f"residue_count_{radius}" for radius in (4, 6, 8, 10)],
    "backbone_fraction_6",
    "sidechain_fraction_6",
    *[f"nearest_{element}" for element in ("C", "N", "O", "S", "other")],
    "shape_eigen_1",
    "shape_eigen_2",
    "shape_eigen_3",
    "centroid_distance_over_rg",
]
NATIVE_FEATURES = [
    "native_score",
    "native_rank_recip",
    "original_candidate",
    "p_metal",
    "p_zn",
    "p_nometal",
    "identity_available",
    "cluster_member_count_log",
    "cluster_conf_spread",
    "local_raw_count_5",
    "local_raw_conf_mean_5",
    "local_raw_conf_max_5",
]


def read_zn_tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    qc = pd.read_csv(QC_PATH, keep_default_na=False)
    nr = pd.read_csv(NR30_PATH, keep_default_na=False)
    return qc.loc[qc["metal"].eq("ZN")].copy(), nr.loc[nr["metal"].eq("ZN")].copy()


def read_model_manifest(model: str) -> pd.DataFrame:
    path = AM_MANIFEST if model == "AllMetal3D" else SM_MANIFEST
    frame = pd.read_csv(path, keep_default_na=False)
    return frame.loc[frame["metal"].eq("ZN")].copy()


def blob_array(blob: bytes | None, columns: int) -> np.ndarray:
    if not blob:
        return np.empty((0, columns), dtype=np.float32) if columns > 1 else np.empty(0, dtype=np.float32)
    array = np.frombuffer(zlib.decompress(blob), dtype=np.float32)
    return array.reshape(-1, columns) if columns > 1 else array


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
        raise ValueError(f"cube shape mismatch: {path}")
    volume = values.reshape(counts)
    indices = np.argwhere(volume > AM_POOL_THRESHOLD)
    if not len(indices):
        return []
    points = origin + indices @ np.asarray(axes)
    probabilities = volume[tuple(indices.T)]
    if len(points) == 1:
        labels = np.ones(1, dtype=int)
    else:
        labels = fcluster(linkage(points, method="complete"), t=AM_CLUSTER_A, criterion="distance")
    candidates = []
    for label in np.unique(labels):
        mask = labels == label
        coordinates = np.average(points[mask], axis=0, weights=probabilities[mask])
        candidates.append({
            "coordinate_x": float(coordinates[0]),
            "coordinate_y": float(coordinates[1]),
            "coordinate_z": float(coordinates[2]),
            "native_score": float(probabilities[mask].max()),
            "grid_member_count": int(mask.sum()),
        })
    return sorted(candidates, key=lambda item: (
        -item["native_score"], item["coordinate_x"], item["coordinate_y"], item["coordinate_z"]
    ))


def normalize_score(value: object) -> float:
    score = float(value)
    return score / 100.0 if score > 1.0 else score


def load_atoms(path: Path) -> dict[str, object]:
    coordinates, elements, residues, backbone = [], [], [], []
    for line in path.read_text(errors="replace").splitlines():
        if not line.startswith("ATOM") and not (line.startswith("HETATM") and line[17:20].strip() == "MSE"):
            continue
        if len(line) < 54 or line[16:17] not in {" ", "A"}:
            continue
        atom = line[12:16].strip()
        element = line[76:78].strip().upper() if len(line) >= 78 else ""
        if not element:
            element = "".join(char for char in atom if char.isalpha())[:1].upper()
        if element == "H":
            continue
        try:
            xyz = [float(line[30:38]), float(line[38:46]), float(line[46:54])]
        except ValueError:
            continue
        coordinates.append(xyz)
        elements.append(element if element in {"C", "N", "O", "S"} else "other")
        residues.append(f"{line[21:22]}:{line[22:27].strip()}")
        backbone.append(atom in {"N", "CA", "C", "O", "OXT"})
    if not coordinates:
        raise ValueError(f"no protein heavy atoms: {path}")
    xyz = np.asarray(coordinates, dtype=np.float32)
    centroid = xyz.mean(axis=0)
    rg = float(np.sqrt(np.mean(np.sum((xyz - centroid) ** 2, axis=1))))
    return {
        "xyz": xyz,
        "elements": np.asarray(elements),
        "residues": np.asarray(residues),
        "backbone": np.asarray(backbone, dtype=bool),
        "tree": cKDTree(xyz),
        "centroid": centroid,
        "rg": max(rg, 1e-6),
    }


def geometry_features(point: np.ndarray, atoms: dict[str, object]) -> dict[str, float]:
    indices = atoms["tree"].query_ball_point(point, 10.0)
    xyz = atoms["xyz"][indices]
    elements = atoms["elements"][indices]
    residues = atoms["residues"][indices]
    backbone = atoms["backbone"][indices]
    distances = np.linalg.norm(xyz - point, axis=1) if len(indices) else np.empty(0)
    result: dict[str, float] = {}
    for lo, hi in zip((0, 2, 4, 6, 8), (2, 4, 6, 8, 10)):
        shell = (distances >= lo) & (distances < hi)
        for element in ("C", "N", "O", "S", "other"):
            result[f"annulus_{lo}_{hi}_{element}"] = float(np.sum(shell & (elements == element)))
    for radius in (4, 6, 8, 10):
        mask = distances < radius
        result[f"residue_count_{radius}"] = float(len(set(residues[mask])))
    mask6 = distances < 6
    denom = max(int(mask6.sum()), 1)
    result["backbone_fraction_6"] = float(np.sum(backbone & mask6) / denom)
    result["sidechain_fraction_6"] = float(np.sum((~backbone) & mask6) / denom)
    for element in ("C", "N", "O", "S", "other"):
        selected = distances[elements == element]
        result[f"nearest_{element}"] = float(min(selected.min(), 10.0)) if len(selected) else 10.0
    mask8 = distances < 8
    if int(mask8.sum()) >= 3:
        centered = xyz[mask8] - xyz[mask8].mean(axis=0)
        eigen = np.linalg.eigvalsh(centered.T @ centered / len(centered))
        eigen = np.maximum(eigen, 0)
        eigen = np.sort(eigen)[::-1]
        fractions = eigen / max(float(eigen.sum()), 1e-8)
    else:
        fractions = np.zeros(3)
    for index, value in enumerate(fractions, 1):
        result[f"shape_eigen_{index}"] = float(value)
    result["centroid_distance_over_rg"] = float(
        np.linalg.norm(point - atoms["centroid"]) / atoms["rg"]
    )
    return result


def native_defaults() -> dict[str, float]:
    return {feature: 0.0 for feature in NATIVE_FEATURES}


def allmetal_candidates(input_sha: str) -> list[dict]:
    raw_path = AM_RAW / input_sha / "native_results.json"
    if not raw_path.is_file():
        return []
    payload = json.loads(raw_path.read_text())
    originals = []
    for rank, pred in enumerate(payload.get("predictions", []), 1):
        probabilities = np.asarray(pred.get("probabilities_identity", []), dtype=float)
        score = normalize_score(pred.get("location_confidence", pred.get("pdb_occupancy", 0.0)))
        p_nometal = float(probabilities[5]) if len(probabilities) > 5 else 0.0
        p_zn = float(probabilities[3]) if len(probabilities) > 3 else 0.0
        row = {
            "coordinate_x": float(pred["x"]),
            "coordinate_y": float(pred["y"]),
            "coordinate_z": float(pred["z"]),
            "source_kind": "official_p025",
            **native_defaults(),
        }
        row.update({
            "native_score": score,
            "native_rank_recip": 1.0 / rank,
            "original_candidate": 1.0,
            "p_metal": 1.0 - p_nometal,
            "p_zn": p_zn,
            "p_nometal": p_nometal,
            "identity_available": float(len(probabilities) > 0),
        })
        originals.append(row)
    cube_path = Path(str(payload.get("density_cube", "")))
    if not cube_path.is_file():
        cubes = list((AM_RAW / input_sha).glob("*_out.cube"))
        cube_path = cubes[0] if cubes else Path("")
    widened = read_cube_candidates(cube_path) if cube_path.is_file() else []
    output = list(originals)
    existing = np.asarray([[row["coordinate_x"], row["coordinate_y"], row["coordinate_z"]] for row in output])
    for rank, candidate in enumerate(widened, 1):
        point = np.asarray([candidate["coordinate_x"], candidate["coordinate_y"], candidate["coordinate_z"]])
        if len(existing) and float(np.min(np.linalg.norm(existing - point, axis=1))) <= UNION_MATCH_A:
            continue
        row = {
            **candidate,
            "source_kind": "widened_grid_p010",
            **native_defaults(),
        }
        row.update({
            "native_score": float(candidate["native_score"]),
            "native_rank_recip": 1.0 / rank,
        })
        output.append(row)
        existing = np.vstack([existing, point]) if len(existing) else point.reshape(1, 3)
    return output


def super_candidates(connection: sqlite3.Connection, input_sha: str) -> list[dict]:
    record = connection.execute(
        "SELECT status, positions, confidences, official_json FROM raw WHERE input_sha256=?",
        (input_sha,),
    ).fetchone()
    if not record or record[0] not in {"ok", "ok_no_predictions"}:
        return []
    positions = blob_array(record[1], 3)
    confidences = blob_array(record[2], 1)
    # Preserve the exact frozen baseline centroids. The rerun exists only to
    # recover pre-filter raw positions/confidences and may exhibit tiny GPU
    # numerical drift in its reconstructed centroids.
    official = json.loads((SM_RAW / input_sha / "native_results.json").read_text()).get(
        "predictions", []
    )
    output = []
    for rank, pred in enumerate(official, 1):
        row = {
            "coordinate_x": float(pred["coordinate_x"]),
            "coordinate_y": float(pred["coordinate_y"]),
            "coordinate_z": float(pred["coordinate_z"]),
            "source_kind": "official_dbscan",
            **native_defaults(),
        }
        row.update({
            "native_score": float(pred["cluster_confidence_mean"]),
            "native_rank_recip": 1.0 / rank,
            "original_candidate": 1.0,
            "cluster_member_count_log": math.log1p(int(pred["cluster_member_count"])),
            "cluster_conf_spread": float(pred["cluster_confidence_max"]) - float(pred["cluster_confidence_min"]),
        })
        output.append(row)
    official_xyz = np.asarray([[row["coordinate_x"], row["coordinate_y"], row["coordinate_z"]] for row in output])
    tree = cKDTree(positions) if len(positions) else None
    raw_order = np.argsort(-confidences, kind="stable")
    for native_rank, index in enumerate(raw_order, 1):
        point = positions[index]
        if len(official_xyz) and float(np.min(np.linalg.norm(official_xyz - point, axis=1))) <= UNION_MATCH_A:
            continue
        neighbors = tree.query_ball_point(point, 5.0) if tree is not None else []
        local_conf = confidences[neighbors] if len(neighbors) else np.asarray([confidences[index]])
        row = {
            "coordinate_x": float(point[0]),
            "coordinate_y": float(point[1]),
            "coordinate_z": float(point[2]),
            "source_kind": "raw_prefilter",
            **native_defaults(),
        }
        row.update({
            "native_score": float(confidences[index]),
            "native_rank_recip": 1.0 / native_rank,
            "local_raw_count_5": float(len(neighbors)),
            "local_raw_conf_mean_5": float(local_conf.mean()),
            "local_raw_conf_max_5": float(local_conf.max()),
        })
        output.append(row)
    return output


def canonical_nms(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, group in frame.groupby(["model_id", "input_id", "state"], sort=True):
        ordered = group.sort_values(
            ["native_score", "original_candidate", "candidate_id"],
            ascending=[False, False, True],
        )
        kept_points, kept_rows = [], []
        for row in ordered.itertuples(index=False):
            point = np.asarray([row.coordinate_x, row.coordinate_y, row.coordinate_z])
            if kept_points and min(np.linalg.norm(point - other) for other in kept_points) < NMS_A:
                continue
            kept_points.append(point)
            kept_rows.append(row)
        rows.extend(row._asdict() for row in kept_rows)
    return pd.DataFrame(rows)


def formal_predictions(frame: pd.DataFrame, method: str, score_column: str) -> pd.DataFrame:
    canonical = canonical_nms(frame)
    ranked = (
        canonical.sort_values(
            ["model_id", "input_id", "state", score_column, "native_score", "candidate_id"],
            ascending=[True, True, True, False, False, True],
        )
        .copy()
    )
    ranked["rank"] = ranked.groupby(["model_id", "input_id", "state"]).cumcount() + 1
    return pd.DataFrame({
        "model_id": ranked["model_id"],
        "run_id": method,
        "item_id": ranked["candidate_id"],
        "input_id": ranked["input_id"],
        "state": ranked["state"],
        "prediction_id": method + "|" + ranked["candidate_id"],
        "rank": ranked["rank"].astype(int),
        "native_score": ranked[score_column].astype(float),
        "output_type": "coordinate",
        "coordinate_x": ranked["coordinate_x"].astype(float),
        "coordinate_y": ranked["coordinate_y"].astype(float),
        "coordinate_z": ranked["coordinate_z"].astype(float),
        "predicted_residue_positions_json": "[]",
        "predicted_metal_label": "ZN",
        "metadata_json": ranked["source_kind"].map(lambda value: json.dumps({"source_kind": value})),
    })
