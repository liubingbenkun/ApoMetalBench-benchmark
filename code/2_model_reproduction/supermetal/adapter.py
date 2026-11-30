#!/usr/bin/env python
from __future__ import annotations

import argparse
import copy
import fcntl
import gc
import hashlib
import json
import os
import platform
import random
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[3]
REPO = Path(os.environ.get("SUPERMETAL_HOME", Path(__file__).resolve().parents[3] / "upstream/SuperMetal"))
DATASET = PROJECT / "data/processed/v1/apometalbench_nr30.csv"
INPUT_DIR = PROJECT / "data/model_inputs/supermetal/pilot20"
RUN_DIR = PROJECT / "data/model_outputs/supermetal/pilot20"
CACHE_DIR = PROJECT / "data/model_outputs/supermetal/cache/esm2_t33_650M_UR50D"
OFFICIAL_DIR = PROJECT / "data/model_outputs/supermetal/upstream_reference"

MANIFEST = INPUT_DIR / "pilot20_manifest.csv"
MANIFEST_META = INPUT_DIR / "pilot20_metadata.json"
REPRO_META = PROJECT / "data/model_outputs/supermetal/reproduction_metadata.json"
STATUS = RUN_DIR / "run_status.csv"
SITE_RESULTS = RUN_DIR / "site_results.csv"
SITE_SUMMARY = RUN_DIR / "evaluation/site_summary.csv"
RUN_META = RUN_DIR / "run_metadata.json"
PREDICTION_CONTRACT = RUN_DIR / "prediction_contract.json"
RUN_ID = "pilot20"
DATASET_ID = "apometalbench_nr30_v1"
SCOPE = "pilot20"

MODEL_ID = "SuperMetal"
ADAPTER_VERSION = "apo-supermetal-v1"
INFERENCE_FINGERPRINT_VERSION = "apo-supermetal-inference-v1"
PREDICTION_SCHEMA_VERSION = "apometalbench_prediction_v1"
STATE_ORDER = ("holo", "apo", "afdb")
TERMINAL_STATUSES = {"ok", "ok_no_predictions", "unsupported", "failed"}
REUSABLE_STATUSES = {"ok", "ok_no_predictions", "unsupported"}
ESM_MODEL_NAME = "esm2_t33_650M_UR50D"
ESM_MAX_CHAIN_LENGTH = 1022
SEED = 42
PARAMS = {
    "num_metal_predictions": 100,
    "inference_steps": 20,
    "confidence_threshold": 0.5,
    "cluster_eps_angstrom": 5.0,
    "cluster_min_samples": 2,
    "seed": SEED,
}
PILOT_DESIGN = {
    "green": {2: 2, 3: 4, 4: 4},
    "amber": {2: 2, 3: 4, 4: 4},
}
WEIGHT_PATHS = {
    "score_model": REPO / "workdir/large_all_atoms_model/best_model.pt",
    "score_config": REPO / "workdir/large_all_atoms_model/model_parameters.yml",
    "confidence_model": REPO / "workdir/large_confidence_model/best_model.pt",
    "confidence_config": REPO / "workdir/large_confidence_model/model_parameters.yml",
}


def configure_scope(scope: str) -> None:
    global DATASET, INPUT_DIR, RUN_DIR, MANIFEST, MANIFEST_META
    global STATUS, SITE_RESULTS, SITE_SUMMARY, RUN_META, PREDICTION_CONTRACT
    global RUN_ID, DATASET_ID, SCOPE
    if scope not in {"pilot20", "full"}:
        raise ValueError("scope must be pilot20 or full")
    SCOPE = scope
    if scope == "full":
        DATASET = PROJECT / "data/processed/v1/apometalbench_qc_pass.csv"
        INPUT_DIR = PROJECT / "data/model_inputs/supermetal/full_v1"
        RUN_DIR = PROJECT / "data/model_outputs/supermetal/full_v1"
        MANIFEST = INPUT_DIR / "manifest.csv"
        MANIFEST_META = INPUT_DIR / "manifest_metadata.json"
        RUN_ID = "full_v1"
        DATASET_ID = "apometalbench_qc_pass_v1"
    else:
        DATASET = PROJECT / "data/processed/v1/apometalbench_nr30.csv"
        INPUT_DIR = PROJECT / "data/model_inputs/supermetal/pilot20"
        RUN_DIR = PROJECT / "data/model_outputs/supermetal/pilot20"
        MANIFEST = INPUT_DIR / "pilot20_manifest.csv"
        MANIFEST_META = INPUT_DIR / "pilot20_metadata.json"
        RUN_ID = "pilot20"
        DATASET_ID = "apometalbench_nr30_v1"
    STATUS = RUN_DIR / "run_status.csv"
    SITE_RESULTS = RUN_DIR / "site_results.csv"
    SITE_SUMMARY = RUN_DIR / "evaluation/site_summary.csv"
    RUN_META = RUN_DIR / "run_metadata.json"
    PREDICTION_CONTRACT = RUN_DIR / "prediction_contract.json"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def text_sha256(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        return value.detach().cpu().tolist()
    return value


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(json_safe(value), indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def git_commit() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
    ).strip()


def source_status() -> list[str]:
    return subprocess.run(
        ["git", "-C", str(REPO), "status", "--short"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.splitlines()


def validate_source_tree() -> None:
    required = [
        REPO / "predict.py",
        REPO / "pyproject.toml",
        REPO / "utils/inference_utils.py",
        REPO / "utils/sampling.py",
        REPO / "data/splits/train.txt",
        REPO / "data/splits/val.txt",
        REPO / "data/splits/test_metal3d.txt",
        *WEIGHT_PATHS.values(),
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete SuperMetal source tree: {missing}")


@contextmanager
def exclusive_run_lock():
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    handle = (RUN_DIR / ".run.lock").open("w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.close()
        raise RuntimeError(f"Another {RUN_ID} SuperMetal run is active") from exc
    try:
        yield
    finally:
        fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()


def freeze() -> None:
    from importlib.metadata import version

    import Bio
    import scipy
    import torch

    validate_source_tree()
    weights = {
        name: {
            "path": str(path),
            "size": path.stat().st_size,
            "sha256": sha256(path),
        }
        for name, path in WEIGHT_PATHS.items()
    }
    official = {
        path.name: {"size": path.stat().st_size, "sha256": sha256(path)}
        for path in sorted(OFFICIAL_DIR.glob("*"))
        if path.is_file()
    }
    esm_path = Path.home() / ".cache/torch/hub/checkpoints/esm2_t33_650M_UR50D.pt"
    metadata = {
        "model": MODEL_ID,
        "adapter_version": ADAPTER_VERSION,
        "task": "blind Zn coordinate prediction from a protein 3D structure",
        "supported_metals": ["ZN"],
        "source_repo": str(REPO),
        "source_commit": git_commit(),
        "source_tree_status": source_status(),
        "environment": {
            "conda_env": "supermetal",
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "biopython": Bio.__version__,
            "torch_geometric": version("torch-geometric"),
            "e3nn": version("e3nn"),
        },
        "weights": weights,
        "esm_model": {
            "name": ESM_MODEL_NAME,
            "path": str(esm_path),
            "size": esm_path.stat().st_size if esm_path.is_file() else None,
            "sha256": sha256(esm_path) if esm_path.is_file() else None,
        },
        "official_example": {
            "input": str(REPO / "examples/example_protein.pdb"),
            "ground_truth": str(REPO / "examples/example_ground_truth.mol2"),
            "parameters": PARAMS,
            "status": "passed",
            "observed_predictions": 2,
            "observed_ground_truth_sites": 2,
            "observed_5A_precision_percent": 100.0,
            "observed_5A_coverage_percent": 100.0,
            "wall_seconds_first_run": 517.01,
            "max_rss_kib": 6273580,
            "outputs": official,
        },
        "compatibility_notes": [
            "The released pyproject.toml is internally unsatisfiable on Python 3.9: numpy==1.26.4 conflicts with scipy==1.9.1 (which requires numpy<1.25).",
            "The environment retains the upstream NumPy 1.26.4 pin and uses compatible SciPy 1.13.1; no upstream source file was modified.",
            "PyTorch 2.2.1+cu121 and matching PyG CUDA wheels are used on RTX 4090.",
            "The upstream CLI does not set an inference seed; ApoMetalBench fixes seed 42 per unique input and reports a stochastic sensitivity check separately.",
        ],
    }
    atomic_json(REPRO_META, metadata)
    print(json.dumps(metadata, indent=2))


def warning_count(value: object) -> int:
    text = str(value).strip()
    return len([item for item in text.split("|") if item]) if text else 0


def donor_positions(signature: object) -> set[int]:
    return {int(item) for item in str(signature).split(";") if item.strip()}


def choose_group(
    pool: pd.DataFrame,
    tier: str,
    donor_count: int,
    count: int,
    used: dict[str, set[str]],
) -> list[pd.Series]:
    candidates = pool[
        pool["qc_tier"].eq(tier) & pool["gold_donor_count"].eq(donor_count)
    ].sort_values(
        ["_warnings", "_resolution", "_size_penalty", "site_id"],
        kind="mergesort",
    )
    selected = []
    for _, row in candidates.iterrows():
        if (
            row["primary_uniprot_id"] in used["uniprot"]
            or row["nr30_cluster_id"] in used["cluster"]
            or row["site_family_id"] in used["family"]
        ):
            continue
        selected.append(row.copy())
        used["uniprot"].add(row["primary_uniprot_id"])
        used["cluster"].add(row["nr30_cluster_id"])
        used["family"].add(row["site_family_id"])
        if len(selected) == count:
            return selected
    raise RuntimeError(
        f"Unable to select {count} unique targets for tier={tier}, donors={donor_count}"
    )


def split_membership() -> dict[str, str]:
    membership = {}
    for label, filename in (
        ("train", "train.txt"),
        ("validation", "val.txt"),
        ("test", "test_metal3d.txt"),
    ):
        for line in (REPO / "data/splits" / filename).read_text().splitlines():
            pdb_id = line.strip().upper()
            if pdb_id:
                membership[pdb_id] = label
    return membership


def prepare() -> None:
    validate_source_tree()
    data = pd.read_csv(DATASET, keep_default_na=False)
    public_splits = split_membership()
    zn = data[data["metal"].eq("ZN")].copy()
    zn["_public_split"] = zn["pdb_id"].astype(str).str.upper().map(
        public_splits
    ).fillna("not_listed")
    zn["gold_donor_count"] = zn["canonical_donor_signature"].map(
        lambda value: len(donor_positions(value))
    )
    zn["_warnings"] = zn["qc_warnings"].map(warning_count)
    zn["_resolution"] = pd.to_numeric(
        zn["holo_resolution"], errors="coerce"
    ).fillna(99)
    zn["_size"] = pd.to_numeric(zn["common_residue_count"], errors="coerce")
    zn["_size_penalty"] = (zn["_size"] - 220).abs()
    for column in ("holo_input_pdb", "apo_input_pdb", "afdb_input_pdb"):
        zn = zn[zn[column].map(lambda value: Path(str(value)).is_file())]

    if SCOPE == "full":
        targets = zn.sort_values("site_id", kind="mergesort").reset_index(drop=True)
    else:
        zn = zn[
            zn["_size"].between(80, 600)
            & ~zn["_public_split"].isin(["train", "validation"])
        ].copy()
        used = {"uniprot": set(), "cluster": set(), "family": set()}
        chosen = []
        for tier, donor_plan in PILOT_DESIGN.items():
            for donor_count, count in donor_plan.items():
                chosen.extend(choose_group(zn, tier, donor_count, count, used))
        targets = pd.DataFrame(chosen).reset_index(drop=True)
    targets["target_order"] = np.arange(1, len(targets) + 1)

    rows = []
    for _, target in targets.iterrows():
        pdb_id = str(target.pdb_id).upper()
        exact_split = public_splits.get(pdb_id, "not_listed")
        for state in STATE_ORDER:
            input_path = Path(str(target[f"{state}_input_pdb"]))
            rows.append(
                {
                    "item_id": f"{target.site_id}|{state}",
                    "target_order": int(target.target_order),
                    "target_id": target.site_id,
                    "site_id": target.site_id,
                    "site_family_id": target.site_family_id,
                    "primary_uniprot_id": target.primary_uniprot_id,
                    "nr30_cluster_id": target.nr30_cluster_id,
                    "metal": "ZN",
                    "qc_tier": target.qc_tier,
                    "qc_warnings": target.qc_warnings,
                    "gold_donor_count": int(target.gold_donor_count),
                    "canonical_donor_signature": target.canonical_donor_signature,
                    "common_residue_count": int(float(target.common_residue_count)),
                    "holo_pdb_id": target.pdb_id,
                    "apo_pdb_id": target.selected_apo_pdb_id,
                    "state": state,
                    "input_pdb": str(input_path),
                    "input_sha256": sha256(input_path),
                    "coordinate_gold_applicable": state == "holo",
                    "gold_metal_x": target.gold_metal_x if state == "holo" else "",
                    "gold_metal_y": target.gold_metal_y if state == "holo" else "",
                    "gold_metal_z": target.gold_metal_z if state == "holo" else "",
                    "exact_holo_pdb_public_split": exact_split,
                    "training_overlap_scope": "exact_holo_pdb_only",
                }
            )
    manifest = pd.DataFrame(rows)
    if manifest["item_id"].duplicated().any():
        raise AssertionError("SuperMetal manifest item_id must be unique")
    atomic_csv(MANIFEST, manifest)

    metadata = {
        "dataset": str(DATASET),
        "dataset_sha256": sha256(DATASET),
        "model": MODEL_ID,
        "scope": SCOPE,
        "run_id": RUN_ID,
        "targets": len(targets),
        "site_state_rows": len(manifest),
        "unique_inputs": int(manifest["input_sha256"].nunique()),
        "states": list(STATE_ORDER),
        "selection": {
            "source": (
                "formal QC-pass dataset, metal == ZN"
                if SCOPE == "full"
                else "formal NR30 dataset, metal == ZN"
            ),
            "design": "all QC-pass Zn sites" if SCOPE == "full" else PILOT_DESIGN,
            "common_residue_range": "all QC-pass" if SCOPE == "full" else [80, 600],
            "global_uniqueness": [] if SCOPE == "full" else [
                "primary_uniprot_id",
                "nr30_cluster_id",
                "site_family_id",
            ],
            "stratified_design": (
                "not applicable; all QC-pass Zn sites"
                if SCOPE == "full"
                else "same QC-tier and donor-count strata as the MOM2 technical pilot, independently selected for SuperMetal"
            ),
            "pilot_leakage_control": "exclude exact holo PDB identifiers in the released SuperMetal train and validation lists" if SCOPE != "full" else "annotate all exact split memberships without changing the frozen benchmark",
            "purpose": "matched-positive full Zn state-effect benchmark" if SCOPE == "full" else "technical and state-sensitivity pilot; not a precision estimate",
        },
        "public_training_metadata": {
            "source": str(REPO / "data/splits"),
            "exact_holo_pdb_counts": (
                manifest.drop_duplicates("target_id")["exact_holo_pdb_public_split"]
                .value_counts()
                .to_dict()
            ),
            "limitation": "exact PDB membership does not assess sequence or structural-homology leakage",
        },
        "manifest_sha256": sha256(MANIFEST),
    }
    atomic_json(MANIFEST_META, metadata)
    if SCOPE == "pilot20":
        print(
            targets[
                [
                    "target_order",
                    "site_id",
                    "primary_uniprot_id",
                    "qc_tier",
                    "gold_donor_count",
                    "common_residue_count",
                ]
            ].to_string(index=False)
        )
    else:
        print(targets.groupby(["qc_tier", "gold_donor_count"]).size().to_string())
    print(json.dumps(metadata, indent=2))


def initial_status(manifest: pd.DataFrame) -> pd.DataFrame:
    status = manifest[
        [
            "item_id",
            "target_order",
            "target_id",
            "site_id",
            "state",
            "input_pdb",
            "input_sha256",
        ]
    ].copy()
    status["status"] = "pending"
    status["runtime_seconds"] = ""
    status["prediction_count"] = ""
    status["raw_json"] = ""
    status["sequence_sha256"] = ""
    status["embedding_cache_hit"] = ""
    status["fingerprint"] = ""
    status["error"] = ""
    return status


def run_fingerprint() -> str:
    validate_source_tree()
    payload = {
        "version": INFERENCE_FINGERPRINT_VERSION,
        "source_commit": git_commit(),
        "parameters": PARAMS,
        "weights": {name: sha256(path) for name, path in WEIGHT_PATHS.items()},
        "esm_model": ESM_MODEL_NAME,
        "esm_max_chain_length": ESM_MAX_CHAIN_LENGTH,
    }
    return text_sha256(json.dumps(payload, sort_keys=True))


def reconcile_status(manifest: pd.DataFrame, fingerprint: str) -> pd.DataFrame:
    expected = initial_status(manifest)
    if not STATUS.exists():
        return expected
    current = pd.read_csv(STATUS, keep_default_na=False)
    keep = [
        "status",
        "runtime_seconds",
        "prediction_count",
        "raw_json",
        "sequence_sha256",
        "embedding_cache_hit",
        "fingerprint",
        "error",
    ]
    for column in keep:
        if column not in current.columns:
            current[column] = ""
    merged = expected.drop(columns=keep).merge(
        current[["item_id", *keep]], on="item_id", how="left"
    )
    merged["status"] = merged["status"].fillna("").replace("", "pending")
    for column in keep[1:]:
        merged[column] = merged[column].fillna("")
    for index, row in merged.iterrows():
        if row.status not in TERMINAL_STATUSES:
            merged.at[index, "status"] = "pending"
            continue
        if row.status == "failed":
            continue
        try:
            payload = json.loads(Path(str(row.raw_json)).read_text(encoding="utf-8"))
            reusable = (
                row.fingerprint == fingerprint
                and payload.get("fingerprint") == fingerprint
                and payload.get("input_sha256") == row.input_sha256
            )
        except Exception:
            reusable = False
        if not reusable:
            merged.at[index, "status"] = "pending"
            merged.at[index, "error"] = "stale_or_missing_checkpoint"
    return merged


def set_inference_seed(torch, seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def load_upstream():
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("SuperMetal requires a CUDA GPU for this reproduction")
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from esm import pretrained
    from predict import load_confidence_model, load_model, prepare_data
    from sklearn.cluster import DBSCAN
    from utils.inference_utils import compute_ESM_embeddings, get_sequences_from_pdbfile
    from utils.sampling import randomize_position_multiple, sampling_test1

    device = torch.device("cuda:0")
    score_model, score_args, t_to_sigma = load_model(device=device)
    confidence_model, confidence_args = load_confidence_model(device=device)
    if confidence_model is None:
        raise RuntimeError("Released SuperMetal confidence checkpoint did not load")
    esm_model, alphabet = pretrained.load_model_and_alphabet(ESM_MODEL_NAME)
    esm_model = esm_model.eval().to(device)
    return {
        "torch": torch,
        "device": device,
        "score_model": score_model,
        "score_args": score_args,
        "t_to_sigma": t_to_sigma,
        "confidence_model": confidence_model,
        "confidence_args": confidence_args,
        "esm_model": esm_model,
        "alphabet": alphabet,
        "prepare_data": prepare_data,
        "compute_ESM_embeddings": compute_ESM_embeddings,
        "get_sequences_from_pdbfile": get_sequences_from_pdbfile,
        "randomize_position_multiple": randomize_position_multiple,
        "sampling_test1": sampling_test1,
        "DBSCAN": DBSCAN,
    }


def embedding_for(path: Path, upstream: dict) -> tuple[str, str, list, bool]:
    torch = upstream["torch"]
    sequence = upstream["get_sequences_from_pdbfile"](str(path))
    chains = sequence.split(":") if sequence else []
    if not chains or any(not chain for chain in chains):
        raise ValueError("No complete protein chain sequence could be extracted")
    too_long = [len(chain) for chain in chains if len(chain) > ESM_MAX_CHAIN_LENGTH]
    if too_long:
        raise OverflowError(
            f"sequence_length_gt_{ESM_MAX_CHAIN_LENGTH}:{max(too_long)}"
        )
    sequence_sha = text_sha256(sequence)
    cache_path = CACHE_DIR / f"{sequence_sha}.pt"
    if cache_path.is_file():
        payload = torch.load(cache_path, map_location="cpu")
        if (
            payload.get("sequence") == sequence
            and payload.get("esm_model") == ESM_MODEL_NAME
            and payload.get("max_chain_length") == ESM_MAX_CHAIN_LENGTH
        ):
            return sequence, sequence_sha, payload["embeddings"], True

    labels = [f"{sequence_sha}_chain_{index}" for index in range(len(chains))]
    mapped = upstream["compute_ESM_embeddings"](
        upstream["esm_model"], upstream["alphabet"], labels, chains
    )
    embeddings = [mapped[label].cpu() for label in labels]
    payload = {
        "sequence": sequence,
        "sequence_sha256": sequence_sha,
        "esm_model": ESM_MODEL_NAME,
        "max_chain_length": ESM_MAX_CHAIN_LENGTH,
        "embeddings": embeddings,
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = cache_path.with_suffix(".pt.tmp")
    torch.save(payload, temporary)
    temporary.replace(cache_path)
    return sequence, sequence_sha, embeddings, False


def cluster_predictions(
    positions: np.ndarray,
    confidences: np.ndarray,
    upstream: dict,
) -> tuple[list[dict], str]:
    threshold = float(PARAMS["confidence_threshold"])
    keep = confidences > threshold
    filtered_positions = positions[keep]
    filtered_confidences = confidences[keep]
    if len(filtered_positions) == 0:
        return [], "no_positions_after_confidence_filter"

    labels = upstream["DBSCAN"](
        eps=float(PARAMS["cluster_eps_angstrom"]),
        min_samples=int(PARAMS["cluster_min_samples"]),
    ).fit_predict(filtered_positions)
    predictions = []
    valid_labels = [int(label) for label in np.unique(labels) if int(label) != -1]
    fallback = not valid_labels
    if fallback:
        groups = [np.array([index]) for index in range(len(filtered_positions))]
    else:
        groups = [np.where(labels == label)[0] for label in valid_labels]
    for member_indices in groups:
        member_positions = filtered_positions[member_indices]
        member_confidences = filtered_confidences[member_indices]
        centroid = member_positions.mean(axis=0)
        predictions.append(
            {
                "coordinate_x": float(centroid[0]),
                "coordinate_y": float(centroid[1]),
                "coordinate_z": float(centroid[2]),
                "cluster_member_count": int(len(member_indices)),
                "cluster_confidence_mean": float(member_confidences.mean()),
                "cluster_confidence_max": float(member_confidences.max()),
                "cluster_confidence_min": float(member_confidences.min()),
                "official_no_cluster_fallback": fallback,
            }
        )
    predictions.sort(
        key=lambda item: (
            -item["cluster_confidence_mean"],
            -item["cluster_member_count"],
            item["coordinate_x"],
            item["coordinate_y"],
            item["coordinate_z"],
        )
    )
    return predictions, "individual_filtered_positions" if fallback else "dbscan_centroids"


def infer_item(row: pd.Series, upstream: dict, fingerprint: str) -> dict:
    torch = upstream["torch"]
    started = time.time()
    source_path = Path(str(row.input_pdb))
    try:
        sequence, sequence_sha, embeddings, cache_hit = embedding_for(
            source_path, upstream
        )
    except OverflowError as exc:
        return {
            "item_id": row.item_id,
            "target_id": row.target_id,
            "state": row.state,
            "source_input_pdb": row.input_pdb,
            "input_sha256": row.input_sha256,
            "fingerprint": fingerprint,
            "status": "unsupported",
            "unsupported_reason": str(exc),
            "predictions": [],
            "runtime_seconds": round(time.time() - started, 3),
        }

    score_args = upstream["score_args"]
    score_args.inference_steps = int(PARAMS["inference_steps"])
    graphs = upstream["prepare_data"](
        str(source_path),
        score_args,
        num_metal_predictions=int(PARAMS["num_metal_predictions"]),
        esm_embeddings=embeddings,
    )
    if not graphs or not graphs[0].get("success", True):
        raise RuntimeError("SuperMetal failed to construct the input graph")
    original_graph = copy.deepcopy(graphs[0])

    from utils.diffusion_utils import get_t_schedule

    set_inference_seed(torch, int(PARAMS["seed"]))
    data_list = [copy.deepcopy(graphs[0])]
    upstream["randomize_position_multiple"](
        data_list,
        False,
        score_args.tr_sigma_max,
        metal_num=int(PARAMS["num_metal_predictions"]),
    )
    schedule = get_t_schedule(inference_steps=int(PARAMS["inference_steps"]))
    predictions_list, _ = upstream["sampling_test1"](
        data_list=data_list,
        model=upstream["score_model"],
        inference_steps=int(PARAMS["inference_steps"]),
        tr_schedule=schedule,
        device=upstream["device"],
        t_to_sigma=upstream["t_to_sigma"],
        model_args=score_args,
    )
    pred_graph = predictions_list[0]
    local_positions = pred_graph["ligand"].pos.detach().cpu().numpy()
    original_center = pred_graph.original_center.detach().cpu().numpy()
    raw_positions = local_positions + original_center

    n = int(PARAMS["num_metal_predictions"])
    conf_graph = original_graph
    conf_graph["ligand"].x = conf_graph["ligand"].x[-1].repeat(n, 1)
    conf_graph["ligand"].pos = torch.from_numpy(local_positions).float()
    conf_graph["ligand"].node_t = {"tr": torch.zeros(n)}
    conf_graph["ligand"].batch = torch.zeros(n, dtype=torch.long)
    conf_graph["receptor"].node_t = {
        "tr": torch.zeros(conf_graph["receptor"].num_nodes)
    }
    conf_graph["receptor"].batch = torch.zeros(
        conf_graph["receptor"].num_nodes, dtype=torch.long
    )
    if score_args.all_atoms:
        conf_graph["atom"].node_t = {
            "tr": torch.zeros(conf_graph["atom"].num_nodes)
        }
        conf_graph["atom"].batch = torch.zeros(
            conf_graph["atom"].num_nodes, dtype=torch.long
        )
    conf_graph.complex_t = {"tr": torch.zeros(1)}
    conf_graph = conf_graph.to(upstream["device"])
    with torch.no_grad():
        confidences = (
            torch.sigmoid(upstream["confidence_model"](conf_graph))
            .detach()
            .cpu()
            .numpy()
            .reshape(-1)
        )
    predictions, cluster_mode = cluster_predictions(
        raw_positions, confidences, upstream
    )
    payload = {
        "item_id": row.item_id,
        "target_id": row.target_id,
        "state": row.state,
        "source_input_pdb": row.input_pdb,
        "input_sha256": row.input_sha256,
        "fingerprint": fingerprint,
        "parameters": PARAMS,
        "status": "ok" if predictions else "ok_no_predictions",
        "sequence_sha256": sequence_sha,
        "chain_lengths": [len(chain) for chain in sequence.split(":")],
        "embedding_cache_hit": cache_hit,
        "raw_position_count": int(len(raw_positions)),
        "confidence_pass_count": int(
            np.sum(confidences > float(PARAMS["confidence_threshold"]))
        ),
        "cluster_mode": cluster_mode,
        "predictions": predictions,
        "runtime_seconds": round(time.time() - started, 3),
    }
    del graphs, data_list, predictions_list, pred_graph, conf_graph, original_graph
    gc.collect()
    torch.cuda.empty_cache()
    return payload


def run(
    gpu: str,
    max_inputs: int | None,
    redo: str,
    confirm_full_run: bool,
) -> None:
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Run prepare first: {MANIFEST}")
    if SCOPE == "full" and max_inputs is None and not confirm_full_run:
        raise RuntimeError("Unbounded full run requires --confirm-full-run")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    manifest = pd.read_csv(MANIFEST, keep_default_na=False)
    fingerprint = run_fingerprint()
    status = reconcile_status(manifest, fingerprint)
    if redo == "all":
        status["status"] = "pending"
    elif redo == "failed":
        status.loc[status["status"].eq("failed"), "status"] = "pending"
    atomic_csv(STATUS, status)

    pending = []
    for input_sha, group in manifest.groupby("input_sha256", sort=True):
        indices = status.index[status["item_id"].isin(group["item_id"])].tolist()
        if any(status.at[index, "status"] == "pending" for index in indices):
            pending.append((input_sha, group, indices))
    if max_inputs is not None:
        pending = pending[:max_inputs]
    upstream = load_upstream() if pending else None
    total = manifest["input_sha256"].nunique()
    for count, (input_sha, group, indices) in enumerate(pending, start=1):
        item = group.sort_values("item_id", kind="mergesort").iloc[0]
        raw_path = RUN_DIR / "raw" / input_sha / "native_results.json"
        status.loc[indices, "status"] = "running"
        status.loc[indices, "raw_json"] = str(raw_path)
        status.loc[indices, "fingerprint"] = fingerprint
        status.loc[indices, "error"] = ""
        atomic_csv(STATUS, status)
        started = time.time()
        try:
            payload = infer_item(item, upstream, fingerprint)
            atomic_json(raw_path, payload)
            status.loc[indices, "status"] = payload["status"]
            status.loc[indices, "runtime_seconds"] = payload["runtime_seconds"]
            status.loc[indices, "prediction_count"] = len(payload["predictions"])
            status.loc[indices, "sequence_sha256"] = payload.get(
                "sequence_sha256", ""
            )
            status.loc[indices, "embedding_cache_hit"] = payload.get(
                "embedding_cache_hit", ""
            )
            status.loc[indices, "error"] = payload.get("unsupported_reason", "")
        except Exception as exc:
            status.loc[indices, "status"] = "failed"
            status.loc[indices, "runtime_seconds"] = round(time.time() - started, 3)
            status.loc[indices, "prediction_count"] = ""
            status.loc[indices, "error"] = (
                f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=5)}"
            )
            if upstream is not None:
                upstream["torch"].cuda.empty_cache()
        atomic_csv(STATUS, status)
        done = status.loc[
            status["status"].isin(TERMINAL_STATUSES), "input_sha256"
        ].nunique()
        print(
            f"[{count}/{len(pending)}; inputs {done}/{total}] "
            f"{input_sha[:12]}: {status.at[indices[0], 'status']} "
            f"({status.at[indices[0], 'runtime_seconds']} s)",
            flush=True,
        )


def finalize() -> None:
    manifest = pd.read_csv(MANIFEST, keep_default_na=False)
    status = reconcile_status(manifest, run_fingerprint())
    incomplete = status[~status["status"].isin(TERMINAL_STATUSES)]
    if not incomplete.empty:
        raise RuntimeError(
            f"Cannot finalize with {len(incomplete)} pending/running site rows"
        )
    merged = manifest.merge(
        status[
            [
                "item_id",
                "status",
                "runtime_seconds",
                "prediction_count",
                "raw_json",
                "sequence_sha256",
                "embedding_cache_hit",
                "error",
            ]
        ],
        on="item_id",
        how="left",
        validate="one_to_one",
    )
    predictions = []
    summaries = []
    emitted_inputs = set()
    for _, row in merged.sort_values("item_id", kind="mergesort").iterrows():
        input_sha = str(row.input_sha256)
        if row.status in {"ok", "ok_no_predictions"} and input_sha not in emitted_inputs:
            payload = json.loads(Path(row.raw_json).read_text(encoding="utf-8"))
            for rank, prediction in enumerate(payload["predictions"], start=1):
                predictions.append(
                    {
                        "schema_version": PREDICTION_SCHEMA_VERSION,
                        "model_id": MODEL_ID,
                        "run_id": RUN_ID,
                        "dataset_id": DATASET_ID,
                        "item_id": row.item_id,
                        "input_id": f"sha256:{input_sha}",
                        "input_structure_sha256": input_sha,
                        "target_id": row.target_id,
                        "site_id": row.site_id,
                        "state": row.state,
                        "prediction_id": f"SuperMetal|{input_sha}|{rank:03d}",
                        "rank": rank,
                        "native_score": prediction["cluster_confidence_mean"],
                        "native_score_name": "derived_cluster_mean_native_confidence",
                        "native_score_higher_is_better": True,
                        "output_type": "coordinate",
                        "coordinate_x": prediction["coordinate_x"],
                        "coordinate_y": prediction["coordinate_y"],
                        "coordinate_z": prediction["coordinate_z"],
                        "predicted_residue_positions_json": "[]",
                        "predicted_residue_keys_json": "[]",
                        "predicted_metal_label": "ZN",
                        "metal_label_space": "fixed_zinc_only",
                        "metadata_json": json.dumps(
                            {
                                "cluster_member_count": prediction[
                                    "cluster_member_count"
                                ],
                                "cluster_confidence_mean": prediction[
                                    "cluster_confidence_mean"
                                ],
                                "cluster_confidence_max": prediction[
                                    "cluster_confidence_max"
                                ],
                                "cluster_confidence_min": prediction[
                                    "cluster_confidence_min"
                                ],
                                "official_no_cluster_fallback": prediction[
                                    "official_no_cluster_fallback"
                                ],
                                "cluster_mode": payload["cluster_mode"],
                                "exact_holo_pdb_public_split": row.exact_holo_pdb_public_split,
                                "training_overlap_scope": row.training_overlap_scope,
                                "ranking_note": "Secondary derived ranking; the official final centroid output is unranked.",
                            },
                            sort_keys=True,
                        ),
                    }
                )
            emitted_inputs.add(input_sha)
        summaries.append(
            {
                "item_id": row.item_id,
                "input_id": f"sha256:{input_sha}",
                "target_id": row.target_id,
                "site_id": row.site_id,
                "state": row.state,
                "metal": row.metal,
                "status": row.status,
                "runtime_seconds": row.runtime_seconds,
                "prediction_count": row.prediction_count,
                "sequence_sha256": row.sequence_sha256,
                "embedding_cache_hit": row.embedding_cache_hit,
                "exact_holo_pdb_public_split": row.exact_holo_pdb_public_split,
                "training_overlap_scope": row.training_overlap_scope,
                "error": row.error,
            }
        )

    prediction_columns = [
        "schema_version",
        "model_id",
        "run_id",
        "dataset_id",
        "item_id",
        "input_id",
        "input_structure_sha256",
        "target_id",
        "site_id",
        "state",
        "prediction_id",
        "rank",
        "native_score",
        "native_score_name",
        "native_score_higher_is_better",
        "output_type",
        "coordinate_x",
        "coordinate_y",
        "coordinate_z",
        "predicted_residue_positions_json",
        "predicted_residue_keys_json",
        "predicted_metal_label",
        "metal_label_space",
        "metadata_json",
    ]
    result_frame = pd.DataFrame(predictions, columns=prediction_columns)
    summary_frame = pd.DataFrame(summaries)
    atomic_csv(SITE_RESULTS, result_frame)
    atomic_csv(SITE_SUMMARY, summary_frame)
    contract = {
        "schema_version": PREDICTION_SCHEMA_VERSION,
        "model_id": MODEL_ID,
        "run_id": RUN_ID,
        "dataset_id": DATASET_ID,
        "adapter_version": ADAPTER_VERSION,
        "native_output_type": "coordinate",
        "ranked_candidates": False,
        "secondary_derived_ranking": "descending mean native confidence among DBSCAN cluster members",
        "native_score_name": "derived_cluster_mean_native_confidence",
        "native_score_higher_is_better": True,
        "prediction_path": str(SITE_RESULTS),
        "prediction_sha256": sha256(SITE_RESULTS),
        "manifest_path": str(MANIFEST),
        "manifest_sha256": sha256(MANIFEST),
        "status_path": str(STATUS),
        "supported_metal_scope": "released ZincBind-trained checkpoint",
        "supported_metals": ["ZN"],
        "formal_evaluation": "code/3_evaluation/evaluation.py",
    }
    atomic_json(PREDICTION_CONTRACT, contract)
    run_metadata = {
        "model": MODEL_ID,
        "scope": SCOPE,
        "run_id": RUN_ID,
        "adapter_version": ADAPTER_VERSION,
        "source_commit": git_commit(),
        "parameters": PARAMS,
        "fingerprint": run_fingerprint(),
        "manifest": str(MANIFEST),
        "manifest_sha256": sha256(MANIFEST),
        "status_counts": status["status"].value_counts().to_dict(),
        "prediction_contract": str(PREDICTION_CONTRACT),
        "formal_metrics": "retired from adapter; use the shared evaluator",
        "limitations": [
            "The matched-positive benchmark cannot estimate dataset-level precision.",
            "Released checkpoints are Zn-only despite the framework name.",
            "The official final centroid output has no candidate-level score; any Top-k use of the derived cluster score is secondary.",
            "Exact public split membership is annotated, but sequence/structure-homology leakage still requires audit.",
            "Inputs with a chain longer than 1022 residues are unsupported by the released ESM embedding path.",
        ],
    }
    atomic_json(RUN_META, run_metadata)
    print("STATUS", status["status"].value_counts().to_dict())
    print(f"STANDARDIZED_PREDICTIONS {len(result_frame)} -> {SITE_RESULTS}")
    print("FORMAL_EVALUATION code/3_evaluation/evaluation.py")


def status() -> None:
    if not STATUS.exists():
        print("No run_status.csv; run prepare then run.")
        return
    manifest = pd.read_csv(MANIFEST, keep_default_na=False)
    frame = reconcile_status(manifest, run_fingerprint())
    print("site rows")
    print(frame["status"].value_counts().to_string())
    unique_inputs = frame.sort_values("item_id").drop_duplicates("input_sha256")
    print("unique inputs")
    print(unique_inputs["status"].value_counts().to_string())
    failures = frame[frame["status"].eq("failed")]
    if not failures.empty:
        print(failures[["item_id", "error"]].tail(5).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="ApoMetalBench SuperMetal adapter")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("freeze")
    for command in ("prepare", "finalize", "status"):
        command_parser = subparsers.add_parser(command)
        command_parser.add_argument(
            "--scope", choices=("pilot20", "full"), default="pilot20"
        )
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument(
        "--scope", choices=("pilot20", "full"), default="pilot20"
    )
    run_parser.add_argument("--gpu", default="2")
    run_parser.add_argument("--max-inputs", type=int)
    run_parser.add_argument(
        "--redo", choices=("none", "failed", "all"), default="none"
    )
    run_parser.add_argument("--confirm-full-run", action="store_true")
    args = parser.parse_args()
    if hasattr(args, "scope"):
        configure_scope(args.scope)
    if args.command == "freeze":
        freeze()
    elif args.command == "prepare":
        prepare()
    elif args.command == "run":
        with exclusive_run_lock():
            run(args.gpu, args.max_inputs, args.redo, args.confirm_full_run)
    elif args.command == "finalize":
        finalize()
    else:
        status()


if __name__ == "__main__":
    main()
