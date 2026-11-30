#!/usr/bin/env python
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import re
import signal
import subprocess
import threading
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from contextlib import contextmanager

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[3]
REPO = Path(os.environ.get("ALLMETAL3D_HOME", Path(__file__).resolve().parents[3] / "upstream/allmetal3d"))
DATASET = PROJECT / "data/processed/v1/apometalbench_nr30.csv"
INPUT_DIR = PROJECT / "data/model_inputs/allmetal3d/pilot20"
RUN_DIR = PROJECT / "data/model_outputs/allmetal3d/pilot20"
OFFICIAL_DIR = PROJECT / "data/model_outputs/allmetal3d/official_3zvz"
WEIGHT_DIR = Path.home() / ".local/share/allmetal3d/weights"

MANIFEST = INPUT_DIR / "pilot20_manifest.csv"
PILOT_META = INPUT_DIR / "pilot20_metadata.json"
RUN_META = RUN_DIR / "run_metadata.json"
STATUS = RUN_DIR / "run_status.csv"
SITE_RESULTS = RUN_DIR / "site_results.csv"
SITE_SUMMARY = RUN_DIR / "evaluation/site_summary.csv"
PREDICTION_CONTRACT = RUN_DIR / "prediction_contract.json"
RUN_ID = "pilot20"
DATASET_ID = "apometalbench_nr30_v1"
SCOPE = "pilot20"

# Formal benchmark metrics are intentionally not calculated in this adapter.
# The adapter exports native predictions only; code/3_evaluation/evaluation.py
# owns projection, gold matching, thresholds, Top-k metrics, and state effects.
PREDICTION_SCHEMA_VERSION = "apometalbench_prediction_v1"
ADAPTER_VERSION = "apo-allmetal3d-v5"
INFERENCE_FINGERPRINT_VERSION = "apo-allmetal3d-inference-v2"
GIB = 1024 ** 3
DEFAULT_CPU_WORKERS = 4
DEFAULT_MAX_USER_MEMORY_GIB = 56.0
RESOURCE_POLL_SECONDS = 5.0

CLASS_ORDER = ["Alkali", "MG", "CA", "ZN", "NonZNTM"]
STATE_ORDER = ["holo", "apo", "afdb"]
IDENTITY_LABELS = ["Alkali", "MG", "CA", "ZN", "NonZNTM", "NoMetal"]
GEOMETRY_LABELS = [
    "tetrahedron",
    "octahedron",
    "pentagonal bipyramid",
    "square",
    "Irregular",
    "other",
    "NoMetal",
]
METAL_CLASS = {
    "NA": "Alkali",
    "K": "Alkali",
    "MG": "MG",
    "CA": "CA",
    "ZN": "ZN",
    "NI": "NonZNTM",
    "FE": "NonZNTM",
    "MN": "NonZNTM",
    "CU": "NonZNTM",
    "CO": "NonZNTM",
}
PARAMS = {
    "models": "allmetal3d",
    "mode": "fast",
    "threshold_angstrom": 7.0,
    "probability_threshold": 0.25,
    "batch_size": 50,
}


def configure_scope(scope: str) -> None:
    global DATASET, INPUT_DIR, RUN_DIR, MANIFEST, PILOT_META, RUN_META
    global STATUS, SITE_RESULTS, SITE_SUMMARY, PREDICTION_CONTRACT
    global RUN_ID, DATASET_ID, SCOPE
    if scope not in {"pilot20", "full"}:
        raise ValueError("scope must be pilot20 or full")
    SCOPE = scope
    if scope == "full":
        DATASET = PROJECT / "data/processed/v1/apometalbench_qc_pass.csv"
        INPUT_DIR = PROJECT / "data/model_inputs/allmetal3d/full_v1"
        RUN_DIR = PROJECT / "data/model_outputs/allmetal3d/full_v1"
        MANIFEST = INPUT_DIR / "manifest.csv"
        PILOT_META = INPUT_DIR / "manifest_metadata.json"
        RUN_ID = "full_v1"
        DATASET_ID = "apometalbench_qc_pass_v1"
    else:
        DATASET = PROJECT / "data/processed/v1/apometalbench_nr30.csv"
        INPUT_DIR = PROJECT / "data/model_inputs/allmetal3d/pilot20"
        RUN_DIR = PROJECT / "data/model_outputs/allmetal3d/pilot20"
        MANIFEST = INPUT_DIR / "pilot20_manifest.csv"
        PILOT_META = INPUT_DIR / "pilot20_metadata.json"
        RUN_ID = "pilot20"
        DATASET_ID = "apometalbench_nr30_v1"
    RUN_META = RUN_DIR / "run_metadata.json"
    STATUS = RUN_DIR / "run_status.csv"
    SITE_RESULTS = RUN_DIR / "site_results.csv"
    SITE_SUMMARY = RUN_DIR / "evaluation/site_summary.csv"
    PREDICTION_CONTRACT = RUN_DIR / "prediction_contract.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def user_memory_snapshot() -> dict[str, object]:
    root = Path(f"/sys/fs/cgroup/user.slice/user-{os.getuid()}.slice")

    def read_value(name: str) -> int | None:
        path = root / name
        if not path.is_file():
            return None
        value = path.read_text(encoding="utf-8").strip()
        return None if value == "max" else int(value)

    events: dict[str, int] = {}
    event_path = root / "memory.events"
    if event_path.is_file():
        events = {
            key: int(value)
            for key, value in (line.split() for line in event_path.read_text().splitlines())
        }
    stats: dict[str, int] = {}
    stat_path = root / "memory.stat"
    if stat_path.is_file():
        stats = {
            key: int(value)
            for key, value in (line.split() for line in stat_path.read_text().splitlines())
        }
    current = read_value("memory.current")
    inactive_file = stats.get("inactive_file", 0)
    return {
        "cgroup": str(root),
        "current_bytes": current,
        "inactive_file_bytes": inactive_file,
        "working_set_bytes": (
            None if current is None else max(0, current - inactive_file)
        ),
        "peak_bytes": read_value("memory.peak"),
        "high_bytes": read_value("memory.high"),
        "max_bytes": read_value("memory.max"),
        "events": events,
    }


class UserMemoryGuard:
    def __init__(self, limit_gib: float, on_limit=None) -> None:
        if limit_gib <= 0:
            raise ValueError("max user memory must be positive")
        self.limit_bytes = int(limit_gib * GIB)
        self.limit_gib = float(limit_gib)
        self.on_limit = on_limit
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None

    def _record(self, snapshot: dict[str, object], phase: str) -> None:
        atomic_json(
            RUN_DIR / "resource_guard_event.json",
            {
                "adapter_version": ADAPTER_VERSION,
                "run_id": RUN_ID,
                "timestamp": utcnow(),
                "phase": phase,
                "reason": "user_cgroup_working_set_limit_exceeded",
                "measurement": "memory.current - memory.stat:inactive_file",
                "limit_bytes": self.limit_bytes,
                "limit_gib": self.limit_gib,
                "pid": os.getpid(),
                "process_group": os.getpgrp(),
                "session_id": os.getsid(0),
                "memory": snapshot,
            },
        )

    def _stop_run(self) -> None:
        if self.on_limit is not None:
            self.on_limit()
        process_group = os.getpgrp()
        if process_group == os.getsid(0):
            os.killpg(process_group, signal.SIGTERM)
        else:
            os.kill(os.getpid(), signal.SIGTERM)

    def _monitor(self) -> None:
        while not self.stop_event.wait(RESOURCE_POLL_SECONDS):
            snapshot = user_memory_snapshot()
            working_set = snapshot["working_set_bytes"]
            current = snapshot["current_bytes"]
            if working_set is not None and int(working_set) >= self.limit_bytes:
                self._record(snapshot, "runtime")
                print(
                    f"RESOURCE_GUARD_STOP working_set={int(working_set) / GIB:.2f} GiB "
                    f"current={int(current) / GIB:.2f} GiB "
                    f"limit={self.limit_gib:.2f} GiB",
                    flush=True,
                )
                self._stop_run()
                return

    def start(self) -> None:
        snapshot = user_memory_snapshot()
        working_set = snapshot["working_set_bytes"]
        current = snapshot["current_bytes"]
        if working_set is None or current is None:
            raise RuntimeError("Cannot calculate user cgroup working set; refusing guarded run")
        if int(working_set) >= self.limit_bytes:
            self._record(snapshot, "preflight")
            raise RuntimeError(
                f"User cgroup working set is already {int(working_set) / GIB:.2f} GiB, "
                f"above the {self.limit_gib:.2f} GiB run limit"
            )
        print(
            f"RESOURCE_GUARD_ARMED working_set={int(working_set) / GIB:.2f} GiB "
            f"current={int(current) / GIB:.2f} GiB "
            f"limit={self.limit_gib:.2f} GiB poll={RESOURCE_POLL_SECONDS:.1f}s",
            flush=True,
        )
        self.thread = threading.Thread(
            target=self._monitor,
            name="allmetal3d-memory-guard",
            daemon=True,
        )
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=RESOURCE_POLL_SECONDS + 1)


def configure_cpu_runtime(cpu_workers: int) -> int:
    if cpu_workers < 1:
        raise ValueError("cpu-workers must be at least 1")
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[name] = "1"
    os.environ["LOKY_MAX_CPU_COUNT"] = str(cpu_workers)
    import multiprocessing

    detected = multiprocessing.cpu_count()
    bounded = min(cpu_workers, detected)
    multiprocessing.cpu_count = lambda: bounded
    return detected


@contextmanager
def exclusive_run_lock():
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    handle = (RUN_DIR / ".run.lock").open("w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.close()
        raise RuntimeError(f"Another {RUN_ID} AllMetal3D run is active") from exc
    try:
        yield
    finally:
        fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()


def git_commit() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
    ).strip()


def freeze() -> None:
    from importlib.metadata import version

    import torch

    weights = {
        path.name: {"size": path.stat().st_size, "sha256": sha256(path)}
        for path in sorted(WEIGHT_DIR.glob("*.pth"))
    }
    official = {
        path.name: {"size": path.stat().st_size, "sha256": sha256(path)}
        for path in sorted(OFFICIAL_DIR.glob("*"))
        if path.is_file()
    }
    metadata = {
        "model": "AllMetal3D",
        "package_version": version("allmetal3d"),
        "source_repo": str(REPO),
        "source_commit": git_commit(),
        "environment": {
            "conda_env": "allmetal3d",
            "python": os.sys.version.split()[0],
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
            "gradio": version("gradio"),
            "huggingface_hub": version("huggingface-hub"),
            "requests": version("requests"),
        },
        "compatibility_notes": [
            "PyTorch 2.0.1+cu118 replaces the documented legacy PyTorch build for RTX 4090 support.",
            "requests was imported by upstream 0.7.3 but absent from pyproject.toml; installed explicitly.",
            "huggingface-hub was pinned to 0.20.3 because gradio 4.20.0 imports HfFolder, removed in 1.x.",
            "No upstream source file was modified.",
        ],
        "weights": weights,
        "official_example": {
            "input": str(REPO / "docs/3zvz.pdb"),
            "parameters": PARAMS,
            "status": "passed",
            "outputs": official,
            "reference_comparison": "functional_only_no_numeric_reference_shipped",
        },
    }
    atomic_json(PROJECT / "data/model_outputs/allmetal3d/reproduction_metadata.json", metadata)
    print(json.dumps(metadata, indent=2))


def warning_count(value: object) -> int:
    text = str(value).strip()
    return 0 if not text else len([x for x in text.split("|") if x])


def sorted_candidates(frame: pd.DataFrame, tier: str | None = None) -> pd.DataFrame:
    x = frame.copy()
    if tier:
        preferred = x[x["qc_tier"].eq(tier)]
        if not preferred.empty:
            x = preferred
    x["_warnings"] = x["qc_warnings"].map(warning_count)
    x["_resolution"] = pd.to_numeric(x["holo_resolution"], errors="coerce").fillna(99)
    x["_size"] = pd.to_numeric(x["common_residue_count"], errors="coerce").fillna(99999)
    x["_size_penalty"] = (x["_size"] - 220).abs()
    return x.sort_values(
        ["_warnings", "_resolution", "_size_penalty", "site_id"], kind="mergesort"
    )


def choose_one(
    pool: pd.DataFrame,
    used: dict[str, set[str]],
    metal: str | None,
    tier: str | None,
) -> pd.Series:
    candidates = pool[pool["metal"].eq(metal)] if metal else pool
    for candidate_set in (sorted_candidates(candidates, tier), sorted_candidates(pool, tier), sorted_candidates(pool)):
        for _, row in candidate_set.iterrows():
            if (
                row["primary_uniprot_id"] not in used["uniprot"]
                and row["nr30_cluster_id"] not in used["cluster"]
                and row["site_family_id"] not in used["family"]
            ):
                used["uniprot"].add(row["primary_uniprot_id"])
                used["cluster"].add(row["nr30_cluster_id"])
                used["family"].add(row["site_family_id"])
                return row
    raise RuntimeError(f"No unique pilot candidate for metal={metal}, tier={tier}")


def prepare() -> None:
    data = pd.read_csv(DATASET, keep_default_na=False)
    data["native_class"] = data["metal"].map(METAL_CLASS).fillna("")
    required_paths = ["holo_input_pdb", "apo_input_pdb", "afdb_input_pdb"]
    valid = data[data["native_class"].ne("")].copy()
    for column in required_paths:
        valid = valid[valid[column].map(lambda x: Path(str(x)).is_file())]

    if SCOPE == "full":
        targets = valid.sort_values("site_id", kind="mergesort").reset_index(drop=True)
        targets["selection_requested_metal"] = ""
        targets["selection_requested_tier"] = ""
    else:
        design = {
            "Alkali": [("NA", "green"), ("NA", "amber"), ("K", "green"), ("K", "amber")],
            "MG": [("MG", "green"), ("MG", "green"), ("MG", "amber"), ("MG", "amber")],
            "CA": [("CA", "green"), ("CA", "green"), ("CA", "amber"), ("CA", "amber")],
            "ZN": [("ZN", "green"), ("ZN", "green"), ("ZN", "amber"), ("ZN", "amber")],
            "NonZNTM": [("MN", "green"), ("FE", "amber"), ("CU", "green"), ("CO", "amber")],
        }
        used = {"uniprot": set(), "cluster": set(), "family": set()}
        chosen: list[pd.Series] = []
        for native_class in CLASS_ORDER:
            class_pool = valid[valid["native_class"].eq(native_class)]
            for metal, tier in design[native_class]:
                row = choose_one(class_pool, used, metal, tier).copy()
                row["selection_requested_metal"] = metal
                row["selection_requested_tier"] = tier
                chosen.append(row)
        targets = pd.DataFrame(chosen).reset_index(drop=True)
    targets["target_order"] = np.arange(1, len(targets) + 1)
    rows: list[dict[str, object]] = []
    for _, row in targets.iterrows():
        for state in STATE_ORDER:
            input_path = Path(str(row[f"{state}_input_pdb"]))
            rows.append(
                {
                    "item_id": f"{row.site_id}|{state}",
                    "target_order": int(row.target_order),
                    "target_id": row.site_id,
                    "site_id": row.site_id,
                    "site_family_id": row.site_family_id,
                    "primary_uniprot_id": row.primary_uniprot_id,
                    "nr30_cluster_id": row.nr30_cluster_id,
                    "metal": row.metal,
                    "expected_native_class": row.native_class,
                    "metal_type_scope": "native_supported",
                    "selection_requested_metal": row.selection_requested_metal,
                    "selection_requested_tier": row.selection_requested_tier,
                    "qc_tier": row.qc_tier,
                    "qc_warnings": row.qc_warnings,
                    "common_residue_count": int(row.common_residue_count),
                    "holo_pdb_id": row.pdb_id,
                    "apo_pdb_id": row.selected_apo_pdb_id,
                    "canonical_donor_signature": row.canonical_donor_signature,
                    "state": state,
                    "input_pdb": str(input_path),
                    "input_sha256": sha256(input_path),
                    "coordinate_gold_applicable": state == "holo",
                    "gold_metal_x": row.gold_metal_x if state == "holo" else "",
                    "gold_metal_y": row.gold_metal_y if state == "holo" else "",
                    "gold_metal_z": row.gold_metal_z if state == "holo" else "",
                    "training_overlap_status": "not_assessable_public_split_unavailable",
                }
            )
    manifest = pd.DataFrame(rows)
    if manifest["item_id"].duplicated().any():
        raise AssertionError("AllMetal3D manifest item_id must be unique")
    atomic_csv(MANIFEST, manifest)

    class_summary = (
        targets.groupby(["native_class", "metal", "qc_tier"], dropna=False)
        .size()
        .rename("targets")
        .reset_index()
        .to_dict("records")
    )
    metadata = {
        "dataset": str(DATASET),
        "dataset_sha256": sha256(DATASET),
        "targets": len(targets),
        "inputs": len(manifest),
        "scope": SCOPE,
        "run_id": RUN_ID,
        "states": STATE_ORDER,
        "unique_inputs": int(manifest["input_sha256"].nunique()),
        "selection": (
            {
                "source": "formal QC-pass dataset",
                "strategy": "all sites whose metal is in the upstream training label space",
                "supported_elements": sorted(METAL_CLASS),
                "training_overlap": "not assessable: no public split identifiers found in the v0.7.3 repository",
            }
            if SCOPE == "full"
            else {
                "source": "formal NR30 dataset",
                "four_targets_per_native_identity_class": CLASS_ORDER,
                "global_uniqueness": ["primary_uniprot_id", "nr30_cluster_id", "site_family_id"],
                "quality_balance": "green/amber requested with deterministic quality fallback",
                "size_preference": "closest to 220 common residues after QC warning count and holo resolution",
                "training_overlap": "not assessable: no public split identifiers found in the v0.7.3 repository",
            }
        ),
        "class_summary": class_summary,
        "manifest_sha256": sha256(MANIFEST),
    }
    atomic_json(PILOT_META, metadata)
    if SCOPE != "full":
        print(targets[["target_order", "site_id", "primary_uniprot_id", "metal", "native_class", "qc_tier", "common_residue_count"]].to_string(index=False))
    else:
        print(targets.groupby(["native_class", "metal"]).size().to_string())
    print(json.dumps(metadata, indent=2))


def initial_status(manifest: pd.DataFrame) -> pd.DataFrame:
    base = manifest[["item_id", "target_order", "target_id", "site_id", "state", "input_pdb", "input_sha256"]].copy()
    base["status"] = "pending"
    base["runtime_seconds"] = ""
    base["prediction_count"] = ""
    base["raw_json"] = ""
    base["input_transformations"] = ""
    base["fingerprint"] = ""
    base["error"] = ""
    return base


def run_fingerprint() -> str:
    payload = {
        "version": INFERENCE_FINGERPRINT_VERSION,
        "source_commit": git_commit(),
        "parameters": PARAMS,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def reconcile_status(manifest: pd.DataFrame, fingerprint: str) -> pd.DataFrame:
    expected = initial_status(manifest)
    if not STATUS.exists():
        return expected
    current = pd.read_csv(STATUS, keep_default_na=False)
    keep = ["status", "runtime_seconds", "prediction_count", "raw_json", "input_transformations", "fingerprint", "error"]
    for column in keep:
        if column not in current.columns:
            current[column] = ""
    merged = expected.drop(columns=keep).merge(current[["item_id", *keep]], on="item_id", how="left")
    merged["status"] = merged["status"].mask(merged["status"].eq(""), "pending").fillna("pending")
    for column in keep[1:]:
        merged[column] = merged[column].fillna("")
    for index, row in merged.iterrows():
        if row.status not in {"ok", "ok_no_predictions", "failed"}:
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


def parse_probe(path: Path) -> list[dict[str, float]]:
    probes = []
    if not path.exists():
        return probes
    for line in path.read_text().splitlines():
        if not line.startswith("HETATM"):
            continue
        try:
            x, y, z = (
                float(line[30:38]),
                float(line[38:46]),
                float(line[46:54]),
            )
        except ValueError:
            # AllMetal3D writes some large negative coordinates without a
            # separating space (for example "-71.806-141.334"). Recover the
            # same three numeric fields without changing any model output.
            coordinate_tokens = re.findall(
                r"[+-]?(?:\d+\.\d+|\d+\.|\.\d+|\d+)", line[30:54]
            )
            if len(coordinate_tokens) != 3:
                raise ValueError(
                    f"Cannot parse probe coordinates from PDB line: {line!r}"
                )
            x, y, z = (float(value) for value in coordinate_tokens)
        probes.append(
            {
                "x": x,
                "y": y,
                "z": z,
                "pdb_occupancy": float(line[54:60]),
            }
        )
    return probes


def model_input(source: Path, raw_dir: Path) -> tuple[Path, str]:
    """Normalize crystallographic MSE to canonical MET for MoleculeKit.

    All residue numbers and coordinates are preserved. The transformed copy is
    model-specific and never replaces the formal ApoMetalBench structure.
    """
    lines = source.read_text().splitlines(keepends=True)
    converted = 0
    output: list[str] = []
    for line in lines:
        if line.startswith(("ATOM", "HETATM")) and len(line) >= 20 and line[17:20] == "MSE":
            line = line[:17] + "MET" + line[20:]
            if line[12:16].strip() == "SE":
                line = line[:12] + " SD " + line[16:]
                bare = line.rstrip("\r\n").ljust(78)
                ending = "\n" if line.endswith("\n") else ""
                line = bare[:76] + " S" + bare[78:] + ending
                converted += 1
        output.append(line)
    if not converted:
        return source, "none"
    normalized = raw_dir / "model_input.pdb"
    normalized.write_text("".join(output))
    return normalized, f"MSE_to_MET_SE_to_SD:{converted}"


def run(
    gpu: str,
    cpu_workers: int,
    max_user_memory_gib: float,
    max_inputs: int | None,
    redo: str,
    confirm_full_run: bool,
) -> None:
    if not MANIFEST.exists():
        raise FileNotFoundError(f"Run prepare first: {MANIFEST}")
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
    detected_cpus = configure_cpu_runtime(cpu_workers)

    if SCOPE == "full" and max_inputs is None and not confirm_full_run:
        raise RuntimeError("Unbounded full run requires --confirm-full-run")
    manifest = pd.read_csv(MANIFEST, keep_default_na=False)
    fingerprint = run_fingerprint()
    status = reconcile_status(manifest, fingerprint)
    if redo == "all":
        status["status"] = "pending"
    elif redo == "failed":
        status.loc[status["status"].eq("failed"), "status"] = "pending"
    atomic_csv(STATUS, status)

    status_by_item = status.set_index("item_id")
    groups = []
    for input_sha, group in manifest.groupby("input_sha256", sort=True):
        indices = status.index[status["item_id"].isin(group["item_id"])].tolist()
        if any(status.at[index, "status"] == "pending" for index in indices):
            groups.append((input_sha, group, indices))
    if max_inputs is not None:
        groups = groups[:max_inputs]
    runtime_controls = {
        "gpu": str(gpu),
        "cpu_workers": int(cpu_workers),
        "detected_logical_cpus": int(detected_cpus),
        "max_user_memory_gib": float(max_user_memory_gib),
        "resource_poll_seconds": RESOURCE_POLL_SECONDS,
        "scientific_fingerprint_impact": "none; scheduling and safety controls only",
    }
    atomic_json(RUN_DIR / "runtime_controls.json", runtime_controls)
    print(f"RUNTIME_CONTROLS {json.dumps(runtime_controls, sort_keys=True)}", flush=True)
    guard = UserMemoryGuard(max_user_memory_gib)
    guard.start()
    from allmetal3d.utils.main import predict_cli

    total_inputs = manifest["input_sha256"].nunique()
    for count, (input_sha, group, indices) in enumerate(groups, 1):
        row = group.sort_values("item_id", kind="mergesort").iloc[0]
        raw_dir = RUN_DIR / "raw" / input_sha
        raw_path = raw_dir / "native_results.json"
        raw_dir.mkdir(parents=True, exist_ok=True)
        status.loc[indices, "status"] = "running"
        status.loc[indices, "raw_json"] = str(raw_path)
        status.loc[indices, "fingerprint"] = fingerprint
        status.loc[indices, "error"] = ""
        atomic_csv(STATUS, status)
        start = time.time()
        try:
            prepared_input, transformations = model_input(Path(row.input_pdb), raw_dir)
            status.loc[indices, "input_transformations"] = transformations
            probe, cube, _, _, results = predict_cli(
                str(prepared_input),
                PARAMS["models"],
                pthreshold=PARAMS["probability_threshold"],
                threshold=PARAMS["threshold_angstrom"],
                batch_size=PARAMS["batch_size"],
                mode=PARAMS["mode"],
                output_dir=str(raw_dir),
            )
            probes = parse_probe(Path(probe))
            if len(probes) != len(results):
                raise RuntimeError(f"Probe/result mismatch: {len(probes)} != {len(results)}")
            payload = {
                "item_id": row.item_id,
                "input_sha256": input_sha,
                "fingerprint": fingerprint,
                "source_input_pdb": row.input_pdb,
                "model_input_pdb": str(prepared_input),
                "input_transformations": transformations,
                "parameters": PARAMS,
                "runtime_controls": runtime_controls,
                "probe_pdb": str(probe),
                "density_cube": str(cube),
                "predictions": [dict(result, **probes[i]) for i, result in enumerate(results)],
            }
            atomic_json(raw_path, payload)
            status.loc[indices, "status"] = "ok" if results else "ok_no_predictions"
            status.loc[indices, "prediction_count"] = len(results)
        except SystemExit as exc:
            # MoleculeKit occasionally calls sys.exit() for an unreadable
            # structure. Isolate that upstream input failure instead of
            # terminating the entire incremental benchmark run.
            status.loc[indices, "status"] = "failed"
            status.loc[indices, "error"] = (
                "SystemExit: AllMetal3D upstream terminated while processing "
                f"{row.input_pdb} (exit_code={exc.code!r})\n"
                f"{traceback.format_exc(limit=3)}"
            )
        except Exception as exc:
            status.loc[indices, "status"] = "failed"
            status.loc[indices, "error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}"
        status.loc[indices, "runtime_seconds"] = round(time.time() - start, 3)
        atomic_csv(STATUS, status)
        completed_inputs = status.loc[status["status"].isin(["ok", "ok_no_predictions", "failed"]), "input_sha256"].nunique()
        print(f"[{count}/{len(groups)}; inputs {completed_inputs}/{total_inputs}] {input_sha[:12]}: {status.at[indices[0], 'status']} ({status.at[indices[0], 'runtime_seconds']} s)", flush=True)
    guard.stop()


def finalize() -> None:
    """Export native AllMetal3D predictions without benchmark scoring."""
    manifest = pd.read_csv(MANIFEST, keep_default_na=False)
    status = reconcile_status(manifest, run_fingerprint())
    incomplete = status[~status["status"].isin(["ok", "ok_no_predictions", "failed"])]
    if not incomplete.empty:
        raise RuntimeError(f"Cannot finalize with {len(incomplete)} pending/running site rows")
    merged = manifest.merge(status[["item_id", "status", "runtime_seconds", "prediction_count", "raw_json", "input_transformations", "error"]], on="item_id", how="left")
    predictions: list[dict[str, object]] = []
    summaries: list[dict[str, object]] = []

    emitted_inputs: set[str] = set()
    for _, row in merged.sort_values("item_id", kind="mergesort").iterrows():
        item_predictions: list[dict[str, object]] = []
        input_sha = str(row.input_sha256)
        if row.status in {"ok", "ok_no_predictions"} and input_sha not in emitted_inputs:
            result_file = Path(row.raw_json)
            if result_file.exists():
                payload = json.loads(result_file.read_text())
                for rank, pred in enumerate(payload["predictions"], 1):
                    ip = pred["probabilities_identity"]
                    gp = pred["probabilities_geometry"]
                    identity = IDENTITY_LABELS[int(np.argmax(ip))]
                    geometry = GEOMETRY_LABELS[int(np.argmax(gp))]
                    flat = {
                        "schema_version": PREDICTION_SCHEMA_VERSION,
                        "model_id": "AllMetal3D",
                        "run_id": RUN_ID,
                        "dataset_id": DATASET_ID,
                        "item_id": row.item_id,
                        "input_id": f"sha256:{input_sha}",
                        "input_structure_sha256": input_sha,
                        "target_id": row.target_id,
                        "site_id": row.site_id,
                        "state": row.state,
                        "prediction_id": f"AllMetal3D|{input_sha}|{rank:03d}",
                        "rank": rank,
                        "native_score": float(pred["location_confidence"]),
                        "native_score_name": "location_confidence_percent",
                        "native_score_higher_is_better": True,
                        "output_type": "coordinate",
                        "coordinate_x": float(pred["x"]),
                        "coordinate_y": float(pred["y"]),
                        "coordinate_z": float(pred["z"]),
                        "predicted_residue_positions_json": "[]",
                        "predicted_residue_keys_json": "[]",
                        "predicted_metal_label": identity,
                        "metal_label_space": "allmetal3d_coarse_class",
                        "metadata_json": json.dumps({
                            "predicted_identity_probability": ip[int(np.argmax(ip))],
                            "predicted_geometry": geometry,
                            "predicted_geometry_probability": gp[int(np.argmax(gp))],
                            "identity_probabilities": dict(zip(IDENTITY_LABELS, ip)),
                            "geometry_probabilities": dict(zip(GEOMETRY_LABELS, gp)),
                            "close_residues": pred.get("close_residues", []),
                        }, sort_keys=True),
                    }
                    item_predictions.append(flat)
                    predictions.append(flat)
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
                "input_transformations": row.input_transformations,
                "runtime_seconds": row.runtime_seconds,
                "prediction_count": row.prediction_count,
                "error": row.error,
            }
        )

    prediction_columns = [
        "schema_version", "model_id", "run_id", "dataset_id", "item_id", "input_id",
        "input_structure_sha256", "target_id", "site_id", "state", "prediction_id",
        "rank", "native_score", "native_score_name", "native_score_higher_is_better",
        "output_type", "coordinate_x", "coordinate_y", "coordinate_z",
        "predicted_residue_positions_json", "predicted_residue_keys_json",
        "predicted_metal_label", "metal_label_space", "metadata_json",
    ]
    result_frame = pd.DataFrame(predictions, columns=prediction_columns)
    summary_frame = pd.DataFrame(summaries)
    atomic_csv(SITE_RESULTS, result_frame)
    atomic_csv(SITE_SUMMARY, summary_frame)
    contract = {
        "schema_version": PREDICTION_SCHEMA_VERSION,
        "model_id": "AllMetal3D",
        "run_id": RUN_ID,
        "dataset_id": DATASET_ID,
        "adapter_version": ADAPTER_VERSION,
        "native_output_type": "coordinate",
        "ranked_candidates": True,
        "native_score_name": "location_confidence_percent",
        "native_score_higher_is_better": True,
        "prediction_path": str(SITE_RESULTS),
        "prediction_sha256": sha256(SITE_RESULTS),
        "manifest_path": str(MANIFEST),
        "manifest_sha256": sha256(MANIFEST),
        "status_path": str(STATUS),
        "supported_metal_scope": "native coarse classes: Alkali/MG/CA/ZN/NonZNTM",
        "supported_metals": sorted(METAL_CLASS),
        "formal_evaluation": "code/3_evaluation/evaluation.py",
    }
    atomic_json(PREDICTION_CONTRACT, contract)
    run_meta = {
        "model": "AllMetal3D",
        "scope": SCOPE,
        "run_id": RUN_ID,
        "adapter_version": ADAPTER_VERSION,
        "source_commit": git_commit(),
        "parameters": PARAMS,
        "manifest": str(MANIFEST),
        "manifest_sha256": sha256(MANIFEST),
        "status_counts": status["status"].value_counts().to_dict(),
        "prediction_contract": str(PREDICTION_CONTRACT),
        "formal_metrics": "retired from adapter; use the shared evaluator",
        "limitations": [
            "The matched-positive benchmark cannot estimate dataset-level precision.",
            "Public v0.7.3 repository does not expose training split identifiers; exact leakage exclusion is not assessable.",
            "Geometry probabilities are retained but not scored because a compatible gold geometry label is not yet preregistered.",
        ],
    }
    atomic_json(RUN_META, run_meta)
    print("STATUS", status["status"].value_counts().to_dict())
    print(f"STANDARDIZED_PREDICTIONS {len(result_frame)} -> {SITE_RESULTS}")
    print(f"FORMAL_EVALUATION code/3_evaluation/evaluation.py")


def status() -> None:
    if not STATUS.exists():
        print("No run_status.csv; run prepare then run.")
        return
    manifest = pd.read_csv(MANIFEST, keep_default_na=False)
    frame = reconcile_status(manifest, run_fingerprint())
    print("site rows")
    print(frame["status"].value_counts().to_string())
    input_status = frame.sort_values("item_id").drop_duplicates("input_sha256")
    print("unique inputs")
    print(input_status["status"].value_counts().to_string())
    failures = frame[frame["status"].eq("failed")]
    if not failures.empty:
        print(failures[["item_id", "error"]].tail(5).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="ApoMetalBench AllMetal3D adapter")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    for name in ("prepare", "finalize", "status"):
        command_parser = sub.add_parser(name)
        command_parser.add_argument("--scope", choices=["pilot20", "full"], default="pilot20")
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--scope", choices=["pilot20", "full"], default="pilot20")
    run_parser.add_argument("--gpu", default="4")
    run_parser.add_argument("--cpu-workers", type=int, default=DEFAULT_CPU_WORKERS)
    run_parser.add_argument(
        "--max-user-memory-gib",
        type=float,
        default=DEFAULT_MAX_USER_MEMORY_GIB,
    )
    run_parser.add_argument("--max-inputs", type=int)
    run_parser.add_argument("--redo", choices=["none", "failed", "all"], default="none")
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
            run(
                args.gpu,
                args.cpu_workers,
                args.max_user_memory_gib,
                args.max_inputs,
                args.redo,
                args.confirm_full_run,
            )
    elif args.command == "finalize":
        finalize()
    else:
        status()


if __name__ == "__main__":
    main()
