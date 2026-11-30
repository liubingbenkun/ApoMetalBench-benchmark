#!/usr/bin/env python
from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import json
import math
import os
import platform
import re
import signal
import subprocess
import tempfile
import threading
import time
import traceback
import xml.etree.ElementTree as ET
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[3]
REPO = Path(os.environ.get("BIOMETALL_HOME", Path(__file__).resolve().parents[3] / "upstream/biometall"))
MODEL_PYTHON = Path(os.environ.get("BIOMETALL_PYTHON", sys.executable))
DATASET = PROJECT / "data/processed/v1/apometalbench_nr30.csv"
DATABASE = PROJECT / "data/checkpoints/pipeline.duckdb"
INPUT_DIR = PROJECT / "data/model_inputs/biometall/pilot20"
RUN_DIR = PROJECT / "data/model_outputs/biometall/pilot20"
OFFICIAL_DIR = PROJECT / "data/model_outputs/biometall/official_1oi0"

MANIFEST = INPUT_DIR / "pilot20_manifest.csv"
PILOT_META = INPUT_DIR / "pilot20_metadata.json"
RESIDUE_MAPS = INPUT_DIR / "residue_number_maps.json"
REPRO_META = PROJECT / "data/model_outputs/biometall/reproduction_metadata.json"
STATUS = RUN_DIR / "run_status.csv"
PREDICTIONS = RUN_DIR / "site_results.csv"
SUMMARY = RUN_DIR / "evaluation/site_summary.csv"
RUN_META = RUN_DIR / "run_metadata.json"
PREDICTION_CONTRACT = RUN_DIR / "prediction_contract.json"
RUN_ID = "pilot20"
DATASET_ID = "apometalbench_nr30_v1"
SCOPE = "pilot20"

MODEL_ID = "BioMetAll"
ADAPTER_VERSION = "apo-biometall-v5"
# Export-schema revisions must not invalidate expensive model inference caches.
INFERENCE_FINGERPRINT_VERSION = "apo-biometall-inference-v2"
MAPPING_VERSION = "common-coverage-map-v2-compact"
PREDICTION_SCHEMA_VERSION = "apometalbench_prediction_v1"
STATE_ORDER = ("holo", "apo", "afdb")
CHED = {"ASP", "CYS", "GLU", "HIS"}
PARAMS = {
    "min_coordinators": 3,
    "residues": "[ASP,CYS,GLU,HIS]",
    "grid_step": 1.0,
    "cluster_cutoff": 0.0,
    "min_sidechain": 2,
    "backbone_residues": None,
    "backbone_clashes": 1.0,
    "sidechain_clashes": 0.0,
    "cores_per_item": 1,
}
GIB = 1024 ** 3
DEFAULT_MAX_USER_MEMORY_GIB = 56.0
RESOURCE_POLL_SECONDS = 5.0
CHILD_TERM_GRACE_SECONDS = 10.0
ACTIVE_CHILD_GROUPS: set[int] = set()
ACTIVE_CHILD_GROUPS_LOCK = threading.Lock()
RESOURCE_LIMIT_TRIGGERED = threading.Event()
PILOT_DESIGN = {
    "green": {
        "compatible_3": 2,
        "compatible_4plus": 2,
        "partial_ched": 2,
        "zero_ched": 2,
        "two_donor": 2,
    },
    "amber": {
        "compatible_3": 2,
        "compatible_4plus": 2,
        "partial_ched": 2,
        "zero_ched": 2,
        "two_donor": 2,
    },
}


def configure_scope(scope: str) -> None:
    global DATASET, INPUT_DIR, RUN_DIR, MANIFEST, PILOT_META, RESIDUE_MAPS
    global STATUS, PREDICTIONS, SUMMARY, RUN_META, PREDICTION_CONTRACT
    global RUN_ID, DATASET_ID, SCOPE
    if scope not in {"pilot20", "full"}:
        raise ValueError("scope must be pilot20 or full")
    SCOPE = scope
    if scope == "full":
        DATASET = PROJECT / "data/processed/v1/apometalbench_qc_pass.csv"
        INPUT_DIR = PROJECT / "data/model_inputs/biometall/full_v1"
        RUN_DIR = PROJECT / "data/model_outputs/biometall/full_v1"
        MANIFEST = INPUT_DIR / "manifest.csv"
        PILOT_META = INPUT_DIR / "manifest_metadata.json"
        RUN_ID = "full_v1"
        DATASET_ID = "apometalbench_qc_pass_v1"
    else:
        DATASET = PROJECT / "data/processed/v1/apometalbench_nr30.csv"
        INPUT_DIR = PROJECT / "data/model_inputs/biometall/pilot20"
        RUN_DIR = PROJECT / "data/model_outputs/biometall/pilot20"
        MANIFEST = INPUT_DIR / "pilot20_manifest.csv"
        PILOT_META = INPUT_DIR / "pilot20_metadata.json"
        RUN_ID = "pilot20"
        DATASET_ID = "apometalbench_nr30_v1"
    RESIDUE_MAPS = INPUT_DIR / "residue_number_maps.json"
    STATUS = RUN_DIR / "run_status.csv"
    PREDICTIONS = RUN_DIR / "site_results.csv"
    SUMMARY = RUN_DIR / "evaluation/site_summary.csv"
    RUN_META = RUN_DIR / "run_metadata.json"
    PREDICTION_CONTRACT = RUN_DIR / "prediction_contract.json"


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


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


def process_group_exists(process_group: int) -> bool:
    try:
        os.killpg(process_group, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def terminate_process_group(
    process_group: int,
    grace_seconds: float = CHILD_TERM_GRACE_SECONDS,
) -> None:
    if not process_group_exists(process_group):
        return
    os.killpg(process_group, signal.SIGTERM)
    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline:
        if not process_group_exists(process_group):
            return
        time.sleep(0.1)
    if process_group_exists(process_group):
        os.killpg(process_group, signal.SIGKILL)


def terminate_active_child_groups() -> None:
    with ACTIVE_CHILD_GROUPS_LOCK:
        process_groups = sorted(ACTIVE_CHILD_GROUPS)
    for process_group in process_groups:
        try:
            terminate_process_group(process_group)
        except ProcessLookupError:
            pass


class UserMemoryGuard:
    def __init__(self, limit_gib: float) -> None:
        if limit_gib <= 0:
            raise ValueError("max user memory must be positive")
        self.limit_bytes = int(limit_gib * GIB)
        self.limit_gib = float(limit_gib)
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
        RESOURCE_LIMIT_TRIGGERED.set()
        terminate_active_child_groups()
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
            name="biometall-memory-guard",
            daemon=True,
        )
        self.thread.start()

    def stop(self) -> None:
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=RESOURCE_POLL_SECONDS + 1)


@contextmanager
def exclusive_run_lock():
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    handle = (RUN_DIR / ".run.lock").open("w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.close()
        raise RuntimeError(f"Another {RUN_ID} BioMetAll run is active") from exc
    try:
        yield
    finally:
        fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()


def git_commit() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
    ).strip()


def model_environment() -> dict:
    code = (
        "import json,sys,numpy,psutil,biometall; "
        "print(json.dumps({'python':sys.version.split()[0],"
        "'numpy':numpy.__version__,'psutil':psutil.__version__,"
        "'biometall_module':biometall.__file__}))"
    )
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(REPO)
    output = subprocess.check_output(
        [str(MODEL_PYTHON), "-c", code],
        cwd=REPO,
        env=environment,
        text=True,
    )
    return json.loads(output)


def freeze() -> None:
    required = [
        REPO / "setup.py",
        REPO / "biometall/__main__.py",
        REPO / "biometall/biometall.py",
        REPO / "biometall/tests/data/1oi0.pdb",
        REPO / "biometall/tests/data/1oi0_output0.txt",
        REPO / "biometall/tests/data/1oi0_output0.pdb",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Incomplete BioMetAll source tree: {missing}")
    official_outputs = {}
    for path in sorted(OFFICIAL_DIR.glob("*")):
        if path.is_file():
            official_outputs[path.name] = {
                "size": path.stat().st_size,
                "sha256": sha256(path),
            }
    metadata = {
        "model": MODEL_ID,
        "adapter_version": ADAPTER_VERSION,
        "task": "metal-agnostic candidate-region prediction from protein backbone geometry",
        "information_budget": "protein 3D structure",
        "supported_metals": "metal-agnostic; no metal-type output",
        "source_repo": str(REPO),
        "source_commit": git_commit(),
        "source_tree_status": subprocess.check_output(
            ["git", "-C", str(REPO), "status", "--short"], text=True
        ).splitlines(),
        "environment": {
            "conda_env": "biometall",
            **model_environment(),
        },
        "parameters": PARAMS,
        "official_example": {
            "input": str(OFFICIAL_DIR / "1oi0.pdb"),
            "status": "passed",
            "comparison": "scientific table exact after excluding version/command/runtime; probe PDB byte-identical",
            "outputs": official_outputs,
        },
        "compatibility_notes": [
            "The existing conda environment is reused without installing dependencies.",
            "Its editable installation points to an older checkout; PYTHONPATH is explicitly pinned to the frozen current repository.",
            "Each benchmark item runs in an isolated subprocess because upstream uses SystemExit for no-candidate cases.",
            "No tracked upstream source file is modified.",
        ],
    }
    atomic_json(REPRO_META, metadata)
    print(json.dumps(metadata, indent=2, ensure_ascii=False))


def warning_count(value: object) -> int:
    text = str(value).strip()
    return len([item for item in text.split("|") if item]) if text else 0


def donor_positions(signature: object) -> set[int]:
    return {int(item) for item in str(signature).split(";") if item.strip()}


def pdb_residues(path: Path) -> list[dict[str, str]]:
    residues = []
    seen = set()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("ATOM  "):
            continue
        chain = line[21:22]
        residue_key = f"{line[22:26].strip()}{line[26:27].strip()}"
        identity = (chain, residue_key)
        if not residue_key or identity in seen:
            continue
        seen.add(identity)
        residues.append(
            {"chain": chain, "residue_key": residue_key, "residue_name": line[17:20].strip()}
        )
    if not residues:
        raise ValueError(f"No protein residues in {path}")
    return residues


@lru_cache(maxsize=None)
def sifts_number_map(pdb_id: str, chain: str, uniprot: str) -> dict[str, int]:
    path = PROJECT / "data/raw/sifts_xml" / f"{str(pdb_id).lower()}.xml.gz"
    if not path.is_file():
        raise FileNotFoundError(f"Missing SIFTS mapping: {path}")
    expected_accession = str(uniprot).split("-")[0]
    candidates: dict[str, set[int]] = {}
    with gzip.open(path, "rb") as handle:
        root = ET.parse(handle).getroot()
    for residue in root.iter():
        if residue.tag.split("}")[-1] != "residue":
            continue
        children = list(residue)
        refs = [child for child in children if child.tag.split("}")[-1] == "crossRefDb"]
        pdb = next((ref.attrib for ref in refs if ref.attrib.get("dbSource") == "PDB"), None)
        unp = next((ref.attrib for ref in refs if ref.attrib.get("dbSource") == "UniProt"), None)
        if not pdb or not unp:
            continue
        annotations = {
            (child.text or "").strip().lower().replace("-", "_").replace(" ", "_")
            for child in children
            if child.tag.split("}")[-1] == "residueDetail"
        }
        if "not_observed" in annotations:
            continue
        if pdb.get("dbChainId", "") != str(chain):
            continue
        if unp.get("dbAccessionId", "").split("-")[0] != expected_accession:
            continue
        try:
            canonical = int(unp["dbResNum"])
        except (KeyError, TypeError, ValueError):
            continue
        candidates.setdefault(str(pdb.get("dbResNum", "")), set()).add(canonical)
    return {key: next(iter(values)) for key, values in candidates.items() if len(values) == 1}


def alignment_number_map(residues: list[dict[str, str]], reference: list[dict[str, str]]) -> dict[str, int]:
    from Bio.Align import PairwiseAligner
    from Bio.SeqUtils import seq1

    sequence = "".join(seq1(row["residue_name"], custom_map={"MSE": "M"}) for row in residues)
    reference_sequence = "".join(seq1(row["residue_name"], custom_map={"MSE": "M"}) for row in reference)
    aligner = PairwiseAligner(mode="global")
    aligner.match_score = 2.0
    aligner.mismatch_score = -1.0
    aligner.open_gap_score = -10.0
    aligner.extend_gap_score = -0.5
    alignment = aligner.align(reference_sequence, sequence)[0]
    mapping = {}
    for (reference_start, reference_end), (query_start, query_end) in zip(*alignment.aligned):
        for reference_index, query_index in zip(
            range(reference_start, reference_end), range(query_start, query_end)
        ):
            mapping[residues[query_index]["residue_key"]] = int(reference[reference_index]["residue_key"])
    return mapping


def residue_number_map(target: pd.Series, state: str, path: Path) -> dict:
    residues = pdb_residues(path)
    reference = pdb_residues(Path(str(target.afdb_input_pdb)))
    if any(not re.fullmatch(r"-?\d+", residue["residue_key"]) for residue in reference):
        raise ValueError(f"AFDB reference is not canonically numbered for {target.site_id}")
    if state == "afdb":
        available = {row["residue_key"]: int(row["residue_key"]) for row in residues}
        anchors = available
        mapping_method = "AFDB canonical numbering"
    else:
        pdb_id = target.pdb_id if state == "holo" else target.selected_apo_pdb_id
        chain = target.metal_chain if state == "holo" else target.selected_apo_chain
        anchors = sifts_number_map(pdb_id, chain, target.primary_uniprot_id)
        native_keys = {row["residue_key"] for row in residues}
        if native_keys <= set(anchors):
            available = {key: anchors[key] for key in native_keys}
            mapping_method = "complete unique SIFTS"
        else:
            available = alignment_number_map(residues, reference)
            mapping_method = "global alignment fallback"
    if len(available) != len(residues):
        raise ValueError(f"Incomplete common-coverage mapping for {target.site_id}|{state}")
    conflicts = {key: (available[key], value) for key, value in anchors.items() if key in available and available[key] != value}
    if conflicts:
        raise ValueError(f"SIFTS/alignment conflict for {target.site_id}|{state}: {dict(list(conflicts.items())[:5])}")
    by_canonical = {int(row["residue_key"]): row["residue_name"] for row in reference}
    equivalent = lambda name: "MET" if name == "MSE" else name
    sequence_mismatch_count = sum(
        equivalent(row["residue_name"]) != equivalent(by_canonical[available[row["residue_key"]]])
        for row in residues
    )
    source = f"{mapping_method}; validated against frozen AFDB common coverage"
    rows = []
    missing = []
    for transformed_seq, residue in enumerate(residues, 1):
        key = residue["residue_key"]
        if key not in available:
            missing.append(f"{residue['chain']}:{key}")
            continue
        rows.append(
            {
                **residue,
                "transformed_seq": transformed_seq,
                "transformed_chain": "A",
                "canonical_position": int(available[key]),
            }
        )
    if missing:
        raise ValueError(
            f"Incomplete residue mapping for {target.site_id}|{state}: "
            f"{len(missing)}/{len(residues)} unmapped; examples={missing[:5]}"
        )
    gold = donor_positions(target.canonical_donor_signature)
    represented = {row["canonical_position"] for row in rows}
    if not gold <= represented:
        raise ValueError(
            f"Gold donors absent for {target.site_id}|{state}: {sorted(gold - represented)}"
        )
    return {
        "source": source,
        "input_residue_count": len(residues),
        "gold_donor_mapping_complete": True,
        "sequence_mismatch_count": sequence_mismatch_count,
        "sifts_anchor_count": len(anchors),
        "coordinate_preserving_transformation": "single chain A; sequential residue numbering; atom coordinates unchanged",
        "canonical_positions": [int(row["canonical_position"]) for row in rows],
    }


def donor_features() -> pd.DataFrame:
    connection = duckdb.connect(str(DATABASE), read_only=True)
    query = """
        SELECT d.entry_key,
               COUNT(DISTINCT d.donor_residue_id) AS gold_donor_count,
               COUNT(DISTINCT CASE WHEN d.donor_residue IN ('ASP','CYS','GLU','HIS')
                                   THEN d.donor_residue_id END) AS gold_ched_count,
               STRING_AGG(DISTINCT d.donor_residue, ';' ORDER BY d.donor_residue)
                   AS gold_donor_residue_names
        FROM site_donor_atoms d
        JOIN site_observations_precoverage o ON o.entry_key = d.entry_key
        WHERE d.donor_class = 'protein' AND d.donor_chain = o.metal_chain
        GROUP BY d.entry_key
    """
    result = connection.execute(query).fetchdf()
    connection.close()
    return result


def compatibility_class(row: pd.Series) -> str:
    donor_count = int(row.gold_donor_count)
    ched_count = int(row.gold_ched_count)
    if donor_count == 2:
        return "two_donor"
    if ched_count == 0:
        return "zero_ched"
    if ched_count < 3:
        return "partial_ched"
    if donor_count == 3:
        return "compatible_3"
    return "compatible_4plus"


def choose_targets(pool: pd.DataFrame) -> pd.DataFrame:
    used = {"uniprot": set(), "cluster": set(), "family": set()}
    metal_use: dict[str, int] = {}
    chosen = []
    for tier, categories in PILOT_DESIGN.items():
        for category, count in categories.items():
            for _ in range(count):
                candidates = pool[
                    pool["qc_tier"].eq(tier)
                    & pool["biometall_compatibility_class"].eq(category)
                    & ~pool["primary_uniprot_id"].isin(used["uniprot"])
                    & ~pool["nr30_cluster_id"].isin(used["cluster"])
                    & ~pool["site_family_id"].isin(used["family"])
                ].copy()
                if candidates.empty:
                    raise RuntimeError(f"No unique pilot candidate for {tier}/{category}")
                candidates["_metal_use"] = candidates["metal"].map(metal_use).fillna(0)
                row = candidates.sort_values(
                    ["_metal_use", "_warnings", "_size_penalty", "_resolution", "site_id"],
                    kind="mergesort",
                ).iloc[0].copy()
                chosen.append(row)
                used["uniprot"].add(row.primary_uniprot_id)
                used["cluster"].add(row.nr30_cluster_id)
                used["family"].add(row.site_family_id)
                metal_use[row.metal] = metal_use.get(row.metal, 0) + 1
    targets = pd.DataFrame(chosen).reset_index(drop=True)
    targets["target_order"] = np.arange(1, len(targets) + 1)
    return targets


def prepare() -> None:
    data = pd.read_csv(DATASET, keep_default_na=False)
    data = data.merge(donor_features(), on="entry_key", how="left", validate="one_to_one")
    if data[["gold_donor_count", "gold_ched_count"]].isna().any().any():
        raise AssertionError("Missing donor features for NR30 rows")
    for column in ("holo_input_pdb", "apo_input_pdb", "afdb_input_pdb"):
        data = data[data[column].map(lambda value: Path(str(value)).is_file())]
    data["gold_donor_count"] = data["gold_donor_count"].astype(int)
    data["gold_ched_count"] = data["gold_ched_count"].astype(int)
    data["biometall_compatibility_class"] = data.apply(compatibility_class, axis=1)
    data["_warnings"] = data["qc_warnings"].map(warning_count)
    data["_resolution"] = pd.to_numeric(data["holo_resolution"], errors="coerce").fillna(99)
    data["_size"] = pd.to_numeric(data["common_residue_count"], errors="coerce").fillna(99999)
    data["_size_penalty"] = (data["_size"] - 160).abs()
    if SCOPE == "full":
        targets = data.sort_values("site_id", kind="mergesort").reset_index(drop=True)
        targets["target_order"] = np.arange(1, len(targets) + 1)
    else:
        data = data[data["_size"].between(60, 300)].copy()
        targets = choose_targets(data)

    maps = {}
    rows = []
    for _, target in targets.iterrows():
        for state in STATE_ORDER:
            item_id = f"{target.site_id}|{state}"
            path = Path(str(target[f"{state}_input_pdb"]))
            input_sha = sha256(path)
            if input_sha not in maps:
                maps[input_sha] = residue_number_map(target, state, path)
            mapping = maps[input_sha]
            represented = set(map(int, mapping["canonical_positions"]))
            missing_gold = donor_positions(target.canonical_donor_signature) - represented
            if missing_gold:
                raise ValueError(f"Gold donors absent for {item_id}: {sorted(missing_gold)}")
            rows.append(
                {
                    "item_id": item_id,
                    "target_order": int(target.target_order),
                    "target_id": target.site_id,
                    "site_id": target.site_id,
                    "site_family_id": target.site_family_id,
                    "primary_uniprot_id": target.primary_uniprot_id,
                    "nr30_cluster_id": target.nr30_cluster_id,
                    "metal": target.metal,
                    "qc_tier": target.qc_tier,
                    "qc_warnings": target.qc_warnings,
                    "gold_donor_count": int(target.gold_donor_count),
                    "gold_ched_count": int(target.gold_ched_count),
                    "gold_donor_residue_names": target.gold_donor_residue_names,
                    "biometall_compatibility_class": target.biometall_compatibility_class,
                    "canonical_donor_signature": target.canonical_donor_signature,
                    "common_residue_count": int(target.common_residue_count),
                    "holo_pdb_id": target.pdb_id,
                    "apo_pdb_id": target.selected_apo_pdb_id,
                    "holo_chain": target.metal_chain,
                    "apo_chain": target.selected_apo_chain,
                    "state": state,
                    "input_pdb": str(path),
                    "input_sha256": input_sha,
                    "residue_mapping_source": mapping["source"],
                    "mapped_input_residue_count": mapping["input_residue_count"],
                    "coordinate_preserving_transformation": mapping["coordinate_preserving_transformation"],
                    "common_sequence_mismatch_count": mapping["sequence_mismatch_count"],
                    "sifts_anchor_count": mapping["sifts_anchor_count"],
                    "coordinate_gold_applicable": state == "holo",
                    "gold_metal_x": target.gold_metal_x if state == "holo" else "",
                    "gold_metal_y": target.gold_metal_y if state == "holo" else "",
                    "gold_metal_z": target.gold_metal_z if state == "holo" else "",
                    "training_overlap_status": "not_assessable_no_public_training_structure_list",
                }
            )
    manifest = pd.DataFrame(rows)
    if manifest["item_id"].duplicated().any():
        raise AssertionError("BioMetAll manifest item_id must be unique")
    if SCOPE == "pilot20" and len(manifest) != 60:
        raise AssertionError("BioMetAll pilot must contain 20 unique targets x 3 states")
    atomic_csv(MANIFEST, manifest)
    atomic_json(RESIDUE_MAPS, maps)
    metadata = {
        "model": MODEL_ID,
        "dataset": str(DATASET),
        "dataset_sha256": sha256(DATASET),
        "scope": SCOPE,
        "run_id": RUN_ID,
        "mapping_version": MAPPING_VERSION,
        "targets": len(targets),
        "site_state_rows": len(manifest),
        "unique_inputs": int(manifest["input_sha256"].nunique()),
        "states": STATE_ORDER,
        "selection_design": PILOT_DESIGN if SCOPE == "pilot20" else "all QC-pass sites",
        "selection_scope": "formal QC-pass" if SCOPE == "full" else "NR30; unique UniProt, NR30 cluster and site family; 60-300 common residues",
        "compatibility_definition": {
            "compatible_3": "three gold donors and all three are ASP/CYS/GLU/HIS",
            "compatible_4plus": "at least four gold donors and at least three are ASP/CYS/GLU/HIS",
            "partial_ched": "at least three gold donors but only one or two are ASP/CYS/GLU/HIS",
            "zero_ched": "at least three gold donors and none are ASP/CYS/GLU/HIS",
            "two_donor": "benchmark site has two gold donor residues; below BioMetAll default minimum of three",
        },
        "manifest_sha256": sha256(MANIFEST),
        "residue_maps_sha256": sha256(RESIDUE_MAPS),
    }
    atomic_json(PILOT_META, metadata)
    print(manifest.groupby(["qc_tier", "biometall_compatibility_class"]).size().to_string())
    print("metals", targets["metal"].value_counts().to_dict())
    print(f"wrote {len(manifest)} inputs to {MANIFEST}")


def run_fingerprint() -> str:
    payload = {
        "adapter_version": INFERENCE_FINGERPRINT_VERSION,
        "source_commit": git_commit(),
        "parameters": PARAMS,
        "mapping_version": MAPPING_VERSION,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def initial_status(manifest: pd.DataFrame, fingerprint: str) -> pd.DataFrame:
    frame = pd.DataFrame(
        {
            "item_id": manifest["item_id"],
            "input_sha256": manifest["input_sha256"],
            "fingerprint": fingerprint,
            "status": "pending",
            "attempts": 0,
            "runtime_seconds": np.nan,
            "prediction_count": 0,
            "error": "",
            "raw_json": "",
            "updated_at": utcnow(),
        }
    )
    return frame


def reconcile_status(manifest: pd.DataFrame, fingerprint: str) -> pd.DataFrame:
    if not STATUS.is_file():
        return initial_status(manifest, fingerprint)
    old = pd.read_csv(STATUS, keep_default_na=False)
    expected_columns = initial_status(manifest.iloc[:0], fingerprint).columns
    for column in expected_columns:
        if column not in old.columns:
            old[column] = ""
    old = old.drop_duplicates("item_id", keep="last").set_index("item_id")
    rows = []
    for item_id in manifest["item_id"]:
        if item_id not in old.index or old.loc[item_id, "fingerprint"] != fingerprint:
            rows.append(initial_status(manifest[manifest["item_id"].eq(item_id)], fingerprint).iloc[0])
            continue
        row = old.loc[item_id].copy()
        if row["status"] not in {"ok", "ok_no_predictions", "failed"}:
            row["status"] = "pending"
            row["error"] = "interrupted before item checkpoint"
        elif row["status"] != "failed":
            try:
                payload = json.loads(Path(str(row["raw_json"])).read_text(encoding="utf-8"))
                reusable = (
                    payload.get("fingerprint") == fingerprint
                    and payload.get("input_sha256") == str(
                        manifest.loc[manifest["item_id"].eq(item_id), "input_sha256"].iloc[0]
                    )
                )
            except Exception:
                reusable = False
            if not reusable:
                row["status"] = "pending"
                row["error"] = "stale_or_missing_checkpoint"
        row["item_id"] = item_id
        rows.append(row)
    columns = initial_status(manifest.iloc[:0], fingerprint).columns
    frame = pd.DataFrame(rows)[columns]
    frame["runtime_seconds"] = pd.to_numeric(frame["runtime_seconds"], errors="coerce")
    frame["attempts"] = pd.to_numeric(frame["attempts"], errors="coerce").fillna(0).astype(int)
    frame["prediction_count"] = (
        pd.to_numeric(frame["prediction_count"], errors="coerce").fillna(0).astype(int)
    )
    return frame


def expand_mapping(source: Path, mapping: dict) -> dict:
    residues = pdb_residues(source)
    positions = list(map(int, mapping["canonical_positions"]))
    if len(residues) != len(positions):
        raise ValueError(f"Compact residue map length mismatch for {source}")
    rows = [
        {
            **residue,
            "transformed_seq": index,
            "transformed_chain": "A",
            "canonical_position": positions[index - 1],
        }
        for index, residue in enumerate(residues, start=1)
    ]
    return {**mapping, "residues": rows}


def transform_input(source: Path, destination: Path, mapping: dict) -> None:
    lookup = {
        (row["chain"], row["residue_key"]): int(row["transformed_seq"])
        for row in mapping["residues"]
    }
    output = []
    atom_count = 0
    for original in source.read_text(encoding="utf-8", errors="replace").splitlines():
        if not original.startswith("ATOM  "):
            continue
        line = original.ljust(80)
        identity = (line[21:22], f"{line[22:26].strip()}{line[26:27].strip()}")
        if identity not in lookup:
            raise ValueError(f"Unmapped ATOM residue {identity} in {source}")
        sequence = lookup[identity]
        if sequence > 9999:
            raise ValueError(f"BioMetAll PDB residue limit exceeded in {source}")
        line = f"{line[:21]}A{sequence:4d} {line[27:]}"
        output.append(line.rstrip())
        atom_count += 1
    if atom_count == 0:
        raise ValueError(f"No ATOM records in {source}")
    output.extend(["TER", "END"])
    destination.write_text("\n".join(output) + "\n", encoding="utf-8")


def parse_result(path: Path, mapping: dict) -> list[dict]:
    canonical = {
        str(row["transformed_seq"]): int(row["canonical_position"])
        for row in mapping["residues"]
    }
    predictions = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        parts = [part.strip() for part in line.split("|")]
        if len(parts) < 5 or not parts[0].isdigit():
            continue
        residues = []
        mapped_positions = []
        mapping_complete = True
        for token in parts[1].split():
            pieces = token.split(":")
            if len(pieces) != 3:
                raise ValueError(f"Unrecognized BioMetAll residue token: {token}")
            residue_name, transformed_seq, chain = pieces
            backbone = chain.endswith("_BCK")
            chain = chain.removesuffix("_BCK")
            position = canonical.get(transformed_seq)
            mapping_complete = mapping_complete and position is not None
            if position is not None:
                mapped_positions.append(position)
            residues.append(
                {
                    "residue_name": residue_name,
                    "transformed_seq": int(transformed_seq),
                    "transformed_chain": chain,
                    "canonical_position": position,
                    "backbone": backbone,
                }
            )
        coordinates = [float(value) for value in parts[2].split()]
        if len(coordinates) != 3:
            raise ValueError(f"Invalid BioMetAll center coordinates: {parts[2]}")
        predictions.append(
            {
                "prediction_rank": int(parts[0]),
                "coordinate_x": coordinates[0],
                "coordinate_y": coordinates[1],
                "coordinate_z": coordinates[2],
                "num_probes": int(parts[3]),
                "radius_search": float(parts[4]),
                "predicted_residues": residues,
                "predicted_canonical_positions": sorted(set(mapped_positions)),
                "residue_mapping_complete": bool(mapping_complete),
            }
        )
    return predictions


def model_command(input_path: Path) -> list[str]:
    return [
        str(MODEL_PYTHON),
        "-m",
        "biometall",
        "--min_coordinators",
        str(PARAMS["min_coordinators"]),
        "--residues",
        PARAMS["residues"],
        "--grid",
        str(PARAMS["grid_step"]),
        "--cutoff",
        str(PARAMS["cluster_cutoff"]),
        "--min_sidechain",
        str(PARAMS["min_sidechain"]),
        "--backbone_clashes",
        str(PARAMS["backbone_clashes"]),
        "--sidechain_clashes",
        str(PARAMS["sidechain_clashes"]),
        "--cores",
        str(PARAMS["cores_per_item"]),
        str(input_path),
    ]


def infer_item(row: pd.Series, mapping: dict, timeout_seconds: int) -> dict:
    started = time.monotonic()
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(REPO)
    for name in (
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        environment[name] = "1"
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="biometall_", dir=RUN_DIR) as temporary:
        work = Path(temporary)
        model_input = work / "input.pdb"
        mapping = expand_mapping(Path(row.input_pdb), mapping)
        transform_input(Path(row.input_pdb), model_input, mapping)
        process = subprocess.Popen(
            model_command(model_input),
            cwd=REPO,
            env=environment,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        with ACTIVE_CHILD_GROUPS_LOCK:
            ACTIVE_CHILD_GROUPS.add(process.pid)
        try:
            try:
                stdout, stderr = process.communicate(timeout=timeout_seconds)
            except subprocess.TimeoutExpired as error:
                terminate_process_group(process.pid)
                process.wait()
                raise TimeoutError(
                    f"BioMetAll exceeded {timeout_seconds}s; "
                    f"terminated child process group {process.pid}"
                ) from error
        finally:
            with ACTIVE_CHILD_GROUPS_LOCK:
                ACTIVE_CHILD_GROUPS.discard(process.pid)
        runtime = time.monotonic() - started
        combined = f"{stdout}\n{stderr}"
        result_path = work / "results_biometall_input.txt"
        no_prediction = "None possible coordinating sites have been found" in combined
        if process.returncode != 0:
            raise RuntimeError(
                f"BioMetAll exit={process.returncode}: {combined.strip()[-1000:]}"
            )
        if not result_path.is_file():
            if no_prediction:
                return {
                    "status": "ok_no_predictions",
                    "runtime_seconds": runtime,
                    "predictions": [],
                    "message": "upstream reported no possible coordinating sites",
                }
            raise FileNotFoundError(
                f"BioMetAll returned success but did not create {result_path.name}: "
                f"{combined.strip()[-1000:]}"
            )
        predictions = parse_result(result_path, mapping)
        return {
            "status": "ok" if predictions else "ok_no_predictions",
            "runtime_seconds": runtime,
            "predictions": predictions,
            "message": "",
        }


def run(
    workers: int,
    max_user_memory_gib: float,
    max_inputs: int | None,
    redo: str,
    timeout_seconds: int,
    confirm_full_run: bool,
) -> None:
    RESOURCE_LIMIT_TRIGGERED.clear()
    if workers < 1:
        raise ValueError("workers must be at least 1")
    if SCOPE == "full" and max_inputs is None and not confirm_full_run:
        raise RuntimeError("Unbounded full run requires --confirm-full-run")
    manifest = pd.read_csv(MANIFEST, keep_default_na=False)
    maps = json.loads(RESIDUE_MAPS.read_text(encoding="utf-8"))
    fingerprint = run_fingerprint()
    status = reconcile_status(manifest, fingerprint)
    if redo == "all":
        status["status"] = "pending"
    elif redo == "failed":
        status.loc[status["status"].eq("failed"), "status"] = "pending"
    selected = []
    for input_sha, group in manifest.groupby("input_sha256", sort=True):
        indices = status.index[status["item_id"].isin(group["item_id"])].tolist()
        if any(status.at[index, "status"] == "pending" for index in indices):
            selected.append((input_sha, group, indices))
    if max_inputs is not None:
        selected = selected[:max_inputs]
    runtime_controls = {
        "workers": int(workers),
        "cores_per_item": int(PARAMS["cores_per_item"]),
        "timeout_seconds": int(timeout_seconds),
        "max_user_memory_gib": float(max_user_memory_gib),
        "resource_poll_seconds": RESOURCE_POLL_SECONDS,
        "child_process_group_isolation": True,
        "scientific_fingerprint_impact": "none; scheduling and safety controls only",
    }
    atomic_json(RUN_DIR / "runtime_controls.json", runtime_controls)
    print(f"RUNTIME_CONTROLS {json.dumps(runtime_controls, sort_keys=True)}", flush=True)
    if not selected:
        print("No items selected; checkpoint is already current.")
        atomic_csv(STATUS, status)
        return
    completed = 0
    guard = UserMemoryGuard(max_user_memory_gib)
    guard.start()
    try:
        with ThreadPoolExecutor(max_workers=workers) as executor:
            queue = iter(selected)
            futures = {}

            def submit_next() -> bool:
                try:
                    input_sha, group, indices = next(queue)
                except StopIteration:
                    return False
                status.loc[indices, "status"] = "running"
                status.loc[indices, "raw_json"] = str(
                    RUN_DIR / "raw" / input_sha / "native_results.json"
                )
                status.loc[indices, "error"] = ""
                status.loc[indices, "updated_at"] = utcnow()
                future = executor.submit(
                    infer_item,
                    group.sort_values("item_id", kind="mergesort").iloc[0],
                    maps[input_sha],
                    timeout_seconds,
                )
                futures[future] = (input_sha, indices)
                return True

            for _ in range(min(workers, len(selected))):
                submit_next()
            atomic_csv(STATUS, status)

            while futures:
                finished, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in sorted(finished, key=lambda item: futures[item][0]):
                    input_sha, indices = futures.pop(future)
                    item_id = status.loc[indices[0], "item_id"]
                    attempts = int(status.loc[indices, "attempts"].max()) + 1
                    raw_path = RUN_DIR / "raw" / input_sha / "native_results.json"
                    try:
                        result = future.result()
                        payload = {
                            **result,
                            "input_sha256": input_sha,
                            "fingerprint": fingerprint,
                            "runtime_controls": runtime_controls,
                        }
                        atomic_json(raw_path, payload)
                        status.loc[indices, "status"] = result["status"]
                        status.loc[indices, "runtime_seconds"] = round(result["runtime_seconds"], 3)
                        status.loc[indices, "prediction_count"] = len(result["predictions"])
                        status.loc[indices, "raw_json"] = str(raw_path)
                        status.loc[indices, "error"] = result["message"]
                    except Exception as error:
                        interrupted = RESOURCE_LIMIT_TRIGGERED.is_set()
                        status.loc[indices, "status"] = "pending" if interrupted else "failed"
                        status.loc[indices, "runtime_seconds"] = np.nan
                        status.loc[indices, "prediction_count"] = 0
                        status.loc[indices, "raw_json"] = ""
                        status.loc[indices, "error"] = (
                            "interrupted_resource_guard"
                            if interrupted
                            else f"{type(error).__name__}: {error}"
                        )
                    status.loc[indices, "attempts"] = attempts
                    status.loc[indices, "updated_at"] = utcnow()
                    completed += 1
                    print(
                        f"[{completed}/{len(selected)}] {item_id} "
                        f"{status.loc[indices[0], 'status']} predictions={status.loc[indices[0], 'prediction_count']} "
                        f"runtime={status.loc[indices[0], 'runtime_seconds']}",
                        flush=True,
                    )
                    submit_next()
                atomic_csv(STATUS, status)
    finally:
        guard.stop()
    print(status["status"].value_counts().to_string())


def finalize() -> None:
    """Export native BioMetAll candidates; formal metrics live in evaluation.py."""
    manifest = pd.read_csv(MANIFEST, keep_default_na=False)
    status = reconcile_status(manifest, run_fingerprint())
    incomplete = status[~status["status"].isin(["ok", "ok_no_predictions", "failed"])]
    if not incomplete.empty:
        raise RuntimeError(f"Cannot finalize with {len(incomplete)} pending/running site rows")
    atomic_csv(STATUS, status)
    merged = manifest.merge(
        status.drop(columns=["input_sha256"], errors="ignore"),
        on="item_id",
        how="left",
        validate="one_to_one",
    )
    predictions = []
    summaries = []
    emitted_inputs: set[str] = set()
    for item in merged.sort_values("item_id", kind="mergesort").itertuples(index=False):
        payload = []
        input_sha = str(item.input_sha256).strip() or sha256(Path(item.input_pdb))
        if item.status in {"ok", "ok_no_predictions"} and input_sha not in emitted_inputs:
            payload = json.loads(Path(item.raw_json).read_text(encoding="utf-8")).get(
                "predictions", []
            )
            emitted_inputs.add(input_sha)
        for prediction in payload:
            predicted = set(prediction["predicted_canonical_positions"])
            prediction_id = f"biometall|{item.item_id}|{prediction['prediction_rank']}"
            predictions.append(
                {
                    "schema_version": PREDICTION_SCHEMA_VERSION,
                    "model_id": MODEL_ID,
                    "run_id": RUN_ID,
                    "dataset_id": DATASET_ID,
                    "item_id": item.item_id,
                    "input_id": f"sha256:{input_sha}",
                    "input_structure_sha256": input_sha,
                    "target_id": item.target_id,
                    "site_id": item.site_id,
                    "state": item.state,
                    "prediction_id": prediction_id,
                    "rank": prediction["prediction_rank"],
                    "native_score": float(prediction["num_probes"]),
                    "native_score_name": "num_probes",
                    "native_score_higher_is_better": True,
                    "output_type": "coordinate",
                    "coordinate_x": prediction["coordinate_x"],
                    "coordinate_y": prediction["coordinate_y"],
                    "coordinate_z": prediction["coordinate_z"],
                    "predicted_residue_positions_json": json.dumps(sorted(predicted)),
                    "predicted_residue_keys_json": "[]",
                    "predicted_metal_label": "",
                    "metal_label_space": "none",
                    "metadata_json": json.dumps({
                        "num_probes": prediction["num_probes"],
                        "radius_search": prediction["radius_search"],
                        "predicted_residues": prediction["predicted_residues"],
                        "residue_mapping_complete": prediction["residue_mapping_complete"],
                    }, sort_keys=True),
                }
            )
        summaries.append(
            {
                "item_id": item.item_id,
                "input_id": f"sha256:{input_sha}",
                "target_id": item.target_id,
                "site_id": item.site_id,
                "state": item.state,
                "metal": item.metal,
                "status": item.status,
                "prediction_count": item.prediction_count,
                "runtime_seconds": item.runtime_seconds,
                "error": item.error,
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
    if not result_frame.empty and result_frame["prediction_id"].duplicated().any():
        raise AssertionError("BioMetAll prediction_id must be unique")
    if len(summary_frame) != len(manifest) or summary_frame["item_id"].duplicated().any():
        raise AssertionError("BioMetAll summary must contain one row per manifest item")
    atomic_csv(PREDICTIONS, result_frame)
    atomic_csv(SUMMARY, summary_frame)
    status_counts = summary_frame["status"].value_counts().to_dict()
    complete = set(status_counts).issubset({"ok", "ok_no_predictions"})
    contract = {
        "schema_version": PREDICTION_SCHEMA_VERSION,
        "model_id": MODEL_ID,
        "run_id": RUN_ID,
        "dataset_id": DATASET_ID,
        "adapter_version": ADAPTER_VERSION,
        "native_output_type": "coordinate",
        "ranked_candidates": True,
        "native_score_name": "num_probes",
        "native_score_higher_is_better": True,
        "prediction_path": str(PREDICTIONS),
        "prediction_sha256": sha256(PREDICTIONS),
        "manifest_path": str(MANIFEST),
        "manifest_sha256": sha256(MANIFEST),
        "status_path": str(STATUS),
        "supported_metal_scope": "metal-agnostic candidate generator with upstream CHED scope",
        "formal_evaluation": "code/3_evaluation/evaluation.py",
    }
    atomic_json(PREDICTION_CONTRACT, contract)
    metadata = {
        "model": MODEL_ID,
        "scope": SCOPE,
        "run_id": RUN_ID,
        "adapter_version": ADAPTER_VERSION,
        "source_commit": git_commit(),
        "manifest_sha256": sha256(MANIFEST),
        "fingerprint": run_fingerprint(),
        "parameters": PARAMS,
        "status_counts": status_counts,
        "complete_without_failures_or_pending": complete,
        "native_predictions": len(result_frame),
        "outputs": {
            "site_results": {"path": str(PREDICTIONS), "sha256": sha256(PREDICTIONS)},
            "site_summary": {"path": str(SUMMARY), "sha256": sha256(SUMMARY)},
            "prediction_contract": {"path": str(PREDICTION_CONTRACT), "sha256": sha256(PREDICTION_CONTRACT)},
        },
        "prediction_contract": str(PREDICTION_CONTRACT),
        "formal_metrics": "retired from adapter; use the shared evaluator",
        "limitations": [
            "The matched-positive benchmark cannot estimate dataset-level precision.",
            "The public repository does not provide a structure-level training split for leakage exclusion.",
            "Default ASP/CYS/GLU/HIS and minimum-three-coordinator search scope is retained as the upstream method, not imposed as benchmark gold chemistry.",
        ],
    }
    atomic_json(RUN_META, metadata)
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    print(f"STANDARDIZED_PREDICTIONS {len(result_frame)} -> {PREDICTIONS}")
    print("FORMAL_EVALUATION code/3_evaluation/evaluation.py")


def status() -> None:
    if not MANIFEST.is_file():
        print("BioMetAll manifest does not exist; run prepare.")
        return
    manifest = pd.read_csv(MANIFEST, keep_default_na=False)
    frame = reconcile_status(manifest, run_fingerprint())
    print(f"items: {len(frame)}")
    print(frame["status"].value_counts(dropna=False).to_string())
    print("unique inputs")
    print(frame.sort_values("item_id").drop_duplicates("input_sha256")["status"].value_counts(dropna=False).to_string())
    failures = frame[frame["status"].eq("failed")]
    if not failures.empty:
        print(failures[["item_id", "error"]].tail(10).to_string(index=False))


def main() -> None:
    parser = argparse.ArgumentParser(description="ApoMetalBench BioMetAll adapter")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("freeze")
    for command in ("prepare", "finalize", "status"):
        command_parser = subparsers.add_parser(command)
        command_parser.add_argument("--scope", choices=("pilot20", "full"), default="pilot20")
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--scope", choices=("pilot20", "full"), default="pilot20")
    run_parser.add_argument("--workers", type=int, default=4)
    run_parser.add_argument(
        "--max-user-memory-gib",
        type=float,
        default=DEFAULT_MAX_USER_MEMORY_GIB,
    )
    run_parser.add_argument("--max-inputs", type=int, default=None)
    run_parser.add_argument("--redo", choices=("none", "failed", "all"), default="none")
    run_parser.add_argument("--timeout-seconds", type=int, default=1800)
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
                args.workers,
                args.max_user_memory_gib,
                args.max_inputs,
                args.redo,
                args.timeout_seconds,
                args.confirm_full_run,
            )
    elif args.command == "finalize":
        finalize()
    else:
        status()


if __name__ == "__main__":
    main()
