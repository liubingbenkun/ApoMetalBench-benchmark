#!/usr/bin/env python
from __future__ import annotations

import argparse
import fcntl
import gzip
import hashlib
import json
import os
import platform
import re
import subprocess
import sys
import time
import traceback
import xml.etree.ElementTree as ET
from pathlib import Path
from functools import lru_cache
from contextlib import contextmanager

import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[3]
REPO = Path(os.environ.get("MOM2_HOME", Path(__file__).resolve().parents[3] / "upstream/MOM2"))
DATASET = PROJECT / "data/processed/v1/apometalbench_nr30.csv"
INPUT_DIR = PROJECT / "data/model_inputs/mom2/pilot20"
RUN_DIR = PROJECT / "data/model_outputs/mom2/pilot20"

MANIFEST = INPUT_DIR / "pilot20_manifest.csv"
PILOT_META = INPUT_DIR / "pilot20_metadata.json"
RESIDUE_MAPS = INPUT_DIR / "residue_number_maps.json"
REPRO_META = PROJECT / "data/model_outputs/mom2/reproduction_metadata.json"
STATUS = RUN_DIR / "run_status.csv"
SITE_RESULTS = RUN_DIR / "site_results.csv"
SITE_SUMMARY = RUN_DIR / "evaluation/site_summary.csv"
RUN_META = RUN_DIR / "run_metadata.json"
PREDICTION_CONTRACT = RUN_DIR / "prediction_contract.json"
RUN_ID = "pilot20"
DATASET_ID = "apometalbench_nr30_v1"
SCOPE = "pilot20"

MODEL_ID = "MOM2"
ADAPTER_VERSION = "apo-mom2-v4"
INFERENCE_FINGERPRINT_VERSION = "apo-mom2-inference-v2"
# Export-schema revisions must not invalidate expensive model inference caches.
PREDICTION_SCHEMA_VERSION = "apometalbench_prediction_v1"
STATE_ORDER = ("holo", "apo", "afdb")
SCORE_THRESHOLDS = {"permissive": 0.15, "moderate": 0.45, "strict": 0.75}
PILOT_DESIGN = {
    "green": {2: 2, 3: 4, 4: 4},
    "amber": {2: 2, 3: 4, 4: 4},
}


def configure_scope(scope: str) -> None:
    global DATASET, INPUT_DIR, RUN_DIR, MANIFEST, PILOT_META, RESIDUE_MAPS
    global STATUS, SITE_RESULTS, SITE_SUMMARY, RUN_META, PREDICTION_CONTRACT
    global RUN_ID, DATASET_ID, SCOPE
    if scope not in {"pilot20", "full"}:
        raise ValueError("scope must be pilot20 or full")
    SCOPE = scope
    if scope == "full":
        DATASET = PROJECT / "data/processed/v1/apometalbench_qc_pass.csv"
        INPUT_DIR = PROJECT / "data/model_inputs/mom2/full_v1"
        RUN_DIR = PROJECT / "data/model_outputs/mom2/full_v1"
        MANIFEST = INPUT_DIR / "manifest.csv"
        PILOT_META = INPUT_DIR / "manifest_metadata.json"
        RUN_ID = "full_v1"
        DATASET_ID = "apometalbench_qc_pass_v1"
    else:
        DATASET = PROJECT / "data/processed/v1/apometalbench_nr30.csv"
        INPUT_DIR = PROJECT / "data/model_inputs/mom2/pilot20"
        RUN_DIR = PROJECT / "data/model_outputs/mom2/pilot20"
        MANIFEST = INPUT_DIR / "pilot20_manifest.csv"
        PILOT_META = INPUT_DIR / "pilot20_metadata.json"
        RUN_ID = "pilot20"
        DATASET_ID = "apometalbench_nr30_v1"
    RESIDUE_MAPS = INPUT_DIR / "residue_number_maps.json"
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


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        return value.detach().cpu().tolist()
    if isinstance(value, Path):
        return str(value)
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


@contextmanager
def exclusive_run_lock():
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    handle = (RUN_DIR / ".run.lock").open("w")
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        handle.close()
        raise RuntimeError(f"Another {RUN_ID} MOM2 run is active") from exc
    try:
        yield
    finally:
        fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()


def git_commit() -> str:
    return subprocess.check_output(
        ["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True
    ).strip()


def validate_source_tree() -> dict[str, Path]:
    required = {
        "cli": REPO / "mom2_predict.py",
        "environment": REPO / "mom2_env.yml",
        "workflow": REPO / "mom2_lib/prediction_workflow.py",
        "config": REPO / "mom2_lib/mom2_config.py",
        "folds": REPO / "mom2_lib/metadata/Zn_folds.csv",
        "mpnn_weights": REPO / "mom2_lib/metadata/mpnn_model",
        "pair_weights": REPO / "mom2_lib/metadata/networks_ready",
    }
    missing = [str(path) for path in required.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(f"Incomplete MOM2 source tree: {missing}")
    if len(list(required["mpnn_weights"].glob("*.pth"))) != 2:
        raise FileNotFoundError("Expected two MOM2 MPNN weights")
    if len(list(required["pair_weights"].glob("*.pth"))) != 10:
        raise FileNotFoundError("Expected ten MOM2 residue-pair weights")
    return required


def freeze() -> None:
    import Bio
    import scipy
    import torch

    required = validate_source_tree()
    weights = {}
    for folder in (required["mpnn_weights"], required["pair_weights"]):
        for path in sorted(folder.glob("*.pth")):
            weights[str(path.relative_to(REPO))] = {
                "size": path.stat().st_size,
                "sha256": sha256(path),
            }
    status = subprocess.run(
        ["git", "-C", str(REPO), "status", "--short"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.splitlines()
    metadata = {
        "model": MODEL_ID,
        "adapter_version": ADAPTER_VERSION,
        "task": "Zn site prediction with residue set and metal coordinate",
        "information_budget": "protein 3D structure",
        "supported_metals": ["ZN"],
        "source_repo": str(REPO),
        "source_commit": git_commit(),
        "source_tree_status": status,
        "score_thresholds": SCORE_THRESHOLDS,
        "environment": {
            "conda_env": "11",
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
            "cuda_available": torch.cuda.is_available(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "scipy": scipy.__version__,
            "biopython": Bio.__version__,
        },
        "weights": weights,
        "upstream_validation": {
            "shared_evidence": "MetalSiteBench official-style CLI and AFDB mmCIF runs",
            "reuse_scope": "same upstream commit, weights and compatible environment only",
            "imported_project_results": False,
            "numeric_reference_shipped_by_upstream": False,
        },
        "compatibility_notes": [
            "Existing conda environment 11 is compatible with the official CLI and bundled weights.",
            "MOM2 rank_score is an unbounded composite score, not a probability.",
            "No tracked upstream source file is modified by ApoMetalBench.",
        ],
    }
    atomic_json(REPRO_META, metadata)
    print(json.dumps(metadata, indent=2))


def warning_count(value: object) -> int:
    text = str(value).strip()
    return len([item for item in text.split("|") if item]) if text else 0


def donor_positions(signature: object) -> set[int]:
    return {int(item) for item in str(signature).split(";") if item.strip()}


def pdb_residue_records(path: Path) -> list[dict[str, str]]:
    """Return protein residues in the frozen common-coverage order."""
    records = []
    seen = set()
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.startswith("ATOM  "):
            continue
        key = f"{line[22:26].strip()}{line[26:27].strip()}"
        if key and key not in seen:
            seen.add(key)
            records.append({"key": key, "name": line[17:20].strip()})
    if not records:
        raise ValueError(f"No protein residues in {path}")
    return records


def pdb_residue_keys(path: Path) -> list[str]:
    return [record["key"] for record in pdb_residue_records(path)]


@lru_cache(maxsize=None)
def sifts_number_map(pdb_id: str, chain: str, uniprot: str) -> dict[str, int]:
    """Map observed author residue numbers to UniProt positions via SIFTS."""
    path = PROJECT / "data/raw/sifts_xml" / f"{str(pdb_id).lower()}.xml.gz"
    if not path.exists():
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


def alignment_number_map(native: list[dict[str, str]], reference: list[dict[str, str]]) -> dict[str, int]:
    from Bio.Align import PairwiseAligner
    from Bio.SeqUtils import seq1

    sequence = "".join(seq1(row["name"], custom_map={"MSE": "M"}) for row in native)
    reference_sequence = "".join(seq1(row["name"], custom_map={"MSE": "M"}) for row in reference)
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
            mapping[native[query_index]["key"]] = int(reference[reference_index]["key"])
    return mapping


def residue_number_map(target: pd.Series, state: str, input_path: Path) -> dict:
    native = pdb_residue_records(input_path)
    reference = pdb_residue_records(Path(str(target.afdb_input_pdb)))
    if any(not re.fullmatch(r"-?\d+", record["key"]) for record in reference):
        raise ValueError(f"AFDB reference is not canonically numbered for {target.site_id}")
    native_keys = [record["key"] for record in native]
    if state == "afdb":
        mapping = {record["key"]: int(record["key"]) for record in native}
        anchors = mapping
        mapping_method = "AFDB canonical numbering"
    else:
        pdb_id = target.pdb_id if state == "holo" else target.selected_apo_pdb_id
        chain = target.metal_chain if state == "holo" else target.selected_apo_chain
        anchors = sifts_number_map(pdb_id, chain, target.primary_uniprot_id)
        native_key_set = {record["key"] for record in native}
        if native_key_set <= set(anchors):
            mapping = {key: anchors[key] for key in native_key_set}
            mapping_method = "complete unique SIFTS"
        else:
            mapping = alignment_number_map(native, reference)
            mapping_method = "global alignment fallback"
    if len(mapping) != len(native):
        raise ValueError(f"Incomplete common-coverage mapping for {target.site_id}|{state}")
    conflicts = {key: (mapping[key], value) for key, value in anchors.items() if key in mapping and mapping[key] != value}
    if conflicts:
        raise ValueError(f"SIFTS/alignment conflict for {target.site_id}|{state}: {dict(list(conflicts.items())[:5])}")
    by_canonical = {int(record["key"]): record["name"] for record in reference}
    equivalent = lambda name: "MET" if name == "MSE" else name
    sequence_mismatch_count = sum(
        equivalent(record["name"]) != equivalent(by_canonical[mapping[record["key"]]])
        for record in native
    )
    source = f"{mapping_method}; validated against frozen AFDB common coverage"
    unmapped = [key for key in native_keys if key not in mapping]
    gold = donor_positions(target.canonical_donor_signature)
    represented = set(mapping.values())
    if unmapped:
        raise ValueError(
            f"Incomplete residue map for {target.site_id}|{state}: "
            f"{len(unmapped)}/{len(native_keys)} unmapped; examples={unmapped[:5]}"
        )
    if not gold <= represented:
        raise ValueError(
            f"Gold donors absent from residue map for {target.site_id}|{state}: "
            f"{sorted(gold - represented)}"
        )
    return {
        "source": source,
        "native_to_canonical": mapping,
        "input_residue_count": len(native_keys),
        "mapped_residue_count": len(mapping),
        "gold_donor_mapping_complete": True,
        "sequence_mismatch_count": sequence_mismatch_count,
        "sifts_anchor_count": len(anchors),
        "native_numbering_matches_canonical": all(
            re.fullmatch(r"-?\d+", key) and int(key) == value
            for key, value in mapping.items()
        ),
    }


def public_training_pdbs() -> set[str]:
    frame = pd.read_csv(REPO / "mom2_lib/metadata/Zn_folds.csv")
    pdbs = set()
    for value in frame["sites"].fillna(""):
        for site in str(value).split(";"):
            if site:
                pdbs.add(site.split("_", 1)[0].lower())
    return pdbs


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


def prepare() -> None:
    data = pd.read_csv(DATASET, keep_default_na=False)
    zn = data[data["metal"].eq("ZN")].copy()
    zn["gold_donor_count"] = zn["canonical_donor_signature"].map(
        lambda value: len(donor_positions(value))
    )
    zn["_warnings"] = zn["qc_warnings"].map(warning_count)
    zn["_resolution"] = pd.to_numeric(zn["holo_resolution"], errors="coerce").fillna(99)
    zn["_size"] = pd.to_numeric(zn["common_residue_count"], errors="coerce")
    zn["_size_penalty"] = (zn["_size"] - 220).abs()
    for column in ("holo_input_pdb", "apo_input_pdb", "afdb_input_pdb"):
        zn = zn[zn[column].map(lambda value: Path(str(value)).is_file())]

    if SCOPE == "full":
        targets = zn.sort_values("site_id", kind="mergesort").reset_index(drop=True)
    else:
        zn = zn[zn["_size"].between(80, 600)].copy()
        used = {"uniprot": set(), "cluster": set(), "family": set()}
        chosen = []
        for tier, donor_plan in PILOT_DESIGN.items():
            for count, number in donor_plan.items():
                chosen.extend(choose_group(zn, tier, count, number, used))
        targets = pd.DataFrame(chosen).reset_index(drop=True)
    targets["target_order"] = np.arange(1, len(targets) + 1)

    training_pdbs = public_training_pdbs()
    rows = []
    residue_maps = {}
    for _, target in targets.iterrows():
        exact_overlap = str(target["pdb_id"]).lower() in training_pdbs
        for state in STATE_ORDER:
            input_path = Path(str(target[f"{state}_input_pdb"]))
            item_id = f"{target.site_id}|{state}"
            input_sha = sha256(input_path)
            if input_sha not in residue_maps:
                residue_maps[input_sha] = residue_number_map(target, state, input_path)
            number_map = residue_maps[input_sha]
            represented = set(number_map["native_to_canonical"].values())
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
                    "metal": "ZN",
                    "qc_tier": target.qc_tier,
                    "qc_warnings": target.qc_warnings,
                    "gold_donor_count": int(target.gold_donor_count),
                    "canonical_donor_signature": target.canonical_donor_signature,
                    "common_residue_count": int(float(target.common_residue_count)),
                    "holo_pdb_id": target.pdb_id,
                    "apo_pdb_id": target.selected_apo_pdb_id,
                    "holo_chain": target.metal_chain,
                    "apo_chain": target.selected_apo_chain,
                    "state": state,
                    "input_pdb": str(input_path),
                    "input_sha256": input_sha,
                    "residue_mapping_source": number_map["source"],
                    "mapped_input_residue_count": number_map["mapped_residue_count"],
                    "gold_donor_mapping_complete": number_map[
                        "gold_donor_mapping_complete"
                    ],
                    "native_numbering_matches_canonical": number_map[
                        "native_numbering_matches_canonical"
                    ],
                    "common_sequence_mismatch_count": number_map[
                        "sequence_mismatch_count"
                    ],
                    "sifts_anchor_count": number_map["sifts_anchor_count"],
                    "coordinate_gold_applicable": state == "holo",
                    "gold_metal_x": target.gold_metal_x if state == "holo" else "",
                    "gold_metal_y": target.gold_metal_y if state == "holo" else "",
                    "gold_metal_z": target.gold_metal_z if state == "holo" else "",
                    "exact_holo_pdb_in_public_training_metadata": exact_overlap,
                    "training_overlap_scope": "exact_holo_pdb_only",
                }
            )
    atomic_json(RESIDUE_MAPS, residue_maps)
    manifest = pd.DataFrame(rows)
    if manifest["item_id"].duplicated().any():
        raise AssertionError("MOM2 manifest item_id must be unique")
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
            "source": "formal QC-pass dataset, metal == ZN" if SCOPE == "full" else "formal NR30 dataset, metal == ZN",
            "design": "all QC-pass Zn sites" if SCOPE == "full" else PILOT_DESIGN,
            "common_residue_range": "all QC-pass" if SCOPE == "full" else [80, 600],
            "global_uniqueness": [] if SCOPE == "full" else [
                "primary_uniprot_id",
                "nr30_cluster_id",
                "site_family_id",
            ],
            "purpose": "matched-positive full Zn state-effect benchmark" if SCOPE == "full" else "technical and state-sensitivity pilot; not a precision estimate",
            "two_donor_cases": "retained as declared MOM2 scope challenge, not data failures",
        },
        "public_training_metadata": {
            "source": str(REPO / "mom2_lib/metadata/Zn_folds.csv"),
            "exact_holo_pdb_overlap_targets": int(
                manifest.drop_duplicates("target_id")[
                    "exact_holo_pdb_in_public_training_metadata"
                ].sum()
            ),
            "limitation": "does not assess sequence or structural-homology leakage",
        },
        "manifest_sha256": sha256(MANIFEST),
        "residue_number_maps": {
            "path": str(RESIDUE_MAPS),
            "sha256": sha256(RESIDUE_MAPS),
            "mapping_complete_inputs": int(manifest["gold_donor_mapping_complete"].sum()),
            "native_numbering_differs_inputs": int(
                (~manifest["native_numbering_matches_canonical"]).sum()
            ),
        },
    }
    atomic_json(PILOT_META, metadata)
    if SCOPE != "full":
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


def run_fingerprint() -> str:
    if not MANIFEST.exists() or not RESIDUE_MAPS.exists():
        raise FileNotFoundError(f"Run prepare first: {MANIFEST}")
    payload = {
        "adapter_version": INFERENCE_FINGERPRINT_VERSION,
        "source_commit": git_commit(),
        "score_thresholds": SCORE_THRESHOLDS,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def initial_status(manifest: pd.DataFrame) -> pd.DataFrame:
    status = manifest[
        ["item_id", "target_order", "target_id", "site_id", "state", "input_pdb", "input_sha256"]
    ].copy()
    status["status"] = "pending"
    status["runtime_seconds"] = ""
    status["prediction_count"] = ""
    status["raw_json"] = ""
    status["fingerprint"] = ""
    status["error"] = ""
    return status


def reconcile_status(manifest: pd.DataFrame, fingerprint: str) -> pd.DataFrame:
    expected = initial_status(manifest)
    if not STATUS.exists():
        return expected
    current = pd.read_csv(STATUS, keep_default_na=False)
    carried = [
        "status",
        "runtime_seconds",
        "prediction_count",
        "raw_json",
        "fingerprint",
        "error",
    ]
    for column in carried:
        if column not in current:
            current[column] = ""
    merged = expected.drop(columns=carried).merge(
        current[["item_id", *carried]], on="item_id", how="left"
    )
    merged[carried] = merged[carried].fillna("")
    merged["status"] = merged["status"].mask(merged["status"].eq(""), "pending")
    for index, row in merged.iterrows():
        if row.status not in {"ok", "ok_no_predictions", "failed"}:
            merged.at[index, "status"] = "pending"
            continue
        if row.status == "failed":
            continue
        raw_path = Path(str(row.raw_json))
        try:
            payload = json.loads(raw_path.read_text(encoding="utf-8"))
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


def load_upstream(gpu: int | None):
    import torch

    if gpu is not None:
        if not torch.cuda.is_available():
            raise RuntimeError("GPU requested but CUDA is unavailable")
        torch.cuda.set_device(gpu)
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    from mom2_lib.mbs_processing.pair_classifier_lib import load_all_models
    from mom2_lib.mom2_tools.pdb_loader import load_pdb
    from mom2_lib.mom2_tools.prot_tools import split_struct
    from mom2_lib.prediction_workflow import MOM2_prediction_workflow
    from mom2_lib.structure_processing.inference import load_mpnn_model

    networks = load_all_models()
    networks["mpnn_model"] = load_mpnn_model()
    return networks, load_pdb, split_struct, MOM2_prediction_workflow


def infer_item(row, upstream, fingerprint: str) -> dict:
    networks, load_pdb, split_struct, workflow = upstream
    started = time.time()
    structure_path = Path(row.input_pdb)
    predictions = []
    messages = []
    protein = load_pdb(structure_path)
    if len(protein) > 20_000:
        structures = split_struct(protein)
    else:
        chains = "|".join(map(str, protein["chain_id"].unique()))
        structures = {chains: protein}
    for involved_chains, chain_frame in structures.items():
        outcome = workflow(
            structure_path.name,
            networks,
            dataset_sites=[],
            path_to_structs=structure_path.parent,
            df_protein=chain_frame,
        )
        outcome_type = outcome.get("type", "UNKNOWN")
        if outcome_type == "PREDICTIONS":
            for prediction in outcome["SCORED_SITES"]:
                record = json_safe(prediction)
                record["involved_chains"] = str(involved_chains)
                predictions.append(record)
        else:
            messages.append(
                {
                    "involved_chains": str(involved_chains),
                    "type": outcome_type,
                    "message": str(outcome.get("message", "")),
                }
            )
    predictions.sort(
        key=lambda item: (
            -float(item["rank_score"]),
            str(item.get("residues", "")),
            str(item.get("zn_xyz", "")),
        )
    )
    return {
        "item_id": row.item_id,
        "target_id": row.target_id,
        "state": row.state,
        "source_input_pdb": row.input_pdb,
        "input_sha256": row.input_sha256,
        "fingerprint": fingerprint,
        "status": "ok" if predictions else "ok_no_predictions",
        "messages": messages,
        "predictions": predictions,
        "runtime_seconds": round(time.time() - started, 3),
    }


def run(gpu: int | None, max_inputs: int | None, redo: str, confirm_full_run: bool) -> None:
    if redo not in {"none", "failed", "all"}:
        raise ValueError("redo must be none, failed or all")
    validate_source_tree()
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

    pending = []
    for input_sha, group in manifest.groupby("input_sha256", sort=True):
        indices = status.index[status["item_id"].isin(group["item_id"])].tolist()
        if any(status.at[index, "status"] == "pending" for index in indices):
            pending.append((input_sha, group, indices))
    if max_inputs is not None:
        pending = pending[:max_inputs]
    upstream = load_upstream(gpu) if pending else None
    total = manifest["input_sha256"].nunique()
    for count, (input_sha, group, indices) in enumerate(pending, start=1):
        item = group.sort_values("item_id", kind="mergesort").iloc[0]
        raw_dir = RUN_DIR / "raw" / input_sha
        raw_path = raw_dir / "native_results.json"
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
        except Exception as exc:
            status.loc[indices, "status"] = "failed"
            status.loc[indices, "runtime_seconds"] = round(time.time() - started, 3)
            status.loc[indices, "prediction_count"] = ""
            status.loc[indices, "error"] = (
                f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=4)}"
            )
        atomic_csv(STATUS, status)
        done = status.loc[status["status"].isin(["ok", "ok_no_predictions", "failed"]), "input_sha256"].nunique()
        print(
            f"[{count}/{len(pending)}; inputs {done}/{total}] "
            f"{input_sha[:12]}: {status.at[indices[0], 'status']} "
            f"({status.at[indices[0], 'runtime_seconds']} s)",
            flush=True,
        )


def parse_residue_token(token: str) -> dict[str, object]:
    parts = str(token).rsplit("_", 2)
    if len(parts) != 3:
        raise ValueError(f"Unrecognized MOM2 residue token: {token}")
    residue_name, auth_seq_id, chain_id = parts
    match = re.fullmatch(r"(-?\d+)([A-Za-z]?)", auth_seq_id)
    if not match:
        raise ValueError(f"Unrecognized MOM2 residue number: {auth_seq_id}")
    return {
        "residue_name": residue_name,
        "residue_index": int(match.group(1)),
        "insertion_code": match.group(2),
        "chain_id": chain_id,
        "native_token": token,
        "auth_residue_key": f"{match.group(1)}{match.group(2)}",
    }


def finalize() -> None:
    """Export native MOM2 residue sets; formal metrics live in evaluation.py."""
    manifest = pd.read_csv(MANIFEST, keep_default_na=False)
    residue_maps = json.loads(RESIDUE_MAPS.read_text(encoding="utf-8"))
    status = reconcile_status(manifest, run_fingerprint())
    incomplete = status[~status["status"].isin(["ok", "ok_no_predictions", "failed"])]
    if not incomplete.empty:
        raise RuntimeError(f"Cannot finalize with {len(incomplete)} pending/running site rows")
    merged = manifest.merge(
        status[
            [
                "item_id",
                "status",
                "runtime_seconds",
                "prediction_count",
                "raw_json",
                "error",
            ]
        ],
        on="item_id",
        how="left",
    )
    predictions = []
    summaries = []
    emitted_inputs: set[str] = set()
    for _, item in merged.sort_values("item_id", kind="mergesort").iterrows():
        item_predictions = []
        input_sha = str(item.input_sha256).strip() or sha256(Path(item.input_pdb))
        if item.status in {"ok", "ok_no_predictions"} and input_sha not in emitted_inputs:
            payload = json.loads(Path(item.raw_json).read_text(encoding="utf-8"))
            for rank, prediction in enumerate(payload.get("predictions", []), start=1):
                residues = [
                    parse_residue_token(token)
                    for token in str(prediction["residues"]).split("|")
                    if token
                ]
                native_to_canonical = residue_maps[input_sha]["native_to_canonical"]
                for residue in residues:
                    residue["canonical_position"] = native_to_canonical.get(
                        residue["auth_residue_key"]
                    )
                unmapped = [
                    residue["native_token"]
                    for residue in residues
                    if residue["canonical_position"] is None
                ]
                if unmapped:
                    raise ValueError(
                        f"MOM2 predicted unmapped input residues for {item.item_id}: {unmapped}"
                    )
                predicted_native = {
                    residue["auth_residue_key"] for residue in residues
                }
                predicted = {
                    int(residue["canonical_position"]) for residue in residues
                }
                coordinate = [float(value) for value in prediction["zn_xyz"]]
                if len(coordinate) != 3 or not np.isfinite(coordinate).all():
                    raise ValueError(f"Invalid MOM2 coordinate for {item.item_id}")
                score = float(prediction["rank_score"])
                if not np.isfinite(score) or score < 0:
                    raise ValueError(f"Invalid MOM2 rank_score for {item.item_id}")
                row = {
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
                    "prediction_id": f"MOM2|{input_sha}|{rank:03d}",
                    "rank": rank,
                    "native_score": score,
                    "native_score_name": "rank_score",
                    "native_score_higher_is_better": True,
                    "output_type": "residue_set",
                    "coordinate_x": coordinate[0],
                    "coordinate_y": coordinate[1],
                    "coordinate_z": coordinate[2],
                    "predicted_residue_positions_json": json.dumps(sorted(predicted)),
                    "predicted_residue_keys_json": json.dumps(
                        sorted(predicted_native)
                    ),
                    "predicted_metal_label": "ZN",
                    "metal_label_space": "element",
                    "metadata_json": json.dumps({
                        "predicted_residues": residues,
                        "n_ligands": int(prediction["n_ligands"]),
                        "involved_chains": str(prediction.get("involved_chains", "")),
                        "score_threshold_flags": {
                            label: score >= threshold for label, threshold in SCORE_THRESHOLDS.items()
                        },
                        "coordinate_is_secondary": True,
                    }, sort_keys=True),
                }
                predictions.append(row)
                item_predictions.append(row)
            emitted_inputs.add(input_sha)
        summary = {
            "item_id": item.item_id,
            "input_id": f"sha256:{input_sha}",
            "target_id": item.target_id,
            "site_id": item.site_id,
            "state": item.state,
            "status": item.status,
            "metal": item.metal,
            "qc_tier": item.qc_tier,
            "prediction_count": item.prediction_count,
            "runtime_seconds": item.runtime_seconds,
            "error": item.error,
        }
        summaries.append(summary)

    site_columns = [
        "schema_version", "model_id", "run_id", "dataset_id", "item_id", "input_id",
        "input_structure_sha256", "target_id", "site_id", "state", "prediction_id",
        "rank", "native_score", "native_score_name", "native_score_higher_is_better",
        "output_type", "coordinate_x", "coordinate_y", "coordinate_z",
        "predicted_residue_positions_json", "predicted_residue_keys_json",
        "predicted_metal_label", "metal_label_space", "metadata_json",
    ]
    result_frame = pd.DataFrame(predictions, columns=site_columns)
    summary_frame = pd.DataFrame(summaries)
    if not result_frame.empty and result_frame["prediction_id"].duplicated().any():
        raise AssertionError("MOM2 prediction_id must be unique")
    if len(summary_frame) != len(manifest) or summary_frame["item_id"].duplicated().any():
        raise AssertionError("MOM2 summary must contain one row per manifest item")
    atomic_csv(SITE_RESULTS, result_frame)
    atomic_csv(SITE_SUMMARY, summary_frame)

    status_counts = summary_frame["status"].value_counts().to_dict()
    complete = set(status_counts).issubset({"ok", "ok_no_predictions"})
    contract = {
        "schema_version": PREDICTION_SCHEMA_VERSION,
        "model_id": MODEL_ID,
        "run_id": RUN_ID,
        "dataset_id": DATASET_ID,
        "adapter_version": ADAPTER_VERSION,
        "native_output_type": "residue_set",
        "ranked_candidates": True,
        "native_score_name": "rank_score",
        "native_score_higher_is_better": True,
        "prediction_path": str(SITE_RESULTS),
        "prediction_sha256": sha256(SITE_RESULTS),
        "manifest_path": str(MANIFEST),
        "manifest_sha256": sha256(MANIFEST),
        "status_path": str(STATUS),
        "supported_metals": ["ZN"],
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
        "residue_number_maps_sha256": sha256(RESIDUE_MAPS),
        "fingerprint": run_fingerprint(),
        "score_thresholds": SCORE_THRESHOLDS,
        "status_counts": status_counts,
        "complete_without_failures_or_pending": complete,
        "native_predictions": len(result_frame),
        "outputs": {
            "site_results": {"path": str(SITE_RESULTS), "sha256": sha256(SITE_RESULTS)},
            "site_summary": {"path": str(SITE_SUMMARY), "sha256": sha256(SITE_SUMMARY)},
            "prediction_contract": {"path": str(PREDICTION_CONTRACT), "sha256": sha256(PREDICTION_CONTRACT)},
        },
        "formal_metrics": "retired from adapter; use the shared evaluator",
    }
    atomic_json(RUN_META, metadata)
    print(json.dumps(metadata, indent=2))
    print(f"STANDARDIZED_PREDICTIONS {len(result_frame)} -> {SITE_RESULTS}")
    print("FORMAL_EVALUATION code/3_evaluation/evaluation.py")


def status() -> None:
    if not MANIFEST.exists():
        print("MOM2 manifest does not exist; run prepare.")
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
    parser = argparse.ArgumentParser(description="ApoMetalBench MOM2 adapter")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("freeze")
    for command in ("prepare", "finalize", "status"):
        command_parser = subparsers.add_parser(command)
        command_parser.add_argument("--scope", choices=("pilot20", "full"), default="pilot20")
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--scope", choices=("pilot20", "full"), default="pilot20")
    run_parser.add_argument("--gpu", type=int, default=None)
    run_parser.add_argument("--max-inputs", type=int, default=None)
    run_parser.add_argument("--redo", choices=("none", "failed", "all"), default="none")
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
