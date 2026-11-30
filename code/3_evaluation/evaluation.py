#!/usr/bin/env python
"""Shared ApoMetalBench evaluation engine.

Model adapters export native predictions using ``apometalbench_prediction_v1``.
This module alone owns gold loading, the state-adapted canonical binding-site
neighborhood, matching, formal metrics, Top-k summaries, and paired
structural-state effects.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import re
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from tqdm.auto import tqdm


PROJECT = Path(__file__).resolve().parents[2]
PROCESSED = PROJECT / "data/processed/v1"
SIFTS_DIR = PROJECT / "data/raw/sifts_xml"
MMCIF_DIR = PROJECT / "data/raw/pdb_mmcif"
OUTPUT_DIR = PROJECT / "data/evaluation/v3_donor_hull_3A"

QC_PATH = PROCESSED / "apometalbench_qc_pass.csv"
NR30_PATH = PROCESSED / "apometalbench_nr30.csv"
OBSERVATIONS_PATH = PROCESSED / "site_observations.parquet"
DATASET_MANIFEST = PROCESSED / "dataset_manifest.json"
GOLD_PATH = OUTPUT_DIR / "gold_sites.parquet"
NEIGHBORHOOD_PATH = OUTPUT_DIR / "binding_site_neighborhoods.parquet"
CALIBRATION_PATH = OUTPUT_DIR / "neighborhood_calibration.csv"
PREDICTIONS_PATH = OUTPUT_DIR / "standardized_predictions.parquet"
SITE_METRICS_PATH = OUTPUT_DIR / "site_level_metrics.parquet"
SUMMARY_PATH = OUTPUT_DIR / "metrics_by_model_state.csv"
PAIRED_PATH = OUTPUT_DIR / "paired_state_effects.csv"
EVALUATION_MANIFEST = OUTPUT_DIR / "evaluation_manifest.json"

PREDICTION_SCHEMA_VERSION = "apometalbench_prediction_v1"
EVALUATION_VERSION = "apometalbench_evaluation_v3_uniform3A_hull3A"
NEIGHBORHOOD_VERSION = "uniform_3A_donor_hull_v1"
STATE_ORDER = ("holo", "apo", "afdb")
REFERENCE_SITE_SHELL_A = 3.0
CANDIDATE_NEIGHBORHOOD_RADII_A = (4.0, 5.0, 6.0)
CALIBRATION_COVERAGE_THRESHOLDS = (0.25, 1 / 3, 0.40, 0.50, 0.60, 2 / 3, 0.75, 0.80)
MIN_NEIGHBORHOOD_OVERLAP = 2
CALIBRATION_SPLIT_FRACTION = 0.70
DECOY_SHIFT_RADII_A = (8.0, 12.0)
RESIDUE_JACCARD_THRESHOLD = 0.5
RESIDUE_MIN_OVERLAP = 2
TOP_K = (1, 3, 5, 10)
COMPLETED_STATUSES = {"ok", "ok_no_predictions"}
_RESNUM_RE = re.compile(r"^(-?\d+)([A-Za-z]?)$")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_hash(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def atomic_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def atomic_parquet(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_parquet(temporary, index=False, engine="pyarrow")
    temporary.replace(path)


def residue_key(text: str):
    match = _RESNUM_RE.match(str(text).strip())
    return (int(match.group(1)), match.group(2).upper()) if match else None


def parse_int_set(value: object, separator: str = ";") -> set[int]:
    if value is None:
        return set()
    if isinstance(value, (list, tuple, set, np.ndarray)):
        values = value
    else:
        text = str(value).strip()
        if not text:
            return set()
        if text.startswith("["):
            try:
                values = json.loads(text)
            except json.JSONDecodeError:
                values = text.split(separator)
        else:
            values = text.split(separator)
    result = set()
    for item in values:
        try:
            result.add(int(item))
        except (TypeError, ValueError):
            continue
    return result


def _is_hydrogen(atom_name: str, element: str) -> bool:
    return str(element).strip().upper() == "H" or str(atom_name).strip().upper().startswith("H")


def parse_protein_pdb(path: str | Path) -> dict[tuple[int, str], np.ndarray]:
    """Read observed protein heavy atoms and resolve altlocs deterministically."""
    selected = {}
    with Path(path).open("rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.startswith("ATOM  ") or len(line) < 54:
                continue
            atom_name = line[12:16].strip()
            element = line[76:78].strip() if len(line) >= 78 else atom_name[:1]
            if _is_hydrogen(atom_name, element):
                continue
            try:
                key = (int(line[22:26]), line[26].strip().upper())
                xyz = np.array([float(line[30:38]), float(line[38:46]), float(line[46:54])], dtype=float)
                occupancy = float(line[54:60]) if line[54:60].strip() else 0.0
            except ValueError:
                continue
            altloc = line[16].strip().upper()
            alt_rank = 2 if altloc == "" else (1 if altloc == "A" else 0)
            rank = (occupancy, alt_rank)
            slot = (key, atom_name)
            if slot not in selected or rank > selected[slot][0]:
                selected[slot] = (rank, xyz)
    residues = {}
    for (key, _), (_, xyz) in selected.items():
        residues.setdefault(key, []).append(xyz)
    return {key: np.vstack(coords) for key, coords in residues.items() if coords}


@lru_cache(maxsize=8192)
def sifts_author_to_uniprot(pdb_id: str, chain_id: str, accession: str) -> dict:
    path = SIFTS_DIR / f"{pdb_id.lower()}.xml.gz"
    if not path.exists():
        raise FileNotFoundError(path)
    mapping = {}
    ambiguous = set()
    with gzip.open(path, "rb") as handle:
        for _, elem in ET.iterparse(handle, events=("end",)):
            if elem.tag.rsplit("}", 1)[-1] != "residue":
                continue
            pdb_ref = None
            uni_ref = None
            for child in elem:
                if child.tag.rsplit("}", 1)[-1] != "crossRefDb":
                    continue
                source = child.attrib.get("dbSource")
                if source == "PDB" and child.attrib.get("dbChainId") == str(chain_id):
                    pdb_ref = child.attrib.get("dbResNum")
                elif source == "UniProt" and child.attrib.get("dbAccessionId") == str(accession):
                    uni_ref = child.attrib.get("dbResNum")
            key = residue_key(pdb_ref) if pdb_ref is not None else None
            if key is not None and uni_ref is not None:
                try:
                    canonical = int(uni_ref)
                except ValueError:
                    canonical = None
                if canonical is not None:
                    if key in mapping and mapping[key] != canonical:
                        ambiguous.add(key)
                    else:
                        mapping[key] = canonical
            elem.clear()
    for key in ambiguous:
        mapping.pop(key, None)
    return mapping


def _canonicalize_author_atoms(
    author: dict[tuple[int, str], np.ndarray],
    pdb_id: str,
    chain_id: str,
    accession: str,
    reference_point: np.ndarray | None = None,
) -> tuple[dict[int, np.ndarray], dict[str, int]]:
    mapping = sifts_author_to_uniprot(str(pdb_id), str(chain_id), str(accession))
    candidates = {}
    for key, coords in author.items():
        position = mapping.get(key)
        if position is not None:
            candidates.setdefault(position, []).append((key, coords))
    canonical = {}
    duplicate_positions = 0
    resolved_by_reference = 0
    deterministic_duplicate_resolution = 0
    for position, choices in sorted(candidates.items()):
        if len(choices) == 1:
            canonical[position] = choices[0][1]
        else:
            duplicate_positions += 1
            if reference_point is not None:
                canonical[position] = min(
                    choices,
                    key=lambda item: float(np.min(np.linalg.norm(item[1] - np.asarray(reference_point), axis=1))),
                )[1]
                resolved_by_reference += 1
            else:
                canonical[position] = sorted(choices, key=lambda item: (-len(item[1]), item[0]))[0][1]
                deterministic_duplicate_resolution += 1
    stats = {
        "duplicate_positions": duplicate_positions,
        "resolved_by_reference": resolved_by_reference,
        "deterministic_duplicate_resolution": deterministic_duplicate_resolution,
    }
    return canonical, stats


def canonical_experimental_atoms_from_pdb(
    path: str | Path,
    pdb_id: str,
    chain_id: str,
    accession: str,
    reference_point: np.ndarray | None = None,
) -> tuple[dict[int, np.ndarray], dict[str, int]]:
    return _canonicalize_author_atoms(
        parse_protein_pdb(path), pdb_id, chain_id, accession, reference_point=reference_point
    )


def canonical_experimental_atoms_from_mmcif(
    pdb_id: str,
    chain_id: str,
    accession: str,
    reference_point: np.ndarray | None = None,
) -> tuple[dict[int, np.ndarray], dict[str, int]]:
    path = MMCIF_DIR / f"{str(pdb_id).lower()}.cif"
    structure = gemmi.read_structure(str(path))
    if len(structure) == 0:
        raise ValueError(f"mmcif_has_no_model:{pdb_id}")
    chain = next((candidate for candidate in structure[0] if candidate.name == str(chain_id)), None)
    if chain is None:
        raise KeyError(f"chain_not_found:{pdb_id}:{chain_id}")
    selected = {}
    for residue in chain:
        key = (int(residue.seqid.num), str(residue.seqid.icode).strip().upper())
        for atom in residue:
            atom_name = str(atom.name).strip()
            element = str(atom.element.name)
            if _is_hydrogen(atom_name, element):
                continue
            altloc = str(atom.altloc).strip().upper().replace("\x00", "")
            alt_rank = 2 if altloc == "" else (1 if altloc == "A" else 0)
            rank = (float(atom.occ), alt_rank)
            slot = (key, atom_name)
            xyz = np.array([atom.pos.x, atom.pos.y, atom.pos.z], dtype=float)
            if slot not in selected or rank > selected[slot][0]:
                selected[slot] = (rank, xyz)
    author = {}
    for (key, _), (_, xyz) in selected.items():
        author.setdefault(key, []).append(xyz)
    author = {key: np.vstack(coords) for key, coords in author.items() if coords}
    return _canonicalize_author_atoms(
        author, pdb_id, chain_id, accession, reference_point=reference_point
    )


def canonical_afdb_atoms(path: str | Path) -> dict[int, np.ndarray]:
    author = parse_protein_pdb(path)
    canonical = {}
    duplicates = set()
    for (position, insertion), coords in author.items():
        if insertion:
            continue
        if position in canonical:
            duplicates.add(position)
        else:
            canonical[position] = coords
    for position in duplicates:
        canonical.pop(position, None)
    return canonical


def _adjust_gold_to_site_image(
    pdb_id: str,
    gold: np.ndarray,
    canonical_atoms: dict[int, np.ndarray],
    donor_positions: set[int],
) -> tuple[np.ndarray, float]:
    reference_atoms = [
        canonical_atoms[position]
        for position in sorted(donor_positions)
        if position in canonical_atoms and len(canonical_atoms[position])
    ]
    if not reference_atoms:
        raise ValueError("no_mapped_direct_donor_atoms_for_gold_image")
    reference = np.vstack(reference_atoms).mean(axis=0)
    structure = gemmi.read_structure(str(MMCIF_DIR / f"{str(pdb_id).lower()}.cif"))
    nearest = structure.cell.find_nearest_pbc_position(
        gemmi.Position(*reference), gemmi.Position(*np.asarray(gold, dtype=float)), 0
    )
    adjusted = np.array([nearest.x, nearest.y, nearest.z], dtype=float)
    return adjusted, float(np.linalg.norm(adjusted - np.asarray(gold, dtype=float)))


def _encode_residue_atoms(atoms: dict[int, np.ndarray], positions: list[int]) -> str:
    payload = {str(position): np.asarray(atoms[position], dtype=float).tolist() for position in positions}
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


@lru_cache(maxsize=65536)
def _decode_residue_atoms(payload: str) -> dict[int, np.ndarray]:
    decoded = json.loads(str(payload))
    return {int(position): np.asarray(coords, dtype=float) for position, coords in decoded.items()}


def neighborhood_fingerprint() -> str:
    inputs = {
        "neighborhood_version": NEIGHBORHOOD_VERSION,
        "qc_sha256": sha256(QC_PATH),
        "dataset_manifest_sha256": sha256(DATASET_MANIFEST) if DATASET_MANIFEST.exists() else "missing",
        "reference_site_shell_A": REFERENCE_SITE_SHELL_A,
        "candidate_neighborhood_radii_A": CANDIDATE_NEIGHBORHOOD_RADII_A,
        "minimum_overlap": MIN_NEIGHBORHOOD_OVERLAP,
        "donor_gold_sha256": sha256(OUTPUT_DIR / "gold/evaluation_gold.parquet"),
        "donor_hulls_sha256": sha256(OUTPUT_DIR / "gold/donor_hulls.parquet"),
    }
    return stable_hash(inputs)


def calibration_fingerprint() -> str:
    return stable_hash({
        "neighborhood_fingerprint": neighborhood_fingerprint(),
        "observations_sha256": sha256(OBSERVATIONS_PATH),
        "candidate_radii_A": CANDIDATE_NEIGHBORHOOD_RADII_A,
        "coverage_thresholds": CALIBRATION_COVERAGE_THRESHOLDS,
        "minimum_overlap": MIN_NEIGHBORHOOD_OVERLAP,
        "split_fraction": CALIBRATION_SPLIT_FRACTION,
        "decoy_shift_radii_A": DECOY_SHIFT_RADII_A,
        "decoy_directions": [direction.tolist() for direction in _calibration_directions()],
    })


def load_dataset_gold() -> pd.DataFrame:
    qc = pd.read_csv(QC_PATH, keep_default_na=False)
    nr30 = pd.read_csv(NR30_PATH, keep_default_na=False)
    if not qc["site_id"].is_unique:
        raise AssertionError("QC-pass site_id must be unique")
    if not set(nr30["site_id"]).issubset(set(qc["site_id"])):
        raise AssertionError("NR30 must be a subset of QC-pass")
    qc["in_nr30"] = qc["site_id"].isin(set(nr30["site_id"]))
    keep = [
        "entry_key", "site_id", "site_family_id", "metal", "uniprot_accession", "canonical_donor_signature",
        "qc_tier", "in_nr30", "pdb_id", "metal_chain", "selected_apo_pdb_id",
        "selected_apo_chain", "holo_input_pdb", "apo_input_pdb", "afdb_input_pdb",
        "gold_metal_x", "gold_metal_y", "gold_metal_z",
    ]
    missing = [column for column in keep if column not in qc.columns]
    if missing:
        raise KeyError(f"QC-pass missing required evaluation columns: {missing}")
    return qc[keep].copy()


def load_gold() -> pd.DataFrame:
    path = OUTPUT_DIR / "gold/evaluation_gold.parquet"
    if not path.exists():
        raise RuntimeError("Build donor_hull_gold.py assets before evaluation")
    gold = pd.read_parquet(path).copy()
    regions = pd.read_parquet(OUTPUT_DIR / "gold/donor_hulls.parquet")
    complete = regions.assign(ok=regions.status.eq("ok")).groupby("site_id").ok.sum()
    gold["_complete_states"] = gold.site_id.map(complete).fillna(0)
    gold["_green"] = gold.qc_tier.eq("green")
    selected = gold[gold.gold_status.eq("ok")].sort_values(
        ["_complete_states","_green","site_id"], ascending=[False,False,True]
    ).drop_duplicates(["uniprot_accession","metal","canonical_donor_signature"])
    gold["evaluation_identity_selected"] = gold.site_id.isin(selected.site_id)
    gold.loc[~gold.evaluation_identity_selected, "canonical_donor_signature"] = ""
    return gold

def build_site_neighborhood(row: dict) -> list[dict]:
    base = {
        "neighborhood_protocol_version": NEIGHBORHOOD_VERSION,
        "neighborhood_fingerprint": row["_neighborhood_fingerprint"],
        "site_id": row["site_id"],
        "site_family_id": row["site_family_id"],
        "metal": row["metal"],
        "uniprot_accession": row["uniprot_accession"],
        "in_nr30": bool(row["in_nr30"]),
        "holo_pdb_id": row["pdb_id"],
        "apo_pdb_id": row["selected_apo_pdb_id"],
        "reference_site_shell_A": REFERENCE_SITE_SHELL_A,
    }
    try:
        raw_gold = np.array(
            [row["gold_metal_x"], row["gold_metal_y"], row["gold_metal_z"]], dtype=float
        )
        donor_positions = parse_int_set(row["canonical_donor_signature"])
        if len(donor_positions) < RESIDUE_MIN_OVERLAP:
            raise ValueError(f"insufficient_direct_donor_residues:{len(donor_positions)}")
        holo, holo_stats = canonical_experimental_atoms_from_pdb(
            row["holo_input_pdb"], row["pdb_id"], row["metal_chain"], row["uniprot_accession"],
            reference_point=raw_gold,
        )
        gold, image_shift = _adjust_gold_to_site_image(
            row["pdb_id"], raw_gold, holo, donor_positions
        )
        holo, holo_stats = canonical_experimental_atoms_from_pdb(
            row["holo_input_pdb"], row["pdb_id"], row["metal_chain"], row["uniprot_accession"],
            reference_point=gold,
        )
        apo, apo_stats = canonical_experimental_atoms_from_pdb(
            row["apo_input_pdb"], row["selected_apo_pdb_id"], row["selected_apo_chain"],
            row["uniprot_accession"],
        )
        afdb = canonical_afdb_atoms(row["afdb_input_pdb"])
        reference_positions = {
            position
            for position, coords in holo.items()
            if float(np.min(np.linalg.norm(coords - gold, axis=1))) <= REFERENCE_SITE_SHELL_A
        } | donor_positions
        common_positions = sorted(reference_positions & set(holo) & set(apo) & set(afdb))
        missing_donors = donor_positions - set(common_positions)
        if missing_donors:
            raise ValueError(f"direct_donors_missing_from_common_states:{sorted(missing_donors)}")
        if len(common_positions) < MIN_NEIGHBORHOOD_OVERLAP:
            raise ValueError(f"insufficient_common_site_residues:{len(common_positions)}")
        base.update({
            "reference_site_residue_count": len(reference_positions),
            "common_site_residue_count": len(common_positions),
            "dropped_noncommon_site_residue_count": len(reference_positions - set(common_positions)),
            "site_residue_positions_json": json.dumps(common_positions, separators=(",", ":")),
            "direct_donor_positions_json": json.dumps(sorted(donor_positions), separators=(",", ":")),
            "gold_periodic_image_shift_A": image_shift,
            "gold_reference_x": float(gold[0]),
            "gold_reference_y": float(gold[1]),
            "gold_reference_z": float(gold[2]),
            "holo_mapping_duplicate_positions": holo_stats["duplicate_positions"],
            "apo_mapping_duplicate_positions": apo_stats["duplicate_positions"],
        })
        rows = []
        for state, atoms in (("holo", holo), ("apo", apo), ("afdb", afdb)):
            record = dict(base)
            record.update({
                "state": state,
                "neighborhood_status": "ok",
                "neighborhood_error": "",
                "residue_atom_coordinates_json": _encode_residue_atoms(atoms, common_positions),
            })
            if state == "holo":
                score = score_neighborhood_point(gold, atoms, common_positions, donor_positions, REFERENCE_SITE_SHELL_A)
                record["holo_gold_self_coverage"] = score["coverage"]
            else:
                record["holo_gold_self_coverage"] = np.nan
            rows.append(record)
        return rows
    except Exception as exc:
        error = f"{type(exc).__name__}:{exc}"
        rows = []
        for state in STATE_ORDER:
            record = dict(base)
            record.update({
                "state": state,
                "neighborhood_status": "error",
                "neighborhood_error": error,
                "reference_site_residue_count": 0,
                "common_site_residue_count": 0,
                "dropped_noncommon_site_residue_count": 0,
                "site_residue_positions_json": "[]",
                "direct_donor_positions_json": "[]",
                "residue_atom_coordinates_json": "{}",
                "gold_periodic_image_shift_A": np.nan,
                "gold_reference_x": np.nan,
                "gold_reference_y": np.nan,
                "gold_reference_z": np.nan,
                "holo_gold_self_coverage": np.nan,
            })
            rows.append(record)
        return rows


def neighborhood_cache_valid(frame: pd.DataFrame, gold: pd.DataFrame, fingerprint: str) -> bool:
    required = {"site_id", "state", "neighborhood_status", "neighborhood_fingerprint"}
    if not required.issubset(frame.columns):
        return False
    return (
        len(frame) == 3 * len(gold)
        and not frame.duplicated(["site_id", "state"]).any()
        and set(frame["site_id"]) == set(gold["site_id"])
        and set(frame["state"]) == set(STATE_ORDER)
        and frame["neighborhood_fingerprint"].nunique() == 1
        and str(frame["neighborhood_fingerprint"].iloc[0]) == fingerprint
    )


def build_neighborhoods(redo: str = "none", workers: int | None = None) -> pd.DataFrame:
    gold = load_gold()
    source = pd.read_parquet(OUTPUT_DIR / "gold/donor_hulls.parquet")
    fingerprint = neighborhood_fingerprint()
    records = []
    lookup = gold.set_index("site_id")
    for r in source.to_dict("records"):
        g = lookup.loc[r["site_id"]]
        positions = sorted(parse_int_set(g.canonical_donor_signature))
        selected = bool(g.evaluation_identity_selected)
        ok = r["status"] == "ok" and selected
        vertices = json.loads(r["vertices_json"]) if ok else []
        identities = json.loads(r.get("donor_atom_identities_json") or "[]") if ok else []
        atoms = {}
        for identity, xyz in zip(identities, vertices):
            atoms.setdefault(str(identity[0]), []).append(xyz)
        record = dict(r)
        record.update(neighborhood_protocol_version=NEIGHBORHOOD_VERSION,
            neighborhood_fingerprint=fingerprint,
            neighborhood_status="ok" if ok else "error",
            neighborhood_error=r["error"] if selected else "excluded_or_merged_3A_identity",
            hull_vertices_json=json.dumps(vertices),
            site_residue_positions_json=json.dumps(positions),
            direct_donor_positions_json=json.dumps(positions),
            residue_atom_coordinates_json=json.dumps(atoms),
            reference_site_residue_count=len(positions), common_site_residue_count=len(positions) if ok else 0,
            dropped_noncommon_site_residue_count=0, gold_periodic_image_shift_A=g.get("gold_periodic_image_shift_A",np.nan))
        for c in "xyz": record["gold_reference_"+c]=g.get("gold_evaluation_"+c,np.nan)
        records.append(record)
    result = pd.DataFrame(records)
    assert neighborhood_cache_valid(result,gold,fingerprint)
    atomic_parquet(GOLD_PATH,gold)
    atomic_parquet(NEIGHBORHOOD_PATH,result)
    return result

def score_neighborhood_point(
    point: np.ndarray,
    residue_atoms: dict[int, np.ndarray],
    site_positions: list[int],
    donor_positions: set[int],
    radius_A: float,
) -> dict[str, float | int]:
    distances = []
    observed_positions = []
    point = np.asarray(point, dtype=float)
    for position in site_positions:
        coords = residue_atoms.get(int(position))
        if coords is None or len(coords) == 0:
            continue
        observed_positions.append(int(position))
        distances.append(float(np.min(np.linalg.norm(np.asarray(coords) - point, axis=1))))
    if not observed_positions:
        return {
            "coverage": np.nan,
            "overlap": 0,
            "donor_coverage": np.nan,
            "donor_overlap": 0,
            "mean_min_distance_A": np.nan,
        }
    within = {
        position for position, distance in zip(observed_positions, distances) if distance <= radius_A
    }
    observed_donors = donor_positions & set(observed_positions)
    donor_overlap = len(within & observed_donors)
    return {
        "coverage": len(within) / len(observed_positions),
        "overlap": len(within),
        "donor_coverage": donor_overlap / len(observed_donors) if observed_donors else np.nan,
        "donor_overlap": donor_overlap,
        "mean_min_distance_A": float(np.mean(distances)),
    }


def _calibration_directions() -> list[np.ndarray]:
    directions = []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            vector = np.zeros(3)
            vector[axis] = sign
            directions.append(vector)
    for x in (-1.0, 1.0):
        for y in (-1.0, 1.0):
            for z in (-1.0, 1.0):
                vector = np.array([x, y, z], dtype=float)
                directions.append(vector / np.linalg.norm(vector))
    return directions


def _calibration_case(row: dict) -> list[dict]:
    try:
        gold = np.array([row["gold_metal_x"], row["gold_metal_y"], row["gold_metal_z"]], dtype=float)
        donors = parse_int_set(row["canonical_donor_signature"])
        site_positions = parse_int_set(row["site_residue_positions_json"])
        atoms, _ = canonical_experimental_atoms_from_mmcif(
            row["pdb_id"], row["metal_chain"], row["uniprot_accession"], reference_point=gold
        )
        gold, _ = _adjust_gold_to_site_image(row["pdb_id"], gold, atoms, donors)
        if not donors.issubset(atoms):
            raise ValueError(f"alternate_holo_missing_donors:{sorted(donors - set(atoms))}")
        observed_positions = sorted(site_positions & set(atoms))
        if len(observed_positions) < MIN_NEIGHBORHOOD_OVERLAP:
            raise ValueError(f"alternate_holo_insufficient_site_residues:{len(observed_positions)}")
        rows = []
        for radius in CANDIDATE_NEIGHBORHOOD_RADII_A:
            score = score_neighborhood_point(gold, atoms, observed_positions, donors, radius)
            rows.append({
                "site_id": row["site_id"],
                "site_family_id": row["site_family_id"],
                "candidate_radius_A": radius,
                "label": "real_alternate_holo_metal",
                **score,
            })
            for shift_radius in DECOY_SHIFT_RADII_A:
                for direction_index, direction in enumerate(_calibration_directions()):
                    decoy = gold + shift_radius * direction
                    score = score_neighborhood_point(decoy, atoms, observed_positions, donors, radius)
                    rows.append({
                        "site_id": row["site_id"],
                        "site_family_id": row["site_family_id"],
                        "candidate_radius_A": radius,
                        "label": "shifted_decoy",
                        "decoy_shift_A": shift_radius,
                        "decoy_direction_index": direction_index,
                        **score,
                    })
        return rows
    except Exception as exc:
        return [{
            "site_id": row["site_id"],
            "site_family_id": row["site_family_id"],
            "label": "calibration_error",
            "calibration_error": f"{type(exc).__name__}:{exc}",
        }]


def _is_calibration_site(site_family_id: str) -> bool:
    fraction = int(stable_hash(str(site_family_id))[:8], 16) / float(16**8)
    return fraction < CALIBRATION_SPLIT_FRACTION


def calibrate_neighborhood_rule(
    neighborhoods: pd.DataFrame,
    gold: pd.DataFrame,
    workers: int | None = None,
) -> tuple[pd.DataFrame, dict[str, float]]:
    observations = pd.read_parquet(OBSERVATIONS_PATH)
    observations = observations[
        observations["site_id"].isin(set(gold["site_id"]))
        & observations["qc_pass"].astype(bool)
    ].copy()
    representative_entries = gold.set_index("site_id")["entry_key"].to_dict()
    observations = observations[
        observations.apply(
            lambda row: str(row["entry_key"]) != str(representative_entries.get(row["site_id"], "")),
            axis=1,
        )
    ]
    observations = observations.sort_values(["site_id", "observation_rank", "entry_key"]).drop_duplicates("site_id")
    reference = neighborhoods[
        neighborhoods["state"].eq("holo") & neighborhoods["neighborhood_status"].eq("ok")
    ][["site_id", "site_family_id", "site_residue_positions_json"]]
    cases = observations.merge(reference, on=["site_id", "site_family_id"], how="inner", validate="one_to_one")
    cases = cases.merge(
        gold[["site_id", "uniprot_accession", "canonical_donor_signature"]],
        on="site_id",
        how="inner",
        validate="one_to_one",
        suffixes=("", "_gold"),
    )
    cases["canonical_donor_signature"] = cases["canonical_donor_signature_gold"]
    workers = workers or min(12, max(1, (os.cpu_count() or 4) // 2))
    raw_rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(_calibration_case, row) for row in cases.to_dict("records")]
        for future in tqdm(as_completed(futures), total=len(futures), desc="Neighborhood calibration"):
            raw_rows.extend(future.result())
    raw = pd.DataFrame(raw_rows)
    valid = raw[raw["label"].isin(["real_alternate_holo_metal", "shifted_decoy"])].copy()
    if valid.empty or not valid["label"].eq("real_alternate_holo_metal").any():
        errors = raw.loc[raw["label"].eq("calibration_error"), "calibration_error"].value_counts().head(10)
        raise RuntimeError(f"no_valid_neighborhood_calibration_cases:{errors.to_dict()}")
    valid["split"] = valid["site_family_id"].map(
        lambda value: "calibration" if _is_calibration_site(value) else "validation"
    )
    summary_rows = []
    for radius in CANDIDATE_NEIGHBORHOOD_RADII_A:
        radius_rows = valid[valid["candidate_radius_A"].eq(radius)]
        for threshold in CALIBRATION_COVERAGE_THRESHOLDS:
            for split in ("calibration", "validation"):
                group = radius_rows[radius_rows["split"].eq(split)]
                positive = group[group["label"].eq("real_alternate_holo_metal")]
                decoy = group[group["label"].eq("shifted_decoy")]
                positive_hit = positive["coverage"].ge(threshold) & positive["overlap"].ge(
                    MIN_NEIGHBORHOOD_OVERLAP
                )
                decoy_hit = decoy["coverage"].ge(threshold) & decoy["overlap"].ge(
                    MIN_NEIGHBORHOOD_OVERLAP
                )
                sensitivity = float(positive_hit.mean()) if len(positive) else np.nan
                specificity = float((~decoy_hit).mean()) if len(decoy) else np.nan
                summary_rows.append({
                    "neighborhood_version": NEIGHBORHOOD_VERSION,
                    "calibration_fingerprint": calibration_fingerprint(),
                    "candidate_radius_A": radius,
                    "coverage_threshold": threshold,
                    "minimum_overlap": MIN_NEIGHBORHOOD_OVERLAP,
                    "split": split,
                    "positive_sites": len(positive),
                    "decoy_points": len(decoy),
                    "sensitivity": sensitivity,
                    "specificity": specificity,
                    "balanced_accuracy": (sensitivity + specificity) / 2,
                    "calibration_error_sites": int(raw["label"].eq("calibration_error").sum()),
                })
    summary = pd.DataFrame(summary_rows)
    calibration = summary[summary["split"].eq("calibration")].copy()
    selected = calibration.sort_values(
        ["balanced_accuracy", "specificity", "sensitivity", "coverage_threshold", "candidate_radius_A"],
        ascending=[False, False, False, False, True],
    ).iloc[0]
    summary["selected_rule"] = (
        summary["candidate_radius_A"].eq(selected["candidate_radius_A"])
        & summary["coverage_threshold"].eq(selected["coverage_threshold"])
    )
    atomic_csv(CALIBRATION_PATH, summary)
    rule = {
        "candidate_radius_A": float(selected["candidate_radius_A"]),
        "coverage_threshold": float(selected["coverage_threshold"]),
        "minimum_overlap": int(MIN_NEIGHBORHOOD_OVERLAP),
    }
    validation = summary[
        summary["selected_rule"] & summary["split"].eq("validation")
    ].iloc[0]
    print(
        "NEIGHBORHOOD_RULE "
        f"radius={rule['candidate_radius_A']:.1f}A coverage>={rule['coverage_threshold']:.3f} "
        f"overlap>={rule['minimum_overlap']} "
        f"validation_sensitivity={validation['sensitivity']:.3f} "
        f"validation_specificity={validation['specificity']:.3f}"
    )
    return summary, rule


def load_or_calibrate_neighborhood_rule(neighborhoods, gold, workers=None, redo=False):
    rule = {"candidate_radius_A":3.0,"hull_tolerance_A":3.0,
            "coverage_threshold":float("nan"),"minimum_overlap":2,
            "selection":"user_fixed_uniform3A_identity_and_hull3A"}
    calibration = pd.DataFrame([{"rule":"donor_hull_3A","selection":"user_fixed","identity_cutoff_A":3.0,"hull_tolerance_A":3.0}])
    atomic_csv(CALIBRATION_PATH,calibration)
    return calibration,rule

def discover_contracts(models: set[str] | None = None, run_id: str | None = None) -> list[dict]:
    contracts = []
    for path in sorted((PROJECT / "data/model_outputs").glob("*/*/prediction_contract.json")):
        contract = json.loads(path.read_text(encoding="utf-8"))
        contract["_contract_path"] = str(path)
        model = str(contract.get("model_id", ""))
        if models and model.lower() not in models:
            continue
        if run_id and str(contract.get("run_id")) != run_id:
            continue
        if contract.get("schema_version") != PREDICTION_SCHEMA_VERSION:
            raise ValueError(f"unsupported prediction schema in {path}: {contract.get('schema_version')}")
        prediction_path = Path(contract["prediction_path"])
        manifest_path = Path(contract["manifest_path"])
        status_path = Path(contract["status_path"])
        for required in (prediction_path, manifest_path, status_path):
            if not required.exists():
                raise FileNotFoundError(required)
        if sha256(prediction_path) != contract["prediction_sha256"]:
            raise ValueError(f"prediction checksum mismatch: {prediction_path}")
        if sha256(manifest_path) != contract["manifest_sha256"]:
            raise ValueError(f"manifest checksum mismatch: {manifest_path}")
        contracts.append(contract)
    if models:
        found = {contract["model_id"].lower() for contract in contracts}
        missing = sorted(models - found)
        if missing:
            raise FileNotFoundError(f"no prediction contract found for models: {missing}")
    if not contracts:
        raise FileNotFoundError("no prediction contracts discovered")
    keys = [(contract["model_id"], contract["run_id"]) for contract in contracts]
    if len(keys) != len(set(keys)):
        raise ValueError(f"duplicate model/run contracts: {keys}")
    return contracts


def input_sha(row: pd.Series) -> str:
    value = str(row.get("input_sha256", "")).strip()
    return value or sha256(Path(row["input_pdb"]))


def load_contract_data(contracts: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    prediction_frames = []
    input_frames = []
    required_prediction_columns = {
        "schema_version", "model_id", "run_id", "dataset_id", "item_id", "input_id",
        "input_structure_sha256", "site_id", "state", "prediction_id", "rank", "native_score",
        "native_score_name", "native_score_higher_is_better", "output_type", "coordinate_x",
        "coordinate_y", "coordinate_z", "predicted_residue_positions_json",
        "predicted_residue_keys_json", "predicted_metal_label", "metal_label_space", "metadata_json",
    }
    for contract in contracts:
        predictions = pd.read_csv(contract["prediction_path"], keep_default_na=False)
        missing = required_prediction_columns - set(predictions.columns)
        if missing:
            raise KeyError(f"{contract['model_id']} predictions missing columns: {sorted(missing)}")
        if len(predictions) and predictions["prediction_id"].duplicated().any():
            raise AssertionError(f"duplicate prediction_id: {contract['model_id']}")
        prediction_frames.append(predictions)

        manifest = pd.read_csv(contract["manifest_path"], keep_default_na=False)
        status = pd.read_csv(contract["status_path"], keep_default_na=False)
        status_columns = [column for column in ("item_id", "status", "error") if column in status.columns]
        if "item_id" not in status_columns or "status" not in status_columns:
            raise KeyError(f"status table lacks item_id/status: {contract['status_path']}")
        if status["item_id"].duplicated().any():
            raise AssertionError(f"duplicate item status: {contract['model_id']}")
        merged = manifest.merge(status[status_columns], on="item_id", how="left", validate="one_to_one")
        if merged["status"].astype(str).eq("").any():
            raise AssertionError(f"missing input status: {contract['model_id']}")
        merged["input_structure_sha256"] = merged.apply(input_sha, axis=1)
        merged["input_id"] = "sha256:" + merged["input_structure_sha256"].astype(str)
        merged["model_id"] = contract["model_id"]
        merged["run_id"] = contract["run_id"]
        merged["dataset_id"] = contract["dataset_id"]
        merged["native_output_type"] = contract["native_output_type"]
        merged["support_scope"] = json.dumps(
            contract.get("supported_metals", contract.get("supported_metal_scope", "not_declared")),
            sort_keys=True,
        )
        merged = merged.rename(columns={"status": "input_status", "error": "input_error"})
        if "input_error" not in merged:
            merged["input_error"] = ""
        input_frames.append(merged[[
            "model_id", "run_id", "dataset_id", "item_id", "input_id", "input_structure_sha256",
            "site_id", "site_family_id", "state", "metal", "input_pdb", "input_status", "input_error",
            "native_output_type", "support_scope",
        ]])
    predictions = pd.concat(prediction_frames, ignore_index=True) if prediction_frames else pd.DataFrame()
    inputs = pd.concat(input_frames, ignore_index=True)
    if len(predictions):
        valid_items = set(inputs["item_id"])
        if not set(predictions["item_id"]).issubset(valid_items):
            raise AssertionError("predictions contain unknown item_id")
        expected_input = inputs.set_index("item_id")["input_id"].to_dict()
        mismatch = predictions.apply(lambda row: expected_input.get(row["item_id"]) != row["input_id"], axis=1)
        if mismatch.any():
            raise AssertionError("prediction input_id does not match manifest file checksum")
    return predictions, inputs


def deduplicate_input_predictions(predictions: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    if predictions.empty:
        return predictions, 0
    signature = [
        "model_id", "run_id", "input_id", "state", "rank", "native_score", "output_type",
        "coordinate_x", "coordinate_y", "coordinate_z", "predicted_residue_positions_json",
        "predicted_metal_label", "metadata_json",
    ]
    before = len(predictions)
    result = predictions.sort_values(["model_id", "run_id", "input_id", "state", "rank", "prediction_id"]).drop_duplicates(signature)
    return result.reset_index(drop=True), before - len(result)


def score_candidate_pairs(
    predictions: pd.DataFrame,
    sites: pd.DataFrame,
    neighborhood_rule: dict[str, float],
) -> pd.DataFrame:
    if predictions.empty:
        return pd.DataFrame()
    pred = predictions.drop(columns=["site_id", "target_id"], errors="ignore").rename(columns={"item_id": "prediction_item_id"})
    pairs = pred.merge(
        sites,
        on=["model_id", "run_id", "input_id", "state"],
        how="inner",
        validate="many_to_many",
    )
    pairs["hull_distance_A"] = np.nan
    pairs["neighborhood_coverage"] = np.nan
    pairs["neighborhood_overlap"] = 0
    pairs["neighborhood_donor_coverage"] = np.nan
    pairs["neighborhood_donor_overlap"] = 0
    pairs["neighborhood_mean_min_distance_A"] = np.nan
    coordinate_mask = pairs["output_type"].eq("coordinate") & pairs["neighborhood_status"].eq("ok")
    for index in pairs.index[coordinate_mask]:
        point = pairs.loc[index, ["coordinate_x", "coordinate_y", "coordinate_z"]].to_numpy(float)
        from site_definition_revision import hull_distance
        pairs.at[index, "hull_distance_A"] = hull_distance(point, json.loads(pairs.at[index, "hull_vertices_json"]))
        atoms = _decode_residue_atoms(pairs.at[index, "residue_atom_coordinates_json"])
        positions = sorted(parse_int_set(pairs.at[index, "site_residue_positions_json"]))
        donors = parse_int_set(pairs.at[index, "direct_donor_positions_json"])
        score = score_neighborhood_point(
            point,
            atoms,
            positions,
            donors,
            float(neighborhood_rule["candidate_radius_A"]),
        )
        pairs.at[index, "neighborhood_coverage"] = score["coverage"]
        pairs.at[index, "neighborhood_overlap"] = score["overlap"]
        pairs.at[index, "neighborhood_donor_coverage"] = score["donor_coverage"]
        pairs.at[index, "neighborhood_donor_overlap"] = score["donor_overlap"]
        pairs.at[index, "neighborhood_mean_min_distance_A"] = score["mean_min_distance_A"]
    pairs["neighborhood_success"] = pairs["hull_distance_A"].le(3.0 + 1e-8)
    pairs["residue_overlap"] = 0
    pairs["residue_precision"] = np.nan
    pairs["residue_recall"] = np.nan
    pairs["residue_jaccard"] = np.nan
    residue_mask = pairs["output_type"].eq("residue_set")
    for index in pairs.index[residue_mask]:
        predicted = parse_int_set(pairs.at[index, "predicted_residue_positions_json"])
        gold = parse_int_set(pairs.at[index, "canonical_donor_signature"])
        overlap = len(predicted & gold)
        union = len(predicted | gold)
        pairs.at[index, "residue_overlap"] = overlap
        pairs.at[index, "residue_precision"] = overlap / len(predicted) if predicted else 0.0
        pairs.at[index, "residue_recall"] = overlap / len(gold) if gold else np.nan
        pairs.at[index, "residue_jaccard"] = overlap / union if union else np.nan
    pairs["residue_success"] = (
        pairs["residue_jaccard"].ge(RESIDUE_JACCARD_THRESHOLD)
        & pairs["residue_overlap"].ge(RESIDUE_MIN_OVERLAP)
    )
    return pairs


def assign_pairs(
    group: pd.DataFrame,
    mode: str,
    cutoff_rank: int | None = None,
    require_success: bool = False,
) -> dict[str, pd.Series]:
    if group.empty:
        return {}
    selected = group if cutoff_rank is None else group[group["rank"].le(cutoff_rank)]
    if selected.empty:
        return {}
    site_ids = sorted(selected["site_id"].unique())
    prediction_ids = sorted(selected["prediction_id"].unique())
    n_sites = len(site_ids)
    costs = np.full((n_sites, len(prediction_ids) + n_sites), 1e9, dtype=float)
    costs[:, len(prediction_ids):] = 0.0
    edge_lookup = {}
    site_index = {site_id: index for index, site_id in enumerate(site_ids)}
    prediction_index = {prediction_id: index for index, prediction_id in enumerate(prediction_ids)}
    for _, edge in selected.iterrows():
        if mode == "neighborhood":
            coverage = (
                float(edge["neighborhood_coverage"])
                if pd.notna(edge["neighborhood_coverage"])
                else np.nan
            )
            overlap = int(edge["neighborhood_overlap"])
            donor_coverage = (
                float(edge["neighborhood_donor_coverage"])
                if pd.notna(edge["neighborhood_donor_coverage"])
                else 0.0
            )
            mean_distance = (
                float(edge["neighborhood_mean_min_distance_A"])
                if pd.notna(edge["neighborhood_mean_min_distance_A"])
                else 1e3
            )
            valid = np.isfinite(coverage) and (
                not require_success or bool(edge["neighborhood_success"])
            )
            quality_cost = min(float(edge["hull_distance_A"]), 999.0)

        elif mode == "residue":
            jaccard = float(edge["residue_jaccard"]) if pd.notna(edge["residue_jaccard"]) else np.nan
            overlap = int(edge["residue_overlap"])
            valid = np.isfinite(jaccard) and (not require_success or bool(edge["residue_success"]))
            quality_cost = (1.0 - jaccard) * 100.0 - min(overlap, 99) * 0.01
        else:
            raise ValueError(mode)
        if not valid:
            continue
        i = site_index[edge["site_id"]]
        j = prediction_index[edge["prediction_id"]]
        cost = -1e6 + quality_cost + float(edge["rank"]) * 1e-5 + j * 1e-8
        if cost < costs[i, j]:
            costs[i, j] = cost
            edge_lookup[(i, j)] = edge
    rows, columns = linear_sum_assignment(costs)
    assignments = {}
    for i, j in zip(rows, columns):
        if j < len(prediction_ids) and costs[i, j] < 0:
            assignments[site_ids[i]] = edge_lookup[(i, j)]
    return assignments


def build_site_metrics(
    inputs: pd.DataFrame,
    predictions: pd.DataFrame,
    gold: pd.DataFrame,
    neighborhoods: pd.DataFrame,
    neighborhood_rule: dict[str, float],
) -> pd.DataFrame:
    neighborhood_columns = [
        "site_id",
        "state",
        "neighborhood_status",
        "neighborhood_error",
        "site_residue_positions_json",
        "direct_donor_positions_json",
        "residue_atom_coordinates_json",
        "hull_vertices_json",
        "reference_site_residue_count",
        "common_site_residue_count",
        "dropped_noncommon_site_residue_count",
        "gold_periodic_image_shift_A",
    ]
    sites = inputs.drop_duplicates(["model_id", "run_id", "input_id", "state", "site_id"]).merge(
        gold[["site_id", "canonical_donor_signature", "qc_tier", "in_nr30"]],
        on="site_id", how="left", validate="many_to_one",
    ).merge(
        neighborhoods[neighborhood_columns], on=["site_id", "state"], how="left", validate="many_to_one"
    )
    if sites["canonical_donor_signature"].isna().any():
        raise AssertionError("evaluation inputs contain sites outside QC-pass gold")
    predictions, removed_duplicates = deduplicate_input_predictions(predictions)
    pairs = score_candidate_pairs(predictions, sites, neighborhood_rule)
    rows = []
    group_columns = ["model_id", "run_id", "input_id", "state"]
    pair_groups = {key: frame for key, frame in pairs.groupby(group_columns, sort=False)} if len(pairs) else {}
    prediction_counts = predictions.groupby(group_columns)["prediction_id"].nunique().to_dict() if len(predictions) else {}
    for key, site_group in sites.groupby(group_columns, sort=True):
        pair_group = pair_groups.get(key, pd.DataFrame())
        output_types = set(site_group["native_output_type"])
        if len(output_types) != 1:
            raise AssertionError(f"mixed native output types in {key}: {output_types}")
        output_type = next(iter(output_types))
        candidate_count = int(prediction_counts.get(key, 0))
        if output_type == "coordinate":
            best = assign_pairs(pair_group, "neighborhood")
            primary = {
                k: assign_pairs(pair_group, "neighborhood", cutoff_rank=k, require_success=True)
                for k in TOP_K
            }
            primary[None] = assign_pairs(pair_group, "neighborhood", require_success=True)
        else:
            best = assign_pairs(pair_group, "residue")
            primary = {
                k: assign_pairs(pair_group, "residue", cutoff_rank=k, require_success=True)
                for k in TOP_K
            }
            primary[None] = assign_pairs(pair_group, "residue", require_success=True)
        for site in site_group.itertuples(index=False):
            input_complete = str(site.input_status) in COMPLETED_STATUSES
            neighborhood_ok = str(site.neighborhood_status) == "ok"
            evaluable = input_complete and (
                neighborhood_ok
                if output_type == "coordinate"
                else len(parse_int_set(site.canonical_donor_signature)) >= RESIDUE_MIN_OVERLAP
            )
            best_edge = best.get(site.site_id)
            primary_edge = primary[None].get(site.site_id)
            row = {
                "evaluation_version": EVALUATION_VERSION,
                "model_id": site.model_id,
                "run_id": site.run_id,
                "dataset_id": site.dataset_id,
                "input_id": site.input_id,
                "site_id": site.site_id,
                "site_family_id": site.site_family_id,
                "state": site.state,
                "metal": site.metal,
                "qc_tier": site.qc_tier,
                "in_nr30": bool(site.in_nr30),
                "native_output_type": output_type,
                "support_scope": site.support_scope,
                "input_status": site.input_status,
                "input_error": site.input_error,
                "neighborhood_status": site.neighborhood_status,
                "neighborhood_error": site.neighborhood_error,
                "evaluation_status": "evaluable" if evaluable else "not_evaluable",
                "candidate_count": candidate_count,
                "hull_best_distance_A": float(best_edge["hull_distance_A"]) if output_type == "coordinate" and best_edge is not None else np.nan,
                "best_prediction_id": best_edge["prediction_id"] if best_edge is not None else "",
                "best_rank": int(best_edge["rank"]) if best_edge is not None else pd.NA,
                "neighborhood_best_coverage": (
                    float(best_edge["neighborhood_coverage"])
                    if output_type == "coordinate" and best_edge is not None
                    else (0.0 if output_type == "coordinate" and evaluable else np.nan)
                ),
                "neighborhood_best_overlap": (
                    int(best_edge["neighborhood_overlap"])
                    if output_type == "coordinate" and best_edge is not None
                    else (0 if output_type == "coordinate" and evaluable else pd.NA)
                ),
                "neighborhood_best_donor_coverage": (
                    float(best_edge["neighborhood_donor_coverage"])
                    if output_type == "coordinate" and best_edge is not None
                    else (0.0 if output_type == "coordinate" and evaluable else np.nan)
                ),
                "neighborhood_best_mean_min_distance_A": (
                    float(best_edge["neighborhood_mean_min_distance_A"])
                    if output_type == "coordinate" and best_edge is not None
                    else np.nan
                ),
                "residue_best_jaccard": (
                    float(best_edge["residue_jaccard"]) if output_type == "residue_set" and best_edge is not None
                    else (0.0 if output_type == "residue_set" and evaluable else np.nan)
                ),
                "residue_best_overlap": (
                    int(best_edge["residue_overlap"]) if output_type == "residue_set" and best_edge is not None
                    else (0 if output_type == "residue_set" and evaluable else pd.NA)
                ),
                "site_retrieved_primary": bool(primary_edge is not None) if evaluable else pd.NA,
                "first_success_rank_primary": int(primary_edge["rank"]) if primary_edge is not None else pd.NA,
                "mrr_primary": 1.0 / int(primary_edge["rank"]) if primary_edge is not None else (0.0 if evaluable else np.nan),
                "reference_site_residue_count": site.reference_site_residue_count,
                "common_site_residue_count": site.common_site_residue_count,
                "dropped_noncommon_site_residue_count": site.dropped_noncommon_site_residue_count,
                "neighborhood_candidate_radius_A": float(neighborhood_rule["candidate_radius_A"]),
                "neighborhood_coverage_threshold": float(neighborhood_rule["coverage_threshold"]),
                "neighborhood_minimum_overlap": int(neighborhood_rule["minimum_overlap"]),
            }
            for k in TOP_K:
                row[f"site_retrieved_primary_at_{k}"] = bool(site.site_id in primary[k]) if evaluable else pd.NA
            rows.append(row)
    result = pd.DataFrame(rows).sort_values(["model_id", "run_id", "site_id", "state"]).reset_index(drop=True)
    if result.duplicated(["model_id", "run_id", "input_id", "site_id", "state"]).any():
        raise AssertionError("site-level evaluation key is not unique")
    result.attrs["deduplicated_prediction_rows"] = removed_duplicates
    return result


def summarize_site_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, run_id, state), group in frame.groupby(["model_id", "run_id", "state"], sort=True):
        evaluable = group[group["evaluation_status"].eq("evaluable")]
        row = {
            "model_id": model,
            "run_id": run_id,
            "state": state,
            "native_output_type": group["native_output_type"].iloc[0],
            "sites": len(group),
            "evaluable_sites": len(evaluable),
            "evaluation_coverage": len(evaluable) / len(group) if len(group) else np.nan,
            "sites_with_predictions": int(evaluable["candidate_count"].gt(0).sum()),
            "mean_candidate_count": float(evaluable["candidate_count"].mean()) if len(evaluable) else np.nan,
            "median_candidate_count": float(evaluable["candidate_count"].median()) if len(evaluable) else np.nan,
            "primary_success_rate": float(evaluable["site_retrieved_primary"].astype(bool).mean()) if len(evaluable) else np.nan,
            "mrr_primary": float(evaluable["mrr_primary"].mean()) if len(evaluable) else np.nan,
            "median_neighborhood_coverage_including_no_prediction_as_zero": (
                float(evaluable["neighborhood_best_coverage"].median())
                if group["native_output_type"].iloc[0] == "coordinate" and len(evaluable)
                else np.nan
            ),
            "median_neighborhood_donor_coverage_including_no_prediction_as_zero": (
                float(evaluable["neighborhood_best_donor_coverage"].median())
                if group["native_output_type"].iloc[0] == "coordinate" and len(evaluable)
                else np.nan
            ),
            "median_residue_jaccard_including_no_prediction_as_zero": float(evaluable["residue_best_jaccard"].median()) if group["native_output_type"].iloc[0] == "residue_set" and len(evaluable) else np.nan,
        }
        for k in TOP_K:
            row[f"primary_hit_at_{k}"] = float(evaluable[f"site_retrieved_primary_at_{k}"].astype(bool).mean()) if len(evaluable) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def paired_state_effects(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, run_id), group in frame.groupby(["model_id", "run_id"], sort=True):
        for target_state in ("apo", "afdb"):
            left = group[group["state"].eq("holo")].set_index("site_id")
            right = group[group["state"].eq(target_state)].set_index("site_id")
            common = sorted(set(left.index) & set(right.index))
            paired = pd.DataFrame({
                "holo_evaluable": left.loc[common, "evaluation_status"].eq("evaluable").to_numpy(),
                "target_evaluable": right.loc[common, "evaluation_status"].eq("evaluable").to_numpy(),
                "holo_success": left.loc[common, "site_retrieved_primary"].to_numpy(),
                "target_success": right.loc[common, "site_retrieved_primary"].to_numpy(),
            }, index=common)
            paired = paired[paired["holo_evaluable"] & paired["target_evaluable"]]
            holo_success = paired["holo_success"].astype(bool)
            target_success = paired["target_success"].astype(bool)
            rows.append({
                "model_id": model,
                "run_id": run_id,
                "native_output_type": group["native_output_type"].iloc[0],
                "contrast": f"holo_to_{target_state}",
                "paired_sites": len(paired),
                "holo_primary_success_rate": float(holo_success.mean()) if len(paired) else np.nan,
                "target_primary_success_rate": float(target_success.mean()) if len(paired) else np.nan,
                "absolute_success_change": float(target_success.mean() - holo_success.mean()) if len(paired) else np.nan,
                "retention_among_holo_successes": float(target_success[holo_success].mean()) if holo_success.any() else np.nan,
                "lost_sites": int((holo_success & ~target_success).sum()),
                "gained_sites": int((~holo_success & target_success).sum()),
                "stable_success_sites": int((holo_success & target_success).sum()),
                "stable_failure_sites": int((~holo_success & ~target_success).sum()),
            })
    return pd.DataFrame(rows)


def evaluate(models: set[str] | None, run_id: str | None, workers: int | None = None) -> None:
    neighborhoods = build_neighborhoods(redo="none", workers=workers)
    gold = pd.read_parquet(GOLD_PATH)
    calibration, neighborhood_rule = load_or_calibrate_neighborhood_rule(
        neighborhoods, gold, workers=workers
    )
    contracts = discover_contracts(models=models, run_id=run_id)
    predictions, inputs = load_contract_data(contracts)
    site_metrics = build_site_metrics(
        inputs, predictions, gold, neighborhoods, neighborhood_rule
    )
    summary = summarize_site_metrics(site_metrics)
    paired = paired_state_effects(site_metrics)
    deduplicated = int(site_metrics.attrs.get("deduplicated_prediction_rows", 0))
    atomic_parquet(PREDICTIONS_PATH, predictions)
    atomic_parquet(SITE_METRICS_PATH, site_metrics)
    atomic_csv(SUMMARY_PATH, summary)
    atomic_csv(PAIRED_PATH, paired)
    artifacts = [
        GOLD_PATH,
        NEIGHBORHOOD_PATH,
        CALIBRATION_PATH,
        PREDICTIONS_PATH,
        SITE_METRICS_PATH,
        SUMMARY_PATH,
        PAIRED_PATH,
    ]
    manifest = {
        "evaluation_version": EVALUATION_VERSION,
        "prediction_schema_version": PREDICTION_SCHEMA_VERSION,
        "coordinate_primary_endpoint": "state_adapted_uniform3A_donor_hull_distance_le_3A",
        "neighborhood_version": NEIGHBORHOOD_VERSION,
        "neighborhood_fingerprint": neighborhood_fingerprint(),
        "reference_site_shell_A": REFERENCE_SITE_SHELL_A,
        "neighborhood_rule": neighborhood_rule,
        "rule_selection": "user fixed: all-metal holo atom distance <=3A; candidate hull distance <=3A",
        "residue_primary_rule": f"Jaccard >= {RESIDUE_JACCARD_THRESHOLD} and overlap >= {RESIDUE_MIN_OVERLAP}",
        "top_k": list(TOP_K),
        "contracts": [contract["_contract_path"] for contract in contracts],
        "models": sorted({contract["model_id"] for contract in contracts}),
        "runs": sorted({contract["run_id"] for contract in contracts}),
        "input_site_rows": len(inputs),
        "native_prediction_rows": len(predictions),
        "deduplicated_repeated_input_prediction_rows": deduplicated,
        "site_metric_rows": len(site_metrics),
        "evaluable_site_metric_rows": int(site_metrics["evaluation_status"].eq("evaluable").sum()),
        "formal_metric_owner": "code/3_evaluation/evaluation.py",
        "unmatched_candidate_interpretation": "unmatched_to_benchmark_gold; not false positive",
        "artifacts": {str(path.relative_to(PROJECT)): {"sha256": sha256(path), "size": path.stat().st_size} for path in artifacts},
    }
    atomic_json(EVALUATION_MANIFEST, manifest)
    print(summary.to_string(index=False))
    print("\nPAIRED_STATE_EFFECTS")
    print(paired.to_string(index=False))
    print(f"\nEVALUATION_COMPLETE {EVALUATION_MANIFEST}")


def status() -> None:
    print(f"Evaluation version: {EVALUATION_VERSION}")
    for path in [
        GOLD_PATH,
        NEIGHBORHOOD_PATH,
        CALIBRATION_PATH,
        PREDICTIONS_PATH,
        SITE_METRICS_PATH,
        SUMMARY_PATH,
        PAIRED_PATH,
        EVALUATION_MANIFEST,
    ]:
        if path.exists():
            print(f"ok {path.relative_to(PROJECT)} {path.stat().st_size:,} bytes sha256={sha256(path)[:12]}")
        else:
            print(f"missing {path.relative_to(PROJECT)}")
    if EVALUATION_MANIFEST.exists():
        print(json.dumps(json.loads(EVALUATION_MANIFEST.read_text(encoding="utf-8")), indent=2, ensure_ascii=False))


def parse_models(value: str | None) -> set[str] | None:
    if not value:
        return None
    return {item.strip().lower() for item in value.split(",") if item.strip()}


def main() -> None:
    parser = argparse.ArgumentParser(description="ApoMetalBench shared evaluation engine")
    sub = parser.add_subparsers(dest="command", required=True)
    neighborhood_parser = sub.add_parser(
        "neighborhood",
        help="build or reuse the state-adapted canonical binding-site neighborhood cache",
    )
    neighborhood_parser.add_argument("--redo", choices=("none", "all"), default="none")
    neighborhood_parser.add_argument("--workers", type=int, default=None)
    evaluate_parser = sub.add_parser("evaluate", help="discover standardized model runs and evaluate them")
    evaluate_parser.add_argument("--models", default=None, help="comma-separated model IDs; default discovers all contracts")
    evaluate_parser.add_argument("--run-id", default=None)
    evaluate_parser.add_argument("--workers", type=int, default=None)
    sub.add_parser("status")
    args = parser.parse_args()
    if args.command == "neighborhood":
        neighborhoods = build_neighborhoods(redo=args.redo, workers=args.workers)
        load_or_calibrate_neighborhood_rule(
            neighborhoods,
            pd.read_parquet(GOLD_PATH),
            workers=args.workers,
            redo=args.redo == "all",
        )
    elif args.command == "evaluate":
        evaluate(parse_models(args.models), args.run_id, workers=args.workers)
    elif args.command == "status":
        status()


if __name__ == "__main__":
    main()
