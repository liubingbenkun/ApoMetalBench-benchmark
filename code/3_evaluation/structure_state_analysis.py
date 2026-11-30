#!/usr/bin/env python
"""Local apo/holo similarity of predicted structures for ApoMetalBench.

This analysis is independent of model predictions.  The holo structure defines
the pocket and the metal-centred gold environment.  Experimental apo and AFDB
are compared with holo on the same canonical residues and atom identities.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

import evaluation as ev


VERSION = "structure_state_rmsd_v2_neighborhood_gold"
FIGURE_VERSION = "structure_state_figures_v1"
DEFAULT_RADII_A = (4.0, 6.0, 8.0)
PRIMARY_RADIUS_A = 6.0
MIN_COMMON_CA = 4
REFERENCE_SEPARATION_A = 0.5
OUTPUT_DIR = ev.PROJECT / "data/analysis/v1/structure_state"

STATE_ORDER = ("holo_like", "apo_like", "neither")
STATE_LABELS = {"holo_like": "Holo-like", "apo_like": "Apo-like", "neither": "Neither"}
STATE_COLORS = {"holo_like": "#3B6FB6", "apo_like": "#D9822B", "neither": "#7C6CCF"}

# Deterministic swaps for chemically equivalent atom names.  Aromatic swaps
# must be linked to preserve ring connectivity.
SYMMETRY_SWAPS = {
    "ASP": (("OD1", "OD2"),),
    "GLU": (("OE1", "OE2"),),
    "ARG": (("NH1", "NH2"),),
    "LEU": (("CD1", "CD2"),),
    "VAL": (("CG1", "CG2"),),
    "PHE": (("CD1", "CD2"), ("CE1", "CE2")),
    "TYR": (("CD1", "CD2"), ("CE1", "CE2")),
}


def normalize_resname(name: str) -> str:
    name = str(name).strip().upper()
    return "MET" if name == "MSE" else name


def is_hydrogen(line: str, atom_name: str) -> bool:
    element = line[76:78].strip().upper() if len(line) >= 78 else ""
    if element:
        return element in {"H", "D"}
    stripped = atom_name.lstrip("0123456789").upper()
    return stripped.startswith(("H", "D"))


def parse_heavy_atom_pdb(path: str | Path) -> dict:
    """Read protein heavy atoms and resolve altlocs deterministically."""
    selected = {}
    with Path(path).open("rt", encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.startswith("ATOM  ") or len(line) < 54:
                continue
            atom = line[12:16].strip().upper()
            if not atom or is_hydrogen(line, atom):
                continue
            try:
                key = (int(line[22:26]), line[26].strip().upper())
                xyz = np.array(
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])],
                    dtype=float,
                )
                occupancy = float(line[54:60]) if line[54:60].strip() else 0.0
            except ValueError:
                continue
            resname = normalize_resname(line[17:20])
            altloc = line[16].strip().upper()
            alt_rank = 2 if not altloc else (1 if altloc == "A" else 0)
            rank = (occupancy, alt_rank)
            slot = (key, atom)
            if slot not in selected or rank > selected[slot][0]:
                selected[slot] = (rank, resname, xyz)

    residues = {}
    for (key, atom), (_, resname, xyz) in selected.items():
        residue = residues.setdefault(key, {"resname": resname, "atoms": {}})
        residue["atoms"][atom] = xyz
    return residues


def canonical_experimental_atoms(
    path: str | Path,
    pdb_id: str,
    chain_id: str,
    accession: str,
    reference_point=None,
) -> dict:
    author = parse_heavy_atom_pdb(path)
    mapping = ev.sifts_author_to_uniprot(str(pdb_id), str(chain_id), str(accession))
    candidates = {}
    for key, residue in author.items():
        position = mapping.get(key)
        if position is not None:
            candidates.setdefault(position, []).append(residue)

    canonical = {}
    for position, choices in candidates.items():
        if len(choices) == 1:
            canonical[position] = choices[0]
        elif reference_point is not None:
            with_ca = [choice for choice in choices if "CA" in choice["atoms"]]
            if with_ca:
                canonical[position] = min(
                    with_ca,
                    key=lambda residue: np.linalg.norm(
                        residue["atoms"]["CA"] - np.asarray(reference_point, dtype=float)
                    ),
                )
    return canonical


def canonical_afdb_atoms(path: str | Path) -> dict:
    author = parse_heavy_atom_pdb(path)
    canonical = {}
    duplicates = set()
    for (position, insertion), residue in author.items():
        if insertion:
            continue
        if position in canonical:
            duplicates.add(position)
        else:
            canonical[position] = residue
    for position in duplicates:
        canonical.pop(position, None)
    return canonical


def atom_distance_to_point(residue: dict, point: np.ndarray) -> float:
    coordinates = np.vstack(list(residue["atoms"].values()))
    return float(np.min(np.linalg.norm(coordinates - point, axis=1)))


def common_atom_names(holo: dict, apo: dict, afdb: dict, positions: list[int]) -> dict[int, list[str]]:
    names = {}
    for position in positions:
        shared = sorted(
            set(holo[position]["atoms"])
            & set(apo[position]["atoms"])
            & set(afdb[position]["atoms"])
        )
        if shared:
            names[position] = shared
    return names


def fit_ca(mobile: dict, reference: dict, positions: list[int]):
    mobile_xyz = np.vstack([mobile[position]["atoms"]["CA"] for position in positions])
    reference_xyz = np.vstack([reference[position]["atoms"]["CA"] for position in positions])
    mobile_center = mobile_xyz.mean(axis=0)
    reference_center = reference_xyz.mean(axis=0)
    centered_mobile = mobile_xyz - mobile_center
    centered_reference = reference_xyz - reference_center
    u, singular_values, vt = np.linalg.svd(centered_mobile.T @ centered_reference)
    rotation = u @ vt
    if np.linalg.det(rotation) < 0:
        u[:, -1] *= -1
        rotation = u @ vt
    translation = reference_center - mobile_center @ rotation
    fitted = mobile_xyz @ rotation + translation
    rmsd = float(np.sqrt(np.mean(np.sum((fitted - reference_xyz) ** 2, axis=1))))
    return rotation, translation, rmsd, singular_values


def symmetry_aware_all_atom_rmsd(
    mobile: dict,
    reference: dict,
    atom_names: dict[int, list[str]],
    rotation: np.ndarray,
    translation: np.ndarray,
) -> tuple[float, int, int]:
    total_squared_error = 0.0
    atom_count = 0
    swap_count = 0
    for position, names in atom_names.items():
        mobile_xyz = {
            atom: mobile[position]["atoms"][atom] @ rotation + translation
            for atom in names
        }
        reference_xyz = {atom: reference[position]["atoms"][atom] for atom in names}
        no_swap = sum(float(np.sum((mobile_xyz[atom] - reference_xyz[atom]) ** 2)) for atom in names)

        swaps = SYMMETRY_SWAPS.get(reference[position]["resname"], ())
        swappable = bool(swaps) and all(a in names and b in names for a, b in swaps)
        if swappable:
            lookup = {atom: atom for atom in names}
            for atom_a, atom_b in swaps:
                lookup[atom_a], lookup[atom_b] = atom_b, atom_a
            swapped = sum(
                float(np.sum((mobile_xyz[lookup[atom]] - reference_xyz[atom]) ** 2))
                for atom in names
            )
            if swapped < no_swap:
                total_squared_error += swapped
                swap_count += 1
            else:
                total_squared_error += no_swap
        else:
            total_squared_error += no_swap
        atom_count += len(names)

    if atom_count == 0:
        return math.nan, 0, 0
    return math.sqrt(total_squared_error / atom_count), atom_count, swap_count


def closer_label(to_holo: float, to_apo: float) -> str:
    if not np.isfinite(to_holo) or not np.isfinite(to_apo):
        return "not_evaluable"
    if math.isclose(to_holo, to_apo, rel_tol=0.0, abs_tol=1e-12):
        return "tie"
    return "holo_like" if to_holo < to_apo else "apo_like"


def analyze_site(row: dict, radii: tuple[float, ...]) -> list[dict]:
    base = {
        "analysis_version": VERSION,
        "site_id": row["site_id"],
        "site_family_id": row["site_family_id"],
        "metal": row["metal"],
        "uniprot_accession": row["uniprot_accession"],
        "qc_tier": row["qc_tier"],
        "in_nr30": bool(row["in_nr30"]),
    }
    output = []
    try:
        gold = np.array(
            [row["gold_evaluation_x"], row["gold_evaluation_y"], row["gold_evaluation_z"]],
            dtype=float,
        )
        holo = canonical_experimental_atoms(
            row["holo_input_pdb"], row["pdb_id"], row["metal_chain"],
            row["uniprot_accession"], reference_point=gold,
        )
        apo = canonical_experimental_atoms(
            row["apo_input_pdb"], row["selected_apo_pdb_id"], row["selected_apo_chain"],
            row["uniprot_accession"],
        )
        afdb = canonical_afdb_atoms(row["afdb_input_pdb"])
        donors = ev.parse_int_set(row["canonical_donor_signature"])

        for radius in radii:
            record = {**base, "pocket_radius_A": float(radius)}
            try:
                radial = {
                    position
                    for position, residue in holo.items()
                    if atom_distance_to_point(residue, gold) <= radius
                }
                pocket = radial | {position for position in donors if position in holo}
                common = sorted(
                    position
                    for position in pocket
                    if position in apo
                    and position in afdb
                    and "CA" in holo[position]["atoms"]
                    and "CA" in apo[position]["atoms"]
                    and "CA" in afdb[position]["atoms"]
                    and holo[position]["resname"] == apo[position]["resname"] == afdb[position]["resname"]
                )
                if len(common) < MIN_COMMON_CA:
                    raise ValueError(f"insufficient_common_ca:{len(common)}")

                r_ah, t_ah, ca_ah, sv_ah = fit_ca(apo, holo, common)
                r_fh, t_fh, ca_fh, sv_fh = fit_ca(afdb, holo, common)
                r_fa, t_fa, ca_fa, sv_fa = fit_ca(afdb, apo, common)
                shared_atoms = common_atom_names(holo, apo, afdb, common)
                aa_ah, atom_count, swaps_ah = symmetry_aware_all_atom_rmsd(
                    apo, holo, shared_atoms, r_ah, t_ah
                )
                aa_fh, _, swaps_fh = symmetry_aware_all_atom_rmsd(
                    afdb, holo, shared_atoms, r_fh, t_fh
                )
                aa_fa, _, swaps_fa = symmetry_aware_all_atom_rmsd(
                    afdb, apo, shared_atoms, r_fa, t_fa
                )

                record.update({
                    "status": "ok",
                    "error": "",
                    "holo_pocket_residue_count": len(pocket),
                    "holo_radial_residue_count": len(radial),
                    "forced_donor_residue_count": len(pocket - radial),
                    "common_residue_count": len(common),
                    "common_heavy_atom_count": atom_count,
                    "ca_rmsd_apo_holo_A": ca_ah,
                    "ca_rmsd_afdb_holo_A": ca_fh,
                    "ca_rmsd_afdb_apo_A": ca_fa,
                    "all_atom_rmsd_apo_holo_A": aa_ah,
                    "all_atom_rmsd_afdb_holo_A": aa_fh,
                    "all_atom_rmsd_afdb_apo_A": aa_fa,
                    "ca_closer_state_raw": closer_label(ca_fh, ca_fa),
                    "all_atom_closer_state_raw": closer_label(aa_fh, aa_fa),
                    "ca_reference_resolved_0p5A": ca_ah >= REFERENCE_SEPARATION_A,
                    "all_atom_reference_resolved_0p5A": aa_ah >= REFERENCE_SEPARATION_A,
                    "ca_farther_from_both_than_reference_separation": ca_fh > ca_ah and ca_fa > ca_ah,
                    "all_atom_farther_from_both_than_reference_separation": aa_fh > aa_ah and aa_fa > aa_ah,
                    "ca_state_preference_normalized": (ca_fa - ca_fh) / max(ca_ah, 1e-6),
                    "all_atom_state_preference_normalized": (aa_fa - aa_fh) / max(aa_ah, 1e-6),
                    "symmetry_swaps_apo_holo": swaps_ah,
                    "symmetry_swaps_afdb_holo": swaps_fh,
                    "symmetry_swaps_afdb_apo": swaps_fa,
                    "fit_min_singular_value": float(min(sv_ah[-1], sv_fh[-1], sv_fa[-1])),
                })
                if ca_ah >= REFERENCE_SEPARATION_A and aa_ah >= REFERENCE_SEPARATION_A:
                    combined = 0.5 * (
                        record["ca_state_preference_normalized"]
                        + record["all_atom_state_preference_normalized"]
                    )
                    record["equal_weight_state_preference"] = combined
                    record["equal_weight_closer_state"] = (
                        "holo_like" if combined > 0 else "apo_like" if combined < 0 else "tie"
                    )
                else:
                    record["equal_weight_state_preference"] = math.nan
                    record["equal_weight_closer_state"] = "reference_unresolved"
            except Exception as exc:
                record.update({"status": "excluded", "error": f"{type(exc).__name__}:{exc}"})
            output.append(record)
    except Exception as exc:
        for radius in radii:
            output.append({
                **base,
                "pocket_radius_A": float(radius),
                "status": "unexpected_failed",
                "error": f"{type(exc).__name__}:{exc}",
            })
    return output
