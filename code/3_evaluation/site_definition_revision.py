#!/usr/bin/env python
"""Compare donor-defined state regions with the current evaluator, without publishing metrics."""
from __future__ import annotations
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import duckdb
import gemmi
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.spatial import ConvexHull
from tqdm.auto import tqdm
import evaluation as ev
import structure_state_analysis as sa

VERSION = "donor_region_comparison_v1"
DB = ev.PROJECT / "data/checkpoints/pipeline.duckdb"
OUT = ev.PROJECT / "data/analysis/v1/site_definition_revision"
TOLERANCES = (0.5, 1.0, 1.5, 2.0)
# Expand only true chemical naming equivalence, not arbitrary alternate donors.
EQUIVALENT = {"ASP": (("OD1", "OD2"),), "GLU": (("OE1", "OE2"),),
              "ARG": (("NH1", "NH2"),)}
REQUIRED = ["entry_key", "donor_chain", "donor_residue_id", "donor_atom",
            "donor_residue", "donor_distance", "donor_class"]

def hull_distance(point, vertices):
    """Euclidean distance to convex hull; works for points, lines and planar sites."""
    vertices = np.unique(np.asarray(vertices, float), axis=0)
    delta = vertices - np.asarray(point, float)
    n = len(vertices)
    if not n or not np.isfinite(delta).all():
        raise ValueError("invalid_hull_vertices")
    scaled = delta / max(float(np.linalg.norm(delta, axis=1).max()), 1.0)
    result = minimize(lambda w: np.dot(w @ scaled, w @ scaled),
                      np.full(n, 1.0 / n),
                      jac=lambda w: 2.0 * scaled @ (w @ scaled),
                      bounds=[(0.0, 1.0)] * n,
                      constraints={"type": "eq", "fun": lambda w: w.sum() - 1,
                                   "jac": lambda w: np.ones(n)},
                      method="SLSQP", options={"ftol": 1e-12, "maxiter": 150})
    if not result.success:
        raise RuntimeError("hull_distance_optimization:" + result.message)
    return float(np.linalg.norm(result.x @ delta))

def named_mmcif(row):
    structure = gemmi.read_structure(str(ev.MMCIF_DIR / (row["pdb_id"].lower() + ".cif")))
    chain = structure[0][row["metal_chain"]]
    mapping = ev.sifts_author_to_uniprot(row["pdb_id"], row["metal_chain"], row["uniprot_accession"])
    residues = {}
    for residue in chain:
        pos = mapping.get((residue.seqid.num, str(residue.seqid.icode).strip().upper()))
        if pos is None:
            continue
        if pos in residues:
            raise ValueError("ambiguous_alternate_mapping")
        atoms, ranks = {}, {}
        for atom in residue:
            if atom.element.is_hydrogen:
                continue
            name = atom.name.strip()
            alt = str(atom.altloc).replace("\x00", "").strip()
            rank = (atom.occ, 2 if not alt else int(alt == "A"))
            if name not in ranks or rank > ranks[name]:
                ranks[name] = rank
                atoms[name] = np.array([atom.pos.x, atom.pos.y, atom.pos.z])
        residues[pos] = {"resname": sa.normalize_resname(residue.name), "atoms": atoms}
    return residues

def residue_arrays(named):
    return {p: np.vstack(list(r["atoms"].values())) for p, r in named.items() if r["atoms"]}


def vertices_for(named, identities):
    points = []
    for pos, atom, resname in identities:
        if pos not in named or named[pos]["resname"] != resname:
            raise ValueError("missing_or_changed_donor_residue:" + str(pos))
        # MSE->MET normalization also requires the equivalent sulfur atom name.
        atoms = named[pos]["atoms"]
        name = "SE" if atom == "SD" and "SD" not in atoms and "SE" in atoms else atom
        if name not in atoms:
            raise ValueError("missing_donor_atom:" + str((pos, name)))
        points.append(atoms[name])
    return np.vstack(points)
