"""C-alpha versus donor-atom site regions; calibration only, no model predictions."""
import argparse, json, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import duckdb, gemmi
from scipy.spatial import ConvexHull
from tqdm import tqdm
import site_definition_revision as old
import evaluation as ev
import structure_state_analysis as sa

VERSION = 'ca_donor_region_comparison_v1'
OUT = old.OUT / 'ca_comparison_v1'
TOLERANCES = np.arange(0, 6.01, 0.5).tolist()


def alternate_atoms(row, positions):
    # Translate entire residues together; retain intra-residue geometry.
    named=old.named_mmcif(row)
    cell=gemmi.read_structure(str(ev.MMCIF_DIR/(row['pdb_id'].lower()+'.cif'))).cell
    gold=np.array([row['gold_metal_'+c] for c in 'xyz'],float)
    for pos in positions:
        if pos not in named: continue
        atoms=named[pos]['atoms']
        if 'CA' not in atoms: continue
        ca=atoms['CA']; near=cell.find_nearest_pbc_position(gemmi.Position(*gold),gemmi.Position(*ca),0)
        delta=np.array([near.x,near.y,near.z])-ca
        named[pos]['atoms']={k:v+delta for k,v in atoms.items()}
    return named,gold
