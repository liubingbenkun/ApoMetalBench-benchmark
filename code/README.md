# Reproduction & Code Guide

## 1. Quick Verification (CPU)

The minimal example in [`examples/evaluate.py`](../examples/evaluate.py) verifies the exact 3.0 Å donor-atom convex-hull scoring, residue-set Jaccard matching, and 1-to-1 bipartite matching on CPU:

```bash
python -m pip install -r requirements.txt
python examples/evaluate.py
```

All authoritative paper numbers, CIs, and source tables for Figures 3–4 and Tables 1–3 / S1–S16 are shipped in [`paper/source_data/`](../paper/source_data/), and the canonical site manifests (3,436 full / 2,398 NR30 / 2,262 multi-metal / 303 zinc) are shipped in [`data/`](../data/).

## 2. End-to-End Research Pipeline (Linux)

Set `APOMETALBENCH_ROOT` to your local working directory containing downloaded PDB/AlphaFold structures and model prediction caches before running full pipeline scripts:

1. **Build paired structures (`1_dataset_build/pipeline.py`):** runs `candidates`, `assets`, `qc`, `coverage`, and `finalize` sequentially (e.g., `python code/1_dataset_build/pipeline.py run candidates --scope smoke`; full run takes `--scope full --confirm-full-run`). Requires MMseqs2 on `PATH` and the MESPEUS snapshot.
2. **Run base predictors (`2_model_reproduction/`):** each model directory contains a standardized adapter reading shared-crop protein-only structures and writing frozen native prediction caches. Set the corresponding environment variable to each upstream checkout:

| Predictor | Upstream Repository | Tested Commit | Runtime Environment & Path Variable |
|---|---|---|---|
| AllMetal3D | [lcbc-epfl/allmetal3d](https://github.com/lcbc-epfl/allmetal3d) | `245946b` (v0.7.3) | Python 3.10, PyTorch 2.0.1, CUDA 11.8 (`ALLMETAL3D_HOME`) |
| BioMetAll | [insilichem/biometall](https://github.com/insilichem/biometall) | `9824965` | Python 3.7, NumPy 1.21.6 (`BIOMETALL_HOME`, `BIOMETALL_PYTHON`) |
| BiteNet-I | [i-Molecule/BiteNetIon](https://github.com/i-Molecule/BiteNetIon) | `e97f043` | TensorFlow 2.12 CPU (`BITENET_HOME`, `BITENET_PYTHON`) |
| MOM2 | [cerm-cirmmp/MOM2](https://github.com/cerm-cirmmp/MOM2) | `1e2559e` | Python 3.11, PyTorch 2.7.1, CUDA 12.6 (`MOM2_HOME`) |
| SuperMetal | [XiaoboLinlin/SuperMetal](https://github.com/XiaoboLinlin/SuperMetal) | `ce40740` | Python 3.9, PyTorch 2.2.1, NumPy 1.26.4, SciPy 1.13.1 (`SUPERMETAL_HOME`) |

3. **Core evaluator & structural analyses (`3_evaluation/`):**
   - `donor_hull_gold.py`: derives canonical 3.0 Å target-chain heavy-atom identities and maps them across holo, apo, and AlphaFold states.
   - `evaluation.py`: performs truncation to $\text{Top-}(n+4)$ and maximum-cardinality, minimum-distance 1-to-1 bipartite matching.
   - `paper_hull_calibration.py`: validates the 3.0 Å hull on 366 independent holo PDBs across 14 displacement directions.
   - `e3_reference_separation.py`: computes symmetry-aware 6 Å all-atom pocket RMSD and duplicate-holo reference threshold $\tau = 1.166$ Å.
4. **Final AAAI-27 metrics, StateBridge, and figures (`4_final_analysis/`):**
   - `compute_aaai27_final_metrics.py`: computes primary three-state recall/precision, budget & $n=1$ sensitivity, green/amber stratification, per-metal shifts, training-overlap audit, and failure pathways (2,000-replicate NR30 cluster bootstrap).
   - `exp_coord_rerank_allmetal3d_multimetal.py`: extracts 44 coordination-donor chemistry & pocket-burial features and runs 5-fold connected-component OOF StateBridge on multi-metal AllMetal3D ($n=2,262$).
   - `exp_supermetal_pairwise_ci.py`, `exp_coord_rerank_zinc.py`, & `run_zinc_same_arch_ablation.py`: run StateBridge and strictly controlled same-architecture HGB ablations (`Native-only HGB`, `Coarse-elem. HGB`, `Pairwise MLP`, `all-state HGB`) on zinc AllMetal3D and SuperMetal ($n=303$).
   - `exp_coord_rerank_bitenet.py` & `exp_bitenet_score_then_nms.py`: evaluate the BiteNet-I diagnostic boundary (Score-then-NMS and confidence-gated rescue).
   - `p2_lightweight_checks.py`: computes StateBridge candidate counts/precision, fixed-scale donor-centroid sensitivity ($\le 3.0/4.0$ Å), and 10-metal equal-weighted macro-averages.
   - `generate_aaai27_figures.py`: regenerates publication figures (Figures 3 and 4) directly from the authoritative source CSVs.
