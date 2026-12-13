# ApoMetalBench

**ApoMetalBench: Diagnosing and Mitigating Structural-State Gaps in Protein Metal-Binding Site Prediction** *(Accepted at AAAI-27)*

Bingkun Liu<sup>1</sup> and Runming Wang<sup>1*</sup>  
<sup>1</sup>Institute of Biopharmaceutical and Health Engineering, Shenzhen International Graduate School, Tsinghua University, Shenzhen, China  
<sup>*</sup>Corresponding author: `Runmingwang@sz.tsinghua.edu.cn`

[Paper PDF](paper/manuscript.pdf) · [Extended Version / Supplementary Material](paper/supplementary.pdf) · [Benchmark Manifests](data/) · [Source Data](paper/source_data/) · [Code Guide](code/README.md) · [Quick Start](#quick-start-cpu-example)

---

## Overview

Structure-based metal-binding site predictors are typically trained and evaluated on metal-bound (**holo**) crystal structures, where the bound ion preorganizes the local coordination shell. Practical discovery workflows instead supply metal-free (**apo**) crystal structures or **AlphaFold** models in which coordinating side chains and loops relax.

**ApoMetalBench** pairs experimental holo, experimental apo, and AlphaFold DB v4 structures of the same canonical metal-binding site across **3,436 quality-controlled sites** (**2,398 non-redundant NR30 sites**, 16 monatomic metals). Site identity is anchored exclusively to experimental holo neighboring heavy atoms within 3.0 Å and evaluated via:
1. A **state-adapted 3.0 Å donor-atom convex hull** guaranteeing a 100% geometric feasibility ceiling in every conformational state;
2. A **site-adaptive $\text{Top-}(n+4)$ budget** with 1-to-1 maximum-cardinality, minimum-distance bipartite matching, removing the fixed-$K$ ceiling on multi-site inputs without discarding sites.

Guided by our mechanistic failure diagnosis, **StateBridge** is a lightweight post-hoc reranker combining relaxed candidate pooling, **44 coordination-donor chemistry and pocket-burial features**, and non-holo supervision (without test-time state labels or base-model retraining).

---

## Key Results (AAAI-27 Camera-Ready)

### 1. Three-State Recall under $\text{Top-}(n+4)$

| Panel | Model | Paradigm | Holo (%) | Apo (%) | AF (%) | $\Delta_{\text{Apo}}$ (pp) | $\Delta_{\text{AF}}$ (pp) |
|---|---|---|---:|---:|---:|---:|---:|
| **Multi-metal** ($n=2{,}262$, 10 metals) | AllMetal3D | 3D CNN | 51.6 | 28.5 | 24.4 | −23.1 ± 2.5 | −27.1 ± 2.6 |
| | BiteNet-I | 3D CNN (11-ion) | **62.2** | **46.2** | **49.4** | −16.0 ± 2.2 | −12.8 ± 2.2 |
| | BioMetAll | Backbone grid (training-free) | 31.3 | 29.3 | 28.9 | −2.0 ± 1.7 | −2.4 ± 1.6 |
| **Zinc** ($n=303$) | AllMetal3D | 3D CNN | 63.0 | 34.3 | 40.9 | −28.7 ± 6.2 | −22.1 ± 6.3 |
| | BiteNet-I | 3D CNN (11-ion) | **64.4** | 43.6 | **49.8** | −20.8 ± 5.7 | −14.5 ± 6.1 |
| | MOM2 | GNN | 33.3 | 21.8 | 27.7 | −11.6 ± 4.1 | −5.6 ± 3.9 |
| | SuperMetal | ESM-2 + Diffusion | 63.7 | 47.2 | 45.2 | −16.5 ± 5.2 | −18.5 ± 4.8 |
| | BioMetAll | Backbone grid (training-free) | 51.5 | **48.2** | 48.2 | −3.3 ± 4.4† | −3.3 ± 3.3† |

*$\pm$ denotes half-width of the 2,000-replicate NR30 sequence-cluster bootstrap 95% CI (†: CI includes zero). Full two-decimal precision, recall, and exact asymmetric CIs are provided in [paper/supplementary.pdf](paper/supplementary.pdf) and [paper/source_data/](paper/source_data/).*

### 2. StateBridge Post-Hoc Mitigation (5-Fold Leak-Free OOF, $\text{Top-}(n+4)$)

| Panel / Model | Method | Holo (%) | Apo (%) | AF (%) | $\mathrm{GR}_{\text{Apo}}$ (pp) | $\mathrm{GR}_{\text{AF}}$ (pp) | Prior Holo Ret. (%) |
|---|---|---:|---:|---:|---:|---:|---:|
| **Multi-metal AllMetal3D** ($n=2{,}262$) | Default ($p>0.25$) | 51.6 | 28.5 | 24.4 | — | — | 100.0 |
| | Expanded pool ($p>0.10$) | 56.6 | 35.7 | 32.1 | +2.1 ± 1.6 | +2.6 ± 1.7 | 98.4 |
| | **StateBridge (ours)** | **64.9** | **45.1** | **41.5** | **+3.3 ± 2.1** | **+3.7 ± 2.3** | 98.7 |
| **Zinc AllMetal3D** ($n=303$) | Default ($p>0.25$) | 63.0 | 34.3 | 40.9 | — | — | 100.0 |
| | Expanded pool ($p>0.10$) | 69.0 | 47.9 | 55.1 | +7.6 ± 6.0 | +8.3 ± 5.3 | 98.4 |
| | **StateBridge (ours)** | **77.9** | **64.0** | **63.7** | **+14.9 ± 7.1** | +7.9 ± 6.6 | 97.9 |
| **Zinc SuperMetal** ($n=303$) | Default | 63.7 | 47.2 | 45.2 | — | — | 100.0 |
| | Expanded pool | 81.8 | 67.7 | 72.3 | +2.3 ± 6.4† | +8.9 ± 5.8 | 98.4 |
| | **StateBridge (ours)** | **82.8** | **71.6** | **76.6** | +5.3 ± 6.3† | **+12.2 ± 5.5** | 97.4 |

---

## Repository Structure

```text
ApoMetalBench-benchmark/
├── paper/
│   ├── manuscript.pdf          # AAAI-27 Camera-Ready manuscript
│   ├── supplementary.pdf       # Extended Version / Supplementary Material (§S1–§S7, Tables S1–S16)
│   └── source_data/            # Authoritative CSV tables backing all main & SI tables and Figs. 3–4
├── data/
│   ├── benchmark_sites_all_3436.csv   # Full 3,436 independent 3.0 Å site manifest (PDB/UniProt/metal/QC/panels)
│   └── benchmark_sites_nr30_2398.csv  # 2,398 non-redundant NR30 site manifest (1,290 clusters, 16 metals)
├── code/
│   ├── 1_dataset_build/        # Three-state pairing, dual-state QC, SIFTS mapping, MMseqs2 NR30 clustering
│   ├── 2_model_reproduction/   # Standardized adapters for AllMetal3D, BioMetAll, BiteNet-I, MOM2, SuperMetal
│   ├── 3_evaluation/           # 3.0 Å donor convex hull, 1-to-1 matching, RMSD & reference-separation analysis
│   ├── 4_final_analysis/       # AAAI-27 final metrics, overlap audit, StateBridge OOF reranking & figure scripts
│   └── README.md               # Detailed reproduction and environment guide
├── examples/
│   └── evaluate.py             # Minimal CPU example exercising donor-hull scoring & 1-to-1 bipartite matching
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

---

## Quick Start (CPU Example)

Run the self-contained evaluator example on CPU (Python 3.10+):

```bash
python -m pip install -r requirements.txt
python examples/evaluate.py
```

This script exercises the exact 3.0 Å donor-atom convex-hull distance, residue-set Jaccard matching, and maximum-cardinality minimum-distance bipartite matching functions used in ApoMetalBench. For full dataset reconstruction, upstream model adapters, and StateBridge OOF reranking, see [code/README.md](code/README.md).

---

## Citation

```bibtex
@inproceedings{liu2027apometalbench,
  title     = {ApoMetalBench: Diagnosing and Mitigating Structural-State Gaps in Protein Metal-Binding Site Prediction},
  author    = {Liu, Bingkun and Wang, Runming},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (AAAI-27)},
  year      = {2027}
}
```

## License

Original benchmark code and manifests are distributed under the [MIT License](LICENSE). Upstream predictors, pretrained weights, and source structural databases (PDB, MESPEUS, AHoJ-DB, BioLiP2, SIFTS, AlphaFold DB) retain their respective licenses.
