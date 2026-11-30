# ApoMetalBench

**Understanding and Bridging Structural-State Gaps in Protein Metal-Binding Site Prediction**

Bingkun Liu and Runming Wang (corresponding author)

[Read the preprint](paper/manuscript.pdf) · [Supplementary material](paper/supplementary.pdf) · [Code guide](code/README.md) · [Run an example](#run-the-evaluator-on-cpu)

How well does a predictor recognize the same metal-binding site when its input changes from a metal-bound experimental structure (holo) to an unbound experimental structure (apo) or an AlphaFold model? ApoMetalBench pairs all three structures, maps the identity of the binding site across states, and evaluates predictions on protein-only inputs.

## Findings in the preprint

The benchmark contains 3,610 matched sites across 21 metal elements. At 30% sequence identity, 2,511 sites remain, including 340 zinc sites. All four predictors tested on the zinc panel retrieve fewer sites on apo and AlphaFold structures than on holo structures. The size of the loss varies across predictors. StateBridge tests whether learning to rerank a fixed pool of candidates across states can recover some of this loss.

| Predictor | Holo | Apo | AlphaFold |
|---|---:|---:|---:|
| AllMetal3D | 63.5% (340) | 29.3% (338) | 37.9% (340) |
| BioMetAll | 56.0% (339) | 46.0% (339) | 47.9% (340) |
| MOM2 | 34.7% (340) | 22.1% (340) | 27.6% (340) |
| SuperMetal | 65.1% (338) | 42.6% (338) | 42.9% (338) |

Values give Top-5 site recall and the number of evaluable sites in parentheses. Candidates are ranked within each structure input. SuperMetal uses a derived confidence ranking. [Preprint](paper/manuscript.pdf)

## Current benchmark implementation

The code includes five predictor adapters, including BiteNet-I, and a revised definition of the binding site. The distinction matters when comparing results across versions.

| | Preprint | Current implementation |
|---|---|---|
| Matched sites / NR30 sites | 3,610 / 2,511 | 3,436 / 2,398 |
| Coordinate hit | Within 5 Å of heavy atoms in at least 60% of the reference residues, with at least two residues covered | Within 3 Å of the convex hull of the mapped holo identity atoms in the evaluated state |
| Primary comparison illustrated here | Four predictors on the 340-site Zn panel, with per-model evaluability | Three predictors on 2,262 common multi-metal sites and five on 303 common Zn sites |

For residue-set predictions, both protocols require a Jaccard index of at least 0.5 and at least two overlapping residues. The preprint PDF and supplement report the original protocol. The released source implements the current benchmark.

## Run the evaluator on CPU

From the repository root in a Python 3.12 environment:

```sh
python -m pip install -r requirements.txt
python examples/evaluate.py
```

The example uses illustrative coordinates and residue identities. A single coordinate prediction is close enough to two sites. The evaluator assigns it to the closer site, A. A residue-set prediction retrieves site B. Both cases exercise the same scoring and one-to-one matching functions used by the current benchmark.

The repository ships the preprint, supplement and research source code. Full dataset construction starts from upstream structure and annotation resources. Model inference requires the corresponding upstream environment and weights. Research data snapshots and saved predictions are outside this release. [Pipeline and environments](code/README.md)

## Author contributions

**Bingkun Liu** conceived and designed the study, built the benchmark, implemented the software and StateBridge, ran the experiments, analyzed and visualized the results, and wrote the manuscript. **Runming Wang** supervised the research and serves as corresponding author.

The original project code is distributed under the [MIT License](LICENSE). The manuscript and supplement are author preprints. Upstream predictors, weights and source databases retain their respective terms. Please cite Liu and Wang when using the benchmark.
