# Research pipeline

The [CPU example](../examples/evaluate.py) runs one-to-one matching on synthetic inputs. For upstream inference and reconstruction use Linux, which the adapters use for process and checkpoint management.

1. **Build paired structures.** `1_dataset_build/pipeline.py` runs the stages `candidates`, `assets`, `qc`, `coverage` and `finalize`, in that order. For example, run `python code/1_dataset_build/pipeline.py run candidates --scope smoke` from the root. Full stages take `--scope full --confirm-full-run`. Use the MESPEUS snapshot identified in the source, MMseqs2 on PATH, requests and the evaluation dependencies. The build writes its own structure and mapping caches.
2. **Run a predictor.** Each directory in `2_model_reproduction/` contains a project adapter. Set the corresponding environment variable to a local upstream checkout. Use the adapter's `--help` for its stages and arguments. Each upstream model has its own inference environment and weights.
3. **Evaluate predictions.** `3_evaluation/donor_hull_gold.py` derives current atom identities and three-state reference coordinates. `evaluation.py` normalizes matches within each input, handles zero predictions and computes per-site outcomes. `e3_reference_separation.py` analyzes local conformational differences. `gap_association.py` and `paper_refresh.py` calculate current paired statistics and figures. Figure generation additionally uses matplotlib.
4. **Run StateBridge.** `3_evaluation/statebridge_current.py` prepares labels, trains model-specific rerankers, and evaluates out-of-fold predictions. The research workflow reads model manifests, benchmark labels and a previously computed expanded candidate pool. These assets are prerequisites for full training. `statebridge_paper_summary.py` computes performance, retention and paired effects from completed runs.

| Predictor and source | Tested upstream commit | Inference environment / path variable |
|---|---|---|
| [AllMetal3D](https://github.com/lcbc-epfl/allmetal3d) | `245946b` | Python 3.10, PyTorch 2.0.1, CUDA 11.8. `ALLMETAL3D_HOME` |
| [BioMetAll](https://github.com/insilichem/biometall) | `9824965` | Upstream Python 3.7 and NumPy 1.21.6. Set `BIOMETALL_HOME` and `BIOMETALL_PYTHON` to its checkout and interpreter. |
| [MOM2](https://github.com/cerm-cirmmp/MOM2) | `1e2559e` | PyTorch 2.7.1, CUDA 12.6. `MOM2_HOME` |
| [SuperMetal](https://github.com/XiaoboLinlin/SuperMetal) | `ce40740` | Python 3.9, PyTorch 2.2.1, NumPy 1.26.4, SciPy 1.13.1. `SUPERMETAL_HOME` |
| [BiteNet-I](https://github.com/i-Molecule/BiteNetIon) | `e97f043` | TensorFlow 2.12 CPU. Set `BITENET_HOME` and optionally `BITENET_PYTHON` for the child process. |

Install psutil for adapters that monitor worker memory. The adapters record native output semantics and input status. Acquire upstream weights from the linked projects.
