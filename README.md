# Classical and quantum error correction for image transmission over quantum channels: a comparison at equal qubit cost

This is the code, plans and small result files for the paper of the same title (reference in `CITATION.cff`, to be added on publication).

## What the code does

JPEG images (baseline JPEG-75, one restart marker per 8×8 block) are sent over an amplitude-damping quantum channel. Each block is either left unprotected or protected by an error-correcting code. A classifier then reads the received image, and the result is scored as diagnosis agreement with the error-free image.

The codes are compared at equal qubit cost:

- **Quantum:** the [[144,12,12]] bivariate bicycle code with a BP+OSD decoder (`ldpc` 2.4.1). It is applied to all blocks, or to blocks chosen by an importance map: Grad-CAM, a fixed training-mean map, pixel variance, or a random shuffle.
- **Classical:** repetition (3 and 5) and BCH(255,k), each applied uniformly or selectively. Rate-1/3 polar codes are compared at codeword level only.

Each bit is sent through the binary symmetric channel that the damping induces, with flip probability p_u(γ) = ½(1 − √(1 − γ)).

The datasets are PneumoniaMNIST, BRISC 2025 (3-class brain MRI) and RSNA Pneumonia. Senders are ResNet-18; evaluators are DenseNet-121 and EfficientNet-B0.

## Order of work

Every test-set run and the polar comparison were planned in writing, and the plan was committed before the run. `DECISIONS.md` (D1–D91) records each decision, and the plan files state their rules.

**Test-set confirmation of the classical comparison** (`results/classical_compare/TEST_PLAN.md`):

| Commit | Step |
|---|---|
| `c87a982` | Plan (TEST_PLAN.md, D77–D87) and BCH decoder-shortcut proof, before any test image was read |
| `b94cac7` | Run script and validation-only dry run |
| `ff74e39` | Approval and the seed question, before the run |
| `1ad01a4` | Session 1 (PneumoniaMNIST, BRISC) finished; reproduction checks pass |
| `1a44ef8` | Session 2 (RSNA) finished; reproduction checks pass on all three datasets. Committed before the analysis was run |
| `478989b` | The single analysis run: `test.md`, `test.json`, figures |
| `4bc98c3` | Figures replotted from `test.json` and the S1 listing (D89; no new analysis) |

**Rate-1/3 polar code against repetition-3** (`results/classical_compare/POLAR_PLAN.md`):

| Commit | Step |
|---|---|
| `fd9ea0a` | Plan (POLAR_PLAN.md, D90), before any run |
| `8786284` | Polar encoder and decoders, unit tests, run script, before the run |
| `5c6705f` | The single run: `polar.md`, `polar.json`, figure |
| `96cb4d5` | Notes on the dropped unit test and the design flip probability (no new simulation) |

The hashes above refer to the full commit history. That history, and the detailed implementation log, are kept privately, and are available to editors and reviewers on request. This public repository is a snapshot of the final tree.

Many files refer to `IMPLEMENTATION_LOG.md`. That working log is kept with the private history and is not part of this snapshot. The decisions and their order are recorded in `DECISIONS.md` and in the plan files (`results/classical_compare/TEST_PLAN.md`, `results/classical_compare/POLAR_PLAN.md`).

## Layout

| Path | Contents |
|---|---|
| `src/qmit/` | package: JPEG block codec (`jpegblocks`), channel and concealment (`transmit`, `conceal`), [[144,12,12]] code and BP+OSD (`qldpc`), BCH (`bch`), polar (`polar`), data loaders, models, training, importance maps |
| `scripts/` | every experiment; each script's docstring gives its usage and outputs |
| `configs/` | training configurations |
| `tests/` | unit tests (`pytest`) |
| `results/` | small result files (Markdown and JSON), plans, and per-run training histories |
| `figures/` | figures |
| `outputs/` | **not in the repository:** checkpoints, codeword pools, simulation outputs, caches and logs. See "Regenerating what is not in the repository" below. |

## Install

The runs were made on macOS 15.5 with Apple M4 Max (osx-arm64), Python 3.11.18. The pins are exact.

```bash
conda env create -f environment.yml          # main environment "qmit" (installs this repository with pip -e)
conda activate qmit
pytest -q                                    # unit tests; those that read a dataset are skipped when it is absent
```

On another platform: `requirements-lock.txt` holds the same pip pins (use Python 3.11.18 and run `pip install -e .`). Only the conda build pins in `environment.yml` are platform-specific.

PyTorch uses Apple's GPU (MPS) when available and the CPU otherwise (`qmit.utils.get_device`). There is no CUDA path.

The Qiskit-Aer cross-check has its own environment, so that qiskit cannot change the main one. Point `QMIT_AER_PYTHON` at that environment's Python:

```bash
conda env create -f environment-aer.yml      # environment "qmit-aer"
export QMIT_AER_PYTHON="$(conda run -n qmit-aer which python)"
PYTHONPATH=src "$QMIT_AER_PYTHON" -m pytest -q tests/test_aer_check.py
```

## Datasets

The datasets are not in this repository and must not be redistributed. Get each one from its original source, accept its terms, and place it as below. All paths are relative to the repository root.

| Dataset | Source | Place at |
|---|---|---|
| PneumoniaMNIST (MedMNIST v2, CC BY 4.0) | Zenodo record 10519652, https://zenodo.org/records/10519652; `bash download_datasets.sh` downloads it and checks the MD5 sums | `datasets/pneumoniamnist/pneumoniamnist_64.npz` (the other sizes are optional) |
| BRISC 2025 | Kaggle, https://www.kaggle.com/datasets/briscdataset/brisc2025 (Kaggle account; check the licence on the page) | `datasets/brisc2025/brisc2025/` (containing `classification_task/`, `segmentation_task/`, `manifest.csv`) |
| RSNA Pneumonia Detection Challenge (2018), adjudicated release | RSNA, https://www.rsna.org/education/ai-resources-and-training/ai-image-challenge/RSNA-Pneumonia-Detection-Challenge-2018 (terms of use and attribution apply) | `datasets/rsna-pneumonia/`, containing `mdai_rsna_project_x9N20BZa_images_2018-07-20-153330/` (DICOM), `pneumonia-challenge-annotations-adjudicated-kaggle_2018.json` and `pneumonia-challenge-dataset-mappings_2018.json` |

`README_DATASETS.md` has more detail on PneumoniaMNIST and BRISC. Splits, label rules and checksums are fixed in `src/qmit/data/` and checked by `tests/test_data.py` and `tests/test_rsna.py`.

## What needs the datasets

**No dataset needed.** These run from a clean clone:

- the codeword pools and the quantum code's failure-rate table and curve;
- the codeword-level comparison (needs the pools);
- the polar code against repetition;
- the BCH decoder-shortcut proof (`scripts/bch_shortcut_proof.py`; the check needs at least 100,000 trials per code, the default. A shorter run, such as `--n 2000`, is only a smoke run: it reports mismatches but no pass/fail, and writes `bch_shortcut_proof_smoke.json` so the stored result is not overwritten);
- the Aer cross-check;
- the agreement figures replotted from `results/classical_compare/test.json`, and the S1 listing;
- the paper-number tables built from the saved summaries (`scripts/paper_numbers.py`);
- the unit tests that do not read data.

**Datasets needed:**

- training the classifiers;
- the importance maps;
- every image-level simulation.

## Regenerating what is not in the repository

```bash
bash scripts/regenerate_prerequisites.sh pools        # codeword pools, no datasets; recorded 6.5 min
bash scripts/regenerate_prerequisites.sh models       # 11 classifiers, needs datasets; recorded 4.3 h on MPS
bash scripts/regenerate_prerequisites.sh importance   # importance files, needs datasets and models
```

**Pools.** These are exactly reproducible: the seeds are fixed, and the decoder settings are read from `results/qldpc/decoder_sensitivity.json`. Regenerating the γ = 0.12 pool from a clean clone gave arrays identical to the original, with failure counts 1,557 and 81,716.

**Retrained models are not guaranteed to match the original checkpoints.** The checkpoints are not published. Training uses fixed seeds, but GPU (MPS) kernels are not guaranteed to be deterministic, and the ImageNet starting weights are downloaded by torchvision. Retrained models may therefore give different classifier probabilities, and so different image-level numbers from those in `results/` and in the paper.

With retrained models, these checks would fail, because they compare against values produced by the original checkpoints:

- `tests/test_final_capture.py` and `tests/test_final_capture_qubit.py` (exact capture values and the stored table);
- `scripts/classical_compare_test.py check` and `classical_compare_part2.py` / `classical_compare_part3.py check`, if they are run against the original simulation outputs rather than outputs regenerated with the same retrained models;
- the input check in `classical_compare_test.py simulate`, which asserts that the Grad-CAM weights, random draws and quantum masks equal those in `outputs/full/<dataset>_test.npz`;
- any comparison of new numbers with the stored `results/` files.

If every step is rerun in order with the same retrained models, the internal checks are consistent with each other. The resulting numbers are then a new replicate, not the published values.

Retraining has not been tried.

## Reproducing the paper's results

Run each command from the repository root in the `qmit` environment. The "Recorded time" column gives the wall-clock times of the original runs, on a MacBook Pro (Apple M4 Max, 14 cores, 36 GB). Simulations used 12 worker processes on the CPU, with classifier inference and Grad-CAM on MPS in the main process. "Not recorded" means the original run did not log its time.

### Paper items

| Paper item | Command | Where the numbers are | Recorded time |
|---|---|---|---|
| Quantum code failure-rate table and curve | `bash scripts/regenerate_prerequisites.sh pools` | `results/qldpc/pl_curve.md`, `pl_curve_low_gamma.md` (+ `.json`); `figures/pl_curve*.png` | 313 s + 70 s |
| Codeword-level comparison (quantum vs repetition and Golay×6) | `python scripts/classical_compare.py --part 1` (needs the pools) | `results/classical_compare/part1.md` | not recorded |
| Polar code against repetition | `python scripts/polar_compare.py` | `results/classical_compare/polar.md`; `figures/polar_group_failure_vs_gamma.{png,pdf}` | 1347 s |
| Primary analysis (H1, H2; confirmed or not) | test-set run, below | `results/classical_compare/test.md`, "Primary analysis" | see below |
| Agreement at γ = 0.12 (with 95% CIs) | test-set run | `test.md`, per dataset, "Class-balanced agreement", last column | see below |
| Agreement against γ | test-set run | `test.md`, per dataset, "Class-balanced agreement", all γ columns; S4 | see below |
| Uniform against selective | test-set run | `test.md`, agreement tables (uniform and selective rows) and "Cost" | see below |
| Uniform minus selective differences | test-set run; then `python scripts/cc_test_s1_exceptions.py` | `test.md`, "S1"; `results/classical_compare/test_s1_exceptions.md` | seconds for the listing |
| Block fates (intact / concealed / silent) | test-set run | `test.md`, per dataset, "Block fates"; BCH decoder outcomes next to it | see below |
| Classifier performance | test-set run | `test.md`, per dataset, "Classifiers on the reference test images" | see below |
| Aer cross-check and readout-error values | `PYTHONPATH=src "$QMIT_AER_PYTHON" scripts/aer_check.py` | `results/aer_check.md` (check 4: readout error) | last call 673 s; total not recorded |
| The two agreement figures (cost and γ, v2) | `python scripts/cc_test_figures.py` (reads `test.json` only) | `figures/cc_test_agreement_vs_cost_v2.{png,pdf}`, `figures/cc_test_agreement_vs_gamma_v2.{png,pdf}` | seconds |

### The test-set run (needs datasets, models, pools and importance files)

The test-set run checks its six stored schemes against the main transmission outputs before any result is read, so those outputs are made first.

```bash
# main transmission runs (stored schemes)
python scripts/full_run.py --dataset pneumoniamnist --split test                 # recorded 1,850 s
python scripts/full_run.py --dataset brisc3 --split test                         # recorded 83,472 s (23.2 h)
python scripts/full_run.py --dataset rsna --split test --batch-size 100          # recorded 91,183 s (25.3 h), resumable
# classical comparison on the test sets (TEST_PLAN.md)
for ds in pneumoniamnist brisc3 rsna; do
  python scripts/classical_compare_test.py simulate --dataset $ds --split test --batch-size 100 --workers 12
done                                                                              # recorded 1,384 s / 8,336 s / 45,246 s
python scripts/classical_compare_test.py check --split test --datasets pneumoniamnist brisc3 rsna
python scripts/classical_compare_test.py summary --split test                     # recorded 58 s
```

### Validation-image runs and earlier work

These were used to fix the rules before the test sets were used. Each script's docstring gives its usage.

- **Parts 2 and 3** (`scripts/classical_compare_part2.py`, `scripts/classical_compare_part3.py`) give `results/classical_compare/part2.md` and `part3.md`. Recorded times: 124 / 314 / 462 s and 76 / 191 / 280 s. Part 2 on PneumoniaMNIST reuses the draws of `scripts/phase4_pilot.py` (267 s).
- **The dry run** (`scripts/classical_compare_test.py ... --split val`) gives `results/classical_compare/dryrun/`.
- **The full-run summaries and paper numbers** come from `scripts/full_summary.py` and `scripts/paper_numbers.py`.
- **Earlier stages** have their drivers in `scripts/run_*.sh`.

## Compute used

Recorded totals:

- **Training:** 4.30 h on Apple MPS (14 runs);
- **Simulations:** 66.5 h wall-clock, about 798 CPU core-hours at 12 workers.

## Licence and citation

MIT licence (`LICENSE`). To cite, see `CITATION.cff`.
