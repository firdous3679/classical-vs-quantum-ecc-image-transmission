# Classical and quantum error correction for image transmission over quantum channels: a comparison at equal qubit cost

This is the code, plans and small result files for the paper of the same title (reference in `CITATION.cff`, to be added on publication).

## What the code does

JPEG images (baseline JPEG-75, one restart marker per 8×8 block) are sent over an amplitude-damping quantum channel. Each block is either left unprotected or protected by an error-correcting code. A classifier then reads the received image, and the result is scored as diagnosis agreement with the error-free image.

The codes compared, at equal qubit cost:

- **Quantum:** the [[144,12,12]] bivariate bicycle code with a BP+OSD decoder (`ldpc` 2.4.1), on all blocks or on blocks chosen by an importance map (Grad-CAM, a fixed training-mean map, pixel variance, or a random shuffle);
- **Classical:** repetition (3 and 5), BCH(255,k) and, at codeword level, rate-1/3 polar codes, each applied uniformly or selectively.

Each block is sent through the binary symmetric channel that the damping induces, with flip probability p_u(γ) = ½(1 − √(1 − γ)).

The datasets are PneumoniaMNIST, BRISC 2025 (3-class brain MRI) and RSNA Pneumonia. Senders are ResNet-18; evaluators are DenseNet-121 and EfficientNet-B0.

### Plans committed before the runs

Every image-level and test-set run was planned in writing and committed before it ran, and the git history shows the order:

- `DECISIONS.md`: one line per decision, D1–D90;
- `IMPLEMENTATION_LOG.md`: every step, with its rules written before running;
- `results/classical_compare/TEST_PLAN.md`: the test-set run;
- `results/classical_compare/POLAR_PLAN.md`: the polar comparison.

## Layout

| Path | Contents |
|---|---|
| `src/qmit/` | package: JPEG block codec (`jpegblocks`), channel and concealment (`transmit`, `conceal`), [[144,12,12]] code and BP+OSD (`qldpc`), BCH (`bch`), polar (`polar`), data loaders, models, training, importance maps |
| `scripts/` | every experiment; each script's docstring gives its usage and outputs |
| `configs/` | training configurations |
| `tests/` | unit tests (`pytest`) |
| `results/` | small result files (Markdown and JSON) and per-run training histories |
| `figures/` | figures |
| `outputs/` | **not in the repository:** checkpoints, codeword pools, simulation outputs, caches and logs. See "Regenerating what is not in the repository" below. |

## Install

The runs were made on macOS 15.5 with Apple M4 Max (osx-arm64), Python 3.11.18. The pins are exact.

```bash
conda env create -f environment.yml          # main environment "qmit" (installs this repository with pip -e)
conda activate qmit
pytest -q                                    # unit tests
```

On another platform: `requirements-lock.txt` holds the same pip pins (use Python 3.11.18 and run `pip install -e .`). Only the conda build pins in `environment.yml` are platform-specific.

PyTorch uses Apple's GPU (MPS) when available and the CPU otherwise (`qmit.utils.get_device`). There is no CUDA path.

The Qiskit-Aer cross-check has its own environment, so that qiskit cannot change the main one:

```bash
conda env create -f environment-aer.yml      # environment "qmit-aer"
PYTHONPATH=src conda run -n qmit-aer python scripts/aer_check.py
```

## Datasets

The datasets are not in this repository and must not be redistributed. Get each one from its original source, accept its terms, and place it as below. All paths are relative to the repository root.

| Dataset | Source | Place at |
|---|---|---|
| PneumoniaMNIST (MedMNIST v2, CC BY 4.0) | Zenodo record 10519652, https://zenodo.org/records/10519652; `bash download_datasets.sh` downloads it and checks the MD5 sums | `datasets/pneumoniamnist/pneumoniamnist_64.npz` (the other sizes are optional) |
| BRISC 2025 | Kaggle, https://www.kaggle.com/datasets/briscdataset/brisc2025 (Kaggle account; check the licence on the page) | `datasets/brisc2025/brisc2025/` (containing `classification_task/`, `segmentation_task/`, `manifest.csv`) |
| RSNA Pneumonia Detection Challenge (2018), adjudicated release | RSNA, from the challenge's dataset release (terms of use and attribution apply) | `datasets/rsna-pneumonia/`, containing `mdai_rsna_project_x9N20BZa_images_2018-07-20-153330/` (DICOM), `pneumonia-challenge-annotations-adjudicated-kaggle_2018.json` and `pneumonia-challenge-dataset-mappings_2018.json` |

`README_DATASETS.md` has more detail on PneumoniaMNIST and BRISC. Splits, label rules and checksums are fixed in `src/qmit/data/` and checked by `tests/test_data.py` and `tests/test_rsna.py`.

## What needs the datasets

**No dataset needed.** These run from a clean clone:

- the codeword pools and the code-level failure curve;
- Part 1, codeword level (needs the pools);
- the polar comparison;
- the BCH decoder-shortcut proof;
- the Qiskit-Aer cross-check;
- the paper-number tables built from the saved summaries (`scripts/paper_numbers.py`);
- the replotted test-set figures and the S1 listing (they read `results/classical_compare/test.json`);
- the unit tests that do not read data (the others skip when `datasets/` is absent).

**Datasets needed:**

- training the classifiers;
- the importance maps;
- every image-level simulation: the main transmission runs, Parts 2 and 3, the test-set confirmation run, and the pilots.

## Regenerating what is not in the repository

```bash
bash scripts/regenerate_prerequisites.sh pools        # codeword pools, no datasets; recorded 6.5 min
bash scripts/regenerate_prerequisites.sh models       # 11 classifiers, needs datasets; recorded 4.3 h on MPS
bash scripts/regenerate_prerequisites.sh importance   # importance files, needs datasets and models
```

- **Pools:** seeded, so they can be regenerated exactly. Check them against the failure counts in `results/qldpc/pl_curve*.json`.
- **Models:** retrained models are not guaranteed to match the original checkpoints bit for bit. MPS kernels are not guaranteed to be deterministic, and the ImageNet weights are downloaded by torchvision. Image-level numbers can therefore differ from the stored results, and the scripts' exact-reproduction checks against the original outputs are not expected to pass. The script header explains this in full.

## Reproducing the results

Run each block from the repository root in the `qmit` environment, in the order given. Times are the recorded wall-clock times of the original runs on a MacBook Pro (Apple M4 Max, 14 cores, 36 GB). Simulations used 12 worker processes on the CPU, with classifier inference and Grad-CAM on MPS in the main process. "Not recorded" means the original run did not log its time.

### Code level (no datasets)

| Result | Command | Output | Recorded time |
|---|---|---|---|
| [[144,12,12]] logical failure vs γ (codeword pools) | `bash scripts/regenerate_prerequisites.sh pools` | `results/qldpc/pl_curve*.{md,json}`, `figures/pl_curve*.png` | 313 s + 70 s |
| Part 1: quantum vs repetition and Golay×6 at equal cost | `python scripts/classical_compare.py --part 1` | `results/classical_compare/part1.{md,json}` | not recorded |
| Rate-1/3 polar vs repetition-3 | `python scripts/polar_compare.py` | `results/classical_compare/polar.{md,json}`, `figures/polar_group_failure_vs_gamma.{png,pdf}` | 1347 s |
| BCH decoder-shortcut proof | `python scripts/bch_shortcut_proof.py` | `results/classical_compare/bch_shortcut_proof.json` | 27 s |
| Qiskit-Aer cross-check | `PYTHONPATH=src conda run -n qmit-aer python scripts/aer_check.py` | `results/aer_check.{md,json}` | last call 673 s; total not recorded |

### Main transmission runs (datasets, models, pools, importance files)

| Result | Command | Output | Recorded time |
|---|---|---|---|
| Validation checks | `python scripts/full_run.py --dataset brisc3 --split val --n-per-class 10`, then `python scripts/full_check.py`; `python scripts/full_run.py --dataset rsna --split val --n-per-class 10 --batch-size 10`, then `python scripts/full_check.py --file outputs/full/rsna_val.npz` | `results/full/*_val_*` | 460 s; 709 s |
| Test set, PneumoniaMNIST | `python scripts/full_run.py --dataset pneumoniamnist --split test` | `outputs/full/pneumoniamnist_test.npz` | 1850 s |
| Test set, BRISC | `python scripts/full_run.py --dataset brisc3 --split test` | `outputs/full/brisc3_test.npz` | 83,472 s (23.2 h) |
| Test set, RSNA | `python scripts/full_run.py --dataset rsna --split test --batch-size 100` (resumable) | `outputs/full/rsna_test.npz` | 91,183 s (25.3 h) |
| Tables and figures | `python scripts/full_summary.py --datasets pneumoniamnist brisc3 rsna`, then `python scripts/paper_numbers.py` | `results/full/*_summary.json`, `*_tables.md`, `report.md`, `paper_numbers.md`; `figures/full_*` | not recorded |

### Classical comparison, validation images (Parts 2 and 3)

| Result | Command | Output | Recorded time |
|---|---|---|---|
| Phase 4 pilot (the PneumoniaMNIST draws Part 2 reuses) | `python scripts/phase4_pilot.py` | `outputs/phase4/pilot_sim.npz` | 267 s |
| Part 2: quantum vs repetition, image level | `python scripts/classical_compare_part2.py simulate --dataset pneumoniamnist`, then the same for `brisc3` and `rsna`; then `check`; then `summary` | `results/classical_compare/part2.{md,json}` | 124 s / 314 s / 462 s |
| Part 3: uniform and selective BCH | `python scripts/classical_compare_part3.py simulate --dataset pneumoniamnist`, then the same for `brisc3` and `rsna`; then `check`; then `summary` | `results/classical_compare/part3.{md,json}` | 76 s / 191 s / 280 s |

### Test-set confirmation of the classical comparison (plan: `results/classical_compare/TEST_PLAN.md`)

| Result | Command | Output | Recorded time |
|---|---|---|---|
| Dry run (5 validation images per dataset) | `python scripts/classical_compare_test.py simulate --dataset <ds> --split val` for each dataset; `... check --split val`; `... summary --split val` | `results/classical_compare/dryrun/` | 27 s / 86 s / 201 s |
| Test sets | `python scripts/classical_compare_test.py simulate --dataset <ds> --split test --batch-size 100 --workers 12` for `pneumoniamnist`, `brisc3`, `rsna` | `outputs/classical_compare/<ds>_test_cc.npz` | 1384 s / 8336 s / 45,246 s (12.6 h) |
| Reproduction check, then analysis | `python scripts/classical_compare_test.py check --split test --datasets pneumoniamnist brisc3 rsna`; `python scripts/classical_compare_test.py summary --split test` | `results/classical_compare/test_reproduction_check.json`, `test.{md,json}`, `figures/cc_test_agreement_vs_{cost,gamma}.png` | 58 s (summary) |
| Replotted figures, S1 listing (read `test.json` only) | `python scripts/cc_test_figures.py`; `python scripts/cc_test_s1_exceptions.py` | `figures/cc_test_*_v2.{png,pdf}`, `results/classical_compare/test_s1_exceptions.md` | seconds |

The test-set run checks its six stored schemes against `outputs/full/<ds>_test.npz` before any result is read. It therefore needs the main transmission runs first, made with the same models.

### Other experiments

The earlier stages, the pilots and the negative-finding experiments are described in `IMPLEMENTATION_LOG.md`, with their `scripts/run_*.sh` drivers. These cover classifier training (Stages 2–3, 6–7b), the codec checks (Phase 2), the importance maps (Phase 3, Stage 4) and the moving-region experiments.

## Compute used

Recorded totals:

- **Training:** 4.30 h on Apple MPS (14 runs);
- **Simulations:** 66.5 h wall-clock, about 798 CPU core-hours at 12 workers.

## Licence and citation

See `LICENSE` and `CITATION.cff`.
