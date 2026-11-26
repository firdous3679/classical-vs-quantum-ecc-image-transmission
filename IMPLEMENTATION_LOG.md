# Implementation log

Scope of this phase: data layer and classifiers for PneumoniaMNIST and BRISC 2025.
Not in scope yet: QLDPC code, noise channel, decoder, VinDr-CXR, Overleaf.

All numbers below come from scripts; their outputs are saved under `results/`.

## Environment

- Conda env `qmit` (Python 3.11). Exact versions: `environment.yml`, `requirements-lock.txt`.
- Recreate: `conda env create -f environment.yml`
- Device: Apple GPU (MPS) when available, else CPU (`src/qmit/utils.py:get_device`).
- Hardware: MacBook Pro, Apple M4 Max.

## Decisions approved on 26 Nov 2026

1. ResNet-18 sender uses a block-aligned stem so the last feature grid has one cell per 8x8 image block.
2. Models train on original images; "clean" test numbers are reported both on the originals and on JPEG-75 versions.
3. BRISC: drop train copies of the 7 train/test duplicate groups; keep one copy of each remaining train-only duplicate group.
4. BRISC validation = 15% of cleaned train, stratified by class. PneumoniaMNIST keeps its official val split.

## Stage log

### Stage 0 — setup (26 Nov 2026)
- Created env, `git init`, `.gitignore` (datasets/, outputs/, checkpoints).

### Stage 1 — data layer (26 Nov 2026)
- Code: `src/qmit/data/{pneumonia,brisc,transforms}.py`. Tests: `tests/test_data.py` (18 tests, all pass, includes sha256 check of every BRISC file).
- Reproduce: `conda activate qmit && pip install -e . && pytest && python scripts/data_summary.py`
- Output: `results/data_summary.md`, `results/data_summary.json`.
- PneumoniaMNIST: the 8 train/val overlap images occur as 10 train rows; all 10 removed -> train 4,698 (1,214 normal, 3,484 pneumonia). No train/test or val/test overlap. 18 extra identical copies inside train and 3 inside test were left as they are.
- BRISC: train 4,211 / val 744 / test 1,000 after dropping 9 train copies of test images and 36 extra copies of train-only duplicates. 3,094 files saved as RGB, none with real colour. Median mask coverage at 128 px: 1.25%.
- Shortcut signals found: no-tumour images are mostly not 512x512 (821/1,198) and are all saved as RGB (1,198/1,198); glioma images are all 512x512. To be tested in Stage 3.
- Preprocessed BRISC arrays are cached in `outputs/cache/` (git-ignored).

## Open questions
- The handoff document still says BRISC is not downloaded; it is (datasets/brisc2025/brisc2025). Not edited.
