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

## Open questions
- The handoff document still says BRISC is not downloaded; it is (datasets/brisc2025/brisc2025). Not edited.
