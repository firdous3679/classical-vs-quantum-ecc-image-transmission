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

## Decisions made on 26 Nov 2026, after Stage 2
5. Fine-tune both PneumoniaMNIST models on JPEG-75 images, under new run names. The Stage 2 checkpoints and results are kept.
6. The best checkpoint is chosen on JPEG-75 validation AUC only. The test set is never used for tuning.
7. From now on, the reference for "diagnosis agreement" is the JPEG-75 image with no channel noise. Original-image numbers appear in one table only.
8. Stage 3: the BRISC models train on JPEG-75 images from the start.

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

### Stage 2 — PneumoniaMNIST classifiers (26 Nov 2026)
- Models (`src/qmit/models/nets.py`):
  - Sender: ResNet-18 with a block-aligned stem (first conv stride 1, max-pool removed). Its layer4 grid is 8x8 at 64 px, one cell per 8x8 block.
  - Evaluator: standard DenseNet-121.
  - Both start from ImageNet weights, with the first layer summed to 1 channel.
- Settings (`configs/pn_sender.yaml`, `configs/pn_evaluator.yaml`):
  - Image size 64, AdamW, lr 1e-3, weight decay 1e-4, 1 warm-up epoch then cosine, 30 epochs, batch 64.
  - Inverse-frequency class weights.
  - Augmentation: rotation up to ±10° and shift up to ±5%, no flips.
  - Seeds: sender 0, evaluator 1.
  - Checkpoint = epoch with the best validation AUC.
- Smoke test: 256 train / 128 val images, 1 epoch, both models (results in `results/runs/*_smoke`).
- Reproduce: `conda activate qmit && bash scripts/run_stage2.sh` (about 7 min on the M4 Max with MPS).
- Results: `results/classifiers_pneumoniamnist.md`, plus `test_metrics.json` and `test_predictions.csv` for each run in `results/runs/`.
- Note: MPS training is not bit-for-bit deterministic, so a rerun can differ slightly in the last digits.

### Stage 2b — JPEG-75 fine-tuning, PneumoniaMNIST (26 Nov 2026)
- Code: the `jpeg_quality` and `init_from` config keys in `src/qmit/train.py`. Train and val images are JPEG-75 round-tripped once (PIL, baseline, quality 75) before augmentation.
- Settings (`configs/pn_{sender,evaluator}_jpeg75.yaml`):
  - Start from each model's own Stage 2 best checkpoint. Same role, same seed (sender 0, evaluator 1).
  - 10 epochs, AdamW lr 1e-4, cosine schedule, no warm-up. All else as in Stage 2.
- Runs: `pn_sender_resnet18_jpeg75`, `pn_evaluator_densenet121_jpeg75`. Smoke test (1 epoch, 256/128 images) was run first.
- Reproduce: `bash scripts/run_stage2.sh && bash scripts/run_stage2_jpeg75.sh` (the second script needs the first one's checkpoints).
- Results: `results/classifiers_pneumoniamnist.md`, `results/jpeg_label_changes_pneumoniamnist.json`.
- Note: JPEG-75 validation AUC is nearly flat across the 10 epochs (sender 0.9977–0.9984, evaluator 0.9970–0.9977). The epoch-2 choice therefore rests on very small differences.

### Stage 3a — BRISC padding-shortcut check, before any long training (26 Nov 2026)
- Reproduce: `python scripts/brisc_shortcut_check.py`. Outputs are in `results/brisc_shortcut/`.
- No-pixel baseline: a decision tree that sees only the original width, height and padding fraction. Depth chosen on val.
  - No tumour vs tumour, on test: no-tumour recall 0.836, tumour recall 0.981, balanced accuracy 0.909 (chance 0.5).
  - Four classes, on test: accuracy 0.475. It gets 1.000 on glioma, because every glioma image is 512x512.
- Format by split:
  - Test: 117 of 140 no-tumour images and 118 of 306 meningioma images are not 512x512.
  - Train: 595 of 899 no-tumour images and 102 of 1,113 meningioma images are not 512x512.
- Figure `padded_examples.png`:
  - The padding bars are black, like the MRI background, so they are not visible as bars.
  - What does stand out: padded no-tumour heads are narrow and fill only the middle of the frame, and many are low axial slices showing the eyes.
- Verdict: the shortcut is real. Full BRISC training is on hold until a fix is approved.

## Open questions
- PneumoniaMNIST: test specificity (about 0.83) is much lower than validation performance (val AUC 0.999). The official test set seems to come from a different mix than train/val. The models were selected on val only and the test set was not used for tuning.
- JPEG-75 alone lowers specificity (sender 0.838 -> 0.726) and changes 26 sender / 16 evaluator test labels. Decide whether the paper's "clean" reference is JPEG-75, and whether the evaluator should be fine-tuned on JPEG-75 images.
- The handoff document still says BRISC is not downloaded; it is (datasets/brisc2025/brisc2025). Not edited.
