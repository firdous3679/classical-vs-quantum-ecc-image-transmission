# Implementation log

Scope of this phase: data layer and classifiers for PneumoniaMNIST and BRISC 2025.
Not in scope yet: QLDPC code, noise channel, decoder, VinDr-CXR, Overleaf.

All numbers below come from scripts; their outputs are saved under `results/`.

## Environment

- Conda env `qmit` (Python 3.11). Exact versions: `environment.yml`, `requirements-lock.txt`.
- Recreate: `conda env create -f environment.yml`
- 30 Nov 2026: added ldpc 2.4.1 (BP+OSD decoder) and scikit-image 0.26.0; `requirements.txt` (direct dependencies) added.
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

### Stage 3b — crop-to-head fix and its check (26 Nov 2026)
- Code:
  - `transforms.head_box` / `crop_square`. The threshold is max(15, 15% of the 99th percentile) on a lightly blurred image. The box covers every bright region at least 5% as large as the largest one, plus a 4% margin.
  - `brisc.load_pair` applies the same box to the image and the mask.
  - `crop="head"` is now the default. `crop="none"` keeps the Stage 1 pipeline, so the Stage 1 and 3a outputs still reproduce exactly.
- Tests: 21 pass. No tumour pixel is cut by the crop in any of the 5,955 images.
- Check: `python scripts/brisc_crop_check.py`. Outputs are in `results/brisc_shortcut/head_geometry_probe.{md,json}` and `cropped_examples.png`.
  - The head-geometry probe (head height, width, aspect and area in the final 128 px image) separates no tumour from tumour with balanced accuracy 0.818 pad-only and 0.809 after the crop. Chance is 0.5.
  - The remaining cue is head aspect. The 216x369 no-tumour files have narrow heads (median width/height: axial 0.627, coronal 0.546). No-tumour files that are 512x512 do not (axial 0.886, coronal 0.847). Same class and plane, so the narrowness looks like a horizontal squash in the source files, not anatomy.
- Verdict: the crop removes the frame and padding cue but not the shape cue. BRISC training is on hold pending a decision.

### Stage 3c — BRISC becomes a 3-class task (decided 26 Nov 2026)
**Decision:** the BRISC task is now glioma / meningioma / pituitary. no_tumour is dropped from train, val and test. The 4-class code and all probe results are kept, for a possible supplementary 4-class run with aspect augmentation.

**Why no_tumour was dropped. Evidence (all on test, from `results/brisc_shortcut/`):**
- No-pixel baseline (original width, height, padding only): finds no-tumour images with recall 0.836 and balanced accuracy 0.909 (chance 0.5). Source: `metadata_baseline.md`.
- Head-shape probe (head height, width, aspect and area in the final 128 px image): balanced accuracy 0.818 with pad only and still 0.809 after the head crop (chance 0.5). Source: `head_geometry_probe.md`.
- Cause: 354 no-tumour files (235 train, 42 val, 77 test) are 216x369 with horizontally squashed heads. Median head aspect is 0.627 axial and 0.546 coronal, against 0.886 and 0.847 for 512x512 no-tumour files of the same plane. No preprocessing step removes this without inventing a correction or changing the test set.

**3-class data** (`brisc.build_classification_index_3class`, same train/val/test membership as the 4-class index):
- Train 3,312 / val 585 / test 860.
- Rows dropped: 899 / 159 / 140 no_tumour.
- Tests (24 pass) confirm two things. Every test image has a mask in `segmentation_task/test/masks`. The 860 test images are the same files as `segmentation_task/test`, with the same names and identical sha256.

**3-class probe** (`python scripts/brisc3_probe.py`, results in `brisc3_probe.md`). Pass rule fixed before the run: balanced accuracy <= 0.40 (chance 0.333).

| Probe | Balanced accuracy [95% CI] |
|---|---|
| Head shape, crop to head (main) | 0.485 [0.452, 0.520] — **FAIL** |
| Head shape, pad only | 0.592 [0.559, 0.622] |
| No-pixel metadata | 0.464 [0.446, 0.482] |
| Plane label only (diagnostic) | 0.308 [0.282, 0.335] |
| Head shape within axial / coronal / sagittal | 0.525 / 0.600 / 0.652 |

Reading of these numbers (an interpretation, not verified): plane does not explain the signal, and every glioma file is 512x512, so it is not the squash artefact. The likely source is slice choice: a slice is cut through the tumour, so tumour location shapes the head outline. The metadata baseline relies on format: non-512 files are mostly meningioma (118 of 306 meningioma test images, against 102 of 1,113 in train).

Status: training is on hold, as instructed, because the probe failed.

Decision (26 Nov 2026): train the 3-class models anyway, and test context reliance directly with the checks below.

### Stage 3d — 3-class BRISC training and context checks: rules fixed BEFORE running (26 Nov 2026)
**Training** (`configs/brisc3_{sender,evaluator}.yaml`):
- 128 px, crop to head, JPEG-75 train and val from the start.
- ImageNet weights, AdamW lr 1e-3, weight decay 1e-4, 1 warm-up epoch then cosine, 30 epochs, batch 64, no class weights.
- Augmentation: rotation up to ±10°, shift up to ±5%, left-right flip.
- Seeds: sender 0, evaluator 1. Best epoch chosen on JPEG-75 validation macro AUC.
- Smoke test (256/128 images, 1 epoch) passed for both models.

**Checks** (all on the 860 JPEG-75 test images; the reference is the model's prediction on the unerased JPEG-75 image):
1. Erase test, for both models:
   - Tumour region = binary mask (threshold 128) at 128 px, dilated by 1 px. It is filled with the mean grey level of a 3 px ring just outside the region, restricted to head tissue.
   - The erased image is JPEG-75 encoded again before prediction.
   - Control: the same region shape is moved to a random place inside the head, not touching the tumour or its ring, and filled the same way from its own ring. The placement is seeded.
   - Reported: share of test predictions that change, with 95% bootstrap CIs, for tumour erase and control erase, plus the paired difference.
2. Grad-CAM inside the mask, sender only (the evaluator is never used for saliency):
   - Grad-CAM from layer4 (16x16 grid) for the predicted class, upsampled bilinearly to 128 px.
   - Per image: (share of Grad-CAM weight inside the mask) / (mask's share of the image). A value of 1.0 means no better than random.
   - Reported: median and mean over images, with 95% bootstrap CIs.
3. Accuracy per class and by original format group (512x512 or not), with 95% bootstrap CIs.

**Decision rule** (fixed before running, applied to each model separately): the model is reported as **context-reliant** if
- tumour erasure changes fewer than half of the test predictions (share < 0.5), **or**
- tumour erasure changes no more predictions than the control erase (share_tumour <= share_control, comparing point estimates).

### Stage 3d — results (26 Nov 2026)
- Reproduce: `bash scripts/run_stage3.sh` (training takes about 22 min on the M4 Max with MPS; the checks about 3 min).
- Best epochs: sender 14, evaluator 28. Recorded commits: sender fb499a2, evaluator 4e0a9a6. Both clean; the evaluator commit only adds check code.
- Clean test results (JPEG-75 reference, n = 860; `results/classifiers_brisc3.md`):
  - Sender: accuracy 0.978 [0.967, 0.987], macro AUC 0.997 [0.994, 0.999].
  - Evaluator: accuracy 0.987 [0.979, 0.994], macro AUC 0.999 [0.998, 1.000].
  - JPEG-75 alone changes 6 sender and 5 evaluator test labels.
- Context checks (`results/brisc3_context/context_checks.md`):
  - Tumour erase changes 0.210 [0.184, 0.240] of sender predictions and 0.267 [0.238, 0.300] of evaluator predictions.
  - Control erase changes 0.004 (sender) and 0.006 (evaluator). The control region was placed in 817 of 860 images.
  - **Decision rule result: both models are context-reliant**, because the tumour-erase share is below 0.5. They are not context-reliant on the second criterion, since tumour erase changes about 0.20–0.25 more predictions than the control (paired CI excludes 0).
  - By class, tumour erase changes these shares of sender / evaluator predictions: pituitary 0.003 / 0.003, glioma 0.091 / 0.031, meningioma 0.513 / 0.722.
  - Grad-CAM, sender only: median inside-mask ratio 4.96 [4.69, 5.19], above 1 in 95.6% of images.
  - Accuracy by format: 512x512 images 0.978 (sender) / 0.989 (evaluator); other formats 0.975 / 0.975. No visible gap.
- Limitation: the control region must lie inside head tissue, which includes neck and face, so some control patches fall outside the brain.

## Decisions recorded on 26 Nov 2026, before Stage 4 and before any transmission results exist
9. BRISC main metrics: PSNR and SSIM inside the expert mask, and Dice, on all 860 test images.
10. BRISC diagnosis agreement is reported per class:
    - Meningioma is the main classification test.
    - Pituitary and glioma are reported and labelled context-reliant. The evidence is the erase test (Stage 3d): erasing the tumour changes 0.003 / 0.003 of pituitary and 0.091 / 0.031 of glioma predictions (sender / evaluator), against 0.513 / 0.722 for meningioma.

### Stage 4 — importance maps: rules fixed before running (26 Nov 2026)
- Importance sources:
  - Sender Grad-CAM (main). Uses `pn_sender_resnet18_jpeg75` and `brisc3_sender_resnet18` only, never an evaluator. Computed on the JPEG-75 test image for the predicted class, from layer4, upsampled bilinearly, divided by its maximum.
  - Pixel variance (baseline). Variance of each 8x8 block of the JPEG-75 image, divided by the image's maximum.
  - Expert mask (BRISC only, upper bound). The binary mask.
- Block weight = mean of the map over the 8x8 block.
- Tumour-block capture test (BRISC, 860 test images, no channel noise):
  - A tumour block is any 8x8 block with at least one mask pixel.
  - Selection: for each source, take the top k = round(p x 256) blocks, for p = 10%, 20%, 30% (k = 26, 51, 77). Ties are broken at random (seed 0). Random selection is a seeded random permutation (seed 1).
  - Captured share per image = tumour blocks selected / tumour blocks. Reported as the mean over images with a 95% bootstrap CI (2000 resamples, seed 12345), overall and per class. Random selection should score about p.

### Stage 4 — results (26 Nov 2026)
- Code:
  - `src/qmit/importance/{gradcam,blocks}.py`. Grad-CAM refuses any model whose role is not "sender".
  - Tests: `tests/test_importance.py` (6). All 30 tests pass.
- Reproduce: `bash scripts/run_stage4.sh` (about 1 min).
- Outputs:
  - `results/importance/{pneumoniamnist,brisc3}_summary.{md,json}`
  - Figures: `pneumoniamnist_example.png`, `brisc3_example_{glioma,meningioma,pituitary}.png`
  - Block weights: `outputs/importance/*.npz` (git-ignored)
- Rank agreement between variance and Grad-CAM block weights (median Spearman per image): PneumoniaMNIST -0.237 [-0.261, -0.217]; BRISC 0.211 [0.193, 0.225].
- BRISC tumour-block capture (mean share of each image's tumour blocks; 860 test images):

| Budget | Variance | Grad-CAM | Expert mask | Random |
|---|---|---|---|---|
| 10% | 0.059 | 0.770 | 0.992 | 0.108 |
| 20% | 0.254 | 0.886 | 1.000 | 0.205 |
| 30% | 0.482 | 0.927 | 1.000 | 0.301 |

  - Random matches the budget, as expected. Variance is below random at 10%: tumours are bright, even regions with low pixel variance, while the skull rim has high variance.
  - CIs and per-class values are in `brisc3_summary.md`.
- Observations (not yet checked against ground truth):
  - On PneumoniaMNIST, Grad-CAM concentrates on the central chest (mediastinum and inner lung fields).
  - With no region labels for PneumoniaMNIST, its saliency cannot be checked until VinDr-CXR (E6).

### Stage 5 — rules fixed BEFORE running (26 Nov 2026). Everything in Stage 5 is "ideal code, pilot only, not for the paper".

> **SUPERSEDED (30 Nov 2026).** This pilot used an ideal code with cost c_i = B_i (rate 1/2). From 30 Nov 2026 the cost is c_i = 144·ceil(B_i/12) − B_i with the [[144,12,12]] code and BP+OSD (DECISIONS.md, D2 and D6). It will be rerun with the new cost; its numbers must not be used.

**1. Per-block JPEG and B_i**
- Encoding: each test image (already at its training size and crop) is encoded with Pillow (libjpeg) as baseline greyscale JPEG, quality 75, with `restart_marker_blocks=1`. A restart marker therefore follows every 8x8 block. Restart markers do not change the decoded pixels, and this was checked to be identical to the plain JPEG-75 image the models were trained on.
- B_i: our own reader parses the file, cuts the entropy-coded data at each restart marker, removes JPEG byte stuffing, and Huffman-decodes the block with the file's own tables.
  - B_i = the number of bits the decoder consumes for that block: the DC code and its bits, the AC codes and their bits, and the end-of-block code.
  - Not counted in B_i: the 1-bits that pad the segment to a whole byte, stuffed zero bytes, and the 16-bit restart marker. These overheads are recorded separately.
  - Self-check: our decoder applied to the error-free bits must reproduce the libjpeg-decoded image to within a small rounding difference, which is reported.
**2. Qubit-budget capture test** (BRISC, 860 test images)
- Budget per image: C(rho) = rho x sum_i B_i (rate 1/2, so c_i = B_i), for rho = 0.1, 0.2, 0.3.
- Selection: rank blocks by weight (ties at random, seed 0; random scheme = seeded permutation, seed 1). Walk down the ranking and add each block whose cost still fits in the remaining budget. A block that does not fit is skipped, and the walk continues.
- Reported per source (variance, Grad-CAM, expert mask, random), as means over images with 95% bootstrap CIs, overall and per class: tumour-block capture (as in Stage 4), number of protected blocks, and the share of the budget used.
**3. Pilot** — rules fixed on 26 Nov 2026, after Firdous's decision and before any pilot run:
- Images:
  - BRISC: 50 meningioma test images (seeded draw, seed 0).
  - PneumoniaMNIST: 50 test images, 25 normal and 25 pneumonia (seeded draw, seed 0).
- Channel (ideal code):
  - Protected blocks arrive without error.
  - Each payload bit of an unprotected block flips independently with p_u = 0.5(1 - sqrt(1 - gamma)).
  - Grid: gamma in {0.01, 0.02, 0.04, 0.08, 0.12}, rho in {0.1, 0.3}, 10 channel runs per image.
  - The bit-flip pattern is seeded per (dataset, image, gamma, run) and shared by every scheme and rho, so schemes differ only in which blocks they protect.
- Schemes, all under the same budget rule as part 2:
  - none, random (new random choice per image and run), variance, Grad-CAM, expert mask (BRISC only).
  - spread: the same qubit budget with blocks spread evenly, ranked by the bit-reversed raster index.
- Runs. Detection is the only difference between A and B:
  - Run A: syntax-only detection (a block is lost only if it fails to decode); fill = mean of decoded neighbours.
  - Run B: syntax + 16-bit checksum detection (a block is lost if it fails to decode or its checksum fails); same fill as A.
  - Run C (extra): checksum detection, edge-interpolation fill.
  - The checksum is modelled as perfect detection of any bit error in the block. A real CRC-16 misses a random error pattern with probability about 2^-16, which is ignored.
- Fill rule for runs A and B:
  - A lost block takes one grey level: the mean of the pixels of its decoded neighbours (the up to 8 surrounding blocks the receiver trusts).
  - If it has none, it takes the image mean (the mean of all trusted pixels).
  - "Trusted" means decoded in run A, and intact (protected or error-free) in runs B and C. Concealed blocks are never used as neighbours.
- Classical side-channel overhead (error-free, not qubits):
  - Selection mask: L bits per image (64 for PneumoniaMNIST, 256 for BRISC).
  - Runs B and C add 16 checksum bits per block: 1,024 bits per PneumoniaMNIST image and 4,096 per BRISC image. That is about 18% and 20% of the mean payload of 5,557 and 20,502 bits.
- Metrics:
  - Diagnosis agreement: the evaluator's label on the received image equals its label on the error-free per-block JPEG-75 image, decoded by our decoder.
  - Whole-image PSNR, and PSNR inside the expert mask (BRISC), both against the same error-free image.
  - Per image, MSE is averaged over its 10 runs, then converted to PSNR (inf = no error). Reported: median over images.
  - Intact share of unprotected blocks, per gamma.
  - Image-level bootstrap 95% CIs (2000 resamples, seed 12345).
- Every output is labelled "IDEAL CODE, PILOT ONLY, NOT FOR THE PAPER".

### Stage 5 — results so far (26 Nov 2026; ideal code, pilot only, not for the paper)
- Code:
  - `src/qmit/jpegblocks.py`: our own reader of per-block JPEG and a Huffman decoder that tolerates bit errors.
  - `src/qmit/selection.py`: budget-based greedy selection.
  - `src/qmit/conceal.py`: two concealment rules, "mean" and "interp".
  - Tests: `tests/test_jpegblocks.py`. All 34 tests pass.
- Checks:
  - Restart markers leave the decoded pixels unchanged.
  - Our decoder matches libjpeg within 1 grey level (200 images).
  - Corruption stays inside its own block.
- B_i (`results/stage5_pilot/block_bits_summary.md`):
  - PneumoniaMNIST: median 87 bits per block, mean 5,557 bits per image.
  - BRISC: median 80 bits per block, mean 20,502 bits per image.
  - Overhead not counted in B_i: 3.4–3.5 padding bits and 16 marker bits per block.
- Qubit-budget capture (`results/stage5_pilot/budget_capture.md`):
  - At rho = 0.1: Grad-CAM 0.747, variance 0.024, expert mask 0.979, random 0.102.
  - Variance blocks cost 142 bits on average, against 84–86 for Grad-CAM and the expert mask. So variance protects only 14.4 blocks, against 24.2 for Grad-CAM at the same budget.
- Pilot simulator: `scripts/stage5_pilot.py`, smoke-tested on 2 images and 1 run. The smoke outputs were deleted and are not results.
  - The pilot uses the same seeded bit-flip pattern for every scheme.
- Full pilot: run on 26 Nov 2026 (see below).

### Stage 5 — pilot results (26 Nov 2026). IDEAL CODE, PILOT ONLY, NOT FOR THE PAPER
- Reproduce: `bash scripts/run_stage5.sh` (about 5 min). Outputs are in `results/stage5_pilot/`:
  - `pilot_summary.md`
  - `pilot_<dataset>_<detect>_<fill>.{md,json}`
  - `default_class_check.md`
  - Per-run rows in `outputs/stage5/` (git-ignored).
- The checksum's 16 bits per block (runs B and C) are classical side-channel overhead: 1,024 bits per PneumoniaMNIST image and 4,096 per BRISC image. This is in addition to the L-bit selection mask.
- Intact share of unprotected blocks (scheme "none"), at gamma = 0.01 / 0.02 / 0.04 / 0.08 / 0.12:
  - PneumoniaMNIST: 0.80 / 0.65 / 0.42 / 0.19 / 0.08.
  - BRISC: 0.82 / 0.68 / 0.49 / 0.29 / 0.19.
- **Validity problem found: the evaluator falls back to a default class on destroyed images** (`default_class_check.md`).
  - PneumoniaMNIST: a flat grey image of any brightness is called "pneumonia" with probability 1.000. Pneumonia images "agree" about 1.00 at every gamma, even with no protection.
  - BRISC: bright flat images are called "meningioma" and dark ones "glioma". The pilot holds only meningioma images, so with no protection, agreement in runs B and C *rises* with noise (0.90 at gamma 0.04, 0.96 at 0.12).
  - Overall agreement is therefore not a valid metric as it stands.
- What survives on the informative images (PneumoniaMNIST, 25 normal images only), rho = 0.3, run A, gamma = 0.08:
  - Grad-CAM 0.85 [0.74, 0.94]; variance 0.54 [0.44, 0.66]; random 0.57 [0.46, 0.67]; spread 0.50; none 0.48.
  - The gap is smaller at rho = 0.1.
- BRISC PSNR inside the mask, rho = 0.3: the median is inf (no error) for Grad-CAM and the expert mask at every gamma. Variance, random and spread range from about 15 to 29 dB.
- Detection:
  - Checksum detection with a flat mean fill (run B) lowers normal-image agreement compared with syntax-only detection (run A).
  - Edge interpolation (run C) recovers most of it.
  - Likely reason (not tested): most corrupted blocks carry only a few flipped detail bits and look nearly right, so replacing them with a flat patch removes more than it repairs.

## Decisions recorded on 26 Nov 2026, after the Stage 5 pilot and before any re-run
11. Headline metrics: **class-balanced diagnosis agreement** and **AUC on received images**, both with 95% CIs.
    - Class-balanced agreement = the mean over reference classes of the per-class agreement. The reference class is the evaluator's label on the error-free JPEG-75 image.
    - Always reported next to them: per-class agreement, and the **destroyed-image floor**. The floor is the agreement and AUC a featureless image would score. It is computed from the evaluator's predictions on flat grey images, at a set of grey levels to be fixed in the experiment script before it runs.
12. No "non-diagnostic" threshold. Instead, report the share of concealed blocks per image.
13. Main pipeline: syntax-only detection (a block is lost only if it fails to decode), edge-interpolation fill, no checksum. Runs A (syntax, mean fill) and B (checksum, mean fill) of the Stage 5 pilot stay in this log as a documented ablation.
14. BRISC agreement uses all three tumour classes. Meningioma is still reported separately as the main classification test, with glioma and pituitary labelled context-reliant (decision 10).

### Stage 6 — RSNA Pneumonia data layer (26 Nov 2026)
- Rules (Firdous): see the docstring of `src/qmit/data/rsna.py`.
  - Labels from the "Calculated" group only: opacity vs no opacity, where no opacity = Normal + No Lung Opacity / Not Normal. 316 unlabelled images dropped.
  - Expert region: the Calculated "Lung Opacity" boxes.
  - Split by patient (img_id prefix) 70/15/15, stratified by patient label. A patient counts as positive if any of their images shows opacity (1,946 patients have images of both labels). Seed 0.
- Environment: added pydicom 3.0.2; `environment.yml` and `requirements-lock.txt` updated.
- Verified, and covered by tests (`tests/test_rsna.py`, 8 tests; 42 tests pass in total):
  - 30,000 images and 12,274 patients, with up to 75 images per patient. 316 images have no Calculated label.
  - After the drop: 29,684 images from 12,233 patients. Opacity 7,106; no opacity 22,578 (Normal 9,790 + Not Normal 12,788).
  - Boxes exist exactly on the opacity images, all in 1024x1024 coordinates; 11,390 boxes in total.
  - Every DICOM is 1024x1024, 8-bit, MONOCHROME2, stored as baseline JPEG inside the DICOM.
- Split (`results/rsna/data_summary.md`):
  - Train: 8,563 patients, 20,563 images.
  - Val: 1,835 patients, 4,625 images.
  - Test: 1,835 patients, 4,496 images.
  - Opacity share: 0.239 / 0.254 / 0.228 (train / val / test).
  - Identical decoded images: 3 groups, none across folds, 1 across patients.
- Context cue found:
  - Opacity share is 0.405 for AP films (5,492 of 13,555) and 0.100 for PA films (1,614 of 16,129).
  - Some AP films carry burned-in text ("PORTABLE", "AP").
  - To be tested like BRISC (Stage 3) once models exist.
- Expert-region size (median [5th–95th percentile]):

| Quantity | 128 px | 224 px |
|---|---|---|
| Box short side (px) | 25.1 [12.8–38.5] | 43.8 [22.3–67.4] |
| Box short side (8x8 blocks) | 3.1 [1.6–4.8] | 5.5 [2.8–8.4] |
| Region share of image | 0.081 | 0.082 |
| Region blocks per image | 32 of 256 | 84 of 784 |

- Reproduce: `pytest tests/test_rsna.py && python scripts/rsna_data_summary.py` (DICOM decoding takes about 1.5 min the first time; cached in `outputs/cache/`).
- Not started: training, capture test and floor check. They wait for the image-size decision.

### Stage 6b — RSNA rules fixed BEFORE any RSNA training (26 Nov 2026)
**Image size.** 128 px is the default. Size check:
- Train one evaluator at 128 px and one at 224 px with identical settings (JPEG-75, seed 1). Compare validation AUC only, never test.
- **Rule:** if 224 beats 128 by more than 0.02 validation AUC, stop and tell Firdous. Otherwise continue at 128.
- If 128 is kept, its size-check evaluator *is* the final RSNA evaluator. Same config and seed; selected on validation only.

**Training settings** (same recipe as the other datasets):
- ImageNet weights; AdamW lr 1e-3, weight decay 1e-4; 1 warm-up epoch then cosine; 30 epochs; batch 64.
- Inverse-frequency class weights (about 24% opacity).
- Augmentation: rotation up to ±10°, shift up to ±5%, no flips (chest X-ray).
- JPEG-75 train and val images. Best epoch chosen on validation AUC.
- Seeds: sender ResNet-18 (block-aligned) 0, evaluator DenseNet-121 1.

**View-position safeguards:**
- View-only baseline: AUC on the test set from the AP/PA label alone (AP = 1, PA = 0), with a 95% bootstrap CI.
- Every RSNA result (clean AUC, agreement, capture) is reported for all images, AP only and PA only.

**Context checks after training** (rules as in BRISC Stage 3d, adapted):
- Erase test, both models, on the opacity test images:
  - Region = union of the expert boxes at 128 px, dilated by 1 px, filled with the mean of a 3 px ring just outside it, restricted to body tissue (same threshold rule as the BRISC head mask).
  - Control = the same region moved to a random place inside the body, not touching the boxes or their ring. Seeded placement, up to 1,000 tries. Images where no place exists are reported and left out of the paired comparison.
  - The erased image is re-encoded with JPEG-75. Reported: share of predictions that change, with 95% CIs, tumour-style erase vs control, and the paired difference.
  - **Decision rule:** a model is called context-reliant if the box-erase share is below 0.5, or not above the control share.
- Grad-CAM, sender only: (share of Grad-CAM inside the boxes) / (box share of the image), on opacity test images.
- Flat-image floor: evaluator predictions on flat grey images at levels 0, 32, 64, ..., 224 and 255, and the implied per-class agreement, class-balanced agreement and AUC floor.

**Capture tests:** as in Stage 4 (top 10/20/30% of blocks) and Stage 5 (qubit budget rho = 0.1/0.2/0.3), for variance, Grad-CAM, expert boxes and random. A region block is any block with at least one box pixel. Opacity test images only.

### Stage 6b — RSNA results, 128 px (27 Nov 2026)
Commands: `scripts/run_stage6.sh` (each step is one command). Tables: results/rsna/classifiers_128.md and results/rsna/context_capture_128.md.

**Training.**
- Sender ResNet-18 (seed 0): best validation AUC 0.868 at epoch 9 of 30. Validation AUC then fell to about 0.837 (over-fitting). The epoch-9 checkpoint is used; selection was on validation only. Time 90 min (MPS).
- Evaluator DenseNet-121 (seed 1): the size-check run, best validation AUC 0.873 at epoch 15.

**Clean test results (JPEG-75 reference), AUC [95% CI]:**
- View-only baseline: 0.713 [0.698, 0.728].
- Sender: all 0.865 [0.854, 0.877]; AP 0.804 [0.785, 0.823]; PA 0.839 [0.813, 0.864].
- Evaluator: all 0.874 [0.862, 0.885]; AP 0.818 [0.799, 0.837]; PA 0.850 [0.825, 0.873].
- Within each view, AUC is still 0.80–0.85. So the models are not just reading AP vs PA.
- PA sensitivity is low (sender 0.52, evaluator 0.50; only 9% of PA films show opacity).
- JPEG-75 alone changes 366 sender and 236 evaluator test labels (of 4,496).

**Context checks (rule fixed above):**
- Erase test, share of predictions changed (box vs control):
  - Sender: 0.302 vs 0.060. **Context-reliant = YES** (share < 0.5).
  - Evaluator: 0.617 vs 0.083. **Context-reliant = NO.**
  - Similar in AP and PA.
- The control region could be placed in 601 of 1,024 opacity images (the boxes often cover most of the lungs).
- Sender Grad-CAM in the boxes: median ratio 2.31 (AP 2.33, PA 2.24); ratio > 1 for 86% of images.
- Flat-image floor (evaluator): dark flat images (0–96) give opacity; bright ones (128–255) give no opacity. A flat received image gives class-balanced agreement 0.5 and AUC 0.5.

**Capture (opacity test images, all; AP / PA in the table):**
- Top 10% of blocks: Grad-CAM 0.336, variance 0.028, random 0.102, expert boxes 0.709.
- Qubit budget ρ = 0.1: Grad-CAM 0.330, variance 0.012, random 0.100, expert boxes 0.695. Variance protects fewer blocks (15.4 vs about 26), because the high-variance blocks cost more bits.

### Stage 7 — ideal-code pilot on three datasets: rules fixed BEFORE running (27 Nov 2026)

> **SUPERSEDED (30 Nov 2026).** This pilot used an ideal code with cost c_i = B_i (rate 1/2). From 30 Nov 2026 the cost is c_i = 144·ceil(B_i/12) − B_i with the [[144,12,12]] code and BP+OSD (DECISIONS.md, D2 and D6). It will be rerun with the new cost; its numbers must not be used.

Label on every output: **"IDEAL CODE, PILOT ONLY"**.

**Pipeline** (decision 13): per-block JPEG-75 with restart markers; protected blocks arrive error-free; unprotected payload bits flip with p_u = 0.5(1 − sqrt(1 − γ)); syntax-only detection; edge-interpolation fill. The same bit flips (seeded by dataset, image, γ, run) are used for every scheme and ρ.

**Images.** 200 test images per dataset, seed 0, sampled without replacement and balanced on the ground-truth label:
- PneumoniaMNIST (64 px): 100 normal, 100 pneumonia.
- BRISC 3-class (128 px): 67 glioma, 67 meningioma, 66 pituitary.
- RSNA (128 px): 50 in each of AP/no opacity, AP/opacity, PA/no opacity, PA/opacity.

**Grid.** γ = 0.01, 0.02, 0.04, 0.08; ρ = 0.1, 0.2, 0.3; 10 channel runs.
**Schemes.** none, random, spread, variance, Grad-CAM, expert region (BRISC mask; RSNA boxes). On RSNA no-opacity images the expert map is empty, so the expert scheme there picks blocks by the fixed tie-break order (like a fixed random pick).
**Evaluators.** pn_evaluator_densenet121_jpeg75, brisc3_evaluator_densenet121, rsna_evaluator_densenet121_128.

**Metrics** (all with 95% bootstrap CIs: 2000 resamples of images, seed 12345; the same resamples for every scheme, so differences are paired):
- Reference label = evaluator label on the error-free JPEG-75 image (our own decode).
- Per-image agreement = share of the 10 runs whose label equals the reference.
- Per-class agreement = mean per-image agreement over images of that reference class. Class-balanced agreement = mean of the per-class agreements.
- AUC on received images = AUC of the evaluator's probability against the **ground-truth** label, computed per run and averaged over the 10 runs. BRISC: macro one-vs-rest AUC. The clean JPEG-75 AUC on the same images is reported as the ceiling.
- Flat-image floor: evaluator on flat grey images, levels 0, 32, 64, 96, 128, 160, 192, 224, 255. For each level: predicted class, per-class agreement (1 for that class, 0 for others), class-balanced agreement = 1/K, AUC = 0.5.
- Concealed-block share = concealed blocks / all blocks, mean over runs, then mean over images.
- PSNR against the error-free JPEG-75 image, inside the expert region (BRISC: all images; RSNA: opacity images) and on the whole image. Median over images of the per-image PSNR (MSE averaged over runs).
- RSNA: every result for all, AP only and PA only.

**Go/no-go rule** (from Firdous, fixed now):
- A dataset passes if, at ρ = 0.2 and for **each** of γ = 0.01, 0.02 and 0.04, Grad-CAM minus variance has a paired 95% CI entirely above zero for **both** class-balanced agreement and AUC (6 conditions).
- RSNA is judged on all images (AP/PA shown but not used by the rule).
- **GO** if RSNA passes and at least one of PneumoniaMNIST and BRISC passes. Otherwise **NO-GO**: stop and report.

### Stage 7 — results (27 Nov 2026). IDEAL CODE, PILOT ONLY
Reproduce: `bash scripts/run_stage7.sh` (simulation about 5 min on the M4 Max; analysis about 1 min). Outputs: `results/stage7_pilot/` (summary.md, decision.json, <dataset>.{md,json}); raw per-run results in `outputs/stage7/`.
- Smoke test first (2 images, 1 gamma, 2 runs per dataset). The fast bootstrap AUC was checked against sklearn (binary and macro 3-class, including a resample): identical.
- Reference vs libjpeg evaluator labels: 0, 0 and 1 mismatches of 200 (PneumoniaMNIST, BRISC, RSNA).

**Go/no-go: GO.** All 9 dataset × γ conditions pass on both metrics (Grad-CAM − variance at ρ = 0.2, paired 95% CI above zero):
- PneumoniaMNIST: agreement +0.016 / +0.031 / +0.086; AUC +0.002 / +0.004 / +0.012 (γ = 0.01 / 0.02 / 0.04). Small but above zero; the AUC lower bound at γ = 0.01 is +0.0004.
- BRISC: agreement +0.076 / +0.148 / +0.203; AUC +0.033 / +0.088 / +0.199.
- RSNA (all): agreement +0.054 / +0.080 / +0.126; AUC +0.021 / +0.043 / +0.080. Also above zero within AP and within PA (PA AUC at γ = 0.01: +0.015, lower bound +0.001).

**Other observations (ρ = 0.2, γ = 0.04):**
- Grad-CAM beats the expert region on class-balanced agreement on BRISC (0.646 vs 0.517) and RSNA (0.835 vs 0.770), and on BRISC AUC. Likely reason: both models also use context outside the lesion (Stage 3d, Stage 6b), so protecting only the lesion leaves part of what the evaluator uses unprotected. Not tested.
- Errors push towards one class. PneumoniaMNIST: normal agreement 0.62 (none) → 0.87 (Grad-CAM); pneumonia stays about 0.98. RSNA: opacity agreement 0.43 → 0.71; no opacity stays about 0.94. So channel damage mainly turns opacity into "no opacity", the clinically dangerous direction. BRISC: glioma and pituitary drop most.
- Grad-CAM protection trades whole-image PSNR for region PSNR (RSNA whole 21.5 dB vs variance 22.0; RSNA box PSNR 28.5 vs 24.0).
- Concealed-block share ranges from about 0.12 (none) to 0.09 (protected schemes) at γ = 0.04.
- RSNA clean AUC on the 200 view-balanced images is 0.818, lower than within AP (0.849) or PA (0.855), because balancing the views removes the view cue.

### Stage 7b — rules fixed BEFORE running (27 Nov 2026). IDEAL CODE, PILOT ONLY

> **SUPERSEDED (30 Nov 2026).** This pilot used an ideal code with cost c_i = B_i (rate 1/2). From 30 Nov 2026 the cost is c_i = 144·ceil(B_i/12) − B_i with the [[144,12,12]] code and BP+OSD (DECISIONS.md, D2 and D6). It will be rerun with the new cost; its numbers must not be used.

Same 200-image samples, seeds, channel, detection (syntax), fill (interp), γ, ρ, runs and bootstrap as Stage 7.

**1. Expert schemes** (BRISC and RSNA; PneumoniaMNIST has no lesion annotation).
- A lesion block = any 8x8 block with at least one lesion pixel (BRISC mask; RSNA boxes).
- "expert" = **lesion only**, unchanged from Stage 7: lesion blocks ranked by the share of their pixels inside the lesion; no other block has weight, so after the lesion the greedy budget fill follows the fixed tie-break order.
- "expert_near" = **lesion + nearby**: lesion blocks first (same order as "expert"), then every other block by Euclidean distance between block centres to the nearest lesion block, nearest first. Equal distances are broken by the same fixed tie-break order (seed 0). No random fill.
- Lesion subset: BRISC all 200 images; RSNA the 100 ground-truth opacity images (50 AP, 50 PA). All expert comparisons are reported on this subset only, with none, random, spread, variance and Grad-CAM on the same images.
- Reported on the lesion subset, for every scheme: class-balanced and per-class agreement (reference classes as in Stage 7), PSNR inside the lesion (median over images), concealed-block share. BRISC: AUC (macro) as well. RSNA: AUC is undefined (one ground-truth class), so report instead the **opacity call rate** = share of runs where the received image is labelled opacity, with its value on clean JPEG-75 images; RSNA also split by AP and PA.
- Paired differences reported (95% CI, descriptive, no decision rule): expert_near − expert, expert_near − Grad-CAM, expert − Grad-CAM.
- The Stage 7 schemes are re-simulated with the same seeds, so their received images are identical to Stage 7.

**2. Second evaluator: EfficientNet-B0** (torchvision, ImageNet weights, first conv summed to 1 channel, standard strides, classifier replaced).
- One per dataset; same split and image size; trained on JPEG-75 train/val images from the start (PneumoniaMNIST too, unlike its DenseNet evaluator, which was fine-tuned on JPEG-75 from an original-image checkpoint); **seed 2**.
- Same recipe as the DenseNet evaluators: AdamW lr 1e-3, weight decay 1e-4, 1 warm-up epoch then cosine, 30 epochs, batch 64, same augmentation and class weights per dataset; best epoch on validation AUC. Smoke test first.
- Report clean AUC on the whole test set (JPEG-75 and original), with CIs; RSNA also AP and PA.
- Re-run the Stage 7 simulation with this evaluator (reference = its own label on the error-free JPEG-75 image) and apply the **same go/no-go rule** as Stage 7: Grad-CAM − variance, ρ = 0.2, γ = 0.01, 0.02, 0.04, paired 95% CI above zero for class-balanced agreement and AUC; GO if RSNA passes and at least one other dataset passes.
- Grad-CAM still comes from the sender only (decision: the evaluator is never used to build an importance map).

### Stage 7b — results (27 Nov 2026). IDEAL CODE, PILOT ONLY
Reproduce: `bash scripts/run_stage7b.sh` (EfficientNet training about 35 min in total; simulations about 15 min; analysis a few minutes). Outputs: `results/stage7b_pilot/` (summary.md, evaluators.md, expert_7b_densenet.md, expert_7b_effb0.md, 7b_effb0/).
- Checks: smoke tests for the three EfficientNet configs and for the new scheme. With `--expert-near` the Stage 7 schemes are reproduced exactly (same MSE, probabilities identical).
- Reference vs libjpeg label mismatches with EfficientNet-B0: 0, 0, 2 of 200.

**Second evaluator (EfficientNet-B0, seed 2), clean test AUC (JPEG-75):**
- PneumoniaMNIST 0.975 [0.960, 0.988] (DenseNet 0.990); BRISC 1.000 [0.999, 1.000] (0.999); RSNA 0.879 [0.868, 0.890] (0.874), AP 0.822, PA 0.861.

**Go/no-go with EfficientNet-B0 (same rule): GO.** RSNA and BRISC pass; PneumoniaMNIST fails.
- PneumoniaMNIST: agreement +0.007 [−0.000, +0.015] at γ = 0.01; AUC CI includes zero at γ = 0.01 and 0.02.
- All Grad-CAM − variance gains are smaller than with DenseNet (about half on RSNA). The EfficientNet evaluator is less hurt by the channel overall (e.g. BRISC 'none' agreement at γ = 0.04, ρ = 0.2: 0.757 vs 0.403).

**Expert schemes (lesion subset, ρ = 0.2):**
- "Lesion + nearby" beats "lesion only" almost everywhere (BRISC DenseNet agreement +0.037 to +0.077, all CIs above zero; RSNA opacity call rate +0.011 to +0.094).
- BRISC: Grad-CAM still beats lesion + nearby (DenseNet agreement −0.013 to −0.052, CIs below zero; EfficientNet −0.006 to −0.025).
- RSNA: lesion + nearby and Grad-CAM are about equal with DenseNet (CIs include zero for the opacity call rate at every γ). With EfficientNet, lesion + nearby gives a higher opacity call rate (+0.015 to +0.078, CIs above zero).
- PSNR inside the lesion: lesion-only and lesion + nearby give inf (error-free) on most images; Grad-CAM gives inf on BRISC and 28.5–35.4 dB on RSNA (all, γ ≤ 0.04).
- **Caveat:** on the RSNA opacity subsets, the reference "no opacity" class is tiny (DenseNet: 24 of 100 images; AP: 2; EfficientNet AP: 1). Class-balanced agreement there is unstable (some point estimates lie outside their bootstrap CI). Use the opacity call rate for RSNA lesion results.

### Final results — lesion capture under the qubit budget (27 Nov 2026)
Purpose: the paper's capture table (Table 7, Section 6.3) must not cite a pilot file. BRISC numbers came from `results/stage5_pilot/budget_capture.md` (stamped pilot); the capture test uses no channel and no code, so the numbers stand. **No rule and no number changed; only moved and relabelled.**
- New: `scripts/final_capture.py` → `results/final/capture_budget.{md,json}` (no pilot label). BRISC all 860 test images; RSNA the 1,024 opacity test images (also AP / PA). Per dataset and rho: capture [CI], protected blocks [CI], mean B_i of protected blocks.
- Rules exactly as Stage 5 / 6b: C(ρ) = ρ·ΣB_i, c_i = B_i, ρ = 0.1/0.2/0.3; greedy, skip what does not fit; one tie-break generator (seed 0) per (ρ, source) walked over the images in test order; random weights seed 1 (BRISC: 860 × 256; RSNA: drawn for the whole 4,496-image test set, as in Stage 6b); lesion block = any block with a lesion pixel; weights from the Stage 4 / 6b importance files; bootstrap 2000, seed 12345.
- Code reuse, no copies: the identical bootstrap-mean helper that existed in three scripts (stage4_importance, stage5_budget_capture, brisc3_context_checks) was moved to `qmit.metrics.boot_mean`; those scripts now import it. The selection loop the Stage 5 and 6b scripts used is now `qmit.selection.select_budget_rows` (calls `select_budget`).
- Check (`python scripts/final_capture.py --check`): 300 values compared with the Stage 5 / 6b JSON files (capture value, CI and n; protected blocks; mean B_i) — **0 differ, exact float equality**. Test: `tests/test_final_capture.py` (also asserts the Section 6.3 numbers). All 43 tests pass.
- New values not in the old files (no old value to compare): RSNA protected-blocks CI and RSNA mean B_i of protected blocks (ρ = 0.1: variance 103.7, Grad-CAM 61.9, lesion only 62.0, random 60.8).
- Reproduce: `bash scripts/run_final.sh`.

## New brief (30 Nov 2026): QLDPC simulation, Phases 0–4
From here the work follows the brief of 30 Nov 2026 (QLDPC code, decoder, pilot). Rules for how it fits the earlier work, as set by Firdous: DECISIONS.md (D1–D6). Every setting: PARAMETERS.md.

### Phase 0 — setup (30 Nov 2026)
- Extended the existing project (D1); same conda env `qmit` (D7). Installed ldpc 2.4.1 and scikit-image 0.26.0. Legacy `bposd` not installed (D8).
- Decoder API checked from the installed docstring: `ldpc.BpOsdDecoder(pcm, error_rate, max_iter, bp_method, ms_scaling_factor, schedule, osd_method, osd_order)` (D9). Library default ms_scaling_factor = 1.0; the brief does not set it, so it goes into the Phase 1 sensitivity check.
- Transmission model checked numerically before any code is written:
  - Twirling the amplitude-damping + phase-damping Kraus operators reproduces pX = pY = γ/4 and pZ = 1/2 − γ/4 − (1/2)√((1−γ)(1−λ)), and pZ + pY = p_u, for γ ∈ {0.02, 0.06, 0.12, 0.3}, λ ∈ {0, 0.05, 0.2}: largest difference 6e−17.
  - The [[144,12,12]] matrices: n = 144, Hx Hzᵀ = 0, rank Hx = rank Hz = 66, k = 12, every check weight 6 (every qubit in 3 checks of each type).
  - Logic checked: Z errors flip X-basis bits; they are detected by Hx; one X-basis measurement of all qubits gives both the bits and a noiseless syndrome. No error found in the model.
- One live decode with `BpOsdDecoder` on Hx succeeded (syndrome matched).
- Earlier pilots (Stage 5, 7, 7b) marked SUPERSEDED (D6).
- Added: DECISIONS.md, PARAMETERS.md, requirements.txt, figures/.

### Phase 1 — rules fixed BEFORE the sensitivity check and the pools (30 Nov 2026)
Code in `src/qmit/qldpc.py`; tests in `tests/test_qldpc.py` (12 pass: code parameters, logical operators, stabiliser residual, channel formulas against a numerical twirl, simulated flip rate against p_u, decoder corrects every weight-1 and 500 random weight-2 errors, decoding independent of how shots are split).
- **Logical operators:** Lx = basis of ker(Hz) modulo the X stabilisers, Lz = basis of ker(Hx) modulo the Z stabilisers, both chosen greedily in a fixed order and paired by symplectic Gram–Schmidt so that Lx Lzᵀ = I. No randomness.
- **Sampling:** every qubit gets I, X, Y or Z independently with the twirled probabilities. e_z = Z or Y, e_x = X or Y. The same samples feed the Z-type decoding (Hx, Lx: the data bits) and the X-type decoding (Hz, Lz: for completeness).
- **Decoder prior:** error_rate = pZ + pY for Z-type, pX + pY for X-type.
- **Failure:** a codeword fails if any of its 12 logical bits flips. Also reported: mean number of flipped bits per codeword and the per-bit flip rate.
- **Confidence intervals:** exact Clopper–Pearson 95%. With zero failures: one-sided 95% upper bound 1 − 0.05^(1/N) (about 3/N).
- **Reference:** an unprotected group of 12 bits fails with 1 − (1 − p_u)^12 (formula).
- **Pool size: 1,000,000 shots per (γ, λ)** instead of the brief's starting 200,000. Measured decoding cost is at most 0.3 ms per shot, so a pool takes minutes, and five times more shots gives a five times lower zero-failure bound.
- **Seeds:** pool rng = numpy default_rng([2026, round(1000·γ), round(1000·λ)]); sensitivity rng = default_rng([2027, round(1000·γ), 0]).

**Sensitivity check rule** (fixed now):
- γ = 0.08 and 0.12 (where failures are frequent), λ = 0, 100,000 shots, the same error samples for every setting (paired).
- Baseline = the brief: min-sum, 100 iterations, OSD_CS order 10, scaling factor 1.0 (library default), parallel schedule.
- One knob changed at a time: scaling factor 0.625 and 0.9; product-sum BP; max iterations 50, 200 and 1,000; OSD order 0, 5 and 15; OSD_E order 10; serial schedule.
- Paired comparison on shots where exactly one setting fails: exact two-sided binomial (McNemar) test.
- **A knob changes from the brief's value only if the variant lowers P_L at both γ, by at least 10% relative, with p < 0.05 at both.** If several values of one knob qualify, take the one with the larger mean reduction. If knobs change, the combination is checked once more (paired against the baseline) before use. Time per shot is reported but does not decide.

### Phase 1 — results (30 Nov 2026)
Reproduce: `bash scripts/run_phase1.sh` (about 10 min). Outputs: `results/qldpc/decoder_sensitivity.md`, `results/qldpc/pl_curve.md`, `figures/pl_curve.png`; pools in `outputs/qldpc/` (git-ignored, rebuilt exactly from the seeds).

**Decoder sensitivity** (100,000 paired shots at γ = 0.08 and 0.12; rule fixed before running):
- Qualified and adopted: scaling factor 0.9, 1,000 iterations, serial schedule. Final settings: min-sum, scaling 0.9, 1,000 iterations, serial, OSD_CS order 10 (D16).
- Combination against the brief's settings: P_L 54 → 6 failures at γ = 0.08, 429 → 168 at γ = 0.12 (McNemar p 3e−12 and 4e−48).
- Did not qualify: scaling 0.625 (worse at 0.08), product-sum, 50 iterations, OSD order 0/5/15, OSD_E, and 200 iterations (qualified, but 1,000 was better).
- Checked an odd row: 50 iterations gave P_L 0.18 at γ = 0.12. Cause: with the brief's settings BP had not converged on 1,215 of 4,949 noisy codewords after 50 iterations (86 after 100). When BP does not converge, OSD gets poor soft information and returns a valid but heavy guess (mean weight 16 against a true weight of 4.5). Every guess matched its syndrome (asserted on every shot). Not a bug.

**Logical failure rate P_L** (1,000,000 codewords per γ, λ = 0; data bits = Z-type):

| γ | p_u | P_L (data bits) [95% CI] | 12 unprotected bits | P_L, X-type |
|---|---|---|---|---|
| 0.02 | 0.00503 | 0 failures, < 3.0e−6 | 0.0587 | 1.0e−6 |
| 0.04 | 0.01010 | 4.0e−6 [1.1e−6, 1.0e−5] | 0.1147 | 9.0e−5 |
| 0.06 | 0.01523 | 1.4e−5 [7.7e−6, 2.4e−5] | 0.1682 | 1.27e−3 |
| 0.08 | 0.02042 | 1.06e−4 [8.7e−5, 1.28e−4] | 0.2193 | 7.93e−3 |
| 0.10 | 0.02566 | 4.85e−4 [4.43e−4, 5.30e−4] | 0.2680 | 3.05e−2 |
| 0.12 | 0.03096 | 1.56e−3 [1.48e−3, 1.64e−3] | 0.3143 | 8.17e−2 |

- The code lowers the chance that a 12-bit group is damaged by a factor of about 200 at γ = 0.12 and by more than 10,000 at γ ≤ 0.06.
- X-type failures are 20–90 times more frequent (X-type probability per qubit is γ/2, about twice the Z-type), but they do not touch the data bits in this encoding.
- BP converged on at least 99.93% of codewords at every γ.

### Phase 1 — two checks before Phase 2 (30 Nov 2026)
1. **Seeds.** Pools use default_rng([2026, round(1000·γ), round(1000·λ)]) (stored in each pool file); the sensitivity check uses default_rng([2027, round(1000·γ), 0]). Different streams, so no regeneration needed. Measured: of the first 100,000 shots at γ = 0.08, 290 are identical at the same position (271 error-free in both, 19 matching tiny errors), about what independence predicts (about 260 and 17); at γ = 0.12, 8.
2. **The 50-iteration row, measured** (`python scripts/phase1_iteration_check.py` → `results/qldpc/iteration_check.md`; starting settings, γ = 0.08, the 100,000 sensitivity samples):
   - BP converged on 93.07% of shots at 25 and at 50 iterations (identical counts), 99.04% at 75, 99.66% at 100, 99.97% at 200.
   - Failure rate: 0.0467 (25), 0.0466 (50), 0.0020 (75), 0.00054 (100), 0.00008 (200).
   - When BP converged, failures were 0–2 shots out of about 90,000; when it did not, 15–67% failed. 96–100% of all failures came from shots where BP did not converge (25–100 iterations).
   - Guess weight when BP did not converge: 14.0 against a true weight of 6.1 at 25–50 iterations.
   - Iteration at which BP converged (max 200): with the starting settings none of the 94,842 nonzero-syndrome shots converged in iterations 26–50 and 5 in 51–60, then 5,966 in 61–75 (most common: 66). With scaling 0.9 or a serial schedule this gap disappears (284 and 1,952 converge in 26–50). Why plain min-sum with a parallel schedule stalls until about iteration 60 is not tested here.

### Table 7 recomputed with the new cost — rules fixed BEFORE running (30 Nov 2026)
Firdous, 30 Nov 2026: use gain per qubit; main table at γ = 0.04 and 0.12, all six γ in a supplementary file; weight-only rule as a comparison; count the blocks that differ between the two rules; recompute RSNA section 4b the same way; pilots wait for Phase 4.
- **Gain-per-qubit rule (main):** c_i = 144·ceil(B_i/12) − B_i; budget C(ρ) = ρ·Σc_i; eps_u_i = 1 − (1 − p_u)^B_i; eps_p_i = 1 − (1 − P_L)^m_i with m_i = ceil(B_i/12) and P_L the Phase 1 point estimate at that γ (λ = 0; P_L = 0 at γ = 0.02, where no failure was seen); g_i = w_i·(eps_u_i − eps_p_i); blocks ranked by g_i/c_i, largest first.
- **Weight-only rule (comparison):** blocks ranked by w_i; same new cost and budget. It does not depend on γ.
- Both rules: walk down the ranking, protect a block if its cost still fits, otherwise skip it and keep walking (as in Stage 5). Ties: one generator with seed 0 per (γ, ρ, source, rule), shared over the images in test order. Random source weights: seed 1, as before.
- Images, lesion blocks, sources (variance, Grad-CAM, lesion only, random), weights and bootstrap (2000, seed 12345): unchanged from the old Table 7.
- γ = 0.02, 0.04, 0.06, 0.08, 0.10, 0.12; ρ = 0.1, 0.2, 0.3.
- Reported: capture [95% CI] under both rules; protected blocks per image [CI]; mean B_i of protected blocks; blocks that differ between the two rules (per image, size of the symmetric difference of the two selections) [CI] and the share of images with any difference; change against the old Table 7 (gain rule minus old value, paired over images, [CI]). RSNA also AP and PA.
- Old files kept, renamed and marked SUPERSEDED: `results/final/capture_budget_SUPERSEDED_cost_Bi.{md,json}`; RSNA section 4b in `results/rsna/context_capture_128.md` gets a SUPERSEDED note pointing to the new file.

### Table 7 recomputed with the new cost — results (30 Nov 2026)
Reproduce: `bash scripts/run_final.sh` (about 1 min). Files: `results/final/capture_budget.md` (main: γ = 0.04, 0.12), `results/final/capture_budget_all_gamma.md` (all six γ), `results/final/capture_budget.json`, `results/rsna/capture_budget_qubit_128.md` (RSNA section 4b, all γ, all / AP / PA). Old: `results/final/capture_budget_SUPERSEDED_cost_Bi.*` (only the title and a SUPERSEDED banner changed; still checked against Stage 5 / 6b, 300 values, 0 differ). Test: `tests/test_final_capture_qubit.py`; all 57 tests pass.

Section 6.3 numbers at ρ = 0.1, old (c_i = B_i, weight rule) → new gain rule at γ = 0.04 / γ = 0.12:
- BRISC capture: Grad-CAM 0.747 → 0.712 / 0.639; variance 0.024 → 0.024 / 0.023; random 0.102 → 0.093 / 0.056; lesion only 0.979 → 0.981 / 0.981.
- BRISC protected blocks: variance 14.4 → 15.3 / 15.8; Grad-CAM 24.2 → 26.0 / 28.7. Mean B_i of protected blocks: variance 142.0 → 137.9 / 133.7; Grad-CAM 84.3 → 78.9 / 70.8.
- RSNA capture: Grad-CAM 0.330 → 0.333 / 0.333; variance 0.012 → 0.013 / 0.014; random 0.100 → 0.120 / 0.121; lesion only 0.695 → 0.705 / 0.713.

Observations:
- With the new cost but the weight rule, capture is almost the old value (c_i ≈ 11·B_i, so the old ranking and budget share are nearly kept; e.g. BRISC Grad-CAM 0.749 vs 0.747).
- The gain rule moves towards cheap blocks as γ grows: at high γ a long block is almost surely damaged anyway (eps_u near 1) but costs more, so short blocks give more gain per qubit. More blocks get protected, with fewer bits each.
- This costs BRISC Grad-CAM lesion capture at γ = 0.12 (ρ = 0.1: −0.108 [−0.121, −0.096] paired against the old table) but not RSNA (+0.003). Blocks differing between the two rules at ρ = 0.1, Grad-CAM: BRISC 5.5 (γ = 0.04) and 11.0 (γ = 0.12) per image; RSNA 3.7 and 6.9.

### Table 7: random baselines (30 Nov 2026)
- Firdous noticed BRISC random capture under the gain rule changes with γ (0.093 → 0.056). Cause: "random" = uniform weights (seed 1) sent through the gain rule, whose score u_i(eps_u_i − eps_p_i)/c_i favours short, cheap blocks at high γ.
- Added "shuffle" (D24): blocks protected in a uniformly random order (the same seed-1 numbers), new cost, skip what does not fit, no rule, no γ. Asserted equal to "random" under the weight rule. Table 7 now shows both; shuffle is the baseline to compare against.
- Shuffle capture at ρ = 0.1 (every γ): BRISC 0.102 [0.094, 0.110], RSNA 0.100 [0.096, 0.104]. All 144 earlier Table 7 entries unchanged; 36 shuffle entries added.
- Recorded for Phase 4 (D23): every source under both rules in the pilot; the paper's main rule is chosen from the pilot, and Section 6.3 is not edited until then.

### Phase 2 — image pipeline (30 Nov 2026)
Reproduce: `bash scripts/run_phase2.sh` (about 1 min). Outputs: `results/codec/summary.md`, `figures/phase2_concealment.png`. Code: `src/qmit/jpegblocks.py` (codec, kept from Stage 5 per D3), `src/qmit/transmit.py` (new), `src/qmit/conceal.py` (unchanged). Tests: `tests/test_jpegblocks.py`, `tests/test_transmit.py`.
- **Decoder made exact (D25).** The brief's test (no noise → decoded image equals the reference JPEG decode) failed by up to 1 grey level with the old floating-point IDCT. Pillow here is libjpeg-turbo (`features.check_feature("libjpeg_turbo")`). Implemented its integer islow IDCT; then matched its behaviour on corrupted blocks by rebuilding valid JPEG files from flipped bits and decoding them with Pillow. The portable C version wrapped outputs modulo 1024 and differed on 17 of 2,321 synthetic corrupted blocks; testing variants showed the arm64 build keeps intermediate values in 16 bits (wrapping) and clamps the output. Final: 624 / 624 clean test images identical; corrupted PneumoniaMNIST blocks at p = 0.005 / 0.02 / 0.05: 0, 0 and 1 of 37,238 / 31,939 / 27,292 accepted blocks differ (portable C: 22, 74, 148).
- No current result changes: Table 7 and the importance maps never used our decoder's pixels (only B_i, or Pillow's decode); the superseded pilots did.
- **Block sizes (PneumoniaMNIST test):** B_i median 87 bits (16–195); m_i median 8 codewords; c_i median 1,058 qubits; protecting a whole image costs on average 65,341 extra qubits; c_i / B_i = 11.84 on average.
- **Side channel (D26):** 64-bit mask + 64 × 11-bit lengths = 768 bits per image, 14.2% of the payload on average.
- **Channel effect on blocks** (5 runs × 624 images × 64 blocks per γ):
  - No protection: 35% (γ = 0.02) to 91% (γ = 0.12) of blocks are corrupted. Only 19–28% of corrupted blocks fail to decode (lost, concealed); the rest are **silent**: they decode with wrong pixels (28% to 65% of all blocks).
  - Full protection: corrupted share 0 (γ = 0.02) to 1.2e−2 (γ = 0.12), matching what P_L predicts (1.19e−2 at γ = 0.12).
- Figure: two test images at γ = 0.04 and 0.12 without protection; silent blocks show as stripes and dark patches that concealment cannot touch.

### Phase 2 report correction (30 Nov 2026)
- The Phase 2 chat report said "a median block has 87 bits and needs 1,058 extra qubits". Wrong pairing: a block of median length (87 bits) costs 8 × 144 − 87 = 1,065; 1,058 is the median of c_i over all 39,936 test blocks. They differ because c_i is not monotone in B_i (85 bits → 1,067, 96 bits → 1,056, 97 bits → 1,199). `results/codec/summary.md` now states both (script updated; all other numbers unchanged).

### Phase 3 — classifiers and importance maps (30 Nov 2026)
Reproduce: `bash scripts/run_phase3.sh` (about 30 s). Outputs: `results/phase3/summary.md`, `figures/phase3_importance.png`, `outputs/importance/pneumoniamnist_phase3.npz` (git-ignored, regenerated by the script).
- Models reused (D11): sender `pn_sender_resnet18_jpeg75` (seed 0), evaluator `pn_evaluator_densenet121_jpeg75` (seed 1). Test images: official 624 (234 normal, 390 pneumonia) through the Phase 2 codec with no noise; identical to Pillow's decode.
- Clean test results (JPEG-75): sender accuracy 0.939 [0.920, 0.957], AUC 0.986 [0.976, 0.993]; evaluator accuracy 0.944 [0.926, 0.962], AUC 0.990 [0.984, 0.995]. Specificity is the weak point for both (0.863). Same as Stage 2: 0 labels differ, probabilities within 3e−8.
- Block weights equal to Stage 4 (largest difference 0).
- Variance vs Grad-CAM: Spearman rank correlation per image, mean −0.225 [−0.240, −0.209] (normal −0.121, pneumonia −0.287). Top-10% block sets overlap (Jaccard) 0.024 between variance and Grad-CAM, lower than random vs Grad-CAM (0.057): the two rules pick almost opposite blocks. In the six example images, variance picks blocks on sharp edges (image border, rib edges, body outline); Grad-CAM concentrates on the central lung fields.
- Grad-CAM max vs mean top-10% sets: Jaccard 0.830. Measured directly: the two top-6 sets share 5.38 of 6 blocks on average and are identical in 48% of test images.

### Phase 4 pilot — rules fixed BEFORE running (30 Nov 2026)
Settings: DECISIONS.md D35–D46 (50 validation images, 25 normal + 25 pneumonia; γ = 0.005–0.12; ρ = 0.25, 0.5; 20 runs; shared random numbers across schemes).

**Decision rules (Firdous), applied separately to each selection rule R ∈ {gain per qubit, weight}, main pipeline, headline metric = class-balanced agreement:**
- Points: every (γ, ρ), 8 × 2 = 16.
- **a. Works at all.** A point passes if the 95% CI of Grad-CAM_R lies entirely above the 95% CI of no protection (lower bound of Grad-CAM above upper bound of none) and entirely above the flat-image floor (class-balanced 0.5; lower bound above it). Rule a passes if at least one point passes. A = the set of passing points.
- **Primary point p\*** = the point in A with the largest Grad-CAM_R minus no-protection agreement (point estimates); ties broken by smaller ρ, then smaller γ.
- **b. Beats the baselines.** At p\*: the paired 95% CI of Grad-CAM_R − variance_R and of Grad-CAM_R − shuffle both lie entirely above zero.
- **c. Reads the image.** At p\*: the paired 95% CI of Grad-CAM_R − fixed map_R lies entirely above zero.
- If a fails, b and c are reported at the point with the largest Grad-CAM_R − none difference and marked "not applicable".
- Also reported, not used for the verdict: b and c at every point in A.

Nothing in the pilot changes these rules after the results are seen.

### Phase 4 pilot — results (30 Nov 2026). PILOT, validation images
Reproduce: `bash scripts/run_phase4.sh` (about 5 min). Outputs: `results/phase4/pilot_report.md` (verdicts, headline tables), `tables_main.md`, `tables_checksum.md`, `quality.md`, `summary.json`; figures `figures/phase4_agreement.png`, `phase4_per_class.png`, `phase4_block_fate.png`. Raw: `outputs/phase4/pilot_sim.npz`.
- Smoke test first (2 images, 2 γ, 2 runs). Budgets checked: qubits used never exceed the budget; the checksum pipeline pays its 1,024 qubits from the budget.
- Reference labels on the 50 images equal the ground truth (25 / 25). Flat-image floor: every flat image is called pneumonia, so class-balanced floor 0.50.
- New pools: γ = 0.005 and 0.01, 0 failures in 1,000,000 codewords each (P_L < 3.0e−6).

**Decision rules (main pipeline):**
- Gain rule: a PASS (12 of 16 points); primary point γ = 0.12, ρ = 0.5: Grad-CAM 0.996 [0.992, 0.999] vs none 0.699 [0.657, 0.742]. b PASS: − variance +0.116 [+0.083, +0.151], − shuffle +0.096 [+0.064, +0.129]. c PASS: − fixed map +0.018 [+0.006, +0.034]. Across the 12 points passing a: b holds at 11, c at 6.
- Weight rule: a PASS (12 of 16); same primary point: Grad-CAM 0.997 [0.993, 1.000]. b PASS: +0.105 [+0.074, +0.136] and +0.097 [+0.063, +0.132]. c PASS: +0.018 [+0.003, +0.037]. b at 11, c at 8 of the 12 points.
- The 4 points failing a are exactly γ = 0.005 and 0.01 at both ρ (both rules): no protection already agrees about 0.99 there.

**Other results:**
- Gain vs weight rule, same source: no difference for Grad-CAM (every paired CI includes 0 at γ = 0.04–0.12). The fixed map does worse under the gain rule at ρ = 0.25 (−0.022 at γ = 0.08, −0.034 at γ = 0.12).
- The fixed map gets most of the way: it reaches 69–85% of Grad-CAM's gain over no protection at ρ = 0.25 (γ = 0.04–0.12), and 94–96% at ρ = 0.5. The image-specific part of Grad-CAM is clearest at ρ = 0.25, γ = 0.12: +0.075 [+0.042, +0.109] (gain rule).
- Variance is no better than shuffle (ρ = 0.25, γ = 0.12: variance/gain 0.75, shuffle 0.76).
- Damage falls almost entirely on normal images (flat or damaged images look like pneumonia to the evaluator): with no protection at γ = 0.12, normal 0.43, pneumonia 0.96.
- McNemar (secondary; image × run pairs), Grad-CAM vs variance at ρ = 0.25, gain rule: 63 vs 3 discordant pairs at γ = 0.04, 159 vs 11 at 0.08, 201 vs 16 at 0.12 (p < 1e−14).
- **Checksum variant is worse than the main pipeline** at every γ ≥ 0.04 (ρ = 0.25, Grad-CAM gain: 0.921 vs 0.989 at γ = 0.04; 0.675 vs 0.939 at γ = 0.12). It removes silent blocks completely (missed damage 0) but conceals many more blocks, including good ones: false-alarm rate 3–39% (the 16 checksum bits are themselves damaged). No-checksum stays the main pipeline (D29).

## PLAN for the full experiments (proposed 30 Nov 2026; waiting for Firdous's OK — nothing has run on the test set)
Fixed by Firdous: weight rule = main rule, gain per qubit = comparison (D47); no-checksum = main pipeline, checksum = negative finding (D48).

**1. Primary analysis (fixed in advance)**
- Primary point: **γ = 0.12, ρ = 0.25**, weight rule, main pipeline, headline metric class-balanced agreement.
- Primary comparisons at that point: Grad-CAM − variance, Grad-CAM − shuffle, Grad-CAM − fixed map (paired 95% CIs over images). Each reported whatever its outcome; a comparison "holds" if its CI lies above zero.
- Secondary: ρ = 0.1 and 0.5 (0.5 near the ceiling), all γ = 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12, the gain rule, per-class agreement, AUC, PSNR / SSIM (against the original and the JPEG decode), block fates (intact / concealed / silent).

**2. Schemes** (every table): no protection, full protection, shuffle, variance, **fixed map (named baseline)**, Grad-CAM. Variance, fixed map and Grad-CAM under the weight rule (main) and the gain rule (comparison). 23 settings per (image, γ, run): none, full, shuffle × 3 ρ, 3 sources × 2 rules × 3 ρ.

**3. Datasets**
- PneumoniaMNIST: the 624 test images (234 normal, 390 pneumonia).
- BRISC 3-class (glioma, meningioma, pituitary): the 860 test images, 128 px, head crop, 256 blocks per image. Already in this folder:
  - Data: `datasets/brisc2025` (classification and segmentation tasks); cleaned index and 3-class split (train 3,312 / val 585 / test 860); a tumour mask for every image (Stage 3c).
  - Models: sender `brisc3_sender_resnet18` (block-aligned ResNet-18, seed 0, Grad-CAM grid 16x16 = one cell per block); evaluator `brisc3_evaluator_densenet121` (seed 1); second evaluator `brisc3_evaluator2_efficientnet_b0` (seed 2, Stage 7b). All trained on JPEG-75 images.
  - Block weights for the test images: Grad-CAM, variance, tumour mask (`outputs/importance/brisc3_test.npz`, Stage 4).
  - Codeword pools: shared with PneumoniaMNIST (the channel does not depend on the image).
- Missing for BRISC, to build before the test run:
  - The fixed map (mean sender Grad-CAM over the 3,312 training images, 16x16 block weights).
  - The pilot script generalised to 128 px, 256 blocks and 3 classes (block counts, side channel, class-balanced agreement over 3 classes, floor 1/3, a per-class column for each class).
  - A short BRISC validation smoke run (about 30 validation images) to catch problems, since BRISC has had no real-code pilot. Nothing is tuned on it.
- Known BRISC caveat (Stage 3d): both BRISC models rely partly on context outside the tumour (glioma and pituitary predictions survive tumour erasure). Meningioma is reported separately as before (decision 14).

**4. Second evaluator:** EfficientNet-B0 (seed 2, Stage 7b) for both datasets, run on the same received images as DenseNet-121 (predictions only, no extra channel simulation). Clean test AUC: PneumoniaMNIST 0.975, BRISC 1.000 (DenseNet: 0.990, 0.999). Note: with the ideal-code pilot (Stage 7b) PneumoniaMNIST failed the go/no-go with this evaluator.

**5. Statistics**
- Confirmed in code (`scripts/stage7_summary.py`, class `Stats`, reused by `phase4_summary.py`): the bootstrap draws **images** with replacement (2000 resamples, seed 12345); each image's value is first averaged over its 20 runs, and AUC is computed per run and averaged before resampling. Image-runs are never resampled. The same resamples are used for every scheme, so differences are paired.
- **McNemar's test: one outcome per image** = the image agrees in a strict majority of its runs (at least 11 of 20; exactly 10 of 20 counts as not agreeing). Exact binomial test on the discordant images. (The pilot's McNemar used image × run pairs; it will not be used again.)

**6. Estimated run time** (from measurements on validation images; 12 worker processes on the M4 Max)
- Measured: one transmission (decode, concealment, 2 SSIM) 5.2 ms (PneumoniaMNIST) and 19.3 ms (BRISC) on one core; the pilot achieved 0.83 ms per transmission in wall time with 12 workers, DenseNet predictions included. Prediction speed: BRISC DenseNet 1,461 images/s, BRISC EfficientNet 4,154 images/s, PneumoniaMNIST EfficientNet 13,982 images/s.
- PneumoniaMNIST: 624 × 8 γ × 20 runs × 23 = 2.30 million transmissions ≈ 32 min, plus 3 min for the second evaluator ≈ **35 min**.
- BRISC: 860 × 8 × 20 × 23 = 3.16 million transmissions ≈ 2.7 h, plus predictions (DenseNet ≈ 36 min, EfficientNet ≈ 13 min, partly overlapping) ≈ **3–3.5 h**.
- BRISC fixed map and validation smoke run: about 15 min. **Total about 4–4.5 hours.**
- Optional, not in the plan unless Firdous asks: lesion-only on BRISC as an upper-bound reference (6 more settings, about +50 min); confirming the checksum result on the test sets at ρ = 0.25 (about +8 min PneumoniaMNIST, +45 min BRISC).

**7. Disclosure: test-set history.** The test sets are not untouched. The superseded ideal-code pilots drew images from them: Stage 5 (50 PneumoniaMNIST and 50 BRISC meningioma test images) and Stage 7 / 7b (200 test images per dataset). Clean classifier results, the Stage 3–4 checks and Table 7 (capture, no classifier) also use the test sets. Decisions 11–14 (headline metric, concealment rule, detection) were made after the Stage 5 test pilot; the selection rule (D47) was chosen on validation images only. Proposal: run as planned and state this history in the paper.

### Full experiments — approved and frozen BEFORE any test-set run (30 Nov 2026)
**Approved by Firdous** (30 Nov 2026): the plan above, plus both optional extras: lesion-only on BRISC (upper-bound reference) and the checksum variant on both test sets.

**Run rules (Firdous):**
1. The second evaluator's results are reported whatever they show; they are not dropped or moved if they disagree with DenseNet-121.
2. BRISC check on 30 validation images first. If it passes its tests (below), continue to the BRISC test run without asking. If anything looks unexpected, stop before touching the BRISC test set.
3. The outcome of every image and every run is saved (both evaluators' probabilities, block fates, image quality, protection masks), so tables and figures can be remade without rerunning.
4. Test-set history recorded (below).
5. No setting changes after the run starts. If a bug is found, stop and report before rerunning.

**Frozen configuration** (`scripts/full_run.py`, committed before the run; the commit hash is stored in every output):
- γ = 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12 (λ = 0); ρ = 0.1, 0.25, 0.5; 20 runs; primary point γ = 0.12, ρ = 0.25, weight rule, main pipeline, class-balanced agreement.
- Main pipeline settings (23): none; full; shuffle × 3 ρ; variance, fixed map, Grad-CAM × weight / gain × 3 ρ. BRISC adds lesion-only × weight / gain × 3 ρ (6). Checksum pipeline (6): none, full, shuffle, variance, fixed map, Grad-CAM at ρ = 0.25, weight rule.
- Images: all test images (PneumoniaMNIST 624, BRISC 860). BRISC check: 30 validation images, 10 per class, seed 0.
- Evaluators: DenseNet-121 (seed 1) and EfficientNet-B0 (seed 2), each with its own reference labels (its label on the error-free JPEG-75 image) and its own flat-image floor.
- Fixed map: mean sender Grad-CAM over the training images (PneumoniaMNIST 4,698; BRISC 3,312), block means. Random numbers for shuffle: uniform, seed 1, in sample order. Ties: seed 0 per (pipeline, γ, ρ, source, rule) walked over images in order.
- Shared random numbers: default_rng([2030, dataset (0 PneumoniaMNIST, 1 BRISC), split (0 val, 1 test), image index, round(10000·γ), run]).
- Statistics: bootstrap over images (2000, seed 12345, paired); McNemar on one outcome per image (agrees in at least 11 of 20 runs).

**BRISC check tests (pass = all hold; fixed before the check runs; they test the machinery, not the comparison of schemes):**
- C1. The run finishes; every probability, count and quality value is finite; every setting has a mask for every image.
- C2. Error-free decode equals Pillow's decode for all 30 images; both evaluators label at least 25 of the 30 clean images correctly.
- C3. No setting uses more qubits than its budget (main: ρ·Σc_i; checksum: ρ·Σc_i − 16·256).
- C4. Block fates add up: intact + concealed + silent = 256 for every delivery.
- C5. Full protection: concealed + silent share at most 0.05 of blocks at every γ, and class-balanced agreement at least that of no protection at every γ (both evaluators).
- C6. No protection: class-balanced agreement at γ = 0.005 at least that at γ = 0.12 (both evaluators).
- C7. Checksum pipeline: missed-damage rate at most 0.001.
- C8. Lesion-only (weight rule) at ρ = 0.25: at least 95% of the protected blocks of each image lie in the lesion, or the image's lesion is fully protected.
- C9. Grad-CAM, fixed-map and lesion weights are 16 x 16 per image and non-negative.

### Test-set history (disclosure, Firdous asked for it to be recorded)
The test sets are not untouched. Images from them were used before the full run:
- Clean classifier results (Stages 2, 3, 6b, 7b, Phase 3); Stage 3 BRISC context checks; Stage 4 capture tests; Table 7 (capture, no classifier, BRISC and RSNA test images); Phase 2 codec summary (PneumoniaMNIST test images, no classifier).
- Superseded ideal-code transmission pilots: Stage 5 (50 PneumoniaMNIST test images, 50 BRISC meningioma test images); Stage 7 and 7b (200 test images each from PneumoniaMNIST, BRISC and RSNA).

Rules fixed after a test-set pilot had been seen (all still in force unless noted):
- After Stage 5: decision 11 (headline = class-balanced agreement and AUC, with per-class agreement and the flat-image floor); decision 12 (no non-diagnostic threshold; report concealed-block share); decision 13 (main pipeline = syntax-only detection + edge interpolation); decision 14 (BRISC agreement over three classes, meningioma separately).
- After Stage 7: the Stage 7b design (lesion + nearby scheme; EfficientNet-B0 second evaluator, the one used now).
- After Table 7 (test images): D19–D22 (gain-per-qubit Table 7, P_L point estimates, skip-and-continue greedy) and D24 (shuffle baseline).
- After the Phase 2 codec summary (test images, no classifier): D29–D31 (checksum variant, γ = 0.005 and 0.01, block-fate shares).
- Chosen on validation images only: the selection rule (D47), the main pipeline confirmation (D48), the primary point (γ = 0.12, ρ = 0.25) and the fixed-map control (D36).

### BRISC check on 30 validation images — result, before the test run (30 Nov 2026)
`python scripts/full_run.py --dataset brisc3 --split val --n-per-class 10` (460 s), then `python scripts/full_check.py` → `results/full/brisc3_val_check.md`: **all nine tests C1–C9 PASS.** Code at commit 34dbbbd. Full protection: bad-block share 0 (γ ≤ 0.02) to 0.010 (γ = 0.12).
Observations on the validation images, recorded before the BRISC test set was touched (nothing here is a machinery fault, so rule 2 says continue):
- At γ = 0.12, ρ = 0.25, no protection is at the floor for DenseNet (class-balanced 0.337, floor 1/3): damaged brain images are called meningioma (meningioma agreement 0.97, glioma 0.00). This matches the BRISC default class found in Stage 5 and the Stage 7 ideal-code pilot (none 0.32 at γ = 0.12).
- EfficientNet-B0 is much less affected (none 0.382, Grad-CAM 0.778), as in Stage 7b.
- Grad-CAM and the fixed map are level on these 30 images (DenseNet 0.465 vs 0.463; EfficientNet 0.778 vs 0.783); lesion-only is below Grad-CAM (0.373 / 0.622), as in Stage 7 (context reliance, Stage 3d). These are results, not faults; nothing in the frozen configuration changes.
The test runs start now with the frozen configuration (PneumoniaMNIST, then BRISC).

### Full experiments — test-set results (1 Dec 2026)
Runs: `scripts/full_run.py` with the code of commit 34dbbbd (HEAD at run time was dfd9672, a log-only commit; that hash is stored in every output), no setting changed after the start, no rerun. PneumoniaMNIST 624 images in 1,850 s; BRISC 860 images, 83,472 s of wall time. The Mac slept twice (overnight on battery, and in the evening), so the BRISC run took longer; every channel draw is seeded, so a pause cannot change results. Both runs: error-free decode equals Pillow for every image; Stage 4 weight cross-check difference 0.0 (Grad-CAM, variance, lesion). Analysis: `scripts/full_summary.py` → `results/full/report.md`, `<dataset>_{tables,checksum,quality}.md`, `<dataset>_summary.json`, `figures/full_<dataset>_{agreement,block_fate}.png`.

**Primary point** (γ = 0.12, ρ = 0.25, weight rule, main pipeline, class-balanced agreement; Grad-CAM minus other, paired 95% CI):
- PneumoniaMNIST, DenseNet-121: Grad-CAM 0.879; − variance +0.153, − shuffle +0.157, − fixed map +0.039: all three hold.
- PneumoniaMNIST, EfficientNet-B0: Grad-CAM 0.809; − variance +0.073 and − shuffle +0.101 hold; − fixed map +0.013 [−0.002, +0.027] does **not** hold (McNemar 28/23, p = 0.58).
- BRISC, DenseNet-121: Grad-CAM 0.435 (none 0.310, floor 0.333); − variance +0.110, − shuffle +0.106, − fixed map +0.014 [+0.007, +0.021]: all three hold by CI, but McNemar for the fixed map is not significant (24/19, p = 0.54).
- BRISC, EfficientNet-B0: Grad-CAM 0.803; − variance +0.369, − shuffle +0.295, − fixed map +0.047: all three hold.

Observations, recorded as results (nothing changed):
- BRISC checksum variant (ρ = 0.25, γ = 0.12): **better** than the main pipeline for DenseNet (Grad-CAM +0.112 [+0.095, +0.128]) and level for EfficientNet (+0.004). On PneumoniaMNIST it is worse, as in the pilot (DenseNet −0.227, EfficientNet −0.304). D48 (checksum = negative finding) was chosen on PneumoniaMNIST validation images only; it does not hold on BRISC with DenseNet. Missed damage 0 throughout; false-alarm rate 0.09–0.40 at γ = 0.12 (full protection 0.002).
- BRISC, DenseNet: no protection, variance and shuffle are at or below the flat-image floor at γ = 0.12 (0.310–0.328); damaged images are called meningioma (meningioma 0.87–0.93, glioma ≤ 0.01).
- BRISC: the fixed map beats Grad-CAM for DenseNet at ρ = 0.5 (0.635 vs 0.612) and at γ ≤ 0.02 for ρ = 0.25. The gain rule beats the weight rule on BRISC at the primary point (DenseNet 0.466 vs 0.435; EfficientNet 0.827 vs 0.803); on PneumoniaMNIST the weight rule is level or ahead (0.879 vs 0.872; 0.809 vs 0.801).
- BRISC lesion-only (upper-bound reference) is below Grad-CAM and the fixed map everywhere (primary point DenseNet 0.357, EfficientNet 0.606), as in Stage 7 and the validation check.
- Image quality does not follow agreement: at the primary point, PSNR is 18.2–18.6 dB for every partial scheme on PneumoniaMNIST and 15.2–15.8 dB on BRISC (Grad-CAM not higher than shuffle).

### Paper numbers and renaming (1 Dec 2026)
Firdous asked (no rerun, no setting or rule change; weight rule, no-checksum pipeline and DenseNet-121 stay the main choices): `python scripts/paper_numbers.py` → `results/full/paper_numbers.md`, built only from `results/full/<dataset>_summary.json` (no new simulation, no new bootstrap). Contents: every number the paper will quote, labelled primary / secondary / exploratory (D51); Grad-CAM − fixed map at every gamma and rho with paired CIs and win counts; BRISC gain − weight with paired CIs; BRISC Grad-CAM agreement at every gamma and rho (both evaluators, per class); checksum − main by dataset and evaluator.
Win counts, Grad-CAM vs fixed map, 24 points each (CI above / below zero / neither): PneumoniaMNIST DenseNet 17 / 0 / 7, EfficientNet 10 / 0 / 14; BRISC DenseNet 13 / 11 / 0 (fixed map wins every rho = 0.5 point and rho = 0.25 at gamma <= 0.02), EfficientNet 15 / 1 / 8. BRISC gain − weight (Grad-CAM): gain higher at 20 / 24 (DenseNet) and 16 / 24 (EfficientNet), weight higher at none.
Renaming (D51): `scripts/full_summary.py` got display names and a `--from-json` mode that re-renders tables, report and figures from the saved summaries without recomputing. Re-rendered the test and validation outputs; a diff against the previous files shows only the renamed labels changed (PneumoniaMNIST files identical).

## Work package: moving region (1 Dec 2026) — rules fixed BEFORE running
Question (Firdous): does an image-specific map beat a fixed map when the important region moves from image to image?
Rules (Firdous): training and validation images only; **no test set is touched**; decision rules written here before running; every result reported, including failures; earlier results unchanged. Then stop and report.

**Step 0 (no new runs).** From `results/full/<dataset>_summary.json`: Grad-CAM − fixed map at rho = 0.1, both datasets, both evaluators, paired CIs (`scripts/wp_step0.py`).

**Experiment A: tumour segmentation on BRISC** (`scripts/segA_train.py`, `scripts/segA_pilot.py`; decisions D52–D55)
- Data: the BRISC 3-class split (same train / val / test membership as before), 128 px, head crop, JPEG-75; expert tumour masks (Stage 3c; every train and val image has a non-empty mask, median area 1.3% of the image). Training: the 3,312 training images. Epoch selection: validation images minus the 30 pilot images (555). Pilot: 30 validation images, 10 per class, seed 0 (the same images as the BRISC check).
- Sender: small U-Net (4 down-sampling levels, 16-32-64-128-256 channels, from scratch), seed 0. Evaluator: FPN decoder on an ImageNet EfficientNet-B0 encoder (cached weights), seed 1. Both: BCE + soft-Dice loss, trained and selected on JPEG-75 images, best epoch by mean Dice against the expert mask on the selection images. The evaluator never builds an importance map.
- Importance sources (block weight = mean of the map over the 8x8 block): sender U-Net probability map on the clean JPEG-75 image (per image); fixed map = mean expert mask over the 3,312 training images; variance; shuffle (uniform, seed 1); expert mask (reference). Weight rule, ties seed 0.
- Channel: same [[144,12,12]] code, BP+OSD pools, main pipeline (syntax-only detection + edge interpolation); gamma = 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12; rho = 0.1 and 0.25; 20 runs; shared random numbers default_rng([2031, 0, image index, round(10000·gamma), run]).
- Metrics: evaluator mask = sigmoid > 0.5. **Dice vs clean** = Dice(evaluator mask on the received image, evaluator mask on the error-free JPEG-75 image) — the headline. **Dice vs expert** = Dice(evaluator mask on the received image, expert mask) — secondary. Dice of two empty masks = 1. Each image's value is the mean over its 20 runs; 95% CI by bootstrap over images (2000, seed 12345), paired.
- Machinery checks (a failure = stop and report, no result is read): A1 error-free decode = Pillow for all 30 images; A2 no setting exceeds its budget; A3 intact + concealed + silent = 256 for every delivery; A4 full protection Dice vs clean >= no protection at every gamma.
- **Decision rule A:** the U-Net map beats the fixed map if, at gamma = 0.12, rho = 0.25, Dice vs clean (U-Net − fixed map) has a paired 95% CI lower bound > 0 **and** a point estimate >= 0.05. Otherwise it does not. The same difference for Dice vs expert, the other gamma and rho = 0.1 are reported as secondary.
- The models' clean Dice against the expert mask (selection and pilot images) is reported; there is no quality gate.

**Experiment B: damage-sensitivity map for classification** (`scripts/damageB_pilot.py`; decisions D56–D58)
- Map: for every block i of the clean JPEG-75 image, 8 random draws; in each draw every payload bit of block i (and no other block) flips independently at the reference rate p_ref = p_u(gamma = 0.12) = 0.0310; the image is decoded with the main pipeline; change = total-variation distance between the SENDER's softmax on the damaged and on the clean image (½·sum|p − p0|). Block weight = mean change over the 8 draws (a draw with no flipped bit counts as 0). Seeds default_rng([2032, dataset code, image index, block]). Only the sender is used.
- Comparison, same design as the Phase 4 pilot: PneumoniaMNIST 50 validation images (25 per class, seed 0 = the Phase 4 images); BRISC 50 validation images (17 glioma, 17 meningioma, 16 pituitary, seed 0). Schemes, weight rule: none, full, shuffle, variance, fixed map (the saved training-set mean Grad-CAM), Grad-CAM, damage map. gamma as above; rho = 0.25 and 0.5; 20 runs; main pipeline; default_rng([2031, 1, dataset code, image index, round(10000·gamma), run]). Metric: class-balanced agreement (reference = the evaluator's label on the error-free JPEG-75 image). Evaluators: DenseNet-121 (decision) and EfficientNet-B0 (reported whatever it shows).
- Machinery checks as A1–A4 (A4 with class-balanced agreement, both evaluators).
- **Decision rule B (separately for each dataset):** the damage map beats the fixed map if, at gamma = 0.12, rho = 0.25, with DenseNet-121, class-balanced agreement (damage map − fixed map) has a paired 95% CI lower bound > 0 **and** a point estimate >= 0.05. Damage map − Grad-CAM, EfficientNet-B0 and the other points are reported as secondary.
- Extra compute: decodes and sender forward passes per image, and measured wall time per image for the damage map and for Grad-CAM on this machine.

Smoke tests (small subset, 1 epoch / 2 images, 2 gammas, 2 runs) run before every long run.

**Amendment before the Experiment B pilot (1 Dec 2026, D59).** The smoke test (2 PneumoniaMNIST validation images; no scheme comparison was computed) showed the sender's clean softmax saturated (p >= 0.99999), so the total-variation change from damaging one block was about 1e-5, near float32 rounding. The damage weight is now the mean absolute change of the sender's logit margin (clean-image class minus the largest other logit), taken from the float32 logits. The total-variation values are still saved. Decision rule B is unchanged.

### Moving-region work package — results (1 Dec 2026). Validation images only; no test set touched
Code at commit 5d6a012; no setting changed after the runs started; no rerun. `scripts/wp_summary.py` → `results/wp_moving_region/{report,segA,damageB_pneumoniamnist,damageB_brisc3}.md`.
- Step 0 (`results/wp_moving_region/step0_rho0.1.md`, saved test outcomes): at rho = 0.1, Grad-CAM − fixed map has its CI above zero at 24 of 32 points and never below zero; the largest gap is BRISC with EfficientNet-B0 at gamma = 0.12 (+0.101). On BRISC with DenseNet the fixed map no longer wins at rho = 0.1 (it won every rho = 0.5 point).
- Models (Experiment A): U-Net sender best epoch 29, evaluator FPN-EfficientNet-B0 best epoch 30; clean Dice against the expert mask 0.834 / 0.838 (selection images) and 0.836 / 0.838 (pilot images).
- All machinery checks A1–A4 pass for A and for B on both datasets.
- **Decision A: does not pass.** Dice vs clean, U-Net − fixed map at gamma 0.12, rho 0.25: −0.124 [−0.202, −0.051] (the fixed map is better). At rho = 0.1 the U-Net map is better: +0.086 [+0.013, +0.167] (secondary; the rule is fixed at rho = 0.25). The expert mask is below both at rho = 0.25 (0.495 vs U-Net 0.586 and fixed map 0.710).
- Exploratory (`scripts/wp_explore_A.py`, defined after seeing the results): at rho = 0.25 the U-Net and the fixed map recover the same tumour pixels (TP 250 vs 251), but with the U-Net map the evaluator marks 3.4x as many false tumour pixels far from the tumour (49.8 vs 14.6 px per image): the per-image map spends its budget on the tumour and leaves the rest of the brain exposed, where garbled blocks look like tumour. At rho = 0.1 the U-Net map protects 90% of the tumour blocks against 47% for the fixed map.
- **Decision B, PneumoniaMNIST: does not pass.** DenseNet damage − fixed map +0.042 [+0.007, +0.081]: CI above zero, gap below 0.05. EfficientNet +0.039 [+0.008, +0.070]. Damage map vs Grad-CAM: −0.006 [−0.036, +0.031].
- **Decision B, BRISC: does not pass.** DenseNet damage − fixed map −0.075 [−0.112, −0.032] (fixed map better); EfficientNet −0.108 [−0.176, −0.036]. Damage map is also below Grad-CAM (DenseNet −0.079, EfficientNet −0.173).
- Extra sender compute for the damage map: PneumoniaMNIST 512 decodes + 513 forward passes per image (0.5 s wall per image with 12 processes, about 80x Grad-CAM's 6.4 ms); BRISC 2,048 + 2,049 (70 CPU-s of decoding, 9.3 s wall per image, about 920x Grad-CAM's 10 ms).

### Moving-region work package — accepted (1 Dec 2026)
Firdous: Experiments A and B do not pass; all results are kept and reported as **negative findings**. D59 (logit-margin damage weight, amended after the smoke test) is approved as a documented amendment. The combined map goes to the open questions as future work and is not run.

## PLAN for the RSNA Pneumonia transmission run (proposed 1 Dec 2026; waiting for Firdous's OK — nothing has run)

**1. Design (same as PneumoniaMNIST and BRISC; frozen configuration of the full experiments, D47–D51)**
- Settings: none; full; shuffle × rho; variance, fixed map, Grad-CAM × weight (main) / gain (comparison) × rho; expert-region reference × weight / gain × rho, using the opacity boxes. rho = 0.1, 0.25, 0.5; gamma = 0.005 … 0.12; 20 runs; main pipeline. 29 settings (23 + 6 expert-region).
- Primary point gamma = 0.12, rho = 0.25, weight rule, class-balanced agreement, **DenseNet-121** (`rsna_evaluator_densenet121_128`, seed 1, epoch 15). Primary comparisons: Grad-CAM − variance, − shuffle, − fixed map (paired 95% CI over images; holds if the CI is above zero), McNemar on one outcome per image (>= 11 of 20 runs). Second evaluator EfficientNet-B0 (`rsna_evaluator2_efficientnet_b0_128`, seed 2), reported whatever it shows.
- Statistics: bootstrap over images (2000, seed 12345, paired); for AP and PA, images are resampled within that view.
- Shared random numbers: default_rng([2030, 2 (RSNA), split, image index, round(10000·gamma), run]).
- Expert-region reference: block weight = share of the block inside the union of the opacity boxes (as Stage 4). On no-opacity images the map is empty, so its selection is the seed-0 tie order (a random pick); it is therefore reported on the ground-truth opacity images only.
- Checksum variant: not included (it was an optional extra for the other two). Adding it costs about 3 h more (6 settings).

**2. Assets**
- Exist: sender `rsna_sender_resnet18_128` (seed 0, epoch 9); evaluators above; 128 px images, opacity boxes, view labels (cached arrays); Stage 4 block weights and B_i for all 4,496 test images (`outputs/importance/rsna_128_test.npz`, used as the cross-check, as for BRISC); codeword pools and P_L (shared, channel does not depend on the image).
- Missing (built before the run, no test image used): (a) RSNA fixed map = mean sender Grad-CAM over the 20,563 training images (`full_run.py` builds it if absent; a few minutes); (b) an RSNA entry in `scripts/full_run.py` (dataset code 2, view saved per image, box masks as the expert region) — PneumoniaMNIST and BRISC code paths unchanged; (c) `scripts/full_summary.py`: AP / PA subsets, opacity call rate, expert-region reference on opacity images; (d) an RSNA check on validation images before the test run, as for BRISC: 40 validation images (10 per view x label), seed 0, tests C1–C9 adapted (C8 uses boxes; C9 16 x 16 weights). If the check passes, continue to the test run; if anything looks unexpected, stop before touching the test set.

**3. Run time** (from the BRISC test run: 16.4 s per image wall time with 35 settings; RSNA has 29 settings and 0.81x the bits per image, 16,566 vs 20,502)
- All 4,496 test images: about 12–13 s per image → **about 15–16 hours**, plus about 20 min for the fixed map, the validation check and the analysis. About 900 MB of saved outcomes. The Mac must stay plugged in and awake.
- **Subset option, fixed now, before any result is seen** (used only if Firdous chooses it): 1,500 test images drawn without replacement, stratified by view x ground truth in proportion to the test set, cell sizes by largest remainder: AP / no opacity 408, AP / opacity 265, PA / no opacity 751, PA / opacity 76; numpy default_rng(0), cells drawn in the order AP-0, AP-1, PA-0, PA-1; about 5–5.5 hours. Caveat: only 76 PA opacity images, so PA opacity results would have wide CIs.

**4. Reporting** (Stage 6b rule: every RSNA result for all images, AP only and PA only)
- Class-balanced agreement and per-class agreement for all / AP / PA; AUC; **opacity call rate** = share of runs the evaluator calls opacity, on ground-truth opacity images (all 1,024; AP 796; PA 228), with the clean call rate as reference; false-call rate on no-opacity images as a secondary companion. Block fates, PSNR / SSIM, as before.
- Test-set composition: AP 2,018 (796 opacity), PA 2,478 (228 opacity).

**5. Earlier use of RSNA test images** (disclosure)
- All 4,496: clean classifier results (Stage 6b, Stage 7b EfficientNet AUC), view-only baseline, Stage 4 importance maps (no classifier on received images).
- The 1,024 opacity images: Stage 6b erase / context checks and Grad-CAM-in-box ratio; Table 7 capture (no classifier).
- **200 test images (50 per view x label, seed 0): the superseded ideal-code pilots Stage 7, Stage 7b DenseNet and Stage 7b EfficientNet** (the same 200 images in all three; smoke runs used images 15 and 4494).
- Rules fixed after those RSNA test pilots: the second evaluator (Stage 7b design), the opacity call rate for opacity subsets (Stage 7b open question), plus the general rules listed in the test-set history.

### RSNA transmission run — approved and frozen BEFORE any RSNA run (1 Dec 2026)
**Approved by Firdous:** the plan above on all 4,496 test images, **plus the checksum variant** as for the other two datasets (6 settings at rho = 0.25), so 35 settings, the same list as BRISC (23 main + 6 expert-region + 6 checksum). Estimated about 17–19 hours.

**Run rules (Firdous):**
1. Run under `caffeinate`; save progress in batches so the run resumes after an interruption without redoing finished images; a resumed run must give the same results as one uninterrupted run.
2. The 40-image validation check first; if it passes, continue to the test run without asking; if anything looks unexpected, stop before touching the test set.
3. No setting changes after the run starts; if a bug is found, stop and report before rerunning.
4. Save the outcome of every image and every run.
5. Report the second evaluator whatever it shows.

**Resume mechanism** (`scripts/full_run.py --batch-size 100`): masks, weights and references for all images are computed before the simulation loop; images are then simulated in batches of 100, each saved atomically to `outputs/full/parts/rsna_test/` with a fingerprint of the configuration (masks, images, settings, gamma, runs); a restart loads finished batches (after checking the fingerprint) and simulates the rest. Each image uses only its own seeds. **Test before the run:** a validation smoke run stopped after one batch and resumed must give a file identical, array by array, to an uninterrupted run.

**RSNA validation check tests** (40 validation images, 10 per view x ground truth, seed 0; pass = all hold; same as BRISC except C2, adapted because the RSNA models are far less accurate than the BRISC ones):
- C1, C3–C9 as for BRISC (C8 with the opacity boxes; on images without opacity there are no lesion blocks, so C8 holds trivially there).
- C2. Error-free decode equals Pillow for all 40 images; each evaluator labels at least 22 of the 40 clean images correctly (validation accuracy 0.78 DenseNet, 0.76 EfficientNet; about 28 of 40 expected on view-balanced images) and predicts each class at least 5 times.

**Pre-run tests passed (1 Dec 2026):** (i) resume: an RSNA validation smoke run (2 images, batch size 1) stopped after the first batch and resumed gave a file identical, array by array, to an uninterrupted run (36 arrays; `budget` compared with NaN = NaN); (ii) the edited `full_run.py` gives identical smoke outputs to the committed version for PneumoniaMNIST and BRISC (33 arrays each). The RSNA fixed map (mean sender Grad-CAM over the 20,563 training images) was built by the first smoke run: `outputs/importance/rsna_fixed_map_train.npy`.

### RSNA check on 40 validation images — result, before the test run (1 Dec 2026)
`python scripts/full_run.py --dataset rsna --split val --n-per-class 10 --batch-size 10` (about 17 s per image), then `python scripts/full_check.py --file outputs/full/rsna_val.npz` → `results/full/rsna_val_check.md`: **all nine tests C1–C9 PASS.** Clean images right: DenseNet 31 / 40, EfficientNet 28 / 40. Full protection bad-block share 0 (gamma <= 0.02) to 0.009 (gamma = 0.12).
Observations on the validation images, recorded before the test set was touched (no machinery fault, so rule 2 says continue): at gamma = 0.12, rho = 0.25 (DenseNet) no protection calls almost nothing opacity (call rate 0.06; damaged films look like "no opacity", as in Stage 7); Grad-CAM and the fixed map are level (class-balanced 0.721 vs 0.731; call rate 0.392 vs 0.415); the expert-region reference gives a lower call rate (0.273). Timing: about 17 s per image, so the test run takes about 21 hours.
The analysis script got RSNA additions (by-view tables, opacity call rate; the expert-region reference read through the call rate); its PneumoniaMNIST / BRISC output is unchanged (BRISC validation summary identical).
The test run starts now with the frozen configuration: `caffeinate -i -s python scripts/full_run.py --dataset rsna --split test --batch-size 100`.

### RSNA transmission run — test-set results (3 Dec 2026)
Run: `caffeinate -i -s python scripts/full_run.py --dataset rsna --split test --batch-size 100`, one uninterrupted process, 4,496 images in 91,183 s (25.3 h of wall time), 45 batch files, no setting changed, no rerun, no resume needed. Simulation code = commit 6a03dfc; the hash stored in the output is `187d89e…-dirty` because HEAD moved to 187d89e (a commit that changed only `scripts/paper_numbers.py`) while the run was going and `results/full/report_val.md` was modified (results file, not code); `git diff 6a03dfc -- src scripts/full_run.py` is empty. The Mac hibernated on an empty battery from 05:41 to 10:55 on 2 Dec and slept for under a minute (lid closed) at 19:34; the process was paused, not stopped, and every channel draw is seeded per image, so a pause cannot change results. Error-free decode equals Pillow for 4,496 / 4,496 images; Stage 4 weight cross-check difference 0.0 (Grad-CAM, variance, lesion).
Analysis: `python scripts/full_summary.py --datasets rsna` → `results/full/rsna_{summary.json,tables,checksum,quality,views}.md`, `figures/full_rsna_{agreement,block_fate}.png`; then `--from-json --datasets pneumoniamnist brisc3 rsna` to put all three datasets in `report.md`, and `--from-json --split val --datasets brisc3 rsna` to restore the BRISC lines of `report_val.md` (the RSNA validation summary had overwritten them; PneumoniaMNIST and BRISC files otherwise unchanged by git diff). `python scripts/paper_numbers.py` → RSNA added to `results/full/paper_numbers.md` (sections 1a, 1d, 1d′, 1e, 2, 5), same labels; the PneumoniaMNIST and BRISC numbers are unchanged (only the setup table gained an RSNA column).

**Primary point** (γ = 0.12, ρ = 0.25, weight rule, main pipeline, class-balanced agreement, all 4,496 images; Grad-CAM minus other, paired 95% CI):
- DenseNet-121: Grad-CAM 0.717; − variance +0.179 and − shuffle +0.142 hold; − fixed map **−0.024 [−0.029, −0.019], does not hold: the fixed map is higher** (0.741; McNemar 96 / 146 images, p = 0.0016).
- EfficientNet-B0: Grad-CAM 0.864; − variance +0.148 and − shuffle +0.091 hold; − fixed map **−0.034 [−0.040, −0.028], does not hold: the fixed map is higher** (0.898; McNemar 107 / 266, p = 9.6e-17).
- Opacity call rate (DenseNet): none 0.058, variance 0.091, shuffle 0.174, expert-region reference 0.360, Grad-CAM 0.463, fixed map 0.499, full 0.779 (clean 0.787). EfficientNet: none 0.487, Grad-CAM 0.765, expert-region reference 0.773, fixed map 0.800, full 0.847.

**By view** (secondary; DenseNet / EfficientNet; Grad-CAM − fixed map):
- AP (2,018 images, 796 opacity): Grad-CAM 0.739 / 0.877, fixed map 0.762 / 0.894; difference −0.022 / −0.017, both with CI below zero. Opacity call rate Grad-CAM 0.550 / 0.854 (clean 0.868 / 0.915).
- PA (2,478 images, 228 opacity): Grad-CAM 0.602 / 0.757, fixed map 0.623 / 0.840; difference −0.021 [−0.032, −0.009] (McNemar 14 / 20, p = 0.39) / −0.083. Opacity call rate Grad-CAM 0.162 / 0.455 (clean 0.504 / 0.632).

Observations, recorded as results (nothing changed):
- Grad-CAM vs fixed map over all 24 (γ, ρ) points: fixed map wins 16 (DenseNet) and 17 (EfficientNet); the fixed map wins every ρ = 0.25 and ρ = 0.5 point for both evaluators. Grad-CAM wins 6 and 4, all at ρ = 0.1 (γ ≥ 0.02 DenseNet, γ ≥ 0.06 EfficientNet; at γ = 0.12, ρ = 0.1 +0.007 and +0.023). The validation check had shown the two level (0.721 vs 0.731, DenseNet).
- The two evaluators fail in opposite directions without protection: DenseNet calls damaged films "no opacity" (call rate 0.058); EfficientNet still calls opacity on about half (0.487), with false-call rate 0.120.
- Expert-region reference: lower opacity call rate than Grad-CAM for DenseNet (0.360 vs 0.463), level for EfficientNet (0.773 vs 0.765), with a lower false-call rate than Grad-CAM (0.037 vs 0.075 DenseNet; 0.164 vs 0.209 EfficientNet) and, for EfficientNet, the highest AUC of the partial schemes (0.887 vs Grad-CAM 0.853).
- Checksum variant (ρ = 0.25): helps at γ ≤ 0.04 (DenseNet Grad-CAM +0.009 to +0.024), hurts at γ = 0.12 (Grad-CAM −0.015 DenseNet, −0.016 EfficientNet). It hurts the fixed map much more (−0.056, −0.110), so with the checksum the point estimates reverse (Grad-CAM 0.702 vs fixed map 0.685 DenseNet; 0.848 vs 0.788 EfficientNet); no paired CI was computed for that comparison. Missed damage 0 throughout; false-alarm rate at γ = 0.12 0.18 (Grad-CAM) to 0.40 (none).
- Gain rule vs weight rule (Grad-CAM, primary point): +0.013 [+0.011, +0.015] DenseNet; EfficientNet 0.868 vs 0.864.
- Image quality does not follow agreement: PSNR at the primary point 17.3–17.9 dB for every partial scheme (Grad-CAM 17.4, shuffle 17.9).

## Qiskit Aer cross-check (3 Dec 2026) — rules and tolerances fixed BEFORE running

Separate task (Firdous). No image data, no test sets, no change to the main simulation, its pools or seeds, no paper edits.
Qiskit Aer had not been used anywhere in this project before this task (no code, no environment, no git history); the
only mention is the handoff note that the *first* paper calibrated its Monte Carlo against Qiskit-Aer.

Environment: separate conda env `qmit-aer` (Python 3.11.18, qiskit 2.6.3, qiskit-aer 0.18.4, ldpc 2.4.1, numpy 2.4.6,
scipy 1.17.1, pytest 9.2.0); `qmit` untouched. Code: `scripts/aer_check.py` (imports `qmit.qldpc` from `src/` for the
code, logical operators, channel formulas and BP+OSD; reads the pool P_L numbers from `results/qldpc/pl_curve.json`,
never the pool files). Aer names checked in the installed docstrings: `AerSimulator(method=...)`,
`noise.amplitude_damping_error`, `noise.phase_damping_error`, `noise.pauli_error`, `noise.ReadoutError`,
`NoiseModel.add_all_qubit_readout_error`, `QuantumCircuit.save_probabilities`. Aer's damping conventions scale the
coherence by sqrt(1 − gamma) and sqrt(1 − lambda), so X-basis flip = (1/2)(1 − sqrt((1−gamma)(1−lambda))) = p_u.

New seeds (not used before): check 1: 4101; check 2: 4102; check 4: 4104; check 3 has no randomness. Per Aer run:
`seed_simulator = SeedSequence([seed, i, j, ...]).generate_state(1)[0]`, messages from `default_rng([seed, ...])`.
gamma grid: 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12 (the 8 values of the pilot and full runs).

**Check 2 argument (verified before use).** Start in |+>^144, apply Z on the support of m·Lz (m a 12-bit message),
apply Pauli noise, measure every qubit in X. Without noise the outcome is exactly x = m·Lz, so Hx x = Hx Lzᵀ m = 0 and
Lx x = Lx Lzᵀ m = m. A Pauli X component does not change an X-basis outcome; Z or Y flips it; so x = m·Lz + e_z with
e_z independent Bernoulli(pZ + pY) per qubit. For a true codeword |m>_L (X basis), the noiseless outcome is
m·Lz' + s·Hz for a uniform random s (and some fixed Lz' with Lx Lz'ᵀ = I), which also has Hx x = 0 and Lx x = m, because
Hx Hzᵀ = 0 and Lx Hzᵀ = 0. With noise both give syndrome Hx e_z, the same decoder guess g, and decoded bits
Lx(x + g) = m + Lx(e_z + g). So the failure event is the same function of e_z in both cases, and it is the event the
main simulation computes. The argument needs noiseless syndromes and a transversal X measurement of every qubit,
which are the main simulation's assumptions. Not a codeword: the circuit state is not stabilised by the Z checks, but
nothing measured here depends on them.

**Tolerances (fixed now):**
- Check 1 (one qubit, H|b>, b = 0, 1; real amplitude damping then phase damping, Kraus, not twirled; H; measure;
  gamma = 8 values, lambda = 0 and 0.05; 32 points). Exact: `density_matrix` method, `save_probabilities`; pass if
  |P(flip) − p_u| ≤ 1e−9 at every point. Sampled: `statevector` method (Aer samples Kraus operators per shot, i.e.
  quantum trajectories), 100,000 shots per point; pass if p_u lies inside the Clopper–Pearson interval at confidence
  1 − 0.05/32 (Bonferroni over 32 points) at every point.
- Check 2 (144 qubits, `stabilizer` method, `pauli_error` pX = pY = gamma/4, pZ from the formula, lambda = 0; gamma =
  0.08 and 0.12; 1,000,000 shots each, as 100 runs of 10,000 shots with a fresh random message per run; decoder =
  `ldpc.BpOsdDecoder` with `results/qldpc/decoder_sensitivity.json` final settings, prior pZ + pY, exactly as the pools).
  Pass needs all of: (a) P_L (any of 12 bits wrong): Fisher exact two-sided p ≥ 0.05 against the pool's 1,000,000
  codewords, and the two 95% Clopper–Pearson intervals overlap; (b) per-qubit Z-type rate pooled over all qubits and
  shots: pZ + pY inside its 95% Clopper–Pearson interval; (c) every one of the 144 qubits: pZ + pY inside its own
  interval at confidence 1 − 0.05/288 (Bonferroni over 144 qubits × 2 gammas); (d) noiseless run (gamma = 0, 1,000
  shots): every syndrome zero and every decoded message equal to the sent one.
- Check 3 (small codes only: Steane [[7,1,3]] and the distance-3 rotated surface code [[9,1,3]]; exact density matrix,
  logical |+> built exactly as the uniform superposition over the span of the X checks and Lx; (a) real amplitude
  damping (Kraus), (b) its twirl, on every qubit; X measurement; exact minimum-weight decoder of Z-type errors from a
  full syndrome table, ties broken by the smallest error index; failure probability summed exactly over all 2^n
  outcomes; lambda = 0). No pass/fail on the gap: it is the quantity being measured. Internal checks that must pass:
  the prepared state has every stabiliser and Lx expectation = +1 within 1e−12; (b) from Aer equals the direct sum over
  independent Bernoulli(pZ + pY) Z-type errors within 1e−10; failure = 0 within 1e−12 at gamma = 0. |->_L also reported.
- Check 4 (optional, code level only; q = 0.001, 0.005, 0.01; 8 gammas; lambda = 0; `ReadoutError [[1−q, q], [q, 1−q]]`
  on every measurement). Unprotected bit: `density_matrix` method with the real channel and the readout error,
  100,000 sampled shots per (gamma, q) (corrected before running: `save_probabilities` is taken before measurement, so
  readout error is only seen in sampled shots); pass if p_u(1−q) + (1−p_u)q lies inside the Clopper–Pearson interval
  at confidence 1 − 0.05/24 at every point. Code: `stabilizer` method, 100,000 shots per (gamma, q) as 10 runs of 10,000, each
  sample decoded twice (decoder told q: prior p_eff = p(1−q) + (1−p)q with p = pZ + pY; not told: prior p). No
  reference value for P_L; pass needed only for the pooled per-qubit outcome-flip rate: p_eff inside its 95%
  Clopper–Pearson interval at every (gamma, q) (24 points; one miss in 24 would be expected by chance, so a single
  miss is reported, not treated as failure, if it lies inside the Bonferroni 1 − 0.05/24 interval). No images.

If any check fails or surprises: stop and report before changing anything.

### Qiskit Aer cross-check — results (3 Dec 2026). Code level only; no images, no test sets

All checks pass their pre-set tolerances (`results/aer_check.md`, `.json`; run time about 10 minutes).
- Check 1: exact flip probability = p_u within 1e-16 at all 32 points (8 gammas × lambda 0, 0.05 × b = 0, 1); trajectory runs (100,000 shots) all inside the Bonferroni intervals.
- Check 2 (1,000,000 Aer shots each): gamma 0.08 P_L 1.11e-4 (111) vs pool 1.06e-4 (106), Fisher p 0.79; gamma 0.12 P_L 1.58e-3 (1,583) vs pool 1.56e-3 (1,557), Fisher p 0.66; per-qubit Z-type rate 0.020407 vs 0.020417 and 0.030982 vs 0.030958, no qubit outside its interval; noiseless run exact.
- Check 3 (small codes only, exact): real and twirled damping give the same failure probability to rounding for Steane and the [[9,1,3]] surface code at every gamma (e.g. 1.740e-2 and 1.527e-2 at gamma 0.12). Not expected; explained in `results/aer_check.md`: with every qubit read in the X basis, amplitude damping and its twirl act identically on what is measured, for any state. Reported to Firdous; nothing changed.
- Check 4: unprotected-bit and outcome-flip rates match p(1−q) + (1−p)q (one of 24 points outside the 95% interval, inside the Bonferroni one, as allowed). P_L at gamma 0.12: 1.9e-3 / 4.0e-3 / 7.8e-3 for q = 0.001 / 0.005 / 0.01 (decoder told q); telling the decoder q changes P_L little (at most 25 vs 32 failures in 100,000, gamma 0.06, q 0.01; within sampling noise).

## Work package: quantum code vs classical codes at equal qubit cost (4 Dec 2026) — rules fixed BEFORE running

Separate task (Firdous). No test sets. Paper not edited. Main simulation, pools and seeds unchanged.
Question: for classical bits read out in the X basis, how does the [[144,12,12]] code compare with classical codes at
the same qubit cost? Basis for a like-for-like comparison: with every qubit read in X and noiseless syndromes, each
qubit's outcome flips independently with probability p_u = (1/2)(1 − sqrt(1 − gamma)) (lambda = 0), exactly, for the
real damping channel as well as for its twirl (Aer check 3). So every scheme below sees the same binary symmetric
channel BSC(p_u), one use per qubit.

**Part 1, code level** (lambda = 0; gamma = 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12). Script
`scripts/classical_compare.py --part 1`; outputs `results/classical_compare/part1.{md,json}`. New seed 4201.
- (a) Repetition n = 3, 5, 12, majority vote, exact binomial sums. n = 12 is even: a 6–6 tie is broken by a fair coin,
  so f = P(≥ 7 flips) + (1/2)·P(6 flips). One bit: f; 12-bit group: 1 − (1 − f)^12. Extra qubits per payload bit n − 1.
- (b) Classical [144, 12, 48] code: the extended binary Golay code [24, 12, 8] (cyclic Golay code with generator
  x^11 + x^10 + x^6 + x^5 + x^4 + x^2 + 1, plus an overall parity bit), each Golay bit repeated 6 times; systematic
  encoder. Checked numerically before use: weight enumerator 1, 759, 2576, 759, 1 at weights 0, 8, 12, 16, 24 (times 6
  after repetition). Decoder: exact maximum likelihood on BSC(p_u) = minimum Hamming distance over all 4,096 codewords,
  ties broken uniformly at random (the failure probability counts a tie of t best codewords containing the sent one as
  failure with probability 1 − 1/t). Failure probability: the union bound Σ_w A_w · PEP(6w) with PEP(d) = P(> d/2 of d
  bits flip) + (1/2)·P(d/2 flip) is reported as an upper bound at every gamma; Monte Carlo (ML decoder, 10^6 codewords
  per point, seed 4201) is reported next to it. Check (corrected before running: the bound is an upper bound and may be loose
  at high p): wherever Monte Carlo sees ≥ 10 failures, the lower end of its 95% interval must not exceed the union
  bound; stress values p = 0.10, 0.15, 0.20 are added only to validate the bound and the decoder.
  12-bit group failure = decoded codeword ≠ sent; per-bit rate from the systematic positions (Monte Carlo only).
- (c) Quantum code: P_L and per-bit flip rate from the existing 1,000,000-codeword pools (`results/qldpc/pl_curve*.json`,
  BP+OSD), read only. Extra qubits per payload bit: 144/12 − 1 = 11 (rep-3: 2, rep-5: 4, rep-12: 11, Golay×6: 11).
- No pass/fail; the comparison is reported as measured. Stop after Part 1 and show Firdous the numbers.

**Part 2, image level** (only after Firdous sees Part 1). Validation images only: PneumoniaMNIST 50 (D35) and the
BRISC 3-class validation sample of the earlier pilots, 20 runs each, the existing channel draws (D41 rule) where they
apply. Schemes: uniform repetition of every block, 3× and 5× (every bit of every block sent n times, majority vote);
fixed map and Grad-CAM with the weight rule at rho = 0.1, 0.25, 0.5; none and full protection as references. Report
total qubits per image and class-balanced agreement for every scheme, and say plainly whether uniform classical
protection gives higher agreement at equal or lower total qubits. Remaining details (exact image lists, seeds,
evaluators) are written here before Part 2 runs.

### Quantum vs classical codes — Part 1 results (4 Dec 2026). Code level only; no images, no test sets

`results/classical_compare/part1.{md,json}` (4 minutes). 12-bit group failure at gamma = 0.12 (p_u = 0.031): no protection
0.31; rep-3 3.3e-3; rep-5 3.4e-3; rep-12 4.3e-6; Golay×6 [144,12,48] union bound 3.7e-21 (Monte Carlo 0 in 10^6);
quantum [[144,12,12]] 1.56e-3. At equal cost (11 extra qubits per payload bit) both classical codes beat the quantum
code at every gamma where the pools see failures (rep-12 by a factor of about 360 at gamma 0.12, 290 at 0.08; Golay×6 by
many orders of magnitude). The quantum code beats rep-3 and rep-5, which use 2 and 4 extra qubits per bit. Golay
bound check: Monte Carlo 5.75e-6 vs bound 5.84e-6 at p = 0.15, 1.05e-3 vs 1.58e-3 at p = 0.20 (passes; bound loose
at high p as expected). Reason, recorded as interpretation: with X readout the quantum code's protection comes only from
its 66 independent X checks (Hx); the other 66 checks (Hz) protect against X errors, which X readout never sees. A
classical [144,12] code has 132 parity checks to use against the same bit flips. Waiting for Firdous before Part 2.

### Quantum vs classical codes — Part 2 (image level), rules fixed BEFORE running (Firdous, 4 Dec 2026)

Validation images only; no test set; paper not edited; main simulation, pools and seeds unchanged. Script
`scripts/classical_compare_part2.py` (reuses `scripts/full_run.py` for loading, importance maps and the quantum-code
masks); outputs `outputs/classical_compare/<dataset>_val.npz`, `results/classical_compare/part2*.{md,json}`.

**Images, runs, shared random numbers (the earlier pilots' samples and draws).**
- PneumoniaMNIST: the 50 Phase 4 pilot images (25 + 25, seed 0, D35); channel draw `default_rng([2029, index,
  round(10000·gamma), run])` (D41).
- BRISC 3-class: the 30 validation images of the full-run check (10 per class, seed 0); draw `default_rng([2030, 1, 0,
  index, round(10000·gamma), run])`.
- RSNA: the 40 validation images of the full-run check (10 per view × label, seed 0); draw `default_rng([2030, 2, 0,
  index, round(10000·gamma), run])`.
- 8 gammas (0.005–0.12), lambda 0, 20 runs. Evaluators: DenseNet-121 (main), EfficientNet-B0 (second). Main pipeline
  only (syntax-only detection, edge interpolation). Fixed map = the saved training-set mean Grad-CAM (D58).
- Repetition copies: copy 1 of every bit is the shared unprotected flip of the draw above (so an unprotected block and
  copy 1 of a repeated block see the same flips); copies 2–5 come from a new stream `default_rng([4202, dataset code,
  index, round(10000·gamma), run])`, 4 × B_i flips per block, Bernoulli(p_u). Rep-3 uses copies 1–3, rep-5 copies 1–5.
  Majority vote per bit (odd n, no ties). Every scheme uses the same draws.

**Schemes** (cost = extra qubits per payload bit = extra qubits / Σ B_i of the image; side channel (mask, lengths) is
the same for every scheme and not counted):
1. Uniform repetition of every block: rep-3 (cost 2), rep-5 (cost 4).
2. Selective quantum code (existing rule): fixed map and Grad-CAM, weight rule, rho = 0.1, 0.25, 0.5; masks from
   `full_run.compute_masks` (budget rho·Σ c_i, c_i = 144·ceil(B_i/12) − B_i). Cost reported as measured.
3. Selective rep-3: budget b·Σ B_i extra qubits, b = 0.5, 1.0, 1.5; block cost 2·B_i; blocks walked by weight (largest
   first, ties random with seed 0 per setting, walked over the images in sample order), a block that does not fit is
   skipped (same greedy walk as the weight rule); the rest unprotected. Sources: Grad-CAM, fixed map, variance, shuffle
   (random order = the saved uniform numbers, seed 1, as in the pilots).
4. Selective rep-5 at b = 2.0 (block cost 4·B_i): Grad-CAM and fixed map.
5. References: no protection; full quantum-code protection.

**Outputs for every scheme:** extra qubits per payload bit (mean and range over images), total qubits per image
(Σ B_i + extra), class-balanced agreement [95% bootstrap CI over images, 2000 resamples, seed 12345, runs averaged
inside each image], block fates (intact / concealed / silent shares), at all 8 gammas, both evaluators.

**Questions** (answered at gamma = 0.12 with the main evaluator, paired 95% bootstrap intervals of the difference in
class-balanced agreement (same resamples for both schemes); all gammas and the second evaluator shown too). A
difference "favours" a scheme only if its interval excludes 0.
- Q1. Uniform rep-3 − the best selective quantum scheme at rho = 0.25. "Best" = whichever of fixed map / Grad-CAM has
  the higher class-balanced agreement at gamma 0.12 with the main evaluator, per dataset (chosen after the run, which
  favours the quantum side); both differences are shown. Also state whether rep-3's total qubits are lower.
- Q2. Selective rep-3 at b = 1.0: Grad-CAM − variance, Grad-CAM − shuffle, fixed map − variance, fixed map − shuffle.
- Q3. At 2.0 extra qubits per bit: uniform rep-3 − selective rep-5 (Grad-CAM), uniform rep-3 − selective rep-5 (fixed map).

**Internal check before reading the answers:** the quantum-code schemes, none and full must reproduce the earlier
runs exactly where the same images and draws were used (BRISC and RSNA: `outputs/full/<ds>_val.npz`, block counts equal
and predicted labels equal; PneumoniaMNIST: `outputs/phase4/pilot_sim.npz`, DenseNet, settings none, full and
fixed map / Grad-CAM weight at rho 0.25 and 0.5). If not, stop and report.

### Quantum vs classical codes — Part 2 results (4 Dec 2026). Validation images only; no test set

`results/classical_compare/part2.{md,json}`; simulation `outputs/classical_compare/<ds>_val.npz` (15 minutes).
Reproduction check passed exactly (`part2_reproduction_check.json`): none, full and every quantum scheme give the same
block counts and probabilities (max difference 0.0) as `outputs/full/{brisc3,rsna}_val.npz` and `outputs/phase4/pilot_sim.npz`.
Costs (extra qubits per payload bit): rep-3 2.00, rep-5 4.00, quantum rho 0.1 / 0.25 / 0.5 = 1.14–1.20 / 2.90–3.00 /
5.83–6.00, full quantum 11.7–12.0.
At gamma 0.12, DenseNet (main), paired 95% CI:
- Q1. Uniform rep-3 (cost 2.0) − best selective quantum at rho 0.25 (cost 2.9–3.0): PneumoniaMNIST +0.047 [+0.025,
  +0.072] (vs Grad-CAM); BRISC +0.340 [+0.239, +0.438] (vs Grad-CAM); RSNA +0.192 [+0.128, +0.253] (vs fixed map).
  Yes on all three, at about one third fewer extra qubits. Second evaluator: +0.087*, +0.165*, +0.057* (vs fixed map;
  RSNA vs Grad-CAM +0.028, CI includes 0).
- Q2. Rep-3 at 1.0: Grad-CAM and fixed map each beat variance and shuffle on all three datasets (all 12 CIs exclude 0;
  +0.074 to +0.187); also with the second evaluator (12 of 12).
- Q3. At 2.0: uniform rep-3 beats selective rep-5 on BRISC (+0.145*, +0.210*) and RSNA (+0.045*, +0.071*); on
  PneumoniaMNIST rep-3 beats rep-5 fixed map (+0.020*) and loses narrowly to rep-5 Grad-CAM (−0.005 [−0.011, −0.001]).
  Second evaluator: no CI excludes 0 at gamma 0.12.
- Plainly: uniform classical repetition gives higher agreement than selective quantum protection at lower total
  qubits, at every gamma ≥ 0.02 on every dataset with the main evaluator. Selective rep-3 at 1.0 extra qubit per bit
  also beats selective quantum at rho 0.25 (about 3) on all three datasets. Uniform rep-5 (cost 4) reaches 0.987–0.999,
  close to full quantum protection (cost 12, 0.998–1.000).
- Block fates at gamma 0.12 (intact / concealed / silent, PneumoniaMNIST): none 0.08 / 0.26 / 0.67; rep-3 uniform
  0.78 / 0.04 / 0.19; quantum Grad-CAM rho 0.25 0.32 / 0.19 / 0.50; full quantum 0.99 / 0.00 / 0.01 (all datasets in the md).
Nothing else run; waiting for Firdous.

### Quantum vs classical codes — Part 3 (BCH), rules fixed BEFORE running (Firdous, 4 Dec 2026)

All rules are in DECISIONS.md D70–D76 (codes verified, packing, draws (new seed 4203), what happens above t, schemes,
questions Q4–Q5, reproduction check). Validation images only; no test set; paper not edited. Script
`scripts/classical_compare_part3.py`; outputs `outputs/classical_compare/<ds>_val_part3.npz`,
`results/classical_compare/part3.{md,json}`.

### Quantum vs classical codes — Part 3 (BCH) results (4 Dec 2026). Validation images only; no test set

`results/classical_compare/part3.{md,json}` (9 minutes). Reproduction check passed exactly (`part3_reproduction_check.json`):
none, full, quantum @0.25 and the three rep-3 schemes equal the Part 2 output (counts equal, probability difference 0.0).
BCH decoder verified before running (D73); in the run, codewords above t: BCH(255,163) at gamma 0.12 2,030 of 36,440
(PneumoniaMNIST; exact P(> 12 flips) = 5.6e-2), BCH(255,131) 25 of 45,160 (exact 4.4e-4); all detected; 0 miscorrections
in any scheme, dataset or gamma.
Costs: BCH(255,131) 0.95–0.96, BCH(255,115) 1.22–1.23, BCH(255,163) 0.57, selective BCH(255,131) 0.56 extra qubits per bit.
At gamma 0.12, DenseNet, paired 95% CI:
- Q4. Uniform BCH(255,131) (0.95) − rep-3 at 1.0: PneumoniaMNIST +0.030* (Grad-CAM), +0.059* (fixed map); BRISC
  +0.492*, +0.467*; RSNA +0.213*, +0.171*. Yes on all three; also with EfficientNet (6 of 6). BCH(255,131) uniform gives
  class-balanced agreement 1.000 [1.000, 1.000] on all three datasets with both evaluators.
- Q5. Uniform BCH(255,163) (0.57) − selective BCH(255,131) (0.56): vs Grad-CAM / fixed map: PneumoniaMNIST −0.003
  [−0.007, +0.000] / +0.007 [−0.001, +0.017] (no difference); BRISC +0.125* / +0.130*; RSNA +0.055* / +0.042*. Vs variance
  and shuffle: uniform better on all three (+0.05 to +0.50). Importance selection still helps among selective schemes:
  Grad-CAM and fixed map each beat variance and shuffle on all three datasets (12 of 12, +0.044 to +0.370); with
  EfficientNet 11 of 12 (RSNA fixed map − shuffle +0.059 [−0.008, +0.122]). But no selective scheme beats uniform
  BCH(255,163) at the same cost on any dataset.
Nothing else run; waiting for Firdous.

## Test-set confirmation run of the classical comparison: plan and dry run (5 Dec 2026)

**Step 1, plan.** `results/classical_compare/TEST_PLAN.md` and DECISIONS.md D77–D87 were committed as c87a982 before any test image was read.
- Schemes: 21.
- Seeds: the full-run test draws, plus the Parts 2–3 classical streams.
- Primary hypotheses H1 and H2; secondary analyses S1–S6; perfect-score items.
- Test-set history.

Decoder-shortcut proof (D84), `scripts/bch_shortcut_proof.py` → `results/classical_compare/bch_shortcut_proof.json`: 100,000 random codewords per code, 0 mismatches for BCH(255,163), (255,131) and (255,115); 27 s.

**Step 2, dry run** (validation only; no test image read). `scripts/classical_compare_test.py simulate/check/summary --split val`, 5 images per dataset, all 21 schemes, 8 gammas, 20 runs.
- Inputs: the Grad-CAM and variance weights, the uniform numbers and the six quantum masks equal the stored full-run validation file (BRISC, RSNA).
- Masks equal the Parts 2–3 masks.
- Reproduction (`results/classical_compare/dryrun/dryrun_reproduction_check.json`): pass, 58 comparisons. For BRISC and RSNA, every shared scheme equals the Part 2 output, the Part 3 output and `outputs/full/<ds>_val.npz` exactly: block counts equal, probability difference 0.0, BCH outcomes equal. PneumoniaMNIST has no comparison, because its Part 2 draws used seed 2029.
- The summary, report (`dryrun/dryrun.md`) and figures (`figures/cc_test_*_dryrun.png`) are produced end to end. These are 5-image numbers and not results.

**Runtime.** Throughput benchmark: each of the 5 dry-run images submitted 8 times (40 jobs), 12 workers, as in `simulate`.

| Dataset | Seconds per image | Test images | Estimate |
|---|---|---|---|
| PneumoniaMNIST | 2.2 | 624 | about 0.4 h |
| BRISC | 8.6 | 860 | about 2.1 h |
| RSNA | 9.7 | 4,496 | about 12.1 h |

- Total: about 14.6 h.
- Mask building for 4,496 images (synthetic arrays): 22 s.
- The earlier full runs took about 1.2 times their validation-based estimates.

The estimate is above 12 h, so the options went to Firdous. **Waiting for approval; nothing has run on a test set.**

### Approval and seed question (Firdous, 5 Dec 2026)
**Approved: option 2.** Session 1 runs PneumoniaMNIST and BRISC. Session 2 runs RSNA, started when Firdous says so, under caffeinate with batches of 100. There are no rule changes: the full test sets and 12 workers. Each dataset's reproduction check reports only pass or fail (and any crash). No new-scheme number is opened until all three checks have passed. Then the analysis runs once.

**Question: which seed did the stored PneumoniaMNIST test outputs use, and does the Step 3 check compare against outputs made with that seed?**

The stored file is `outputs/full/pneumoniamnist_test.npz`. It holds 624 images, 20 runs and the 8 gammas, and was produced by `scripts/full_run.py` with the code of commit 34dbbbd (the stored hash is dfd9672, a log-only commit). That code draws the channel with `default_rng([CHANNEL_SEED = 2030, dataset code 0, split code 1, image index, round(10000·γ), run])` (full_run.py line 114 at 34dbbbd).

Seed 2029 was used only by the Phase 4 pilot on 50 validation images. Part 2 reused those draws for PneumoniaMNIST validation; that is why the dry run had no PneumoniaMNIST comparison.

The new script draws with `default_rng([FR.CHANNEL_SEED = 2030, 0, 1, index, round(10000·γ), run])`, the same seed. Since 34dbbbd, `src/qmit/transmit.py` and `src/qmit/qldpc.py` are unchanged, and the edits to `full_run.py` add only RSNA support and batching, with no seed or delivery change.

The same code path, dataset code aside, reproduced the BRISC and RSNA full-run validation outputs exactly in the dry run. **So the PneumoniaMNIST check compares against outputs made with the same seed and can work.**

### Session 1: PneumoniaMNIST and BRISC test sets (5 Dec 2026)
Both runs completed without a crash or restart: PneumoniaMNIST 624/624 images in 1384 s, and BRISC 860/860 images in 8336 s. Logs are in `outputs/logs/cc_test_*.log`.

The reproduction check (`check --split test`) compared the six stored schemes with `outputs/full/<ds>_test.npz` for each dataset, 12 comparisons in all. Every comparison had equal counts and a maximum probability difference of 0.0. **Result: PASS for both datasets.** Details are in `results/classical_compare/test_reproduction_check.json`.

Following the approval, no new-scheme result has been opened. RSNA (Session 2) waits for Firdous's go.

### Session 2: RSNA test set (6–7 Dec 2026)
Firdous gave the go on 6 Dec. The Session 1 log was committed first (1ad01a4). The run used caffeinate, batches of 100 and 12 workers, and moved to AC power soon after the start. It completed without a crash or restart: 4496/4496 images in 45246 s (10.1 s per image), finishing 7 Dec 00:19.

The reproduction check was then rerun on all three datasets together, 18 comparisons in all. Every comparison had equal counts and a maximum probability difference of 0.0. **Result: PASS for PneumoniaMNIST, BRISC and RSNA.** This record was committed before the analysis was run.

### Step 4: analysis and report (7 Dec 2026)
`summary --split test` was run once (58 s, no error). It wrote:
- `results/classical_compare/test.md` and `test.json`;
- `figures/cc_test_agreement_vs_cost.png` and `figures/cc_test_agreement_vs_gamma.png`.

A hand-written "Run record" section was added at the top of test.md. It holds commits, timings, the check result and the figure paths. No number was changed.

Primary result (γ = 0.12, DenseNet-121, class-balanced agreement, 95% paired bootstrap CI):

| Dataset | H1: BCH(255,131) − selective quantum Grad-CAM@0.25 | H2: BCH(255,131) − uniform quantum |
|---|---|---|
| PneumoniaMNIST | +0.121 [+0.104, +0.137] | +0.004 [+0.002, +0.006] |
| BRISC | +0.564 [+0.554, +0.574] | +0.014 [+0.011, +0.018] |
| RSNA | +0.282 [+0.273, +0.291] | +0.017 [+0.015, +0.019] |

**Main claim: CONFIRMED.**

Notable secondary results:
- In S1, two of 60 differences fail "no selective scheme clearly better than uniform", both on RSNA with EfficientNet-B0 at γ = 0.12:
  - uniform BCH(255,163) − selective BCH(255,131) fixed map: −0.010 [−0.014, −0.006];
  - uniform rep-3 − selective rep-5 fixed map: −0.018 [−0.022, −0.014].
  With DenseNet-121 (main) none fails.
- In S2, all 48 differences are positive with CIs excluding 0.
- BCH miscorrections: 0 in all 168 cells (7 BCH schemes × 8 gammas × 3 datasets). Detected failures occur and are counted in test.md.

Figure note: some point labels in the cost figure overlap. They were left as they are, because the analysis is not rerun.

### Follow-ups after acceptance (7 Dec 2026, D89): figure replot and S1 exceptions listing
Firdous accepted the test-set confirmation run (478989b). Both follow-ups read only `results/classical_compare/test.json`. There was no re-analysis and no test image was read. test.md and test.json are unchanged.

**1. Figure replot.** `scripts/cc_test_figures.py` writes `figures/cc_test_agreement_vs_cost_v2.{png,pdf}` and `figures/cc_test_agreement_vs_gamma_v2.{png,pdf}`. The originals are kept.
- Cost figure: the text labels are gone. Colour now shows the code family, marker shape shows uniform vs importance source, and a two-part legend sits below the panels.
- Gamma figure: selective quantum Grad-CAM is violet, dashed, with open triangles. Uniform quantum is blue, solid, with filled circles.
- The palette is the dataviz skill's reference categorical order. Its validator could not be run because Node is not installed. Colour is never the only cue: marker shapes and dash styles also differ.
- Before saving, each plotted point and both CI ends are read back from the matplotlib artists and asserted exactly equal to test.json. That is 63 points for the cost figure and 144 for the gamma figure, and all passed.

**2. S1 exceptions.** `scripts/cc_test_s1_exceptions.py` writes `results/classical_compare/test_s1_exceptions.md`.
- Scope: 10 S1 differences × 8 gammas × 10 dataset-evaluator-group combinations (each dataset pooled; RSNA also AP and PA; both evaluators) = 800 differences.
- **CI entirely below 0: 8**, as Firdous expected. All 8 are RSNA, EfficientNet-B0, fixed map:
  - uniform rep-3 − selective rep-5 fixed map: pooled at γ 0.1 and 0.12, AP at 0.12, PA at 0.08, 0.1 and 0.12;
  - uniform BCH(255,163) − selective BCH(255,131) fixed map: pooled and PA at 0.12.
- **CI includes 0: 8**:
  - PneumoniaMNIST, DenseNet-121, γ 0.12: 2;
  - RSNA AP, DenseNet-121, γ 0.12: 2;
  - RSNA EfficientNet-B0: 4.
- The other 784 differences have CIs entirely above 0.

## Rate-1/3 polar code vs three-fold repetition, codeword level (7 Dec 2026, D90)
Requested by Firdous. No images, no test set, and no existing result file changed.

**Order of work:**
1. The plan (`results/classical_compare/POLAR_PLAN.md`) and D90 were committed first (fd9ea0a).
2. A timing check on noiseless words fixed the sample size; it gave no error information.
3. `src/qmit/polar.py`, `tests/test_polar.py` (25 tests, all pass) and `scripts/polar_compare.py` were committed before the run (8786284).
4. A smoke test checked the pipeline. It used chunk indices outside the plan's range and wrote only to the scratchpad.

Dropped test (D90): `test_scl8_never_worse_metric_than_sc_on_small_code` (SCL-8's decoded codeword never further from the received word than SC's) was dropped before the run. It is not guaranteed: SCL keeps only the 8 best partial paths at each information bit, so the SC path can be pruned. The surviving paths can then end with a worse final metric than the SC path would have had. The test passed on its 500 draws, but that was luck, not a property of the decoder.

**Run:** once, with 1,000,000 codewords per (N, γ) and 12 workers. It took 1347 s with no crash.

After the run, the figure was redrawn from polar.json (`--figure-only`). That fixed two styling problems: the legend now sits outside the plot, and CI bars are drawn down to 1e-8 instead of being cut at 1e-7. Points are dodged horizontally by up to ±5% of γ for readability. No number changed.

**Result:** 12-bit group failure at γ = 0.12. Repetition-3 is exactly 3.33e-02.

| N | decoder | group failure [95% CI] | codeword error [95% CI] | verdict |
|---|---|---|---|---|
| 64 | SC | 2.80e-05 [1.86e-05, 4.05e-05] | 2.55e-04 [2.25e-04, 2.88e-04] | polar better |
| 64 | SCL-8 | 4.00e-06 [1.09e-06, 1.02e-05] | 2.24e-04 [1.96e-04, 2.55e-04] | polar better |
| 256 | SC | 1.00e-06 [2.53e-08, 5.57e-06] | 3.00e-06 [6.19e-07, 8.77e-06] | polar better |
| 256 | SCL-8 | 0 (< 3.00e-06) | 2.00e-06 [2.42e-07, 7.22e-06] | polar better |
| 1024 | SC | 0 (< 3.00e-06) | 0 (< 3.00e-06) | polar better |
| 1024 | SCL-8 | 0 (< 3.00e-06) | 0 (< 3.00e-06) | polar better |

All six primary verdicts are "polar better". All 48 group verdicts (6 × 8 γ) and all 48 BER verdicts are also "polar better". At γ = 0.12, BER is 4.34e-05 (N = 64 SC) against repetition-3's 2.82e-03.

The polar codes cost 2.003–2.048 extra bits per payload bit, against repetition-3's 2.000.

For context, from Part 1 (not part of this plan): the quantum [[144,12,12]] code's 12-bit failure at γ = 0.12 is 1.56e-03 [1.48e-03, 1.64e-03], at 11 extra qubits per payload bit. All three rate-1/3 polar codes have lower group failure at that point, at about 2 extra bits per payload bit.

## Publication preparation (7 Dec 2026, D91)
**Audit (read-only).**
- No secrets in the tree or history.
- No tracked file over 10 MB.
- 11 tracked PNGs show dataset images.
- 13 `test_predictions.csv` files: 11 in full runs and 2 in smoke-run folders. The audit report said 12, which was a miscount.
- Private notes are in the handoff document and in this log.

**Preparation commits** (two, not three as the report said): c5c74b3 and 96a7c10.
- c5c74b3: README, .gitignore, environment files, regeneration script, CITATION.cff.
- 96a7c10: tests/conftest.py, which skips dataset tests when a dataset is absent.

**D91 commit:**
- LICENSE (MIT) and `scripts/make_public_snapshot.sh`;
- wording changes to the variance-baseline rule (no number changed);
- `QMIT_AER_PYTHON` for the Aer interpreter;
- tests/conftest.py no longer imports qmit.utils, which needs torch, so the Aer tests run in the qmit-aer environment (9 pass);
- README: order of work, RSNA link, paper items, and the checks that fail with retrained models.

## Publication fixes (7 Dec 2026, D92)
- The MIT LICENSE (D91) is removed: licence to be decided.
- The README now notes the private log.
- D91 is reworded.
- `test_predictions.csv` is ignored for new runs.
- BCH proof: a run under 100,000 trials prints that it is a smoke run and writes a separate `_smoke` JSON. Before this fix, the smoke run in the snapshot clone (n = 2000) overwrote the clone's copy of bch_shortcut_proof.json; the copy in this repository was never touched.
- Snapshot rebuilt with the author's address.

## Licence restored (7 Dec 2026, D93)
- The MIT LICENSE is restored, the same text as in D91. The README says MIT licence. The snapshot is rebuilt.

## Open questions
- Classical comparison (Parts 1–2): for classical bits read in the X basis, classical repetition beats the [[144,12,12]] code at equal or lower qubit cost, at code level and image level (validation). Decide how the paper frames the quantum code. Paper not edited.
- Aer check 3: the twirl is exact for transversal X readout with noiseless syndromes (real vs twirled gap 0 on small codes, with a general reason). Decide whether and how the paper states this; the brief's wording treats the twirl as an approximation. Paper not edited.
- RSNA test run: the fixed map beats Grad-CAM at the primary point for both evaluators, in AP and in PA, and at every rho = 0.25 and 0.5 point; Grad-CAM wins only at rho = 0.1. Together with BRISC (DenseNet) and PneumoniaMNIST (EfficientNet), decide how the paper states what the image-specific map adds over a fixed map.
- **Future work, not to be run (Firdous, 1 Dec 2026):** a combined map (per-image map plus the fixed map). Reason: on BRISC segmentation the per-image map wins at rho = 0.1 but loses at rho = 0.25, because unprotected background blocks create false tumour pixels; a combination might get both effects. Not tested.
- Full run: the checksum variant helps on BRISC with DenseNet but hurts on PneumoniaMNIST. Decide how the paper states D48 (main pipeline unchanged; the run plan fixed it).
- Full run: on BRISC with DenseNet, Grad-CAM's margin over the fixed map is small (+0.014) and reverses at ρ = 0.5; on PneumoniaMNIST with EfficientNet it does not hold. Decide how the paper states what the image-specific map adds.
- Resolved 30 Nov 2026: main selection rule = weight rule (D47); checksum = negative finding (D48).
- Phase 4 pilot: the fixed-map control reaches most of Grad-CAM's gain; decide how the paper states what is image-specific.
- Resolved 30 Nov 2026: Phase 4 adds a checksum + interpolation variant (D29), gamma 0.005 and 0.01 (D30) and the intact / concealed / silent block shares (D31).
- Resolved 30 Nov 2026: Table 7 recomputed with the new cost and the gain-per-qubit rule; the paper's Section 6.3 numbers change (see the Table 7 results entry). The paper text has not been edited.
- PneumoniaMNIST saliency has no ground truth. The hit-rate check waits for VinDr-CXR access.
- BRISC 3-class: both models meet the "context-reliant" rule (tumour erasure changes < 50% of predictions), almost entirely because pituitary and glioma predictions survive erasure. Decide how this is stated in the paper and whether it changes the use of BRISC in E1–E7.
- PneumoniaMNIST: test specificity (about 0.83) is much lower than validation performance (val AUC 0.999). The official test set seems to come from a different mix than train/val. The models were selected on val only and the test set was not used for tuning.
- JPEG-75 alone lowers specificity (sender 0.838 -> 0.726) and changes 26 sender / 16 evaluator test labels. Decide whether the paper's "clean" reference is JPEG-75, and whether the evaluator should be fine-tuned on JPEG-75 images.
- RSNA sender is context-reliant by the fixed rule (box erase changes 30% of its predictions); the evaluator is not (62%). Decide whether this matters for the sender's role, since the sender only ranks blocks.
- Stage 7: Grad-CAM (sender) beats the expert region on agreement. Sender and evaluator are separate models with different seeds and architectures, but trained on the same data, so they may rely on the same context. Decide how to present this (it can look circular to a reviewer).
- Stage 7b: with EfficientNet-B0, PneumoniaMNIST fails the go/no-go conditions (gains too small at γ ≤ 0.02). The rule still gives GO (RSNA + BRISC). Decide whether PneumoniaMNIST stays in the paper's main results.
- Stage 7b: on RSNA lesion subsets, class-balanced agreement is unstable because few opacity images have a 'no opacity' reference label. Decide whether the paper uses the opacity call rate there.
- The handoff document still says BRISC is not downloaded; it is (datasets/brisc2025/brisc2025). Not edited.
