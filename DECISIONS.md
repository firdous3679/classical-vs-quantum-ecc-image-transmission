# Decisions

One line per modelling or setup choice that the brief (30 Nov 2026) did not fix, or where an earlier rule and the brief differ.
Each entry: the decision, then one sentence on why. Earlier decisions (Stages 0–7b) are in IMPLEMENTATION_LOG.md.

## Set by Firdous on 30 Nov 2026 (answer to the conflict question)

- **D1. Extend the existing project; do not start from scratch.** The folder already holds the cleaned data layer, trained models and 36 commits of logged work, and the earlier results stay untouched.
- **D2. From the brief:** the [[144,12,12]] bivariate bicycle code, the BP+OSD decoder, rate 1/12, cost c_i = 144·ceil(B_i/12) − B_i, and greedy selection by gain per qubit g_i / c_i. These replace the ideal code and c_i = B_i used in the earlier pilots.
- **D3. Codec: keep the existing Pillow baseline JPEG-75 with a restart marker after every 8x8 block** and our own parser and Huffman decoder (`qmit.jpegblocks`); no new codec. A restart marker resets the DC prediction, so each block is coded on its own and an error stays inside its block, which is what the brief asks for.
- **D4. Concealment: edge interpolation is the main rule; neighbour mean stays as an option** (`qmit.conceal`, rule "interp" or "mean"). This keeps logged decision 13.
- **D5. Headline metric: class-balanced diagnosis agreement, per-class agreement and the flat-image floor; plain agreement with McNemar's test is a secondary result.** This keeps logged decision 11 and adds what the brief asks for.
- **D6. The earlier pilots (Stage 5, 7 and 7b: ideal code, c_i = B_i) are superseded** and will be rerun with the new cost once the code and decoder exist. They are marked as superseded in IMPLEMENTATION_LOG.md.

## Setup choices (Phase 0)

- **D7. Python environment: the existing conda env `qmit` (Python 3.11.18), not a new venv.** All earlier results were produced in it; `requirements.txt` lists the direct dependencies with exact versions and `requirements-lock.txt` is the full freeze.
- **D8. The legacy `bposd` package is not installed.** `ldpc` 2.x already contains `BpOsdDecoder`, and the old `bposd` package needs `ldpc` 0.x, which would conflict.
- **D9. Decoder class and argument names come from the installed `ldpc` 2.4.1 docstring:** `ldpc.BpOsdDecoder(pcm, error_rate, max_iter, bp_method, ms_scaling_factor, schedule, osd_method, osd_order)`; the brief's "min-sum" is `bp_method="minimum_sum"` and "combination sweep" is `osd_method="OSD_CS"`. These are the library's own names, so the settings in PARAMETERS.md map one-to-one onto code.

## Carried over from earlier stages (they apply to this brief too)

- **D10. PneumoniaMNIST splits: the official train/val/test splits, with 10 train rows removed; final training set 4,698 images (1,214 normal, 3,484 pneumonia).** Eight distinct pictures appear in both the official train and val splits (byte-identical pixels); six of them occur once in train and two occur twice, so removing every train copy removes 10 rows (4,708 − 10 = 4,698). This prevents train/val leakage; val (524) and test (624) are unchanged, and Firdous confirmed on 30 Nov 2026 to keep it.
- **D11. Models: reuse the existing PneumoniaMNIST sender (ResNet-18, block-aligned stem, seed 0) and evaluator (DenseNet-121, seed 1), both fine-tuned on JPEG-75 images.** They were trained under the same rules the brief sets (separate seeds, evaluator never builds maps), and the block-aligned stem gives one Grad-CAM cell per 8x8 block.
- **D12. The clean reference image is the error-free JPEG-75 decode.** This was fixed in Stage 2 and matches the brief.

## Phase 1 (code and decoder)

- **D13. Logical operators: Lx and Lz are chosen by a fixed, deterministic procedure (greedy bases modulo the stabilisers, then paired so that Lx Lzᵀ = I).** Any 12 independent X logicals define valid data bits; pairing them with Lz makes "bit j" and the X-type failure check unambiguous.
- **D14. The same Pauli samples feed the Z-type (data) and X-type (completeness) decoding.** This keeps the correlation of Y errors, which count as both types.
- **D15. Pool size: 1,000,000 codewords per (gamma, lambda), not the brief's starting 200,000.** Measured decoding cost is at most 0.3 ms per codeword, and five times more shots gives a five times lower bound when no failure is seen.
- **D16. Decoder settings chosen by a rule fixed before the sensitivity check: min-sum BP, scaling factor 0.9, 1,000 iterations, serial schedule, OSD_CS order 10.** Each change lowered P_L at both test points by at least 10% with p < 0.05, and the combination cut P_L about 9-fold at gamma = 0.08 and 2.6-fold at 0.12 on the same samples.
- **D17. Confidence intervals for P_L: exact Clopper–Pearson 95%; with zero failures, a one-sided 95% upper bound 1 − 0.05^(1/N).** Exact intervals stay valid for the very small counts expected at low gamma.
- **D18. Fixed seeds: pools default_rng([2026, round(1000·gamma), round(1000·lambda)]); sensitivity check default_rng([2027, round(1000·gamma), 0]); errors sampled in chunks of 100,000.** A pool can then be rebuilt exactly and on its own.

## Table 7 with the new cost (30 Nov 2026)

- **D19. Table 7 uses the gain-per-qubit rule (Firdous), with the weight-only rule as a comparison; main table at gamma = 0.04 and 0.12, all six gamma in a supplementary file.** It is the rule the transmission experiments use.
- **D20. In the gain rule, P_L is the Phase 1 point estimate at each gamma, and P_L = 0 at gamma = 0.02 (no failure in 1,000,000 codewords).** Using the one-sided upper bound (3.0e-6) instead would give eps_p at most 6.9e-5 for any block, against eps_u of at least 0.044 (shortest block, 9 bits), so it could barely move the ranking (checked on all BRISC and RSNA test blocks).
- **D21. The greedy walk skips a block that does not fit and keeps going, as in Stage 5.** "Until the budget is used" in the brief does not say what to do with a block that is too big, and skipping keeps the budget usable and the rule unchanged from earlier tables.
- **D22. The old table is kept, renamed `results/final/capture_budget_SUPERSEDED_cost_Bi.{md,json}` and stamped SUPERSEDED; RSNA section 4b gets a SUPERSEDED note.** Firdous asked to keep the old file, and the script that makes it still checks it against Stage 5 / 6b.

## Instructions for later phases (Firdous, 30 Nov 2026)

- **D23. The Phase 4 pilot runs every importance source (Grad-CAM, variance, random, lesion only, plus the shuffle baseline of D24) under both selection rules, gain per qubit and weight ranking, and reports diagnosis agreement for every source × rule pair.** Firdous chooses the paper's main rule from those pilot results, not from Table 7; until then Section 6.3 of the paper is not edited.
- **D24. Two random baselines, both reported.**
  - "random" = each block gets a uniform random weight u_i (seed 1), which then goes through the same rule as every other source. Under the weight rule this ranks the blocks in a uniformly random order; under the gain rule the score is u_i(eps_u_i − eps_p_i)/c_i, which depends on gamma (it favours short, cheap blocks at high gamma). That is why BRISC random capture under the gain rule fell from 0.093 (gamma 0.04) to 0.056 (gamma 0.12).
  - "shuffle" = the true random baseline: the blocks of each image are put in a uniformly random order (the order of the same seed-1 numbers, largest first) and protected in that order, skipping a block that does not fit (D21), until the budget is used. It uses the new cost but no weight, no gamma and no rule, so it does not depend on noise; by construction it selects exactly what "random" selects under the weight rule.
  - Table 7 shows both: "random" (weights through each rule) and "shuffle" (the noise-free baseline, the one to compare against).

## Phase 2 (image pipeline)

- **D25. The decoder's inverse DCT is libjpeg-turbo's integer "islow" IDCT, emulated exactly as built into this Pillow (arm64): dequantised values, sums before each multiplication and pass-1 results wrap at 16 bits; final values are clamped.** With it, every error-free test image decodes to exactly Pillow's pixels (the brief's test), and of 96,469 corrupted blocks it accepts, 1 differs from Pillow (an all-noise block); the earlier floating-point IDCT differed from Pillow on every image by up to 1 grey level, and the portable C version of islow differs on 244 corrupted blocks. Both stay available as options ("float", "islow_c").
- **D26. Side channel per image: the protection mask (1 bit per block) and an 11-bit length field per block, 768 bits for a 64-block image; the JPEG header is not sent.** 11 bits cover the largest block these Huffman tables can produce (1,684 bits), so the field never overflows; quality 75, the standard tables and the image size are agreed in advance, so the header carries no new information.
- **D27. A protected block takes m_i = ceil(B_i/12) codewords drawn uniformly with replacement from the 1,000,000-codeword pool for that (gamma, lambda); bit j of codeword g flips block bit 12g + j; flips on padding bits are dropped.** The channel does not depend on the image (brief), so drawing from a large simulated pool is equivalent to simulating the code for every block, and much faster.
- **D28. Detection stays syntax-only (D4): a block is concealed only if it fails to decode.** Measured in Phase 2: without protection this catches 19–28% of corrupted blocks; the rest decode with wrong pixels and are kept. This is reported, not changed, because Firdous fixed the main pipeline (decision 13 and D4).

## Instructions for the Phase 4 pilot (Firdous, 30 Nov 2026)

- **D29. Add a checksum + edge-interpolation variant as an extra comparison; the no-checksum pipeline stays the main one until Firdous has seen the results.** The checksum bits travel on the quantum channel with their block (not on the side channel), so they can be damaged too, and they are counted in the qubit cost. Report the false-alarm rate (block payload intact but checksum damaged, so a good block is concealed) and the missed-damage rate (payload damaged but checksum still matches). The exact checksum (a real CRC computed on the bits, so both rates are measured, not assumed) and the cost accounting are fixed in the Phase 4 rules before running.
- **D30. The pilot noise levels include gamma = 0.005 and 0.01, each with its own 1,000,000-codeword pool** (built with the Phase 1 seeds rule and decoder settings).
- **D31. For every scheme, report the share of blocks that reach the classifier intact, concealed (lost and filled in) and silently wrong (damaged but decoded), next to the agreement numbers.**

## Phase 3 (classifiers and importance maps)

- **D32. Grad-CAM targets the sender's predicted class**, read from layer4 (one cell per 8x8 block), upsampled bilinearly and divided by its maximum (as in Stage 4). The sender does not know the true label at transmission time; the predicted class is what it can explain.
- **D33. Phase 3 evaluates both models, and builds the maps, on test images passed through the Phase 2 codec with no noise.** These are exactly Pillow's JPEG-75 images (checked), so the Stage 2 results and Stage 4 weights are reproduced exactly; the new file `outputs/importance/pneumoniamnist_phase3.npz` (Grad-CAM mean and max, variance, random seed 1) is the input to Phase 4.
- **D34. The random source stores one uniform weight per block (seed 1, array 624 x 8 x 8).** It is the same rule as in Table 7 (D24), so "random" and "shuffle" in Phase 4 use these numbers.

## Phase 4 pilot (Firdous, 30 Nov 2026, and settings fixed before running)

- **D35. The pilot uses 50 validation images (25 normal, 25 pneumonia by ground truth, drawn with seed 0), not test images (Firdous).** The test set stays untouched until the full experiments. Note: validation images were used to choose each model's best epoch (Stage 2); nothing else is tuned on them.
- **D36. Fixed-map control (Firdous): the sender's Grad-CAM averaged over all 4,698 training images (noise-free JPEG-75 decode, predicted class, each map scaled to [0, 1] before averaging), turned into 8x8 block weights and used unchanged for every image, under both selection rules.** If Grad-CAM only beats variance because of where lungs usually are, this control will do as well.
- **D37. Decision rules a, b, c (Firdous) are written in IMPLEMENTATION_LOG.md before running, with the exact pass/fail tests.**
- **D38. Grad-CAM map resolution before upsampling: 8x8 for a 64x64 image (layer4 output 512 x 8 x 8, measured), i.e. one cell per 8x8 block.** The block-aligned sender stem (stride-1 first conv, no max-pool) was chosen for exactly this.
- **D39. Every table shows agreement on normal and on pneumonia images separately (by ground truth, Firdous), next to the class-balanced agreement (by reference label, decision 11).**
- **D40. Checksum variant (D29) specifics:** CRC-16/CCITT-FALSE (polynomial 0x1021, initial value 0xFFFF, no reflection, no final XOR) over the block's payload bits; its 16 bits travel on the quantum channel right after the payload. A block is concealed if it fails to decode or its CRC does not match. Every block carries B_i + 16 qubits; protecting it costs c'_i = 144·ceil((B_i+16)/12) − (B_i+16). To keep the total qubit count equal to the main pipeline at the same rho, its protection budget is rho·Σc_i − 16·64 (the checksum qubits are paid out of the budget). In the gain rule, eps_u uses B_i + 16 bits and eps_p uses ceil((B_i+16)/12) codewords.
- **D41. Common random numbers:** for each (image, gamma, run) one random draw gives every block its unprotected bit flips and its codeword draws from the pool; every scheme, rho and pipeline uses the same draw, so they differ only in which blocks they protect. Seed default_rng([2029, validation index, round(10000·gamma), run]).
- **D42. Pilot grid:** gamma = 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12 (lambda 0); rho = 0.25, 0.5; 20 runs. Schemes at each rho: shuffle; Grad-CAM, variance, random and fixed map, each under the gain rule and the weight rule. References: no protection, and full protection (every block, rho = 1). Pipelines: main (syntax-only detection, edge interpolation) and checksum (D40, edge interpolation).
- **D43. Lesion-only is not run: PneumoniaMNIST has no lesion annotation.** It returns when BRISC or RSNA enter the experiments.
- **D44. Metrics:** headline class-balanced agreement with 95% CIs (2000 bootstrap resamples of images, seed 12345, the same resamples for every scheme, so differences are paired); agreement on normal and pneumonia images (D39); plain agreement with McNemar's exact test for Grad-CAM vs variance (pairs = image x run; runs of one image are not independent, so this test is secondary); AUC on received images against ground truth (per run, averaged); flat-image floor; PSNR (median over images, MSE averaged over runs) and SSIM (mean) against the original and against the clean JPEG decode; shares of blocks intact / concealed / silently wrong (D31); for the checksum pipeline, false-alarm and missed-damage rates.
- **D45. Top-K by w_i (brief) is implemented and tested (protect the highest-weight blocks until the next one does not fit, then stop) but not run in the pilot, which uses the two rules of D23.**
- **D46. P_L at gamma = 0.005 and 0.01 comes from their own 1,000,000-codeword pools (D30), built with the Phase 1 decoder settings and seed rule; pool files are named with three decimals (`pool_g0.005_l0.000.npz`) so 0.005 and 0.01 cannot collide.**

## After the Phase 4 pilot (Firdous, 30 Nov 2026)

- **D47. The paper's main selection rule is the weight rule (rank blocks by w_i, new cost c_i, greedy with skipping); gain per qubit is kept as a comparison.** In the pilot the two were statistically the same for Grad-CAM, and the weight rule is simpler.
- **D48. No-checksum (syntax-only detection + edge interpolation) stays the main pipeline; the checksum variant is reported as a negative finding.** In the pilot it removed every silent block but concealed so many blocks, good ones included (false alarms 3–39%), that agreement fell at every gamma from 0.04.
- **D49. Full experiments approved (Firdous, 30 Nov 2026) with both extras: lesion-only on BRISC as an upper-bound reference, and the checksum variant (6 settings at rho = 0.25) on both test sets.** Configuration, run rules and BRISC check tests are frozen in IMPLEMENTATION_LOG.md ("Full experiments — approved and frozen").
- **D50. McNemar's test uses one outcome per image: the image agrees if it agrees in at least 11 of its 20 runs (Firdous).** Runs of one image share the image, so they are not independent.

- **D51. Paper numbers and naming (Firdous, 1 Dec 2026).** (a) The BRISC scheme that protects tumour-mask blocks first ("lesion-only upper bound" in the plan, `lesion` in setting names and saved files) is shown as the **expert-region reference** in every table and figure; it is below Grad-CAM in the results, so "upper bound" would be wrong. Setting names inside saved files and `*_summary.json` keep `lesion` so they still match the run. The BRISC check record (`brisc3_val_check.md`, test C8) keeps its wording because it records a test fixed before the run. (b) `results/full/paper_numbers.md` labels each number: *primary* = the primary analysis fixed before any test run (DenseNet-121, gamma 0.12, rho 0.25, weight rule, Grad-CAM vs variance, shuffle, fixed map); *secondary* = listed in the plan before the run (includes the second evaluator, the gain rule, the checksum variant and the expert-region reference); *exploratory* = defined after the results were seen (win counts, and the BRISC-specific gain-vs-weight request). A label follows when the analysis was fixed, not how the result came out. (c) Weight rule, no-checksum pipeline and DenseNet-121 stay the main choices even where another option scored higher.
- **D52. Experiment A uses the BRISC 3-class split and its expert masks; epochs are selected on validation images minus the 30 pilot images.** Same membership as every earlier BRISC result, so the test set stays untouched, and the pilot images do not steer model selection.
- **D53. Experiment A sender = small U-Net from scratch (16-256 channels, seed 0); evaluator = FPN decoder on an ImageNet EfficientNet-B0 encoder (seed 1).** Different architectures and seeds as asked; the EfficientNet weights are already cached, so nothing is downloaded.
- **D54. Both segmentation models: BCE + soft-Dice loss, JPEG-75 inputs, the classifiers' augmentation (rotation 10°, shift 5%, left-right flip, applied identically to the mask), best epoch by Dice against the expert mask.** Matches how the classifiers were trained; Dice is the task metric.
- **D55. Headline metric for A = Dice between the evaluator's masks on the received and the error-free image; Dice against the expert mask is secondary. Empty vs empty counts as 1.** Mirrors the classification headline (agreement with the evaluator's own clean answer).
- **D56. Damage-sensitivity map: 8 draws per block at p_ref = p_u(0.12) = 0.0310, damage confined to that block, main-pipeline decode, total-variation change of the sender's softmax, mean over draws.** One fixed reference rate as asked; at this rate almost every draw damages the block; total variation captures any change in the output, not only the top class.
- **D57. Experiment B images: PneumoniaMNIST = the 50 Phase 4 pilot images; BRISC = 17 / 17 / 16 validation images per class, seed 0.** Same design as Phase 4; 50 does not divide by 3.
- **D58. Experiment B fixed map = the saved training-set mean Grad-CAM (as in the full run); decision on DenseNet-121, EfficientNet-B0 reported.** Keeps the fixed map identical to the one the paper reports.
