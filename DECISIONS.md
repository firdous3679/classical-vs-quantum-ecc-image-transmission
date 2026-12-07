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
- **D59. Amendment to D56, made after the Experiment B smoke test (2 PneumoniaMNIST validation images, no scheme comparison seen) and before the pilot: the damage weight is the mean absolute change of the sender's logit margin (logit of its clean-image class minus the largest other logit), not the softmax total variation.** The sender's clean softmax is saturated (p >= 0.99999 on the smoke images), so single-block total-variation changes were about 1e-5, near float32 rounding, and the block ranking would mostly reflect rounding. The margin is the same output read before the softmax, so it does not saturate. The total-variation values are still saved. The decision rule is unchanged.
- **D60. D59 approved (Firdous, 1 Dec 2026); Experiments A and B reported as negative findings; the combined map is future work and is not run.**

## Qiskit Aer cross-check (3 Dec 2026, separate task; no images, no test sets)

- **D61. The Aer check runs in its own conda env `qmit-aer` (qiskit 2.6.3, qiskit-aer 0.18.4, ldpc 2.4.1, same numpy and scipy as `qmit`); `qmit` is not changed.** The script imports the code, logical operators, channel formulas and BP+OSD call from `src/qmit/qldpc.py`, so the decoder settings are the main simulation's by construction. It reads the pool P_L numbers from `results/qldpc/pl_curve*.json` and never opens the pool files. New seeds 4101, 4102, 4104.
- **D62. Check 2 uses the suggested circuit (\|+>^144, Z on m·Lz, Pauli noise, X measurement), after checking the argument (IMPLEMENTATION_LOG.md): the decoded message is m + Lx(e_z + guess) for this circuit and for a true codeword alike.** 1,000,000 shots per gamma instead of the minimum 100,000, so that the comparison with the 1,000,000-codeword pools has equal power (Aer needs about 2 minutes per million shots).
- **D63. Check 1's sampled run uses the `statevector` method, where Aer samples one Kraus operator per shot (quantum trajectories), not shots drawn from the density matrix.** This makes the sampled run an independent route to the same number.
- **D64. Check 3 codes: Steane [[7,1,3]] (suggested) and the distance-3 rotated surface code [[9,1,3]].** The surface code is a low-density, degenerate CSS code like the [[144,12,12]] code; with 9 qubits the exact density matrix is 512 × 512. No standard CSS code of 10–12 qubits with distance 3 adds anything here. The minimum-weight decoder is a full syndrome table with ties broken by the smallest error index (deterministic). Both logical \|+> and \|-> are reported, because amplitude damping is not symmetric.
- **D65. Check 4: each sample is decoded twice, once with the decoder told q (prior p(1−q) + (1−p)q) and once not told (prior pZ + pY).** Code-level numbers only; no images were sent with these settings. The unprotected-bit rate uses sampled shots, because `save_probabilities` is taken before measurement and so does not see readout error (corrected in the log before running).

## Quantum code vs classical codes at equal cost (4 Dec 2026, separate task; no test sets)

- **D66. Classical [144,12] comparison code = extended Golay [24,12,8] with each bit repeated 6 times ([144,12,48]), decoded by exact maximum likelihood over its 4,096 codewords.** A standard, fully specified code that can be decoded optimally; its failure rate is given as a union bound (checked against Monte Carlo at higher flip rates). Repetition 3, 5 and 12 are exact.
- **D67. Part 2 uses the earlier pilots' images and channel draws (PneumoniaMNIST seed rule 2029; BRISC and RSNA 2030); repetition copy 1 is the shared unprotected flip, copies 2–5 come from a new stream (seed 4202).** Schemes then differ only in what they protect, and the quantum schemes reproduce the earlier runs exactly.
- **D68. Selective repetition walks blocks by weight with skipping (the weight rule's greedy walk), budget b·Σ B_i extra qubits, block cost (n − 1)·B_i; shuffle uses the pilots' uniform numbers (seed 1).** Same selection rule as the quantum schemes, so only the protection method changes.
- **D69. Q1's "best selective quantum scheme" is chosen after the run (higher of fixed map / Grad-CAM at gamma 0.12, main evaluator), which favours the quantum side; both differences are reported.**

## Part 3: uniform and selective BCH codes (4 Dec 2026, separate task; validation images only; fixed BEFORE running)

- **D70. BCH codes (binary, primitive, narrow-sense, n = 255, GF(256) with alpha a root of x^8 + x^4 + x^3 + x^2 + 1): (255,131, t = 18), (255,115, t = 21), (255,163, t = 12).** Verified before use from the definition (generator = LCM of the minimal polynomials of alpha^1 … alpha^2t; degree n − k = 124, 140, 92; designed t = 16, 17, 18 all give k = 131, so its largest t is 18; t = 20, 21 give k = 115; t = 12 gives k = 163) and against published tables (Bose distances 37, 43, 25; Wambach 1993 lists these as the true minimum distances).
- **D71. Packing: the payload bits of the protected blocks are concatenated in raster block order into one stream, cut into groups of k bits; the last group is shortened (fewer information bits, the same n − k parity bits, the same t).** Extra qubits = (n − k)·ceil(L/k) for L protected payload bits; per payload bit = that / Σ B_i of the image. Uniform: L = Σ B_i. A codeword may span two blocks. Note, not changed: the quantum code is packed per block with zero padding (11.7–12.0 extra qubits per bit instead of 11.0).
- **D72. Systematic encoding; channel draws as in Part 2 (D67).** Each information bit uses the shared unprotected flip of that payload bit (copy 1 of the draw), so an unprotected bit and the same bit inside a BCH codeword see the same flip. Parity flips come from a new stream `default_rng([4203, dataset code, index, round(10000·gamma), run])`: an array of uniforms (ceil(Σ B_i/115) + 1 codewords × 140 parity positions); parity bit j of codeword c flips if U[c, j] < p_u. All BCH schemes share it.
- **D73. Decoder: syndromes, Berlekamp–Massey, Chien search (bounded distance, t). Written down before running: a group with at most t flips is corrected exactly. A group with more than t flips ends in one of two ways. (a) The decoder detects failure (locator degree ≠ number of distinct roots, or a located error in a shortened position): the receiver keeps the received information bits as they are, uncorrected; no concealment flag is used, so detection stays syntax-only as for every other scheme. (b) The decoder miscorrects to another codeword within distance t of the received word: its information bits are wrong and pass on silently.** Counts of (a) and (b) are recorded per scheme. Verified before running: on real encoded codewords, every random pattern of weight ≤ t is corrected (10,000 patterns per code, all weights 1 … t), and every decoder output is a codeword.
- **D74. Schemes (14), main pipeline:** references none and full quantum; quantum fixed map and Grad-CAM (weight rule) at rho 0.25; rep-3 uniform, rep-3 Grad-CAM at 1.0 and rep-3 fixed map at 1.0 (as in Part 2); BCH(255,131), BCH(255,115), BCH(255,163) uniform; BCH(255,131) selective by Grad-CAM, fixed map, variance and shuffle. Selective budget = the extra qubits uniform BCH(255,163) uses on the same image (about 0.56 per payload bit), so Q5 compares at equal cost per image. Selection: walk blocks by weight (ties random, seed 0 per setting, walked over the images in order; shuffle = the pilots' uniform numbers, seed 1), add a block if the protected bits stay ≤ L_max = 131·floor(budget/124), else skip it.
- **D75. Questions (gamma 0.12, main evaluator DenseNet-121; EfficientNet-B0 and all 8 gammas reported).** Paired 95% bootstrap intervals (2000 resamples, seed 12345, same resamples for both schemes); a scheme "beats" another only if the interval excludes 0. Q4: uniform BCH(255,131) − rep-3 Grad-CAM@1.0, and − rep-3 fixed map@1.0. Q5: uniform BCH(255,163) − each selective BCH(255,131) (4 differences); importance selection "still helps" if Grad-CAM and fixed map each beat variance and shuffle (4 differences).
- **D76. Reproduction check before reading the answers: none, full and quantum @0.25 must equal the earlier runs exactly (as in Part 2), and the three rep-3 schemes must equal the Part 2 output exactly (block counts and labels). If not, stop.** Images: the same validation samples as Part 2 (PneumoniaMNIST 50, BRISC 30, RSNA 40), 8 gammas, lambda 0, 20 runs. No test set; paper not edited.


## Test-set confirmation run of the classical comparison (Firdous, 5 Dec 2026; fixed BEFORE any test image is read)

Full plan: `results/classical_compare/TEST_PLAN.md`. Only planned test-set run for the comparison paper.

- **D77. Schemes (21, none added later):**
  - none and full (uniform quantum);
  - selective quantum Grad-CAM, fixed map, variance and shuffle at ρ = 0.25 (weight rule);
  - uniform rep-3 and rep-5;
  - uniform BCH(255,163), (255,131) and (255,115);
  - selective BCH(255,131) by Grad-CAM, fixed map, variance and shuffle, at the cost of uniform BCH(255,163) on each image;
  - selective rep-3 at 1.0 by Grad-CAM, fixed map, variance and shuffle;
  - selective rep-5 at 2.0 by Grad-CAM and fixed map.

  Pipeline as in Parts 2–3 (D67, D68, D70–D74): main pipeline, λ = 0, 8 gammas, 20 runs, both evaluators. Images: every test image (PneumoniaMNIST 624, BRISC 860, RSNA 4,496).
- **D78. None, full and the four selective quantum schemes reuse the stored test-set outputs (`outputs/full/<ds>_test.npz`); nothing is re-drawn.**
  - All schemes use the full-run test draws `default_rng([2030, dataset code, 1, index, round(10000·γ), run])`.
  - The six stored schemes are simulated again only for the reproduction check (D85). After the check passes, the analysis reads them from the stored file.
- **D79. Classical seeds = the Parts 2–3 rule unchanged:**
  - copy 1 and the BCH information bits use the shared unprotected flip;
  - repetition copies 2–5 use `[4202, code, index, round(10000·γ), run]`;
  - BCH parity uses `[4203, code, index, round(10000·γ), run]`.

  The split is not part of these seeds (as in Parts 2–3), so test image i shares the seed of validation image i. Validation and test results are never pooled, so this does not affect any test comparison.
- **D80. Masks are fixed by the Parts 2–3 rules over all test images in test order.**
  - Ties: seed 0 per setting.
  - Shuffle: the stored uniform numbers (seed 1).
  - Fixed map: the saved training-set mean Grad-CAM.

  Before simulating, the script asserts that the Grad-CAM and variance weights, the uniform numbers and the six quantum masks equal the stored ones.
- **D81. Primary analysis (γ = 0.12, DenseNet-121, class-balanced agreement, image value = mean of its 20 runs, paired bootstrap over images, 2000 resamples, seed 12345, percentile):**
  - H1: uniform BCH(255,131) − selective quantum Grad-CAM@0.25, supported if the 95% CI is above 0.
  - H2: uniform BCH(255,131) − uniform quantum, supported if the lower end is above −0.01.

  The main claim is confirmed only if H1 and H2 hold on all three datasets. All six intervals are reported whatever the outcome.
- **D82. Secondary (labelled secondary):**
  - S1: uniform comparator − each selective classical scheme. The comparator is BCH(255,163) for selective BCH, BCH(255,131) for selective rep-3@1.0, and rep-3 for selective rep-5@2.0. "No selective scheme clearly better than uniform" fails for a scheme whose CI lies entirely below 0.
  - S2: Grad-CAM and fixed map − variance and shuffle, for selective BCH and selective rep-3@1.0.
  - S3: BCH(255,163) − rep-3; rep-3 − selective quantum Grad-CAM@0.25 and fixed map@0.25.
  - S4: all of the above at 8 gammas and with EfficientNet-B0.
  - S5: RSNA AP and PA separately.
  - S6: McNemar exact test (one outcome per image, ≥ 11 of 20 runs agree) for H1 and H2.

  Anything defined after results are seen is labelled exploratory.
- **D83. Perfect scores:** for every scheme, the report gives:
  - the number of images whose majority label changed (fewer than 11 of 20 runs give the reference label);
  - the number of image-runs whose label changed;
  - the one-sided 95% Clopper–Pearson upper bound on the share of images with a changed majority label.
- **D84. Decoder shortcut (codewords with ≤ t flips are not decoded; zero residual flips) is proved on 100,000 random codewords per code, before the run:** half shortened, error weight uniform 0..t. `scripts/bch_shortcut_proof.py` checks that the full decoder on the received word returns the transmitted codeword with status ok or corrected, and that decoding the error alone gives the same estimate. Result: 0 mismatches for each of BCH(255,163), (255,131) and (255,115).
- **D85. Reproduction check before any new result is read:** none, full and the four selective quantum schemes must equal the stored test outputs exactly: block fates (intact, concealed, silent) identical, and maximum probability difference 0.0 for both evaluators. If not, stop and report without looking at the new results.
  - No re-runs after results are seen, except after a crash, which is logged with its reason.
  - Batches of 100 images are saved, so a crashed run resumes and gives the same file.
- **D86. Dry run before the test run:** 5 validation images per dataset (positions 0, ⌊n/5⌋, …, ⌊4n/5⌋ of the Part 2 sample), masks computed over the whole Part 2 sample, all 21 schemes, 8 gammas, 20 runs.
  - For BRISC and RSNA the draws equal Part 2's, so the dry run must reproduce the Part 2, Part 3 and full-run validation outputs for those images exactly.
  - Runtime estimate = dry-run seconds per image × test images. If it is above 12 hours, options are listed and Firdous chooses.
- **D87. Report extras:**
  - classifier performance on the reference test images: sender and both evaluators; accuracy, AUC, sensitivity, specificity; positive class pneumonia / opacity; BRISC macro one-vs-rest; bootstrap 2000, seed 12345;
  - how the validation samples were drawn;
  - what `tests/test_bch.py` checks;
  - two figures: agreement vs extra qubits per bit at γ = 0.12, and agreement vs γ for six schemes. Names are from the TEST_PLAN.md table, because no paper file is in this folder.
- **D88. Outcome (7 Dec 2026), recorded after the single analysis run; no rule was changed.**
  - All three reproduction checks passed (18 comparisons, exact).
  - At γ = 0.12 with DenseNet-121, H1 and H2 hold on all three datasets, so **the main claim is CONFIRMED** under the D77–D87 rule.
  - Uniform BCH(255,131) beats selective quantum Grad-CAM@0.25 by +0.121 / +0.564 / +0.282.
  - It is non-inferior to uniform quantum: +0.004 / +0.014 / +0.017, all CIs above 0.
  - The full intervals and all secondary analyses are in `results/classical_compare/test.md`.
- **D89. Figure styling and a derived listing (7 Dec 2026): no new analysis, no test image read.** Requested by Firdous after accepting 478989b. Both scripts read only `results/classical_compare/test.json`; test.md and test.json are not edited.
  - `scripts/cc_test_figures.py`: v2 figures (PNG and PDF) with readable labels. In the cost figure, colour = code and marker = uniform or importance source, replacing the text labels. In the gamma figure, selective quantum Grad-CAM and uniform quantum get distinct colours. Every plotted value and CI end is asserted equal to test.json before saving. The original figures are kept.
  - `scripts/cc_test_s1_exceptions.py` → `results/classical_compare/test_s1_exceptions.md`. It lists every S1 difference with CI entirely below 0 (8 of 800, all RSNA, EfficientNet-B0, fixed map) and every one whose CI includes 0 (8), over all gammas, both evaluators and the pooled, AP and PA groups. Values are copied, not recomputed.
- **D90. Rate-1/3 polar code vs three-fold repetition, codeword level (Firdous, 7 Dec 2026; fixed BEFORE running).** No images and no test set; existing result files are unchanged. Full plan: `results/classical_compare/POLAR_PLAN.md`.
  - **Channel:** BSC with p_u(γ) at λ = 0, at the eight γ values.
  - **Codes:** N = 64, 256 and 1024 with K = ⌊N/3⌋ = 21, 85 and 341. G_N = F^{⊗m} in natural order, non-systematic, frozen bits 0. Built with the BSC Bhattacharyya recursion at design p_d = p_u(0.12); one frozen set per N, used at all γ.
  - **Decoders:** SC, and SCL with L = 8 (LLR path metric, no CRC), both with the exact check-node update. A tie decides 0. Both decode the same received words.
  - **Baseline:** repetition-3 majority, exact. The 12-bit group failure is 1 − (1 − q)¹² with q = 3p² − 2p³.
  - **Metrics:**
    - BER, with a bootstrap over codewords (2000 resamples, seed 12345);
    - 12-bit group failure. Groups are consecutive payload bits within a codeword: ⌊K/12⌋ groups, with leftover bits excluded. The primary estimate takes one random complete group per codeword, giving independent trials and a Clopper–Pearson 95% interval; with zero failures, the one-sided bound 1 − 0.05^(1/n). The share of all groups is secondary;
    - codeword error rate.
  - **Sample:** n = 1,000,000 codewords per (N, γ), seed `[4401, N, round(10000·γ), chunk]`.
  - **Rule at each γ:** "polar better" if the upper end is below the repetition-3 value; "repetition better" if the lower end is above it; otherwise "no clear difference".
  - **Primary verdict:** at γ = 0.12, for each of the 6 (N, decoder) pairs. Other γ and BER are secondary.
  - Unit tests (`tests/test_polar.py`) must pass before the run.
  - Test dropped before the run: `test_scl8_never_worse_metric_than_sc_on_small_code` (SCL-8's decoded codeword never further from the received word than SC's) was dropped before the run. It is not guaranteed: SCL keeps only the 8 best partial paths at each information bit, so the SC path can be pruned. The surviving paths can then end with a worse final metric than the SC path would have had. The test passed on its 500 draws, but that was luck, not a property of the decoder.
- **D91. Publication (Firdous, 7 Dec 2026).** This repository, with its full history, stays private as the record; nothing is removed from it. The public release is a separate snapshot with no history, built by `scripts/make_public_snapshot.sh <commit>` into `../classical-vs-quantum-ecc-image-transmission`.
  - **Left out of the snapshot:**
    - an internal project note and IMPLEMENTATION_LOG.md;
    - the 11 figures that show dataset images;
    - every `results/runs/*/test_predictions.csv`;
    - every `results/runs/*_smoke/` folder;
    - `Research Papers/`, `.Rhistory`, and anything matched by `.gitignore`;
    - the snapshot script itself.
  - **Snapshot author:** the e-mail is a placeholder until Firdous gives the address; the machine-hostname address is never used.
  - **Licence:** MIT.
  - **Wording only, no number changed:** "first paper's rule" and "old paper's rule" are replaced by "variance baseline rule" in `src/qmit/importance/blocks.py`, `scripts/phase3_classifiers_importance.py` and `results/phase3/summary.md`. In blocks.py a third phrase, naming the source of the block-weight rule (mean of the map over the block), was removed rather than renamed, because that rule is not the variance baseline.
  - **Aer interpreter:** the path to the qmit-aer Python is now given by `QMIT_AER_PYTHON`, with a clear error when qiskit-aer is missing. The stored Aer result files are unchanged.
  - **README:** adds the order of work (plan and run commit hashes), the RSNA link from the paper's data statement, paper items mapped to commands, and the checks that fail with retrained models.
- **D92. Publication fixes (Firdous, 7 Dec 2026).** No number changed.
  - **Licence:** the MIT LICENSE added under D91 is removed. The licence is to be decided, and the README says so.
  - **README:** notes that many files refer to IMPLEMENTATION_LOG.md, which is kept with the private history, and that DECISIONS.md and the plan files carry the decisions and their order.
  - **D91 entry:** reworded to name no internal document.
  - **.gitignore:** now ignores `results/runs/*/test_predictions.csv` for future runs. Files already tracked stay tracked here.
  - **BCH proof:** with fewer than 100,000 trials per code, `scripts/bch_shortcut_proof.py` prints that the run is too small to be a pass/fail check and writes `bch_shortcut_proof_smoke.json`, so a short run no longer overwrites the stored result. The stored `bch_shortcut_proof.json` is unchanged.
  - **Snapshot author:** the given address, via SNAPSHOT_AUTHOR_EMAIL.
- **D93. Licence (Firdous, 7 Dec 2026).** The MIT LICENSE removed under D92 is restored, unchanged from D91 ("Copyright (c) 2026 Firdous Kausar"). The README states the MIT licence. No number changed.
