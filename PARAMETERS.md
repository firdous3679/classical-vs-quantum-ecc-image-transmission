# Parameters

Every setting a reviewer could ask for. Kept up to date at each phase.
Status tags: **[fixed]** in use and logged; **[planned]** set by the brief, not yet run; **[Phase n]** decided in that phase.

## Hardware and software [fixed]

| Item | Value |
|---|---|
| Machine | Apple M4 Max, 36 GiB memory (38,654,705,664 bytes), macOS 15.5 |
| Training device | PyTorch MPS (Apple GPU); CPU fallback |
| Python | 3.11.18 (conda env `qmit`) |
| numpy / scipy | 2.4.6 / 1.17.1 |
| torch / torchvision | 2.15.0 / 0.29.2 |
| scikit-learn / scikit-image | 1.9.1 / 0.26.0 |
| ldpc (BP+OSD decoder) | 2.4.1 |
| Pillow (JPEG encoder) | 13.0.0 |
| matplotlib / pandas / PyYAML / pytest | 3.11.2 / 3.1.1 / 6.0.4 / 9.2.0 |
| Full freeze | `requirements-lock.txt`; direct dependencies: `requirements.txt` |

## Random seeds [fixed unless tagged]

| Use | Seed |
|---|---|
| Sender training (ResNet-18) | 0 |
| Evaluator training (DenseNet-121) | 1 |
| Tie-break between equal block weights | 0 |
| Random importance source | 1 |
| Bootstrap confidence intervals (2000 resamples) | 12345 |
| Codeword pools | default_rng([2026, round(1000·gamma), round(1000·lambda)]), errors drawn in chunks of 100,000 |
| Decoder sensitivity check | default_rng([2027, round(1000·gamma), 0]) |
| Phase 2 channel summary | default_rng([2028, round(1000·gamma), image, run, full]); corruption check default_rng(11) |
| Channel runs on images | [Phase 4] |
| Pilot image sample | [Phase 4] |

## Data [fixed]

PneumoniaMNIST, `datasets/pneumoniamnist/pneumoniamnist_64.npz` (64x64, greyscale). 0 = normal, 1 = pneumonia.

Why 10 train rows for 8 pictures: 8 distinct pictures (byte-identical pixels) are in both the official train and val splits; 6 occur once in train and 2 occur twice, so 10 train rows are removed. Val and test are the official splits, unchanged. Checked with sha256 of the pixel arrays (`qmit.data.pneumonia.load_pneumonia`).

| Split | Images | Normal | Pneumonia |
|---|---|---|---|
| train | 4,698 (official 4,708 minus 10 rows; D10) | 1,214 | 3,484 |
| val | 524 (official) | 135 | 389 |
| test | 624 (official) | 234 | 390 |

## Classifiers [fixed]

Both: ImageNet weights, first conv summed to 1 channel, input scaled to [0, 1] and standardised with mean 0.449, std 0.226; AdamW, weight decay 1e-4, batch 64; inverse-frequency class weights; augmentation rotation ±10°, shift ±5%, no flip; best epoch chosen on validation AUC.

| | Sender | Evaluator |
|---|---|---|
| Architecture | ResNet-18, conv1 stride 1, no max-pool (layer4 grid = 8x8 = one cell per block) | DenseNet-121 (standard) |
| Seed | 0 | 1 |
| Stage 2 training (original images) | 30 epochs, lr 1e-3, 1 warm-up epoch then cosine | same |
| JPEG-75 fine-tuning | 10 epochs, lr 1e-4, no warm-up, cosine; best epoch 2 (val AUC 0.998) | same; best epoch 2 (val AUC 0.998) |
| Run name | `pn_sender_resnet18_jpeg75` | `pn_evaluator_densenet121_jpeg75` |
| Role | Grad-CAM importance maps (sender only) | diagnosis agreement only; never builds a map |

Grad-CAM: predicted class, layer4 (map resolution before upsampling **8x8** for a 64x64 image, measured: layer4 output 512 x 8 x 8; D38), bilinear upsampling to 64x64, divided by its maximum (D32). Block weight w_i = mean of the map over block i (max kept as an option). Variance: pixel variance of each block, divided by the image's largest block variance (mean = max per block). Random: uniform weights, seed 1, one per block (D34). Maps built on the noise-free Phase 2 decode of the test images (D33); file `outputs/importance/pneumoniamnist_phase3.npz`.

Clean test results on JPEG-75 decoded test images (624; `results/phase3/summary.md`):

| | Accuracy | AUC | Sensitivity (pneumonia) | Specificity (normal) |
|---|---|---|---|---|
| Sender | 0.939 [0.920, 0.957] | 0.986 [0.976, 0.993] | 0.985 [0.971, 0.995] | 0.863 [0.817, 0.908] |
| Evaluator | 0.944 [0.926, 0.962] | 0.990 [0.984, 0.995] | 0.992 [0.983, 1.000] | 0.863 [0.818, 0.909] |

## Image codec [fixed]

| Item | Value |
|---|---|
| Encoder | Pillow baseline JPEG, greyscale, quality 75, standard luminance quantisation and Huffman tables |
| Block isolation | restart marker after every 8x8 block (`restart_marker_blocks=1`), so DC prediction restarts in every block |
| Decoder | own parser and Huffman decoder (`qmit.jpegblocks`); IDCT = libjpeg-turbo integer islow as in this Pillow (arm64), D25; error-free decode equals Pillow's pixels exactly (624 / 624 test images) |
| B_i | Huffman-coded bits of block i (DC + AC + end-of-block); excludes byte padding, byte stuffing and the 16-bit restart marker |
| Blocks per image | 64 (8x8 grid) |
| Detection of a lost block | syntax only: a block is lost if it fails to decode |
| Concealment | edge interpolation (main, D4); neighbour mean (option) |
| Side channel (error-free, counted as overhead) | selection mask 64 bits + block lengths 64 × 11 bits = 768 bits per image (mean 14.2% of payload); JPEG header not sent (D26) |
| B_i on PneumoniaMNIST test (64 blocks/image) | median 87, mean 86.8, range 16–195 bits; Σ B_i per image mean 5,557 |
| Protected block transport | m_i = ceil(B_i/12) codewords drawn uniformly with replacement from the Phase 1 pool; bit j of codeword g → block bit 12g + j; padding flips dropped (D27) |
| Unprotected block transport | each bit flips independently with p_u |

## Quantum code [fixed, Phase 1]

| Item | Value |
|---|---|
| Code | bivariate bicycle [[144, 12, 12]] (Bravyi et al., Nature 627, 778, 2024); rate 1/12 |
| Construction | l = 12, m = 6; x = S_l ⊗ I_m, y = I_l ⊗ S_m; A = x³ + y + y²; B = y³ + x + x²; Hx = [A ∣ B], Hz = [Bᵀ ∣ Aᵀ] |
| Checked (Phase 0, numerically) | n = 144; Hx Hzᵀ = 0 mod 2; rank Hx = rank Hz = 66; k = 12; every check has weight 6 |
| Distance | 12 (from the literature, not computed) |
| Mapping | 12 bits per codeword (last group zero-padded); each bit in the Hadamard (X) basis of one logical qubit |
| Logical operators | Lx: basis of ker(Hz) modulo the X stabilisers; Lz: basis of ker(Hx) modulo the Z stabilisers; fixed greedy order, paired so Lx Lzᵀ = I (D13) |
| Codeword failure | any of the 12 logical bits flips (residual r with r·Lx_j = 1 for some j) |

## Channel [fixed, Phase 1]

Amplitude damping (gamma) plus phase damping (lambda), Pauli-twirled:
pX = pY = gamma/4; pZ = 1/2 − gamma/4 − (1/2)·sqrt((1−gamma)(1−lambda)).
Z-type error probability per qubit = pZ + pY. Unprotected bit flip p_u = (1/2)(1 − sqrt((1−gamma)(1−lambda))) = pZ + pY.
(Checked in Phase 0 by twirling the Kraus operators numerically: largest difference 6e−17.)

| Item | Value |
|---|---|
| gamma grid | 0.02, 0.04, 0.06, 0.08, 0.10, 0.12 |
| lambda | 0 |
| Syndrome | noiseless (assumption from the brief: all 144 qubits measured in the X basis) |
| Codeword pool | 1,000,000 codewords per (gamma, lambda) (D15); the same Pauli samples for Z- and X-type (D14) |
| Confidence interval for P_L | Clopper–Pearson 95%; zero failures: one-sided 95% upper bound 1 − 0.05^(1/N) (D17) |

## Decoder [fixed, Phase 1]

| Item | Starting value (brief) | Final |
|---|---|---|
| Class | `ldpc.BpOsdDecoder` (ldpc 2.4.1) | |
| BP method | `minimum_sum` | `minimum_sum` |
| Min-sum scaling factor | library default 1.0 (not set by the brief) | **0.9** (D16) |
| Schedule | `parallel` (library default) | **`serial`** (D16) |
| Max iterations | 100 | **1,000** (D16) |
| OSD method / order | `OSD_CS` / 10 | `OSD_CS` / 10 |
| Prior error rate given to the decoder | Z-type probability pZ + pY at each gamma | pZ + pY (Z-type); pX + pY (X-type) |
| How chosen | | rule fixed before running; `results/qldpc/decoder_sensitivity.md` (100,000 paired shots at gamma = 0.08 and 0.12) |

## Selection and budget [fixed, 30 Nov 2026]

| Item | Value |
|---|---|
| Cost of protecting block i | c_i = 144·ceil(B_i/12) − B_i extra qubits (`qmit.selection.qubit_cost`) |
| Budget | C(rho) = rho·Σ c_i |
| Corruption probabilities | eps_u_i = 1 − (1 − p_u)^B_i; eps_p_i = 1 − (1 − P_L)^m_i, m_i = ceil(B_i/12) |
| P_L used | Phase 1 point estimate at each gamma (lambda = 0): 0, 4.0e−6, 1.4e−5, 1.06e−4, 4.85e−4, 1.56e−3 for gamma 0.02…0.12 (D20) |
| Main rule | gain per qubit: rank by g_i/c_i, g_i = w_i(eps_u_i − eps_p_i) (D19) |
| Comparison rules | weight only (rank by w_i, same cost); top-K by w_i (brief) |
| Random baselines (D24) | "random": uniform weights u_i (seed 1) through each rule; "shuffle": blocks in the random order of u_i, protected until the budget is used, no rule, no gamma |
| Greedy walk | protect if it still fits, otherwise skip and keep walking (D21) |
| Ties | one generator, seed 0, per (gamma, rho, source, rule), shared over images in test order |
| Table 7 | rho = 0.1, 0.2, 0.3; main gamma 0.04 and 0.12; supplementary all six gamma; `scripts/final_capture_qubit.py` |

## Pilot [fixed and run, Phase 4]

| Item | Value |
|---|---|
| Images | 50 PneumoniaMNIST **validation** images, 25 normal + 25 pneumonia (seed 0); test set untouched (D35) |
| Noise | gamma 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12; lambda 0; P_L from 1,000,000-codeword pools (P_L = 0 at gamma ≤ 0.02) |
| Budgets | rho = 0.25, 0.5 of Σ c_i; none (rho 0) and full (rho 1) as references |
| Runs | 20 per (image, gamma), shared random numbers across schemes and pipelines: default_rng([2029, validation index, round(10000·gamma), run]) (D41) |
| Sources × rules | Grad-CAM, variance, random (seed 1), fixed map (training-set mean Grad-CAM, D36) × gain / weight; shuffle (rule-free) |
| Pipelines | main: syntax-only detection + edge interpolation; checksum: CRC-16/CCITT-FALSE on the quantum channel + edge interpolation (D40) |
| Checksum cost | 16 qubits per block paid from the protection budget (budget rho·Σc_i − 1,024); c'_i = 144·ceil((B_i+16)/12) − (B_i+16) |
| Grad-CAM map | 8x8 before upsampling (D38) |
| Metrics | D44; bootstrap 2000 resamples of images, seed 12345, paired across schemes |
| Decision rules | a, b, c in IMPLEMENTATION_LOG.md (Phase 4), fixed before running |

## Qiskit Aer cross-check [3 Dec 2026, separate task]

Code-level check only; no images, no test sets; the main simulation, pools and seeds are unchanged. Rules and tolerances fixed before running: IMPLEMENTATION_LOG.md ("Qiskit Aer cross-check"). Results: `results/aer_check.md`.

| Item | Value |
|---|---|
| Environment | separate conda env `qmit-aer` (the `qmit` env is untouched): Python 3.11.18, qiskit 2.6.3, qiskit-aer 0.18.4, ldpc 2.4.1, numpy 2.4.6, scipy 1.17.1, pytest 9.2.0 |
| Script / tests | `scripts/aer_check.py` (run with `PYTHONPATH=src`); `tests/test_aer_check.py` (skipped without qiskit-aer) |
| Seeds (new) | check 1: 4101; check 2: 4102; check 4: 4104; check 3 exact. Aer `seed_simulator = SeedSequence([seed, i, j, ...]).generate_state(1)[0]`; messages `default_rng([seed, ...])` |
| gamma grid | 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12 |
| Check 1 | 1 qubit, H\|b> (b = 0, 1), `amplitude_damping_error(gamma)` then `phase_damping_error(lambda)` (Kraus, not twirled), H, measure; lambda = 0 and 0.05; exact `density_matrix` + `save_probabilities`; sampled `statevector` (trajectories), 100,000 shots per point |
| Check 2 | [[144,12,12]]; \|+>^144, Z on m·Lz (random 12-bit m per run), `pauli_error` (pX = pY = gamma/4, pZ formula), X measurement; `stabilizer` method; gamma 0.08 and 0.12; 1,000,000 shots each (100 runs × 10,000); decoder = Phase 1 final BP+OSD settings, prior pZ + pY; noiseless run 1,000 shots |
| Check 3 | Steane [[7,1,3]] and rotated surface [[9,1,3]]; exact logical \|+> and \|->; real `amplitude_damping_error` vs its twirl on every qubit, lambda = 0; `density_matrix` exact; minimum-weight decoder (full syndrome table, ties to the smallest error index); no sampling |
| Check 4 | readout flip q = 0.001, 0.005, 0.01 (`ReadoutError`, all qubits); code: `stabilizer`, 100,000 shots per (gamma, q), decoded twice (prior p_eff = p(1−q) + (1−p)q "told", prior p "not told"); unprotected bit: real channel + readout, `density_matrix`, 100,000 shots |
| Confidence intervals | Clopper–Pearson; Bonferroni where several points are tested at once (check 1: 32 points; check 2 per qubit: 288; check 4: 24) |
