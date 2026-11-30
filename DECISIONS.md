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
