# Test-set confirmation run: quantum code vs classical codes (Parts 2 and 3 on the test sets)

Written 5 Dec 2026, **before any test image was read for this run** (Step 1 of Firdous's task). Decisions D77–D87 in
DECISIONS.md carry the same rules. Nothing in this plan changes after it is committed. This is the only planned
test-set run for the comparison paper.

Parts 2 and 3 used 50, 30 and 40 validation images, which is too few for the paper. This run repeats the comparison on
the full test sets: PneumoniaMNIST 624 images, BRISC 3-class 860, RSNA Pneumonia 4,496. The test sets are used once
(Step 3). Before that, a dry run on 5 validation images per dataset checks the pipeline and gives a runtime estimate
(Step 2).

Script: `scripts/classical_compare_test.py` (commands `simulate`, `check`, `summary`). It reuses
`scripts/full_run.py` (data loading, importance maps, quantum-code masks), `scripts/classical_compare_part2.py`
(repetition delivery, selective repetition masks) and `scripts/classical_compare_part3.py` (BCH masks and delivery),
unchanged. Outputs:
- `outputs/classical_compare/<dataset>_test_cc.npz`
- `results/classical_compare/test.md`, `test.json`, `test_reproduction_check.json`
- `figures/cc_test_agreement_vs_cost.png`, `figures/cc_test_agreement_vs_gamma.png`

## 1a. Schemes (21; none may be added later)

| # | Setting name | Name in tables and figures | Protection | Extra qubits |
|---|---|---|---|---|
| 1 | `none` | No protection | nothing | 0 |
| 2 | `full` | Uniform quantum | every block, [[144,12,12]] code | Σ c_i |
| 3 | `quantum/gradcam@0.25` | Selective quantum, Grad-CAM | weight rule, ρ = 0.25 | ≤ 0.25·Σ c_i |
| 4 | `quantum/fixedmap@0.25` | Selective quantum, fixed map | weight rule, ρ = 0.25 | ≤ 0.25·Σ c_i |
| 5 | `quantum/variance@0.25` | Selective quantum, variance | weight rule, ρ = 0.25 | ≤ 0.25·Σ c_i |
| 6 | `quantum/shuffle@0.25` | Selective quantum, shuffle | random order, ρ = 0.25 | ≤ 0.25·Σ c_i |
| 7 | `rep3/uniform` | Uniform rep-3 | every bit, 3 copies | 2·Σ B_i |
| 8 | `rep5/uniform` | Uniform rep-5 | every bit, 5 copies | 4·Σ B_i |
| 9 | `bch163/uniform` | Uniform BCH(255,163) | whole payload stream | 92·⌈Σ B_i/163⌉ |
| 10 | `bch131/uniform` | Uniform BCH(255,131) | whole payload stream | 124·⌈Σ B_i/131⌉ |
| 11 | `bch115/uniform` | Uniform BCH(255,115) | whole payload stream | 140·⌈Σ B_i/115⌉ |
| 12–15 | `bch131/{gradcam,fixedmap,variance,shuffle}@eq163` | Selective BCH(255,131), Grad-CAM / fixed map / variance / shuffle | budget = uniform BCH(255,163) cost of the same image | ≤ that budget |
| 16–19 | `rep3/{gradcam,fixedmap,variance,shuffle}@1.0` | Selective rep-3, Grad-CAM / fixed map / variance / shuffle | budget 1.0·Σ B_i | ≤ Σ B_i |
| 20–21 | `rep5/{gradcam,fixedmap}@2.0` | Selective rep-5, Grad-CAM / fixed map | budget 2.0·Σ B_i | ≤ 2·Σ B_i |

Here c_i = 144·⌈B_i/12⌉ − B_i is the quantum-code cost of block i and B_i its payload bits. Cost is reported as extra
qubits per payload bit, i.e. extra qubits / Σ B_i of the image (mean and range over images). The side channel (masks
and lengths) is the same for every scheme and is not counted, as in Parts 2 and 3.

The pipeline is the same as in Parts 2 and 3:
- per-block JPEG-75 with restart markers;
- syntax-only detection and edge-interpolation concealment (main pipeline);
- weight rule for the quantum masks (`full_run.compute_masks`);
- selective classical schemes walk blocks by weight, largest first, and skip a block that does not fit (D68, D74);
- the BCH packing and failure rule of D70–D76: one stream in raster block order, last codeword shortened, bounded-distance decoding; above t the received information bits are kept (detected failure) or the miscorrected bits pass silently;
- λ = 0; all 8 gammas (0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12); 20 runs per image;
- evaluators DenseNet-121 (main) and EfficientNet-B0 (second), each against its own label on the error-free JPEG-75 image.

**Selective quantum, none and full reuse the stored test-set outputs** (`outputs/full/<dataset>_test.npz`, settings
`main|none`, `main|full`, `main|gradcam/weight@0.25`, `main|fixedmap/weight@0.25`, `main|variance/weight@0.25`,
`main|shuffle@0.25`); nothing is re-drawn. The new run simulates these six again only for the reproduction check
(Step 3). After the check passes, the analysis reads these six schemes' probabilities and block counts from the
stored file.

## 1b. Seeds

- **Channel draws (all schemes): the earlier test-set runs' draws**, `default_rng([2030, dataset code, 1, image index,
  round(10000·γ), run])`. Dataset codes: PneumoniaMNIST 0, BRISC 1, RSNA 2. Split code 1 = test. These are the draws
  in `outputs/full/<dataset>_test.npz`. The unprotected flips and the quantum codeword-pool indices of a draw are shared
  by every scheme.
- **Classical schemes: the same rule as Parts 2 and 3 (D67, D72).**
  - Copy 1 of a repeated bit and every BCH information bit use the shared unprotected flip of that payload bit from the channel draw above.
  - Repetition copies 2–5 come from `default_rng([4202, dataset code, image index, round(10000·γ), run])`: 4 × B_i Bernoulli(p_u) flips per block.
  - BCH parity flips come from `default_rng([4203, dataset code, image index, round(10000·γ), run])`: uniforms of shape (⌈Σ B_i/115⌉ + 1, 140). Parity bit j of codeword c flips if U[c, j] < p_u.
  - As in Parts 2 and 3, the image index is the index within the split and the split is not part of the seed. Test image i therefore starts from the same 4202 and 4203 seed as validation image i of Parts 2 and 3. Validation and test results are never pooled, and each stream is cut to the image's own block lengths, so this does not affect any test-set comparison. It is stated here so the rule is exactly the Parts 2–3 rule.
- **Masks.**
  - Importance weights: Grad-CAM and variance from the sender on the reference images; the fixed map is the saved training-set mean Grad-CAM.
  - Shuffle order: the uniform numbers `default_rng(1).random((n, g, g))` over all test images in test order. These are the stored `random_u`.
  - Ties: `default_rng(0)` per setting, walked over the test images in test order.
  - Before any simulation, the script asserts that the recomputed Grad-CAM and variance weights, the uniform numbers and the six quantum masks equal those stored in `outputs/full/<dataset>_test.npz` exactly. These are inputs, not results.

## 1c. Primary analysis (fixed now; reported whatever the outcome)

Point: γ = 0.12, DenseNet-121, class-balanced agreement. Value of an image = mean agreement over its 20 runs.
Class-balanced = mean over the evaluator's reference classes of the mean value of the images in that class.
95% CI: paired bootstrap over images, 2000 resamples, `default_rng(12345)`, percentile (2.5 and 97.5, "nearest"). Both
schemes in a difference use the same resamples, as in Parts 2 and 3 (`stage7_summary.Stats`).

- **H1 (superiority): uniform BCH(255,131) − selective quantum Grad-CAM@0.25.** Supported on a dataset if the whole
  95% CI is above 0.
- **H2 (non-inferiority): uniform BCH(255,131) − uniform quantum.** Supported on a dataset if the lower end of the 95%
  CI is above −0.01.
- **The paper's main claim is confirmed only if H1 and H2 both hold on all three datasets.** All six intervals are
  reported, and the report states "confirmed" or "not confirmed".

## 1d. Secondary analyses (listed now; labelled secondary)

- **S1. Uniform comparator − selective scheme**, for each selective classical scheme:
  - comparator uniform BCH(255,163) for the four selective BCH(255,131) schemes;
  - comparator uniform BCH(255,131) for the four selective rep-3@1.0 schemes;
  - comparator uniform rep-3 for the two selective rep-5@2.0 schemes.
  The statement "no selective scheme was clearly better than uniform protection" fails for a scheme if its 95% CI lies
  entirely below 0. Every case is reported (10 differences).
- **S2. Importance maps vs baselines:** Grad-CAM − variance, Grad-CAM − shuffle, fixed map − variance and fixed map − shuffle. Computed for selective BCH(255,131) and for selective rep-3@1.0 (8 differences).
- **S3:**
  - uniform BCH(255,163) − uniform rep-3;
  - uniform rep-3 − selective quantum Grad-CAM@0.25;
  - uniform rep-3 − selective quantum fixed map@0.25.
- **S4.** H1, H2 and S1–S3 at all 8 gammas, with both evaluators.
- **S5. RSNA by view:** everything above for AP films and PA films separately. The bootstrap resamples images within the view; class balance uses the reference classes present in that view.
- **S6. McNemar exact test for H1 and H2**, at every γ and with both evaluators (primary point marked).
  - One outcome per image: agreement in at least 11 of 20 runs.
  - Discordant counts are reported for each pair.
  - p-value from a two-sided exact binomial test; p = 1 if there are no discordant images.

Anything defined after results are seen is labelled **exploratory**.

## 1e. Perfect scores

A bootstrap interval of [1.000, 1.000] is not informative. For every scheme, dataset, evaluator and γ the report also
gives:
- the number of images whose majority label changed: images that receive their reference label in fewer than 11 of 20 runs, the complement of the S6 outcome;
- the number of image-runs whose label differs from the reference;
- a one-sided 95% Clopper–Pearson upper bound on the share of images with a changed majority label: Beta(0.95; x + 1, n − x), or 1 − 0.05^(1/n) when x = 0.

## 1f. Decoder shortcut (proved before this plan was committed)

`bch.residual_info_flips` does not run the decoder for a codeword with at most t flips: it returns zero residual
flips. Above t it always runs the decoder. The proof is `scripts/bch_shortcut_proof.py`, with output
`results/classical_compare/bch_shortcut_proof.json`, run on 5 Dec 2026 with no images.

Setup, per code (BCH(255,163), (255,131), (255,115)):
- 100,000 random codewords;
- half full length and half shortened (k' uniform in 1..k−1);
- random message;
- error weight uniform in 0..t at random positions among the transmitted positions.

For each codeword it checks that:
1. the full decoder run on the received word returns status ok (w = 0) or corrected (w ≥ 1);
2. the decoded word equals the transmitted codeword, so the residual information flips are zero, exactly the shortcut's output;
3. decoding the error pattern alone (the simulation's route) gives the same estimate;
4. the shortcut returns zero flips with the matching outcome label.

**Result: 0 mismatches in 100,000 codewords for each of the three codes (pass).** Seeds: `default_rng([4301, k, chunk])`.

## 1g. Test-set history (every earlier use; this run is the next use)

From IMPLEMENTATION_LOG.md ("Test-set history", "Earlier use of RSNA test images"):

**PneumoniaMNIST (624 test images)**
- Clean-image classifier results (Stages 2 and 2b, Phase 3, Stage 7b second evaluator).
- Phase 2 codec summary (no classifier).
- Superseded ideal-code pilots:
  - Stage 5: 50 test images, 25 + 25, seed 0;
  - Stage 7 and 7b: 200 test images, 100 + 100, seed 0.
- Full quantum-code run, all 624 images (1 Dec 2026). This run produced the stored none, full and selective quantum outputs reused here.

**BRISC 3-class (860 test images)**
- Clean classifier results (Stage 3d, Stage 7b).
- Stage 3 context checks.
- Stage 4 capture tests.
- Table 7 and final lesion-capture tables (no classifier, all 860).
- Superseded ideal-code pilots:
  - Stage 5: 50 meningioma test images;
  - Stage 7 and 7b: 200 test images, 67 / 67 / 66, seed 0.
- Full quantum-code run, all 860 images (1 Dec 2026).

**RSNA Pneumonia (4,496 test images)**
- All 4,496: clean classifier results (Stage 6b, Stage 7b EfficientNet), view-only baseline, Stage 4 importance maps.
- The 1,024 opacity images: Stage 6b erase and context checks, Grad-CAM-in-box ratio, Table 7 and final capture tables (no classifier).
- Superseded ideal-code pilots Stage 7 and 7b: 200 test images, 50 per view × label, seed 0.
- Full quantum-code run, all 4,496 images (3 Dec 2026).

**The classical comparison so far (Parts 1–3) used no test image.** Its rules were fixed on validation images only,
and the schemes in this plan were chosen after the Part 2 and Part 3 validation results had been seen. **This run is
the next use of each test set.**

## Step 2: dry run (validation only)

The dry run simulates 5 validation images per dataset, with all 21 schemes, 8 gammas and 20 runs, then runs the
`check` and `summary` commands on them. The images are positions 0, ⌊n/5⌋, ⌊2n/5⌋, ⌊3n/5⌋ and ⌊4n/5⌋ of the Part 2
validation sample (n = 50, 30, 40).

So that ties and shuffle numbers follow Part 2, the masks are computed over the whole Part 2 sample. Channel draws use
the test-run rule with split code 0.

For BRISC and RSNA this equals the Part 2 draw, so the dry run must reproduce, exactly:
- the Part 2 and Part 3 outputs for those images (every shared scheme);
- `outputs/full/<ds>_val.npz` for quantum variance and shuffle@0.25.

The PneumoniaMNIST Part 2 draws used the Phase 4 rule (seed 2029), so its dry run has no stored comparison.

Runtime estimate = (dry-run seconds per image) × (number of test images) per dataset. If it is above 12 hours, options
are listed and none is chosen without Firdous's approval.

## Step 3: run once (only after approval)

1. `simulate --split test` for each dataset. Batches of 100 images are saved, so a crash can resume. A crash and its reason are logged.
2. `check` before any new result is read. It compares none, full and the four selective quantum schemes with `outputs/full/<dataset>_test.npz`:
   - block fates (intact, concealed, silent) must be identical;
   - the maximum probability difference must be 0.0 for both evaluators.
   If the check fails: stop, report, and do not look at the new results.
3. No re-runs after results are seen, except after a crash, which is logged. No rule changes after Step 1.

## Step 4: report (`results/classical_compare/test.md`)

The report contains:
- cost of every scheme (mean and range of extra qubits per payload bit);
- class-balanced agreement for both evaluators at all 8 gammas, with 95% CIs at γ = 0.12;
- H1 and H2 intervals and a plain statement: confirmed or not;
- S1 to S6;
- block fates (intact / concealed / silent) for every scheme and dataset;
- BCH decoder outcomes: detected failures and miscorrections out of all codewords, per γ, as in Part 3;
- the items of 1e.

Also included, for the paper:
- **How the Parts 2–3 validation images were drawn.**
  - PneumoniaMNIST: 50 images, 25 per ground-truth class (the Phase 4 pilot sample, D35).
  - BRISC: 30 images, 10 per class.
  - RSNA: 40 images, 10 per view × ground-truth cell (AP-0, AP-1, PA-0, PA-1).
  - Each is drawn without replacement with `default_rng(0)` (`rng.choice` within each cell, in class or cell order), then sorted.
- **What `tests/test_bch.py` checks.**
- **Classifier performance on the reference test images** (JPEG-75 through the project codec, no noise; equal to Pillow's decode). Sender and both evaluators; accuracy, AUC, sensitivity, specificity, with 95% bootstrap CIs (2000 resamples, seed 12345).
  - Binary datasets: positive class = pneumonia / opacity, AUC on its probability.
  - BRISC: macro one-vs-rest AUC, and macro sensitivity and specificity.
  - The sender's probabilities are computed in this run on the same reference images.
- **Figures** (DenseNet-121, class-balanced agreement, 95% CI bars):
  - (1) agreement against mean extra qubits per payload bit at γ = 0.12, all 21 schemes, one panel per dataset;
  - (2) agreement against γ for no protection, selective quantum Grad-CAM@0.25, uniform rep-3, uniform BCH(255,163), uniform BCH(255,131) and uniform quantum, one panel per dataset.
  - Scheme names are those in the table of 1a. No paper file is in this project folder, so these are the plan's names; Firdous may rename them.

Rules: never invent a number; if something is missing, say so. The paper is not edited. IMPLEMENTATION_LOG.md and
DECISIONS.md are updated. Commit when done; do not push. Stop after Step 4.
