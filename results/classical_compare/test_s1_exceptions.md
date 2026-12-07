# S1 exceptions: derived listing (addendum to test.md)

Derived from `results/classical_compare/test.json` by `scripts/cc_test_s1_exceptions.py` (DECISIONS.md D89). No new analysis and no test image read; every value is copied from test.json. test.md and test.json are unchanged.

S1 (TEST_PLAN.md 1d, secondary): uniform comparator − selective scheme. The statement "no selective scheme was clearly better than uniform protection" fails for a difference whose 95% CI lies entirely below 0. Class-balanced agreement; paired bootstrap, 2000 resamples, seed 12345.

Scope: 10 S1 differences × 8 gammas × 10 dataset-evaluator-group combinations (each dataset pooled; RSNA also AP and PA; both evaluators) = 800 differences.

## A. CI entirely below 0 (8 of 800)

| Dataset | Evaluator | Group (n) | γ | Difference | Value [95% CI] |
|---|---|---|---|---|---|
| RSNA | EfficientNet-B0 (second) | pooled (4496) | 0.1 | Uniform rep-3 − Selective rep-5, fixed map | -0.011 [-0.014, -0.007] |
| RSNA | EfficientNet-B0 (second) | pooled (4496) | 0.12 | Uniform BCH(255,163) − Selective BCH(255,131), fixed map | -0.010 [-0.014, -0.006] |
| RSNA | EfficientNet-B0 (second) | pooled (4496) | 0.12 | Uniform rep-3 − Selective rep-5, fixed map | -0.018 [-0.022, -0.014] |
| RSNA | EfficientNet-B0 (second) | AP (2018) | 0.12 | Uniform rep-3 − Selective rep-5, fixed map | -0.010 [-0.017, -0.003] |
| RSNA | EfficientNet-B0 (second) | PA (2478) | 0.08 | Uniform rep-3 − Selective rep-5, fixed map | -0.024 [-0.033, -0.015] |
| RSNA | EfficientNet-B0 (second) | PA (2478) | 0.1 | Uniform rep-3 − Selective rep-5, fixed map | -0.049 [-0.059, -0.040] |
| RSNA | EfficientNet-B0 (second) | PA (2478) | 0.12 | Uniform BCH(255,163) − Selective BCH(255,131), fixed map | -0.048 [-0.056, -0.039] |
| RSNA | EfficientNet-B0 (second) | PA (2478) | 0.12 | Uniform rep-3 − Selective rep-5, fixed map | -0.068 [-0.078, -0.058] |

## B. CI includes 0 (8 of 800)

| Dataset | Evaluator | Group (n) | γ | Difference | Value [95% CI] |
|---|---|---|---|---|---|
| PneumoniaMNIST | DenseNet-121 (main) | pooled (624) | 0.12 | Uniform BCH(255,163) − Selective BCH(255,131), Grad-CAM | +0.006 [-0.001, +0.015] |
| PneumoniaMNIST | DenseNet-121 (main) | pooled (624) | 0.12 | Uniform rep-3 − Selective rep-5, Grad-CAM | -0.002 [-0.012, +0.007] |
| RSNA | DenseNet-121 (main) | AP (2018) | 0.12 | Uniform BCH(255,163) − Selective BCH(255,131), fixed map | +0.005 [-0.000, +0.011] |
| RSNA | DenseNet-121 (main) | AP (2018) | 0.12 | Uniform rep-3 − Selective rep-5, fixed map | -0.003 [-0.010, +0.003] |
| RSNA | EfficientNet-B0 (second) | pooled (4496) | 0.08 | Uniform rep-3 − Selective rep-5, fixed map | +0.001 [-0.003, +0.005] |
| RSNA | EfficientNet-B0 (second) | AP (2018) | 0.1 | Uniform rep-3 − Selective rep-5, fixed map | -0.003 [-0.009, +0.003] |
| RSNA | EfficientNet-B0 (second) | AP (2018) | 0.12 | Uniform BCH(255,163) − Selective BCH(255,131), fixed map | -0.000 [-0.006, +0.006] |
| RSNA | EfficientNet-B0 (second) | PA (2478) | 0.06 | Uniform rep-3 − Selective rep-5, fixed map | -0.005 [-0.012, +0.003] |

The remaining 784 differences have CIs entirely above 0.

Values are rounded to 3 decimals; classification uses the unrounded values in test.json, so "-0.000" is a small negative number.
