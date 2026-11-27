#!/usr/bin/env bash
# Stage 7b: expert-scheme fix and second evaluator. IDEAL CODE, PILOT ONLY.
# Needs the Stage 4 / 6b importance files (run_stage4.sh, run_stage6.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
P=${PYTHON:-python}
# second evaluator: EfficientNet-B0, seed 2, JPEG-75
for d in pn brisc3 rsna; do $P -m qmit.train --config configs/${d}_evaluator2_effb0.yaml; done
for r in pn_evaluator2_efficientnet_b0 brisc3_evaluator2_efficientnet_b0 rsna_evaluator2_efficientnet_b0_128; do
  $P -m qmit.evaluate --run "$r"; done
# simulations (same samples, seeds and channel as Stage 7)
for d in brisc3 rsna; do $P scripts/stage7_pilot.py --dataset "$d" --expert-near --tag 7b_densenet; done
$P scripts/stage7_pilot.py --dataset pneumoniamnist --evaluator pn_evaluator2_efficientnet_b0 --tag 7b_effb0
$P scripts/stage7_pilot.py --dataset brisc3 --expert-near --evaluator brisc3_evaluator2_efficientnet_b0 --tag 7b_effb0
$P scripts/stage7_pilot.py --dataset rsna --expert-near --evaluator rsna_evaluator2_efficientnet_b0_128 --tag 7b_effb0
# analysis
$P scripts/stage7_summary.py --tag 7b_effb0
$P scripts/stage7b_summary.py
