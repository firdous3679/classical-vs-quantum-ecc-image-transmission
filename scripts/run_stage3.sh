#!/usr/bin/env bash
# Stage 3: BRISC 3-class sender (ResNet-18, seed 0) and evaluator (DenseNet-121, seed 1), JPEG-75, crop to head.
# Usage: conda activate qmit && bash scripts/run_stage3.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs/logs
for r in sender evaluator; do
  python -m qmit.train --config configs/brisc3_$r.yaml | tee outputs/logs/brisc3_$r.log
done
python -m qmit.evaluate --run brisc3_sender_resnet18
python -m qmit.evaluate --run brisc3_evaluator_densenet121
python scripts/report_classifiers.py --dataset brisc3
python scripts/brisc3_context_checks.py
