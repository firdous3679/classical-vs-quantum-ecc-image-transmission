#!/usr/bin/env bash
# Stage 2b: fine-tune the Stage 2 PneumoniaMNIST models on JPEG-75 images.
# Needs the Stage 2 checkpoints (bash scripts/run_stage2.sh).
# Usage: conda activate qmit && bash scripts/run_stage2_jpeg75.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs/logs
for r in sender evaluator; do
  python -m qmit.train --config configs/pn_${r}_jpeg75.yaml | tee outputs/logs/pn_${r}_jpeg75.log
done
python -m qmit.evaluate --run pn_sender_resnet18_jpeg75
python -m qmit.evaluate --run pn_evaluator_densenet121_jpeg75
python scripts/report_classifiers.py --dataset pneumoniamnist
