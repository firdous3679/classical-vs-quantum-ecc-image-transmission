#!/usr/bin/env bash
# Stage 2: PneumoniaMNIST sender (ResNet-18, seed 0) and evaluator (DenseNet-121, seed 1).
# Usage: conda activate qmit && bash scripts/run_stage2.sh
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p outputs/logs
for r in sender evaluator; do
  python -m qmit.train --config configs/pn_$r.yaml | tee outputs/logs/pn_$r.log
done
python -m qmit.evaluate --run pn_sender_resnet18
python -m qmit.evaluate --run pn_evaluator_densenet121
python scripts/report_classifiers.py --dataset pneumoniamnist
