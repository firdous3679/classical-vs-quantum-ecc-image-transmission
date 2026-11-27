#!/usr/bin/env bash
# Stage 6: RSNA Pneumonia, 128 px. Reproduces every RSNA number under results/rsna/.
set -euo pipefail
cd "$(dirname "$0")/.."
P=${PYTHON:-python}
$P scripts/rsna_data_summary.py
$P scripts/rsna_view_baseline.py
$P -m qmit.train --config configs/rsna_evaluator_128.yaml
$P -m qmit.train --config configs/rsna_evaluator_224.yaml
$P scripts/rsna_report.py --size-check
$P -m qmit.train --config configs/rsna_sender.yaml
$P -m qmit.evaluate --run rsna_sender_resnet18_128
$P -m qmit.evaluate --run rsna_evaluator_densenet121_128
$P scripts/rsna_report.py --size 128
$P scripts/rsna_context_capture.py --size 128
