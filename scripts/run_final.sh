#!/usr/bin/env bash
# Final (non-pilot) results cited in the paper. Each step is one command.
# Needs the Stage 4 and Stage 6b importance files: bash scripts/run_stage4.sh; bash scripts/run_stage6.sh
set -euo pipefail
cd "$(dirname "$0")/.."
P=${PYTHON:-python}
# 1. Lesion capture under the qubit budget, BRISC + RSNA (paper Table 7, Section 6.3).
#    --check: every value must equal the Stage 5 / 6b values exactly, or the step fails.
$P scripts/final_capture.py --check
