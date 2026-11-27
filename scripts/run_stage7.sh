#!/usr/bin/env bash
# Stage 7: ideal-code pilot on three datasets. IDEAL CODE, PILOT ONLY.
# Needs the Stage 4 and Stage 6b importance files in outputs/importance/ (run_stage4.sh, run_stage6.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
P=${PYTHON:-python}
for d in pneumoniamnist brisc3 rsna; do $P scripts/stage7_pilot.py --dataset "$d"; done
$P scripts/stage7_summary.py
