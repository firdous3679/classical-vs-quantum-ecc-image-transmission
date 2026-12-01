#!/usr/bin/env bash
# Full experiments (configuration frozen in IMPLEMENTATION_LOG.md, D47-D50). About 6 hours on the M4 Max.
# Needs the trained models, the Stage 4 importance files (cross-check) and the codeword pools (run_phase1.sh, run_phase4.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
P=${PYTHON:-python}
$P scripts/full_run.py --dataset brisc3 --split val --n-per-class 10      # BRISC check, 30 validation images
$P scripts/full_check.py                                                   # tests C1-C9; stops here if any fails
$P scripts/full_run.py --dataset pneumoniamnist --split test
$P scripts/full_run.py --dataset brisc3 --split test
$P scripts/full_summary.py
