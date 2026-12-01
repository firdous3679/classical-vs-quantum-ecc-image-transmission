#!/usr/bin/env bash
# Phase 3: clean test results of sender and evaluator, importance maps and block weights, figure. About 30 s.
# Needs the trained PneumoniaMNIST models (bash scripts/run_stage2.sh; bash scripts/run_stage2_jpeg75.sh)
# and the Stage 4 importance file for the cross-check (bash scripts/run_stage4.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
P=${PYTHON:-python}
$P scripts/phase3_classifiers_importance.py
