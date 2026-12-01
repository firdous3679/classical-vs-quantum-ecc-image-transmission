#!/usr/bin/env bash
# Phase 4 pilot (50 validation images). About 5 minutes. Needs the trained models (Stage 2) and the
# Phase 1 pools (bash scripts/run_phase1.sh). PILOT: rules in IMPLEMENTATION_LOG.md and DECISIONS.md D35-D46.
set -euo pipefail
cd "$(dirname "$0")/.."
P=${PYTHON:-python}
$P scripts/phase1_pools.py --gammas 0.005 0.01 --tag low_gamma     # pools for gamma 0.005 and 0.01 (D30, D46)
$P -m pytest -q tests/test_transmit.py
$P scripts/phase4_pilot.py
$P scripts/phase4_summary.py
