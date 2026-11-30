#!/usr/bin/env bash
# Final (non-pilot) results cited in the paper. Each step is one command.
# Needs the Stage 4 and Stage 6b importance files (bash scripts/run_stage4.sh; bash scripts/run_stage6.sh)
# and the Phase 1 P_L curve (bash scripts/run_phase1.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
P=${PYTHON:-python}
# 0. Superseded table (old cost c_i = B_i), kept reproducible for the record. --check: must equal Stage 5 / 6b exactly.
$P scripts/final_capture.py --check
# 1. Table 7 (Section 6.3): lesion capture under the [[144,12,12]] qubit budget, gain-per-qubit and weight rules,
#    BRISC + RSNA; also the supplementary all-gamma table and RSNA section 4b (recomputed).
$P scripts/final_capture_qubit.py
