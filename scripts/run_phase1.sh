#!/usr/bin/env bash
# Phase 1: [[144,12,12]] code, decoder settings, codeword pools and the P_L curve. About 10 minutes on the M4 Max.
set -euo pipefail
cd "$(dirname "$0")/.."
P=${PYTHON:-python}
$P -m pytest -q tests/test_qldpc.py
$P scripts/phase1_decoder_sensitivity.py      # chooses the decoder settings (rule in IMPLEMENTATION_LOG.md, Phase 1)
$P scripts/phase1_pools.py                    # 1,000,000 codewords per gamma -> outputs/qldpc/, results/qldpc/pl_curve.md
$P scripts/phase1_iteration_check.py               # BP iterations vs failure, starting settings (check, 30 Nov 2026)
