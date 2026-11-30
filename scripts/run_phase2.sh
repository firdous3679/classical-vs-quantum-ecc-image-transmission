#!/usr/bin/env bash
# Phase 2: per-block JPEG pipeline, side channel, decoder exactness, channel effect on blocks. About 1 minute.
# Needs the Phase 1 pools (bash scripts/run_phase1.sh).
set -euo pipefail
cd "$(dirname "$0")/.."
P=${PYTHON:-python}
$P -m pytest -q tests/test_jpegblocks.py tests/test_transmit.py
$P scripts/phase2_codec_summary.py
