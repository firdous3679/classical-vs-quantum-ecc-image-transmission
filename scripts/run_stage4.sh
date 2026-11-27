#!/usr/bin/env bash
# Stage 4: importance maps, block weights, figures, BRISC tumour-block capture test.
# Needs the Stage 2b and Stage 3 sender checkpoints.
# Usage: conda activate qmit && bash scripts/run_stage4.sh
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/stage4_importance.py --dataset pneumoniamnist
python scripts/stage4_importance.py --dataset brisc3
