#!/usr/bin/env bash
# Stage 5 (IDEAL CODE, PILOT ONLY, NOT FOR THE PAPER). Needs Stage 2b/3 checkpoints and Stage 4 outputs.
# Usage: conda activate qmit && bash scripts/run_stage5.sh
set -euo pipefail
cd "$(dirname "$0")/.."
python scripts/stage5_budget_capture.py
for ds in pneumoniamnist brisc3; do
  python scripts/stage5_pilot.py --dataset $ds --detect syntax --fill mean     # run A
  python scripts/stage5_pilot.py --dataset $ds --detect crc    --fill mean     # run B
  python scripts/stage5_pilot.py --dataset $ds --detect crc    --fill interp   # run C
done
python scripts/stage5_pilot_summary.py
python scripts/stage5_default_class_check.py
