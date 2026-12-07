#!/usr/bin/env bash
# Regenerate what the repository does not contain: the codeword pools, the trained classifiers and the
# importance files that the image-level runs read. Run from the repository root in the `qmit` environment.
#
#   bash scripts/regenerate_prerequisites.sh pools      # no datasets needed; about 6.5 min on 12 workers
#   bash scripts/regenerate_prerequisites.sh models     # needs all three datasets; about 4.3 h of training (Apple MPS)
#   bash scripts/regenerate_prerequisites.sh importance # needs datasets + models; a few minutes
#   bash scripts/regenerate_prerequisites.sh all        # the three steps in order
#
# Times are the recorded times of the original runs (MacBook Pro, Apple M4 Max, 14 cores; see README.md).
#
# What is exactly reproducible:
# - pools: yes. Seeds are fixed (default_rng([POOL_SEED, round(1000*gamma), round(1000*lambda)])) and the decoder
#   settings are read from the tracked results/qldpc/decoder_sensitivity.json. Compare the failure counts with
#   results/qldpc/pl_curve.json and pl_curve_low_gamma.json.
# - models: not bit-for-bit. Training uses fixed seeds, but GPU (MPS) kernels are not guaranteed to be deterministic, and the
#   ImageNet weights are downloaded by torchvision. Retrained models may therefore give different probabilities from
#   the original checkpoints, so image-level numbers may differ from the stored results, and the stored reproduction
#   checks (exact equality with the original outputs) are not expected to pass against retrained models. This has
#   not been tested: the original checkpoints were never retrained.
# Some steps rewrite tracked files under results/ (training histories, importance summaries); `git diff` shows the
# differences from the original run. The importance step also writes figures that show dataset images; they are
# git-ignored and must not be committed.
set -euo pipefail
cd "$(dirname "$0")/.."
P=${PYTHON:-python}
step=${1:-}

pools() {
  # [[144,12,12]] code, BP+OSD, 1,000,000 codewords per gamma, lambda = 0 -> outputs/qldpc/pool_g*_l0.000.npz
  $P scripts/phase1_pools.py                                        # gamma 0.02 ... 0.12 (recorded: 313 s)
  $P scripts/phase1_pools.py --gammas 0.005 0.01 --tag low_gamma    # gamma 0.005, 0.01 (recorded: 70 s)
}

models() {
  mkdir -p outputs/logs
  # order matters: the JPEG-75 PneumoniaMNIST models are fine-tuned from the first two
  for c in pn_sender pn_evaluator pn_sender_jpeg75 pn_evaluator_jpeg75 pn_evaluator2_effb0 \
           brisc3_sender brisc3_evaluator brisc3_evaluator2_effb0 \
           rsna_sender rsna_evaluator_128 rsna_evaluator2_effb0; do
    $P -m qmit.train --config configs/$c.yaml | tee outputs/logs/$c.log
  done
  # Not needed for the paper's tables (kept for the size check and the negative-finding experiments):
  #   configs/rsna_evaluator_224.yaml, configs/segA_sender_unet.yaml, configs/segA_evaluator_fpn_effb0.yaml
}

importance() {
  # Stage 4 / RSNA importance files, read by scripts/full_run.py as an input check on the test sets
  $P scripts/stage4_importance.py --dataset pneumoniamnist
  $P scripts/stage4_importance.py --dataset brisc3
  $P scripts/rsna_context_capture.py --size 128
  # The fixed (training-mean Grad-CAM) maps are built automatically by full_run.py on first use.
}

case "$step" in
  pools) pools ;;
  models) models ;;
  importance) importance ;;
  all) pools; models; importance ;;
  *) echo "usage: bash scripts/regenerate_prerequisites.sh pools|models|importance|all"; exit 2 ;;
esac
