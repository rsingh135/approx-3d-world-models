#!/usr/bin/env bash
# Pull everything a finished run needs to be re-evaluated or audited later, before the pod goes.
#
#   scripts/pull_pod_run.sh <ssh-host> <remote-train-dir> "<remote-rollouts-dir> ..." <local-dir> [remote-log]
#
# Takes the paths from the run's W3D SUMMARY artifacts (`train_dir`, `rollouts`, `ckpt*/rollouts`);
# the optional log is a path ON THE POD (e.g. ~/.orx/runs/<run>/log). Two phases, so the pod can be
# terminated as soon as the irreplaceable part is local:
#   1. final checkpoint weights (model + EMA of the highest checkpoint_* per component), the
#      rewritten pipeline folder, latent stats, per-level metrics, rollout videos, log, gpumem.csv
#   2. the weights of every other `--i-save` checkpoint (no optimizer state; ~20 GB per run)
# A2 lost 2 x 80 GB of checkpoints with the pod; the laptop link runs 4-7 MB/s, so phase 1 is
# ~3 GB / ~10 min and phase 2 ~1 h per run. Prints "phase 1 done" / "phase 2 done".
set -euo pipefail
host=$1; train=$2; roll=$3; local=$4; log=${5:-}
mkdir -p "$local/train" "$local/rollouts"
final=$(ssh "$host" "ls -d $train/*/*/checkpoints/checkpoint_* 2>/dev/null | awk -F_ '{print \$NF}' | sort -n | tail -1")
echo "[pull] $host: final checkpoint step $final"
rsync -az \
  --include='*/' \
  --include="checkpoints/checkpoint_${final}/model*.safetensors" \
  --include='pipeline/**' \
  --include='latent_stats.npz' \
  --include='*.json' --include='*.txt' --include='*.csv' \
  --exclude='*' \
  "$host:$train/" "$local/train/"
for r in $roll; do
  rsync -az "$host:$r/" "$local/rollouts/$(basename "$r")/"
done
[ -n "$log" ] && rsync -az "$host:$log" "$local/run.log"
rsync -az "$host:gpumem.csv" "$local/gpumem.csv" 2>/dev/null || true
echo "[pull] phase 1 done $(date +%H:%M): $(du -sh "$local" | cut -f1)"
rsync -az \
  --include='*/' \
  --include='checkpoints/checkpoint_*/model*.safetensors' \
  --exclude='*' \
  "$host:$train/" "$local/train/"
echo "[pull] phase 2 done $(date +%H:%M): $(du -sh "$local" | cut -f1)"
