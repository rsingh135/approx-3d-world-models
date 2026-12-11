#!/usr/bin/env bash
# The fixed orx run command for EVERY node: `bash run.sh`.
# Never add per-node arguments or env vars here; nodes differ only in committed code/experiment.yaml.
set -euo pipefail
cd "$(dirname "$0")"

if [[ -d "/scratch/gpfs/${USER:-}" || -d "/scratch/network/${USER:-}" || -n "${W3D_ROOT:-}" || -d "${HOME:-}/w3d" ]]; then
  # Princeton cluster (Della or Adroit) or a GPU host set up by slurm/setup_env.sh (cloud pod): venv + caches under W3D_ROOT
  source slurm/cluster_env.sh
else
  # local dev (CPU): synthetic env and tests only
  export W3D_CACHE="${W3D_CACHE:-$PWD/.cache/w3d}"
  export PERSIST_DIR="${PERSIST_DIR:-$PWD/third_party/PERSIST}"
  if command -v uv >/dev/null; then exec uv run --locked python -m w3d.cli run experiment.yaml; fi
fi

echo "[run.sh] host=$(hostname) job=${SLURM_JOB_ID:-none} gpus=${CUDA_VISIBLE_DEVICES:-none} commit=$(git rev-parse --short HEAD 2>/dev/null || echo snapshot)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
exec python -m w3d.cli run experiment.yaml
