# Sourced by run.sh on the cluster. Uses only what slurm/setup_env.sh installed once.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/versions.env"
source "$(dirname "${BASH_SOURCE[0]}")/scratch_root.sh"
export W3D_CACHE="${W3D_ROOT}/cache"
export W3D_SIF_DIR="${W3D_ROOT}/sif"
export PERSIST_DIR="${W3D_ROOT}/src/PERSIST"
export HF_HOME="${W3D_ROOT}/hf"
export TORCH_HOME="${W3D_ROOT}/torch"
export HF_HUB_OFFLINE=1            # compute nodes have no internet; prefetch on the login node
export VGGT_OMEGA_CKPT="${W3D_ROOT}/ckpt/vggt_omega_1b_512.pt"
export PYTHONUNBUFFERED=1

if command -v module >/dev/null 2>&1; then  # Lmod on Princeton clusters; cloud pods ship CUDA in the image
  module purge
  module load cudatoolkit/12.6 2>/dev/null || module load cudatoolkit
fi
if [[ -z "${CUDA_HOME:-}" && -x /usr/local/cuda/bin/nvcc ]]; then  # cloud pods: toolkit from apt, nvcc for the nvdiffrast plugin
  export CUDA_HOME=/usr/local/cuda PATH="/usr/local/cuda/bin:$PATH"
fi

if [[ ! -f "${W3D_ROOT}/venv/bin/activate" ]]; then
  echo "[cluster_env] missing ${W3D_ROOT}/venv — run 'bash slurm/setup_env.sh' on the login node first" >&2
  exit 2
fi
source "${W3D_ROOT}/venv/bin/activate"
export PYTHONPATH="$(pwd)/src:${PERSIST_DIR}:${PYTHONPATH:-}"

# PERSIST's rasteriser (nvdiffrast) JIT-compiles a CUDA extension on first import. The cluster's
# cudatoolkit module ships no cuBLAS headers, so point the build at the ones in the venv's
# nvidia-cublas-cu12 wheel, pin the archs we run on (A100 8.0, A40 8.6, AWS L40S 8.9) and keep the built
# extension on scratch so every job reuses it (prebuilt once on adroit-vis by setup_env.sh).
NV="${W3D_ROOT}/venv/lib/python3.11/site-packages/nvidia"
export CPATH="${NV}/cublas/include:${NV}/cuda_runtime/include:${CPATH:-}"
export NVCC_PREPEND_FLAGS="-I${NV}/cublas/include -I${NV}/cuda_runtime/include ${NVCC_PREPEND_FLAGS:-}"
export LIBRARY_PATH="${NV}/cublas/lib:${LIBRARY_PATH:-}"
export LD_LIBRARY_PATH="${NV}/cublas/lib:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST="8.0;8.6;8.9"
export TORCH_EXTENSIONS_DIR="${W3D_ROOT}/torch_ext"

have=$(git -C "${PERSIST_DIR}" rev-parse HEAD)
if [[ "${have}" != "${PERSIST_COMMIT}" ]]; then
  echo "[cluster_env] PERSIST at ${have}, pinned ${PERSIST_COMMIT}; rerun setup_env.sh" >&2
  exit 2
fi
