#!/usr/bin/env bash
# One-time (and after any versions.env change) setup on a node WITH INTERNET that permits
# downloads: adroit-vis on Adroit, a login node on Della.
# Installs: venv with w3d + PERSIST + DA3 + VGGT-Omega deps, pinned sources, model weights,
# and builds the Apptainer images for simulator envs.
#   bash slurm/setup_env.sh            # everything except simulator images
#   bash slurm/setup_env.sh --images   # also build luanti/habitat/carla .sif images (slow)
set -euo pipefail
cd "$(dirname "$0")/.."
source slurm/versions.env
source slurm/scratch_root.sh
R="$W3D_ROOT"
mkdir -p "$R"/{src,cache,hf,torch,ckpt,sif,raw,data}
# Keep every package cache on scratch: /home quotas on Princeton clusters are ~10 GB.
export UV_CACHE_DIR="$R/cache/uv" UV_PYTHON_INSTALL_DIR="$R/cache/uv-python" PIP_CACHE_DIR="$R/cache/pip" XDG_CACHE_HOME="$R/cache/xdg"
if command -v module >/dev/null 2>&1; then module load cudatoolkit/12.6 2>/dev/null || module load cudatoolkit; fi
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"

clone() {  # clone <repo> <dir> <commit>
  [[ -d "$2/.git" ]] || git clone "$1" "$2"
  git -C "$2" fetch --quiet origin && git -C "$2" checkout --quiet "$3"
  git -C "$2" submodule update --init --quiet
  # Craftium bundles the VoxeLibre game from git.minetest.land, which answers 403 to AWS
  # addresses (2026-11-09). No stage uses it (Luanti data comes from PERSIST's HF dataset): skip it.
  if [[ -d "$2/gym_envs/craftium" ]]; then
    git -C "$2/gym_envs/craftium" config submodule.craftium-envs/common_games/VoxeLibre.update none
  fi
  git -C "$2" submodule update --init --recursive --quiet
}
clone "$PERSIST_REPO" "$R/src/PERSIST" "$PERSIST_COMMIT"
clone "$VGGT_OMEGA_REPO" "$R/src/vggt-omega" "$VGGT_OMEGA_COMMIT"
clone "$DA3_REPO" "$R/src/Depth-Anything-3" "$DA3_COMMIT"
clone "$LOOPMAP_REPO" "$R/src/loopmap" "$LOOPMAP_COMMIT"

uv venv --python 3.11 "$R/venv"
source "$R/venv/bin/activate"
export UV_PROJECT_ENVIRONMENT="$R/venv"
uv sync --locked --group gpu --no-dev
# Pin the torch stack for every later install: DA3 lists an unpinned xformers, which otherwise
# drags torch to the newest release and breaks PERSIST's torch==2.7.1 and the cudatoolkit/12.6 match.
printf 'torch==2.7.1\ntorchvision==0.22.1\nnumpy<2\n' > "$R/constraints.txt"
CONS=(-c "$R/constraints.txt")
# PERSIST runtime deps (its pyproject pins torch 2.7.1/cu126, same as our gpu group)
# project.dependencies plus the non-torch entries of its `cu` dependency group (timm lives there)
python -c 'import sys, tomllib; d = tomllib.load(open(sys.argv[1], "rb")); deps = [x for x in d["project"]["dependencies"] if not x.startswith("utils3d")]; deps += [x for x in d.get("dependency-groups", {}).get("cu", []) if not x.startswith(("torch", "numpy"))]; print("\n".join(deps))' \
  "$R/src/PERSIST/pyproject.toml" > "$R/persist-reqs.txt"
uv pip install "${CONS[@]}" -r "$R/persist-reqs.txt"
uv pip install "${CONS[@]}" "git+https://github.com/EasternJournalist/utils3d@c5daf6f6c244d251f252102d09e9b7bcef791a38"
uv pip install "${CONS[@]}" --no-build-isolation "git+https://github.com/NVlabs/nvdiffrast@${NVDIFFRAST_TAG}"
# addict: imported by depth_anything_3.model but not declared; on Adroit it only arrived via open3d
uv pip install "${CONS[@]}" -e "$R/src/vggt-omega" -e "$R/src/Depth-Anything-3" "trimesh>=4" addict
# LoopMap: gated weights, fetched at run time with the run's HF token (label.depth.backend: loopmap)
uv pip install "${CONS[@]}" -e "$R/src/loopmap"
# Craftium/Luanti needs system libs + SDL2 from source: it lives in containers/luanti.def, not here.

# Weights (compute nodes are offline)
export HF_HOME="$R/hf" TORCH_HOME="$R/torch"
python - <<'PY'
from huggingface_hub import snapshot_download, hf_hub_download
import torch
for m in ["voxel-encoder","voxel-decoder","pixel-vae","camera-model","voxel-denoiser-s",
          "voxel-denoiser-xl","pixel-denoiser","voxel-class-embedder"]:
    snapshot_download(f"PERSIST-team/persist-{m}")
snapshot_download("PERSIST-team/persist-eval-sample", repo_type="dataset")
snapshot_download("depth-anything/DA3NESTED-GIANT-LARGE-1.1")
torch.hub.load("facebookresearch/dinov2", "dinov2_vitb14")
import lpips  # eval metrics: LPIPS pulls torchvision's AlexNet weights on first use
lpips.LPIPS(net="alex", verbose=False)
try:  # gated: request access at https://huggingface.co/facebook/VGGT-Omega and `huggingface-cli login`
    import os, shutil
    p = hf_hub_download("facebook/VGGT-Omega", "vggt_omega_1b_512.pt")
    shutil.copy(p, os.path.join(os.environ["HF_HOME"], "..", "ckpt", "vggt_omega_1b_512.pt"))
except Exception as e:
    print("WARNING: VGGT-Omega weights not downloaded (gated):", e)
PY

if [[ "${1:-}" == "--images" ]]; then
  # Run this part on adroit-vis (login nodes forbid long builds). Keep build scratch off /tmp.
  export APPTAINER_TMPDIR="$R/cache/apptainer-tmp" APPTAINER_CACHEDIR="$R/cache/apptainer"
  mkdir -p "$APPTAINER_TMPDIR" "$APPTAINER_CACHEDIR"
  apptainer build --force "$R/sif/luanti.sif" containers/luanti.def
  apptainer build --force "$R/sif/habitat.sif" containers/habitat.def
  # carlasim/carla:0.9.15 (Ubuntu 18.04) lacks the libs apptainer's fakeroot helper needs
  apptainer build --force --ignore-fakeroot-command "$R/sif/carla.sif" containers/carla.def
fi
python -c "import torch, xformers; print('torch', torch.__version__, 'xformers', xformers.__version__)"
# Prebuild nvdiffrast's CUDA extension (needs a GPU host such as adroit-vis; compute nodes reuse it).
if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
  ( cd "$R" && source "$(dirname "$0")/cluster_env.sh" 2>/dev/null || true
    python -c "import nvdiffrast.torch as dr; dr.RasterizeCudaContext(); print('nvdiffrast plugin built')" )
else
  echo "no GPU here: run 'bash slurm/setup_env.sh --nvdiffrast' on adroit-vis to prebuild nvdiffrast"
fi
echo "setup complete: $R"
