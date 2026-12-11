#!/usr/bin/env bash
# Bring a fresh Prime Intellect pod (massedcompute/datacrunch/lambda `ubuntu_22_cuda_12` image, or any Ubuntu 22.04 +
# CUDA 12 box) to the point where `orx exp run <node> --backend ssh --host <alias> --no-container`
# works. Reconstructed 2026-10-31 from the recipe that bootstrapped pods w3d-smoke and w3d-a2
# (the original lived in a session scratchpad and was lost with it; keep it here).
#
#   POD_USER=root scripts/pod_bootstrap.sh <ssh-alias> <pod-ip> [git-ref]
#
# 1. points ~/.ssh/config `Host <alias>` at the pod (POD_USER, default ubuntu for massedcompute /
#    lambda images, root for datacrunch; this machine's ed25519 key)
# 2. image fixes: ~/.config is root-owned (uv installer dies), g++ is 11 next to gcc 12 (nvcc:
#    "cannot execute 'cc1plus'"), no nvcc (nvdiffrast needs cuda-toolkit-12-6 from the image's
#    NVIDIA apt repo), torch.hub's dinov2 download stalls for hours (curl the .pth first)
# 3. ships the repo tree of <git-ref> (default: HEAD) and runs slurm/setup_env.sh with
#    W3D_ROOT=~/w3d in the background; tail ~/setup.log on the pod, "setup complete" ends it
# 4. prints the orx commands that register and test the host
set -euo pipefail
alias=${1:?ssh alias}; ip=${2:?pod ip}; ref=${3:-HEAD}; user=${POD_USER:-ubuntu}
cd "$(dirname "$0")/.."

cfg=~/.ssh/config
if grep -q "^Host ${alias}\$" "$cfg"; then
  # rewrite the HostName of the existing block only
  awk -v a="$alias" -v ip="$ip" -v u="$user" '
    $1=="Host" {inblk=($2==a)}
    inblk && $1=="HostName" {$0="  HostName " ip}
    inblk && $1=="User" {$0="  User " u}
    {print}' "$cfg" > "$cfg.tmp" && mv "$cfg.tmp" "$cfg"
else
  printf '\nHost %s\n  HostName %s\n  User %s\n  IdentityFile ~/.ssh/id_ed25519\n  StrictHostKeyChecking accept-new\n  ServerAliveInterval 30\n' "$alias" "$ip" "$user" >> "$cfg"
fi
ssh-keygen -R "$ip" >/dev/null 2>&1 || true

echo "[bootstrap] waiting for ssh on $alias ($ip)"
for _ in $(seq 1 60); do ssh -o ConnectTimeout=10 "$alias" true 2>/dev/null && break; sleep 10; done
ssh "$alias" true

echo "[bootstrap] image fixes"
ssh "$alias" "W3D_WEIGHTS_S3='${W3D_WEIGHTS_S3:-}' bash -s" <<'REMOTE'
set -euo pipefail
sudo() { if [ "$(id -u)" = 0 ]; then "$@"; else command sudo "$@"; fi; }
sudo chown -R "$USER" "$HOME/.config" 2>/dev/null || true
export DEBIAN_FRONTEND=noninteractive
sudo apt-get update -qq
# Lambda's image has no NVIDIA apt repo (massedcompute/datacrunch do): add cuda-keyring when
# cuda-toolkit-12-6 has no candidate, so nvcc 12.6 matches torch 2.7.1+cu126 on every provider.
if ! apt-cache policy cuda-toolkit-12-6 | grep -q Candidate:.*12.6; then
  curl -sSL --retry 5 -o /tmp/cuda-keyring.deb https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
  sudo dpkg -i /tmp/cuda-keyring.deb >/dev/null
  sudo apt-get update -qq
fi
sudo apt-get install -y -qq g++-12 cuda-toolkit-12-6 ffmpeg rsync git curl >/dev/null
# cluster_env.sh uses /usr/local/cuda; pin it to 12.6 (torch 2.7.1 cu126, same as Adroit's module)
# even when the image ships a newer toolkit there (datacrunch: 12.8).
sudo ln -sfn /usr/local/cuda-12.6 /usr/local/cuda
mkdir -p "$HOME/w3d/torch/hub/checkpoints"
f="$HOME/w3d/torch/hub/checkpoints/dinov2_vitb14_pretrain.pth"
# Mirror first when the host has one (AWS: s3://<bucket>/weights). dl.fbaipublicfiles.com served an
# expired certificate on 2026-11-11 and failed every fresh box.
if [ ! -s "$f" ] && [ -n "$W3D_WEIGHTS_S3" ]; then
  aws s3 cp "$W3D_WEIGHTS_S3/dinov2_vitb14_pretrain.pth" "$f" --only-show-errors || rm -f "$f"
fi
[ -s "$f" ] || curl -sSL --retry 5 -o "$f" https://dl.fbaipublicfiles.com/dinov2/dinov2_vitb14/dinov2_vitb14_pretrain.pth
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
/usr/local/cuda/bin/nvcc --version | tail -1
REMOTE

echo "[bootstrap] shipping repo tree of $ref"
ssh "$alias" 'rm -rf JP_research && mkdir -p JP_research'
git archive "$ref" | ssh "$alias" 'tar -x -C JP_research'

echo "[bootstrap] starting slurm/setup_env.sh in the background (W3D_ROOT=~/w3d); log: ~/setup.log"
ssh "$alias" 'cd JP_research && nohup env W3D_ROOT=$HOME/w3d bash slurm/setup_env.sh > ~/setup.log 2>&1 &'
# GPU memory sampler (1/min, csv) so we learn the peak each PERSIST trainer needs; pull_pod_run.sh
# copies ~/gpumem.csv. Peak decides whether a 40/48 GB card can run the ladder (A6000 smoke passed).
ssh "$alias" 'nohup nvidia-smi --query-gpu=timestamp,memory.used,memory.total --format=csv -l 60 > ~/gpumem.csv 2>/dev/null &'
cat <<MSG
[bootstrap] when 'tail -1 ~/setup.log' on $alias says "setup complete":
  orx compute configure ssh --default-host $alias
  orx compute test ssh --host $alias --no-container
  orx exp run <node-id> --backend ssh --host $alias --no-container
MSG
