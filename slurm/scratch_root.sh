# Sourced by setup_env.sh and cluster_env.sh. Picks the per-user scratch root for whichever
# Princeton cluster we are on. Override with W3D_ROOT=... if needed.
if [[ -z "${W3D_ROOT:-}" ]]; then
  if [[ -d "/scratch/gpfs/${USER}" ]]; then        # Della, Tiger, Stellar (GPFS)
    W3D_ROOT="/scratch/gpfs/${USER}/w3d"
  elif [[ -d "/scratch/network/${USER}" ]]; then   # Adroit (NFS)
    W3D_ROOT="/scratch/network/${USER}/w3d"
  elif [[ -d "${HOME}/w3d" ]]; then                # cloud pod bootstrapped with slurm/setup_env.sh
    W3D_ROOT="${HOME}/w3d"
  else
    echo "[scratch_root] no /scratch/gpfs/$USER or /scratch/network/$USER; set W3D_ROOT explicitly" >&2
    return 2 2>/dev/null || exit 2
  fi
fi
export W3D_ROOT
