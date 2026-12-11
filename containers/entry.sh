#!/usr/bin/env bash
# Runs inside an env image: `entry.sh <env> <experiment.yaml>` -> collect stage only.
set -euo pipefail
env_name="$1"; cfg="$2"
cd "$(dirname "$0")/.."
export PYTHONPATH="$(pwd)/src:${PYTHONPATH:-}"
PY=python3
[[ "$env_name" == carla ]] && PY=python3.8
if [[ "$env_name" == carla ]]; then
  # The UE4 server segfaults now and then mid-collection (Signal 11 after 25 of 48 episodes,
  # carla-pixel-vae 01e1240d). Episodes are saved one by one and carla.collect skips finished
  # ones with per-episode seeds, so restart the server and resume, up to CARLA_ATTEMPTS times.
  base_port=$((2000 + (${SLURM_JOB_ID:-0} % 500) * 4))
  server=""
  stop_server() {  # CarlaUE4.sh is a wrapper: kill its child too, or the container exit hangs
    if [[ -n "$server" ]]; then
      pkill -TERM -P "$server" 2>/dev/null || true
      kill "$server" 2>/dev/null || true
    fi
    pkill -f CarlaUE4-Linux-Shipping 2>/dev/null || true
    for _ in $(seq 30); do pgrep -f CarlaUE4-Linux-Shipping >/dev/null || break; sleep 2; done
    pkill -KILL -f CarlaUE4-Linux-Shipping 2>/dev/null || true
    server=""
  }
  trap 'stop_server' EXIT
  for attempt in $(seq "${CARLA_ATTEMPTS:-5}"); do
    # A new port each attempt: a server that is still dying keeps the old one open, so a
    # check against it passes while every RPC times out (w3d-carla-v0s, attempts 3-5).
    port=$((base_port + (attempt - 1) * 2000))
    export W3D_CARLA_PORT="$port"
    /home/carla/CarlaUE4.sh -RenderOffScreen -nosound -carla-rpc-port="$port" &
    server=$!
    # ready = answers an RPC, not just an open port (shader compile on first start)
    for _ in $(seq 120); do
      $PY -c "import carla; c = carla.Client('127.0.0.1', $port); c.set_timeout(5.0); c.get_server_version()" 2>/dev/null && break
      sleep 5
    done
    if $PY -m w3d.cli run --only collect "$cfg"; then exit 0; fi
    echo "[entry] collect attempt $attempt failed; restarting the CARLA server" >&2
    stop_server
  done
  exit 1
fi
if [[ "$env_name" == luanti ]]; then
  exec xvfb-run -a $PY -m w3d.cli run --only collect "$cfg"
fi
exec $PY -m w3d.cli run --only collect "$cfg"
