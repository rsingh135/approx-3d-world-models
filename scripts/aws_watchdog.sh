#!/usr/bin/env bash
# Runs ON a w3d AWS instance (started by scripts/aws_launch.sh). Keeps results safe and stops the
# bill without anyone watching:
#   - each time an orx run on the box finishes (<orx runs dir>/<run>/exit_code or, in current orx, exit.json appears), upload it
#   - power off (instance-initiated shutdown = terminate) after uploading, when
#       a) every run has finished and no new run started for GRACE_MIN minutes, or
#       b) no run ever started, setup is not running, and the GPU sat idle for IDLE_MIN minutes, or
#       c) MAX_HOURS passed since the watchdog started (hung job backstop)
#   - never power off after a failed upload: retry every 10 minutes until it succeeds (or MAX_HOURS)
#
#   bash scripts/aws_watchdog.sh <name> <bucket>
# Uploads: s3://<bucket>/runs/<name>/orx (orx run dirs: log, exit_code),
#          s3://<bucket>/runs/<name>/cache_runs (trained weights, pipeline; no optimizer state),
#          s3://<bucket>/runs/<name>/rollouts (generated eval videos, per-level metrics),
#          s3://<bucket>/runs/<name>/provenance.json (git commit, AMI, instance type, GPU, start time),
#          s3://<bucket>/cache/{episodes,labels,pixel_vae} (shared; aws_launch.sh restores them on new
#          boxes; pixel_vae: the fine-tuned weights only, not the trainer state or frame arrays),
#          s3://<bucket>/runs/<name>/{gpumem.csv,setup.log,watchdog.log}
set -uo pipefail
name=${1:?name}; bucket=${2:?bucket}
GRACE_MIN=${GRACE_MIN:-20}; IDLE_MIN=${IDLE_MIN:-60}; MAX_HOURS=${MAX_HOURS:-48}
cache=$HOME/w3d/cache; log=$HOME/watchdog.log
# orx run dirs: ~/.orx/engine/runs on current orx, ~/.orx/runs before. Re-resolved every loop: the
# dir appears only when the first run starts (a box once ran 15 min with the watchdog looking at
# the old path and would have powered off mid-training at the idle limit).
runs_dir() { local d; for d in "$HOME/.orx/engine/runs" "$HOME/.orx/runs"; do [ -d "$d" ] && { echo "$d"; return; }; done; echo "$HOME/.orx/runs"; }
runs=$(runs_dir)
dest=s3://$bucket/runs/$name

say() { echo "[watchdog] $(date -u +%FT%TZ) $*" >>"$log"; }

upload() {
  local ok=0
  [ -d "$runs" ] && { aws s3 sync "$runs" "$dest/orx" --only-show-errors || ok=1; }
  [ -d "$cache/runs" ] && { aws s3 sync "$cache/runs" "$dest/cache_runs" --only-show-errors \
      --exclude '*optimizer*' --exclude '*scheduler*' --exclude '*random_states*' || ok=1; }
  # eval rollouts (generated videos, per-level metrics) live outside the run dir: C.cache_root()/rollouts
  [ -d "$cache/rollouts" ] && { aws s3 sync "$cache/rollouts" "$dest/rollouts" --only-show-errors || ok=1; }
  [ -f "$HOME/provenance.json" ] && { aws s3 cp "$HOME/provenance.json" "$dest/provenance.json" --only-show-errors || ok=1; }
  for d in episodes labels; do
    [ -d "$cache/$d" ] && { aws s3 sync "$cache/$d" "s3://$bucket/cache/$d" --only-show-errors || ok=1; }
  done
  # fine-tuned pixel VAEs (w3d/pixel_vae.py) are shared by every label rung of an env: one copy,
  # so parallel boxes train against identical weights (carla-pixel-vae 216e66f2 lost its copy)
  [ -d "$cache/pixel_vae" ] && { aws s3 sync "$cache/pixel_vae" "s3://$bucket/cache/pixel_vae" \
      --only-show-errors --exclude '*' --include '*/model.safetensors' --exclude '*/trainer/*' || ok=1; }
  for f in gpumem.csv setup.log; do
    [ -f "$HOME/$f" ] && { aws s3 cp "$HOME/$f" "$dest/$f" --only-show-errors || ok=1; }
  done
  aws s3 cp "$log" "$dest/watchdog.log" --only-show-errors || true
  return $ok
}

poweroff() {
  say "stopping: $1"
  until upload; do
    say "upload failed; retrying in 10 min (box stays up)"
    sleep 600
    (( $(date +%s) - start > (MAX_HOURS + 2) * 3600 )) && { say "upload still failing past cap; powering off"; break; }
  done
  say "upload done; shutdown"
  aws s3 cp "$log" "$dest/watchdog.log" --only-show-errors || true
  sudo shutdown -h now
  exit 0
}

command -v aws >/dev/null || { say "aws cli missing; installing"; python3 -m pip install --user -q awscli; export PATH=$HOME/.local/bin:$PATH; }
start=$(date +%s); idle=0; done_for=0; uploaded=0
say "armed: name=$name grace=${GRACE_MIN}m idle=${IDLE_MIN}m max=${MAX_HOURS}h dest=$dest"

while sleep 60; do
  (( $(date +%s) - start > MAX_HOURS * 3600 )) && poweroff "max ${MAX_HOURS} h reached"
  runs=$(runs_dir)

  active=0; finished=0
  for d in "$runs"/*/; do
    [ -d "$d" ] || continue
    if [ -f "$d/exit_code" ] || [ -f "$d/exit.json" ]; then finished=$((finished + 1)); else active=$((active + 1)); fi
  done
  pgrep -f setup_env.sh >/dev/null && active=$((active + 1))
  # non-orx jobs (data downloads, conversions) keep the box alive while any process has
  # "w3d-job" on its command line, e.g. `bash -c '...' w3d-job`
  pgrep -f w3d-job >/dev/null && active=$((active + 1))

  if (( finished > uploaded )); then  # a run just finished: secure it now, not only at the end
    say "$finished run(s) finished; uploading"
    upload && uploaded=$finished || say "interim upload failed; will retry"
  fi

  if (( active > 0 )); then idle=0; done_for=0; continue; fi
  if (( finished > 0 )); then
    done_for=$((done_for + 1))
    (( done_for >= GRACE_MIN )) && poweroff "all runs finished, nothing new for ${GRACE_MIN} min"
    continue
  fi
  util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1)
  if (( ${util:-0} < 5 )); then idle=$((idle + 1)); else idle=0; fi
  (( idle >= IDLE_MIN )) && poweroff "no run started and GPU idle for ${IDLE_MIN} min"
done
