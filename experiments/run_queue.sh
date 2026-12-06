#!/bin/bash
# Repository root (holds Mava/ and experiments/); override with HETSABLE_HOME.
HETSABLE_HOME="${HETSABLE_HOME:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && d=$PWD; while [ ! -d "$d/Mava" ] && [ "$d" != / ]; do d=$(dirname "$d"); done; echo "$d")}"
PY="${PY:-python}"  # Python of the environment with Mava installed
# Generic GPU job queue used for all MARL runs in the paper.
# Usage: run_queue.sh JOBS_FILE LOG_DIR [PER_GPU]
# Each JOBS_FILE line: "<run_name> <module> <hydra overrides...>". A run counts as done only if
# its log contains "experiment completed"; completed runs are skipped, so the queue is resumable.
# Every run goes through run_with_shim.py (patches jax.monitoring for the installed orbax).
set -uo pipefail
set -f  # overrides like type_fov=[4.0,4.0] must not be glob-expanded
ROOT=$HETSABLE_HOME
cd "$ROOT/Mava"
JOBS=$1; LOG=$2; PER_GPU=${3:-3}; NGPU=${NGPU:-4}  # number of GPUs
mkdir -p "$LOG"

run_one() {  # args: slot name module overrides...
  local slot=$1 name=$2 module=$3; shift 3
  local logf="$LOG/${name}.log"
  CUDA_VISIBLE_DEVICES=$((slot % NGPU)) XLA_PYTHON_CLIENT_PREALLOCATE=false \
    "$PY" "$ROOT/experiments/run_with_shim.py" "$module" "$@" \
    logger.loggers.tensorboard.enabled=False logger.loggers.neptune.enabled=False \
    > "$logf" 2>&1
  local rc=$?
  # Hydra can swallow a crash with exit 0; only a "completed" log counts as success.
  grep -q "experiment completed" "$logf" || rc=${rc/#0/99}
  echo "[$(date +%T)] done $name (exit $rc)" >> "$LOG/progress.txt"
}

echo "[$(date +%T)] queue: $(wc -l < "$JOBS") jobs, $((NGPU * PER_GPU)) workers"
i=0
while read -r name module args; do
  [ -z "$name" ] && continue
  grep -qs "experiment completed" "$LOG/${name}.log" && continue
  while (( $(jobs -rp | wc -l) >= NGPU * PER_GPU )); do wait -n; done
  # shellcheck disable=SC2086
  run_one $i "$name" "$module" $args &
  i=$((i + 1))
done < "$JOBS"
wait
echo "[$(date +%T)] QUEUE_DONE" | tee -a "$LOG/progress.txt"
