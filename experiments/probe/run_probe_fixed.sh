#!/bin/bash
# Repository root (holds Mava/ and experiments/); override with HETSABLE_HOME.
HETSABLE_HOME="${HETSABLE_HOME:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && d=$PWD; while [ ! -d "$d/Mava" ] && [ "$d" != / ]; do d=$(dirname "$d"); done; echo "$d")}"
PY="${PY:-python}"  # Python of the environment with Mava installed
# Rerun the decay probe with the fixed decay_matrix (clamped exponent, no NaN gradients).
# Same protocol and seeds as experiments/probe (8 seeds); outputs stay in probe_fixed/.
# Runs alongside the HeteroLBF queue on our server, so jobs go one GPU each, one after another.
cd $HETSABLE_HOME/experiments/probe_fixed
PY=../$PY
export XLA_PYTHON_CLIENT_PREALLOCATE=false
CAP=sable_pad,hetsable_film,film_shared_learn,film_oracle_bank,film_gla,hetsable_full,full_two_sided
(
  for h in 1 2 4; do
    CUDA_VISIBLE_DEVICES=0 PROBE_NHEAD=$h $PY tcm_controls.py 8 $CAP capacity > log_capacity_H$h.txt 2>&1
  done
  CUDA_VISIBLE_DEVICES=0 $PY tcm_sweep2.py 8 > tcm_sweep2.log 2>&1
) &
CUDA_VISIBLE_DEVICES=1 $PY tcm_controls.py 8 all divergence > log_divergence.txt 2>&1 &
wait
echo PROBE_FIXED_DONE > probe_done.txt
