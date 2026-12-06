#!/bin/bash
# Repository root (holds Mava/ and experiments/); override with HETSABLE_HOME.
HETSABLE_HOME="${HETSABLE_HOME:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && d=$PWD; while [ ! -d "$d/Mava" ] && [ "$d" != / ]; do d=$(dirname "$d"); done; echo "$d")}"
PY="${PY:-python}"  # Python of the environment with Mava installed
# After the week-2 queue: learned-decay readout and per-type truncation on the SMAX per-type
# (lambda 0) checkpoints, 10 seeds per map, split over the two GPUs.
R=$HETSABLE_HOME/experiments
until grep -qs QUEUE_DONE $R/logs_w2/progress.txt; do sleep 300; done
cd $HETSABLE_HOME/Mava
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=.
PY=$PY
CUDA_VISIBLE_DEVICES=0 $PY $R/kappa_readout.py w2smax_2s3z_pertype_lam0 w2smax_3s5z_pertype_lam0 w2smax_3s5z_vs_3s6z_pertype_lam0 > $R/kappa_w2_smax.txt 2>&1
i=0
for map in 2s3z 3s5z 3s5z_vs_3s6z; do
  for half in 0,1,2,3,4 5,6,7,8,9; do
    CUDA_VISIBLE_DEVICES=$((i % 2)) $PY $R/trunc_eval_gen.py w2smax_${map}_pertype_lam0 $half "env=smax env.scenario.task_name=$map" 2>/dev/null | grep '^{' >> $R/trunc_w2_smax.jsonl &
    i=$((i + 1))
    (( i % 2 == 0 )) && wait
  done
done
wait
echo DONE > $R/trunc_w2_smax_done.txt
