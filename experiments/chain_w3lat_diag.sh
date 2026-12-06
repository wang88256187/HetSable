#!/bin/bash
# Repository root (holds Mava/ and experiments/); override with HETSABLE_HOME.
HETSABLE_HOME="${HETSABLE_HOME:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && d=$PWD; while [ ! -d "$d/Mava" ] && [ "$d" != / ]; do d=$(dirname "$d"); done; echo "$d")}"
PY="${PY:-python}"  # Python of the environment with Mava installed
# After the Latency-LBF queue: learned decays and per-type truncation on the per-type checkpoints,
# for all four conditions (visible-queue conditions are the control).
R=$HETSABLE_HOME/experiments
until grep -qs QUEUE_DONE $R/logs_w3lat/progress.txt; do sleep 300; done
cd $HETSABLE_HOME
CONDS="d4_hid d8_hid d4_vis d8_vis"
for c in $CONDS; do
  XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=0 $PY $R/kappa_readout.py w3lat_${c}_pertype_lam0 2>&1 | grep -v -i warn > $R/kappa_w3lat_$c.txt
done
cd Mava
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=.
for c in $CONDS; do
  D=${c:1:1}; [ ${c#*_} = vis ] && QV=True || QV=False
  E="env=hetero_lbf env.heterogeneity.type_fov=[10.0,1.0] env.heterogeneity.food_respawn=True +env.heterogeneity.type_delay=[0,$D] +env.heterogeneity.queue_visible=$QV"
  CUDA_VISIBLE_DEVICES=0 $PY $R/trunc_eval_gen.py w3lat_${c}_pertype_lam0 0,1,2 "$E" 2>/dev/null | grep '^{' > $R/trunc_w3lat_${c}_a.jsonl &
  CUDA_VISIBLE_DEVICES=1 $PY $R/trunc_eval_gen.py w3lat_${c}_pertype_lam0 3,4 "$E" 2>/dev/null | grep '^{' > $R/trunc_w3lat_${c}_b.jsonl &
  wait
  cat $R/trunc_w3lat_${c}_a.jsonl $R/trunc_w3lat_${c}_b.jsonl > $R/trunc_w3lat_$c.jsonl
done
echo DONE > $R/trunc_w3lat_done.txt
