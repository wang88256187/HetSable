#!/bin/bash
# Repository root (holds Mava/ and experiments/); override with HETSABLE_HOME.
HETSABLE_HOME="${HETSABLE_HOME:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && d=$PWD; while [ ! -d "$d/Mava" ] && [ "$d" != / ]; do d=$(dirname "$d"); done; echo "$d")}"
PY="${PY:-python}"  # Python of the environment with Mava installed
# After the A1/A2 queue: learned decays and per-type truncation on the per-type checkpoints.
R=$HETSABLE_HOME/experiments
until grep -qs QUEUE_DONE $R/logs_w3la/progress.txt; do sleep 300; done
cd $HETSABLE_HOME
for v in A1 A2; do
  XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=0 $PY $R/kappa_readout.py w3${v}_3s5z_vs_3s6z_pertype_lam0 2>&1 | grep -v -i warn > $R/kappa_w3$v.txt
done
cd Mava
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=.
E1="env=smax env.scenario.task_name=3s5z_vs_3s6z +env.hide_cooldown=True +env.last_action=True"
E2="$E1 +env.kwargs.unit_type_weapon_cooldowns=[0.61,1.07,3.74,0.86,0.5,0.59]"
for v in A1 A2; do
  [ $v = A1 ] && E="$E1" || E="$E2"
  CUDA_VISIBLE_DEVICES=0 $PY $R/trunc_eval_gen.py w3${v}_3s5z_vs_3s6z_pertype_lam0 0,1,2 "$E" 2>/dev/null | grep '^{' > $R/trunc_w3${v}_a.jsonl &
  CUDA_VISIBLE_DEVICES=1 $PY $R/trunc_eval_gen.py w3${v}_3s5z_vs_3s6z_pertype_lam0 3,4 "$E" 2>/dev/null | grep '^{' > $R/trunc_w3${v}_b.jsonl &
  wait
  cat $R/trunc_w3${v}_a.jsonl $R/trunc_w3${v}_b.jsonl > $R/trunc_w3$v.jsonl
done
echo DONE > $R/trunc_w3la_done.txt
