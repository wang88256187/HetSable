#!/bin/bash
# Repository root (holds Mava/ and experiments/); override with HETSABLE_HOME.
HETSABLE_HOME="${HETSABLE_HOME:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && d=$PWD; while [ ! -d "$d/Mava" ] && [ "$d" != / ]; do d=$(dirname "$d"); done; echo "$d")}"
PY="${PY:-python}"  # Python of the environment with Mava installed
# After the SMAX-HC queue: learned decays and per-type truncation on the per-type checkpoints.
# Each truncation process writes its own file (parallel appends to one file interleave lines).
R=$HETSABLE_HOME/experiments
until grep -qs QUEUE_DONE $R/logs_w3hc/progress.txt; do sleep 300; done
cd $HETSABLE_HOME
XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=0 $PY $R/kappa_readout.py w3hc_3s5z_vs_3s6z_pertype_lam0 2>&1 | grep -v -i warn > $R/kappa_w3hc.txt
cd Mava
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=.
CUDA_VISIBLE_DEVICES=0 $PY $R/trunc_eval_gen.py w3hc_3s5z_vs_3s6z_pertype_lam0 0,1,2 "env=smax env.scenario.task_name=3s5z_vs_3s6z +env.hide_cooldown=True" 2>/dev/null | grep '^{' > $R/trunc_w3hc_a.jsonl &
CUDA_VISIBLE_DEVICES=1 $PY $R/trunc_eval_gen.py w3hc_3s5z_vs_3s6z_pertype_lam0 3,4 "env=smax env.scenario.task_name=3s5z_vs_3s6z +env.hide_cooldown=True" 2>/dev/null | grep '^{' > $R/trunc_w3hc_b.jsonl &
wait
cat $R/trunc_w3hc_a.jsonl $R/trunc_w3hc_b.jsonl > $R/trunc_w3hc.jsonl
echo DONE > $R/trunc_w3hc_done.txt
