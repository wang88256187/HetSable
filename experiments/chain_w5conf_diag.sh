#!/bin/bash
# Repository root (holds Mava/ and experiments/); override with HETSABLE_HOME.
HETSABLE_HOME="${HETSABLE_HOME:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && d=$PWD; while [ ! -d "$d/Mava" ] && [ "$d" != / ]; do d=$(dirname "$d"); done; echo "$d")}"
PY="${PY:-python}"  # Python of the environment with Mava installed
# After the confirmatory queue: kappa readout (per-type, shared) and per-type truncation of the per-type runs.
R=$HETSABLE_HOME/experiments
until grep -qs QUEUE_DONE $R/logs_w5conf/progress.txt; do sleep 300; done
cd $HETSABLE_HOME
for m in pertype_lam0 shared_tied; do
  XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=0 $PY $R/kappa_readout.py w5conf_$m 2>&1 | grep -v -i warn > $R/kappa_w5conf_$m.txt
done
cd Mava
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=.
E="env=typed_recall env.aggregate_rewards=False env.kwargs.cue_prob=0.1 network.net_config.n_head=1"
CUDA_VISIBLE_DEVICES=0 $PY $R/trunc_eval_gen.py w5conf_pertype_lam0 20,21,22,23,24,25,26,27,28,29 "$E" 2>/dev/null | grep '^{' > $R/trunc_w5conf_a.jsonl &
CUDA_VISIBLE_DEVICES=1 $PY $R/trunc_eval_gen.py w5conf_pertype_lam0 30,31,32,33,34,35,36,37,38,39 "$E" 2>/dev/null | grep '^{' > $R/trunc_w5conf_b.jsonl &
wait
cat $R/trunc_w5conf_a.jsonl $R/trunc_w5conf_b.jsonl > $R/trunc_w5conf.jsonl
echo DONE > $R/trunc_w5conf_done.txt
