#!/bin/bash
# Repository root (holds Mava/ and experiments/); override with HETSABLE_HOME.
HETSABLE_HOME="${HETSABLE_HOME:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && d=$PWD; while [ ! -d "$d/Mava" ] && [ "$d" != / ]; do d=$(dirname "$d"); done; echo "$d")}"
PY="${PY:-python}"  # Python of the environment with Mava installed
# After the capacity queue: learned decays for per-type and shared-learnable runs in every condition,
# and per-type truncation of the per-type runs at cue_prob 0.1 with 1 head.
R=$HETSABLE_HOME/experiments
until grep -qs QUEUE_DONE $R/logs_w4cap/progress.txt; do sleep 300; done
cd $HETSABLE_HOME
for c in c01_h1 c01_h4 c03_h1; do
  for m in pertype_lam0 shared_tied; do
    XLA_PYTHON_CLIENT_PREALLOCATE=false CUDA_VISIBLE_DEVICES=0 $PY $R/kappa_readout.py w4cap_${c}_$m 2>&1 | grep -v -i warn > $R/kappa_w4cap_${c}_$m.txt
  done
done
cd Mava
export XLA_PYTHON_CLIENT_PREALLOCATE=false PYTHONPATH=.
E="env=typed_recall env.aggregate_rewards=False env.kwargs.cue_prob=0.1 network.net_config.n_head=1"
CUDA_VISIBLE_DEVICES=0 $PY $R/trunc_eval_gen.py w4cap_c01_h1_pertype_lam0 0,1,2,3,4,5,6,7,8,9 "$E" 2>/dev/null | grep '^{' > $R/trunc_w4cap_a.jsonl &
CUDA_VISIBLE_DEVICES=1 $PY $R/trunc_eval_gen.py w4cap_c01_h1_pertype_lam0 10,11,12,13,14,15,16,17,18,19 "$E" 2>/dev/null | grep '^{' > $R/trunc_w4cap_b.jsonl &
wait
cat $R/trunc_w4cap_a.jsonl $R/trunc_w4cap_b.jsonl > $R/trunc_w4cap.jsonl
echo DONE > $R/trunc_w4cap_done.txt
