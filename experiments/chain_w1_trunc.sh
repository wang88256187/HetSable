#!/bin/bash
# Repository root (holds Mava/ and experiments/); override with HETSABLE_HOME.
HETSABLE_HOME="${HETSABLE_HOME:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && d=$PWD; while [ ! -d "$d/Mava" ] && [ "$d" != / ]; do d=$(dirname "$d"); done; echo "$d")}"
PY="${PY:-python}"  # Python of the environment with Mava installed
# After the week-1 HeteroLBF queue: per-type memory truncation on its extreme-FOV checkpoints
# (16 seeds each). GPU0: per-type lam0 then routed2; GPU1: per-type lam10. -> trunc_w1_results.jsonl
R=$HETSABLE_HOME
until grep -qs QUEUE_DONE $R/experiments/logs_w1_lbf/progress.txt; do sleep 120; done
cd $R/Mava
export PYTHONPATH=$PWD XLA_PYTHON_CLIENT_PREALLOCATE=false
run() {  # gpu prefix [routed]
  CUDA_VISIBLE_DEVICES=$1 ROUTED=$3 $R/$PY -c "
import jax.monitoring, runpy, sys
jax.monitoring.record_scalar = getattr(jax.monitoring, 'record_scalar', None) or (lambda *a, **k: None)
sys.argv = ['trunc_eval_w1.py', '$2', ','.join(map(str, range(16)))]
runpy.run_path('$R/experiments/trunc_eval_w1.py', run_name='__main__')
" 2>> $R/experiments/trunc_w1_stderr.log | grep '^{' >> $R/experiments/trunc_w1_results.jsonl
}
(run 0 w1lbf_extreme_pertype_lam0; run 0 w1lbf_extreme_routed2 2) &
run 1 w1lbf_extreme_pertype_lam10 &
wait
echo TRUNC_W1_DONE > $R/experiments/trunc_w1_done.txt
