#!/bin/bash
# Cost benchmarks of the paper (Tables cost-types and cost-n), run on an otherwise idle GPU, one
# configuration at a time, each in a fresh process for a clean peak-memory reading.
#  1. cost vs number of types G (bench_types.py): Sable-Pad, fast and per-bank, G in {1,2,4,8,16}
#  2. memory/time vs number of agents N (bench_n.py "mem" mode): HetSable / Sable-Pad with a fixed
#     chunk of 256 agents, MAT (no chunking), N in {256, 1024, 4096, 16384}, forward and gradient step.
# Output: experiments/bench_idle_types.jsonl, experiments/bench_idle_n.jsonl; summarise with
#   python experiments/summarize_bench_idle.py experiments/bench_idle_types.jsonl \
#          experiments/bench_idle_n.jsonl experiments/mixed_ppo_seeds.jsonl
# Repository root (holds Mava/ and experiments/); override with HETSABLE_HOME.
HETSABLE_HOME="${HETSABLE_HOME:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && d=$PWD; while [ ! -d "$d/Mava" ] && [ "$d" != / ]; do d=$(dirname "$d"); done; echo "$d")}"
PY="${PY:-python}"  # Python of the environment with Mava installed
R=$HETSABLE_HOME/experiments
cd $HETSABLE_HOME/Mava
export PYTHONPATH=. CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} XLA_PYTHON_CLIENT_PREALLOCATE=false
run() {  # run <outfile> <timeout_s> <script> <args...>
  out=$1; to=$2; shift 2
  line=$(timeout $to $PY "$@" 2>>$R/bench_idle.err | grep '^{' | tail -1)
  if [ -n "$line" ]; then echo "$line" >> $out; else echo "{\"cfg\": \"$*\", \"error\": \"no output (timeout or crash)\"}" >> $out; fi
  echo "$(date +%T) done: $*" >> $R/bench_idle.log
}
: > $R/bench_idle_types.jsonl; : > $R/bench_idle_n.jsonl; : > $R/bench_idle.log; : > $R/bench_idle.err
run $R/bench_idle_types.jsonl 3600 $R/bench_types.py pad 1
for G in 1 2 4 8 16; do run $R/bench_idle_types.jsonl 5400 $R/bench_types.py fast $G; done
for G in 1 2 4 8 16; do run $R/bench_idle_types.jsonl 5400 $R/bench_types.py banks $G; done
for N in 256 1024 4096 16384; do
  for mode in fwd grad; do
    for m in het pad; do run $R/bench_idle_n.jsonl 3600 $R/bench_n.py mem $m $N 256 $mode; done
    [ $N -le 4096 ] && run $R/bench_idle_n.jsonl 3600 $R/bench_n.py mem mat $N 0 $mode
  done
done
echo BENCH_IDLE_DONE >> $R/bench_idle.log
