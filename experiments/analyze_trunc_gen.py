"""Analyse trunc_eval_gen.py output: change in win rate / return when bank g (or all banks) is
zeroed every L steps, relative to the untruncated baseline of the same seed (paired). Reports the
mean change over seeds with a 5000-resample percentile bootstrap 95% CI.
Usage: python analyze_trunc_gen.py trunc_w2_smax.jsonl
"""
import json
import sys
from collections import defaultdict

import numpy as np

rows, n_bad = [], 0
for l in open(sys.argv[1]):  # parallel writers can interleave lines; skip the broken ones
    try:
        rows.append(json.loads(l))
    except json.JSONDecodeError:
        n_bad += 1
print(f"{len(rows)} records, {n_bad} broken lines skipped")
base = {(r["prefix"], r["seed"]): r for r in rows if r["L"] == 0}
delta = defaultdict(lambda: defaultdict(list))  # prefix -> (bank, L) -> [(dwin, dret)]
for r in rows:
    if r["L"] == 0 or (r["prefix"], r["seed"]) not in base:
        continue
    b = base[(r["prefix"], r["seed"])]
    delta[r["prefix"]][(r["bank"], r["L"])].append(
        (r["win_rate"] - b["win_rate"], r["return_mean"] - b["return_mean"]))


def ci(x, rng=np.random.default_rng(0)):
    x = np.asarray(x)
    bs = rng.choice(x, (5000, len(x))).mean(1)
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


for prefix in sorted(delta):
    bl = [base[k] for k in base if k[0] == prefix]
    print(f"\n== {prefix}  (n={len(bl)} seeds; baseline win {np.mean([b['win_rate'] for b in bl]):.3f}, "
          f"return {np.mean([b['return_mean'] for b in bl]):.3f}, "
          f"episodes/seed {np.mean([b['episodes'] for b in bl]):.0f})")
    print(f"{'bank':>6} {'L':>3}  {'d win [95% CI]':>28}  {'d return [95% CI]':>28}")
    for (bank, L) in sorted(delta[prefix], key=lambda k: (k[0], k[1])):
        d = np.array(delta[prefix][(bank, L)])
        w, r = ci(d[:, 0]), ci(d[:, 1])
        sig = lambda c: "*" if c[1] > 0 or c[2] < 0 else " "
        print(f"{bank:>6} {L:>3}  {w[0]:+.3f} [{w[1]:+.3f}, {w[2]:+.3f}]{sig(w)}      "
              f"{r[0]:+.3f} [{r[1]:+.3f}, {r[2]:+.3f}]{sig(r)}")
