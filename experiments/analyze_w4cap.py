"""Capacity test in RL on TypedRecall (horizons [1,3,8,20], 8 agents, 20 seeds per method).
Per condition: per-agent final return (IQM, mean, sd), probability of improvement, and the paired-free
difference of means per-type - shared with a bootstrap CI. Then the capacity interaction predicted by
Proposition 2: the per-type advantage over shared-learnable decay at 1 head minus that at 4 heads
(cue_prob 0.1). Reference: oracle 50 per agent; memoryless bound computed analytically.
Run from the repository root: python experiments/analyze_w4cap.py"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_respawn_fixed import fmt_p, iqm, prob_improve, returns  # noqa: E402

HOR, M, T = [1, 3, 8, 20], 4, 50
RNG = np.random.default_rng(0)


def memoryless(p):  # per-agent return of the best policy that sees only the current timestep
    per_step = [p + (1 - p) * max((1 - p) ** L, (1 - (1 - p) ** L) / M) for L in HOR]
    return T * float(np.mean(per_step))


def diff_ci(a, b):
    bs = [RNG.choice(a, len(a)).mean() - RNG.choice(b, len(b)).mean() for _ in range(5000)]
    return a.mean() - b.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


data = {}
for c, p in (("c01_h1", 0.1), ("c01_h4", 0.1), ("c03_h1", 0.3)):
    src = Path(f"Mava/results_w4_cap/{c}/json")
    data[c] = {m: returns(src, m) for m in ("pertype_lam0", "shared_tied", "film")}
    print(f"\n== {c}  (oracle 50, memoryless ~{memoryless(p):.1f})")
    for m, v in data[c].items():
        if len(v):
            print(f"  {m:<13} n={len(v):>2}  IQM {iqm(v):6.2f}  mean {v.mean():6.2f}  sd {v.std():5.2f}  min {v.min():6.2f}")
    d = data[c]
    for a, b in (("pertype_lam0", "shared_tied"), ("pertype_lam0", "film"), ("shared_tied", "film")):
        if len(d[a]) and len(d[b]):
            m_, lo, hi = diff_ci(d[a], d[b])
            print(f"  P({a} > {b}) = {fmt_p(prob_improve(d[a], d[b]))}   mean diff {m_:+.2f} [{lo:+.2f}, {hi:+.2f}]")

a1, s1 = data["c01_h1"]["pertype_lam0"], data["c01_h1"]["shared_tied"]
a4, s4 = data["c01_h4"]["pertype_lam0"], data["c01_h4"]["shared_tied"]
if min(map(len, (a1, s1, a4, s4))):
    bs = [(RNG.choice(a1, len(a1)).mean() - RNG.choice(s1, len(s1)).mean())
          - (RNG.choice(a4, len(a4)).mean() - RNG.choice(s4, len(s4)).mean()) for _ in range(5000)]
    g = (a1.mean() - s1.mean()) - (a4.mean() - s4.mean())
    print(f"\n== capacity interaction (cue 0.1): gap(1 head) - gap(4 heads) = {g:+.2f} "
          f"[{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}]")
