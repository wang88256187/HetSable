"""Confirmatory run on TypedRecall (cue_prob 0.1, 1 head, seeds 20-39, 3000 updates; comparison
fixed before launch). Per method: per-agent final return (IQM, mean, sd); primary comparison
P(per-type decay > shared learnable decay) and the difference of means, with FiLM-only (fixed
decay) as reference. 5000-resample bootstrap 95% CIs.
Run from the repository root: python experiments/analyze_w5conf.py [Mava/results_w5_conf/json]"""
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


src = Path(sys.argv[1] if len(sys.argv) > 1 else "Mava/results_w5_conf/json")
d = {m: returns(src, m) for m in ("pertype_lam0", "shared_tied", "film")}
print(f"\n== confirmatory run, cue 0.1, 1 head  (oracle 50, memoryless ~{memoryless(0.1):.1f})")
for m, v in d.items():
    if len(v):
        print(f"  {m:<13} n={len(v):>2}  IQM {iqm(v):6.2f}  mean {v.mean():6.2f}  sd {v.std():5.2f}  min {v.min():6.2f}")
for a, b in (("pertype_lam0", "shared_tied"), ("pertype_lam0", "film"), ("shared_tied", "film")):
    if len(d[a]) and len(d[b]):
        m_, lo, hi = diff_ci(d[a], d[b])
        print(f"  P({a} > {b}) = {fmt_p(prob_improve(d[a], d[b]))}   mean diff {m_:+.2f} [{lo:+.2f}, {hi:+.2f}]")
