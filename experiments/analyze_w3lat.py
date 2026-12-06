"""Week-3 candidate B feasibility: Latency-LBF. For each heavy delay D and method: final
absolute-metric episode return and the mean evaluation return over training (AUC), with the pending
queue visible vs hidden, and the paired per-seed change hidden - visible (5000-resample bootstrap
95% CI). Then the probability of improvement between methods with the queue hidden.
Run from the repository root: python experiments/analyze_w3lat.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from analyze_respawn_fixed import iqm, leaf, prob_improve  # noqa: E402

METHODS = ["pertype_lam0", "film", "sable_pad"]
SEEDS = range(5)


def load(cond, method, seed):
    p = Path(f"Mava/results_w3_lat/{cond}/json/{method}_seed{seed}/metrics.json")
    if not p.exists():
        return None
    try:
        d = leaf(json.load(open(p)))
        final = float(np.mean(d["absolute_metrics"]["mean_episode_return"]))
        curve = [float(np.mean(v["mean_episode_return"])) for k, v in d.items() if k.startswith("step_")]
        return final, float(np.mean(curve))
    except (KeyError, json.JSONDecodeError, StopIteration):
        return None


def ci(x, rng=np.random.default_rng(0)):
    x = np.asarray(x)
    bs = rng.choice(x, (5000, len(x))).mean(1)
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


for D in (4, 8):
    print(f"\n######## heavy delay D = {D} (scouts 0)")
    final = {}
    for m in METHODS:
        vals = {q: {s: load(f"d{D}_{q}", m, s) for s in SEEDS} for q in ("vis", "hid")}
        print(f"== {m}")
        for q in vals:
            v = np.array([x for x in vals[q].values() if x is not None])
            if len(v):
                print(f"  {q}  n={len(v)}  final IQM {iqm(v[:, 0]):.3f} mean {v[:, 0].mean():.3f} sd {v[:, 0].std():.3f}"
                      f" | AUC {v[:, 1].mean():.3f}   per seed {np.round(v[:, 0], 3).tolist()}")
        paired = [(vals["hid"][s][0] - vals["vis"][s][0], vals["hid"][s][1] - vals["vis"][s][1])
                  for s in SEEDS if vals["hid"][s] and vals["vis"][s]]
        if paired:
            d = np.array(paired)
            f, a = ci(d[:, 0]), ci(d[:, 1])
            print(f"  hidden - visible (paired, n={len(d)}): final {f[0]:+.3f} [{f[1]:+.3f}, {f[2]:+.3f}]  "
                  f"AUC {a[0]:+.3f} [{a[1]:+.3f}, {a[2]:+.3f}]")
        final[m] = np.array([x[0] for x in vals["hid"].values() if x is not None])
    print("-- queue hidden: P(a > b) on final return")
    for a, b in [("pertype_lam0", "film"), ("pertype_lam0", "sable_pad"), ("film", "sable_pad")]:
        if len(final[a]) and len(final[b]):
            p = prob_improve(final[a], final[b])
            print(f"  P({a} > {b}) = {p[0]:.2f} [{p[1]:.2f}, {p[2]:.2f}]")
