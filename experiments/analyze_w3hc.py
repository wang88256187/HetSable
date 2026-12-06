"""Week-3 feasibility: SMAX with hidden weapon cooldowns (SMAX-HC) vs visible cooldowns, on
3s5z_vs_3s6z, same seeds (0-4) and settings. For each method: final absolute-metric win rate and the
mean evaluation win rate over training (area under the learning curve, AUC), visible vs hidden,
and the paired per-seed change hidden - visible (5000-resample bootstrap 95% CI). Then the
probability of improvement between methods under hidden cooldowns.
Run from the repository root: python analyze_w3hc.py [hc|A1|A2]."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
from analyze_respawn_fixed import iqm, leaf, prob_improve  # noqa: E402

MAP = "3s5z_vs_3s6z"
VAR = sys.argv[1] if len(sys.argv) > 1 else "hc"  # hc | A1 (+ last action) | A2 (+ last action, stalker cd x2)
SRC = {"visible": Path(f"Mava/results_w2_smax/{MAP}/json"), "hidden": Path(f"Mava/results_w3_{VAR}/{MAP}/json")}
print(f"variant {VAR}: 'visible' = original SMAX (cooldown visible, no last action)")
METHODS = ["pertype_lam0", "film", "sable_pad"]
SEEDS = range(5)


def load(src, method, seed):
    p = src / f"{method}_seed{seed}" / "metrics.json"
    if not p.exists():
        return None
    try:
        d = leaf(json.load(open(p)))
        final = float(np.mean(d["absolute_metrics"]["win_rate"]))
        curve = [float(np.mean(v["win_rate"])) for k, v in d.items() if k.startswith("step_")]
        return final, float(np.mean(curve))
    except (KeyError, json.JSONDecodeError, StopIteration):
        return None


def ci(x, rng=np.random.default_rng(0)):
    x = np.asarray(x)
    bs = rng.choice(x, (5000, len(x))).mean(1)
    return x.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


final = {}
for m in METHODS:
    print(f"\n== {m}")
    vals = {c: {s: load(SRC[c], m, s) for s in SEEDS} for c in SRC}
    for c in SRC:
        v = np.array([x for x in vals[c].values() if x is not None])
        if len(v):
            print(f"  {c:<8} n={len(v)}  final IQM {iqm(v[:, 0]):6.2f} mean {v[:, 0].mean():6.2f} "
                  f"sd {v[:, 0].std():5.2f} | AUC mean {v[:, 1].mean():6.2f}")
    paired = [(vals["hidden"][s][0] - vals["visible"][s][0], vals["hidden"][s][1] - vals["visible"][s][1])
              for s in SEEDS if vals["hidden"][s] and vals["visible"][s]]
    if paired:
        d = np.array(paired)
        f, a = ci(d[:, 0]), ci(d[:, 1])
        print(f"  hidden - visible (paired, n={len(d)}): final {f[0]:+.2f} [{f[1]:+.2f}, {f[2]:+.2f}]  "
              f"AUC {a[0]:+.2f} [{a[1]:+.2f}, {a[2]:+.2f}]")
    final[m] = np.array([x[0] for x in vals["hidden"].values() if x is not None])

print("\n== hidden cooldowns: P(a > b) on final win rate")
for a, b in [("pertype_lam0", "film"), ("pertype_lam0", "sable_pad"), ("film", "sable_pad")]:
    if len(final[a]) and len(final[b]):
        p = prob_improve(final[a], final[b])
        print(f"  P({a} > {b}) = {p[0]:.2f} [{p[1]:.2f}, {p[2]:.2f}]")
