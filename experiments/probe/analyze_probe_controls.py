"""Summarise tcm_controls outputs: per-type test MSE (mean and 95% bootstrap CI over seeds),
learned per-type decays, and the Prop. 1 lower bound of the fixed base-decay bank.
Run in the directory holding tcm_controls_*.csv."""
import csv
import glob
from collections import defaultdict

import numpy as np

RNG = np.random.default_rng(0)
T = 64


def base_kappa(n_head):
    return 1 - np.exp(np.linspace(np.log(1 / 32), np.log(1 / 512), n_head))


def prop1_bound(alpha, kappas, warm=8):
    """Prop. 1 bound averaged over the evaluated positions p in [warm, T), with one shared c
    (same computation as make_tcm_fig2.prop_bound)."""
    rows_a, rows_y = [], []
    for p in range(warm, T):
        d = np.arange(1, p + 1)
        rows_a.append(np.stack([k ** d for k in kappas], 1))
        rows_y.append((1 - alpha) * alpha ** d)
    a, y = np.vstack(rows_a), np.concatenate(rows_y)
    c, *_ = np.linalg.lstsq(a, y, rcond=None)
    r = y - a @ c
    return float(r @ r) / (T - warm)


def ci(v):
    v = np.asarray(v)
    boots = [RNG.choice(v, len(v)).mean() for _ in range(5000)]
    return v.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


def load(path):
    rows = list(csv.DictReader(open(path)))
    out = defaultdict(list)
    for r in rows:
        out[(r["method"], float(r["alphaB"]))].append(r)
    return out


for path in sorted(glob.glob("tcm_controls_divergence_H*.csv")):
    data = load(path)
    print(f"\n===== {path}: short-type MSE (type 1), mean [95% CI] over seeds =====")
    alphas = sorted({a for _, a in data}, reverse=True)
    methods = list(dict.fromkeys(m for m, _ in data))
    print(f"  {'method':<26}" + "".join(f"{'aB=' + str(a):>24}" for a in alphas))
    print(f"  {'Prop.1 bound (base bank)':<26}" +
          "".join(f"{prop1_bound(a, base_kappa(4)):>24.4f}" for a in alphas))
    for m in methods:
        cells = []
        for a in alphas:
            mu, lo, hi = ci([float(r["mse_type1"]) for r in data[(m, a)]])
            cells.append(f"{mu:.4f} [{lo:.4f},{hi:.4f}]")
        print(f"  {m:<26}" + "".join(f"{c:>24}" for c in cells))
    print("  learned decay (min over heads) per type at aB=0.4: type A / type B")
    for m in methods:
        rs = data[(m, 0.4)]
        print(f"    {m:<26} {np.mean([float(r['kappa_type0']) for r in rs]):.3f} / "
              f"{np.mean([float(r['kappa_type1']) for r in rs]):.3f}")

for path in sorted(glob.glob("tcm_controls_capacity_H*.csv")):
    data = load(path)
    rows = next(iter(data.values()))
    k = sum(1 for c in rows[0] if c.startswith("mse_type"))
    print(f"\n===== {path}: per-type MSE, K={k} types (alphas 0.95/0.70/0.40/0.15) =====")
    for (m, _), rs in data.items():
        per = [ci([float(r[f"mse_type{i}"]) for r in rs]) for i in range(k)]
        worst = ci([max(float(r[f"mse_type{i}"]) for i in range(k)) for r in rs])
        kap = [np.mean([float(r[f"kappa_type{i}"]) for r in rs]) for i in range(k)]
        print(f"  {m:<20} " + " ".join(f"{p[0]:.4f}" for p in per) +
              f" | mean {np.mean([p[0] for p in per]):.4f} | worst-type {worst[0]:.4f} "
              f"[{worst[1]:.4f},{worst[2]:.4f}] | kappa {np.round(kap, 2).tolist()}")
