"""Week-2 SMAX at 20M steps (frozen code), maps 2s3z, 3s5z, 3s5z_vs_3s6z, 10 seeds.
Final absolute-metric win rate and return; IQM and probability of improvement (5000-resample
bootstrap 95% CI). Sable-Pad on 3s5z is reused from results_fixB/smax20M (vanilla Sable).
Run from the repository root."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import json  # noqa: E402

import numpy as np  # noqa: E402
from analyze_respawn_fixed import iqm, leaf, prob_improve  # noqa: E402


def returns(json_dir, method, key="win_rate"):
    """Final absolute-metric win rate (default) per seed; exact method-prefix match."""
    out = []
    for d in sorted(Path(json_dir).glob(f"{method}_seed*")):
        p = d / "metrics.json"
        if not p.exists() or not d.name[len(method):].startswith("_seed"):
            continue
        try:
            am = leaf(json.load(open(p)))["absolute_metrics"]
        except (KeyError, json.JSONDecodeError, StopIteration):
            continue
        if key in am:
            out.append(float(np.mean(am[key])))
    return np.array(out)

M = Path("Mava")
METHODS = ["pertype_lam0", "film", "sable_sep", "sable_pad"]
for mp in ("2s3z", "3s5z", "3s5z_vs_3s6z"):
    data = {}
    for m in METHODS:
        src = M / f"results_w2_smax/{mp}/json"
        if mp == "3s5z" and m == "sable_pad":
            src = M / "results_fixB/smax20M/3s5z/json"
        data[m] = returns(src, m)
    print(f"\n=== {mp} ===")
    for m, v in data.items():
        if len(v):
            print(f"  {m:<14} n={len(v):>2}  IQM {iqm(v):7.3f}  mean {v.mean():7.3f}  sd {v.std():6.3f}")
    for a, b in [("pertype_lam0", "film"), ("pertype_lam0", "sable_pad"), ("pertype_lam0", "sable_sep"),
                 ("film", "sable_pad"), ("sable_sep", "sable_pad")]:
        if len(data[a]) and len(data[b]):
            p = prob_improve(data[a], data[b])
            sig = " *" if p[1] > 0.5 or p[2] < 0.5 else ""
            print(f"    P({a} > {b}) = {p[0]:.2f} [{p[1]:.2f},{p[2]:.2f}]{sig}")
