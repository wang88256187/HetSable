"""Week-1 HeteroLBF-respawn rerun (frozen code: full_typed shuffle, two-sided capped decay, fast
banks, NaN fix), 16 seeds, three FOV levels. Final absolute-metric episode return; IQM and
probability of improvement (5000-resample bootstrap 95% CI). Sable-Pad is vanilla Sable and is
reused from results_fix (unaffected by the fixes). The October one-sided runs (results_fix) are
printed for reference. Run from the repository root."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_respawn_fixed import iqm, prob_improve, returns  # noqa: E402

M = Path("Mava")
LEVELS = {"extreme": ["pertype_lam0", "pertype_lam10", "shared_tied", "film", "routed2", "sable_sep"],
          "mid": ["pertype_lam10", "film"], "homo": ["pertype_lam10", "film"]}
for lvl, methods in LEVELS.items():
    new, old = M / f"results_w1_lbf/respawn_{lvl}/json", M / f"results_fix/respawn_{lvl}/json"
    data = {m: returns(new, m) for m in methods}
    data["sable_pad"] = returns(old, "sable_pad")
    ref = {f"oct_{m}": returns(old, m) for m in ("hetsable", "hetsable_lam0", "hetsable_film",
                                                 "hetsable_sharedecay")}
    print(f"\n=== {lvl} ===")
    for m, v in {**data, **ref}.items():
        if len(v):
            print(f"  {m:<24} n={len(v):>2}  IQM {iqm(v):7.3f}  mean {v.mean():7.3f}  sd {v.std():6.3f}")
    print("  P(a > b), bootstrap 95% CI (* = CI excludes 0.5)")
    for a in methods:
        for b in methods + ["sable_pad"]:
            if a == b or a not in ("pertype_lam0", "pertype_lam10", "routed2", "sable_sep"):
                continue
            if len(data[a]) and len(data[b]):
                p = prob_improve(data[a], data[b])
                sig = " *" if p[1] > 0.5 or p[2] < 0.5 else ""
                print(f"    P({a} > {b}) = {p[0]:.2f} [{p[1]:.2f},{p[2]:.2f}]{sig}")
