"""Week-1 TypedRecall rerun (frozen code: full_typed shuffle, two-sided capped decay, fast banks,
NaN fix). Final absolute-metric per-agent return; IQM and probability of improvement.
Sable-Pad / MAT are reused from results_typed_recall (vanilla Sable, untouched by the fixes).
Reference per-agent returns: oracle 50, best memoryless 25.9, always 'none' 11.0.
Run from the repository root."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_respawn_fixed import iqm, prob_improve, returns  # noqa: E402

NEW = Path("Mava/results_w1_tr/json")
OLD = Path("Mava/results_typed_recall/json")
SRC = {m: NEW for m in ("routed4", "routed2", "pertype_lam0", "pertype_lam10", "shared_tied", "film", "sable_sep")}
SRC.update({"sable_pad": OLD, "mat": OLD})
data = {m: returns(d, m) for m, d in SRC.items()}

print("TypedRecall w1: per-agent return (oracle 50, best memoryless 25.9, always none 11.0)")
for m, v in data.items():
    if len(v):
        print(f"  {m:<14} n={len(v):>2}  IQM {iqm(v):6.2f}  mean {v.mean():6.2f}  sd {v.std():5.2f}"
              f"  min {v.min():6.2f}  max {v.max():6.2f}")
print("P(a > b), bootstrap 95% CI  (* = CI excludes 0.5)")
pairs = [("routed4", b) for b in ("pertype_lam0", "pertype_lam10", "shared_tied", "film", "sable_pad", "mat", "routed2")]
pairs += [(a, b) for a in ("pertype_lam0", "pertype_lam10") for b in ("shared_tied", "film", "sable_pad", "mat")]
pairs += [("pertype_lam0", "sable_sep"), ("sable_sep", "sable_pad"), ("sable_sep", "film"), ("pertype_lam0", "pertype_lam10"), ("routed2", "shared_tied"), ("shared_tied", "film")]
for a, b in pairs:
    p = prob_improve(data[a], data[b])
    sig = " *" if p[1] > 0.5 or p[2] < 0.5 else ""
    print(f"  P({a} > {b}) = {p[0]:.2f} [{p[1]:.2f},{p[2]:.2f}]{sig}")
