"""Mixed discrete/continuous team (paper appendix): sequential_mixed_demo.py with 5 seeds,
wall-clock time per PPO update, and JSON output.

Task SequentialMixedTracking (N=4, two types, T=8 steps): type 0 (discrete, 3 actions) announces
a mode, type 1 (continuous, 3-d) tracks a random-walk target. HetMixedNetwork gives each type its
own action head (Categorical / tanh-Gaussian) in one autoregressive network. The reference is the
same network with discrete heads for both types (one action modality, as Sable-Pad and MAT
require), whose best possible return is single_modality_ceiling().
Run from Mava/ with PYTHONPATH=.: python ../experiments/mixed_ppo_seeds.py mixed_ppo_seeds.jsonl
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sequential_mixed_demo as d  # noqa: E402

out = sys.argv[1]
ceil = d.single_modality_ceiling()
with open(out, "w") as f:
    f.write(json.dumps({"ceiling_single_modality": ceil, "max": 2.0}) + "\n")
for s in range(5):
    for mods, label in ((("discrete", "continuous"), "mixed"), (("discrete", "discrete"), "single")):
        t0 = time.time()
        r = d.train(mods, f"{label} seed{s}", seed=s)
        el = time.time() - t0
        with open(out, "a") as f:
            f.write(json.dumps({"method": label, "seed": s, "final_reward": r, "seconds": el,
                                "iters": 600}) + "\n")
print("MIXED_DONE")
