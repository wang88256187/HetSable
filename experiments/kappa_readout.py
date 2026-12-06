"""[generic: python kappa_readout.py <ckpt_prefix> ...; prefix = checkpoint_uid without _seedN]
Learned decays on the week-1 HeteroLBF extreme checkpoints (types: 0 scout FOV 10, 1 heavy FOV 1).
pertype_lam0: per-type decay kappa_{h,g}; target horizons per type 1, 3, 8, 20 steps.
routed4: per-bank decay kappa_{h,j} of the 4 type-free banks (init spread by linspace(-3,3)).
Prints kappa and time constant -1/ln(kappa) averaged over seeds, per head and per type/bank.
Run from the repository root."""
from pathlib import Path

import jax
import jax.monitoring
import numpy as np

if not hasattr(jax.monitoring, "record_scalar"):
    jax.monitoring.record_scalar = lambda *a, **k: None
import orbax.checkpoint as ocp  # noqa: E402

ROOT = Path("Mava/checkpoints/het_rec_sable")
KMAX = 0.99


def find(tree, name, out):
    if isinstance(tree, dict):
        for k, v in tree.items():
            if k == name:
                out.append(np.asarray(v))
            else:
                find(v, name, out)
    return out


import sys  # noqa: E402
for method in sys.argv[1:]:
    ks = []
    for d in sorted(ROOT.glob(f"{method}_seed*")):
        m = ocp.CheckpointManager(d.resolve(), checkpointers=ocp.PyTreeCheckpointer())
        if m.latest_step() is None:
            continue
        params = m.restore(m.latest_step())["learner_state"]["params"]
        bs, ws = find(params, "decay_base_logits", []), find(params, "decay_type_logits", [])
        # one (b, w) pair per retention block; report each block
        ks.append(np.stack([KMAX / (1 + np.exp(-(b[:, None] + w))) for b, w in zip(bs, ws)]))
    if not ks:
        print(method, "no checkpoints"); continue
    k = np.stack(ks)                                     # (seeds, blocks, heads, G)
    print(f"\n{method}: n={k.shape[0]} seeds, {k.shape[1]} retention blocks, {k.shape[2]} heads, "
          f"{k.shape[3]} types/banks")
    for blk in range(k.shape[1]):
        tau = -1 / np.log(k[:, blk])
        print(f" block {blk}: time constant -1/ln(kappa), mean over seeds (rows=heads, cols=type/bank)")
        for h in range(k.shape[2]):
            print("   h%d " % h + " ".join(f"{x:7.2f}" for x in tau[:, h].mean(0))
                  + "   | sd " + " ".join(f"{x:5.2f}" for x in tau[:, h].std(0)))
        print("   min over heads, mean over seeds: "
              + " ".join(f"{x:6.2f}" for x in tau.min(1).mean(0)))
