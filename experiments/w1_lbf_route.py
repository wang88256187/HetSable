"""Learned read routes of memory routing (routed2) on HeteroLBF-respawn, extreme FOV, per agent
type (eval only). Types: 0 = scout (FOV 10, cannot load), 1 = heavy (FOV 1, loads).
Adapted from w1_tr_route.py (TypedRecall).

The router sees no type label (all agents get label 0); its input is the agent's query features,
and the TypedRecall observation itself contains a type one-hot. If routing learns the types,
agents of different types should put their read weight on banks with different horizons
(target horizons per type 1, 3, 8, 20 steps).

Usage (from Mava/, through run_with_shim.py):
  PYTHONPATH=. python ../experiments/w1_lbf_route.py <seed,...>
Prints, per seed and per retention module, the mean route weights over banks for each type,
the banks' time constants -1/ln(kappa), and the eval return.
"""
import os as _os
# Repository root (holds Mava/ and experiments/); override with HETSABLE_HOME.
_here = _os.path.dirname(_os.path.abspath(__file__))
HETSABLE_HOME = _os.environ.get("HETSABLE_HOME") or next(
    d for d in (_here, _os.path.dirname(_here), _os.path.dirname(_os.path.dirname(_here)))
    if _os.path.isdir(_os.path.join(d, "Mava")))
import json
import sys
from collections import defaultdict
from pathlib import Path

import jax
import jax.monitoring

if not hasattr(jax.monitoring, "record_scalar"):
    jax.monitoring.record_scalar = lambda *a, **k: None
import jax.numpy as jnp  # noqa: E402
import numpy as np
import orbax.checkpoint as ocp
from hydra import compose, initialize_config_dir
from jax import tree
from omegaconf import OmegaConf

from mava.networks import het_retention as HR
from mava.systems.het_sable.anakin import het_rec_sable as H
from mava.utils import make_env as environments

CFG_DIR = _os.path.join(HETSABLE_HOME, "Mava/mava/configs/default")
CKPT_ROOT = _os.path.join(HETSABLE_HOME, "Mava/checkpoints/het_rec_sable")
E, STEPS, KMAX = 64, 100, 0.99
TYPES = np.array([0, 0, 1, 1])
NT = 2
REC = []

_orig_route = HR.TypeConditionedMultiScaleRetention._route


def _route(self, query):
    r = _orig_route(self, query)
    if r is not None:
        tag = "/".join(str(p) for p in self.scope.path)
        jax.debug.callback(lambda x, tag=tag: REC.append((tag, np.asarray(x))), r, ordered=True)
    return r


HR.TypeConditionedMultiScaleRetention._route = _route


def find(t, name, out):
    if isinstance(t, dict):
        for k, v in t.items():
            out.append(np.asarray(v)) if k == name else find(v, name, out)
    return out


def evaluate(seed):
    REC.clear()
    overrides = [
        "env=hetero_lbf", "env.heterogeneity.type_fov=[10.0,1.0]", "env.heterogeneity.food_respawn=True", f"system.seed={seed}", f"arch.num_envs={E}",
        "+system.agent_shuffle=full_typed", "+network.memory_config.two_sided_decay=True",
        "network.memory_config.type_conditioned_decay=True", "+network.memory_config.routed_banks=2",
        "logger.loggers.json.enabled=False", "logger.loggers.tensorboard.enabled=False",
        "logger.loggers.neptune.enabled=False",
    ]
    with initialize_config_dir(config_dir=CFG_DIR, version_base="1.2"):
        cfg = compose(config_name="het_rec_sable.yaml", overrides=overrides)
    OmegaConf.set_struct(cfg, False)
    cfg.logger.system_name = "het_rec_sable"
    env, _ = environments.make(cfg)
    key, net_key = jax.random.split(jax.random.PRNGKey(seed))
    _, act_fn, ls = H.learner_setup(env, (key, net_key), cfg)
    ckpt = Path(CKPT_ROOT) / f"w1lbf_extreme_routed2_seed{seed}"
    mngr = ocp.CheckpointManager(ckpt.resolve(), checkpointers=ocp.PyTreeCheckpointer())
    params = mngr.restore(mngr.latest_step())["learner_state"]["params"]
    assert tree.structure(params) == tree.structure(dict(tree.map(lambda x: x[0, 0], ls.params)))
    hs0 = tree.map(lambda x: x[0, 0], ls.hstates)

    def step_env(carry, t):
        st, ts, hs, ret = carry
        act, _, _, hs = act_fn(params, ts.observation, hs, jax.random.fold_in(jax.random.PRNGKey(7), t))
        st, ts = jax.vmap(env.step)(st, act)
        return (st, ts, hs, ret + jnp.mean(ts.reward, axis=-1)), None

    st, ts = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(1234), E))
    REC.clear()
    (_, _, _, ret), _ = jax.jit(lambda: jax.lax.scan(step_env, (st, ts, hs0, jnp.zeros(E)),
                                                     jnp.arange(STEPS)))()
    jax.block_until_ready(ret)
    jax.effects_barrier()

    # Per module: calls with S = N cover all agents at once (column j = agent j); calls with
    # S = 1 are autoregressive per-agent decodes, in agent order 0..N-1 within each env step.
    acc = defaultdict(lambda: np.zeros((NT, 2)))
    cnt = defaultdict(lambda: np.zeros(NT))
    calls = defaultdict(int)
    for tag, r in REC:
        r = r.reshape(-1, r.shape[-2], r.shape[-1])           # (B, S, M)
        if r.shape[1] == len(TYPES):
            for j, g in enumerate(TYPES):
                acc[tag][g] += r[:, j].mean(0); cnt[tag][g] += 1
        elif r.shape[1] == 1:
            g = TYPES[calls[tag] % len(TYPES)]; calls[tag] += 1
            acc[tag][g] += r[:, 0].mean(0); cnt[tag][g] += 1
    b, w = find(params, "decay_base_logits", []), find(params, "decay_type_logits", [])
    tau = [(-1 / np.log(KMAX / (1 + np.exp(-(bb[:, None] + ww))))).tolist() for bb, ww in zip(b, w)]
    out = {"seed": seed, "return": float(ret.mean()), "bank_tau": tau, "routes": {}}
    for tag in acc:
        out["routes"][tag] = (acc[tag] / np.maximum(cnt[tag][:, None], 1)).round(3).tolist()
    print(json.dumps(out), flush=True)


if __name__ == "__main__":
    for s in [int(x) for x in sys.argv[1].split(",")]:
        evaluate(s)
