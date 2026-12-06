"""Generic per-type memory-truncation test for trained HetSable checkpoints (eval only), for tasks
whose episodes end at different times (e.g. SMAX). Generalises trunc_eval_w1.py (HeteroLBF).

An agent of type g reads only bank g. Zeroing bank g every L steps caps type g's memory at L
steps and leaves the other types untouched. We run E parallel environments for STEPS steps with
auto-reset, reset the hidden state at episode ends exactly as the training rollout does, and
report the mean return and win rate of the episodes completed in that window. The same
action-sampling keys and environment resets are used in every condition (paired comparison).

Usage (from Mava/, PYTHONPATH=.):
  python ../experiments/trunc_eval_gen.py <checkpoint_prefix> <seed,...> "<env overrides>"
e.g. ... w2smax_2s3z_pertype_lam0 0,1 "env=smax env.scenario.task_name=2s3z"
Prints one JSON line per (seed, truncated bank, L).
"""
import os as _os
# Repository root (holds Mava/ and experiments/); override with HETSABLE_HOME.
_here = _os.path.dirname(_os.path.abspath(__file__))
HETSABLE_HOME = _os.environ.get("HETSABLE_HOME") or next(
    d for d in (_here, _os.path.dirname(_here), _os.path.dirname(_os.path.dirname(_here)))
    if _os.path.isdir(_os.path.join(d, "Mava")))
import json
import os
import sys
from pathlib import Path

import jax
import jax.monitoring

if not hasattr(jax.monitoring, "record_scalar"):
    jax.monitoring.record_scalar = lambda *a, **k: None
import jax.numpy as jnp  # noqa: E402
import orbax.checkpoint as ocp  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402
from jax import tree  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from mava.systems.het_sable.anakin import het_rec_sable as H  # noqa: E402
from mava.utils import make_env as environments  # noqa: E402

ROOT = _os.path.join(HETSABLE_HOME, "Mava")
CFG_DIR = f"{ROOT}/mava/configs/default"
CKPT_ROOT = f"{ROOT}/checkpoints/het_rec_sable"
E = int(os.environ.get("TRUNC_E", 256))
STEPS = int(os.environ.get("TRUNC_STEPS", 400))
LS = [1, 2, 4, 8, 16, 0]  # 0 = never truncate (baseline)


def evaluate(prefix, seed, env_overrides):
    overrides = env_overrides + [
        f"system.seed={seed}", f"arch.num_envs={E}",
        "network.memory_config.type_conditioned_decay=True",
        "logger.loggers.json.enabled=False", "logger.loggers.tensorboard.enabled=False",
        "logger.loggers.neptune.enabled=False",
        "+system.agent_shuffle=full_typed", "+network.memory_config.two_sided_decay=True",
    ]
    with initialize_config_dir(config_dir=CFG_DIR, version_base="1.2"):
        cfg = compose(config_name="het_rec_sable.yaml", overrides=overrides)
    OmegaConf.set_struct(cfg, False)
    cfg.logger.system_name = "het_rec_sable"
    env, _ = environments.make(cfg)
    key, net_key = jax.random.split(jax.random.PRNGKey(seed))
    _, act_fn, ls = H.learner_setup(env, (key, net_key), cfg)
    ckpt = Path(CKPT_ROOT) / f"{prefix}_seed{seed}"
    mngr = ocp.CheckpointManager(ckpt.resolve(), checkpointers=ocp.PyTreeCheckpointer())
    params = mngr.restore(mngr.latest_step())["learner_state"]["params"]
    assert tree.structure(params) == tree.structure(dict(tree.map(lambda x: x[0, 0], ls.params)))
    hs0 = tree.map(lambda x: x[0, 0], ls.hstates)  # (E, H, blocks, G, d, d)
    assert hs0.encoder.ndim == 6, "expects per-type banks"
    G = hs0.encoder.shape[3]
    banks = {f"type{g}": [g] for g in range(G)}
    banks["all"] = list(range(G))

    def run(idx, L, rkey):
        keep = jnp.ones(G).at[jnp.asarray(idx, jnp.int32)].set(0.0)

        def step_env(carry, t):
            st, ts, hs, ret_sum, win_sum, n_ep = carry
            if L:
                cut = (t % L == 0) & (t > 0)
                m = jnp.where(cut, keep, 1.0)[None, None, None, :, None, None]
                hs = tree.map(lambda x: x * m, hs)
            act, _, _, hs = act_fn(params, ts.observation, hs, jax.random.fold_in(rkey, t))
            st, ts = jax.vmap(env.step)(st, act)
            done = ts.last()
            hs = tree.map(lambda x: jnp.where(done[:, None, None, None, None, None], 0.0, x), hs)
            ep_ret = ts.extras["episode_metrics"]["episode_return"]
            won = ts.extras.get("env_metrics", {}).get("won_episode", jnp.zeros_like(done))
            ret_sum = ret_sum + jnp.sum(jnp.where(done, ep_ret, 0.0))
            win_sum = win_sum + jnp.sum(jnp.where(done, won.astype(jnp.float32), 0.0))
            return (st, ts, hs, ret_sum, win_sum, n_ep + jnp.sum(done)), None

        st, ts = jax.vmap(env.reset)(jax.random.split(jax.random.PRNGKey(1234), E))
        init = (st, ts, hs0, jnp.array(0.0), jnp.array(0.0), jnp.array(0))
        (_, _, _, r, w, n), _ = jax.lax.scan(step_env, init, jnp.arange(STEPS))
        return r / jnp.maximum(n, 1), w / jnp.maximum(n, 1), n

    rkey = jax.random.PRNGKey(10_000 + seed)
    for bank, idx in banks.items():
        for L in LS:
            if L == 0 and bank != "type0":
                continue  # one shared baseline per seed
            r, w, n = jax.jit(lambda k, idx=tuple(idx), L=L: run(list(idx), L, k))(rkey)
            print(json.dumps({"prefix": prefix, "seed": seed, "bank": bank if L else "none",
                              "L": L, "return_mean": float(r), "win_rate": float(w),
                              "episodes": int(n)}), flush=True)


if __name__ == "__main__":
    prefix, seeds, env_ov = sys.argv[1], [int(s) for s in sys.argv[2].split(",")], sys.argv[3].split()
    for s in seeds:
        evaluate(prefix, s, env_ov)
