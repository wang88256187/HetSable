"""Unit test for SMAX-HC. Rolls out the same random actions in SMAX with and without hidden cooldowns.
Checks: (1) every cooldown entry is zero when hidden; (2) the same entries are non-zero at some
steps when visible (so we hide something real); (3) all other entries, the action masks and the
rewards are identical. Run from Mava/: PYTHONPATH=. python ../experiments/tests/test_hide_cooldown.py
"""
import os as _os
# Repository root (holds Mava/ and experiments/); override with HETSABLE_HOME.
_here = _os.path.dirname(_os.path.abspath(__file__))
HETSABLE_HOME = _os.environ.get("HETSABLE_HOME") or next(
    d for d in (_here, _os.path.dirname(_here), _os.path.dirname(_os.path.dirname(_here)))
    if _os.path.isdir(_os.path.join(d, "Mava")))
import jax
import jax.monitoring

if not hasattr(jax.monitoring, "record_scalar"):
    jax.monitoring.record_scalar = lambda *a, **k: None
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from hydra import compose, initialize_config_dir  # noqa: E402

import mava.networks  # noqa: E402,F401  (import order avoids a circular import)
from mava.utils import make_env as environments  # noqa: E402
from mava.wrappers.smax_hide_cooldown import cooldown_mask  # noqa: E402

CFG_DIR = _os.path.join(HETSABLE_HOME, "Mava/mava/configs/default")
ok = True
for task in ["3s5z_vs_3s6z", "2s3z"]:
    envs = {}
    for hide in (False, True):
        ov = ["env=smax", f"env.scenario.task_name={task}", f"+env.hide_cooldown={hide}"]
        with initialize_config_dir(config_dir=CFG_DIR, version_base="1.2"):
            cfg = compose(config_name="het_rec_sable.yaml", overrides=ov)
        envs[hide], _ = environments.make(cfg)
    env0 = envs[False]
    inner = env0
    while not hasattr(inner, "unit_features"):
        inner = inner._env
    m = cooldown_mask(inner)
    hidden_idx = np.where(m == 0)[0]
    print(task, "obs size", m.size, "hidden entries", hidden_idx.tolist())

    def rollout(env, T=120):
        st, ts = env.reset(jax.random.PRNGKey(0))
        views, masks, rews = [ts.observation.agents_view], [ts.observation.action_mask], []
        key = jax.random.PRNGKey(1)
        for t in range(T):
            key, k = jax.random.split(key)
            logits = jnp.where(ts.observation.action_mask, 0.0, -1e9)
            a = jax.random.categorical(k, logits)
            st, ts = env.step(st, a)
            views.append(ts.observation.agents_view); masks.append(ts.observation.action_mask)
            rews.append(ts.reward)
            if ts.last():
                break
        return np.stack(views), np.stack(masks), np.stack(rews)

    v0, a0, r0 = rollout(envs[False])
    v1, a1, r1 = rollout(envs[True])
    off = v0.shape[-1] - m.size  # AgentIDWrapper prepends a one-hot agent ID
    v0c, v1c = v0[..., off:], v1[..., off:]
    c1 = np.abs(v1c[..., hidden_idx]).max()
    c0 = (np.abs(v0c[..., hidden_idx]) > 0).mean()
    keep = m == 1
    d = np.abs(v0c[..., keep] - v1c[..., keep]).max()
    same_rest = v0.shape == v1.shape and np.array_equal(v0[..., :off], v1[..., :off])
    print(f"  steps {len(r0)}; hidden max {c1:.3g}; visible non-zero frac {c0:.3f}; "
          f"other entries max diff {d:.3g}; masks equal {np.array_equal(a0, a1)}; "
          f"rewards equal {np.array_equal(r0, r1)}; agent-ID dims equal {same_rest}")
    ok &= c1 == 0 and c0 > 0.05 and d == 0 and np.array_equal(a0, a1) and np.array_equal(r0, r1) and same_rest
print("PASS" if ok else "FAIL")
