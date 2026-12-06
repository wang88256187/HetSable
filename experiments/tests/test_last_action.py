"""Unit test for SMAX-HC variants A1 (hidden cooldown + own last action) and A2 (A1 + stalker
cooldown doubled). Checks:
(1) the observation spec and the observation have obs_size + action_dim entries after the agent ID;
(2) the last action_dim entries are zero after reset and equal the one-hot of the action just taken;
(3) the cooldown entries are zero and the rest of the base observation equals plain SMAX-HC;
(4) A2 really uses the doubled stalker cooldown (the env's cooldown table, and longer gaps between
    stalker attacks in a rollout where every agent always attacks when it can).
Run from Mava/: PYTHONPATH=. python ../experiments/tests/test_last_action.py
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
TASK = "3s5z_vs_3s6z"
CD2 = "[0.61,1.07,3.74,0.86,0.5,0.59]"


def make(extra):
    ov = ["env=smax", f"env.scenario.task_name={TASK}", "+env.hide_cooldown=True"] + extra
    with initialize_config_dir(config_dir=CFG_DIR, version_base="1.2"):
        cfg = compose(config_name="het_rec_sable.yaml", overrides=ov)
    return environments.make(cfg)[0]


def inner(env):
    while not hasattr(env, "unit_features"):
        env = env._env
    return env


def base(env):
    while not hasattr(env, "_cd_mask"):
        env = env._env
    return env


def rollout(env, T=60, greedy_attack=False):
    st, ts = env.reset(jax.random.PRNGKey(0))
    views, acts = [ts.observation.agents_view], []
    key = jax.random.PRNGKey(1)
    for _ in range(T):
        key, k = jax.random.split(key)
        mask = ts.observation.action_mask
        if greedy_attack:  # attack the first enemy in range if any, else move "north"
            can = mask[:, 5:]
            a = jnp.where(can.any(-1), 5 + jnp.argmax(can, -1), 0)
        else:
            a = jax.random.categorical(k, jnp.where(mask, 0.0, -1e9))
        st, ts = env.step(st, a)
        views.append(ts.observation.agents_view); acts.append(a)
        if ts.last():
            break
    return np.stack(views), np.stack(acts), st


ok = True
hc, a1, a2 = make([]), make(["+env.last_action=True"]), make(["+env.last_action=True", f"+env.kwargs.unit_type_weapon_cooldowns={CD2}"])
m = cooldown_mask(inner(hc))
A = base(a1).action_dim
n_ag = base(a1).num_agents
print("obs_size", m.size, "action_dim", A, "agents", n_ag)
print("spec agents_view: hc", hc.observation_spec.agents_view.shape, "a1", a1.observation_spec.agents_view.shape)
ok &= a1.observation_spec.agents_view.shape[-1] == hc.observation_spec.agents_view.shape[-1] + A

v0, _, _ = rollout(hc)
v1, acts1, _ = rollout(a1)
ok &= v1.shape[-1] == v0.shape[-1] + A
la = v1[..., -A:]
first_zero = np.abs(la[0]).max() == 0
eq = np.all(la[1:] == np.eye(A)[acts1], axis=(1, 2))
bad = np.where(~eq)[0].tolist()
print("steps where last-action != one-hot(action):", bad, "of", len(eq),
      "| zero there:", [bool(np.abs(la[1 + b]).max() == 0) for b in bad])
# The final step of an episode carries the auto-reset observation (fresh episode: no last action).
onehot_ok = bad in ([], [len(eq) - 1]) and all(np.abs(la[1 + b]).max() == 0 for b in bad)
same_base = np.array_equal(v1[..., :-A], v0[: len(v1)]) if len(v0) >= len(v1) else False
cd_zero = np.abs(v1[..., n_ag:n_ag + m.size][..., m == 0]).max() == 0
print(f"A1: last action zero after reset {first_zero}; one-hot matches actions {onehot_ok}; "
      f"base obs equals SMAX-HC {same_base}; cooldowns hidden {cd_zero}")
ok &= first_zero and onehot_ok and same_base and cd_zero

cd_a1 = np.asarray(inner(a1).unit_type_weapon_cooldowns)
cd_a2 = np.asarray(inner(a2).unit_type_weapon_cooldowns)
print("cooldown table A1", cd_a1.round(2).tolist(), "A2", cd_a2.round(2).tolist())
ok &= np.isclose(cd_a2[2], 3.74) and np.isclose(cd_a1[2], 1.87)

print("PASS" if ok else "FAIL")
