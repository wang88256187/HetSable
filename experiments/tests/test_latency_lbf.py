"""Unit test for Latency-LBF (mava/wrappers/latency_lbf.py). Checks, for type_delay = [0, 4]:
(1) the spec and the observation have D * action_dim extra entries, and the base observation part
    equals plain HeteroLBF at reset;
(2) dynamics: stepping Latency-LBF with random actions gives exactly the same positions, food and
    rewards as stepping plain HeteroLBF with the delayed actions a_i(t - d_i) (NOOP before t = d_i);
(3) slots: slot 0 is always the last chosen action; slots 1..D-1 show the pending actions of the
    delayed agents iff queue_visible, and are zero otherwise (and always zero for d = 0 agents);
(4) the action mask of delayed agents allows every move and LOAD iff the type can load.
Run from Mava/: PYTHONPATH=. python ../experiments/tests/test_latency_lbf.py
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
from mava.wrappers.het_lbf import HeteroLbfWrapper  # noqa: E402
from mava.wrappers.latency_lbf import LatencyLbfWrapper  # noqa: E402

CFG_DIR = _os.path.join(HETSABLE_HOME, "Mava/mava/configs/default")
BASE = ["env=hetero_lbf", "env.heterogeneity.type_fov=[10.0,1.0]", "env.heterogeneity.food_respawn=True"]
DELAY = [0, 4]


def make(extra):
    with initialize_config_dir(config_dir=CFG_DIR, version_base="1.2"):
        cfg = compose(config_name="het_rec_sable.yaml", overrides=BASE + extra)
    return environments.make(cfg)[0]


def find(env, cls):
    while not isinstance(env, cls):
        env = env._env
    return env


ok = True
plain = make([])
hid = make([f"+env.heterogeneity.type_delay={DELAY}".replace(" ", ""), "+env.heterogeneity.queue_visible=False"])
vis = make([f"+env.heterogeneity.type_delay={DELAY}".replace(" ", ""), "+env.heterogeneity.queue_visible=True"])
lw = find(hid, LatencyLbfWrapper)
N, A, D = lw.num_agents, lw.action_dim, lw._D
d = np.asarray(lw._delay)
print("agents", N, "action_dim", A, "D", D, "per-agent delay", d.tolist())

# (1) spec and base observation
s_plain, s_hid = plain.observation_spec.agents_view.shape, hid.observation_spec.agents_view.shape
print("spec agents_view: plain", s_plain, "latency", s_hid)
ok &= s_hid[-1] == s_plain[-1] + D * A
_, t0 = plain.reset(jax.random.PRNGKey(0))
_, t1 = hid.reset(jax.random.PRNGKey(0))
ok &= t1.observation.agents_view.shape[-1] == s_hid[-1]
base_eq = np.array_equal(np.asarray(t1.observation.agents_view[:, : s_plain[-1]]), np.asarray(t0.observation.agents_view))
print("reset base obs equals plain HeteroLBF:", base_eq)
ok &= base_eq


# (2)-(4) on the bare wrappers (no auto-reset), T steps of random actions
def run(w, T=30):
    st, ts = w.reset(jax.random.PRNGKey(3))
    ref = st.inner
    key = jax.random.PRNGKey(4)
    acts, same, slots, masks = [], True, [ts.observation.agents_view[:, -D * A:]], [ts.observation.action_mask]
    for t in range(T):
        key, k = jax.random.split(key)
        a = jax.random.randint(k, (N,), 0, A)
        acts.append(np.asarray(a))
        exe = np.array([acts[t - d[i]][i] if t - d[i] >= 0 else 0 for i in range(N)])
        st, ts = w.step(st, a)
        ref, rts = HeteroLbfWrapper.step(w, ref, jnp.asarray(exe))
        same &= bool(np.array_equal(st.inner.agents.position, ref.agents.position)
                     and np.array_equal(st.inner.food_items.position, ref.food_items.position)
                     and np.array_equal(ts.reward, rts.reward))
        slots.append(ts.observation.agents_view[:, -D * A:]); masks.append(ts.observation.action_mask)
    return np.stack(acts), same, np.stack(slots).reshape(T + 1, N, D, A), np.stack(masks)


for name, env, visible in [("hidden", hid, False), ("visible", vis, True)]:
    w = find(env, LatencyLbfWrapper)
    acts, same, slots, masks = run(w)
    T = len(acts)
    expect = np.zeros_like(slots)
    for t in range(T + 1):  # observation after t steps
        for i in range(N):
            for k in range(D):
                if k == 0 or (visible and k < d[i]):
                    a = acts[t - 1 - k][i] if t - 1 - k >= 0 else 0  # NOOP before the start
                    expect[t, i, k, a] = 1.0
    slots_ok = np.array_equal(slots, expect)
    can_load = np.asarray(w.type_can_load)[np.asarray(w.agent_types)]
    m_del = masks[:, d > 0]
    mask_ok = bool(np.all(m_del[..., :5]) and np.all(m_del[..., 5] == can_load[d > 0]))
    print(f"{name}: dynamics equal delayed plain env {same}; slots as expected {slots_ok}; delayed-agent mask {mask_ok}")
    ok &= same and slots_ok and mask_ok

# A short sanity rollout through the full wrapper chain (auto-reset, agent ID) with jit + vmap.
st, ts = jax.vmap(hid.reset)(jax.random.split(jax.random.PRNGKey(5), 8))
step = jax.jit(jax.vmap(hid.step))
ret = 0.0
for t in range(250):
    st, ts = step(st, jnp.zeros((8, N), jnp.int32) + (t % 6))
    ret += float(ts.reward.mean())
print("full chain rollout ok, obs", ts.observation.agents_view.shape, "mean reward sum", round(ret, 3))

print("PASS" if ok else "FAIL")
