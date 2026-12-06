"""Sable-Sep consistency test: roll out T steps with get_actions (recurrent path), then re-score the
same actions with the training call (chunkwise path) from the same initial state. Log-probs and
values must match. Also checks that agents of different types really use different networks
(changing type 1's parameters must not change type-0 agents' outputs).
Run from Mava/: PYTHONPATH=. python ../experiments/tests/test_sable_sep.py
"""
import jax
import jax.monitoring

if not hasattr(jax.monitoring, "record_scalar"):
    jax.monitoring.record_scalar = lambda *a, **k: None
import jax.numpy as jnp  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from mava.networks.het_sable_network import get_init_hidden_state_het  # noqa: E402
from mava.networks.sable_sep_network import SableSepNetwork  # noqa: E402
from mava.systems.sable.types import SableNetworkConfig  # noqa: E402
from mava.types import Observation  # noqa: E402

N, T, B, OBS, A, G = 5, 6, 3, 7, 4, 2
types = jnp.array([1, 0, 1, 1, 0])
cfg = SableNetworkConfig(n_block=2, n_head=2, embed_dim=16)
mem = OmegaConf.create({"type": "rec_sable", "decay_scaling_factor": 0.8,
                        "timestep_positional_encoding": True, "chunk_size": T * N})
net = SableSepNetwork(n_agents=N, n_agents_per_chunk=N, action_dim=A, net_config=cfg,
                      memory_config=mem, agent_types=types, n_types=G)
key = jax.random.PRNGKey(0)
ko, km, ki, ka = jax.random.split(key, 4)
obs = jax.random.normal(ko, (B, T, N, OBS))
mask = jax.random.uniform(km, (B, T, N, A)) > 0.3
mask = mask.at[..., 0].set(True)
hs0 = get_init_hidden_state_het(cfg, B, G, True)


def ob(t):
    return Observation(agents_view=obs[:, t], action_mask=mask[:, t],
                       step_count=jnp.full((B, N), t, jnp.int32))


params = net.init(ki, ob(0), hs0, ki, method="get_actions")
hs, acts, lps, vals = hs0, [], [], []
for t in range(T):
    ka, sk = jax.random.split(ka)
    a, lp, v, hs = net.apply(params, ob(t), hs, sk, method="get_actions")
    acts.append(a); lps.append(lp); vals.append(v)
acts, lps, vals = (jnp.stack(x, 1).reshape(B, T * N) for x in (acts, lps, vals))

full = Observation(agents_view=obs.reshape(B, T * N, OBS), action_mask=mask.reshape(B, T * N, A),
                   step_count=jnp.repeat(jnp.arange(T), N)[None].repeat(B, 0))
dones = jnp.zeros((B, T * N), bool)
v_tr, lp_tr, ent, _ = net.apply(params, full, acts, hs0, dones, sk)
e_lp = float(jnp.max(jnp.abs(lp_tr - lps)))
e_v = float(jnp.max(jnp.abs(v_tr - vals)))
print(f"recurrent vs chunkwise: max |dlogp| = {e_lp:.2e}, max |dvalue| = {e_v:.2e}")

# Perturb network 1 only: type-0 agents must be unaffected, type-1 agents must change.
p2 = jax.tree_util.tree_map_with_path(
    lambda path, x: x + 0.1 if path[1].key in ("encoders_1", "decoders_1") else x, params)
v2, lp2, _, _ = net.apply(p2, full, acts, hs0, dones, sk)
t0 = jnp.tile(types, T) == 0
d0 = float(jnp.max(jnp.abs((lp2 - lp_tr)[:, t0])))
d1 = float(jnp.max(jnp.abs((lp2 - lp_tr)[:, ~t0])))
print(f"perturb net 1: type-0 change {d0:.2e}, type-1 change {d1:.2e}")
print("param top-level keys:", list(params["params"].keys()))
ok = e_lp < 1e-4 and e_v < 1e-4 and d0 < 1e-6 and d1 > 1e-3
print("PASS" if ok else "FAIL")
