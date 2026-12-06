"""Cost vs number of types G (fresh process per config for a clean peak-memory reading).
Usage (from Mava/, PYTHONPATH=.): python bench_types.py <fast|banks|pad> <G>
Training step = grad of a dummy loss over one rollout of T timesteps x N agents (chunkwise path),
inference step = one get_actions call (recurrent path, all N agents of one timestep).
Prints one JSON line: impl, G, train_ms, act_ms, peak_MB.
"""
import json
import sys
import time

import jax
import jax.monitoring

if not hasattr(jax.monitoring, "record_scalar"):
    jax.monitoring.record_scalar = lambda *a, **k: None
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402

from mava.networks.het_sable_network import HetSableNetwork, get_init_hidden_state_het  # noqa: E402
from mava.networks.sable_network import SableNetwork  # noqa: E402
from mava.networks.utils.sable import get_init_hidden_state  # noqa: E402
from mava.systems.sable.types import SableNetworkConfig  # noqa: E402
from mava.types import Observation  # noqa: E402

N, T, B, OBS, ACT = 16, 32, 16, 32, 10
EMBED, NHEAD, NBLOCK = 64, 4, 2
REPS = 10

impl, G = sys.argv[1], int(sys.argv[2])
net_cfg = SableNetworkConfig(n_block=NBLOCK, n_head=NHEAD, embed_dim=EMBED)
mem = OmegaConf.create({"type": "rec_sable", "decay_scaling_factor": 0.8,
                        "timestep_positional_encoding": True, "chunk_size": T * N,
                        "two_sided_decay": True, "het_bank_impl": impl if impl != "pad" else "fast"})
key = jax.random.PRNGKey(0)
types = jnp.arange(N) % G

if impl == "pad":
    net = SableNetwork(n_agents=N, n_agents_per_chunk=N, action_dim=ACT, net_config=net_cfg,
                       memory_config=mem, action_space_type="discrete")
    hs = get_init_hidden_state(net_cfg, B)
else:
    net = HetSableNetwork(n_agents=N, n_agents_per_chunk=N, action_dim=ACT, net_config=net_cfg,
                          memory_config=mem, agent_types=types, n_types=G,
                          action_space_type="discrete", type_conditioned_decay=True)
    hs = get_init_hidden_state_het(net_cfg, B, G, True)


def obs_of(s, steps):
    return Observation(agents_view=jax.random.normal(key, (B, s, OBS)),
                       action_mask=jnp.ones((B, s, ACT), dtype=bool),
                       step_count=steps)


steps_train = jnp.repeat(jnp.arange(T), N)[None].repeat(B, 0)
obs_tr = obs_of(T * N, steps_train)
act_tr = jax.random.randint(key, (B, T * N), 0, ACT)
dones_tr = jnp.zeros((B, T * N), bool)
params = net.init(key, obs_tr, act_tr, hs, dones_tr, key)


@jax.jit
def train_step(p):
    def loss(p):
        v, lp, ent, _ = net.apply(p, obs_tr, act_tr, hs, dones_tr, key)
        return jnp.mean(v ** 2) + jnp.mean(lp) + jnp.mean(ent)
    return jax.grad(loss)(p)


obs_act = obs_of(N, jnp.zeros((B, N), jnp.int32))


@jax.jit
def act_step(p, h):
    return net.apply(p, obs_act, h, key, method=net.get_actions)


def timed(f, *a):
    jax.block_until_ready(f(*a))
    ts = []
    for _ in range(REPS):
        t0 = time.perf_counter()
        jax.block_until_ready(f(*a))
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts) * 1e3)


tr = timed(train_step, params)
ac = timed(act_step, params, hs)
try:
    peak = jax.devices()[0].memory_stats()["peak_bytes_in_use"] / 1e6
except Exception:
    peak = float("nan")
print(json.dumps({"impl": impl, "G": G, "N": N, "T": T, "B": B, "train_ms": round(tr, 2),
                  "act_ms": round(ac, 3), "peak_MB": round(peak)}))
