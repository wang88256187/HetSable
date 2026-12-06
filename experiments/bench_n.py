"""Scaling benchmarks (one config per fresh process => clean peak-memory reading).
The paper uses the "mem" mode (Table cost-n, memory versus the number of agents N).

  mem   <het|pad|mat> <N> <C> <fwd|grad>
        Peak memory / time of a chunkwise forward pass (fwd) or a forward+backward step
        (grad) over N agents at one timestep, with C agents per chunk (C=0 -> C=N, the
        single-chunk setting). MAT ignores C.
  k     <het|film|pad> <K> <N> <T>
        Cost vs number of types K: training step (fwd+bwd) over T timesteps x N agents
        (chunk = whole sequence if T*N <= 512, else one timestep per chunk), and one
        recurrent inference step (get_actions) when N <= 64.
  equiv <het|pad> <N> <C>
        Max |difference| between C-chunked and single-chunk outputs. Agent-axis chunking makes
        the within-timestep encoder causal across chunks, so this is not expected to be 0; pad
        shows the same effect for vanilla Sable.

Prints one JSON line. Backbone: embed 64, 4 heads, 2 blocks, batch 8, 4 types; memory config
with two-sided decay and the fast per-type implementation.
Usage (from Mava/, PYTHONPATH=.): python ../experiments/bench_n.py mem het 4096 256 grad
"""
import json
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from omegaconf import OmegaConf

from mava.networks.het_sable_network import HetSableNetwork, get_init_hidden_state_het
from mava.networks.mat_network import MultiAgentTransformer
from mava.networks.sable_network import SableNetwork
from mava.networks.utils.sable import get_init_hidden_state
from mava.systems.mat.types import MATNetworkConfig
from mava.systems.sable.types import SableNetworkConfig
from mava.types import Observation

EMBED, NHEAD, NBLOCK, OBS, ACT, B = 64, 4, 2, 32, 10, 8
sable_cfg = SableNetworkConfig(n_block=NBLOCK, n_head=NHEAD, embed_dim=EMBED)
mat_cfg = MATNetworkConfig(n_block=NBLOCK, n_head=NHEAD, embed_dim=EMBED, use_swiglu=True,
                           use_rmsnorm=True)


def peak_mb():
    try:
        return jax.devices()[0].memory_stats()["peak_bytes_in_use"] / 1e6
    except Exception:
        return float("nan")


def nbytes(tree):
    return sum(x.size * x.dtype.itemsize for x in jax.tree_util.tree_leaves(tree))


def nparams(tree):
    return int(sum(x.size for x in jax.tree_util.tree_leaves(tree)))


def timeit(fn, reps):
    jax.block_until_ready(fn())  # compile + warm-up
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        jax.block_until_ready(fn())
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts) * 1e3)


def mem_cfg(chunk):
    return OmegaConf.create({"type": "rec_sable", "decay_scaling_factor": 0.8,
                             "timestep_positional_encoding": True, "chunk_size": chunk,
                             "two_sided_decay": True, "het_bank_impl": "fast"})


def make_retention_net(model, n, chunk, k=4):
    """HetSable (per-type decay), FiLM-only HetSable, or vanilla Sable, chunk agents per chunk.
    Types are arange(n) % k, so the per-chunk type pattern is exact whenever k divides chunk."""
    cfg = mem_cfg(chunk)
    if model == "pad":
        net = SableNetwork(n_agents=n, n_agents_per_chunk=min(chunk, n), action_dim=ACT,
                           net_config=sable_cfg, memory_config=cfg, action_space_type="discrete")
        return net, get_init_hidden_state(sable_cfg, B)
    tcd = model == "het"
    net = HetSableNetwork(n_agents=n, n_agents_per_chunk=min(chunk, n), action_dim=ACT,
                          net_config=sable_cfg, memory_config=cfg,
                          agent_types=jnp.arange(n) % k, n_types=k,
                          action_space_type="discrete", type_conditioned_decay=tcd)
    return net, get_init_hidden_state_het(sable_cfg, B, k, tcd)


def batch(key, b, s, n_per_step):
    obs = Observation(agents_view=jax.random.normal(key, (b, s, OBS)),
                      action_mask=jnp.ones((b, s, ACT), dtype=bool),
                      step_count=jnp.repeat(jnp.arange(s // n_per_step), n_per_step)[None]
                      .repeat(b, axis=0).astype(jnp.int32))
    action = jax.random.randint(key, (b, s), 0, ACT)
    dones = jnp.zeros((b, s), dtype=bool)
    return obs, action, dones


def bench_mem(model, n, c, mode):
    key = jax.random.PRNGKey(0)
    c = n if c == 0 else c
    obs, action, dones = batch(key, B, n, n)
    out = {"bench": "mem", "model": model, "N": n, "C": c if model != "mat" else n, "mode": mode}
    if model == "mat":
        net = MultiAgentTransformer(action_dim=ACT, n_agent=n, net_config=mat_cfg)
        act_in = action  # integer actions, as in scale_one.py (MAT one-hots internally)
        params = net.init(key, obs, act_in, key)
        fwd = lambda p: net.apply(p, obs, act_in, key)
        loss = lambda p: sum(jnp.mean(x) for x in fwd(p))
        hkb = 0.0
    else:
        net, hs = make_retention_net(model, n, c)
        params = net.init(key, obs, action, hs, dones, key)
        fwd = lambda p: net.apply(p, obs, action, hs, dones, key)
        loss = lambda p: sum(jnp.mean(x) for x in fwd(p)[:3])
        hkb = nbytes(hs) / 1024
    f = jax.jit(fwd if mode == "fwd" else jax.grad(loss))
    out["ms"] = timeit(lambda: f(params), 5)
    out.update(peak_MB=round(peak_mb(), 1), hstate_KB=hkb, params=nparams(params))
    return out


def bench_k(model, k, n, t):
    key = jax.random.PRNGKey(0)
    s = t * n
    chunk = s if s <= 512 else n
    obs, action, dones = batch(key, 16, s, n)
    net, hs = make_retention_net(model, n, chunk, k)
    hs = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x[:1], (16,) + x.shape[1:]), hs)
    params = net.init(key, obs, action, hs, dones, key)

    def loss(p):
        v, lp, ent, _ = net.apply(p, obs, action, hs, dones, key)
        return jnp.mean(v ** 2) + jnp.mean(lp) + jnp.mean(ent)
    step = jax.jit(jax.value_and_grad(loss))
    out = {"bench": "k", "model": model, "K": k, "N": n, "T": t, "chunk": chunk,
           "train_ms": timeit(lambda: step(params), 10)}
    if n <= 64:
        o1 = Observation(agents_view=obs.agents_view[:, :n], action_mask=obs.action_mask[:, :n],
                         step_count=obs.step_count[:, :n])
        act = jax.jit(lambda p, h: net.apply(p, o1, h, key, method=net.get_actions))
        out["infer_ms"] = timeit(lambda: act(params, hs), 20)
    out.update(peak_MB=round(peak_mb(), 1), hstate_KB=nbytes(hs) / 1024 / 16,
               params=nparams(params))
    return out


def bench_equiv(model, n, c):
    key = jax.random.PRNGKey(0)
    obs, action, dones = batch(key, B, n, n)
    res = {}
    for chunk in (n, c):
        net, hs = make_retention_net(model, n, chunk)
        if chunk == n:
            params = net.init(key, obs, action, hs, dones, key)
            # Move FiLM / per-type decay off their identity init so types matter.
            leaves, tdef = jax.tree_util.tree_flatten(params)
            params = jax.tree_util.tree_unflatten(
                tdef, [x + 0.1 * jax.random.normal(jax.random.fold_in(key, i), x.shape)
                       for i, x in enumerate(leaves)])
        res[chunk] = net.apply(params, obs, action, hs, dones, key)[:2]
    diff = max(float(jnp.max(jnp.abs(a - b))) for a, b in zip(res[n], res[c]))
    return {"bench": "equiv", "model": model, "N": n, "C": c, "max_abs_diff_value_logp": diff}


if __name__ == "__main__":
    kind, args = sys.argv[1], sys.argv[2:]
    try:
        if kind == "mem":
            r = bench_mem(args[0], int(args[1]), int(args[2]), args[3])
        elif kind == "k":
            r = bench_k(args[0], int(args[1]), int(args[2]), int(args[3]))
        else:
            r = bench_equiv(args[0], int(args[1]), int(args[2]))
    except Exception as e:  # OOM or any allocation/runtime failure -> clean sentinel
        oom = "RESOURCE_EXHAUSTED" in str(e) or "out of memory" in str(e).lower()
        r = {"bench": kind, "args": args, "error": "OOM" if oom else f"{type(e).__name__}: {str(e)[:200]}"}
    print(json.dumps(r), flush=True)
