"""Memory routing (memory_config.routed_banks = M): each query reads a softmax mixture of M
type-free banks. Checks:
  1. head level: the fast routed path matches the per-bank reference mixed by the same route;
  2. head level: a one-hot route equal to the type labels reproduces type-gated retention exactly
     (routing strictly generalises per-type decay);
  3. module level (with the learned router): chunkwise == recurrent, stepping one timestep of N
     agents (encoder) or one agent (decoder) at a time with the per-bank external pre-decay.

Run from Mava/: `python ../experiments/tests/test_routing.py`
"""

import jax
import jax.numpy as jnp
from omegaconf import OmegaConf

from mava.networks.het_retention import (
    TypeConditionedMultiScaleRetention,
    TypeConditionedSimpleRetention,
)

B, N, T, E, H, M = 2, 4, 4, 16, 2, 3
HS = E // H
kx, kh, ki, kr = jax.random.split(jax.random.PRNGKey(1), 4)
x = jax.random.normal(kx, (B, T * N, E))
step_count = jnp.repeat(jnp.arange(T), N)[None, :].repeat(B, axis=0)
ts_dones = jnp.zeros((B, T), bool).at[0, 2].set(True)
dones = jnp.repeat(ts_dones, N, axis=1)
kappa = jnp.array([[0.95, 0.6, 0.3], [0.99, 0.8, 0.5]])  # (H, M)
types = jnp.array([2, 0, 1, 0])


def cfg(impl, routed=0):
    return OmegaConf.create({"type": "rec_sable", "timestep_positional_encoding": True,
                             "het_bank_impl": impl, "routed_banks": routed})


ok = True

# --- 1 & 2: head level -------------------------------------------------------------------
hs0 = 0.1 * jax.random.normal(kh, (B, M, HS, HS))
route = jax.nn.softmax(jax.random.normal(kr, (B, T * N, M)), axis=-1)
onehot = jnp.broadcast_to(jax.nn.one_hot(jnp.tile(types, T), M), (B, T * N, M))
for masked in (False, True):
    heads = {impl: TypeConditionedSimpleRetention(E, HS, N, masked, kappa[0], M, types, cfg(impl))
             for impl in ("fast", "banks")}
    p = heads["fast"].init(ki, x, x, x, hs0, dones, route)
    out_f, hs_f = heads["fast"].apply(p, x, x, x, hs0, dones, route)
    out_b, hs_b = heads["banks"].apply(p, x, x, x, hs0, dones, route)
    e1 = float(jnp.max(jnp.abs(out_f - out_b)) / jnp.max(jnp.abs(out_b)))
    e1s = float(jnp.max(jnp.abs(hs_f - hs_b)) / jnp.max(jnp.abs(hs_b)))
    out_o, _ = heads["fast"].apply(p, x, x, x, hs0, dones, onehot)
    out_t, _ = heads["fast"].apply(p, x, x, x, hs0, dones, None)
    e2 = float(jnp.max(jnp.abs(out_o - out_t)) / jnp.max(jnp.abs(out_t)))
    passed = e1 < 1e-5 and e1s < 1e-5 and e2 < 1e-5
    ok &= passed
    print(f"[head masked={masked!s:<5}] routed fast vs banks: out {e1:.1e}, hstate {e1s:.1e} | "
          f"one-hot route vs type gather: {e2:.1e} -> {'PASS' if passed else 'FAIL'}")

# --- 3: module level, chunkwise vs recurrent with the learned router ---------------------
no_dones = jnp.zeros((B, T * N), bool)
for masked in (False, True):
    msr = TypeConditionedMultiScaleRetention(
        embed_dim=E, n_head=H, n_agents=N, memory_config=cfg("fast", M), kappa_typed=kappa,
        n_types=M, agent_types=jnp.zeros(N, jnp.int32), masked=masked)
    zero = jnp.zeros((B, H, M, HS, HS))
    params = msr.init(ki, x, x, x, zero, no_dones, step_count)
    out_cw, hs_cw = msr.apply(params, x, x, x, zero, no_dones, step_count)
    hs, outs = zero, []
    for t in range(T):
        hs = hs * kappa[None, :, :, None, None]
        if masked:
            for a in range(N):
                i = t * N + a
                y, hs = msr.apply(params, x[:, i:i + 1], x[:, i:i + 1], x[:, i:i + 1], hs,
                                  step_count[:, i:i + 1], a, method=msr.recurrent)
                outs.append(y)
        else:
            sl = slice(t * N, (t + 1) * N)
            y, hs = msr.apply(params, x[:, sl], x[:, sl], x[:, sl], hs, step_count[:, sl],
                              method=msr.recurrent)
            outs.append(y)
    out_rec = jnp.concatenate(outs, axis=1)
    e3 = float(jnp.max(jnp.abs(out_cw - out_rec)) / jnp.max(jnp.abs(out_cw)))
    e3s = float(jnp.max(jnp.abs(hs_cw - hs)) / jnp.max(jnp.abs(hs_cw)))
    passed = e3 < 0.05 and e3s < 0.05  # float32 accumulation, as in test_het_retention.py
    ok &= passed
    print(f"[module masked={masked!s:<5}] routed chunkwise vs recurrent: out {e3:.1e}, "
          f"hstate {e3s:.1e} -> {'PASS' if passed else 'FAIL'}")

assert ok, "memory routing checks failed"
print("all memory routing checks passed.")
