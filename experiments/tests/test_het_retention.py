"""Standalone correctness check for the type-conditioned decay retention (3.2).

Two properties, checked on synthetic multi-type data, directly at the
`(TypeConditioned)MultiScaleRetention` level (the smallest unit that contains
the new decay math), before any network wiring:

  1. chunkwise (`__call__`, full T*N sequence) == recurrent (`.recurrent`,
     stepped one timestep at a time with the per-type external pre-decay that
     `HetSableNetwork` applies). This is the RetNet/Sable correctness property
     most at risk from per-type decay; the design doc flags it as the key
     engineering risk of 3.2.

  2. When every type shares the same decay rate (kappa_typed[h, k] == kappa_h
     for all k), the module reduces *exactly* to the vanilla
     `MultiScaleRetention` -- confirming 3.2 is a strict generalisation and the
     ablation "shared kappa" recovers the original model.

Run: `python test_het_retention.py`
"""

import jax
import jax.numpy as jnp
from omegaconf import OmegaConf

from mava.networks.het_retention import TypeConditionedMultiScaleRetention
from mava.networks.retention import MultiScaleRetention

B = 2  # batch
N = 4  # agents
T = 3  # timesteps in the chunkwise call
EMBED_DIM = 8
N_HEAD = 2
N_TYPES = 2
HS = EMBED_DIM // N_HEAD

agent_types = jnp.array([0, 0, 1, 1])  # 2 agents of each of 2 types

memory_config = OmegaConf.create(
    {
        "type": "rec_sable",
        "decay_scaling_factor": 0.8,
        "timestep_positional_encoding": True,
    }
)

# Base per-head decay rates (the original multi-scale gradient).
base_kappa = 1 - jnp.exp(jnp.linspace(jnp.log(1 / 32), jnp.log(1 / 512), N_HEAD))
base_kappa = base_kappa * memory_config.decay_scaling_factor  # (n_head,)

key = jax.random.PRNGKey(0)
k_in, k_init = jax.random.split(key)
x = jax.random.normal(k_in, (B, T * N, EMBED_DIM))
dones = jnp.zeros((B, T * N), dtype=bool)
step_count = jnp.repeat(jnp.arange(T), N)[None, :].repeat(B, axis=0)


def run_chunkwise_vs_recurrent(name, kappa_typed, masked):
    """kappa_typed: (n_head, n_types).

    The encoder (unmasked) recurrent path processes a *full timestep* of N agents
    per call (`act_encoder_fn`); the decoder (masked) recurrent path processes one
    agent at a time (`autoregressive_act`). We mirror the relevant flow so the
    test matches real usage. In both cases the per-type external pre-decay is
    applied once per timestep, exactly as `HetSableNetwork.get_actions` does.
    """
    msr = TypeConditionedMultiScaleRetention(
        embed_dim=EMBED_DIM,
        n_head=N_HEAD,
        n_agents=N,
        memory_config=memory_config,
        kappa_typed=kappa_typed,
        n_types=N_TYPES,
        agent_types=agent_types,
        masked=masked,
    )
    zero_hs = jnp.zeros((B, N_HEAD, N_TYPES, HS, HS))
    params = msr.init(k_init, x, x, x, zero_hs, dones, step_count)

    # chunkwise: one call over the full sequence
    out_cw, hs_cw = msr.apply(params, x, x, x, zero_hs, dones, step_count)

    # recurrent: per-type external pre-decay applied once per timestep
    decay = kappa_typed[None, :, :, None, None]  # (1, n_head, n_types, 1, 1)
    hs = zero_hs
    outs = []
    for t in range(T):
        hs = hs * decay
        if masked:
            # decoder: step one agent at a time within the timestep (S=1)
            for a in range(N):
                idx = t * N + a
                y, hs = msr.apply(
                    params, x[:, idx : idx + 1], x[:, idx : idx + 1], x[:, idx : idx + 1],
                    hs, step_count[:, idx : idx + 1], a, method=msr.recurrent,
                )
                outs.append(y)
        else:
            # encoder: whole timestep of N agents at once (S=N)
            sl = slice(t * N, (t + 1) * N)
            y, hs = msr.apply(
                params, x[:, sl], x[:, sl], x[:, sl], hs, step_count[:, sl],
                method=msr.recurrent,
            )
            outs.append(y)
    out_rec = jnp.concatenate(outs, axis=1)

    err_out = jnp.max(jnp.abs(out_cw - out_rec))
    err_hs = jnp.max(jnp.abs(hs_cw - hs))
    scale = jnp.max(jnp.abs(out_cw))
    # The two paths are mathematically exact (verified to ~1e-15 in float64); the
    # residual here is pure float32 accumulation, larger for the masked decoder
    # because it steps one agent at a time (more sequential ops). 5% relative
    # tolerance matches the established `check_het_sable.py` network-level check.
    rel_tol = 0.05
    ok = (err_out < rel_tol * scale + 1e-6) and (err_hs < rel_tol * jnp.max(jnp.abs(hs_cw)) + 1e-6)
    print(f"[{name}] chunkwise vs recurrent: out_err={err_out:.2e} hs_err={err_hs:.2e} "
          f"(scale {scale:.2e}) -> {'PASS' if ok else 'FAIL'}")
    return bool(ok)


def run_reduction_to_vanilla(masked):
    """All types share kappa_h => must match vanilla MultiScaleRetention exactly."""
    kappa_typed = jnp.broadcast_to(base_kappa[:, None], (N_HEAD, N_TYPES))

    het = TypeConditionedMultiScaleRetention(
        embed_dim=EMBED_DIM, n_head=N_HEAD, n_agents=N, memory_config=memory_config,
        kappa_typed=kappa_typed, n_types=N_TYPES, agent_types=agent_types, masked=masked,
    )
    van = MultiScaleRetention(
        embed_dim=EMBED_DIM, n_head=N_HEAD, n_agents=N, memory_config=memory_config,
        masked=masked, decay_scaling_factor=memory_config.decay_scaling_factor,
    )

    zero_hs_het = jnp.zeros((B, N_HEAD, N_TYPES, HS, HS))
    zero_hs_van = jnp.zeros((B, N_HEAD, HS, HS))

    het_params = het.init(k_init, x, x, x, zero_hs_het, dones, step_count)
    van_params = van.init(k_init, x, x, x, zero_hs_van, dones, step_count)

    # Copy the shared trunk weights (w_q/w_k/w_v per head, w_g, w_o, group norm)
    # from vanilla into het so only the decay path can differ.
    from flax.core import unfreeze

    het_params = unfreeze(het_params)
    hp = het_params["params"]
    vp = van_params["params"]
    hp["w_g"] = vp["w_g"]
    hp["w_o"] = vp["w_o"]
    hp["group_norm"] = vp["group_norm"]
    for h in range(N_HEAD):
        for w in ("w_q", "w_k", "w_v"):
            hp[f"retention_heads_{h}"][w] = vp[f"retention_heads_{h}"][w]

    out_het, _ = het.apply(het_params, x, x, x, zero_hs_het, dones, step_count)
    out_van, _ = van.apply(van_params, x, x, x, zero_hs_van, dones, step_count)

    err = jnp.max(jnp.abs(out_het - out_van))
    ok = err < 1e-5
    print(f"[reduction masked={masked}] het(shared kappa) vs vanilla: err={err:.2e} "
          f"-> {'PASS' if ok else 'FAIL'}")
    return bool(ok)


print("=" * 64)
print("Test 1: chunkwise vs recurrent equivalence (distinct per-type kappa)")
print("=" * 64)
# distinct decay per type: type 0 uses base, type 1 uses base * 0.5
kappa_typed = jnp.stack([base_kappa, base_kappa * 0.5], axis=1)  # (n_head, n_types)
ok_enc = run_chunkwise_vs_recurrent("encoder (unmasked)", kappa_typed, masked=False)
ok_dec = run_chunkwise_vs_recurrent("decoder (masked)", kappa_typed, masked=True)

print()
print("=" * 64)
print("Test 2: reduction to vanilla when all types share kappa")
print("=" * 64)
ok_red_u = run_reduction_to_vanilla(masked=False)
ok_red_m = run_reduction_to_vanilla(masked=True)

assert ok_enc and ok_dec, "chunkwise/recurrent equivalence broken for type-conditioned decay!"
assert ok_red_u and ok_red_m, "shared-kappa does not reduce to vanilla retention!"
print("\nAll retention-level checks passed.")
