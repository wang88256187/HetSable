"""The fast chunkwise path of TypeConditionedMultiScaleRetention (one C x C retention with a
per-row decay) must match the reference per-bank path (K vanilla retentions, rows gathered by
type), for outputs and next hidden states, with and without the causal mask, with episodes
ending mid-chunk, a non-zero carried-in state, and an arbitrary (permuted) type layout.

Run from Mava/: `python ../experiments/tests/test_het_retention_fast.py`
"""

import jax
import jax.numpy as jnp
from omegaconf import OmegaConf

from mava.networks.het_retention import TypeConditionedMultiScaleRetention

B, N, T, E, H, K = 3, 6, 5, 16, 2, 3
HS = E // H
key = jax.random.PRNGKey(0)
kx, kh, ki, kd = jax.random.split(key, 4)
x = jax.random.normal(kx, (B, T * N, E))
hstate = 0.1 * jax.random.normal(kh, (B, H, K, HS, HS))
step_count = jnp.repeat(jnp.arange(T), N)[None, :].repeat(B, axis=0)
kappa_typed = jnp.array([[0.95, 0.60, 0.30], [0.99, 0.80, 0.50]])  # (H, K), distinct per type

# Episodes end at timestep 2 in batch row 0 and at timestep 4 in row 2; row 1 never ends.
ts_dones = jnp.zeros((B, T), bool).at[0, 2].set(True).at[2, 4].set(True)
dones = jnp.repeat(ts_dones, N, axis=1)

layouts = {
    "blocked": jnp.array([0, 0, 1, 1, 2, 2]),
    "permuted": jnp.array([2, 0, 1, 2, 1, 0]),  # as after a free agent shuffle (fix B)
}


def run(impl, agent_types, masked):
    cfg = OmegaConf.create({"type": "rec_sable", "timestep_positional_encoding": True,
                            "het_bank_impl": impl})
    msr = TypeConditionedMultiScaleRetention(
        embed_dim=E, n_head=H, n_agents=N, memory_config=cfg, kappa_typed=kappa_typed,
        n_types=K, agent_types=agent_types, masked=masked)
    params = msr.init(ki, x, x, x, hstate, dones, step_count)
    return params, msr


ok = True
for name, agent_types in layouts.items():
    for masked in (False, True):
        params, ref = run("banks", agent_types, masked)
        _, fast = run("fast", agent_types, masked)
        out_r, hs_r = ref.apply(params, x, x, x, hstate, dones, step_count)
        out_f, hs_f = fast.apply(params, x, x, x, hstate, dones, step_count)
        e_out = float(jnp.max(jnp.abs(out_r - out_f)) / (jnp.max(jnp.abs(out_r)) + 1e-12))
        e_hs = float(jnp.max(jnp.abs(hs_r - hs_f)) / (jnp.max(jnp.abs(hs_r)) + 1e-12))
        passed = e_out < 1e-5 and e_hs < 1e-5
        ok &= passed
        print(f"[{name:<8} masked={masked!s:<5}] rel err out={e_out:.1e} hstate={e_hs:.1e} "
              f"-> {'PASS' if passed else 'FAIL'}")

assert ok, "fast path does not match the per-bank reference"
print("fast path matches the per-bank reference.")
