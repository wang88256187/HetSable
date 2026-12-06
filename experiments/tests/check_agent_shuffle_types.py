"""Check whether agent types follow agents under the PPO agent shuffle.

het_rec_sable.py / het_ff_sable.py permute the agent axis of the training batch
(`agent_perm`), but HetSableNetwork tiles a static `agent_types` array by position.
This script measures the consequence.

  1. Type-mismatch rate over all agent permutations (HeteroLBF types [0,0,1,1]).
  2. Encoder value equivariance: within a timestep the encoder's retention is
     permutation-equivariant over agents (decay depends only on timestep difference),
     so value(perm(batch)) un-permuted must equal value(batch) -- if types follow agents.
  3. Decoder log-prob: same permuted batch, static types vs. correctly permuted types.
"""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
from flax.core import freeze, unfreeze
from flax.traverse_util import flatten_dict, unflatten_dict
from omegaconf import OmegaConf

from mava.networks.het_sable_network import HetSableNetwork, get_init_hidden_state_het
from mava.systems.sable.types import SableNetworkConfig
from mava.types import Observation

jax.config.update("jax_enable_x64", False)

B, N, T, OBS_DIM, ACTION_DIM, EMBED, N_HEAD, N_BLOCK = 8, 4, 5, 12, 5, 64, 4, 2
TYPES = np.array([0, 0, 1, 1])  # HeteroLBF hetero_lbf.yaml: 2 scouts + 2 heavies

# ---------------------------------------------------------------- 1. mismatch rate
perms = list(itertools.permutations(range(N)))
mismatch = np.mean([np.mean(TYPES[list(p)] != TYPES) for p in perms])
print(f"[1] HeteroLBF types {TYPES.tolist()}: over all {len(perms)} agent permutations, "
      f"{mismatch:.1%} of positions receive the WRONG type during the update.")
for name, types in {"3s5z (3 stalkers + 5 zealots)": np.array([0] * 3 + [1] * 5),
                    "hetero_lbf_large [0,0,1,1,2,2,3,3]": np.repeat(np.arange(4), 2)}.items():
    rng = np.random.default_rng(0)
    rates = [np.mean(types[rng.permutation(len(types))] != types) for _ in range(20000)]
    print(f"    {name}: {np.mean(rates):.1%} wrong (Monte Carlo)")

# ---------------------------------------------------------------- network helpers
net_config = SableNetworkConfig(n_block=N_BLOCK, n_head=N_HEAD, embed_dim=EMBED)
memory_config = OmegaConf.create({"type": "rec_sable", "decay_scaling_factor": 0.8,
                                  "timestep_positional_encoding": True, "chunk_size": T * N})


def make_net(agent_types, n_types, tcd=True):
    return HetSableNetwork(n_agents=N, n_agents_per_chunk=N, action_dim=ACTION_DIM,
                           net_config=net_config, memory_config=memory_config,
                           agent_types=jnp.asarray(agent_types, jnp.int32), n_types=n_types,
                           action_space_type="discrete", type_conditioned_decay=tcd)


key = jax.random.PRNGKey(0)
k_obs, k_act, k_init, k_rand, k_perm, k_apply = jax.random.split(key, 6)

# Data laid out exactly as after concat_time_and_agents: (B, T*N, ...), agent index fastest.
obs = jax.random.normal(k_obs, (B, T, N, OBS_DIM))
action = jax.random.randint(k_act, (B, T, N), 0, ACTION_DIM)
mask = jnp.ones((B, T, N, ACTION_DIM), bool)
step = jnp.broadcast_to(jnp.arange(T)[None, :, None], (B, T, N))
dones = jnp.zeros((B, T, N), bool)


def flat(x):
    return x.reshape(B, T * N, *x.shape[3:])


def batch(perm):
    take = lambda x: jnp.take(x, jnp.asarray(perm), axis=2)
    o = Observation(agents_view=flat(take(obs)), action_mask=flat(take(mask)),
                    step_count=flat(take(step)))
    return o, flat(take(action)), flat(take(dones))


def randomise_type_params(params, k):
    """Move FiLM and per-type decay away from init so that types actually matter
    (a trained model); at init FiLM is the identity and all types share kappa."""
    f = flatten_dict(unfreeze(params))
    for i, (path, v) in enumerate(sorted(f.items())):
        joined = "/".join(path)
        kk = jax.random.fold_in(k, i)
        if "to_gamma_beta" in joined:
            f[path] = 0.3 * jax.random.normal(kk, v.shape)
        elif "decay_type_logits" in joined:
            f[path] = v + 1.5 * jax.random.normal(kk, v.shape)
    return freeze(unflatten_dict(f))


def run(net, params, perm):
    o, a, d = batch(perm)
    hs = get_init_hidden_state_het(net_config, B, net.n_types, net.type_conditioned_decay)
    value, logp, _, _ = net.apply(params, o, a, hs, d, k_apply)
    return value.reshape(B, T, N), logp.reshape(B, T, N)


def unpermute(x, perm):
    inv = np.argsort(perm)
    return jnp.take(x, jnp.asarray(inv), axis=2)


ident = np.arange(N)
test_perms = [np.array(p) for p in [(2, 0, 3, 1), (1, 2, 3, 0), (3, 2, 1, 0), (0, 1, 3, 2)]]

# Sable-Pad equivalent (single type, FiLM-only path == vanilla Sable up to identity FiLM).
pad = make_net(np.zeros(N), 1, tcd=False)
o0, a0, d0 = batch(ident)
p_pad = pad.init(k_init, o0, a0, get_init_hidden_state_het(net_config, B, 1, False), d0, k_apply)
p_pad = randomise_type_params(p_pad, k_rand)

het = make_net(TYPES, 2, tcd=True)
p_het = het.init(k_init, o0, a0, get_init_hidden_state_het(net_config, B, 2, True), d0, k_apply)
p_het = randomise_type_params(p_het, k_rand)

v_pad0, _ = run(pad, p_pad, ident)
v_het0, lp_het0 = run(het, p_het, ident)

print("\n[2] Encoder value equivariance  max|value(perm) un-permuted - value(orig)|")
print(f"    {'perm':<14}{'Sable-Pad':>12}{'HetSable (code)':>18}{'HetSable (fixed)':>18}"
      f"{'wrong-type pos':>16}")
for perm in test_perms:
    v_pad, _ = run(pad, p_pad, perm)
    v_bug, lp_bug = run(het, p_het, perm)              # current code: static types by position
    fixed = make_net(TYPES[perm], 2, tcd=True)          # types travel with the agents
    v_fix, lp_fix = run(fixed, p_het, perm)
    e_pad = float(jnp.max(jnp.abs(unpermute(v_pad, perm) - v_pad0)))
    e_bug = float(jnp.max(jnp.abs(unpermute(v_bug, perm) - v_het0)))
    e_fix = float(jnp.max(jnp.abs(unpermute(v_fix, perm) - v_het0)))
    wrong = int(np.sum(TYPES[perm] != TYPES))
    print(f"    {str(perm.tolist()):<14}{e_pad:>12.2e}{e_bug:>18.2e}{e_fix:>18.2e}{wrong:>13}/{N}")

print("\n[3] Decoder log-prob on the SAME permuted batch: static types vs correct types")
print(f"    {'perm':<14}{'mean|dlogp|':>14}{'max|dlogp|':>12}{'mean|ratio-1|':>15}")
for perm in test_perms:
    _, lp_bug = run(het, p_het, perm)
    _, lp_fix = run(make_net(TYPES[perm], 2, tcd=True), p_het, perm)
    d = jnp.abs(lp_bug - lp_fix)
    print(f"    {str(perm.tolist()):<14}{float(d.mean()):>14.3e}{float(d.max()):>12.3e}"
          f"{float(jnp.abs(jnp.exp(lp_bug - lp_fix) - 1).mean()):>15.3e}")
print("    (a perm that only swaps agents of the same type, e.g. [0,1,3,2], should give 0)")
