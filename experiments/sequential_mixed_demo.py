"""Sequential (multi-step) mixed-modality RL demonstration for HetSable.

Upgrades the single-step capability demo to a proper T-step RL task with discounted
returns, GAE and PPO. Task `SequentialMixedTracking` (N=4, two types):
  * a discrete mode m_t in {0,1,2} and a continuous 3-D target p_t evolve each step
    (p_t is a clipped random walk; m_t flips occasionally);
  * type-0 agents (discrete, 3 actions) must announce m_t each step;
  * type-1 agents (continuous, 3-d) must track p_t each step;
  * per-step team reward in [0,2]; episodes of length T, discounted.

A single-modality (discrete-only) policy is provably capped on the continuous-tracking
term (it can output only 3 fixed points, cannot cover [-1,1]^3 over time). HetSable's
per-type heads emit the right modality and exceed the optimal single-modality return.

Run from Mava/ with PYTHONPATH=.: python ../experiments/sequential_mixed_demo.py
(3 seeds; mixed_ppo_seeds.py runs the 5-seed version reported in the paper)
"""

import time

import jax
import jax.numpy as jnp
import numpy as np
import optax
from omegaconf import OmegaConf

from mava.networks.het_mixed_network import HetMixedNetwork
from mava.systems.sable.types import SableNetworkConfig
from mava.types import Observation

N = 4
N_TYPES = 2
AGENT_TYPES = (0, 0, 1, 1)
N_DISC_ACT = 3
CONT_DIM = 3
DISC_TARGETS = jnp.array([[-0.6, -0.6, -0.6], [0.6, 0.6, -0.6], [0.0, -0.6, 0.6]])
B = 256
T = 8
GAMMA = 0.95
GAE_LAMBDA = 0.95
OBS_DIM = N_DISC_ACT + CONT_DIM + N_TYPES

net_config = SableNetworkConfig(n_block=2, n_head=4, embed_dim=64)
memory_config = OmegaConf.create(
    {"type": "ff_sable", "decay_scaling_factor": 1.0, "timestep_positional_encoding": False}
)


def env_reset(key):
    km, kp = jax.random.split(key)
    m = jax.random.randint(km, (B,), 0, N_DISC_ACT)
    p = jax.random.uniform(kp, (B, CONT_DIM), minval=-1.0, maxval=1.0)
    return m, p


def env_step(m, p, key):
    """Evolve the mode (occasional flip) and target (clipped random walk)."""
    kf, kw, km = jax.random.split(key, 3)
    flip = jax.random.uniform(kf, (B,)) < 0.2
    new_m = jnp.where(flip, jax.random.randint(km, (B,), 0, N_DISC_ACT), m)
    new_p = jnp.clip(p + 0.3 * jax.random.normal(kw, (B, CONT_DIM)), -1.0, 1.0)
    return new_m, new_p


def make_obs(m, p):
    goal_oh = jax.nn.one_hot(m, N_DISC_ACT)
    per_agent = [
        jnp.concatenate(
            [goal_oh, p, jnp.broadcast_to(jax.nn.one_hot(AGENT_TYPES[i], N_TYPES), (B, N_TYPES))],
            axis=-1,
        )
        for i in range(N)
    ]
    return Observation(
        agents_view=jnp.stack(per_agent, axis=1),
        action_mask=jnp.ones((B, N, N_DISC_ACT), dtype=bool),
        step_count=jnp.zeros((B, N), dtype=jnp.int32),
    )


def step_reward(act_buf, m, p, modalities):
    r_d, r_c, nd, nc = 0.0, 0.0, 0, 0
    for i in range(N):
        if AGENT_TYPES[i] == 0:
            a = act_buf[:, i, 0].astype(jnp.int32)
            r_d = r_d + (a == m).astype(jnp.float32)
            nd += 1
        else:
            if modalities[AGENT_TYPES[i]] == "discrete":
                vec = DISC_TARGETS[act_buf[:, i, 0].astype(jnp.int32)]
            else:
                vec = act_buf[:, i, :CONT_DIM]
            r_c = r_c + jnp.clip(1.0 - jnp.mean(jnp.abs(vec - p), axis=-1), 0.0, 1.0)
            nc += 1
    return r_d / max(nd, 1) + r_c / max(nc, 1)


def single_modality_ceiling(n=200000, seed=0):
    key = jax.random.PRNGKey(seed)
    p = jax.random.uniform(key, (n, CONT_DIM), minval=-1.0, maxval=1.0)
    errs = jnp.stack(
        [jnp.mean(jnp.abs(DISC_TARGETS[j] - p), axis=-1) for j in range(DISC_TARGETS.shape[0])],
        axis=-1,
    )
    return 1.0 + float(jnp.mean(jnp.clip(1.0 - jnp.min(errs, axis=-1), 0.0, 1.0)))


def build_net(modalities):
    return HetMixedNetwork(
        n_agents=N, net_config=net_config, memory_config=memory_config,
        agent_types=AGENT_TYPES, n_types=N_TYPES,
        type_modalities=modalities, type_action_dims=(N_DISC_ACT, CONT_DIM),
    )


def train(modalities, label, iters=600, lr=3e-4, seed=0):
    net = build_net(modalities)
    key = jax.random.PRNGKey(seed)
    m0, p0 = env_reset(key)
    params = net.init(key, make_obs(m0, p0), key, method=net.act)
    opt = optax.chain(optax.clip_by_global_norm(0.5), optax.adam(lr))
    opt_state = opt.init(params)

    def rollout(params, key):
        def body(carry, _):
            m, p, key = carry
            key, ka, ks = jax.random.split(key, 3)
            obs = make_obs(m, p)
            act_buf, logp, value = net.apply(params, obs, ka, method=net.act)
            r = step_reward(act_buf, m, p, modalities)
            m2, p2 = env_step(m, p, ks)
            return (m2, p2, key), (obs.agents_view, act_buf, jnp.sum(logp, -1),
                                   jnp.mean(value, -1), r)
        m, p = env_reset(key)
        (_, _, _), traj = jax.lax.scan(body, (m, p, key), None, length=T)
        return traj  # each (T, B, ...)

    def gae(values, rewards):
        # values (T,B), rewards (T,B); bootstrap 0 at the end
        def body(carry, x):
            adv, nextv = carry
            v, r = x
            delta = r + GAMMA * nextv - v
            adv = delta + GAMMA * GAE_LAMBDA * adv
            return (adv, v), adv
        (_, _), advs = jax.lax.scan(
            body, (jnp.zeros((B,)), jnp.zeros((B,))), (values, rewards), reverse=True
        )
        return advs, advs + values

    def loss_fn(params, obs_v, act_buf, old_logp, adv, ret):
        # flatten (T,B)->(T*B) by folding T into batch via vmap over T
        def per_t(o, a):
            lp, ent, val = net.apply(
                params, Observation(o, jnp.ones((B, N, N_DISC_ACT), bool),
                                    jnp.zeros((B, N), jnp.int32)),
                a, method=net.evaluate)
            return jnp.sum(lp, -1), jnp.mean(ent), jnp.mean(val, -1)
        new_logp, ent, val = jax.vmap(per_t)(obs_v, act_buf)
        ratio = jnp.exp(new_logp - old_logp)
        a = (adv - adv.mean()) / (adv.std() + 1e-8)
        actor = -jnp.mean(jnp.minimum(ratio * a, jnp.clip(ratio, 0.8, 1.2) * a))
        critic = jnp.mean((val - ret) ** 2)
        return actor + 0.5 * critic - 0.001 * jnp.mean(ent)

    @jax.jit
    def update(params, opt_state, key):
        key, kr = jax.random.split(key)
        obs_v, act_buf, logp, value, rew = rollout(params, kr)
        adv, ret = gae(value, rew)
        grads = jax.grad(loss_fn)(params, obs_v, act_buf, logp, adv, ret)
        updates, opt_state = opt.update(grads, opt_state)
        params = optax.apply_updates(params, updates)
        return params, opt_state, key, jnp.mean(rew)

    rs = []
    for it in range(iters):
        params, opt_state, key, meanR = update(params, opt_state, key)
        rs.append(float(meanR))
    final = float(np.mean(rs[-30:]))
    print(f"[{label}] mean per-step reward (last 30 it): {final:.3f}  (max=2.0)")
    return final


if __name__ == "__main__":
    print("=" * 64)
    print("Sequential mixed-modality RL (T=%d, PPO+GAE)" % T)
    print("=" * 64)
    t0 = time.time()
    mixed, disc = [], []
    for s in range(3):
        mixed.append(train(("discrete", "continuous"), f"HetSable-mixed seed{s}", seed=s))
        disc.append(train(("discrete", "discrete"), f"single-modality seed{s}", seed=s))
    ceil = single_modality_ceiling()
    print("-" * 64)
    print(f"HetSable (mixed)          : {np.mean(mixed):.3f} +/- {np.std(mixed):.3f}")
    print(f"Single-modality (trained) : {np.mean(disc):.3f} +/- {np.std(disc):.3f}")
    print(f"Single-modality (optimal ceiling) : {ceil:.3f}")
    print(f"HetSable - ceiling        : {np.mean(mixed) - ceil:.3f}")
    print(f"(elapsed {time.time()-t0:.0f}s)")
