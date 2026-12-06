"""Sable-Sep: one separate, type-blind Sable (encoder + decoder, own parameters) per agent type.

Every network sees the whole joint sequence (all agents, all timesteps), exactly as the probe's
Sable-Sep (one network per type over the full input, each agent reads its own type's network).
Agent i takes its value and action distribution from network tau(i). At execution the decoders are
coupled through the autoregressive action sequence: the action sampled for agent i (from network
tau(i)) is fed to every network's decoder for the next agent. Decays are Sable's fixed ones.

Interface-compatible with HetSableNetwork in het_rec_sable (same fields, `agent_types` can be
swapped with `clone` for the agent-shuffled training batch, hidden state has a per-type axis
(B, H, n_block, G, hs, hs) as given by get_init_hidden_state_het(..., True)).
Discrete actions only.
"""
from typing import Optional, Tuple

import chex
import distrax
import jax
import jax.numpy as jnp
from flax import linen as nn
from omegaconf import DictConfig

from mava.networks.sable_network import Decoder, Encoder
from mava.networks.utils.sable import act_encoder_fn, train_encoder_fn
from mava.networks.utils.sable.decode import get_shifted_discrete_actions
from mava.systems.sable.types import HiddenStates, SableNetworkConfig
from mava.types import Observation


def _hs_of(hstates: HiddenStates, g: int) -> HiddenStates:
    return HiddenStates(*[x[:, :, :, g] for x in hstates])


def _stack_hs(per_type) -> HiddenStates:
    return HiddenStates(*[jnp.stack(xs, axis=3) for xs in zip(*per_type)])


class SableSepNetwork(nn.Module):
    n_agents: int
    n_agents_per_chunk: int
    action_dim: int
    net_config: SableNetworkConfig
    memory_config: DictConfig
    agent_types: chex.Array  # (n_agents,)
    n_types: int
    action_space_type: str = "discrete"
    type_conditioned_decay: bool = True  # unused; kept for interface compatibility

    def setup(self) -> None:
        assert self.action_space_type == "discrete", "Sable-Sep is implemented for discrete actions"
        kappas = 1 - jnp.exp(jnp.linspace(jnp.log(1 / 32), jnp.log(1 / 512), self.net_config.n_head))
        self.decay_kappas = (kappas * self.memory_config.decay_scaling_factor)[None, :, None, None, None]
        self.encoders = [Encoder(self.net_config, self.memory_config, self.n_agents_per_chunk)
                         for _ in range(self.n_types)]
        self.decoders = [Decoder(self.net_config, self.memory_config, self.n_agents_per_chunk,
                                 self.action_dim, self.action_space_type)
                         for _ in range(self.n_types)]

    def _decode_train(self, decoder, obs_rep, shifted, hstates, dones, step_count):
        chunk = self.memory_config.chunk_size
        B, S, _ = obs_rep.shape
        logit = jnp.zeros((B, S, self.action_dim))
        for c in range(S // chunk):
            sl = slice(c * chunk, (c + 1) * chunk)
            lg, hstates = decoder(action=shifted[:, sl], obs_rep=obs_rep[:, sl], hstates=hstates,
                                  dones=dones[:, sl], step_count=step_count[:, sl])
            logit = logit.at[:, sl].set(lg)
        return logit

    def __call__(
        self,
        observation: Observation,
        action: chex.Array,
        hstates: HiddenStates,
        dones: chex.Array,
        rng_key: Optional[chex.PRNGKey] = None,
    ) -> Tuple[chex.Array, chex.Array, chex.Array, chex.Array]:
        """Training phase (teacher-forced on the stored actions)."""
        obs, legal, step_count = observation.agents_view, observation.action_mask, observation.step_count
        S = obs.shape[1]
        types = jnp.tile(self.agent_types, S // self.n_agents)  # (S,)
        sel = jax.nn.one_hot(types, self.n_types)  # (S, G)
        shifted = get_shifted_discrete_actions(action, legal, n_agents=self.n_agents)
        value, logit = 0.0, 0.0
        for g in range(self.n_types):
            hs = _hs_of(hstates, g)
            v, rep, _ = train_encoder_fn(encoder=self.encoders[g], obs=obs, hstate=hs[0],
                                         dones=dones, step_count=step_count,
                                         chunk_size=self.memory_config.chunk_size)
            lg = self._decode_train(self.decoders[g], rep, shifted, hs[1:], dones, step_count)
            value = value + sel[None, :, g] * v[..., 0]
            logit = logit + sel[None, :, g, None] * lg
        masked = jnp.where(legal, logit, jnp.finfo(jnp.float32).min)
        dist = distrax.Categorical(logits=masked)
        return value, dist.log_prob(action), dist.entropy(), dist

    def get_actions(
        self,
        observation: Observation,
        hstates: HiddenStates,
        key: chex.PRNGKey,
    ) -> Tuple[chex.Array, chex.Array, chex.Array, HiddenStates]:
        """Execution phase: one timestep for all agents, coupled autoregressive decoding."""
        obs, legal, step_count = observation.agents_view, observation.action_mask, observation.step_count
        B, N, A = legal.shape
        sel = jax.nn.one_hot(self.agent_types, self.n_types)  # (N, G)
        hs = [jax.tree.map(lambda x: x * self.decay_kappas, _hs_of(hstates, g))
              for g in range(self.n_types)]
        value, reps, enc_hs = 0.0, [], []
        for g in range(self.n_types):
            v, rep, h = act_encoder_fn(encoder=self.encoders[g], obs=obs, decayed_hstate=hs[g][0],
                                       step_count=step_count, chunk_size=self.n_agents_per_chunk)
            value = value + sel[None, :, g] * v[..., 0]
            reps.append(rep)
            enc_hs.append(h)
        dec_hs = [hs[g][1:] for g in range(self.n_types)]

        shifted = jnp.zeros((B, N, A + 1)).at[:, 0, 0].set(1)
        out_a = jnp.zeros((B, N), jnp.int32)
        out_lp = jnp.zeros((B, N))
        for i in range(N):
            logit = 0.0
            for g in range(self.n_types):
                lg, dec_hs[g] = self.decoders[g].recurrent(
                    action=shifted[:, i:i + 1], obs_rep=reps[g][:, i:i + 1], hstates=dec_hs[g],
                    step_count=step_count[:, i:i + 1])
                logit = logit + sel[i, g] * lg
            masked = jnp.where(legal[:, i:i + 1], logit, jnp.finfo(jnp.float32).min)
            key, sk = jax.random.split(key)
            a, lp = distrax.Categorical(logits=masked).sample_and_log_prob(seed=sk)
            out_a = out_a.at[:, i].set(a[:, 0])
            out_lp = out_lp.at[:, i].set(lp[:, 0])
            shifted = shifted.at[:, i + 1, 1:].set(jax.nn.one_hot(a[:, 0], A), mode="drop")

        new_hs = _stack_hs([HiddenStates(enc_hs[g], dec_hs[g][0], dec_hs[g][1])
                            for g in range(self.n_types)])
        return out_a, out_lp, value, new_hs
