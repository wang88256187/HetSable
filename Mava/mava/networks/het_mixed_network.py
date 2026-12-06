# Copyright 2022 InstaDeep Ltd. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""HetSable with mixed discrete/continuous action spaces across agent types.

This demonstrates the capability that distinguishes HetSable from Sable-Pad and
MAT: a single team in which *different agent types emit different action
modalities* -- some Categorical (discrete), some Gaussian (continuous). Sable-Pad
and MAT assume one global ``action_space_type`` and cannot represent such a team.

We reuse the real HetSable encoder (retention) and decoder block, and replace the
single action head with **per-type heads** (Categorical for discrete types,
Gaussian for continuous). The autoregressive decode dispatches on each agent's
*static* type, so the Python loop branches on modality at trace time. Training is
teacher-forced (one parallel pass with the decoder's causal mask); acting samples
agents sequentially. Theorem 1 certifies advantage decomposition still holds.

Action bookkeeping: a unified per-agent buffer ``act_buf`` of shape (B, N, W) with
W = max continuous dim, holds either the discrete index in slot 0 (discrete types)
or the continuous vector (continuous types). The autoregressive *input* token is
modality-agnostic: ``[ one-hot(max_disc) | cont(max_cont) | start_flag ]``.
"""

from typing import Tuple

import chex
import distrax
import jax
import jax.numpy as jnp
import tensorflow_probability.substrates.jax.distributions as tfd
from flax import linen as nn
from flax.linen.initializers import orthogonal
from omegaconf import DictConfig

from mava.networks.distributions import TanhTransformedDistribution
from mava.networks.het_sable_network import HetEncoder
from mava.networks.sable_network import DecodeBlock
from mava.networks.utils.sable.decode import _MIN_SCALE
from mava.systems.sable.types import SableNetworkConfig
from mava.types import Observation

_DISCRETE = "discrete"
_CONTINUOUS = "continuous"


class HetMixedNetwork(nn.Module):
    """Type-conditioned autoregressive policy with mixed per-type action modalities."""

    n_agents: int
    net_config: SableNetworkConfig
    memory_config: DictConfig
    agent_types: Tuple[int, ...]  # static, len n_agents
    n_types: int
    type_modalities: Tuple[str, ...]  # len n_types, "discrete"/"continuous"
    type_action_dims: Tuple[int, ...]  # len n_types

    def setup(self) -> None:
        self.max_disc = max(
            [d for d, m in zip(self.type_action_dims, self.type_modalities) if m == _DISCRETE],
            default=1,
        )
        self.max_cont = max(
            [d for d, m in zip(self.type_action_dims, self.type_modalities) if m == _CONTINUOUS],
            default=1,
        )
        self.token_dim = self.max_disc + self.max_cont + 1

        self.encoder = HetEncoder(
            self.net_config, self.memory_config, self.n_agents, self.n_types,
            jnp.asarray(self.agent_types),
        )
        self.ln = nn.RMSNorm()
        self.action_encoder = nn.Sequential(
            [nn.Dense(self.net_config.embed_dim, kernel_init=orthogonal(jnp.sqrt(2))), nn.gelu]
        )
        self.heads = [
            nn.Dense(self.type_action_dims[k], kernel_init=orthogonal(0.01), name=f"head_{k}")
            for k in range(self.n_types)
        ]
        self.log_stds = [
            self.param(f"log_std_{k}", nn.initializers.zeros, (self.type_action_dims[k],))
            if self.type_modalities[k] == _CONTINUOUS
            else None
            for k in range(self.n_types)
        ]
        self.blocks = [
            DecodeBlock(self.net_config, self.memory_config, self.n_agents, name=f"dec_{b}")
            for b in range(self.net_config.n_block)
        ]

    # ---- shared pieces -------------------------------------------------------
    def _encode(self, obs: Observation) -> Tuple[chex.Array, chex.Array]:
        hs_shape = (
            obs.agents_view.shape[0], self.net_config.n_head, self.net_config.n_block,
            self.net_config.embed_dim // self.net_config.n_head,
            self.net_config.embed_dim // self.net_config.n_head,
        )
        dones = jnp.zeros((obs.agents_view.shape[0], self.n_agents), dtype=bool)
        step = jnp.zeros((obs.agents_view.shape[0], self.n_agents), dtype=jnp.int32)
        value, obs_rep, _ = self.encoder(obs.agents_view, jnp.zeros(hs_shape), dones, step)
        return jnp.squeeze(value, axis=-1), obs_rep

    def _trunk(self, tokens: chex.Array, obs_rep: chex.Array) -> chex.Array:
        B = tokens.shape[0]
        hs_shape = (
            B, self.net_config.n_head,
            self.net_config.embed_dim // self.net_config.n_head,
            self.net_config.embed_dim // self.net_config.n_head,
        )
        dones = jnp.zeros((B, self.n_agents), dtype=bool)
        step = jnp.zeros((B, self.n_agents), dtype=jnp.int32)
        x = self.ln(self.action_encoder(tokens))
        for block in self.blocks:
            hs = (jnp.zeros(hs_shape), jnp.zeros(hs_shape))
            x, _ = block(x=x, obs_rep=obs_rep, hstates=hs, dones=dones, step_count=step)
        return x

    def _token_from_actbuf(self, act_buf: chex.Array, known: int) -> chex.Array:
        """Build the shifted input tokens from an action buffer.

        Position i's token represents agent (i-1)'s action; position 0 is the start
        token. `known` = number of leading agents whose actions are filled (the rest
        contribute start/zero tokens). Modality-agnostic concat layout."""
        B = act_buf.shape[0]
        onehot = jnp.zeros((B, self.n_agents, self.max_disc))
        cont = jnp.zeros((B, self.n_agents, self.max_cont))
        start = jnp.zeros((B, self.n_agents, 1)).at[:, 0, 0].set(1.0)
        for i in range(1, self.n_agents):
            if i - 1 >= known:
                continue
            k = int(self.agent_types[i - 1])
            if self.type_modalities[k] == _DISCRETE:
                idx = act_buf[:, i - 1, 0].astype(jnp.int32)
                onehot = onehot.at[:, i, :].set(jax.nn.one_hot(idx, self.max_disc))
            else:
                cont = cont.at[:, i, :].set(act_buf[:, i - 1, :])
        return jnp.concatenate([onehot, cont, start], axis=-1)

    def _dist(self, x_i: chex.Array, agent_idx: int):
        """Distribution for agent `agent_idx` from its trunk output x_i (B, embed)."""
        k = int(self.agent_types[agent_idx])
        out = self.heads[k](x_i)
        if self.type_modalities[k] == _DISCRETE:
            return distrax.Categorical(logits=out), _DISCRETE
        std = jax.nn.softplus(self.log_stds[k]) + _MIN_SCALE
        base = tfd.Normal(loc=out, scale=std)
        return tfd.Independent(TanhTransformedDistribution(base), 1), _CONTINUOUS

    # ---- public API ----------------------------------------------------------
    def act(self, obs: Observation, key: chex.PRNGKey):
        """Sequentially sample mixed actions. Returns (act_buf, log_prob (B,N), value)."""
        value, obs_rep = self._encode(obs)
        B = obs.agents_view.shape[0]
        act_buf = jnp.zeros((B, self.n_agents, self.max_cont))
        log_probs = jnp.zeros((B, self.n_agents))
        for i in range(self.n_agents):
            tokens = self._token_from_actbuf(act_buf, known=i)
            x = self._trunk(tokens, obs_rep)
            dist, modality = self._dist(x[:, i], i)
            key, sk = jax.random.split(key)
            a = dist.sample(seed=sk)
            lp = dist.log_prob(a)
            if modality == _DISCRETE:
                act_buf = act_buf.at[:, i, 0].set(a.astype(jnp.float32))
            else:
                act_buf = act_buf.at[:, i, :].set(a)
            log_probs = log_probs.at[:, i].set(lp)
        return act_buf, log_probs, value

    def evaluate(self, obs: Observation, act_buf: chex.Array):
        """Teacher-forced: log_prob (B,N), entropy (B,N), value (B,) for given actions."""
        value, obs_rep = self._encode(obs)
        tokens = self._token_from_actbuf(act_buf, known=self.n_agents)
        x = self._trunk(tokens, obs_rep)  # (B, N, embed); causal mask => position i sees <i
        B = obs.agents_view.shape[0]
        log_probs = jnp.zeros((B, self.n_agents))
        entropies = jnp.zeros((B, self.n_agents))
        for i in range(self.n_agents):
            dist, modality = self._dist(x[:, i], i)
            if modality == _DISCRETE:
                a = act_buf[:, i, 0].astype(jnp.int32)
                ent = dist.entropy()
            else:
                a = act_buf[:, i, :]
                ent = -dist.log_prob(a)  # entropy proxy for tanh-normal (no closed form)
            log_probs = log_probs.at[:, i].set(dist.log_prob(a))
            entropies = entropies.at[:, i].set(ent)
        return log_probs, entropies, value
