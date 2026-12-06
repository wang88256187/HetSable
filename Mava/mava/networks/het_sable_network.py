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

"""HetSable: type-conditioned (FiLM) extension of Sable for heterogeneous agents.

This module deliberately reuses the unmodified `EncodeBlock`, `DecodeBlock` and
`MultiScaleRetention` building blocks from `mava.networks.sable_network` /
`mava.networks.retention`. The only addition is a `TypeFiLM` modulation applied
right after the (shared) observation/action embedding, and right before the
(shared) output heads. `agent_types` is a *static* per-agent-index array fixed
at construction time (analogous to `n_agents`), not a per-timestep network
input, since an agent's type does not change within an episode/scenario.

At initialisation, `TypeFiLM` is the identity map (gamma=1, beta=0), so
HetSable is exactly equivalent to vanilla Sable until type-specific
specialisation emerges through training.
"""

from functools import partial
from typing import Optional, Tuple

import chex
import jax.numpy as jnp
from flax import linen as nn
from flax.linen.initializers import orthogonal, zeros
from jax import tree
from omegaconf import DictConfig

import distrax
import jax
import tensorflow_probability.substrates.jax.distributions as tfd

from mava.networks.distributions import TanhTransformedDistribution
from mava.networks.het_retention import TypeConditionedMultiScaleRetention
from mava.networks.sable_network import DecodeBlock, EncodeBlock
from mava.networks.torsos import SwiGLU
from mava.networks.utils.sable import (
    act_encoder_fn,
    continuous_train_decoder_fn,
    discrete_train_decoder_fn,
    train_encoder_fn,
)
from mava.networks.utils.sable.decode import _MIN_SCALE
from mava.systems.sable.types import HiddenStates, SableNetworkConfig
from mava.types import Observation
from mava.utils.network_utils import _CONTINUOUS, _DISCRETE

# Init for the per-type decay logits w_{h,k}: sigmoid(3.0) ~ 0.95, so kappa_typed
# starts ~ base_kappa (see HetSableNetwork.setup for the rationale).
_DECAY_LOGIT_INIT = 3.0


def het_discrete_autoregressive_act(
    decoder: nn.Module,
    obs_rep: chex.Array,
    hstates: chex.Array,
    legal_actions: chex.Array,
    step_count: chex.Array,
    key: chex.PRNGKey,
) -> Tuple[chex.Array, chex.Array, chex.Array]:
    """Same as `mava.networks.utils.sable.decode.discrete_autoregressive_act`, but passes the
    static per-call agent index through to `HetDecoder.recurrent` so it can look up that
    agent's type (required since each call only sees a length-1 sequence)."""
    B, N, A = legal_actions.shape

    shifted_actions = jnp.zeros((B, N, A + 1))
    shifted_actions = shifted_actions.at[:, 0, 0].set(1)

    output_action = jnp.zeros((B, N, 1))
    output_action_log = jnp.zeros_like(output_action)

    for i in range(N):
        logit, hstates = decoder.recurrent(
            action=shifted_actions[:, i : i + 1, :],
            obs_rep=obs_rep[:, i : i + 1, :],
            hstates=hstates,
            step_count=step_count[:, i : i + 1],
            agent_idx=i,
        )
        masked_logits = jnp.where(
            legal_actions[:, i : i + 1, :],
            logit,
            jnp.finfo(jnp.float32).min,
        )
        distribution = distrax.Categorical(logits=masked_logits)
        key, sample_key = jax.random.split(key)
        action, action_log = distribution.sample_and_log_prob(seed=sample_key)
        output_action = output_action.at[:, i, :].set(action)
        output_action_log = output_action_log.at[:, i, :].set(action_log)

        shifted_actions = shifted_actions.at[:, i + 1, 1:].set(
            jax.nn.one_hot(action[:, 0], A), mode="drop"
        )
    output_actions = output_action.astype(jnp.int32)
    output_actions = jnp.squeeze(output_actions, axis=-1)
    output_action_log = jnp.squeeze(output_action_log, axis=-1)
    return output_actions, output_action_log, hstates


def het_continuous_autoregressive_act(
    decoder: nn.Module,
    obs_rep: chex.Array,
    hstates: chex.Array,
    legal_actions: chex.Array,
    step_count: chex.Array,
    action_dim: int,
    key: chex.PRNGKey,
) -> Tuple[chex.Array, chex.Array, chex.Array]:
    """Same as `..decode.continuous_autoregressive_act`, but passes the static per-call agent
    index through to `HetDecoder.recurrent` (see `het_discrete_autoregressive_act`)."""
    del legal_actions

    B, N = step_count.shape
    shifted_actions = jnp.zeros((B, N, action_dim))
    output_action = jnp.zeros((B, N, action_dim))
    output_action_log = jnp.zeros((B, N))

    for i in range(N):
        act_mean, hstates = decoder.recurrent(
            action=shifted_actions[:, i : i + 1, :],
            obs_rep=obs_rep[:, i : i + 1, :],
            hstates=hstates,
            step_count=step_count[:, i : i + 1],
            agent_idx=i,
        )
        action_std = jax.nn.softplus(decoder.log_std) + _MIN_SCALE

        key, sample_key = jax.random.split(key)

        base_distribution = tfd.Normal(loc=act_mean, scale=action_std)
        distribution = tfd.Independent(
            TanhTransformedDistribution(base_distribution),
            reinterpreted_batch_ndims=1,
        )

        action = distribution.sample(seed=sample_key)
        action_log = distribution.log_prob(action)

        output_action = output_action.at[:, i, :].set(action[:, i, :])
        output_action_log = output_action_log.at[:, i].set(action_log[:, i])
        shifted_actions = shifted_actions.at[:, i + 1, :].set(action[:, i, :], mode="drop")

    return output_action, output_action_log, hstates


class TypeFiLM(nn.Module):
    """Feature-wise linear modulation conditioned on a static per-agent type id.

    gamma/beta are produced from a small type-embedding table via a
    zero-initialised Dense layer, so this module is the identity function at
    init (gamma == 1, beta == 0) and only diverges from it as training shapes
    per-type specialisation.
    """

    n_types: int
    embed_dim: int
    type_embed_dim: int = 16

    def setup(self) -> None:
        self.type_embed = nn.Embed(num_embeddings=self.n_types, features=self.type_embed_dim)
        self.to_gamma_beta = nn.Dense(
            2 * self.embed_dim, kernel_init=zeros, bias_init=zeros
        )

    def __call__(self, x: chex.Array, agent_types: chex.Array) -> chex.Array:
        """Modulate `x` (..., C, embed_dim) using per-position type ids `agent_types` (C,)."""
        gamma_beta = self.to_gamma_beta(self.type_embed(agent_types))  # (C, 2 * embed_dim)
        gamma, beta = jnp.split(gamma_beta, 2, axis=-1)
        gamma = 1.0 + gamma
        return x * gamma[None, :, :] + beta[None, :, :]


def _tile_agent_types(agent_types: chex.Array, seq_len: int, n_agents: int) -> chex.Array:
    """Tile the per-agent type ids to match a (possibly multi-timestep) chunk length."""
    chex.assert_equal(seq_len % n_agents, 0)
    return jnp.tile(agent_types, seq_len // n_agents)


class HetEncodeBlock(nn.Module):
    """Encoder block using type-conditioned decay retention (design doc 3.2).

    Drop-in replacement for `EncodeBlock` with identical `__call__`/`recurrent`
    signatures (so the existing chunk/encode utilities are reused unchanged); the
    only difference is the retention mechanism and the extra type fields it needs.
    """

    net_config: SableNetworkConfig
    memory_config: DictConfig
    n_agents: int
    kappa_typed: chex.Array  # (n_head, n_types)
    n_types: int
    agent_types: chex.Array  # (n_agents,)

    def setup(self) -> None:
        self.ln1 = nn.RMSNorm()
        self.ln2 = nn.RMSNorm()
        self.retn = TypeConditionedMultiScaleRetention(
            embed_dim=self.net_config.embed_dim,
            n_head=self.net_config.n_head,
            n_agents=self.n_agents,
            memory_config=self.memory_config,
            kappa_typed=self.kappa_typed,
            n_types=self.n_types,
            agent_types=self.agent_types,
            masked=False,  # Full retention for the encoder
        )
        self.ffn = SwiGLU(self.net_config.embed_dim, self.net_config.embed_dim)

    def __call__(
        self, x: chex.Array, hstate: chex.Array, dones: chex.Array, step_count: chex.Array
    ) -> Tuple[chex.Array, chex.Array]:
        ret, updated_hstate = self.retn(
            key=x, query=x, value=x, hstate=hstate, dones=dones, step_count=step_count
        )
        x = self.ln1(x + ret)
        output = self.ln2(x + self.ffn(x))
        return output, updated_hstate

    def recurrent(
        self, x: chex.Array, hstate: chex.Array, step_count: chex.Array
    ) -> Tuple[chex.Array, chex.Array]:
        ret, updated_hstate = self.retn.recurrent(
            key_n=x, query_n=x, value_n=x, hstate=hstate, step_count=step_count
        )
        x = self.ln1(x + ret)
        output = self.ln2(x + self.ffn(x))
        return output, updated_hstate


class HetDecodeBlock(nn.Module):
    """Decoder block using type-conditioned decay retention (design doc 3.2).

    Mirrors `DecodeBlock`; `recurrent` additionally threads the static `agent_idx`
    (the agent being decoded) down to the retention, needed for the per-agent
    autoregressive path to look up that agent's type from a length-1 sequence.
    """

    net_config: SableNetworkConfig
    memory_config: DictConfig
    n_agents: int
    kappa_typed: chex.Array  # (n_head, n_types)
    n_types: int
    agent_types: chex.Array  # (n_agents,)

    def setup(self) -> None:
        self.ln1, self.ln2, self.ln3 = nn.RMSNorm(), nn.RMSNorm(), nn.RMSNorm()
        retn_kwargs = dict(
            embed_dim=self.net_config.embed_dim,
            n_head=self.net_config.n_head,
            n_agents=self.n_agents,
            memory_config=self.memory_config,
            kappa_typed=self.kappa_typed,
            n_types=self.n_types,
            agent_types=self.agent_types,
            masked=True,  # Masked retention for the decoder
        )
        self.retn1 = TypeConditionedMultiScaleRetention(**retn_kwargs)
        self.retn2 = TypeConditionedMultiScaleRetention(**retn_kwargs)
        self.ffn = SwiGLU(self.net_config.embed_dim, self.net_config.embed_dim)

    def __call__(
        self,
        x: chex.Array,
        obs_rep: chex.Array,
        hstates: Tuple[chex.Array, chex.Array],
        dones: chex.Array,
        step_count: chex.Array,
    ) -> Tuple[chex.Array, Tuple[chex.Array, chex.Array]]:
        hs1, hs2 = hstates
        ret, hs1_new = self.retn1(
            key=x, query=x, value=x, hstate=hs1, dones=dones, step_count=step_count
        )
        ret = self.ln1(x + ret)
        ret2, hs2_new = self.retn2(
            key=ret, query=obs_rep, value=ret, hstate=hs2, dones=dones, step_count=step_count
        )
        y = self.ln2(obs_rep + ret2)
        output = self.ln3(y + self.ffn(y))
        return output, (hs1_new, hs2_new)

    def recurrent(
        self,
        x: chex.Array,
        obs_rep: chex.Array,
        hstates: Tuple[chex.Array, chex.Array],
        step_count: chex.Array,
        agent_idx: Optional[int] = None,
    ) -> Tuple[chex.Array, Tuple[chex.Array, chex.Array]]:
        hs1, hs2 = hstates
        ret, hs1_new = self.retn1.recurrent(
            key_n=x, query_n=x, value_n=x, hstate=hs1, step_count=step_count, agent_idx=agent_idx
        )
        ret = self.ln1(x + ret)
        ret2, hs2_new = self.retn2.recurrent(
            key_n=ret, query_n=obs_rep, value_n=ret, hstate=hs2, step_count=step_count,
            agent_idx=agent_idx,
        )
        y = self.ln2(obs_rep + ret2)
        output = self.ln3(y + self.ffn(y))
        return output, (hs1_new, hs2_new)


class HetEncoder(nn.Module):
    """Sable encoder with type-conditioned observation embedding and value head."""

    net_config: SableNetworkConfig
    memory_config: DictConfig
    n_agents: int
    n_types: int
    agent_types: chex.Array  # (n_agents,) static type id per agent index
    type_conditioned_decay: bool = False
    kappa_typed: Optional[chex.Array] = None  # (n_head, n_types), required if type-conditioned

    def setup(self) -> None:
        self.ln = nn.RMSNorm()

        self.obs_encoder = nn.Sequential(
            [
                nn.RMSNorm(),
                nn.Dense(
                    self.net_config.embed_dim, kernel_init=orthogonal(jnp.sqrt(2)), use_bias=False
                ),
                nn.gelu,
            ],
        )
        self.obs_film = TypeFiLM(n_types=self.n_types, embed_dim=self.net_config.embed_dim)
        self.head_film = TypeFiLM(n_types=self.n_types, embed_dim=self.net_config.embed_dim)
        self.head = nn.Sequential(
            [
                nn.Dense(self.net_config.embed_dim, kernel_init=orthogonal(jnp.sqrt(2))),
                nn.gelu,
                nn.RMSNorm(),
                nn.Dense(1, kernel_init=orthogonal(0.01)),
            ],
        )

        if self.type_conditioned_decay:
            self.blocks = [
                HetEncodeBlock(
                    self.net_config,
                    self.memory_config,
                    self.n_agents,
                    self.kappa_typed,
                    self.n_types,
                    self.agent_types,
                    name=f"encoder_block_{block_id}",
                )
                for block_id in range(self.net_config.n_block)
            ]
        else:
            self.blocks = [
                EncodeBlock(
                    self.net_config,
                    self.memory_config,
                    self.n_agents,
                    name=f"encoder_block_{block_id}",
                )
                for block_id in range(self.net_config.n_block)
            ]

    def __call__(
        self, obs: chex.Array, hstate: chex.Array, dones: chex.Array, step_count: chex.Array
    ) -> Tuple[chex.Array, chex.Array, chex.Array]:
        """Apply chunkwise encoding."""
        updated_hstate = jnp.zeros_like(hstate)
        tiled_types = _tile_agent_types(self.agent_types, obs.shape[1], self.n_agents)
        obs_rep = self.obs_film(self.obs_encoder(obs), tiled_types)

        for i, block in enumerate(self.blocks):
            hs = hstate[:, :, i]
            obs_rep, hs_new = block(self.ln(obs_rep), hs, dones, step_count)
            updated_hstate = updated_hstate.at[:, :, i].set(hs_new)

        value = self.head(self.head_film(obs_rep, tiled_types))

        return value, obs_rep, updated_hstate

    def recurrent(
        self, obs: chex.Array, hstate: chex.Array, step_count: chex.Array
    ) -> Tuple[chex.Array, chex.Array, chex.Array]:
        """Apply recurrent encoding."""
        updated_hstate = jnp.zeros_like(hstate)
        tiled_types = _tile_agent_types(self.agent_types, obs.shape[1], self.n_agents)
        obs_rep = self.obs_film(self.obs_encoder(obs), tiled_types)

        for i, block in enumerate(self.blocks):
            hs = hstate[:, :, i]
            obs_rep, hs_new = block.recurrent(self.ln(obs_rep), hs, step_count)
            updated_hstate = updated_hstate.at[:, :, i].set(hs_new)

        value = self.head(self.head_film(obs_rep, tiled_types))

        return value, obs_rep, updated_hstate


class HetDecoder(nn.Module):
    """Sable decoder with type-conditioned action embedding and output head.

    `action_dim` is the *padded* max action dimension across all agent types;
    illegal/padding logits for a given agent's type are expected to be masked
    out via the existing `legal_actions` mechanism (env-provided action mask),
    so no further architectural change is required to support discrete
    heterogeneous action spaces of differing true size.
    """

    net_config: SableNetworkConfig
    memory_config: DictConfig
    n_agents: int
    n_types: int
    agent_types: chex.Array  # (n_agents,) static type id per agent index
    action_dim: int
    action_space_type: str = _DISCRETE
    type_conditioned_decay: bool = False
    kappa_typed: Optional[chex.Array] = None  # (n_head, n_types), required if type-conditioned

    def setup(self) -> None:
        self.ln = nn.RMSNorm()

        use_bias = self.action_space_type == _CONTINUOUS
        self.action_encoder = nn.Sequential(
            [
                nn.Dense(
                    self.net_config.embed_dim,
                    use_bias=use_bias,
                    kernel_init=orthogonal(jnp.sqrt(2)),
                ),
                nn.gelu,
            ],
        )
        self.action_film = TypeFiLM(n_types=self.n_types, embed_dim=self.net_config.embed_dim)
        self.head_film = TypeFiLM(n_types=self.n_types, embed_dim=self.net_config.embed_dim)

        self.log_std = (
            self.param("log_std", nn.initializers.zeros, (self.action_dim,))
            if self.action_space_type == _CONTINUOUS
            else None
        )

        self.head = nn.Sequential(
            [
                nn.Dense(self.net_config.embed_dim, kernel_init=orthogonal(jnp.sqrt(2))),
                nn.gelu,
                nn.RMSNorm(),
                nn.Dense(self.action_dim, kernel_init=orthogonal(0.01)),
            ],
        )

        if self.type_conditioned_decay:
            self.blocks = [
                HetDecodeBlock(
                    self.net_config,
                    self.memory_config,
                    self.n_agents,
                    self.kappa_typed,
                    self.n_types,
                    self.agent_types,
                    name=f"decoder_block_{block_id}",
                )
                for block_id in range(self.net_config.n_block)
            ]
        else:
            self.blocks = [
                DecodeBlock(
                    self.net_config,
                    self.memory_config,
                    self.n_agents,
                    name=f"decoder_block_{block_id}",
                )
                for block_id in range(self.net_config.n_block)
            ]

    def __call__(
        self,
        action: chex.Array,
        obs_rep: chex.Array,
        hstates: Tuple[chex.Array, chex.Array],
        dones: chex.Array,
        step_count: chex.Array,
    ) -> Tuple[chex.Array, Tuple[chex.Array, chex.Array]]:
        """Apply chunkwise decoding."""
        updated_hstates = tree.map(jnp.zeros_like, hstates)
        tiled_types = _tile_agent_types(self.agent_types, action.shape[1], self.n_agents)
        action_embeddings = self.action_film(self.action_encoder(action), tiled_types)
        x = self.ln(action_embeddings)

        for i, block in enumerate(self.blocks):
            hs = tree.map(lambda x, j=i: x[:, :, j], hstates)
            x, hs_new = block(x=x, obs_rep=obs_rep, hstates=hs, dones=dones, step_count=step_count)
            updated_hstates = tree.map(
                lambda x, y, j=i: x.at[:, :, j].set(y), updated_hstates, hs_new
            )

        logit = self.head(self.head_film(x, tiled_types))

        return logit, updated_hstates

    def recurrent(
        self,
        action: chex.Array,
        obs_rep: chex.Array,
        hstates: Tuple[chex.Array, chex.Array],
        step_count: chex.Array,
        agent_idx: Optional[int] = None,
    ) -> Tuple[chex.Array, Tuple[chex.Array, chex.Array]]:
        """Apply recurrent decoding.

        `agent_idx`: when the autoregressive inference loop calls this method one agent
        at a time (sequence length 1), the caller must pass the static agent index
        explicitly -- it cannot be recovered from the (length-1) sequence shape the way
        it can for the full-timestep chunkwise/encoder paths. See
        `het_discrete_autoregressive_act` / `het_continuous_autoregressive_act`.
        """
        updated_hstates = tree.map(jnp.zeros_like, hstates)
        if agent_idx is None:
            tiled_types = _tile_agent_types(self.agent_types, action.shape[1], self.n_agents)
        else:
            tiled_types = self.agent_types[agent_idx][None]
        action_embeddings = self.action_film(self.action_encoder(action), tiled_types)
        x = self.ln(action_embeddings)

        for i, block in enumerate(self.blocks):
            hs = tree.map(lambda x, i=i: x[:, :, i], hstates)
            if self.type_conditioned_decay:
                x, hs_new = block.recurrent(
                    x=x, obs_rep=obs_rep, hstates=hs, step_count=step_count, agent_idx=agent_idx
                )
            else:
                x, hs_new = block.recurrent(
                    x=x, obs_rep=obs_rep, hstates=hs, step_count=step_count
                )
            updated_hstates = tree.map(
                lambda x, y, j=i: x.at[:, :, j].set(y), updated_hstates, hs_new
            )

        logit = self.head(self.head_film(x, tiled_types))

        return logit, updated_hstates


class HetSableNetwork(nn.Module):
    """HetSable network: Sable with type-conditioned (FiLM) I/O for heterogeneous agents."""

    n_agents: int
    n_agents_per_chunk: int
    action_dim: int
    net_config: SableNetworkConfig
    memory_config: DictConfig
    agent_types: chex.Array  # (n_agents,) static type id per agent index, 0..n_types-1
    n_types: int
    action_space_type: str = _DISCRETE
    # Design doc 3.2: when True, each type gets its own learnable decay rate
    # kappa_{h,k} = kappa_h * sigmoid(w_{h,k}); when False, HetSable is FiLM-only
    # (3.1) and uses the shared per-head decay, identical to before.
    type_conditioned_decay: bool = False

    def setup(self) -> None:
        if self.action_space_type not in [_DISCRETE, _CONTINUOUS]:
            raise ValueError(f"Invalid action space type: {self.action_space_type}")

        assert (
            self.memory_config.decay_scaling_factor >= 0
            and self.memory_config.decay_scaling_factor <= 1
        ), "Decay scaling factor should be between 0 and 1"

        chex.assert_shape(self.agent_types, (self.n_agents,))
        # Note: we deliberately don't assert `max(agent_types) < n_types` here -- `setup()`
        # runs under jax tracing (jit/scan), where pulling a concrete Python int out of a
        # traced array fails. Correctness of `agent_types` values is the caller's
        # responsibility (see `mava.utils.heterogeneity.get_agent_types`).

        # Base per-head decay rates (the original multi-scale gradient), shape (n_head,).
        base_kappa = 1 - jnp.exp(
            jnp.linspace(jnp.log(1 / 32), jnp.log(1 / 512), self.net_config.n_head)
        )
        base_kappa = base_kappa * self.memory_config.decay_scaling_factor

        kappa_typed = None
        if int(self.memory_config.get("routed_banks", 0) or 0) > 0:
            assert self.type_conditioned_decay and self.memory_config.get("two_sided_decay", False), (
                "memory routing needs type_conditioned_decay=True and two_sided_decay=True"
            )
        if self.type_conditioned_decay:
            # kappa_{h,k} = kappa_h * sigmoid(w_{h,k}). We initialise w to a positive
            # constant (sigmoid ~ 0.95) so at the start kappa_typed ~ base_kappa, i.e.
            # the model begins ~equivalent to shared-decay HetSable and learns to
            # *specialise* (forget faster) per type from there -- removing the init-shift
            # confound a zero-init (sigmoid=0.5 -> kappa halved) would introduce.
            if self.memory_config.get("two_sided_decay", False):
                # Two-sided: kappa_{h,k} = kappa_max * sigmoid(b_h + w_{h,k}), with b_h set so
                # the initial decay equals the base and w = 0, so a type can lengthen as well as
                # shorten its horizon. The cap kappa_max < 1 keeps the recurrent state bounded;
                # without it kappa -> 1 lets the state accumulate until training diverges.
                kappa_max = float(self.memory_config.get("decay_cap", 0.99))
                init_frac = base_kappa / kappa_max
                decay_base_logits = self.param(
                    "decay_base_logits",
                    lambda _, shape: jnp.log(init_frac) - jnp.log1p(-init_frac),
                    (self.net_config.n_head,),
                )
                # With memory routing the "types" are type-free banks: spread their initial
                # decays from short to long so the banks are not symmetric and can specialise.
                routed = int(self.memory_config.get("routed_banks", 0) or 0) > 0
                decay_type_logits = self.param(
                    "decay_type_logits",
                    lambda _, shape: (
                        jnp.broadcast_to(jnp.linspace(-3.0, 3.0, shape[1]), shape)
                        if routed else jnp.zeros(shape)
                    ),
                    (self.net_config.n_head, self.n_types),
                )
                kappa_typed = kappa_max * jax.nn.sigmoid(
                    decay_base_logits[:, None] + decay_type_logits
                )
            else:
                decay_type_logits = self.param(
                    "decay_type_logits",
                    lambda _, shape: jnp.full(shape, _DECAY_LOGIT_INIT),
                    (self.net_config.n_head, self.n_types),
                )
                kappa_typed = base_kappa[:, None] * jax.nn.sigmoid(decay_type_logits)
            self.kappa_typed = kappa_typed
            # Per-timestep cross-step pre-decay, broadcast over the type axis of the
            # hidden state (B, n_head, n_block, n_types, hs, hs).
            self.decay_kappas = kappa_typed[None, :, None, :, None, None]
        else:
            self.kappa_typed = None
            self.decay_kappas = base_kappa[None, :, None, None, None]

        # agent_types as seen by a single chunk of size n_agents_per_chunk: for the agent-axis
        # scaling strategy n_agents_per_chunk == n_agents; for the time-axis chunking strategy
        # a chunk may span multiple timesteps, in which case the type pattern simply repeats.
        chunk_agent_types = jnp.resize(self.agent_types, (self.n_agents_per_chunk,))

        self.encoder = HetEncoder(
            self.net_config,
            self.memory_config,
            self.n_agents_per_chunk,
            self.n_types,
            chunk_agent_types,
            self.type_conditioned_decay,
            kappa_typed,
        )
        self.decoder = HetDecoder(
            self.net_config,
            self.memory_config,
            self.n_agents_per_chunk,
            self.n_types,
            chunk_agent_types,
            self.action_dim,
            self.action_space_type,
            self.type_conditioned_decay,
            kappa_typed,
        )

        self.train_encoder_fn = partial(
            train_encoder_fn,
            chunk_size=self.memory_config.chunk_size,
        )
        self.act_encoder_fn = partial(
            act_encoder_fn,
            chunk_size=self.n_agents_per_chunk,
        )
        if self.action_space_type == _CONTINUOUS:
            self.train_decoder_fn = partial(
                continuous_train_decoder_fn,
                n_agents=self.n_agents,
                chunk_size=self.memory_config.chunk_size,
                action_dim=self.action_dim,
            )
            self.autoregressive_act = partial(
                het_continuous_autoregressive_act, action_dim=self.action_dim
            )
        else:
            self.train_decoder_fn = partial(
                discrete_train_decoder_fn,
                n_agents=self.n_agents,
                chunk_size=self.memory_config.chunk_size,
            )
            self.autoregressive_act = het_discrete_autoregressive_act  # type: ignore

    def __call__(
        self,
        observation: Observation,
        action: chex.Array,
        hstates: HiddenStates,
        dones: chex.Array,
        rng_key: Optional[chex.PRNGKey] = None,
    ) -> Tuple[chex.Array, chex.Array, chex.Array, chex.Array]:
        """Training phase."""
        obs, legal_actions, step_count = (
            observation.agents_view,
            observation.action_mask,
            observation.step_count,
        )
        value, obs_rep, _ = self.train_encoder_fn(
            encoder=self.encoder, obs=obs, hstate=hstates[0], dones=dones, step_count=step_count
        )

        action_log, entropy, dist = self.train_decoder_fn(
            decoder=self.decoder,
            obs_rep=obs_rep,
            action=action,
            legal_actions=legal_actions,
            hstates=hstates[1:],
            dones=dones,
            step_count=step_count,
            rng_key=rng_key,
        )
        value = jnp.squeeze(value, axis=-1)
        return value, action_log, entropy, dist

    def get_actions(
        self,
        observation: Observation,
        hstates: HiddenStates,
        key: chex.PRNGKey,
    ) -> Tuple[chex.Array, chex.Array, chex.Array, HiddenStates]:
        """Inference phase."""
        obs, legal_actions, step_count = (
            observation.agents_view,
            observation.action_mask,
            observation.step_count,
        )

        decayed_hstates = tree.map(lambda x: x * self.decay_kappas, hstates)

        value, obs_rep, updated_enc_hs = self.act_encoder_fn(
            encoder=self.encoder,
            obs=obs,
            decayed_hstate=decayed_hstates[0],
            step_count=step_count,
        )

        output_actions, output_actions_log, updated_dec_hs = self.autoregressive_act(
            decoder=self.decoder,
            obs_rep=obs_rep,
            legal_actions=legal_actions,
            hstates=decayed_hstates[1:],
            step_count=step_count,
            key=key,
        )

        updated_hs = HiddenStates(
            encoder=updated_enc_hs,
            decoder_self_retn=updated_dec_hs[0],
            decoder_cross_retn=updated_dec_hs[1],
        )

        value = jnp.squeeze(value, axis=-1)
        return output_actions, output_actions_log, value, updated_hs


def heterogeneity_sharing_penalty(
    params: chex.ArrayTree,
    decay_coef: float,
    film_coef: float,
) -> chex.Array:
    """Soft parameter-sharing penalty (design doc 3.1 L_reg / 3.4 soft sharing).

    HetSable strictly generalises Sable-Pad: at the "fully shared" configuration
    (identity FiLM, equal per-type decay) it *is* Sable-Pad. This penalty pulls the
    type-conditioning back toward that shared configuration unless the task rewards
    deviating, so the model interpolates between full sharing (-> Sable-Pad) and full
    type specialisation rather than being forced to one extreme. Because the shared
    configuration is always reachable, performance degrades gracefully to the
    homogeneous baseline instead of being hurt by unused extra capacity.

    Two terms, summed over all matching parameters:
      * decay: variance of `decay_type_logits` across the type axis -- penalises types
        having *different* decay rates (0 at init, where all types share kappa_h).
      * film:  squared L2 of the (zero-init) FiLM `to_gamma_beta` weights -- penalises
        deviation of the per-type modulation from the identity (shared) map.
    """
    from flax.traverse_util import flatten_dict

    flat = flatten_dict(params)
    decay_term = jnp.array(0.0)
    film_term = jnp.array(0.0)
    for path, value in flat.items():
        joined = "/".join(path)
        if "decay_type_logits" in joined:
            # (n_head, n_types): variance across types, summed over heads.
            decay_term = decay_term + jnp.sum(jnp.var(value, axis=-1))
        elif "to_gamma_beta" in joined:
            film_term = film_term + jnp.sum(value**2)

    return decay_coef * decay_term + film_coef * film_term


def get_init_hidden_state_het(
    net_config: SableNetworkConfig,
    batch_size: int,
    n_types: int,
    type_conditioned_decay: bool,
) -> HiddenStates:
    """Initialise HetSable hidden states.

    Identical to `mava.networks.utils.sable.get_init_hidden_state` for the
    FiLM-only (3.1) case, but inserts a per-type axis when type-conditioned decay
    (3.2) is enabled, since each type maintains its own decay bank -- giving an
    O(K * n_head) hidden state that is still independent of the number of agents.
    """
    hidden_size = net_config.embed_dim // net_config.n_head

    if type_conditioned_decay:
        shape = (batch_size, net_config.n_head, net_config.n_block, n_types, hidden_size,
                 hidden_size)
    else:
        shape = (batch_size, net_config.n_head, net_config.n_block, hidden_size, hidden_size)

    return HiddenStates(
        encoder=jnp.zeros(shape),
        decoder_self_retn=jnp.zeros(shape),
        decoder_cross_retn=jnp.zeros(shape),
    )
