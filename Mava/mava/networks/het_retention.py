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

"""Type-conditioned decay retention for HetSable (design doc section 3.2).

The vanilla `MultiScaleRetention` (`mava.networks.retention`) gives every agent
the same per-head decay rate ``kappa_h``. Here we let the decay rate depend on
the agent's *type*::

    kappa_{h,k} = kappa_h * sigmoid(w_{h,k})

where ``w_{h,k}`` is learnable (owned by `HetSableNetwork` and passed in as the
static field ``kappa_typed``; ``kappa_h`` is the original multi-scale gradient).
This changes the *memory* mechanism, not just the I/O conditioning that section
3.1 (FiLM) provides.

Semantics -- "K banks, read by type":
    Every agent's key/value is written into every type bank (each decayed by its
    own ``kappa_k``), and a query of type ``k`` reads bank ``k``, so cross-type
    memory is preserved and each bank is exactly vanilla retention.

Implementation (``memory_config.het_bank_impl``):
    "fast" (default): a single (C x C) retention whose decay matrix takes row ``n``
    from the (T x T) decay of type ``tau(n)``; only the (hs x hs) state reads and
    writes are done per type, so training costs about one bank instead of K.
    "banks": the reference implementation that runs vanilla retention once per
    type and gathers rows by type; kept to test the fast path against.

Hidden state therefore grows from ``(B, n_head, hs, hs)`` to
``(B, n_head, n_types, hs, hs)`` -- O(K * n_head), still independent of the
number of agents N (Sable's key scalability property).

The per-timestep cross-step decay is applied externally by `HetSableNetwork`
(exactly as vanilla Sable pre-decays hidden states in `get_actions`), so the
``recurrent`` path here does pure accumulation, mirroring the vanilla module.
"""

from typing import Optional, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp
from chex import Array
from omegaconf import DictConfig

from mava.networks.utils.sable import PositionalEncoding

# General shapes legend:
# B: batch size
# N: number of agents
# S: sequence length
# C: chunk size - T * N in a chunk
# T: number of timesteps
# K: number of agent types


class TypeConditionedSimpleRetention(nn.Module):
    """Single-head retention with a per-type decay rate.

    Mirrors `mava.networks.retention.SimpleRetention`, but `decay_kappa` is
    replaced by `kappa_typed` -- a length-`n_types` array of per-type decay
    rates for this head -- and the hidden state carries a leading type axis.
    """

    embed_dim: int
    head_size: int
    n_agents: int
    masked: bool
    kappa_typed: Array  # (n_types,) effective decay rate per type for this head
    n_types: int
    agent_types: Array  # (n_agents,) static type id per agent index
    memory_config: DictConfig

    def setup(self) -> None:
        self.w_q = self.param(
            "w_q",
            nn.initializers.normal(stddev=1 / self.embed_dim),
            (self.embed_dim, self.head_size),
        )
        self.w_k = self.param(
            "w_k",
            nn.initializers.normal(stddev=1 / self.embed_dim),
            (self.embed_dim, self.head_size),
        )
        self.w_v = self.param(
            "w_v",
            nn.initializers.normal(stddev=1 / self.embed_dim),
            (self.embed_dim, self.head_size),
        )

    def _tiled_types(self, seq_len: int, agent_idx: Optional[int]) -> Array:
        """Per-position type ids for a sequence of length `seq_len`.

        For full-timestep chunks the per-agent type pattern simply repeats every
        `n_agents`. For the autoregressive decoder (`seq_len == 1`) the caller
        passes the static `agent_idx`, since the type cannot be recovered from a
        length-1 sequence -- see `het_sable_network.het_*_autoregressive_act`.
        """
        if agent_idx is not None:
            return self.agent_types[agent_idx][None]
        return jnp.tile(self.agent_types, seq_len // self.n_agents)

    def __call__(
        self,
        key: Array,
        query: Array,
        value: Array,
        hstate: Array,
        dones: Array,
        route: Optional[Array] = None,
    ) -> Tuple[Array, Array]:
        """Chunkwise representation. `hstate`: (B, n_types, head_size, head_size).

        `route` (B, C, n_banks), optional: soft read weights over banks (memory routing).
        If None, each query reads the bank of its agent's type (one-hot routing).
        """
        B, C, _ = value.shape

        q_proj = query @ self.w_q
        k_proj = key @ self.w_k
        v_proj = value @ self.w_v
        k_proj_t = k_proj.transpose(0, -1, -2)  # (B, head_size, C)

        tiled_types = self._tiled_types(C, agent_idx=None)  # (C,)

        if self.memory_config.type == "ff_sable":
            # No temporal decay for FF Sable: every type bank is identical, so
            # type-conditioning is a no-op (kept here only for a single code path).
            decay_matrix = self._causal_mask(jnp.ones((B, C, C)))
            inner = ((q_proj @ k_proj_t) * decay_matrix) @ v_proj
            cross = q_proj @ hstate[:, 0]  # all banks equal; xi == 1
            ret = inner + cross
            kv = k_proj_t @ v_proj  # (B, head_size, head_size)
            next_hstate = hstate + kv[:, jnp.newaxis, :, :]
            return ret, next_hstate

        if self.memory_config.get("het_bank_impl", "fast") == "fast":
            return self._chunkwise_fast(q_proj, k_proj_t, v_proj, hstate, dones, tiled_types, route)

        # --- reference path: one vanilla retention computation per type bank ---
        delta = ~jnp.any(dones[:, :: self.n_agents], axis=1)[:, jnp.newaxis, jnp.newaxis]

        rets = []
        next_banks = []
        for k in range(self.n_types):
            kappa_k = self.kappa_typed[k]
            decay_matrix_k = self._get_decay_matrix(dones, kappa_k)  # (B, C, C)
            xi_k = self._get_xi(dones, kappa_k)  # (B, C, 1)
            chunk_decay_k = kappa_k ** (C // self.n_agents)

            inner_k = ((q_proj @ k_proj_t) * decay_matrix_k) @ v_proj  # (B, C, hs)
            cross_k = (q_proj @ hstate[:, k]) * xi_k  # (B, C, hs)
            rets.append(inner_k + cross_k)

            next_bank_k = (
                k_proj_t @ (v_proj * decay_matrix_k[:, -1].reshape((B, C, 1)))
            ) + hstate[:, k] * chunk_decay_k * delta
            next_banks.append(next_bank_k)

        if route is None:
            ret = self._gather_by_type(jnp.stack(rets, axis=0), tiled_types)  # (B, C, hs)
        else:
            ret = jnp.einsum("bnj,jbnh->bnh", route, jnp.stack(rets, axis=0))
        next_hstate = jnp.stack(next_banks, axis=1)  # (B, n_types, hs, hs)
        return ret, next_hstate

    def _chunkwise_fast(
        self,
        q_proj: Array,
        k_proj_t: Array,
        v_proj: Array,
        hstate: Array,
        dones: Array,
        tiled_types: Array,
        route: Optional[Array] = None,
    ) -> Tuple[Array, Array]:
        """Same result as the per-bank path, at the cost of a single bank.

        A query row only ever reads its own type's bank, so instead of K full (C x C)
        retentions we build one decay matrix whose row n uses kappa of type tau(n),
        gathered from K small (T x T) per-type matrices. Only the (hs x hs) state
        reads and writes are done per type.
        """
        B, C, _ = v_proj.shape
        ts_dones = dones[:, :: self.n_agents]  # (B, T)
        T = ts_dones.shape[1]
        delta = ~jnp.any(ts_dones, axis=1)[:, jnp.newaxis, jnp.newaxis]

        mask_T = self._get_decay_matrix_mask_timestep(ts_dones)  # (B, T, T)
        decay_T = jnp.stack(
            [self._get_default_decay_matrix(ts_dones, self.kappa_typed[k]) * mask_T
             for k in range(self.n_types)]
        )  # (K, B, T, T)
        xi_T = jnp.stack(
            [self._get_xi_timestep(ts_dones, self.kappa_typed[k]) for k in range(self.n_types)]
        )  # (K, B, T, 1)

        t_idx = jnp.arange(C) // self.n_agents
        cross = jnp.stack([q_proj @ hstate[:, k] for k in range(self.n_types)])  # (K, B, C, hs)
        if route is None:
            # Row n (timestep t(n), type tau(n)) against column m (timestep t(m)).
            decay = decay_T[tiled_types[:, None], :, t_idx[:, None], t_idx[None, :]]  # (C, C, B)
            decay = self._causal_mask(decay.transpose(2, 0, 1))  # (B, C, C)
            xi = xi_T[tiled_types, :, t_idx].transpose(1, 0, 2)  # (B, C, 1)
            inner = ((q_proj @ k_proj_t) * decay) @ v_proj  # (B, C, hs)
            ret = inner + self._gather_by_type(cross, tiled_types) * xi
        else:
            # Routing: row n's decay is the route-weighted mixture of the banks' decays, so the
            # output is the same mixture of the banks' retention outputs.
            rows = jnp.einsum("bnj,jbnt->bnt", route, decay_T[:, :, t_idx, :])  # (B, C, T)
            decay = self._causal_mask(rows[:, :, t_idx])  # (B, C, C)
            inner = ((q_proj @ k_proj_t) * decay) @ v_proj
            ret = inner + jnp.einsum("bnj,jbnh->bnh", route, cross * xi_T[:, :, t_idx])

        next_banks = []
        for k in range(self.n_types):
            # Decay from each key's timestep to the chunk's last timestep, for bank k.
            to_end = jnp.repeat(decay_T[k][:, -1, :], self.n_agents, axis=1)  # (B, C)
            next_banks.append(
                k_proj_t @ (v_proj * to_end[..., jnp.newaxis])
                + hstate[:, k] * self.kappa_typed[k] ** T * delta
            )
        return ret, jnp.stack(next_banks, axis=1)  # (B, n_types, hs, hs)

    def recurrent(
        self,
        key_n: Array,
        query_n: Array,
        value_n: Array,
        hstate: Array,
        agent_idx: Optional[int] = None,
        route: Optional[Array] = None,
    ) -> Tuple[Array, Array]:
        """Recurrent representation. Decay is applied externally (network pre-decay)."""
        B, S, _ = value_n.shape

        q_proj = query_n @ self.w_q
        k_proj = key_n @ self.w_k
        v_proj = value_n @ self.w_v

        # Every agent's key/value is accumulated into every type bank.
        kv = k_proj.transpose(0, -1, -2) @ v_proj  # (B, hs, hs)
        updated = hstate + kv[:, jnp.newaxis, :, :]  # (B, n_types, hs, hs)

        # Read each query row from the bank matching its agent's type.
        rets = jnp.stack([q_proj @ updated[:, k] for k in range(self.n_types)])  # (K, B, S, hs)
        if route is not None:  # memory routing: soft mixture of the banks
            return jnp.einsum("bsj,jbsh->bsh", route, rets), updated
        tiled_types = self._tiled_types(S, agent_idx)  # (S,)
        return self._gather_by_type(rets, tiled_types), updated

    def _gather_by_type(self, stacked: Array, tiled_types: Array) -> Array:
        """Select, for each sequence position p, the bank matching its type.

        `stacked`: (n_types, B, S, hs); `tiled_types`: (S,) -> returns (B, S, hs).
        """
        S = stacked.shape[2]
        # out[b, p, :] = stacked[tiled_types[p], b, p, :]
        gathered = stacked[tiled_types, :, jnp.arange(S)]  # (S, B, hs)
        return gathered.transpose(1, 0, 2)

    def _get_decay_matrix(self, dones: Array, kappa: Array) -> Array:
        """Decay matrix for the full sequence (vanilla logic, parameterised by `kappa`)."""
        timestep_dones = dones[:, :: self.n_agents]  # B, T

        timestep_mask = self._get_decay_matrix_mask_timestep(timestep_dones)
        decay_matrix = self._get_default_decay_matrix(timestep_dones, kappa)
        decay_matrix *= timestep_mask

        decay_matrix = jnp.repeat(
            jnp.repeat(decay_matrix, self.n_agents, axis=1), self.n_agents, axis=2
        )
        decay_matrix = self._causal_mask(decay_matrix)
        return decay_matrix

    def _causal_mask(self, matrix: Array) -> Array:
        if self.masked:
            mask_agents = jnp.tril(jnp.ones((matrix.shape[1], matrix.shape[1])))
            matrix = mask_agents[None, :, :] * matrix
        return matrix

    def _get_decay_matrix_mask_timestep(self, ts_dones: Array) -> Array:
        B, T = ts_dones.shape
        timestep_mask = jnp.zeros((B, T, T), dtype=bool)
        all_false = jnp.zeros((B, T, T), dtype=bool)
        for i in range(T):
            done_this_step = ts_dones[:, i, jnp.newaxis, jnp.newaxis]
            ts_done_xs = all_false.at[:, i:, :].set(done_this_step)
            ts_done_ys = all_false.at[:, :, :i].set(done_this_step)
            timestep_mask |= ts_done_xs & ts_done_ys
        return ~timestep_mask

    def _get_default_decay_matrix(self, dones: Array, kappa: Array) -> Array:
        B, T = dones.shape
        n = jnp.arange(T)[:, jnp.newaxis, ...]
        m = jnp.arange(T)[jnp.newaxis, ...]
        # Never raise kappa to a negative power: for small kappa, kappa**(n - m) with n < m
        # overflows to inf in float32, and although the mask zeroes it in the forward pass, the
        # gradient becomes 0 * inf = NaN. (Vanilla Sable's kappa >= ~0.7 never hit this; the
        # two-sided / routed decays can go much lower.)
        decay_matrix = jnp.where(n >= m, kappa ** jnp.maximum(n - m, 0), 0.0)
        decay_matrix = jnp.broadcast_to(decay_matrix, (B, T, T))
        return decay_matrix

    def _get_xi(self, dones: Array, kappa: Array) -> Array:
        xi = self._get_xi_timestep(dones[:, :: self.n_agents], kappa)
        return jnp.repeat(xi, self.n_agents, axis=1)

    def _get_xi_timestep(self, timestep_dones: Array, kappa: Array) -> Array:
        """Per-timestep scaling of the carried-in state, (B, T, 1)."""
        B, T = timestep_dones.shape
        first_dones = jnp.where(
            ~jnp.any(timestep_dones, axis=1, keepdims=True),
            jnp.full((B, 1), T),
            jnp.argmax(timestep_dones, axis=1, keepdims=True),
        )
        xi = jnp.zeros((B, T, 1))
        for i in range(T):
            before_first_done = i < first_dones
            xi_i = (kappa ** (i + 1)) * before_first_done
            xi = xi.at[:, i, :].set(xi_i)
        return xi


class TypeConditionedMultiScaleRetention(nn.Module):
    """Multi-scale retention where each head uses per-type decay rates.

    Mirrors `mava.networks.retention.MultiScaleRetention`. `kappa_typed` is the
    full ``(n_head, n_types)`` table of effective decay rates, supplied by the
    parent network (see module docstring), so the learnable type scaling lives
    in one place and the per-timestep cross-step decay can be applied
    consistently at the network level.
    """

    embed_dim: int
    n_head: int
    n_agents: int
    memory_config: DictConfig
    kappa_typed: Array  # (n_head, n_types)
    n_types: int
    agent_types: Array  # (n_agents,)
    masked: bool = True

    def setup(self) -> None:
        assert self.embed_dim % self.n_head == 0, "embed_dim must be divisible by n_head"
        self.head_size = self.embed_dim // self.n_head

        self.w_g = self.param(
            "w_g",
            nn.initializers.normal(stddev=1 / self.embed_dim),
            (self.embed_dim, self.embed_dim),
        )
        self.w_o = self.param(
            "w_o",
            nn.initializers.normal(stddev=1 / self.embed_dim),
            (self.embed_dim, self.embed_dim),
        )
        self.group_norm = nn.GroupNorm(num_groups=self.n_head)

        self.retention_heads = [
            TypeConditionedSimpleRetention(
                self.embed_dim,
                self.head_size,
                self.n_agents,
                self.masked,
                self.kappa_typed[head],
                self.n_types,
                self.agent_types,
                self.memory_config,
            )
            for head in range(self.n_head)
        ]

        self.pe = PositionalEncoding(self.embed_dim)

        # Memory routing (memory_config.routed_banks = M > 0): the n_types banks are M
        # type-free banks, and each query reads a softmax mixture of them computed from its
        # own input features, instead of the bank of a given type label.
        self.routed = int(self.memory_config.get("routed_banks", 0)) > 0
        if self.routed:
            self.router = nn.Dense(self.n_types, name="router")

    def _route(self, query: Array) -> Optional[Array]:
        """Read weights over banks, (B, S, n_banks), from the query input before the
        positional encoding, so routing depends on the agent's features, not on time."""
        return jax.nn.softmax(self.router(query), axis=-1) if self.routed else None

    def __call__(
        self,
        key: Array,
        query: Array,
        value: Array,
        hstate: Array,
        dones: Array,
        step_count: Array,
    ) -> Tuple[Array, Array]:
        """Chunkwise. `hstate`: (B, n_head, n_types, head_size, head_size)."""
        B, C, _ = value.shape
        route = self._route(query)

        if self.memory_config.timestep_positional_encoding:
            key, query, value = self.pe(key, query, value, step_count)

        ret_output = jnp.zeros((B, C, self.embed_dim), dtype=value.dtype)
        for head in range(self.n_head):
            y, new_hs = self.retention_heads[head](
                key, query, value, hstate[:, head], dones, route
            )
            ret_output = ret_output.at[
                :, :, self.head_size * head : self.head_size * (head + 1)
            ].set(y)
            hstate = hstate.at[:, head].set(new_hs)

        ret_output = self.group_norm(ret_output.reshape(-1, self.head_size)).reshape(
            ret_output.shape
        )
        output = (jax.nn.swish(key @ self.w_g) * ret_output) @ self.w_o
        return output, hstate

    def recurrent(
        self,
        key_n: Array,
        query_n: Array,
        value_n: Array,
        hstate: Array,
        step_count: Array,
        agent_idx: Optional[int] = None,
    ) -> Tuple[Array, Array]:
        """Recurrent. `hstate`: (B, n_head, n_types, head_size, head_size)."""
        B, S, _ = value_n.shape
        route = self._route(query_n)

        if self.memory_config.timestep_positional_encoding:
            key_n, query_n, value_n = self.pe(key_n, query_n, value_n, step_count)

        ret_output = jnp.zeros((B, S, self.embed_dim), dtype=value_n.dtype)
        for head in range(self.n_head):
            y, new_hs = self.retention_heads[head].recurrent(
                key_n, query_n, value_n, hstate[:, head], agent_idx, route
            )
            ret_output = ret_output.at[
                :, :, self.head_size * head : self.head_size * (head + 1)
            ].set(y)
            hstate = hstate.at[:, head].set(new_hs)

        ret_output = self.group_norm(ret_output.reshape(-1, self.head_size)).reshape(
            ret_output.shape
        )
        output = (jax.nn.swish(key_n @ self.w_g) * ret_output) @ self.w_o
        return output, hstate
