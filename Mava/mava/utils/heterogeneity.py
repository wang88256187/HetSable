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

"""Derive a static per-agent type-id array (for HetSableNetwork) from the env config.

Each environment family exposes heterogeneity differently (SMAX ships a fixed
per-unit type array in its scenario; most other Mava envs are homogeneous, or
will get an explicit heterogeneous wrapper later). This module centralises the
"env config -> (agent_types, n_types)" mapping so training scripts don't need
to special-case it themselves.
"""

from typing import Tuple

import jax
import jax.numpy as jnp
from chex import Array, PRNGKey
from omegaconf import DictConfig


def type_preserving_permutation(key: PRNGKey, agent_types: Array) -> Array:
    """Random agent permutation that only swaps agents of the same type.

    HetSableNetwork reads types from a static per-position `agent_types` array, so the
    learner's agent shuffle must keep position j holding an agent of type
    `agent_types[j]`; a free permutation would feed agents the wrong type in the update.
    """
    n_agents = agent_types.shape[0]
    noise = jax.random.uniform(key, (n_agents,))
    # Agents sorted by type, randomly within each type.
    shuffled_agents = jnp.lexsort((noise, agent_types))
    # Positions sorted by type (stable), i.e. the slots each type occupies.
    slots = jnp.lexsort((jnp.arange(n_agents), agent_types))
    return jnp.zeros_like(slots).at[slots].set(shuffled_agents)


def get_agent_types(config: DictConfig, n_agents: int) -> Tuple[Array, int]:
    """Returns (agent_types: (n_agents,) int array in [0, n_types), n_types)."""
    # Memory routing uses M type-free banks: no type labels reach the network (all agents get
    # label 0, so FiLM has nothing to condition on) and "n_types" is the number of banks.
    routed = int(config.network.memory_config.get("routed_banks", 0) or 0)
    if routed > 0:
        return jnp.zeros((n_agents,), dtype=jnp.int32), routed

    env_name = config.env.env_name.lower()

    if env_name == "heterolbf":
        raw_types = jnp.array(config.env.heterogeneity.agent_types, dtype=jnp.int32)
        chex_n_agents = raw_types.shape[0]
        assert chex_n_agents == n_agents, (
            f"HeteroLBF config has {chex_n_agents} agent_types but env reports {n_agents} agents"
        )
        unique_types, agent_types = jnp.unique(raw_types, return_inverse=True)
        return agent_types.astype(jnp.int32), int(unique_types.shape[0])

    if env_name == "typedrecall":
        raw_types = jnp.array(config.env.heterogeneity.agent_types, dtype=jnp.int32)
        assert raw_types.shape[0] == n_agents, "TypedRecall agent_types must list every agent"
        return raw_types, int(len(config.env.heterogeneity.type_horizons))

    if "smax" in env_name:
        # jaxmarl SMAX scenarios ship a fixed per-unit type array; the first
        # `num_allies` entries are exactly our controlled agents, in agent-index order.
        from jaxmarl.environments.smax import map_name_to_scenario

        scenario = map_name_to_scenario(config.env.scenario.task_name)
        raw_types = scenario.unit_types[: scenario.num_allies]
        chex_n_agents = raw_types.shape[0]
        assert chex_n_agents == n_agents, (
            f"SMAX scenario has {chex_n_agents} allies but env reports {n_agents} agents"
        )
        unique_types, agent_types = jnp.unique(raw_types, return_inverse=True)
        return agent_types.astype(jnp.int32), int(unique_types.shape[0])

    # Default: homogeneous fallback. HetSableNetwork with n_types=1 is, by
    # construction (zero-init FiLM), exactly equivalent to vanilla SableNetwork.
    return jnp.zeros((n_agents,), dtype=jnp.int32), 1
