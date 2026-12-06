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

from typing import Tuple, Type, TypeAlias

import functools
import jax.numpy as jnp
import gymnasium
import gymnasium as gym
import gymnasium.vector
import gymnasium.wrappers
import jaxmarl
import jumanji
import matrax
from gigastep import ScenarioBuilder
from jaxmarl.environments.smax import map_name_to_scenario
from jumanji.environments.routing.cleaner.generator import (
    RandomGenerator as CleanerRandomGenerator,
)
from jumanji.environments.routing.connector.generator import (
    RandomWalkGenerator as ConnectorRandomGenerator,
)
from jumanji.environments.routing.lbf.generator import (
    RandomGenerator as LbfRandomGenerator,
)
from jumanji.environments.routing.robot_warehouse.generator import (
    RandomGenerator as RwareRandomGenerator,
)
from omegaconf import DictConfig

from mava.types import MarlEnv
from mava.utils.network_utils import is_gnn_based
from mava.wrappers import (
    AgentIDWrapper,
    AutoResetWrapper,
    CleanerWrapper,
    ConnectorWrapper,
    GigastepWrapper,
    GymAgentIDWrapper,
    GymRecordEpisodeMetrics,
    GymToJumanji,
    HeteroLbfWrapper,
    LbfWrapper,
    MabraxWrapper,
    MatraxWrapper,
    MPEWrapper,
    RecordEpisodeMetrics,
    RwareWrapper,
    SmacWrapper,
    SmaxWrapper,
    UoeWrapper,
    VectorConnectorWrapper,
    async_multiagent_worker,
)
from mava.wrappers.graph_wrapper import GraphWrapper
from mava.wrappers.jaxmarl import MPEGraphWrapper

registry_type: TypeAlias = dict[str, dict[str, Type]]

# Registry mapping environment names to their generator and wrapper classes.
_jumanji_registry: registry_type = {
    "RobotWarehouse": {"generator": RwareRandomGenerator, "wrapper": RwareWrapper},
    "LevelBasedForaging": {"generator": LbfRandomGenerator, "wrapper": LbfWrapper},
    "Connector": {"generator": ConnectorRandomGenerator, "wrapper": ConnectorWrapper},
    "VectorConnector": {
        "generator": ConnectorRandomGenerator,
        "wrapper": VectorConnectorWrapper,
    },
    "Cleaner": {"generator": CleanerRandomGenerator, "wrapper": CleanerWrapper},
    "HeteroLBF": {"generator": LbfRandomGenerator, "wrapper": HeteroLbfWrapper},
}

# Registry mapping environment names directly to the corresponding wrapper classes.
_matrax_registry: registry_type = {"Matrax": {"wrapper": MatraxWrapper}}
_jaxmarl_registry: registry_type = {
    "Smax": {"wrapper": SmaxWrapper},
    "MaBrax": {"wrapper": MabraxWrapper},
    "MPE": {"wrapper": MPEWrapper, "graph_wrapper": MPEGraphWrapper},
}
_gigastep_registry: registry_type = {"Gigastep": {"wrapper": GigastepWrapper}}

_gym_registry: registry_type = {
    "RobotWarehouse": {"wrapper": UoeWrapper},
    "LevelBasedForaging": {"wrapper": UoeWrapper},
    "SMACLite": {"wrapper": SmacWrapper},
}


def add_extra_wrappers(
    train_env: MarlEnv, eval_env: MarlEnv, config: DictConfig, registry: registry_type
) -> Tuple[MarlEnv, MarlEnv]:
    """Wrappers that access and modify observations (like AgentIDWrapper) must come before
    GraphWrapper to avoid special casing observation handling for both regular and graph
    observations. For example, AgentIDWrapper adds agent IDs to observations, which should happen
    before converting observation to GraphObservation."""
    # Disable the AgentID wrapper if the environment has implicit agent IDs.
    config.system.add_agent_id = config.system.add_agent_id & (~config.env.implicit_agent_id)

    if config.system.add_agent_id:
        train_env = AgentIDWrapper(train_env)
        eval_env = AgentIDWrapper(eval_env)

    if is_gnn_based(config):
        # Get the graph wrapper from registry or use default GraphWrapper
        graph_wrapper = registry[config.env.env_name].get("graph_wrapper", GraphWrapper)
        train_env = graph_wrapper(train_env)
        eval_env = graph_wrapper(eval_env)

    train_env = AutoResetWrapper(train_env)
    train_env = RecordEpisodeMetrics(train_env)
    eval_env = RecordEpisodeMetrics(eval_env)

    return train_env, eval_env


def make_jumanji_env(config: DictConfig, add_global_state: bool = False) -> Tuple[MarlEnv, MarlEnv]:
    """
    Create a Jumanji environments for training and evaluation.

    Args:
    ----
        env_name (str): The name of the environment to create.
        config (Dict): The configuration of the environment.
        add_global_state (bool): Whether to add the global state to the observation.

    Returns:
    -------
        A tuple of the environments.

    """
    # Config generator and select the wrapper.
    generator = _jumanji_registry[config.env.env_name]["generator"]
    generator = generator(**config.env.scenario.task_config)
    wrapper = _jumanji_registry[config.env.env_name]["wrapper"]

    # Create envs.
    env_config = {**config.env.kwargs, **config.env.scenario.env_kwargs}
    train_env = jumanji.make(config.env.scenario.name, generator=generator, **env_config)
    eval_env = jumanji.make(config.env.scenario.name, generator=generator, **env_config)
    train_env = wrapper(train_env, add_global_state=add_global_state)
    eval_env = wrapper(eval_env, add_global_state=add_global_state)

    train_env, eval_env = add_extra_wrappers(train_env, eval_env, config, _jumanji_registry)
    return train_env, eval_env


def make_hetero_lbf_env(config: DictConfig, add_global_state: bool = False) -> Tuple[MarlEnv, MarlEnv]:
    """Create the Heterogeneous LBF env: same underlying Jumanji LBF, but wrapped with
    `HeteroLbfWrapper` to apply per-type field-of-view / load-action restrictions taken from
    `config.env.heterogeneity`."""
    generator = LbfRandomGenerator(**config.env.scenario.task_config)

    env_config = {**config.env.kwargs, **config.env.scenario.env_kwargs}
    if config.env.heterogeneity.get("food_respawn", False):
        from mava.wrappers.het_lbf import RespawnLBF  # eaten food respawns -> continuing task

        train_env = RespawnLBF(generator=generator, **env_config)
        eval_env = RespawnLBF(generator=generator, **env_config)
    else:
        train_env = jumanji.make(config.env.scenario.name, generator=generator, **env_config)
        eval_env = jumanji.make(config.env.scenario.name, generator=generator, **env_config)

    het_kwargs = dict(
        agent_types=config.env.heterogeneity.agent_types,
        type_fov=config.env.heterogeneity.type_fov,
        type_can_load=config.env.heterogeneity.type_can_load,
        food_flicker=config.env.heterogeneity.get("food_flicker", 0.0),
    )
    het_cls = HeteroLbfWrapper
    if config.env.heterogeneity.get("type_delay", None) is not None:  # Latency-LBF (week 3, B)
        from mava.wrappers.latency_lbf import LatencyLbfWrapper

        het_cls = functools.partial(
            LatencyLbfWrapper, type_delay=[int(x) for x in config.env.heterogeneity.type_delay],
            queue_visible=bool(config.env.heterogeneity.get("queue_visible", False)),
        )
    train_env = het_cls(train_env, add_global_state=add_global_state, **het_kwargs)
    eval_env = het_cls(eval_env, add_global_state=add_global_state, **het_kwargs)

    train_env, eval_env = add_extra_wrappers(train_env, eval_env, config, _jumanji_registry)
    return train_env, eval_env


def make_typed_recall_env(config: DictConfig, add_global_state: bool = False) -> Tuple[MarlEnv, MarlEnv]:
    """Create the TypedRecall memory task (mava.wrappers.typed_recall)."""
    from mava.wrappers.typed_recall import TypedRecall, TypedRecallWrapper

    kw = dict(agent_types=config.env.heterogeneity.agent_types,
              type_horizons=config.env.heterogeneity.type_horizons, **config.env.kwargs)
    agg = bool(config.env.get("aggregate_rewards", True))  # False: each agent's own reward
    train_env = TypedRecallWrapper(TypedRecall(**kw), add_global_state=add_global_state, aggregate=agg)
    eval_env = TypedRecallWrapper(TypedRecall(**kw), add_global_state=add_global_state, aggregate=agg)
    train_env, eval_env = add_extra_wrappers(train_env, eval_env, config, _jumanji_registry)
    return train_env, eval_env


def make_jaxmarl_env(config: DictConfig, add_global_state: bool = False) -> Tuple[MarlEnv, MarlEnv]:
    """
     Create a JAXMARL environment.

    Args:
    ----
        env_name (str): The name of the environment to create.
        config (Dict): The configuration of the environment.
        add_global_state (bool): Whether to add the global state to the observation.

    Returns:
    -------
        A JAXMARL environment.

    """
    kwargs = dict(config.env.kwargs)
    if "unit_type_weapon_cooldowns" in kwargs:  # SMAX-HC A2: per-unit-type cooldowns (seconds)
        kwargs["unit_type_weapon_cooldowns"] = jnp.asarray(
            list(kwargs["unit_type_weapon_cooldowns"]), dtype=jnp.float32
        )
    if "smax" in config.env.env_name.lower():
        kwargs["scenario"] = map_name_to_scenario(config.env.scenario.task_name)
    elif "mpe" in config.env.env_name.lower():
        kwargs.update(config.env.scenario.task_config)

    # Create jaxmarl envs.
    wrapper_cls = _jaxmarl_registry[config.env.env_name]["wrapper"]
    if config.env.get("hide_cooldown", False):  # SMAX-HC: agents do not observe weapon cooldowns
        from mava.wrappers.smax_hide_cooldown import SmaxHideCooldownWrapper

        assert "smax" in config.env.env_name.lower()
        wrapper_cls = functools.partial(
            SmaxHideCooldownWrapper, last_action=bool(config.env.get("last_action", False))
        )
    train_env: MarlEnv = wrapper_cls(
        jaxmarl.make(config.env.scenario.name, **kwargs),
        add_global_state,
    )
    eval_env: MarlEnv = wrapper_cls(
        jaxmarl.make(config.env.scenario.name, **kwargs),
        add_global_state,
    )

    train_env, eval_env = add_extra_wrappers(train_env, eval_env, config, _jaxmarl_registry)

    return train_env, eval_env


def make_matrax_env(config: DictConfig, add_global_state: bool = False) -> Tuple[MarlEnv, MarlEnv]:
    """
    Creates Matrax environments for training and evaluation.

    Args:
    ----
        env_name: The name of the environment to create.
        config: The configuration of the environment.
        add_global_state: Whether to add the global state to the observation.

    Returns:
    -------
        A tuple containing a train and evaluation Matrax environment.

    """
    # Select the Matrax wrapper.
    wrapper = _matrax_registry[config.env.scenario.name]["wrapper"]

    # Create envs.
    task_name = config["env"]["scenario"]["task_name"]
    train_env = matrax.make(task_name, **config.env.kwargs)
    eval_env = matrax.make(task_name, **config.env.kwargs)
    train_env = wrapper(train_env, add_global_state)
    eval_env = wrapper(eval_env, add_global_state)

    train_env, eval_env = add_extra_wrappers(train_env, eval_env, config, _matrax_registry)
    return train_env, eval_env


def make_gigastep_env(
    config: DictConfig, add_global_state: bool = False
) -> Tuple[MarlEnv, MarlEnv]:
    """
     Create a Gigastep environment.

    Args:
    ----
        env_name (str): The name of the environment to create.
        config (Dict): The configuration of the environment.
        add_global_state (bool): Whether to add the global state to the observation. Default False.

    Returns:
    -------
        A tuple of the environments.

    """
    wrapper = _gigastep_registry[config.env.scenario.name]["wrapper"]

    kwargs = config.env.kwargs
    scenario = ScenarioBuilder.from_config(config.env.scenario.task_config)

    train_env: MarlEnv = wrapper(scenario.make(**kwargs), has_global_state=add_global_state)
    eval_env: MarlEnv = wrapper(scenario.make(**kwargs), has_global_state=add_global_state)

    train_env, eval_env = add_extra_wrappers(train_env, eval_env, config, _gigastep_registry)
    return train_env, eval_env


def make_gym_env(
    config: DictConfig,
    num_env: int,
    add_global_state: bool = False,
) -> GymToJumanji:
    """
     Create a gymnasium environment.

    Args:
        config (Dict): The configuration of the environment.
        num_env (int) : The number of parallel envs to create.
        add_global_state (bool): Whether to add the global state to the observation. Default False.

    Returns:
        Async environments.
    """
    wrapper = _gym_registry[config.env.env_name]["wrapper"]
    config.system.add_agent_id = config.system.add_agent_id & (~config.env.implicit_agent_id)

    def create_gym_env(config: DictConfig, add_global_state: bool = False) -> gymnasium.Env:
        registered_name = f"{config.env.scenario.name}:{config.env.scenario.task_name}"
        env = gym.make(registered_name, disable_env_checker=True, **config.env.kwargs)
        wrapped_env = wrapper(env, config.env.use_shared_rewards, add_global_state)
        if config.system.add_agent_id:
            wrapped_env = GymAgentIDWrapper(wrapped_env)
        wrapped_env = GymRecordEpisodeMetrics(wrapped_env)
        return wrapped_env

    envs = gymnasium.vector.AsyncVectorEnv(
        [lambda: create_gym_env(config, add_global_state) for _ in range(num_env)],
        worker=async_multiagent_worker,
    )

    envs = GymToJumanji(envs)

    return envs


def make(config: DictConfig, add_global_state: bool = False) -> Tuple[MarlEnv, MarlEnv]:
    """
    Create environments for training and evaluation.

    Args:
    ----
        config (Dict): The configuration of the environment.
        add_global_state (bool): Whether to add the global state to the observation.

    Returns:
    -------
        A tuple of the environments.

    """
    env_name = config.env.env_name

    if env_name == "HeteroLBF":
        return make_hetero_lbf_env(config, add_global_state)
    elif env_name == "TypedRecall":
        return make_typed_recall_env(config, add_global_state)
    elif env_name in _jumanji_registry:
        return make_jumanji_env(config, add_global_state)
    elif env_name in _jaxmarl_registry:
        return make_jaxmarl_env(config, add_global_state)
    elif env_name in _matrax_registry:
        return make_matrax_env(config, add_global_state)
    elif env_name in _gigastep_registry:
        return make_gigastep_env(config, add_global_state)
    else:
        raise ValueError(f"{env_name} is not a supported environment.")
