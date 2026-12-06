"""SMAX with hidden weapon cooldowns (SMAX-HC), optionally with the agent's own last action.

Zeroes every weapon-cooldown feature in the allied agents' observations: the agent's own cooldown
and the cooldown of every other unit it observes. Nothing else changes (map, units, rewards, action
mask). The action mask depends only on range and liveness, so it does not reveal the cooldown.
An agent must therefore remember when it last fired to know whether it can fire now, and the time
it has to remember is its own unit type's cooldown (stalker 1.87 s ~ 3.7 env steps, zealot
0.86 s ~ 1.7 env steps at 0.5 s per env step). The cooldown is private to the agent.

With `last_action=True` (variant A1), a one-hot of the agent's own action at the previous step is
appended to its observation (zeros after a reset), as in the usual SMAC agent inputs. The agent then
sees when it chose to attack, and has to remember it for about one cooldown.

Enable with `+env.hide_cooldown=True` and optionally `+env.last_action=True`
(see mava/utils/make_env.py). Install at Mava/mava/wrappers/smax_hide_cooldown.py.
"""
from typing import Any, Dict, Tuple, Union

import jax
import jax.numpy as jnp
import numpy as np
from chex import Array, PRNGKey
from jaxmarl.environments.multi_agent_env import MultiAgentEnv
from jumanji import specs

from mava.types import Observation, ObservationGlobalState
from mava.wrappers.jaxmarl import JaxMarlState, SmaxWrapper


def cooldown_mask(env: Any) -> np.ndarray:
    """1 everywhere except the weapon-cooldown entries of a unit-list SMAX observation."""
    assert env.observation_type == "unit_list", "only the unit_list observation is supported"
    nu, n_other = len(env.unit_features), env.num_allies - 1 + env.num_enemies
    own_off = nu * n_other
    assert env.obs_size == own_off + len(env.own_features), (env.obs_size, own_off)
    mask = np.ones(env.obs_size, np.float32)
    unit_cd = env.unit_features.index("weapon_cooldown")
    mask[[k * nu + unit_cd for k in range(n_other)]] = 0.0
    mask[own_off + env.own_features.index("weapon_cooldown")] = 0.0
    return mask


class SmaxHideCooldownWrapper(SmaxWrapper):
    """SmaxWrapper whose agents do not observe any weapon cooldown."""

    def __init__(self, env: MultiAgentEnv, has_global_state: bool = False, last_action: bool = False):
        self._cd_mask = jnp.asarray(cooldown_mask(env))
        self._last_action = last_action
        super().__init__(env, has_global_state)

    def _create_observation(
        self, obs: Dict[str, Array], wrapped_env_state: Any
    ) -> Union[Observation, ObservationGlobalState]:
        out = super()._create_observation(obs, wrapped_env_state)
        return out._replace(agents_view=out.agents_view * self._cd_mask)

    def _append(self, obs: Any, x: Array) -> Any:
        return obs._replace(
            agents_view=jnp.concatenate([obs.agents_view, x.astype(obs.agents_view.dtype)], -1)
        )

    def reset(self, key: PRNGKey) -> Tuple[JaxMarlState, Any]:
        state, ts = super().reset(key)
        if self._last_action:
            ts = ts.replace(
                observation=self._append(ts.observation, jnp.zeros((self.num_agents, self.action_dim)))
            )
        return state, ts

    def step(self, state: JaxMarlState, action: Array) -> Tuple[JaxMarlState, Any]:
        state, ts = super().step(state, action)
        if self._last_action:
            ts = ts.replace(
                observation=self._append(ts.observation, jax.nn.one_hot(action, self.action_dim))
            )
        return state, ts

    @property
    def observation_spec(self) -> specs.Spec:
        spec = SmaxWrapper.observation_spec.func(self)  # parent's cached_property, uncached
        if not self._last_action:
            return spec
        av = spec.agents_view
        assert not self.has_global_state, "last_action is not wired for the global state"
        new_av = specs.Array((av.shape[0], av.shape[1] + self.action_dim), av.dtype, "agents_view")
        return specs.Spec(
            Observation, "ObservationSpec",
            agents_view=new_av, action_mask=spec.action_mask, step_count=spec.step_count,
        )
