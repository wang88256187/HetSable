"""TypedRecall: a cooperative multi-agent memory task with type-dependent memory horizons.

Each agent i has a partner p(i) = (i + 1) mod N. At every step the partner shows a cue symbol
in {1..M} with probability `cue_prob` (otherwise the blank symbol 0). Agent i must output the
partner's most recent cue if it was shown at most L_k steps ago, where k = type(i), and the
"none" action 0 otherwise. A short-horizon type must therefore forget quickly (stale cues
mislead it), while a long-horizon type must keep a cue for many steps. The required memory
horizon differs by type, the needed information comes from another agent (communication
through the shared sequence model), and the task cannot be solved without memory across
timesteps. Observations contain the agent's own current cue (one-hot over M+1) and its type
(one-hot over K), so every method can identify types locally. Reward: +1 per agent and step
whose action matches its target; the team reward is the sum over agents.
"""

from functools import cached_property
from typing import Sequence, Tuple

import chex
import jax
import jax.numpy as jnp
from jumanji import specs
from jumanji.env import Environment
from jumanji.types import TimeStep, restart, termination, transition

from mava.types import Observation


@chex.dataclass
class TypedRecallState:
    key: chex.PRNGKey
    step_count: chex.Array      # ()
    cue: chex.Array             # (N,) cue shown by each agent this step (0 = blank)
    last_cue: chex.Array        # (N,) most recent non-blank cue shown by each agent
    age: chex.Array             # (N,) steps since that cue was shown (large if never)


class TypedRecall(Environment):
    def __init__(
        self,
        agent_types: Sequence[int],
        type_horizons: Sequence[int],
        num_symbols: int = 4,
        cue_prob: float = 0.3,
        time_limit: int = 50,
    ):
        self.agent_types = jnp.asarray(agent_types, jnp.int32)
        self.num_agents = int(self.agent_types.shape[0])
        self.num_types = len(type_horizons)
        self.horizon = jnp.asarray(type_horizons, jnp.int32)[self.agent_types]  # (N,)
        self.num_symbols = num_symbols
        self.cue_prob = cue_prob
        self.time_limit = time_limit
        self.partner = (jnp.arange(self.num_agents) + 1) % self.num_agents
        super().__init__()

    def _draw(self, key: chex.PRNGKey) -> chex.Array:
        k1, k2 = jax.random.split(key)
        show = jax.random.uniform(k1, (self.num_agents,)) < self.cue_prob
        sym = jax.random.randint(k2, (self.num_agents,), 1, self.num_symbols + 1)
        return jnp.where(show, sym, 0)

    def _observe(self, state: TypedRecallState) -> Observation:
        own = jax.nn.one_hot(state.cue, self.num_symbols + 1)
        typ = jax.nn.one_hot(self.agent_types, self.num_types)
        return Observation(
            agents_view=jnp.concatenate([own, typ], axis=-1).astype(float),
            action_mask=jnp.ones((self.num_agents, self.num_symbols + 1), bool),
            step_count=jnp.repeat(state.step_count, self.num_agents),
        )

    def _update_memory(self, state: TypedRecallState, cue: chex.Array) -> TypedRecallState:
        shown = cue > 0
        return state.replace(
            cue=cue,
            last_cue=jnp.where(shown, cue, state.last_cue),
            age=jnp.where(shown, 0, state.age + 1),
        )

    def reset(self, key: chex.PRNGKey) -> Tuple[TypedRecallState, TimeStep]:
        key, sub = jax.random.split(key)
        n = self.num_agents
        state = TypedRecallState(key=key, step_count=jnp.array(0, jnp.int32),
                                 cue=jnp.zeros(n, jnp.int32), last_cue=jnp.zeros(n, jnp.int32),
                                 age=jnp.full(n, 10_000, jnp.int32))
        state = self._update_memory(state, self._draw(sub))
        return state, restart(observation=self._observe(state), shape=(n,))

    def step(self, state: TypedRecallState, action: chex.Array) -> Tuple[TypedRecallState, TimeStep]:
        # Target for agent i: its partner's latest cue if shown within the agent's horizon.
        p_cue, p_age = state.last_cue[self.partner], state.age[self.partner]
        target = jnp.where(p_age <= self.horizon, p_cue, 0)
        reward = (action == target).astype(float)
        key, sub = jax.random.split(state.key)
        state = self._update_memory(state.replace(key=key, step_count=state.step_count + 1),
                                    self._draw(sub))
        obs = self._observe(state)
        done = state.step_count >= self.time_limit
        timestep = jax.lax.cond(
            done,
            lambda: termination(reward=reward, observation=obs, shape=(self.num_agents,)),
            lambda: transition(reward=reward, observation=obs, shape=(self.num_agents,)),
        )
        return state, timestep

    @cached_property
    def observation_spec(self) -> specs.Spec:
        n, d = self.num_agents, self.num_symbols + 1 + self.num_types
        return specs.Spec(
            Observation, "ObservationSpec",
            agents_view=specs.Array((n, d), float, "agents_view"),
            action_mask=specs.BoundedArray((n, self.num_symbols + 1), bool, False, True, "action_mask"),
            step_count=specs.BoundedArray((n,), int, 0, self.time_limit, "step_count"),
        )

    @cached_property
    def action_spec(self) -> specs.MultiDiscreteArray:
        return specs.MultiDiscreteArray(
            num_values=jnp.full(self.num_agents, self.num_symbols + 1, jnp.int32), name="action")

    @cached_property
    def reward_spec(self) -> specs.Array:
        return specs.Array((self.num_agents,), float, "reward")

    @cached_property
    def discount_spec(self) -> specs.BoundedArray:
        return specs.BoundedArray((self.num_agents,), float, 0.0, 1.0, "discount")


from mava.wrappers.jumanji import JumanjiMarlWrapper, aggregate_rewards  # noqa: E402


class TypedRecallWrapper(JumanjiMarlWrapper):
    """Mava wrapper: team reward (sum over agents, as for LBF) and empty env metrics."""

    def __init__(self, env: TypedRecall, add_global_state: bool = False, aggregate: bool = True):
        super().__init__(env, add_global_state)
        self._aggregate = aggregate

    def modify_timestep(self, timestep: TimeStep) -> TimeStep[Observation]:
        reward = timestep.reward
        if self._aggregate:
            reward = aggregate_rewards(reward, self.num_agents)
        return timestep.replace(reward=reward, extras={"env_metrics": {}})
