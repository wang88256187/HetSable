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

"""Heterogeneous Level-Based Foraging: a controllable testbed for HetSable.

Wraps the (homogeneous) Jumanji LBF env and, per a static `agent_types` array,
restricts each agent's *effective* field of view and/or disables the LOAD
action for certain types -- e.g. "scout" agents that can see further but
can't load food, vs "heavy" agents with a smaller FOV that can. This creates
genuine structural heterogeneity (different agents need different policies,
and must coordinate -- a scout has to lead a heavy agent to food it cannot
see itself) while keeping a single flat observation/action tensor shape, so
it plugs into the existing Mava rollout/training code unchanged.

The per-type FOV radius is also the knob used to sweep "heterogeneity
distance" (see HetSable design doc, section 4.3): `type_fov = [F, F]` with
equal F recovers the homogeneous env exactly (sanity check); the wider the
spread of `type_fov` across types, the larger the functional gap between
types.

Observation layout (see `jumanji.environments.routing.lbf.observer.VectorObserver`):
for each agent, a flat vector of `3 * (num_food + num_agents)` floats:
  - num_food blocks of (x, y, level) for each food item (relative to the agent,
    already (-1, -1, 0) if outside the *base* env's fov),
  - 1 block of (x, y, level) for the agent's own position/level (never masked),
  - (num_agents - 1) blocks of (x, y, level) for the other agents.
Because positions are stored relative to the agent (transform_positions
subtracts the agent's own position before adding a fov-dependent offset that's
identical for every block), each block's *displacement* from the agent's own
block is exactly the true relative displacement, independent of the env's
base fov clipping. That lets us recompute a stricter, per-type visibility
mask purely from the existing flat observation, without touching env internals.
"""

from typing import Sequence

import chex
import jax
import jax.numpy as jnp
from jumanji.environments.routing.lbf import LevelBasedForaging
from jumanji.environments.routing.lbf import utils as lbf_utils
from jumanji.environments.routing.lbf.types import State as LbfState
from jumanji.types import TimeStep, transition, truncation

from mava.types import Observation
from mava.wrappers.jumanji import LbfWrapper

_LOAD_ACTION = 5


class RespawnLBF(LevelBasedForaging):
    """LBF variant where eaten food immediately respawns at a fresh random cell, making the
    task *continuing* (no termination on all-eaten). This decouples per-type memory horizons:
    a "heavy" that loads on contact sees its local food refresh every few steps, so its
    optimal memory is SHORT (old positions are stale); meanwhile uneaten food elsewhere stays
    put, so a "scout" guiding heavies benefits from a LONG memory (persistent distant food).
    Combined with HeteroLbfWrapper's per-type FOV, this is the regime where type-conditioned
    decay (3.2) should help, unlike static-food LBF where both types want a short horizon."""

    def step(self, state, actions):  # type: ignore[override]
        moved_agents = lbf_utils.update_agent_positions(
            state.agents, actions, state.food_items, self.grid_size
        )
        food_items, eaten_this_step, adj_loading_agents_levels = jax.vmap(
            lbf_utils.eat_food, (None, 0)
        )(moved_agents, state.food_items)
        reward = self.get_reward(food_items, adj_loading_agents_levels, eaten_this_step)

        # Respawn food eaten this step at a fresh random cell and clear its eaten flag, so the
        # environment never runs out of food (continuing task).
        key, sub = jax.random.split(state.key)
        eaten = food_items.eaten  # (num_food,)
        rand_pos = jax.random.randint(sub, (self.num_food, 2), 0, self.grid_size)
        new_pos = jnp.where(eaten[:, None], rand_pos, food_items.position)
        food_items = food_items.replace(position=new_pos, eaten=jnp.zeros_like(eaten))

        state = LbfState(
            agents=moved_agents, food_items=food_items,
            step_count=state.step_count + 1, key=key,
        )
        observation = self._observer.state_to_observation(state)
        truncate = state.step_count >= self.time_limit
        timestep = jax.lax.cond(
            truncate,
            lambda: truncation(reward=reward, observation=observation, shape=self.num_agents),
            lambda: transition(reward=reward, observation=observation, shape=self.num_agents),
        )
        timestep.extras = self._get_extra_info(state, timestep)
        return state, timestep


class HeteroLbfWrapper(LbfWrapper):
    """LBF with per-type field-of-view and load-action restrictions."""

    def __init__(
        self,
        env: LevelBasedForaging,
        agent_types: Sequence[int],
        type_fov: Sequence[float],
        type_can_load: Sequence[bool],
        food_flicker: float = 0.0,
        add_global_state: bool = False,
        aggregate_rewards: bool = True,
    ):
        super().__init__(env, add_global_state, aggregate_rewards)
        chex.assert_equal(len(agent_types), self.num_agents)
        self.agent_types = jnp.array(agent_types, dtype=jnp.int32)
        self.type_fov = jnp.array(type_fov, dtype=jnp.float32)
        self.type_can_load = jnp.array(type_can_load, dtype=bool)
        # Probability that each food item is *not visible* on a given step (environment-level
        # observation flicker). This turns the env into a memory POMDP: an agent must integrate
        # intermittent glimpses over time to localise food. A wide-FOV "scout" sees food often
        # and benefits from a LONG memory horizon (average out the flicker); a narrow-FOV
        # "heavy" that loads on contact mostly needs the most recent glimpse (SHORT horizon).
        # Flicker hides only the *observation*; the underlying food position (and load logic)
        # is unaffected. Per-step randomness is derived deterministically from step_count.
        self.food_flicker = float(food_flicker)
        self._flicker_key = jax.random.PRNGKey(12345)

    def modify_timestep(self, timestep: TimeStep) -> TimeStep[Observation]:
        timestep = super().modify_timestep(timestep)
        obs = timestep.observation

        num_food = self._env.num_food
        num_agents = self.num_agents
        per_agent_fov = self.type_fov[self.agent_types]  # (num_agents,)
        per_agent_can_load = self.type_can_load[self.agent_types]  # (num_agents,)

        agents_view = self._restrict_fov(obs.agents_view, num_food, num_agents, per_agent_fov)
        if self.food_flicker > 0.0:
            agents_view = self._flicker_food(agents_view, num_food, num_agents, obs.step_count)
        action_mask = obs.action_mask.at[:, _LOAD_ACTION].set(
            obs.action_mask[:, _LOAD_ACTION] & per_agent_can_load
        )

        return timestep.replace(observation=obs._replace(agents_view=agents_view, action_mask=action_mask))

    def _flicker_food(
        self, agents_view: chex.Array, num_food: int, num_agents: int, step_count: chex.Array
    ) -> chex.Array:
        """Environment-level flicker: each step, each food item is hidden (for *all* agents)
        with prob `food_flicker`. Deterministic in step_count so it is reproducible/jit-safe."""
        step = jnp.asarray(step_count).reshape(-1)[0].astype(jnp.int32)  # per-agent -> scalar
        key = jax.random.fold_in(self._flicker_key, step)
        hide = jax.random.uniform(key, (num_food,)) < self.food_flicker  # (num_food,)
        blocks = agents_view.reshape(num_agents, num_food + num_agents, 3)
        masked_block = jnp.array([-1.0, -1.0, 0.0])
        food = jnp.where(hide[None, :, None], masked_block, blocks[:, :num_food, :])
        blocks = blocks.at[:, :num_food, :].set(food)
        return blocks.reshape(num_agents, (num_food + num_agents) * 3)

    @staticmethod
    def _restrict_fov(
        agents_view: chex.Array, num_food: int, num_agents: int, per_agent_fov: chex.Array
    ) -> chex.Array:
        """Re-masks food/other-agent blocks whose relative displacement from the agent
        exceeds that agent's *type* fov, on top of whatever the base env already masked."""
        n_blocks = num_food + num_agents
        blocks = agents_view.reshape(num_agents, n_blocks, 3)  # (N, n_blocks, 3)
        self_block = blocks[:, num_food, :2]  # (N, 2) -- the agent's own (x, y), never masked

        dx = blocks[..., 0] - self_block[:, None, 0]  # (N, n_blocks)
        dy = blocks[..., 1] - self_block[:, None, 1]
        within_type_fov = jnp.maximum(jnp.abs(dx), jnp.abs(dy)) <= per_agent_fov[:, None]
        already_masked = blocks[..., 0] < 0  # base-env fov already set this to (-1, -1, 0)
        keep = within_type_fov & ~already_masked
        # Never mask the agent's own block.
        keep = keep.at[:, num_food].set(True)

        masked_block = jnp.array([-1.0, -1.0, 0.0])
        new_blocks = jnp.where(keep[..., None], blocks, masked_block)
        return new_blocks.reshape(num_agents, n_blocks * 3)
