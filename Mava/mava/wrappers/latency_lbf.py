"""Latency-LBF: heterogeneous LBF in which each agent type acts with its own control delay.

An agent of type g with delay d_g > 0 has the action it chooses at step t executed at step t + d_g;
until then the action sits in a private queue (the first d_g executed actions are NOOP). An agent
sees its current position but not its queue, so to know where it will be when its next action is
executed, and when a LOAD will fire, it has to remember its last d_g choices: the memory it needs
is set by its type. Type delays d = 0 need no memory.

Every agent sees a block of D = max_g d_g one-hot slots appended to its observation:
  - slot 0 is the action it chose at the previous step (its own last action), always visible;
  - slots k = 1..D-1 are the actions chosen k steps earlier, shown only if `queue_visible` and
    k < d_g (i.e. that action is still pending); otherwise zero.
With `queue_visible=True` the pending queue is in the observation and the task is Markov again
(the control condition). With `queue_visible=False` the agent must rebuild the queue from its
memory of slot 0. The observation size is the same in both conditions.

For delayed agents the action mask no longer depends on the current state (the action is executed
later, when the state has changed): every move and NOOP is allowed, and LOAD is allowed iff the type
can load. Invalid moves are no-ops in LBF and a LOAD with no adjacent food does nothing.

Enable with `env.heterogeneity.type_delay=[0,4]` and `+env.heterogeneity.queue_visible=False`
(see make_hetero_lbf_env in mava/utils/make_env.py). Install at Mava/mava/wrappers/latency_lbf.py.
"""
from functools import cached_property
from typing import Any, Sequence, Tuple

import chex
import jax
import jax.numpy as jnp
from chex import dataclass
from jumanji import specs
from jumanji.types import TimeStep

from mava.types import Observation
from mava.wrappers.het_lbf import _LOAD_ACTION, HeteroLbfWrapper
from mava.wrappers.jumanji import LbfWrapper


@dataclass
class LatencyState:
    inner: Any  # the LBF state
    hist: chex.Array  # (N, D) int32; hist[:, k] = action chosen k+1 steps before the next decision
    key: chex.PRNGKey  # used by AutoResetWrapper


class LatencyLbfWrapper(HeteroLbfWrapper):
    def __init__(self, env: Any, type_delay: Sequence[int], queue_visible: bool = False, **kwargs: Any):
        super().__init__(env, **kwargs)
        assert not self.add_global_state, "Latency-LBF does not build a global state"
        self.type_delay = jnp.asarray(type_delay, jnp.int32)
        self._delay = self.type_delay[self.agent_types]  # (N,)
        self._D = max(1, int(max(type_delay)))
        self.queue_visible = bool(queue_visible)
        k = jnp.arange(self._D)
        show = (k[None, :] < self._delay[:, None]) if self.queue_visible else jnp.zeros((self.num_agents, self._D), bool)
        self._slot_mask = show.at[:, 0].set(True).astype(jnp.float32)  # (N, D)
        # A parent __init__ may already have cached the parent's spec in the instance dict, which
        # would shadow the cached_property below; drop it so the extended spec is used.
        self.__dict__.pop("observation_spec", None)

    # --- observation and action mask -------------------------------------------------------------
    def modify_timestep(self, timestep: TimeStep) -> TimeStep[Observation]:
        timestep = super().modify_timestep(timestep)
        obs = timestep.observation
        can_load = self.type_can_load[self.agent_types]  # (N,)
        free = jnp.ones_like(obs.action_mask).at[:, _LOAD_ACTION].set(can_load)
        mask = jnp.where((self._delay > 0)[:, None], free, obs.action_mask)
        return timestep.replace(observation=obs._replace(action_mask=mask))

    def _augment(self, timestep: TimeStep, hist: chex.Array) -> TimeStep:
        obs = timestep.observation
        slots = jax.nn.one_hot(hist, self.action_dim) * self._slot_mask[..., None]  # (N, D, A)
        view = jnp.concatenate([obs.agents_view, slots.reshape(self.num_agents, -1).astype(obs.agents_view.dtype)], -1)
        return timestep.replace(observation=obs._replace(agents_view=view))

    # --- dynamics ---------------------------------------------------------------------------------
    def reset(self, key: chex.PRNGKey) -> Tuple[LatencyState, TimeStep]:
        inner, timestep = super().reset(key)
        hist = jnp.zeros((self.num_agents, self._D), jnp.int32)  # NOOPs
        return LatencyState(inner=inner, hist=hist, key=inner.key), self._augment(timestep, hist)

    def step(self, state: LatencyState, action: chex.Array) -> Tuple[LatencyState, TimeStep]:
        action = action.astype(jnp.int32)
        idx = jnp.clip(self._delay - 1, 0, self._D - 1)
        due = state.hist[jnp.arange(self.num_agents), idx]  # chosen d steps ago
        executed = jnp.where(self._delay > 0, due, action)
        inner, timestep = super().step(state.inner, executed)
        hist = jnp.concatenate([action[:, None], state.hist[:, :-1]], axis=1)
        timestep = self._augment(timestep, hist)
        return LatencyState(inner=inner, hist=hist, key=inner.key), timestep

    @cached_property
    def observation_spec(self) -> specs.Spec:
        spec = LbfWrapper.observation_spec.func(self)
        av = spec.agents_view
        new_av = specs.Array((av.shape[0], av.shape[1] + self._D * self.action_dim), av.dtype, "agents_view")
        return spec.replace(agents_view=new_av)
