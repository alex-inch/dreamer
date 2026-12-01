"""High-level Dreamer agent wrapping the world model, actor-critic, and replay buffer."""

from collections.abc import Mapping
from dataclasses import replace
from typing import Protocol, Self, SupportsFloat, cast

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from gymnasium import Env
from gymnasium.vector import VectorEnv
from jaxtyping import Array, Bool, Float, UInt8
from numpy.typing import ArrayLike
from typing_extensions import TypedDict

from dreamer.actor_critic import Actor, Critic, ReturnScaleState
from dreamer.replay import ReplayBuffer
from dreamer.training import actor_objective, critic_objective, wm_objective
from dreamer.wm import DreamerBatch, DreamerConfig, DreamerWM
from dreamer.wm.rssm import RSSMCarry

type Observation = (
    Float[Array | np.ndarray, "... D"]
    | Float[Array | np.ndarray, "... H W C"]
    | UInt8[Array | np.ndarray, "... H W C"]
)


class _PolicyContext(TypedDict, closed=True):
    hidden: Float[Array, "B H"]
    latent: Float[Array, "B Z"]
    prev_action: Float[np.ndarray, "B A"]
    prev_reward: Float[np.ndarray, " B"]
    is_first: Bool[np.ndarray, " B"]


class _MjlabSpace(Protocol):
    @property
    def shape(self) -> tuple[int, ...]: ...


class _MjlabDictSpace(Protocol):
    @property
    def spaces(self) -> Mapping[str, _MjlabSpace]: ...


class _MjlabActionSpace(Protocol):
    @property
    def shape(self) -> tuple[int, ...]: ...

    @property
    def low(self) -> float | tuple[float, ...]: ...

    @property
    def high(self) -> float | tuple[float, ...]: ...


class _MjlabEnv(Protocol):
    @property
    def single_observation_space(self) -> _MjlabDictSpace: ...

    @property
    def single_action_space(self) -> _MjlabActionSpace: ...


class _Learner(nnx.Module):
    """Bundles the trainable networks and optimisers so they can be JIT-updated together."""

    def __init__(
        self,
        cfg: DreamerConfig,
        seed: int,
        wm_lr: float,
        actor_lr: float,
        critic_lr: float,
        horizon: int,
    ) -> None:
        self.world_model = DreamerWM(cfg, rngs=nnx.Rngs(seed + 1))
        self.actor = Actor(cfg, rngs=nnx.Rngs(seed + 2))
        self.critic = Critic(cfg, rngs=nnx.Rngs(seed + 3))
        self.target_critic = nnx.clone(self.critic, arrays=True)
        self.horizon = horizon

        def make_optimizer(model: nnx.Module, lr: float) -> nnx.Optimizer[nnx.Module]:
            tx = optax.chain(optax.adaptive_grad_clip(0.3), optax.adamw(lr, eps=1e-5))
            return nnx.Optimizer(model, tx, wrt=nnx.Param)

        self.wm_optimizer = make_optimizer(self.world_model, wm_lr)
        self.actor_optimizer = make_optimizer(self.actor, actor_lr)
        self.critic_optimizer = make_optimizer(self.critic, critic_lr)


def _prepare_observation(obs: Array) -> Float[Array, "..."]:
    """Convert raw uint8 images to [-0.5, 0.5] float32 on-device; pass floats through."""
    if obs.dtype == jnp.uint8:
        return obs.astype(jnp.float32) / 255.0 - 0.5
    return obs


@nnx.jit(static_argnames=("deterministic",))
def _predict(
    world_model: DreamerWM,
    actor: Actor,
    carry: RSSMCarry,
    observation: Float[Array, "B D"]
    | Float[Array, "B H W C"]
    | UInt8[Array, "B H W C"],
    prev_action: Float[Array, "B A"],
    is_first: Bool[Array, " B"],
    key: Array,
    random_actions: Bool[Array, ""],
    *,
    deterministic: bool,
) -> tuple[RSSMCarry, Float[Array, "B A"]]:
    # Encode the observation and advance the recurrent RSSM state by one step
    embedding = world_model.encoder(_prepare_observation(observation))
    carry, _ = world_model.rssm.unroll(
        carry, (embedding[:, None], prev_action[:, None], is_first[:, None])
    )
    features = jnp.concatenate(carry, axis=-1)
    dist = actor(features)

    # Select either the deterministic mean or a sampled/warmup-random action
    if deterministic:
        action = dist.mean()
    else:
        policy_key, random_key = jax.random.split(key)
        policy_action = dist.sample(seed=policy_key)
        random_action = jax.random.uniform(
            random_key, policy_action.shape, minval=dist.lower, maxval=dist.upper
        )
        action = jnp.where(random_actions, random_action, policy_action)

    return carry, jnp.asarray(action, dtype=jnp.float32)


_wm_grad = nnx.value_and_grad(wm_objective, has_aux=True)
_actor_grad = nnx.value_and_grad(actor_objective, has_aux=True)
_critic_grad = nnx.value_and_grad(critic_objective)


@nnx.jit
def _train_step(
    learner: _Learner,
    batch: DreamerBatch,
    initial_state: RSSMCarry,
    return_scale_state: ReturnScaleState,
    key: Array,
) -> tuple[
    dict[str, Float[Array, ""]],
    tuple[Float[Array, "B T H"], Float[Array, "B T Z"]],
    ReturnScaleState,
]:
    # World model update (normalise uint8 images on-device)
    batch = replace(batch, observation=_prepare_observation(batch.observation))
    (wm_loss, (losses, states)), wm_grads = _wm_grad(
        learner.world_model, batch, initial_state
    )
    learner.wm_optimizer.update(learner.world_model, wm_grads)

    # Actor update via imagination rollouts.
    # Sequences can span episode boundaries, so terminal states (cont == 0)
    # are masked out via start_cont rather than slicing off the final step.
    starts = replace(states, posterior=None)
    starts = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), starts)
    start_cont = batch.cont.reshape(-1)

    (actor_loss, (_, critic_data, return_scale_state, return_scale)), actor_grads = (
        _actor_grad(
            learner.actor,
            learner.target_critic,
            learner.world_model,
            starts,
            return_scale_state,
            learner.horizon,
            key,
            start_cont,
        )
    )
    learner.actor_optimizer.update(learner.actor, actor_grads)

    # Critic update and slow EMA update of the target critic
    critic_loss, critic_grads = _critic_grad(learner.critic, *critic_data)
    learner.critic_optimizer.update(learner.critic, critic_grads)
    nnx.update(
        learner.target_critic,
        optax.incremental_update(
            nnx.state(learner.critic, nnx.Param),
            nnx.state(learner.target_critic, nnx.Param),
            0.02,
        ),
    )

    metrics = {
        "world_model/loss": wm_loss,
        "world_model/reconstruction_loss": losses.reconstruction_loss,
        "world_model/reward_loss": losses.reward_loss,
        "world_model/continue_loss": losses.continue_loss,
        "world_model/kl_loss": losses.kl_loss,
        "world_model/grad_norm": optax.global_norm(wm_grads),
        "actor/loss": actor_loss,
        "actor/return_scale": return_scale,
        "actor/grad_norm": optax.global_norm(actor_grads),
        "critic/loss": critic_loss,
        "critic/grad_norm": optax.global_norm(critic_grads),
    }
    return metrics, (states.hidden, states.latent_sample), return_scale_state


class Dreamer:
    """Dreamer agent for state or image observations with bounded continuous actions.

    Works identically with a single environment or a vector of environments.
    Typical training loop:

        actions = agent.predict(obs)
        next_obs, rewards, terminated, truncated, _ = env.step(actions)
        agent.observe(obs, actions, next_obs, rewards, terminated, truncated)
        metrics = agent.train()

    Model forward passes and gradient updates are JIT-compiled in JAX, while
    replay storage and environment bookkeeping run in Python.
    """

    def __init__(
        self,
        observation_shape: int | tuple[int, ...],
        action_dim: int,
        config: DreamerConfig,
        *,
        action_low: ArrayLike = -1.0,
        action_high: ArrayLike = 1.0,
        seed: int = 0,
        replay_capacity: int = 100_000,
        batch_size: int = 16,
        sequence_length: int = 32,
        imagination_horizon: int = 15,
        learning_starts: int = 1_000,
        wm_lr: float = 1e-4,
        actor_lr: float = 4e-5,
        critic_lr: float = 1e-4,
    ) -> None:
        # Resolve observation dimensions and action bounds into the model config
        self.observation_shape: tuple[int, ...] = (
            (observation_shape,)
            if isinstance(observation_shape, int)
            else observation_shape
        )
        if config.observation_type == "state":
            cfg = replace(config, state_dim=self.observation_shape[0])
        else:
            height, width, channels = cast(tuple[int, int, int], self.observation_shape)
            cfg = replace(
                config, img_height=height, img_width=width, img_channels=channels
            )

        lower_bounds = np.broadcast_to(action_low, (action_dim,)).tolist()
        upper_bounds = np.broadcast_to(action_high, (action_dim,)).tolist()
        self.config = replace(
            cfg,
            action_dim=action_dim,
            action_low=tuple(lower_bounds),
            action_high=tuple(upper_bounds),
        )

        # Networks, optimisers, and replay buffer
        self._learner = _Learner(
            self.config, seed, wm_lr, actor_lr, critic_lr, imagination_horizon
        )
        self.replay = ReplayBuffer(replay_capacity, sequence_length, seed + 4)
        self.batch_size = batch_size
        self.learning_starts = learning_starts

        # Counters and training state
        self.env_steps = 0
        self.gradient_steps = 0
        self._key = jax.random.key(seed + 5)
        self._return_scale_state = ReturnScaleState.init()

        # Online rollout state (lazily sized on the first predict() call)
        self._num_envs = 0
        self._pending: _PolicyContext | None = None
        self._carry: RSSMCarry
        self._prev_action: Float[np.ndarray, "B A"]
        self._prev_reward: Float[np.ndarray, " B"]
        self._next_is_first: Bool[np.ndarray, " B"]

    @classmethod
    def from_env(
        cls,
        env: Env | VectorEnv,
        config: DreamerConfig,
        *,
        seed: int = 0,
        replay_capacity: int = 100_000,
        batch_size: int = 16,
        sequence_length: int = 32,
        imagination_horizon: int = 15,
        learning_starts: int = 1_000,
        wm_lr: float = 1e-4,
        actor_lr: float = 4e-5,
        critic_lr: float = 1e-4,
    ) -> Self:
        """Create an agent using the observation shape and action bounds of a Gym env."""
        obs_space = getattr(env, "single_observation_space", env.observation_space)
        act_space = getattr(env, "single_action_space", env.action_space)
        return cls(
            obs_space.shape,  # type: ignore
            act_space.shape[0],  # type: ignore
            action_low=act_space.low,  # type: ignore
            action_high=act_space.high,  # type: ignore
            config=config,
            seed=seed,
            replay_capacity=replay_capacity,
            batch_size=batch_size,
            sequence_length=sequence_length,
            imagination_horizon=imagination_horizon,
            learning_starts=learning_starts,
            wm_lr=wm_lr,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
        )

    @classmethod
    def from_mjlab_env(
        cls,
        env: _MjlabEnv,
        config: DreamerConfig,
        *,
        obs_key: str = "actor",
        action_low: ArrayLike | None = None,
        action_high: ArrayLike | None = None,
        seed: int = 0,
        replay_capacity: int = 100_000,
        batch_size: int = 16,
        sequence_length: int = 32,
        imagination_horizon: int = 15,
        learning_starts: int = 1_000,
        wm_lr: float = 1e-4,
        actor_lr: float = 4e-5,
        critic_lr: float = 1e-4,
    ) -> Self:
        """Create an agent from an mjlab ``ManagerBasedRlEnv``.

        Reads ``obs_key`` (default ``"actor"``) from ``env.single_observation_space.spaces``
        and falls back to ``[-1, 1]`` action bounds when ``env.single_action_space`` is
        unbounded.
        """
        spaces = env.single_observation_space.spaces
        if obs_key not in spaces:
            available = ", ".join(repr(k) for k in spaces)
            raise KeyError(
                f"Observation group {obs_key!r} not found in mjlab env; "
                f"available groups: {available}"
            )
        obs_shape = spaces[obs_key].shape
        if not obs_shape:
            raise ValueError(
                f"Observation group {obs_key!r} has empty shape; "
                "ensure the observation group is concatenated into a flat tensor."
            )

        act_space = env.single_action_space
        low: ArrayLike = (
            action_low
            if action_low is not None
            else (act_space.low if np.all(np.isfinite(act_space.low)) else -1.0)
        )
        high: ArrayLike = (
            action_high
            if action_high is not None
            else (act_space.high if np.all(np.isfinite(act_space.high)) else 1.0)
        )

        return cls(
            obs_shape,
            act_space.shape[0],
            action_low=low,
            action_high=high,
            config=config,
            seed=seed,
            replay_capacity=replay_capacity,
            batch_size=batch_size,
            sequence_length=sequence_length,
            imagination_horizon=imagination_horizon,
            learning_starts=learning_starts,
            wm_lr=wm_lr,
            actor_lr=actor_lr,
            critic_lr=critic_lr,
        )

    @property
    def world_model(self) -> DreamerWM:
        return self._learner.world_model

    @property
    def actor(self) -> Actor:
        return self._learner.actor

    @property
    def critic(self) -> Critic:
        return self._learner.critic

    @property
    def target_critic(self) -> Critic:
        return self._learner.target_critic

    def _next_key(self) -> Array:
        self._key, key = jax.random.split(self._key)
        return key

    def _observations(
        self, obs: Observation
    ) -> Float[np.ndarray, "B ..."] | UInt8[np.ndarray, "B ..."]:
        arr = np.asarray(obs)
        # Keep uint8 images compact in host replay; cast everything else to float32
        if arr.dtype != np.uint8:
            arr = arr.astype(np.float32, copy=False)
        return arr.reshape((-1, *self.observation_shape))

    def _initialize(self, num_envs: int) -> None:
        self._num_envs = num_envs
        cfg = self.config
        self._carry = (
            jnp.zeros((num_envs, cfg.wm_hidden_dim), dtype=cfg.dtype),
            jnp.zeros((num_envs, cfg.latent_dim), dtype=cfg.dtype),
        )
        self._prev_action = np.zeros((num_envs, cfg.action_dim), dtype=np.float32)
        self._prev_reward = np.zeros(num_envs, dtype=np.float32)
        self._next_is_first = np.ones(num_envs, dtype=bool)

    def predict(
        self,
        obs: Observation,
        *,
        is_first: ArrayLike | None = None,
        deterministic: bool = False,
    ) -> Float[Array, "... A"]:
        """Encode ``obs``, advance each env's recurrent RSSM state, and pick an action.

        During the first ``learning_starts`` env steps, returns uniform random actions
        within the action bounds unless ``deterministic=True`` (which always returns
        the actor distribution mean).

        Recurrent memory is reset automatically for environments that terminated or
        truncated on the previous ``observe()`` call; pass ``is_first`` to reset
        additional environments explicitly. The pre-step recurrent state is stashed
        internally so the subsequent ``observe()`` call can store it in replay.
        """
        single = np.ndim(obs) == len(self.observation_shape)
        observation = self._observations(obs)
        if self._num_envs == 0:
            self._initialize(observation.shape[0])

        first = self._next_is_first.copy()
        if is_first is not None:
            first |= np.broadcast_to(np.asarray(is_first, dtype=bool), first.shape)

        # Snapshot pre-step context to pair with the transition in observe()
        self._pending = {
            "hidden": self._carry[0],
            "latent": self._carry[1],
            "prev_action": self._prev_action.copy(),
            "prev_reward": np.where(first, np.float32(0.0), self._prev_reward),
            "is_first": first,
        }

        self._carry, actions = _predict(
            self.world_model,
            self.actor,
            self._carry,
            jnp.asarray(observation),
            jnp.asarray(self._prev_action),
            jnp.asarray(first),
            self._next_key(),
            jnp.asarray(self.env_steps < self.learning_starts),
            deterministic=deterministic,
        )

        self._prev_action = np.asarray(actions).copy()
        self._next_is_first = np.zeros_like(first)
        return actions[0] if single else actions

    def observe(
        self,
        obs: Observation,
        actions: ArrayLike,
        next_obs: Observation,
        rewards: ArrayLike | SupportsFloat,
        terminated: ArrayLike,
        truncated: ArrayLike = False,
    ) -> None:
        """Record a transition in replay and update rollout bookkeeping.

        Pairs the transition with the recurrent context captured by the preceding
        ``predict()`` call, increments ``env_steps``, and flags any terminated or
        truncated environments so their RSSM memory resets on the next ``predict()``.

        ``next_obs`` must be the actual post-step observation (for auto-resetting
        envs, substitute the final observation before calling this). ``actions`` may
        differ from what ``predict()`` returned (e.g. if modified by a wrapper).
        """
        obs = self._observations(obs)
        next_obs = self._observations(next_obs)
        actions = np.atleast_2d(np.asarray(actions, dtype=np.float32))
        rewards = np.broadcast_to(
            np.asarray(rewards, dtype=np.float32), (self._num_envs,)
        )
        terminated = np.broadcast_to(
            np.asarray(terminated, dtype=bool), (self._num_envs,)
        )
        truncated = np.broadcast_to(
            np.asarray(truncated, dtype=bool), (self._num_envs,)
        )

        assert self._pending is not None
        self.replay.add(
            **self._pending,
            obs=obs,
            action=actions,
            next_obs=next_obs,
            reward=rewards,
            terminated=terminated,
            truncated=truncated,
            post_hidden=self._carry[0],
            post_latent=self._carry[1],
        )

        self._prev_action = actions.copy()
        self._prev_reward = rewards.copy()
        self._next_is_first = terminated | truncated
        self._pending = None
        self.env_steps += self._num_envs

    def reset(self, mask: ArrayLike | None = None) -> None:
        """Flag manually reset environments so their RSSM memory clears on the next ``predict()``."""
        if self._num_envs:
            self._next_is_first |= np.broadcast_to(
                True if mask is None else mask, (self._num_envs,)
            )
        self._pending = None

    def train(self, num_updates: int = 1) -> dict[str, float | int]:
        """Run ``num_updates`` Dreamer gradient steps from the replay buffer.

        Each update:
        1. Samples a batch of contiguous sequences from replay and updates the
           world model (reconstruction, reward, continue, and KL losses).
        2. Refreshes the stored RSSM states in replay with the newly computed
           world-model states so future batches start from fresh latents.
        3. Rolls out the actor in imagination for ``imagination_horizon`` steps
           from those states, computes TD(lambda) returns, and updates the actor,
           critic, and slow EMA target critic.

        No updates are performed until ``env_steps >= learning_starts`` and the
        replay buffer contains at least one complete sequence of length
        ``sequence_length``. Returns scalar losses/grad norms averaged across the
        performed updates, plus ``updates``, ``replay_size``, ``env_steps``, and
        ``gradient_steps``.
        """
        history: list[dict[str, float]] = []

        if self.env_steps >= self.learning_starts and self.replay.ready:
            for _ in range(num_updates):
                sample = self.replay.sample(self.batch_size)
                metrics, states, self._return_scale_state = _train_step(
                    self._learner,
                    sample.batch,
                    sample.initial_state,
                    self._return_scale_state,
                    self._next_key(),
                )
                self.replay.refresh(sample, *states)
                history.append({name: float(value) for name, value in metrics.items()})
                self.gradient_steps += 1

        result: dict[str, float | int] = {}
        if history:
            for name in history[0]:
                result[name] = float(np.mean([step[name] for step in history]))

        result.update(
            updates=len(history),
            replay_size=len(self.replay),
            env_steps=self.env_steps,
            gradient_steps=self.gradient_steps,
        )
        return result
