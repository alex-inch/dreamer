"""High-level Dreamer agent wrapping the world model, actor-critic, and replay buffer."""

from collections.abc import Mapping
from dataclasses import replace
from typing import Literal, Protocol, Self, SupportsFloat, cast, overload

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
from dreamer.replay import (
    DeviceReplayBuffer,
    DeviceReplayState,
    ReplayBuffer,
    refresh_state,
    sample_from_state,
)
from dreamer.training import actor_objective, critic_objective, wm_objective
from dreamer.wm import DreamerBatch, DreamerConfig, DreamerWM
from dreamer.wm.rssm import RSSMCarry

type Observation = (
    Float[Array | np.ndarray, "... D"]
    | Float[Array | np.ndarray, "... H W C"]
    | UInt8[Array | np.ndarray, "... H W C"]
)
type ReplayDevice = Literal["cpu", "device"]
type ResetMode = Literal["all", "actor_critic", "wm_soft"]


class _PolicyContext(TypedDict, closed=True):
    hidden: Float[Array, "B H"]
    latent: Float[Array, "B Z"]
    prev_action: Float[Array, "B A"]
    prev_reward: Float[Array, " B"]
    is_first: Bool[Array, " B"]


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
        *,
        lr_decay_steps: int = 0,
        lr_decay_start_step: int = 0,
        lr_min_frac: float = 0.1,
        entropy_decay_steps: int = 0,
        entropy_decay_start_step: int = 0,
    ) -> None:
        self.cfg = cfg
        self.wm_lr = wm_lr
        self.actor_lr = actor_lr
        self.critic_lr = critic_lr
        self.lr_decay_steps = lr_decay_steps
        self.lr_decay_start_step = lr_decay_start_step
        self.lr_min_frac = lr_min_frac

        self.world_model = DreamerWM(cfg, rngs=nnx.Rngs(seed + 1))
        self.actor = Actor(cfg, rngs=nnx.Rngs(seed + 2))
        self.critic = Critic(cfg, rngs=nnx.Rngs(seed + 3))
        self.target_critic = nnx.clone(self.critic, arrays=True)
        self.horizon = horizon
        self.entropy_decay_steps = entropy_decay_steps
        self.entropy_decay_start_step = entropy_decay_start_step

        self.wm_optimizer = self._make_optimizer(self.world_model, wm_lr)
        # Backpropagating through imagined dynamics occasionally gives gradients orders of
        # magnitude above normal, which adaptive clipping alone lets through.
        self.actor_optimizer = self._make_optimizer(
            self.actor, actor_lr, optax.clip_by_global_norm(cfg.actor_max_grad_norm)
        )
        self.critic_optimizer = self._make_optimizer(self.critic, critic_lr)

        # Keep modules in eval() mode at rest so predict() and frozen calls in training
        # use running statistics (BatchNorm), and scan carries keep a fixed GraphDef.
        self.world_model.eval()
        self.actor.eval()
        self.critic.eval()
        self.target_critic.eval()

    def _make_optimizer(
        self,
        model: nnx.Module,
        lr: float,
        *clipping: optax.GradientTransformation,
    ) -> nnx.Optimizer[nnx.Module]:
        if self.lr_decay_steps > 0:
            decay_len = max(1, self.lr_decay_steps - self.lr_decay_start_step)
            cosine = optax.cosine_decay_schedule(
                init_value=lr, decay_steps=decay_len, alpha=self.lr_min_frac
            )
            lr_schedule: float | optax.Schedule = (
                optax.join_schedules(
                    [optax.constant_schedule(lr), cosine],
                    boundaries=[self.lr_decay_start_step],
                )
                if self.lr_decay_start_step > 0
                else cosine
            )
        else:
            lr_schedule = lr
        tx = optax.chain(
            *clipping,
            optax.adaptive_grad_clip(0.3),
            optax.adamw(lr_schedule, eps=1e-5),
        )
        return nnx.Optimizer(model, tx, wrt=nnx.Param)

    def _reset_actor_critic(self, actor_seed: int, critic_seed: int) -> None:
        fresh_actor = Actor(self.cfg, rngs=nnx.Rngs(actor_seed))
        fresh_actor.eval()
        nnx.update(self.actor, nnx.state(fresh_actor))
        nnx.update(
            self.actor_optimizer,
            nnx.state(
                self._make_optimizer(
                    self.actor,
                    self.actor_lr,
                    optax.clip_by_global_norm(self.cfg.actor_max_grad_norm),
                )
            ),
        )

        fresh_critic = Critic(self.cfg, rngs=nnx.Rngs(critic_seed))
        fresh_critic.eval()
        nnx.update(self.critic, nnx.state(fresh_critic))
        nnx.update(self.target_critic, nnx.state(self.critic))
        nnx.update(
            self.critic_optimizer,
            nnx.state(self._make_optimizer(self.critic, self.critic_lr)),
        )

    def reset_parameters(
        self,
        mode: ResetMode,
        key: Array,
        *,
        shrink_factor: float = 0.2,
    ) -> None:
        """Reset network and optimizer states in-place to preserve JIT GraphDefs."""
        wm_key, actor_key, critic_key = jax.random.split(key, 3)
        wm_seed = int(jax.random.bits(wm_key, dtype=jnp.uint32))
        actor_seed = int(jax.random.bits(actor_key, dtype=jnp.uint32))
        critic_seed = int(jax.random.bits(critic_key, dtype=jnp.uint32))

        if mode == "all":
            fresh_wm = DreamerWM(self.cfg, rngs=nnx.Rngs(wm_seed))
            fresh_wm.eval()
            nnx.update(self.world_model, nnx.state(fresh_wm))
            nnx.update(
                self.wm_optimizer,
                nnx.state(self._make_optimizer(self.world_model, self.wm_lr)),
            )
            self._reset_actor_critic(actor_seed, critic_seed)
        elif mode == "actor_critic":
            self._reset_actor_critic(actor_seed, critic_seed)
        elif mode == "wm_soft":
            if not (0.0 < shrink_factor <= 1.0):
                raise ValueError(
                    f"shrink_factor must be in (0, 1], got {shrink_factor}"
                )
            fresh_wm = DreamerWM(self.cfg, rngs=nnx.Rngs(wm_seed))
            fresh_wm.eval()
            old_params = nnx.state(self.world_model, nnx.Param)
            new_params = nnx.state(fresh_wm, nnx.Param)
            blended = jax.tree.map(
                lambda old, new: (
                    (1.0 - shrink_factor) * old + shrink_factor * new
                ).astype(old.dtype),
                old_params,
                new_params,
            )
            nnx.update(self.world_model, blended)
            nnx.update(
                self.wm_optimizer,
                nnx.state(self._make_optimizer(self.world_model, self.wm_lr)),
            )
        else:
            raise ValueError(f"Unknown reset mode: {mode!r}")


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
    deterministic_latent = deterministic and world_model.cfg.eval_deterministic_latent
    carry, _ = world_model.rssm.unroll(
        carry,
        (embedding[:, None], prev_action[:, None], is_first[:, None]),
        deterministic=deterministic_latent,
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


def _reduce_metrics(
    metrics: dict[str, Float[Array, " N"]],
) -> dict[str, Float[Array, ""]]:
    """Average each metric over N updates, plus the max of each gradient norm so that
    spikes aren't averaged away."""
    reduced = {name: values.mean() for name, values in metrics.items()}
    for name, values in metrics.items():
        if name.endswith("grad_norm"):
            reduced[f"{name}_max"] = values.max()
    return reduced


_wm_grad = nnx.value_and_grad(wm_objective, has_aux=True)
_actor_grad = nnx.value_and_grad(actor_objective, has_aux=True)
_critic_grad = nnx.value_and_grad(critic_objective)


def _run_train_step(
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
    learner.world_model.train()
    (wm_loss, (losses, states)), wm_grads = _wm_grad(
        learner.world_model, batch, initial_state
    )
    learner.world_model.eval()
    learner.wm_optimizer.update(learner.world_model, wm_grads)

    # Actor update via imagination rollouts (world_model & target_critic stay in eval()).
    # Sequences can span episode boundaries, so terminal states (cont == 0)
    # are masked out via start_cont rather than slicing off the final step.
    starts = replace(states, posterior=None)
    starts = jax.tree.map(lambda x: x.reshape((-1,) + x.shape[2:]), starts)
    start_cont = batch.cont.reshape(-1)

    learner.actor.train()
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
            learner.entropy_decay_steps,
            learner.entropy_decay_start_step,
        )
    )
    learner.actor.eval()
    learner.actor_optimizer.update(learner.actor, actor_grads)

    # Critic update and slow EMA update of the target critic
    learner.critic.train()
    critic_loss, critic_grads = _critic_grad(learner.critic, *critic_data)
    learner.critic.eval()
    learner.critic_optimizer.update(learner.critic, critic_grads)
    nnx.update(
        learner.target_critic,
        optax.incremental_update(
            nnx.state(learner.critic, nnx.Param),
            nnx.state(learner.target_critic, nnx.Param),
            0.02,
        ),
    )
    # Sync BatchNorm running stats (if any) from critic -> target_critic.
    critic_batch_stats = nnx.state(learner.critic, nnx.BatchStat)
    if jax.tree.leaves(critic_batch_stats):
        nnx.update(learner.target_critic, critic_batch_stats)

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
    return _run_train_step(learner, batch, initial_state, return_scale_state, key)


@nnx.jit(
    donate_argnums=(1,),
    static_argnames=("batch_size", "sequence_length", "num_updates"),
)
def _train_steps_on_device(
    learner: _Learner,
    replay_state: DeviceReplayState,
    return_scale_state: ReturnScaleState,
    key: Array,
    *,
    batch_size: int,
    sequence_length: int,
    num_updates: int,
) -> tuple[dict[str, Float[Array, ""]], DeviceReplayState, ReturnScaleState]:
    """Run ``num_updates`` fused sample -> update -> refresh iterations on-device."""
    step_keys = jax.random.split(key, num_updates)

    @nnx.scan(in_axes=(nnx.Carry, 0), out_axes=(nnx.Carry, 0))
    def _body(
        carry: tuple[_Learner, DeviceReplayState, ReturnScaleState],
        step_key: Array,
    ):
        learner_mod, buf_state, scale_state = carry
        sample_key, train_key = jax.random.split(step_key)
        sample = sample_from_state(buf_state, batch_size, sequence_length, sample_key)
        metrics, (hidden, latent), scale_state = _run_train_step(
            learner_mod,
            sample.batch,
            sample.initial_state,
            scale_state,
            train_key,
        )
        buf_state = refresh_state(
            buf_state, sample.env_indices, sample.positions, hidden, latent
        )
        return (learner_mod, buf_state, scale_state), metrics

    (_, replay_state, return_scale_state), metrics_seq = _body(
        (learner, replay_state, return_scale_state), step_keys
    )
    return _reduce_metrics(metrics_seq), replay_state, return_scale_state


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
        lr_decay_steps: int = 0,
        lr_decay_start_step: int = 0,
        lr_min_frac: float = 0.1,
        entropy_decay_steps: int = 0,
        entropy_decay_start_step: int = 0,
        replay_device: ReplayDevice = "device",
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
            self.config,
            seed,
            wm_lr,
            actor_lr,
            critic_lr,
            imagination_horizon,
            lr_decay_steps=lr_decay_steps,
            lr_decay_start_step=lr_decay_start_step,
            lr_min_frac=lr_min_frac,
            entropy_decay_steps=entropy_decay_steps,
            entropy_decay_start_step=entropy_decay_start_step,
        )
        self.replay: ReplayBuffer | DeviceReplayBuffer = (
            DeviceReplayBuffer(replay_capacity, sequence_length, seed + 4)
            if replay_device == "device"
            else ReplayBuffer(replay_capacity, sequence_length, seed + 4)
        )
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
        self._prev_action: Float[Array, "B A"]
        self._prev_reward: Float[Array, " B"]
        self._next_is_first: Bool[Array, " B"]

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
        lr_decay_steps: int = 0,
        lr_decay_start_step: int = 0,
        lr_min_frac: float = 0.1,
        entropy_decay_steps: int = 0,
        entropy_decay_start_step: int = 0,
        replay_device: ReplayDevice = "device",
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
            lr_decay_steps=lr_decay_steps,
            lr_decay_start_step=lr_decay_start_step,
            lr_min_frac=lr_min_frac,
            entropy_decay_steps=entropy_decay_steps,
            entropy_decay_start_step=entropy_decay_start_step,
            replay_device=replay_device,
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
        lr_decay_steps: int = 0,
        lr_decay_start_step: int = 0,
        lr_min_frac: float = 0.1,
        entropy_decay_steps: int = 0,
        entropy_decay_start_step: int = 0,
        replay_device: ReplayDevice = "device",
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
            lr_decay_steps=lr_decay_steps,
            lr_decay_start_step=lr_decay_start_step,
            lr_min_frac=lr_min_frac,
            entropy_decay_steps=entropy_decay_steps,
            entropy_decay_start_step=entropy_decay_start_step,
            replay_device=replay_device,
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

    def _observations_jax(
        self, obs: Observation
    ) -> Float[Array, "B ..."] | UInt8[Array, "B ..."]:
        arr = jnp.asarray(obs)
        # Keep uint8 images compact in replay; cast everything else to float32
        if arr.dtype != jnp.uint8:
            arr = arr.astype(jnp.float32)
        return arr.reshape((-1, *self.observation_shape))

    def _observations_np(
        self, obs: Observation
    ) -> Float[np.ndarray, "B ..."] | UInt8[np.ndarray, "B ..."]:
        arr = np.asarray(obs)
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
        self._prev_action = jnp.zeros((num_envs, cfg.action_dim), dtype=jnp.float32)
        self._prev_reward = jnp.zeros(num_envs, dtype=jnp.float32)
        self._next_is_first = jnp.ones(num_envs, dtype=jnp.bool_)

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
        observation = self._observations_jax(obs)
        if self._num_envs == 0:
            self._initialize(observation.shape[0])

        first = self._next_is_first
        if is_first is not None:
            first = first | jnp.broadcast_to(
                jnp.asarray(is_first, dtype=jnp.bool_), first.shape
            )

        # Snapshot pre-step context to pair with the transition in observe()
        self._pending = {
            "hidden": self._carry[0],
            "latent": self._carry[1],
            "prev_action": self._prev_action,
            "prev_reward": jnp.where(first, jnp.float32(0.0), self._prev_reward),
            "is_first": first,
        }

        self._carry, actions = _predict(
            self.world_model,
            self.actor,
            self._carry,
            observation,
            self._prev_action,
            first,
            self._next_key(),
            jnp.asarray(self.env_steps < self.learning_starts),
            deterministic=deterministic,
        )

        self._prev_action = actions
        self._next_is_first = jnp.zeros_like(first)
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
        assert self._pending is not None
        if isinstance(self.replay, DeviceReplayBuffer):
            obs_arr = self._observations_jax(obs)
            next_obs_arr = self._observations_jax(next_obs)
            actions_arr = jnp.atleast_2d(jnp.asarray(actions, dtype=jnp.float32))
            rewards_arr = jnp.broadcast_to(
                jnp.asarray(rewards, dtype=jnp.float32), (self._num_envs,)
            )
            terminated_arr = jnp.broadcast_to(
                jnp.asarray(terminated, dtype=jnp.bool_), (self._num_envs,)
            )
            truncated_arr = jnp.broadcast_to(
                jnp.asarray(truncated, dtype=jnp.bool_), (self._num_envs,)
            )
            self.replay.add(
                **self._pending,
                obs=obs_arr,
                action=actions_arr,
                next_obs=next_obs_arr,
                reward=rewards_arr,
                terminated=terminated_arr,
                truncated=truncated_arr,
                post_hidden=self._carry[0],
                post_latent=self._carry[1],
            )
            self._prev_action = actions_arr
            self._prev_reward = rewards_arr
            self._next_is_first = terminated_arr | truncated_arr
        else:
            obs_np = self._observations_np(obs)
            next_obs_np = self._observations_np(next_obs)
            actions_np = np.atleast_2d(np.asarray(actions, dtype=np.float32))
            rewards_np = np.broadcast_to(
                np.asarray(rewards, dtype=np.float32), (self._num_envs,)
            )
            terminated_np = np.broadcast_to(
                np.asarray(terminated, dtype=bool), (self._num_envs,)
            )
            truncated_np = np.broadcast_to(
                np.asarray(truncated, dtype=bool), (self._num_envs,)
            )
            self.replay.add(
                hidden=self._pending["hidden"],
                latent=self._pending["latent"],
                prev_action=np.asarray(self._pending["prev_action"], dtype=np.float32),
                prev_reward=np.asarray(self._pending["prev_reward"], dtype=np.float32),
                is_first=np.asarray(self._pending["is_first"], dtype=bool),
                obs=obs_np,
                action=actions_np,
                next_obs=next_obs_np,
                reward=rewards_np,
                terminated=terminated_np,
                truncated=truncated_np,
                post_hidden=self._carry[0],
                post_latent=self._carry[1],
            )
            self._prev_action = jnp.asarray(actions_np)
            self._prev_reward = jnp.asarray(rewards_np)
            self._next_is_first = jnp.asarray(terminated_np | truncated_np)

        self._pending = None
        self.env_steps += self._num_envs

    def reset(self, mask: ArrayLike | None = None) -> None:
        """Flag manually reset environments so their RSSM memory clears on the next ``predict()``."""
        if self._num_envs:
            mask_arr = jnp.broadcast_to(
                jnp.asarray(True if mask is None else mask, dtype=jnp.bool_),
                (self._num_envs,),
            )
            self._next_is_first = self._next_is_first | mask_arr
        self._pending = None

    def reset_parameters(
        self,
        mode: ResetMode,
        *,
        shrink_factor: float = 0.2,
    ) -> None:
        """Re-initialize agent parameters to mitigate primacy bias while keeping replay data.

        Modes:
        - ``"all"``: Hard-reset the world model, actor, critic, target critic, and their
          optimizers, reset return-scale stats, clear cached RSSM states in replay, and
          reset online rollout memory.
        - ``"actor_critic"``: Hard-reset only the actor, critic, target critic, their
          optimizers, and return-scale stats while keeping the world model fixed.
        - ``"wm_soft"``: Apply shrink-and-perturb
          (``(1 - shrink_factor) * old + shrink_factor * init``) to world-model parameters
          and reset the world-model optimizer, preserving the latent coordinate system.
        """
        self._learner.reset_parameters(
            mode, self._next_key(), shrink_factor=shrink_factor
        )
        if mode == "all":
            self._return_scale_state = ReturnScaleState.init()
            self.replay.clear_rssm_states()
            self.reset()
        elif mode == "actor_critic":
            self._return_scale_state = ReturnScaleState.init()

    @overload
    def train(
        self, num_updates: int = 1, *, sync_metrics: Literal[True] = True
    ) -> dict[str, float | int]: ...

    @overload
    def train(
        self, num_updates: int = 1, *, sync_metrics: Literal[False]
    ) -> dict[str, float | int | Array]: ...

    @overload
    def train(
        self, num_updates: int = 1, *, sync_metrics: bool
    ) -> dict[str, float | int | Array]: ...

    def train(
        self, num_updates: int = 1, *, sync_metrics: bool = True
    ) -> dict[str, float | int] | dict[str, float | int | Array]:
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
        performed updates, the max of each grad norm (``*/grad_norm_max``), plus
        ``updates``, ``replay_size``, ``env_steps``, and ``gradient_steps``.

        When ``sync_metrics=False`` with an on-device replay buffer, scalar
        metrics and ``replay_size`` remain as 0-D JAX arrays so callers can
        defer host synchronization until logging time.
        """
        result: dict[str, float | int | Array] = {}
        updates_done = 0

        if (
            num_updates > 0
            and self.env_steps >= self.learning_starts
            and self.replay.ready
        ):
            if isinstance(self.replay, DeviceReplayBuffer):
                assert self.replay.state is not None
                mean_metrics, self.replay.state, self._return_scale_state = (
                    _train_steps_on_device(
                        self._learner,
                        self.replay.state,
                        self._return_scale_state,
                        self._next_key(),
                        batch_size=self.batch_size,
                        sequence_length=self.replay.sequence_length,
                        num_updates=num_updates,
                    )
                )
                if sync_metrics:
                    host_metrics = jax.device_get(mean_metrics)
                    result = {name: float(val) for name, val in host_metrics.items()}
                else:
                    result = dict(mean_metrics)
                updates_done = num_updates
                self.gradient_steps += num_updates
            else:
                raw_history: list[dict[str, Float[Array, ""]]] = []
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
                    raw_history.append(metrics)
                    self.gradient_steps += 1
                updates_done = len(raw_history)
                averaged = _reduce_metrics({
                    name: jnp.stack([step[name] for step in raw_history])
                    for name in raw_history[0]
                })
                if sync_metrics:
                    host_metrics = jax.device_get(averaged)
                    result = {name: float(val) for name, val in host_metrics.items()}
                else:
                    result = dict(averaged)

        replay_size: int | Array
        if not sync_metrics and isinstance(self.replay, DeviceReplayBuffer):
            replay_size = (
                0 if self.replay.state is None else jnp.sum(self.replay.state.sizes)
            )
        else:
            replay_size = len(self.replay)

        result.update(
            updates=updates_done,
            replay_size=replay_size,
            env_steps=self.env_steps,
            gradient_steps=self.gradient_steps,
        )
        return result
