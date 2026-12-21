from dataclasses import dataclass

import chex
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, Int, Shaped

from dreamer.wm import DreamerBatch
from dreamer.wm.rssm import RSSMCarry


@dataclass
class ReplaySample:
    """A sampled batch of sequences plus the buffer indices needed to refresh their RSSM states."""

    batch: DreamerBatch
    initial_state: RSSMCarry
    positions: Int[np.ndarray, "Batch Time"]
    env_indices: Int[np.ndarray, " Batch"]


class ReplayBuffer:
    """Host-side ring buffer storing per-environment step streams.

    Stores one observation step per slot in NumPy arrays of shape
    ``(num_envs, time_capacity, ...)`` with independent per-environment ring cursors so
    asynchronous episode endings can append their terminal/truncated final observation
    inline. Sampled sequences have length ``sequence_length``, can span episode
    boundaries (using ``is_first`` to reset the RSSM mid-sequence), and never cross a
    ring-buffer wraparound seam.
    """

    def __init__(self, capacity: int, sequence_length: int, seed: int = 0) -> None:
        self.capacity = capacity
        self.sequence_length = sequence_length
        self.rng = np.random.default_rng(seed)

        self.num_envs = 0
        self.time_capacity = 0
        self.cursors: Int[np.ndarray, " Envs"] = np.empty(0, dtype=int)
        self.sizes: Int[np.ndarray, " Envs"] = np.empty(0, dtype=int)
        self.data: dict[str, Shaped[np.ndarray, "Envs Capacity ..."]] = {}

    def __len__(self) -> int:
        return int(self.sizes.sum())

    def _valid_counts(self) -> Int[np.ndarray, " Envs"]:
        """Number of valid contiguous length-``sequence_length`` windows per env."""
        return np.maximum(0, self.sizes - self.sequence_length + 1)

    @property
    def ready(self) -> bool:
        """Whether the buffer contains at least one valid contiguous sequence."""
        return bool(self._valid_counts().sum() > 0)

    def _allocate(self, sample_row: dict[str, Shaped[np.ndarray, "Envs ..."]]) -> None:
        """Lazily allocate per-env ring buffers once we know env count, shapes, and dtypes."""
        self.num_envs = sample_row["obs"].shape[0]
        self.time_capacity = self.capacity // self.num_envs
        self.cursors = np.zeros(self.num_envs, dtype=int)
        self.sizes = np.zeros(self.num_envs, dtype=int)
        self.data = {
            name: np.empty(
                (self.num_envs, self.time_capacity, *value.shape[1:]),
                dtype=value.dtype,
            )
            for name, value in sample_row.items()
        }

    def _append(
        self,
        env_indices: Int[np.ndarray, " K"],
        step: dict[str, Shaped[np.ndarray, "K ..."]],
    ) -> None:
        """Write one step row for each env in ``env_indices`` and advance their cursors."""
        write_pos = self.cursors[env_indices]
        for name, value in step.items():
            self.data[name][env_indices, write_pos] = value
        self.cursors[env_indices] = (write_pos + 1) % self.time_capacity
        self.sizes[env_indices] = np.minimum(
            self.sizes[env_indices] + 1, self.time_capacity
        )

    def add(
        self,
        *,
        obs: Shaped[np.ndarray, "Envs ..."],
        action: Float[np.ndarray, "Envs Action"],
        next_obs: Shaped[np.ndarray, "Envs ..."],
        reward: Float[np.ndarray, " Envs"],
        terminated: Bool[np.ndarray, " Envs"],
        truncated: Bool[np.ndarray, " Envs"],
        hidden: Float[Array | np.ndarray, "Envs Hidden"],
        latent: Float[Array | np.ndarray, "Envs Latent"],
        post_hidden: Float[Array | np.ndarray, "Envs Hidden"],
        post_latent: Float[Array | np.ndarray, "Envs Latent"],
        prev_action: Float[np.ndarray, "Envs Action"],
        prev_reward: Float[np.ndarray, " Envs"],
        is_first: Bool[np.ndarray, " Envs"],
    ) -> None:
        """Append one vectorised transition to the per-env step streams.

        Every environment writes its pre-step observation; environments that terminated or
        truncated additionally write their post-step ``next_obs`` so terminal rewards and
        ``cont = 0`` flags live inline right before the next episode's ``is_first`` step.
        """
        obs_arr = np.asarray(obs)
        is_first_arr = np.asarray(is_first, dtype=bool)
        prev_action_arr = np.where(
            is_first_arr[:, None],
            np.float32(0.0),
            np.asarray(prev_action, dtype=np.float32),
        )
        step = {
            "obs": obs_arr,
            "prev_action": prev_action_arr,
            "reward": np.asarray(prev_reward, dtype=np.float32),
            "cont": np.ones(obs_arr.shape[0], dtype=np.float32),
            "is_first": is_first_arr,
            "hidden": np.asarray(hidden),
            "latent": np.asarray(latent),
        }

        if not self.data:
            self._allocate(step)

        all_envs = np.arange(self.num_envs)
        self._append(all_envs, step)

        terminated_arr = np.asarray(terminated, dtype=bool)
        truncated_arr = np.asarray(truncated, dtype=bool)
        done = np.flatnonzero(terminated_arr | truncated_arr)
        if done.size > 0:
            end_step = {
                "obs": np.asarray(next_obs)[done],
                "prev_action": np.asarray(action, dtype=np.float32)[done],
                "reward": np.asarray(reward, dtype=np.float32)[done],
                "cont": (~terminated_arr[done]).astype(np.float32),
                "is_first": np.zeros(done.size, dtype=bool),
                "hidden": np.asarray(post_hidden)[done],
                "latent": np.asarray(post_latent)[done],
            }
            self._append(done, end_step)

    def _sample_window_starts(
        self, batch_size: int
    ) -> tuple[Int[np.ndarray, " Batch"], Int[np.ndarray, " Batch"]]:
        """Sample ``(env_index, ring_start_pos)`` uniformly across all valid windows."""
        valid_counts = self._valid_counts()
        total_valid = int(valid_counts.sum())
        if total_valid == 0:
            raise ValueError("Replay buffer does not contain any complete sequences yet.")

        # Map a uniform index in [0, total_valid) onto (env, start_offset) pairs.
        # Using side="right" skips any environment that currently has 0 valid windows.
        cumulative_counts = np.cumsum(valid_counts)
        flat_indices = self.rng.integers(total_valid, size=batch_size)
        env_indices = np.searchsorted(cumulative_counts, flat_indices, side="right")

        # Subtract the starting flat index of each chosen env to get its local offset
        # in chronological order (0 = oldest valid step in that env's ring buffer).
        env_bases = np.concatenate((np.zeros(1, dtype=int), cumulative_counts[:-1]))
        start_offsets = flat_indices - env_bases[env_indices]

        oldest_positions = self.cursors[env_indices] - self.sizes[env_indices]
        start_positions = (oldest_positions + start_offsets) % self.time_capacity
        return env_indices, start_positions

    def sample(self, batch_size: int) -> ReplaySample:
        """Sample a batch of contiguous step sequences of length ``sequence_length``."""
        env_indices, start_positions = self._sample_window_starts(batch_size)

        # Unwrap each window forward from its ring start position without crossing the
        # ring seam (guaranteed because start_offset <= size - sequence_length).
        step_offsets = np.arange(self.sequence_length)
        positions = (start_positions[:, None] + step_offsets) % self.time_capacity

        seq_idx = (env_indices[:, None], positions)
        first_idx = (env_indices, start_positions)

        batch = DreamerBatch(
            observation=jnp.asarray(self.data["obs"][seq_idx]),
            prev_action=jnp.asarray(self.data["prev_action"][seq_idx]),
            reward=jnp.asarray(self.data["reward"][seq_idx]),
            cont=jnp.asarray(self.data["cont"][seq_idx]),
            is_first=jnp.asarray(self.data["is_first"][seq_idx]),
        )
        initial_state = (
            jnp.asarray(self.data["hidden"][first_idx]),
            jnp.asarray(self.data["latent"][first_idx]),
        )
        return ReplaySample(
            batch=batch,
            initial_state=initial_state,
            positions=positions,
            env_indices=env_indices,
        )

    def refresh(
        self,
        sample: ReplaySample,
        hidden: Float[Array | np.ndarray, "Batch Time Hidden"],
        latent: Float[Array | np.ndarray, "Batch Time Latent"],
    ) -> None:
        """Write updated RSSM states back into replay so future samples warm-start cleanly.

        The world model unrolls over ``T = sequence_length`` steps, where the output at
        step ``t`` is the RSSM state entering step ``t + 1``. So outputs ``0 .. T - 2``
        (i.e. ``[:, :-1]``) correspond to the cached initial states for
        ``sample.positions[:, 1:]``.
        """
        target_idx = (sample.env_indices[:, None], sample.positions[:, 1:])
        self.data["hidden"][target_idx] = np.asarray(hidden)[:, :-1]
        self.data["latent"][target_idx] = np.asarray(latent)[:, :-1]

    def clear_rssm_states(self) -> None:
        """Zero cached RSSM hidden and latent states (e.g. after a world-model reset)."""
        if self.data:
            self.data["hidden"].fill(0)
            self.data["latent"].fill(0)


@chex.dataclass
class DeviceReplayState:
    """On-device ring buffer state (PyTree-compatible for donated JIT updates)."""

    data: dict[str, Array]
    cursors: Int[Array, " Envs"]
    sizes: Int[Array, " Envs"]


@chex.dataclass
class DeviceReplaySample:
    """A sampled batch of sequences plus on-device indices for refreshing RSSM states."""

    batch: DreamerBatch
    initial_state: RSSMCarry
    positions: Int[Array, "Batch Time"]
    env_indices: Int[Array, " Batch"]


def _write_rows(
    data: dict[str, Array],
    cursors: Int[Array, " Envs"],
    rows: dict[str, Array],
    mask: Bool[Array, " Envs"] | None = None,
) -> dict[str, Array]:
    env_idx = jnp.arange(cursors.shape[0], dtype=jnp.int32)
    updated: dict[str, Array] = {}
    for name, buf in data.items():
        val = rows[name]
        if mask is not None:
            broadcast_mask = mask.reshape((mask.shape[0],) + (1,) * (val.ndim - 1))
            val = jnp.where(broadcast_mask, val, buf[env_idx, cursors])
        updated[name] = buf.at[env_idx, cursors].set(val)
    return updated


@jax.jit(donate_argnums=(0,))
def _add_to_state(
    state: DeviceReplayState,
    obs: Shaped[Array, "Envs ..."],
    action: Float[Array, "Envs Action"],
    next_obs: Shaped[Array, "Envs ..."],
    reward: Float[Array, " Envs"],
    terminated: Bool[Array, " Envs"],
    truncated: Bool[Array, " Envs"],
    hidden: Float[Array, "Envs Hidden"],
    latent: Float[Array, "Envs Latent"],
    post_hidden: Float[Array, "Envs Hidden"],
    post_latent: Float[Array, "Envs Latent"],
    prev_action: Float[Array, "Envs Action"],
    prev_reward: Float[Array, " Envs"],
    is_first: Bool[Array, " Envs"],
) -> DeviceReplayState:
    num_envs = obs.shape[0]
    time_capacity = state.data["obs"].shape[1]
    is_first_b = is_first.astype(jnp.bool_)
    terminated_b = terminated.astype(jnp.bool_)
    truncated_b = truncated.astype(jnp.bool_)
    done = terminated_b | truncated_b

    step: dict[str, Array] = {
        "obs": obs,
        "prev_action": jnp.where(
            is_first_b[:, None],
            jnp.float32(0.0),
            prev_action.astype(jnp.float32),
        ),
        "reward": prev_reward.astype(jnp.float32),
        "cont": jnp.ones(num_envs, dtype=jnp.float32),
        "is_first": is_first_b,
        "hidden": hidden.astype(state.data["hidden"].dtype),
        "latent": latent.astype(state.data["latent"].dtype),
    }
    end_step: dict[str, Array] = {
        "obs": next_obs.astype(obs.dtype),
        "prev_action": action.astype(jnp.float32),
        "reward": reward.astype(jnp.float32),
        "cont": (~terminated_b).astype(jnp.float32),
        "is_first": jnp.zeros(num_envs, dtype=jnp.bool_),
        "hidden": post_hidden.astype(state.data["hidden"].dtype),
        "latent": post_latent.astype(state.data["latent"].dtype),
    }

    # Pass 1: append every environment's pre-step observation.
    data = _write_rows(state.data, state.cursors, step)
    cursors = (state.cursors + 1) % time_capacity
    sizes = jnp.minimum(state.sizes + 1, time_capacity)

    # Pass 2: append inline episode-end observations for done environments
    # (fixed-shape masked write avoids dynamic slicing & preserves full-ring slots).
    data = _write_rows(data, cursors, end_step, mask=done)
    done_inc = done.astype(jnp.int32)
    cursors = (cursors + done_inc) % time_capacity
    sizes = jnp.minimum(sizes + done_inc, time_capacity)
    return DeviceReplayState(data=data, cursors=cursors, sizes=sizes)


def sample_from_state(
    state: DeviceReplayState,
    batch_size: int,
    sequence_length: int,
    key: Array,
) -> DeviceReplaySample:
    """Sample a batch of contiguous length-``sequence_length`` windows on-device."""
    time_capacity = state.data["obs"].shape[1]
    valid_counts = jnp.maximum(0, state.sizes - sequence_length + 1)
    cumulative_counts = jnp.cumsum(valid_counts)
    total_valid = jnp.maximum(cumulative_counts[-1], 1)

    flat_indices = jax.random.randint(
        key, (batch_size,), 0, total_valid, dtype=jnp.int32
    )
    env_indices = jnp.searchsorted(cumulative_counts, flat_indices, side="right")
    env_bases = jnp.concatenate(
        (jnp.zeros(1, dtype=jnp.int32), cumulative_counts[:-1])
    )
    start_offsets = flat_indices - env_bases[env_indices]

    oldest_positions = state.cursors[env_indices] - state.sizes[env_indices]
    start_positions = (oldest_positions + start_offsets) % time_capacity

    step_offsets = jnp.arange(sequence_length, dtype=jnp.int32)
    positions = (start_positions[:, None] + step_offsets) % time_capacity

    seq_idx = (env_indices[:, None], positions)
    first_idx = (env_indices, start_positions)

    batch = DreamerBatch(
        observation=state.data["obs"][seq_idx],
        prev_action=state.data["prev_action"][seq_idx],
        reward=state.data["reward"][seq_idx],
        cont=state.data["cont"][seq_idx],
        is_first=state.data["is_first"][seq_idx],
    )
    initial_state = (
        state.data["hidden"][first_idx],
        state.data["latent"][first_idx],
    )
    return DeviceReplaySample(
        batch=batch,
        initial_state=initial_state,
        positions=positions,
        env_indices=env_indices,
    )


def refresh_state(
    state: DeviceReplayState,
    env_indices: Int[Array, " Batch"],
    positions: Int[Array, "Batch Time"],
    hidden: Float[Array, "Batch Time Hidden"],
    latent: Float[Array, "Batch Time Latent"],
) -> DeviceReplayState:
    """Write updated RSSM states back into replay for ``positions[:, 1:]``."""
    target_idx = (env_indices[:, None], positions[:, 1:])
    data = {
        **state.data,
        "hidden": state.data["hidden"]
        .at[target_idx]
        .set(hidden[:, :-1].astype(state.data["hidden"].dtype)),
        "latent": state.data["latent"]
        .at[target_idx]
        .set(latent[:, :-1].astype(state.data["latent"].dtype)),
    }
    return DeviceReplayState(data=data, cursors=state.cursors, sizes=state.sizes)


_sample_from_state_jit = jax.jit(
    sample_from_state, static_argnames=("batch_size", "sequence_length")
)
_refresh_state_jit = jax.jit(refresh_state, donate_argnums=(0,))


@jax.jit(donate_argnums=(0,))
def _clear_rssm_states_jit(state: DeviceReplayState) -> DeviceReplayState:
    data = {
        **state.data,
        "hidden": jnp.zeros_like(state.data["hidden"]),
        "latent": jnp.zeros_like(state.data["latent"]),
    }
    return DeviceReplayState(data=data, cursors=state.cursors, sizes=state.sizes)


class DeviceReplayBuffer:
    """On-device JAX ring buffer mirroring :class:`ReplayBuffer` for GPU-resident loops.

    Keeps all storage in JAX arrays on the active device and mutates them in place via
    donated JIT buffers so ``add()``, ``sample()``, and ``refresh()`` avoid CPU copies.
    """

    def __init__(self, capacity: int, sequence_length: int, seed: int = 0) -> None:
        self.capacity = capacity
        self.sequence_length = sequence_length
        self._key = jax.random.key(seed)

        self.num_envs = 0
        self.time_capacity = 0
        self.state: DeviceReplayState | None = None
        self._add_calls = 0
        self._ready = False

    @property
    def data(self) -> dict[str, Array]:
        return {} if self.state is None else self.state.data

    def __len__(self) -> int:
        if self.state is None:
            return 0
        return int(jnp.sum(self.state.sizes))

    @property
    def ready(self) -> bool:
        if self._ready:
            return True
        if self.state is None:
            return False
        if (
            self._add_calls >= self.sequence_length
            or int(jnp.max(self.state.sizes)) >= self.sequence_length
        ):
            self._ready = True
        return self._ready

    def _allocate(
        self,
        *,
        obs: Array,
        action: Array,
        hidden: Array,
        latent: Array,
    ) -> None:
        self.num_envs = obs.shape[0]
        self.time_capacity = self.capacity // self.num_envs
        if self.time_capacity < self.sequence_length:
            raise ValueError(
                f"Per-env capacity ({self.time_capacity}) is smaller than "
                f"sequence_length ({self.sequence_length})."
            )
        specs: dict[str, tuple[tuple[int, ...], jnp.dtype]] = {
            "obs": (obs.shape[1:], obs.dtype),
            "prev_action": (action.shape[1:], jnp.dtype(jnp.float32)),
            "reward": ((), jnp.dtype(jnp.float32)),
            "cont": ((), jnp.dtype(jnp.float32)),
            "is_first": ((), jnp.dtype(jnp.bool_)),
            "hidden": (hidden.shape[1:], hidden.dtype),
            "latent": (latent.shape[1:], latent.dtype),
        }
        self.state = DeviceReplayState(
            data={
                name: jnp.zeros(
                    (self.num_envs, self.time_capacity, *shape),
                    dtype=dtype,
                )
                for name, (shape, dtype) in specs.items()
            },
            cursors=jnp.zeros(self.num_envs, dtype=jnp.int32),
            sizes=jnp.zeros(self.num_envs, dtype=jnp.int32),
        )

    def add(
        self,
        *,
        obs: Shaped[Array | np.ndarray, "Envs ..."],
        action: Float[Array | np.ndarray, "Envs Action"],
        next_obs: Shaped[Array | np.ndarray, "Envs ..."],
        reward: Float[Array | np.ndarray, " Envs"],
        terminated: Bool[Array | np.ndarray, " Envs"],
        truncated: Bool[Array | np.ndarray, " Envs"],
        hidden: Float[Array | np.ndarray, "Envs Hidden"],
        latent: Float[Array | np.ndarray, "Envs Latent"],
        post_hidden: Float[Array | np.ndarray, "Envs Hidden"],
        post_latent: Float[Array | np.ndarray, "Envs Latent"],
        prev_action: Float[Array | np.ndarray, "Envs Action"],
        prev_reward: Float[Array | np.ndarray, " Envs"],
        is_first: Bool[Array | np.ndarray, " Envs"],
    ) -> None:
        obs_arr = jnp.asarray(obs)
        action_arr = jnp.asarray(action, dtype=jnp.float32)
        hidden_arr = jnp.asarray(hidden)
        latent_arr = jnp.asarray(latent)
        if self.state is None:
            self._allocate(
                obs=obs_arr,
                action=action_arr,
                hidden=hidden_arr,
                latent=latent_arr,
            )
        assert self.state is not None
        self.state = _add_to_state(
            self.state,
            obs_arr,
            action_arr,
            jnp.asarray(next_obs, dtype=obs_arr.dtype),
            jnp.asarray(reward, dtype=jnp.float32),
            jnp.asarray(terminated, dtype=jnp.bool_),
            jnp.asarray(truncated, dtype=jnp.bool_),
            hidden_arr,
            latent_arr,
            jnp.asarray(post_hidden),
            jnp.asarray(post_latent),
            jnp.asarray(prev_action, dtype=jnp.float32),
            jnp.asarray(prev_reward, dtype=jnp.float32),
            jnp.asarray(is_first, dtype=jnp.bool_),
        )
        self._add_calls += 1

    def sample(self, batch_size: int) -> DeviceReplaySample:
        if not self.ready or self.state is None:
            raise ValueError("Replay buffer does not contain any complete sequences yet.")
        self._key, key = jax.random.split(self._key)
        return _sample_from_state_jit(
            self.state, batch_size, self.sequence_length, key
        )

    def refresh(
        self,
        sample: DeviceReplaySample,
        hidden: Float[Array | np.ndarray, "Batch Time Hidden"],
        latent: Float[Array | np.ndarray, "Batch Time Latent"],
    ) -> None:
        assert self.state is not None
        self.state = _refresh_state_jit(
            self.state,
            sample.env_indices,
            sample.positions,
            jnp.asarray(hidden),
            jnp.asarray(latent),
        )

    def clear_rssm_states(self) -> None:
        """Zero cached RSSM hidden and latent states (e.g. after a world-model reset)."""
        if self.state is not None:
            self.state = _clear_rssm_states_jit(self.state)
