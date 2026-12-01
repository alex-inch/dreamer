from dataclasses import dataclass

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
