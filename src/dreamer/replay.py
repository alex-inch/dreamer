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


def _prepend_first_step(
    first: Shaped[np.ndarray, "Batch ..."],
    rest: Shaped[np.ndarray, "Batch Time ..."],
) -> Array:
    """Concatenate the initial step onto a sequence of length T to form a length T+1 JAX array."""
    return jnp.asarray(np.concatenate([first[:, None], rest], axis=1))


class ReplayBuffer:
    """Host-side ring buffer storing per-environment transition streams.

    Stores transitions in NumPy arrays of shape ``(time_capacity, num_envs, ...)`` so large
    buffers don't sit on GPU/MPS memory. Sampled sequences are contiguous within a single
    episode (never crossing a reset) and include the cached RSSM state at the start of the
    sequence so training can warm-start mid-episode.
    """

    def __init__(self, capacity: int, sequence_length: int, seed: int = 0) -> None:
        self.capacity = capacity
        self.sequence_length = sequence_length
        self.rng = np.random.default_rng(seed)

        self.num_envs = 0
        self.time_capacity = 0
        self.cursor = 0
        self.size = 0
        self.data: dict[str, Shaped[np.ndarray, "Capacity Envs ..."]] = {}

        # Cached (ring_idx, env_idx) pairs for all valid contiguous windows.
        # Invalidated whenever new transitions are written.
        self._valid_starts_cache: (
            tuple[Int[np.ndarray, " N"], Int[np.ndarray, " N"]] | None
        ) = None

    def __len__(self) -> int:
        return self.size * self.num_envs

    @property
    def ready(self) -> bool:
        """Whether the buffer contains at least one valid contiguous sequence."""
        start_times, _ = self._valid_starts()
        return start_times.size > 0

    def _allocate(self, sample_row: dict[str, Shaped[np.ndarray, "Envs ..."]]) -> None:
        """Lazily allocate ring-buffer arrays once we know the env count, shapes, and dtypes."""
        self.num_envs = sample_row["obs"].shape[0]
        self.time_capacity = self.capacity // self.num_envs
        self.data = {
            name: np.empty((self.time_capacity, *value.shape), dtype=value.dtype)
            for name, value in sample_row.items()
        }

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
        prev_action: Float[np.ndarray, "Envs Action"],
        prev_reward: Float[np.ndarray, " Envs"],
        prev_cont: Float[np.ndarray, " Envs"],
        is_first: Bool[np.ndarray, " Envs"],
    ) -> None:
        """Append one vectorised environment step to the ring buffer."""
        step = {
            "obs": np.asarray(obs),
            "action": np.asarray(action),
            "next_obs": np.asarray(next_obs),
            "reward": np.asarray(reward),
            "terminated": np.asarray(terminated),
            "truncated": np.asarray(truncated),
            "hidden": np.asarray(hidden),
            "latent": np.asarray(latent),
            "prev_action": np.asarray(prev_action),
            "prev_reward": np.asarray(prev_reward),
            "prev_cont": np.asarray(prev_cont),
            "is_first": np.asarray(is_first),
        }

        if not self.data:
            self._allocate(step)

        for name, value in step.items():
            self.data[name][self.cursor] = value

        self.cursor = (self.cursor + 1) % self.time_capacity
        self.size = min(self.size + 1, self.time_capacity)
        self._valid_starts_cache = None

    def _valid_starts(self) -> tuple[Int[np.ndarray, " N"], Int[np.ndarray, " N"]]:
        """Return all (ring_index, env_index) starts whose sequence stays within one episode."""
        if self._valid_starts_cache is not None:
            return self._valid_starts_cache

        seq_len = self.sequence_length
        if self.size < seq_len:
            return np.empty(0, dtype=int), np.empty(0, dtype=int)

        # Unwrap the ring buffer into chronological order (oldest -> newest).
        oldest = self.cursor - self.size
        chronological_idx = (oldest + np.arange(self.size)) % self.time_capacity

        # An episode boundary sits between step t and t+1 if step t ended the episode
        # OR step t+1 was flagged as a manual reset via is_first.
        episode_ended = (
            self.data["terminated"][chronological_idx]
            | self.data["truncated"][chronological_idx]
        )
        starts_new_episode = self.data["is_first"][chronological_idx[1:]]
        boundary_after_step = episode_ended[:-1] | starts_new_episode

        # Assign a monotonic episode ID to each timestep per env. A window of length
        # `seq_len` is valid iff its first and last steps share the same episode ID.
        episode_id = np.concatenate(
            [
                np.zeros((1, self.num_envs), dtype=int),
                np.cumsum(boundary_after_step, axis=0),
            ],
            axis=0,
        )
        window_stays_in_episode = (
            episode_id[seq_len - 1 :] == episode_id[: self.size - seq_len + 1]
        )
        start_offsets, env_indices = np.nonzero(window_stays_in_episode)

        self._valid_starts_cache = chronological_idx[start_offsets], env_indices
        return self._valid_starts_cache

    def sample(self, batch_size: int) -> ReplaySample:
        """Sample a batch of contiguous sequences of length ``sequence_length + 1``."""
        valid_starts, valid_envs = self._valid_starts()
        chosen = self.rng.integers(valid_starts.size, size=batch_size)

        start_positions = valid_starts[chosen]
        env_indices = valid_envs[chosen]
        positions = (
            start_positions[:, None] + np.arange(self.sequence_length)
        ) % self.time_capacity

        # Each sequence of L transitions spans L+1 observations:
        #   step 0:     obs[0], prev_action[0], prev_reward[0], prev_cont[0], is_first[0]
        #   steps 1..L: next_obs[0..L-1], action[0..L-1], reward[0..L-1], ~terminated[0..L-1], False
        first_idx = (start_positions, env_indices)
        seq_idx = (positions, env_indices[:, None])

        observation = _prepend_first_step(
            self.data["obs"][first_idx],
            self.data["next_obs"][seq_idx],
        )
        prev_action = _prepend_first_step(
            self.data["prev_action"][first_idx],
            self.data["action"][seq_idx],
        )
        reward = _prepend_first_step(
            self.data["prev_reward"][first_idx],
            self.data["reward"][seq_idx],
        )
        cont = _prepend_first_step(
            self.data["prev_cont"][first_idx],
            (~self.data["terminated"][seq_idx]).astype(np.float32),
        )
        is_first = _prepend_first_step(
            self.data["is_first"][first_idx],
            np.zeros((batch_size, self.sequence_length), dtype=bool),
        )

        batch = DreamerBatch(
            observation=observation,
            prev_action=prev_action,
            reward=reward,
            cont=cont,
            is_first=is_first,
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

        The world model unrolls over ``L + 1`` steps, where the output at step ``t`` is the
        RSSM state entering step ``t + 1``. So outputs ``0 .. L - 2`` (i.e. ``[:, :-2]``)
        correspond to the cached initial states for ``sample.positions[:, 1:]``.
        """
        target_idx = (sample.positions[:, 1:], sample.env_indices[:, None])
        self.data["hidden"][target_idx] = np.asarray(hidden)[:, :-2]
        self.data["latent"][target_idx] = np.asarray(latent)[:, :-2]
