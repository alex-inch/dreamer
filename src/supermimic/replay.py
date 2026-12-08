"""Per-environment ring replay buffer for SuperMimic."""

import chex
import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Bool, Float, Int, Shaped


@chex.dataclass
class WMWindowBatch:
    """A batch of k-step replay windows for autoregressive world-model fitting (Eq. 1).

    For a window starting at logged state `s_0`:
      - `initial_state`: `s_0`, shape `(B, S)`
      - `actions`: executed (noisy) actions `a_0 .. a_{k-1}`, shape `(B, k, A)`
      - `next_states`: logged `s_1 .. s_k`, shape `(B, k, S)`
      - `rewards`: logged `r_1 .. r_k`, shape `(B, k)`
      - `terminated`: hard termination labels `d_1 .. d_k` in `{0, 1}`, shape `(B, k)`
      - `context`: per-episode sim context `xi`, shape `(B, C)` (use `(B, 0)` if unused)
      - `obs`: optional noise-free observations `o_bar_1 .. o_bar_k`, shape `(B, k, O)`
      - `valid`: optional mask in `{0, 1}` zeroing steps past an episode end, shape `(B, k)`
    """

    initial_state: Float[Array, "B S"]
    actions: Float[Array, "B K A"]
    next_states: Float[Array, "B K S"]
    rewards: Float[Array, "B K"]
    terminated: Float[Array, "B K"]
    context: Float[Array, "B C"]
    obs: Float[Array, "B K O"] | None = None
    valid: Float[Array, "B K"] | None = None


class ReplayBuffer:
    """Host-side per-environment ring buffer storing transitions `(s_t, a_t, s_{t+1}, r_{t+1}, d_{t+1}, xi)`.

    All environments step in lockstep (1 slot per transition, no inline terminal rows),
    so every stored `state` is a valid non-terminal imagination start and `cursor`/`size`
    are shared across environments.

    `sample_windows` draws contiguous k-step windows that never cross the ring wraparound
    seam, and masks out transitions strictly after an episode end (`terminated | truncated`)
    via `valid` so terminal transitions still supervise the model while post-reset jumps
    and new-episode contexts are ignored.
    """

    def __init__(self, capacity: int, window_length: int, seed: int = 0) -> None:
        self.capacity = capacity
        self.window_length = window_length
        self.rng = np.random.default_rng(seed)

        self.num_envs = 0
        self.time_capacity = 0
        self.cursor = 0
        self.size = 0
        self.data: dict[str, Shaped[np.ndarray, "Envs Capacity ..."]] = {}

    def __len__(self) -> int:
        return self.num_envs * self.size

    @property
    def ready(self) -> bool:
        """Whether the buffer contains at least one complete k-step window."""
        return self.size >= self.window_length

    def _allocate(self, sample_row: dict[str, Shaped[np.ndarray, "Envs ..."]]) -> None:
        self.num_envs = sample_row["state"].shape[0]
        self.time_capacity = self.capacity // self.num_envs
        if self.time_capacity < self.window_length:
            raise ValueError(
                f"Per-env capacity ({self.time_capacity}) is smaller than "
                f"window_length ({self.window_length})."
            )
        self.cursor = 0
        self.size = 0
        self.data = {
            name: np.empty(
                (self.num_envs, self.time_capacity, *value.shape[1:]),
                dtype=value.dtype,
            )
            for name, value in sample_row.items()
        }

    def add(
        self,
        *,
        state: Float[np.ndarray, "Envs S"],
        action: Float[np.ndarray, "Envs A"],
        next_state: Float[np.ndarray, "Envs S"],
        reward: Float[np.ndarray, " Envs"],
        terminated: Bool[np.ndarray, " Envs"],
        truncated: Bool[np.ndarray, " Envs"],
        context: Float[np.ndarray, "Envs C"] | None = None,
        next_obs: Float[np.ndarray, "Envs O"] | None = None,
    ) -> None:
        """Append one vectorized transition across all environments."""
        state_arr = np.asarray(state, dtype=np.float32)
        num_envs = state_arr.shape[0]
        ctx_arr = (
            np.zeros((num_envs, 0), dtype=np.float32)
            if context is None
            else np.asarray(context, dtype=np.float32)
        )
        terminated_arr = np.asarray(terminated, dtype=bool)
        truncated_arr = np.asarray(truncated, dtype=bool)

        row: dict[str, Shaped[np.ndarray, "Envs ..."]] = {
            "state": state_arr,
            "action": np.asarray(action, dtype=np.float32),
            "next_state": np.asarray(next_state, dtype=np.float32),
            "reward": np.asarray(reward, dtype=np.float32),
            "terminated": terminated_arr,
            "done": terminated_arr | truncated_arr,
            "context": ctx_arr,
        }
        if next_obs is not None:
            row["next_obs"] = np.asarray(next_obs, dtype=np.float32)

        if not self.data:
            self._allocate(row)

        for name, value in row.items():
            self.data[name][:, self.cursor] = value

        self.cursor = (self.cursor + 1) % self.time_capacity
        self.size = min(self.size + 1, self.time_capacity)

    def sample_windows(self, batch_size: int) -> WMWindowBatch:
        """Sample a batch of k-step windows for open-loop world-model fitting."""
        num_valid_starts = self.size - self.window_length + 1
        if num_valid_starts <= 0:
            raise ValueError("Replay buffer does not contain any complete windows yet.")

        env_indices = self.rng.integers(self.num_envs, size=batch_size)
        start_offsets = self.rng.integers(num_valid_starts, size=batch_size)
        oldest = self.cursor - self.size
        start_positions = (oldest + start_offsets) % self.time_capacity

        step_offsets = np.arange(self.window_length)
        positions = (start_positions[:, None] + step_offsets) % self.time_capacity

        first_idx = (env_indices, start_positions)
        seq_idx = (env_indices[:, None], positions)

        done = self.data["done"][seq_idx]
        valid = np.ones((batch_size, self.window_length), dtype=np.float32)
        if self.window_length > 1:
            valid[:, 1:] = np.cumprod(~done[:, :-1], axis=1)

        obs = (
            jnp.asarray(self.data["next_obs"][seq_idx])
            if "next_obs" in self.data
            else None
        )

        return WMWindowBatch(
            initial_state=jnp.asarray(self.data["state"][first_idx]),
            actions=jnp.asarray(self.data["action"][seq_idx]),
            next_states=jnp.asarray(self.data["next_state"][seq_idx]),
            rewards=jnp.asarray(self.data["reward"][seq_idx]),
            terminated=jnp.asarray(
                self.data["terminated"][seq_idx].astype(np.float32)
            ),
            context=jnp.asarray(self.data["context"][first_idx]),
            obs=obs,
            valid=jnp.asarray(valid),
        )

    def sample_starts(
        self, batch_size: int
    ) -> tuple[Float[Array, "B S"], Float[Array, "B C"]]:
        """Sample non-terminal `(s_0, xi)` seed states for imagination rollouts."""
        if self.size == 0:
            raise ValueError("Replay buffer is empty.")

        env_indices = self.rng.integers(self.num_envs, size=batch_size)
        offsets = self.rng.integers(self.size, size=batch_size)
        positions = ((self.cursor - self.size) + offsets) % self.time_capacity

        idx = (env_indices, positions)
        return (
            jnp.asarray(self.data["state"][idx]),
            jnp.asarray(self.data["context"][idx]),
        )


@chex.dataclass
class DeviceReplayState:
    """On-device lockstep ring buffer state for SuperMimic."""

    data: dict[str, Array]
    cursor: Int[Array, ""]
    size: Int[Array, ""]


@jax.jit(donate_argnums=(0,))
def _add_to_state(
    state: DeviceReplayState,
    row: dict[str, Array],
) -> DeviceReplayState:
    time_capacity = state.data["state"].shape[1]
    data = {
        name: buf.at[:, state.cursor].set(row[name])
        for name, buf in state.data.items()
    }
    cursor = (state.cursor + 1) % time_capacity
    size = jnp.minimum(state.size + 1, time_capacity)
    return DeviceReplayState(data=data, cursor=cursor, size=size)


def sample_windows_from_state(
    state: DeviceReplayState,
    batch_size: int,
    window_length: int,
    key: Array,
) -> WMWindowBatch:
    """Sample a batch of k-step open-loop windows on-device."""
    num_envs, time_capacity = state.data["state"].shape[:2]
    num_valid_starts = jnp.maximum(state.size - window_length + 1, 1)
    env_key, start_key = jax.random.split(key)

    env_indices = jax.random.randint(env_key, (batch_size,), 0, num_envs, dtype=jnp.int32)
    start_offsets = jax.random.randint(
        start_key, (batch_size,), 0, num_valid_starts, dtype=jnp.int32
    )
    oldest = state.cursor - state.size
    start_positions = (oldest + start_offsets) % time_capacity

    step_offsets = jnp.arange(window_length, dtype=jnp.int32)
    positions = (start_positions[:, None] + step_offsets) % time_capacity

    first_idx = (env_indices, start_positions)
    seq_idx = (env_indices[:, None], positions)

    done = state.data["done"][seq_idx]
    valid = jnp.ones((batch_size, window_length), dtype=jnp.float32)
    if window_length > 1:
        not_done = (~done[:, :-1]).astype(jnp.float32)
        valid = valid.at[:, 1:].set(jnp.cumprod(not_done, axis=1))

    obs = state.data["next_obs"][seq_idx] if "next_obs" in state.data else None

    return WMWindowBatch(
        initial_state=state.data["state"][first_idx],
        actions=state.data["action"][seq_idx],
        next_states=state.data["next_state"][seq_idx],
        rewards=state.data["reward"][seq_idx],
        terminated=state.data["terminated"][seq_idx].astype(jnp.float32),
        context=state.data["context"][first_idx],
        obs=obs,
        valid=valid,
    )


def sample_starts_from_state(
    state: DeviceReplayState,
    batch_size: int,
    key: Array,
) -> tuple[Float[Array, "B S"], Float[Array, "B C"]]:
    """Sample non-terminal ``(s_0, xi)`` seed states on-device."""
    num_envs, time_capacity = state.data["state"].shape[:2]
    env_key, offset_key = jax.random.split(key)

    env_indices = jax.random.randint(env_key, (batch_size,), 0, num_envs, dtype=jnp.int32)
    offsets = jax.random.randint(
        offset_key, (batch_size,), 0, jnp.maximum(state.size, 1), dtype=jnp.int32
    )
    positions = ((state.cursor - state.size) + offsets) % time_capacity
    idx = (env_indices, positions)
    return state.data["state"][idx], state.data["context"][idx]


_sample_windows_jit = jax.jit(
    sample_windows_from_state, static_argnames=("batch_size", "window_length")
)
_sample_starts_jit = jax.jit(sample_starts_from_state, static_argnames=("batch_size",))


class DeviceReplayBuffer:
    """On-device JAX lockstep ring buffer mirroring :class:`ReplayBuffer`."""

    def __init__(self, capacity: int, window_length: int, seed: int = 0) -> None:
        self.capacity = capacity
        self.window_length = window_length
        self._key = jax.random.key(seed)

        self.num_envs = 0
        self.time_capacity = 0
        self.size = 0
        self.state: DeviceReplayState | None = None

    @property
    def data(self) -> dict[str, Array]:
        return {} if self.state is None else self.state.data

    def __len__(self) -> int:
        return self.num_envs * self.size

    @property
    def ready(self) -> bool:
        return self.size >= self.window_length

    def _allocate(self, sample_row: dict[str, Array]) -> None:
        self.num_envs = sample_row["state"].shape[0]
        self.time_capacity = self.capacity // self.num_envs
        if self.time_capacity < self.window_length:
            raise ValueError(
                f"Per-env capacity ({self.time_capacity}) is smaller than "
                f"window_length ({self.window_length})."
            )
        self.size = 0
        self.state = DeviceReplayState(
            data={
                name: jnp.zeros(
                    (self.num_envs, self.time_capacity, *value.shape[1:]),
                    dtype=value.dtype,
                )
                for name, value in sample_row.items()
            },
            cursor=jnp.array(0, dtype=jnp.int32),
            size=jnp.array(0, dtype=jnp.int32),
        )

    def add(
        self,
        *,
        state: Float[Array | np.ndarray, "Envs S"],
        action: Float[Array | np.ndarray, "Envs A"],
        next_state: Float[Array | np.ndarray, "Envs S"],
        reward: Float[Array | np.ndarray, " Envs"],
        terminated: Bool[Array | np.ndarray, " Envs"],
        truncated: Bool[Array | np.ndarray, " Envs"],
        context: Float[Array | np.ndarray, "Envs C"] | None = None,
        next_obs: Float[Array | np.ndarray, "Envs O"] | None = None,
    ) -> None:
        state_arr = jnp.asarray(state, dtype=jnp.float32)
        num_envs = state_arr.shape[0]
        ctx_arr = (
            jnp.zeros((num_envs, 0), dtype=jnp.float32)
            if context is None
            else jnp.asarray(context, dtype=jnp.float32)
        )
        terminated_arr = jnp.asarray(terminated, dtype=jnp.bool_)
        truncated_arr = jnp.asarray(truncated, dtype=jnp.bool_)

        row: dict[str, Array] = {
            "state": state_arr,
            "action": jnp.asarray(action, dtype=jnp.float32),
            "next_state": jnp.asarray(next_state, dtype=jnp.float32),
            "reward": jnp.asarray(reward, dtype=jnp.float32),
            "terminated": terminated_arr,
            "done": terminated_arr | truncated_arr,
            "context": ctx_arr,
        }
        if next_obs is not None:
            row["next_obs"] = jnp.asarray(next_obs, dtype=jnp.float32)

        if self.state is None:
            self._allocate(row)
        assert self.state is not None
        self.state = _add_to_state(self.state, row)
        self.size = min(self.size + 1, self.time_capacity)

    def sample_windows(self, batch_size: int) -> WMWindowBatch:
        if not self.ready or self.state is None:
            raise ValueError("Replay buffer does not contain any complete windows yet.")
        self._key, key = jax.random.split(self._key)
        return _sample_windows_jit(self.state, batch_size, self.window_length, key)

    def sample_starts(
        self, batch_size: int
    ) -> tuple[Float[Array, "B S"], Float[Array, "B C"]]:
        if self.size == 0 or self.state is None:
            raise ValueError("Replay buffer is empty.")
        self._key, key = jax.random.split(self._key)
        return _sample_starts_jit(self.state, batch_size, key)
