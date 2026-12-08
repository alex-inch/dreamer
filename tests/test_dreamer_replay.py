import numpy as np
import pytest

from dreamer.replay import (
    DeviceReplayBuffer,
    DeviceReplaySample,
    ReplayBuffer,
    ReplaySample,
)


@pytest.mark.parametrize("buffer_cls", [ReplayBuffer, DeviceReplayBuffer])
def test_replay_cross_episode_alignment_and_wraparound(
    buffer_cls: type[ReplayBuffer] | type[DeviceReplayBuffer],
) -> None:
    """Sequences cross episode boundaries via is_first and respect per-env ring seams."""
    buffer = buffer_cls(capacity=16, sequence_length=4, seed=3)

    # Env 0 terminates every 2 transitions (3 stored steps per episode).
    # Env 1 truncates every 3 transitions (4 stored steps per episode).
    obs = np.array([[0.0], [100.0]], dtype=np.float32)
    prev_action = np.zeros((2, 1), dtype=np.float32)
    prev_reward = np.zeros(2, dtype=np.float32)
    is_first = np.array([True, True])

    for step in range(10):
        action = np.full((2, 1), float(step + 1), dtype=np.float32)
        next_obs = obs + 1.0
        reward = next_obs[:, 0] * 0.1
        terminated = np.array([step % 2 == 1, False])
        truncated = np.array([False, step % 3 == 2])
        pre_hidden = np.full((2, 3), float(step), dtype=np.float32)
        post_hidden = np.full((2, 3), float(step) + 0.5, dtype=np.float32)

        buffer.add(
            obs=obs,
            action=action,
            next_obs=next_obs,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            hidden=pre_hidden,
            latent=np.zeros((2, 2), dtype=np.float32),
            post_hidden=post_hidden,
            post_latent=np.zeros((2, 2), dtype=np.float32),
            prev_action=prev_action,
            prev_reward=prev_reward,
            is_first=is_first,
        )

        done = terminated | truncated
        obs = next_obs.copy()
        obs[done] += 10.0
        prev_action = action.copy()
        prev_reward = np.where(done, np.float32(0.0), reward)
        is_first = done

    sample = buffer.sample(200)
    batch = sample.batch
    obs_seq = np.asarray(batch.observation)[..., 0]
    reward_seq = np.asarray(batch.reward)
    cont_seq = np.asarray(batch.cont)
    first_seq = np.asarray(batch.is_first)
    action_seq = np.asarray(batch.prev_action)[..., 0]

    assert len(buffer) == 16
    assert batch.observation.shape == (200, 4, 1)

    # Terminal states (cont == 0) appear mid-sequence as well as at the end, and only for env 0.
    assert np.any(cont_seq[:, :-1] == 0)
    assert np.any(cont_seq[:, -1] == 0)
    np.testing.assert_array_equal(cont_seq[np.asarray(sample.env_indices) == 1], 1.0)

    # Every non-reset transition advances obs by +1 and aligns reward with obs * 0.1.
    continuing_step = ~first_seq[:, 1:]
    obs_deltas = np.diff(obs_seq, axis=1)
    np.testing.assert_allclose(obs_deltas[continuing_step], 1.0)
    np.testing.assert_allclose(
        reward_seq[:, 1:][continuing_step],
        obs_seq[:, 1:][continuing_step] * 0.1,
    )

    # Every is_first step resets reward and prev_action to 0 and has cont == 1.
    assert np.any(first_seq[:, 1:])
    np.testing.assert_array_equal(reward_seq[first_seq], 0.0)
    np.testing.assert_array_equal(action_seq[first_seq], 0.0)
    np.testing.assert_array_equal(cont_seq[first_seq], 1.0)

    # Every terminal step in the interior of a window is immediately followed by is_first.
    terminal_interior = cont_seq[:, :-1] == 0
    assert np.all(first_seq[:, 1:][terminal_interior])

    # Because obs strictly increases chronologically in each env, no window crosses the ring seam.
    assert np.all(obs_deltas > 0.0)


@pytest.mark.parametrize("buffer_cls", [ReplayBuffer, DeviceReplayBuffer])
def test_replay_samples_short_episodes_and_refreshes_states(
    buffer_cls: type[ReplayBuffer] | type[DeviceReplayBuffer],
) -> None:
    """Episodes shorter than sequence_length are sampled and refresh aligns with positions[:, 1:]."""
    buffer = buffer_cls(capacity=16, sequence_length=4, seed=7)

    # Single-step episodes (1 transition -> 2 stored steps each), all shorter than sequence_length=4.
    for ep in range(4):
        obs = np.array([[float(ep * 10)]], dtype=np.float32)
        next_obs = np.array([[float(ep * 10 + 1)]], dtype=np.float32)
        buffer.add(
            obs=obs,
            action=np.array([[1.0]], dtype=np.float32),
            next_obs=next_obs,
            reward=np.array([5.0], dtype=np.float32),
            terminated=np.array([True]),
            truncated=np.array([False]),
            hidden=np.zeros((1, 3), dtype=np.float32),
            latent=np.zeros((1, 2), dtype=np.float32),
            post_hidden=np.ones((1, 3), dtype=np.float32),
            post_latent=np.ones((1, 2), dtype=np.float32),
            prev_action=np.zeros((1, 1), dtype=np.float32),
            prev_reward=np.zeros(1, dtype=np.float32),
            is_first=np.array([True]),
        )

    assert buffer.ready
    assert len(buffer) == 8

    sample = buffer.sample(3)
    assert sample.batch.observation.shape == (3, 4, 1)
    assert np.any(np.asarray(sample.batch.cont) == 0)

    # Refresh writes states[:, :-1] into positions[:, 1:] for each sampled env.
    new_hidden = np.arange(3 * 4 * 3, dtype=np.float32).reshape(3, 4, 3)
    new_latent = np.arange(3 * 4 * 2, dtype=np.float32).reshape(3, 4, 2) + 100.0
    if isinstance(buffer, DeviceReplayBuffer):
        assert isinstance(sample, DeviceReplaySample)
        buffer.refresh(sample, new_hidden, new_latent)
    else:
        assert isinstance(sample, ReplaySample)
        buffer.refresh(sample, new_hidden, new_latent)

    # Check the last sampled sequence (highest write precedence if positions overlap).
    last_env = int(np.asarray(sample.env_indices)[-1])
    last_targets = np.asarray(sample.positions)[-1, 1:]
    np.testing.assert_array_equal(
        np.asarray(buffer.data["hidden"])[last_env, last_targets], new_hidden[-1, :-1]
    )
    np.testing.assert_array_equal(
        np.asarray(buffer.data["latent"])[last_env, last_targets], new_latent[-1, :-1]
    )
