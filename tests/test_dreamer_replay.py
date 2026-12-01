import numpy as np

from dreamer.replay import ReplayBuffer


def test_replay_alignment_and_episode_boundaries_after_wraparound() -> None:
    buffer = ReplayBuffer(capacity=12, sequence_length=2, seed=3)
    obs = np.array([[0], [100]], dtype=np.float32)
    # The environments end at different times, including across the ring seam.
    for step in range(9):
        ended = np.array([step % 2 == 1, False])
        truncated = np.array([False, step % 3 == 2])
        buffer.add(
            obs=obs,
            next_obs=obs + 1,
            action=np.full((2, 1), step, dtype=np.float32),
            reward=(obs[:, 0] + 1) * 0.1,
            terminated=ended,
            truncated=truncated,
            hidden=np.zeros((2, 3), dtype=np.float32),
            latent=np.zeros((2, 2), dtype=np.float32),
            prev_action=np.full((2, 1), step - 1, dtype=np.float32),
            prev_reward=obs[:, 0] * 0.1,
            prev_cont=np.ones(2, dtype=np.float32),
            is_first=np.array([step % 2 == 0, step % 3 == 0]),
        )
        obs += 1
        obs[ended | truncated] += 10
    sample = buffer.sample(100)
    batch = sample.batch
    assert len(buffer) == 12
    assert batch.observation.shape == (100, 3, 1)
    np.testing.assert_array_equal(np.diff(batch.observation[..., 0], axis=1), 1)
    np.testing.assert_allclose(batch.reward[:, 1:], batch.observation[:, 1:, 0] * 0.1)
    np.testing.assert_array_equal(np.diff(batch.prev_action[..., 0], axis=1), 1)
    np.testing.assert_array_equal(batch.cont[:, :-1], 1)
    assert np.any(np.asarray(batch.cont)[:, -1] == 0)
    np.testing.assert_array_equal(np.asarray(batch.cont)[sample.env_indices == 1], 1)
    assert np.all(np.asarray(batch.prev_action)[:, 1:, 0] >= 3)
