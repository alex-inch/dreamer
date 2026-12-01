from typing import Literal

import gymnasium as gym
import jax
import numpy as np
import pytest
from flax import nnx

from dreamer import Dreamer, DreamerConfig


def small_config(
    dtype: Literal["float32", "bfloat16", "float16"] = "float32",
    observation_type: Literal["state", "image"] = "state",
) -> DreamerConfig:
    return DreamerConfig(
        wm_hidden_dim=8,
        num_latent_dists=2,
        num_latent_classes=3,
        agent_hidden_dim=8,
        state_hidden_dim=8,
        state_embed_dim=8,
        reward_encoding_bins=7,
        dtype=dtype,
        observation_type=observation_type,
    )


def parameters(model: nnx.Module) -> list[np.ndarray]:
    return [np.asarray(x).copy() for x in jax.tree.leaves(nnx.state(model, nnx.Param))]


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("observation_type", ["state", "image"])
def test_agent_updates_all_models(
    dtype: Literal["float32", "bfloat16", "float16"],
    observation_type: Literal["state", "image"],
) -> None:
    low = np.linspace(-2, -0.5, 16, dtype=np.float32)
    high = np.linspace(0.1, 2, 16, dtype=np.float32)
    env = gym.Env()
    shape = (107,) if observation_type == "state" else (64, 64, 3)
    env.observation_space = gym.spaces.Box(-np.inf, np.inf, shape, dtype=np.float32)
    env.action_space = gym.spaces.Box(low, high)
    agent = Dreamer.from_env(
        env,
        config=small_config(dtype, observation_type),
        batch_size=2,
        sequence_length=2,
        imagination_horizon=2,
        replay_capacity=12,
        learning_starts=0,
    )
    models = (
        agent.world_model,
        agent.actor,
        agent.critic,
        agent._learner.target_critic,
    )
    before = [parameters(model) for model in models]
    obs = np.zeros((2, *shape), dtype=np.float32)
    assert agent.train()["updates"] == 0
    for step in range(3):
        action = agent.predict(obs)
        assert action.shape == (2, 16)
        assert np.all(np.asarray(action) >= low) and np.all(np.asarray(action) <= high)
        agent.observe(
            obs, action, obs + 0.1, [1, -0.5], [step == 2, False], [False, step == 2]
        )
        obs += 0.1
    metrics = agent.train(num_updates=2)
    assert metrics["gradient_steps"] == 2
    assert metrics["env_steps"] == metrics["replay_size"] == 6
    assert all(np.isfinite(value) for value in metrics.values())
    for old, model in zip(before, models, strict=True):
        assert any(
            not np.array_equal(a, b)
            for a, b in zip(old, parameters(model), strict=True)
        )


def test_prediction_resets_memory_per_environment() -> None:
    agent = Dreamer(4, 2, config=small_config())
    fresh = Dreamer(4, 2, config=small_config())
    obs = np.ones((2, 4), dtype=np.float32)
    for _ in range(2):
        action = agent.predict(obs)
        agent.observe(obs, action, obs, [1, 1], [False, False])
    agent.reset([True, False])
    nnx.reseed(agent.world_model, default=100)
    nnx.reseed(fresh.world_model, default=100)
    action = agent.predict(obs, deterministic=True)
    reference = fresh.predict(obs, deterministic=True)
    np.testing.assert_array_equal(action[0], reference[0])
    np.testing.assert_array_equal(agent._carry[0][0], fresh._carry[0][0])
    assert not np.array_equal(agent._carry[0][1], fresh._carry[0][1])
    agent.observe(obs, action, obs, [1, 1], [False, True], [True, False])
    agent.predict(obs)
    assert agent._pending is not None
    np.testing.assert_array_equal(agent._pending["is_first"], [True, True])


def test_uint8_images_stay_uint8_in_replay_and_train() -> None:
    agent = Dreamer(
        (64, 64, 3),
        3,
        config=small_config("float32", "image"),
        batch_size=2,
        sequence_length=2,
        imagination_horizon=2,
        replay_capacity=12,
        learning_starts=0,
    )
    obs = np.full((2, 64, 64, 3), 127, dtype=np.uint8)
    for step in range(3):
        action = agent.predict(obs)
        next_obs = np.full((2, 64, 64, 3), 127 + step, dtype=np.uint8)
        agent.observe(obs, action, next_obs, [1.0, 0.0], [False, False])
        obs = next_obs
    assert agent.replay.data["obs"].dtype == np.uint8
    assert agent.replay.data["next_obs"].dtype == np.uint8
    metrics = agent.train(num_updates=1)
    assert metrics["updates"] == 1
    assert all(np.isfinite(value) for value in metrics.values())
