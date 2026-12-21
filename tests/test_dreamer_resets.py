"""Tests for primacy-bias parameter resets across all three reset modes."""

from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from dreamer import Dreamer, DreamerConfig, ResetMode
from dreamer.norm import NormType


def _small_cfg(
    *,
    dtype: Literal["float32", "bfloat16"] = "float32",
    norm: NormType = "none",
) -> DreamerConfig:
    return DreamerConfig(
        observation_type="state",
        wm_hidden_dim=8,
        num_latent_dists=2,
        num_latent_classes=3,
        agent_hidden_dim=8,
        state_hidden_dim=8,
        state_embed_dim=8,
        reward_encoding_bins=7,
        norm=norm,
        norm_groups=2,
        dtype=dtype,
    )


def _param_arrays(module: nnx.Module) -> list[np.ndarray]:
    return [np.asarray(x).copy() for x in jax.tree.leaves(nnx.state(module, nnx.Param))]


def _param_dtypes(module: nnx.Module) -> list[jnp.dtype]:
    return [x.dtype for x in jax.tree.leaves(nnx.state(module, nnx.Param))]


def _any_changed(before: list[np.ndarray], after: list[np.ndarray]) -> bool:
    return any(not np.array_equal(a, b) for a, b in zip(before, after, strict=True))


def _all_equal(before: list[np.ndarray], after: list[np.ndarray]) -> bool:
    return all(np.array_equal(a, b) for a, b in zip(before, after, strict=True))


def _make_trained_agent(
    *,
    replay_device: Literal["cpu", "device"] = "device",
    dtype: Literal["float32", "bfloat16"] = "float32",
    norm: NormType = "none",
) -> Dreamer:
    agent = Dreamer(
        6,
        3,
        config=_small_cfg(dtype=dtype, norm=norm),
        seed=7,
        replay_capacity=32,
        batch_size=2,
        sequence_length=2,
        imagination_horizon=2,
        learning_starts=0,
        replay_device=replay_device,
    )
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(2, 6)).astype(np.float32)
    for step in range(4):
        actions = agent.predict(obs)
        next_obs = rng.normal(size=(2, 6)).astype(np.float32)
        agent.observe(
            obs,
            actions,
            next_obs,
            np.array([1.0, -0.5], dtype=np.float32),
            np.array([step == 2, False]),
            np.array([False, step == 3]),
        )
        obs = next_obs
    metrics = agent.train(num_updates=3)
    assert metrics["updates"] == 3
    return agent


@pytest.mark.parametrize("replay_device", ["cpu", "device"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("norm", ["none", "batchnorm", "groupnorm"])
def test_reset_all_resets_everything_and_clears_rssm_states(
    replay_device: Literal["cpu", "device"],
    dtype: Literal["float32", "bfloat16"],
    norm: NormType,
) -> None:
    agent = _make_trained_agent(replay_device=replay_device, dtype=dtype, norm=norm)

    wm_before = _param_arrays(agent.world_model)
    actor_before = _param_arrays(agent.actor)
    critic_before = _param_arrays(agent.critic)
    dtypes_before = _param_dtypes(agent.world_model)
    graphdef_before = nnx.graphdef(agent._learner)
    replay_len_before = len(agent.replay)
    obs_before = np.asarray(agent.replay.data["obs"]).copy()

    assert int(agent._learner.wm_optimizer.step[...]) == 3
    assert int(agent._learner.actor_optimizer.step[...]) == 3
    assert int(agent._learner.critic_optimizer.step[...]) == 3
    assert int(agent._return_scale_state.step) == 3

    agent.reset_parameters("all")

    # GraphDef and dtypes are preserved (no JIT structural drift).
    assert nnx.graphdef(agent._learner) == graphdef_before
    assert _param_dtypes(agent.world_model) == dtypes_before

    # All networks changed and target_critic matches freshly reset critic.
    assert _any_changed(wm_before, _param_arrays(agent.world_model))
    assert _any_changed(actor_before, _param_arrays(agent.actor))
    assert _any_changed(critic_before, _param_arrays(agent.critic))
    assert _all_equal(_param_arrays(agent.critic), _param_arrays(agent.target_critic))

    # All optimizer steps and return-scale state reset.
    assert int(agent._learner.wm_optimizer.step[...]) == 0
    assert int(agent._learner.actor_optimizer.step[...]) == 0
    assert int(agent._learner.critic_optimizer.step[...]) == 0
    assert int(agent._return_scale_state.step) == 0

    # Replay data is preserved, but cached RSSM states are zeroed and online carry resets.
    assert len(agent.replay) == replay_len_before
    np.testing.assert_array_equal(np.asarray(agent.replay.data["obs"]), obs_before)
    np.testing.assert_array_equal(np.asarray(agent.replay.data["hidden"]), 0.0)
    np.testing.assert_array_equal(np.asarray(agent.replay.data["latent"]), 0.0)
    assert bool(jnp.all(agent._next_is_first))

    # Repeated reset draws a fresh seed (does not repeat the exact same weights).
    wm_after_first = _param_arrays(agent.world_model)
    agent.reset_parameters("all")
    assert _any_changed(wm_after_first, _param_arrays(agent.world_model))

    # Post-reset predict and train continue cleanly with finite metrics.
    obs = np.zeros((2, 6), dtype=np.float32)
    actions = agent.predict(obs)
    assert np.all(np.isfinite(np.asarray(actions)))
    post_metrics = agent.train(num_updates=2)
    assert post_metrics["updates"] == 2
    assert all(np.isfinite(float(v)) for v in post_metrics.values())


@pytest.mark.parametrize("replay_device", ["cpu", "device"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_reset_actor_critic_preserves_world_model_and_rssm_states(
    replay_device: Literal["cpu", "device"],
    dtype: Literal["float32", "bfloat16"],
) -> None:
    agent = _make_trained_agent(replay_device=replay_device, dtype=dtype)

    wm_before = _param_arrays(agent.world_model)
    actor_before = _param_arrays(agent.actor)
    critic_before = _param_arrays(agent.critic)
    hidden_before = np.asarray(agent.replay.data["hidden"]).copy()
    latent_before = np.asarray(agent.replay.data["latent"]).copy()
    graphdef_before = nnx.graphdef(agent._learner)

    agent.reset_parameters("actor_critic")

    assert nnx.graphdef(agent._learner) == graphdef_before
    assert _all_equal(wm_before, _param_arrays(agent.world_model))
    assert _any_changed(actor_before, _param_arrays(agent.actor))
    assert _any_changed(critic_before, _param_arrays(agent.critic))
    assert _all_equal(_param_arrays(agent.critic), _param_arrays(agent.target_critic))

    assert int(agent._learner.wm_optimizer.step[...]) == 3
    assert int(agent._learner.actor_optimizer.step[...]) == 0
    assert int(agent._learner.critic_optimizer.step[...]) == 0
    assert int(agent._return_scale_state.step) == 0

    # Cached RSSM states remain untouched.
    np.testing.assert_array_equal(
        np.asarray(agent.replay.data["hidden"]), hidden_before
    )
    np.testing.assert_array_equal(
        np.asarray(agent.replay.data["latent"]), latent_before
    )

    post_metrics = agent.train(num_updates=2)
    assert post_metrics["updates"] == 2
    assert all(np.isfinite(float(v)) for v in post_metrics.values())


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
@pytest.mark.parametrize("norm", ["none", "batchnorm"])
def test_reset_wm_soft_blends_world_model_and_preserves_agent(
    dtype: Literal["float32", "bfloat16"],
    norm: NormType,
) -> None:
    agent = _make_trained_agent(replay_device="device", dtype=dtype, norm=norm)

    wm_before = _param_arrays(agent.world_model)
    wm_dtypes_before = _param_dtypes(agent.world_model)
    batch_stats_before = [
        np.asarray(x).copy()
        for x in jax.tree.leaves(nnx.state(agent.world_model, nnx.BatchStat))
    ]
    actor_before = _param_arrays(agent.actor)
    critic_before = _param_arrays(agent.critic)
    target_before = _param_arrays(agent.target_critic)
    hidden_before = np.asarray(agent.replay.data["hidden"]).copy()
    graphdef_before = nnx.graphdef(agent._learner)

    agent.reset_parameters("wm_soft", shrink_factor=0.2)

    assert nnx.graphdef(agent._learner) == graphdef_before
    assert _param_dtypes(agent.world_model) == wm_dtypes_before

    # World model params perturbed, batch stats preserved, actor/critic untouched.
    assert _any_changed(wm_before, _param_arrays(agent.world_model))
    batch_stats_after = [
        np.asarray(x).copy()
        for x in jax.tree.leaves(nnx.state(agent.world_model, nnx.BatchStat))
    ]
    assert _all_equal(batch_stats_before, batch_stats_after)
    assert _all_equal(actor_before, _param_arrays(agent.actor))
    assert _all_equal(critic_before, _param_arrays(agent.critic))
    assert _all_equal(target_before, _param_arrays(agent.target_critic))

    # Only wm_optimizer resets; actor/critic optimizers and return scale stay intact.
    assert int(agent._learner.wm_optimizer.step[...]) == 0
    assert int(agent._learner.actor_optimizer.step[...]) == 3
    assert int(agent._learner.critic_optimizer.step[...]) == 3
    assert int(agent._return_scale_state.step) == 3
    np.testing.assert_array_equal(
        np.asarray(agent.replay.data["hidden"]), hidden_before
    )

    post_metrics = agent.train(num_updates=2)
    assert post_metrics["updates"] == 2
    assert all(np.isfinite(float(v)) for v in post_metrics.values())


@pytest.mark.parametrize("bad_shrink", [0.0, -0.1, 1.1])
def test_reset_wm_soft_rejects_invalid_shrink_factor(bad_shrink: float) -> None:
    agent = Dreamer(6, 3, config=_small_cfg(), seed=0)
    with pytest.raises(ValueError, match="shrink_factor"):
        agent.reset_parameters("wm_soft", shrink_factor=bad_shrink)


def test_reset_rejects_unknown_mode() -> None:
    agent = Dreamer(6, 3, config=_small_cfg(), seed=0)
    bad_mode: ResetMode = "invalid"  # type: ignore[assignment]
    with pytest.raises(ValueError, match="Unknown reset mode"):
        agent.reset_parameters(bad_mode)
