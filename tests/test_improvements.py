"""Tests for configurable Dreamer convergence improvements."""

import json

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from dreamer import Dreamer, DreamerConfig
from dreamer.actor_critic import Actor
from dreamer.checkpoints import load_checkpoint, save_checkpoint
from dreamer.wm import DreamerWM
from dreamer.wm.losses import compute_balanced_kl


def _small_state_cfg(**overrides) -> DreamerConfig:
    defaults: dict = {
        "observation_type": "state",
        "state_dim": 6,
        "action_dim": 3,
        "num_latent_dists": 4,
        "num_latent_classes": 4,
        "wm_hidden_dim": 16,
        "state_embed_dim": 16,
        "state_hidden_dim": 16,
        "agent_hidden_dim": 16,
        "reward_encoding_bins": 15,
        "reward_encoding_max_exp": 3,
        "value_encoding_bins": 15,
        "value_encoding_max_exp": 5,
        "symlog_states": False,
        "dtype": "float32",
    }
    defaults.update(overrides)
    return DreamerConfig(**defaults)


def test_wm_mlp_heads_shapes_and_zero_init():
    legacy_wm = DreamerWM(_small_state_cfg(wm_head_layers=0), rngs=nnx.Rngs(0))
    assert isinstance(legacy_wm.reward_pred, nnx.Linear)
    assert isinstance(legacy_wm.continue_pred, nnx.Linear)

    mlp_cfg = _small_state_cfg(wm_head_layers=2, wm_head_hidden_dim=24, norm="groupnorm")
    mlp_wm = DreamerWM(mlp_cfg, rngs=nnx.Rngs(0))
    assert isinstance(mlp_wm.reward_pred, nnx.Sequential)
    assert isinstance(mlp_wm.continue_pred, nnx.Sequential)

    joint = jnp.ones((2, 5, mlp_cfg.wm_hidden_dim + mlp_cfg.latent_dim))
    reward_logits, cont_logits = mlp_wm._predict_reward_and_continue(joint)
    assert reward_logits.shape == (2, 5, mlp_cfg.reward_encoding_bins)
    assert cont_logits.shape == (2, 5)
    # Zero-init reward head starts at uniform logits -> decoded reward is 0.
    np.testing.assert_allclose(mlp_wm.decode_reward_logits(reward_logits), 0.0, atol=1e-6)


def test_kl_free_nats_and_latent_unimix():
    # Identical distributions have 0 KL, so free_nats=1.0 floors KL to 1.0 with zero grad.
    logits = jnp.zeros((2, 3, 4, 4))
    assert float(compute_balanced_kl(logits, logits, alpha=0.8, free_nats=0.0)) == pytest.approx(0.0)
    assert float(compute_balanced_kl(logits, logits, alpha=0.8, free_nats=1.0)) == pytest.approx(1.0)

    grad_below = jax.grad(
        lambda p: compute_balanced_kl(p, logits, alpha=0.8, free_nats=1.0)
    )(logits + 1e-2)
    np.testing.assert_allclose(grad_below, 0.0, atol=1e-6)

    # Unimix enforces a minimum probability of unimix / K even for extreme logits.
    cfg = _small_state_cfg(latent_unimix=0.04)
    wm = DreamerWM(cfg, rngs=nnx.Rngs(0))
    extreme = jnp.full((2, cfg.latent_dim), -100.0).at[:, :: cfg.num_latent_classes].set(100.0)
    mixed = wm.rssm._apply_unimix(extreme).reshape(2, cfg.num_latent_dists, cfg.num_latent_classes)
    probs = jax.nn.softmax(mixed, axis=-1)
    assert float(probs.min()) >= (0.04 / cfg.num_latent_classes) - 1e-5


def test_eval_deterministic_latent_removes_posterior_sampling_noise():
    cfg = _small_state_cfg(eval_deterministic_latent=True)
    agent = Dreamer(6, 3, cfg, seed=0, learning_starts=0)
    obs = np.linspace(-1.0, 1.0, 6, dtype=np.float32)

    agent.reset()
    a1 = np.asarray(agent.predict(obs, deterministic=True))
    carry1 = jax.tree.map(np.asarray, agent._carry)

    # Re-running from a fresh reset with advanced RNG key must match identically.
    agent.reset()
    a2 = np.asarray(agent.predict(obs, deterministic=True))
    carry2 = jax.tree.map(np.asarray, agent._carry)

    np.testing.assert_array_equal(a1, a2)
    np.testing.assert_array_equal(carry1[0], carry2[0])
    np.testing.assert_array_equal(carry1[1], carry2[1])
    # Latent must still be exact one-hot per categorical distribution.
    z = carry1[1].reshape(1, cfg.num_latent_dists, cfg.num_latent_classes)
    np.testing.assert_allclose(z.sum(axis=-1), 1.0)
    assert set(np.unique(z)).issubset({0.0, 1.0})


def test_actor_std_bounds():
    cfg = _small_state_cfg(actor_min_std=0.02, actor_max_std=1.0)
    actor = Actor(cfg, rngs=nnx.Rngs(0))
    feats = jnp.ones((4, cfg.latent_dim + cfg.wm_hidden_dim)) * 100.0
    dist = actor(feats)
    assert float(dist.scale.min()) >= 0.02 - 1e-6
    assert float(dist.scale.max()) <= 1.0 + 1e-6


@pytest.mark.parametrize("replay_device", ["cpu", "device"])
@pytest.mark.parametrize("norm", ["none", "groupnorm"])
@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_all_improvements_end_to_end_train_and_checkpoint(
    tmp_path, replay_device, norm, dtype
):
    cfg = _small_state_cfg(
        dtype=dtype,
        norm=norm,
        wm_head_layers=2,
        wm_head_hidden_dim=16,
        kl_free_nats=1.0,
        latent_unimix=0.01,
        eval_deterministic_latent=True,
        actor_critic_obs_skip=True,
        actor_min_std=0.02,
        actor_max_std=1.0,
        actor_entropy_weight=3e-4,
        actor_entropy_min_weight=3e-5,
        critic_slow_reg_weight=1.0,
    )
    agent = Dreamer(
        6,
        3,
        cfg,
        seed=0,
        replay_capacity=200,
        batch_size=4,
        sequence_length=8,
        imagination_horizon=4,
        learning_starts=16,
        lr_decay_steps=20,
        lr_decay_start_step=10,
        lr_min_frac=0.1,
        entropy_decay_steps=20,
        entropy_decay_start_step=10,
        replay_device=replay_device,
    )
    rng = np.random.default_rng(0)
    num_envs = 2
    obs = rng.normal(size=(num_envs, 6)).astype(np.float32)
    for step in range(16):
        actions = np.asarray(agent.predict(obs))
        next_obs = rng.normal(size=(num_envs, 6)).astype(np.float32)
        rewards = rng.uniform(-1.0, 1.0, size=(num_envs,)).astype(np.float32)
        terminated = np.array([step == 7, False])
        truncated = np.array([False, step == 10])
        agent.observe(obs, actions, next_obs, rewards, terminated, truncated)
        obs = next_obs

    metrics = agent.train(num_updates=3)
    assert metrics["updates"] == 3
    for key, val in metrics.items():
        if isinstance(val, float):
            assert np.isfinite(val), f"Non-finite metric {key}={val}"

    # Verify deterministic eval predict and checkpoint round-trip.
    eval_act = np.asarray(agent.predict(obs, deterministic=True))
    assert eval_act.shape == (num_envs, 3)
    assert np.all(np.isfinite(eval_act))

    ckpt_dir = tmp_path / "ckpt"
    save_checkpoint(
        ckpt_dir,
        {
            "world_model": agent.world_model,
            "actor": agent.actor,
            "critic": agent.critic,
            "target_critic": agent.target_critic,
        },
        agent.config,
        metadata={"step": 3},
    )
    models, meta = load_checkpoint(ckpt_dir)
    assert meta["step"] == 3
    assert models["actor"].cfg.actor_critic_obs_skip is True
    assert models["world_model"].cfg.wm_head_layers == 2

    # Verify legacy checkpoint metadata (without new keys) still loads cleanly.
    legacy_dir = tmp_path / "legacy"
    legacy_agent = Dreamer(6, 3, _small_state_cfg(), seed=1)
    save_checkpoint(
        legacy_dir,
        {
            "world_model": legacy_agent.world_model,
            "actor": legacy_agent.actor,
            "critic": legacy_agent.critic,
            "target_critic": legacy_agent.target_critic,
        },
        legacy_agent.config,
        metadata={"step": 0},
    )
    meta_path = legacy_dir / "metadata.json"
    meta_json = json.loads(meta_path.read_text())
    for new_key in (
        "kl_free_nats",
        "latent_unimix",
        "eval_deterministic_latent",
        "wm_head_layers",
        "wm_head_hidden_dim",
        "actor_critic_obs_skip",
        "actor_entropy_min_weight",
        "actor_min_std",
        "actor_max_std",
    ):
        meta_json["model_config"].pop(new_key, None)
    meta_path.write_text(json.dumps(meta_json))
    restored, _ = load_checkpoint(legacy_dir)
    assert restored["actor"].cfg.actor_critic_obs_skip is False
