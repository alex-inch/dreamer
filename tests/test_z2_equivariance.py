"""Exact Z2 equivariance / invariance and end-to-end tests for z2_equivariant Dreamer."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from dreamer import Dreamer, DreamerConfig
from dreamer.actor_critic import Actor, Critic
from dreamer.checkpoints import load_checkpoint, save_checkpoint
from dreamer.wm import DreamerBatch, DreamerWM
from dreamer.z2 import Z2GRUCell, Z2InvariantLinear, Z2Linear, z2_swap


def _make_cfg(**overrides) -> DreamerConfig:
    base = {
        "observation_type": "state",
        "state_dim": 12,
        "action_dim": 6,
        "wm_hidden_dim": 16,
        "num_latent_dists": 4,
        "num_latent_classes": 4,
        "state_hidden_dim": 16,
        "state_embed_dim": 16,
        "agent_hidden_dim": 16,
        "symlog_states": False,
        "z2_equivariant": True,
        "dtype": "float32",
    }
    base.update(overrides)
    return DreamerConfig(**base)


def test_z2_primitives_exact_symmetry() -> None:
    rngs = nnx.Rngs(0)
    x = jax.random.normal(jax.random.key(1), (4, 12))
    h = jax.random.normal(jax.random.key(2), (4, 16))

    lin = Z2Linear(12, 16, rngs=rngs)
    np.testing.assert_allclose(lin(z2_swap(x)), z2_swap(lin(x)), atol=1e-5)

    inv = Z2InvariantLinear(12, 5, rngs=rngs)
    np.testing.assert_allclose(inv(z2_swap(x)), inv(x), atol=1e-5)

    gru = Z2GRUCell(12, 16, rngs=rngs)
    h1, _ = gru(h, x)
    h1_swapped, _ = gru(z2_swap(h), z2_swap(x))
    np.testing.assert_allclose(h1_swapped, z2_swap(h1), atol=1e-5)


def test_z2_actor_critic_and_world_model_symmetry() -> None:
    cfg = _make_cfg()
    rngs = nnx.Rngs(42)
    wm = DreamerWM(cfg, rngs=rngs)
    actor = Actor(cfg, rngs=rngs)
    critic = Critic(cfg, rngs=rngs)

    h = jax.random.normal(jax.random.key(10), (3, cfg.wm_hidden_dim))
    z = jax.random.normal(jax.random.key(11), (3, cfg.latent_dim))
    joint = jnp.concatenate([h, z], axis=-1)
    joint_swapped = jnp.concatenate([z2_swap(h), z2_swap(z)], axis=-1)

    # Actor equivariance
    dist = actor(joint)
    dist_s = actor(joint_swapped)
    np.testing.assert_allclose(dist_s.mean(), z2_swap(dist.mean()), atol=1e-5)
    np.testing.assert_allclose(dist_s.scale, z2_swap(dist.scale), atol=1e-5)
    np.testing.assert_allclose(dist_s.entropy(), dist.entropy(), atol=1e-5)

    # Critic invariance
    np.testing.assert_allclose(critic(joint_swapped), critic(joint), atol=1e-5)

    # World model encoder, decoder, reward, continue, and deterministic RSSM step
    obs = jax.random.normal(jax.random.key(12), (3, cfg.state_dim))
    act = jax.random.normal(jax.random.key(13), (3, cfg.action_dim))
    emb = wm.encoder(obs)
    emb_s = wm.encoder(z2_swap(obs))
    np.testing.assert_allclose(emb_s, z2_swap(emb), atol=1e-5)

    np.testing.assert_allclose(
        wm.decoder(joint_swapped), z2_swap(wm.decoder(joint)), atol=1e-5
    )
    rew, cont = wm._predict_reward_and_continue(joint)
    rew_s, cont_s = wm._predict_reward_and_continue(joint_swapped)
    np.testing.assert_allclose(rew_s, rew, atol=1e-5)
    np.testing.assert_allclose(cont_s, cont, atol=1e-5)

    # RSSM hidden, prior, posterior (single step; compare deterministic logits before sampling)
    batch = DreamerBatch(
        observation=obs[:, None, :],
        reward=jnp.zeros((3, 1)),
        cont=jnp.ones((3, 1)),
        prev_action=act[:, None, :],
        is_first=jnp.zeros((3, 1), dtype=jnp.bool_),
    )
    batch_s = DreamerBatch(
        observation=z2_swap(obs)[:, None, :],
        reward=jnp.zeros((3, 1)),
        cont=jnp.ones((3, 1)),
        prev_action=z2_swap(act)[:, None, :],
        is_first=jnp.zeros((3, 1), dtype=jnp.bool_),
    )
    out = wm.run_rssm(batch, (h, z))
    out_s = wm.run_rssm(batch_s, (z2_swap(h), z2_swap(z)))
    np.testing.assert_allclose(out_s.hidden, z2_swap(out.hidden), atol=1e-5)
    # Swap left/right half of categorical dists axis (axis=-2)
    n_half = cfg.num_latent_dists // 2
    prior_swapped = jnp.concatenate(
        [out.prior[..., n_half:, :], out.prior[..., :n_half, :]], axis=-2
    )
    post_swapped = jnp.concatenate(
        [out.posterior[..., n_half:, :], out.posterior[..., :n_half, :]], axis=-2  # type: ignore[index]
    )
    np.testing.assert_allclose(out_s.prior, prior_swapped, atol=1e-5)
    np.testing.assert_allclose(out_s.posterior, post_swapped, atol=1e-5)


def test_z2_dreamer_train_and_checkpoint_roundtrip(tmp_path) -> None:
    cfg = _make_cfg()
    agent = Dreamer(
        observation_shape=12,
        action_dim=6,
        config=cfg,
        seed=0,
        replay_capacity=200,
        batch_size=4,
        sequence_length=6,
        imagination_horizon=4,
        learning_starts=12,
        replay_device="device",
    )
    key = jax.random.key(0)
    obs = jax.random.normal(key, (4, 12))
    for i in range(8):
        act = agent.predict(obs)
        next_obs = jax.random.normal(jax.random.key(i + 1), (4, 12))
        agent.observe(
            obs,
            act,
            next_obs,
            jnp.ones(4),
            jnp.zeros(4, dtype=jnp.bool_),
            jnp.zeros(4, dtype=jnp.bool_),
        )
        obs = next_obs

    metrics = agent.train(num_updates=2, sync_metrics=True)
    assert metrics["updates"] == 2
    assert np.isfinite(metrics["world_model/loss"])
    assert np.isfinite(metrics["actor/loss"])
    assert np.isfinite(metrics["critic/loss"])

    ckpt = tmp_path / "z2_ckpt"
    save_checkpoint(
        ckpt,
        {
            "world_model": agent.world_model,
            "actor": agent.actor,
            "critic": agent.critic,
            "target_critic": agent.target_critic,
        },
        agent.config,
        {},
    )
    models, _ = load_checkpoint(ckpt)
    assert models["world_model"].cfg.z2_equivariant is True
