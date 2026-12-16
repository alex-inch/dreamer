from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from dreamer import Dreamer, DreamerConfig
from dreamer.checkpoints import load_checkpoint, save_checkpoint
from dreamer.norm import FeatureGroupNorm, SpatialGroupNorm, make_norm
from dreamer.wm.rssm import Decoder, Encoder


def test_groupnorm_preserves_independent_timesteps():
    gn_feat = FeatureGroupNorm(16, num_groups=4)
    x3 = jax.random.normal(jax.random.key(0), (2, 5, 16))
    np.testing.assert_allclose(gn_feat(x3)[:, 0, :], gn_feat(x3[:, 0, :]), atol=1e-6)

    gn_spatial = SpatialGroupNorm(16, num_groups=4)
    x4 = jax.random.normal(jax.random.key(1), (2, 4, 4, 16))
    x5 = jnp.stack([x4, x4 * 3.0 + 5.0], axis=1)
    np.testing.assert_allclose(gn_spatial(x5)[:, 0], gn_spatial(x4), atol=1e-6)


def test_make_norm_invalid_raises():
    with pytest.raises(ValueError, match="norm"):
        make_norm("invalid", 8, rngs=nnx.Rngs(0))  # type: ignore[arg-type]


@pytest.mark.parametrize("norm", ["none", "layernorm", "batchnorm", "groupnorm"])
def test_image_encoder_decoder_support_all_norms(norm):
    cfg = DreamerConfig(
        observation_type="image",
        img_height=64,
        img_width=64,
        img_channels=3,
        wm_hidden_dim=16,
        num_latent_dists=4,
        num_latent_classes=4,
        norm=norm,
        norm_groups=8,
        dtype="bfloat16",
    )
    enc = Encoder(cfg, rngs=nnx.Rngs(0))
    dec = Decoder(cfg, rngs=nnx.Rngs(1))
    imgs = jax.random.normal(jax.random.key(0), (2, 3, 64, 64, 3), dtype=jnp.float32)
    emb = enc(imgs)
    assert emb.shape == (2, 3, cfg.embedding_dim)
    assert np.isfinite(np.asarray(emb)).all()

    latent = jax.random.normal(
        jax.random.key(1), (2, 3, cfg.wm_hidden_dim + cfg.latent_dim), dtype=jnp.bfloat16
    )
    recon = dec(latent)
    assert recon.shape == (2, 3, 64, 64, 3)
    assert np.isfinite(np.asarray(recon)).all()


@pytest.mark.parametrize("norm", ["layernorm", "batchnorm", "groupnorm"])
def test_dreamer_agent_trains_and_checkpoints_with_norms(norm, tmp_path: Path):
    cfg = DreamerConfig(
        observation_type="state",
        wm_hidden_dim=16,
        num_latent_dists=4,
        num_latent_classes=4,
        state_hidden_dim=16,
        state_embed_dim=16,
        agent_hidden_dim=16,
        reward_encoding_bins=15,
        value_encoding_bins=15,
        dtype="bfloat16",
        norm=norm,
        norm_groups=4,
    )
    agent = Dreamer(
        observation_shape=10,
        action_dim=4,
        config=cfg,
        replay_capacity=200,
        batch_size=4,
        sequence_length=8,
        imagination_horizon=4,
        learning_starts=0,
        replay_device="device",
    )
    rng = np.random.default_rng(0)
    obs = rng.normal(size=(4, 10)).astype(np.float32) + 2.0
    for _ in range(12):
        act = agent.predict(obs)
        next_obs = rng.normal(size=(4, 10)).astype(np.float32) + 2.0
        rew = rng.normal(size=(4,)).astype(np.float32)
        done = np.zeros(4, dtype=bool)
        agent.observe(obs, act, next_obs, rew, done, done)
        obs = next_obs

    before_stats = (
        [
            np.array(x)
            for x in jax.tree.leaves(nnx.state(agent.world_model, nnx.BatchStat))
        ]
        if norm == "batchnorm"
        else []
    )
    metrics = agent.train(num_updates=3)
    assert all(np.isfinite(v) for v in metrics.values() if isinstance(v, float))

    if norm == "batchnorm":
        for mod in (agent.world_model, agent.actor, agent.critic, agent.target_critic):
            stats = jax.tree.leaves(nnx.state(mod, nnx.BatchStat))
            assert len(stats) > 0
            assert all(np.isfinite(np.asarray(x)).all() for x in stats)
        after_stats = [
            np.array(x)
            for x in jax.tree.leaves(nnx.state(agent.world_model, nnx.BatchStat))
        ]
        assert all(not np.allclose(a, b) for a, b in zip(before_stats, after_stats))
        # predict() runs in eval mode and must not mutate BatchNorm running stats.
        _ = agent.predict(obs * 100.0)
        after_predict = [
            np.array(x)
            for x in jax.tree.leaves(nnx.state(agent.world_model, nnx.BatchStat))
        ]
        assert all(np.allclose(a, b) for a, b in zip(after_stats, after_predict))

    ckpt = tmp_path / "ckpt"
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
    loaded, _ = load_checkpoint(ckpt)
    feat = jnp.ones((1, cfg.latent_dim + cfg.wm_hidden_dim), dtype=jnp.bfloat16)
    np.testing.assert_allclose(
        loaded["actor"](feat).mean(), agent.actor(feat).mean(), atol=1e-5
    )
