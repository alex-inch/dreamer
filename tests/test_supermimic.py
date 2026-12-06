"""Tests for SuperMimic's replay buffer, world model, and agent."""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx

from supermimic import (
    ReplayBuffer,
    SuperMimicAgent,
    SuperMimicConfig,
    load_checkpoint,
    save_checkpoint,
)


def test_replay_window_alignment_masking_and_wraparound() -> None:
    """Windows respect ring seams, keep terminal steps valid, and mask post-reset steps."""
    buffer = ReplayBuffer(capacity=16, window_length=4, seed=3)

    # 2 envs -> time_capacity = 8. Run 12 steps so the ring wraps around.
    # Env 0 terminates every 2 transitions; env 1 truncates every 3 transitions.
    state = np.array([[0.0], [100.0]], dtype=np.float32)
    ep_id = np.array([0, 0], dtype=np.int32)

    for step in range(12):
        action = np.full((2, 1), float(step + 1), dtype=np.float32)
        next_state = state + 1.0
        reward = next_state[:, 0] * 0.1
        terminated = np.array([step % 2 == 1, False])
        truncated = np.array([False, step % 3 == 2])
        context = ep_id[:, None].astype(np.float32)

        buffer.add(
            state=state,
            action=action,
            next_state=next_state,
            reward=reward,
            terminated=terminated,
            truncated=truncated,
            context=context,
            next_obs=next_state * 2.0,
        )

        done = terminated | truncated
        state = next_state.copy()
        state[done] += 50.0  # discontinuous reset jump
        ep_id[done] += 1

    assert buffer.ready
    assert len(buffer) == 16

    batch = buffer.sample_windows(300)
    s0 = np.asarray(batch.initial_state)[:, 0]
    next_s = np.asarray(batch.next_states)[..., 0]
    rewards = np.asarray(batch.rewards)
    term = np.asarray(batch.terminated)
    valid = np.asarray(batch.valid)
    obs = np.asarray(batch.obs)[..., 0]

    assert next_s.shape == (300, 4)
    assert batch.context.shape == (300, 1)

    # First step in every window is always valid (even if that transition terminates).
    valid_mask = valid > 0.5
    term_mask = term > 0.5
    np.testing.assert_array_equal(valid[:, 0], 1.0)
    assert np.any(~valid_mask)
    assert np.any(term_mask & valid_mask)

    # Every valid step j has next_s[j] == s0 + (j + 1) — no reset jump or ring wraparound!
    expected = s0[:, None] + np.arange(1, 5, dtype=np.float32)[None, :]
    np.testing.assert_allclose(next_s[valid_mask], expected[valid_mask])
    np.testing.assert_allclose(rewards[valid_mask], next_s[valid_mask] * 0.1)
    np.testing.assert_allclose(obs[valid_mask], next_s[valid_mask] * 2.0)

    # Valid mask is monotonically non-increasing along time.
    assert np.all(np.diff(valid, axis=1) <= 0.0)

    # sample_starts returns aligned (s_0, context) pairs.
    starts_s, starts_ctx = buffer.sample_starts(64)
    assert starts_s.shape == (64, 1)
    assert starts_ctx.shape == (64, 1)


def _tree_max_diff(a: nnx.State, b: nnx.State) -> float:
    return max(
        float(jnp.abs(x - y).max())
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b), strict=True)
    )


def test_agent_observe_train_and_grad_isolation() -> None:
    """End-to-end predict/observe/train loop with warmup, WM/policy updates, and frozen WM in BPTT."""
    for ctx_dim, learned_obs in ((0, False), (3, True)):
        cfg = SuperMimicConfig(
            state_dim=12,
            obs_dim=8,
            action_dim=4,
            context_dim=ctx_dim,
            dynamics_hidden_dims=(32, 32),
            head_hidden_dims=(16,),
            actor_hidden_dims=(16, 16),
            critic_hidden_dims=(16, 8),
            learned_obs_head=learned_obs,
            window_length=4,
            imagination_horizon=4,
            critic_epochs=2,
            critic_num_minibatches=2,
        )
        agent = SuperMimicAgent(
            cfg,
            seed=0,
            replay_capacity=64,
            wm_batch_size=8,
            wm_batches_per_update=2,
            policy_batch_size=8,
            learning_starts=12,
        )

        rng = np.random.default_rng(1)
        num_envs = 4
        state = rng.normal(size=(num_envs, cfg.state_dim)).astype(np.float32)

        # Before learning_starts (12 steps = 3 vector steps), train() is a no-op.
        for _ in range(2):
            actions = agent.predict(state[:, : cfg.resolved_obs_dim])
            assert actions.shape == (num_envs, cfg.action_dim)
            next_state = state + 0.1 * rng.normal(size=state.shape).astype(np.float32)
            ctx = (
                rng.normal(size=(num_envs, ctx_dim)).astype(np.float32)
                if ctx_dim > 0
                else None
            )
            agent.observe(
                state,
                actions,
                next_state,
                reward=np.zeros(num_envs, dtype=np.float32),
                terminated=np.zeros(num_envs, dtype=bool),
                truncated=np.zeros(num_envs, dtype=bool),
                context=ctx,
                next_obs=next_state[:, : cfg.resolved_obs_dim] if learned_obs else None,
            )
            state = next_state

        early = agent.train(num_updates=1)
        assert early["updates"] == 0
        assert early["env_steps"] == 8

        # Push enough transitions to satisfy both learning_starts=12 and window_length=4.
        for _ in range(3):
            actions = agent.predict(state[:, : cfg.resolved_obs_dim])
            next_state = state + 0.1 * rng.normal(size=state.shape).astype(np.float32)
            ctx = (
                rng.normal(size=(num_envs, ctx_dim)).astype(np.float32)
                if ctx_dim > 0
                else None
            )
            agent.observe(
                state,
                actions,
                next_state,
                reward=rng.normal(size=(num_envs,)).astype(np.float32),
                terminated=np.zeros(num_envs, dtype=bool),
                truncated=np.zeros(num_envs, dtype=bool),
                context=ctx,
                next_obs=next_state[:, : cfg.resolved_obs_dim] if learned_obs else None,
            )
            state = next_state

        wm_before = jax.tree.map(jnp.copy, nnx.state(agent.world_model, nnx.Param))
        act_before = jax.tree.map(jnp.copy, nnx.state(agent.actor, nnx.Param))
        cri_before = jax.tree.map(jnp.copy, nnx.state(agent.critic, nnx.Param))

        metrics = agent.train(num_updates=2)
        assert metrics["updates"] == 2
        assert metrics["wm_steps"] == 4  # 2 updates * wm_batches_per_update=2
        assert metrics["policy_steps"] == 2
        assert metrics["gradient_steps"] == 2
        assert metrics["actor/grad_norm"] > 0.0
        assert _tree_max_diff(wm_before, nnx.state(agent.world_model, nnx.Param)) > 0.0
        assert _tree_max_diff(act_before, nnx.state(agent.actor, nnx.Param)) > 0.0
        assert _tree_max_diff(cri_before, nnx.state(agent.critic, nnx.Param)) > 0.0

        # Direct update_policy leaves WM parameters untouched.
        wm_snap = jax.tree.map(jnp.copy, nnx.state(agent.world_model, nnx.Param))
        s0, ctx_sample = agent.replay.sample_starts(8)
        agent.update_policy(s0, ctx_sample)
        assert np.isclose(
            _tree_max_diff(wm_snap, nnx.state(agent.world_model, nnx.Param)),
            0.0,
            atol=0.0,
        )


def test_checkpoint_roundtrip(tmp_path: Path) -> None:
    """Saved SuperMimic checkpoints restore exact weights and tuple config fields."""
    cfg = SuperMimicConfig(
        state_dim=10,
        obs_dim=6,
        action_dim=4,
        context_dim=2,
        dynamics_hidden_dims=(32, 32),
        head_hidden_dims=(16,),
        actor_hidden_dims=(16, 16),
        critic_hidden_dims=(16, 8),
    )
    agent = SuperMimicAgent(cfg, seed=7)
    ckpt_dir = tmp_path / "00000100"
    save_checkpoint(
        ckpt_dir,
        {
            "world_model": agent.world_model,
            "actor": agent.actor,
            "critic": agent.critic,
        },
        agent.config,
        {"env_steps": 100},
    )
    models, metadata = load_checkpoint(ckpt_dir)
    assert metadata["env_steps"] == 100
    assert models["world_model"].cfg == cfg
    for name, orig in (
        ("world_model", agent.world_model),
        ("actor", agent.actor),
        ("critic", agent.critic),
    ):
        assert np.isclose(
            _tree_max_diff(nnx.state(orig, nnx.Param), nnx.state(models[name], nnx.Param)),
            0.0,
            atol=0.0,
        )
