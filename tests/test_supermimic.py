"""Tests for SuperMimic's replay buffer, world model, and agent."""

from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from supermimic import (
    ReplayBuffer,
    SuperMimicAgent,
    SuperMimicConfig,
    WMWindowBatch,
    load_checkpoint,
    save_checkpoint,
)
from supermimic.wm import (
    EmpiricalNormalizer,
    _HiddenKernelParam,
    _make_lr_schedule,
    actor_objective,
    wm_objective,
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
    """Saved SuperMimic checkpoints restore exact weights, normalizer stats, and config."""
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
    rng = np.random.default_rng(11)
    # Populate running normalizer statistics before saving.
    agent.observe(
        state=rng.normal(loc=3.0, scale=2.0, size=(8, cfg.state_dim)).astype(np.float32),
        action=rng.uniform(-1.0, 1.0, size=(8, cfg.action_dim)).astype(np.float32),
        next_state=rng.normal(loc=3.0, scale=2.0, size=(8, cfg.state_dim)).astype(np.float32),
        reward=np.zeros(8, dtype=np.float32),
        terminated=np.zeros(8, dtype=bool),
        truncated=np.zeros(8, dtype=bool),
        context=np.zeros((8, cfg.context_dim), dtype=np.float32),
    )
    assert np.isclose(float(agent.world_model.state_normalizer.count[...]), 8.0)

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
            _tree_max_diff(nnx.state(orig), nnx.state(models[name])),
            0.0,
            atol=0.0,
        )


def test_empirical_normalizer_matches_exact_moments() -> None:
    """Sequential Welford batch updates match exact concatenated mean/var/std."""
    rng = np.random.default_rng(42)
    b1 = rng.normal(loc=2.5, scale=0.7, size=(7, 5)).astype(np.float32)
    b2 = rng.normal(loc=-1.0, scale=3.2, size=(13, 5)).astype(np.float32)
    b3 = rng.normal(loc=0.5, scale=1.4, size=(1, 5)).astype(np.float32)

    norm = EmpiricalNormalizer(5, eps=1e-2)
    for b in (b1, b2, b3):
        norm.update(jnp.asarray(b))

    all_data = np.concatenate([b1, b2, b3], axis=0)
    np.testing.assert_allclose(np.asarray(norm.count[...]), float(len(all_data)))
    np.testing.assert_allclose(
        np.asarray(norm.mean[...]), all_data.mean(axis=0), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(norm.var[...]), all_data.var(axis=0), rtol=1e-5, atol=1e-5
    )
    np.testing.assert_allclose(
        np.asarray(norm.std[...]), all_data.std(axis=0), rtol=1e-5, atol=1e-5
    )


def test_wm_loss_channel_mean_and_detached_heads() -> None:
    """State loss is averaged over state dims and head losses do not pollute dynamics grads."""
    cfg = SuperMimicConfig(
        state_dim=10,
        action_dim=3,
        dynamics_hidden_dims=(16, 16),
        head_hidden_dims=(16,),
        normalize_inputs=False,
        detach_wm_heads=True,
    )
    agent = SuperMimicAgent(cfg, seed=0)
    batch = WMWindowBatch(
        initial_state=jnp.zeros((4, 10), dtype=jnp.float32),
        actions=jnp.ones((4, 3, 3), dtype=jnp.float32),
        next_states=jnp.full((4, 3, 10), 2.0, dtype=jnp.float32),
        rewards=jnp.full((4, 3), 5.0, dtype=jnp.float32),
        terminated=jnp.zeros((4, 3), dtype=jnp.float32),
        context=jnp.zeros((4, 0), dtype=jnp.float32),
        valid=jnp.array([[1, 1, 0], [1, 0, 0], [1, 1, 1], [1, 1, 1]], dtype=jnp.float32),
    )

    # Verify state_loss equals channel-mean MSE (not channel-sum).
    preds = agent.world_model.unroll(
        batch.initial_state, batch.actions, batch.context, valid=batch.valid
    )
    losses = agent.world_model.loss_fn(preds, batch, cfg)
    mask = np.asarray(batch.valid) > 0.5
    err_sq = np.mean((np.asarray(preds.next_states) - np.asarray(batch.next_states)) ** 2, axis=-1)
    np.testing.assert_allclose(float(losses.state_loss), float(err_sq[mask].mean()), rtol=1e-5)

    # Verify reward/term loss gradients do not leak into dynamics when detach_wm_heads=True.
    _, grads_base = nnx.value_and_grad(wm_objective, argnums=0, has_aux=True)(
        agent.world_model, batch
    )
    agent.world_model.cfg = SuperMimicConfig(
        state_dim=10,
        action_dim=3,
        dynamics_hidden_dims=(16, 16),
        head_hidden_dims=(16,),
        normalize_inputs=False,
        detach_wm_heads=True,
        reward_loss_weight=100.0,
        term_loss_weight=100.0,
    )
    _, grads_scaled = nnx.value_and_grad(wm_objective, argnums=0, has_aux=True)(
        agent.world_model, batch
    )
    assert np.isclose(
        _tree_max_diff(grads_base["dynamics"], grads_scaled["dynamics"]), 0.0, atol=0.0
    )
    assert _tree_max_diff(grads_base["reward_head"], grads_scaled["reward_head"]) > 0.0


def test_muon_split_and_lr_schedule_scaling() -> None:
    """Muon tags only hidden linear kernels and scales WM cosine decay by wm_batches_per_update."""
    cfg = SuperMimicConfig(
        state_dim=8,
        action_dim=3,
        dynamics_hidden_dims=(16, 16, 16),
        head_hidden_dims=(16,),
        actor_hidden_dims=(16, 16),
        critic_hidden_dims=(16, 8),
        lr_decay_steps=100,
        optimizer="muon",
    )
    agent = SuperMimicAgent(cfg, seed=0, wm_batches_per_update=5)

    # Dynamics (16, 16, 16) has 2 hidden kernels; actor (16, 16) has 1; critic (16, 8) has 1.
    assert len(jax.tree.leaves(nnx.state(agent.world_model.dynamics, _HiddenKernelParam))) == 2
    assert len(jax.tree.leaves(nnx.state(agent.world_model.reward_head, _HiddenKernelParam))) == 0
    assert len(jax.tree.leaves(nnx.state(agent.actor, _HiddenKernelParam))) == 1
    assert len(jax.tree.leaves(nnx.state(agent.critic, _HiddenKernelParam))) == 1

    # With lr_decay_steps=100 and wm_batches_per_update=5, WM schedule decays over 500 steps.
    wm_sched = _make_lr_schedule(2e-4, 100, 0.03, step_multiplier=5)
    actor_sched = _make_lr_schedule(2e-4, 100, 0.03, step_multiplier=1)
    assert callable(wm_sched) and callable(actor_sched)
    np.testing.assert_allclose(
        np.asarray(wm_sched(250)), np.asarray(actor_sched(50)), rtol=1e-6
    )

    # Constant LR when lr_decay_steps is None (official default).
    const_lr = _make_lr_schedule(2e-4, None, 0.03, step_multiplier=5)
    assert not callable(const_lr)
    assert np.isclose(const_lr, 2e-4)


def test_value_and_reward_clamping_and_unsquashed_actions() -> None:
    """reward_max/value_max clamp imagined returns, and squash_actions=False removes tanh."""
    cfg = SuperMimicConfig(
        state_dim=6,
        action_dim=2,
        dynamics_hidden_dims=(16, 16),
        head_hidden_dims=(16,),
        actor_hidden_dims=(16, 16),
        critic_hidden_dims=(16, 8),
        discount=0.9,
        reward_max=0.5,  # resolved_value_max = 0.5 / 0.1 = 5.0
        imagination_horizon=4,
        squash_actions=False,
        optimizer="adam",
    )
    assert np.isclose(cfg.resolved_value_max or 0.0, 5.0)
    agent = SuperMimicAgent(cfg, seed=3)

    # Force huge positive reward_head and critic biases to test clamping.
    rew_out = agent.world_model.reward_head.layers[-1]
    cri_out = agent.critic.net.layers[-1]
    act_out = agent.actor.net.layers[-1]
    assert isinstance(rew_out, nnx.Linear) and rew_out.bias is not None
    assert isinstance(cri_out, nnx.Linear) and cri_out.bias is not None
    assert isinstance(act_out, nnx.Linear) and act_out.bias is not None
    rew_out.bias[...] = jnp.array([100.0])
    cri_out.bias[...] = jnp.array([1000.0])
    act_out.bias[...] = jnp.array([5.0, -5.0])

    # Unsquashed actor outputs exceed [-1, 1].
    act = np.asarray(agent.actor(jnp.zeros((2, 6), dtype=jnp.float32)))
    assert np.max(np.abs(act)) > 1.5

    neg_ret, (rollout, imagined_return) = actor_objective(
        agent.actor,
        agent.world_model,
        agent.critic,
        jnp.zeros((4, 6), dtype=jnp.float32),
        jnp.zeros((4, 0), dtype=jnp.float32),
        horizon=4,
        key=jax.random.key(0),
    )
    assert np.all(np.asarray(rollout.rewards) <= 0.5 + 1e-6)
    # Max possible return over any horizon with r <= 0.5 and V <= 5.0 is 5.0.
    assert float(imagined_return) <= 5.0 + 1e-5
    assert np.isclose(float(neg_ret), -float(imagined_return))


@pytest.mark.parametrize("replay_device", ["cpu", "device"])
def test_supermimic_replay_devices_and_bfloat16(
    replay_device: Literal["cpu", "device"],
) -> None:
    """Both CPU and device replay buffers + bfloat16 compute train all models cleanly."""
    cfg = SuperMimicConfig(
        state_dim=8,
        action_dim=3,
        dynamics_hidden_dims=(16, 16),
        head_hidden_dims=(16,),
        actor_hidden_dims=(16, 16),
        critic_hidden_dims=(16, 8),
        window_length=3,
        imagination_horizon=4,
        critic_epochs=2,
        critic_num_minibatches=2,
        dtype="bfloat16",
    )
    agent = SuperMimicAgent(
        cfg,
        seed=5,
        replay_capacity=32,
        wm_batch_size=4,
        wm_batches_per_update=2,
        policy_batch_size=4,
        learning_starts=4,
        replay_device=replay_device,
    )
    models = (agent.world_model, agent.actor, agent.critic)
    before = [
        [np.asarray(x).copy() for x in jax.tree.leaves(nnx.state(m, nnx.Param))]
        for m in models
    ]

    state = jnp.zeros((2, 8), dtype=jnp.float32)
    for step in range(5):
        action = agent.predict(state)
        next_state = state + 0.1
        agent.observe(
            state,
            action,
            next_state,
            jnp.array([0.5, -0.2], dtype=jnp.float32),
            jnp.array([step == 3, False]),
            jnp.array([False, step == 4]),
        )
        state = next_state

    metrics = agent.train(num_updates=2)
    assert metrics["updates"] == 2
    assert metrics["wm_steps"] == 4
    assert metrics["policy_steps"] == 2
    assert metrics["replay_size"] == 10
    assert all(np.isfinite(value) for value in metrics.values())
    for old, model in zip(before, models, strict=True):
        after = [np.asarray(x) for x in jax.tree.leaves(nnx.state(model, nnx.Param))]
        assert any(not np.array_equal(a, b) for a, b in zip(old, after, strict=True))
