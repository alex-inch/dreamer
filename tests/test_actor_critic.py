import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

from dreamer.actor_critic import (
    Actor,
    Critic,
    ReturnScaleState,
    compute_step_weights,
    compute_td_lambda_returns,
    update_return_scale,
)
from dreamer.wm import DreamerConfig
from dreamer.wm.rssm import RSSMOut


@pytest.mark.parametrize("dtype", ["float32", "bfloat16", "float16"])
def test_actor_and_critic_return_bounded_actions_and_scalar_values(dtype):
    cfg = DreamerConfig(
        wm_hidden_dim=4,
        num_latent_dists=2,
        num_latent_classes=2,
        agent_hidden_dim=8,
        dtype=dtype,
    )
    actor = Actor(cfg, nnx.Rngs(0))
    critic = Critic(cfg, nnx.Rngs(1))
    state = RSSMOut(
        hidden=jnp.zeros((2, 3, 4), dtype=dtype),
        latent_sample=jnp.zeros((2, 3, 4), dtype=dtype),
        prior=jnp.zeros((2, 3, 2, 2), dtype=dtype),
    )
    action_dist = actor(state.joint_latent)
    values = critic(state.joint_latent)
    actions = action_dist.sample(seed=jax.random.key(0))
    assert actions.shape == (2, 3, 3)
    assert values.shape == (2, 3)
    assert action_dist.entropy().shape == (2, 3)
    assert actions.dtype == values.dtype == action_dist.entropy().dtype == jnp.float32
    assert action_dist.loc.dtype == action_dist.scale.dtype == jnp.float32
    assert np.all(np.asarray(actions) >= -1)
    assert np.all(np.asarray(actions) <= 1)


def test_actor_extreme_outputs_keep_finite_bounded_parameters_and_gradients():
    cfg = DreamerConfig(
        wm_hidden_dim=4, num_latent_dists=2, num_latent_classes=2, agent_hidden_dim=8
    )
    actor = Actor(cfg, nnx.Rngs(0))
    head = actor.actor_net.layers[-1]
    head.kernel[...] = jnp.zeros_like(head.kernel[...])
    head.bias[...] = jnp.array([-1000.0, 0.0, 1000.0, -1000.0, 0.0, 1000.0])
    features = jnp.zeros((2, 3, cfg.latent_dim + cfg.wm_hidden_dim))

    distribution = actor(features)
    assert np.all(np.asarray(distribution.loc) >= -1)
    assert np.all(np.asarray(distribution.loc) <= 1)
    assert np.all(np.asarray(distribution.scale) >= 0.1)
    assert np.all(np.asarray(distribution.scale) <= 2.1)

    @nnx.jit
    @nnx.value_and_grad
    def objective(policy):
        dist = policy(features)
        return dist.entropy().mean() + dist.sample(seed=jax.random.key(0)).mean()

    value, gradients = objective(actor)
    assert np.isfinite(value)
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(gradients))


def reference_td_lambda(rewards, continues, values, discount, lam):
    """Explicitly mix every n-step return at every starting time step."""
    batch_size, length = rewards.shape
    result = np.zeros_like(rewards)

    for batch in range(batch_size):
        for start in range(length):
            horizon = length - start
            n_step_returns = []
            discounted_continuation = 1.0
            reward_sum = 0.0

            for n in range(1, horizon + 1):
                step = start + n - 1
                reward_sum += discounted_continuation * rewards[batch, step]
                discounted_continuation *= discount * continues[batch, step]
                n_step_returns.append(
                    reward_sum + discounted_continuation * values[batch, start + n]
                )

            for n in range(1, horizon):
                result[batch, start] += (
                    (1 - lam) * lam ** (n - 1) * n_step_returns[n - 1]
                )
            result[batch, start] += lam ** (horizon - 1) * n_step_returns[-1]

    return result


def test_td_lambda_scan_matches_explicit_n_step_returns():
    cfg = DreamerConfig(discount=0.93, td_lambda=0.7)
    rewards = np.array(
        [[1.0, -0.5, 2.0, 0.25], [-1.0, 0.75, 0.5, 1.5]], dtype=np.float32
    )
    continues = np.array([[1.0, 1.0, 1.0, 1.0], [1.0, 0.0, 1.0, 1.0]], dtype=np.float32)
    values = np.array(
        [[0.2, 1.5, -0.3, 0.8, 2.0], [0.4, -0.7, 1.2, 0.1, -1.0]],
        dtype=np.float32,
    )

    actual = compute_td_lambda_returns(
        cfg, jnp.asarray(rewards), jnp.asarray(continues), jnp.asarray(values)
    )
    expected = reference_td_lambda(
        rewards, continues, values, cfg.discount, cfg.td_lambda
    )

    assert actual.shape == rewards.shape
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_return_scale_tracks_percentile_range_with_floor_and_stop_gradient():
    state = ReturnScaleState.init()
    large = jnp.linspace(0.0, 100.0, 101).reshape(1, -1)
    expected_range = float(np.percentile(large, 95) - np.percentile(large, 5))

    # Step 1 bias correction matches the batch range immediately.
    state, scale = update_return_scale(state, large, decay=0.99)
    np.testing.assert_allclose(scale, expected_range, rtol=1e-5)
    assert int(state.step) == 1

    # Small return spreads are floored at 1.0.
    small = jnp.linspace(0.0, 0.2, 21).reshape(1, -1)
    _, small_scale = update_return_scale(ReturnScaleState.init(), small, decay=0.99)
    np.testing.assert_allclose(small_scale, 1.0)

    # Scaling divides actor reward_loss without flowing gradients through scale or scaling targets.
    cfg = DreamerConfig(
        wm_hidden_dim=4, num_latent_dists=2, num_latent_classes=2, agent_hidden_dim=8
    )
    dist = Actor(cfg, nnx.Rngs(0))(jnp.zeros((1, 4, 8)))
    rewards = jnp.array([[10.0, 20.0, 30.0, 40.0]])
    continues = jnp.ones((1, 4))
    values = jnp.zeros((1, 5))
    unscaled, raw_targets, _ = Actor.loss_fn(cfg, rewards, continues, values, dist)
    scaled, scaled_targets, _ = Actor.loss_fn(
        cfg, rewards, continues, values, dist, return_scale=scale
    )
    np.testing.assert_allclose(scaled.reward_loss, unscaled.reward_loss / scale, rtol=1e-5)
    np.testing.assert_allclose(scaled_targets, raw_targets)
    grad_wrt_scale = jax.grad(
        lambda s: Actor.loss_fn(
            cfg, rewards, continues, values, dist, return_scale=s
        )[0].loss
    )(scale)
    np.testing.assert_array_equal(grad_wrt_scale, 0.0)


def test_diagnostic_loss_contributions_average_to_training_losses():
    cfg = DreamerConfig(wm_hidden_dim=4, num_latent_dists=2, num_latent_classes=2, agent_hidden_dim=8)
    actor = Actor(cfg, nnx.Rngs(0))
    distribution = actor(jnp.zeros((2, 3, 8)))
    rewards = jnp.array([[1.0, 2.0, -0.1], [0.0, 0.5, 1.0]])
    continues = jnp.array([[1.0, 0.9, 0.0], [1.0, 1.0, 1.0]])
    values = jnp.ones((2, 4))
    average, targets, weights = Actor.loss_fn(cfg, rewards, continues, values, distribution)
    contributions, _, _ = Actor.loss_fn(cfg, rewards, continues, values, distribution, per_step=True)
    np.testing.assert_allclose(contributions.loss.mean(), average.loss, rtol=1e-6)
    critic = Critic(cfg, nnx.Rngs(1))
    features = jnp.ones((2, 3, 8))
    critic_average = critic.loss_fn(features, targets, weights)
    critic_contributions = critic.loss_fn(features, targets, weights, per_step=True)
    np.testing.assert_allclose(critic_contributions.mean(), critic_average, rtol=1e-6)


def test_critic_starts_at_zero_and_gradient_scale_is_independent_of_return_scale():
    cfg = DreamerConfig(wm_hidden_dim=4, num_latent_dists=2, num_latent_classes=2, agent_hidden_dim=8)
    critic = Critic(cfg, nnx.Rngs(1))
    features = jax.random.normal(jax.random.key(0), (2, 3, 8))
    weights = jnp.ones((2, 3))
    np.testing.assert_allclose(critic(features), 0.0, atol=1e-5)

    def grad_norm(target):
        grads = nnx.grad(lambda c: c.loss_fn(features, jnp.full((2, 3), target), weights))(critic)
        return optax.global_norm(grads)

    # Twohot cross-entropy gradients are bounded, unlike MSE's which grow with the target.
    assert grad_norm(1000.0) < 2 * grad_norm(10.0)


@pytest.mark.parametrize("critic_type", ["twohot", "symlog_mse", "mse"])
def test_critic_modes_and_slow_regularizer(critic_type):
    base_cfg = DreamerConfig(
        wm_hidden_dim=4,
        num_latent_dists=2,
        num_latent_classes=2,
        agent_hidden_dim=8,
        critic_type=critic_type,
        critic_slow_reg_weight=0.0,
    )
    reg_cfg = DreamerConfig(
        wm_hidden_dim=4,
        num_latent_dists=2,
        num_latent_classes=2,
        agent_hidden_dim=8,
        critic_type=critic_type,
        critic_slow_reg_weight=1.0,
    )
    critic = Critic(base_cfg, nnx.Rngs(1))
    reg_critic = Critic(reg_cfg, nnx.Rngs(1))
    features = jax.random.normal(jax.random.key(0), (2, 3, 8))
    targets = jnp.full((2, 3), 100.0)
    slow_targets = jnp.full((2, 3), 50.0)
    weights = jnp.ones((2, 3))

    vals = critic(features)
    assert vals.shape == (2, 3)
    assert vals.dtype == jnp.float32
    if critic_type in ("twohot", "symlog_mse"):
        np.testing.assert_allclose(vals, 0.0, atol=1e-5)

    base_loss = critic.loss_fn(features, targets, weights, slow_targets=slow_targets)
    slow_only_loss = critic.loss_fn(features, slow_targets, weights)
    reg_loss = reg_critic.loss_fn(features, targets, weights, slow_targets=slow_targets)
    np.testing.assert_allclose(reg_loss, base_loss + slow_only_loss, rtol=1e-5)

    # Check gradients are finite and symlog_mse keeps gradient scale logarithmic in target.
    grads = nnx.grad(
        lambda c: c.loss_fn(features, targets, weights, slow_targets=slow_targets)
    )(reg_critic)
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(grads))
    if critic_type == "symlog_mse":
        gn_10 = optax.global_norm(
            nnx.grad(lambda c: c.loss_fn(features, jnp.full((2, 3), 10.0), weights))(
                critic
            )
        )
        gn_1000 = optax.global_norm(
            nnx.grad(lambda c: c.loss_fn(features, jnp.full((2, 3), 1000.0), weights))(
                critic
            )
        )
        assert gn_1000 < 4 * gn_10


def test_critic_invalid_type_raises():
    cfg = DreamerConfig(critic_type="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="critic_type"):
        Critic(cfg, nnx.Rngs(0))


@pytest.mark.parametrize("lam", [0.0, 1.0])
def test_td_lambda_scan_matches_reference_at_lambda_endpoints(lam):
    cfg = DreamerConfig(discount=0.8, td_lambda=lam)
    rewards = np.array([[2.0, -1.0, 3.0], [0.5, 1.5, -2.0]], dtype=np.float32)
    continues = np.array([[1.0, 1.0, 1.0], [1.0, 0.0, 1.0]], dtype=np.float32)
    values = np.array(
        [[5.0, -0.25, 0.75, 4.0], [0.0, 2.0, -3.0, 1.0]], dtype=np.float32
    )

    actual = compute_td_lambda_returns(
        cfg, jnp.asarray(rewards), jnp.asarray(continues), jnp.asarray(values)
    )
    expected = reference_td_lambda(rewards, continues, values, cfg.discount, lam)

    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def test_terminal_start_cont_masks_weights_gradients_and_return_scale():
    continues = jnp.array([[1.0, 0.5, 1.0], [1.0, 1.0, 1.0]], dtype=jnp.float32)
    start_cont = jnp.array([1.0, 0.0], dtype=jnp.float32)
    weights = compute_step_weights(continues, discount=0.9, start_cont=start_cont)

    np.testing.assert_allclose(weights[0], [1.0, 0.9, 0.9 * 0.9 * 0.5], rtol=1e-6)
    np.testing.assert_array_equal(weights[1], 0.0)

    # Outlier returns from masked-out terminal starts do not affect return_scale.
    valid_returns = jnp.linspace(0.0, 10.0, 21, dtype=jnp.float32)[None, :]
    terminal_outlier = jnp.full((1, 21), 1e6, dtype=jnp.float32)
    combined = jnp.concatenate([valid_returns, terminal_outlier], axis=0)

    _, unmasked_scale = update_return_scale(
        ReturnScaleState.init(), valid_returns, decay=0.99
    )
    _, masked_scale = update_return_scale(
        ReturnScaleState.init(), combined, decay=0.99, valid_mask=start_cont
    )
    np.testing.assert_allclose(masked_scale, unmasked_scale, rtol=1e-5)

    # All-masked batch falls back cleanly without producing NaNs.
    _, empty_scale = update_return_scale(
        ReturnScaleState.init(),
        combined,
        decay=0.99,
        valid_mask=jnp.zeros(2, dtype=jnp.float32),
    )
    assert np.isfinite(empty_scale)
    np.testing.assert_allclose(empty_scale, 1.0)

    # Terminal-start trajectories contribute zero gradient to actor and critic losses.
    cfg = DreamerConfig(
        wm_hidden_dim=4, num_latent_dists=2, num_latent_classes=2, agent_hidden_dim=8
    )
    actor = Actor(cfg, nnx.Rngs(0))
    critic = Critic(cfg, nnx.Rngs(1))
    features = jnp.ones((2, 3, 8), dtype=jnp.float32)
    rewards = jnp.ones((2, 3), dtype=jnp.float32)
    values = jnp.ones((2, 4), dtype=jnp.float32)
    all_terminal = jnp.zeros(2, dtype=jnp.float32)

    actor_grads = nnx.grad(
        lambda a: Actor.loss_fn(
            cfg, rewards, continues, values, a(features), start_cont=all_terminal
        )[0].loss
    )(actor)
    for leaf in jax.tree.leaves(actor_grads):
        np.testing.assert_array_equal(leaf, 0.0)

    zero_weights = compute_step_weights(continues, discount=0.9, start_cont=all_terminal)
    critic_grads = nnx.grad(
        lambda c: c.loss_fn(features, rewards, zero_weights)
    )(critic)
    for leaf in jax.tree.leaves(critic_grads):
        np.testing.assert_array_equal(leaf, 0.0)


def test_reinforce_loss_matches_score_function_and_stops_non_policy_gradients():
    cfg = DreamerConfig(
        wm_hidden_dim=4,
        num_latent_dists=2,
        num_latent_classes=2,
        agent_hidden_dim=8,
        actor_grad="reinforce",
        actor_entropy_weight=1e-3,
    )
    actor = Actor(cfg, nnx.Rngs(0))
    features = jnp.linspace(-0.5, 0.5, 2 * 3 * 8, dtype=jnp.float32).reshape(2, 3, 8)
    rewards = jnp.array([[1.0, 2.0, -0.5], [0.0, 0.5, 1.5]], dtype=jnp.float32)
    continues = jnp.array([[1.0, 0.9, 1.0], [1.0, 1.0, 0.0]], dtype=jnp.float32)
    values = jnp.array(
        [[0.2, 0.5, 0.1, 0.4], [-0.3, 0.2, 0.6, 0.0]], dtype=jnp.float32
    )
    dist = actor(features)
    actions = dist.sample(seed=jax.random.key(7))
    scale = jnp.array(4.0, dtype=jnp.float32)

    losses, td_return, weights = Actor.loss_fn(
        cfg, rewards, continues, values, dist, actions=actions, return_scale=scale
    )
    per_step, _, _ = Actor.loss_fn(
        cfg,
        rewards,
        continues,
        values,
        dist,
        actions=actions,
        return_scale=scale,
        per_step=True,
    )
    expected_adv = (td_return - values[:, :-1]) / scale
    expected_reward_loss = -(weights * dist.log_prob(actions) * expected_adv)
    np.testing.assert_allclose(per_step.reward_loss, expected_reward_loss, rtol=1e-5)
    np.testing.assert_allclose(per_step.loss.mean(), losses.loss, rtol=1e-6)

    # Gradients must NOT flow through rewards, values, scale, or sampled actions.
    def loss_wrt_inputs(r, v, a, s):
        return Actor.loss_fn(
            cfg, r, continues, v, dist, actions=a, return_scale=s
        )[0].loss

    for g in jax.grad(loss_wrt_inputs, argnums=(0, 1, 2, 3))(
        rewards, values, actions, scale
    ):
        np.testing.assert_array_equal(g, 0.0)

    # Missing actions/values in REINFORCE mode raises ValueError.
    with pytest.raises(ValueError, match="REINFORCE"):
        Actor.loss_fn(cfg, rewards, continues, values, dist)

    # Terminal starts mask REINFORCE gradients to zero.
    all_terminal = jnp.zeros(2, dtype=jnp.float32)
    masked_grads = nnx.grad(
        lambda a: Actor.loss_fn(
            cfg,
            rewards,
            continues,
            values,
            a(features),
            actions=actions,
            start_cont=all_terminal,
        )[0].loss
    )(actor)
    for leaf in jax.tree.leaves(masked_grads):
        np.testing.assert_array_equal(leaf, 0.0)


def test_reinforce_actor_objective_detaches_imagination_dynamics_and_stays_finite():
    from dreamer.training import actor_objective
    from dreamer.wm import DreamerWM

    cfg = DreamerConfig(
        observation_type="state",
        state_dim=4,
        state_hidden_dim=8,
        state_embed_dim=8,
        wm_hidden_dim=4,
        num_latent_dists=2,
        num_latent_classes=2,
        agent_hidden_dim=8,
        reward_encoding_bins=7,
        actor_grad="reinforce",
        actor_entropy_weight=0.0,
    )
    wm = DreamerWM(cfg, rngs=nnx.Rngs(0))
    actor = Actor(cfg, rngs=nnx.Rngs(1))
    critic = Critic(cfg, rngs=nnx.Rngs(2))
    starts = RSSMOut(
        hidden=jnp.ones((2, 4), dtype=jnp.float32) * 0.1,
        latent_sample=jnp.zeros((2, 4), dtype=jnp.float32),
        prior=jnp.zeros((2, 2, 2), dtype=jnp.float32),
    )

    # With nonzero advantage, REINFORCE produces finite, nonzero actor gradients.
    (loss, _), grads = nnx.value_and_grad(actor_objective, has_aux=True)(
        actor, critic, wm, starts, ReturnScaleState.init(), 4, jax.random.key(0)
    )
    assert np.isfinite(loss)
    leaves = jax.tree.leaves(grads)
    assert all(np.isfinite(x).all() for x in leaves)
    assert any(np.any(np.abs(np.asarray(x)) > 0) for x in leaves)

    # Extreme actor outputs (boundary means/scales) keep REINFORCE gradients finite.
    head = actor.actor_net.layers[-1]
    head.kernel[...] = jnp.zeros_like(head.kernel[...])
    head.bias[...] = jnp.array([-1000.0, 0.0, 1000.0, -1000.0, 0.0, 1000.0])
    (ext_loss, _), ext_grads = nnx.value_and_grad(actor_objective, has_aux=True)(
        actor, critic, wm, starts, ReturnScaleState.init(), 4, jax.random.key(1)
    )
    assert np.isfinite(ext_loss)
    assert all(np.isfinite(x).all() for x in jax.tree.leaves(ext_grads))

    # When rewards and critic values are identically zero (zero advantage, zero entropy),
    # multi-step imagination must yield identically zero actor gradients (no dynamics leak).
    wm.reward_pred.kernel[...] = jnp.zeros_like(wm.reward_pred.kernel[...])
    wm.reward_pred.bias[...] = jnp.zeros_like(wm.reward_pred.bias[...])
    c_head = critic.critic_net.layers[-1]
    c_head.kernel[...] = jnp.zeros_like(c_head.kernel[...])
    c_head.bias[...] = jnp.zeros_like(c_head.bias[...])
    (_, _), zero_grads = nnx.value_and_grad(actor_objective, has_aux=True)(
        actor, critic, wm, starts, ReturnScaleState.init(), 4, jax.random.key(2)
    )
    for leaf in jax.tree.leaves(zero_grads):
        np.testing.assert_array_equal(leaf, 0.0)
