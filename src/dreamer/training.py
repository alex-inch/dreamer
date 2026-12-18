"""Run model forwards and imagination before computing the losses defined on each class."""

import jax.numpy as jnp
from jax.lax import stop_gradient as sg
from jaxtyping import Array, Float

from dreamer.actor_critic import (
    Actor,
    ActorLoss,
    Critic,
    ReturnScaleState,
    compute_td_lambda_returns,
    update_return_scale,
)
from dreamer.imagine import run_imagination_rollout
from dreamer.wm import DreamerBatch, DreamerWM
from dreamer.wm.config import DreamerWMLosses
from dreamer.wm.rssm import RSSMCarry, RSSMOut

type CriticData = tuple[
    Float[Array, "B T D"],
    Float[Array, "B T"],
    Float[Array, "B T"],
    Float[Array, "B T"],
]


def wm_objective(
    wm: DreamerWM, batch: DreamerBatch, initial_state: RSSMCarry
) -> tuple[Float[Array, ""], tuple[DreamerWMLosses, RSSMOut]]:
    preds = wm(batch, initial_state)
    losses = wm.loss_fn(preds, batch, wm.cfg)
    loss = (
        wm.cfg.kl_beta * losses.kl_loss
        + losses.continue_loss
        + losses.reward_loss
        + losses.reconstruction_loss
    )

    # Return these to avoid having to recompute them later in training steps.
    model_states = RSSMOut(
        hidden=preds.hidden,
        latent_sample=preds.latent_sample,
        prior=preds.latent_prior,
        posterior=preds.latent_posterior,
    )
    return loss, (losses, model_states)


def actor_objective(
    actor: Actor,
    target_critic: Critic,
    wm: DreamerWM,
    initial_states: RSSMOut,  # [B H], [B Z]
    return_scale_state: ReturnScaleState,
    horizon: int,
    key: Array,
    start_cont: Float[Array, " B"] | None = None,
    initial_obs: Float[Array, "B D"] | None = None,
    entropy_decay_steps: int = 0,
    entropy_decay_start_step: int = 0,
) -> tuple[
    Float[Array, ""],
    tuple[ActorLoss, CriticData, ReturnScaleState, Float[Array, ""]],
]:
    if entropy_decay_steps > 0:
        decay_len = max(1, entropy_decay_steps - entropy_decay_start_step)
        elapsed = (
            return_scale_state.step.astype(jnp.float32)
            - float(entropy_decay_start_step)
        )
        frac = jnp.clip(elapsed / float(decay_len), 0.0, 1.0)
        cosine = 0.5 * (1.0 + jnp.cos(jnp.pi * frac))
        entropy_weight: Float[Array, ""] | float = (
            actor.cfg.actor_entropy_min_weight
            + (actor.cfg.actor_entropy_weight - actor.cfg.actor_entropy_min_weight)
            * cosine
        )
    else:
        entropy_weight = actor.cfg.actor_entropy_weight

    rollout, rewards, conts = run_imagination_rollout(
        wm,
        actor,
        target_critic,
        sg(initial_states),
        horizon=horizon,
        key=key,
        stop_action_grad=actor.cfg.actor_grad == "reinforce",
        initial_obs=sg(initial_obs) if initial_obs is not None else None,
    )
    td_return = compute_td_lambda_returns(actor.cfg, rewards, conts, rollout.value)
    return_scale_state, return_scale = update_return_scale(
        return_scale_state,
        td_return,
        actor.cfg.return_scale_decay,
        valid_mask=start_cont,
    )
    losses, weights = actor.loss_from_returns(
        actor.cfg,
        td_return,
        conts,
        rollout.action_dist,
        actions=rollout.action,
        values=rollout.value[:, :-1],
        return_scale=return_scale,
        start_cont=start_cont,
        entropy_weight=entropy_weight,
    )
    # Split out the data for the critic to use in its loss function (targets stay unscaled).
    critic_data = (
        sg(rollout.features[:, :-1]),
        sg(td_return),
        weights,
        sg(rollout.value[:, :-1]),
    )
    # which contains all the terms for posterity
    return losses.loss, (losses, critic_data, return_scale_state, return_scale)


def critic_objective(
    critic: Critic,
    features: Float[Array, "B T D"],
    targets: Float[Array, "B T"],
    weights: Float[Array, "B T"],
    slow_targets: Float[Array, "B T"] | None = None,
) -> Float[Array, ""]:
    return critic.loss_fn(features, targets, weights, slow_targets=slow_targets)
