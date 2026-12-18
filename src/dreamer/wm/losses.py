import chex
import distrax
import einops
import jax
import jax.numpy as jnp
import optax
from jaxtyping import Array, Shaped

from dreamer.preprocessing import get_bins, symexp, symlog, twohot_encode
from dreamer.wm import DreamerConfig

from .config import DreamerWMLosses
from .world_model import DreamerBatch, DreamerWMOut


def nll(
    pred: Shaped[Array, "B T"] | Shaped[Array, "B T D"] | Shaped[Array, "B T H W C"],
    true: Shaped[Array, "B T"] | Shaped[Array, "B T D"] | Shaped[Array, "B T H W C"],
) -> Shaped[Array, ""]:
    "Computes the negative log likelihood for a unit Gaussian (i.e. the MSE)"
    # for numerical stability - ensure f32
    pred = pred.astype(jnp.float32)
    true = true.astype(jnp.float32)
    chex.assert_rank([true, pred], {2, 3, 5})

    # For Gaussians with unit covariance, the logprob is just the mean squared error,
    # and it's more efficient to compute that directly.
    mse = 0.5 * optax.losses.squared_error(pred, true)
    # Sum over observation dimensions.
    mse = einops.reduce(mse, "B T ... -> B T", reduction="sum")
    return mse.mean()


def _compute_kl(
    posterior: Shaped[Array, "B T N K"], prior: Shaped[Array, "B T N K"]
) -> Shaped[Array, "B T N"]:
    posterior_d = distrax.Categorical(logits=posterior.astype(jnp.float32))
    prior_d = distrax.Categorical(logits=prior.astype(jnp.float32))
    return posterior_d.kl_divergence(prior_d)  # type: ignore


def compute_balanced_kl(
    posterior: Shaped[Array, "B T N K"],
    prior: Shaped[Array, "B T N K"],
    alpha: float,
    free_nats: float = 0.0,
) -> Shaped[Array, ""]:
    """Compute the 'balanced KL' described in DreamerV2/V3. If alpha is 1, all the
    gradient will flow to the prior network, and none to the posterior. Vice-versa for alpha of 0.
    When ``free_nats > 0``, each per-timestep dynamics/representation KL sum is floored at
    ``free_nats`` (DreamerV3 free bits)."""
    sg = jax.lax.stop_gradient

    # Sum the KL over each of the N categorical distributions -> [B, T]
    kl_dyn = _compute_kl(sg(posterior), prior).sum(axis=-1)
    kl_rep = _compute_kl(posterior, sg(prior)).sum(axis=-1)
    if free_nats > 0.0:
        kl_dyn = jnp.maximum(kl_dyn, free_nats)
        kl_rep = jnp.maximum(kl_rep, free_nats)
    kl = alpha * kl_dyn + (1 - alpha) * kl_rep
    # Average over batch/time dims
    return kl.mean()


def twohot_loss(
    preds: DreamerWMOut, x: DreamerBatch, max_exp: int = 9
) -> Shaped[Array, ""]:
    "Compute the symexp categorical loss described in Dreamerv3."
    B = symexp(get_bins(n_bins=preds.reward.shape[-1], max_exp=max_exp))
    true_reward_encoded = twohot_encode(x.reward.astype(jnp.float32), B=B)
    reward_loss = optax.softmax_cross_entropy(preds.reward, true_reward_encoded)
    reward_loss = reward_loss.mean()
    return reward_loss


def dreamer_wm_loss_fn(
    preds: DreamerWMOut, x: DreamerBatch, cfg: DreamerConfig
) -> DreamerWMLosses:
    "Compute all the losses for the Dreamer world model, returning an object containing each one."
    chex.assert_rank(x.observation, 5 if cfg.observation_type == "image" else 3)

    target = x.observation
    if cfg.observation_type == "state" and cfg.symlog_states:
        target = symlog(target)
    reconstruction_loss = nll(preds.observation, target)
    continue_loss = optax.sigmoid_binary_cross_entropy(preds.cont, x.cont).mean()
    reward_loss = twohot_loss(preds, x, cfg.reward_encoding_max_exp)
    kl_loss = compute_balanced_kl(
        preds.latent_posterior,
        preds.latent_prior,
        cfg.kl_alpha,
        free_nats=cfg.kl_free_nats,
    )

    chex.assert_rank([reconstruction_loss, reward_loss, continue_loss, kl_loss], 0)

    return DreamerWMLosses(
        reconstruction_loss=reconstruction_loss,
        reward_loss=reward_loss,
        continue_loss=continue_loss,
        kl_loss=kl_loss,
    )
