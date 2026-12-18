import chex
import jax
import jax.numpy as jnp
import optax
from einops import rearrange
from flax import nnx
from jaxtyping import Array, Float, Shaped

from dreamer.norm import make_norm
from dreamer.preprocessing import get_bins, symexp, symlog, twohot_decode
from dreamer.wm.rssm import RSSMOut

from .config import DreamerBatch, DreamerConfig, DreamerWMLosses, DreamerWMOut
from .losses import compute_balanced_kl, nll, twohot_loss
from .rssm import RSSM, Decoder, Encoder, StateDecoder, StateEncoder


def _make_wm_head(
    cfg: DreamerConfig,
    in_dim: int,
    out_dim: int,
    rngs: nnx.Rngs,
    *,
    zero_init: bool = False,
) -> nnx.Module:
    """Build a world-model prediction head: single Linear (legacy) or N-hidden-layer MLP."""
    if cfg.wm_head_layers <= 0:
        return nnx.Linear(in_dim, out_dim, rngs=rngs, dtype=cfg.dtype)

    layers = []
    cur_dim = in_dim
    hidden = cfg.wm_head_hidden_dim
    for _ in range(cfg.wm_head_layers):
        layers.append(nnx.Linear(cur_dim, hidden, rngs=rngs, dtype=cfg.dtype))
        norm = make_norm(
            cfg.norm, hidden, num_groups=cfg.norm_groups, dtype=cfg.dtype, rngs=rngs
        )
        if norm is not None:
            layers.append(norm)
        layers.append(cfg.activation_fn)
        cur_dim = hidden

    head_kwargs = (
        {"kernel_init": nnx.initializers.zeros_init()} if zero_init else {}
    )
    layers.append(
        nnx.Linear(cur_dim, out_dim, rngs=rngs, dtype=jnp.float32, **head_kwargs)
    )
    return nnx.Sequential(*layers)


class DreamerWM(nnx.Module):
    def __init__(self, cfg: DreamerConfig, *, rngs: nnx.Rngs) -> None:
        self.cfg = cfg

        if cfg.observation_type == "image":
            self.encoder = Encoder(cfg=cfg, rngs=rngs)
            self.decoder = Decoder(cfg=cfg, rngs=rngs)
        else:
            self.encoder = StateEncoder(cfg=cfg, rngs=rngs)
            self.decoder = StateDecoder(cfg=cfg, rngs=rngs)
        self.rssm = RSSM(cfg=cfg, rngs=rngs)

        state_dims = cfg.wm_hidden_dim + cfg.latent_dim
        self.joint_latent_norm = make_norm(
            cfg.norm,
            state_dims,
            num_groups=cfg.norm_groups,
            dtype=cfg.dtype,
            rngs=rngs,
        )
        self.continue_pred = _make_wm_head(cfg, state_dims, 1, rngs=rngs)
        self.reward_pred = _make_wm_head(
            cfg, state_dims, cfg.reward_encoding_bins, rngs=rngs, zero_init=True
        )

        self.reward_bins = symexp(
            get_bins(cfg.reward_encoding_bins, cfg.reward_encoding_max_exp)
        )

    def _predict_reward_and_continue(
        self, joint_latent: Shaped[Array, "Batch Time Latent+Hidden"]
    ) -> tuple[Shaped[Array, "B T K"], Shaped[Array, "B T"]]:
        if self.joint_latent_norm is not None:
            joint_latent = self.joint_latent_norm(joint_latent)
        cont = self.continue_pred(joint_latent)
        reward = self.reward_pred(joint_latent)

        # Remove singleton final dimension. Note we're returning `cont` as logits instead of
        # passing it through a sigmoid for more numerically stable loss computation.
        cont = rearrange(cont, "... 1 -> ...")
        # Cast to float32 - these will get exponentiated during the encoding, so best
        # to be high precision.
        return reward.astype(jnp.float32), cont.astype(jnp.float32)

    def decode_reward_logits(
        self, logits: Float[Array, "... R"]
    ) -> Float[Array, "..."]:
        """Takes reward logits and converts them into"""
        return twohot_decode(jax.nn.softmax(logits), self.reward_bins)

    def decode_state(
        self, joint_latent: Shaped[Array, "... Latent+Hidden"]
    ) -> Float[Array, "... D"]:
        """Decode a state vector from joint latent in raw (un-symlogged) space."""
        pred = self.decoder(joint_latent).astype(jnp.float32)
        if self.cfg.symlog_states:
            return symexp(jnp.clip(pred, -20.0, 20.0))
        return pred

    def __call__(
        self, input: DreamerBatch, initial_state: tuple[Array, Array]
    ) -> DreamerWMOut:
        embedding = self.encoder(input.observation)
        wm_pred = self.rssm(embedding, input.prev_action, input.is_first, initial_state)

        joint_latent = wm_pred.joint_latent
        observation_pred = self.decoder(joint_latent)
        reward_pred, cont_pred = self._predict_reward_and_continue(joint_latent)
        return DreamerWMOut(
            observation=observation_pred,
            reward=reward_pred,
            cont=cont_pred,
            latent_prior=wm_pred.prior,
            latent_posterior=wm_pred.posterior,  # pyrefly: ignore - this will always be here
            latent_sample=wm_pred.latent_sample,
            hidden=wm_pred.hidden,
        )

    def run_rssm(
        self, input: DreamerBatch, initial_state: tuple[Array, Array]
    ) -> RSSMOut:
        embedding = self.encoder(input.observation)
        return self.rssm(embedding, input.prev_action, input.is_first, initial_state)

    def init_imagination_state(
        self,
        observation: Shaped[Array, "B H W C"] | Shaped[Array, "B D"],
    ) -> RSSMOut:
        chex.assert_rank(observation, 4 if self.cfg.observation_type == "image" else 2)

        embedding = self.encoder(observation)
        return self.rssm.init_imagination(embedding)

    def imagine_step(
        self,
        imagination_state: RSSMOut,
        action: Shaped[Array, "Batch ActionDim"],
    ) -> RSSMOut:
        """Execute a step of 'imagination' purely within the world model"""
        chex.assert_rank(action, 2)  # don't want a time dimension
        return self.rssm.imagine_step(imagination_state, action)

    @staticmethod
    def loss_fn(
        preds: DreamerWMOut,
        x: DreamerBatch,
        cfg: DreamerConfig,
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
