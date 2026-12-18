import chex
import jax
import jax.numpy as jnp
import optax
from einops import pack
from flax import nnx
from jaxtyping import Array, Bool, Float, Int

from dreamer.norm import make_norm
from dreamer.preprocessing import get_bins, symexp, symlog, twohot_decode, twohot_encode
from dreamer.truncated_normal import TruncatedNormal

from .wm import DreamerConfig


@chex.dataclass
class ReturnScaleState:
    """EMA state for DreamerV3's 5th-95th inter-percentile return range."""

    low: Float[Array, ""]
    high: Float[Array, ""]
    step: Int[Array, ""]

    @classmethod
    def init(cls) -> "ReturnScaleState":
        return cls(
            low=jnp.array(0.0, dtype=jnp.float32),
            high=jnp.array(0.0, dtype=jnp.float32),
            step=jnp.array(0, dtype=jnp.int32),
        )


def update_return_scale(
    state: ReturnScaleState,
    returns: Float[Array, "Batch Time"],
    decay: float,
    valid_mask: Bool[Array, " Batch"] | Float[Array, " Batch"] | None = None,
) -> tuple[ReturnScaleState, Float[Array, ""]]:
    """Update the EMA of the 5th/95th return percentiles and return max(1, S)."""
    detached = jax.lax.stop_gradient(returns.astype(jnp.float32))
    if valid_mask is not None:
        # Exclude rollouts that started from a terminal state (valid_mask == 0) using
        # NaN masking so shapes stay static under JIT. Fall back to the previous EMA
        # bounds if every trajectory in the batch was masked out.
        mask = jax.lax.stop_gradient(jnp.asarray(valid_mask) > 0)
        masked_returns = jnp.where(mask[:, None], detached, jnp.nan)
        p5, p95 = jnp.nanpercentile(masked_returns, jnp.array([5.0, 95.0]))
        has_valid = jnp.any(mask)
        p5 = jnp.where(has_valid, p5, state.low)
        p95 = jnp.where(has_valid, p95, state.high)
    else:
        p5, p95 = jnp.percentile(detached, jnp.array([5.0, 95.0]))
    decay_f = jnp.asarray(decay, dtype=jnp.float32)
    low = decay_f * state.low + (1.0 - decay_f) * p5
    high = decay_f * state.high + (1.0 - decay_f) * p95
    step = state.step + 1
    # Bias correction so early steps aren't pulled toward 0.
    correction = 1.0 - decay_f**step
    scale = jnp.maximum(1.0, (high - low) / correction)
    return ReturnScaleState(low=low, high=high, step=step), scale


@chex.dataclass
class ActorLoss:
    reward_loss: Float[Array, "..."]
    entropy_loss: Float[Array, "..."]

    @property
    def loss(self) -> Float[Array, "..."]:
        return self.reward_loss + self.entropy_loss


def _agent_input_dim(cfg: DreamerConfig) -> int:
    base = cfg.latent_dim + cfg.wm_hidden_dim
    if not cfg.actor_critic_obs_skip:
        return base
    if cfg.observation_type != "state" or cfg.state_dim is None:
        raise ValueError(
            "actor_critic_obs_skip requires observation_type='state' and a known state_dim."
        )
    return base + cfg.state_dim


class Actor(nnx.Module):
    def __init__(self, cfg: DreamerConfig, rngs: nnx.Rngs) -> None:
        self.cfg = cfg
        input_dim = _agent_input_dim(cfg)
        norm = lambda d: make_norm(
            cfg.norm, d, num_groups=cfg.norm_groups, dtype=cfg.dtype, rngs=rngs
        )

        self.actor_net = nnx.Sequential(
            *(
                layer
                for layer in (
                    norm(input_dim),
                    nnx.Linear(
                        input_dim, cfg.agent_hidden_dim, dtype=cfg.dtype, rngs=rngs
                    ),
                    norm(cfg.agent_hidden_dim),
                    cfg.activation_fn,
                    nnx.Linear(
                        cfg.agent_hidden_dim,
                        cfg.agent_hidden_dim,
                        dtype=cfg.dtype,
                        rngs=rngs,
                    ),
                    norm(cfg.agent_hidden_dim),
                    cfg.activation_fn,
                    # Preserve precision of the action distribution parameters.
                    nnx.Linear(
                        cfg.agent_hidden_dim,
                        2 * cfg.action_dim,
                        dtype=jnp.float32,
                        rngs=rngs,
                    ),
                )
                if layer is not None
            )
        )

    def __call__(self, x: Float[Array, "... Z+H"]) -> TruncatedNormal:
        raw_mean, raw_std = jnp.split(self.actor_net(x), 2, axis=-1)
        lower = jnp.array(self.cfg.action_low, dtype=jnp.float32)
        upper = jnp.array(self.cfg.action_high, dtype=jnp.float32)
        midpoint = (lower + upper) / 2
        half_range = (upper - lower) / 2

        # Bound the parameters in normalized coordinates, then rescale.
        mean = midpoint + half_range * jnp.tanh(raw_mean)
        std_span = self.cfg.actor_max_std - self.cfg.actor_min_std
        std = half_range * (
            std_span * jax.nn.sigmoid(raw_std / 2) + self.cfg.actor_min_std
        )
        # Batch the bounds so the imagination scan stacks all distribution parameters consistently.
        return TruncatedNormal(
            mean,
            std,
            lower=jnp.broadcast_to(lower, mean.shape),
            upper=jnp.broadcast_to(upper, mean.shape),
        )

    @staticmethod
    def loss_from_returns(
        cfg: DreamerConfig,
        td_return: Float[Array, "Batch Time"],
        continues: Float[Array, "Batch Time"],
        action_dists: TruncatedNormal,  # Samples are shape [B T A]
        *,
        actions: Float[Array, "Batch Time Action"] | None = None,
        values: Float[Array, "Batch Time"] | None = None,
        return_scale: Float[Array, ""] | float = 1.0,
        start_cont: Float[Array, " Batch"] | None = None,
        entropy_weight: Float[Array, ""] | float | None = None,
        per_step: bool = False,
    ) -> tuple[ActorLoss, Float[Array, "Batch Time"]]:
        # The actor *maximises* the return, so we return the negative value,
        # which the optimiser will minimise, plus an entropy term to encourage exploration
        weights = compute_step_weights(continues, cfg.discount, start_cont=start_cont)
        scale = jax.lax.stop_gradient(jnp.asarray(return_scale, dtype=jnp.float32))
        if cfg.actor_grad == "dynamics":
            reward_loss = -(weights * td_return / scale)
        elif cfg.actor_grad == "reinforce":
            if actions is None or values is None:
                raise ValueError(
                    "REINFORCE actor loss requires `actions` and baseline `values`."
                )
            chex.assert_equal_shape((td_return, values))
            advantage = jax.lax.stop_gradient((td_return - values) / scale)
            log_probs = action_dists.log_prob(jax.lax.stop_gradient(actions))
            reward_loss = -(weights * log_probs * advantage)
        else:
            raise ValueError(f"Unknown actor_grad mode: {cfg.actor_grad!r}")
        ent_w = cfg.actor_entropy_weight if entropy_weight is None else entropy_weight
        entropy_loss = -ent_w * (weights * action_dists.entropy())
        if not per_step:
            reward_loss = reward_loss.mean()
            entropy_loss = entropy_loss.mean()

        return (
            ActorLoss(
                reward_loss=reward_loss,
                entropy_loss=entropy_loss,
            ),
            weights,
        )

    @staticmethod
    def loss_fn(
        cfg: DreamerConfig,
        rewards: Float[Array, "Batch Time"],
        continues: Float[Array, "Batch Time"],
        values: Float[Array, "Batch Time+1"],
        action_dists: TruncatedNormal,  # Samples are shape [B T A]
        *,
        actions: Float[Array, "Batch Time Action"] | None = None,
        return_scale: Float[Array, ""] | float = 1.0,
        start_cont: Float[Array, " Batch"] | None = None,
        per_step: bool = False,
    ) -> tuple[ActorLoss, Float[Array, "Batch Time"], Float[Array, "Batch Time"]]:
        # We need an extra value - one for each transition + the terminal value
        B, T = rewards.shape
        chex.assert_shape(continues, (B, T))
        chex.assert_shape(values, (B, T + 1))

        td_return = compute_td_lambda_returns(cfg, rewards, continues, values)
        losses, weights = Actor.loss_from_returns(
            cfg,
            td_return,
            continues,
            action_dists,
            actions=actions,
            values=values[..., :-1],
            return_scale=return_scale,
            start_cont=start_cont,
            per_step=per_step,
        )
        return losses, td_return, weights


class Critic(nnx.Module):
    def __init__(self, cfg: DreamerConfig, rngs: nnx.Rngs) -> None:
        if cfg.critic_type not in ("twohot", "symlog_mse", "mse"):
            raise ValueError(f"Unknown critic_type: {cfg.critic_type!r}")
        self.cfg = cfg
        input_dim = _agent_input_dim(cfg)
        out_dim = cfg.value_encoding_bins if cfg.critic_type == "twohot" else 1
        # Zero-init the head for twohot and symlog_mse so initial decoded values are 0.
        head_kwargs = (
            {"kernel_init": nnx.initializers.zeros_init()}
            if cfg.critic_type in ("twohot", "symlog_mse")
            else {}
        )

        norm = lambda d: make_norm(
            cfg.norm, d, num_groups=cfg.norm_groups, dtype=cfg.dtype, rngs=rngs
        )
        self.critic_net = nnx.Sequential(
            *(
                layer
                for layer in (
                    norm(input_dim),
                    nnx.Linear(
                        input_dim, cfg.agent_hidden_dim, dtype=cfg.dtype, rngs=rngs
                    ),
                    norm(cfg.agent_hidden_dim),
                    cfg.activation_fn,
                    nnx.Linear(
                        cfg.agent_hidden_dim,
                        cfg.agent_hidden_dim,
                        dtype=cfg.dtype,
                        rngs=rngs,
                    ),
                    norm(cfg.agent_hidden_dim),
                    cfg.activation_fn,
                    # Keep output head in float32 for precision (exp / scalar value regression).
                    nnx.Linear(
                        cfg.agent_hidden_dim,
                        out_dim,
                        dtype=jnp.float32,
                        rngs=rngs,
                        **head_kwargs,
                    ),
                )
                if layer is not None
            )
        )
        self.value_bins = symexp(
            get_bins(cfg.value_encoding_bins, cfg.value_encoding_max_exp)
        )

    def __call__(self, features: Float[Array, "... Z+H"]) -> Float[Array, "..."]:
        out = self.critic_net(features)
        if self.cfg.critic_type == "twohot":
            probs = jax.nn.softmax(out)
            return twohot_decode(probs, self.value_bins)
        if self.cfg.critic_type == "symlog_mse":
            return symexp(jnp.clip(out[..., 0], -20.0, 20.0))
        return out[..., 0]

    def loss_fn(
        self,
        features: Float[Array, "B T Z+H"],
        targets: Float[Array, "B T"],
        weights: Float[Array, "B T"],
        *,
        slow_targets: Float[Array, "B T"] | None = None,
        per_step: bool = False,
    ) -> Float[Array, "..."]:
        out = self.critic_net(features)
        if self.cfg.critic_type == "twohot":
            # Cross-entropy against twohot-encoded targets, plus optional DreamerV3
            # slow-critic regularisation toward the EMA target critic's values.
            losses = optax.softmax_cross_entropy(
                out, twohot_encode(targets, self.value_bins)
            )
            if slow_targets is not None and self.cfg.critic_slow_reg_weight > 0.0:
                losses = losses + (
                    self.cfg.critic_slow_reg_weight
                    * optax.softmax_cross_entropy(
                        out, twohot_encode(slow_targets, self.value_bins)
                    )
                )
        elif self.cfg.critic_type == "symlog_mse":
            pred = out[..., 0]
            losses = 0.5 * (pred - symlog(targets)) ** 2
            if slow_targets is not None and self.cfg.critic_slow_reg_weight > 0.0:
                losses = losses + (
                    self.cfg.critic_slow_reg_weight
                    * 0.5
                    * (pred - symlog(slow_targets)) ** 2
                )
        else:
            pred = out[..., 0]
            losses = (pred - targets) ** 2
            if slow_targets is not None and self.cfg.critic_slow_reg_weight > 0.0:
                losses = losses + (
                    self.cfg.critic_slow_reg_weight * (pred - slow_targets) ** 2
                )
        losses = weights * losses
        return losses if per_step else losses.mean()


def compute_td_lambda_returns(
    cfg: DreamerConfig,
    rewards: Float[Array, "Batch Time"],
    continues: Float[Array, "Batch Time"],
    values: Float[Array, "Batch Time+1"],
) -> Float[Array, "Batch Time"]:
    discount = cfg.discount
    lam = cfg.td_lambda

    # Compute the TD(lambda) return from the final state, summing backwards recursively
    @nnx.scan(
        in_axes=(1, 1, 1, nnx.Carry),
        out_axes=(1, nnx.Carry),
        reverse=True,
    )
    def _compute_lambda_return(
        r_t: Float[Array, " B"],
        c_t: Float[Array, " B"],
        v_t1: Float[Array, " B"],
        G_t1: Float[Array, " B"],
    ) -> tuple[Float[Array, " B"], Float[Array, " B"]]:
        G_t = r_t + discount * c_t * ((1 - lam) * v_t1 + lam * G_t1)
        # first output stores the results per-timestep, the second acts as the carry
        return G_t, G_t

    # Take the terminal value as the initial input for the backwards loop
    carry = values[..., -1]
    target, _ = _compute_lambda_return(rewards, continues, values[..., 1:], carry)
    return target


def compute_step_weights(
    continues: Float[Array, "B T"],
    discount: float,
    start_cont: Float[Array, " B"] | None = None,
) -> Float[Array, "B T"]:
    """Dreamer discounts subsequent steps contributing to the loss based on their continue
    prediction. Ie. if we think a step should come *after* the end of an episode (cont_i=0),
    then we want to disregard any contribution it makes to the loss.

    When ``start_cont`` is provided, trajectories starting at a terminal state
    (``start_cont == 0``) receive zero weight across the entire horizon.
    """
    chex.assert_rank(continues, 2)
    discounts = discount * continues
    cumulative_discounts = jnp.cumprod(discounts, axis=1)  # cumprod over time dimension

    # the discounts are associated with the probability of proceeding from a state,
    # but we want weights for the state before. So we offset our array of weights from:
    # [w0, w1, ..., wT] -> [1, w0, ..., wT-1]
    B, _T = continues.shape
    if start_cont is None:
        first = jnp.ones(shape=(B, 1), dtype=jnp.float32)
    else:
        chex.assert_shape(start_cont, (B,))
        first = start_cont.astype(jnp.float32)[:, None]
    rest = first * cumulative_discounts[:, :-1]
    weights, _ = pack([first, rest], "B *")
    return jax.lax.stop_gradient(weights)
