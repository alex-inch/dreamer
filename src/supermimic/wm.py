"""SuperMimic-style deterministic state-space world model and SHAC/BPTT agent.

Architecture follows SuperMimic (Liao et al., 2026) adapted to single-task control
(no multi-interface goal encoder/decoder):
  1. World model (`SuperMimicWM`): deterministic MLP operating directly in
     simulator state space `s_t` conditioned on action `a_t` and per-episode sim
     context `xi` (domain-randomization parameters), trained on k-step open-loop
     autoregressive windows (Eq. 1).
  2. Actor (`Actor`): deterministic MLP mapping (noisy) observations `o_t` to
     bounded continuous actions; exploration noise is added only during simulator
     collection. Trained by BPTT through the frozen world model over H imagined
     steps with differentiable soft survival weights (Eq. 2).
  3. Critic (`Critic`): privileged MLP `V(s_t, xi)` with no EMA target network,
     fit over multiple shuffled epochs to GAE(lambda) targets computed backward
     over the imagined rollout (Eq. 3).
"""

from collections.abc import Callable
from typing import Literal, SupportsFloat

import chex
import jax
import jax.numpy as jnp
import numpy as np
import optax
from einops import pack, rearrange, reduce, repeat
from flax import nnx
from jaxtyping import Array, Bool, Float
from numpy.typing import ArrayLike

from supermimic.replay import ReplayBuffer, WMWindowBatch

# ── Config & Data Containers ──────────────────────────────────────────────────


@chex.dataclass(frozen=True)
class SuperMimicConfig:
    """Hyperparameters for the SuperMimic world model, policy, and critic."""

    # Spaces
    state_dim: int
    action_dim: int
    obs_dim: int | None = None  # defaults to state_dim
    context_dim: int = 0  # dim of per-episode sim context xi (0 when DR is off)
    action_low: float | tuple[float, ...] = -1.0
    action_high: float | tuple[float, ...] = 1.0

    # World model architecture
    dynamics_hidden_dims: tuple[int, ...] = (512, 512, 512)
    head_hidden_dims: tuple[int, ...] = (256, 256)
    residual_dynamics: bool = True  # s_{t+1} = s_t + delta
    learned_obs_head: bool = False  # if False, o_t is from s_t[:obs_dim]
    use_layer_norm: bool = True
    activation: Literal["elu", "silu", "gelu", "relu"] = "elu"

    # Actor & critic architecture (paper Table A.4: critic (256, 128), no EMA target)
    actor_hidden_dims: tuple[int, ...] = (256, 256)
    critic_hidden_dims: tuple[int, ...] = (256, 128)

    # Loss weights for Eq. 1
    state_loss_weight: float = 1.0
    reward_loss_weight: float = 1.0
    obs_loss_weight: float = 1.0
    term_loss_weight: float = 1.0

    # Imagination, exploration & RL (paper Table A.5)
    window_length: int = 8  # k-step autoregressive WM fit
    imagination_horizon: int = 32  # H-step BPTT rollout
    discount: float = 0.99  # gamma
    gae_lambda: float = 0.95  # lambda
    action_noise_std: float = 0.1  # collection exploration noise epsilon_t
    obs_noise_std: float = 0.0  # sensor noise eta_t re-added during imagination

    # Optimization (paper Table A.5)
    wm_lr: float = 2e-4
    actor_lr: float = 2e-4
    critic_lr: float = 2e-4
    lr_decay_steps: int = 250_000
    lr_end_factor: float = 0.03
    grad_clip_norm: float = 1.0
    actor_grad_clip_elem: float = 0.1
    critic_epochs: int = 5
    critic_num_minibatches: int = 4

    @property
    def resolved_obs_dim(self) -> int:
        return self.state_dim if self.obs_dim is None else self.obs_dim

    @property
    def activation_fn(self) -> Callable[[Array], Array]:
        return getattr(nnx, self.activation)


@chex.dataclass
class WMUnrollOut:
    """Predictions over a k-step autoregressive world-model rollout."""

    next_states: Float[Array, "B K S"]
    rewards: Float[Array, "B K"]
    term_logits: Float[Array, "B K"]
    obs: Float[Array, "B K O"]


@chex.dataclass
class WMLosses:
    """Per-term world-model losses from Eq. 1."""

    state_loss: Float[Array, ""]
    reward_loss: Float[Array, ""]
    obs_loss: Float[Array, ""]
    term_loss: Float[Array, ""]

    def total(self, cfg: SuperMimicConfig) -> Float[Array, ""]:
        return (
            cfg.state_loss_weight * self.state_loss
            + cfg.reward_loss_weight * self.reward_loss
            + cfg.obs_loss_weight * self.obs_loss
            + cfg.term_loss_weight * self.term_loss
        )


@chex.dataclass
class ImaginationRollout:
    """On-policy imagined rollout of length H through the frozen world model.

    `states` and `values` have length `H + 1` (indices `0 .. H`, including the
    seed state `s_0` and terminal bootstrap state `s_H`).
    `survival_weights` has length `H + 1`: `c_0 = 1`, `c_{t+1} = c_t * (1 - d_{t+1})`.
    `actions`, `rewards`, and `term_probs` have length `H` (transitions `0 .. H-1`).
    """

    states: Float[Array, "B H1 S"]
    actions: Float[Array, "B H A"]
    rewards: Float[Array, "B H"]
    term_probs: Float[Array, "B H"]
    survival_weights: Float[Array, "B H1"]
    values: Float[Array, "B H1"]


# ── Building Blocks ───────────────────────────────────────────────────────────


class _MLP(nnx.Module):
    """Feed-forward MLP with optional LayerNorm after each hidden linear layer."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: tuple[int, ...],
        out_dim: int,
        *,
        activation_fn: Callable[[Array], Array],
        use_layer_norm: bool,
        rngs: nnx.Rngs,
    ) -> None:
        layers: list[Callable[[Array], Array]] = []
        dim = in_dim
        for width in hidden_dims:
            layers.append(nnx.Linear(dim, width, dtype=jnp.float32, rngs=rngs))
            if use_layer_norm:
                layers.append(nnx.LayerNorm(width, dtype=jnp.float32, rngs=rngs))
            layers.append(activation_fn)
            dim = width
        layers.append(nnx.Linear(dim, out_dim, dtype=jnp.float32, rngs=rngs))
        self.layers = nnx.List(layers)

    def __call__(self, x: Float[Array, "... D"]) -> Float[Array, "... Out"]:
        for layer in self.layers:
            x = layer(x)
        return x


# ── World Model (§3.2) ────────────────────────────────────────────────────────


class Dynamics(nnx.Module):
    """Deterministic state transition model `s_hat_{t+1} = f_omega(s_hat_t, a_t, xi)`."""

    def __init__(self, cfg: SuperMimicConfig, *, rngs: nnx.Rngs) -> None:
        self.residual = cfg.residual_dynamics
        in_dim = cfg.state_dim + cfg.action_dim + cfg.context_dim
        self.net = _MLP(
            in_dim,
            cfg.dynamics_hidden_dims,
            cfg.state_dim,
            activation_fn=cfg.activation_fn,
            use_layer_norm=cfg.use_layer_norm,
            rngs=rngs,
        )

    def __call__(
        self,
        state: Float[Array, "B S"],
        action: Float[Array, "B A"],
        context: Float[Array, "B C"],
    ) -> Float[Array, "B S"]:
        inputs, _ = pack([state, action, context], "B *")
        out = self.net(inputs)
        if self.residual:
            return state + out
        return out


class SuperMimicWM(nnx.Module):
    """Deterministic differentiable world model operating directly in sim state space.

    Contains:
      - `dynamics`: `(s_t, a_t, xi) -> s_{t+1}`
      - `reward_head`: `(s_t, a_t, s_{t+1}, xi) -> r_{t+1}`
      - `term_head`: `(s_{t+1}, xi) -> termination logit`
      - `obs_head`: optional `(s_t, xi) -> noise-free o_bar_t` (otherwise slices `s_t[:obs_dim]`)
    """

    def __init__(self, cfg: SuperMimicConfig, *, rngs: nnx.Rngs) -> None:
        self.cfg = cfg
        self.dynamics = Dynamics(cfg, rngs=rngs)
        self.reward_head = _MLP(
            2 * cfg.state_dim + cfg.action_dim + cfg.context_dim,
            cfg.head_hidden_dims,
            1,
            activation_fn=cfg.activation_fn,
            use_layer_norm=cfg.use_layer_norm,
            rngs=rngs,
        )
        self.term_head = _MLP(
            cfg.state_dim + cfg.context_dim,
            cfg.head_hidden_dims,
            1,
            activation_fn=cfg.activation_fn,
            use_layer_norm=cfg.use_layer_norm,
            rngs=rngs,
        )
        self.obs_head: _MLP | None = (
            _MLP(
                cfg.state_dim + cfg.context_dim,
                cfg.head_hidden_dims,
                cfg.resolved_obs_dim,
                activation_fn=cfg.activation_fn,
                use_layer_norm=cfg.use_layer_norm,
                rngs=rngs,
            )
            if cfg.learned_obs_head
            else None
        )

    def predict_obs(
        self, state: Float[Array, "B S"], context: Float[Array, "B C"]
    ) -> Float[Array, "B O"]:
        """Predict noise-free actor observation `o_bar_t` from sim state `s_t`."""
        if self.obs_head is None:
            return state[:, : self.cfg.resolved_obs_dim]
        inputs, _ = pack([state, context], "B *")
        return self.obs_head(inputs)

    def step(
        self,
        state: Float[Array, "B S"],
        action: Float[Array, "B A"],
        context: Float[Array, "B C"],
    ) -> tuple[Float[Array, "B S"], Float[Array, " B"], Float[Array, " B"]]:
        """Advance one control step: `(s_t, a_t, xi) -> (s_{t+1}, r_{t+1}, term_logit_{t+1})`."""
        next_state = self.dynamics(state, action, context)
        reward_in, _ = pack([state, action, next_state, context], "B *")
        reward = rearrange(self.reward_head(reward_in), "B 1 -> B")
        term_in, _ = pack([next_state, context], "B *")
        term_logit = rearrange(self.term_head(term_in), "B 1 -> B")
        return next_state, reward, term_logit

    def unroll(
        self,
        initial_state: Float[Array, "B S"],
        actions: Float[Array, "B K A"],
        context: Float[Array, "B C"],
    ) -> WMUnrollOut:
        """Roll the world model forward open-loop for `k` steps on logged actions."""

        @nnx.scan(in_axes=(None, nnx.Carry, 1, None), out_axes=(nnx.Carry, 1))
        def _rollout_step(
            wm: SuperMimicWM,
            state: Float[Array, "B S"],
            action: Float[Array, "B A"],
            ctx: Float[Array, "B C"],
        ):
            next_state, reward, term_logit = wm.step(state, action, ctx)
            obs = wm.predict_obs(next_state, ctx)
            return next_state, (next_state, reward, term_logit, obs)

        _, (next_states, rewards, term_logits, obs) = _rollout_step(
            self, initial_state, actions, context
        )
        return WMUnrollOut(
            next_states=next_states,
            rewards=rewards,
            term_logits=term_logits,
            obs=obs,
        )

    @staticmethod
    def loss_fn(
        preds: WMUnrollOut,
        batch: WMWindowBatch,
        cfg: SuperMimicConfig,
    ) -> WMLosses:
        """Compute Eq. 1 multi-step autoregressive world-model losses."""
        if batch.valid is None:
            mask = jnp.ones_like(batch.rewards, dtype=jnp.float32)
        else:
            mask = batch.valid.astype(jnp.float32)
        denom = jnp.maximum(mask.sum(), 1.0)

        def masked_mean(per_step: Float[Array, "B K"]) -> Float[Array, ""]:
            return (per_step * mask).sum() / denom

        # Per-step squared L2 error summed across feature dims, matching Eq. 1.
        state_sq = reduce(
            jnp.square(preds.next_states - batch.next_states), "B K S -> B K", "sum"
        )
        state_loss = masked_mean(state_sq)

        reward_sq = jnp.square(preds.rewards - batch.rewards)
        reward_loss = masked_mean(reward_sq)

        term_bce = optax.sigmoid_binary_cross_entropy(
            preds.term_logits, batch.terminated.astype(jnp.float32)
        )
        term_loss = masked_mean(term_bce)

        if cfg.learned_obs_head:
            assert batch.obs is not None
            obs_sq = reduce(jnp.square(preds.obs - batch.obs), "B K O -> B K", "sum")
            obs_loss = masked_mean(obs_sq)
        else:
            obs_loss = jnp.array(0.0, dtype=jnp.float32)

        return WMLosses(
            state_loss=state_loss,
            reward_loss=reward_loss,
            obs_loss=obs_loss,
            term_loss=term_loss,
        )


# ── Actor & Privileged Critic (§3.3) ──────────────────────────────────────────


class Actor(nnx.Module):
    """Deterministic policy `a_t = pi_theta(o_t)` bounded to `[action_low, action_high]`."""

    def __init__(self, cfg: SuperMimicConfig, *, rngs: nnx.Rngs) -> None:
        self.cfg = cfg
        self.net = _MLP(
            cfg.resolved_obs_dim,
            cfg.actor_hidden_dims,
            cfg.action_dim,
            activation_fn=cfg.activation_fn,
            use_layer_norm=cfg.use_layer_norm,
            rngs=rngs,
        )

    def __call__(self, obs: Float[Array, "... O"]) -> Float[Array, "... A"]:
        lower = jnp.asarray(self.cfg.action_low, dtype=jnp.float32)
        upper = jnp.asarray(self.cfg.action_high, dtype=jnp.float32)
        midpoint = 0.5 * (lower + upper)
        half_range = 0.5 * (upper - lower)
        return midpoint + half_range * jnp.tanh(self.net(obs))


class Critic(nnx.Module):
    """Privileged state-value network `V_psi(s_t, xi)` (no EMA target network)."""

    def __init__(self, cfg: SuperMimicConfig, *, rngs: nnx.Rngs) -> None:
        self.net = _MLP(
            cfg.state_dim + cfg.context_dim,
            cfg.critic_hidden_dims,
            1,
            activation_fn=cfg.activation_fn,
            use_layer_norm=cfg.use_layer_norm,
            rngs=rngs,
        )

    def __call__(
        self, state: Float[Array, "B S"], context: Float[Array, "B C"]
    ) -> Float[Array, " B"]:
        inputs, _ = pack([state, context], "B *")
        return rearrange(self.net(inputs), "B 1 -> B")


# ── Imagination, GAE & Objectives (§3.3, Eqs. 1–3) ────────────────────────────


def imagine_rollout(
    wm: SuperMimicWM,
    actor: Actor,
    critic: Critic,
    initial_state: Float[Array, "B S"],
    context: Float[Array, "B C"],
    horizon: int,
    key: Array,
    *,
    obs_noise_std: float = 0.0,
) -> ImaginationRollout:
    """Roll the actor forward for `H` steps through the world model.

    Maintains differentiable soft survival weights `c_0 = 1`, `c_{t+1} = c_t * (1 - d_{t+1})`
    and re-adds optional sensor noise `eta_t` outside the world model.
    """
    batch_size = initial_state.shape[0]
    keys = jax.random.split(key, horizon)
    initial_survival = jnp.ones((batch_size,), dtype=jnp.float32)

    @nnx.scan(in_axes=(None, None, None, nnx.Carry, 0, None), out_axes=(nnx.Carry, 1))
    def _imagine_step(
        wm_mod: SuperMimicWM,
        actor_mod: Actor,
        critic_mod: Critic,
        carry: tuple[Float[Array, "B S"], Float[Array, " B"]],
        step_key: Array,
        ctx: Float[Array, "B C"],
    ):
        state, survival = carry
        obs_clean = wm_mod.predict_obs(state, ctx)
        if obs_noise_std > 0.0:
            obs = obs_clean + obs_noise_std * jax.random.normal(
                step_key, obs_clean.shape, dtype=jnp.float32
            )
        else:
            obs = obs_clean

        action = actor_mod(obs)
        value = critic_mod(state, ctx)
        next_state, reward, term_logit = wm_mod.step(state, action, ctx)
        term_prob = jax.nn.sigmoid(term_logit)
        next_survival = survival * (1.0 - term_prob)

        return (next_state, next_survival), (
            state,
            action,
            reward,
            term_prob,
            survival,
            value,
        )

    imagined_out = _imagine_step(
        wm, actor, critic, (initial_state, initial_survival), keys, context
    )
    final_state, final_survival = imagined_out[0]
    states_seq, actions, rewards, term_probs, survival_seq, values_seq = imagined_out[1]

    final_value = critic(final_state, context)
    states, _ = pack([states_seq, final_state], "B * S")
    survival_weights, _ = pack([survival_seq, final_survival], "B *")
    values, _ = pack([values_seq, final_value], "B *")

    return ImaginationRollout(
        states=states,
        actions=actions,
        rewards=rewards,
        term_probs=term_probs,
        survival_weights=survival_weights,
        values=values,
    )


def compute_gae_returns(
    rewards: Float[Array, "B H"],
    term_probs: Float[Array, "B H"],
    values: Float[Array, "B H1"],
    discount: float,
    gae_lambda: float,
) -> Float[Array, "B H"]:
    """Compute Eq. 3 backward GAE(lambda) return targets over an imagined rollout.

    `R_H = V_H`, `R_t = r_{t+1} + gamma * (1 - d_{t+1}) * ((1 - lam) * V_{t+1} + lam * R_{t+1})`.
    """

    @nnx.scan(in_axes=(1, 1, 1, nnx.Carry), out_axes=(1, nnx.Carry), reverse=True)
    def _step(
        r_t: Float[Array, " B"],
        d_t: Float[Array, " B"],
        v_next: Float[Array, " B"],
        ret_next: Float[Array, " B"],
    ):
        ret_t = r_t + discount * (1.0 - d_t) * (
            (1.0 - gae_lambda) * v_next + gae_lambda * ret_next
        )
        return ret_t, ret_t

    targets, _ = _step(rewards, term_probs, values[:, 1:], values[:, -1])
    return targets


def wm_objective(
    wm: SuperMimicWM,
    batch: WMWindowBatch,
) -> tuple[Float[Array, ""], WMLosses]:
    """World-model training loss over k-step autoregressive replay windows (Eq. 1)."""
    preds = wm.unroll(batch.initial_state, batch.actions, batch.context)
    losses = wm.loss_fn(preds, batch, wm.cfg)
    return losses.total(wm.cfg), losses


def actor_objective(
    actor: Actor,
    wm: SuperMimicWM,
    critic: Critic,
    initial_state: Float[Array, "B S"],
    context: Float[Array, "B C"],
    horizon: int,
    key: Array,
) -> tuple[Float[Array, ""], tuple[ImaginationRollout, Float[Array, ""]]]:
    """Negative imagined return `-J_hat(theta)` for SHAC-style BPTT (Eq. 2).

    When differentiated with `argnums=0` (`actor`), gradients flow through the
    world-model Jacobians and terminal critic value into `actor`, while leaving
    `wm` and `critic` parameters untouched.
    """
    cfg = wm.cfg
    rollout = imagine_rollout(
        wm,
        actor,
        critic,
        initial_state,
        context,
        horizon=horizon,
        key=key,
        obs_noise_std=cfg.obs_noise_std,
    )
    discounts = rearrange(
        cfg.discount ** jnp.arange(horizon, dtype=jnp.float32), "H -> 1 H"
    )
    step_terms = discounts * rollout.survival_weights[:, :-1] * rollout.rewards
    bootstrap = (
        (cfg.discount**horizon)
        * rollout.survival_weights[:, -1]
        * rollout.values[:, -1]
    )
    imagined_return = (reduce(step_terms, "B H -> B", "sum") + bootstrap).mean()
    return -imagined_return, (rollout, imagined_return)


def critic_objective(
    critic: Critic,
    states: Float[Array, "N S"],
    context: Float[Array, "N C"],
    targets: Float[Array, " N"],
) -> Float[Array, ""]:
    """Mean squared value error against detached GAE targets (Eq. 3)."""
    preds = critic(states, context)
    return jnp.square(preds - targets).mean()


# ── Bundled Learner & JIT Update Steps ────────────────────────────────────────


class _Learner(nnx.Module):
    """Bundles world model, actor, critic, and their optimizers for JIT updates."""

    def __init__(self, cfg: SuperMimicConfig, *, seed: int) -> None:
        self.cfg = cfg
        self.world_model = SuperMimicWM(cfg, rngs=nnx.Rngs(seed + 1))
        self.actor = Actor(cfg, rngs=nnx.Rngs(seed + 2))
        self.critic = Critic(cfg, rngs=nnx.Rngs(seed + 3))

        wm_schedule = optax.cosine_decay_schedule(
            cfg.wm_lr, cfg.lr_decay_steps, cfg.lr_end_factor
        )
        actor_schedule = optax.cosine_decay_schedule(
            cfg.actor_lr, cfg.lr_decay_steps, cfg.lr_end_factor
        )
        critic_schedule = optax.cosine_decay_schedule(
            cfg.critic_lr,
            cfg.lr_decay_steps * cfg.critic_epochs * cfg.critic_num_minibatches,
            cfg.lr_end_factor,
        )

        wm_tx = optax.chain(
            optax.clip_by_global_norm(cfg.grad_clip_norm),
            optax.adam(wm_schedule),
        )
        # from the paper: beta=(0.9, 0.95), global norm 1.0, then element-wise 0.1.
        actor_tx = optax.chain(
            optax.clip_by_global_norm(cfg.grad_clip_norm),
            optax.clip(cfg.actor_grad_clip_elem),
            optax.adam(actor_schedule, b1=0.9, b2=0.95),
        )
        critic_tx = optax.chain(
            optax.clip_by_global_norm(cfg.grad_clip_norm),
            optax.adam(critic_schedule),
        )

        self.wm_optimizer = nnx.Optimizer(self.world_model, wm_tx, wrt=nnx.Param)
        self.actor_optimizer = nnx.Optimizer(self.actor, actor_tx, wrt=nnx.Param)
        self.critic_optimizer = nnx.Optimizer(self.critic, critic_tx, wrt=nnx.Param)


_wm_value_and_grad = nnx.value_and_grad(wm_objective, argnums=0, has_aux=True)
_actor_value_and_grad = nnx.value_and_grad(actor_objective, argnums=0, has_aux=True)
_critic_value_and_grad = nnx.value_and_grad(critic_objective, argnums=0)


@nnx.jit(static_argnames=("deterministic",))
def _predict_step(
    actor: Actor,
    obs: Float[Array, "B O"],
    key: Array,
    action_noise_std: Float[Array, ""],
    random_actions: Bool[Array, ""],
    *,
    deterministic: bool,
) -> Float[Array, "B A"]:
    action = actor(obs)
    if not deterministic:
        noise_key, random_key = jax.random.split(key)
        lower = jnp.asarray(actor.cfg.action_low, dtype=jnp.float32)
        upper = jnp.asarray(actor.cfg.action_high, dtype=jnp.float32)
        noise = action_noise_std * jax.random.normal(
            noise_key, action.shape, dtype=jnp.float32
        )
        noisy_action = jnp.clip(action + noise, lower, upper)
        random_action = jax.random.uniform(
            random_key, action.shape, minval=lower, maxval=upper, dtype=jnp.float32
        )
        action = jnp.where(random_actions, random_action, noisy_action)
    return action


@nnx.jit
def _wm_update_step(
    learner: _Learner,
    batch: WMWindowBatch,
) -> dict[str, Float[Array, ""]]:
    (wm_loss, losses), wm_grads = _wm_value_and_grad(learner.world_model, batch)
    learner.wm_optimizer.update(learner.world_model, wm_grads)
    return {
        "world_model/loss": wm_loss,
        "world_model/state_loss": losses.state_loss,
        "world_model/reward_loss": losses.reward_loss,
        "world_model/obs_loss": losses.obs_loss,
        "world_model/term_loss": losses.term_loss,
        "world_model/grad_norm": optax.global_norm(wm_grads),
    }


@nnx.jit(static_argnames=("horizon", "critic_epochs", "critic_num_minibatches"))
def _policy_and_critic_update_step(
    learner: _Learner,
    initial_state: Float[Array, "B S"],
    context: Float[Array, "B C"],
    key: Array,
    *,
    horizon: int,
    critic_epochs: int,
    critic_num_minibatches: int,
) -> dict[str, Float[Array, ""]]:
    cfg = learner.cfg
    imagine_key, shuffle_key = jax.random.split(key)

    # 1. Policy improvement by BPTT through the frozen world model (Eq. 2).
    (actor_loss, (rollout, imagined_return)), actor_grads = _actor_value_and_grad(
        learner.actor,
        learner.world_model,
        learner.critic,
        initial_state,
        context,
        horizon,
        imagine_key,
    )
    learner.actor_optimizer.update(learner.actor, actor_grads)

    # 2. Compute fixed GAE(lambda) targets once over the imagined trajectory (Eq. 3).
    gae_targets = compute_gae_returns(
        rollout.rewards,
        rollout.term_probs,
        rollout.values,
        discount=cfg.discount,
        gae_lambda=cfg.gae_lambda,
    )

    # Flatten (B, H) transitions for shuffled minibatch critic epochs.
    n_samples = initial_state.shape[0] * horizon
    flat_states = rearrange(rollout.states[:, :-1], "B H S -> (B H) S")
    flat_context = repeat(context, "B C -> (B H) C", H=horizon)
    flat_targets = rearrange(gae_targets, "B H -> (B H)")

    # Build per-epoch random permutations split into minibatches: (E * M, mb_size).
    epoch_keys = jax.random.split(shuffle_key, critic_epochs)
    perms = jax.vmap(lambda k: jax.random.permutation(k, n_samples))(epoch_keys)
    mb_indices = rearrange(perms, "E (M N) -> (E M) N", M=critic_num_minibatches)

    @nnx.scan(in_axes=(nnx.Carry, 0), out_axes=(nnx.Carry, 0))
    def _critic_minibatch(
        carry: tuple[Critic, nnx.Optimizer[Critic]],
        idx: Array,
    ):
        critic_mod, critic_opt = carry
        loss, grads = _critic_value_and_grad(
            critic_mod,
            flat_states[idx],
            flat_context[idx],
            flat_targets[idx],
        )
        critic_opt.update(critic_mod, grads)
        return (critic_mod, critic_opt), (loss, optax.global_norm(grads))

    _, (mb_losses, mb_grad_norms) = _critic_minibatch(
        (learner.critic, learner.critic_optimizer), mb_indices
    )

    return {
        "actor/loss": actor_loss,
        "actor/imagined_return": imagined_return,
        "actor/imagined_reward_mean": rollout.rewards.mean(),
        "actor/survival_final_mean": rollout.survival_weights[:, -1].mean(),
        "actor/grad_norm": optax.global_norm(actor_grads),
        "critic/loss": mb_losses.mean(),
        "critic/value_mean": rollout.values[:, :-1].mean(),
        "critic/target_mean": gae_targets.mean(),
        "critic/grad_norm": mb_grad_norms.mean(),
    }


# ── High-Level Agent ──────────────────────────────────────────────────────────


class SuperMimicAgent:
    """High-level SuperMimic agent wrapping the world model, actor, critic, and replay buffer."""

    def __init__(
        self,
        config: SuperMimicConfig,
        *,
        seed: int = 0,
        replay_capacity: int = 100_000,
        wm_batch_size: int = 256,
        wm_batches_per_update: int = 1,
        policy_batch_size: int = 512,
        learning_starts: int = 1_000,
    ) -> None:
        self.config = config
        self._learner = _Learner(config, seed=seed)
        self.replay = ReplayBuffer(replay_capacity, config.window_length, seed=seed + 4)
        self.wm_batch_size = wm_batch_size
        self.wm_batches_per_update = wm_batches_per_update
        self.policy_batch_size = policy_batch_size
        self.learning_starts = learning_starts

        self._key = jax.random.key(seed + 10)
        self.env_steps = 0
        self.wm_steps = 0
        self.policy_steps = 0
        self.gradient_steps = 0

    @property
    def world_model(self) -> SuperMimicWM:
        return self._learner.world_model

    @property
    def actor(self) -> Actor:
        return self._learner.actor

    @property
    def critic(self) -> Critic:
        return self._learner.critic

    def _next_key(self) -> Array:
        self._key, key = jax.random.split(self._key)
        return key

    def predict(
        self,
        obs: Float[Array | np.ndarray, "... O"],
        *,
        deterministic: bool = False,
    ) -> Float[Array, "... A"]:
        """Select policy actions (uniform random during warmup, else actor + exploration noise)."""
        obs_arr = jnp.asarray(obs, dtype=jnp.float32)
        single = obs_arr.ndim == 1
        if single:
            obs_arr = obs_arr[None, :]
        actions = _predict_step(
            self.actor,
            obs_arr,
            self._next_key(),
            jnp.asarray(self.config.action_noise_std, dtype=jnp.float32),
            jnp.asarray(self.env_steps < self.learning_starts),
            deterministic=deterministic,
        )
        return actions[0] if single else actions

    def update_world_model(self, batch: WMWindowBatch) -> dict[str, float]:
        """Run one k-step autoregressive world-model update (Algorithm A.1, line 4)."""
        metrics = _wm_update_step(self._learner, batch)
        self.wm_steps += 1
        return {name: float(val) for name, val in metrics.items()}

    def update_policy(
        self,
        initial_state: Float[Array | np.ndarray, "B S"],
        context: Float[Array | np.ndarray, "B C"] | None = None,
    ) -> dict[str, float]:
        """Run one BPTT policy update + multi-epoch GAE critic fit (Algorithm A.1, lines 5–8)."""
        s0 = jnp.asarray(initial_state, dtype=jnp.float32)
        ctx = (
            jnp.zeros((s0.shape[0], 0), dtype=jnp.float32)
            if context is None
            else jnp.asarray(context, dtype=jnp.float32)
        )
        metrics = _policy_and_critic_update_step(
            self._learner,
            s0,
            ctx,
            self._next_key(),
            horizon=self.config.imagination_horizon,
            critic_epochs=self.config.critic_epochs,
            critic_num_minibatches=self.config.critic_num_minibatches,
        )
        self.policy_steps += 1
        return {name: float(val) for name, val in metrics.items()}

    def observe(
        self,
        state: Float[Array | np.ndarray, "... S"],
        action: Float[Array | np.ndarray, "... A"],
        next_state: Float[Array | np.ndarray, "... S"],
        reward: ArrayLike | SupportsFloat,
        terminated: ArrayLike,
        truncated: ArrayLike = False,
        context: Float[Array | np.ndarray, "... C"] | None = None,
        next_obs: Float[Array | np.ndarray, "... O"] | None = None,
    ) -> None:
        """Record a single or vectorized simulator transition in the replay buffer."""
        state_arr = np.atleast_2d(np.asarray(state, dtype=np.float32))
        num_envs = state_arr.shape[0]
        action_arr = np.atleast_2d(np.asarray(action, dtype=np.float32))
        next_state_arr = np.atleast_2d(np.asarray(next_state, dtype=np.float32))
        reward_arr = np.broadcast_to(np.asarray(reward, dtype=np.float32), (num_envs,))
        terminated_arr = np.broadcast_to(np.asarray(terminated, dtype=bool), (num_envs,))
        truncated_arr = np.broadcast_to(np.asarray(truncated, dtype=bool), (num_envs,))
        context_arr = (
            None
            if context is None
            else np.atleast_2d(np.asarray(context, dtype=np.float32))
        )
        next_obs_arr = (
            None
            if next_obs is None
            else np.atleast_2d(np.asarray(next_obs, dtype=np.float32))
        )

        self.replay.add(
            state=state_arr,
            action=action_arr,
            next_state=next_state_arr,
            reward=reward_arr,
            terminated=terminated_arr,
            truncated=truncated_arr,
            context=context_arr,
            next_obs=next_obs_arr,
        )
        self.env_steps += num_envs

    def train(self, num_updates: int = 1) -> dict[str, float | int]:
        """Run `num_updates` iterations of WM fitting followed by policy/critic improvement.

        Each iteration performs `wm_batches_per_update` world-model updates on sampled
        k-step replay windows, then one BPTT policy + multi-epoch GAE critic update
        seeded from replay states.
        """
        history: list[dict[str, float]] = []

        if self.env_steps >= self.learning_starts and self.replay.ready:
            for _ in range(num_updates):
                wm_history = [
                    self.update_world_model(
                        self.replay.sample_windows(self.wm_batch_size)
                    )
                    for _ in range(self.wm_batches_per_update)
                ]
                wm_metrics = {
                    name: float(np.mean([m[name] for m in wm_history]))
                    for name in wm_history[0]
                }

                s0, ctx = self.replay.sample_starts(self.policy_batch_size)
                policy_metrics = self.update_policy(s0, ctx)

                history.append({**wm_metrics, **policy_metrics})
                self.gradient_steps += 1

        result: dict[str, float | int] = {}
        if history:
            for name in history[0]:
                result[name] = float(np.mean([step[name] for step in history]))

        result.update(
            updates=len(history),
            replay_size=len(self.replay),
            env_steps=self.env_steps,
            wm_steps=self.wm_steps,
            policy_steps=self.policy_steps,
            gradient_steps=self.gradient_steps,
        )
        return result
