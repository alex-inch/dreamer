from typing import Any

import chex
import jax
import jax.numpy as jnp
from einops import pack
from flax import nnx
from jaxtyping import Array, Float, Shaped

from dreamer.actor_critic import Actor, Critic
from dreamer.truncated_normal import TruncatedNormal
from dreamer.wm import DreamerWM
from dreamer.wm.rssm import RSSMOut


@chex.dataclass
class ImaginationTrajectory:
    """Contains all the associated values at a given time step: (s_t, a_t, v_t, p(a_t|s_t)"""

    state: RSSMOut
    action: Any
    value: Array
    action_dist: TruncatedNormal
    obs: Any = None

    @property
    def features(self) -> Array:
        joint = self.state.joint_latent
        if self.obs is None:
            return joint
        return jnp.concatenate([joint, self.obs.astype(joint.dtype)], axis=-1)


def _imagination_step_body(
    wm: DreamerWM,
    actor: Actor,
    critic: Critic,
    carry: tuple[RSSMOut, Any],
    key: Array,
    *,
    stop_action_grad: bool,
) -> tuple[tuple[RSSMOut, Any], ImaginationTrajectory]:
    state, obs = carry
    features = state.joint_latent
    if obs is not None:
        features = jnp.concatenate([features, obs.astype(features.dtype)], axis=-1)
    action_dist = actor(features)
    action = action_dist.sample(seed=key)

    step_action = jax.lax.stop_gradient(action) if stop_action_grad else action
    next_state = wm.imagine_step(state, step_action)
    next_obs = wm.decode_state(next_state.joint_latent) if obs is not None else None

    output = ImaginationTrajectory(
        state=state,
        action=action,
        value=critic(features),
        action_dist=action_dist,  # would be less overhead to just send the entropy
        obs=obs,
    )

    return (next_state, next_obs), output


_BATCH_STAT_CARRY = nnx.StateAxes({nnx.BatchStat: nnx.Carry, ...: None})


@nnx.scan(
    in_axes=(None, _BATCH_STAT_CARRY, None, nnx.Carry, 0), out_axes=(nnx.Carry, 1)
)
def imagination_step(
    wm: DreamerWM,
    actor: Actor,
    critic: Critic,
    carry: tuple[RSSMOut, Any],
    key: Array,
) -> tuple[tuple[RSSMOut, Any], ImaginationTrajectory]:
    return _imagination_step_body(
        wm, actor, critic, carry, key, stop_action_grad=False
    )


@nnx.scan(
    in_axes=(None, _BATCH_STAT_CARRY, None, nnx.Carry, 0), out_axes=(nnx.Carry, 1)
)
def _detached_imagination_step(
    wm: DreamerWM,
    actor: Actor,
    critic: Critic,
    carry: tuple[RSSMOut, Any],
    key: Array,
) -> tuple[tuple[RSSMOut, Any], ImaginationTrajectory]:
    return _imagination_step_body(
        wm, actor, critic, carry, key, stop_action_grad=True
    )


def run_imagination_rollout(
    wm: DreamerWM,
    actor: Actor,
    critic: Critic,
    initial_state: RSSMOut,
    horizon: int,
    key: Shaped[Array, ""],
    *,
    stop_action_grad: bool = False,
    initial_obs: Float[Array, "B D"] | None = None,
) -> tuple[ImaginationTrajectory, Array, Array]:
    assert initial_state.posterior is None

    # TODO(Alex): check how batching works here
    keys = jax.random.split(key, horizon)

    # Run imagination (detaching actions into dynamics when using REINFORCE so
    # actor gradients flow only through log_prob / entropy at each step).
    step_fn = _detached_imagination_step if stop_action_grad else imagination_step
    (final_state, final_obs), trajectory = step_fn(
        wm, actor, critic, (initial_state, initial_obs), keys
    )

    # Our trajectory has N actions, but N+1 states - we need to add the final state onto the trajectory
    #  so we get (s0, s1, ..., sT)
    final_features = final_state.joint_latent
    if final_obs is not None:
        final_features = jnp.concatenate(
            [final_features, final_obs.astype(final_features.dtype)], axis=-1
        )
    final_value_pred = critic(final_features)
    trajectory.state = jax.tree.map(
        lambda sequence, final: jnp.concatenate(
            [sequence, final[:, None, ...]], axis=1
        ),
        trajectory.state,
        final_state,
    )
    if final_obs is not None:
        trajectory.obs = jnp.concatenate(
            [trajectory.obs, final_obs[:, None, ...]], axis=1
        )
    trajectory.value, _ = pack([trajectory.value, final_value_pred], "B *")  # [B T+1]

    # Predict the reward and continue values over the trajectory (note we skip the initial state)
    # rewards: [B T R], cont: [B T]
    joint_latent: Float[Array, "B T Z+H"] = trajectory.state.joint_latent[:, 1:]
    reward_logits, cont_logits = wm._predict_reward_and_continue(joint_latent)
    # convert out of categorical prediction in symlog space to scalar prediction
    rewards = wm.decode_reward_logits(reward_logits)
    conts = jax.nn.sigmoid(cont_logits)

    return trajectory, rewards, conts
