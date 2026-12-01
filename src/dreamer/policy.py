import jax
from flax import nnx
from jaxtyping import Array

from dreamer.actor_critic import Actor
from dreamer.truncated_normal import TruncatedNormal
from dreamer.wm import DreamerWM
from dreamer.wm.rssm import RSSMCarry, RSSMOut


def policy_step(
    world_model: DreamerWM,
    actor: Actor,
    carry: RSSMCarry,
    observation: Array,
    prev_action: Array,
    is_first: Array,
    key: Array,
) -> tuple[RSSMCarry, Array, RSSMOut, TruncatedNormal]:
    """Advance the RSSM by one observation and sample an action from the actor."""
    embedding = world_model.encoder(observation)
    carry, outputs = world_model.rssm.unroll(
        carry,
        (embedding[:, None], prev_action[:, None], is_first[:, None]),
    )
    hidden, latent, prior, posterior = jax.tree.map(lambda x: x[:, 0], outputs)
    latent_shape = (
        observation.shape[0],
        world_model.cfg.num_latent_dists,
        world_model.cfg.num_latent_classes,
    )
    state = RSSMOut(
        hidden=hidden,
        latent_sample=latent,
        prior=prior.reshape(latent_shape),
        posterior=posterior.reshape(latent_shape),
    )
    action_dist = actor(state.joint_latent)
    action = action_dist.sample(seed=key)
    return carry, action, state, action_dist


@nnx.jit
def choose_action(
    world_model: DreamerWM,
    actor: Actor,
    carry: RSSMCarry,
    observation: Array,
    prev_action: Array,
    is_first: Array,
    key: Array,
) -> tuple[RSSMCarry, Array]:
    """Return the updated RSSM carry and sampled policy action for one step."""
    carry, action, _model_state, _action_dist = policy_step(
        world_model, actor, carry, observation, prev_action, is_first, key
    )
    return carry, action
