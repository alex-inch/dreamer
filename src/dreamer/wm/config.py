from collections.abc import Callable
from typing import Literal

import chex
from flax import nnx
from jaxtyping import Array, Shaped


@chex.dataclass(frozen=True)
class DreamerConfig:
    "Defines the latent, action, hidden and embedding dimensions for a given model instantiation."

    num_latent_classes: int = 32  # latent dim = 1024
    num_latent_dists: int = 32
    action_dim: int = 3
    wm_hidden_dim: int = 1024
    observation_type: Literal["image", "state"] = "image"
    img_height: int = 64
    img_width: int = 64
    img_channels: int = 3
    activation: Literal["elu", "relu", "gelu"] = "elu"
    norm: Literal["none", "layernorm", "batchnorm", "groupnorm"] = "none"
    norm_groups: int = 8
    kl_alpha: float = 0.8
    kl_beta: float = 0.1
    kl_free_nats: float = 0.0
    latent_unimix: float = 0.0
    eval_deterministic_latent: bool = False
    wm_head_layers: int = 0
    wm_head_hidden_dim: int = 256
    td_lambda: float = 0.95
    agent_hidden_dim: int = 100
    discount: float = 0.997
    reward_encoding_bins: int = 127
    reward_encoding_max_exp: int = 9
    critic_type: Literal["twohot", "symlog_mse", "mse"] = "twohot"
    critic_slow_reg_weight: float = 0.0
    value_encoding_bins: int = 255
    value_encoding_max_exp: int = 20
    actor_critic_obs_skip: bool = False
    actor_grad: Literal["dynamics", "reinforce"] = "dynamics"
    actor_entropy_weight: float = 1e-4
    actor_entropy_min_weight: float = 0.0
    actor_min_std: float = 0.1
    actor_max_std: float = 2.1
    actor_max_grad_norm: float = 1.0
    return_scale_decay: float = 0.99
    dtype: Literal["bfloat16", "float32", "float16"] = "float32"
    state_dim: int | None = None
    state_embed_dim: int = 128
    state_hidden_dim: int = 128
    symlog_states: bool = True
    action_low: float | tuple[float, ...] = -1.0
    action_high: float | tuple[float, ...] = 1.0

    @property
    def activation_fn(self) -> Callable:
        return getattr(nnx, self.activation)

    @property
    def latent_dim(self) -> int:
        return self.num_latent_classes * self.num_latent_dists

    @property
    def embedding_dim(self) -> int:
        if self.observation_type == "state":
            return self.state_embed_dim
        return 2 * 2 * 384  # TODO: do this properly from the img_dims

    @property
    def rnn_in_features(self) -> int:
        return self.latent_dim + self.action_dim


# fmt: off
# Dim definitions
#   B - batch
#   T - timestep
#   H - image height
#   W - image width
#   C - image channels
#   N - number of latent categorical distributions
#   K - number of classes per latent categorical distribution
#   R - hidden dimension of recurrent network
@chex.dataclass
class DreamerBatch:
    observation:   Shaped[Array, "B T H W C"] | Shaped[Array, "B T D"]
    reward:        Shaped[Array, "B T"]
    cont:          Shaped[Array, "B T"]
    prev_action:   Shaped[Array, "B T A"]
    is_first:      Shaped[Array, "B T"]


@chex.dataclass
class DreamerWMOut: 
    observation:      Shaped[Array, "B T H W C"] | Shaped[Array, "B T D"]
    reward:           Shaped[Array, "B T RewardBins"]  # p(r_t | h_t, z_t)
    cont:             Shaped[Array, "B T"]        # p(ɣ_t | h_t, z_t)
    latent_prior:     Shaped[Array, "B T N K"]    # p(z_t | h_t)
    latent_posterior: Shaped[Array, "B T N K"]    # p(z_t | h_t, x_t)
    latent_sample:    Shaped[Array, "B T Z"]      # z ~ p(z_t | h_t, x_t)
    hidden:           Shaped[Array, "B T R"]      # f(h_t | h_t1, z_t1, a_t1)
# fmt: on


@chex.dataclass
class DreamerWMLosses:
    reconstruction_loss: Shaped[Array, ""]
    reward_loss: Shaped[Array, ""]
    continue_loss: Shaped[Array, ""]
    kl_loss: Shaped[Array, ""]
