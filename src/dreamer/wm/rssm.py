from typing import Any

import chex
import jax
import jax.numpy as jnp
from einops import einsum, pack, rearrange
from flax import nnx
from jax.lax import stop_gradient as sg
from jaxtyping import Array, Bool, Float, Shaped

from dreamer.norm import make_norm
from dreamer.preprocessing import symlog

from .config import DreamerConfig

type RSSMCarry = tuple[Float[Array, "B H"], Float[Array, "B Z"]]
_BATCH_STAT_CARRY = nnx.StateAxes({nnx.BatchStat: nnx.Carry, ...: None})


def _compact_layers(*layers: Any) -> nnx.Sequential:
    return nnx.Sequential(*(layer for layer in layers if layer is not None))


@chex.dataclass
class RSSMOut:
    """Stores the state and outputs of each step of the RSSM. The posterior, which represents the updated
    latent distribution p(z) given an image, should be non-null over real data, and None during imagination."""

    hidden: Shaped[Array, "B T H"]
    latent_sample: Shaped[Array, "B T Z"]
    prior: Shaped[Array, "B T N K"]
    posterior: Shaped[Array, "B T N K"] | None = None

    @property
    def joint_latent(self) -> Shaped[Array, "B T Z+H"]:
        return jnp.concatenate([self.hidden, self.latent_sample], axis=-1)


class RSSM(nnx.Module):
    def __init__(self, cfg: DreamerConfig, rngs: nnx.Rngs) -> None:
        self.cfg = cfg
        self.rngs = rngs

        repr_in_features = cfg.embedding_dim + cfg.wm_hidden_dim

        self.gru = nnx.GRUCell(
            cfg.rnn_in_features, cfg.wm_hidden_dim, rngs=self.rngs, dtype=cfg.dtype
        )
        self.gru_in_norm = make_norm(
            cfg.norm,
            cfg.rnn_in_features,
            num_groups=cfg.norm_groups,
            dtype=cfg.dtype,
            rngs=self.rngs,
        )
        self.hidden_norm = make_norm(
            cfg.norm,
            cfg.wm_hidden_dim,
            num_groups=cfg.norm_groups,
            dtype=cfg.dtype,
            rngs=self.rngs,
        )
        self.repr_in_norm = make_norm(
            cfg.norm,
            repr_in_features,
            num_groups=cfg.norm_groups,
            dtype=cfg.dtype,
            rngs=self.rngs,
        )
        self.trans_model = nnx.Linear(
            cfg.wm_hidden_dim, cfg.latent_dim, rngs=self.rngs, dtype=cfg.dtype
        )
        self.repr_model = nnx.Linear(
            repr_in_features, cfg.latent_dim, rngs=self.rngs, dtype=cfg.dtype
        )

    def _apply_unimix(
        self, logits: Shaped[Array, "B N*K"]
    ) -> Shaped[Array, "B N*K"]:
        """Mix categorical logits with a uniform distribution (DreamerV3 unimix)."""
        if self.cfg.latent_unimix <= 0.0:
            return logits
        N = self.cfg.num_latent_dists
        K = self.cfg.num_latent_classes
        reshaped = rearrange(logits, "B (N K) -> B N K", N=N)
        probs = nnx.softmax(reshaped.astype(jnp.float32), axis=-1)
        u = self.cfg.latent_unimix
        probs = (1.0 - u) * probs + u / K
        mixed = jnp.log(probs).astype(logits.dtype)
        return rearrange(mixed, "B N K -> B (N K)")

    def sample(
        self, logits: Shaped[Array, "B N*K"], *, deterministic: bool = False
    ) -> Shaped[Array, "B N*K"]:
        "Given the flattened logits of a latent distribution, sample (or take argmax mode) as one-hot."
        # For numerical stability, keeping this in f32
        logits = rearrange(logits, "B (N K) -> B N K", N=self.cfg.num_latent_dists)
        B, N, K = logits.shape
        if deterministic:
            draw = jnp.argmax(logits.astype(jnp.float32), axis=-1)
            draw = nnx.one_hot(draw, K, dtype=self.cfg.dtype)
            return rearrange(draw, "B N K -> B (N K)")

        probs = nnx.softmax(logits.astype(jnp.float32), axis=-1)
        draw = self.rngs.categorical(logits.astype(jnp.float32), axis=-1, shape=(B, N))
        draw = nnx.one_hot(draw, K, dtype=self.cfg.dtype)
        # straight-through estimator to get gradients through the sampling step
        # wrap the (probs - sg(probs)) in brackets to encourage a more numerically stably computation:
        # instead of (draw + probs) - probs, the bracketed expression will evaluate to zero correctly
        draw = draw + (probs - sg(probs))
        draw = rearrange(draw, "B N K -> B (N K)")
        return draw.astype(self.cfg.dtype)

    def initialize_state(self, batch_dim: int) -> RSSMCarry:
        rnn_input_shape = (batch_dim, self.cfg.rnn_in_features)
        hidden = self.gru.initialize_carry(rnn_input_shape, self.rngs)
        hidden = hidden.astype(self.cfg.dtype)  # nnx always inits to f32

        latent_shape = (batch_dim, self.cfg.latent_dim)
        latent = jnp.zeros(latent_shape, dtype=self.cfg.dtype)

        return (hidden, latent)

    def _unroll_step(
        self,
        state: RSSMCarry,
        inputs: tuple[Float[Array, "B E"], Float[Array, "B A"], Bool[Array, " B"]],
        *,
        deterministic: bool,
    ) -> tuple[
        RSSMCarry,
        tuple[
            Float[Array, "B H"],
            Float[Array, "B Z"],
            Float[Array, "B NK"],
            Float[Array, "B NK"],
        ],
    ]:
        embedding, prev_action, is_first = inputs
        # Environment actions stay float32 even when the recurrent model uses
        # reduced precision. Keep reset masking from promoting the scan carry.
        prev_action = prev_action.astype(self.cfg.dtype)
        # The sequences are packed in end-to-end, so sometimes they will contain the first
        # states of a sequence. In that case, we want to reset the model state, containing
        # the deterministic hidden and the stochastic latent, as well as ignoring the action.
        # For a branchless approach, we can mult by 0.0 for starts, using einsum to broadcast
        mask = 1.0 - is_first.astype(prev_action.dtype)
        state, prev_action = jax.tree.map(
            lambda a: einsum(mask, a, "B, B ... -> B ..."), (state, prev_action)
        )
        prev_hidden, prev_latent = state

        gru_in, _ = pack([prev_latent, prev_action], "B *")
        if self.gru_in_norm is not None:
            gru_in = self.gru_in_norm(gru_in)
        hidden, _ = self.gru(prev_hidden, gru_in)
        if self.hidden_norm is not None:
            hidden = self.hidden_norm(hidden)

        prior = self._apply_unimix(self.trans_model(hidden))
        repr_in, _ = pack([hidden, embedding], "B *")
        if self.repr_in_norm is not None:
            repr_in = self.repr_in_norm(repr_in)
        posterior = self._apply_unimix(self.repr_model(repr_in))

        latent = self.sample(posterior, deterministic=deterministic)

        state = (hidden, latent)  # carry reused for next timestep
        outputs = (hidden, latent, prior, posterior)  # These are what nnx will stack
        return state, outputs

    # This scan order expects batch-major inputs. Carry BatchNorm stats through scan
    # so running averages update during training unrolls while Params stay invariant.
    @nnx.scan(in_axes=(_BATCH_STAT_CARRY, nnx.Carry, 1), out_axes=(nnx.Carry, 1))
    def _unroll_stochastic(
        self,
        state: RSSMCarry,
        inputs: tuple[Float[Array, "B E"], Float[Array, "B A"], Bool[Array, " B"]],
    ):
        return self._unroll_step(state, inputs, deterministic=False)

    @nnx.scan(in_axes=(_BATCH_STAT_CARRY, nnx.Carry, 1), out_axes=(nnx.Carry, 1))
    def _unroll_deterministic(
        self,
        state: RSSMCarry,
        inputs: tuple[Float[Array, "B E"], Float[Array, "B A"], Bool[Array, " B"]],
    ):
        return self._unroll_step(state, inputs, deterministic=True)

    def unroll(
        self,
        state: RSSMCarry,
        inputs: tuple[Float[Array, "B E"], Float[Array, "B A"], Bool[Array, " B"]],
        *,
        deterministic: bool = False,
    ) -> tuple[
        RSSMCarry,
        tuple[
            Float[Array, "B H"],
            Float[Array, "B Z"],
            Float[Array, "B NK"],
            Float[Array, "B NK"],
        ],
    ]:
        if deterministic:
            return self._unroll_deterministic(state, inputs)
        return self._unroll_stochastic(state, inputs)

    def __call__(
        self,
        embedding: Shaped[Array, "B T E"],
        action: Shaped[Array, "B T A"],
        is_first: Shaped[Array, "B T"],
        initial_state: tuple[Shaped[Array, "B H"], Shaped[Array, "B Z"]],
    ) -> RSSMOut:
        chex.assert_rank([embedding, action], 3)
        chex.assert_equal_shape_prefix([embedding, action, is_first], 2)
        chex.assert_axis_dimension(embedding, 2, self.cfg.embedding_dim)
        chex.assert_axis_dimension(action, 2, self.cfg.action_dim)

        initial_state = jax.lax.stop_gradient(initial_state)
        _carry, out = self.unroll(initial_state, (embedding, action, is_first))

        hidden, latent, prior, posterior = out

        # unwrap the latent and posterior into N categorical distributions of K classes
        N = self.cfg.num_latent_dists
        K = self.cfg.num_latent_classes
        prior = rearrange(prior, "... (N K) -> ... N K", N=N, K=K)
        posterior = rearrange(posterior, "... (N K) -> ... N K", N=N, K=K)
        return RSSMOut(
            hidden=hidden, prior=prior, posterior=posterior, latent_sample=latent
        )

    def init_imagination(self, embedding: Shaped[Array, "B E"]) -> RSSMOut:
        chex.assert_rank(embedding, 2)
        B, _E = embedding.shape

        # Compute the first hidden state using the image input
        initial_hidden, initial_latent = self.initialize_state(B)
        zero_action = jnp.zeros(shape=(B, self.cfg.action_dim), dtype=embedding.dtype)
        gru_in, _ = pack([initial_latent, zero_action], "B *")
        if self.gru_in_norm is not None:
            gru_in = self.gru_in_norm(gru_in)
        hidden, _ = self.gru(initial_hidden, gru_in)
        if self.hidden_norm is not None:
            hidden = self.hidden_norm(hidden)

        # Pass the initial hidden state to the representation model to get the posterior sample z
        repr_in, _ = pack([hidden, embedding], "B *")
        if self.repr_in_norm is not None:
            repr_in = self.repr_in_norm(repr_in)
        posterior_logits = self._apply_unimix(self.repr_model(repr_in))
        latent = self.sample(posterior_logits)

        prior = self._apply_unimix(self.trans_model(hidden))

        # Reshape
        N = self.cfg.num_latent_dists
        K = self.cfg.num_latent_classes
        prior = rearrange(prior, "... (N K) -> ... N K", N=N, K=K)
        return RSSMOut(hidden=hidden, latent_sample=latent, prior=prior)

    def imagine_step(self, rssm_state: RSSMOut, action: Float[Array, "B A"]) -> RSSMOut:
        h, z = rssm_state.hidden, rssm_state.latent_sample

        # Update hidden state
        gru_in, _ = pack([z, action], "B *")
        if self.gru_in_norm is not None:
            gru_in = self.gru_in_norm(gru_in)
        h, _ = self.gru(h, gru_in)
        if self.hidden_norm is not None:
            h = self.hidden_norm(h)

        # Update and sample a new latent
        prior = self._apply_unimix(self.trans_model(h))
        z = self.sample(prior)

        # Reshape
        N = self.cfg.num_latent_dists
        K = self.cfg.num_latent_classes
        prior = rearrange(prior, "... (N K) -> ... N K", N=N, K=K)
        # Note: no posterior because we don't have ground truth images embeddings any more!
        return RSSMOut(hidden=h, latent_sample=z, prior=prior)


class StateEncoder(nnx.Module):
    """Embed a flat state/proprioception vector for the unchanged RSSM."""

    def __init__(self, cfg: DreamerConfig, *, rngs: nnx.Rngs) -> None:
        self.cfg = cfg
        assert cfg.state_dim is not None
        self.layers = _compact_layers(
            nnx.Linear(cfg.state_dim, cfg.state_hidden_dim, rngs=rngs, dtype=cfg.dtype),
            make_norm(
                cfg.norm,
                cfg.state_hidden_dim,
                num_groups=cfg.norm_groups,
                dtype=cfg.dtype,
                rngs=rngs,
            ),
            cfg.activation_fn,
            nnx.Linear(
                cfg.state_hidden_dim, cfg.state_embed_dim, rngs=rngs, dtype=cfg.dtype
            ),
            make_norm(
                cfg.norm,
                cfg.state_embed_dim,
                num_groups=cfg.norm_groups,
                dtype=cfg.dtype,
                rngs=rngs,
            ),
            cfg.activation_fn,
        )

    def __call__(self, state: Float[Array, "... D"]) -> Float[Array, "... E"]:
        state = state.astype(jnp.float32)
        return self.layers(symlog(state) if self.cfg.symlog_states else state)


class StateDecoder(nnx.Module):
    """Reconstruct state values (in symlog space when configured)."""

    def __init__(self, cfg: DreamerConfig, *, rngs: nnx.Rngs) -> None:
        assert cfg.state_dim is not None
        self.layers = _compact_layers(
            nnx.Linear(
                cfg.wm_hidden_dim + cfg.latent_dim,
                cfg.state_hidden_dim,
                rngs=rngs,
                dtype=cfg.dtype,
            ),
            make_norm(
                cfg.norm,
                cfg.state_hidden_dim,
                num_groups=cfg.norm_groups,
                dtype=cfg.dtype,
                rngs=rngs,
            ),
            cfg.activation_fn,
            nnx.Linear(
                cfg.state_hidden_dim, cfg.state_dim, rngs=rngs, dtype=jnp.float32
            ),
        )

    def __call__(self, features: Float[Array, "... H+Z"]) -> Float[Array, "... D"]:
        return self.layers(features)


class Encoder(nnx.Module):
    """Embeds image inputs into a latent vector for use by the Dreamer RSSM."""

    def __init__(self, cfg: DreamerConfig, *, rngs: nnx.Rngs) -> None:
        # The original implementation has branches for both images (CNNs) and proprioception (MLPs). Since we're only
        # solving car racing I've simplified it to just the image path.
        # fmt: off
        # ruff: ignore[unnecessary-collection-call]
        conv_params: dict[str, Any] = dict(kernel_size=(4, 4), strides=2, padding="VALID", rngs=rngs, dtype=cfg.dtype)
        norm = lambda c: make_norm(cfg.norm, c, num_groups=cfg.norm_groups, dtype=cfg.dtype, rngs=rngs, spatial=True)
        self.layers = _compact_layers(
            nnx.Conv(in_features=cfg.img_channels, out_features=48,  **conv_params),  # 31 x 31
            norm(48),
            cfg.activation_fn,
            nnx.Conv(in_features=48,  out_features=96,  **conv_params),  # 14 x 14
            norm(96),
            cfg.activation_fn,
            nnx.Conv(in_features=96,  out_features=192, **conv_params),  #  6 x 6
            norm(192),
            cfg.activation_fn,
            nnx.Conv(in_features=192, out_features=384, **conv_params),  #  2 x 2
        )
        # fmt: on

    def __call__(self, x: Shaped[Array, "... H W C"]) -> Shaped[Array, "... E"]:
        x = self.layers(x)
        x = rearrange(x, "... H W C -> ... (H W C)")  # flatten
        return x


class Decoder(nnx.Module):
    def __init__(
        self,
        cfg: DreamerConfig,
        *,
        rngs: nnx.Rngs,
    ) -> None:
        in_feat = cfg.wm_hidden_dim + cfg.latent_dim
        # ruff: ignore[unnecessary-collection-call]
        conv_params: dict[str, Any] = dict(
            strides=2, padding="VALID", rngs=rngs, dtype=cfg.dtype
        )
        norm = lambda c, sp=True: make_norm(
            cfg.norm, c, num_groups=cfg.norm_groups, dtype=cfg.dtype, rngs=rngs, spatial=sp
        )
        self.layers = _compact_layers(
            nnx.Linear(in_feat, 384, rngs=rngs, dtype=cfg.dtype),  # 1x1
            norm(384, False),
            cfg.activation_fn,
            nnx.ConvTranspose(384, 192, kernel_size=(5, 5), **conv_params),  # 5x5
            norm(192),
            cfg.activation_fn,
            nnx.ConvTranspose(192, 96, kernel_size=(5, 5), **conv_params),  # 13x13
            norm(96),
            cfg.activation_fn,
            nnx.ConvTranspose(96, 48, kernel_size=(6, 6), **conv_params),  # 30x30
            norm(48),
            cfg.activation_fn,
            nnx.ConvTranspose(
                48, cfg.img_channels, kernel_size=(6, 6), **conv_params
            ),  # 64x64
        )

    def __call__(
        self, joint_latent: Shaped[Array, "... H+Z"]
    ) -> Shaped[Array, "... H W C"]:
        joint_latent = rearrange(joint_latent, "... (1 1 C) -> ... 1 1 C")
        img_means = self.layers(joint_latent)
        return img_means
