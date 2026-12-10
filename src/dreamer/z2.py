"""Exact Z2 (left<->right reflection) equivariant and invariant Flax NNX modules.

Every Z2-paired feature tensor has an even last dimension ``2 * D`` arranged as
``[left_half, right_half]``. The group generator swaps the two halves via
:func:`z2_swap`.
"""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from flax import nnx
from jaxtyping import Array, Float


def z2_swap(x: Float[Array, "... 2D"]) -> Float[Array, "... 2D"]:
    """Swap the left and right halves along the last axis."""
    left, right = jnp.split(x, 2, axis=-1)
    return jnp.concatenate([right, left], axis=-1)


def z2_pack(
    a: Float[Array, "... 2Da"], b: Float[Array, "... 2Db"]
) -> Float[Array, "... 2Da+2Db"]:
    """Pack two paired tensors ``[a_L, a_R]`` and ``[b_L, b_R]`` into ``[a_L, b_L, a_R, b_R]``."""
    a_l, a_r = jnp.split(a, 2, axis=-1)
    b_l, b_r = jnp.split(b, 2, axis=-1)
    return jnp.concatenate([a_l, b_l, a_r, b_r], axis=-1)


def z2_unpack(
    x: Float[Array, "... 2Da+2Db"], da: int
) -> tuple[Float[Array, "... 2Da"], Float[Array, "... 2Db"]]:
    """Inverse of :func:`z2_pack`: unpack ``[a_L, b_L, a_R, b_R]`` into ``([a_L, a_R], [b_L, b_R])``."""
    left, right = jnp.split(x, 2, axis=-1)
    return (
        jnp.concatenate([left[..., :da], right[..., :da]], axis=-1),
        jnp.concatenate([left[..., da:], right[..., da:]], axis=-1),
    )


def z2_interleave_hz(
    joint_latent: Float[Array, "... H+Z"], hidden_dim: int
) -> Float[Array, "... H+Z"]:
    """Convert ``[h_L, h_R, z_L, z_R]`` into paired ``[h_L, z_L, h_R, z_R]``."""
    return z2_pack(joint_latent[..., :hidden_dim], joint_latent[..., hidden_dim:])


class Z2Linear(nnx.Module):
    """Exact Z2-equivariant linear layer over paired ``[x_L, x_R]`` vectors.

    Computes ``y_L = W_self x_L + W_cross x_R + b`` and
    ``y_R = W_self x_R + W_cross x_L + b`` with shared weights across both halves.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        use_bias: bool = True,
        dtype: Any = jnp.float32,
        rngs: nnx.Rngs,
    ) -> None:
        if in_features % 2 != 0 or out_features % 2 != 0:
            raise ValueError(
                f"Z2Linear requires even feature dims, got ({in_features}, {out_features})"
            )
        d_in = in_features // 2
        d_out = out_features // 2
        # Scale variance by 0.5 per branch so self_proj(x_L) + cross_proj(x_R) matches
        # standard LeCun-normal variance for a dense (2*d_in -> 2*d_out) layer.
        init = nnx.initializers.variance_scaling(0.5, "fan_in", "truncated_normal")
        self.self_proj = nnx.Linear(
            d_in, d_out, use_bias=use_bias, kernel_init=init, dtype=dtype, rngs=rngs
        )
        self.cross_proj = nnx.Linear(
            d_in, d_out, use_bias=False, kernel_init=init, dtype=dtype, rngs=rngs
        )

    def __call__(self, x: Float[Array, "... 2Din"]) -> Float[Array, "... 2Dout"]:
        x_l, x_r = jnp.split(x, 2, axis=-1)
        y_l = self.self_proj(x_l) + self.cross_proj(x_r)
        y_r = self.self_proj(x_r) + self.cross_proj(x_l)
        return jnp.concatenate([y_l, y_r], axis=-1)


class Z2InvariantLinear(nnx.Module):
    """Exact Z2-invariant projection from paired ``[x_L, x_R]`` to invariant outputs.

    Pools ``(x_L, x_R)`` into smooth symmetric features
    ``[0.5 * (x_L + x_R), sqrt((x_L - x_R)^2 + eps)]`` before a standard linear layer.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        dtype: Any = jnp.float32,
        rngs: nnx.Rngs,
    ) -> None:
        if in_features % 2 != 0:
            raise ValueError(
                f"Z2InvariantLinear requires even in_features, got {in_features}"
            )
        self.proj = nnx.Linear(in_features, out_features, dtype=dtype, rngs=rngs)

    def __call__(self, x: Float[Array, "... 2Din"]) -> Float[Array, "... Dout"]:
        x_l, x_r = jnp.split(x, 2, axis=-1)
        sym_avg = 0.5 * (x_l + x_r)
        # Smooth L1-like symmetric difference so asymmetric L/R states remain distinguishable.
        diff = (x_l - x_r).astype(jnp.float32)
        sym_diff = jnp.sqrt(diff * diff + jnp.float32(1e-6)).astype(x.dtype)
        return self.proj(jnp.concatenate([sym_avg, sym_diff], axis=-1))


class Z2GRUCell(nnx.Module):
    """Exact Z2-equivariant GRU cell matching ``nnx.GRUCell``'s interface."""

    def __init__(
        self,
        in_features: int,
        hidden_features: int,
        *,
        dtype: Any = jnp.float32,
        rngs: nnx.Rngs,
    ) -> None:
        self.hidden_features = hidden_features
        self.dtype = dtype
        self.ir = Z2Linear(in_features, hidden_features, dtype=dtype, rngs=rngs)
        self.iz = Z2Linear(in_features, hidden_features, dtype=dtype, rngs=rngs)
        self.in_proj = Z2Linear(in_features, hidden_features, dtype=dtype, rngs=rngs)
        self.hr = Z2Linear(
            hidden_features, hidden_features, use_bias=False, dtype=dtype, rngs=rngs
        )
        self.hz = Z2Linear(
            hidden_features, hidden_features, use_bias=False, dtype=dtype, rngs=rngs
        )
        self.hn = Z2Linear(
            hidden_features, hidden_features, use_bias=True, dtype=dtype, rngs=rngs
        )

    def initialize_carry(
        self, input_shape: tuple[int, ...], rngs: nnx.Rngs | None = None
    ) -> Float[Array, "B H"]:
        del rngs
        return jnp.zeros((*input_shape[:-1], self.hidden_features), dtype=self.dtype)

    def __call__(
        self,
        carry: Float[Array, "B H"],
        inputs: Float[Array, "B In"],
    ) -> tuple[Float[Array, "B H"], Float[Array, "B H"]]:
        r = nnx.sigmoid(self.ir(inputs) + self.hr(carry))
        z = nnx.sigmoid(self.iz(inputs) + self.hz(carry))
        n = nnx.tanh(self.in_proj(inputs) + r * self.hn(carry))
        new_carry = ((1.0 - z) * n + z * carry).astype(carry.dtype)
        return new_carry, new_carry
