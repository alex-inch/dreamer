"""Configurable normalization layers shared across Dreamer modules."""

import math
from typing import Literal

import jax
import jax.numpy as jnp
from flax import nnx
from jaxtyping import Array, Float

NormType = Literal["none", "layernorm", "batchnorm", "groupnorm"]


class FeatureGroupNorm(nnx.Module):
    """GroupNorm over only the trailing feature axis, supporting arbitrary leading
    batch/time axes such as ``(B, D)`` and ``(B, T, D)``."""

    def __init__(
        self,
        num_features: int,
        num_groups: int,
        *,
        epsilon: float = 1e-5,
        dtype: jax.typing.DTypeLike | None = None,
    ) -> None:
        self.num_features = num_features
        self.num_groups = math.gcd(num_groups, num_features)
        self.group_size = num_features // self.num_groups
        self.epsilon = epsilon
        self.dtype = dtype
        self.scale = nnx.Param(jnp.ones((num_features,), dtype=jnp.float32))
        self.bias = nnx.Param(jnp.zeros((num_features,), dtype=jnp.float32))

    def __call__(self, x: Float[Array, "... C"]) -> Float[Array, "... C"]:
        x_f32 = x.astype(jnp.float32)
        grouped = x_f32.reshape(*x.shape[:-1], self.num_groups, self.group_size)
        mean = jnp.mean(grouped, axis=-1, keepdims=True)
        var = jnp.var(grouped, axis=-1, keepdims=True)
        normed = (grouped - mean) * jax.lax.rsqrt(var + self.epsilon)
        out = normed.reshape(x.shape) * self.scale[...] + self.bias[...]
        return out.astype(self.dtype if self.dtype is not None else x.dtype)


class SpatialGroupNorm(nnx.Module):
    """GroupNorm over ``(H, W, group_size)`` for image tensors ``(..., H, W, C)``,
    preserving arbitrary leading batch/time axes."""

    def __init__(
        self,
        num_features: int,
        num_groups: int,
        *,
        epsilon: float = 1e-5,
        dtype: jax.typing.DTypeLike | None = None,
    ) -> None:
        self.num_features = num_features
        self.num_groups = math.gcd(num_groups, num_features)
        self.group_size = num_features // self.num_groups
        self.epsilon = epsilon
        self.dtype = dtype
        self.scale = nnx.Param(jnp.ones((num_features,), dtype=jnp.float32))
        self.bias = nnx.Param(jnp.zeros((num_features,), dtype=jnp.float32))

    def __call__(self, x: Float[Array, "... H W C"]) -> Float[Array, "... H W C"]:
        x_f32 = x.astype(jnp.float32)
        grouped = x_f32.reshape(*x.shape[:-1], self.num_groups, self.group_size)
        mean = jnp.mean(grouped, axis=(-4, -3, -1), keepdims=True)
        var = jnp.var(grouped, axis=(-4, -3, -1), keepdims=True)
        normed = (grouped - mean) * jax.lax.rsqrt(var + self.epsilon)
        out = normed.reshape(x.shape) * self.scale[...] + self.bias[...]
        return out.astype(self.dtype if self.dtype is not None else x.dtype)


def make_norm(
    norm: NormType,
    num_features: int,
    *,
    num_groups: int = 8,
    dtype: jax.typing.DTypeLike | None = None,
    rngs: nnx.Rngs,
    spatial: bool = False,
) -> nnx.Module | None:
    """Create the configured normalization layer, or ``None`` when ``norm == 'none'``."""
    if norm == "none":
        return None
    if norm == "layernorm":
        return nnx.LayerNorm(
            num_features,
            epsilon=1e-5,
            dtype=dtype,
            param_dtype=jnp.float32,
            rngs=rngs,
        )
    if norm == "batchnorm":
        return nnx.BatchNorm(
            num_features,
            momentum=0.99,
            epsilon=1e-5,
            dtype=dtype,
            param_dtype=jnp.float32,
            rngs=rngs,
        )
    if norm == "groupnorm":
        if spatial:
            return SpatialGroupNorm(num_features, num_groups, dtype=dtype)
        return FeatureGroupNorm(num_features, num_groups, dtype=dtype)
    raise ValueError(f"Unknown norm type: {norm!r}")
