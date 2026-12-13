import jax
import jax.numpy as jnp
from jaxtyping import Array, ArrayLike, Shaped


def get_bins(n_bins: int = 127, max_exp: int = 9):
    "Construct the vector of bins B used in twohot encoding."
    assert n_bins % 2 == 1  # should be odd for how this is being constructed.
    half = n_bins // 2
    return jnp.arange(-half, half + 1, dtype=jnp.float32) / half * max_exp


def twohot_encode(
    x: Shaped[Array, "..."],
    B: Shaped[Array, "N"],  # ruff: ignore[undefined-name]
) -> Shaped[Array, "... N"]:
    """The twohot encoding is a generalisation of onehot encoding which can smoothly represent any real value.

    The input should be in the same space as the bins. For Dreamer, both are raw values
    and the bins are symexp-spaced (see DreamerV3's symexp_twohot head).

    B must contain at least two strictly increasing bin centres. Values outside
    the bin range are clipped to its endpoints.
    """
    x = jnp.clip(x, B[0], B[-1])
    hi = jnp.clip(jnp.searchsorted(B, x, side="right"), 1, B.size - 1)
    lo = hi - 1

    # Use the enclosing bins' actual spacing: even an evenly spaced grid has
    # slightly different interval widths after rounding to float32.
    w_hi = (x - B[lo]) / (B[hi] - B[lo])
    return (
        jax.nn.one_hot(lo, B.size) * (1 - w_hi[..., None])
        + jax.nn.one_hot(hi, B.size) * w_hi[..., None]
    )


def twohot_decode(
    x: Shaped[Array, "... N"],
    B: Shaped[Array, "N"],  # ruff: ignore[undefined-name]
) -> Shaped[Array, "..."]:
    """Reverse process of the twohot encoding: the expected value of x over the bins.

    B must be symmetric about zero with an odd number of bins, as from get_bins. Each
    positive bin is weighted by the difference between its probability and that of its
    negative twin, so a symmetric distribution decodes to exactly zero even when the
    outer bins are huge (DreamerV3 sums the pairs for the same reason).
    """
    mid = B.size // 2
    positive = x[..., mid + 1 :]
    negative = x[..., :mid][..., ::-1]
    return x[..., mid] * B[mid] + ((positive - negative) * B[mid + 1 :]).sum(-1)


def symlog(x: ArrayLike):
    return jnp.sign(x) * jnp.log(jnp.abs(x) + 1)


def symexp(x: ArrayLike):
    return jnp.sign(x) * (jnp.exp(jnp.abs(x)) - 1)
