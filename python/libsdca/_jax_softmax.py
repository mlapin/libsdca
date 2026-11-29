"""log_softmax and softmax of jax.nn, accurate where the row maximum dominates.

jax.nn computes log_softmax at the row maximum m as -log(1 + s), s the sum of exp(x_j - x_m)
over the other classes: below s = eps it rounds to 0 although -log1p(s) is representable, and
the derivative there, g_m - p_m G (G the sum of the cotangent), cancels. Softmax rounds p_m to
1 and its derivative p_m (g_m - <g, p>) cancels the same way.

Here the entry of the maximum is a sum over the other classes: log p_m = -log1p(s), and
the derivatives at m are g_m q - R p_m (log_softmax; q = s / (1 + s)
the probability of the other classes, R the sum of g over them) and p_m (g_m q - S) (softmax;
S the sum of g_j p_j over the other classes). Each function is a custom_jvp whose tangent map
keeps the entry of the maximum apart, so that forward mode and its transpose (reverse mode)
are both accurate there; higher derivatives differentiate the tangent map.

The tangent maps split the tangent into the entry of the maximum and the others with a
primitive that multiplies by the 0/1 indicator in forward mode (products that XLA fuses into
the row sums) and whose transpose selects, so that in reverse mode a cotangent that
overflows stays in its class (a product with the indicator gives 0 * inf = NaN). The
derivatives are finite wherever jax.nn's are, except that reverse mode of log_softmax sums
the cotangents of the other classes (R): where that sum overflows and the sum over all
classes does not, the row is infinite (a tangent map is linear in its tangent and cannot
branch on it). An infinite tangent makes its row NaN in forward mode (0 * inf; jax.nn's row
has no finite entry either).

16-bit inputs are computed in float32 and the results rounded once to their dtype.
"""

from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend import core
from jax.interpreters import ad, batching, mlir
from jax.typing import ArrayLike

__all__ = ["log_softmax", "softmax"]

_HALF = (jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16))
_NEG_INF = -np.inf


def _parts(x: jax.Array) -> tuple[jax.Array, ...]:
    """(log p, the indicator of a unique maximum, p, p_m, q) of rows on the last axis
    (keepdims), q = s / (1 + s) the probability of the other classes.

    s sums e = exp(x_j - x_m) over the classes below the maximum as the sum of e - floor(e)
    (e <= 1 is 1 exactly at a maximum), and the plain sum of e less s counts the tied
    maxima: on XLA's CPU, an argmax or a select inside a reduction costs more than the row
    itself. Rows with tied maxima (q >= 1/2) have a zero indicator and take the plain
    derivative formulas.
    """
    top = jnp.max(x, axis=-1, keepdims=True)
    d = x - top
    e = jnp.exp(d)
    whole = jnp.floor(e)
    # top - top is NaN for a maximum of +inf or NaN (and a row of -inf only): the row is NaN.
    s = jnp.sum(e - whole, axis=-1, keepdims=True) + (top - top)
    ties = jnp.maximum(jnp.round(jnp.sum(e, axis=-1, keepdims=True) - s), 1) - 1
    norm = (ties + 1) + s
    unique = whole * (ties == 0).astype(x.dtype)
    return d - jnp.log1p(ties + s), unique, e / norm, 1 / norm, s / norm


def _split_impl(unique: jax.Array, t: jax.Array) -> list[jax.Array]:
    # t - t u rather than t (1 - u): the same values (u is 0 or 1), and XLA's CPU runs the
    # row sums and the output of forward mode at stock speed only in this form.
    top = t * unique
    return [top, t - top]


# (t at a unique maximum, t at the other classes), linear in t: forward mode multiplies by the
# indicator, which XLA's CPU fuses into the row sums, where a select feeding a reduction
# writes an (N, C) array; the transpose selects (an infinite cotangent stays in its class).
_split_p = core.Primitive("libsdca_softmax_split")
_split_p.multiple_results = True
_split_p.def_impl(_split_impl)
_split_p.def_abstract_eval(lambda unique, t: [t, t])
mlir.register_lowering(_split_p, mlir.lower_fun(_split_impl, multiple_results=True))


def _split_jvp(primals: tuple[Any, ...], tangents: tuple[Any, ...]) -> tuple[Any, Any]:
    # Linear in t; the indicator is piecewise constant (a zero derivative).
    unique, t = primals
    return _split_p.bind(unique, t), _split_p.bind(unique, ad.instantiate_zeros(tangents[1]))


def _split_transpose(cts: list[Any], unique: jax.Array, t: Any) -> list[Any]:
    del t
    top, rest = (ad.instantiate_zeros(c) for c in cts)
    return [None, jnp.where(unique > 0, top, rest)]


def _split_batch(args: tuple[Any, ...], dims: tuple[Any, ...]) -> tuple[Any, list[int]]:
    unique, t = args
    size = unique.shape[dims[0]] if dims[0] is not None else t.shape[dims[1]]
    unique = batching.bdim_at_front(unique, dims[0], size)
    t = batching.bdim_at_front(t, dims[1], size)
    return _split_p.bind(unique, t), [0, 0]


ad.primitive_jvps[_split_p] = _split_jvp
ad.primitive_transposes[_split_p] = _split_transpose
batching.primitive_batchers[_split_p] = _split_batch


def _split(t: jax.Array, unique: jax.Array, p: jax.Array) -> tuple[jax.Array, jax.Array]:
    """t_m and the sum of p_j t_j over the other classes (keepdims; t_m = 0 and the sum
    over all classes in rows of tied maxima)."""
    top, rest = _split_p.bind(jax.lax.stop_gradient(unique), t)
    return jnp.sum(top, axis=-1, keepdims=True), jnp.sum(p * rest, axis=-1, keepdims=True)


def _select(unique: jax.Array, top: jax.Array, rest: jax.Array) -> jax.Array:
    """top at a unique maximum, rest elsewhere: a select, so that an infinite entry stays in its
    class (a product with the indicator turned the others into 0 * inf = NaN)."""
    return jnp.where(unique > 0, top, rest)


@jax.custom_jvp
def _log_softmax_rows(x: jax.Array) -> jax.Array:
    return _parts(x)[0]


@_log_softmax_rows.defjvp
def _log_softmax_jvp(primals: tuple[Any, ...], tangents: tuple[Any, ...]) -> tuple[Any, Any]:
    (x,), (t,) = primals, tangents
    out, unique, p, p_top, q = _parts(x)
    t_top, a = _split(t, unique, p)
    # t - <p, t>; at the maximum t_m q - a. Transposed: g - p G, and g_m q - R p_m there.
    return out, _select(unique, t_top * q - a, t - (p_top * t_top + a))


@jax.custom_jvp
def _softmax_rows(x: jax.Array) -> jax.Array:
    return _parts(x)[2]


@_softmax_rows.defjvp
def _softmax_jvp(primals: tuple[Any, ...], tangents: tuple[Any, ...]) -> tuple[Any, Any]:
    (x,), (t,) = primals, tangents
    _, unique, p, p_top, q = _parts(x)
    t_top, a = _split(t, unique, p)
    # p (t - <p, t>); at the maximum p_m (t_m q - a), and its transpose alike. Distributed
    # over the differences, which may overflow where their products with p do not.
    top = (p_top * q) * t_top + p_top * -a
    return p, _select(unique, top, p * t + p * -(p_top * t_top + a))


def _axes(axis: Any, ndim: int) -> tuple[int, ...]:
    if axis is None:
        return tuple(range(ndim))
    axes = (axis,) if isinstance(axis, int | np.integer) else tuple(axis)
    for a in axes:
        if not isinstance(a, int | np.integer) or isinstance(a, bool):
            raise TypeError(f"axis must be an int, a tuple of ints or None, not {axis!r}")
        if not -ndim <= a < max(ndim, 1):
            raise ValueError(f"axis {a} is out of bounds for an array of dimension {ndim}")
    normal = tuple(sorted({int(a) % max(ndim, 1) for a in axes}))
    if len(normal) != len(axes):
        raise ValueError(f"repeated axis in {axis!r}")
    return normal if ndim else ()


def _apply(rows: Any, name: str, x: ArrayLike, axis: Any, where: ArrayLike | None) -> jax.Array:
    if not isinstance(x, jax.Array | np.ndarray | np.generic | int | float):
        raise TypeError(f"{name}: x must be an array, not {type(x).__name__}")
    x = jnp.asarray(x)
    if jnp.issubdtype(x.dtype, jnp.complexfloating):
        raise TypeError(f"{name}: expected a real input, got {x.dtype}")
    if not jnp.issubdtype(x.dtype, jnp.floating):
        x = x.astype(jax.eval_shape(jnp.exp, jax.ShapeDtypeStruct((), x.dtype)).dtype)
    if where is not None:
        x = jnp.where(where, x, _NEG_INF)
    axes = _axes(axis, x.ndim)
    rest = tuple(i for i in range(x.ndim) if i not in axes)
    order = rest + axes
    moved = jnp.transpose(x, order) if order != tuple(range(x.ndim)) else x
    lead = moved.shape[: len(rest)]
    classes = int(np.prod(moved.shape[len(rest) :], dtype=np.int64))
    if classes == 0:  # empty rows
        return x
    work = jnp.float32 if x.dtype in _HALF else x.dtype
    out = rows(moved.reshape(*lead, classes).astype(work)).astype(x.dtype)
    out = out.reshape(moved.shape)
    if order != tuple(range(x.ndim)):
        out = jnp.transpose(out, tuple(int(i) for i in np.argsort(order)))
    if where is not None:
        out = jnp.where(where, out, _NEG_INF if name == "log_softmax" else 0.0)
    return out


@functools.partial(jax.jit, static_argnames=("axis",))
def log_softmax(x: ArrayLike, axis: Any = -1, where: ArrayLike | None = None) -> jax.Array:
    """jax.nn.log_softmax, accurate where one class dominates its row.

    Takes jax.nn's arguments: axis an int, a tuple of ints or None (all axes), and where a
    mask of the elements to include (the others give -inf). 16-bit inputs are computed in
    float32 and the result rounded once to their dtype.

    Raises:
        TypeError: For a complex input or an axis that is not an int, a tuple or None.
        ValueError: For an axis out of bounds or repeated.
    """
    return _apply(_log_softmax_rows, "log_softmax", x, axis, where)


@functools.partial(jax.jit, static_argnames=("axis",))
def softmax(x: ArrayLike, axis: Any = -1, where: ArrayLike | None = None) -> jax.Array:
    """jax.nn.softmax with derivatives accurate where one class dominates its row.

    Takes jax.nn's arguments, as log_softmax (masked elements give 0). The values are
    jax.nn's, computed in float32 for 16-bit inputs.

    Raises:
        TypeError: For a complex input or an axis that is not an int, a tuple or None.
        ValueError: For an axis out of bounds or repeated.
    """
    return _apply(_softmax_rows, "softmax", x, axis, where)
