"""High-precision references and error bounds of the log_softmax and softmax drop-ins
(test_softmax_dropins_torch.py, test_softmax_dropins_jax.py).

Rows lie on the last axis. The references are mpmath values at the represented inputs, with
enough digits to resolve the probability of the classes below a confident maximum. A result
passes where its error is within

    K eps * scale + C * floor (+ half a spacing of a 16-bit output),

eps of the work dtype (float32 for 16-bit inputs) and K = 16 + D, D the largest gap
x_m - x_j of the classes whose exp(x_j - x_m) the work dtype represents: exp of the rounded
difference x_j - x_m costs D eps. The scale is the magnitude of the result for values and
the sum of the magnitudes of its terms for derivatives; at the maximum m of a row these are
the terms that avoid the cancellation (q = 1 - p_m the probability of the other classes):

- log_softmax, g - p sum(g): |g_j| + p_j sum|g|, and |g_m| q + p_m sum_{j != m} |g_j| at m;
- softmax, p (g - <g, p>): p_j (|g_j| + |g_m| + sum_k p_k (|g_k| + |g_m|)), and
  p_m (|g_m| q + sum_{k != m} p_k |g_k|) at m;
- the log_softmax tangent t - <t, p>: |t_j| + |t_m| + sum_k p_k (|t_k| + |t_m|), and
  |t_m| q + sum_{k != m} p_k |t_k| at m.

floor is the work dtype's smallest positive value (a subnormal), or its smallest normal
where subnormals flush (XLA on the CPU), times max|g| for derivatives: the terms of the sum
below it are lost. Every check rejects NaN where the reference is finite.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import mpmath
import numpy as np


class Reference(NamedTuple):
    log: np.ndarray  # log-probabilities
    p: np.ndarray  # probabilities
    dlog: np.ndarray  # g - p sum(g)
    dp: np.ndarray  # p (g - <g, p>)
    scale_log: np.ndarray  # error scales of dlog and dp (module docstring)
    scale_p: np.ndarray
    gap: np.ndarray  # the largest gap of each row, (rows, 1) without flush
    jlog: np.ndarray  # the log_softmax tangent g - <g, p>
    scale_jlog: np.ndarray


def _row(x: np.ndarray, g: np.ndarray, digits: int) -> tuple[list[float], ...]:
    with mpmath.workdps(digits):
        top = max(x)
        m = int(np.argmax(x))
        d = [mpmath.mpf(float(v)) - mpmath.mpf(float(top)) for v in x]
        e = [mpmath.exp(v) for v in d]
        norm = mpmath.fsum(e)
        log_norm = mpmath.log(norm)
        p = [v / norm for v in e]
        gm = [mpmath.mpf(float(v)) for v in g]
        total = mpmath.fsum(gm)
        dot = mpmath.fsum(a * b for a, b in zip(gm, p, strict=True))
        q = mpmath.fsum(p[j] for j in range(len(p)) if j != m)
        abs_g = [abs(v) for v in gm]
        abs_rest = mpmath.fsum(abs_g[j] for j in range(len(p)) if j != m)
        weighted = mpmath.fsum(p[j] * abs_g[j] for j in range(len(p)) if j != m)
        weighted_all = mpmath.fsum(a * b for a, b in zip(p, abs_g, strict=True))
        log = [float(v - log_norm) for v in d]
        dlog = [float(a - b * total) for a, b in zip(gm, p, strict=True)]
        dp = [float(b * (a - dot)) for a, b in zip(gm, p, strict=True)]
        scale_log = [float(abs_g[j] + p[j] * (abs_rest + abs_g[m])) for j in range(len(p))]
        scale_log[m] = float(abs_g[m] * q + p[m] * abs_rest)
        spread = weighted_all + abs_g[m]
        scale_p = [float(p[j] * (abs_g[j] + abs_g[m] + spread)) for j in range(len(p))]
        scale_p[m] = float(p[m] * (abs_g[m] * q + weighted))
        jlog = [float(a - dot) for a in gm]
        scale_jlog = [float(abs_g[j] + spread) for j in range(len(p))]
        scale_jlog[m] = float(abs_g[m] * q + weighted)
        return log, [float(v) for v in p], dlog, dp, scale_log, scale_p, jlog, scale_jlog


def reference(x: np.ndarray, g: np.ndarray) -> Reference:
    """References of rows x (float64 values of the inputs; finite or -inf, last axis the
    classes) and cotangents g."""
    x = np.asarray(x, np.float64)
    g = np.asarray(g, np.float64)
    shape = x.shape
    rows = x.reshape(-1, shape[-1])
    grads = g.reshape(-1, shape[-1])
    fields: list[list[list[float]]] = [[] for _ in range(8)]
    gaps = []
    for row, grad in zip(rows, grads, strict=True):
        finite = np.sort(row[np.isfinite(row)])
        gap = float(finite[-1] - finite[-2]) if finite.size > 1 else 0.0
        digits = 40 + int(gap / math.log(10))
        for field, value in zip(fields, _row(row, grad, digits), strict=True):
            field.append(value)
        gaps.append(float(finite[-1] - finite[0]) if finite.size else 0.0)
    log, p, dlog, dp, scale_log, scale_p, jlog, scale_jlog = (
        np.array(f, np.float64).reshape(shape) for f in fields
    )
    gap = np.array(gaps).reshape(*shape[:-1], 1)
    return Reference(log, p, dlog, dp, scale_log, scale_p, gap, jlog, scale_jlog)


class Work(NamedTuple):
    eps: float
    floor: float  # smallest positive (or normal, where subnormals flush) value
    log_floor: float


def work(dtype_name: str, flush: bool = False) -> Work:
    """The work dtype of an input dtype ("float16", "bfloat16", "float32", "float64")."""
    wide = dtype_name == "float64"
    info = np.finfo(np.float64 if wide else np.float32)
    floor = float(info.tiny) if flush else float(info.smallest_subnormal)
    return Work(float(info.eps), floor, math.log(floor))


_SIXTEEN = {"float16": (11, -14), "bfloat16": (8, -126)}


def spacing(dtype_name: str, r: np.ndarray) -> np.ndarray:
    """The spacing of a 16-bit dtype at |r| (0 for the work dtypes)."""
    if dtype_name not in _SIXTEEN:
        return np.zeros_like(r)
    digits, emin = _SIXTEEN[dtype_name]
    with np.errstate(divide="ignore"):
        exponent = np.floor(np.log2(np.abs(r)))
    exponent = np.where(np.isfinite(exponent), np.maximum(exponent, emin), emin)
    return np.exp2(exponent - (digits - 1))


def bound(
    dtype_name: str,
    ref: Reference,
    reference_values: np.ndarray,
    scale: np.ndarray,
    gscale: float,
    flush: bool = False,
) -> np.ndarray:
    """The allowed error of each entry (module docstring)."""
    w = work(dtype_name, flush)
    classes = reference_values.shape[-1]
    gap = np.minimum(ref.gap, -w.log_floor)
    k = 16 + gap
    allowed = k * w.eps * scale + classes * w.floor * gscale
    return allowed + 0.5 * spacing(dtype_name, reference_values) * (1 + 2 * w.eps)


def check(
    name: str,
    actual: np.ndarray,
    expected: np.ndarray,
    allowed: np.ndarray,
) -> None:
    """Assert |actual - expected| <= allowed entrywise; infinities must match, and NaN only
    where the reference is NaN."""
    actual = np.asarray(actual, np.float64)
    nan = np.isnan(expected)
    assert np.array_equal(np.isnan(actual), nan), f"{name}: NaN pattern differs"
    infinite = np.isinf(expected)
    assert np.array_equal(actual[infinite], expected[infinite]), f"{name}: infinities differ"
    finite = ~(nan | infinite)
    error = np.abs(actual[finite] - expected[finite])
    excess = error - allowed[finite]
    if excess.size and not np.all(excess <= 0):
        worst = int(np.argmax(excess))
        raise AssertionError(
            f"{name}: error {error[worst]:.3e} exceeds {allowed[finite][worst]:.3e} at "
            f"value {expected[finite][worst]:.6e} (got {actual[finite][worst]:.6e})"
        )
