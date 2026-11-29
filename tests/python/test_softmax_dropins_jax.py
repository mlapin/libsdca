"""libsdca.jax.log_softmax and softmax against high-precision references
(softmax_references) and jax.nn."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import jax.test_util
import libsdca.jax as LJ
import numpy as np
import pytest
from softmax_references import bound, check, reference

jax.config.update("jax_enable_x64", True)

DTYPES = ("float32", "float64", "bfloat16", "float16")
RowFunction = Callable[..., jax.Array]
NAMES = {LJ.log_softmax: "log_softmax", LJ.softmax: "softmax"}
JAX_NN = {LJ.log_softmax: jax.nn.log_softmax, LJ.softmax: jax.nn.softmax}
# XLA flushes subnormals on the CPU.
FLUSH = jax.default_backend() == "cpu"


def _numpy(a: jax.Array) -> np.ndarray:
    return np.asarray(jnp.asarray(a, jnp.float64))


def _check_row_function(x: jax.Array, g: jax.Array, axis: int) -> None:
    """Values and vector-Jacobian products of both functions against the references."""
    name = str(x.dtype)
    ref = reference(np.moveaxis(_numpy(x), axis, -1), np.moveaxis(_numpy(g), axis, -1))
    gscale = float(np.abs(_numpy(g)).max(initial=0.0))
    for function, values, grads, scale in (
        (LJ.log_softmax, ref.log, ref.dlog, ref.scale_log),
        (LJ.softmax, ref.p, ref.dp, ref.scale_p),
    ):
        y, vjp = jax.vjp(lambda z, f=function: f(z, axis=axis), x)
        (grad,) = vjp(g)
        assert y.dtype == x.dtype and grad.dtype == x.dtype
        label = f"{NAMES[function]} {name}"
        value_scale = np.abs(np.where(np.isfinite(values), values, 0.0))
        check(
            f"{label} value",
            np.moveaxis(_numpy(y), axis, -1),
            values,
            bound(name, ref, values, value_scale, 1.0, FLUSH),
        )
        check(
            f"{label} gradient",
            np.moveaxis(_numpy(grad), axis, -1),
            grads,
            bound(name, ref, grads, scale, gscale, FLUSH),
        )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(("shape", "axis"), [((7, 13), 1), ((3, 4, 5), 0), ((9,), 0)])
def test_random_rows(dtype: str, shape: tuple[int, ...], axis: int) -> None:
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.standard_normal(shape) * 3).astype(dtype)
    g = jnp.asarray(rng.standard_normal(shape)).astype(dtype)
    _check_row_function(x, g, axis)


MARGINS = {
    "float32": [5.0, 20.0, 35.0, 50.0, 65.0, 80.0],
    "float64": [20.0, 40.0, 100.0, 300.0, 600.0, 700.0],
    "bfloat16": [4.0, 8.0, 12.0, 16.0, 20.0, 24.0],
    "float16": [4.0, 8.0, 12.0, 16.0, 20.0, 24.0],
}


def _confident(dtype: str, margins: list[float], classes: int = 1000) -> np.ndarray:
    rng = np.random.default_rng(1)
    x = rng.standard_normal((len(margins), classes))
    x[:, 3] = x.max(1) + np.asarray(margins)
    return np.asarray(jnp.asarray(x).astype(dtype).astype(jnp.float64))


@pytest.mark.parametrize("dtype", DTYPES)
def test_confident_rows(dtype: str) -> None:
    """1000 classes, one ahead of the others by the margins: the label and random
    cotangents."""
    x = _confident(dtype, MARGINS[dtype])
    onehot = np.zeros(x.shape)
    onehot[:, 3] = -1
    _check_row_function(jnp.asarray(x).astype(dtype), jnp.asarray(onehot).astype(dtype), 1)
    g = np.random.default_rng(2).standard_normal(x.shape)
    _check_row_function(jnp.asarray(x).astype(dtype), jnp.asarray(g).astype(dtype), 1)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_target_gradient(dtype: str) -> None:
    """-log_softmax(x)[y]: jax.nn loses the target gradient p_y - 1 of confident rows; the
    drop-in keeps it."""
    margins = [30.0, 50.0, 70.0] if dtype == "float32" else [60.0, 100.0, 300.0]
    x = jnp.asarray(_confident(dtype, margins)).astype(dtype)
    onehot = np.zeros(x.shape)
    onehot[:, 3] = -1
    ref = reference(_numpy(x), onehot)

    def target_gradient(log_softmax: RowFunction) -> jax.Array:
        return jax.grad(lambda z: -jnp.sum(log_softmax(z)[:, 3]))(x)[:, 3]

    assert np.all(_numpy(target_gradient(jax.nn.log_softmax)) == 0)
    grad = _numpy(target_gradient(LJ.log_softmax))
    exact = ref.dlog[:, 3]
    tol = (16 + 120) * np.finfo(dtype).eps
    assert np.all(np.abs(grad / exact - 1) <= tol), (grad, exact)


@pytest.mark.parametrize("dtype", DTYPES)
def test_tied_maxima(dtype: str) -> None:
    rows = jnp.asarray(
        [
            [2.0, 2.0, 0.0, -1.0, -3.0],
            [1.0, -30.0, 1.0, 1.0, -30.0],
            [0.5, 0.5, 0.5, 0.5, 0.5],
            [30.0, -30.0, -30.0, 30.0, 0.0],
        ]
    ).astype(dtype)
    g = jnp.asarray(np.random.default_rng(3).standard_normal(rows.shape)).astype(dtype)
    _check_row_function(rows, g, 1)
    for function in (LJ.log_softmax, LJ.softmax):
        y = function(rows)
        assert y[0, 0] == y[0, 1] and y[2, 0] == y[2, 4]
        grad = jax.grad(lambda z, f=function: jnp.sum(f(z)[:, 0]))(rows)
        assert grad[2, 1] == grad[2, 2]


# Logits and cotangents in units of the dtype's largest finite number m (as in the PyTorch
# tests): opposite-sign extremes.
EXTREMES = [
    ([0.0, 0.0], [1.0, -1.0]),
    ([0.0, 0.0], [-1.0, 1.0]),
    ([1.0, 0.0], [1.0, -1.0]),
    ([0.0, 1.0], [1.0, -1.0]),
    ([0.0, 0.0, 0.0, 0.0], [1.0, -1.0, 1.0, -1.0]),
    ([3.0, 0.0, -1.0, 2.0], [1.0, -1.0, 0.5, -1.0]),
    ([0.0, -2.0, -5.0], [-1.0, 1.0, 1.0]),
    ([1e-3, 0.0, 0.0, 0.0, 0.0], [1.0, -1.0, -1.0, -1.0, -1.0]),  # t_m q - a overflows
    ([1.0, 0.0, 0.0], [-0.5, 0.75, 0.75]),
    ([30.0, 0.0, -1.0], [1.0, -1.0, 0.25]),
]


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case", range(len(EXTREMES)))
def test_opposite_sign_extreme_cotangents(dtype: str, case: int) -> None:
    """Finite cotangents and tangents near the largest finite number. An entry that overflows
    stays in its class (the tangent map selects the maximum; products with a 0/1 indicator
    turned the other classes into 0 * inf = NaN): NaN only where jax.nn gives NaN, finite
    wherever jax.nn's is, and accurate wherever the result is finite. Known limit: the
    log_softmax VJP of a row whose cotangents of the other classes sum beyond the largest
    finite number (R) is infinite, also where jax.nn's sum over all classes is not."""
    logits, cotangent = EXTREMES[case]
    m = float(jnp.finfo(dtype).max)
    x = jnp.asarray([logits]).astype(dtype)
    t = (jnp.asarray([cotangent], jnp.float64) * m).astype(dtype)
    ref = reference(_numpy(x), _numpy(t))
    work = float(jnp.finfo(jnp.float64 if dtype == "float64" else jnp.float32).max)
    top = int(np.argmax(logits))
    others = abs(float(np.delete(_numpy(t)[0], top).sum())) if logits.count(max(logits)) == 1 else 0
    for function, vjp_ref, jvp_ref in (
        (LJ.log_softmax, (ref.dlog, ref.scale_log), (ref.jlog, ref.scale_jlog)),
        (LJ.softmax, (ref.dp, ref.scale_p), (ref.dp, ref.scale_p)),
    ):
        stock = JAX_NN[function]
        for kind, derivative, (want, scale) in (
            ("vjp", lambda f: jax.vjp(f, x)[1](t)[0], vjp_ref),
            ("jvp", lambda f: jax.jvp(f, (x,), (t,))[1], jvp_ref),
        ):
            ours, theirs = _numpy(derivative(function)), _numpy(derivative(stock))
            label = f"{NAMES[function]} {kind} {dtype} case {case}: {ours} (jax.nn {theirs})"
            assert not np.isnan(ours[~np.isnan(theirs)]).any(), label
            if function is LJ.log_softmax and kind == "vjp" and others > work:
                assert np.isinf(ours).all(), label
                continue
            assert np.isfinite(ours[np.isfinite(theirs)]).all(), label
            # Finite also where jax.nn's overflows and the exact value is well in range.
            assert np.isfinite(ours[np.abs(want) <= m / 2]).all(), label
            finite = np.isfinite(ours) & np.isfinite(want)
            allowed = bound(dtype, ref, want, scale, m, FLUSH)
            check(label, ours[finite], want[finite], allowed[finite])


def test_infinite_tangent() -> None:
    """Known limit: an infinite tangent makes its row NaN in forward mode (the tangent map
    multiplies by the 0/1 indicator); jax.nn's row has no finite entry either. The other
    rows keep jax.nn's tangents."""
    inf = np.inf
    x = jnp.asarray([[1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [30.0, 0.0, 0.0], [0.5, -1.0, 2.0]])
    t = jnp.asarray([[1.0, inf, 0.5], [-inf, 0.0, 0.0], [0.0, 0.0, -inf], [0.5, -1.0, 2.0]])
    for ours, theirs in ((LJ.log_softmax, jax.nn.log_softmax), (LJ.softmax, jax.nn.softmax)):
        ta = _numpy(jax.jvp(ours, (x,), (t,))[1])
        tb = _numpy(jax.jvp(theirs, (x,), (t,))[1])
        assert not np.isfinite(tb[:3]).any()
        assert np.isnan(ta[:3]).all()
        assert np.isfinite(ta[3]).all()
        np.testing.assert_allclose(ta[3], tb[3], rtol=1e-6)


def test_masked_and_invalid_rows() -> None:
    inf, nan = np.inf, np.nan
    x = jnp.asarray(
        [
            [0.0, -inf, 1.0, -inf],
            [-inf, -inf, -inf, -inf],
            [0.0, inf, 1.0, 2.0],
            [0.0, nan, 1.0, 2.0],
            [inf, inf, 0.0, 0.0],
            [-inf, 3.0, -inf, -inf],
        ]
    )
    g = jnp.asarray([[0.5, -1.0, 2.0, 0.25]] * 6)
    for ours, theirs in ((LJ.log_softmax, jax.nn.log_softmax), (LJ.softmax, jax.nn.softmax)):
        ya, va = jax.vjp(ours, x)
        yb, vb = jax.vjp(theirs, x)
        np.testing.assert_allclose(_numpy(ya), _numpy(yb), rtol=1e-15)
        np.testing.assert_allclose(_numpy(va(g)[0]), _numpy(vb(g)[0]), rtol=1e-15, atol=1e-15)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("axis", [-1, 0, 1, (0, 2), None])
def test_ordinary_inputs_match_jax_nn(dtype: str, axis: int | tuple[int, ...] | None) -> None:
    rng = np.random.default_rng(4)
    x = jnp.asarray(rng.standard_normal((5, 6, 7))).astype(dtype)
    g = jnp.asarray(rng.standard_normal((5, 6, 7))).astype(dtype)
    rtol = 64 * np.finfo(dtype).eps
    for ours, theirs in ((LJ.log_softmax, jax.nn.log_softmax), (LJ.softmax, jax.nn.softmax)):
        ya, va = jax.vjp(lambda z, f=ours: f(z, axis=axis), x)
        yb, vb = jax.vjp(lambda z, f=theirs: f(z, axis=axis), x)
        np.testing.assert_allclose(_numpy(ya), _numpy(yb), rtol=rtol, atol=rtol)
        np.testing.assert_allclose(_numpy(va(g)[0]), _numpy(vb(g)[0]), rtol=rtol, atol=rtol)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_where(dtype: str) -> None:
    rng = np.random.default_rng(5)
    x = jnp.asarray(rng.standard_normal((4, 9))).astype(dtype)
    where = jnp.asarray(rng.random((4, 9)) < 0.6).at[:, 0].set(True)
    rtol = 64 * np.finfo(dtype).eps
    for ours, theirs in ((LJ.log_softmax, jax.nn.log_softmax), (LJ.softmax, jax.nn.softmax)):
        ya = ours(x, where=where)
        yb = theirs(x, where=where)
        np.testing.assert_allclose(_numpy(ya), _numpy(yb), rtol=rtol, atol=rtol)

        def loss(z: jax.Array, f: RowFunction) -> jax.Array:
            y = f(z, where=where)
            return jnp.sum(jnp.where(where, y, 0.0) * jnp.arange(9.0, dtype=dtype))

        ga = jax.grad(loss)(x, ours)
        gb = jax.grad(loss)(x, theirs)
        np.testing.assert_allclose(_numpy(ga), _numpy(gb), rtol=rtol, atol=rtol)


def test_transformations() -> None:
    rng = np.random.default_rng(6)
    x = jnp.asarray(rng.standard_normal((3, 6)))
    t = jnp.asarray(rng.standard_normal((3, 6)))
    confident = x.at[1, 2].add(40.0)
    for ours, theirs in ((LJ.log_softmax, jax.nn.log_softmax), (LJ.softmax, jax.nn.softmax)):
        # jit and vmap give the eager results, also where jax.nn rounds.
        eager = ours(confident)
        np.testing.assert_array_equal(jax.jit(ours)(confident), eager)
        np.testing.assert_array_equal(jax.vmap(ours)(confident), eager)
        np.testing.assert_allclose(jax.jit(ours)(x), theirs(x), rtol=1e-14, atol=1e-300)
        np.testing.assert_allclose(jax.vmap(ours)(x), theirs(x), rtol=1e-14, atol=1e-300)
        _, ta = jax.jvp(ours, (x,), (t,))
        _, tb = jax.jvp(theirs, (x,), (t,))
        np.testing.assert_allclose(ta, tb, rtol=1e-10, atol=1e-14)
        row = x[0]
        ha = jax.hessian(lambda z, f=ours: f(z)[1])(row)
        hb = jax.hessian(lambda z, f=theirs: f(z)[1])(row)
        np.testing.assert_allclose(ha, hb, rtol=1e-10, atol=1e-14)
        ja = jax.jacfwd(jax.jacrev(lambda z, f=ours: f(z)))(row)
        jb = jax.jacfwd(jax.jacrev(lambda z, f=theirs: f(z)))(row)
        np.testing.assert_allclose(ja, jb, rtol=1e-10, atol=1e-14)
    for function in (LJ.log_softmax, LJ.softmax):
        for z in (x, confident):
            jax.test_util.check_grads(function, (z,), order=2, modes=("fwd", "rev"))


def test_arguments_and_dtypes() -> None:
    x = np.arange(6.0).reshape(2, 3)
    for function in (LJ.log_softmax, LJ.softmax):
        for value in (x, x.astype(np.float32), jnp.asarray(x), x.astype(np.int32)):
            out = function(value)
            want = JAX_NN[function](value)
            assert out.dtype == want.dtype
            np.testing.assert_allclose(_numpy(out), _numpy(want), rtol=1e-6)
        assert function(jnp.zeros((2, 0))).shape == (2, 0)
        assert float(function(jnp.asarray(3.0), axis=None)) == float(
            JAX_NN[function](jnp.asarray(3.0), axis=None)
        )
        with pytest.raises(TypeError):
            function(jnp.ones(3, jnp.complex64))
        with pytest.raises(TypeError):
            function(x, axis=1.0)
        with pytest.raises(TypeError):
            function([1.0, 2.0])
        with pytest.raises(ValueError):
            function(x, axis=2)
        with pytest.raises(ValueError):
            function(x, axis=(1, -1))


def test_identical_logits_kl_gradient_is_small() -> None:
    """KL(p || p) at identical logits: the gradient is not exactly zero (rounding), but it
    is within a few eps of the cotangent."""
    x = jnp.asarray(np.random.default_rng(7).standard_normal((8, 100)), jnp.float32)

    def kl(z: jax.Array) -> jax.Array:
        logp = LJ.log_softmax(z)
        return jnp.sum(jnp.exp(logp) * (logp - jax.lax.stop_gradient(logp)))

    assert float(jnp.max(jnp.abs(jax.grad(kl)(x)))) <= 1e-6


@pytest.mark.skipif(not any(d.platform == "gpu" for d in jax.devices()), reason="needs a GPU")
@pytest.mark.parametrize("dtype", DTYPES)
def test_gpu(dtype: str) -> None:
    gpu = next(d for d in jax.devices() if d.platform == "gpu")
    x = jax.device_put(jnp.asarray(_confident(dtype, MARGINS[dtype])).astype(dtype), gpu)
    g = jax.device_put(
        jnp.asarray(np.random.default_rng(8).standard_normal(x.shape)).astype(dtype), gpu
    )
    name = str(x.dtype)
    ref = reference(_numpy(x), _numpy(g))
    gscale = float(np.abs(_numpy(g)).max())
    for function, values, grads, scale in (
        (LJ.log_softmax, ref.log, ref.dlog, ref.scale_log),
        (LJ.softmax, ref.p, ref.dp, ref.scale_p),
    ):
        y, vjp = jax.vjp(function, x)
        value_scale = np.abs(values)
        check(name, _numpy(y), values, bound(name, ref, values, value_scale, 1.0, True))
        check(name, _numpy(vjp(g)[0]), grads, bound(name, ref, grads, scale, gscale, True))
