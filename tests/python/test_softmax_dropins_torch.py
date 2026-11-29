"""libsdca.torch.log_softmax and softmax (and LogSoftmax, Softmax) against high-precision
references (softmax_references), torch.nn.functional and the cross-entropy kernel."""

from __future__ import annotations

import warnings
from collections.abc import Callable

import libsdca.torch as L
import numpy as np
import pytest
import torch
import torch.nn.functional as F
from softmax_references import bound, check, reference

DTYPES = (torch.float32, torch.float64, torch.bfloat16, torch.float16)
NAMES = {
    torch.float32: "float32",
    torch.float64: "float64",
    torch.bfloat16: "bfloat16",
    torch.float16: "float16",
}


RowFunction = Callable[..., torch.Tensor]


def _grad(z: torch.Tensor) -> torch.Tensor:
    assert z.grad is not None
    return z.grad


def _numpy(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().double().numpy()


def _check_row_function(x: torch.Tensor, g: torch.Tensor, dim: int) -> None:
    """Values and vector-Jacobian products of both functions against the references."""
    name = NAMES[x.dtype]
    moved = _numpy(x).swapaxes(dim, -1)
    ref = reference(moved, _numpy(g).swapaxes(dim, -1))
    gscale = float(np.abs(_numpy(g)).max(initial=0.0))
    for function, values, grads, scale in (
        (L.log_softmax, ref.log, ref.dlog, ref.scale_log),
        (L.softmax, ref.p, ref.dp, ref.scale_p),
    ):
        z = x.detach().clone().requires_grad_(True)
        y = function(z, dim)
        assert y.dtype == x.dtype
        (grad,) = torch.autograd.grad(y, z, g)
        assert grad.dtype == x.dtype
        label = f"{function.__name__} {name}"
        value_scale = np.abs(np.where(np.isfinite(values), values, 0.0))
        check(
            f"{label} value",
            _numpy(y).swapaxes(dim, -1),
            values,
            bound(name, ref, values, value_scale, 1.0),
        )
        check(
            f"{label} gradient",
            _numpy(grad).swapaxes(dim, -1),
            grads,
            bound(name, ref, grads, scale, gscale),
        )


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize(
    ("shape", "dim"), [((7, 13), 1), ((3, 4, 5), 0), ((3, 4, 5), 2), ((9,), 0)]
)
def test_random_rows(dtype: torch.dtype, shape: tuple[int, ...], dim: int) -> None:
    gen = torch.Generator().manual_seed(0)
    x = (torch.randn(shape, generator=gen, dtype=torch.float64) * 3).to(dtype)
    g = torch.randn(shape, generator=gen, dtype=torch.float64).to(dtype)
    _check_row_function(x, g, dim)


def _confident(dtype: torch.dtype, margins: list[float], classes: int = 1000) -> torch.Tensor:
    gen = torch.Generator().manual_seed(1)
    x = torch.randn(len(margins), classes, generator=gen, dtype=torch.float64)
    x[:, 3] = x.max(1).values + torch.tensor(margins, dtype=torch.float64)
    return x.to(dtype)


MARGINS = {
    torch.float32: [5.0, 20.0, 35.0, 50.0, 65.0, 80.0, 95.0, 110.0],
    torch.float64: [20.0, 40.0, 100.0, 300.0, 600.0, 740.0],
    torch.bfloat16: [4.0, 8.0, 12.0, 16.0, 20.0, 24.0],
    torch.float16: [4.0, 8.0, 12.0, 16.0, 20.0, 24.0],
}


@pytest.mark.parametrize("dtype", DTYPES)
def test_confident_rows(dtype: torch.dtype) -> None:
    """1000 classes, one ahead of the others by the margins: the label (nll_loss) and random
    cotangents."""
    x = _confident(dtype, MARGINS[dtype])
    rows = x.shape[0]
    onehot = torch.zeros(x.shape, dtype=dtype)
    onehot[:, 3] = -1
    _check_row_function(x, onehot, 1)
    gen = torch.Generator().manual_seed(2)
    _check_row_function(x, torch.randn(x.shape, generator=gen).to(dtype), 1)
    # The second class as the target: p_y and its gradient keep their accuracy too.
    second = x.clone()
    second[:, 7] = x[:, 3] - torch.linspace(0.5, 3, rows).to(dtype)
    _check_row_function(second, onehot, 1)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_nll_loss_target_gradient(dtype: torch.dtype) -> None:
    """nll_loss(log_softmax(x), y): PyTorch's log_softmax loses the target gradient p_y - 1 of
    confident rows; the drop-in keeps it, and matches the cross-entropy kernel."""
    margins = [30.0, 50.0, 70.0] if dtype == torch.float32 else [60.0, 100.0, 300.0]
    x = _confident(dtype, margins)
    y = torch.full((x.shape[0],), 3)
    ref = reference(_numpy(x), -F.one_hot(y, x.shape[1]).double().numpy())
    exact = torch.from_numpy(ref.dlog[:, 3])

    def target_gradient(log_softmax: RowFunction) -> tuple[torch.Tensor, torch.Tensor]:
        z = x.clone().requires_grad_(True)
        loss = F.nll_loss(log_softmax(z, 1), y, reduction="sum")
        loss.backward()
        return loss.detach(), _grad(z)[:, 3].double()

    torch_loss, torch_grad = target_gradient(F.log_softmax)
    loss, grad = target_gradient(L.log_softmax)
    # PyTorch: 1 - p_y rounds to zero once the other classes' probability is below eps.
    assert torch_loss.item() == 0.0
    assert torch.all(torch_grad == 0)
    eps = torch.finfo(dtype).eps
    tol = (16 + 120) * eps
    assert torch.all(((grad - exact) / exact).abs() <= tol), (grad, exact)
    want_loss = -torch.from_numpy(ref.log[:, 3]).sum()
    assert abs(loss.item() / want_loss.item() - 1) <= tol
    z = x.clone().requires_grad_(True)
    L.cross_entropy(z, y, reduction="sum").backward()
    torch.testing.assert_close(_grad(z)[:, 3].double(), grad, rtol=tol, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_tied_maxima(dtype: torch.dtype) -> None:
    rows = torch.tensor(
        [
            [2.0, 2.0, 0.0, -1.0, -3.0],
            [1.0, -30.0, 1.0, 1.0, -30.0],
            [0.5, 0.5, 0.5, 0.5, 0.5],
            [30.0, -30.0, -30.0, 30.0, 0.0],
        ],
        dtype=torch.float64,
    ).to(dtype)
    gen = torch.Generator().manual_seed(3)
    g = torch.randn(rows.shape, generator=gen).to(dtype)
    _check_row_function(rows, g, 1)
    # Tied maxima take equal values, and equal gradients for equal cotangents.
    for function in (L.log_softmax, L.softmax):
        z = rows.clone().requires_grad_(True)
        y = function(z, 1)
        assert y[0, 0] == y[0, 1] and y[1, 0] == y[1, 2] == y[1, 3] and y[3, 0] == y[3, 3]
        assert torch.all(y[2] == y[2, 0])
        (grad,) = torch.autograd.grad(y, z, torch.ones_like(y) * 0.25)
        torch.testing.assert_close(grad[3, 0], grad[3, 3], rtol=4 * torch.finfo(dtype).eps, atol=0)


@pytest.mark.parametrize("dtype", DTYPES)
def test_masked_and_invalid_rows(dtype: torch.dtype) -> None:
    """-inf masks a class as in PyTorch; rows of -inf only, NaN or +inf give NaN rows."""
    inf, nan = float("inf"), float("nan")
    x = torch.tensor(
        [
            [0.0, -inf, 1.0, -inf],
            [-inf, 3.0, -inf, -inf],
            [-inf, -inf, -inf, -inf],
            [nan, 0.0, 1.0, 2.0],
            [inf, 0.0, 1.0, 2.0],
            [inf, inf, 1.0, 2.0],
        ],
        dtype=dtype,
    )
    g = torch.tensor([[0.5, -1.0, 2.0, 0.25]] * 6, dtype=dtype)
    for ours, theirs in ((L.log_softmax, F.log_softmax), (L.softmax, F.softmax)):
        a = x.clone().requires_grad_(True)
        b = x.double().requires_grad_(True)
        ya, yb = ours(a, 1), theirs(b, 1)
        torch.testing.assert_close(ya, yb.to(dtype), equal_nan=True)
        ga, gb = torch.autograd.grad(ya, a, g)[0], torch.autograd.grad(yb, b, g.double())[0]
        torch.testing.assert_close(ga, gb.to(dtype), equal_nan=True)
        assert torch.isnan(ya[2:]).all() and torch.isnan(ga[2:]).all()
    _check_row_function(x[:2], g[:2], 1)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("shape", [(64, 10), (8, 1000), (2, 3, 7)])
def test_ordinary_inputs_match_pytorch(dtype: torch.dtype, shape: tuple[int, ...]) -> None:
    """PyTorch's results on ordinary rows; for 16-bit inputs PyTorch's float64 results at the
    same inputs, rounded (PyTorch's 16-bit gradients cancel)."""
    gen = torch.Generator().manual_seed(4)
    x = torch.randn(shape, generator=gen).to(dtype)
    g = torch.randn(shape, generator=gen).to(dtype)
    half = dtype in (torch.bfloat16, torch.float16)
    wide = torch.float64 if half else dtype
    for ours, theirs in ((L.log_softmax, F.log_softmax), (L.softmax, F.softmax)):
        for dim in range(-1, len(shape) - 1):
            a = x.clone().requires_grad_(True)
            b = x.to(wide).requires_grad_(True)
            ya, yb = ours(a, dim), theirs(b, dim)
            ga, gb = torch.autograd.grad(ya, a, g)[0], torch.autograd.grad(yb, b, g.to(wide))[0]
            if half:
                ulp = torch.finfo(dtype).eps
                torch.testing.assert_close(ya.double(), yb, rtol=ulp, atol=1e-6)
                scale = gb.abs().amax(dim, keepdim=True)
                assert torch.all((ga.double() - gb).abs() <= ulp * (gb.abs() + 0.01 * scale))
            else:
                torch.testing.assert_close(ya, yb)
                torch.testing.assert_close(ga, gb)


def _rows64() -> list[torch.Tensor]:
    gen = torch.Generator().manual_seed(5)
    x = torch.randn(4, 6, generator=gen, dtype=torch.float64)
    confident = x.clone()
    confident[0, 2] += 30
    confident[1, 4] += 60
    confident[2, :2] = 2.5  # tied maxima
    confident[3, 1] = -float("inf")
    return [x, confident]


@pytest.mark.parametrize("function", [L.log_softmax, L.softmax], ids=lambda f: f.__name__)
@pytest.mark.parametrize("dim", [0, 1])
def test_gradcheck(function: RowFunction, dim: int) -> None:
    for x in _rows64():
        # Finite differences cannot step from -inf.
        x = x.nan_to_num(neginf=-40.0)
        if dim == 0:
            x = x[:, :4]
        z = x.clone().requires_grad_(True)
        assert torch.autograd.gradcheck(
            lambda t, dim=dim: function(t, dim),
            (z,),
            check_forward_ad=True,
            check_batched_grad=True,
        )
        assert torch.autograd.gradgradcheck(lambda t, dim=dim: function(t, dim), (z,))


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_half_double_backward(dtype: torch.dtype) -> None:
    """16-bit inputs recompute their float32 values for a differentiable backward."""
    x = _rows64()[1].nan_to_num(neginf=-5.0)
    w = torch.linspace(-1, 1, x.shape[1], dtype=torch.float64)
    for ours, theirs in ((L.log_softmax, F.log_softmax), (L.softmax, F.softmax)):
        z = x.to(dtype).requires_grad_(True)
        (grad,) = torch.autograd.grad((ours(z, 1) * w.to(dtype)).sum(), z, create_graph=True)
        (second,) = torch.autograd.grad((grad.float() ** 2).sum(), z)
        z64 = x.to(dtype).double().requires_grad_(True)
        (g64,) = torch.autograd.grad((theirs(z64, 1) * w).sum(), z64, create_graph=True)
        (s64,) = torch.autograd.grad((g64**2).sum(), z64)
        torch.testing.assert_close(second.double(), s64, rtol=0.05, atol=1e-3)


@pytest.mark.parametrize("ours,theirs", [(L.log_softmax, F.log_softmax), (L.softmax, F.softmax)])
def test_torch_func_transforms(ours: RowFunction, theirs: RowFunction) -> None:
    x = _rows64()[1].nan_to_num(neginf=-5.0)
    w = torch.linspace(-1, 1, x.shape[1], dtype=torch.float64)

    def f(z: torch.Tensor) -> torch.Tensor:
        return (ours(z, -1) * w).sum()

    def r(z: torch.Tensor) -> torch.Tensor:
        return (theirs(z, -1) * w).sum()

    tf = torch.func
    torch.testing.assert_close(tf.grad(f)(x), tf.grad(r)(x))
    torch.testing.assert_close(tf.vmap(tf.grad(f))(x), tf.vmap(tf.grad(r))(x))
    torch.testing.assert_close(tf.vmap(lambda z: ours(z, 0))(x), theirs(x, 1))
    torch.testing.assert_close(tf.hessian(f)(x[1]), tf.hessian(r)(x[1]))
    torch.testing.assert_close(tf.jacrev(tf.jacrev(f))(x[1]), tf.hessian(r)(x[1]))
    t = torch.randn_like(x)
    torch.testing.assert_close(
        tf.jvp(lambda z: ours(z, 1), (x,), (t,))[1], tf.jvp(lambda z: theirs(z, 1), (x,), (t,))[1]
    )


@pytest.mark.parametrize("dynamic", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_compile_fullgraph(dynamic: bool, dtype: torch.dtype) -> None:
    torch._dynamo.reset()
    x = _confident(dtype, MARGINS[dtype][:3], classes=50)
    y = torch.full((x.shape[0],), 3)
    for function in (L.log_softmax, L.softmax):

        def step(z: torch.Tensor, function: RowFunction = function) -> torch.Tensor:
            out = function(z, 1)
            return F.nll_loss(out, y) if function is L.log_softmax else out[:, 3].sum()

        compiled = torch.compile(step, fullgraph=True, dynamic=dynamic)
        a = x.clone().requires_grad_(True)
        b = x.clone().requires_grad_(True)
        va, vb = compiled(a), step(b)
        va.backward()
        vb.backward()
        # Inductor rounds 16-bit intermediates differently: two spacings of the dtype.
        rtol = 64 * torch.finfo(torch.float32).eps + 2 * torch.finfo(dtype).eps
        torch.testing.assert_close(va.float(), vb.float(), rtol=rtol, atol=0)
        torch.testing.assert_close(_grad(a).float(), _grad(b).float(), rtol=rtol, atol=1e-30)
        assert torch.all(_grad(b)[:, 3] != 0)


def test_arguments_follow_torch_nn_functional() -> None:
    x = torch.randn(2, 3, 4)
    for ours, theirs in ((L.log_softmax, F.log_softmax), (L.softmax, F.softmax)):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            a = ours(x)
            b = theirs(x)
        messages = [str(w.message) for w in caught]
        assert len(messages) == 2 and messages[0] == messages[1]
        assert caught[0].filename == caught[1].filename == __file__
        torch.testing.assert_close(a, b)
        # dtype casts the input first.
        half = x.bfloat16()
        out = ours(half, 1, dtype=torch.float32)
        assert out.dtype == torch.float32
        torch.testing.assert_close(out, theirs(half, 1, dtype=torch.float32))
        assert ours(half, -1).dtype == torch.bfloat16
        # Scalars and empty rows.
        torch.testing.assert_close(ours(torch.tensor(1.5), 0), theirs(torch.tensor(1.5), 0))
        assert ours(torch.empty(3, 0), 1).shape == (3, 0)
        assert ours(torch.empty(0, 5), 1).shape == (0, 5)
        with pytest.raises(IndexError):
            ours(x, 3)
        with pytest.raises(TypeError):
            ours(x.long(), 1)
        with pytest.raises(TypeError):
            ours([1.0, 2.0], 0)  # pyright: ignore[reportArgumentType]
        with pytest.raises(TypeError):
            ours(x, 1.0)  # pyright: ignore[reportArgumentType]


def test_modules() -> None:
    x = torch.randn(5, 7, requires_grad=True)
    for ours, theirs in ((L.LogSoftmax, torch.nn.LogSoftmax), (L.Softmax, torch.nn.Softmax)):
        module = ours(dim=1)
        assert repr(module) == repr(theirs(dim=1)).replace("torch.nn", "")
        torch.testing.assert_close(module(x), theirs(dim=1)(x))
        with pytest.raises(TypeError):
            ours(dim=1.0)  # pyright: ignore[reportArgumentType]
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            ours()(x)
        assert caught and "Implicit dimension choice" in str(caught[0].message)


def test_kl_div_identical_logits_gradient_is_small() -> None:
    """kl_div(log_softmax(z), log_softmax(x), log_target=True) at z = x: the gradient is
    (q_j S - q_j) / N, q_j = exp(log_softmax(x)_j) and S the sum of q, which is 0 exactly but
    rounds. Each q_j is p_j (1 + delta_j), |delta_j| <= K_j eps with K_j = (16 + D)|log p_j|
    (the error of the log-probability, D the row spread) + 6 (the roundings of the two
    exponentials, the division by N and the fused backward); a sum of C nonnegative terms
    adds (C - 1) eps of itself. So |gradient_j| <= p_j eps (K_j + sum_k p_k K_k + C) / N,
    plus C times float32's smallest normal for the terms near the subnormal range."""
    gen = torch.Generator().manual_seed(6)
    x = torch.randn(64, 1000, generator=gen)
    x[:8, 3] += 30
    rows, classes = x.shape
    z = x.clone().requires_grad_(True)
    target = L.log_softmax(x, 1)
    F.kl_div(L.log_softmax(z, 1), target, log_target=True, reduction="batchmean").backward()
    grad = _numpy(_grad(z))
    ref = reference(_numpy(x), np.zeros(x.shape))
    eps, tiny = torch.finfo(torch.float32).eps, torch.finfo(torch.float32).tiny
    k = (16 + ref.gap) * np.abs(ref.log) + 6
    total = (ref.p * k).sum(1, keepdims=True)
    allowed = ref.p * eps * (k + total + classes) / rows + classes * tiny
    assert not np.isnan(grad).any()
    assert np.all(np.abs(grad) <= allowed), np.abs(grad / allowed).max()


# Logits and upstream gradients in units of the dtype's largest finite number m: opposite-sign
# extremes. t - t_m, <t, p>, G or R overflows on finite inputs whose derivative is finite.
EXTREMES = [
    ([0.0, 0.0], [1.0, -1.0]),  # t - t_m; PyTorch's softmax gradient is [m/2, -m/2]
    ([0.0, 0.0], [-1.0, 1.0]),
    ([1.0, 0.0], [1.0, -1.0]),  # <t, p> = 0.46 m: PyTorch's t - <t, p> overflows too
    ([0.0, 1.0], [1.0, -1.0]),
    ([0.0, 0.0, 0.0, 0.0], [1.0, -1.0, 1.0, -1.0]),
    ([3.0, 0.0, -1.0, 2.0], [1.0, -1.0, 0.5, -1.0]),
    ([0.0, -2.0, -5.0], [-1.0, 1.0, 1.0]),
    ([1e-3, 0.0, 0.0, 0.0, 0.0], [1.0, -1.0, -1.0, -1.0, -1.0]),
    ([1.0, 0.0, 0.0], [-0.5, 0.75, 0.75]),  # R = 1.5 m at the maximum, G = m
    ([30.0, 0.0, -1.0], [1.0, -1.0, 0.25]),  # confident: the maximum's 2 m q p_m-ish
]


def _extreme_rows(dtype: torch.dtype, case: int) -> tuple[torch.Tensor, torch.Tensor]:
    logits, upstream = EXTREMES[case]
    m = torch.finfo(dtype).max
    x = torch.tensor([logits], dtype=torch.float64).to(dtype)
    t = (torch.tensor([upstream], dtype=torch.float64) * m).to(dtype)
    return x, t


def _check_derivatives(
    label: str, x: torch.Tensor, t: torch.Tensor, derivatives: dict[str, torch.Tensor]
) -> None:
    """VJPs and JVPs against the references (rows on dim 1): within the error bound where the
    exact value is representable, its infinity where it is not; never NaN."""
    name = NAMES[x.dtype]
    ref = reference(_numpy(x), _numpy(t))
    gscale = float(np.abs(_numpy(t)).max())
    expected = {
        "log_softmax vjp": (ref.dlog, ref.scale_log),
        "log_softmax jvp": (ref.jlog, ref.scale_jlog),
        "softmax vjp": (ref.dp, ref.scale_p),
        "softmax jvp": (ref.dp, ref.scale_p),
    }
    for key, value in derivatives.items():
        assert not torch.isnan(value).any(), f"{label} {key}: {value}"
        want, scale = expected[key]
        # Exact values beyond the dtype's range round to its infinities.
        rounded = _numpy(torch.from_numpy(want).to(x.dtype))
        want = np.where(np.isinf(rounded), rounded, want)
        check(f"{label} {key}", _numpy(value), want, bound(name, ref, want, scale, gscale))


def _eager_derivatives(x: torch.Tensor, t: torch.Tensor) -> dict[str, torch.Tensor]:
    out = {}
    for function in (L.log_softmax, L.softmax):
        name = function.__name__
        z = x.clone().requires_grad_(True)
        (out[f"{name} vjp"],) = torch.autograd.grad(function(z, 1), z, t)
        out[f"{name} jvp"] = torch.func.jvp(lambda a, f=function: f(a, 1), (x,), (t,))[1]
    return out


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case", range(len(EXTREMES)))
def test_opposite_sign_extreme_upstream(dtype: torch.dtype, case: int) -> None:
    """Eager CPU calls find the rows whose upstream gradient overflows t - t_m, <t, p>, G or R
    and recompute them scaled by a power of two: every representable derivative is finite and
    accurate (at the maximum of a confident row too), where PyTorch's often is not."""
    x, t = _extreme_rows(dtype, case)
    _check_derivatives(f"case {case} {NAMES[dtype]}", x, t, _eager_derivatives(x, t))
    # The row twice around an ordinary one (only flagged rows are rescaled), column-major.
    ordinary = torch.randn(1, x.shape[1], generator=torch.Generator().manual_seed(8)).to(dtype)
    xs, ts = torch.cat([x, ordinary, x]), torch.cat([t, ordinary, t])
    for rows in (xs, xs.T.contiguous().T):
        _check_derivatives(f"case {case} {NAMES[dtype]} rows", xs, ts, _eager_derivatives(rows, ts))


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("case", range(len(EXTREMES)))
def test_opposite_sign_extreme_upstream_wide_rows(dtype: torch.dtype, case: int) -> None:
    """The same rows padded to more classes than the checks read in full: they check the
    values at the maximum (gathered) instead."""
    x, t = _extreme_rows(dtype, case)
    pad = 40
    x = torch.cat([x, torch.full((1, pad), -30.0, dtype=dtype)], 1)
    t = torch.cat([t, torch.linspace(-1, 1, pad, dtype=torch.float64).to(dtype)[None]], 1)
    _check_derivatives(f"case {case} {NAMES[dtype]} wide", x, t, _eager_derivatives(x, t))


def test_opposite_sign_extreme_upstream_review_case() -> None:
    """float32 logits [0, 0] and upstream [m, -m]: PyTorch's exact softmax gradient [m/2, -m/2]
    and the exact log_softmax tangent [m, -m] (each was [inf, nan])."""
    m = torch.finfo(torch.float32).max
    x = torch.zeros(2, requires_grad=True)
    t = torch.tensor([m, -m])
    (grad,) = torch.autograd.grad(L.softmax(x, dim=-1), x, t)
    assert torch.equal(grad, torch.tensor([m / 2, -m / 2]))
    tangent = torch.func.jvp(lambda a: L.log_softmax(a, dim=-1), (x.detach(),), (t,))[1]
    assert torch.equal(tangent, t)


def _compiled_grad(function: RowFunction, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    compiled = torch.compile(lambda z: function(z, 1), fullgraph=True)
    z = x.clone().requires_grad_(True)
    (grad,) = torch.autograd.grad(compiled(z), z, t)
    return grad


def _vmapped_grad(function: RowFunction, x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    def vjp(z: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        return torch.func.vjp(lambda a: function(a, 0), z)[1](g)[0]

    return torch.func.vmap(vjp)(x, t)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_opposite_sign_extreme_upstream_without_host_checks(dtype: torch.dtype) -> None:
    """Calls without a host synchronization (torch.compile, vmap; CUDA alike) shift by a
    clamped t_m and take PyTorch's value at the maximum where R overflows: finite wherever
    PyTorch's gradient (in the work dtype, compiled alike) is, and NaN only where it is NaN."""
    torch._dynamo.reset()
    wide = torch.float32 if dtype == torch.bfloat16 else dtype
    for ours, theirs in ((L.log_softmax, F.log_softmax), (L.softmax, F.softmax)):
        for case in range(len(EXTREMES)):
            x, t = _extreme_rows(dtype, case)
            z = x.to(wide).requires_grad_(True)
            (stock,) = torch.autograd.grad(theirs(z, 1), z, t.to(wide))
            compiled_stock = _compiled_grad(theirs, x.to(wide), t.to(wide))
            for how, grad, want in (
                ("compile", _compiled_grad(ours, x, t), compiled_stock.to(dtype)),
                ("vmap", _vmapped_grad(ours, x, t), stock.to(dtype)),
            ):
                label = f"{ours.__name__} case {case} {how}: {grad} (PyTorch {want})"
                assert not torch.isnan(grad[~torch.isnan(want)]).any(), label
                assert torch.isfinite(grad[torch.isfinite(want)]).all(), label
    # The review case: PyTorch's exact [m/2, -m/2].
    x, t = _extreme_rows(dtype, 0)
    m = torch.finfo(dtype).max
    want = torch.tensor([[m / 2, -m / 2]], dtype=torch.float64).to(dtype)
    assert torch.equal(_compiled_grad(L.softmax, x, t), want)
    assert torch.equal(_vmapped_grad(L.softmax, x, t), want)


# bfloat16 rows whose gradients sum (G) beyond float32's range in some orders: PyTorch's
# bfloat16 kernel kept them finite (first) or infinite (second), and float32 sums in another
# order gave infinities or NaN.
BF16_SUMS = [
    ([0.0, 0.0, 0.0, 0.0, 0.0], [0.25, -1.0, 1e-20, -0.5, 0.5]),
    (
        [1.42, -4, 1.91, -0.09, 1.45, 4.81, -6.84, 0.78, -3.3, 1.77, -3.94, -1.48, 0.61, 1.84, 0.22]
        + [-2.38, -1.66],
        [0.001, 1, 0, 0.749, 0.25, -0.5, -1, 0.5, 0.5, 0.749, -0.5, -1, -0.25, 0, 0.5, -0.5]
        + [0.001],
    ),
]


@pytest.mark.parametrize("case", range(len(BF16_SUMS)))
def test_bfloat16_gradient_sums_without_host_checks(case: int) -> None:
    """Without a host check (torch.compile, vmap; CUDA alike), the bfloat16 log_softmax
    gradient sums in float64: never NaN where PyTorch's bfloat16 gradient is not, finite
    wherever it is, and within the error bound wherever the exact value is representable."""
    torch._dynamo.reset()
    logits, upstream = BF16_SUMS[case]
    m = torch.finfo(torch.bfloat16).max
    x = torch.tensor([logits], dtype=torch.float64).to(torch.bfloat16)
    t = (torch.tensor([upstream], dtype=torch.float64) * m).to(torch.bfloat16)
    z = x.clone().requires_grad_(True)
    (stock,) = torch.autograd.grad(F.log_softmax(z, 1), z, t)
    ref = reference(_numpy(x), _numpy(t))
    want = ref.dlog
    rounded = _numpy(torch.from_numpy(want).to(torch.bfloat16))
    want = np.where(np.isinf(rounded), rounded, want)
    allowed = bound("bfloat16", ref, want, ref.scale_log, float(np.abs(_numpy(t)).max()))
    for how, grad in (
        ("compile", _compiled_grad(L.log_softmax, x, t)),
        ("vmap", _vmapped_grad(L.log_softmax, x, t)),
    ):
        label = f"case {case} {how}: {grad} (PyTorch {stock})"
        assert not torch.isnan(grad).any(), label
        assert torch.isfinite(grad[torch.isfinite(stock)]).all(), label
        check(label, _numpy(grad), want, allowed)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("dtype", DTYPES)
def test_cuda(dtype: torch.dtype) -> None:
    x = _confident(dtype, MARGINS[dtype])
    gen = torch.Generator().manual_seed(7)
    g = torch.randn(x.shape, generator=gen).to(dtype)
    name = NAMES[dtype]
    ref = reference(_numpy(x), _numpy(g))
    gscale = float(np.abs(_numpy(g)).max())
    for function, values, grads, scale in (
        (L.log_softmax, ref.log, ref.dlog, ref.scale_log),
        (L.softmax, ref.p, ref.dp, ref.scale_p),
    ):
        z = x.cuda().requires_grad_(True)
        y = function(z, 1)
        (grad,) = torch.autograd.grad(y, z, g.cuda())
        value_scale = np.abs(np.where(np.isfinite(values), values, 0.0))
        check(f"{name} value", _numpy(y), values, bound(name, ref, values, value_scale, 1.0))
        check(f"{name} gradient", _numpy(grad), grads, bound(name, ref, grads, scale, gscale))
        compiled = torch.compile(lambda t, f=function: f(t, 1), fullgraph=True)
        torch.testing.assert_close(compiled(z), y, rtol=1e-5, atol=0)


DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=[
            pytest.mark.cuda,
            pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available"),
        ],
    ),
]


@pytest.mark.parametrize("device", DEVICES)
def test_compile_subnormal_row_sum(device: str) -> None:
    """A row whose other classes sum to a subnormal s: log p_m = -log1p(s) = -s. Inductor's
    CUDA log1p returns 0 for a subnormal argument; compiled calls keep -s."""
    x = torch.tensor([[0.0, -95.0, -96.0, -97.0]], device=device)
    s = torch.exp(torch.tensor([-95.0, -96.0, -97.0], dtype=torch.float64)).sum().item()
    eager = L.log_softmax(x, 1)
    compiled = torch.compile(lambda t: L.log_softmax(t, 1), fullgraph=True)(x)
    tiny = torch.finfo(torch.float32).tiny
    for y in (eager, compiled):
        assert 0 < -y[0, 0].item() < tiny
        # Three exponentials and two additions, each rounded to the subnormal spacing.
        assert abs(-y[0, 0].item() - s) <= 3 * 2.0**-149
    torch.testing.assert_close(compiled, eager, rtol=1e-6, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
def test_cuda_autocast_returns_float32() -> None:
    x = torch.randn(4, 9, device="cuda", dtype=torch.bfloat16)
    for ours, theirs in ((L.log_softmax, F.log_softmax), (L.softmax, F.softmax)):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            a, b = ours(x, 1), theirs(x, 1)
        assert a.dtype == b.dtype == torch.float32
        torch.testing.assert_close(a, b)


def _stock_and_ours(
    x: torch.Tensor, t: torch.Tensor
) -> list[tuple[str, torch.Tensor, torch.Tensor]]:
    """(label, ours, PyTorch's) of each derivative of the rows: eager VJP and JVP, and the
    compiled VJP of both."""
    out = []
    for ours, theirs in ((L.log_softmax, F.log_softmax), (L.softmax, F.softmax)):
        name = ours.__name__
        derivatives = []
        for f in (ours, theirs):
            z = x.clone().requires_grad_(True)
            (vjp,) = torch.autograd.grad(f(z, 1), z, t)
            jvp = torch.func.jvp(lambda a, f=f: f(a, 1), (x,), (t,))[1]
            derivatives.append((vjp, jvp, _compiled_grad(f, x, t)))
        for k, kind in enumerate(("vjp", "jvp", "compiled vjp")):
            out.append((f"{name} {kind}", derivatives[0][k], derivatives[1][k]))
    return out


def _extreme_upstream_on(device: str, dtype: torch.dtype) -> None:
    torch._dynamo.reset()
    rows = [_extreme_rows(dtype, case) for case in range(len(EXTREMES))]
    if dtype == torch.bfloat16:
        m = torch.finfo(dtype).max
        rows += [
            (
                torch.tensor([x], dtype=torch.float64).to(dtype),
                (torch.tensor([t], dtype=torch.float64) * m).to(dtype),
            )
            for x, t in BF16_SUMS
        ]
    for case, (x, t) in enumerate(rows):
        for label, ours, stock in _stock_and_ours(x.to(device), t.to(device)):
            label = f"case {case} {label}: {ours} (PyTorch {stock})"
            assert not torch.isnan(ours[~torch.isnan(stock)]).any(), label
            assert torch.isfinite(ours[torch.isfinite(stock)]).all(), label
        if case >= len(EXTREMES):  # the bfloat16 sums: accurate log_softmax gradients
            ref = reference(_numpy(x), _numpy(t))
            rounded = _numpy(torch.from_numpy(ref.dlog).to(dtype))
            want = np.where(np.isinf(rounded), rounded, ref.dlog)
            gscale = float(np.abs(_numpy(t)).max())
            allowed = bound("bfloat16", ref, want, ref.scale_log, gscale)
            z = x.to(device).requires_grad_(True)
            (grad,) = torch.autograd.grad(L.log_softmax(z, 1), z, t.to(device))
            check(f"case {case} cuda", _numpy(grad.cpu()), want, allowed)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64, torch.bfloat16])
def test_extreme_upstream_cuda(dtype: torch.dtype) -> None:
    """CUDA calls (no host check) on the extreme rows, and in bfloat16 the gradient-sum rows:
    eager and compiled derivatives never NaN where PyTorch's are not, finite wherever they
    are, and the bfloat16 log_softmax gradients of the sum rows within the error bound."""
    _extreme_upstream_on("cuda", dtype)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.cuda,
                pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available"),
            ],
        ),
    ],
)
@pytest.mark.parametrize("classes", [8193, 32000])
def test_wide_bfloat16_log_softmax(device: str, classes: int) -> None:
    """Winner correction, ties across chunks, masks and overflowing finite row sums."""
    x = torch.full((7, classes), -float("inf"), dtype=torch.bfloat16)
    x[:, [0, 1024, -1]] = torch.tensor([0.0, -12.0, -1.0], dtype=x.dtype)
    x[1, -1] = 0  # tie across chunks
    x[2, 0] = 80  # the winning gradient survives 1 - p rounding to zero
    x[3, 0] = 90  # subnormal bf16 log-probability
    x[4, -1] = float("nan")
    x[5, 0] = float("inf")
    x[6, :] = -float("inf")
    g = torch.zeros_like(x)
    g[:, 0] = 1
    g[0, [0, 1024, -1]] = torch.tensor([1.0, -1.0, 1.0], dtype=g.dtype) * torch.finfo(g.dtype).max
    g[1, [0, 1024, -1]] = torch.finfo(g.dtype).max
    # Compute the reference on the rounded inputs, separating the winner before reducing.
    z = x[:4].double()
    t = g[:4].double()
    index = z.argmax(1, keepdim=True)
    d = z - z.gather(1, index)
    rest = d.exp().scatter(1, index, 0.0).sum(1, keepdim=True)
    y_ref = d - rest.log1p()
    t_rest = t.scatter(1, index, 0.0).sum(1, keepdim=True)
    dx_ref = t - d.exp() / (1 + rest) * t.sum(1, keepdim=True)
    dx_ref.scatter_(1, index, (t.gather(1, index) * rest - t_rest) / (1 + rest))
    device_x = x.to(device).requires_grad_()
    y = L.log_softmax(device_x, 1)
    (grad,) = torch.autograd.grad(y, device_x, g.to(device))
    torch.testing.assert_close(y[:4].cpu(), y_ref.bfloat16(), atol=0, rtol=0)
    torch.testing.assert_close(grad[:4].cpu(), dx_ref.bfloat16(), atol=0, rtol=0)
    assert y[4:].isnan().all() and grad[4:].isnan().all()


def test_wide_bfloat16_log_softmax_cpu_amplified_tail() -> None:
    """A finite cotangent can recover a gradient from below the float32 exponential range."""
    from libsdca import _torch_ops

    if _torch_ops._extension()[0] is None:
        pytest.skip("needs the native CPU row kernel")
    x = torch.full((2, 8193), -torch.inf, dtype=torch.bfloat16)
    x[:, 0] = 0
    x[:, 1] = torch.tensor([-120.0, -180.0], dtype=x.dtype)
    t = torch.zeros_like(x)
    t[:, 0] = torch.finfo(x.dtype).max
    y = L.log_softmax(x.requires_grad_(), 1)
    (dx,) = torch.autograd.grad(y, x, t)
    expected = (x[:, 1].double().exp() * t[:, 0].double()).bfloat16()
    assert (expected > 0).all()
    torch.testing.assert_close(dx[:, 0], expected, rtol=0, atol=0)
    torch.testing.assert_close(dx[:, 1], -expected, rtol=0, atol=0)


def _needs_wide_cuda_kernel() -> None:
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    from libsdca._torch_softmax import _wide_cuda_warp_capacity

    if _wide_cuda_warp_capacity(torch.device("cuda", torch.cuda.current_device())) < 32:
        pytest.skip("needs native bf16 and a 32-warp CUDA block")
    from libsdca.triton.common import triton_available

    if triton_available() is not None:
        pytest.skip("needs Triton")


@pytest.mark.cuda
@pytest.mark.parametrize("classes", [4097, 32768])
def test_wide_cuda_log_softmax_row_boundaries(classes: int) -> None:
    """Both sides of the confidence threshold, wide sums, and amplified exponential tails."""
    _needs_wide_cuda_kernel()
    x = torch.full((6, classes), -14.0, dtype=torch.bfloat16)
    x[:, 0] = 10
    x[:2, 1] = torch.tensor([9.25, 9.375], dtype=x.dtype)
    x[2:4, :] = -torch.inf
    x[2:4, 0] = 0
    x[2:4, 1] = torch.tensor([-120.0, -180.0], dtype=x.dtype)
    x[4, :], x[5, :] = 0.0, 3000.0
    g = torch.zeros_like(x)
    g[:, 0] = torch.finfo(x.dtype).max
    g[:2, 0] = 1
    g[4, :] = torch.finfo(x.dtype).max
    g[5, 1] = -torch.finfo(x.dtype).max
    # Use an offset row view with non-unit column stride and a zero-stride
    # expanded cotangent. Both are legal inputs to the public autograd operation.
    strided = torch.empty((len(x), 2 * classes), device="cuda", dtype=x.dtype)[:, 1::2]
    strided.copy_(g)
    z = x.double()
    winner = z.argmax(1, keepdim=True)
    d = z - z.gather(1, winner)
    e = d.exp()
    s = e.scatter(1, winner, 0.0).sum(1, keepdim=True)
    for upstream in (strided, g[:, :1].cuda().expand_as(strided)):
        t = upstream.cpu().double()
        r = t.scatter(1, winner, 0.0).sum(1, keepdim=True)
        gt = t.gather(1, winner)
        dx = t - e * ((r + gt) / (1 + s))
        dx.scatter_(1, winner, (gt * s - r) / (1 + s))
        xx = x.cuda().requires_grad_()
        y = L.log_softmax(xx, 1)
        (actual,) = torch.autograd.grad(y, xx, upstream)
        torch.testing.assert_close(y.cpu(), (d - s.log1p()).bfloat16(), rtol=0, atol=0)
        torch.testing.assert_close(actual.cpu(), dx.bfloat16(), rtol=0, atol=0)
    xx = x.cuda().requires_grad_()
    (recorded,) = torch.autograd.grad(L.log_softmax(xx, 1), xx, strided, create_graph=True)
    expected = (e[2:4, 1] * g[2:4, 0].double()).bfloat16()
    torch.testing.assert_close(recorded[2:4, 0].cpu(), expected, rtol=0, atol=0)
    torch.testing.assert_close(recorded[2:4, 1].cpu(), -expected, rtol=0, atol=0)
    # These gradients would vanish if the exceptional state rounded the tail to float32.
    assert ((e[2:4, 1] * g[2:4, 0].double()).bfloat16() > 0).all()


@pytest.mark.cuda
def test_wide_cuda_log_softmax_differentiable_fallback() -> None:
    """Direct forward AD and higher orders recompute the differentiable row statistics."""
    _needs_wide_cuda_kernel()
    from libsdca._torch_softmax import _LogSoftmaxForward

    gen = torch.Generator().manual_seed(731)
    x = torch.randn(3, 8193, generator=gen).bfloat16()
    x[1, 4] = 30  # a row carrying a negative competitor mass
    t = torch.randn(x.shape, generator=gen).bfloat16().cuda()
    results = []
    for f in (
        lambda z: L.log_softmax(z, 1),
        lambda z: _LogSoftmaxForward.apply(z.double(), 1)[0].to(z.dtype),
    ):
        z = x.cuda().requires_grad_()
        (grad,) = torch.autograd.grad(f(z), z, t, create_graph=True)
        (gradgrad,) = torch.autograd.grad(grad, z, t)
        with torch.autograd.forward_ad.dual_level():
            dual = torch.autograd.forward_ad.make_dual(z, t)
            tangent = torch.autograd.forward_ad.unpack_dual(f(dual)).tangent
        assert tangent is not None
        results.append((grad, gradgrad, tangent))
    for actual, expected in zip(*results, strict=True):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_wide_nonfinite_recorded_derivatives(device: str) -> None:
    """The maximum used for recorded derivatives may be away from column zero."""
    if device == "cuda":
        _needs_wide_cuda_kernel()
    else:
        from libsdca import _torch_ops

        if _torch_ops._extension()[0] is None:
            pytest.skip("needs the native CPU row kernel")
    x = torch.zeros((5, 8193), dtype=torch.bfloat16, device=device)
    x[0, 7], x[1, 0], x[2, -1], x[3, :] = torch.inf, torch.inf, torch.nan, -torch.inf
    x.requires_grad_()
    t = torch.ones_like(x)
    y = L.log_softmax(x, 1)
    assert "WideLogSoftmax" in type(y.grad_fn).__name__
    (plain,) = torch.autograd.grad(y, x, t, retain_graph=True)
    (recorded,) = torch.autograd.grad(y, x, t, create_graph=True)
    (second,) = torch.autograd.grad(recorded, x, t)
    with torch.autograd.forward_ad.dual_level():
        dual = torch.autograd.forward_ad.make_dual(x, t)
        tangent = torch.autograd.forward_ad.unpack_dual(L.log_softmax(dual, 1)).tangent
    assert tangent is not None
    for result in (y, plain, recorded, second, tangent):
        assert result[:4].isnan().all()
        assert result[4].isfinite().all()


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_wide_bfloat16_single_rounding(device: str) -> None:
    """A masked cotangent straddles a bf16 midpoint from inside one float32 ulp."""
    if device == "cuda":
        _needs_wide_cuda_kernel()
    else:
        from libsdca import _torch_ops

        if _torch_ops._extension()[0] is None:
            pytest.skip("needs the native CPU row kernel")
    x = torch.full((2, 4097), -torch.inf, dtype=torch.bfloat16, device=device)
    x[:, :2] = 0
    g = torch.zeros_like(x)
    g[:, 0], g[:, 1] = -(2.0**-7), 2.0
    g[0, 2], g[1, 2] = 2.0**-30, -(2.0**-30)
    y = L.log_softmax(x.requires_grad_(), 1)
    (dx,) = torch.autograd.grad(y, x, g)
    # p[1] = 1/2; dx[1] is 1 + 2^-8 minus or plus 2^-31. The CPU rounds the exact value
    # once; CUDA rounds float32 work to bf16, which may take either neighbor of the midpoint.
    if device == "cpu":
        assert dx[:, 1].tolist() == [1.0, 1.0 + 2.0**-7]
    else:
        assert set(dx[:, 1].tolist()) <= {1.0, 1.0 + 2.0**-7}


@pytest.mark.cuda
def test_wide_cuda_log_softmax_finite_cotangent_after_negative_shift() -> None:
    """The unnormalized backward factor may overflow with finite probabilities and gradients."""
    _needs_wide_cuda_kernel()
    c = 8192
    x = torch.full((2, c), -50.0, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    g = torch.zeros_like(x)
    g[:, 0] = 2.0**75
    (dx,) = torch.autograd.grad(L.log_softmax(x, 1), x, g)
    want = torch.full_like(x, -(2.0**75) / c)
    want[:, 0] = 2.0**75 * (1 - 1 / c)
    torch.testing.assert_close(dx, want, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.parametrize("offset", [0, 1])
def test_wide_cuda_last_group_confidence_and_odd_pitch(offset: int) -> None:
    """The last vector group owns the winner on aligned and offset odd-width rows."""
    _needs_wide_cuda_kernel()
    from libsdca.triton import log_softmax as kernels

    n, c = 8, 8185
    storage = torch.empty(n * c + offset, dtype=torch.bfloat16, device="cuda")
    x = storage[offset:].reshape(n, c).fill_(-8)
    x[:, 1::7] = -torch.inf
    x[:, -1] = 24
    x[1::2] += 48
    x.requires_grad_()
    assert kernels._align(x, c) == (offset == 0)
    y = L.log_softmax(x, 1)
    assert y.grad_fn is not None
    _, packed, _ = y.grad_fn.saved_tensors  # pyright: ignore[reportAttributeAccessIssue]
    assert ((packed & 65535) == c - 1).all()
    g = torch.zeros_like(x)
    g[:, -1] = 1
    g[::2, 1] = 2.0**-25
    (actual,) = torch.autograd.grad(y, x, g)

    centered = x.detach().double() - x[:, -1:].detach().double()
    other = centered.exp()
    other[:, -1] = 0.0
    tail = other.sum(1, keepdim=True)
    rest = g[:, :-1].double().sum(1, keepdim=True)
    want = g.double() - other * ((1.0 + rest) / (1.0 + tail))
    want[:, -1:] = (tail - rest) / (1.0 + tail)
    torch.testing.assert_close(y, (centered - tail.log1p()).bfloat16(), rtol=0, atol=0)
    torch.testing.assert_close(actual, want.bfloat16(), rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.parametrize("third", [0.0, -24.0])
def test_wide_cuda_storage_midpoint_with_competing_classes(third: float) -> None:
    """Near a bf16 midpoint, with ties or a small tail, the gradient is one of its two
    neighbors (float32 work, one rounding to bf16)."""
    _needs_wide_cuda_kernel()
    x = torch.full((3, 4097), -torch.inf, dtype=torch.bfloat16, device="cuda")
    x[:, :2], x[:, 2] = 0.0, third
    g = torch.zeros_like(x)
    g[:, 1] = 2.0
    if third == 0.0:
        g[:, 0], g[:, 3] = 1.0, -(3.0 / 256.0)
    else:
        g[:, 0] = -(2.0**-7)
    g[0, 4], g[1, 4] = 2.0**-30, -(2.0**-30)
    y = L.log_softmax(x.requires_grad_(), 1)
    (actual,) = torch.autograd.grad(y, x, g)
    p = x.detach().double().softmax(1)
    exact = g.double() - p * g.double().sum(1, keepdim=True)
    halfway = 1.0 + 2.0**-8
    assert exact[0, 1] < halfway < exact[1, 1]
    assert set(actual[:, 1].tolist()) <= {1.0, 1.0 + 2.0**-7}


def test_wide_log_softmax_cpu_has_no_cuda_block_ceiling() -> None:
    from libsdca import _torch_ops

    if _torch_ops._extension()[0] is None:
        pytest.skip("needs the native CPU row kernel")
    x = torch.zeros((2, 65537), dtype=torch.bfloat16, requires_grad=True)
    g = torch.zeros_like(x)
    g[:, -1] = 1
    y = L.log_softmax(x, 1)
    assert "WideLogSoftmax" in type(y.grad_fn).__name__
    (dx,) = torch.autograd.grad(y, x, g)
    torch.testing.assert_close(y, x.detach().double().log_softmax(1).bfloat16(), rtol=0, atol=0)
    torch.testing.assert_close(dx, (g.double() - 1 / x.shape[1]).bfloat16(), rtol=0, atol=0)


@pytest.mark.parametrize(
    "native, threads, expected", [(True, 1024, 32), (True, 512, 16), (False, 1024, 0)]
)
def test_wide_cuda_capacity_reads_resources(
    monkeypatch: pytest.MonkeyPatch, native: bool, threads: int, expected: int
) -> None:
    from contextlib import nullcontext
    from types import SimpleNamespace

    from libsdca._torch_softmax import _wide_cuda_warp_capacity

    props = SimpleNamespace(warp_size=32, max_threads_per_block=threads)
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda _: props)
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda *, including_emulation: native)
    assert _wide_cuda_warp_capacity.__wrapped__(torch.device("cuda", 0)) == expected
