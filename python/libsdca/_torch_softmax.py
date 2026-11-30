"""log_softmax and softmax of torch.nn.functional, accurate where the row maximum dominates.

PyTorch computes log_softmax at the row maximum m as -log(1 + s), s the sum of exp(x_j - x_m)
over the other classes: below s = eps it rounds to 0 although -log1p(s) is representable, and
its gradient g_m - p_m G (G the sum of the upstream gradient) cancels, so that
nll_loss(log_softmax(x), y) loses the target gradient p_y - 1 of confident rows. Softmax
rounds p_m to 1 there, and its gradient p_m (g_m - <g, p>) cancels the same way. The fused
CPU kernels also add the small terms of s to the 1 of the maximum, which costs the other
classes' probabilities relative accuracy in wide confident rows.

Here s sums the other classes alone (the first maximum among ties is the row's m), with
torch.sum, and

- log_softmax is (x - x_m) - log1p(s), and its gradient g - p G from PyTorch's fused
  backward, with g_m q - R p_m at the maximum (q = s / (1 + s), R the sum of g over the
  other classes);
- softmax is exp(x - x_m) / (1 + s), and its gradient PyTorch's fused p (t - <t, p>) of the
  upstream gradient shifted by its value at the maximum, t = g - g_m, which is zero there.

16-bit inputs are computed in float32 and rounded once to their dtype. Their 16-bit outputs
would cost the gradient its accuracy, so backward recomputes the float32 values from the
saved input (and the row statistics). The backward passes are differentiable (double
backward); outside torch.compile both functions also define forward-mode derivatives
(torch.func.jvp, hessian), and vmap uses generate_vmap_rule.

Finite upstream gradients near the largest finite number can overflow where the exact
derivative is finite: t - t_m of opposite-sign extremes, and the sums <t, p> and R. On the
CPU in eager mode, a row-level check of the results (gathered at the maximum) finds such
rows, and they are recomputed with their upstream gradient scaled by a power of two; finite
derivatives that are representable come out finite. Calls without a host synchronization
(CUDA, torch.compile, vmap) instead shift by t_m clamped to eps^2 times the range (2^82 in
float32), below which t - t_m cannot overflow, and take PyTorch's fused value at the maximum
where R overflows: their remaining overflows are those of PyTorch's fused sums (G and
<t, p>), and rows with |t_m| beyond the clamp have PyTorch's accuracy at the maximum.
"""

from __future__ import annotations

import math
import warnings
from functools import cache
from typing import Any

import torch
from torch import nn

from ._torch_compat import is_compiling

__all__ = ["LogSoftmax", "Softmax", "log_softmax", "softmax"]

_HALF = (torch.float16, torch.bfloat16)
_IS_BATCHED = getattr(getattr(torch._C, "_functorch", None), "is_batchedtensor", None)
_FUNCTORCH = getattr(torch._C, "_functorch", None)
_IS_WRAPPED = getattr(_FUNCTORCH, "is_functorch_wrapped_tensor", None)
_UNWRAPPED = getattr(_FUNCTORCH, "get_unwrapped", None)
_IS_LEGACY_BATCHED = getattr(_FUNCTORCH, "is_legacy_batchedtensor", None)
_LEVEL = getattr(_FUNCTORCH, "maybe_current_level", None)
# Rows of at most this many classes check all their entries for overflow: a BLAS dot product
# reads them faster than a gather reads the entries at the maximum.
_FEW_CLASSES = 32
# Devices whose float64 sums the bfloat16 log_softmax gradient takes without a host check.
_WIDE = ("cpu", "cuda")


def _implicit_dim(name: str, ndim: int, stacklevel: int) -> int:
    """torch.nn.functional's class dimension when dim is None (with its warning)."""
    warnings.warn(
        f"Implicit dimension choice for {name} has been deprecated. "
        "Change the call to include dim=X as an argument.",
        stacklevel=stacklevel,
    )
    return 0 if ndim in (0, 1, 3) else 1


def _autocast_cuda() -> bool:
    try:
        return torch.is_autocast_enabled("cuda")
    except TypeError:  # PyTorch 2.1 predates the device argument
        return torch.is_autocast_enabled()


def _prepare(
    name: str, x: object, dim: object, dtype: torch.dtype | None
) -> tuple[torch.Tensor, int]:
    """The input cast as PyTorch casts it (dtype, CUDA autocast) and the dimension in
    [0, ndim)."""
    if not isinstance(x, torch.Tensor):
        raise TypeError(f"{name}(): input must be a tensor, not {type(x).__name__}")
    if dtype is not None:
        x = x.to(dtype)
    elif x.dtype in _HALF and x.is_cuda and _autocast_cuda():
        # CUDA autocast runs softmax and log_softmax in float32.
        x = x.float()
    if not x.dtype.is_floating_point:
        raise TypeError(f"{name}(): expected a floating-point input, got {x.dtype}")
    if not isinstance(dim, int) or isinstance(dim, bool):
        raise TypeError(f"{name}(): dim must be an int, not {type(dim).__name__}")
    ndim = max(x.ndim, 1)
    if not -ndim <= dim < ndim:
        raise IndexError(
            f"Dimension out of range (expected to be in range of [{-ndim}, {ndim - 1}], "
            f"but got {dim})"
        )
    return x, dim % ndim


def _inplace(t: torch.Tensor) -> bool:
    """Whether t can take in-place updates cheaply: not under vmap, whose batching rules
    cover only out-of-place scatter."""
    return not (_IS_BATCHED is not None and _IS_BATCHED(t))


def _batched(t: torch.Tensor) -> bool:
    """Whether t is batched by vmap at some level of torch.func's wrappers (grad and jvp
    wrappers alone take data-dependent branches) or by gradcheck's batched gradients."""
    while True:
        if any(test is not None and test(t) for test in (_IS_BATCHED, _IS_LEGACY_BATCHED)):
            return True
        if _IS_WRAPPED is None or _UNWRAPPED is None or not _IS_WRAPPED(t):
            return False
        t = _UNWRAPPED(t)


def _host_checks(*tensors: torch.Tensor) -> bool:
    """Whether a rare overflow can be found and fixed by a branch on the host: eager CPU calls
    (CUDA calls take no host synchronization, and compiled, faked and vmapped tensors have no
    data-dependent branches). Outside torch.func's transforms no tensor is wrapped."""
    if is_compiling():
        return False
    transformed = _LEVEL is None or _LEVEL() is not None
    for t in tensors:
        if type(t) is not torch.Tensor or not t.is_cpu:
            return False
        if _IS_LEGACY_BATCHED is not None and _IS_LEGACY_BATCHED(t):
            return False
        if transformed and _batched(t):
            return False
    return True


def _may_overflow(upstream: torch.Tensor) -> bool:
    """Whether an upstream gradient of this dtype can overflow the work dtype's derivatives:
    float16 ones (computed in float32) cannot."""
    return upstream.dtype != torch.float16


def _limit(dtype: torch.dtype) -> float:
    """eps^2 times the dtype's range, 2^82 in float32: for |c| below it, x - c of a finite x is
    finite, and within rounding of x - c even near the largest finite number."""
    info = torch.finfo(dtype)
    return math.ldexp(info.eps * info.eps, math.frexp(info.max)[1])


_SHIFT_LIMITS = {dtype: _limit(dtype) for dtype in (torch.float32, torch.float64)}


def _shift_limit(dtype: torch.dtype) -> float:
    limit = _SHIFT_LIMITS.get(dtype)
    return _limit(dtype) if limit is None else limit


def _dot(a: torch.Tensor, b: torch.Tensor) -> float:
    """The dot product of two contiguous tensors of the same size (one BLAS call; finite only
    where neither holds an infinity or NaN)."""
    if a.requires_grad:
        a = a.detach()
    if b.requires_grad:
        b = b.detach()
    return torch.dot(a.view(-1), b.view(-1)).item()


def _within(values: torch.Tensor, index: torch.Tensor, dim: int, bound: float) -> bool:
    """Whether the values at each row's maximum (or all values in rows of few classes) are
    finite and at most bound in magnitude, by the sum of their squares; False also where that
    sum overflows."""
    if values.shape[dim] > _FEW_CLASSES or not values.is_contiguous():
        values = values.gather(dim, index)
    squares = _dot(values, values)
    return math.isfinite(squares) and squares <= bound * bound


def _finite_or(value: torch.Tensor, plain: torch.Tensor) -> torch.Tensor:
    """value, or PyTorch's plain value where only that one is finite: rounding can carry a
    value within its error of the largest finite number past it, in either formula."""
    return torch.where(torch.isfinite(value) | ~torch.isfinite(plain), value, plain)


def _sum_scale(classes: int) -> float:
    """A power of two at most 1 / (2 classes): scaled, sums of a row of finite numbers stay
    below half the largest finite number."""
    return 2.0 ** -(2 * classes - 1).bit_length()


def _differences(x: torch.Tensor, index: torch.Tensor, dim: int) -> torch.Tensor:
    """x - x_m in the work dtype (float32 for 16-bit x): exactly zero at the maximum, NaN
    for a maximum of +inf or NaN and a row of -inf only."""
    top = x.gather(dim, index)
    if x.dtype in _HALF:
        d = x.float()
        return d - top.float() if torch.is_grad_enabled() or not _inplace(d) else d.sub_(top)
    return x - top


def _others(
    d: torch.Tensor, index: torch.Tensor, dim: int, inplace: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """s, the sum of exp(d) over the classes but the maximum (NaN where d_m is), and
    exp(d) with zero at the maximum."""
    e = d.exp()
    e = e.scatter_(dim, index, 0.0) if inplace else e.scatter(dim, index, 0.0)
    return e.sum(dim, keepdim=True) + d.gather(dim, index), e


def _row_stats(x: torch.Tensor, dim: int) -> tuple[torch.Tensor, ...]:
    """(index of the maximum (keepdim), x - x_m, s, exp(x - x_m) with zero at the maximum) in
    the forward pass."""
    index = x.max(dim, keepdim=True)[1]
    d = _differences(x, index, dim)
    s, e = _others(d, index, dim, _inplace(d))
    return index, d, s, e


def _log1p(s: torch.Tensor) -> torch.Tensor:
    """log1p(s) of the row sums s >= 0. Inductor's CUDA log1p returns 0 for a subnormal s,
    where log1p(s) = s: compiled code selects s there (one fused select per row)."""
    if is_compiling():
        return torch.where(s < torch.finfo(s.dtype).tiny, s, torch.log1p(s))
    return torch.log1p(s)


def _log_probabilities(
    x: torch.Tensor, index: torch.Tensor, s: torch.Tensor, dim: int
) -> torch.Tensor:
    """(x - x_m) - log1p(s) in the work dtype; differentiable in x where autograd records
    (s recomputed then)."""
    d = _differences(x, index, dim)
    if torch.is_grad_enabled():
        s, _ = _others(d, index, dim, False)
        return d - _log1p(s)
    return d.sub_(_log1p(s)) if _inplace(d) else d - _log1p(s)


def _probabilities(x: torch.Tensor, index: torch.Tensor, s: torch.Tensor, dim: int) -> torch.Tensor:
    """exp(x - x_m) / (1 + s) in the work dtype, 1 / (1 + s) at the maximum; differentiable
    in x where autograd records."""
    d = _differences(x, index, dim)
    record = torch.is_grad_enabled()
    inplace = not record and _inplace(d)
    if record:
        s, _ = _others(d, index, dim, False)
    e = d.exp_() if inplace else d.exp()
    one = 1 + s
    if inplace:
        return e.div_(one).scatter_(dim, index, 1 / one)
    return (e / one).scatter(dim, index, 1 / one)


def _center(
    tw: torch.Tensor, index: torch.Tensor, dim: int, upstream: torch.Tensor, p: torch.Tensor
) -> tuple[torch.Tensor, bool]:
    """(the shift t_m of the work-dtype upstream gradient, whether the caller checks its rows
    for overflow on the host). Without host checks, t_m is clamped so that t - t_m cannot
    overflow (|t_m| beyond 2^82 in float32 then costs the maximum its accuracy)."""
    top = tw.gather(dim, index)
    if not _may_overflow(upstream):
        return top, False
    if _host_checks(tw, p):
        return top, True
    limit = _shift_limit(tw.dtype)
    return top.clamp(-limit, limit), False


class _LogSoftmax(torch.autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    def forward(x: torch.Tensor, dim: int) -> tuple[torch.Tensor, ...]:
        index, d, s, _ = _row_stats(x, dim)
        out = d.sub_(_log1p(s)) if _inplace(d) else d - _log1p(s)
        return out.to(x.dtype), index, s

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        x, dim = inputs
        y, index, s = output
        ctx.dim = dim
        ctx.half = x.dtype in _HALF
        ctx.mark_non_differentiable(index, s)
        saved = (x, index, s) if ctx.half else (y, index, s)
        ctx.save_for_backward(*saved)
        ctx.save_for_forward(*saved)

    @staticmethod
    def _out(ctx: Any) -> tuple[torch.Tensor, ...]:
        """(log-probabilities, index, q, p_m) in the work dtype, q = s / (1 + s) the
        probability of the other classes; differentiable in the saved tensors where autograd
        records."""
        saved, index, s = ctx.saved_tensors
        dim = ctx.dim
        if getattr(ctx, "wide_rows", False):
            # The row kernels save first-order state. A recorded derivative needs
            # a differentiable maximum and row sum, including for nonfinite rows.
            # A bf16 cotangent can amplify an exponential below float32's range.
            index = saved.max(dim, keepdim=True).indices
            d = _differences(saved.double(), index, dim)
            s, _ = _others(d, index, dim, False)
            out = d - _log1p(s)
        else:
            out = _log_probabilities(saved, index, s, dim) if ctx.half else saved
        if torch.is_grad_enabled():
            q = out.exp().scatter(dim, index, 0.0).sum(dim, keepdim=True)
            return out, index, q, out.gather(dim, index).exp()
        one = 1 + s
        return out, index, s / one, 1 / one

    @staticmethod
    def _vjp(
        gw: torch.Tensor, own: bool, out: torch.Tensor, saved: tuple[torch.Tensor, ...], dim: int
    ) -> tuple[torch.Tensor, ...]:
        """(g - p G from PyTorch's fused backward, g_m q - R p_m) of the work-dtype g; own
        when g may be overwritten."""
        index, q, p_top = saved
        grad = torch._log_softmax_backward_data(  # pyright: ignore[reportPrivateImportUsage]
            gw, out, dim, out.dtype
        )
        top = gw.gather(dim, index)
        if own and not torch.is_grad_enabled() and _inplace(gw):
            gw = gw.scatter_(dim, index, 0.0)
        else:
            gw = gw.scatter(dim, index, 0.0)
        return grad, top * q - gw.sum(dim, keepdim=True) * p_top

    @staticmethod
    def backward(  # pyright: ignore[reportIncompatibleMethodOverride]
        ctx: Any, g: torch.Tensor, *_: Any
    ) -> tuple[torch.Tensor | None, None]:
        # g - p G from PyTorch's fused backward, and at the maximum g_m q - R p_m, R the sum
        # of g over the other classes: no cancellation.
        out, index, q, p_top = _LogSoftmax._out(ctx)
        dim = ctx.dim
        record = torch.is_grad_enabled()
        gw = g.to(out.dtype)
        saved = (index, q, p_top)
        # A float32 copy of a 16-bit g is ours to overwrite.
        own = gw is not g
        # R (or PyTorch's G) of finite numbers can overflow. The two values at the maximum
        # agree where neither does: where R does, PyTorch's takes its place. On the host, one
        # dot product checks the result (rows of few classes) or both values at the maximum
        # (G overflowing makes PyTorch's infinite there).
        late = False
        host = _may_overflow(g) and _host_checks(gw, out)
        if _may_overflow(g) and not host and g.dtype == torch.bfloat16 and gw.device.type in _WIDE:
            grad, top = _LogSoftmax._vjp_wide(gw, own, out, saved, dim)
        else:
            grad, top = _LogSoftmax._vjp(gw, own, out, saved, dim)
        if _may_overflow(g):
            if not host:
                top = torch.where(torch.isfinite(top), top, grad.gather(dim, index))
            elif out.shape[dim] <= _FEW_CLASSES and grad.is_contiguous():
                late = True
            elif not math.isfinite(_dot(top, grad.gather(dim, index))):
                grad, top = _LogSoftmax._overflow(g, out, saved, dim)
        grad = _LogSoftmax._place(grad, index, top, record, dim)
        if late and not math.isfinite(_dot(grad, grad)):
            grad, top = _LogSoftmax._overflow(g, out, saved, dim)
            grad = _LogSoftmax._place(grad, index, top, record, dim)
        return grad.to(g.dtype), None

    @staticmethod
    def _vjp_wide(
        gw: torch.Tensor, own: bool, out: torch.Tensor, saved: tuple[torch.Tensor, ...], dim: int
    ) -> tuple[torch.Tensor, ...]:
        """_vjp for bfloat16 g without a host check: R summed in float64, and G = R + g_m
        scaled by a power of two into range, so that no partial sum overflows whatever the
        order (bfloat16 spans float32's range; PyTorch's bfloat16 kernel sums in an order of
        its own). Off the maximum, g - p G is g with the maximum zeroed less p G."""
        index, q, p_top = saved
        top = gw.gather(dim, index)
        if own and not torch.is_grad_enabled() and _inplace(gw):
            rest = gw.scatter_(dim, index, 0.0)
        else:
            rest = gw.scatter(dim, index, 0.0)
        r = rest.sum(dim, keepdim=True, dtype=torch.float64)
        total = r + top
        # p (G s) is finite; times 1 / s it overflows to an infinity, never to NaN.
        if is_compiling():
            # Per row, without specializing on the number of classes (the ops fuse): G <= C
            # 2^128 scaled by 2^-60 where it exceeds 2^100.
            scale = torch.where(total.abs() > 2.0**100, 2.0**-60, 1.0)
            product = out.exp() * (total * scale).to(out.dtype)
            grad = rest - product * (1 / scale).to(out.dtype)
        else:
            scale = _sum_scale(out.shape[dim])
            grad = torch.addcmul(rest, out.exp(), (total * scale).to(out.dtype), value=-1 / scale)
        return grad, (top * q - r * p_top).to(out.dtype)

    @staticmethod
    def _place(
        grad: torch.Tensor, index: torch.Tensor, top: torch.Tensor, record: bool, dim: int
    ) -> torch.Tensor:
        if record or not _inplace(grad):
            return grad.scatter(dim, index, top)
        return grad.scatter_(dim, index, top)

    @staticmethod
    def _overflow(
        g: torch.Tensor, out: torch.Tensor, saved: tuple[torch.Tensor, ...], dim: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(g - p G, the value at the maximum) recomputed with the rows whose G or R overflows
        scaled by a power of two, so that their sums stay finite."""
        index = saved[0]
        gw = g.to(out.dtype)
        grad, top = _LogSoftmax._vjp(gw, gw is not g, out, saved, dim)
        fused = grad.gather(dim, index)
        bad = ~torch.isfinite(top - fused)
        if bool(bad.any()):
            scale = torch.where(bad, _sum_scale(out.shape[dim]), 1.0).to(out.dtype)
            grad, top = _LogSoftmax._vjp(g.to(out.dtype) * scale, True, out, saved, dim)
            grad, top = grad / scale, top / scale
            fused = grad.gather(dim, index)
        return grad, torch.where(torch.isfinite(top), top, fused)


class _Softmax(torch.autograd.Function):
    generate_vmap_rule = True

    @staticmethod
    def forward(x: torch.Tensor, dim: int) -> tuple[torch.Tensor, ...]:
        index, _, s, e = _row_stats(x, dim)
        one = 1 + s
        p = e.div_(one) if _inplace(e) else e / one
        p = p.to(x.dtype)
        p = (
            p.scatter_(dim, index, (1 / one).to(p.dtype))
            if _inplace(p)
            else p.scatter(dim, index, (1 / one).to(p.dtype))
        )
        return p, index, s

    @staticmethod
    def setup_context(ctx: Any, inputs: tuple[Any, ...], output: tuple[Any, ...]) -> None:
        x, dim = inputs
        p, index, s = output
        ctx.dim = dim
        ctx.half = x.dtype in _HALF
        ctx.mark_non_differentiable(index, s)
        saved = (x, index, s) if ctx.half else (p, index, s)
        ctx.save_for_backward(*saved)
        ctx.save_for_forward(*saved)

    @staticmethod
    def _apply(ctx: Any, t: torch.Tensor) -> torch.Tensor:
        """p (t - <t, p>), the gradient and the tangent alike (the Jacobian is symmetric):
        PyTorch's fused backward of t shifted by its value at the maximum, which is zero
        there, so that <t, p> sums the other classes alone."""
        saved, index, s = ctx.saved_tensors
        dim = ctx.dim
        p = _probabilities(saved, index, s, dim) if ctx.half else saved
        tw = t.to(p.dtype)
        top, host = _center(tw, index, dim, t, p)
        if tw is t or torch.is_grad_enabled() or not _inplace(tw):
            shifted = tw - top
        else:
            shifted = tw.sub_(top)
        fused = torch._softmax_backward_data  # pyright: ignore[reportPrivateImportUsage]
        out = fused(shifted, p, dim, p.dtype)
        # out_m = -p_m <shifted, p>, p_m >= 1 / C: a row with |out_m| below the limit over C
        # kept shifted and its sum finite, and shifted_j - <shifted, p> cannot overflow.
        bound = _shift_limit(p.dtype) / p.shape[dim]
        if host and not _within(out, index, dim, bound):
            big = ~(out.gather(dim, index).abs() <= bound)
            if bool(big.any()):
                scale = torch.where(big, 0.25, 1.0).to(p.dtype)
                tw = t.to(p.dtype)
                out = _finite_or(
                    fused(tw * scale - top * scale, p, dim, p.dtype) / scale,
                    fused(tw, p, dim, p.dtype),
                )
        return out.to(t.dtype)

    @staticmethod
    def backward(  # pyright: ignore[reportIncompatibleMethodOverride]
        ctx: Any, g: torch.Tensor, *_: Any
    ) -> tuple[torch.Tensor, None]:
        return _Softmax._apply(ctx, g), None


# Dynamo traces no autograd.Function with a jvp: compiled calls take the classes above.
class _LogSoftmaxForward(_LogSoftmax):
    @staticmethod
    def jvp(  # pyright: ignore[reportIncompatibleMethodOverride]
        ctx: Any, t: torch.Tensor, _: Any
    ) -> tuple[torch.Tensor | None, ...]:
        # J t = t - <p, t> is invariant to adding a constant to t: shifted by t_m, its value
        # at the maximum is a sum over the other classes alone.
        out, index, _, _ = _LogSoftmax._out(ctx)
        dim = ctx.dim
        tw = t.to(out.dtype)
        top, host = _center(tw, index, dim, t, out)

        # exp(out) is a temporary, as in the plain formula: kept alive, it costs a large row
        # block its memory traffic.
        def tangent(scale: torch.Tensor | None = None) -> torch.Tensor:
            shifted = tw - top if scale is None else tw * scale - top * scale
            return shifted - (out.exp() * shifted).sum(dim, keepdim=True)

        result = tangent()
        # The tangent at the maximum is -<shifted, p>: below the limit, shifted and its sum
        # are finite and shifted_j - <shifted, p> cannot overflow.
        limit = _shift_limit(out.dtype)
        if host and not _within(result, index, dim, limit):
            big = ~(result.gather(dim, index).abs() <= limit)
            if bool(big.any()):
                scale = torch.where(big, 0.25, 1.0).to(out.dtype)
                plain = tw - (out.exp() * tw).sum(dim, keepdim=True)
                result = _finite_or(tangent(scale) / scale, plain)
        return result.to(t.dtype), None, None


class _WideLogSoftmax(torch.autograd.Function):
    """Keep first-order row statistics internal to the single public output."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, dim: int) -> torch.Tensor:
        if x.is_cpu:
            from ._torch_ops import _extension

            value, index, state = _extension()[0].log_softmax_forward(x)
        else:
            from .triton.log_softmax import forward

            value, index, state = forward(x)
        ctx.dim = dim
        ctx.half = True
        ctx.wide_rows = True
        ctx.save_for_backward(x, index, state)
        ctx.save_for_forward(x, index, state)
        ctx.set_materialize_grads(False)
        return value

    @staticmethod
    def jvp(  # pyright: ignore[reportIncompatibleMethodOverride]
        ctx: Any, t: torch.Tensor | None, dim: Any
    ) -> torch.Tensor | None:
        if t is None:
            return None
        return _LogSoftmaxForward.jvp(ctx, t, dim)[0]

    @staticmethod
    def backward(  # pyright: ignore[reportIncompatibleMethodOverride]
        ctx: Any, g: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, None]:
        if g is None:
            return None, None
        x, index, s = ctx.saved_tensors
        if (
            torch.is_grad_enabled()
            or type(g) is not torch.Tensor
            or _batched(g)
            or (x.is_cpu and (not g.is_contiguous() or g.is_neg()))
        ):
            return _LogSoftmax.backward(ctx, g)
        if x.is_cpu:
            from ._torch_ops import _extension

            return _extension()[0].log_softmax_backward(x, index, s, g), None
        from .triton.log_softmax import backward

        return backward(x, index, s, g.resolve_neg().contiguous()), None


@cache
def _wide_cuda_warp_capacity(device: torch.device) -> int:
    """Native bf16 and the number of warps that fit into one CUDA block."""
    props = torch.cuda.get_device_properties(device)
    with torch.cuda.device(device):
        try:
            native_bf16 = torch.cuda.is_bf16_supported(including_emulation=False)
        except TypeError:  # older PyTorch predates the emulation keyword
            native_bf16 = props.major >= 8  # native CUDA bf16 instructions
    warp_size = getattr(props, "warp_size", 0)
    threads = getattr(props, "max_threads_per_block", 0)
    return threads // warp_size if native_bf16 and warp_size > 0 else 0


def _wide_rows(x: torch.Tensor, dim: int) -> bool:
    if not (
        (x.is_cuda or x.is_cpu)
        and x.dtype == torch.bfloat16
        and x.ndim == 2
        and dim == 1
        and type(x) is torch.Tensor
        and x.is_contiguous()
        and not x.is_neg()
        # Larger than the existing 4K reduction tile.
        and x.shape[1] > 4096
    ):
        return False
    if getattr(torch._C, "_are_functorch_transforms_active", lambda: True)():
        return False
    if x.is_cpu:
        from ._torch_ops import _extension

        return _extension()[0] is not None
    if torch.version.cuda is None or not 0 < x.numel() <= 2**31 - 1:
        return False
    try:
        from .triton.common import triton_available
    except ImportError:
        return False
    if triton_available() is not None:
        return False
    from .triton.log_softmax import _warps

    # Each thread handles 32 padded columns. The CPU loops have no block limit.
    # One 16-bit tag is reserved for ordinary rows in the saved state.
    return x.shape[1] < 1 << 16 and _warps(x.shape[1]) <= _wide_cuda_warp_capacity(x.device)


class _SoftmaxForward(_Softmax):
    @staticmethod
    def jvp(  # pyright: ignore[reportIncompatibleMethodOverride]
        ctx: Any, t: torch.Tensor, _: Any
    ) -> tuple[torch.Tensor | None, ...]:
        return _Softmax._apply(ctx, t), None, None


def _empty_rows(x: torch.Tensor, dim: int) -> bool:
    return x.ndim == 0 or x.shape[dim] == 0


def log_softmax(
    input: torch.Tensor,  # noqa: A002 (torch.nn.functional's name)
    dim: int | None = None,
    _stacklevel: int = 3,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """torch.nn.functional.log_softmax, accurate where one class dominates its row.

    Takes torch.nn.functional's arguments (dim=None picks its implicit dimension with its
    warning; dtype casts the input first). 16-bit inputs are computed in float32 and the
    result rounded once to their dtype (float32 under CUDA autocast, as PyTorch).

    Raises:
        TypeError: For a non-tensor or non-floating input, or a dim that is not an int.
        IndexError: For a dim outside the input's dimensions.
    """
    if dim is None:
        ndim = input.dim() if isinstance(input, torch.Tensor) else 0
        dim = _implicit_dim("log_softmax", ndim, _stacklevel)
    x, dim = _prepare("log_softmax", input, dim, dtype)
    if _empty_rows(x, dim):
        return torch.log_softmax(x, dim)
    if not is_compiling() and _wide_rows(x, dim):
        return _WideLogSoftmax.apply(x, dim)
    function = _LogSoftmax if is_compiling() else _LogSoftmaxForward
    return function.apply(x, dim)[0]


def softmax(
    input: torch.Tensor,  # noqa: A002 (torch.nn.functional's name)
    dim: int | None = None,
    _stacklevel: int = 3,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """torch.nn.functional.softmax with a gradient accurate where one class dominates its row.

    Takes torch.nn.functional's arguments, as log_softmax. The values are PyTorch's (16-bit
    inputs computed in float32 and rounded once).

    Raises:
        TypeError: For a non-tensor or non-floating input, or a dim that is not an int.
        IndexError: For a dim outside the input's dimensions.
    """
    if dim is None:
        ndim = input.dim() if isinstance(input, torch.Tensor) else 0
        dim = _implicit_dim("softmax", ndim, _stacklevel)
    x, dim = _prepare("softmax", input, dim, dtype)
    if _empty_rows(x, dim):
        return torch.softmax(x, dim)
    function = _Softmax if is_compiling() else _SoftmaxForward
    return function.apply(x, dim)[0]


class LogSoftmax(nn.Module):
    """torch.nn.LogSoftmax with libsdca.torch.log_softmax."""

    __constants__ = ["dim"]
    dim: int | None

    def __init__(self, dim: int | None = None) -> None:
        if dim is not None and (not isinstance(dim, int) or isinstance(dim, bool)):
            raise TypeError(f"dim must be an int or None, got {type(dim)}")
        super().__init__()
        self.dim = dim

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return log_softmax(input, self.dim, _stacklevel=5)

    def extra_repr(self) -> str:
        return f"dim={self.dim}"


class Softmax(nn.Module):
    """torch.nn.Softmax with libsdca.torch.softmax."""

    __constants__ = ["dim"]
    dim: int | None

    def __init__(self, dim: int | None = None) -> None:
        if dim is not None and (not isinstance(dim, int) or isinstance(dim, bool)):
            raise TypeError(f"dim must be an int or None, got {type(dim)}")
        super().__init__()
        self.dim = dim

    def forward(self, input: torch.Tensor) -> torch.Tensor:  # noqa: A002
        return softmax(input, self.dim, _stacklevel=5)

    def extra_repr(self) -> str:
        return f"dim={self.dim}"
