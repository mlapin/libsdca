"""check_cross_entropy_gradient and check_loss of libsdca.torch: the logits' gradient of a
cross-entropy loss compared, entry by entry, with cross-entropy in float64 work rounded once
to the logits' dtype; and the invariants of the cross-entropy and distillation gradients on
canonical inputs.

An example is one vector of class scores with its target: one sample of (N, C) logits, one
position of one sample of (N, C, d1, ...) logits.

Errors are counted in ulps of the logits' dtype: the number of representable values between
an entry and its reference (ulp_distance), so a correctly rounded entry is 0 ulps off and an
entry one representable value away is 1 ulp off, in the subnormal range too.

The invariants are those of docs/notes/limits.md: gradient rows that sum to zero (Row sums),
cross-entropy tails kept down to the subnormal range (Representation), an exactly zero
distillation gradient at equal logits (Distillation), and the invariance to adding a
constant to a row.
"""

from __future__ import annotations

import dataclasses
import decimal
import functools
import math
import warnings
from collections.abc import Callable, Iterable, Sequence
from typing import Any

import torch
from torch.nn import functional as F

__all__ = ["check_cross_entropy_gradient", "check_loss"]

_INT = {
    torch.float64: torch.int64,
    torch.float32: torch.int32,
    torch.float16: torch.int16,
    torch.bfloat16: torch.int16,
}
# Entries compared per chunk: a few chunk-sized temporaries (float64, int64) at a time.
_CHUNK = 1 << 20
MARGINS = (0.0, 4.0, 8.0, 16.0, 32.0, 64.0, 128.0)


def _ordinal(x: torch.Tensor) -> torch.Tensor:
    """The signed position of each value among the values of its dtype: monotone in x, 0 for
    both zeros, consecutive for adjacent values (int64)."""
    bits = x.view(_INT[x.dtype]).to(torch.int64)
    magnitude = bits & ((1 << (8 * x.element_size() - 1)) - 1)
    return torch.where(bits < 0, -magnitude, magnitude)


def ulp_distance(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """The number of values of the dtype between a and b (float64): 0 where equal, +inf
    where they differ and either is not finite."""
    oa, ob = _ordinal(a), _ordinal(b)
    opposite = (oa ^ ob) < 0
    near = (oa - ob).abs().double()  # exact unless the signs differ (taken below)
    far = oa.abs().double() + ob.abs().double()
    d = torch.where(opposite, far, near)
    finite = torch.isfinite(a) & torch.isfinite(b)
    d = torch.where(finite, d, torch.full_like(d, math.inf))
    return torch.where(a == b, torch.zeros_like(d), d)


def _eta(dtype: torch.dtype) -> float:
    """The smallest subnormal of dtype."""
    info = torch.finfo(dtype)
    return info.tiny * info.eps


def _name(dtype: torch.dtype) -> str:
    return str(dtype).removeprefix("torch.")


def _num(x: float | None) -> str:
    """A number in a short form for reports."""
    if x is None:
        return "-"
    if math.isinf(x) or math.isnan(x):
        return str(x)
    if x == int(x) and abs(x) < 1e7:
        return f"{int(x):,}"
    return f"{x:.4g}"


# --- check_cross_entropy_gradient --------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class ExampleError:
    """An example of a GradientReport: its index in the logits without the class dimension,
    its label (the largest target probability for probability targets), its margin, its
    largest error in ulps, its lost entries and the entry of the largest error with its
    value and reference."""

    index: tuple[int, ...]
    label: int
    margin: float
    max_ulps: float
    lost: int
    entry: int
    value: float
    reference: float

    def __str__(self) -> str:
        index = self.index[0] if len(self.index) == 1 else self.index
        return (
            f"example {index}: label {self.label}, margin {_num(self.margin)}, "
            f"{_num(self.max_ulps)} ulps at class {self.entry} "
            f"({self.value:.8g}, reference {self.reference:.8g}), {self.lost} lost"
        )


@dataclasses.dataclass(frozen=True)
class MarginBin:
    """The examples of a GradientReport whose margin is in [low, high)."""

    low: float
    high: float
    examples: int
    lost: int
    wrong_sign: int
    not_finite: int
    beyond: int
    max_ulps: float


@dataclasses.dataclass(frozen=True)
class GradientReport:
    """The result of check_cross_entropy_gradient. Counts are over the examples compared
    (not ignored, with a finite reference): entries that are 0 where the reference is not
    (lost), of the opposite sign (wrong_sign), not finite where the reference is
    (not_finite), and more than tolerance ulps from the reference (beyond); max_ulps is the
    largest error in ulps of the logits' dtype. bins break the examples down by the margin
    of their label's logit over the largest other logit; worst lists the examples with lost,
    wrong-sign or non-finite entries first, then those of the largest errors."""

    dtype: torch.dtype
    reduction: str
    examples: int
    classes: int
    entries: int
    ignored: int
    invalid: int
    lost: int
    wrong_sign: int
    not_finite: int
    tolerance: float
    beyond: int
    max_ulps: float
    bins: tuple[MarginBin, ...]
    worst: tuple[ExampleError, ...]

    def __str__(self) -> str:
        lines = [
            f"Gradient check: {self.examples:,} examples x {self.classes:,} classes "
            f"({_name(self.dtype)}, reduction {self.reduction!r}) against cross-entropy "
            "in float64 work, rounded once"
        ]
        for label, value in (
            ("entries", f"{self.entries:,}"),
            ("lost (0, reference nonzero)", f"{self.lost:,}"),
            ("wrong sign", f"{self.wrong_sign:,}"),
            ("not finite", f"{self.not_finite:,}"),
            (f"beyond {_num(self.tolerance)} ulp", f"{self.beyond:,}"),
            ("largest error (ulps)", _num(self.max_ulps)),
        ):
            lines.append(f"  {label:<30}{value}")
        if self.ignored or self.invalid:
            lines.append(
                f"  {'examples left out':<30}{self.ignored:,} ignored, "
                f"{self.invalid:,} with a non-finite reference"
            )
        lines.append("  margin z_y - max_{j != y} z_j:")
        lines.append(
            f"    {'range':<14}{'examples':>10}{'lost':>10}{'wrong sign':>12}"
            f"{'beyond':>10}{'max ulps':>12}"
        )
        for b in self.bins:
            if b.examples:
                span = f"[{_num(b.low)}, {_num(b.high)})"
                lines.append(
                    f"    {span:<14}{b.examples:>10,}{b.lost:>10,}{b.wrong_sign:>12,}"
                    f"{b.beyond:>10,}{_num(b.max_ulps):>12}"
                )
        shown = [example for example in self.worst if example.max_ulps > 0]
        if shown:
            lines.append("  worst examples:")
            lines.extend(f"    {example}" for example in shown)
        return "\n".join(lines)


def _usable(t: Any, copy: bool) -> Any:
    """t detached: a private copy (copy, or an inference tensor, which autograd cannot
    save), else a view of its memory."""
    if not isinstance(t, torch.Tensor):
        return t
    t = t.detach()
    if copy or t.is_inference():
        with torch.inference_mode(False):
            t = t.clone()
    return t


def _gradient(
    fn: Callable[..., torch.Tensor], logits: torch.Tensor, *args: Any, copy: bool = True
) -> tuple[torch.Tensor, torch.Tensor]:
    """(output, the logits' gradient of its sum) of fn(logits, *args). copy: fn gets private
    copies of the tensors, so a loss that writes to its inputs (in place, or a backward that
    reuses their memory) leaves the caller's intact; else detached views (libsdca's own
    reference, which writes to neither). Nothing is written to any .grad."""
    with torch.inference_mode(False), torch.enable_grad():
        x = _usable(logits, copy).requires_grad_()
        out = fn(x, *(_usable(a, copy) for a in args))
        if not isinstance(out, torch.Tensor) or not out.is_floating_point():
            raise TypeError(f"the loss must return a floating-point tensor, not {out!r}")
        (g,) = torch.autograd.grad(out, x, torch.ones_like(out), allow_unused=True)
    if g is None:
        g = torch.zeros_like(x)
    return out.detach(), g


def _reference(logits: torch.Tensor, target: torch.Tensor, options: dict[str, Any]) -> torch.Tensor:
    """libsdca's cross-entropy gradient in float64 work (composed operations where no kernel
    runs on the device)."""
    from .torch import cross_entropy

    def ce(x: torch.Tensor, t: torch.Tensor, backend: str) -> torch.Tensor:
        return cross_entropy(
            x, t, precision="float64", reuse_logits=False, backend=backend, **options
        )

    try:
        return _gradient(ce, logits, target, "auto", copy=False)[1]
    except NotImplementedError:
        return _gradient(ce, logits, target, "composed", copy=False)[1]


class _Totals:
    """Running counts of check_cross_entropy_gradient, on the logits' device."""

    def __init__(self, bins: int, device: torch.device) -> None:
        def zeros(dtype: torch.dtype = torch.int64) -> torch.Tensor:
            return torch.zeros(bins, dtype=dtype, device=device)

        self.rows, self.lost, self.wrong, self.nonfinite, self.beyond = (zeros() for _ in "12345")
        self.max = zeros(torch.float64)
        # The 1-norms of the gradient and of the reference (the scale warning).
        self.norms = torch.zeros(2, dtype=torch.float64, device=device)
        self.ignored = torch.zeros((), dtype=torch.int64, device=device)
        self.invalid = torch.zeros((), dtype=torch.int64, device=device)
        self.worst: list[tuple[tuple[bool, float], ExampleError]] = []


def _rows_of(t: torch.Tensor, classes: bool) -> torch.Tensor:
    """(rows, C) (or (rows,)) of a chunk of (n, C, ...) logits (or (n, ...) labels)."""
    if classes:
        return t.movedim(1, -1).reshape(-1, t.shape[1]) if t.ndim > 2 else t
    return t.reshape(-1)


def _chunk(
    totals: _Totals,
    z: torch.Tensor,
    g: torch.Tensor,
    r: torch.Tensor,
    t: torch.Tensor,
    labels: bool,
    ignore_index: int,
    edges: torch.Tensor,
    tolerance: float,
    worst: int,
    unravel: Callable[[int], tuple[int, ...]],
) -> None:
    """Add the rows of one chunk (class-last matrices) to the totals."""
    n = z.shape[0]
    if labels:
        y = t.long()
        kept = y != ignore_index
        y = torch.where(kept, y, torch.zeros_like(y)).clamp(0, z.shape[1] - 1)
    else:
        y = t.argmax(1) if t.shape[1] else torch.zeros(n, dtype=torch.long, device=z.device)
        kept = torch.ones(n, dtype=torch.bool, device=z.device)
    finite = torch.isfinite(r).all(1)
    totals.ignored += (~kept).sum()
    totals.invalid += (kept & ~finite).sum()
    kept = kept & finite
    zd = z.double()
    top = zd.gather(1, y[:, None])[:, 0]
    others = zd.scatter(1, y[:, None], -math.inf).amax(1) if z.shape[1] > 1 else top * 0 - math.inf
    margin = top - others
    del zd
    totals.norms[0] += g.abs().sum(dtype=torch.float64)
    totals.norms[1] += r.abs().sum(dtype=torch.float64)
    d = ulp_distance(g, r)
    lost = ((g == 0) & (r != 0)).sum(1)
    wrong = (((g > 0) & (r < 0)) | ((g < 0) & (r > 0))).sum(1)
    nonfinite = (~torch.isfinite(g)).sum(1)
    beyond = (d > tolerance).sum(1)
    row_max, entry = d.max(1)
    keep = kept.long()
    b = torch.bucketize(margin.nan_to_num(nan=-math.inf), edges, right=True)
    totals.rows.index_add_(0, b, keep)
    totals.lost.index_add_(0, b, lost * keep)
    totals.wrong.index_add_(0, b, wrong * keep)
    totals.nonfinite.index_add_(0, b, nonfinite * keep)
    totals.beyond.index_add_(0, b, beyond * keep)
    score = torch.where(kept, row_max, torch.full_like(row_max, -1.0))
    totals.max.scatter_reduce_(0, b, score.clamp(min=0), "amax")
    if worst:
        # Rows with lost, wrong-sign or non-finite entries first, then by the largest error.
        flagged = kept & (lost + wrong + nonfinite > 0)
        for group in (flagged, kept & ~flagged):
            candidates = torch.where(group, score, torch.full_like(score, -1.0))
            top, rows = candidates.topk(min(worst, n))
            for key, i in zip(top.tolist(), rows.tolist(), strict=True):
                if key < 0:
                    break
                rank = (group is flagged, key)
                totals.worst.append(
                    (rank, _example_error(unravel(i), y, margin, row_max, lost, entry, g, r, i))
                )
        totals.worst.sort(key=lambda e: e[0], reverse=True)
        del totals.worst[worst:]


def _example_error(
    index: tuple[int, ...],
    y: torch.Tensor,
    margin: torch.Tensor,
    row_max: torch.Tensor,
    lost: torch.Tensor,
    entry: torch.Tensor,
    g: torch.Tensor,
    r: torch.Tensor,
    i: int,
) -> ExampleError:
    j = int(entry[i])
    return ExampleError(
        index,
        int(y[i]),
        float(margin[i]),
        float(row_max[i]),
        int(lost[i]),
        j,
        float(g[i, j]),
        float(r[i, j]),
    )


def check_cross_entropy_gradient(
    logits: torch.Tensor,
    target: torch.Tensor,
    loss: Callable[..., torch.Tensor] | None = None,
    *,
    weight: torch.Tensor | None = None,
    ignore_index: int = -100,
    reduction: str | None = None,
    label_smoothing: float = 0.0,
    tolerance: float = 1.0,
    worst: int = 5,
    margins: Sequence[float] = MARGINS,
) -> GradientReport:
    """Compare the logits' gradient of a cross-entropy loss with an accurate reference.

    The loss must compute cross-entropy: the reference is libsdca's cross_entropy with
    precision="float64", the gradient in float64 work rounded once to the logits' dtype. For
    other losses, check_loss tests invariants that need no reference.

    loss(logits, target) is evaluated at a private copy of logits and target and
    differentiated with respect to it, so a loss that writes to its inputs leaves them
    intact; nothing is written to logits, their .grad or the model.

    Args:
        logits: Floating-point logits (C,), (N, C) or (N, C, d1, ...) on any device, as the
            loss receives them. An example is one vector of C class scores.
        target: Class labels or class probabilities, as torch.nn.functional.cross_entropy
            takes them.
        loss: The loss to check, a callable loss(logits, target) that returns a scalar or
            per-example losses (default torch.nn.functional.cross_entropy).
        weight, ignore_index, label_smoothing: The options of the loss, as in
            torch.nn.functional.cross_entropy. They go to the reference and to the default
            loss; a loss you pass must apply them itself.
        reduction: The reduction of the loss. None takes "mean" for a loss that returns a
            scalar and "none" (the gradient of the sum) otherwise; pass "sum" for a loss
            that sums.
        tolerance: Entries more than this many ulps from the reference count as beyond.
        worst: The number of examples with the largest errors that the report lists.
        margins: The edges of the report's margin bins, where the margin of an example is
            its label's logit minus the largest other logit.

    For float64 logits the reference is float64 work itself, accurate to a few ulps.

    Memory: a copy of the logits (and of probability targets) for a loss you pass, the
    loss's own forward and backward, two gradients of the logits' size, and temporaries of
    about 2**20 entries (or one example) at a time.

    Returns:
        A GradientReport; print it for a summary.

    Raises:
        TypeError: For logits that are not a floating-point tensor, or a loss that does not
            return one.
        ValueError: For arguments that libsdca's cross_entropy rejects.
    """
    if not isinstance(logits, torch.Tensor) or not logits.is_floating_point():
        raise TypeError("logits must be a floating-point tensor")
    if not isinstance(target, torch.Tensor):
        raise TypeError(f"target must be a tensor, not {type(target).__name__}")
    if reduction not in (None, "none", "sum", "mean"):
        raise ValueError(f"{reduction!r} is not a valid value for reduction")
    options: dict[str, Any] = {}
    if weight is not None:
        options["weight"] = weight
    if ignore_index != -100:
        options["ignore_index"] = ignore_index
    if label_smoothing:
        options["label_smoothing"] = label_smoothing
    # A loss of the caller's gets private copies of the logits and target; the default one
    # writes to neither.
    copy = loss is not None
    if loss is None:
        reduction = reduction or "mean"
        loss = functools.partial(F.cross_entropy, reduction=reduction, **options)
    out, g = _gradient(loss, logits, target, copy=copy)
    if reduction is None:
        reduction = "mean" if out.ndim == 0 else "none"
    del out
    r = _reference(logits, target, {**options, "reduction": reduction})
    return _compare(
        logits.detach(), g, r, target.detach(), ignore_index, reduction, tolerance, worst, margins
    )


def _check_scale(total: float, reference: float, reduction: str) -> None:
    """Warn where the gradient is far from the reference's scale (1-norms total and
    reference): a reduction that does not match the loss (a sum checked as a mean) shows up
    as every entry being off."""
    if reference > 0 and math.isfinite(total) and not 0.5 <= total / reference <= 2:
        warnings.warn(
            f"libsdca: the gradient is {total / reference:.3g} times the reference's in sum; "
            f"check that reduction={reduction!r} matches the loss",
            stacklevel=4,
        )


def _compare(
    z: torch.Tensor,
    g: torch.Tensor,
    r: torch.Tensor,
    target: torch.Tensor,
    ignore_index: int,
    reduction: str,
    tolerance: float,
    worst: int,
    margins: Sequence[float],
) -> GradientReport:
    if z.ndim == 1:
        z, g, r, target = z[None], g[None], r[None], target[None]
    labels = not target.is_floating_point()
    classes = z.shape[1]
    inner = z.shape[2:]
    per_n = max(1, math.prod(inner))
    edges = torch.tensor(sorted(margins), dtype=torch.float64, device=z.device)
    totals = _Totals(len(margins) + 1, z.device)
    step = max(1, _CHUNK // max(1, classes * per_n))
    for start in range(0, z.shape[0], step):
        s = slice(start, start + step)

        def unravel(i: int, start: int = start) -> tuple[int, ...]:
            index = []
            for size in reversed(inner):
                i, k = divmod(i, size)
                index.append(k)
            return (start + i, *reversed(index))

        _chunk(
            totals,
            _rows_of(z[s], True),
            _rows_of(g[s], True),
            _rows_of(r[s], True),
            _rows_of(target[s], not labels),
            labels,
            ignore_index,
            edges,
            tolerance,
            worst,
            unravel,
        )
    total, reference = totals.norms.tolist()
    _check_scale(total, reference, reduction)
    lows = [-math.inf, *edges.tolist()]
    highs = [*edges.tolist(), math.inf]
    rows_, lost, wrong, nonfinite, beyond = (
        t.tolist()
        for t in (totals.rows, totals.lost, totals.wrong, totals.nonfinite, totals.beyond)
    )
    maxima = totals.max.tolist()
    bins = tuple(
        MarginBin(
            lows[k], highs[k], rows_[k], lost[k], wrong[k], nonfinite[k], beyond[k], maxima[k]
        )
        for k in range(len(lows))
    )
    examples = sum(rows_)
    return GradientReport(
        dtype=z.dtype,
        reduction=reduction,
        examples=examples,
        classes=classes,
        entries=examples * classes,
        ignored=int(totals.ignored),
        invalid=int(totals.invalid),
        lost=sum(lost),
        wrong_sign=sum(wrong),
        not_finite=sum(nonfinite),
        tolerance=tolerance,
        beyond=sum(beyond),
        max_ulps=max(maxima, default=0.0),
        bins=bins,
        worst=tuple(row for _, row in totals.worst),
    )


# --- check_loss ----------------------------------------------------------------------------

KINDS = ("cross_entropy", "labels", "distillation")
DTYPES = (torch.float32, torch.bfloat16, torch.float16)
# The row-sum bound c (eps_out ||g||_1) + 2 n eta of docs/notes/limits.md (Row sums),
# with the documented constants of the CUDA kernels: c = 16 (float32 work), 128 (float64).
ZERO_SUM_C = 16.0
ZERO_SUM_C64 = 128.0
# Entries of shifted rows: within SHIFT_C eps of the row's largest entry (and of the loss).
SHIFT_C = 16.0
# The target entry of a confident row: within CONFIDENT_ULPS of the exact value.
CONFIDENT_ULPS = 4.0
CONFIDENT_CLASSES = 1000
_SEED = 20261128


@dataclasses.dataclass(frozen=True)
class Invariant:
    """One invariant of check_loss in one dtype: its name, whether it holds, and a summary
    of what was measured (the worst input where it fails)."""

    name: str
    dtype: torch.dtype
    passed: bool
    detail: str

    def __str__(self) -> str:
        verdict = "pass" if self.passed else "FAIL"
        return f"{self.name} ({_name(self.dtype)}): {verdict}: {self.detail}"


@dataclasses.dataclass(frozen=True)
class ConfidentRows:
    """The confident-row sweep of check_loss in one dtype: rows [0, -m, ..., -m] of classes
    classes with label 0, whose target gradient -(C - 1) e^-m / (1 + (C - 1) e^-m) is
    nonzero up to the underflow margin. first_lost is the first margin where the loss gives
    0 there (None if it keeps the value to the underflow margin), first_beyond the first
    margin where it is more than tolerance ulps off, and max_ulps the largest error below
    the underflow margin."""

    dtype: torch.dtype
    classes: int
    underflow: float
    first_lost: float | None
    first_beyond: float | None
    tolerance: float
    max_ulps: float


@dataclasses.dataclass(frozen=True)
class LossReport:
    """The result of check_loss: one Invariant per invariant and dtype, and the
    confident-row sweeps (kind "cross_entropy")."""

    kind: str
    device: str
    invariants: tuple[Invariant, ...]
    confident_rows: tuple[ConfidentRows, ...]

    @property
    def passed(self) -> bool:
        return all(i.passed for i in self.invariants)

    @property
    def failures(self) -> tuple[Invariant, ...]:
        return tuple(i for i in self.invariants if not i.passed)

    def __str__(self) -> str:
        dtypes = list(dict.fromkeys(i.dtype for i in self.invariants))
        names = list(dict.fromkeys(i.name for i in self.invariants))
        verdict = {(i.name, i.dtype): "pass" if i.passed else "FAIL" for i in self.invariants}
        lines = [
            f"Loss check ({self.kind}, {self.device}): "
            + ("every invariant holds" if self.passed else f"{len(self.failures)} failures")
        ]
        lines.append(f"  {'invariant':<16}" + "".join(f"{_name(d):>10}" for d in dtypes))
        for name in names:
            cells = "".join(f"{verdict.get((name, d), '-'):>10}" for d in dtypes)
            lines.append(f"  {name:<16}{cells}")
        if self.confident_rows:
            lines.append(
                f"  confident rows [0, -m, ..., -m] of {self.confident_rows[0].classes} "
                "classes, target gradient:"
            )
            lines.append(
                f"    {'dtype':<10}{'first lost':>12}{'underflow':>12}"
                f"{'first beyond':>14}{'max ulps':>12}"
            )
            for c in self.confident_rows:
                lines.append(
                    f"    {_name(c.dtype):<10}{_num(c.first_lost):>12}{_num(c.underflow):>12}"
                    f"{_num(c.first_beyond):>14}{_num(c.max_ulps):>12}"
                )
        for i in self.failures:
            lines.append(f"  {i}")
        return "\n".join(lines)


class _Inputs:
    """Canonical inputs of one dtype and device: float64 values rounded to the dtype."""

    def __init__(self, dtype: torch.dtype, device: torch.device) -> None:
        self.dtype, self.device = dtype, device
        self.info = torch.finfo(dtype)
        self.gen = torch.Generator().manual_seed(_SEED)

    def tensor(self, values: Any) -> torch.Tensor:
        x = torch.as_tensor(values, dtype=torch.float64)
        return x.to(self.dtype).to(self.device)

    def round(self, value: float) -> float:
        return float(torch.tensor(value, dtype=torch.float64).to(self.dtype))

    def normal(self, rows: int, classes: int, scale: float) -> torch.Tensor:
        return self.tensor(
            torch.randn(rows, classes, generator=self.gen, dtype=torch.float64) * scale
        )

    def integers(self, rows: int, classes: int) -> torch.Tensor:
        return self.tensor(torch.randint(-8, 9, (rows, classes), generator=self.gen))

    def labels(self, rows: int, classes: int) -> torch.Tensor:
        return torch.randint(0, classes, (rows,), generator=self.gen).to(self.device)

    def confident(self, margins: Iterable[float], classes: int) -> torch.Tensor:
        m = torch.tensor(list(margins), dtype=torch.float64)
        z = -m[:, None].expand(-1, classes).clone()
        z[:, 0] = 0
        return self.tensor(z)


def _exact_target(margin: float, classes: int) -> float:
    """-(C - 1) e^-m / (1 + (C - 1) e^-m) to 40 digits, rounded once to float64."""
    ctx = decimal.Context(prec=40)
    e = ctx.multiply(classes - 1, ctx.exp(-decimal.Decimal(margin)))
    return -float(ctx.divide(e, ctx.add(1, e)))


def _row_sums(g: torch.Tensor) -> tuple[float, int, float, float]:
    """(largest c, its row, |sum|, the bound at c = 1) of gradient rows (rows, C) against
    |sum g| <= c eps ||g||_1 + 2 C eta, sums exact (math.fsum)."""
    eps, eta = torch.finfo(g.dtype).eps, _eta(g.dtype)
    worst = (0.0, -1, 0.0, 0.0)
    rows = g.double().cpu().tolist()
    for i, row in enumerate(rows):
        total = abs(math.fsum(row))
        norm = math.fsum(abs(v) for v in row)
        if not math.isfinite(total):
            return (math.inf, i, total, eps * norm)
        excess = total - 2 * len(row) * eta
        c = 0.0 if excess <= 0 else (excess / norm / eps if norm > 0 else math.inf)
        if c > worst[0]:
            worst = (c, i, total, eps * norm)
    return worst


class _Run:
    """The invariants of one loss, kind and dtype."""

    def __init__(self, loss: Callable[..., torch.Tensor], kind: str, inputs: _Inputs) -> None:
        self.loss, self.kind, self.x = loss, kind, inputs
        self.dtype = inputs.dtype
        self.distillation = kind == "distillation"
        # Rows of 2 classes are cross-entropy's sharpest; top-k losses need k < classes.
        self.widths = (10, CONFIDENT_CLASSES) if kind == "labels" else (2, 10, CONFIDENT_CLASSES)

    def call(self, z: torch.Tensor, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """(output, the logits' gradient of its sum)."""
        return _gradient(self.loss, z, t)

    def target(self, z: torch.Tensor, rows: int) -> torch.Tensor:
        """A teacher (distillation) or labels for rows of z."""
        if self.distillation:
            return self.x.normal(rows, z.shape[1], 4.0)
        return self.x.labels(rows, z.shape[1])

    def batches(self) -> list[tuple[str, torch.Tensor, torch.Tensor]]:
        """(name, logits, target): random rows, masked rows and confident rows."""
        out = []
        for classes in self.widths:
            for scale in (1.0, 4.0, 16.0, 64.0):
                z = self.x.normal(16, classes, scale)
                out.append((f"normal rows x {scale:g}, {classes} classes", z, self.target(z, 16)))
        z = self.x.normal(16, 10, 4.0)
        t = self.target(z, 16)
        masked = torch.rand(16, 10, generator=self.x.gen) < 0.3
        if self.distillation:
            masked[:, 0] = False
        else:
            masked[torch.arange(16), t.cpu()] = False
        out.append(("masked rows", z.masked_fill(masked.to(z.device), -math.inf), t))
        under = self.underflow()
        margins = [4.0 * k for k in range(math.ceil(under / 4) + 2)]
        z = self.x.confident(margins, CONFIDENT_CLASSES)
        if self.distillation:
            out.append(("confident rows", z, self.x.normal(len(margins), z.shape[1], 1.0)))
        else:
            zeros = torch.zeros(len(margins), dtype=torch.long, device=z.device)
            out.append(("confident rows", z, zeros))
            out.append(("confident rows, label a competitor", z, zeros + 1))
        return out

    def underflow(self) -> float:
        """The first margin of the dtype where the exact target gradient of a confident row
        rounds to 0."""
        eta = _eta(self.dtype)
        lo, hi = 0.0, self.x.round(math.log(CONFIDENT_CLASSES) - math.log(eta) + 2)
        while True:
            mid = self.x.round((lo + hi) / 2)
            if mid in (lo, hi):
                return hi
            if self._exact(mid) == 0:
                hi = mid
            else:
                lo = mid

    def _exact(self, margin: float) -> float:
        return self.x.round(_exact_target(margin, CONFIDENT_CLASSES))

    def zero_sum(self) -> tuple[bool, str]:
        c_max = ZERO_SUM_C64 if self.dtype == torch.float64 else ZERO_SUM_C
        worst = (0.0, "", 0.0, 0.0)
        for name, z, t in self.batches():
            _, g = self.call(z, t)
            c, i, total, scale = _row_sums(g)
            if c > worst[0]:
                worst = (c, f"{name}, row {i}", total, scale)
        c, where, total, scale = worst
        if c <= c_max:
            return True, f"largest c = {c:.3g} (bound c = {c_max:g})"
        return False, (
            f"{where}: |sum g| = {total:.3g}, c = {c:.3g} > {c_max:g} (eps ||g||_1 = {scale:.3g})"
        )

    def shift(self) -> tuple[bool, str]:
        eps, eta = torch.finfo(self.dtype).eps, _eta(self.dtype)
        big = 2.0 ** (round(-math.log2(eps)) - 1)  # 2**(digits - 2): integer rows stay exact
        worst = (0.0, "")
        for classes in self.widths:
            z = self.x.integers(16, classes)
            t = self.x.integers(16, classes) if self.distillation else self.x.labels(16, classes)
            out, g = self.call(z, t)
            scale = eps * g.abs().amax(-1, keepdim=True).double()
            out_scale = torch.finfo(out.dtype).eps * out.double().abs().clamp(min=1)
            for s in (1.0, -1.0, big, -big):
                cases = [("logits", z + s, t)]
                if self.distillation:
                    cases = [
                        ("student", z + s, t),
                        ("teacher", z, t + s),
                        ("student and teacher", z + s, t + s),
                    ]
                for what, zs, ts in cases:
                    out2, g2 = self.call(zs, ts)
                    dg = _relative((g2.double() - g.double()).abs() - 2 * eta, scale)
                    dl = _relative((out2.double() - out.double()).abs(), out_scale)
                    c = max(_largest(dg), _largest(dl))
                    if c > worst[0]:
                        worst = (c, f"{classes} classes, {what} shifted by {s:g}")
        c, where = worst
        if c <= SHIFT_C:
            return True, f"largest change {c:.3g} eps of the row's largest entry"
        return False, f"{where}: a change of {c:.3g} eps of the row's largest entry or loss"

    def extremes(self) -> tuple[bool, str]:
        """Rows of finite logits up to finfo.max that span at most finfo.max (each a batch of
        one; wider rows overflow the margins, docs/notes/limits.md, Extreme spreads),
        whose exact loss is finite: a finite loss and gradient."""
        m = self.x.info.max
        if self.distillation:
            rows = [
                ([m, 0, 0, 0], [m, 0, 0, 0]),
                ([m, m, m, m], [-m, -m, -m, -m]),
                ([m / 2, m, 0, m / 2], [m, m / 2, 0, 0]),
                ([-m / 2, -m / 2, 0, m / 2], [0, 0, 0, 0]),
                ([-m, 0, -m, -m / 2], [0, -m, -m, 0]),
                ([m, 0, 0, 0], [0, m, 0, 0]),
            ]
        else:
            rows = [
                ([m, m, m, m], 0),
                ([m, 0, 0, 0], 0),
                ([m, m / 2, 0, 0], 0),
                ([-m, -m, -m, -m], 2),
                ([m / 2, -m / 2, 0, 0], 1),
                ([m, 0, 0, 0], 1),
                ([0, m, 0, m], 1),
                ([-m, 0, -m / 2, -m], 0),
            ]
            if self.kind == "labels":
                rows = [(z + [0.0] * 6, y) for z, y in rows]
        return self._rows(rows, zero=False)

    def single_finite(self) -> tuple[bool, str]:
        """Rows with one finite logit (the label, or a class the teacher keeps alone): a
        finite loss and gradient, both 0 for the cross-entropy and distillation kinds."""
        m, inf = self.x.info.max, math.inf
        rows: list[tuple[list[float], Any]] = []
        for v in (0.0, 5.0, m, -m):
            for classes in self.widths:
                z = [v] + [-inf] * (classes - 1)
                rows.append((z, [0.0] + [-inf] * (classes - 1) if self.distillation else 0))
        return self._rows(rows, zero=self.kind != "labels")

    def _rows(self, rows: list[tuple[list[float], Any]], zero: bool) -> tuple[bool, str]:
        eps = torch.finfo(self.dtype).eps
        for z, t in rows:
            zt = self.x.tensor([z])
            tt = self.x.tensor([t]) if self.distillation else torch.tensor([t], device=zt.device)
            out, g = self.call(zt, tt)
            bad = None
            if not bool(torch.isfinite(out).all()):
                bad = f"loss {out.double().cpu().tolist()}"
            elif not bool(torch.isfinite(g).all()):
                bad = "gradient not finite"
            elif zero and _largest(out.double().abs()) > eps:
                bad = f"loss {out.double().cpu().tolist()}, not 0"
            elif zero and _largest(g.double().abs()) > eps:
                bad = f"gradient {_largest(g.double().abs()):.3g}, not 0"
            if bad:
                row = ", ".join(_num(v) for v in zt[0, :4].double().cpu().tolist())
                more = ", ..." if len(z) > 4 else ""
                target = (
                    f"teacher {_num(float(tt[0, 0]))}, ..." if self.distillation else (f"label {t}")
                )
                return False, f"logits [{row}{more}] ({len(z)} classes), {target}: {bad}"
        return True, f"{len(rows)} rows"

    def identical(self) -> tuple[bool, str]:
        """Distillation at equal student and teacher logits: an exactly zero gradient."""
        for name, z, _ in self.batches():
            _, g = self.call(z, z.clone())
            nonzero = int((g != 0).sum())
            if nonzero:
                return False, (
                    f"{name}: {nonzero} nonzero entries, largest {_largest(g.double().abs()):.3g}"
                )
        return True, "every entry exactly 0"

    def confident(self) -> tuple[tuple[bool, str], ConfidentRows]:
        """The target gradient of rows [0, -m, ..., -m] (one call per margin), margins in
        steps of 1/8 up to the underflow margin, the first zero located between steps."""
        under = self.underflow()
        grid = sorted({self.x.round(k / 8) for k in range(math.ceil(under * 8))} - {under})
        grid = [m for m in grid if m < under]
        values = torch.stack([self._target(m) for m in grid])
        exact = self.x.tensor([self._exact(m) for m in grid])
        d = ulp_distance(values, exact)
        # Signs compared directly: a product of subnormals of opposite signs rounds to -0.
        wrong = ((values > 0) & (exact < 0)) | ((values < 0) & (exact > 0))
        lost = (values == 0) | ~torch.isfinite(values) | wrong
        first_lost = _first(lost, grid)
        if first_lost is not None:
            k = grid.index(first_lost)
            if k:
                first_lost = self._bisect(grid[k - 1], first_lost)
        first_beyond = _first(d > CONFIDENT_ULPS, grid)
        result = ConfidentRows(
            self.dtype,
            CONFIDENT_CLASSES,
            under,
            first_lost,
            first_beyond,
            CONFIDENT_ULPS,
            _largest(d),
        )
        if first_lost is not None:
            detail = (
                f"the target gradient is lost from margin {_num(first_lost)} (the exact "
                f"value underflows at {_num(under)})"
            )
        elif first_beyond is not None:
            detail = (
                f"the target gradient is more than {_num(CONFIDENT_ULPS)} ulps off from "
                f"margin {_num(first_beyond)} (largest {_num(result.max_ulps)})"
            )
        else:
            detail = (
                f"the target gradient is kept to the underflow margin {_num(under)}, "
                f"within {_num(result.max_ulps)} ulps"
            )
        passed = first_lost is None and first_beyond is None
        return (passed, detail), result

    def _target(self, margin: float) -> torch.Tensor:
        z = self.x.confident([margin], CONFIDENT_CLASSES)
        zero = torch.zeros(1, dtype=torch.long, device=z.device)
        return self.call(z, zero)[1][0, 0]

    def _bisect(self, lo: float, hi: float) -> float:
        """The first margin in (lo, hi] whose target gradient is lost, lo kept."""
        while True:
            mid = self.x.round((lo + hi) / 2)
            if mid in (lo, hi):
                return hi
            value = float(self._target(mid))
            if value == 0 or not math.isfinite(value) or value > 0:
                hi = mid
            else:
                lo = mid


def _largest(x: torch.Tensor) -> float:
    """The largest entry (0 for none, +inf for NaN)."""
    if not x.numel():
        return 0.0
    return float(x.nan_to_num(nan=math.inf).max())


def _relative(excess: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """excess / scale where excess > 0 (+inf for a zero scale), else 0; NaN stays NaN."""
    ratio = torch.where(scale > 0, excess / scale, torch.full_like(excess, math.inf))
    return torch.where(excess > 0, ratio, torch.where(excess.isnan(), excess, 0 * excess))


def _first(mask: torch.Tensor, grid: Sequence[float]) -> float | None:
    hits = torch.nonzero(mask.cpu()).flatten().tolist()
    return grid[hits[0]] if hits else None


_INVARIANTS: dict[str, tuple[str, ...]] = {
    "cross_entropy": ("zero_sum", "confident_rows", "shift", "extremes", "single_finite"),
    "labels": ("zero_sum", "shift", "extremes", "single_finite"),
    "distillation": ("zero_sum", "identical", "shift", "extremes", "single_finite"),
}


def check_loss(
    loss: Callable[..., torch.Tensor],
    *,
    kind: str = "cross_entropy",
    dtypes: Sequence[torch.dtype] = DTYPES,
    device: str | torch.device = "cpu",
    strict: bool = False,
) -> LossReport:
    """Check the logits' gradient of a loss against the invariants of its kind.

    kind "cross_entropy": loss(logits, labels) is the cross-entropy of (N, C) logits and
    class labels (no class weights or label smoothing); "labels": any loss of logits and
    labels unchanged by adding a constant to a row of logits (the hinges, top-k losses);
    "distillation": loss(student_logits, teacher_logits) is a cross-entropy or KL divergence
    of the teacher's distribution relative to the student's.

    The invariants, on canonical inputs of each dtype on device (one call each):

    - zero_sum: each gradient row sums to zero within c eps ||g||_1 + 2 C eta (eps and eta
      the dtype's eps and smallest subnormal, c = 16, or 128 for float64);
    - confident_rows (cross_entropy): the target entry of rows [0, -m, ..., -m] of 1000
      classes stays nonzero, of the right sign and within 4 ulps of the exact value until
      the exact value underflows;
    - identical (distillation): equal student and teacher logits give an exactly zero
      gradient;
    - shift: adding a constant to the logits (or to the student's or the teacher's) changes
      neither the loss nor the gradient by more than 16 eps of the loss or the row's largest
      entry;
    - extremes: finite logits up to finfo.max, spanning at most finfo.max, with a finite
      exact loss give finite results;
    - single_finite: rows of one finite logit (the label) and -inf elsewhere give finite
      results, 0 for the cross_entropy and distillation kinds.

    Returns:
        A LossReport; print it for a summary.

    Raises:
        AssertionError: With strict=True, listing the invariants that fail.
        ValueError: For an unknown kind.
    """
    if kind not in _INVARIANTS:
        raise ValueError(f"kind must be one of {', '.join(map(repr, KINDS))}, not {kind!r}")
    device = torch.device(device)
    invariants: list[Invariant] = []
    confident: list[ConfidentRows] = []
    for dtype in dtypes:
        run = _Run(loss, kind, _Inputs(dtype, device))
        for name in _INVARIANTS[kind]:
            try:
                if name == "confident_rows":
                    (passed, detail), rows = run.confident()
                    confident.append(rows)
                else:
                    passed, detail = getattr(run, name)()
            except Exception as error:  # a loss that rejects the dtype or the inputs
                passed, detail = False, f"raised {type(error).__name__}: {error}"
            invariants.append(Invariant(name, dtype, passed, detail))
    report = LossReport(kind, str(device), tuple(invariants), tuple(confident))
    if strict and not report.passed:
        raise AssertionError(str(report))
    return report
