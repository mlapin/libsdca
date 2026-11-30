"""libsdca.torch.check_cross_entropy_gradient and check_loss: libsdca's own losses pass every
invariant, torch.nn.functional.cross_entropy loses the target gradient of confident rows
where its 1 + tau rounds to 1, and check_cross_entropy_gradient counts those entries on a
batch of a run."""

from __future__ import annotations

import functools
import math
import warnings
from collections.abc import Callable
from typing import Any

import libsdca.torch as L
import pytest
import torch
from libsdca import _torch_checks as C
from torch.nn import functional as F

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available")
DTYPES = (torch.float32, torch.bfloat16, torch.float16, torch.float64)


def confident_batch(dtype: torch.dtype, device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    """64 rows of 1000 classes: moderate rows, and every other row with its label raised by
    a margin from 0 to 60 over the largest other logit."""
    gen = torch.Generator().manual_seed(1)
    z = torch.randn(64, 1000, generator=gen, dtype=torch.float64) * 2
    y = torch.randint(0, 1000, (64,), generator=gen)
    rows = torch.arange(0, 64, 2)
    others = z[rows].scatter(1, y[rows, None], -math.inf).amax(1)
    z[rows, y[rows]] = others + torch.linspace(0, 60, len(rows), dtype=torch.float64)
    return z.to(dtype).to(device), y.to(device)


# --- ulp_distance --------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", DTYPES)
def test_ulp_distance_counts_values(dtype: torch.dtype) -> None:
    info = torch.finfo(dtype)
    eta = info.tiny * info.eps
    one = torch.tensor([1.0], dtype=dtype)
    up = torch.nextafter(one, torch.tensor([2.0], dtype=dtype))
    a = torch.tensor([0.0, -0.0, eta, -eta, 1.0, 1.0, 0.0, math.inf, math.nan], dtype=dtype)
    b = torch.tensor([-0.0, eta, -eta, eta, float(up), -1.0, info.tiny, math.inf, 1.0], dtype=dtype)
    d = C.ulp_distance(a, b).tolist()
    assert d[:5] == [0.0, 1.0, 2.0, 2.0, 1.0]
    # 1 and -1: twice the values from 0 to 1; 0 to the smallest normal: 1 / eps of them.
    assert d[5] == 2 * C._ordinal(one).item()
    assert d[6] == 1 / info.eps
    assert d[7] == 0.0 and d[8] == math.inf


# --- check_cross_entropy_gradient --------------------------------------------------------


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16, torch.float16))
def test_check_cross_entropy_gradient_finds_lost_entries_of_pytorch(dtype: torch.dtype) -> None:
    z, y = confident_batch(dtype)
    report = L.check_cross_entropy_gradient(z, y)
    assert report.examples == 64 and report.entries == 64_000
    assert report.lost > 0 and report.wrong_sign == 0 and report.not_finite == 0
    # The target entries of confident rows are lost (and, in float16, competitor entries
    # that the mean scales into the subnormal range).
    assert sum(b.lost for b in report.bins if b.low >= 8) > 0
    assert report.worst and report.worst[0].lost
    worst = report.worst[0]
    assert worst.value == 0 and worst.reference < 0 and worst.entry == worst.label
    text = str(report)
    assert "lost" in text and "worst examples" in text


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16, torch.float16))
def test_check_cross_entropy_gradient_libsdca_keeps_entries(dtype: torch.dtype) -> None:
    z, y = confident_batch(dtype)
    report = L.check_cross_entropy_gradient(z, y, L.cross_entropy)
    assert (report.lost, report.wrong_sign, report.not_finite) == (0, 0, 0)
    # float32 work: within the documented 64 eps of the row's largest entry, here in ulps of
    # each entry; 16-bit outputs round the float32 work once.
    assert report.max_ulps <= (64 if dtype == torch.float32 else 1)
    # The reference itself: no error at all.
    exact = functools.partial(L.cross_entropy, precision="float64")
    assert L.check_cross_entropy_gradient(z, y, exact).max_ulps == 0


def test_check_cross_entropy_gradient_leaves_the_logits_alone() -> None:
    z, y = confident_batch(torch.float32)
    z = z.requires_grad_()
    before = z.detach().clone()
    with torch.no_grad():
        report = L.check_cross_entropy_gradient(z, y)
    assert z.grad is None and torch.equal(z.detach(), before) and report.examples == 64
    with torch.inference_mode():
        logits = before.clone()
        assert L.check_cross_entropy_gradient(logits, y).lost == report.lost


def test_check_cross_entropy_gradient_options_and_shapes() -> None:
    gen = torch.Generator().manual_seed(2)
    z = torch.randn(8, 5, 3, generator=gen)
    y = torch.randint(0, 5, (8, 3), generator=gen)
    y[0, 0] = 4
    w = torch.rand(5, generator=gen)
    options: dict[str, Any] = dict(weight=w, ignore_index=4, label_smoothing=0.1)
    report = L.check_cross_entropy_gradient(z, y, **options)
    ignored = int((y == 4).sum())
    assert report.ignored == ignored and report.examples == 24 - ignored
    assert report.lost == 0 and report.max_ulps < 64
    # The same loss passed in: the options describe it for the reference.
    loss = functools.partial(F.cross_entropy, **options)
    assert L.check_cross_entropy_gradient(z, y, loss, **options).max_ulps == report.max_ulps
    worst = L.check_cross_entropy_gradient(z, y, L.cross_entropy, worst=2).worst
    assert len(worst) <= 2 and all(len(row.index) == 2 for row in worst)
    # 1-D logits, per-example losses and sums.
    assert L.check_cross_entropy_gradient(z[0, :, 0], y[0, 0]).examples == 1
    per_example = functools.partial(F.cross_entropy, reduction="none")
    assert L.check_cross_entropy_gradient(z[:, :, 0], y[:, 1], per_example).reduction == "none"
    summed = functools.partial(F.cross_entropy, reduction="sum")
    assert (
        L.check_cross_entropy_gradient(z[:, :, 0], y[:, 1], summed, reduction="sum").max_ulps < 64
    )
    with pytest.warns(UserWarning, match="reduction='mean'"):
        L.check_cross_entropy_gradient(z[:, :, 0], y[:, 1], summed)


def test_check_cross_entropy_gradient_edge_cases() -> None:
    gen = torch.Generator().manual_seed(3)
    z = torch.randn(8, 6, generator=gen)
    y = torch.randint(0, 6, (8,), generator=gen)
    empty = L.check_cross_entropy_gradient(z[:0], y[:0])
    assert (empty.examples, empty.entries, empty.lost, empty.max_ulps) == (0, 0, 0, 0)
    assert L.check_cross_entropy_gradient(z, torch.full((8,), -100)).ignored == 8
    # Masked classes: an exact zero in both gradients.
    masked = z.clone()
    masked[:, 1] = -math.inf
    labels = torch.where(y == 1, 0, y)
    report = L.check_cross_entropy_gradient(masked, labels, L.cross_entropy)
    assert report.examples == 8 and report.lost == 0 and report.not_finite == 0
    # A NaN row: left out of the counts.
    nan = z.clone()
    nan[0, 0] = math.nan
    assert L.check_cross_entropy_gradient(nan, y).invalid == 1
    # Probability targets: the margin of the most probable class.
    p = torch.softmax(torch.randn(8, 6, generator=gen), 1)
    report = L.check_cross_entropy_gradient(z, p, label_smoothing=0.2)
    assert report.examples == 8 and report.lost == 0
    with pytest.raises(TypeError):
        L.check_cross_entropy_gradient(y, y)
    with pytest.raises(ValueError):
        L.check_cross_entropy_gradient(z, y, reduction="max")


def test_check_cross_entropy_gradient_chunks_match_one_pass(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    z, y = confident_batch(torch.float32)
    whole = L.check_cross_entropy_gradient(z, y)
    monkeypatch.setattr(C, "_CHUNK", 3000)  # three rows of 1000 classes per chunk
    assert L.check_cross_entropy_gradient(z, y) == whole


# --- check_loss ----------------------------------------------------------------------------


def test_check_loss_libsdca_cross_entropy_passes() -> None:
    report = L.check_loss(L.cross_entropy, dtypes=DTYPES, strict=True)
    assert report.passed and len(report.invariants) == 5 * len(DTYPES)
    for rows in report.confident_rows:
        assert rows.first_lost is None and rows.first_beyond is None
        assert rows.max_ulps <= C.CONFIDENT_ULPS
    assert "every invariant holds" in str(report)


@pytest.mark.parametrize("temperature", (1.0, 4.0))
def test_check_loss_libsdca_distillation_passes(temperature: float) -> None:
    loss = functools.partial(L.distillation_loss, temperature=temperature)
    L.check_loss(loss, kind="distillation", dtypes=DTYPES, strict=True)


@pytest.mark.parametrize(
    "loss",
    (
        L.multiclass_hinge_loss,
        functools.partial(L.topk_hinge_loss, k=2),
        functools.partial(L.topk_cross_entropy, k=3),
        L.CrossEntropyLoss(),
    ),
)
def test_check_loss_libsdca_label_losses_pass(loss: Callable[..., torch.Tensor]) -> None:
    L.check_loss(loss, kind="labels", strict=True)


def test_check_loss_pytorch_cross_entropy_loses_confident_rows() -> None:
    report = L.check_loss(F.cross_entropy)
    failed = {(i.name, i.dtype) for i in report.failures}
    for dtype in C.DTYPES:
        assert ("confident_rows", dtype) in failed
        assert ("shift", dtype) not in failed and ("extremes", dtype) not in failed
    rows = {r.dtype: r for r in report.confident_rows}
    # float32: 1 + 999 e^-m rounds to 1 from about m = 22.85 (as in the report), while
    # the exact value -999 e^-m underflows float32 from ln 999 + 150 ln 2 = 110.88.
    f32 = rows[torch.float32]
    assert f32.first_lost is not None and 22 < f32.first_lost < 24
    assert f32.underflow == pytest.approx(math.log(999) + 150 * math.log(2), abs=0.01)
    for r in rows.values():
        assert r.first_lost is not None and r.first_lost < r.underflow
        assert r.first_beyond is not None and r.first_beyond <= r.first_lost
    assert "lost from margin" in str(report)
    with pytest.raises(AssertionError, match="confident_rows"):
        L.check_loss(F.cross_entropy, dtypes=(torch.float32,), strict=True)


def test_check_loss_finds_broken_losses() -> None:
    def naive(z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:  # no max subtracted
        return (torch.log(torch.exp(z).sum(1)) - z.gather(1, y[:, None])[:, 0]).mean()

    report = L.check_loss(naive, dtypes=(torch.float32,))
    failed = {i.name for i in report.failures}
    assert {"shift", "extremes"} <= failed

    def kl(s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return F.kl_div(F.log_softmax(s, 1), F.softmax(t, 1), reduction="batchmean")

    report = L.check_loss(kl, kind="distillation", dtypes=(torch.float32,))
    assert {"identical", "single_finite"} <= {i.name for i in report.failures}

    def float32_only(z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        if z.dtype != torch.float32:
            raise TypeError("float32 only")
        return L.cross_entropy(z, y)

    report = L.check_loss(float32_only, dtypes=(torch.float32, torch.float16))
    assert all(i.passed == (i.dtype == torch.float32) for i in report.invariants)
    assert "raised TypeError: float32 only" in str(report)
    with pytest.raises(ValueError, match="kind"):
        L.check_loss(L.cross_entropy, kind="hinge")


# --- CUDA ----------------------------------------------------------------------------------


@pytest.mark.cuda
@CUDA
def test_check_loss_cuda() -> None:
    L.check_loss(L.cross_entropy, device="cuda", dtypes=DTYPES, strict=True)
    L.check_loss(L.distillation_loss, kind="distillation", device="cuda", strict=True)
    report = L.check_loss(F.cross_entropy, device="cuda", dtypes=(torch.float32,))
    assert not report.passed and report.confident_rows[0].first_lost is not None


@pytest.mark.cuda
@CUDA
@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16, torch.float16))
def test_check_cross_entropy_gradient_cuda(dtype: torch.dtype) -> None:
    z, y = confident_batch(dtype, "cuda")
    assert L.check_cross_entropy_gradient(z, y).lost > 0
    report = L.check_cross_entropy_gradient(z, y, L.cross_entropy)
    assert (report.lost, report.wrong_sign, report.not_finite) == (0, 0, 0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cpu = L.check_cross_entropy_gradient(z.cpu(), y.cpu(), L.cross_entropy)
    assert report.examples == cpu.examples


# --- regressions ---------------------------------------------------------------------------


class _FlipConfident(torch.autograd.Function):
    """libsdca's cross-entropy with the gradient's sign flipped on rows that span 23.5 or
    more: on float16 confident rows, a subnormal entry of the wrong sign."""

    @staticmethod
    def forward(ctx: Any, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        with torch.enable_grad():
            x = z.detach().requires_grad_()
            out = L.cross_entropy(x, y)
            (g,) = torch.autograd.grad(out, x)
        flip = (z.amax(1) - z.amin(1)) >= 23.5
        ctx.save_for_backward(torch.where(flip[:, None], -g, g))
        return out.detach()

    @staticmethod
    def backward(ctx: Any, *grads: torch.Tensor) -> tuple[torch.Tensor, None]:
        (g,) = ctx.saved_tensors
        return g * grads[0], None


def test_confident_rows_wrong_sign_in_the_subnormal_range() -> None:
    # The product of two subnormal entries of opposite signs rounds to -0.0, so the sign
    # must be compared, not the product.
    report = L.check_loss(_FlipConfident.apply, dtypes=(torch.float16,))
    rows = report.confident_rows[0]
    assert rows.first_lost is not None and 23.5 <= rows.first_lost < rows.underflow
    assert "confident_rows" in {i.name for i in report.failures}


class _ReuseInput(torch.autograd.Function):
    """libsdca's cross-entropy whose backward writes the gradient into its input's buffer."""

    @staticmethod
    def forward(ctx: Any, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        with torch.enable_grad():
            x = z.detach().requires_grad_()
            out = L.cross_entropy(x, y)
            (g,) = torch.autograd.grad(out, x)
        ctx.save_for_backward(z, g)
        return out.detach()

    @staticmethod
    def backward(ctx: Any, *grads: torch.Tensor) -> tuple[torch.Tensor, None]:
        z, g = ctx.saved_tensors
        return z.detach().copy_(g * grads[0]), None


def _scale_in_place(z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        z.mul_(0.5)
    return L.cross_entropy(z, y)


def test_check_cross_entropy_gradient_gives_the_loss_a_private_copy() -> None:
    z, y = confident_batch(torch.float32)
    before = z.clone()
    clean = L.check_cross_entropy_gradient(before.clone(), y, L.cross_entropy)
    # A backward that reuses its input buffer: the logits stay, the result is libsdca's.
    assert L.check_cross_entropy_gradient(z, y, _ReuseInput.apply) == clean
    assert torch.equal(z, before)
    # A loss that scales its input in place: the logits and the reference stay.
    report = L.check_cross_entropy_gradient(z, y, _scale_in_place, worst=64)
    assert torch.equal(z, before)
    x = before.clone().requires_grad_()
    (r,) = torch.autograd.grad(L.cross_entropy(x, y, precision="float64"), x)
    for row in report.worst:
        assert row.reference == r[row.index[0], row.entry].item()
    # check_loss: the canonical inputs of later calls stay intact too.
    assert L.check_loss(_scale_in_place, dtypes=(torch.float32,)).failures
    L.check_loss(_ReuseInput.apply, dtypes=(torch.float32,), strict=True)


def test_check_cross_entropy_gradient_temporaries_stay_within_the_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from torch.utils._python_dispatch import TorchDispatchMode

    class Largest(TorchDispatchMode):
        """The largest float64 or int64 tensor an operation returns (the comparison's
        temporaries; the losses return the logits' float32)."""

        def __init__(self) -> None:
            super().__init__()
            self.numel = 0

        def __torch_dispatch__(
            self, func: Any, types: Any, args: Any = (), kwargs: Any = None
        ) -> Any:
            out = func(*args, **(kwargs or {}))
            for t in out if isinstance(out, tuple | list) else (out,):
                if isinstance(t, torch.Tensor) and t.dtype in (torch.float64, torch.int64):
                    self.numel = max(self.numel, t.numel())
            return out

    monkeypatch.setattr(C, "_CHUNK", 3000)
    z, y = confident_batch(torch.float32)
    with Largest() as mode:
        L.check_cross_entropy_gradient(z, y, L.cross_entropy)
    assert 0 < mode.numel <= 3000


def test_worst_examples_rank_flagged_examples_by_their_error() -> None:
    # Four rows, each with one entry lost, at 1, 2, 3 and 4 ulps (float16 subnormals).
    eta = torch.finfo(torch.float16).tiny * torch.finfo(torch.float16).eps
    r = torch.zeros(4, 3, dtype=torch.float16)
    for i in range(4):
        r[i, 0] = -(i + 1) * eta
        r[i, 1] = (i + 1) * eta
    g = r.clone()
    g[:, 0] = 0
    z = torch.zeros(4, 3, dtype=torch.float16)
    y = torch.zeros(4, dtype=torch.long)
    report = C._compare(z, g, r, y, -100, "sum", 1.0, 1, C.MARGINS)
    assert report.max_ulps == 4 and report.lost == 4
    assert report.worst[0].index == (3,) and report.worst[0].max_ulps == 4
