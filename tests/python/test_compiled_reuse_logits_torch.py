"""reuse_logits inside torch.compile: a compiled backward that computes the gradient from the
saved logits (CUDA; 16-bit logits on the CPU) writes it over them where Inductor finds that
nothing else can read them: logits that AOTAutograd donates to the backward (not an input or
output of the forward) and that no other operation reads. Returned logits, a second reader,
a saved view, retained graphs and other compilers keep a separate gradient. The gradients
equal those of reuse_logits=False bit for bit."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import libsdca.torch as L
import pytest
import torch
from libsdca import _torch_ops

if not hasattr(torch, "compile") or _torch_ops.cpu_kernels() is not None:
    pytest.skip("requires torch.compile and libsdca's CPU kernels", allow_module_level=True)

REUSE = _torch_ops._lowering()  # False where this PyTorch donates no backward buffers
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
# The backends whose compiled backward computes the gradient from the saved logits.
SETUPS = [
    ("cpu", torch.bfloat16),
    ("cpu", torch.float16),
    pytest.param("cuda", torch.float32, marks=CUDA),
    pytest.param("cuda", torch.bfloat16, marks=CUDA),
]
N, D, C = 16, 8, 50


@pytest.fixture(autouse=True)
def _fresh_dynamo():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def _data(device: str, dtype: torch.dtype, n: int = N) -> tuple[torch.Tensor, ...]:
    g = torch.Generator().manual_seed(n)
    x = torch.randn(n, D, generator=g).to(device, dtype)
    y = torch.randint(0, C, (n,), generator=g).to(device)
    y[1] = -100  # an ignored row
    w = torch.randn(D, C, generator=g).to(device, dtype)
    b = torch.randn(C, generator=g).to(device, dtype)
    return x, y, w, b


def _loss(case: str, label_smoothing: float = 0.1) -> Callable[..., Any]:
    def ce(z: torch.Tensor, y: torch.Tensor, **options: Any) -> torch.Tensor:
        return L.cross_entropy(z, y, label_smoothing=label_smoothing, **options)

    def step(
        x: torch.Tensor,
        y: torch.Tensor,
        w: torch.Tensor,
        b: torch.Tensor,
        reuse_logits: bool = True,
    ):  # noqa: ANN202
        z = x @ w
        if case == "bias":
            z = z + b
        if case == "sequence":  # (B, T, V) logits flattened by the loss
            z = z.reshape(2, -1, C)
            return L.cross_entropy(z.transpose(1, 2), y.reshape(2, -1), reuse_logits=reuse_logits)
        if case == "topk":
            return L.topk_hinge_loss(z, y.clamp(min=0), k=3, reuse_logits=reuse_logits)
        if case == "sum":
            return 0.25 * L.cross_entropy(z, y, reduction="sum", reuse_logits=reuse_logits)
        if case == "none":
            return L.cross_entropy(z, y, reduction="none", reuse_logits=reuse_logits).square().sum()
        loss = ce(z, y, reuse_logits=reuse_logits)
        if case == "returned":
            return loss, z
        if case == "second":
            return loss + ce(z, y.flip(0), reuse_logits=reuse_logits)
        if case == "slice":
            return loss + z[:, :5].float().square().mean()
        if case == "probabilities":  # b: class probabilities
            return loss + L.cross_entropy(z, b, reuse_logits=reuse_logits)
        return loss

    return step


def _run(
    case: str,
    device: str,
    dtype: torch.dtype,
    reuse_logits: bool,
    sizes: tuple[int, ...] = (N,),
    retain: bool = False,
    **options: Any,
) -> list[tuple[list[torch.Tensor], bool]]:
    """Per batch size: the gradients (and returned tensors) and whether a backward wrote the
    gradient over the logits (the in-place kernel libsdca::loss_ ran)."""
    torch._dynamo.reset()
    step = torch.compile(_loss(case), fullgraph=True, **options)
    out = []
    for n in sizes:
        x, y, w, b = _data(device, dtype, n)
        if case == "probabilities":
            b = torch.softmax(torch.randn(n, C, generator=torch.Generator().manual_seed(n)), -1)
            b = b.to(device, dtype)
        w.requires_grad_()
        b.requires_grad_()
        result = step(x, y, w, b, reuse_logits=reuse_logits)
        loss, *rest = result if isinstance(result, tuple) else (result,)
        with torch.profiler.profile() as profile:
            loss.backward(retain_graph=retain)
            if retain:
                loss.backward()
        names = {event.key for event in profile.key_averages()}
        tensors = [w.grad, b.grad, *rest]
        out.append(
            ([t.detach().clone() for t in tensors if t is not None], "libsdca::loss_" in names)
        )
    return out


def _same(a: list[torch.Tensor], b: list[torch.Tensor]) -> None:
    assert len(a) == len(b)
    for p, q in zip(a, b, strict=True):
        assert torch.equal(p, q)


@pytest.mark.parametrize("case", ["plain", "bias", "sequence", "sum", "none", "topk"])
@pytest.mark.parametrize(("device", "dtype"), SETUPS)
def test_dead_logits_take_the_gradient(case: str, device: str, dtype: torch.dtype) -> None:
    ((reused, overwritten),) = _run(case, device, dtype, True)
    ((separate, kept),) = _run(case, device, dtype, False)
    _same(reused, separate)
    assert overwritten is REUSE
    assert not kept


@pytest.mark.parametrize("case", ["returned", "second", "slice", "probabilities"])
@pytest.mark.parametrize(("device", "dtype"), SETUPS)
def test_live_logits_keep_their_values(case: str, device: str, dtype: torch.dtype) -> None:
    """Returned logits, a second loss, a saved view and a target that needs a gradient: the
    gradient and the returned logits equal those of reuse_logits=False."""
    ((reused, overwritten),) = _run(case, device, dtype, True)
    ((separate, _),) = _run(case, device, dtype, False)
    _same(reused, separate)
    assert not overwritten


@pytest.mark.parametrize(("device", "dtype"), SETUPS)
@pytest.mark.parametrize("options", [{"dynamic": True}, {}], ids=["dynamic", "recompiled"])
def test_symbolic_batch_sizes(device: str, dtype: torch.dtype, options: dict) -> None:
    sizes = (N, 12, 10)  # recompilations with a symbolic batch size
    reused = _run("plain", device, dtype, True, sizes, **options)
    separate = _run("plain", device, dtype, False, sizes, **options)
    for (a, overwritten), (b, _) in zip(reused, separate, strict=True):
        _same(a, b)
        assert overwritten is REUSE


@pytest.mark.parametrize(("device", "dtype"), SETUPS)
def test_retained_graph(device: str, dtype: torch.dtype) -> None:
    """retain_graph=True keeps the logits for a second backward, which may then reuse them."""
    ((reused, _),) = _run("plain", device, dtype, True, retain=True)
    ((separate, _),) = _run("plain", device, dtype, False, retain=True)
    _same(reused, separate)


@pytest.mark.parametrize(("device", "dtype"), SETUPS)
def test_other_compilers_keep_a_new_gradient(device: str, dtype: torch.dtype) -> None:
    ((reused, overwritten),) = _run("plain", device, dtype, True, backend="aot_eager")
    ((separate, _),) = _run("plain", device, dtype, False, backend="aot_eager")
    _same(reused, separate)
    assert not overwritten


@pytest.mark.skipif(not REUSE, reason="this PyTorch donates no backward buffers")
@pytest.mark.parametrize(("case", "overwrite"), [("plain", True), ("returned", False)])
def test_generated_backward(case: str, overwrite: bool) -> None:
    """Inductor's backward passes the saved logits to libsdca::gradient with overwrite set
    exactly where nothing else reads them."""
    from torch._inductor.utils import run_and_get_code

    x, y, w, b = _data("cpu", torch.bfloat16)
    w.requires_grad_()
    step = torch.compile(_loss(case), fullgraph=True)

    def train() -> None:
        result = step(x, y, w, b)
        (result[0] if isinstance(result, tuple) else result).backward()

    _, code = run_and_get_code(train)
    calls = [line for text in code for line in text.splitlines() if "libsdca.gradient" in line]
    calls = [line for line in calls if "(" in line and "=" in line]
    assert calls, code
    assert all(line.rstrip().endswith(f"{overwrite})") for line in calls), calls


def test_eager_backward_does_not_use_the_compiled_operator() -> None:
    x, y, w, b = _data("cpu", torch.bfloat16)
    w.requires_grad_()
    with torch.profiler.profile() as profile:
        L.cross_entropy(x @ w, y).backward()
    assert not any("libsdca::gradient" in e.key for e in profile.key_averages())


@CUDA
@pytest.mark.skipif(not REUSE, reason="this PyTorch donates no backward buffers")
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_cuda_peak_memory(dtype: torch.dtype) -> None:
    """A compiled head without a bias: the backward holds one logits-sized buffer less (less
    the matrix product's workspace, about 9 MB, which both peaks include)."""
    n, d, c = 8192, 64, 16384
    x = torch.randn(n, d, device="cuda", dtype=dtype)
    y = torch.randint(0, c, (n,), device="cuda")
    w = (torch.randn(d, c, device="cuda", dtype=dtype) / 8).requires_grad_()

    def peak(reuse_logits: bool) -> int:
        torch._dynamo.reset()
        step = torch.compile(
            lambda x, y, w: L.cross_entropy(x @ w, y, reuse_logits=reuse_logits), fullgraph=True
        )
        for _ in range(2):
            w.grad = None
            step(x, y, w).backward()
        w.grad = None
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        step(x, y, w).backward()
        torch.cuda.synchronize()
        return torch.cuda.max_memory_allocated() - base

    logits = n * c * torch.finfo(dtype).bits // 8
    assert peak(False) - peak(True) >= 0.9 * logits


@CUDA
@pytest.mark.parametrize("case", ["plain", "bias"])
def test_cuda_graphs(case: str) -> None:
    """mode="reduce-overhead" (CUDA graph trees replay the backward on fixed buffers): every
    step's gradients equal those of reuse_logits=False. Without label smoothing: its cached
    device scalar is allocated in the graph pool on first use under a graph tree's stream."""

    def steps(reuse_logits: bool) -> list[list[torch.Tensor]]:
        torch._dynamo.reset()
        step = torch.compile(_loss(case, 0.0), fullgraph=True, mode="reduce-overhead")
        out = []
        for n in range(4):
            x, y, w, b = _data("cuda", torch.bfloat16)
            x = x + n  # a new input each step, in the same buffers
            w.requires_grad_()
            b.requires_grad_()
            step(x, y, w, b, reuse_logits=reuse_logits).backward()
            out.append([g.clone() for g in (w.grad, b.grad) if g is not None])
        return out

    for reused, separate in zip(steps(True), steps(False), strict=True):
        _same(reused, separate)
