"""A small network trained with the network and libsdca's cross-entropy in one
torch.compile(fullgraph=True): it trains as in eager mode and as compiled F.cross_entropy,
through a smaller last batch (a recompilation with symbolic sizes) and with dynamic=True, and
the compiled network keeps the target gradient of a confident row with many classes.

Dynamo keeps a parameter's shape static, so a head's class count stays a constant there; a
class count taken from an input (candidate classes sampled per batch) becomes symbolic on a
recompilation, the case libsdca 0.4.0 failed under fullgraph=True."""

from __future__ import annotations

import math
from collections.abc import Callable

import libsdca.torch as L
import numpy as np
import pytest
import torch
import torch.nn.functional as F

DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    ),
]
FEATURES, HIDDEN, CLASSES = 12, 32, 7


@pytest.fixture(autouse=True)
def _fresh_dynamo():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


def _batches(device: str) -> list[tuple[torch.Tensor, torch.Tensor]]:
    g = torch.Generator().manual_seed(1)
    out = []
    for n in (16, 16, 16, 5):  # the last batch is smaller: a recompilation
        x = torch.randn(n, FEATURES, generator=g)
        y = torch.randint(0, CLASSES, (n,), generator=g)
        out.append((x.to(device), y.to(device)))
    return out


def _train(
    loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    device: str,
    compile_options: dict | None,
    epochs: int = 3,
) -> tuple[list[float], list[torch.Tensor]]:
    torch.manual_seed(0)
    net = torch.nn.Sequential(
        torch.nn.Linear(FEATURES, HIDDEN), torch.nn.GELU(), torch.nn.Linear(HIDDEN, CLASSES)
    ).to(device)

    def step(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return loss(net(x), y)

    if compile_options is not None:
        step = torch.compile(step, fullgraph=True, **compile_options)
    optimizer = torch.optim.SGD(net.parameters(), lr=0.5)
    losses = []
    for _ in range(epochs):
        for x, y in _batches(device):
            optimizer.zero_grad(set_to_none=True)
            value = step(x, y)
            value.backward()
            optimizer.step()
            losses.append(value.item())
    return losses, [p.detach().cpu() for p in net.parameters()]


def _close(a: tuple, b: tuple) -> None:
    np.testing.assert_allclose(a[0], b[0], rtol=1e-5, atol=1e-6)
    for p, q in zip(a[1], b[1], strict=True):
        torch.testing.assert_close(p, q, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "options",
    [{}, {"dynamic": True}, {"backend": "aot_eager"}],
    ids=["inductor", "inductor-dynamic", "aot_eager"],
)
def test_a_compiled_network_trains_with_libsdca_cross_entropy(device: str, options: dict):
    compiled = _train(L.cross_entropy, device, options)
    torch._dynamo.reset()
    eager = _train(L.cross_entropy, device, None)
    torch._dynamo.reset()
    reference = _train(F.cross_entropy, device, options)
    _close(compiled, eager)
    _close(compiled, reference)
    losses = compiled[0]
    assert all(math.isfinite(v) for v in losses)
    assert sum(losses[-4:]) < sum(losses[:4])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dynamic", [None, True])
def test_a_compiled_network_trains_on_a_varying_class_count(device: str, dynamic: bool | None):
    # Candidate classes per batch (sampled softmax): the logits' class count is an input's.
    def train(loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]) -> tuple:
        torch.manual_seed(0)
        body = torch.nn.Sequential(torch.nn.Linear(FEATURES, HIDDEN), torch.nn.GELU()).to(device)
        table = torch.nn.Embedding(50, HIDDEN).to(device)
        params = [*body.parameters(), *table.parameters()]

        @torch.compile(fullgraph=True, dynamic=dynamic)
        def step(x: torch.Tensor, candidates: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            return loss(body(x) @ table(candidates).T, y)

        optimizer = torch.optim.SGD(params, lr=0.5)
        g = torch.Generator().manual_seed(2)
        losses = []
        for classes in (7, 7, 5, 9, 5):
            x = torch.randn(16, FEATURES, generator=g).to(device)
            candidates = torch.randperm(50, generator=g)[:classes].to(device)
            y = torch.randint(0, classes, (16,), generator=g).to(device)
            optimizer.zero_grad(set_to_none=True)
            value = step(x, candidates, y)
            value.backward()
            optimizer.step()
            losses.append(value.item())
        return losses, [p.detach().cpu() for p in params]

    compiled = train(L.cross_entropy)
    torch._dynamo.reset()
    _close(compiled, train(F.cross_entropy))


@pytest.mark.parametrize("device", DEVICES)
def test_a_compiled_network_keeps_the_target_gradient_of_a_confident_row(device: str):
    # One row of 1000 classes, the label ahead of 999 competitors by 106 (float32): each
    # competitor's exp(-106) is below the smallest subnormal, their sum and the target gradient
    # are not. The head's bias gradient is the logits' gradient.
    classes, margin = 1000, 106.0
    head = torch.nn.Linear(4, classes).to(device)
    with torch.no_grad():
        head.weight.zero_()
        head.bias.fill_(-margin)
        head.bias[0] = 0.0
    x = torch.ones(1, 4, device=device)
    y = torch.zeros(1, dtype=torch.long, device=device)
    step = torch.compile(lambda x, y: L.cross_entropy(head(x), y, reduction="sum"), fullgraph=True)
    step(x, y).backward()
    tail = (classes - 1) * math.exp(-margin)
    exact = np.float32(-tail / (1 + tail))  # -9.21e-44, correctly rounded to float32
    assert exact != 0
    assert head.bias.grad is not None
    assert head.bias.grad[0].item() == exact
