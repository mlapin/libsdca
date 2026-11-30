"""torch.compile(fullgraph=True) under dynamic shapes, for every libsdca.torch loss.

A compiled training loop recompiles with symbolic sizes when an input shape changes (a smaller
last batch, another sequence length), and dynamic=True traces symbolic sizes from the start.
The kernel choice of a call must then not need the sizes as Python constants: a probe marked
torch.compiler.assume_constant_result that received the row or class count failed under
fullgraph with "assume_constant_result argument conversion failed" (libsdca 0.4.0).
"""

from __future__ import annotations

from collections.abc import Callable

import libsdca.torch as L
import pytest
import torch

DEVICES = [
    "cpu",
    pytest.param(
        "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
    ),
]


def labels(z: torch.Tensor) -> torch.Tensor:
    return torch.arange(z.shape[0], device=z.device) % z.shape[1]


def mask(z: torch.Tensor) -> torch.Tensor:
    m = torch.zeros(z.shape, dtype=torch.bool, device=z.device)
    m[torch.arange(z.shape[0]), labels(z)] = True
    return m


def teacher(z: torch.Tensor) -> torch.Tensor:
    return (z.detach() * 0.5).flip(1)


# name -> (loss(z, target), target(z))
LOSSES: dict[str, tuple[Callable[..., torch.Tensor], Callable[[torch.Tensor], torch.Tensor]]] = {
    "cross_entropy": (lambda z, t: L.cross_entropy(z, t), labels),
    "cross_entropy_probabilities": (
        lambda z, t: L.cross_entropy(z, t, label_smoothing=0.1),
        lambda z: torch.softmax(teacher(z), dim=1),
    ),
    "multiclass_hinge_loss": (lambda z, t: L.multiclass_hinge_loss(z, t, gamma=0.5), labels),
    "topk_cross_entropy": (lambda z, t: L.topk_cross_entropy(z, t, k=2), labels),
    "topk_hinge_loss": (lambda z, t: L.topk_hinge_loss(z, t, k=2), labels),
    "proximal_cross_entropy": (lambda z, t: L.proximal_cross_entropy(z, t, gamma=0.5), labels),
    "multilabel_cross_entropy": (lambda z, t: L.multilabel_cross_entropy(z, t), mask),
    "multilabel_hinge_loss": (lambda z, t: L.multilabel_hinge_loss(z, t), mask),
    "distillation_loss": (lambda z, t: L.distillation_loss(z, t, temperature=2.0), teacher),
    "proximal_distillation_loss": (
        lambda z, t: L.proximal_distillation_loss(z, t, gamma=0.5),
        teacher,
    ),
}

# Shapes in call order: the second differs in rows (a smaller last batch), the third in classes.
SHAPES = [(16, 7), (5, 7), (5, 1000)]


def value_and_grad(fn: Callable[..., torch.Tensor], z: torch.Tensor, t: torch.Tensor):
    leaf = z.detach().clone().requires_grad_()
    value = fn(leaf, t)
    return value.detach(), torch.autograd.grad(value, leaf)[0]


@pytest.fixture(autouse=True)
def _fresh_dynamo():
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("dynamic", [None, True], ids=["recompile", "dynamic"])
@pytest.mark.parametrize("name", list(LOSSES))
def test_fullgraph_with_dynamic_shapes(name: str, dynamic: bool | None, device: str) -> None:
    loss, target = LOSSES[name]
    compiled = torch.compile(loss, fullgraph=True, dynamic=dynamic, backend="aot_eager")
    gen = torch.Generator().manual_seed(2026)
    for shape in SHAPES:
        z = (3 * torch.randn(shape, generator=gen)).to(device)
        t = target(z)
        expected, expected_grad = value_and_grad(loss, z, t)
        value, grad = value_and_grad(compiled, z, t)
        torch.testing.assert_close(value, expected, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(grad, expected_grad, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("loss", [L.topk_cross_entropy, L.topk_hinge_loss], ids=["ce", "hinge"])
def test_fullgraph_dynamic_k_from_the_shape(loss: Callable[..., torch.Tensor], device: str) -> None:
    """k derived from a symbolic class count is symbolic too; the kernel probe must not get it."""

    def fn(z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return loss(z, t, k=z.shape[1] - 1)

    compiled = torch.compile(fn, fullgraph=True, dynamic=True, backend="aot_eager")
    gen = torch.Generator().manual_seed(2026)
    for shape in [(3, 7), (5, 9)]:
        z = (3 * torch.randn(shape, generator=gen)).to(device)
        t = labels(z)
        expected, expected_grad = value_and_grad(fn, z, t)
        value, grad = value_and_grad(compiled, z, t)
        torch.testing.assert_close(value, expected, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(grad, expected_grad, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("device", DEVICES)
def test_fullgraph_inductor_dynamic_cross_entropy(device: str) -> None:
    """The default backend (Inductor), as users call it, on the release's headline loss."""
    compiled = torch.compile(L.cross_entropy, fullgraph=True, dynamic=True)
    for rows in (8, 3):
        z = torch.randn(rows, 1000, device=device)
        t = labels(z)
        expected, expected_grad = value_and_grad(L.cross_entropy, z, t)
        value, grad = value_and_grad(compiled, z, t)
        torch.testing.assert_close(value, expected, rtol=1e-6, atol=1e-7)
        torch.testing.assert_close(grad, expected_grad, rtol=1e-6, atol=1e-7)


@pytest.mark.parametrize("device", DEVICES)
def test_fullgraph_dynamic_linear_cross_entropy(device: str) -> None:
    hidden_size, vocab = 16, 67
    weight = torch.randn(vocab, hidden_size, device=device)

    def loss(h: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return L.linear_cross_entropy(h, weight, t)

    compiled = torch.compile(loss, fullgraph=True, dynamic=True, backend="aot_eager")
    for rows in (12, 5):
        h = torch.randn(rows, hidden_size, device=device)
        t = torch.arange(rows, device=device) % vocab
        expected, expected_grad = value_and_grad(loss, h, t)
        value, grad = value_and_grad(compiled, h, t)
        torch.testing.assert_close(value, expected, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(grad, expected_grad, rtol=1e-5, atol=1e-6)


MODULES = {
    "CrossEntropyLoss": (lambda: L.CrossEntropyLoss(label_smoothing=0.1), labels),
    "CrossEntropyLoss_weight": (lambda: L.CrossEntropyLoss(weight=torch.ones(7)), labels),
    "TopKCrossEntropyLoss": (lambda: L.TopKCrossEntropyLoss(k=2), labels),
    "MulticlassHingeLoss": (lambda: L.MulticlassHingeLoss(gamma=0.5), labels),
    "TopKHingeLoss": (lambda: L.TopKHingeLoss(k=2), labels),
    "ProximalCrossEntropyLoss": (lambda: L.ProximalCrossEntropyLoss(gamma=0.5), labels),
    "MultilabelCrossEntropyLoss": (L.MultilabelCrossEntropyLoss, mask),
    "MultilabelHingeLoss": (L.MultilabelHingeLoss, mask),
    "DistillationLoss": (lambda: L.DistillationLoss(temperature=2.0), teacher),
    "ProximalDistillationLoss": (lambda: L.ProximalDistillationLoss(gamma=0.5), teacher),
}


@pytest.mark.filterwarnings("error")
@pytest.mark.parametrize("name", list(MODULES))
def test_module_compiles_without_warnings(name: str) -> None:
    """A loss module's forward traces without a Dynamo warning (a functools.cache in forward
    warned "Dynamo detected a call to a functools.lru_cache-wrapped function")."""
    make, target = MODULES[name]
    module = make()
    compiled = torch.compile(module, fullgraph=True, backend="aot_eager")
    z = 3 * torch.randn(16, 7, generator=torch.Generator().manual_seed(2026))
    t = target(z)
    expected, expected_grad = value_and_grad(module, z, t)
    value, grad = value_and_grad(compiled, z, t)
    torch.testing.assert_close(value, expected, rtol=1e-6, atol=1e-7)
    torch.testing.assert_close(grad, expected_grad, rtol=1e-6, atol=1e-7)
