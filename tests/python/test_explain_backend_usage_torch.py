"""explain_backend takes the loss itself with the call's arguments, and says so for a wrapper.

PyTorch; the JAX counterpart is test_explain_backend_usage_jax.py (one framework per file, so
that --group selects it).
"""

from __future__ import annotations

import functools

import libsdca.torch as L
import pytest
import torch


def _inputs() -> tuple[torch.Tensor, torch.Tensor]:
    return torch.randn(4, 5), torch.arange(4)


def test_options_as_keywords() -> None:
    z, y = _inputs()
    backend, reason = L.explain_backend(L.topk_hinge_loss, z, y, k=2)
    assert backend in ("kernel", "composed") and reason
    assert L.explain_backend(L.cross_entropy, z, y, reduction="sum")[0] in ("kernel", "composed")


@pytest.mark.parametrize("wrap", ["lambda", "partial"])
def test_wrapper_is_named_in_the_error(wrap: str) -> None:
    z, y = _inputs()
    if wrap == "lambda":
        loss = lambda z, y: L.cross_entropy(z, y, reduction="sum")  # noqa: E731
    else:
        loss = functools.partial(L.cross_entropy, reduction="sum")
    with pytest.raises(TypeError, match=r"pass the loss itself.*not a wrapper"):
        L.explain_backend(loss, z, y)


def test_torch_module_is_accepted() -> None:
    z, y = _inputs()
    backend, _ = L.explain_backend(L.TopKHingeLoss(k=2), z, y)
    assert backend in ("kernel", "composed")
