"""explain_backend takes the loss itself with the call's arguments, and says so for a wrapper.

JAX; the PyTorch counterpart is test_explain_backend_usage_torch.py (one framework per file, so
that --group selects it).
"""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import libsdca.jax as L
import numpy as np
import pytest


def _inputs() -> tuple[jax.Array, jax.Array]:
    z = jnp.asarray(np.random.default_rng(0).standard_normal((4, 5)), jnp.float32)
    return z, jnp.arange(4)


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
