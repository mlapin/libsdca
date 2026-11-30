"""The network of the compiled-training benchmark: a two-layer MLP with a large softmax head.

    logits = gelu_tanh(x @ w1 + b1) @ w2 [+ b2]

The same network in PyTorch and JAX, and the two cross-entropies each framework compiles it
with: the framework's own (`F.cross_entropy`, Optax's
`softmax_cross_entropy_with_integer_labels`) and libsdca's (`libsdca.torch.cross_entropy`,
`libsdca.jax.cross_entropy`). Mean reduction in all four.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from typing import Any

LOSSES = ("framework", "libsdca")


def torch_logits(x: Any, *weights: Any) -> Any:
    """PyTorch: weights = (w1, b1, w2) or (w1, b1, w2, b2)."""
    w1, b1, w2, *b2 = weights
    import torch.nn.functional as F

    h = F.gelu(x @ w1 + b1, approximate="tanh")
    z = h @ w2
    return z + b2[0] if b2 else z


def jax_logits(x: Any, params: Any) -> Any:
    """JAX: params = (w1, b1, w2) or (w1, b1, w2, b2)."""
    import jax

    h = jax.nn.gelu(x @ params[0] + params[1], approximate=True)
    z = h @ params[2]
    return z + params[3] if len(params) == 4 else z


def torch_cross_entropy(loss: str) -> Callable:
    import libsdca.torch as L
    import torch.nn.functional as F

    return {"framework": F.cross_entropy, "libsdca": L.cross_entropy}[loss]


def jax_cross_entropy(loss: str) -> Callable:
    import libsdca.jax as L

    def optax_ce(z: Any, y: Any) -> Any:
        optax = importlib.import_module("optax")
        return optax.softmax_cross_entropy_with_integer_labels(z, y).mean()

    return {"framework": optax_ce, "libsdca": L.cross_entropy}[loss]
