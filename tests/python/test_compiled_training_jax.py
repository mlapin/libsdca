"""A small network trained with one jax.jit training step (network, libsdca's cross-entropy,
gradient and update): it trains as without jit and as Optax's cross-entropy, through a smaller
last batch (a retrace), and the jitted gradient keeps the target gradient of a confident row
with many classes."""

from __future__ import annotations

import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import libsdca.jax as L
import numpy as np
import pytest

optax = pytest.importorskip("optax")

FEATURES, HIDDEN, CLASSES = 12, 32, 7


def _params() -> dict[str, jax.Array]:
    rng = np.random.default_rng(0)
    return {
        "w1": jnp.asarray(rng.normal(0, FEATURES**-0.5, (FEATURES, HIDDEN)), jnp.float32),
        "b1": jnp.zeros(HIDDEN, jnp.float32),
        "w2": jnp.asarray(rng.normal(0, HIDDEN**-0.5, (HIDDEN, CLASSES)), jnp.float32),
        "b2": jnp.zeros(CLASSES, jnp.float32),
    }


def _batches() -> list[tuple[jax.Array, jax.Array]]:
    rng = np.random.default_rng(1)
    return [
        (
            jnp.asarray(rng.normal(size=(n, FEATURES)), jnp.float32),
            jnp.asarray(rng.integers(0, CLASSES, n), jnp.int32),
        )
        for n in (16, 16, 16, 5)  # the last batch is smaller: a retrace
    ]


def _libsdca(logits: jax.Array, y: jax.Array) -> jax.Array:
    return L.cross_entropy(logits, y)


def _optax(logits: jax.Array, y: jax.Array) -> jax.Array:
    return optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()


def _train(loss: Callable, jit: bool, epochs: int = 3) -> tuple[list[float], dict]:
    def objective(p: dict, x: jax.Array, y: jax.Array) -> jax.Array:
        h = jax.nn.gelu(x @ p["w1"] + p["b1"])
        return loss(h @ p["w2"] + p["b2"], y)

    def step(p: dict, x: jax.Array, y: jax.Array) -> tuple[jax.Array, dict]:
        value, grad = jax.value_and_grad(objective)(p, x, y)
        return value, jax.tree.map(lambda a, g: a - 0.5 * g, p, grad)

    if jit:
        step = jax.jit(step)
    params, losses = _params(), []
    for _ in range(epochs):
        for x, y in _batches():
            value, params = step(params, x, y)
            losses.append(float(value))
    return losses, params


def _close(a: tuple, b: tuple) -> None:
    np.testing.assert_allclose(a[0], b[0], rtol=1e-5, atol=1e-6)
    for k in a[1]:
        np.testing.assert_allclose(a[1][k], b[1][k], rtol=1e-5, atol=1e-5)


def test_a_jitted_training_step_trains_with_libsdca_cross_entropy():
    jitted = _train(_libsdca, jit=True)
    _close(jitted, _train(_libsdca, jit=False))
    _close(jitted, _train(_optax, jit=True))
    losses = jitted[0]
    assert all(math.isfinite(v) for v in losses)
    assert sum(losses[-4:]) < sum(losses[:4])


def test_a_jitted_gradient_keeps_the_target_gradient_of_a_confident_row():
    classes, margin = 1000, 106.0
    bias = jnp.full(classes, -margin, jnp.float32).at[0].set(0.0)
    x, y = jnp.ones((1, 4), jnp.float32), jnp.zeros(1, jnp.int32)
    w = jnp.zeros((4, classes), jnp.float32)

    @jax.jit
    def grad(b: jax.Array) -> jax.Array:
        return jax.grad(lambda b: L.cross_entropy(x @ w + b, y, reduction="sum"))(b)

    tail = (classes - 1) * math.exp(-margin)
    exact = np.float32(-tail / (1 + tail))  # -9.21e-44, correctly rounded to float32
    got = np.asarray(grad(bias))[0]
    # XLA on the CPU flushes subnormal results of its own operations; the kernel's are kept.
    assert got == exact
