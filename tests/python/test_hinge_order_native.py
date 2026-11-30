"""Native top-1 hinges select scores before rounding their margins."""

import math
from typing import Any

import numpy as np
import pytest
from hinge_order_cases import rows
from numpy_api import loss_and_grad

SETTINGS = [
    (dtype, precision)
    for dtype in [np.float32, np.float64]
    for precision in (None, "float32", "float64")
    if not (dtype == np.float64 and precision == "float32")
]


def params() -> list[Any]:
    out = []
    for power in (-29, -60):
        for dtype, precision in SETTINGS:
            key = f"{np.dtype(dtype).name}-{precision}-{power}"
            out.append(pytest.param(dtype, precision, power, id=key))
    return out


@pytest.mark.parametrize("classes", [3, 17, 1000])
@pytest.mark.parametrize("dtype,precision,power", params())
def test_distinct_hinge_scores(
    classes: int, power: int, dtype: type[np.float32] | type[np.float64], precision: str | None
):
    z, labels, expected = rows(classes, power)
    for loss in ("multiclass_hinge", "topk_hinge_alpha", "topk_hinge_beta"):
        _, gradient = loss_and_grad(z.astype(dtype), labels, loss, precision=precision)
        np.testing.assert_array_equal(gradient, expected)


@pytest.mark.parametrize("classes", [5, 10, 16, 17, 4096])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_multilabel_hinge_splits_only_the_extremal_classes(
    classes: int, dtype: type[np.float32] | type[np.float64]
) -> None:
    # Tied minima and maxima at zero margin, then a unique winner beside a higher positive.
    z = np.full((2, classes), -4, dtype=dtype)
    mask = np.zeros_like(z, dtype=bool)
    mask[:, :3] = True
    z[0, :5] = [1, 1, 9, 0, 0]
    z[1, :5] = [-2, 2, 9, 0, 1]
    values, gradient = loss_and_grad(z, mask, "multilabel_hinge")
    expected = np.zeros_like(z)
    expected[0, :5] = [-0.25, -0.25, 0, 0.25, 0.25]
    expected[1, [0, 4]] = [-1, 1]
    np.testing.assert_array_equal(values, [0, 4])
    np.testing.assert_array_equal(gradient, expected)


@pytest.mark.parametrize("classes", [*range(2, 20), 31, 32, 33])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_multilabel_hinge_on_short_rows(
    classes: int, dtype: type[np.float32] | type[np.float64]
) -> None:
    # Every width of the register tile and its neighbours: tied extremes, zero margins,
    # masked classes and rows without a negative left.
    rng = np.random.default_rng(classes)
    count = 512
    z = rng.integers(-3, 4, size=(count, classes)).astype(dtype)
    z[: count // 4] += rng.standard_normal((count // 4, classes)).astype(dtype)
    mask = rng.random((count, classes)) < rng.choice([0.2, 0.5, 0.8], size=(count, 1))
    mask[:, 0] |= ~mask.any(1)
    full = mask.all(1)
    mask[full, rng.integers(classes, size=int(full.sum()))] = False
    masked = rng.random((count, classes)) < 0.15
    masked[: count // 2] = False
    z[masked] = -np.inf
    z[np.isneginf(z).all(1), 0] = 0
    z[-32:-16] = np.where(mask[-32:-16], 9, z[-32:-16].clip(-3))  # no loss
    z[-16:] = mask[-16:]  # a zero margin with every class tied

    wide = z.astype(np.float64)
    high = np.where(mask, -np.inf, wide).max(1)
    low = np.where(mask, wide, np.inf).min(1)
    expected_values = np.zeros(count)
    expected = np.zeros_like(z)
    for i in range(count):
        if high[i] == -np.inf:
            continue
        h = np.inf if low[i] == -np.inf else math.fsum([1.0, high[i], -low[i]])
        expected_values[i] = max(h, 0.0)
        if h >= 0:
            step = 1.0 if h > 0 else 0.5
            highs = ~mask[i] & (wide[i] == high[i])
            lows = mask[i] & (wide[i] == low[i])
            expected[i, highs] = step / highs.sum()
            expected[i, lows] = -step / lows.sum()
    assert np.isinf(expected_values).any() and not expected[-32:-16].any()
    assert not expected_values[-16:].any() and expected[-16:].all()

    values, gradient = loss_and_grad(z, mask, "multilabel_hinge")
    np.testing.assert_allclose(values, expected_values, rtol=1e-15, atol=0)
    np.testing.assert_array_equal(gradient, expected)
