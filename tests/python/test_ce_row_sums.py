"""Row sums of cross_entropy's gradient on confident label rows (docs/API.md, Known limits, Row
sums), on the CPU and CUDA kernels: rows whose label leads by margins across the binades up
to the subnormal range, and adversarial rows whose exponents z_j - z_y would each round by
about half an ulp of the margin one way and the label's gap the other way. Formed as
exp(z_j - z_y) (the CUDA kernels) such rows sum to about 256 eps of their 1-norm in float64
and 16 in float32; formed from the competitors' maximum (include/sdca/loss/ce.h) they close.
Each row must satisfy the documented bound of its device (properties.row_sum_c), and float32
entries are within 16 eps of the exact ones, plus on CUDA the rounding of z_j - z_y (half an
ulp of the margin, which exp turns into |z_j - z_y| eps / 2 of the entry)."""

from __future__ import annotations

import math

import numpy as np
import properties as P
import pytest
import torch
from libsdca.torch import cross_entropy, linear_cross_entropy
from storage_limits import LIMITS

DEVICES = [
    "cpu",
    pytest.param(
        "cuda",
        marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is not available"),
    ),
]
# Margins of a leading label, by dtype: the binades of the margin up to the subnormal range of
# the entries (float32 from e^-87.3, float64 from e^-708.4) and beyond.
MARGINS = {
    "float32": (5.3, 21.7, 45.1, 70.9, 85.3, 96.1),
    "float64": (21.7, 130.3, 300.7, 600.9, 700.3, 730.1),
    "bfloat16": (5.0, 20.0, 40.0, 70.0, 85.0),
}
# The adversarial rows' label: margins of ulp 2**6 eps (float32) and 2**9 eps (float64), with
# normal entries.
LABEL = {"float32": 80.0, "float64": 600.0}
# Widths of each CUDA path: one row per thread (10), compact register tiles (100), lane tiles
# and register rows (1000), parallel chunks in float32 and streamed rows in float64 (4097,
# 32000).
WIDTHS = [10, 100, 1000, 4097, 32000]


def rows(name: str, n: int) -> tuple[np.ndarray, np.ndarray]:
    """float64 scores (exact in the dtype) and labels: one row per margin, competitors
    N(0, 1), then (float32, float64) the two adversarial rows: the largest competitor at
    -a u and the others at -(k + b) u, u the label's ulp, (a, b) = (0.499, 0.501) and the
    mirror."""
    rng = np.random.default_rng([n, len(name)])
    margins = np.array(MARGINS[name])
    z = rng.standard_normal((len(margins), n))
    y = rng.integers(0, n, size=len(margins))
    r = np.arange(len(margins))
    z[r, y] = -np.inf
    z[r, y] = z.max(1) + margins
    if name in LABEL:
        u = float(np.spacing(np.dtype(name).type(LABEL[name])))
        extra = np.empty((2, n))
        for i, (a, b) in enumerate(((0.499, 0.501), (0.501, 0.499))):
            extra[i, 0] = LABEL[name]
            extra[i, 1] = -a * u
            extra[i, 2:] = -(np.arange(1, n - 1) % 64 + 1 + b) * u
        z, y = np.concatenate([z, extra]), np.concatenate([y, [0, 0]])
    return P.represent(z, name), y


def reference(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The gradient of float32-exact scores in float64 (exact differences)."""
    r = np.arange(len(y))
    e = np.exp(z - z[r, y][:, None])
    e[r, y] = 0.0
    other = e.sum(1)
    g = e / (1 + other)[:, None]
    g[r, y] = -other / (1 + other)
    return g


def check(g: np.ndarray, z: np.ndarray, y: np.ndarray, name: str, device: str, up: float) -> None:
    """Each row within the documented bound, its absolute term n eta scaled by an upstream
    derivative above 1 (the CPU kernels round the entries at a unit upstream, to the subnormal
    step, and scale them after); float32 entries within 16 eps of the exact ones (on CUDA plus
    |z_j - z_y| eps)."""
    out = "float64" if name == "float64" else name
    cuda = device == "cuda"
    failures = []
    for i, row in enumerate(g):
        total, _, c = P.zero_sum_bound(row, out, flush=False, cuda=cuda, family="cross_entropy")
        norm = math.fsum(np.abs(row).tolist())
        absolute = len(row) * P.eta(out) * (2 if cuda else 1) * max(1.0, up)
        bound = P.row_sum_c(out, cuda, "cross_entropy") * LIMITS[out].eps * norm + absolute
        if not total <= bound:  # NaN fails
            failures.append(f"row {i}: |sum g| = {total:.3g} > {bound:.3g} (c = {c:.3g})")
    if name == "float32":
        eps, eta = LIMITS["float32"].eps, P.eta("float32")
        want = reference(z, y) * up
        err = np.abs(g - want)
        spread = np.abs(z - z[np.arange(len(y)), y][:, None]) if cuda else 0.0
        bad = ~(err <= (16 + spread) * eps * np.abs(want) + 2 * eta)
        for i, j in np.argwhere(bad):
            failures.append(f"row {i} entry {j}: {g[i, j]!r} for {want[i, j]!r}")
    assert not failures, "\n".join(failures[:20])


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n", WIDTHS)
@pytest.mark.parametrize("name", ["float32", "float64", "bfloat16"])
@pytest.mark.parametrize("up", [1.0, 2.0**-40, 2.0**40])
def test_confident_rows_close(name: str, n: int, device: str, up: float) -> None:
    """The gradient of the sum, times an upstream derivative (saved statistics, then the
    backward)."""
    z, y = rows(name, n)
    x = torch.tensor(z, device=device).to(getattr(torch, name)).requires_grad_()
    target = torch.tensor(y, device=device)
    loss = cross_entropy(x, target, reduction="sum")
    (g,) = torch.autograd.grad(loss, x, torch.tensor(up, dtype=loss.dtype, device=device))
    check(g.double().cpu().numpy(), z, y, name, device, up)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("n", [10, 100, 1000, 4097])
@pytest.mark.parametrize("name", ["float32", "float64"])
def test_confident_rows_close_linear(name: str, n: int, device: str) -> None:
    """linear_cross_entropy with identity weights: logits equal to the scores, the gradient of
    each chunk computed with its values (the joint kernels) and passed through the identity."""
    z, y = rows(name, n)
    dtype = getattr(torch, name)
    hidden = torch.tensor(z, device=device).to(dtype).requires_grad_()
    weight = torch.eye(n, dtype=dtype, device=device)
    target = torch.tensor(y, device=device)
    # float32 products in full precision (no TF32): the identity reproduces the scores.
    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("highest")
    try:
        loss = linear_cross_entropy(hidden, weight, target, reduction="sum")
        (g,) = torch.autograd.grad(loss, hidden)
    finally:
        torch.set_float32_matmul_precision(previous)
    check(g.double().cpu().numpy(), z, y, name, device, 1.0)


def test_rows_are_adversarial() -> None:
    """Formed as exp(z_j - z_y) times the inverse partition, the adversarial float64 rows sum to
    more than 128 eps of their 1-norm: the rows test what they should."""
    z, y = rows("float64", 1000)
    r = np.arange(len(y))[-2:]
    zz, yy = z[r], y[r]
    others = np.where(np.arange(1000)[None, :] == yy[:, None], -np.inf, zz)
    m = others.max(1)
    total = np.exp(others - m[:, None]).sum(1)
    odds = np.exp(m - zz[np.arange(2), yy]) * total
    g = np.exp(others - zz[np.arange(2), yy][:, None]) / (1 + odds)[:, None]
    g[np.arange(2), yy] = -odds / (1 + odds)
    eps = LIMITS["float64"].eps
    for row in g:
        assert abs(math.fsum(row.tolist())) > 128 * eps * math.fsum(np.abs(row).tolist())
