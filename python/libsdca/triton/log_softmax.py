"""One CUDA program per wide contiguous bf16 log-softmax row.

The first word packs a float32 inverse partition, bf16 exponent origin and
16-bit winner (65535 means ordinary). Confident rows save the winner-excluded
mass. A negative word identifies a widened repair. Finite classes within 64 of
the origin use float32 exponentials. Backward widens for an exceptional saved
row, a nonfinite factor, |sum(g)| >= 2**85, or |sum(g)/mass| <= 2**-85 with
nonzero cotangents.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from .ce import _chunk_exp
from .common import FP_FUSION
from .math import exp_parts, log1p


@triton.jit
def _columns(row, C: tl.constexpr, B: tl.constexpr, ALIGN: tl.constexpr):
    j = tl.arange(0, B)
    if ALIGN:
        shift = row * C % 8
        base = tl.multiple_of(row * C - shift, 8)
        k = j - shift
    else:
        base = row * C
        k = j
    return base, j, k


@triton.jit
def _read(P, base, j, k, other, C: tl.constexpr, ALIGN: tl.constexpr):
    if ALIGN:
        # Input has eight-element-aligned ends. Read whole vectors inside it,
        # then exclude neighboring-row lanes from the reduction.
        live = j // 8 < (tl.num_programs(0) * C - base) // 8
        x = tl.load(P + base + j, live, other=other, cache_modifier=".cg")
        x = tl.where((k >= 0) & (k < C), x, other)
    else:
        x = tl.load(P + base + j, k < C, other=other, cache_modifier=".cg")
    return x.to(tl.float32)


@triton.jit
def _write(P, base, j, k, row, value, C: tl.constexpr, ALIGN: tl.constexpr):
    if ALIGN:
        edge = row * C % 8
        vec = j // 8
        inside = (vec >= (edge + 7) // 8) & (vec < (C + edge) // 8)
        tl.store(P + base + j, value, inside)
        tl.store(P + base + j, value, ~inside & (k >= 0) & (k < C))
    else:
        tl.store(P + base + j, value, k < C)


@triton.jit(noinline=True)
def _exceptional_value(X, Y, Index, State, row, C: tl.constexpr, B: tl.constexpr):
    # Stream the exceptional row in smaller tiles so the ordinary program keeps
    # its register budget. As in CE, gaps are computed relative to the maximum.
    j = tl.arange(0, B)
    top = tl.full((B,), -float("inf"), tl.float32)
    for start in tl.range(0, C, B):
        k = start + j
        x = tl.load(X + (row * C + k), k < C, other=-float("inf")).to(tl.float32)
        top = tl.maximum(top, tl.where(x == x, x, float("inf")))
    peak = tl.max(top, 0)
    indices = tl.full((B,), C, tl.int32)
    for start in tl.range(0, C, B):
        k = start + j
        x = tl.load(X + (row * C + k), k < C, other=-float("inf")).to(tl.float32)
        at = (k < C) & (tl.where(x == x, x, float("inf")) == peak)
        indices = tl.minimum(indices, tl.where(at, k, C))
    winner = tl.min(indices, 0)
    tails = tl.full((B,), 0.0, tl.float64)
    for start in tl.range(0, C, B):
        k = start + j
        x = tl.load(X + (row * C + k), k < C, other=-float("inf")).to(tl.float32)
        a, b = exp_parts(x - peak)
        tails += tl.where((k < C) & (k != winner), a.to(tl.float64) * b.to(tl.float64), 0.0)
    s = tl.where(tl.abs(peak) == float("inf"), float("nan"), tl.sum(tails, 0))
    correction = log1p(s).to(tl.float32)
    for start in tl.range(0, C, B):
        k = start + j
        x = tl.load(X + (row * C + k), k < C, other=0.0).to(tl.float32)
        tl.store(Y + (row * C + k), (x - peak) - correction, k < C)
    tl.store(Index + row, ~winner.to(tl.int64))
    tl.store(State + row, -s)


@triton.jit
def _forward_row(X, Y, Index, State, C: tl.constexpr, B: tl.constexpr, ALIGN: tl.constexpr = False):
    row = tl.program_id(0)
    base, j, k = _columns(row, C, B, ALIGN)
    x = _read(X, base, j, k, -float("inf"), C, ALIGN)
    VEC: tl.constexpr = 8
    LANES: tl.constexpr = min(B // VEC, 1024)
    PV: tl.constexpr = B // (LANES * VEC)
    groups = tl.arange(0, LANES)
    peaks = tl.max(tl.max(tl.reshape(x, (PV, LANES, VEC)), 2), 0)
    peak = tl.max(peaks, 0)
    # Centering removes a common shift before multiplying by log2(e). A
    # masked first class uses the finite maximum; an invalid row is repaired.
    origin = tl.load(X + row * C).to(tl.float32)
    if ~(tl.abs(origin) < float("inf")):
        origin = tl.where(tl.abs(peak) < float("inf"), peak, 0.0)
    centered = x - origin
    e = _chunk_exp(-centered)
    # The exponential already propagates NaNs and maps a masked class to zero.
    unsafe = (x != -float("inf")) & (tl.abs(centered) > 64.0)
    partial = tl.sum(tl.sum(tl.reshape(tl.where(unsafe, float("nan"), e), (PV, LANES, VEC)), 2), 0)
    mass = tl.sum(partial, 0)
    largest = _chunk_exp(origin - peak)
    norm = mass / largest
    correction = tl.log(norm)
    state = (1.0 / mass).to(tl.float64)
    index = tl.full((), -1, tl.int32)
    if norm < 1.5:
        # Only the lane holding the unique maximum needs recomputation. Every
        # other lane's partition already excludes it and retains its full scale.
        block = tl.min(tl.where(peaks == peak, groups, LANES), 0)
        local = tl.arange(0, PV * VEC)
        small_k = ((local // VEC * LANES + block) * VEC + local % VEC) - (
            row * C % 8 if ALIGN else 0
        )
        v = tl.load(X + row * C + small_k, (small_k >= 0) & (small_k < C), other=-float("inf")).to(
            tl.float32
        )
        index = tl.min(tl.where(v == peak, small_k, C), 0)
        tail = (
            tl.sum(tl.where(groups == block, 0.0, partial), 0)
            + tl.sum(tl.where(small_k == index, 0.0, _chunk_exp(origin - v)), 0)
        ) / largest
        state = -tail.to(tl.float64)
        correction = log1p(tail)
    _write(Y, base, j, k, row, (x - peak) - correction, C, ALIGN)
    tag = tl.where(index >= 0, index, 65535).to(tl.int64)
    bits = (1.0 / mass).to(tl.uint32, bitcast=True).to(tl.int64)
    origin_bits = origin.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.int64)
    tl.store(Index + row, (bits << 32) | (origin_bits << 16) | tag)
    tl.store(State + row, state)
    if ~(norm >= 0.0) | ((state <= 0.0) & (-state < 2.0**-75)):
        _exceptional_value(X, Y, Index, State, row, C, 2048)


@triton.jit(noinline=True)
def _exceptional_gradient(X, G, Index, State, DX, row, C: tl.constexpr, B: tl.constexpr,
                          FULL: tl.constexpr):  # fmt: skip
    state = tl.load(State + row)
    if tl.load(Index + row) >= 0:
        # A fast forward can receive extreme cotangents. Recover its actual
        # maximum and cancellation-free tail on this path alone.
        k = tl.arange(0, FULL)
        x = tl.load(X + (row * C + k), k < C, other=-float("inf")).to(tl.float32)
        peak = tl.max(x, 0)
        winner = tl.min(tl.where(x == peak, k, C), 0).to(tl.int64)
        a, b = exp_parts(x - peak)
        s = tl.sum(tl.where((k < C) & (k != winner), a.to(tl.float64) * b.to(tl.float64), 0.0), 0)
    else:
        winner = ~tl.load(Index + row)
        peak = tl.load(X + row * C + winner).to(tl.float32)
        s = -state
    top_g = tl.load(G + row * C + winner).to(tl.float64)
    j = tl.arange(0, B)
    partial = tl.full((B,), 0.0, tl.float64)
    for start in tl.range(0, C, B):
        col = start + j
        g = tl.load(G + (row * C + col), col < C, other=0.0).to(tl.float64)
        partial += tl.where(col != winner, g, 0.0)
    rest = tl.sum(partial, 0)
    factor = (rest + top_g) / (1.0 + s)
    at = (top_g * s - rest) / (1.0 + s)
    for start in tl.range(0, C, B):
        col = start + j
        x = tl.load(X + (row * C + col), col < C, other=0.0).to(tl.float32)
        g = tl.load(G + (row * C + col), col < C, other=0.0).to(tl.float64)
        a, b = exp_parts(x - peak)
        grad = tl.where(col == winner, at, g - a.to(tl.float64) * (b.to(tl.float64) * factor))
        # Round double to odd in float, then round once to storage (core/storage.h).
        nearest = grad.to(tl.float32)
        bits = nearest.to(tl.uint32, bitcast=True)
        bits -= (tl.abs(nearest.to(tl.float64)) > tl.abs(grad)).to(tl.uint32)
        bits |= (bits.to(tl.float32, bitcast=True).to(tl.float64) != grad).to(tl.uint32)
        tl.store(DX + (row * C + col), bits.to(tl.float32, bitcast=True), col < C)


@triton.jit
def _backward_row(
    X,
    G,
    Index,
    State,
    DX,
    C: tl.constexpr,
    B: tl.constexpr,
    ALIGN: tl.constexpr = False,
    Routes=None,
):
    row = tl.num_programs(0) - 1 - tl.program_id(0)
    base, j, k = _columns(row, C, B, ALIGN)
    packed = tl.load(Index + row)
    index = (packed & 65535).to(tl.int32)
    confident = (packed >= 0) & (index < C)
    inv = (packed >> 32).to(tl.uint32).to(tl.float32, bitcast=True)
    raw = _read(G, base, j, k, 0.0, C, ALIGN).to(tl.bfloat16)
    VEC: tl.constexpr = 8
    LANES: tl.constexpr = min(B // VEC, 1024)
    PV: tl.constexpr = B // (LANES * VEC)
    groups = tl.arange(0, LANES)
    partial = tl.sum(tl.sum(tl.reshape(raw.to(tl.float32), (PV, LANES, VEC)), 2), 0)
    total = tl.sum(partial, 0)
    factor = total * inv
    origin = (packed >> 16).to(tl.uint16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    x = _read(X, base, j, k, 0.0, C, ALIGN)
    grad = tl.fma(-factor, _chunk_exp(origin - x), raw.to(tl.float32))
    _write(DX, base, j, k, row, grad, C, ALIGN)
    if confident:
        # The scalar store replaces the winner written by another warp above.
        tl.debug_barrier()
        shift = row * C % 8 if ALIGN else 0
        block = ((index + shift) // VEC) % LANES
        slot = tl.arange(0, PV * VEC)
        local = (slot // VEC * LANES + block) * VEC + slot % VEC - shift
        v = tl.load(G + row * C + local, (local >= 0) & (local < C), other=0.0).to(tl.float32)
        rest = tl.sum(tl.where(groups == block, 0.0, partial), 0) + tl.sum(
            tl.where(local == index, 0.0, v), 0
        )
        top = tl.sum(tl.where(local == index, v, 0.0), 0)
        tail = -tl.load(State + row).to(tl.float32)
        winner_grad = (top * tail - rest) / (1.0 + tail)
        tl.store(DX + row * C + index, winner_grad)
    repair = (packed < 0) | ~(tl.abs(factor) < float("inf")) | ~(tl.abs(total) < 2.0**85)
    if tl.abs(factor) <= 2.0**-85:
        # Widely separated nonzero cotangents may cancel in float32. Zero
        # cotangents on a valid row already produced an identically zero VJP.
        repair |= tl.max((raw != 0.0).to(tl.int32), 0) != 0
    if Routes is not None:
        tl.store(Routes + row * 4, packed < 0)
        tl.store(Routes + row * 4 + 1, repair)
        tl.store(Routes + row * 4 + 2, tl.max((raw != 0.0).to(tl.int32), 0) == 0)
        tl.store(Routes + row * 4 + 3, confident)
    if repair:
        # The row layout gives each thread 32 padded columns. Stream four
        # columns per thread in the widened sum, reusing the working registers
        # for successive panels instead of keeping a whole fp64 row live.
        repair_columns: tl.constexpr = B // 8
        _exceptional_gradient(X, G, Index, State, DX, row, C, repair_columns, B)


def _align(x: torch.Tensor, c: int) -> bool:
    return (
        c % 8 != 0
        and triton.next_power_of_2(c) >= c + 7
        and x.numel() % 8 == 0
        and x.data_ptr() % 16 == 0
    )


def _warps(c: int) -> int:
    # One warp per 1,024 padded columns keeps 32 class values per thread.
    return triton.next_power_of_2(c) // 1024


def forward(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, c = x.shape
    y = torch.empty_like(x)
    index = x.new_empty((n, 1), dtype=torch.int64)
    state = x.new_empty((n, 1), dtype=torch.float64)
    with torch.cuda.device(x.device):
        _forward_row[(n,)](x, y, index, state, c, triton.next_power_of_2(c), _align(x, c),
                           enable_fp_fusion=FP_FUSION, num_warps=_warps(c))  # fmt: skip
    return y, index, state


def backward(
    x: torch.Tensor, index: torch.Tensor, state: torch.Tensor, g: torch.Tensor
) -> torch.Tensor:
    n, c = x.shape
    dx = torch.empty_like(x)
    with torch.cuda.device(x.device):
        _backward_row[(n,)](x, g, index, state, dx, c, triton.next_power_of_2(c), _align(x, c) and g.data_ptr() % 16 == 0,
                            enable_fp_fusion=FP_FUSION, num_warps=_warps(c))  # fmt: skip
    return dx
