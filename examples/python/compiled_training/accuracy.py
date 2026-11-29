"""The accuracy of the logits' gradient inside the compiled step of train.py.

    python accuracy.py [--framework torch jax] [--device cuda] [--out results/]

1. bfloat16 (1024 inputs of the benchmark's network, no head bias, head weights scaled by 1,
   8 and 24 for larger logits): the gradient the compiled step passes to the head, compared
   with the one computed in float64 from the same logits and rounded once to bfloat16:
   entries that differ (not correctly rounded), the largest difference in units in the last
   place (ulp), and entries returned as 0 where the rounded value is not 0.
   PyTorch: train.py's step (network and mean cross-entropy under
   torch.compile(fullgraph=True), the backward through AOTAutograd), run on weights that
   make the network return the benchmark network's bfloat16 logits z exactly: inputs I,
   first layer s I with zero bias and head z / s, s = 2^64 (gelu_tanh(s) = s: s^3 overflows
   and tanh(inf) = 1); the same program with 1024 features and hidden units instead of 512.
   The head's weight gradient is then exactly s times the logits' gradient, and s keeps the
   products normal. A zero that requires grad, added to the logits, would be simpler but
   changes the program: AOTAutograd then saves the bfloat16 log-softmax for the backward
   instead of the logits, and the backward exponentiates it.
   JAX: such a zero, differentiated inside the jitted network (XLA compiles the forward and
   backward pass into one program; on a CPU its gradient equals the step's on every entry
   the step's head gradient can show, the subnormal ones excepted, which XLA's CPU dot
   treats as 0).
2. float32, 1000 classes: rows whose label leads 999 equal competitors by a margin of 20 to
   110, mean over the 5 rows, through a compiled linear layer. The label's gradient is
   compared with the exact value rounded to float32.

libsdca's gradient is checked to be within 1 ulp in (1) and correctly rounded in (2).
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from network import LOSSES, jax_cross_entropy, jax_logits, torch_cross_entropy, torch_logits
from train import SHAPES, make_problem, weight_names

SCALES = (1.0, 8.0, 24.0)
ROWS = 1024
MARGINS = (20.0, 80.0, 100.0, 106.0, 110.0)


SCALE = 2.0**64  # gelu_tanh(2^64) == 2^64 (x^3 overflows, tanh(inf) = 1); scaling by it is exact


def torch_probe(loss: str, p: dict, device: str):
    """(logits, their gradient) in float64, from the compiled bfloat16 step."""
    import torch

    params = [torch.tensor(p[k], device=device, dtype=torch.bfloat16) for k in weight_names(p)]
    x = torch.tensor(p["x"], device=device, dtype=torch.bfloat16)
    y = torch.tensor(p["y"], device=device, dtype=torch.long)
    z = torch.compile(lambda *w: torch_logits(x, *w), fullgraph=True)(*params)
    # the step on the identity network whose logits are z
    eye = torch.eye(len(y), device=device, dtype=torch.bfloat16)
    w = [SCALE * eye, torch.zeros(len(y), device=device, dtype=torch.bfloat16), z / SCALE]
    assert torch.equal(w[2].double() * SCALE, z.double())
    h = torch.compile(lambda w1, b1: torch_logits(eye, w1, b1, eye))(*w[:2])
    assert torch.equal(h, SCALE * eye), "gelu_tanh(s) is not s"
    for t in w:
        t.requires_grad_()
    ce = torch_cross_entropy(loss)
    f = torch.compile(lambda *w: ce(torch_logits(eye, *w), y), fullgraph=True)
    dz = torch.autograd.grad(f(*w), w)[2].double() / SCALE
    return z.double().cpu().numpy(), dz.cpu().numpy()


def jax_probe(loss: str, p: dict, device: str):
    import jax
    import jax.numpy as jnp

    if device == "cpu":
        jax.config.update("jax_platforms", "cpu")
    params = tuple(jnp.asarray(p[k], jnp.bfloat16) for k in weight_names(p))
    x, y = jnp.asarray(p["x"], jnp.bfloat16), jnp.asarray(p["y"])
    ce = jax_cross_entropy(loss)

    @jax.jit
    def g(q: Any, w: Any) -> Any:
        z = jax_logits(x, w)
        return z, jax.grad(lambda q: ce(z + q, y))(q)

    z, dz = g(jnp.zeros((len(p["y"]), params[2].shape[1]), jnp.bfloat16), params)
    return np.asarray(z, np.float64), np.asarray(dz, np.float64)


def to_bfloat16(a: np.ndarray) -> np.ndarray:
    """Round float64 to the nearest bfloat16 (ties to even) once, returned as float64: round
    to odd into float32 first (a float64 -> bfloat16 cast goes through float32 and rounds
    twice)."""
    import torch

    t = a.astype(np.float32)
    t = np.where(np.abs(t.astype(np.float64)) > np.abs(a), np.nextafter(t, np.float32(0)), t)
    bits = t.view(np.uint32) | (t.astype(np.float64) != a).astype(np.uint32)
    return torch.from_numpy(bits.view(np.float32)).to(torch.bfloat16).double().numpy()


def ordered_bits(a: np.ndarray) -> np.ndarray:
    """bfloat16 values as integers whose differences count ulps across zero."""
    import torch

    i = torch.from_numpy(a).to(torch.bfloat16).view(torch.int16).long()
    return torch.where(i < 0, -(i & 0x7FFF), i).numpy()


def reference(z: np.ndarray, y: np.ndarray) -> np.ndarray:
    """The mean cross-entropy's gradient in float64, rounded once to bfloat16."""
    e = np.exp(z - z.max(1, keepdims=True))
    g = e / e.sum(1, keepdims=True)
    g[np.arange(len(y)), y] -= 1.0
    return to_bfloat16(g / len(y))


def bfloat16_rows(framework: str, loss: str, device: str) -> list[dict]:
    _, d, h, v = SHAPES["benchmark"]
    rows = []
    for scale in SCALES:
        p = make_problem((ROWS, d, h, v), bias=False, scale=scale)
        probe = torch_probe if framework == "torch" else jax_probe
        z, dz = probe(loss, p, device)
        ref = reference(z, p["y"])
        u = np.abs(ordered_bits(dz) - ordered_bits(ref))
        rows.append(
            {
                "arm": f"{framework}-{loss}",
                "case": "bfloat16",
                "scale": scale,
                "logit_std": float(z.std()),
                "entries": int(u.size),
                "not_correctly_rounded": int((u > 0).sum()),
                "max_ulps": int(u.max()),
                "zero_where_nonzero": int(((dz == 0) & (ref != 0)).sum()),
            }
        )
    return rows


def tail_row(framework: str, loss: str, device: str) -> dict:
    classes = 1000
    rows = np.zeros((len(MARGINS), classes), np.float32)
    for i, m in enumerate(MARGINS):
        rows[i, 1:] = -m
    exact = []
    for m in MARGINS:
        s = (classes - 1) * math.exp(-m)
        exact.append(float(np.float32(-s / (1 + s) / len(MARGINS))))
    if framework == "torch":
        import torch

        ce = torch_cross_entropy(loss)
        b = torch.tensor(rows, device=device, requires_grad=True)
        w = torch.zeros(4, classes, device=device)
        x = torch.ones(len(MARGINS), 4, device=device)
        y = torch.zeros(len(MARGINS), dtype=torch.long, device=device)
        f = torch.compile(lambda b: ce(x @ w + b, y), fullgraph=True)
        (g,) = torch.autograd.grad(f(b), b)
        got = g[:, 0].cpu().numpy()
    else:
        import jax
        import jax.numpy as jnp

        ce = jax_cross_entropy(loss)
        x, w = jnp.ones((len(MARGINS), 4)), jnp.zeros((4, classes))
        y = jnp.zeros(len(MARGINS), jnp.int32)
        got = np.asarray(jax.jit(jax.grad(lambda b: ce(x @ w + b, y)))(jnp.asarray(rows)))[:, 0]
    return {
        "arm": f"{framework}-{loss}",
        "case": "float32 tail, 1000 classes",
        "margins": list(MARGINS),
        "exact": exact,
        "got": [float(v) for v in got],
        "correctly_rounded": [
            bool(np.float32(a) == np.float32(b)) for a, b in zip(got, exact, strict=True)
        ],
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--framework", nargs="+", choices=["torch", "jax"], default=["torch", "jax"])
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    ap.add_argument("--out", type=Path, help="write accuracy.jsonl here")
    a = ap.parse_args()
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    records = []
    for framework in a.framework:
        for loss in LOSSES:
            records += bfloat16_rows(framework, loss, a.device)
            records.append(tail_row(framework, loss, a.device))
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        with open(a.out / "accuracy.jsonl", "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in records)
    print("\n| Arm | Logit std | Not correctly rounded | Max ulps | 0 where not 0 |")
    print("| --- | ---: | ---: | ---: | ---: |")
    for r in records:
        if r["case"] == "bfloat16":
            share = 100 * r["not_correctly_rounded"] / r["entries"]
            print(
                f"| {r['arm']} | {r['logit_std']:.2f} | {share:.3g}% | {r['max_ulps']} | "
                f"{r['zero_where_nonzero']} |"
            )
    print("\n| Arm | " + " | ".join(f"margin {m:g}" for m in MARGINS) + " |")
    print("| --- |" + " ---: |" * len(MARGINS))
    for r in records:
        if r["case"] != "bfloat16":
            print(f"| {r['arm']} | " + " | ".join(f"{g:.4g}" for g in r["got"]) + " |")
    print("| exact | " + " | ".join(f"{e:.4g}" for e in records[-1]["exact"]) + " |")
    for r in records:
        if r["arm"].endswith("libsdca"):
            if r["case"] == "bfloat16":
                assert r["max_ulps"] <= 1 and r["zero_where_nonzero"] == 0, r
            else:
                assert all(r["correctly_rounded"]), r


if __name__ == "__main__":
    main()
