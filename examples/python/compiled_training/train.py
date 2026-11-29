"""Train the MLP of network.py with the network and its cross-entropy compiled as one step.

    python train.py [--framework torch jax] [--bias] [--steps 200] [--small] [--device cpu]

The data: 4096 inputs of 512 standard normal features and labels drawn uniformly from 32,000
classes (one NumPy generator, seed 0, which also draws the initial weights). The labels are
random, so training memorizes them; the point is the step, which benchmark.py times and
accuracy.py checks: the forward and backward pass of the whole network and its mean
cross-entropy in bfloat16, compiled by torch.compile(fullgraph=True) (the backward through
AOTAutograd) or by jax.jit(jax.value_and_grad(...)).

Training keeps float32 master weights and applies SGD outside the compiled step. Each
framework trains twice from the same initialization, with its own cross-entropy and with
libsdca's, and the script checks that both losses fall and stay close. --small uses a
256 x 64 x 64 x 1000 problem that runs on a CPU in seconds.
"""

from __future__ import annotations

import argparse
import os
from collections.abc import Callable
from typing import Any

import numpy as np
from network import LOSSES, jax_cross_entropy, jax_logits, torch_cross_entropy, torch_logits

# (inputs, features, hidden units, classes)
SHAPES = {"benchmark": (4096, 512, 512, 32000), "small": (256, 64, 64, 1000)}


def make_problem(
    shape: tuple[int, ...], bias: bool, scale: float = 1.0, seed: int = 0
) -> dict[str, np.ndarray]:
    """Initial weights and the data, in float32. scale multiplies the head's weights (larger
    logits); the head's bias, if any, is drawn last so that the rest does not depend on it."""
    n, d, h, v = shape
    rng = np.random.default_rng(seed)
    p = {
        "w1": rng.normal(0, d**-0.5, (d, h)).astype(np.float32),
        "b1": np.zeros(h, np.float32),
        "w2": (scale * rng.normal(0, h**-0.5, (h, v))).astype(np.float32),
        "x": rng.normal(size=(n, d)).astype(np.float32),
        "y": rng.integers(0, v, n).astype(np.int32),
    }
    if bias:
        p["b2"] = (0.1 * rng.normal(size=v)).astype(np.float32)
    return p


def weight_names(p: dict) -> list[str]:
    return [k for k in ("w1", "b1", "w2", "b2") if k in p]


def torch_step(loss: str, p: dict, device: str):
    """The compiled step as step(params) -> (loss, grads), the bfloat16 parameters, and a
    synchronization function."""
    import torch

    params = [
        torch.tensor(p[k], device=device, dtype=torch.bfloat16, requires_grad=True)
        for k in weight_names(p)
    ]
    x = torch.tensor(p["x"], device=device, dtype=torch.bfloat16)
    y = torch.tensor(p["y"], device=device, dtype=torch.long)
    ce = torch_cross_entropy(loss)
    f = torch.compile(lambda *w: ce(torch_logits(x, *w), y), fullgraph=True)

    def step(params: Any) -> Any:
        value = f(*params)
        return value, torch.autograd.grad(value, params)

    sync = torch.cuda.synchronize if device == "cuda" else (lambda: None)
    return step, params, sync


def jax_step(loss: str, p: dict, device: str):
    import jax
    import jax.numpy as jnp

    if device == "cpu":
        jax.config.update("jax_platforms", "cpu")
    params = tuple(jnp.asarray(p[k], jnp.bfloat16) for k in weight_names(p))
    x, y = jnp.asarray(p["x"], jnp.bfloat16), jnp.asarray(p["y"])
    ce = jax_cross_entropy(loss)
    f = jax.jit(jax.value_and_grad(lambda w: ce(jax_logits(x, w), y)))
    return f, params, jax.block_until_ready


def make_step(framework: str, loss: str, p: dict, device: str) -> Any:
    return (torch_step if framework == "torch" else jax_step)(loss, p, device)


def train(framework: str, loss: str, p: dict, device: str, steps: int, lr: float) -> list[float]:
    """SGD on float32 master weights; the compiled step sees their bfloat16 copies."""
    step, params, _ = make_step(framework, loss, p, device)
    params: Any = params
    master = [np.asarray(p[k], np.float64) for k in weight_names(p)]
    to_numpy: Callable = (lambda t: t.float().cpu().numpy()) if framework == "torch" else np.asarray
    losses = []
    for _ in range(steps):
        value, grads = step(params)
        losses.append(float(value.item()))
        master = [
            m - lr * to_numpy(g).astype(np.float64) for m, g in zip(master, grads, strict=True)
        ]
        if framework == "torch":
            import torch

            with torch.no_grad():
                for t, m in zip(params, master, strict=True):
                    t.copy_(torch.from_numpy(m))
        else:
            import jax.numpy as jnp

            params = tuple(jnp.asarray(m, jnp.bfloat16) for m in master)
    return losses


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("--framework", nargs="+", choices=["torch", "jax"], default=["torch", "jax"])
    ap.add_argument("--bias", action="store_true", help="give the head a bias")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--lr", type=float, default=None, help="default: 2 (benchmark), 0.5 (small)")
    ap.add_argument("--small", action="store_true")
    ap.add_argument("--device", default=None, help="cuda or cpu (default: cuda if available)")
    a = ap.parse_args()
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    if a.device is None:
        import importlib.util

        cuda = False
        if importlib.util.find_spec("torch"):
            import torch

            cuda = torch.cuda.is_available()
        a.device = "cuda" if cuda else "cpu"
    shape = SHAPES["small" if a.small else "benchmark"]
    lr = a.lr if a.lr is not None else (0.5 if a.small else 2.0)
    p = make_problem(shape, a.bias)
    every = max(1, a.steps // 5)
    for framework in a.framework:
        runs = {loss: train(framework, loss, p, a.device, a.steps, lr) for loss in LOSSES}
        print(f"\n{framework}, {'x'.join(map(str, shape))}, head bias {a.bias}, {a.device}")
        print("step  " + "  ".join(f"{loss:>10s}" for loss in LOSSES))
        for i in [*range(0, a.steps, every), a.steps - 1]:
            print(f"{i:4d}  " + "  ".join(f"{runs[loss][i]:10.4f}" for loss in LOSSES))
        first, last = (np.array([runs[loss][i] for loss in LOSSES]) for i in (0, -1))
        assert np.all(np.isfinite(last)) and np.all(last < first), (first, last)
        # bfloat16 steps: the two trajectories drift apart a little, but train alike
        assert abs(first[0] - first[1]) <= 0.01 * first[0], first
        assert abs(last[0] - last[1]) <= 0.05 * first[0], last


if __name__ == "__main__":
    main()
