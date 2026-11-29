"""Four float32 inputs where the framework loss loses a value that float32 can represent.

Prints, for PyTorch and for JAX (whichever is installed), the exact value, the framework
loss and libsdca on each input, and checks that libsdca returns the exact value rounded to
float32. CPU only; the framework columns depend on the installed versions.

- Softmax collapse: cross-entropy on z = [0, -20], the target's gradient entry.
- Tail underflow: cross-entropy on z = [0, -106, ..., -106] with 1000 classes, the target's
  gradient entry (each competitor term underflows, their sum does not).
- Cancellation in distillation: student logits equal to the teacher logits (64 x 1000), the
  largest gradient entry; the exact gradient is zero.
- Cancellation in the hinge: multiclass hinge on z = [1, 1e-8], the loss.
"""

import importlib.util
import math
from collections.abc import Callable

import numpy as np

DISTILL = np.random.default_rng(0).standard_normal((64, 1000)).astype(np.float32)
TAIL = np.full((1, 1000), -106.0, dtype=np.float32)
TAIL[0, 0] = 0.0
HINGE_TINY = float(np.float32(1e-8))  # 1e-8 as stored in float32


def exact_target_gradient(margin: float, classes: int):
    """-tau / (1 + tau) with tau = (classes - 1) exp(-margin), in float64."""
    tau = (classes - 1) * math.exp(-margin)
    return -tau / (1 + tau)


EXACT = {
    "softmax collapse": exact_target_gradient(20.0, 2),
    "tail underflow": exact_target_gradient(106.0, 1000),
    "distillation cancellation": 0.0,
    "hinge cancellation": HINGE_TINY,  # 1 + 1e-8 - 1 in exact arithmetic
}


def torch_rows():
    import libsdca.torch as L
    import torch
    import torch.nn.functional as F

    def target_grad(loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor], z: np.ndarray):
        zs = torch.tensor(z, requires_grad=True)
        (g,) = torch.autograd.grad(loss(zs, torch.tensor([0])), zs)
        return g[0, 0].item()

    def distill_grad(loss: Callable[[torch.Tensor, torch.Tensor], torch.Tensor]):
        zs = torch.tensor(DISTILL, requires_grad=True)
        (g,) = torch.autograd.grad(loss(zs, torch.tensor(DISTILL)), zs)
        return g.abs().max().item()

    collapse = np.array([[0.0, -20.0]], dtype=np.float32)
    hinge = torch.tensor([[1.0, 1e-8]])
    return {
        "softmax collapse": (
            "F.cross_entropy",
            target_grad(lambda z, y: F.cross_entropy(z, y, reduction="sum"), collapse),
            target_grad(lambda z, y: L.cross_entropy(z, y, reduction="sum"), collapse),
        ),
        "tail underflow": (
            "F.cross_entropy",
            target_grad(lambda z, y: F.cross_entropy(z, y, reduction="sum"), TAIL),
            target_grad(lambda z, y: L.cross_entropy(z, y, reduction="sum"), TAIL),
        ),
        "distillation cancellation": (
            "F.cross_entropy, softmax targets",
            distill_grad(lambda s, t: F.cross_entropy(s, t.softmax(dim=1), reduction="sum")),
            distill_grad(lambda s, t: L.distillation_loss(s, t, reduction="sum")),
        ),
        "hinge cancellation": (
            "max(0, 1 + z_j - z_y)",
            torch.clamp(1 + hinge[0, 1] - hinge[0, 0], min=0).item(),
            L.multiclass_hinge_loss(hinge, torch.tensor([0]), reduction="sum").item(),
        ),
    }


def jax_rows():
    import jax
    import jax.numpy as jnp
    import libsdca.jax as L

    jax.config.update("jax_platforms", "cpu")
    optax = importlib.util.find_spec("optax") and importlib.import_module("optax")

    def target_grad(loss: Callable[[jax.Array, jax.Array], jax.Array], z: np.ndarray):
        return float(jax.grad(lambda z: loss(z, jnp.array([0])))(jnp.asarray(z))[0, 0])

    def distill_grad(loss: Callable[[jax.Array, jax.Array], jax.Array]):
        zt = jnp.asarray(DISTILL)
        return float(jnp.abs(jax.grad(lambda s: loss(s, zt))(zt)).max())

    def lib_ce(z: jax.Array, y: jax.Array):
        return L.cross_entropy(z, y, reduction="sum")

    collapse = np.array([[0.0, -20.0]], dtype=np.float32)
    hinge = jnp.array([[1.0, 1e-8]], dtype=jnp.float32)
    rows = {
        "softmax collapse": [target_grad(lib_ce, collapse)],
        "tail underflow": [target_grad(lib_ce, TAIL)],
        "distillation cancellation": [
            distill_grad(lambda s, t: L.distillation_loss(s, t, reduction="sum"))
        ],
        "hinge cancellation": [
            float(L.multiclass_hinge_loss(hinge, jnp.array([0]), reduction="sum"))
        ],
    }
    if not optax:
        return {k: ("optax (not installed)", None, v[0]) for k, v in rows.items()}

    def optax_ce(z: jax.Array, y: jax.Array):
        return optax.softmax_cross_entropy_with_integer_labels(z, y).sum()

    framework = {
        "softmax collapse": target_grad(optax_ce, collapse),
        "tail underflow": target_grad(optax_ce, TAIL),
        "distillation cancellation": distill_grad(
            lambda s, t: optax.softmax_cross_entropy(s, jax.nn.softmax(t)).sum()
        ),
        "hinge cancellation": float(optax.losses.multiclass_hinge_loss(hinge, jnp.array([0]))[0]),
    }
    return {k: ("optax", framework[k], v[0]) for k, v in rows.items()}


def check(name: str, value: float):
    """libsdca returns the exact value rounded to the nearest float32."""
    nearest = float(np.float32(EXACT[name]))
    assert value == nearest, (name, value, nearest)


def main():
    runs = [(name, f) for name, f in (("PyTorch", torch_rows), ("JAX", jax_rows))]
    runs = [
        (n, f) for n, f in runs if importlib.util.find_spec(n.lower().replace("pytorch", "torch"))
    ]
    assert runs, "install libsdca[torch] or libsdca[jax]"
    for framework, rows in runs:
        print(f"\n{framework} (float32, CPU)")
        print(f"{'input':27s} {'exact':>11s} {'framework':>11s} {'libsdca':>11s}  framework loss")
        for name, (label, theirs, ours) in rows().items():
            shown = "-" if theirs is None else f"{theirs:11.4g}"
            print(f"{name:27s} {EXACT[name]:11.4g} {shown:>11s} {ours:11.4g}  {label}")
            check(name, ours)
    print("\nlibsdca returns the float32 value nearest to the exact one on every input.")


if __name__ == "__main__":
    main()
