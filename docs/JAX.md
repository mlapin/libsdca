# JAX

[Documentation](README.md) · [Shared reference](API.md)

`libsdca.jax` provides classification and distillation losses as JAX functions. They work
under `jit`, `grad` and `vmap`, on the CPU and on NVIDIA GPUs. They stay accurate for
confident predictions, where the standard formulas round small losses and gradients to
zero. `libsdca.optax` offers the same computation behind the signatures of optax's losses.
The [technical report](https://mlapin.github.io/libsdca/report/) compares their speed with
JAX and optax.

## Installation

```bash
pip install 'libsdca[jax]'       # CPU
pip install 'libsdca[jax-cuda]'  # Linux with NVIDIA GPUs
```

This needs JAX 0.4.35 or later. The CPU kernels compile on first use
([build tools](#build-tools)). For CUDA:

- The extra installs CUDA 13 and Triton. It needs Python 3.11 or later and NVIDIA driver
  580 or later.
- On Python 3.12 or later it also installs jax-triton, which launches the kernels. Without
  jax-triton, a small launcher is compiled on first use, and that needs a C++17 compiler.
- The kernels need the `ptxas` of CUDA 13 that comes with `jax[cuda13]`. If an older CUDA
  toolkit's `ptxas` comes first on `PATH`, put `site-packages/nvidia/cu13/bin` before it.

## Quick start

```python
import jax
import jax.numpy as jnp
from libsdca.jax import cross_entropy

logits = jnp.array([[2., 0., -1.], [0., 1., 3.]])
labels = jnp.array([0, 2])
value, gradient = jax.jit(jax.value_and_grad(cross_entropy))(logits, labels)
print(value, gradient)
```

## Losses

| Function | Loss | Target |
| --- | --- | --- |
| [`cross_entropy`](jax/losses.md#cross_entropy) | Softmax cross-entropy | Class labels or class probabilities |
| [`topk_cross_entropy`](jax/losses.md#topk_cross_entropy) | Cross-entropy for top-*k* error | Class labels |
| [`multiclass_hinge_loss`](jax/losses.md#multiclass_hinge_loss) | Multiclass SVM loss | Class labels |
| [`topk_hinge_loss`](jax/losses.md#topk_hinge_loss) | Top-*k* SVM loss | Class labels |
| [`proximal_cross_entropy`](jax/losses.md#proximal_cross_entropy) | Moreau envelope of cross-entropy | Class labels |
| [`multilabel_cross_entropy`](jax/losses.md#multilabel_cross_entropy) | Cross-entropy for a set of correct classes | Boolean mask of the correct classes |
| [`multilabel_hinge_loss`](jax/losses.md#multilabel_hinge_loss) | Multilabel SVM loss | Boolean mask of the correct classes |
| [`distillation_loss`](jax/losses.md#distillation_loss) | Distillation from a teacher | Teacher logits |
| [`proximal_distillation_loss`](jax/losses.md#proximal_distillation_loss) | Moreau envelope of the distillation loss | Teacher logits |

## Guides

| Page | Questions it answers |
| --- | --- |
| [Losses](jax/losses.md) | What are the signatures, parameters and shapes? How does each loss compare with optax? Which errors can a call raise? |
| [optax drop-ins](jax/optax.md) | How do I try the losses in code that calls optax? Where do the results differ from optax? |
| [Log-softmax and softmax](jax/softmax.md) | When should I use the drop-ins for `jax.nn.log_softmax` and `jax.nn.softmax`? |
| [Backends and precision](jax/backends.md) | What runs on the CPU and on CUDA? What do `backend` and `precision` do? Which path does my call take? |
| [Transformations and memory](jax/transformations.md) | Does it work with `jit`, `grad`, `vmap`, higher derivatives, `jax.checkpoint` and `jax.shard_map`? When is the gradient written into the logits? |

Topics shared with the other interfaces: [loss definitions](reference/losses.md),
[masked classes](notes/masked-classes.md), [precision](notes/precision.md),
[known limits](notes/limits.md) and [errors](reference/errors.md).

## Things to know

- **Class axis.** The classes are on `axis=-1` by default. PyTorch uses dimension 1.
- **Keywords.** Everything after the logits and the target is keyword-only.
- **`k` has no default.** The top-*k* losses need it, as in `topk_hinge_loss(z, y, k=2)`.
- **Static arguments.** Under `jit`, `k`, `gamma` and `temperature` must be static: close
  over them or mark them static ([details](jax/transformations.md#static-arguments)).
- **No silent fallback.** `backend="auto"` runs libsdca's kernels. Where no kernel can
  compute a call, it raises `NotImplementedError` with a message that names
  `backend="composed"` ([backends](jax/backends.md)).
- **Derivatives.** The kernels compute first derivatives in reverse mode. Higher orders and
  forward mode need `backend="composed"`
  ([details](jax/transformations.md#higher-derivatives-and-forward-mode)).

## Build tools

The CPU kernels compile on first use, which needs a C++17 compiler. The first call can take
a few minutes, and later calls load the cached result. Without a compiler the losses still
work: they run the same kernels from the prebuilt library in the wheel, after one
`RuntimeWarning`. See [Build tools](jax/backends.md#build-tools) for the details and for
the environment variables that control the build.
