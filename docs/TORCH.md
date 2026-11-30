# PyTorch

[Documentation](README.md) · [Shared reference](API.md)

`libsdca.torch` provides classification and distillation losses as PyTorch functions and
modules. They work with autograd on CPU and CUDA, in `float16`, `bfloat16`, `float32` and
`float64`. They stay accurate for confident predictions, where the standard formulas round
small losses and gradients to zero.

## Installation

```bash
pip install 'libsdca[torch]'
```

This needs PyTorch 2.1 or later. The CPU kernels compile on first use
([build tools](#build-tools)).

## Quick start

```python
import torch
from libsdca.torch import CrossEntropyLoss, TopKHingeLoss

logits = torch.randn(16, 10, requires_grad=True)
labels = torch.randint(0, 10, (16,))
CrossEntropyLoss()(logits, labels).backward()   # same arguments as torch.nn.CrossEntropyLoss
TopKHingeLoss(k=2)(logits, labels).backward()   # top-2 SVM loss
```

## What is in the package

| Function | Module | What it is |
| --- | --- | --- |
| `cross_entropy` | `CrossEntropyLoss` | [A drop-in for PyTorch's cross-entropy](torch/cross-entropy.md) |
| `topk_cross_entropy`, `topk_hinge_loss` | `TopKCrossEntropyLoss`, `TopKHingeLoss` | [Losses for top-*k* error](torch/losses.md#topk_cross_entropy) |
| `multiclass_hinge_loss` | `MulticlassHingeLoss` | [The multiclass SVM loss](torch/losses.md#multiclass_hinge_loss) |
| `multilabel_cross_entropy`, `multilabel_hinge_loss` | `MultilabelCrossEntropyLoss`, `MultilabelHingeLoss` | [Losses for sets of correct classes](torch/losses.md#multilabel_cross_entropy) |
| `distillation_loss` | `DistillationLoss` | [Distillation from teacher logits](torch/distillation.md) |
| `proximal_cross_entropy`, `proximal_distillation_loss` | `ProximalCrossEntropyLoss`, `ProximalDistillationLoss` | [Moreau envelopes of the two](torch/losses.md#proximal_cross_entropy) |
| `linear_cross_entropy` | `LinearCrossEntropyLoss` | [A linear head and cross-entropy without the logits](torch/linear-cross-entropy.md) |
| `log_softmax`, `softmax` | `LogSoftmax`, `Softmax` | [Drop-ins for PyTorch's functions](torch/softmax.md) |
| `check_cross_entropy_gradient`, `check_loss` | | [Checks of the gradient of any loss](torch/gradient-checks.md) |
| `explain_backend` | | [Reports the path that a call takes](torch/backends.md#which-path-does-a-call-take) |

## Guides

| Page | Questions it answers |
| --- | --- |
| [Losses](torch/losses.md) | What are the signatures, parameters and shapes? How does each loss compare with PyTorch's? Which errors can a call raise? |
| [Cross-entropy as a drop-in](torch/cross-entropy.md) | How do I try it in my model? What matches PyTorch and what differs? |
| [Linear layer and cross-entropy](torch/linear-cross-entropy.md) | How do I train a large-vocabulary head without its logits? |
| [Distillation](torch/distillation.md) | How do I pass teacher logits? How does it compare with `kl_div`? |
| [Log-softmax and softmax](torch/softmax.md) | When should I use the drop-ins? |
| [Gradient checks](torch/gradient-checks.md) | Does my loss lose gradients on my data? Is my own loss implemented correctly? |
| [Devices, backends and precision](torch/backends.md) | What runs on CPU and CUDA? What does `backend` do? What does `precision` do? |
| [Memory](torch/memory.md) | When is the gradient written into the logits? What does the warning about referenced logits mean? |
| [Compilation and transformations](torch/compilation.md) | Does it work with `torch.compile`, `torch.func`, second derivatives and distributed training? |

Topics shared with the other interfaces: [loss definitions](reference/losses.md),
[masked classes](notes/masked-classes.md), [precision](notes/precision.md) and
[known limits](notes/limits.md).

## Things to know

- **Class dimension:** classes are on dimension 1, or on dimension 0 for 1-D logits, as in
  `F.cross_entropy`.
- **Parameters belong to their loss.** `TopKHingeLoss(k=2)` takes `k`; `CrossEntropyLoss`
  does not. The top-*k* losses have no default `k`. Options are keyword-only.
- **Backends:** the default never falls back silently. Where no kernel can compute a call,
  it raises `NotImplementedError` that names `backend="composed"`.
- **Derivatives:** the kernels are first order. Use `backend="composed"` for second
  derivatives and forward mode.
- **Distillation** takes raw logits for the student and the teacher, and applies no
  temperature-squared factor.
- **Evaluation:** wrap the loss in `torch.no_grad()` when you only need its value.

## Build tools

On first use, libsdca compiles its CPU kernels for the installed PyTorch and caches them.
This needs a C++17 compiler and the Python headers, and the first call can take a few
minutes.

Without them the losses still work. They run the same kernels from the prebuilt library,
with more overhead per call, and warn once. The details and the switch
`SDCA_CPU_EXTENSION` are in [Build tools](torch/backends.md#build-tools).

## Examples and measurements

- Runnable scripts and Colab notebooks are in
  [examples/python](../examples/python/README.md).
- The [technical report](https://mlapin.github.io/libsdca/report/) compares accuracy, speed
  and memory with eager and compiled PyTorch.
