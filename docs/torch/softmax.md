[Documentation](../README.md) › [PyTorch](../TORCH.md) › Log-softmax and softmax

# Log-softmax and softmax

`log_softmax`, `softmax` and the modules `LogSoftmax` and `Softmax` take the arguments of
their counterparts in `torch.nn.functional` and `torch.nn`. They are drop-ins for models
that compute a loss from log-probabilities:

```python
import torch.nn.functional as F
from libsdca.torch import log_softmax

loss = F.nll_loss(log_softmax(logits, dim=1), labels)
```

## When to use them

When one class dominates, PyTorch rounds its log-probability to zero and returns a zero
gradient for it. A model trained with `nll_loss(log_softmax(x), y)` then stops learning from
its confident predictions. The drop-ins keep the value and the gradient. `softmax` returns
PyTorch's values with an accurate gradient.

If the loss is a cross-entropy, call [`cross_entropy`](cross-entropy.md) instead. It is
accurate too, and it does less work.

## Signatures

```text
log_softmax(input, dim=None, dtype=None)
softmax(input, dim=None, dtype=None)
LogSoftmax(dim=None)(input)
Softmax(dim=None)(input)
```

| Parameter | Default | Meaning |
| --- | --- | --- |
| `input` | | A floating-point tensor on any device. |
| `dim` | `None` | The dimension of the classes. `None` picks PyTorch's implicit dimension, with PyTorch's deprecation warning. |
| `dtype` | `None` | Casts the input to this dtype first, as in PyTorch. |

## Things to know

- **Derivatives:** any order in reverse mode. Forward mode (`torch.func.jvp`, `hessian`)
  works in eager mode. `torch.func.vmap` and `torch.compile` are supported.
- **Mixed precision:** 16-bit inputs are computed in `float32` and rounded once. Under CUDA
  autocast they return `float32`, as PyTorch does.
- **Accuracy:** values and gradients are within a few eps of the exact results
  ([Known limits](../notes/limits.md#log-softmax-and-softmax-drop-ins)).
- **Speed:** the drop-ins do more work per call than PyTorch's functions.
- **Distillation:** `kl_div` of two `log_softmax` outputs of equal logits gives a gradient
  of rounding size, not an exact zero. Use [`distillation_loss`](distillation.md).
