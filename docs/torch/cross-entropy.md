[Documentation](../README.md) › [PyTorch](../TORCH.md) › Cross-entropy as a drop-in

# Cross-entropy as a drop-in

`CrossEntropyLoss` and `cross_entropy` take the arguments of `torch.nn.CrossEntropyLoss` and
`torch.nn.functional.cross_entropy`. To try them in an existing model, change the import:

```python
from libsdca.torch import CrossEntropyLoss   # in place of: from torch.nn import CrossEntropyLoss

criterion = CrossEntropyLoss()
loss = criterion(net(features), target)      # raw logits and class labels, as before
loss.backward()
```

## What you get

The results agree with PyTorch up to rounding wherever PyTorch is accurate. They differ for
confident predictions. With two classes in `float32`, PyTorch returns a zero loss and a zero
gradient once the label leads by about 17. libsdca keeps both until they are too small for
the dtype to hold:

```python
import torch
from libsdca.torch import CrossEntropyLoss

logits = torch.tensor([[0., -20.]], requires_grad=True)
loss = CrossEntropyLoss()(logits, torch.tensor([0]))
loss.backward()
print(loss.item(), logits.grad)  # 2.061e-9, [[-2.061e-9, 2.061e-9]]
```

To see whether this matters for your model, run
[`check_cross_entropy_gradient`](gradient-checks.md) on a few batches of a training run. It
counts the gradient entries that your current loss rounds to zero.

Speed and memory are compared with eager and compiled PyTorch in the
[technical report](https://mlapin.github.io/libsdca/report/).

## What matches PyTorch and what differs

| Feature | Behavior |
| --- | --- |
| `weight`, `ignore_index`, `reduction`, `label_smoothing` | As in PyTorch, including the weighted mean. Pass the options after `weight` by keyword. |
| `size_average`, `reduce` | Not accepted. They are deprecated in PyTorch. Pass `reduction`. |
| Probability targets | A floating-point target of the logits' shape, with class weights and label smoothing as in PyTorch. A target that requires a gradient receives one. `ignore_index` must stay negative. |
| Shapes | `(C,)`, `(N, C)` and `(N, C, d1, ...)`, contiguous or not. |
| Mixed precision | 16-bit logits return a `float32` loss and 16-bit gradients. Under autocast, `float32` class weights are accepted with 16-bit logits. |
| A label outside the classes | CPU calls raise `IndexError`. CUDA calls return `NaN` for that example, without a device-side assert. |
| `NaN` or `+inf` logits | A `NaN` loss and gradient for the affected example. |
| Logits of `-inf` | They mask their class, as in PyTorch ([Masked classes](../notes/masked-classes.md)). |
| `torch.compile`, `torch.func` | Supported ([Compilation and transformations](compilation.md)). |
| Second derivatives, forward mode | Only with `backend="composed"` ([Compilation and transformations](compilation.md)). |
| Memory | Backward can write the gradient into the memory of the logits ([Memory](memory.md)). |

The full signature and the common parameters are in [Losses](losses.md#cross_entropy).

## Related drop-ins

- If your model computes its loss from `log_softmax` or `softmax`, see
  [Log-softmax and softmax](softmax.md).
- If the logits come from one large linear layer, such as a language-model head, see
  [Linear layer and cross-entropy](linear-cross-entropy.md).
