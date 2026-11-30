[Documentation](../README.md) › [PyTorch](../TORCH.md) › Linear layer and cross-entropy

# Linear layer and cross-entropy without the logits

A language-model head computes one logit for every token and every vocabulary entry. This
matrix is often the largest tensor of a training step. `linear_cross_entropy` computes

```python
cross_entropy(F.linear(hidden, weight, bias), target)
```

in chunks of examples, and never holds the full matrix of logits.

```python
from libsdca.torch import linear_cross_entropy

hidden = model.body(tokens)                                        # (batch, time, features)
loss = linear_cross_entropy(hidden, model.lm_head.weight, labels)  # labels (batch, time)
loss.backward()
```

## Signature

```text
linear_cross_entropy(hidden, weight, target, bias=None, *, class_weight=None,
                     ignore_index=-100, reduction="mean", label_smoothing=0.0,
                     backend="auto", precision=None, chunk_bytes=None, recompute=False)
LinearCrossEntropyLoss(class_weight=None, *, ...)(hidden, weight, target, bias=None)
```

| Parameter | Default | Meaning |
| --- | --- | --- |
| `hidden` | | The features that enter the layer. The last dimension is the feature dimension. |
| `weight` | | The weight of the linear layer, of shape `(classes, features)`. |
| `target` | | Class labels of the shape of `hidden` without its last dimension, or class probabilities. |
| `bias` | `None` | The bias of the linear layer, of shape `(classes,)`. |
| `class_weight` | `None` | Class weights, as `weight` of `cross_entropy`. |
| `ignore_index` | `-100` | Examples with this label contribute no loss and no gradient. |
| `reduction` | `"mean"` | `"mean"`, `"sum"` or `"none"`. |
| `label_smoothing` | `0.0` | As in `cross_entropy`. |
| `chunk_bytes` | `None` | The memory budget for the logits of one chunk, in bytes. By default a chunk holds about 256 MiB of logits, and at least 2,048 examples. |
| `recompute` | `False` | Whether backward recomputes the logits (see below). |
| `backend`, `precision` | `"auto"`, `None` | As for the [other losses](losses.md#common-parameters). |

## Memory or speed: `recompute`

The loss needs the logits of each chunk twice, once for the value and once for the
gradients. The `recompute` option decides when the second use happens.

| `recompute` | What happens | Tradeoff |
| --- | --- | --- |
| `False` (default) | The forward pass computes the gradients together with the loss, chunk by chunk. | Fewer matrix products. The gradients of `hidden` and of the parameters are held from forward to backward. |
| `True` | Nothing is stored. Backward computes the logits of each chunk again. | Least memory, one more matrix product per chunk. |

`reduction="none"` and `float16` inputs always recompute in backward.

## Things to know

- **Probability targets** are as large as the logits, so the logits are computed in full.
  Label smoothing with class labels still avoids them.
- **`GradScaler`:** pass `recompute=True`. The gradient is then computed with the scaled
  loss, which keeps the small entries that loss scaling is meant to protect.
- **Invalid examples on CUDA:** a label outside the classes or a nonfinite logit makes the
  mean or sum, and every parameter gradient, `NaN`.
- **Results** are those of [`cross_entropy`](cross-entropy.md) on the full logits, up to
  rounding.
