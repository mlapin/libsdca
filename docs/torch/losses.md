[Documentation](../README.md) › [PyTorch](../TORCH.md) › Losses

# Loss functions and modules

Every loss in `libsdca.torch` is a function and a module with the same options. All of them
work with autograd on CPU and CUDA, in `float16`, `bfloat16`, `float32` and `float64`.

| Loss | Function | Module | Target |
| --- | --- | --- | --- |
| [Cross-entropy](#cross_entropy) | `cross_entropy` | `CrossEntropyLoss` | Class labels or class probabilities |
| [Top-*k* cross-entropy](#topk_cross_entropy) | `topk_cross_entropy` | `TopKCrossEntropyLoss` | Class labels |
| [Multiclass hinge](#multiclass_hinge_loss) | `multiclass_hinge_loss` | `MulticlassHingeLoss` | Class labels |
| [Top-*k* hinge](#topk_hinge_loss) | `topk_hinge_loss` | `TopKHingeLoss` | Class labels |
| [Proximal cross-entropy](#proximal_cross_entropy) | `proximal_cross_entropy` | `ProximalCrossEntropyLoss` | Class labels |
| [Multilabel cross-entropy](#multilabel_cross_entropy) | `multilabel_cross_entropy` | `MultilabelCrossEntropyLoss` | Boolean mask of the correct classes |
| [Multilabel hinge](#multilabel_hinge_loss) | `multilabel_hinge_loss` | `MultilabelHingeLoss` | Boolean mask of the correct classes |
| [Distillation](#distillation_loss) | `distillation_loss` | `DistillationLoss` | Teacher logits |
| [Proximal distillation](#proximal_distillation_loss) | `proximal_distillation_loss` | `ProximalDistillationLoss` | Teacher logits |
| [Linear layer and cross-entropy](linear-cross-entropy.md) | `linear_cross_entropy` | `LinearCrossEntropyLoss` | Class labels or class probabilities |

The formulas are in [Loss definitions](../reference/losses.md).

## Functions and modules

A module takes the options of its function, and its `forward` takes the two tensors:

```python
from libsdca.torch import TopKHingeLoss, topk_hinge_loss

loss = topk_hinge_loss(logits, target, k=2, gamma=0.5)
loss = TopKHingeLoss(k=2, gamma=0.5)(logits, target)   # the same loss
```

Options are keyword-only. The one exception is the `weight` of cross-entropy, which can be
passed by position as in PyTorch. Class weights of a module are a buffer, so `.to()` moves
them with the module.

## Common parameters

Each loss lists its own parameters below. These are shared:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `weight` | `None` | Class weights, one nonnegative value per class. The loss of each example is multiplied by the weight of its label. Single-label losses only. |
| `ignore_index` | `None` (`-100` for `cross_entropy`) | Examples with this label contribute no loss and no gradient. Single-label losses only. |
| `reduction` | `"mean"` | `"mean"`, `"sum"`, or `"none"` for one loss per example. With class weights, the mean divides by the sum of the label weights, as in PyTorch. |
| `dim` | `None` | The class dimension. `None` means 1, or 0 for 1-D logits, as in `F.cross_entropy`. `cross_entropy` has no `dim` and always uses this default. |
| `backend` | `"auto"` | `"auto"` and `"kernel"` run libsdca's kernels. `"composed"` runs PyTorch operations. See [Devices and backends](backends.md). |
| `precision` | `None` | The arithmetic of the computation: `None`, `"float32"` or `"float64"`. See [Precision](backends.md#precision). |
| `reuse_logits` | `True` | Lets backward write the gradient into the memory of the logits when nothing else uses them. See [Memory](memory.md). |

## Shapes

`N` is the number of examples and `C` the number of classes, as in the PyTorch documentation.

| Tensor | Shape |
| --- | --- |
| Logits | `(C,)`, `(N, C)` or `(N, C, d1, ...)`, contiguous or not |
| Class labels | `()`, `(N,)` or `(N, d1, ...)`, of any integer dtype |
| Class probabilities, multilabel mask, teacher logits | The shape of the logits |
| Output | A scalar. With `reduction="none"`, the shape of the class labels. |

A target of the wrong kind raises `TypeError`.

## `cross_entropy`

```text
cross_entropy(input, target, weight=None, *, ignore_index=-100, reduction="mean",
              label_smoothing=0.0, backend="auto", precision=None, reuse_logits=True)
CrossEntropyLoss(weight=None, *, ...)(input, target)
```

Softmax cross-entropy. It takes the arguments of `torch.nn.functional.cross_entropy` and
stays accurate for confident predictions. See
[Cross-entropy as a drop-in](cross-entropy.md) for what matches PyTorch and what differs.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `target` | | Class labels, or class probabilities as a floating-point tensor of the logits' shape. |
| `label_smoothing` | `0.0` | A value from 0 to 1 that mixes the target with the uniform distribution. |

## `topk_cross_entropy`

```text
topk_cross_entropy(logits, target, *, k, weight=None, ignore_index=None,
                   reduction="mean", dim=None, backend="auto", precision=None,
                   reuse_logits=True)
TopKCrossEntropyLoss(*, k, ...)(logits, target)
```

A cross-entropy for top-*k* error, where a prediction counts as correct when the label is
among the *k* highest scores. With `k=1` it is `cross_entropy`.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `k` | required | An integer from 1 to the number of classes minus one. |

## `multiclass_hinge_loss`

```text
multiclass_hinge_loss(logits, target, *, gamma=0.0, weight=None, ignore_index=None,
                      reduction="mean", dim=None, backend="auto", precision=None,
                      reuse_logits=True)
MulticlassHingeLoss(*, gamma=0.0, ...)(logits, target)
```

The multiclass SVM loss of Crammer and Singer: the label must beat the best other class by
a margin of 1. The loss and its gradient are zero for every example that meets the margin.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `gamma` | `0.0` | Smoothing. `0` is the nonsmooth hinge. A positive value rounds the kink, so the gradient is continuous. |

**Compared with PyTorch:** `F.multi_margin_loss` averages the hinge terms of all classes.
This loss takes the largest one, as `optax.losses.multiclass_hinge_loss` does.

## `topk_hinge_loss`

```text
topk_hinge_loss(logits, target, *, k, variant="beta", gamma=0.0, weight=None,
                ignore_index=None, reduction="mean", dim=None, backend="auto",
                precision=None, reuse_logits=True)
TopKHingeLoss(*, k, variant="beta", gamma=0.0, ...)(logits, target)
```

The top-*k* SVM loss, for top-*k* error. It averages over the *k* classes that compete
hardest with the label, so a single class that scores above the label costs less than in
the multiclass hinge. With `k=1` it is `multiclass_hinge_loss`.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `k` | required | An integer from 1 to the number of classes minus one. |
| `variant` | `"beta"` | `"beta"` averages the *k* largest hinge terms. `"alpha"` takes the hinge of their average. |
| `gamma` | `0.0` | Smoothing, as for `multiclass_hinge_loss`. |

## `proximal_cross_entropy`

```text
proximal_cross_entropy(logits, target, *, gamma=1.0, weight=None, ignore_index=None,
                       reduction="mean", dim=None, backend="auto", precision=None,
                       reuse_logits=True)
ProximalCrossEntropyLoss(*, gamma=1.0, ...)(logits, target)
```

The Moreau envelope of cross-entropy: a smoothed cross-entropy whose gradient comes from a
proximal step on the logits ([definition](../reference/losses.md#proximal-losses)).

| Parameter | Default | Meaning |
| --- | --- | --- |
| `gamma` | `1.0` | The step of the envelope, positive. As it goes to zero, the loss tends to cross-entropy. |

## `multilabel_cross_entropy`

```text
multilabel_cross_entropy(logits, target, *, reduction="mean", dim=None, backend="auto",
                         precision=None, reuse_logits=True)
MultilabelCrossEntropyLoss(...)(logits, target)
```

Cross-entropy for examples with a set of correct classes. The target distribution is
uniform over the correct classes of each example.

| Parameter | Meaning |
| --- | --- |
| `target` | A boolean mask of the logits' shape that marks the correct classes. Each example needs at least one. |

**Compared with PyTorch:** it equals `F.cross_entropy` with a probability target that is
uniform over the correct classes. `BCEWithLogitsLoss` treats each class as a separate
yes-or-no decision. This loss uses one softmax over the classes, so it ranks them against
each other.

## `multilabel_hinge_loss`

```text
multilabel_hinge_loss(logits, target, *, gamma=0.0, reduction="mean", dim=None,
                      backend="auto", precision=None, reuse_logits=True)
MultilabelHingeLoss(*, gamma=0.0, ...)(logits, target)
```

The multilabel SVM loss: the lowest-scored correct class must beat the highest-scored
other class by a margin of 1.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `target` | | A boolean mask of the logits' shape. Each example needs a correct class and a class that is not correct. |
| `gamma` | `0.0` | Smoothing, as for `multiclass_hinge_loss`. |

**Compared with PyTorch:** `F.multilabel_margin_loss` sums a hinge term over every pair of
a correct and another class. This loss takes the single worst pair.

## `distillation_loss`

```text
distillation_loss(student, teacher, *, temperature=1.0, reduction="mean", dim=None,
                  backend="auto", precision=None, reuse_logits=True)
DistillationLoss(*, temperature=1.0, ...)(student, teacher)
```

The cross-entropy between the teacher's and the student's distributions at a temperature.
Both inputs are raw logits. See [Distillation](distillation.md).

| Parameter | Default | Meaning |
| --- | --- | --- |
| `temperature` | `1.0` | Positive. Both sets of logits are divided by it. |

## `proximal_distillation_loss`

```text
proximal_distillation_loss(student, teacher, *, temperature=1.0, gamma=1.0,
                           reduction="mean", dim=None, backend="auto", precision=None,
                           reuse_logits=True)
ProximalDistillationLoss(*, temperature=1.0, gamma=1.0, ...)(student, teacher)
```

The Moreau envelope of `distillation_loss`, with the step `gamma` as for
`proximal_cross_entropy`.

## Errors

| Problem | Result |
| --- | --- |
| An argument of the wrong type, such as integer logits or `k=2.0` | `TypeError` |
| An invalid value, shape or option, such as `k=0` or `precision="fp32"` | `ValueError` |
| A parameter that the loss does not take, such as `k` for `cross_entropy` | `TypeError` |
| A label outside the classes | `IndexError` on the CPU. A `NaN` example on CUDA and in compiled composed calls. |
| `NaN` or `+inf` logits, invalid class weights | `NaN` for the affected examples, and for a mean or sum over them |
| No kernel for the call | `NotImplementedError` that names `backend="composed"` ([backends](backends.md)) |

Arguments are checked in module constructors as well as in calls. Data values are never
checked on the host, so a bad value costs no synchronization with the GPU.

A logit of `-inf` is not an error: it masks its class
([Masked classes](../notes/masked-classes.md)).
