[Documentation](../README.md) › [Python](../PYTHON.md) › Losses and gradients on arrays

# Losses and gradients on arrays

Shapes are written with `n` examples, `d` features and `m` classes. Class labels start at 0.

```python
import numpy as np
import libsdca

rng = np.random.default_rng(0)
scores = rng.normal(size=(4, 5))               # 4 examples, 5 classes
labels = np.array([0, 3, 1, 4])
values, gradients = libsdca.loss_and_grad(scores, labels, libsdca.TopKHinge(k=2, gamma=0.5))

teacher = rng.normal(size=(4, 5))
values, gradients = libsdca.loss_and_grad(scores, teacher, libsdca.Distillation(temperature=2.0))
```

## `loss_and_grad`

```text
libsdca.loss_and_grad(logits, target, loss=CrossEntropy(), *, precision=None,
                      num_threads=None, check_rows=False, weight=None,
                      label_smoothing=None, ignore_index=None)
```

Computes the loss of each example and its gradient with respect to the logits. It takes
every loss of `libsdca.LOSSES`.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `logits` | Required | The scores, of shape `(n, m)` with at least two classes. |
| `target` | Required | The [targets](losses.md#targets) of the loss. |
| `loss` | `CrossEntropy()` | A loss object. |
| `precision` | `None` | The working precision ([Precision](precision.md)). |
| `num_threads` | `None` | The number of threads. `None` uses `SDCA_NUM_THREADS`, or else chooses automatically. `1` runs on the calling thread. The results do not depend on it ([threads](../notes/threads.md)). |
| `check_rows` | `False` | Raise `ValueError` for an invalid example, in place of the warning described below. |
| `weight` | `None` | Class weights: a floating-point array of shape `(m,)`, finite and nonnegative. Single-label losses only. |
| `label_smoothing` | `None` | A value from 0 to 1 that mixes the target with the uniform distribution. `CrossEntropy` only. |
| `ignore_index` | `None` | Examples with this label have a zero loss and a zero gradient. Single-label losses only. |

`weight`, `label_smoothing` and `ignore_index` follow the definitions of PyTorch's
`cross_entropy`
([options](../reference/targets.md#class-weights-label-smoothing-and-ignored-labels)).
One difference: `ignore_index` has no default here, while PyTorch's defaults to `-100`. A
loss that does not take an option raises `TypeError`.

The call returns a tuple of two arrays:

| Output | Shape | Dtype |
| --- | --- | --- |
| Loss values | `(n,)` | `float64` |
| Gradients | `(n, m)` | The dtype of the logits, as stored ([Precision](precision.md)) |

- **Masked classes.** A logit of `-inf` masks its class, for every loss
  ([masked classes](../notes/masked-classes.md)).
- **Invalid examples.** An example with a `NaN` or `+inf` logit, or with every class masked,
  cannot be computed. It gets a `NaN` loss and a `NaN` gradient, and the call issues one
  `InvalidRowsWarning`. The other examples keep their results. With `check_rows=True` the
  call raises `ValueError` instead.
- **Labels out of range** raise `ValueError` with PyTorch's message, such as
  `Target 7 is out of bounds.`
- **Nonsmooth hinges** have no unique gradient at their kinks. The library returns the
  average of the one-sided gradients there
  ([kinks](../reference/losses.md#kinks-of-the-nonsmooth-hinges)).

## `coordinate_update`

```text
libsdca.coordinate_update(logits, target, loss=CrossEntropy(), *, previous=None, C=1.0,
                          norm2=1.0, precision=None, num_threads=None)
```

Takes one exact SDCA step on the dual variables of each example and returns the new dual
variables. The result is not a gradient.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `logits` | Required | The current scores, of shape `(n, m)`, finite. |
| `target` | Required | Class labels, label sets, or `Probabilities` for `CrossEntropy`. |
| `loss` | `CrossEntropy()` | A loss object that `fit` trains. |
| `previous` | `None` | The current dual variables, of shape `(n, m)`. They must be feasible for the loss, as the `dual` of a fit is. `None` means zeros. |
| `C` | `1.0` | The loss weight, positive. |
| `norm2` | `1.0` | The squared norm of each example: a positive scalar, or an array of shape `(n,)`. |
| `precision` | `None` | The working precision, as in `loss_and_grad`. |
| `num_threads` | `None` | The number of threads, as in `loss_and_grad`. |

It returns an array of shape `(n, m)` in the dtype of the logits.

## Errors

| Exception or warning | Raised for |
| --- | --- |
| `TypeError` | An argument of the wrong type, such as floating-point labels. A parameter or option that the loss does not take. A sparse matrix: pass `X.toarray()`. |
| `ValueError` | An invalid value or shape, a label out of range, a loss that `fit` does not train, or an invalid example with `check_rows=True`. |
| `RuntimeError` | A failure of the native computation. |
| `InvalidRowsWarning` | Examples that `loss_and_grad` could not compute, once per call. |
| `RuntimeWarning` | A PyTorch tensor on CUDA or another device, which the NumPy interface copies to the host. It warns once. `libsdca.torch` keeps the losses on the device. |

The other interfaces report the same problems in their own way
([Errors](../reference/errors.md)).
