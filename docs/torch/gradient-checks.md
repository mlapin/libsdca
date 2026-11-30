[Documentation](../README.md) › [PyTorch](../TORCH.md) › Gradient checks

# Gradient checks

Two functions test the gradient that a loss returns for its logits.

| Function | What it does | When to use it |
| --- | --- | --- |
| [`check_cross_entropy_gradient`](#check_cross_entropy_gradient) | Compares the gradient of a cross-entropy loss on your logits with an accurate reference, entry by entry. | On batches of a training run, to see whether the loss loses gradient entries. |
| [`check_loss`](#check_loss) | Calls a loss on built-in test inputs and checks properties that a correct gradient has. | On any loss you wrote or took from another library, before you train with it. |

Both need only PyTorch and libsdca, with no other package. Both run on CPU and CUDA.
[examples/python/gradient_checks](../../examples/python/gradient_checks/README.md) shows them
in a training loop.

## `check_cross_entropy_gradient`

```text
check_cross_entropy_gradient(logits, target, loss=None, *, weight=None, ignore_index=-100,
                             reduction=None, label_smoothing=0.0, tolerance=1.0, worst=5,
                             margins=(0, 4, 8, 16, 32, 64, 128)) -> GradientReport
```

```python
import torch
from libsdca.torch import check_cross_entropy_gradient

logits = torch.tensor([[0.0, -20.0], [0.0, -2.0]])
labels = torch.tensor([0, 0])
report = check_cross_entropy_gradient(logits, labels)  # checks F.cross_entropy by default
print(report)
```

```text
Gradient check: 2 examples x 2 classes (float32, reduction 'mean') against cross-entropy in float64 work, rounded once
  entries                       4
  lost (0, reference nonzero)   1
  wrong sign                    0
  not finite                    0
  beyond 1 ulp                  2
  largest error (ulps)          8.146e+08
  margin z_y - max_{j != y} z_j:
    range           examples      lost  wrong sign    beyond    max ulps
    [0, 4)                 1         0           0         1           7
    [16, 32)               1         1           0         1   8.146e+08
  worst examples:
    example 0: label 0, margin 20, 8.146e+08 ulps at class 0 (0, reference -1.0305768e-09), 1 lost
    example 1: label 0, margin 2, 7 ulps at class 0 (-0.059601486, reference -0.05960146), 0 lost
```

The first example is a confident prediction. PyTorch's loss returns zero for the gradient
of its label, where the exact value is about −1e-9.

### How it works

1. The function calls your loss on a copy of the logits and takes its gradient.
2. It computes the same gradient with libsdca's cross-entropy in `float64` arithmetic and
   rounds it once to the dtype of the logits. This is the reference.
3. It compares the two gradients entry by entry and counts the differences.

### What it supports

- **Losses:** any callable `loss(logits, target)` that computes cross-entropy. This includes
  `F.cross_entropy`, a `CrossEntropyLoss` module, a hand-written formula and a compiled
  function. The reference is cross-entropy, so another loss, such as a hinge or a focal
  loss, would differ from it everywhere. Use [`check_loss`](#check_loss) for those.
- **Targets and options:** class labels or class probabilities, with class weights,
  `ignore_index`, label smoothing and any reduction.
- **Logits:** `(C,)`, `(N, C)` or `(N, C, d1, ...)` in any floating-point dtype. For
  `float64` logits the reference has the precision of the loss itself, so it is accurate to
  a few ulps and not exactly rounded.
- **Side effects:** none. The call writes nothing to the logits, their `.grad` or the model.
  It works under `torch.no_grad()` and `torch.inference_mode()`.

### Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `logits`, `target` | | The logits as your loss receives them, with classes on dimension 1, and their targets. |
| `loss` | `None` | The loss to check. `None` checks `torch.nn.functional.cross_entropy`. |
| `weight`, `ignore_index`, `label_smoothing` | `None`, `-100`, `0.0` | The options that your loss uses, so that the reference computes the same loss. A loss that you pass applies them itself. |
| `reduction` | `None` | The reduction that your loss uses. `None` assumes `"mean"` for a loss that returns a scalar and `"none"` otherwise. Pass `"sum"` for a loss that sums. |
| `tolerance` | `1.0` | An entry counts as `beyond` when it is more than this many ulps from the reference. |
| `worst` | `5` | The number of examples with the largest errors that the report lists. |
| `margins` | `(0, 4, 8, 16, 32, 64, 128)` | The edges of the margin bins in the table of the report. |

Three terms of the report:

- **Example:** one vector of class scores with its target. This is one sample of `(N, C)`
  logits, or one position of one sample of `(N, C, d1, ...)` logits.
- **Margin:** the logit of an example's label minus its largest other logit. A large margin
  is a confident, correct prediction. The report groups the examples by margin because
  cross-entropy implementations lose accuracy as the margin grows.
- **Ulp** (unit in the last place): the distance between neighboring values of the logits'
  dtype. A correctly rounded entry is 0 ulps off, and the next representable value is 1 ulp
  off.

### The report

`print(report)` shows the table above. The same numbers are fields of `GradientReport`:

| Field | Meaning |
| --- | --- |
| `examples`, `classes`, `entries` | The examples compared, their classes and the gradient entries (their product). |
| `ignored`, `invalid` | Examples left out: those with the ignored label, and those whose reference is not finite, such as `NaN` logits. |
| `lost` | Entries that are exactly zero where the reference is not. |
| `wrong_sign`, `not_finite` | Entries with the opposite sign of the reference, and entries that are not finite. Both should be zero. |
| `max_ulps`, `beyond` | The largest error in ulps, and the number of entries more than `tolerance` ulps off. |
| `bins` | The same counts for each margin bin. |
| `worst` | The examples with the largest errors. Each has its `index`, `label`, `margin`, `max_ulps` and `lost` count, and the `entry` of the largest error with its `value` and `reference`. |

How to read it:

- **Lost entries at large margins** are gradients of confident predictions that the loss
  rounds to zero. `libsdca.torch.CrossEntropyLoss` keeps them and takes the same arguments.
- **A warning about the scale** means that the whole gradient is far from the reference. The
  usual cause is a `reduction` that does not match the loss.
- **Mixed precision:** call the check inside the same autocast block as the loss, with the
  logits in the dtype that the loss receives.

### Cost

A check runs your loss forward and backward once, and the reference once. It holds two
gradients of the size of the logits. For a loss that you pass, it also holds a copy of the
logits, and a copy of probability targets. Checking every few hundred steps is enough to
follow a run.

## `check_loss`

```text
check_loss(loss, *, kind="cross_entropy",
           dtypes=(torch.float32, torch.bfloat16, torch.float16), device="cpu",
           strict=False) -> LossReport
```

```python
import torch
from libsdca.torch import check_loss, distillation_loss

print(check_loss(torch.nn.functional.cross_entropy))  # a table of invariants by dtype
check_loss(my_loss, strict=True)                      # AssertionError listing the failures
check_loss(distillation_loss, kind="distillation", device="cuda")
```

### How it works

The function builds test logits in each dtype: random values, masked classes, confident
predictions and extreme magnitudes. It calls the loss on them and checks that the gradient
has the properties listed below. The exact gradient has these properties, so a failure is an
error of the implementation. No reference loss is involved, so it works for any loss.

### Parameters

| Parameter | Default | Meaning |
| --- | --- | --- |
| `loss` | | Any callable `loss(logits, target)`: a function, a module or a compiled function. It may return a scalar or one loss per example. |
| `kind` | `"cross_entropy"` | What the loss computes. It selects the invariants. |
| `dtypes` | `float32`, `bfloat16`, `float16` | The dtypes of the test logits. A loss that raises for a dtype fails that dtype. |
| `device` | `"cpu"` | The device of the test logits. |
| `strict` | `False` | `True` raises an `AssertionError` that lists the failed invariants, for use in a test suite. |

| `kind` | The loss |
| --- | --- |
| `"cross_entropy"` | `loss(logits, labels)` is cross-entropy without class weights or label smoothing. |
| `"labels"` | `loss(logits, labels)` is any loss that does not change when a constant is added to all the logits of an example, such as a hinge or a top-*k* loss. It is called with 10 or more classes. |
| `"distillation"` | `loss(student_logits, teacher_logits)` is a distillation loss. |

### Invariants

| Invariant | Kinds | What must hold |
| --- | --- | --- |
| `zero_sum` | all | The gradient of each example sums to zero, up to rounding ([Row sums](../notes/limits.md#row-sums)). |
| `confident_rows` | `cross_entropy` | For a confident prediction, the gradient of the label stays nonzero, has the right sign and is within 4 ulps of the exact value, for as long as the exact value is representable. |
| `identical` | `distillation` | Equal student and teacher logits give an exactly zero gradient. |
| `shift` | all | Adding a constant to all the logits of an example changes the loss and the gradient by no more than rounding. |
| `extremes` | all | Finite logits of very large magnitude give a finite loss and gradient where the exact loss is finite. |
| `single_finite` | all | An example whose classes are all masked except the label gives a finite loss and gradient. Both are zero for cross-entropy and distillation. |

### The report

`LossReport` has `passed`, the tuple `failures`, and `invariants` with one entry per
invariant and dtype (`name`, `dtype`, `passed`, `detail`). For `confident_rows`,
`LossReport.confident_rows` also gives two margins per dtype: `first_lost`, where the loss
first returns zero, and `underflow`, where the exact value becomes too small for the dtype.

libsdca's `cross_entropy` and `distillation_loss` pass every invariant.
`torch.nn.functional.cross_entropy` fails `zero_sum` and `confident_rows`: it loses the
gradient of the label long before the exact value underflows.
