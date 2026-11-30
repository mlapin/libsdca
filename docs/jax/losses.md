[Documentation](../README.md) › [JAX](../JAX.md) › Losses

# Loss functions

Every loss in `libsdca.jax` is a function of the logits and a target. It returns a scalar,
or one loss per example. All of them work under `jit`, `grad` and `vmap`, on the CPU and on
CUDA, in `float16`, `bfloat16`, `float32` and `float64`.

| Loss | Function | Target |
| --- | --- | --- |
| [Cross-entropy](#cross_entropy) | `cross_entropy` | Class labels or class probabilities |
| [Top-*k* cross-entropy](#topk_cross_entropy) | `topk_cross_entropy` | Class labels |
| [Multiclass hinge](#multiclass_hinge_loss) | `multiclass_hinge_loss` | Class labels |
| [Top-*k* hinge](#topk_hinge_loss) | `topk_hinge_loss` | Class labels |
| [Proximal cross-entropy](#proximal_cross_entropy) | `proximal_cross_entropy` | Class labels |
| [Multilabel cross-entropy](#multilabel_cross_entropy) | `multilabel_cross_entropy` | Boolean mask of the correct classes |
| [Multilabel hinge](#multilabel_hinge_loss) | `multilabel_hinge_loss` | Boolean mask of the correct classes |
| [Distillation](#distillation_loss) | `distillation_loss` | Teacher logits |
| [Proximal distillation](#proximal_distillation_loss) | `proximal_distillation_loss` | Teacher logits |

The formulas are in [Loss definitions](../reference/losses.md#the-losses).

```python
import jax
import jax.numpy as jnp
from libsdca.jax import cross_entropy, topk_hinge_loss

logits = jnp.array([[2., 0., -1.], [0., 1., 3.]])
labels = jnp.array([0, 2])

loss = topk_hinge_loss(logits, labels, k=2, gamma=0.5)
value, gradient = jax.value_and_grad(cross_entropy)(logits, labels, label_smoothing=0.1)
```

## Common parameters

The first two arguments are the logits and the target, or the logits of the student and of
the teacher. Everything after them is keyword-only. Each loss lists its own parameters
below. These are shared:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `weight` | `None` | Class weights, one nonnegative value per class. The loss of each example is multiplied by the weight of its label. Single-label losses only. |
| `ignore_index` | `None` | Examples with this label contribute no loss and no gradient. `None` ignores no label, whereas PyTorch's `cross_entropy` ignores `-100` by default. Single-label losses only. |
| `reduction` | `"mean"` | `"mean"`, `"sum"`, or `"none"` for one loss per example. With class weights, the mean divides by the sum of the label weights. |
| `axis` | `-1` | The class axis of the logits. |
| `backend` | `"auto"` | `"auto"` and `"kernel"` run libsdca's kernels. `"composed"` runs `jax.numpy` operations. See [Backends](backends.md). |
| `precision` | `None` | The arithmetic of the computation: `None`, `"float32"` or `"float64"`. See [Precision](backends.md#precision). |

The parameters `k`, `gamma` and `temperature` must be Python numbers or concrete scalar
arrays. Under `jit` they have to be static
([Static arguments](transformations.md#static-arguments)). `weight` and `label_smoothing`
can be traced arrays.

## Shapes

There are $n$ examples and $m$ classes. An example is one vector of class scores with its
target.

| Array | Shape |
| --- | --- |
| Logits | `(m,)`, `(n, m)`, or any shape with the classes on `axis` |
| Class labels | The shape of the logits without `axis`, of any integer dtype |
| Class probabilities, multilabel mask, teacher logits | The shape of the logits |
| Output | A scalar. With `reduction="none"`, the shape of the logits without `axis`. |

The arrays can be JAX or NumPy arrays. A loss needs at least two classes. A target of the
wrong kind raises `TypeError`.

## `cross_entropy`

```text
cross_entropy(logits, target, *, weight=None, ignore_index=None, label_smoothing=0.0,
              reduction="mean", axis=-1, backend="auto", precision=None)
```

Softmax cross-entropy of class labels or class probabilities. It has the options of
PyTorch's `cross_entropy`: class weights, label smoothing and an ignored label. It stays
accurate for confident predictions.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `logits` | | Floating-point scores with the classes on `axis`. |
| `target` | | Class labels, or class probabilities as a floating-point array of the logits' shape. |
| `label_smoothing` | `0.0` | A value from 0 to 1 that mixes the target with the uniform distribution. |
| `weight`, `ignore_index`, `reduction`, `axis`, `backend`, `precision` | | See [Common parameters](#common-parameters) and [Class weights and label smoothing](#class-weights-and-label-smoothing). |

**Compared with optax:** `optax.softmax_cross_entropy_with_integer_labels` returns one loss
per example, like `reduction="none"` here. The two agree to rounding until a prediction
becomes confident. optax then rounds the loss to zero, and the gradient of the label's
logit with it. `cross_entropy` keeps both:

```python
import optax

z, y = jnp.array([[30., 0., 0.]]), jnp.array([0])
optax.softmax_cross_entropy_with_integer_labels(z, y)   # [0.]
cross_entropy(z, y, reduction="none")                   # [1.8715246e-13]
```

To keep optax's signatures, use the [optax drop-ins](optax.md).

## `topk_cross_entropy`

```text
topk_cross_entropy(logits, target, *, k, weight=None, ignore_index=None,
                   reduction="mean", axis=-1, backend="auto", precision=None)
```

A cross-entropy for top-*k* error, where a prediction counts as correct when the label is
among the *k* highest scores. With `k=1` it is `cross_entropy`.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `logits` | | Floating-point scores with the classes on `axis`. |
| `target` | | Class labels. |
| `k` | required | An integer from 1 to the number of classes minus one. |
| `weight`, `ignore_index`, `reduction`, `axis`, `backend`, `precision` | | See [Common parameters](#common-parameters). |

## `multiclass_hinge_loss`

```text
multiclass_hinge_loss(logits, target, *, gamma=0.0, weight=None, ignore_index=None,
                      reduction="mean", axis=-1, backend="auto", precision=None)
```

The multiclass SVM loss of Crammer and Singer: the label must beat the best other class by
a margin of 1. The loss and its gradient are zero for every example that meets the margin.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `logits` | | Floating-point scores with the classes on `axis`. |
| `target` | | Class labels. |
| `gamma` | `0.0` | Smoothing. `0` is the nonsmooth hinge. A positive value rounds the kink, so the gradient is continuous. |
| `weight`, `ignore_index`, `reduction`, `axis`, `backend`, `precision` | | See [Common parameters](#common-parameters). |

**Compared with optax:** with `gamma=0` and `reduction="none"` it gives the values of
`optax.losses.multiclass_hinge_loss`. This function adds the smoothing, the class weights
and the reductions.

## `topk_hinge_loss`

```text
topk_hinge_loss(logits, target, *, k, variant="beta", gamma=0.0, weight=None,
                ignore_index=None, reduction="mean", axis=-1, backend="auto",
                precision=None)
```

The top-*k* SVM loss, for top-*k* error. It averages over the *k* classes that compete
hardest with the label, so a single class that scores above the label costs less than in
the multiclass hinge. With `k=1` it is `multiclass_hinge_loss`.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `logits` | | Floating-point scores with the classes on `axis`. |
| `target` | | Class labels. |
| `k` | required | An integer from 1 to the number of classes minus one. |
| `variant` | `"beta"` | `"beta"` averages the *k* largest hinge terms. `"alpha"` takes the hinge of their average. |
| `gamma` | `0.0` | Smoothing, as for `multiclass_hinge_loss`. |
| `weight`, `ignore_index`, `reduction`, `axis`, `backend`, `precision` | | See [Common parameters](#common-parameters). |

## `proximal_cross_entropy`

```text
proximal_cross_entropy(logits, target, *, gamma=1.0, weight=None, ignore_index=None,
                       reduction="mean", axis=-1, backend="auto", precision=None)
```

The Moreau envelope of cross-entropy: a smoothed cross-entropy whose gradient comes from a
proximal step on the logits ([definition](../reference/losses.md#proximal-losses)).

| Parameter | Default | Meaning |
| --- | --- | --- |
| `logits` | | Floating-point scores with the classes on `axis`. |
| `target` | | Class labels. |
| `gamma` | `1.0` | The step of the envelope, positive. As it goes to zero, the loss tends to cross-entropy. |
| `weight`, `ignore_index`, `reduction`, `axis`, `backend`, `precision` | | See [Common parameters](#common-parameters). |

## `multilabel_cross_entropy`

```text
multilabel_cross_entropy(logits, target, *, reduction="mean", axis=-1, backend="auto",
                         precision=None)
```

Cross-entropy for examples with a set of correct classes. The target distribution is
uniform over the correct classes of each example.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `logits` | | Floating-point scores with the classes on `axis`. |
| `target` | | A boolean mask of the logits' shape that marks the correct classes. Each example needs at least one. |
| `reduction`, `axis`, `backend`, `precision` | | See [Common parameters](#common-parameters). |

**Compared with other losses:** it equals `cross_entropy` with a probability target that is
uniform over the correct classes. `optax.sigmoid_binary_cross_entropy` treats each class as
a separate yes-or-no decision. This loss uses one softmax over the classes, so it ranks
them against each other.

## `multilabel_hinge_loss`

```text
multilabel_hinge_loss(logits, target, *, gamma=0.0, reduction="mean", axis=-1,
                      backend="auto", precision=None)
```

The multilabel SVM loss: the lowest-scored correct class must beat the highest-scored
other class by a margin of 1.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `logits` | | Floating-point scores with the classes on `axis`. |
| `target` | | A boolean mask of the logits' shape. Each example needs a correct class and a class that is not correct. |
| `gamma` | `0.0` | Smoothing, as for `multiclass_hinge_loss`. |
| `reduction`, `axis`, `backend`, `precision` | | See [Common parameters](#common-parameters). |

## `distillation_loss`

```text
distillation_loss(student, teacher, *, temperature=1.0, reduction="mean", axis=-1,
                  backend="auto", precision=None)
```

The cross-entropy between the teacher's and the student's distributions at a temperature.
Both inputs are raw logits. See the [notes on distillation](#distillation) below.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `student` | | Floating-point logits of the student with the classes on `axis`. |
| `teacher` | | Floating-point logits of the teacher, of the same shape. |
| `temperature` | `1.0` | Positive. Both sets of logits are divided by it. |
| `reduction`, `axis`, `backend`, `precision` | | See [Common parameters](#common-parameters). |

**Compared with optax:** the value is the mean of
`optax.softmax_cross_entropy(student / T, jax.nn.softmax(teacher / T))`. This function
computes it from the logits of both models, which keeps small gradients accurate.

## `proximal_distillation_loss`

```text
proximal_distillation_loss(student, teacher, *, temperature=1.0, gamma=1.0,
                           reduction="mean", axis=-1, backend="auto", precision=None)
```

The Moreau envelope of `distillation_loss`, with the step `gamma` as for
`proximal_cross_entropy`.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `student` | | Floating-point logits of the student with the classes on `axis`. |
| `teacher` | | Floating-point logits of the teacher, of the same shape. |
| `temperature` | `1.0` | Positive. Both sets of logits are divided by it. |
| `gamma` | `1.0` | The step of the envelope, positive. |
| `reduction`, `axis`, `backend`, `precision` | | See [Common parameters](#common-parameters). |

## Class weights and label smoothing

The single-label losses take class weights $w$. An example with the label $y$ gets $w_y$
times its loss and gradient. `cross_entropy` also takes label smoothing $\varepsilon$.
With $q = \mathrm{softmax}(z)$ the probabilities of the model for one example, its loss is
then

$$-(1-\varepsilon) w_y \log q_y - \frac{\varepsilon}{m} \sum_j w_j \log q_j .$$

The first term is the weighted loss of the label. The second is the loss of a uniform
target, with each class weighted by its own weight.

| Target of `cross_entropy` | Loss of an example | Mean divides by |
| --- | --- | --- |
| Class labels | The formula above | The sum of the weights $w_y$ of the examples that are not ignored |
| Class probabilities $p$ | $-\sum_j w_j p_j \log q_j$, with $p$ smoothed to $(1-\varepsilon) p + \varepsilon/m$ first | The number of examples |

Things to know:

- The probabilities must be finite and nonnegative. They need not sum to one.
- With probability targets, `ignore_index` must be `None` or negative.
- The weights must be finite and nonnegative. An invalid weight gives `NaN` for every
  example that is not ignored.

The options are defined for every interface in
[Targets and options](../reference/targets.md#class-weights-label-smoothing-and-ignored-labels).

## Distillation

`distillation_loss` and `proximal_distillation_loss` take the logits of the student and of
the teacher.

- **Raw logits.** Pass the logits of both models, not probabilities or log-probabilities.
  The two arrays can have different floating-point dtypes.
- **No $T^2$ factor.** `distillation_loss` is the cross-entropy of
  $p = \mathrm{softmax}(t/T)$ and $q = \mathrm{softmax}(z/T)$, and its gradient in the
  student's logits $z$ is $(q - p)/T$. Multiply the loss by $T^2$ yourself if your recipe
  expects it.
- **Exact zero at equal logits.** When the student's logits equal the teacher's, the
  gradient is exactly zero, not a value of rounding size.
- **Gradient of the teacher.** The losses are differentiable in the teacher's logits too.
  `jax.grad(distillation_loss, argnums=1)` returns the gradient of the same cross-entropy
  with respect to the teacher.

## Masked classes

A logit of `-inf` masks its class. The result is the limit of the loss as that logit goes
to `-inf`, with both backends and under `jit`, `grad` and `vmap`.

- A masked class that is not a label is removed. Its gradient entry is exactly `+0.0`, and
  the loss is that of the remaining classes.
- A masked label gives the loss `+inf` and the limit of the gradient. The same holds for a
  masked correct class of a multilabel loss, and for a class that the student masks where
  the teacher has probability. On CUDA the kernels return this for the cross-entropy
  losses, and `NaN` for the other losses.
- In distillation, a class that the teacher masks has teacher probability zero. A class
  that both mask is removed.
- An example with every class masked gives `NaN`. Label smoothing puts target probability
  on every class, so with it any masked class gives `+inf`.

The full rule is in [Masked classes](../notes/masked-classes.md).

## Errors

| Problem | Result |
| --- | --- |
| An argument of the wrong type, such as integer logits, `k=2.0` or a traced `gamma` | `TypeError` |
| An invalid value, shape or option, such as `k=0` or `precision="fp32"` | `ValueError` |
| A parameter that the loss does not take, such as `k` for `cross_entropy` | `TypeError` |
| A label outside the classes | An error on the CPU (below). A `NaN` example on CUDA and in compiled composed calls. |
| `NaN` or `+inf` logits, invalid class weights, a mask without a correct class | `NaN` for the affected examples, and for a mean or sum over them |
| No kernel for the call | `NotImplementedError` that names `backend="composed"` ([backends](backends.md)) |

Arguments are checked before anything is computed. The values inside the arrays are not
inspected in Python, so an invalid example gives `NaN` without an error.

A label outside the classes is the exception on the CPU. The kernels stop with a message
such as `Target 9 is out of bounds.` The type of the error depends on how the call runs:
it is an `IndexError`, or the `ValueError` or `JaxRuntimeError` with which XLA reports it
([known limits](../notes/limits.md#jax-errors-for-labels-out-of-range)).

A logit of `-inf` is not an error: it [masks its class](#masked-classes). The errors of
all interfaces are compared in [Errors](../reference/errors.md).
