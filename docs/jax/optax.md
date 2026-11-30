[Documentation](../README.md) › [JAX](../JAX.md) › optax drop-ins

# optax drop-ins

`libsdca.optax` has four functions that take the same arguments as optax's classification
losses and return one loss per example, as optax does. They run the kernels of
`libsdca.jax`, so they work under `jit`, `grad` and `vmap`. To try them in code that calls
optax, change the module:

```python
from libsdca import optax as sdca_optax

loss = sdca_optax.softmax_cross_entropy_with_integer_labels(logits, labels).mean()
```

The signatures are those of optax 0.2.9.

| Function | Can be used in place of |
| --- | --- |
| [`softmax_cross_entropy_with_integer_labels`](#softmax_cross_entropy_with_integer_labels) | `optax.softmax_cross_entropy_with_integer_labels` |
| [`softmax_cross_entropy`](#softmax_cross_entropy) | `optax.softmax_cross_entropy` |
| [`safe_softmax_cross_entropy`](#safe_softmax_cross_entropy) | `optax.safe_softmax_cross_entropy` |
| [`multiclass_hinge_loss`](#multiclass_hinge_loss) | `optax.losses.multiclass_hinge_loss` |

## `softmax_cross_entropy_with_integer_labels`

```text
softmax_cross_entropy_with_integer_labels(logits, labels, axis=-1, where=None)
```

The cross-entropy of integer class labels. It returns an array of the labels' shape in the
dtype of the logits.

## `softmax_cross_entropy`

```text
softmax_cross_entropy(logits, labels, axis=-1, where=None)
```

The cross-entropy of target probabilities. The probabilities need not sum to one, and the
loss is differentiable in them. It returns one loss per example in the dtype that the
logits and the labels promote to.

## `safe_softmax_cross_entropy`

```text
safe_softmax_cross_entropy(logits, labels)
```

The same loss over the last axis. In optax this is the variant that accepts a logit of
`-inf` where the target is zero. Here `softmax_cross_entropy` accepts it too, so the two
functions give the same result.

## `multiclass_hinge_loss`

```text
multiclass_hinge_loss(scores, labels)
```

The multiclass hinge loss of Crammer and Singer for integer labels, over the last axis. It
returns an array of the labels' shape in the default floating-point dtype, as optax does.

## Parameters

| Parameter | Functions | Meaning |
| --- | --- | --- |
| `logits`, `scores` | All | Floating-point scores. |
| `labels` | `softmax_cross_entropy_with_integer_labels`, `multiclass_hinge_loss` | Integer class labels, of the shape of the scores without the class axis. |
| `labels` | `softmax_cross_entropy`, `safe_softmax_cross_entropy` | Target probabilities, of the shape of the logits. |
| `axis` | `softmax_cross_entropy_with_integer_labels`, `softmax_cross_entropy` | The class axis, `-1` by default. A tuple of axes is treated as one flattened class axis, and an integer label is then an index into it. `softmax_cross_entropy` also takes `None` for every axis. |
| `where` | `softmax_cross_entropy_with_integer_labels`, `softmax_cross_entropy` | `None`, or a boolean mask with one of the two meanings below. |

`where` has the two meanings that it has in optax:

| Shape of `where` | Meaning |
| --- | --- |
| The shape of the logits | A mask of the classes to include for each example. |
| The shape of the batch, which is the labels' shape for integer labels | A mask of the examples to include. An excluded example gives a zero loss. |

An example for which `where` leaves no class gives a zero loss too.

Results have the dtype that optax returns. For `float16` and `bfloat16` logits the loss is
computed in `float32` and rounded once.

## Where the results differ from optax

On ordinary inputs the results agree with optax to rounding. They differ in these cases:

- **Confident predictions.** optax rounds a small loss to zero, and the gradient of the
  label's logit with it. The drop-ins keep both. For the logits `[30, 0, 0]` and the label
  0, optax returns `0` and the drop-in returns `1.87e-13`.
- **Masked classes.** A logit of `-inf` masks its class
  ([Masked classes](../notes/masked-classes.md)). If the class has no label and no target
  probability, it is removed and the loss is finite. optax's `softmax_cross_entropy` and
  `multiclass_hinge_loss` return `NaN` for such an example.
- **Classes excluded by `where`.** A class mask excludes classes in the same way as a logit
  of `-inf`. A label or a positive target on an excluded class gives `+inf`. optax leaves
  the class out of the sum and returns a finite loss.
- **Invalid targets.** Target probabilities must be finite and nonnegative. Otherwise the
  example gives `NaN`, where optax returns a number.
- **Labels outside the classes.** These are handled as in `libsdca.jax`: an error on the
  CPU and a `NaN` example on CUDA ([Errors](losses.md#errors)). optax returns `NaN`.

## When to call `libsdca.jax` instead

The drop-ins return one loss per example, so the mean or sum is taken by JAX afterwards.
[`libsdca.jax.cross_entropy`](losses.md#cross_entropy) and
[`multiclass_hinge_loss`](losses.md#multiclass_hinge_loss) compute the reduction
themselves. They also take class weights, label smoothing, an ignored label and a
smoothing of the hinge. On the CPU, a sum that JAX takes over very small losses can round
to zero where the reduction of the loss does not
([details](backends.md#subnormal-results-on-the-cpu)).
