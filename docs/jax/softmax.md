[Documentation](../README.md) › [JAX](../JAX.md) › Log-softmax and softmax

# Log-softmax and softmax

`libsdca.jax.log_softmax` and `softmax` take the same arguments as `jax.nn.log_softmax` and
`jax.nn.softmax`. They are drop-ins for code that computes a loss from log-probabilities:

```python
import jax.numpy as jnp
from libsdca.jax import log_softmax

loss = -jnp.take_along_axis(log_softmax(logits), labels[:, None], axis=-1).mean()
```

## When to use them

When one class dominates, `jax.nn.log_softmax` rounds its log-probability to zero, and the
derivative for that class cancels to zero as well. A model trained on the negative
log-likelihood of the label then stops learning from its confident predictions. The
drop-ins keep the value and the derivative:

```python
x = jnp.array([30., 0., 0.])

jax.nn.log_softmax(x)[0]                             # 0.0
log_softmax(x)[0]                                    # -1.8715246e-13

jax.grad(lambda x: -jax.nn.log_softmax(x)[0])(x)     # [ 0.0,      9.36e-14, 9.36e-14]
jax.grad(lambda x: -log_softmax(x)[0])(x)            # [-1.87e-13, 9.36e-14, 9.36e-14]
```

`softmax` returns the values of `jax.nn.softmax` with an accurate derivative.

If the loss is a cross-entropy, call [`cross_entropy`](losses.md#cross_entropy) instead. It
is accurate too, and it does less work.

## Signatures

```text
log_softmax(x, axis=-1, where=None)
softmax(x, axis=-1, where=None)
```

| Parameter | Default | Meaning |
| --- | --- | --- |
| `x` | | The input array. |
| `axis` | `-1` | The axis of the classes: an int, a tuple of ints, or `None` for every axis. |
| `where` | `None` | A boolean mask of the elements to include. The others give `-inf` for `log_softmax` and `0` for `softmax`. |

The result has the shape of `x`.

## Things to know

- **Input types.** An integer or boolean input is converted to floating point, as
  `jnp.exp` converts it. A complex input raises `TypeError`.
- **Errors.** An `axis` that is repeated or out of bounds raises `ValueError`.
- **Derivatives.** `grad`, `jvp`, `vmap` and `jit` work, in forward and in reverse mode and
  at any order, so `jax.hessian` works too.
- **Mixed precision.** `float16` and `bfloat16` inputs are computed in `float32` and
  rounded once to their dtype.
- **Accuracy.** Values and derivatives are within a few eps of the exact results, also for
  the largest class. The error grows with the spread of the scores of an example, and XLA
  on the CPU flushes subnormal terms
  ([Known limits](../notes/limits.md#log-softmax-and-softmax-drop-ins)).
- **Speed.** The drop-ins are written with ordinary JAX operations and do more work per
  example than the functions of `jax.nn`.
