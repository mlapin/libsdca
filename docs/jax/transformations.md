[Documentation](../README.md) › [JAX](../JAX.md) › Transformations and memory

# Transformations and memory

## `jit`, `grad` and `vmap`

Every loss works under `jax.jit`, `jax.grad` and `jax.vmap`, and under combinations of
them. The same holds for `jax.value_and_grad`, `jax.vjp` and `jax.jacrev`.

```python
import jax
import jax.numpy as jnp
from libsdca.jax import cross_entropy

logits = jnp.array([[2., 0., -1.], [0., 1., 3.]])
labels = jnp.array([0, 2])

step = jax.jit(jax.value_and_grad(cross_entropy))
value, gradient = step(logits, labels)

# One gradient per example, each of the loss of that example alone.
per_example = jax.vmap(jax.grad(cross_entropy))(logits, labels)
```

## Static arguments

Some parameters select the computation and must be known when JAX traces the function:

| Arguments | Under `jit` |
| --- | --- |
| `k`, `gamma`, `temperature` | Static. They are Python numbers or concrete scalar arrays. A traced value raises `TypeError`. |
| `weight`, `label_smoothing` | Can be traced, so they can be arguments of the compiled function. |

Close over a static parameter, or mark it static:

```python
from libsdca.jax import topk_hinge_loss

loss = jax.jit(lambda z, y: topk_hinge_loss(z, y, k=2, gamma=0.5))

loss = jax.jit(topk_hinge_loss, static_argnames=("k", "gamma"))
loss(logits, labels, k=2, gamma=0.5)
```

## Higher derivatives and forward mode

The kernels compute first derivatives in reverse mode. This covers `grad`,
`value_and_grad`, `vjp` and `jacrev`, also under `vmap`. Other derivatives are an error
with the kernels:

| Request | Result with `backend="auto"` or `"kernel"` |
| --- | --- |
| A second derivative, such as `jax.hessian` or `grad` of `grad` | `RuntimeError` that names `backend="composed"` |
| Forward mode, such as `jax.jvp` or `jax.jacfwd` | JAX's `TypeError` for a function with a custom reverse-mode rule |

Pass `backend="composed"` for these. It supports them for the losses that have such
derivatives:

| Losses | Derivatives with `backend="composed"` |
| --- | --- |
| `cross_entropy`, `multilabel_cross_entropy`, `distillation_loss`, `topk_cross_entropy` with `k=1`, and the hinges with `gamma=0` | Any order, in reverse and in forward mode |
| `topk_cross_entropy` with `k` above 1, the hinges with a positive `gamma`, and the proximal losses | First order. A second derivative raises `RuntimeError`. |

One exception: with probability targets, `cross_entropy` has its higher derivatives in
reverse mode but does not support forward mode
([known limits](../notes/limits.md#jax-forward-mode-with-probability-targets)).

```python
hessian = jax.hessian(lambda z: cross_entropy(z, labels, backend="composed"))(logits)
```

## Memory

- **Value only.** A compiled loss that is not differentiated computes the value alone.
  `jax.value_and_grad` and `jax.vjp` also compute what the backward pass needs.
- **Sum or mean on the CPU.** When you differentiate a sum or a mean, the forward pass
  computes the values and the gradient together, and `jax.grad` uses that gradient
  directly. If the loss is scaled before it is differentiated, the backward pass can
  compute the gradient again.
- **Gradient in the memory of the logits.** The kernels can write the gradient over the
  logits when nothing else needs them. This is the case for logits that are a temporary
  inside the compiled function, such as the output of a model.
- **Logits that are an argument.** Logits that you pass to the outermost `jit` keep their
  buffer, and the gradient gets its own. To let the gradient take their buffer, donate
  them:

```python
step = jax.jit(jax.value_and_grad(cross_entropy), donate_argnums=0)
donated = jnp.array(logits)              # a copy, to keep `logits` for the examples below
value, gradient = step(donated, labels)  # `donated` cannot be used after this call
```

## `jax.checkpoint`

The losses work inside `jax.checkpoint`, which is also called `jax.remat`. The backward
pass then computes the intermediate values of the loss again instead of keeping them from
the forward pass.

```python
loss = jax.checkpoint(lambda z, y: cross_entropy(z, y))
gradient = jax.grad(loss)(logits, labels)
```

## `jax.shard_map`

The losses work inside `jax.shard_map`. Shard the batch axes only: every shard must hold
whole examples, with all their classes.

```python
P = jax.sharding.PartitionSpec
mesh = jax.sharding.Mesh(jax.devices(), ("batch",))

per_example = jax.shard_map(
    lambda z, y: cross_entropy(z, y, reduction="none"),
    mesh=mesh, in_specs=(P("batch", None), P("batch")), out_specs=P("batch"),
)
losses = jax.jit(per_example)(logits, labels)
```
