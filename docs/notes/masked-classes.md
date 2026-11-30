[Documentation](../README.md) › [Shared reference](../API.md) › Masked classes

# Masked classes

A score of `-inf` masks its class. This is the usual way to exclude classes that are not
valid for an example, such as tokens that a decoder may not produce. Every loss follows one
rule in every interface: the result is the limit of the loss as the masked scores go to
`-inf`.

```python
import torch
from libsdca.torch import cross_entropy

logits = torch.tensor([[2.0, float("-inf"), 0.5]], requires_grad=True)
loss = cross_entropy(logits, torch.tensor([0]))
loss.backward()
print(loss.item(), logits.grad)   # 0.2014, [[-0.1824, 0.0000, 0.1824]]
```

The loss is that of the two remaining classes, and the masked class gets a zero gradient.

## The rule

| Scores of an example | Loss and gradient |
| --- | --- |
| `-inf` at a class that is not a label | The class is removed. Its gradient entry is exactly `+0.0`. The loss and the other entries are those of the remaining classes. |
| `-inf` at every class but the label | A zero loss and a zero gradient. |
| `-inf` at the label, with another class left | The loss is `+inf`. The gradient is the [limit](#gradient-of-an-infinite-loss) of the gradient. A sum or mean over such an example is `+inf`. |
| `-inf` at every class, `NaN`, or `+inf` | The example is invalid and gives `NaN` ([Errors](../reference/errors.md#invalid-rows)). |

Examples with finite scores give the same results as without masking.

In the third row, "the label" also stands for a correct class of a multilabel loss, and for
a class that the student masks while the teacher gives it probability.

## Special cases

- **Top-*k* losses with few classes left.** When fewer than `k` other classes remain, the
  loss is the limit. It is zero for `topk_cross_entropy` and the `"alpha"` variant of
  `topk_hinge`. For the `"beta"` variant with $r$ other classes left, it is $r/k$ times the
  loss with $k = r$ and the smoothing $\gamma r / k$.
- **Distillation.** A class that the teacher masks has teacher probability zero. A class
  that both mask is removed. A teacher with every class masked is invalid.
- **Class weights.** A zero class weight times an infinite loss is invalid. Examples with
  the ignored label are skipped, whatever they hold.
- **Probability targets.** A masked class with a zero target is removed. A masked class
  with a positive target makes the loss `+inf`.
- **Label smoothing** puts target probability on every class, so any masked class makes the
  loss `+inf`.

## Where it applies

Masked classes work in the loss evaluations of every interface: on the CPU, in the CUDA
kernels of PyTorch and JAX, and with `backend="composed"`. They also work under
`torch.compile`, `torch.func`, `jit`, `grad` and `vmap`.

- **CUDA kernels:** an infinite loss with its limit gradient is returned for the
  cross-entropy losses. For the other losses on CUDA, an example with a masked label gives
  `NaN`.
- **Training and projections** need finite inputs. The solver does not take masked classes.

## Signed zeros

Every zero entry of a gradient is `+0.0`, for either sign of the upstream derivative, as in
PyTorch and JAX. This holds for masked classes, for examples with a zero gradient such as a
hinge whose margin is met, and for entries that underflow. One exception: a negative entry
that rounds to zero only in a 16-bit output dtype stays `-0.0`.

## Differences from PyTorch, JAX and optax

- **A masked class with a zero target probability** is removed here. PyTorch's
  `cross_entropy` and optax return `NaN` for it.
- **A zero class weight times an infinite loss** gives a `NaN` loss and a `NaN` gradient
  here. PyTorch's loss is `NaN` too, but its gradient is zero.
- **The multiclass hinge with a masked label.** PyTorch's `multi_margin_loss` averages the
  hinge terms of all classes, so its limit spreads the gradient over them. The hinge here
  takes the largest term, as optax does, so its limit puts the step on the largest
  remaining score.
- **Ties.** The nonsmooth hinges split the gradient evenly among tied classes
  ([kinks](../reference/losses.md#kinks-of-the-nonsmooth-hinges)), as optax and autograd
  through `torch.amax` do. `torch.max(dim)`, `torch.topk` and `jax.lax.top_k` would give it
  to the lowest index.

## Gradient of an infinite loss

When a label is masked, the loss is `+inf` and the gradient is its limit as the score goes
to `-inf`. The limit removes the other masked classes first. Class weights and the upstream
derivative scale it as usual.

<details>
<summary>The limit for each loss</summary>

In this table, $r$ is the number of classes left beside the label.

| Loss | Gradient of an example with a masked label |
| --- | --- |
| `cross_entropy`, `linear_cross_entropy`, `topk_cross_entropy` with `k = 1` | −1 at the label, and the softmax of the remaining classes elsewhere, as in `torch.nn.functional.cross_entropy`. |
| `cross_entropy` with probability targets | The usual gradient $(\sum_j p_j) q - p$, where $q$ is the softmax of the remaining classes. It is $-p_j$ at a masked class. |
| `topk_cross_entropy` with `k > 1` | −1 at the label, and the softmax of the remaining classes with each entry capped at $1/k$, normalized to sum to one. With $r \lt k$ the loss and the gradient are zero. |
| `multiclass_hinge`, `topk_hinge` with `gamma = 0` | −1 at the label and $1/k$ at each of the $k$ largest remaining scores, with ties sharing equally. With $r \lt k$: zero for `"alpha"`, and $1/k$ at each remaining class and $-r/k$ at the label for `"beta"`. |
| `multiclass_hinge`, `topk_hinge` with `gamma > 0` | −1 at the label, and the projection of the remaining scores onto $\lbrace 0 \le x_j \le \gamma/k,\ \sum_j x_j = \gamma \rbrace$, divided by $\gamma$. With $r \lt k$ as for `gamma = 0`. |
| `multilabel_hinge` | −1 split evenly among the masked correct classes. Among the other classes that remain, with `gamma = 0`: 1 split evenly among the largest. With `gamma > 0`: the projection of their scores onto the simplex of size $\gamma$, divided by $\gamma$. Without another class left, the loss is zero. |
| `multilabel_cross_entropy` | The softmax of the remaining classes, minus $1/\lvert Y \rvert$ at each correct class. |
| `distillation` | $(q - p)/T$ on the classes that the student keeps, and $-p_j/T$ where it masks a class. |
| `proximal_cross_entropy` | −1 at the label, and the proximal step of the remaining classes toward no target. |
| `proximal_distillation` | As `distillation`, with $q$ taken at the minimizer of the envelope over the classes that the student keeps. |

</details>
