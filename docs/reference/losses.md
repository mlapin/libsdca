[Documentation](../README.md) › [Shared reference](../API.md) › Loss definitions

# Loss definitions

Every interface computes the same losses under the same names. This page defines them.
For signatures, see the guide of your interface: [PyTorch](../torch/losses.md),
[JAX](../jax/losses.md), [NumPy](../python/losses.md), [Rust](../RUST.md), [C++](../CPP.md)
or [C](../C.md).

## Notation

The same symbols are used throughout the documentation.

| Symbol | Meaning |
| --- | --- |
| $n$, $d$, $m$ | The numbers of examples, features and classes |
| $z \in \mathbb{R}^m$ | The scores (logits) of one example, one per class |
| $y$ | The label of the example, a class index that starts at 0 |
| $Y$ | The set of correct classes of the example, for the multilabel losses |
| $h_j = 1 + z_j - z_y$ | The hinge term of a class $j \neq y$. $h_{[i]}$ is the $i$-th largest. |
| $k$ | The number of top classes in the top-*k* losses |
| $\gamma$ | The smoothing of a hinge, or the step of a proximal loss |
| $T$, $t$ | The distillation temperature and the teacher's logits |
| $p$ | The target probabilities: one-hot for a label, given probabilities, or $\mathrm{softmax}(t/T)$ |
| $q$ | The model's probabilities: $\mathrm{softmax}(z)$, or $\mathrm{softmax}(z/T)$ in distillation |
| $w$, $\varepsilon$ | Class weights and label smoothing |
| $C$, $W$, $A$ | The loss weight, the weights and the dual variables of the [solver](solver.md) |

An **example** is one vector of class scores with its target. The PyTorch pages write shapes
as `(N, C)`, as the PyTorch documentation does. There `C` is the number of classes, not the
solver's loss weight.

## The losses

Each formula is the loss of one example.

| Name | Loss | Parameters | Use |
| --- | --- | --- | --- |
| `cross_entropy` | $\log \sum_j \exp(z_j) - z_y$ | | Multiclass classification with a softmax |
| `topk_cross_entropy` | [Top-*k* entropy](#top-k-cross-entropy) | `k` | Top-*k* error [4] |
| `multiclass_hinge` | $\max(0, h_{[1]})$ | `gamma` | Multiclass SVM of Crammer and Singer [1] |
| `topk_hinge`, `variant="beta"` | $\frac{1}{k}\sum_{i \le k} \max(0, h_{[i]})$ | `k`, `variant`, `gamma` | Top-*k* SVM [4] |
| `topk_hinge`, `variant="alpha"` | $\max\big(0, \frac{1}{k}\sum_{i \le k} h_{[i]}\big)$ | `k`, `variant`, `gamma` | Top-*k* SVM [3] |
| `multilabel_hinge` | $\max\big(0, 1 + \max_{j \notin Y} z_j - \min_{j \in Y} z_j\big)$ | `gamma` | Multilabel SVM that ranks the correct classes first [2] |
| `multilabel_cross_entropy` | $\log \sum_j \exp(z_j) - \frac{1}{\lvert Y \rvert}\sum_{j \in Y} z_j$ | | Cross-entropy with the uniform target on $Y$ |
| `distillation` | $-\sum_j p_j \log q_j$ | `temperature` | Distillation from teacher logits [6] |
| `proximal_cross_entropy` | [Moreau envelope](#proximal-losses) of `cross_entropy` | `gamma` | Proximal steps on the logits [5] |
| `proximal_distillation` | [Moreau envelope](#proximal-losses) of `distillation` in $z/T$ | `temperature`, `gamma` | The same for distillation |
| `linear_cross_entropy` | `cross_entropy` of the logits of a linear layer | | Large output layers ([PyTorch](../torch/linear-cross-entropy.md)) |

### How to choose

- **`cross_entropy`** is the default for classification. The softmax of its scores gives
  class probabilities.
- **The top-*k* losses** fit tasks where a prediction counts as correct when the label is
  among the *k* highest scores. They penalize an example less than the top-1 losses do when
  only a few classes outrank the label.
- **The hinges** are the SVM losses. An example that meets the margin has a zero loss and a
  zero gradient, so only the hard examples drive training. They are nonsmooth unless
  `gamma` is positive.
- **The multilabel losses** take a set of correct classes per example. They rank the correct
  classes above the others and do not treat each class as a separate decision.
- **The distillation losses** train a student to match a teacher's distribution.

## Parameters

| Parameter | Losses | Valid values | Default |
| --- | --- | --- | --- |
| `k` | Top-*k* losses | An integer with $1 \le k \lt m$ | None; it is required |
| `variant` | `topk_hinge` | `"beta"` or `"alpha"` | `"beta"` |
| `gamma` | Hinges | Finite, $\gamma \ge 0$ | `0`, the nonsmooth hinge |
| `gamma` | Proximal losses | Finite, $\gamma \gt 0$ | `1` |
| `temperature` | Distillation losses | Finite, $T \gt 0$ | `1` |

Every loss needs at least two classes. A loss takes only its own parameters, and a parameter
of another loss is an error in every interface.

## Top-*k* cross-entropy

For the classes $j \neq y$, let $a_j = z_j - z_y$. The loss is

$$\max_{x \in \Delta_k} \ \langle a, x \rangle - \sum_j x_j \log x_j - (1 - s)\log(1 - s),
\qquad s = \sum_j x_j,$$

over the set $\Delta_k = \lbrace x \ge 0 : s \le 1,\ x_j \le s/k \rbrace$. At $k = 1$ it is
`cross_entropy` [4].

## Proximal losses

The Moreau envelope of a loss $f$ with the step $\gamma \gt 0$ is

$$\mathrm{env}_\gamma[f]{(z)} = \min_x \Big\lbrace f(x) + \frac{1}{2\gamma}\Vert x - z \Vert_2^2 \Big\rbrace.$$

It is a smooth lower bound of $f$ that tends to $f$ as $\gamma$ goes to zero. Its gradient
is the gradient of $f$ at the minimizer $x$, which is the result of a proximal step from
$z$.

- `proximal_cross_entropy` is the envelope of `cross_entropy`.
- `proximal_distillation` is the envelope of the distillation loss as a function of $z/T$.

## Smoothed hinges

With `gamma = 0` a hinge is nonsmooth. With `gamma > 0` it is the Moreau envelope of the
nonsmooth hinge [4]. Its gradient is then continuous, with the Lipschitz constant
$1/\gamma$. The smoothed loss lies below the nonsmooth one by at most:

| Loss | Largest difference |
| --- | --- |
| `multiclass_hinge` | $\gamma / 2$ |
| `topk_hinge` | $\gamma / (2k)$ |
| `multilabel_hinge` | $\gamma$ |

The top-*k* hinges select the $k$ largest hinge terms among the classes other than the
label [4]. At $k = 1$ both variants are `multiclass_hinge`.

## Kinks of the nonsmooth hinges

A nonsmooth hinge has no unique gradient where classes tie or where a hinge term is exactly
zero. The library returns the average of the one-sided gradients there:

- classes that tie share their part of the gradient equally;
- a hinge term that is exactly zero counts half.

`optax.losses.multiclass_hinge_loss` and autograd through `torch.amax` follow the same
convention. For example, `multiclass_hinge` with the label at index 0 gives:

| Scores | Gradient | Why |
| --- | --- | --- |
| $(0, 0.5, 0.5, -3)$ | $(-1, 0.5, 0.5, 0)$ | Two classes tie for the largest hinge term. |
| $(1, 0, -5, -5)$ | $(-0.5, 0.5, 0, 0)$ | The largest hinge term is exactly zero. |
| $(1, 0, 0, -5)$ | $(-2/3, 1/3, 1/3, 0)$ | Both at once. |

## Related pages

- [Targets and options](targets.md): labels, label sets, probability targets, class
  weights, label smoothing and ignored labels.
- [Names across interfaces](names.md): the name of each loss in every language.
- [Masked classes](../notes/masked-classes.md): scores of `-inf`.
- [Known limits](../notes/limits.md): the accuracy of each loss.

## References

1. K. Crammer and Y. Singer. On the algorithmic implementation of multiclass
   kernel-based vector machines. *JMLR*, 2001.
2. K. Crammer and Y. Singer. A family of additive online algorithms for
   category ranking. *JMLR*, 2003.
3. M. Lapin, M. Hein and B. Schiele. Top-k multiclass SVM. *NeurIPS*, 2015.
4. M. Lapin, M. Hein and B. Schiele. Loss functions for top-k error: analysis
   and insights. *CVPR*, 2016.
5. S. Shalev-Shwartz and T. Zhang. Stochastic dual coordinate ascent methods for
   regularized loss minimization. *JMLR*, 2013.
6. G. Hinton, O. Vinyals and J. Dean. Distilling the knowledge in a neural
   network. arXiv:1503.02531, 2015.
