[Documentation](../README.md) › [Shared reference](../API.md) › Solver

# Solver: options and results

The SDCA solver trains linear and kernel classifiers. Its options, defaults, statuses and
history fields have the same names in every interface. For runnable examples, see the
guides: [Python](../python/training.md), [Rust](../RUST.md), [C++](../cpp/training.md) and
[C](../C.md).

## Objective

The solver minimizes

$$\frac12 \Vert W \Vert_2^2 + C \sum_{i=1}^{n} \ell(W x_i, y_i)$$

over the weights $W$, for a loss $\ell$, examples $x_i$ and targets $y_i$.

- **No intercept.** Append a constant feature if you need one.
- **Averaged form.** $C = 1 / (\lambda n)$ gives the objective with the mean loss and the
  regularization weight $\lambda$.
- **Feature scaling.** Each step scales with $1 / (C \Vert x_i \Vert_2^2)$. Standardize or
  normalize the features when the norms of the examples span orders of magnitude.
- **Many features.** When $d$ is much larger than $n$, pass a Gram matrix
  ([kernel input](#kernel-input)).

The training objectives are `cross_entropy` (with labels or probability targets),
`topk_cross_entropy`, `multiclass_hinge`, `topk_hinge`, `multilabel_hinge` and
`multilabel_cross_entropy`. The proximal and distillation losses are not training
objectives.

## Options

| Option | Default | Meaning |
| --- | --- | --- |
| `C` | `1.0` | The loss weight, finite and positive. Rust and C spell it `c`. |
| `tol` | `1e-3` | The relative duality gap at which the fit stops as `solved`. `0` never stops as `solved`. |
| `max_epoch` | `1000` | The largest number of passes over the examples. |
| `eval_epoch` | `10` | The number of epochs between evaluations of the duality gap. `0` evaluates only at the end. |
| `eval_on_start` | `false` | Also evaluate before the first epoch. |
| `recompute_primal` | `true` | Rebuild the weights from the dual variables at each evaluation, so that rounding drift of the updates does not enter the gap. |
| `shrinking` | `"auto"` | Speeds up hinge fits ([shrinking](#shrinking)). |
| `seed` | `0` | The order of the examples in the epochs. |
| `num_classes` | Largest label plus one | The number of classes. |
| `center` | None | A matrix $W_0$. The regularizer becomes $\frac12 \Vert W - W_0 \Vert_2^2$. Feature input only. |
| `initial_dual` | None | Dual variables $A$ for a warm start. The library checks them and builds $W$ from them. |

The execution settings `precision` and `num_threads` are described in
[Precision](../notes/precision.md) and [Threads](../notes/threads.md).

| Interface | How to set the options |
| --- | --- |
| NumPy | Keyword arguments of `fit` |
| scikit-learn | Constructor arguments. It follows scikit-learn's names: `max_iter` for `max_epoch`, `random_state` for `seed`, and `warm_start=True` in place of `initial_dual`. |
| Rust | `Solver` methods such as `with_tol` |
| C | `struct sdca_fit_options` |
| C++ | `context.criteria` |

A fit with a positive `tol` may evaluate the gap up to two more times, when the trend of
the gap suggests that it crosses `tol` before the next scheduled evaluation.

## Kernel input

A kernel fit takes the Gram matrix of the training examples in place of their features. It
has no weight matrix.

| Interface | Kernel input |
| --- | --- |
| NumPy | `libsdca.Kernel(K)` |
| scikit-learn | `kernel="precomputed"` |
| Rust | `Input::Kernel` |
| C | `SDCA_INPUT_KERNEL` |
| C++ | `make_input_kernel` |

Every interface validates the matrix. Its diagonal must be nonnegative, and it must be
symmetric and satisfy the Cauchy–Schwarz inequality up to small relative tolerances.

## Shrinking

Shrinking speeds up fits of the hinge objectives. It skips dual variables that sit at zero.
The entropy objectives accept only `"auto"`.

| `shrinking` | What it does |
| --- | --- |
| `"auto"`, `"both"` | Combines the two methods below. This is the default. |
| `"heuristic"` | Shrinking in the style of LIBLINEAR [1]. Between full passes, an epoch skips examples whose dual variables did not change, and updates only the label and the classes with nonzero dual variables. |
| `"safe"` | Gap-safe screening [2] for the single-label hinges on feature input. It removes dual variables that are proven to be zero at the optimum. |
| `"off"` | Updates every class of every example in every epoch. |

Every mode evaluates the duality gap over all examples and classes. The status `solved`
carries the same guarantee in each.

Rust names the modes `Shrinking::Heuristic` and so on. C names them
`SDCA_SHRINKING_HEURISTIC` and so on.

## Results

A fit returns a status and a history of evaluations.

| Status | Meaning |
| --- | --- |
| `solved` | The duality gap reached `tol`. Only this status guarantees convergence. |
| `max_epoch` | The epoch limit was reached first. |
| `no_progress` | The objectives stopped improving before the gap reached `tol`. |
| `failed` | A numerical step failed. The fit returns its last consistent state. |

With the status `solved`, the returned model satisfies

$$P(W) - D(A) + e \le \mathrm{tol} \cdot \max(\lvert P(W) \rvert, \lvert D(A) \rvert),$$

where $P$ is the objective above at the returned weights, $D$ is its dual objective at the
returned dual variables, and $e$ estimates the rounding error of the evaluation. Both are
evaluated in `float64`. The gap bounds how far the objective of the returned model is from
the optimum.

The history has one entry per evaluation, with these fields:

| Field | Meaning |
| --- | --- |
| `epoch` | The epoch of the evaluation |
| `primal`, `dual` | The primal and dual objectives |
| `primal_loss`, `dual_loss`, `regularizer` | Their parts |
| `relative_gap` | The duality gap, relative to the larger of the two objectives |
| `accuracy` | The top-1 accuracy on the training examples. For the multilabel losses it is the rank loss. |
| `cpu_time`, `wall_time` | Time since the start of the fit |

## Array layouts

NumPy, Rust, C and C++ share one layout. Every array is dense and row-major (C order).

| Array | Shape | Contiguous in memory |
| --- | --- | --- |
| Features | `(n, d)` | The features of an example |
| Weights, regularizer center | `(m, d)` | The weight vector of a class |
| Dual variables, scores | `(n, m)` | The values of an example |
| Gram matrix | `(n, n)` | The kernel values of an example |

- **No copies.** A binding hands its arrays to the native library as they are. NumPy
  converts an input only when it has another dtype or is not C-contiguous.
- **Scores** of a linear model are `X @ weights.T`, and `weights = center + dual.T @ X`.
- **Kernel models** have no weights. Their scores are `K @ dual`, where `K` holds the kernel
  values between the test examples and the training examples.

## References

1. R.-E. Fan, K.-W. Chang, C.-J. Hsieh, X.-R. Wang and C.-J. Lin. LIBLINEAR:
   A library for large linear classification. *JMLR*, 2008.
2. E. Ndiaye, O. Fercoq, A. Gramfort and J. Salmon. Gap safe screening rules
   for sparsity enforcing penalties. *JMLR*, 2017.
