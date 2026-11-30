[Documentation](../README.md) › [C++](../CPP.md) › Training

# Training

The solver minimizes $\frac12\Vert W - W_0 \Vert^2 + C \sum_i \ell(W x_i, y_i)$ over the
weights $W$, with no intercept ([objective](../reference/solver.md#objective)). A fit has five
steps:

| Step | Call |
| --- | --- |
| 1. Describe the input | `make_input_feature` or `make_input_kernel` |
| 2. Describe the targets | `make_output_multiclass` or `make_output_multilabel` |
| 3. Choose an objective | A factory such as `cross_entropy_objective`, and a visitor |
| 4. Build a context | `make_context` with your buffers for the weights and the dual variables |
| 5. Solve | `make_solver(context).solve()` |

```cpp
auto context = sdca::make_context(sdca::make_input_feature(n, d, X), std::move(output),
                                  std::move(objective), W, A);       // W0 = center: optional 6th
auto kernel = sdca::make_context(sdca::make_input_kernel(n, K), std::move(output),
                                 std::move(objective), A);
```

Shapes are written with $n$ examples, $d$ features and $m$ classes.

## Inputs and outputs

```text
make_input_feature(num_examples, num_dimensions, features)
make_input_kernel(num_examples, kernel)
make_output_multiclass(first, last, num_classes)
make_output_multilabel(label_first, label_last, offset_first, offset_last, num_classes)
make_output_multilabel(labels, num_classes)
make_output_distribution(num_classes, num_examples, targets)
```

| Factory | Arguments |
| --- | --- |
| `make_input_feature` | The features, a pointer to `(n, d)` values. |
| `make_input_kernel` | The Gram matrix of the training examples, a pointer to `(n, n)` values. |
| `make_output_multiclass` | A range of `n` class labels, and the number of classes. |
| `make_output_multilabel`, five arguments | Label sets as one range of labels and one range of `n + 1` offsets. The sorted labels of example `i` are at the positions `offsets[i]` to `offsets[i + 1] - 1`. |
| `make_output_multilabel`, two arguments | Label sets as a `std::vector` of one sorted label vector per example. |
| `make_output_distribution` | Class probabilities, a pointer to `(n, m)` values. For the objective `l2_distillation`. |

Labels start at 0 and must be smaller than `num_classes`.

## Choosing an objective

```cpp
objective_spec cross_entropy_objective(double c = 1);
objective_spec topk_cross_entropy_objective(double c, size_type k);
objective_spec multiclass_hinge_objective(double c = 1, double gamma = 0);
objective_spec topk_hinge_alpha_objective(double c, size_type k, double gamma = 0);
objective_spec topk_hinge_beta_objective(double c, size_type k, double gamma = 0);
objective_spec multilabel_hinge_objective(double c = 1, double gamma = 0);
objective_spec multilabel_cross_entropy_objective(double c = 1);
```

Each factory returns an `objective_spec`. It throws `std::invalid_argument` for an invalid
parameter.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `c` | `1` | The loss weight $C$, finite and positive. The top-*k* factories have no default. |
| `k` | Required | The number of top classes, from 1 to `num_classes - 1`. |
| `gamma` | `0` | The smoothing of a hinge. `0` is the nonsmooth hinge, and a positive value selects the smoothed one. |

The losses are defined in [Loss definitions](../reference/losses.md). `multiclass_hinge` is
`topk_hinge_alpha` with `k = 1`.

The objective of a spec has a C++ type that depends on the loss. A visitor receives it:

```cpp
visit_multiclass_objective<Data, Result>(spec, visitor);   // one label per example
visit_multilabel_objective<Data, Result>(spec, visitor);   // label sets
```

Each function calls `visitor(objective)` once, with the objective in its own type. The
visitor is a functor with a templated `operator()`, as in the quick start. It usually builds
the context and solves. The template parameters `Data` and `Result` are described under
[Precision](#precision).

## Typed objectives

You can also construct an objective directly. Every objective type takes the template
parameters `<Data, Result>` and has a factory:

| Type | Factory | Arguments |
| --- | --- | --- |
| `l2_cross_entropy` | `make_objective_l2_cross_entropy` | `c = 1` |
| `l2_topk_cross_entropy` | `make_objective_l2_topk_cross_entropy` | `c`, `k` |
| `l2_topk_hinge_alpha`, `l2_topk_hinge_beta` | `make_objective_l2_topk_hinge_alpha`, `make_objective_l2_topk_hinge_beta` | `c`, `k` |
| `l2_topk_hinge_alpha_smooth`, `l2_topk_hinge_beta_smooth` | The same names with `_smooth` | `c`, `k`, `gamma` |
| `l2_multilabel_hinge` | `make_objective_l2_multilabel_hinge` | `c = 1` |
| `l2_multilabel_hinge_smooth` | `make_objective_l2_multilabel_hinge_smooth` | `c`, `gamma` |
| `l2_multilabel_cross_entropy` | `make_objective_l2_multilabel_cross_entropy` | `c = 1` |
| `l2_distillation` | `make_objective_l2_distillation` | `c = 1` |

A `_smooth` type with `gamma = 0` gives the nonsmooth hinge. `l2_distillation` trains
cross-entropy on class probabilities, with `make_output_distribution`.

## The context

```text
make_context(input, output, objective, weights, dual, center = nullptr)    features
make_context(input, output, objective, dual)                               Gram matrix
```

The context ties the data to your buffers. Every array is row-major and used in place, as in
the other interfaces ([array layouts](../reference/solver.md#array-layouts)).

| Buffer | Shape | Meaning |
| --- | --- | --- |
| `weights` | `(m, d)` | One weight vector per class. A Gram-matrix context has none. |
| `dual` | `(n, m)` | The dual variables, one block of `m` values per example. |
| `center` | `(m, d)` | Optional. The center $W_0$ of the regularizer. |

The solver reads the buffers at the start and writes the result into them. At the start, the
weights must equal `W0 + A' X` for the dual variables `A`. With zero dual variables, they
equal `W0`.

After `solve()`, read the result from the context:

| Member | Meaning |
| --- | --- |
| `context.status` | Why the solver stopped. Compare it with `sdca::solver_status::solved`. Reaching `max_epoch` does not guarantee convergence. |
| `context.status_name()` | The status as a string, such as `"solved"`. |
| `context.epoch` | The number of epochs that the fit ran. |
| `context.train.evals` | One entry per evaluation, with `epoch`, `primal`, `dual` and `relative_gap()`. |
| `context.is_kernel()` | Whether the context is on a Gram matrix. |

## Solver options

Set the options in `context.criteria` before you solve.

| Field | Default | Meaning |
| --- | --- | --- |
| `tol` | `1e-3` | The relative duality gap at which the fit stops as `solved`. |
| `max_epoch` | `1000` | The largest number of epochs. |
| `eval_epoch` | `10` | The number of epochs between evaluations of the duality gap. `0` evaluates only at the end. |
| `eval_on_start` | `false` | Also evaluate before the first epoch. |
| `recompute_primal` | `true` | Rebuild the weights from the dual variables at each evaluation. |
| `shrinking` | `shrinking_mode::automatic` | Speeds up hinge fits: `automatic`, `off`, `heuristic`, `safe` or `both` ([shrinking](../reference/solver.md#shrinking)). |
| `seed` | `0` | The order of the examples in the epochs. |
| `num_threads` | `SDCA_NUM_THREADS`, or else automatic | The threads of the evaluations. `1` is serial. The epochs are sequential ([threads](../notes/threads.md)). |
| `max_cpu_time`, `max_wall_time` | `0` | Time limits in seconds. `0` means no limit. A fit that reaches one stops with the status `max_cpu_time` or `max_wall_time`. |

All options but the time limits have the same names and defaults in the other interfaces
([solver options](../reference/solver.md#options)).

## Scores of a batch

```cpp
template <typename T>
void batch_scores(bool kernel, size_type n, size_type dim, size_type m,
                  const T* x, const T* coefficients, T* scores);
```

Computes the scores of `n` examples, of shape `(n, m)`, with one matrix product.

| `kernel` | `x` | `coefficients` |
| --- | --- | --- |
| `false` | The features, `(n, dim)` | The weights, `(m, dim)` |
| `true` | The kernel values between the `n` examples and the `dim` training examples, `(n, dim)` | The dual variables, `(dim, m)` |

The product comes from the external BLAS when the build has one, and from the built-in
products otherwise. With the built-in products, a fit gives identical results, bit for bit,
for every thread count and instruction set. An external BLAS rounds its products in its own way
([reproducibility](../notes/blas.md#reproducibility)). `sdca::blas_backend()` names the BLAS of
the build.

## Precision

| Template parameter | Sets |
| --- | --- |
| `Data` | The storage type of your buffers, `float` or `double`. |
| `Result` | The working arithmetic and the state of the solver. It defaults to `Data` for the loss functions and the objective factories. |

- **`<float, double>`** keeps internal `double` copies of the weights and the dual
  variables, in `context.primal_variables` and `context.dual_variables`. They are rounded
  into your `float` buffers at each evaluation.
- **Deduction.** The typed factories deduce `Result` from their arguments. A `double`
  literal therefore selects `double` work. Write `<float, float>` explicitly when you want
  `float` work.

See [Precision](../notes/precision.md) for when to use which.

## Logging

Logging is off by default.

| Call | Effect |
| --- | --- |
| `sdca::logging::set_level(level)` | Enables the messages of the solver. The levels are `warning`, `info`, `verbose` and `debug` of `sdca::logging::level`. |
| `sdca::logging::set_stream(os)` | Redirects the messages from `std::cout` to the stream `os`. |
| `sdca::logging::set_format(format)` | Sets the number format of the messages. |
