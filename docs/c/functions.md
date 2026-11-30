[Documentation](../README.md) › [C](../C.md) › Functions

# Functions

Shapes are written with `n` examples, `d` features and `num_classes` classes. Class labels
start at 0.

Every computing function returns a code of `enum sdca_result`
([return codes](conventions.md#return-codes)).

## `sdca_loss_evaluate`

```c
int sdca_loss_evaluate(const struct sdca_loss* loss, const struct sdca_execution* execution,
                       int dtype, size_t n, size_t num_classes, const void* scores,
                       const struct sdca_targets* targets, double* values, void* gradients);
```

Computes the loss of each example and, unless `gradients` is `NULL`, its gradient with
respect to the scores. It takes every loss.

| Parameter | Meaning |
| --- | --- |
| `loss` | The [loss](structs.md#loss) and its parameters. |
| `execution` | The [precision, the threads and `check_rows`](structs.md#precision-and-threads). |
| `dtype` | The storage type of the scores and the gradients: `SDCA_DTYPE_FLOAT32` or `SDCA_DTYPE_FLOAT64`. |
| `n`, `num_classes` | The numbers of examples and classes. `n` may be 0, and there are at least two classes. |
| `scores` | The scores, of shape `(n, num_classes)`. |
| `targets` | The [targets](structs.md#targets) of the loss. |
| `values` | Receives `n` loss values, as `double`. |
| `gradients` | Receives the gradients, of shape `(n, num_classes)`, in the `dtype`. May be `NULL`. |

A score of `-inf` masks its class, for every loss
([masked classes](../notes/masked-classes.md)). Examples that cannot be computed are described
under [invalid rows](conventions.md#invalid-rows).

## `sdca_dual_update`

```c
int sdca_dual_update(const struct sdca_loss* loss, double c,
                     const struct sdca_execution* execution, int dtype, size_t n,
                     size_t num_classes, const void* scores,
                     const struct sdca_targets* targets, const void* previous,
                     const double* norm2, void* out);
```

Takes one coordinate step of a training objective on each example and writes the new dual
variables.

| Parameter | Meaning |
| --- | --- |
| `loss` | A loss that can be trained ([training options](structs.md#training-options)). |
| `c` | The loss weight, finite and positive. |
| `execution`, `dtype`, `n`, `num_classes`, `targets` | As in `sdca_loss_evaluate`. |
| `scores` | The current scores, of shape `(n, num_classes)`, finite. |
| `previous` | The current dual variables, of shape `(n, num_classes)`. They must be feasible for the objective, as the dual variables of a fit are. `NULL` means zeros. |
| `norm2` | The squared norm of each example, `n` finite positive values. |
| `out` | Receives the new dual variables, of shape `(n, num_classes)`. It may be `previous` itself. |

## `sdca_model_fit`

```c
int sdca_model_fit(const struct sdca_loss* loss, const struct sdca_fit_options* options,
                   const struct sdca_execution* execution, const struct sdca_input* input,
                   size_t num_classes, const struct sdca_targets* targets,
                   const void* center, const void* initial_dual, void* weights, void* dual,
                   double* history, size_t history_rows, struct sdca_fit_result* result);
```

Trains a linear or kernel model with the SDCA solver
([objective](../reference/solver.md#objective)). There is no intercept.

| Parameter | Meaning |
| --- | --- |
| `loss` | A loss that can be trained. |
| `options` | The [training options](structs.md#training-options). |
| `execution` | The [precision and the threads](structs.md#precision-and-threads). |
| `input` | The [input](structs.md#input): features or a Gram matrix. |
| `num_classes` | The number of classes, at least 2. |
| `targets` | The [targets](structs.md#targets), one per example. |
| `center` | Optional. The center of the regularizer, of shape `(num_classes, d)`. `NULL` means zero. It must be `NULL` for a Gram matrix. |
| `initial_dual` | Optional. Dual variables for a warm start, of shape `(n, num_classes)`. `NULL` means zeros ([warm starts](conventions.md#warm-starts)). |
| `weights` | Receives the weights, of shape `(num_classes, d)`. `NULL` for a Gram matrix. |
| `dual` | Receives the dual variables, of shape `(n, num_classes)`. |
| `history` | Receives one row per evaluation ([history](conventions.md#history)). `NULL` with `history_rows = 0` records none. |
| `history_rows` | The number of rows that `history` can hold, at least `sdca_history_rows(options)`. |
| `result` | Receives the [status, the epochs and the history rows written](structs.md#fit-result). |

The outputs are in the dtype of the input.

## `sdca_model_scores`

```c
int sdca_model_scores(const struct sdca_input* input, size_t num_classes,
                      const void* coefficients, void* scores);
```

Computes the scores of `input.n` examples under a fitted model, with one matrix product of
the BLAS.

| Model | `input` | `coefficients` |
| --- | --- | --- |
| Linear | Features, of shape `(n, d)` | The weights, of shape `(num_classes, d)` |
| Kernel | `input.kind = SDCA_INPUT_KERNEL`, with the kernel values between the `n` examples and the `d` training examples, of shape `(n, d)` | The dual variables, of shape `(d, num_classes)` |

`scores` receives the result, of shape `(n, num_classes)`, in the dtype of the input.

## Sizes

```c
size_t sdca_history_rows(const struct sdca_fit_options* options);
size_t sdca_max_extent(void);
```

| Function | Returns |
| --- | --- |
| `sdca_history_rows` | The largest number of history rows that a fit with these options writes. It returns 0 for invalid options, with the message in `sdca_last_error()`. |
| `sdca_max_extent` | The largest size that a fit accepts. It bounds `n`, `d`, `num_classes` and the numbers of weights and dual variables. |

## Library information

```c
int sdca_abi_version(void);
const char* sdca_version(void);
const char* sdca_blas_backend(void);
const char* sdca_last_error(void);
```

| Function | Returns |
| --- | --- |
| `sdca_abi_version` | The ABI version of the library. Compare it with `SDCA_ABI_VERSION` of the header before any other call. |
| `sdca_version` | The version of the library, such as `"0.4.1"`. |
| `sdca_blas_backend` | The BLAS of the library: `"external"`, `"external: <library>"`, `"builtin"` or `"fallback"` ([BLAS](../notes/blas.md#which-blas-am-i-using)). |
| `sdca_last_error` | The message of the last failed call on this thread. It is `""` after a success. |

## Entry points of the PyTorch and JAX bindings

The PyTorch and JAX bindings use three more functions for their CPU route when their own
extensions are not built. They are part of the ABI, but most programs need only the
functions above.

```c
int sdca_loss_rows(const struct sdca_loss* loss, const struct sdca_row_options* options,
                   const struct sdca_execution* execution, int dtype, size_t n,
                   size_t num_classes, const void* scores,
                   const struct sdca_targets* targets, double* values, void* gradients);
int sdca_reduce_rows(int dtype, int reduction, size_t n, const double* values,
                     const double* terms, void* out);
int sdca_reduce_row_groups(int dtype, int reduction, size_t groups, size_t rows_per_group,
                           const double* values, const double* terms, void* out);
```

| Function | What it does |
| --- | --- |
| `sdca_loss_rows` | `sdca_loss_evaluate` with the options of the PyTorch and JAX losses. It also takes 16-bit storage, `SDCA_DTYPE_FLOAT16` and `SDCA_DTYPE_BFLOAT16`. `values` may be `NULL`. |
| `sdca_reduce_rows` | Reduces `n` loss values into `out`, of the `dtype` `float32` or `float64`. |
| `sdca_reduce_row_groups` | Applies the reduction 1 or 2 to each consecutive group of `rows_per_group` values, and writes one result per group. |

`struct sdca_row_options` holds the additional options of `sdca_loss_rows`. Start from
`SDCA_ROW_OPTIONS_INIT`.

| Field | Default | Meaning |
| --- | --- | --- |
| `probability_dtype` | `SDCA_DTYPE_FLOAT64` | The storage type of probability targets. |
| `upstream` | `1` | A factor of every gradient. |
| `row_upstream` | `NULL` | Optional. One factor per example. |

| `reduction` | Result |
| --- | --- |
| `0` | A copy of each value |
| `1` | The sum of the values |
| `2` | The sum divided by the sum of `terms`, or by the number of values when `terms` is `NULL` |
