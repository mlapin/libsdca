[Documentation](../README.md) › [C](../C.md) › Structs

# Structs

Shapes are written with `n` examples, `d` features and `num_classes` classes. Class labels
start at 0.

Each struct starts with the field `size`. Initialize a struct with its `SDCA_*_INIT` macro,
which sets `size` and the defaults.

## Loss

`struct sdca_loss` holds the loss and its parameters. `SDCA_LOSS_INIT(kind)` gives the
defaults of a kind. It is a constant expression, so it also works in C89 initializers.

The field `kind` is a value of `enum sdca_loss_kind`. There is one kind per shared name of
[Loss definitions](../reference/losses.md), such as `SDCA_LOSS_CROSS_ENTROPY`. The two variants
of `topk_hinge` are separate kinds, `SDCA_LOSS_TOPK_HINGE_ALPHA` and
`SDCA_LOSS_TOPK_HINGE_BETA` ([all names](../reference/names.md#losses-in-rust-and-c)).

| Field | Losses | Default | Meaning |
| --- | --- | --- | --- |
| `k` | Top-*k* losses | `0`, which means unset | The number of top classes. Required. |
| `gamma` | Hinges | `0` | The smoothing. `0` is the nonsmooth hinge. |
| `gamma` | Proximal losses | `1` | The step of the Moreau envelope, positive. |
| `temperature` | Distillation losses | `1` | The distillation temperature, positive. |
| `weight` | Single-label losses | `NULL` | Class weights: `num_classes` finite nonnegative values. `NULL` means that every weight is 1. |
| `label_smoothing` | `cross_entropy` | `0` | A value $\varepsilon$ from 0 to 1. |
| `ignore` | Single-label losses | `0` | Set it to 1 to ignore the examples with the label `ignore_index`. |
| `ignore_index` | Single-label losses | `-100` | The ignored label. Its examples have a zero loss and a zero gradient. |

A loss takes only its own parameters, and every other field must keep its default. A
parameter that the loss does not take returns `SDCA_INVALID_ARGUMENT`, with a message such
as "multilabel_hinge takes no parameter weight".

`weight`, `label_smoothing` and `ignore_index` are options of `sdca_loss_evaluate`, with the
definitions of PyTorch's `cross_entropy`
([options](../reference/targets.md#class-weights-label-smoothing-and-ignored-labels)).
`sdca_dual_update` and `sdca_model_fit` take only their defaults.

## Precision and threads

`struct sdca_execution` selects the working precision and the threads. Start from
`SDCA_EXECUTION_INIT`.

| Field | Default | Meaning |
| --- | --- | --- |
| `precision` | `SDCA_PRECISION_DEFAULT` | The working precision, described below. |
| `num_threads` | `0` | The largest number of threads. `0` uses `SDCA_NUM_THREADS`, or else the available CPUs ([threads](../notes/threads.md)). |
| `check_rows` | `0` | For `sdca_loss_evaluate`. With `1`, an example that cannot be computed is an error ([invalid rows](conventions.md#invalid-rows)). |
| `report` | `NULL` | Optional. A `struct sdca_loss_report` that receives the number of invalid rows and the index of the first one. |

| `precision` | Working precision |
| --- | --- |
| `SDCA_PRECISION_DEFAULT` | The storage type |
| `SDCA_PRECISION_FLOAT32` | `float`. It needs `float` storage. |
| `SDCA_PRECISION_FLOAT64` | `double` |

The storage types are `SDCA_DTYPE_FLOAT32` and `SDCA_DTYPE_FLOAT64`
([Precision](../notes/precision.md)).

## Targets

`struct sdca_targets` holds a kind and the fields of that kind. The other fields stay
`NULL`. Start from `SDCA_TARGETS_INIT`, which selects class labels.

| Kind | Fields | Losses |
| --- | --- | --- |
| `SDCA_TARGET_LABELS` | `labels`: `n` class labels | The single-label losses and `proximal_cross_entropy` |
| `SDCA_TARGET_LABEL_SETS` | `labels` and `offsets`: the labels of example `i` are at the positions `offsets[i]` to `offsets[i + 1] - 1` | `multilabel_hinge`, `multilabel_cross_entropy` |
| `SDCA_TARGET_MASK` | `mask`: label sets as bytes of 0 or 1, of shape `(n, num_classes)` | The same |
| `SDCA_TARGET_PROBABILITIES` | `probabilities`: `double` values, of shape `(n, num_classes)` | `cross_entropy` |
| `SDCA_TARGET_LOGITS` | `logits`: the logits of the teacher, in the dtype of the scores | `distillation`, `proximal_distillation` |

- **Labels** are `int64_t` values from 0 to `num_classes - 1`. A label out of range returns
  `SDCA_INVALID_ARGUMENT`, unless it is the ignored label.
- **Label sets** are sorted and have no duplicates. For training, each set is nonempty and
  leaves at least one class out.
- **Probabilities** are taken as given in `sdca_loss_evaluate`, as in PyTorch's
  `cross_entropy`. In `sdca_dual_update` and `sdca_model_fit` they must be finite and
  nonnegative, and the probabilities of each example must sum to one up to rounding. The
  library then trains on a normalized copy
  ([probability targets](../reference/targets.md#probability-targets)).

## Training options

`struct sdca_fit_options` holds the options of `sdca_model_fit`. Start from
`SDCA_FIT_OPTIONS_INIT`.

| Field | Default | Meaning |
| --- | --- | --- |
| `c` | `1` | The loss weight, finite and positive. |
| `tol` | `1e-3` | The relative duality gap at which the fit stops as solved. |
| `max_epoch` | `1000` | The largest number of epochs. |
| `eval_epoch` | `10` | The number of epochs between evaluations of the duality gap. `0` evaluates only at the end. |
| `eval_on_start` | `0` | Also evaluate before the first epoch. |
| `recompute_primal` | `1` | Rebuild the weights from the dual variables at each evaluation. |
| `shrinking` | `SDCA_SHRINKING_AUTO` | Speeds up hinge fits. The other objectives take `SDCA_SHRINKING_AUTO` only ([shrinking](../reference/solver.md#shrinking)). |
| `seed` | `0` | The order of the examples in the epochs. |

Every loss can be trained except the proximal and the distillation losses. `cross_entropy`
can also be trained on probability targets.

## Input

`struct sdca_input` describes the training data. Start from `SDCA_INPUT_INIT`.

| Field | Default | Meaning |
| --- | --- | --- |
| `kind` | `SDCA_INPUT_FEATURES` | `SDCA_INPUT_FEATURES`, or `SDCA_INPUT_KERNEL` for a Gram matrix. |
| `dtype` | `SDCA_DTYPE_FLOAT64` | The storage type of `x`. |
| `n`, `d` | `0` | The numbers of examples and features. For a Gram matrix, `d = n`. |
| `x` | `NULL` | The features, of shape `(n, d)`, or the Gram matrix, of shape `(n, n)`. |

## Fit result

`struct sdca_fit_result` receives the result of `sdca_model_fit`. Start from
`SDCA_FIT_RESULT_INIT`.

| Field | Meaning |
| --- | --- |
| `status` | Why the solver stopped ([status](conventions.md#status-of-a-fit)). |
| `epochs` | The number of epochs that the fit ran. |
| `history_rows` | The number of history rows written. |

## Example of a fit

```c
#include "sdca/c_api.h"

if (sdca_abi_version() != SDCA_ABI_VERSION) { /* mismatched library */ }
struct sdca_loss loss = SDCA_LOSS_INIT(SDCA_LOSS_CROSS_ENTROPY);
struct sdca_fit_options options = SDCA_FIT_OPTIONS_INIT;
struct sdca_execution execution = SDCA_EXECUTION_INIT;
struct sdca_input input = SDCA_INPUT_INIT;        /* float64 features */
struct sdca_targets targets = SDCA_TARGETS_INIT;  /* labels */
struct sdca_fit_result result = SDCA_FIT_RESULT_INIT;
input.n = n, input.d = d, input.x = x;
targets.labels = labels;
size_t rows = sdca_history_rows(&options);        /* or history NULL, rows 0 */
if (sdca_model_fit(&loss, &options, &execution, &input, num_classes, &targets, NULL, NULL,
                 w, a, history, rows, &result) != SDCA_OK)
  fprintf(stderr, "%s\n", sdca_last_error());
```

See [examples/c/train.c](../../examples/c/train.c) for a complete program.
