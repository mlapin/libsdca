[Documentation](../README.md) › [C](../C.md) › Conventions

# Conventions

## Return codes

| Code | Value | Meaning |
| --- | --- | --- |
| `SDCA_OK` | `0` | Success. |
| `SDCA_INVALID_ROWS` | `1` | `sdca_loss_evaluate` wrote every output, and some examples are `NaN`. |
| `SDCA_INVALID_ARGUMENT` | `-2` | An argument is invalid. The outputs are left as given. |
| `SDCA_FAILURE` | `-1` | A computation or an allocation failed. The outputs are unspecified. |

Errors are negative. After any code but `SDCA_OK`, `sdca_last_error()` returns a message.
The message is local to the thread.

Every call validates all its arguments before it writes any output.

## Invalid rows

A row is one example of the batch. `sdca_loss_evaluate` cannot compute an example with a
`NaN` or `+inf` score, with every class masked, or with an empty label set.

| `execution.check_rows` | Behavior |
| --- | --- |
| `0` (default) | The example gets a `NaN` value and a `NaN` gradient. The call writes every output, and the other examples hold their results. It returns `SDCA_INVALID_ROWS`. |
| `1` | The call returns `SDCA_INVALID_ARGUMENT` before it writes any output. This costs one more pass over the scores. |

The number of invalid rows and the index of the first one are in `sdca_last_error()`, and in
`execution.report` if it is given.

A label out of range is not an invalid row. It returns `SDCA_INVALID_ARGUMENT`, with
PyTorch's message, such as `Target 7 is out of bounds.`

## Status of a fit

| Status | Meaning |
| --- | --- |
| `SDCA_STATUS_SOLVED` | The duality gap reached `tol`. Only this status guarantees the duality gap. |
| `SDCA_STATUS_MAX_EPOCH` | The epoch limit was reached first. |
| `SDCA_STATUS_NO_PROGRESS` | The objectives stopped improving. |
| `SDCA_STATUS_FAILED` | A coordinate step failed numerically. The outputs hold the last consistent state. |

A fit that stops with any of these statuses returns `SDCA_OK`. Check `result.status`.

## Warm starts

`initial_dual` must be feasible for the objective, and the library checks it. For the
single-label losses, the library sets the entry of the label so that the dual variables of
each example sum to zero. It then builds the weights from the center and the dual variables.
`initial_dual` may be the `dual` output itself.

## History

The history has `SDCA_HISTORY_FIELDS` columns of `double`, named by
`enum sdca_history_field` ([fields](../reference/solver.md#results)). A fit writes one row per
evaluation, at most `sdca_history_rows(&options)` rows. It reports the number of rows
written in `result.history_rows`.

## Array layouts

Every array is dense and row-major. The library uses your buffers in place
([array layouts](../reference/solver.md#array-layouts)).

| Array | Shape |
| --- | --- |
| Features | `(n, d)` |
| Gram matrix | `(n, n)` |
| Scores, dual variables | `(n, num_classes)` |
| Weights, regularizer center | `(num_classes, d)`: one weight vector per class |

## Versioning

Check `sdca_abi_version() == SDCA_ABI_VERSION` once, before any other call. Within an ABI
version, fields are only appended to the structs, and the library accepts every struct size
of that version.
