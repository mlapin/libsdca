[Documentation](../README.md) › [Shared reference](../API.md) › Errors

# Errors

The library separates three kinds of problems. Each interface reports them in its own way.

| Kind | Examples |
| --- | --- |
| Invalid input or option | A wrong type or shape, `k = 0`, a label outside the classes, a parameter that the loss does not take |
| Invalid example in a loss evaluation | `NaN` or `+inf` scores, an empty label set, an example with every class masked |
| Numerical failure | A step of the solver that fails |

## By interface

| Interface | Invalid input or option | Invalid example | Numerical failure |
| --- | --- | --- | --- |
| NumPy, scikit-learn | `ValueError` or `TypeError` | `NaN` for that example and one `InvalidRowsWarning` per call | `RuntimeError`. A returned fit reports it in its status. |
| PyTorch | `TypeError` or `ValueError` | `NaN` for that example, silently | `RuntimeError` or `NaN`, depending on the backend |
| JAX | `TypeError` or `ValueError` | `NaN` for that example, silently | `NaN` |
| Rust | `Error::InvalidArgument` | `NaN` for that example and a `LossReport` with the count | `Error::Native` |
| C | `SDCA_INVALID_ARGUMENT` | `NaN` for that example and the return code `SDCA_INVALID_ROWS` | `SDCA_FAILURE`, with the message in `sdca_last_error()` |
| C++ | `std::invalid_argument` | `std::invalid_argument` | `std::runtime_error` |

The interface guides have the details: [PyTorch](../torch/losses.md#errors),
[JAX](../jax/losses.md#errors), [NumPy](../python/losses-and-gradients.md),
[Rust](../RUST.md#errors-and-convergence), [C](../c/conventions.md) and
[C++](../cpp/losses.md#loss-values-and-gradients).

## Invalid input

Arguments, options and targets are checked before anything is written.

- **One text per error.** Every interface reports an error with the same message. Where
  PyTorch has a message for it, the library uses PyTorch's, such as
  `Target 7 is out of bounds.`
- **Labels out of range.** A label that is neither a class nor the ignored label is an
  invalid argument. On the CPU, PyTorch raises `IndexError`. JAX raises an error with the
  same message, whose type depends on how the call runs ([JAX errors](../jax/losses.md#errors)).
  On CUDA and in traced composed calls they cannot raise, and return `NaN` for the example.
- **No kernel for a call.** PyTorch and JAX raise `NotImplementedError` that names
  `backend="composed"` where the default backend has no kernel
  ([PyTorch](../torch/backends.md), [JAX](../jax/backends.md)).

## Invalid rows

A row is one example of the batch. When a loss evaluation cannot compute an example, that
example gets a `NaN` loss and a `NaN` gradient. The other examples keep their results.

The option `check_rows` turns this into an error. It checks every example before anything
is written, at the cost of one more pass over the scores.

| Interface | Default | With row checks |
| --- | --- | --- |
| NumPy | `InvalidRowsWarning` | `check_rows=True` raises `ValueError` |
| Rust | `LossReport` with `invalid_rows` and `first_invalid_row` | `Settings::with_check_rows(true)` returns `Error::InvalidArgument` |
| C | Returns `SDCA_INVALID_ROWS`, a nonnegative code. The count and the first invalid row are in `sdca_last_error()` and in the optional `sdca_loss_report`. | `sdca_execution.check_rows = 1` returns `SDCA_INVALID_ARGUMENT` |

Scores of `-inf` are valid. They mask their class
([Masked classes](../notes/masked-classes.md)).

Probability targets of a loss evaluation are taken as given, as in PyTorch's
`cross_entropy`. Training requires distributions
([Probability targets](targets.md#probability-targets)).
