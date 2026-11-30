[Documentation](../README.md) › [Shared reference](../API.md) › BLAS

# BLAS

The solver uses a few BLAS routines: `scal` and `dot` during training, and one matrix
product (`gemm`) to score a batch of examples. The losses for PyTorch and JAX do not use
BLAS.

The library can link an external BLAS or use its own built-in products. An external BLAS
makes predictions on large batches faster. The built-in products need nothing else, and
their results do not depend on the thread count or the instruction set.

## What the wheels use

| Wheel | BLAS |
| --- | --- |
| macOS `arm64` | Accelerate |
| Linux `x86_64` | The OpenBLAS of the `scipy-openblas32` package, which `pip` installs as a dependency |

## Building from source

Every build selects the BLAS by the same rule: `pip install`, `python/build.py`, the Rust
crate and CMake. One machine therefore gets one backend in every interface.

| `SDCA_BLAS_BACKEND` | Effect |
| --- | --- |
| `AUTO` (default) | Link the first BLAS that is found: Accelerate, OpenBLAS, CBLAS, then BLAS. If none is found, use the built-in products and warn. |
| `EXTERNAL` | Require an external BLAS. The build fails without one. |
| `BUILTIN` | Use the built-in products. |

`SDCA_BLAS` names a BLAS by its linker flags, such as `-lopenblas`, in place of the list
that `AUTO` tries. [DEPENDENCIES.md](../../DEPENDENCIES.md) has the commands for each
interface.

## Which BLAS am I using?

`sdca_blas_backend()` in C and `sdca::blas_backend()` in C++ return `"external"`,
`"builtin"` or `"fallback"`. The Linux wheels report
`"external: OpenBLAS (scipy-openblas32)"`.

`"fallback"` means that `AUTO` found no BLAS and took the built-in products. The build
warns about it, the first NumPy `fit` of a process warns once with a `RuntimeWarning`, and
the C++ solver logs it at the warning level.

## Threads of the Linux wheels

NumPy and libsdca each load their own OpenBLAS, and SciPy loads a third. Each reads
`OPENBLAS_NUM_THREADS`, or else `OMP_NUM_THREADS`, and `threadpoolctl.threadpool_limits`
sets them all. If calls that alternate between two of the copies slow down, use fewer
threads or a shorter `OPENBLAS_THREAD_TIMEOUT`.

## Reproducibility

With the built-in products, every result is identical, bit for bit, for every thread count
and instruction set ([threads](threads.md#the-number-of-threads-does-not-change-the-results)).

An external BLAS rounds its products in its own way. Two things can then differ in the last
bits between BLAS libraries, their versions and their thread settings:

- the dual objective of the smoothed hinges, and with it the reported gap and the epoch at
  which a fit stops;
- the scores of predictions.

Scores from NumPy's `decision_function` come from NumPy's own matrix product.
