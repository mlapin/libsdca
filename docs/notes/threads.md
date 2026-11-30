[Documentation](../README.md) › [Shared reference](../API.md) › Threads

# Threads and reproducibility

libsdca uses several threads for large batches on the CPU. This page explains how many
threads a call uses, how to change that number, and why the number never changes a result.

It covers the CPU paths: NumPy, scikit-learn, Rust, C, C++, and the CPU kernels of PyTorch
and JAX. It does not cover CUDA.

## The number of threads does not change the results

A call returns exactly the same numbers with one thread as with many. "Exactly" means
bit for bit: every loss value, every gradient entry and every trained weight has the same
binary representation, not only the same value up to rounding. This holds because each
example is computed on its own, by the same code, whichever thread runs it.

You can check it yourself:

```python
import numpy as np
import libsdca

rng = np.random.default_rng(0)
logits = rng.normal(size=(20000, 64)).astype(np.float32)
labels = rng.integers(0, 64, size=20000)

loss_1, grad_1 = libsdca.loss_and_grad(logits, labels, num_threads=1)
loss_8, grad_8 = libsdca.loss_and_grad(logits, labels, num_threads=8)
assert loss_1.tobytes() == loss_8.tobytes()
assert grad_1.tobytes() == grad_8.tobytes()
```

So the number of threads affects the speed only. You can set it freely, or leave it to the
library, and compare runs from machines with different numbers of CPUs.

## Setting the number of threads

| Interface | Setting | Default |
| --- | --- | --- |
| NumPy: `loss_and_grad`, `coordinate_update`, `fit` | The argument `num_threads` | `None` |
| scikit-learn: `SDCAClassifier` | The argument `n_jobs`. `-1` means all CPUs, `-2` all but one, as in joblib | `None` |
| Rust | `Threads::Count(n)`, passed to `Settings::with_threads` or `Solver::with_threads` | `Threads::FromEnv` |
| C | The field `num_threads` of `struct sdca_execution` | `0` |
| C++ solver | The field `context.criteria.num_threads` | Not set |
| PyTorch | `torch.set_num_threads(n)`. The CPU kernels use PyTorch's own number of threads | PyTorch's default |
| JAX | The environment variable `SDCA_NUM_THREADS` | Not set |

The values mean the same in every interface that takes a number:

| Value | Threads |
| --- | --- |
| The default (`None`, `Threads::FromEnv`, `0` in C, not set in C++) | The value of `SDCA_NUM_THREADS` if it is set. Otherwise the library chooses ([below](#the-automatic-choice)). |
| `1` | The calling thread only. No other thread is used. |
| `n` | At most `n` threads. |

`SDCA_NUM_THREADS` sets the default for a whole process, without a change to the code:

```bash
SDCA_NUM_THREADS=4 python train.py
```

It takes a whole number below 4096. `1` makes every call serial, and `0` selects the
automatic choice. The library reads the variable once, at the first call, so a change
later in the same process has no effect. An argument given in the code takes precedence
over the variable.

## The automatic choice

When no number is given, the library picks one for each call:

1. **Start from the CPUs that the process may use.** On Linux this respects the CPU
   affinity of the process, for example in a container or under `taskset`.
2. **Respect the limit of an OpenMP runtime.** If the process has loaded one, as PyTorch
   does, its number of threads is the upper limit. `torch.set_num_threads` sets it. If no
   OpenMP runtime is loaded, `OMP_NUM_THREADS` is the upper limit when it is set.
3. **Share the CPUs among calls that run at the same time.** Two calls from two Python
   threads each get about half.
4. **Use fewer threads for less work.** The library measures how long the examples take as
   it runs. A call whose work takes well under a millisecond stays on the calling thread,
   because starting other threads would cost more than it saves. A larger call gets
   threads in proportion to its work, and never more threads than examples.

A given number `n` is an upper limit in the same way: a small call still runs on the
calling thread. Only rule 3 does not apply to it.

Two kinds of calls always run on the calling thread: a call with the automatic choice that
is made from inside a parallel region of OpenMP, and a call that is made from one of
libsdca's own worker threads.

The threads come from the OpenMP runtime of the process when one is loaded on Linux.
Otherwise libsdca starts its own worker threads at the first parallel call and keeps them
for later calls.

## What runs in parallel

| Operation | Parallel part | Sequential part |
| --- | --- | --- |
| Loss evaluations, coordinate steps | The examples of the batch | None |
| Training with `fit` | The evaluations of the duality gap, the screening passes of [shrinking](../reference/solver.md#shrinking), and the validation of a Gram matrix | The epochs of coordinate ascent, which update one example after another |
| Predictions of a trained model | One matrix product. An external BLAS runs it on its own threads ([BLAS](blas.md#threads-of-the-linux-wheels)) | None |

Training time therefore depends little on the number of threads, unless the fit evaluates
the duality gap often or the data is large.

## What else is reproducible

- **Runs:** a fit is deterministic. With the same build of the library, the same data,
  options and `seed` give the same model. The seed sets the order in which the epochs visit
  the examples.
- **Interfaces:** NumPy, scikit-learn, Rust, C and C++ call one implementation of each
  loss and of the solver, and the CPU kernels of PyTorch and JAX use the same loss code.
  The language does not change how a result is computed.
- **Instruction set:** the built-in matrix products of the solver give identical
  results, bit for bit, on every instruction set, such as AVX2 and AVX-512.
- **External BLAS:** a BLAS library rounds its products in its own way. Solver results can
  then differ in the last bits between BLAS libraries, their versions and their thread
  settings ([BLAS](blas.md#reproducibility)). Build with the built-in products when you
  need identical results everywhere.
- **Floating-point settings of the caller:** every call into the native library computes
  with subnormal numbers enabled and with rounding to nearest, even if the caller has
  switched on flush-to-zero. The caller's settings are restored when the call returns.
