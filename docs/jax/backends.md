[Documentation](../README.md) › [JAX](../JAX.md) › Backends and precision

# Backends and precision

## Backends

Every loss takes a `backend` option:

| `backend` | What runs | Where | Derivatives |
| --- | --- | --- | --- |
| `"auto"` (default), `"kernel"` | libsdca's kernels, as one call inside the compiled program | CPU and CUDA | First order, in reverse mode |
| `"composed"` | The same formulas written with `jax.numpy` | Any device | Higher orders and forward mode for [some losses](transformations.md#higher-derivatives-and-forward-mode) |

The kernels are the reason to use the library. On the CPU they are compiled on first use
([build tools](#build-tools)). On CUDA they are the Triton kernels that `libsdca.torch`
runs. Both interfaces share the kernels, so an example gets the same loss and gradient in
`libsdca.jax` and in `libsdca.torch`. The composed backend covers what the kernels do not:
other devices, second derivatives and forward mode.

`"auto"` never switches to the composed backend silently. Where no kernel can compute a
call, it raises `NotImplementedError` with a message that names `backend="composed"`. This
happens in three cases:

- The arrays are on a platform other than the CPU and CUDA.
- On CUDA, jax-triton is not installed and the launcher of the kernels cannot be built.
- A CUDA input is beyond the limits of the kernels. The limits are the same as for
  [PyTorch](../torch/backends.md).

An array that is committed to the CPU is computed on the CPU, also when a GPU is present.

## Which path does a call take?

`explain_backend` reports the backend of a call and the reason:

```text
explain_backend(loss, /, *args, **kwargs) -> (backend, reason)
```

| Parameter | Meaning |
| --- | --- |
| `loss` | One of the loss functions of `libsdca.jax`. A wrapper such as a lambda, a `functools.partial` or a compiled function raises `TypeError`. |
| `*args`, `**kwargs` | The arguments of the call `loss(*args, **kwargs)`. |

It returns the backend, `"kernel"` or `"composed"`, and a sentence that says what runs. It
runs the call as given, so it works with concrete arrays and inside a function under `jit`.

```python
from libsdca.jax import explain_backend, topk_hinge_loss

explain_backend(topk_hinge_loss, logits, labels, k=2)
# ('kernel', 'the CPU kernels through the FFI target (float32 work)')

explain_backend(topk_hinge_loss, logits, labels, k=2, backend="composed")
# ('composed', "jax.numpy in float32 (backend='composed')")
```

## Precision

Every loss takes a `precision` option. It sets the arithmetic of the computation, which is
separate from the dtype of the arrays:

| `precision` | Arithmetic |
| --- | --- |
| `None` (default) | `float32` for `float16`, `bfloat16` and `float32` logits, `float64` for `float64` logits |
| `"float32"` | The same. It is an error for `float64` logits. |
| `"float64"` | `float64` for any logits. With `backend="composed"` it needs `jax_enable_x64`. |

`jnp.float32` and `jnp.float64` are accepted too. Gradients always have the dtype of the
logits. Loss values are `float32`, or `float64` when the logits or the class probabilities
are `float64`.

The kernels do not need `jax_enable_x64` for `precision="float64"`. JAX itself needs the
flag to hold `float64` arrays. See [Precision](../notes/precision.md) for how to choose.

## Subnormal results on the CPU

The kernels return losses and gradients down to the subnormal range, but XLA's own
operations on the CPU flush such numbers to zero. A sum that JAX takes over very small
per-example losses, and the results of `backend="composed"`, can therefore be zero where
the kernels return a small positive number
([Known limits](../notes/limits.md#jax-on-the-cpu)).

## Build tools

On first use, libsdca compiles its CPU kernels for the installed JAX and caches them. The
first call can take a few minutes. Later calls load the cache. The build runs again after
an upgrade of JAX or of the compiler.

The build needs a C++17 compiler and a JAX release that provides `jax.ffi`:

| System | C++17 compiler |
| --- | --- |
| Debian, Ubuntu | The package `build-essential` |
| macOS | The Xcode Command Line Tools (`xcode-select --install`) |

**Without build tools** the losses still work:

- CPU calls run the same kernels from the prebuilt library in the wheel. They give the
  same results under `jit`, `grad` and `vmap`, with more overhead per call.
- A `RuntimeWarning` says so once per process and names the failed build step. Its text
  also asks for the Python headers, which the JAX build does not use.
  `explain_backend` reports the path in use.
- On CUDA the kernels need jax-triton or the compiled launcher. Without both, a call
  raises `NotImplementedError`, as described [above](#backends).

The environment variable `SDCA_JAX_FFI` controls the build of the CPU kernels:

| `SDCA_JAX_FFI` | Effect |
| --- | --- |
| `auto` (default) | Build on first use. A failed build is not retried for 24 hours. |
| `on` | Build, and retry a failed build now. |
| `off` | Never build, and use the prebuilt library without the warning. |

`SDCA_JAX_CUDA_FFI` takes the same values. It controls the build of the CUDA launcher,
which is used when jax-triton is not available. `SDCA_CACHE_DIR` sets the cache directory.
All variables are listed in [Environment variables](../reference/environment.md).
