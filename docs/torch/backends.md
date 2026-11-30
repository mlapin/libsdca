[Documentation](../README.md) › [PyTorch](../TORCH.md) › Devices and backends

# Devices, backends and precision

## Backends

Every loss takes a `backend` option:

| `backend` | What runs | Where | Derivatives |
| --- | --- | --- | --- |
| `"auto"` (default), `"kernel"` | libsdca's fused kernels | CPU and CUDA | First order |
| `"composed"` | The same formulas written with PyTorch operations | Any device | Higher orders and forward mode for [some losses](compilation.md#higher-derivatives) |

The kernels are faster and more accurate, and they are the reason to use the library. The
composed backend covers what the kernels do not: other devices, second derivatives and
forward mode.

`"auto"` never switches to the composed backend silently. Where no kernel can compute a
call, it raises `NotImplementedError` with a message that names `backend="composed"`. This
happens in three cases:

- the tensors are on a device other than CPU and CUDA;
- Triton is not available on CUDA;
- a CUDA input is beyond the limits of the kernels (below).

| CUDA kernel limit | Value |
| --- | --- |
| Classes | 2^25 |
| Examples | 2^28 |
| `k` of the top-*k* losses | 256 (32 for the smoothed top-*k* hinge) |

## Which path does a call take?

`explain_backend` reports the path of a call without computing it:

```text
explain_backend(loss, /, *args, **kwargs) -> (backend, reason)
```

```python
from libsdca.torch import explain_backend, topk_hinge_loss

explain_backend(topk_hinge_loss, logits, labels, k=2)
# ('kernel', 'the CPU kernels (float32 work)')
```

Pass a libsdca loss function or module, followed by the arguments of the call. A wrapper
such as a lambda, a `functools.partial` or a compiled function raises `TypeError`.

## Precision

Every loss takes a `precision` option. It sets the arithmetic of the computation, which is
separate from the dtype of the tensors:

| `precision` | Arithmetic |
| --- | --- |
| `None` (default) | `float32` for 16-bit and `float32` logits, `float64` for `float64` logits |
| `"float32"` | The same. It is an error for `float64` logits. |
| `"float64"` | `float64`, with the results rounded once to the output dtype |

`torch.float32` and `torch.float64` are accepted too. Gradients always have the dtype of the
logits. Loss values are `float32` for 16-bit logits and have the dtype of the logits
otherwise.

The default is accurate for training. Use `"float64"` when you need correctly rounded
results, for example as a reference in a test. See [Precision](../notes/precision.md) and
[Known limits](../notes/limits.md) for the details.

## Build tools

On first use, libsdca compiles its CPU kernels for the installed PyTorch and caches them.
The first call can take a few minutes. Later calls load the cache.

| Needs | Debian/Ubuntu | macOS |
| --- | --- | --- |
| A C++17 compiler | `build-essential` | Xcode Command Line Tools |
| Python headers | `python3-dev` | included |

conda and uv-managed Pythons include the headers. On Linux, `libsdca[torch]` also installs a
C compiler that Triton can use for the CUDA kernels when the machine has none.

**Without build tools** the losses still work:

- CPU calls run the same kernels from the prebuilt library in the wheel, with a little more
  overhead per call.
- CUDA calls launch their kernels through Python, with much more overhead per call.
- A `RuntimeWarning` says so once per process and names the failed build step.
  `explain_backend` reports the path in use.

The environment variable `SDCA_CPU_EXTENSION` controls the build:

| `SDCA_CPU_EXTENSION` | Effect |
| --- | --- |
| `auto` (default) | Build on first use. A failed build is not retried for 24 hours. |
| `on` | Build, and retry a failed build now. |
| `off` | Never build, and use the fallbacks without the warning. |

`SDCA_CACHE_DIR` sets the cache directory. All variables are listed in
[Environment variables](../reference/environment.md).
