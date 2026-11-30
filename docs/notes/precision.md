[Documentation](../README.md) › [Shared reference](../API.md) › Precision

# Precision

The library separates two things:

- the **storage dtype** of your arrays and tensors, which the results keep;
- the **working precision** of the arithmetic, which the `precision` option selects.

## Working precision

| Storage dtype | `precision=None` (default) | `"float32"` | `"float64"` |
| --- | --- | --- | --- |
| `float16`, `bfloat16` | `float32` | `float32` | `float64` |
| `float32` | `float32` | `float32` | `float64` |
| `float64` | `float64` | See below | `float64` |

Asking for `"float32"` work on `float64` data is an error in PyTorch and JAX, because
gradients keep the dtype of the logits. NumPy casts the data to `float32` and returns
`float32` arrays.

## Which one to choose

- **The default** is accurate for training. Results are within a small multiple of the
  `float32` rounding error ([Known limits](limits.md#float32-work)).
- **`"float64"`** gives results that are rounded once from `float64`. Use it for reference
  values in tests, and when the default accuracy is not enough. It is slower.
- **Solver fits in `float32`** can stall close to the optimum, because updates smaller than
  half a rounding step are lost. `precision="float64"` keeps the solver's state in
  `float64` and converges further. It needs `8(d + n)m` more bytes. Either way, the duality
  gap is checked on the returned arrays.

## Outputs

| Output | Dtype |
| --- | --- |
| Weights, dual variables, gradients | The storage dtype |
| Loss values in NumPy, Rust, C and C++ | `float64` |
| Loss values in PyTorch and JAX | `float32` for 16-bit logits, and the dtype of the logits otherwise |

With `float64` class probabilities as targets, PyTorch and JAX return a `float64` loss.

## By interface

| Interface | Storage | How to select the working precision |
| --- | --- | --- |
| PyTorch, JAX | Any floating-point dtype | `precision=None`, `"float32"` or `"float64"`. In JAX, `"float64"` with `backend="composed"` needs `jax_enable_x64`. |
| NumPy | `float32` or `float64`. 16-bit arrays are cast to `float32`, and integers to `float64`. | The same `precision` option |
| Rust | `f32` or `f64` | `Precision::Float32` or `Precision::Float64` |
| C | The `dtype` argument, `float32` or `float64` | The field `precision` of `struct sdca_execution` |
| C++ | The template parameter `Data` | The template parameter `Result` |

## Things to know

- **`float32` work bounds the accuracy** of the results. Some steps still run in `float64`
  where `float32` would lose them, such as the sums over the classes of the entropy losses.
- **Extreme parameter values.** A `gamma` or `temperature` outside the normal range of
  `float32` switches the computation to `float64`. The solver needs `C` and its products
  with the squared norms of the examples to be normal numbers of the storage dtype.
- **Means that would overflow.** A mean of finite losses is computed with scaling when
  their sum would overflow, so a representable mean is returned.
- **Compiler flags.** Build the C++ code with IEEE semantics:
  `-fno-fast-math -ffp-contract=off`. `-ffast-math` and `-Ofast` break the checks for
  nonfinite inputs and the compensated sums.
