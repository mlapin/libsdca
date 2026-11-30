# Using `libsdca` (Guide for AI Coding Assistants)

A short reference for AI coding assistants that integrate `libsdca` into user code. Usage
examples are in the [README](README.md#quick-start). Every page of the documentation is
listed in [docs/README.md](docs/README.md).

## Installation

```bash
pip install libsdca              # NumPy solver and losses (numpy>=1.23)
pip install 'libsdca[torch]'     # PyTorch losses (torch>=2.1)
pip install 'libsdca[jax]'       # JAX CPU losses (jax>=0.4.35)
pip install 'libsdca[jax-cuda]'  # JAX CUDA losses (Linux, Python 3.11+, NVIDIA driver 580+)
pip install 'libsdca[sklearn]'   # SDCAClassifier (scikit-learn>=1.6)
cargo add libsdca                # Rust crate (Rust>=1.74 and a C++11 compiler)
```

- **Wheels:** Linux `x86_64` (`manylinux_2_28`) and macOS `arm64` (11+). Other platforms
  build the sdist with a C++11 compiler.
- **First-use builds:** PyTorch and JAX compile their CPU kernels on first use. This needs a
  C++17 compiler and, for PyTorch, Python headers (`build-essential python3-dev` on Debian/Ubuntu,
  `xcode-select --install` on macOS), and the first call can take a few minutes. Without
  them the losses still work, with more overhead per call and a one-time warning
  ([build tools](docs/torch/backends.md#build-tools)).
- **Check the selected path:** `libsdca.torch.explain_backend(cross_entropy, logits, target)`
  returns `(backend, reason)` for the call `cross_entropy(logits, target)`.
  `libsdca.jax.explain_backend` does the same for JAX. Pass the libsdca loss itself and the
  options of the call as keywords, as in
  `explain_backend(topk_hinge_loss, logits, target, k=2)`. A lambda, a `functools.partial`
  or a compiled function raises `TypeError`.

### Building from source

| Interface | Build | Guide |
| --- | --- | --- |
| Python | `pip install .` from a checkout | [DEPENDENCIES.md](DEPENDENCIES.md#python) |
| C++ (header-only) | `cmake -S . -B build && cmake --build build --target install`, then `find_package(libsdca CONFIG)` and `libsdca::libsdca` | [CPP.md](docs/CPP.md) |
| C | The same with `-DSDCA_BUILD_C_API=ON`; link `libsdca::sdca_c` | [C.md](docs/C.md) |
| Rust | `cargo build` | [RUST.md](docs/RUST.md#building) |

Without CMake, compile C++ with `-DBLAS_BUILTIN -pthread -fno-fast-math -ffp-contract=off`.
BLAS selection is described in [BLAS](docs/notes/blas.md).

## Which API to use

| User goal | API | Guide |
| --- | --- | --- |
| Try a drop-in for `torch.nn.CrossEntropyLoss` (labels or probabilities, weights, label smoothing) | `libsdca.torch.CrossEntropyLoss`, `cross_entropy` | [Cross-entropy as a drop-in](docs/torch/cross-entropy.md) |
| Large-vocabulary head and cross-entropy without the logits | `LinearCrossEntropyLoss`, `linear_cross_entropy` | [Linear layer and cross-entropy](docs/torch/linear-cross-entropy.md) |
| Top-*k*, hinge and multilabel losses in PyTorch | `TopKCrossEntropyLoss`, `TopKHingeLoss`, `MulticlassHingeLoss`, `MultilabelHingeLoss`, `MultilabelCrossEntropyLoss` | [PyTorch losses](docs/torch/losses.md) |
| Distillation from teacher logits in PyTorch | `DistillationLoss`, `distillation_loss` | [Distillation](docs/torch/distillation.md) |
| Accurate `log_softmax` and `softmax` (for `nll_loss(log_softmax(x), y)`) | `libsdca.torch.log_softmax`, `softmax`, `LogSoftmax`, `Softmax`; `libsdca.jax.log_softmax`, `softmax` | [PyTorch](docs/torch/softmax.md), [JAX](docs/jax/softmax.md) |
| Check the cross-entropy gradient on a batch of a run, or the invariants of any loss | `libsdca.torch.check_cross_entropy_gradient`, `check_loss` | [Gradient checks](docs/torch/gradient-checks.md) |
| Losses in JAX (`jit`, `grad`, `vmap`) | `libsdca.jax` | [JAX losses](docs/jax/losses.md) |
| Drop-ins for optax's softmax cross-entropies and multiclass hinge | `libsdca.optax` | [optax drop-ins](docs/jax/optax.md) |
| Linear or kernel SVM or softmax classifier (scikit-learn) | `libsdca.sklearn.SDCAClassifier` | [PYTHON.md](docs/python/classifier.md) |
| The same with the history of the duality gap and warm starts | `libsdca.fit(X, y, loss)` with loss objects such as `libsdca.TopKHinge(k=2)` | [PYTHON.md](docs/python/training.md) |
| Losses and gradients on NumPy arrays | `libsdca.loss_and_grad(logits, target, loss)` | [PYTHON.md](docs/python/losses-and-gradients.md) |
| Rust, C++, C | Crate `libsdca`, headers `sdca/*.h`, library `libsdca_c` | [Rust](docs/RUST.md), [C++](docs/CPP.md), [C](docs/C.md) |

## Pitfalls

- **Class axis:** every PyTorch loss takes classes on `dim=1` (`dim=0` for 1-D logits), as
  `F.cross_entropy` does. JAX losses take them on `axis=-1`.
- **Loss parameters** belong to their loss: `TopKHingeLoss(k=2)`, `libsdca.TopKHinge(k=2)`.
  A parameter of another loss is an error, and the top-*k* losses have no default `k`.
  PyTorch and JAX options are keyword-only.
- **Backends:** `"auto"` (default) and `"kernel"` run libsdca's kernels. Where no kernel can
  compute a call, they raise `NotImplementedError` that names `backend="composed"`. They
  never fall back silently.
- **Derivatives:** the kernels are first order. Pass `backend="composed"` for higher
  derivatives or forward mode ([PyTorch](docs/torch/compilation.md#higher-derivatives),
  [JAX](docs/jax/transformations.md)).
- **Distillation** takes raw logits for the student and the teacher and applies no $T^2$
  factor.
- **Memory:** a PyTorch backward pass can write the gradient into the memory of the logits
  when nothing else refers to them, and warns once when something does. Pass
  `reuse_logits=False` to turn this off ([memory](docs/torch/memory.md)).
- **Evaluation:** wrap a PyTorch loss in `torch.no_grad()` when only its value is needed.
- **Zero-sum checks:** the gradient entries of an example sum to zero only up to rounding.
  Test against the bound in [Row sums](docs/notes/limits.md#row-sums), not against an exact
  zero.
- **Solver objective:** $\frac12\Vert W \Vert_2^2 + C\sum_i \ell_i$ with no intercept.
  Standardize the features. When there are many more features than examples, pass a Gram
  matrix ([solver](docs/reference/solver.md)).
- **Convergence:** only `status == "solved"` guarantees the duality gap
  ([results](docs/reference/solver.md#results)).
- **Precision:** `precision=None` follows the dtype of the data, with `float32` work for
  16-bit inputs. Pass `precision="float64"` for correctly rounded results
  ([precision](docs/notes/precision.md)).

## Developing `libsdca`

Building, testing and the repository layout are in [CONTRIBUTING.md](CONTRIBUTING.md).
