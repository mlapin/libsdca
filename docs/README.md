# Documentation

New here? The [README](../README.md) has the installation and a quick start for every
interface. Runnable programs and Colab notebooks are in [examples/](../examples/README.md).

## PyTorch

Start with the [PyTorch guide](TORCH.md).

| Page | Covers |
| --- | --- |
| [Losses](torch/losses.md) | Every loss function and module: signatures, parameters, shapes and errors |
| [Cross-entropy as a drop-in](torch/cross-entropy.md) | Trying it in an existing model. What matches PyTorch and what differs |
| [Linear layer and cross-entropy](torch/linear-cross-entropy.md) | A large-vocabulary head without its logits |
| [Distillation](torch/distillation.md) | Teacher logits, temperature, and the comparison with `kl_div` |
| [Log-softmax and softmax](torch/softmax.md) | Drop-ins that keep the gradient of confident predictions |
| [Gradient checks](torch/gradient-checks.md) | `check_cross_entropy_gradient` and `check_loss` |
| [Devices, backends and precision](torch/backends.md) | CPU and CUDA, `backend`, `precision`, build tools |
| [Memory](torch/memory.md) | The gradient written into the logits, and `reuse_logits` |
| [Compilation and transformations](torch/compilation.md) | `torch.compile`, `torch.func`, higher derivatives, distributed training |

## JAX

Start with the [JAX guide](JAX.md).

| Page | Covers |
| --- | --- |
| [Losses](jax/losses.md) | Every loss function: signatures, parameters, shapes and errors |
| [optax drop-ins](jax/optax.md) | Losses with optax's signatures |
| [Log-softmax and softmax](jax/softmax.md) | Drop-ins that keep the gradient of confident predictions |
| [Backends and precision](jax/backends.md) | CPU and CUDA, `backend`, `precision`, build tools |
| [Transformations](jax/transformations.md) | `jit`, `grad`, `vmap`, memory and sharding |

## Python: NumPy and scikit-learn

Start with the [Python guide](PYTHON.md).

| Page | Covers |
| --- | --- |
| [Loss objects and targets](python/losses.md) | The loss objects, their parameters, and the target that each loss takes |
| [scikit-learn classifier](python/classifier.md) | `SDCAClassifier`: parameters, fitted attributes and methods |
| [Training with `fit`](python/training.md) | Options, kernels, label sets, warm starts and the returned model |
| [Losses and gradients on arrays](python/losses-and-gradients.md) | `loss_and_grad`, `coordinate_update` and errors |
| [Precision](python/precision.md) | Input dtypes and the `precision` option |

## Rust, C++ and C

| Guide | Pages |
| --- | --- |
| [Rust](RUST.md) | One page: building, losses, training, errors, losses and gradients, precision |
| [C++](CPP.md) | [Training](cpp/training.md), [losses](cpp/losses.md), [projections and proximal operators](cpp/projections.md) |
| [C](C.md) | [Functions](c/functions.md), [structs](c/structs.md), [conventions](c/conventions.md) |

## Shared reference

These pages hold for every interface. [API.md](API.md) is their index.

| Page | Covers |
| --- | --- |
| [Loss definitions](reference/losses.md) | Notation, formulas and parameters of every loss, and how to choose one |
| [Targets and options](reference/targets.md) | Labels, probability targets, class weights, label smoothing, ignored labels |
| [Names across interfaces](reference/names.md) | The name of each loss and entry point in every language |
| [Solver](reference/solver.md) | Objective, options, shrinking, results and array layouts |
| [Projections](reference/projections.md) | The projections and proximal operators of C++ |
| [Errors](reference/errors.md) | How each interface reports problems |
| [Environment variables](reference/environment.md) | Variables at run time and build time, CMake options |

## Notes

| Page | Covers |
| --- | --- |
| [Precision](notes/precision.md) | Storage dtype, working precision and output dtypes |
| [Masked classes](notes/masked-classes.md) | Scores of `-inf` |
| [Known limits](notes/limits.md) | Where the accuracy of the results stops |
| [Threads](notes/threads.md) | Threads and reproducibility |
| [BLAS](notes/blas.md) | The BLAS of the wheels and of builds from source |

## Project

- The [technical report](https://mlapin.github.io/libsdca/report/) describes the methods
  and measures accuracy, speed and memory.
- [benchmarks/](../benchmarks/README.md) has precision measurements and validation runs.
- [DEPENDENCIES.md](../DEPENDENCIES.md) lists requirements and build options.
- [CONTRIBUTING.md](../CONTRIBUTING.md) covers building, testing and releasing.
- [CHANGELOG.md](../CHANGELOG.md) lists the changes of each release.
