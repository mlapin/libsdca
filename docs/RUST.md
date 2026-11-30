# libsdca for Rust

[Documentation](https://github.com/mlapin/libsdca/blob/v0.4.1/docs/README.md) ·
[Shared reference](https://github.com/mlapin/libsdca/blob/v0.4.1/docs/API.md)

Rust bindings to [libsdca](https://github.com/mlapin/libsdca/blob/v0.4.1/README.md),
accurate and fast classification losses for SDCA and neural networks. The crate trains
linear and kernel SVMs and softmax classifiers with the SDCA solver. It also evaluates
losses, their gradients and single coordinate steps. It calls the same native library as
the Python package ([technical report](https://mlapin.github.io/libsdca/report/)).

## Installation

Install from crates.io with `cargo add libsdca`, or from git with
`cargo add libsdca --git https://github.com/mlapin/libsdca --tag v0.4.1`.

### Building

The crate compiles the native library when it builds. This needs a C++11 compiler. The
variable `CXX` selects the compiler, and the default is `c++`.

The build also selects a BLAS, by the rule that every libsdca build shares
([BLAS](https://github.com/mlapin/libsdca/blob/v0.4.1/docs/notes/blas.md#building-from-source)).

| `SDCA_BLAS_BACKEND` | Effect |
| --- | --- |
| `AUTO` (default) | Link the first system CBLAS that links: Accelerate on macOS, then OpenBLAS, CBLAS or BLAS. Without one, use the built-in products and print a Cargo warning. |
| `EXTERNAL` | Require a CBLAS. |
| `BUILTIN` | Use the built-in products. |

The variable `SDCA_BLAS` names a BLAS by its linker flags. The crate accepts these entries:

| `SDCA_BLAS` entry | Meaning |
| --- | --- |
| `-L<dir>` | Add `<dir>` to the native library search path |
| `-l<name>` | Link `lib<name>`, as in `-lopenblas` |
| `-l:<file>` | Link the exact library filename, as in `-l:libblas.so.3` |
| `/abs/path/<file>.so[.N]` or `.a` | Search `/abs/path` and link `<file>` verbatim |

Two cases need more settings:

- **Static OpenBLAS on x86-64 Linux.** With Rust 1.90 or later, where `lld` is the default
  linker, pass `RUSTFLAGS="-C link-arg=-fuse-ld=bfd"`. Otherwise the initializer of OpenBLAS
  does not run.
- **Cross compilation** requires `CXX` and `AR` set for the target.

From a source checkout, `cargo run --manifest-path rust/Cargo.toml --example train` runs the
[example](https://github.com/mlapin/libsdca/blob/v0.4.1/rust/examples/train.rs).

## Quick start

In a Cargo project, run `cargo add libsdca`, save this program as `src/main.rs`, and run
`cargo run`. It trains a cross-entropy classifier and a top-2 SVM on three examples:

```rust
use libsdca::{Loss, Matrix, Solver};

fn main() -> libsdca::Result<()> {
    let x = Matrix::new(&[1.0, 0.0, 0.0, 1.0, -1.0, -1.0], 3, 2)?; // 3 examples, 2 features
    let y = [0, 1, 2];

    let model = Solver::new(Loss::cross_entropy()).fit(x, &y)?;
    println!("{} {:?}", model.status(), model.predict(x)?);

    let model = Solver::new(Loss::topk_hinge(2)).fit(x, &y)?; // top-2 SVM
    println!("{} {:?}", model.status(), model.predict(x)?);
    Ok(())
}
```

## What is in the crate

| Type | Role |
| --- | --- |
| `Loss` | A loss with its parameters. It evaluates losses and gradients. |
| `Solver` | Trains a loss into a `Model`, and takes single coordinate steps. |
| `Model` | A trained model: weights, dual variables, status, history and predictions. |
| `Matrix` | A borrowed row-major matrix. |
| `Input`, `Targets`, `Start` | The training input, the targets, and the starting point of a fit. |
| `Settings`, `Precision`, `Threads` | The arithmetic and the threads of a call. |
| `Options` | Class weights, label smoothing and an ignored label for loss evaluations. |
| `Error`, `Result` | The error type of the crate. |

The data type `T` of the arrays is `f32` or `f64`. Shapes below are written with `n`
examples, `d` features and `m` classes. Class labels start at 0.

`Matrix::new(data, rows, cols)` views a slice as a matrix. It returns an error when the
slice does not hold `rows * cols` entries.

## Losses

A `Loss` carries its parameters. Each loss has a constructor with the default parameters:

| Constructor | Enum variant | Defaults of the constructor |
| --- | --- | --- |
| `Loss::cross_entropy()` | `Loss::CrossEntropy` | |
| `Loss::topk_cross_entropy(k)` | `Loss::TopKCrossEntropy { k }` | |
| `Loss::multiclass_hinge()` | `Loss::MulticlassHinge { gamma }` | `gamma` 0 |
| `Loss::topk_hinge(k)` | `Loss::TopKHinge { k, variant, gamma }` | `TopKVariant::Beta`, `gamma` 0 |
| `Loss::multilabel_hinge()` | `Loss::MultilabelHinge { gamma }` | `gamma` 0 |
| `Loss::multilabel_cross_entropy()` | `Loss::MultilabelCrossEntropy` | |
| `Loss::proximal_cross_entropy()` | `Loss::ProximalCrossEntropy { gamma }` | `gamma` 1 |
| `Loss::distillation()` | `Loss::Distillation { temperature }` | `temperature` 1 |
| `Loss::proximal_distillation()` | `Loss::ProximalDistillation { temperature, gamma }` | `temperature` 1, `gamma` 1 |

Write the enum variant to set other values. For example, `Loss::topk_hinge(2)` is the
nonsmooth top-2 hinge, and
`Loss::TopKHinge { k: 2, variant: TopKVariant::Alpha, gamma: 0.5 }` is its smoothed alpha
variant.

| Parameter | Type | Meaning |
| --- | --- | --- |
| `k` | `usize` | The number of top classes, from 1 to `m - 1`. |
| `variant` | `TopKVariant` | `Beta` averages the `k` largest hinge terms. `Alpha` is the hinge of the average of the `k` largest margins. |
| `gamma` | `f64` | For the hinges, the smoothing: zero or positive, and zero is the nonsmooth hinge. For the proximal losses, the step of the Moreau envelope: positive. |
| `temperature` | `f64` | The distillation temperature, positive. |

The parameters are checked when the loss is used. The formulas are in
[Loss definitions](https://github.com/mlapin/libsdca/blob/v0.4.1/docs/reference/losses.md).

A `Loss` also converts to and from its shared name. `loss.name()` and `Display` give the
name, such as `topk_hinge`. Parsing a name gives the loss with its default parameters, and
`k = 1` for the top-*k* losses.

## Training

```text
Solver::new(loss: Loss) -> Solver
solver.fit(input, targets) -> Result<Model<T>>
solver.fit_from(input, targets, start: &Start<T>) -> Result<Model<T>>
```

A `Solver` minimizes the regularized objective of the SDCA solver
([objective](https://github.com/mlapin/libsdca/blob/v0.4.1/docs/reference/solver.md#objective)).
There is no intercept. Append a constant feature if you need one.

| Argument | Meaning |
| --- | --- |
| `loss` | The loss to train. Every loss can be trained except the proximal losses and `Distillation`. `Solver::default()` trains the cross-entropy. |
| `input` | The training input: a `Matrix` of features, or `Input::Kernel` with a Gram matrix. |
| `targets` | The targets, one per example. |
| `start` | The starting point. `fit` starts from zero dual variables, without a center. |

### Solver options

Each option has a builder method. Getters such as `solver.tol()` return the current values.

| Method | Default | Meaning |
| --- | --- | --- |
| `with_c(c)` | `1.0` | The loss weight, finite and positive. |
| `with_tol(tol)` | `1e-3` | The relative duality gap at which the fit stops as solved. With `0` the fit runs to `max_epoch`. |
| `with_max_epoch(n)` | `1000` | The largest number of epochs. |
| `with_eval_epoch(n)` | `10` | The number of epochs between evaluations of the duality gap. `0` evaluates only at the end. |
| `with_eval_on_start(b)` | `false` | Also evaluate before the first epoch. |
| `with_recompute_primal(b)` | `true` | Rebuild the weights from the dual variables at each evaluation. |
| `with_shrinking(s)` | `Shrinking::Auto` | Speeds up hinge fits ([shrinking](https://github.com/mlapin/libsdca/blob/v0.4.1/docs/reference/solver.md#shrinking)). |
| `with_seed(seed)` | `0` | The order of the examples in the epochs. |
| `with_num_classes(m)` | The largest label plus one, or the width of the class probabilities | The number of classes. |
| `with_precision(p)` | The precision of the data type | The working precision ([Precision](https://github.com/mlapin/libsdca/blob/v0.4.1/docs/RUST.md#precision)). |
| `with_threads(t)` | `Threads::FromEnv` | The threads of the evaluations. The epochs are sequential. |
| `with_settings(s)` | `Settings::default()` | Sets the precision and the threads together, from a `Settings` value. |

The options and their defaults are the same in every interface
([solver options](https://github.com/mlapin/libsdca/blob/v0.4.1/docs/reference/solver.md#options)).

### Settings

`Settings` holds the arithmetic and the threads of a call. Build it from
`Settings::default()` with its setters.

| Field | Setter | Default | Meaning |
| --- | --- | --- | --- |
| `precision` | `with_precision(p)` | `None` | The working precision. `None` follows the data type. |
| `threads` | `with_threads(t)` | `Threads::FromEnv` | `Threads::FromEnv` uses `SDCA_NUM_THREADS`, or else all available CPUs. `Threads::Count(n)` uses up to `n` threads. |
| `check_rows` | `with_check_rows(b)` | `false` | For loss evaluations: return an error for an example that cannot be computed. |

The results do not depend on the number of threads
([threads](https://github.com/mlapin/libsdca/blob/v0.4.1/docs/notes/threads.md)).

### Inputs and targets

| Input | Shape | Meaning |
| --- | --- | --- |
| `Matrix`, or `Input::Features` | `(n, d)` | The features, one example per row. |
| `Input::Kernel` | `(n, n)` | The Gram matrix of the examples, for a kernel model. |

| Targets | Rust type | Losses |
| --- | --- | --- |
| Class labels | `&[usize]`, or `Targets::Labels` | The single-label losses |
| Label sets | `&[Vec<usize>]` or `&[&[usize]]` | The multilabel losses |
| Class probabilities | `Targets::Probabilities` with a `Matrix` of shape `(n, m)` | `CrossEntropy` |
| Teacher logits | `Targets::Teacher` with a `Matrix` of shape `(n, m)` | `Distillation` and `ProximalDistillation`, in loss evaluations only |

For training, the probabilities of each example must sum to one up to rounding, and the
library trains on a normalized copy
([probability targets](https://github.com/mlapin/libsdca/blob/v0.4.1/docs/reference/targets.md#probability-targets)).

### Starting point

`Start` holds the optional starting point of `fit_from`.

| Field | Setter | Shape | Meaning |
| --- | --- | --- | --- |
| `initial_dual` | `with_initial_dual(a)` | `(n, m)` | Dual variables for a warm start, usually `model.dual()` of an earlier fit. The library checks them. |
| `center` | `with_center(w0)` | `(m, d)` | The center of the regularizer. Feature input only. |

### The model

| Method | Returns |
| --- | --- |
| `status()` | Why the solver stopped, a `Status`. |
| `epochs()` | The number of epochs that the fit ran. |
| `history()` | One `Evaluation` per evaluation of the duality gap, in order. |
| `weights()` | The weights, of shape `(m, d)`. `None` for a kernel model. |
| `dual()` | The dual variables, of shape `(n, m)`. |
| `decision_function(input)` | The scores of test examples, of shape `(n_test, m)`. A kernel model takes the kernel values between the test and the training examples. |
| `predict(input)` | The class with the largest score for each example. |
| `loss()`, `c()`, `num_classes()`, `num_features()` | The loss, the loss weight and the sizes of the fit. |
| `is_kernel()`, `has_probability_targets()` | Whether the model was trained on a Gram matrix, and on class probabilities. |

The fields of an `Evaluation` are those of the history in
[Results](https://github.com/mlapin/libsdca/blob/v0.4.1/docs/reference/solver.md#results).

### Array layouts

Every array is row-major and shared with the native library in place. Nothing is copied or
reordered
([array layouts](https://github.com/mlapin/libsdca/blob/v0.4.1/docs/reference/solver.md#array-layouts)).

| Array | Shape |
| --- | --- |
| `Model::weights`, `Start::center` | `(m, d)`: one weight vector per class |
| `Model::dual`, `Start::initial_dual` | `(n, m)` |
| `Model::decision_function` | `(n_test, m)` |

`decision_function` computes the scores with one matrix product of the BLAS that the build
selected ([Building](https://github.com/mlapin/libsdca/blob/v0.4.1/docs/RUST.md#building)).

## Errors and convergence

Every fallible call returns `libsdca::Result`.

| Error | Meaning |
| --- | --- |
| `Error::InvalidArgument` | The inputs or options are invalid. Nothing was computed. |
| `Error::Native` | The native library reported a failure. |

Both carry a message. The native library checks the values, and its messages are the same
in every interface. The crate itself checks the sizes of its slices.

A fit that stops at `max_epoch` or fails numerically still returns `Ok(model)`. Check
`model.status()`. Only `Status::Solved` guarantees the duality gap.

| Status | Meaning |
| --- | --- |
| `Status::Solved` | The relative duality gap reached `tol`. |
| `Status::MaxEpoch` | The epoch limit was reached first. |
| `Status::NoProgress` | The objectives stopped improving. |
| `Status::Failed` | A numerical step failed. The model holds the last consistent state. |

## Losses and gradients

```text
loss.loss_and_grad(logits, targets)
loss.loss_and_grad_with(logits, targets, settings: &Settings)
loss.loss_and_grad_with_options(logits, targets, options: &Options, settings: &Settings)
```

The three methods compute the loss of each example and its gradient with respect to the
scores. Each returns `Result<(Vec<f64>, Vec<T>, LossReport)>`.

| Argument | Meaning |
| --- | --- |
| `logits` | A `Matrix` of scores, of shape `(n, m)` with at least two classes. |
| `targets` | The targets of the loss ([Inputs and targets](https://github.com/mlapin/libsdca/blob/v0.4.1/docs/RUST.md#inputs-and-targets)). Class probabilities are taken as given. |
| `settings` | The precision, the threads and `check_rows`. The default is `Settings::default()`. |
| `options` | Class weights, label smoothing and an ignored label. The default is none of them. |

| Output | Type | Meaning |
| --- | --- | --- |
| Loss values | `Vec<f64>` | One loss per example. |
| Gradients | `Vec<T>` | Shape `(n, m)`, row-major. |
| Report | `LossReport` | The fields `invalid_rows` and `first_invalid_row`, and the method `is_valid()`. |

- **Masked classes.** A score of `f32::NEG_INFINITY` or `f64::NEG_INFINITY` masks its class,
  for every loss
  ([masked classes](https://github.com/mlapin/libsdca/blob/v0.4.1/docs/notes/masked-classes.md)).
- **Labels out of range** return `Error::InvalidArgument` with PyTorch's message, such as
  `Target 7 is out of bounds.`
- **Invalid examples.** An example with a `NaN` or `+inf` score, or with every class masked,
  cannot be computed. Its loss and gradient are `NaN`, and the `LossReport` counts it. With
  `Settings::with_check_rows(true)` the call returns `Error::InvalidArgument` instead.

```rust
use libsdca::{Loss, Matrix};

fn main() -> libsdca::Result<()> {
    let scores = Matrix::new(&[2.0, -0.5, 1.0, 0.0, 1.0, 3.0], 2, 3)?;
    let (values, gradients, report) = Loss::topk_hinge(2).loss_and_grad(scores, &[1, 0])?;
    assert!(report.is_valid());
    println!("{values:?} {gradients:?}");
    Ok(())
}
```

### Class weights, label smoothing and ignored labels

`Options` holds three options with the definitions of PyTorch's `cross_entropy`
([options](https://github.com/mlapin/libsdca/blob/v0.4.1/docs/reference/targets.md#class-weights-label-smoothing-and-ignored-labels)).

| Setter | Default | Losses | Meaning |
| --- | --- | --- | --- |
| `with_weight(w)` | None | Single-label losses | Class weights, one finite nonnegative `f64` per class. |
| `with_label_smoothing(e)` | `0` | `CrossEntropy` | A value from 0 to 1 that mixes the target with the uniform distribution. |
| `with_ignore_index(label)` | None | Single-label losses | Examples with this label have a zero loss and a zero gradient. |

An option that the loss does not take returns `Error::InvalidArgument`.

```rust
use libsdca::{Loss, Matrix, Options, Settings};

fn main() -> libsdca::Result<()> {
    let scores = Matrix::new(&[2.0, -0.5, 1.0, 0.0, 1.0, 3.0], 2, 3)?;
    let weight = [1.0, 2.0, 0.5];
    let options = Options::default()
        .with_weight(&weight)
        .with_label_smoothing(0.1)
        .with_ignore_index(1);
    let settings = Settings::default();
    let (values, _, _) =
        Loss::cross_entropy().loss_and_grad_with_options(scores, &[1, 0], &options, &settings)?;
    assert_eq!(values[0], 0.0); // label 1 is ignored
    Ok(())
}
```

### Coordinate steps

```text
solver.coordinate_update(logits, targets, norm2: f64, previous: Option<&[T]>)
    -> Result<Vec<T>>
```

Takes one SDCA step on the dual variables of each example and returns the new dual
variables, of shape `(n, m)`. It uses the loss, the loss weight and the settings of the
solver.

| Argument | Meaning |
| --- | --- |
| `logits` | A `Matrix` of the current scores, of shape `(n, m)`, finite. |
| `targets` | The targets, as in `fit`. |
| `norm2` | The squared norm of the examples, finite and positive. |
| `previous` | The current dual variables, of shape `(n, m)`. They must be feasible for the loss, as the dual variables of a fit are. `None` means zeros. |

## Precision

The working precision follows the data type: `Precision::Float32` for `f32` and
`Precision::Float64` for `f64`.

`with_precision(Precision::Float64)` keeps the state of an `f32` fit in `f64`. The fit then
converges further, and it needs more memory. The model keeps `f32` arrays. Both modes check
the duality gap of the returned model in `f64`
([Precision](https://github.com/mlapin/libsdca/blob/v0.4.1/docs/notes/precision.md)).
`Precision::Float32` on `f64` data returns `Error::InvalidArgument`.

```rust
use libsdca::{Loss, Matrix, Precision, Solver};

fn main() -> libsdca::Result<()> {
    let x = Matrix::new(&[1.0f32, 0.0, 0.0, 1.0, -1.0, -1.0], 3, 2)?;
    let solver = Solver::new(Loss::cross_entropy()).with_precision(Precision::Float64);
    let model = solver.fit(x, &[0, 1, 2])?;
    println!("{:?}", model.weights());
    Ok(())
}
```

## Related pages

- [Solver](https://github.com/mlapin/libsdca/blob/v0.4.1/docs/reference/solver.md): the
  objective, the options, shrinking and the results of a fit.
- [Loss definitions](https://github.com/mlapin/libsdca/blob/v0.4.1/docs/reference/losses.md)
  and
  [Names across interfaces](https://github.com/mlapin/libsdca/blob/v0.4.1/docs/reference/names.md).
- [Known limits](https://github.com/mlapin/libsdca/blob/v0.4.1/docs/notes/limits.md): where
  the accuracy of the results stops.
