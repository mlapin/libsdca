[Documentation](../README.md) › [Python](../PYTHON.md) › Training with `fit`

# Training with `fit`

Shapes are written with `n` examples, `d` features and `m` classes. Class labels start at 0.

```python
import numpy as np
import libsdca

rng = np.random.default_rng(0)
X = rng.normal(size=(300, 20))
y_int = (X @ rng.normal(size=(20, 3))).argmax(axis=1)
model = libsdca.fit(X, y_int, libsdca.TopKHinge(k=2, variant="alpha", gamma=0.5), C=1.0)
print(model.status, model.epochs, model.history["relative_gap"][-1])
scores = model.decision_function(X)    # X @ model.weights.T
predicted = model.predict(X)
```

```text
libsdca.fit(X, y, loss=CrossEntropy(), *, C=1.0, tol=1e-3, max_epoch=1000, eval_epoch=10,
            eval_on_start=False, recompute_primal=True, shrinking="auto", seed=0,
            num_classes=None, center=None, initial_dual=None, precision=None,
            num_threads=None)
```

`fit` trains a linear or kernel classifier with the SDCA solver and returns a `Model`. It
minimizes

```text
0.5 * ||W - W0||² + C * Σᵢ loss(W xᵢ, yᵢ)
```

over the weights `W`, which have one row per class. `W0` is the `center`, zero by default.

- **No intercept.** Append a constant feature if you need one.
- **Averaged form.** `C = 1 / (λ n)` gives the objective with the mean loss and the
  regularization weight `λ`.
- **Feature scaling and many features.** See the
  [objective](../reference/solver.md#objective)
  of the solver.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `X` | Required | The features, of shape `(n, d)`. For a kernel fit, `libsdca.Kernel(K)` with the Gram matrix `K` of shape `(n, n)`. |
| `y` | Required | The [targets](losses.md#targets) of the loss. |
| `loss` | `CrossEntropy()` | A loss object that `fit` trains. Its name is in `libsdca.OBJECTIVES`. |
| `C` | `1.0` | The loss weight, positive. |
| `tol` | `1e-3` | The relative duality gap at which the fit stops as `"solved"`. With `0` it never stops as solved. |
| `max_epoch` | `1000` | The largest number of passes over the examples. |
| `eval_epoch` | `10` | The number of epochs between evaluations of the duality gap. `0` evaluates only at the end. |
| `eval_on_start` | `False` | Also evaluate before the first epoch. |
| `recompute_primal` | `True` | Rebuild the weights from the dual variables at each evaluation, so that rounding drift does not enter the gap. |
| `shrinking` | `"auto"` | Speeds up hinge fits: `"auto"`, `"off"`, `"heuristic"`, `"safe"` or `"both"`. The entropy losses take `"auto"` only ([shrinking](../reference/solver.md#shrinking)). |
| `seed` | `0` | The order of the examples in the epochs. |
| `num_classes` | `None` | The number of classes. `None` infers it from `y`: the largest label plus one, or the width of a mask or of probabilities. |
| `center` | `None` | The center `W0` of the regularizer, of shape `(m, d)`. Feature input only. |
| `initial_dual` | `None` | Dual variables for a warm start, of shape `(n, m)`, usually `model.dual` of an earlier fit. The library checks them and builds the weights from them. |
| `precision` | `None` | The working precision ([Precision](precision.md)). |
| `num_threads` | `None` | The number of threads of the evaluations. The epochs are sequential ([threads](../notes/threads.md)). |

The defaults are the same in every interface
([solver options](../reference/solver.md#options)).

## Kernels, label sets and warm starts

```python
K = X @ X.T                                    # Gram matrix of the training examples
kernel_model = libsdca.fit(libsdca.Kernel(K), y_int, libsdca.MulticlassHinge())
kernel_scores = kernel_model.decision_function(X[:5] @ X.T)   # test-by-train kernel values

label_sets = [[int(label), (int(label) + 1) % 3] for label in y_int]
multilabel = libsdca.fit(X, label_sets, libsdca.MultilabelHinge())

short = libsdca.fit(X, y_int, max_epoch=2)     # stops with the status "max_epoch"
resumed = libsdca.fit(X, y_int, initial_dual=short.dual)
```

```text
libsdca.Kernel(gram)
libsdca.Probabilities(probabilities)
```

| Marker | Argument | Use |
| --- | --- | --- |
| `Kernel` | `gram`: the Gram matrix of the training examples, of shape `(n, n)` | As `X` in `fit`. The matrix must be symmetric and positive semidefinite ([kernel input](../reference/solver.md#kernel-input)). |
| `Probabilities` | `probabilities`: class probabilities, of shape `(n, m)` | As the target of `CrossEntropy`, for example to train on the softmax of a teacher. |

## The returned model

`fit` returns a `Model` with these fields:

| Field | Meaning |
| --- | --- |
| `loss` | The loss object that was trained. |
| `C` | The loss weight. |
| `num_classes` | The number of classes. |
| `kernel` | `True` for a model trained on a Gram matrix. |
| `weights` | The weights, of shape `(m, d)`, with one row per class. `None` for a kernel model. |
| `dual` | The dual variables, of shape `(n, m)`. |
| `status` | Why the solver stopped: `"solved"`, `"max_epoch"`, `"no_progress"` or `"failed"`. Only `"solved"` guarantees the duality gap. |
| `epochs` | The number of epochs that the fit ran. |
| `history` | A dictionary with one array per key of `libsdca.HISTORY` and one entry per evaluation. |

The statuses and the history fields are defined in
[Results](../reference/solver.md#results).
The arrays `weights` and `dual` are C-contiguous
([array layouts](../reference/solver.md#array-layouts)).

| Method | Returns |
| --- | --- |
| `decision_function(x)` | The scores, of shape `(n_test, m)`. `x` holds the features of the test examples. For a kernel model it holds the kernel values between the test and the training examples. |
| `predict(x)` | The class with the largest score for each example. |
| `score(x, y)` | The top-1 accuracy. For a multilabel loss, the fraction of examples whose predicted class is in their label set. |
| `predict_proba(x)`, `predict_log_proba(x)` | The softmax of the scores and its logarithm. Available for `CrossEntropy` and `MultilabelCrossEntropy`. Other losses raise `ValueError`. |
