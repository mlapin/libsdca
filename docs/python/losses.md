[Documentation](../README.md) › [Python](../PYTHON.md) › Loss objects and targets

# Loss objects and targets

Shapes are written with `n` examples, `d` features and `m` classes. Class labels start at 0.

A loss is an object that carries its own parameters. `fit`, `loss_and_grad` and
`coordinate_update` take it as their `loss` argument.

```text
libsdca.CrossEntropy()
libsdca.TopKCrossEntropy(k)
libsdca.MulticlassHinge(gamma=0.0)
libsdca.TopKHinge(k, variant="beta", gamma=0.0)
libsdca.MultilabelHinge(gamma=0.0)
libsdca.MultilabelCrossEntropy()
libsdca.ProximalCrossEntropy(gamma=1.0)
libsdca.Distillation(temperature=1.0)
libsdca.ProximalDistillation(temperature=1.0, gamma=1.0)
```

| Loss object | What it is | Target | Trains with `fit` |
| --- | --- | --- | --- |
| `CrossEntropy` | Softmax cross-entropy | Class labels, or class probabilities | Yes |
| `TopKCrossEntropy` | Cross-entropy for top-*k* error | Class labels | Yes |
| `MulticlassHinge` | Multiclass SVM loss of Crammer and Singer | Class labels | Yes |
| `TopKHinge` | Top-*k* SVM loss | Class labels | Yes |
| `MultilabelHinge` | Multilabel SVM loss | Label sets | Yes |
| `MultilabelCrossEntropy` | Cross-entropy with the uniform target on a label set | Label sets | Yes |
| `ProximalCrossEntropy` | Moreau envelope of the cross-entropy | Class labels | No |
| `Distillation` | Cross-entropy between the softmax of the teacher and of the student, at a temperature | Teacher logits | No |
| `ProximalDistillation` | Moreau envelope of the distillation loss | Teacher logits | No |

The formulas are in
[Loss definitions](../reference/losses.md#the-losses).

## Loss parameters

| Parameter | Losses | Default | Meaning |
| --- | --- | --- | --- |
| `k` | `TopKCrossEntropy`, `TopKHinge` | Required | The number of top classes, an integer from 1 to `m - 1`. |
| `variant` | `TopKHinge` | `"beta"` | `"beta"` averages the `k` largest hinge terms. `"alpha"` is the hinge of the average of the `k` largest margins. |
| `gamma` | `MulticlassHinge`, `TopKHinge`, `MultilabelHinge` | `0.0` | Smoothing, zero or positive. Zero is the nonsmooth hinge. |
| `gamma` | `ProximalCrossEntropy`, `ProximalDistillation` | `1.0` | The step of the Moreau envelope, positive. |
| `temperature` | `Distillation`, `ProximalDistillation` | `1.0` | The distillation temperature, positive. |

Parameters can be passed by position or by keyword. A loss takes only its own parameters.
A parameter of another loss raises `TypeError`, and so does a missing `k`. A value outside
the valid range raises `ValueError`.

## Targets

| Target | Losses | How to pass it |
| --- | --- | --- |
| Class labels | `CrossEntropy`, `TopKCrossEntropy`, `MulticlassHinge`, `TopKHinge`, `ProximalCrossEntropy` | An integer array of shape `(n,)` |
| Label sets | `MultilabelHinge`, `MultilabelCrossEntropy` | A boolean mask of shape `(n, m)`, or a sequence of integer label sequences |
| Class probabilities | `CrossEntropy` | `libsdca.Probabilities(P)` with `P` of shape `(n, m)` |
| Teacher logits | `Distillation`, `ProximalDistillation` | An array of shape `(n, m)` |

A loss takes one kind of target. Nothing is inferred from the type of `y`.

- **Label sets.** Training needs every label set to leave at least one class out.
- **Class probabilities** must be finite and nonnegative. In `fit` and `coordinate_update`
  the probabilities of each example must sum to one up to rounding, and the solver trains on
  a normalized copy. `loss_and_grad` takes them as given
  ([probability targets](../reference/targets.md#probability-targets)).

## Names

These constants list the shared names.

| Constant | Holds |
| --- | --- |
| `libsdca.LOSSES` | A mapping from each shared loss name, such as `"topk_hinge"`, to its class |
| `libsdca.OBJECTIVES` | The names of the losses that `fit` trains |
| `libsdca.TOPK`, `HINGES`, `MULTILABEL` | The names of the top-*k* losses, the hinges and the multilabel losses |
| `libsdca.STATUS` | The values of `Model.status` |
| `libsdca.HISTORY` | The keys of `Model.history` |
| `libsdca.PRECISIONS` | The names that the `precision` option takes |
