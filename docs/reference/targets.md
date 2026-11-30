[Documentation](../README.md) › [Shared reference](../API.md) › Targets and options

# Targets and options

This page describes what a loss takes as its target, and the three options that the loss
evaluations share with PyTorch's `cross_entropy`. The symbols are those of
[Loss definitions](losses.md#notation).

## Targets

| Losses | Target |
| --- | --- |
| Single-label losses | One class label per example, starting at 0 |
| `cross_entropy` | Class labels, or [class probabilities](#probability-targets) |
| Multilabel losses | A set of correct classes per example, as a boolean mask or as lists of labels |
| Distillation losses | The teacher's logits, of the shape of the student's |

A loss takes one kind of target. Nothing is inferred from the type of the target.

Rules for label sets:

- Each example needs at least one correct class.
- `multilabel_hinge` also needs a class that is not correct.
- Training needs a class that is not correct for every multilabel objective.

## Probability targets

`cross_entropy` also takes target probabilities $p$, with one value per class. A teacher's
softmax is a common source. The loss of an example and its gradient are

$$-\sum_j p_j \log q_j \qquad\text{and}\qquad \Big(\sum_j p_j\Big) q - p .$$

The probabilities must be finite and nonnegative. For a loss evaluation they need not sum
to one, as in `torch.nn.functional.cross_entropy`.

For training with the solver, the probabilities of each example must sum to one up to
rounding. The solver then trains on a normalized copy.

| Interface | How to pass probability targets |
| --- | --- |
| PyTorch, JAX | A floating-point target of the logits' shape |
| NumPy | `libsdca.Probabilities(P)` |
| Rust | `Targets::Probabilities` |
| C | `SDCA_TARGET_PROBABILITIES` |

## Class weights, label smoothing and ignored labels

The loss evaluations of every interface take three options with PyTorch's definitions.
Training with the solver takes none of them.

| Option | Losses | Default | Meaning |
| --- | --- | --- | --- |
| `weight` | Single-label losses | None: every weight is 1 | Class weights $w$, finite and nonnegative, one per class. An example with the label $y$ has $w_y$ times its loss and gradient. With probability targets, `cross_entropy` uses the targets $w_j p_j$. |
| `label_smoothing` | `cross_entropy` | `0` | A value $\varepsilon$ from 0 to 1. The targets become $(1 - \varepsilon) p + \varepsilon / m$ before the class weights apply. |
| `ignore_index` | Single-label losses | None (`-100` in the PyTorch `cross_entropy`) | Examples with this label have a zero loss and a zero gradient, whatever their scores. With probability targets it can only be negative. |

A loss that does not take an option rejects it. In Python this is a `TypeError` such as
"multiclass_hinge takes no parameter label_smoothing".

**Reductions.** The NumPy, Rust and C evaluations return one loss per example. The `mean` of
PyTorch and JAX divides by the sum of the label weights of the examples that are not
ignored, as PyTorch does.

**Invalid weights.** A `NaN`, infinite or negative weight is an argument error in NumPy, Rust
and C. PyTorch and JAX do not inspect tensor values, so there every example that is not
ignored gets a `NaN` loss.

| Interface | How to pass the options |
| --- | --- |
| PyTorch, JAX, NumPy | The keywords `weight`, `label_smoothing` and `ignore_index` |
| Rust | `Options::with_weight`, `with_label_smoothing` and `with_ignore_index`, passed to `Loss::loss_and_grad_with_options` |
| C | The fields `weight`, `label_smoothing`, `ignore` and `ignore_index` of `struct sdca_loss` |
