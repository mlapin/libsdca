[Documentation](../README.md) › [Shared reference](../API.md) › Names across interfaces

# Names across interfaces

Every interface uses the same loss names. This page maps each name to the entry points and
types of each language.

## Entry points

| Interface | Train a classifier | Loss and gradient | One coordinate step |
| --- | --- | --- | --- |
| NumPy | `fit(X, y, loss)` | `loss_and_grad(logits, target, loss)` | `coordinate_update(logits, target, loss)` |
| scikit-learn | `libsdca.sklearn.SDCAClassifier` | | |
| PyTorch | | One function and one module per loss in `libsdca.torch` | |
| JAX | | One function per loss in `libsdca.jax` | |
| Rust | `Solver::fit` | `Loss::loss_and_grad` | `Solver::coordinate_update` |
| C++ | `make_solver(ctx).solve()` | `loss_and_gradient`, `distillation_loss` | `update_dual_variables` |
| C | `sdca_model_fit` | `sdca_loss_evaluate` | `sdca_dual_update` |

The public C++ headers are `sdca/solver.h`, `sdca/prox.h` and `sdca/loss.h`. Names in
`sdca::detail` and Python names that start with `_` are internal.

## Losses in Python

| Shared name | NumPy loss object | PyTorch module, PyTorch and JAX function |
| --- | --- | --- |
| `cross_entropy` | `CrossEntropy()` | `CrossEntropyLoss`, `cross_entropy` |
| `topk_cross_entropy` | `TopKCrossEntropy(k)` | `TopKCrossEntropyLoss`, `topk_cross_entropy` |
| `multiclass_hinge` | `MulticlassHinge(gamma)` | `MulticlassHingeLoss`, `multiclass_hinge_loss` |
| `topk_hinge` | `TopKHinge(k, variant, gamma)` | `TopKHingeLoss`, `topk_hinge_loss` |
| `multilabel_hinge` | `MultilabelHinge(gamma)` | `MultilabelHingeLoss`, `multilabel_hinge_loss` |
| `multilabel_cross_entropy` | `MultilabelCrossEntropy()` | `MultilabelCrossEntropyLoss`, `multilabel_cross_entropy` |
| `proximal_cross_entropy` | `ProximalCrossEntropy(gamma)` | `ProximalCrossEntropyLoss`, `proximal_cross_entropy` |
| `distillation` | `Distillation(temperature)` | `DistillationLoss`, `distillation_loss` |
| `proximal_distillation` | `ProximalDistillation(temperature, gamma)` | `ProximalDistillationLoss`, `proximal_distillation_loss` |
| `linear_cross_entropy` | | `LinearCrossEntropyLoss`, `linear_cross_entropy` (PyTorch only) |

## Losses in Rust and C

| Shared name | Rust | C |
| --- | --- | --- |
| `cross_entropy` | `Loss::CrossEntropy` | `SDCA_LOSS_CROSS_ENTROPY` |
| `topk_cross_entropy` | `Loss::TopKCrossEntropy { k }` | `SDCA_LOSS_TOPK_CROSS_ENTROPY` |
| `multiclass_hinge` | `Loss::MulticlassHinge { gamma }` | `SDCA_LOSS_MULTICLASS_HINGE` |
| `topk_hinge` | `Loss::TopKHinge { k, variant, gamma }` | `SDCA_LOSS_TOPK_HINGE_ALPHA`, `SDCA_LOSS_TOPK_HINGE_BETA` |
| `multilabel_hinge` | `Loss::MultilabelHinge { gamma }` | `SDCA_LOSS_MULTILABEL_HINGE` |
| `multilabel_cross_entropy` | `Loss::MultilabelCrossEntropy` | `SDCA_LOSS_MULTILABEL_CROSS_ENTROPY` |
| `proximal_cross_entropy` | `Loss::ProximalCrossEntropy { gamma }` | `SDCA_LOSS_PROXIMAL_CROSS_ENTROPY` |
| `distillation` | `Loss::Distillation { temperature }` | `SDCA_LOSS_DISTILLATION` |
| `proximal_distillation` | `Loss::ProximalDistillation { temperature, gamma }` | `SDCA_LOSS_PROXIMAL_DISTILLATION` |

## Losses in C++

C and C++ name the two variants of `topk_hinge` separately, as `topk_hinge_alpha` and
`topk_hinge_beta`. The C++ kernels use these names in `sdca::kernel::Kind`. The C++ training
objectives add the prefix `l2_`, as in `l2_topk_hinge_beta`, and are created by factories
such as `topk_hinge_beta_objective(c, k, gamma)` ([C++ guide](../cpp/training.md#choosing-an-objective)).
