[Documentation](../README.md) › [C++](../CPP.md) › Losses

# Losses

## Loss values and gradients

```cpp
template <typename Data, typename Result = Data>
double loss_and_gradient(kernel::Kind kind, std::size_t num_classes, const Data* scores,
                         std::size_t label, Data* gradient,
                         const loss_parameters& params = loss_parameters());

template <typename Data, typename Result = Data>
double loss_and_gradient(kernel::Kind kind, std::size_t num_classes, const Data* scores,
                         const std::size_t* labels, std::size_t num_labels, Data* gradient,
                         const loss_parameters& params = loss_parameters());
```

`sdca::loss_and_gradient` returns the loss of one example. The first overload takes one
label, and the second takes a label set.

| Parameter | Meaning |
| --- | --- |
| `kind` | The loss, a value of `sdca::kernel::Kind` such as `sdca::kernel::topk_hinge_alpha`. |
| `num_classes` | The number of classes, at least 2. |
| `scores` | The scores of the example, one per class in class order. |
| `label` | The class label, for the single-label losses. |
| `labels`, `num_labels` | A sorted label set without duplicates, for the multilabel losses. |
| `gradient` | Receives `num_classes` gradient entries. Pass a null pointer to skip the gradient. |
| `params` | The parameters of the loss. |

| Overload | Losses |
| --- | --- |
| One label | `cross_entropy`, `topk_cross_entropy`, `multiclass_hinge`, `topk_hinge_alpha`, `topk_hinge_beta`, `proximal_cross_entropy` |
| A label set | `multilabel_hinge`, which needs a class outside the set, and `multilabel_cross_entropy`, which takes up to every class |

`sdca::loss_parameters` holds the parameters. A loss takes only its own, and the others must
keep their defaults.

| Field | Default | Meaning |
| --- | --- | --- |
| `k` | `0`, which means unset | The number of top classes. The top-*k* losses require it. |
| `gamma` | `0` | For the hinges, the smoothing, where `0` is the nonsmooth hinge. For `proximal_cross_entropy`, the step, which is required and positive. |

The values of `sdca::kernel::Kind` are those of `enum sdca_loss_kind` in the C interface.
`sdca::kernel::traits(kind)` gives the name of a kind and the parameters that it takes.

- **Errors.** Invalid arguments throw `std::invalid_argument`, with the same messages as the
  other interfaces, such as `k must be at least 1, got 0`. Numerical failures throw
  `std::runtime_error`.
- **Masked classes.** A score of `-inf` masks its class, for every loss here and for the
  distillation functions below ([masked classes](../notes/masked-classes.md)).
- **Invalid examples.** A score of `NaN` or `+inf`, or an example with every class masked,
  throws `std::invalid_argument`.

## Distillation

```cpp
template <typename Data, typename Result = Data>
double distillation_loss(std::size_t num_classes, const Data* student, const Data* teacher,
                         double temperature = 1.0, Data* gradient = nullptr);

template <typename Data, typename Result = Data>
double proximal_distillation_loss(std::size_t num_classes, const Data* student,
                                  const Data* teacher, double temperature = 1.0,
                                  double gamma = 1.0, Data* gradient = nullptr);
```

Both functions return the loss of one example and write its gradient with respect to the
student's logits.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `num_classes` | Required | The number of classes, at least 2. |
| `student`, `teacher` | Required | The logits of the student and of the teacher, one per class. |
| `temperature` | `1.0` | The distillation temperature $T$, positive. |
| `gamma` | `1.0` | The step of the Moreau envelope, positive. |
| `gradient` | `nullptr` | Receives `num_classes` gradient entries, unless it is null. |

The gradient carries no $T^2$ factor.
