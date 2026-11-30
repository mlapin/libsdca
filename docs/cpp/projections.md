[Documentation](../README.md) › [C++](../CPP.md) › Projections and proximal operators

# Projections and proximal operators

`sdca/prox.h` declares one function `sdca::prox_<name>` for every operator of
[Projections](../reference/projections.md). Each one overwrites a range of scores with the
solution of its problem:

```cpp
#include "sdca/prox.h"

std::vector<double> a = {0.9, 0.4, -0.2};
sdca::prox_knapsack_eq(a.begin(), a.end());       // onto the simplex: {0.75, 0.25, 0}

std::vector<double> b = {0.9, 0.4, -0.2};
sdca::prox_topk_simplex(b.begin(), b.end(), 2);   // top-2 simplex: {0.5, 0.5, 0}

// Two rows of three entries; aux is scratch for one row.
std::vector<float> rows = {0.9f, 0.4f, -0.2f, 2.0f, 0.0f, 0.0f}, aux(3);
sdca::prox_knapsack_eq(3, rows.begin(), rows.end(), aux.begin());
```

## Operators and their parameters

```text
prox_knapsack_eq(first, last, lo = 0, hi = 1, rhs = 1)
prox_knapsack_le(first, last, lo = 0, hi = 1, rhs = 1)
prox_knapsack_le_biased(first, last, lo = 0, hi = 1, rhs = 1, rho = 1)
prox_topk_simplex(first, last, k = 1, rhs = 1)
prox_topk_simplex_biased(first, last, k = 1, rhs = 1, rho = 1)
prox_topk_cone(first, last, k = 1)
prox_topk_cone_biased(first, last, k = 1, rho = 1)
prox_entropy(first, last, hi = 1, rhs = 1)
prox_entropy_norm(first, last, hi = 1, rhs = 1)
prox_topk_entropy(first, last, k = 1)
prox_topk_entropy_biased(first, last, k = 1, alpha = 1)
prox_two_simplex(a_first, a_last, b_first, b_last, rhs = 1)
prox_two_entropy(a_first, a_last, b_first, b_last, alpha = 1)
```

| Parameter | Type | Meaning |
| --- | --- | --- |
| `lo`, `hi` | `Result` | The lower and upper bounds of the entries. |
| `rhs` | `Result` | The bound on the sum of the entries. |
| `rho` | `Result` | The weight of the squared sum. |
| `alpha` | `Result` | The weight of the quadratic term. |
| `k` | The `difference_type` of the iterator | The number of top classes. |

The problem that each operator solves is in [Projections](../reference/projections.md).

## Overloads

Every operator on one block has three overloads. The parameters follow the range arguments.

| Call | Operates on |
| --- | --- |
| `prox_<name>(first, last, params...)` | `[first, last)` in place, through a temporary copy |
| `prox_<name>(first, last, aux, params...)` | `[first, last)` in place. `aux` is scratch of the same length. |
| `prox_<name>(dim, first, last, aux, params...)` | Each block of `dim` consecutive entries. `aux` holds `dim` entries. |

The operators on two blocks, `prox_two_simplex` and `prox_two_entropy`, take their blocks in
one of these forms:

| Call | Blocks |
| --- | --- |
| `(a_first, a_last, b_first, b_last, params...)` | Two ranges, through temporary copies |
| `(a_first, a_last, b_first, b_last, a_aux, b_aux, params...)` | Two ranges, with scratch of their lengths |
| `(first, middle, last, params...)` | `[first, middle)` and `[middle, last)` |
| `(p, first, last, aux, params...)` | The first `p` entries and the rest |
| `(dim, p, first, last, aux, params...)` | Each block of `dim` entries, split at `p`. Not available for `prox_two_entropy`. |

## Working precision

The first template parameter `Result` sets the arithmetic, whatever the element type. It
defaults to `double`. For example, `sdca::prox_knapsack_eq<long double>(first, last)` works
in `long double`.

## Thresholds

`thresholds_<name>(first, last, params...)` solves the problem without writing the solution.
It returns a `sdca::thresholds` with the fields `t`, `lo` and `hi`, which give the solution
in closed form:

```text
x[i] = max(lo, min(a[i] - t, hi))
```

For the entropic operators the result is a `sdca::generalized_thresholds`. It applies a map
to `a[i] - t`: `exp`, or the Lambert function below.

The call may reorder the range. `sdca::prox(t, first, last)` writes the solution of the
thresholds `t` over a range of scores.

## Errors

| Exception | Thrown for |
| --- | --- |
| `std::invalid_argument` | An empty range, nonfinite scores, an infeasible constraint, a negative `rho`, or a `k` or block size that does not fit the range. |
| `std::runtime_error` | A solve that does not converge. |

An example of an infeasible constraint is `rhs` outside `[n lo, n hi]` in `knapsack_eq`, for
a range of `n` entries.

## Lambert function

`sdca::lambert_w_exp(x)` returns $W(e^x)$, the Lambert function of $e^x$, for `float`,
`double` and `long double`.
