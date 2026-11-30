[Documentation](../README.md) › [Shared reference](../API.md) › Projections

# Projections and proximal operators

The steps of the solver and the hinge and top-*k* losses reduce to small convex problems:
projections onto simplex-like sets, and their counterparts with an entropy term. C++
exposes these operators directly in `sdca/prox.h`
([how to call them](../cpp/projections.md)). The other interfaces
use them internally and have no entry point for them.

## Notation on this page

Each operator maps an input vector $a$ to the solution $x$ of its problem.

| Symbol | Parameter | Default | Meaning |
| --- | --- | --- | --- |
| $l$, $u$ | `lo`, `hi` | 0, 1 | Lower and upper bounds of the entries |
| $r$ | `rhs` | 1 | Bound on the sum of the entries |
| $\rho$ | `rho` | 1 | Weight of the squared sum |
| $\alpha$ | `alpha` | 1 | Weight of the quadratic term |
| $k$ | `k` | 1 | The number of top classes |
| $\sigma$ | | | The sum of the entries, $\sigma = \sum_i x_i$ |

## Euclidean projections

These operators minimize $\frac12 \Vert x - a \Vert_2^2$, plus the extra term in the second
column, over the set in the third.

| Operator | Extra term | Subject to | Parameters |
| --- | --- | --- | --- |
| `knapsack_eq` | | $\sigma = r$, $l \le x_i \le u$ | `lo`, `hi`, `rhs` |
| `knapsack_le` | | $\sigma \le r$, $l \le x_i \le u$ | `lo`, `hi`, `rhs` |
| `knapsack_le_biased` | $\frac{\rho}{2}\sigma^2$ | $\sigma \le r$, $l \le x_i \le u$ | `lo`, `hi`, `rhs`, `rho` |
| `topk_simplex` | | $\sigma \le r$, $0 \le x_i \le \sigma / k$ | `k`, `rhs` |
| `topk_simplex_biased` | $\frac{\rho}{2}\sigma^2$ | $\sigma \le r$, $0 \le x_i \le \sigma / k$ | `k`, `rhs`, `rho` |
| `topk_cone` | | $0 \le x_i \le \sigma / k$ | `k` |
| `topk_cone_biased` | $\frac{\rho}{2}\sigma^2$ | $0 \le x_i \le \sigma / k$ | `k`, `rho` |

With the defaults, `knapsack_eq` is the projection onto the unit simplex.

## Entropic operators

| Operator | Minimizes | Subject to | Parameters |
| --- | --- | --- | --- |
| `entropy` | $\langle x, \log x \rangle - \langle a, x \rangle$ | $\sigma = r$, $0 \le x_i \le u$ | `hi`, `rhs` |
| `entropy_norm` | $\frac12\langle x, x \rangle + \langle x, \log x \rangle - \langle a, x \rangle$ | $\sigma = r$, $0 \le x_i \le u$ | `hi`, `rhs` |
| `topk_entropy` | $\langle x, \log x \rangle + (1 - \sigma)\log(1 - \sigma) - \langle a, x \rangle$ | $\sigma \le 1$, $0 \le x_i \le \sigma / k$ | `k` |
| `topk_entropy_biased` | $\frac{\alpha}{2}(\langle x, x \rangle + \sigma^2) + \langle x, \log x \rangle + (1 - \sigma)\log(1 - \sigma) - \langle a, x \rangle$ | $\sigma \le 1$, $0 \le x_i \le \sigma / k$ | `k`, `alpha` |

## Operators on two blocks

Two operators act on a pair of vectors $a$ and $b$, with the solutions $x$ and $x'$.
$\lvert a \rvert$ is the length of $a$.

| Operator | Minimizes | Subject to | Parameters |
| --- | --- | --- | --- |
| `two_simplex` | $\Vert x - a \Vert^2 + \Vert x' - b \Vert^2$ | $\langle 1, x \rangle = \langle 1, x' \rangle \le r$, $x, x' \ge 0$ | `rhs` |
| `two_entropy` | $\frac{\alpha}{2}\Vert x - a/\alpha - 1/\lvert a \rvert \Vert^2 + \langle x, \log x \rangle + \frac{\alpha}{2}\Vert x' - b/\alpha \Vert^2 + \langle x', \log x' \rangle$ | $\langle 1, x \rangle + \langle 1, x' \rangle = 1$, $x, x' \ge 0$ | `alpha` |

## Notes

- **Accuracy of `two_simplex`:** it solves in `double` and, at near-ties or extreme scales,
  again in `long double`. `multilabel_hinge` is built on it.
- **Lambert function:** the entropic operators with a quadratic term evaluate the Lambert
  function of $e^x$, which is the solution $v$ of $v + \log v = x$. It is available as
  `sdca::lambert_w_exp`.
