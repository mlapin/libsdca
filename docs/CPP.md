# libsdca for C++

[Documentation](README.md) · [Shared reference](API.md)

The C++ interface is header-only. It has three public headers:

| Header | Contents |
| --- | --- |
| `sdca/solver.h` | The SDCA solver for linear and kernel classifiers |
| `sdca/loss.h` | The losses and their gradients |
| `sdca/prox.h` | The projections and proximal operators |

Everything is in the namespace `sdca`. Names in `sdca::detail` are internal.

## Installation

You need a C++11 compiler and CMake 3.12 or later. The commands below install the headers
and then build and run the example program
[examples/cpp/train.cpp](../examples/cpp/train.cpp):

```bash
cmake -S . -B build/release -DSDCA_BLAS_BACKEND=BUILTIN \
  -DCMAKE_INSTALL_PREFIX="$PWD/build/install"
cmake --build build/release --parallel
cmake --install build/release
cmake -S examples/cpp -B build/consumer -DCMAKE_PREFIX_PATH="$PWD/build/install"
cmake --build build/consumer --parallel && build/consumer/sdca_example
```

In a downstream CMake project:

```cmake
find_package(libsdca CONFIG REQUIRED)
target_link_libraries(sdca_example PRIVATE libsdca::libsdca)
```

Things to know about the build:

- **BLAS.** `SDCA_BLAS_BACKEND` selects the BLAS: `AUTO`, `EXTERNAL` or `BUILTIN`
  ([BLAS](notes/blas.md#building-from-source),
  [DEPENDENCIES.md](../DEPENDENCIES.md#c-and-cmake)).
- **No fast math.** Keep fast math disabled: `-fno-fast-math -ffp-contract=off`. The CMake
  target adds these flags.
- **Without CMake.** The headers are self-contained, so there is no source file to compile.
  Add the include directory and `-DBLAS_BUILTIN -pthread -fno-fast-math -ffp-contract=off`.
  For an external BLAS, use `-DBLAS_DEFAULT_LOCAL_HEADER` and link a CBLAS such as
  `-lopenblas`.

## Quick start

This program trains a cross-entropy classifier and a top-2 SVM on three examples:

```cpp
#include <utility>
#include <vector>
#include "sdca/solver.h"

// Trains the objective it is given; solved is whether the gap reached tol.
struct train {
    bool& solved;
    template <typename Objective>
    void operator()(Objective objective) const {
        double features[] = {1, 0, 0, 1, -1, -1};   // 3 examples, 2 features
        double weights[6] = {}, dual[9] = {};       // weights (3, 2), dual (3, 3)
        std::vector<int> labels = {0, 1, 2};
        auto context = sdca::make_context(
            sdca::make_input_feature(3, 2, features),
            sdca::make_output_multiclass(labels.begin(), labels.end(), 3),
            std::move(objective), weights, dual);
        sdca::make_solver(context).solve();
        solved = context.status == sdca::solver_status::solved;
    }
};

int main() {
    bool entropy = false, hinge = false;
    sdca::visit_multiclass_objective<double, double>(
        sdca::cross_entropy_objective(), train{entropy});            // cross-entropy
    sdca::visit_multiclass_objective<double, double>(
        sdca::topk_hinge_beta_objective(1.0, 2), train{hinge});      // top-2 hinge
    return entropy && hinge ? 0 : 1;
}
```

Only the status `solved` guarantees the duality gap.

## Pages

| Page | Covers |
| --- | --- |
| [Training](cpp/training.md) | Inputs, targets, objectives, the context, the solver options, scores, precision and logging |
| [Losses](cpp/losses.md) | Loss values and gradients of one example, and the distillation losses |
| [Projections and proximal operators](cpp/projections.md) | The `prox_*` functions, their parameters and overloads |

Related pages: [names across interfaces](reference/names.md), [solver](reference/solver.md),
[projections](reference/projections.md) and [errors](reference/errors.md).
