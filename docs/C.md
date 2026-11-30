# libsdca for C

[Documentation](README.md) · [Shared reference](API.md)

`include/sdca/c_api.h` declares the C interface of the library `libsdca_c`. No exception
crosses it. The Python and Rust bindings use it, and any language with a C foreign function
interface can call it. The comments of the header document every field. These pages
summarize them.

## Installation

```bash
cmake -S . -B build -DSDCA_BUILD_C_API=ON -DSDCA_BLAS_BACKEND=BUILTIN \
  -DCMAKE_INSTALL_PREFIX=$PWD/build/install
cmake --build build --target install
```

This installs the headers and the library `lib/libsdca_c.so`. On macOS the library is
`lib/libsdca_c.dylib`. CMake consumers link `libsdca::sdca_c`:

```cmake
find_package(libsdca CONFIG REQUIRED)
target_link_libraries(my_program PRIVATE libsdca::sdca_c)
```

Without CMake, compile `src/c_api.cpp` with the flags of `src/native_build.txt`:

```bash
c++ $(sed -n 's/^flags //p' src/native_build.txt) -shared -fPIC -DBLAS_BUILTIN \
  "-DSDCA_VERSION=\"$(cat VERSION)\"" -Iinclude src/c_api.cpp -o libsdca_c.so
```

- **External BLAS.** Use `-DBLAS_DEFAULT_LOCAL_HEADER` in place of `-DBLAS_BUILTIN`, and link
  a CBLAS such as `-lopenblas` ([BLAS](notes/blas.md)).
- **Instruction sets.** The one source file holds the code for every instruction set of the
  CPU, and the library selects one at run time.

## Quick start

This program evaluates the cross-entropy and the top-2 SVM loss of one example, with their
gradients:

```c
#include <stdint.h>
#include "sdca/c_api.h"

int main(void) {
    const double scores[] = {0.3, -0.8, 1.2};
    const int64_t label[] = {0};
    double values[1], gradients[3];
    struct sdca_loss loss = SDCA_LOSS_INIT(SDCA_LOSS_CROSS_ENTROPY);
    struct sdca_execution execution = SDCA_EXECUTION_INIT;
    struct sdca_targets targets = SDCA_TARGETS_INIT;  /* class labels */
    targets.labels = label;
    int status = sdca_loss_evaluate(&loss, &execution, SDCA_DTYPE_FLOAT64, 1, 3, scores,
                                    &targets, values, gradients);
    loss.kind = SDCA_LOSS_TOPK_HINGE_BETA;                /* top-2 SVM loss */
    loss.k = 2;
    status |= sdca_loss_evaluate(&loss, &execution, SDCA_DTYPE_FLOAT64, 1, 3, scores,
                                 &targets, values, gradients);
    return status != SDCA_OK;
}
```

A complete [training example](../examples/c/train.c) is in the repository. Build and run it
from the repository root:

```bash
cmake -S examples/c -B build/c-consumer -DCMAKE_PREFIX_PATH="$PWD/build/install"
cmake --build build/c-consumer
LD_LIBRARY_PATH="$PWD/build/install/lib" build/c-consumer/sdca_c_example
```

On macOS use `DYLD_LIBRARY_PATH` in place of `LD_LIBRARY_PATH`.

## Entry points

| Function | What it does |
| --- | --- |
| [`sdca_loss_evaluate`](c/functions.md#sdca_loss_evaluate) | Computes the losses of a batch of scores, and optionally their gradients. |
| [`sdca_dual_update`](c/functions.md#sdca_dual_update) | Takes one coordinate step of a training objective on each example. |
| [`sdca_model_fit`](c/functions.md#sdca_model_fit) | Trains a linear or kernel model. |
| [`sdca_model_scores`](c/functions.md#sdca_model_scores) | Computes the scores of a batch of examples under a fitted model. |
| [`sdca_history_rows`, `sdca_max_extent`](c/functions.md#sizes) | Report the sizes that a fit needs and accepts. |
| [`sdca_abi_version`, `sdca_version`, `sdca_blas_backend`, `sdca_last_error`](c/functions.md#library-information) | Describe the library and the last failure. |

A call separates what is computed from how. The loss, the targets and the input say what.
The execution settings and the fit options say how. Each of them is a [struct](c/structs.md).

## Pages

| Page | Covers |
| --- | --- |
| [Functions](c/functions.md) | The declaration and the parameters of every function |
| [Structs](c/structs.md) | The fields and defaults of every struct, and an example of a fit |
| [Conventions](c/conventions.md) | Return codes, invalid rows, the status of a fit, warm starts, history, array layouts and versioning |

Shapes are written with `n` examples, `d` features and `num_classes` classes. Class labels
start at 0.

## Related pages

- [Names across interfaces](reference/names.md): the name of each loss in C.
- [Solver](reference/solver.md): the objective, the options and the results of a fit.
- [Errors](reference/errors.md): how the other interfaces report the same problems.
