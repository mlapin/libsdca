[Documentation](../README.md) › [Shared reference](../API.md) › Environment variables

# Environment variables and build options

libsdca reads a few environment variables. Some change how an installed library runs, and
some change how it is built from source. No variable is required: the defaults work for an
installation from a wheel.

Set a variable before the process starts, or before the build:

```bash
SDCA_NUM_THREADS=4 python train.py            # at run time
SDCA_BLAS_BACKEND=BUILTIN pip install .       # at build time
```

## At run time

| Variable | Values | Default | Effect |
| --- | --- | --- | --- |
| `SDCA_NUM_THREADS` | A whole number below 4096 | Not set | The number of threads of a call that does not set one. `1` is serial. `0`, or no value, lets the library choose. |
| `OMP_NUM_THREADS` | A whole number below 4096 | Not set | The upper limit of the automatic choice, when the process has no OpenMP runtime loaded. |
| `SDCA_CPU_CAPABILITY` | `default`, `avx2`, `avx512` | Not set | Lowers the instruction set of the loss kernels on x86-64. |
| `SDCA_CPU_EXTENSION` | `auto`, `on`, `off` | `auto` | The first-use build of the PyTorch kernels ([below](#first-use-builds)). |
| `SDCA_JAX_FFI` | `auto`, `on`, `off` | `auto` | The first-use build of the JAX CPU kernels ([below](#first-use-builds)). |
| `SDCA_JAX_CUDA_FFI` | `auto`, `on`, `off` | `auto` | The first-use build of the JAX CUDA launcher ([below](#first-use-builds)). |
| `SDCA_CACHE_DIR` | A directory | `$XDG_CACHE_HOME/libsdca`, or `~/.cache/libsdca` | Where the first-use builds are stored. |
| `SDCA_LIBRARY_DIR` | A directory | Not set | Where Python looks for the native library `libsdca_c.so`. |

### Threads

`SDCA_NUM_THREADS` applies to NumPy, scikit-learn, Rust, C, C++ and JAX. An argument in the
code, such as `num_threads=2`, takes precedence. PyTorch does not read the variable: its
kernels use the number of threads of PyTorch, which `torch.set_num_threads` sets.

The library reads both variables once, at the first call. A value that is not a whole
number below 4096 is ignored. [Threads](../notes/threads.md) explains the automatic choice,
and why the number of threads never changes a result.

The Linux wheels link OpenBLAS for the matrix products of the solver. OpenBLAS has its own
threads and its own variables, `OPENBLAS_NUM_THREADS` and `OMP_NUM_THREADS`
([BLAS](../notes/blas.md#threads-of-the-linux-wheels)).

### Instruction set

On x86-64 the loss kernels are compiled for several instruction sets, and the library
picks the best one that the CPU supports. `SDCA_CPU_CAPABILITY` can only lower this choice:

| Value | Kernels |
| --- | --- |
| Not set, or `avx512` | The best that the CPU supports: AVX-512, else AVX2, else the baseline |
| `avx2` | AVX2 at most |
| `default` | The instruction set that the library was built for. In the wheels this is the x86-64 baseline, without AVX2 and AVX-512. |

Use it to compare timings, or to rule out an instruction set while you look for the cause
of a problem. It has no effect on other architectures, such as `arm64`. The variable is
read once per process.

### Cache and library directories

- **`SDCA_CACHE_DIR`** holds the kernels that PyTorch and JAX compile on first use. Each
  combination of libsdca sources, framework build, compiler and flags gets its own
  subdirectory, so an upgrade builds again and old subdirectories can be deleted. Point the
  variable at a writable directory when the home directory is read-only, as on some
  clusters and in some containers. Processes that need the same build at the same time
  wait for one of them to compile it.
- **`SDCA_LIBRARY_DIR`** is for development. It makes Python load `libsdca_c.so` from
  that directory instead of the library inside the installed package. `python/build.py`
  writes such a library.

## First-use builds

PyTorch and JAX compile their kernels on first use, against the installed framework. Three
switches control these builds:

| Variable | Build | Without the build |
| --- | --- | --- |
| `SDCA_CPU_EXTENSION` | The PyTorch extension: the CPU kernels, and the direct launch of the CUDA kernels | CPU calls run the same kernels from the native library in the wheel. CUDA calls launch their kernels through Python, with more overhead per call. |
| `SDCA_JAX_FFI` | The JAX CPU kernels | CPU calls run the same kernels from the native library in the wheel. |
| `SDCA_JAX_CUDA_FFI` | The JAX CUDA launcher, which is needed only when jax-triton is not installed | CUDA calls need jax-triton. |

Each switch takes the same values:

| Value | Effect |
| --- | --- |
| `auto` (default) | Build on first use and store the result in the cache directory. Later processes load it. |
| `on` or `1` | The same, and also retry a build that failed before. |
| `off` or `0` | Never build, and never load an earlier build. No warning is given. |

- **Requirements.** A build needs a C++17 compiler, and for PyTorch the Python headers. The
  variable `CXX` selects the compiler, and the default is `c++`.
- **Time.** The first call can take a few minutes. The results are the same with and
  without the build. Only the overhead per call differs.
- **Failed builds.** A compiler error leaves a file whose name ends in
  `.build-failed.txt` in the cache directory, and the build is not tried again for 24
  hours. Delete the file, or set the switch to `on`, to retry at once. Other failures,
  such as a missing compiler, are not recorded.
- **Warnings.** With `auto`, a build that cannot run gives one `RuntimeWarning` per
  process, which names the step that failed. Set the switch to `off` to accept the
  fallback without the warning.

The build tools of [PyTorch](../torch/backends.md#build-tools) and
[JAX](../jax/backends.md#build-tools) have the details for each framework.

## At build time

These variables apply to a build from source. A wheel from PyPI is already built, and they
have no effect on it.

| Variable | Values | Default | Effect |
| --- | --- | --- | --- |
| `SDCA_BLAS_BACKEND` | `AUTO`, `EXTERNAL`, `BUILTIN` | `AUTO` | Which BLAS the solver links ([BLAS](../notes/blas.md#building-from-source)). |
| `SDCA_BLAS` | Linker flags | Not set | An external BLAS by its linker flags, such as `-lopenblas` or `-L/opt/blas/lib -lblas`. It takes the place of the list that `AUTO` tries. |
| `SDCA_BUILD_NATIVE` | `ON`, `OFF` | `ON` | `OFF` builds a pure-Python package without the native library. The PyTorch and JAX losses work in it, and `fit`, `loss_and_grad` and `SDCAClassifier` do not. |
| `CXX` | A command | `c++` (`g++` for `python/build.py`) | The C++ compiler. It may include flags. |
| `AR` | A command | `ar` | The archiver of the Rust build. Cross compilation requires both `CXX` and `AR`. |

| Build | Reads |
| --- | --- |
| `pip install` from a checkout or from the sdist | `SDCA_BLAS_BACKEND`, `SDCA_BLAS`, `SDCA_BUILD_NATIVE`, `CXX` |
| `python/build.py` | `SDCA_BLAS_BACKEND`, `SDCA_BLAS`, `CXX` |
| The Rust crate (`cargo build`) | `SDCA_BLAS_BACKEND`, `SDCA_BLAS`, `CXX`, `AR` |
| CMake | `SDCA_BLAS`. The other settings are CMake options ([below](#cmake-options)). |

`pip install` also accepts `SDCA_BLAS_BACKEND=PACKAGE`, which links the OpenBLAS of the
`scipy-openblas32` package, as the Linux wheels do. [DEPENDENCIES.md](../../DEPENDENCIES.md)
has the commands for each interface.

## CMake options

Pass them as `cmake -D<option>=<value>`.

| Option | Default | Effect |
| --- | --- | --- |
| `SDCA_BLAS_BACKEND` | `AUTO` | Which BLAS to link: `AUTO`, `EXTERNAL` or `BUILTIN`. |
| `SDCA_BLAS` | The environment variable `SDCA_BLAS` | The linker flags of an external BLAS. |
| `SDCA_BUILD_C_API` | `OFF` | Also build and install the C library `libsdca_c`. |
| `BUILD_TESTING` | `OFF` | Build the unit tests. |
| `SDCA_WARNINGS_AS_ERRORS` | `OFF` | Treat compiler warnings as errors. |
| `USE_CHRONO` | `ON` | Measure time with the standard C++ clock. `OFF` uses `gettimeofday`. |
