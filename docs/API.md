# Shared reference

[Documentation](README.md)

C++, C, Python, PyTorch, JAX and Rust share one set of loss names, option names, defaults
and statuses. The pages below define what is common to all of them. For signatures and
runnable examples, start from the guide of your interface: [PyTorch](TORCH.md),
[JAX](JAX.md), [Python](PYTHON.md), [Rust](RUST.md), [C++](CPP.md) or [C](C.md).

## Reference

| Page | What it covers |
| --- | --- |
| <a id="loss-definitions"></a>[Loss definitions](reference/losses.md) | The notation, the formula of every loss, the parameters `k`, `variant`, `gamma` and `temperature` with their valid values (<a id="parameter-domains-and-numerical-limits"></a>parameter domains), smoothed hinges and proximal losses |
| <a id="targets"></a><a id="loss-evaluation-options"></a>[Targets and options](reference/targets.md) | Labels, label sets and probability targets. Class weights, label smoothing and ignored labels |
| <a id="names-across-interfaces"></a><a id="objectives-and-losses"></a>[Names across interfaces](reference/names.md) | The entry points and the name of each loss in every language |
| <a id="options"></a><a id="shrinking"></a><a id="results"></a><a id="array-layouts"></a>[Solver](reference/solver.md) | The training objective, the solver options, shrinking, the statuses and the history of a fit, and the array layouts |
| <a id="projections-and-proximal-operators"></a>[Projections](reference/projections.md) | The projections and proximal operators that C++ exposes |
| <a id="errors"></a>[Errors](reference/errors.md) | How each interface reports invalid input, invalid rows and numerical failures |
| <a id="environment-variables"></a>[Environment variables](reference/environment.md) | Variables at run time and at build time, first-use builds, and CMake options |

## Notes

| Page | What it covers |
| --- | --- |
| <a id="precision"></a>[Precision](notes/precision.md) | Storage dtype and working precision, the dtype of the outputs, and when to use `float64` |
| <a id="masked-classes"></a><a id="limits-of-the-gradient"></a>[Masked classes](notes/masked-classes.md) | Scores of `-inf`, signed zeros, and the differences from PyTorch, JAX and optax |
| <a id="known-limits"></a>[Known limits](notes/limits.md) | Where accuracy stops: row sums, `float32` work, very small values, extreme spreads, the composed backend |
| <a id="threads"></a>[Threads](notes/threads.md) | The number of threads, what runs in parallel, and reproducibility |
| <a id="blas"></a>[BLAS](notes/blas.md) | The BLAS of the wheels, the selection in a build from source, and reproducibility |
| <a id="distillation-losses"></a>Distillation | [The definition](reference/losses.md#the-losses), its use in [PyTorch](torch/distillation.md) and [JAX](jax/losses.md), and its [accuracy](notes/limits.md#distillation) |
