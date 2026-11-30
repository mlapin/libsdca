[Documentation](../README.md) › [PyTorch](../TORCH.md) › Compilation and transformations

# Compilation, transformations and distributed training

## `torch.compile`

Every loss compiles, also with `fullgraph=True`. Dynamic shapes, such as `dynamic=True` or a
smaller last batch, need PyTorch 2.6 or later. The
[technical report](https://mlapin.github.io/libsdca/report/) measures compiled training
steps.

## `torch.func`

`grad`, `vjp`, `vmap` and `jacrev` work with every loss.

## Higher derivatives

The kernels compute first derivatives in reverse mode. A second derivative raises
`RuntimeError`, and so does forward mode (`jvp`, `jacfwd`, `hessian`).

Pass `backend="composed"` when you need more:

| Loss with `backend="composed"` | Derivatives |
| --- | --- |
| `cross_entropy`, `multilabel_cross_entropy`, `distillation_loss`, the nonsmooth hinges, `topk_cross_entropy` with `k=1` | Any order, and forward mode |
| The other losses | First order |

The composed proximal losses solve an equation in a loop, and their first compilation can
take minutes. If compiling them stalls on PyTorch 2.5 or 2.6, use
`torch.compile(fn, backend="aot_eager")`.

## Distributed training

The losses work on the local logits of each process, as in DDP and FSDP.

- **Means are local.** A mean divides by the examples or label weights of the local batch.
  For a global mean over ranks with different counts, sum the numerators and the divisors
  yourself.
- **`DTensor`:** a loss needs all the class scores of an example in one place, so a
  `DTensor` input is gathered in full on each rank.
- **Checkpointing:** activation checkpointing and saved-tensor hooks work.
