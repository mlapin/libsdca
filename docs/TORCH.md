# PyTorch loss layers

[All guides](https://github.com/mlapin/libsdca/blob/master/docs/README.md) ·
[Shared API reference](https://github.com/mlapin/libsdca/blob/master/docs/API.md)

`libsdca.torch` provides the classification losses as differentiable PyTorch functions and
modules, on CPU and CUDA tensors in `float16`, `bfloat16`, `float32` and `float64`. The
[technical report](https://mlapin.github.io/libsdca/report/) compares their speed and
memory with eager and compiled PyTorch.

## Installation

```bash
pip install 'libsdca[torch]'
```

## Quick start

```python
import torch
from libsdca.torch import CrossEntropyLoss, TopKHingeLoss

logits = torch.randn(16, 10, requires_grad=True)
labels = torch.randint(0, 10, (16,))
CrossEntropyLoss()(logits, labels).backward()
TopKHingeLoss(k=2)(logits, labels).backward()
```

## Losses

| Loss | Module | Function | Own options | Target |
| --- | --- | --- | --- | --- |
| Cross-entropy | `CrossEntropyLoss` | `cross_entropy` | `weight`, `ignore_index=-100`, `label_smoothing=0.0` | labels or probabilities, classes on `dim=1` |
| Linear + cross-entropy | `LinearCrossEntropyLoss` | `linear_cross_entropy` | `class_weight`, `ignore_index=-100`, `label_smoothing=0.0`, `chunk_bytes`, `recompute` | labels or probabilities |
| Top-*k* cross-entropy | `TopKCrossEntropyLoss` | `topk_cross_entropy` | `k` (required, `1 <= k < C`) | labels |
| Multiclass hinge | `MulticlassHingeLoss` | `multiclass_hinge_loss` | `gamma=0.0` (`> 0` smooths) | labels |
| Top-*k* hinge | `TopKHingeLoss` | `topk_hinge_loss` | `k` (required), `variant="beta"` (or `"alpha"`), `gamma=0.0` | labels |
| Proximal cross-entropy | `ProximalCrossEntropyLoss` | `proximal_cross_entropy` | `gamma=1.0` (Moreau envelope) | labels |
| Multilabel cross-entropy | `MultilabelCrossEntropyLoss` | `multilabel_cross_entropy` | | boolean mask |
| Multilabel hinge | `MultilabelHingeLoss` | `multilabel_hinge_loss` | `gamma=0.0` | boolean mask |
| Logit distillation | `DistillationLoss` | `distillation_loss` | `temperature=1.0` | teacher logits |
| Proximal distillation | `ProximalDistillationLoss` | `proximal_distillation_loss` | `temperature=1.0`, `gamma=1.0` | teacher logits |

Signatures, for example:

```text
cross_entropy(input, target, weight=None, *, ignore_index=-100, reduction="mean",
              label_smoothing=0.0, backend="auto", precision=None, reuse_logits=True)
topk_hinge_loss(logits, target, *, k, variant="beta", gamma=0.0, weight=None,
                ignore_index=None, reduction="mean", dim=None, backend="auto",
                precision=None, reuse_logits=True)
distillation_loss(student, teacher, *, temperature=1.0, reduction="mean", dim=None,
                  backend="auto", precision=None, reuse_logits=True)
```

A module takes its function's options after the two tensors (`CrossEntropyLoss(weight)`,
`TopKHingeLoss(k=2)`), and class weights become a buffer moved by `.to()`. All options but
cross-entropy's `weight` are keyword-only.

The common options:

| Option | Default | Taken by |
| --- | --- | --- |
| `reduction` | `"mean"` (`"none"`, `"sum"`) | Every loss |
| `backend` ([backends](#devices-and-backends)) | `"auto"` | Every loss |
| `precision` ([precision](#precision)) | `None` | Every loss |
| `dim` (the class dimension) | `1` (`0` for 1-D logits) | All but `cross_entropy` (always `dim=1`) and `linear_cross_entropy` |
| `reuse_logits` ([memory](#memory)) | `True` | All but `linear_cross_entropy` |
| `weight`, `ignore_index` ([class weights](#class-weights-and-ignored-labels)) | `None` | The single-label losses besides cross-entropy |

Labels are class indices of any integer dtype; the multilabel losses take boolean masks of
the logits' shape, and a target of the other kind raises `TypeError`. The loss definitions
are in [API.md](API.md#loss-definitions).

## Build tools

On first use, `libsdca` compiles its CPU kernels against the installed PyTorch and caches
them in `SDCA_CACHE_DIR`. This needs a C++17 compiler (`CXX`, else `c++`;
`build-essential` on Debian/Ubuntu, Xcode Command Line Tools on macOS) and Python headers
(`python3-dev`; included in conda and uv-managed Pythons).

The build runs once per PyTorch version and compiler. On x86-64 it compiles the kernels
once per instruction set: with GCC that takes several minutes and up to about 4.5 GB of
memory (4 to 7 minutes on AMD EPYC servers), with clang about half the time and a third of
the memory; on macOS arm64 it takes under a minute. The log says when a build starts.
Processes that need it at the same time (ranks, workers) compile it once: one builds, the
others say that they wait and then load it.

CUDA tensors use fused Triton kernels, launched by the same C++ extension; without it they
launch through Python, with much more overhead per call. On Linux, `libsdca[torch]`
installs a Zig C compiler that Triton can use when the host has none.

Without build tools, CPU calls run the same kernels in the prebuilt native library
(`libsdca_c`) with every option and dtype, after one `RuntimeWarning` per process that
names the failed build step; `explain_backend` reports the route:

```python
explain_backend(cross_entropy, logits, labels)
# ('kernel', 'the CPU kernels of the native library (float32 work; the CPU kernels of
#  libsdca.torch cannot be built here: no C++ compiler (c++ or CXX) on PATH (...))')
```

The native route gives the extension's results, except that `float32` and `float64`
gradients at an upstream derivative other than 1 can round twice (as in compiled graphs).
It allocates its own gradient (no [reuse](#memory)) and adds Python overhead per call.

A failed build is skipped for 24 hours. `SDCA_CPU_EXTENSION=on` retries it; `off` never
builds and takes the native library (CPU) or the Python launcher (CUDA) without the
warning ([environment variables](API.md#environment-variables)).

## Replace PyTorch cross-entropy

`CrossEntropyLoss` and `cross_entropy` accept class weights, ignored labels, reductions
and label smoothing. Pass the options after `weight` by keyword; instead of the deprecated
`size_average` and `reduce`, pass `reduction`.

```python
from libsdca.torch import CrossEntropyLoss

criterion = CrossEntropyLoss()           # drop-in for torch.nn.CrossEntropyLoss()
loss = criterion(net(features), target)  # raw logits, class labels
```

Confident predictions keep their loss and gradient down to the output dtype's subnormal
range (margins up to about 104 in `float32` and 745 in `float64`), where the standard
$\log(1 + \tau)$ rounds both to zero (from about 16.6 and 36.7 for two classes):

```python
logits = torch.tensor([[0., -20.]], requires_grad=True)
loss = CrossEntropyLoss()(logits, torch.tensor([0]))
loss.backward()
print(loss.item(), logits.grad)  # 2.061e-9, [[-2.061e-9, 2.061e-9]]
```

### Argument parity

| `nn.CrossEntropyLoss` feature | `libsdca.torch.CrossEntropyLoss` |
| --- | --- |
| `weight`, `ignore_index=-100`, `reduction` | As PyTorch, including the weighted mean (`float32` weights accepted for 16-bit autocast). |
| `label_smoothing` | As PyTorch. |
| Probability targets | A floating-point target of the logits' shape, finite and nonnegative, with weights and smoothing as PyTorch; `ignore_index` must stay negative. Targets that require gradients get PyTorch's, $-(1-\varepsilon)\,w_c \log p_c$ per unit of loss. |
| Shapes and dtypes | `(C,)`, `(N, C)`, `(N, C, d1, ...)`; non-contiguous inputs; labels of any integer dtype; 16-bit logits return a `float32` loss and 16-bit gradients. |
| Masked classes (logits of `-inf`) | As PyTorch ([masked classes](#masked-classes)). |
| Labels outside the class range | Synchronous CPU calls raise `IndexError`; CUDA and traced composed calls give `NaN` rows. |
| `NaN` or `+inf` logits; a row of `-inf` only | `NaN` loss and gradient for each affected row. |
| `torch.compile`, CUDA graphs | Supported ([compilation](#compilation-and-transformations)). |
| Double backward, forward mode, `hessian` | With `backend="composed"` ([compilation](#compilation-and-transformations)). |

## Class weights and ignored labels

`topk_cross_entropy`, the multiclass and top-*k* hinges and `proximal_cross_entropy` take
`weight` (`(C,)`, finite and nonnegative) and `ignore_index` (default `None`) with
PyTorch's cross-entropy rule:

- each example's loss is multiplied by the weight of its label;
- ignored examples contribute nothing;
- the mean divides by the sum of the label weights.

## Linear layer and cross-entropy without the logits

`linear_cross_entropy` and `LinearCrossEntropyLoss` evaluate
`cross_entropy(F.linear(hidden, weight, bias), target)` in row chunks without materializing
the `(N, V)` logits:

```text
linear_cross_entropy(hidden, weight, target, bias=None, *, class_weight=None,
                     ignore_index=-100, reduction="mean", label_smoothing=0.0,
                     backend="auto", precision=None, chunk_bytes=None, recompute=False)
LinearCrossEntropyLoss(class_weight=None, *, ...)  # the same options
LinearCrossEntropyLoss(...)(hidden, weight, target, bias=None)
```

```python
from libsdca.torch import linear_cross_entropy

hidden = model.body(tokens)                                          # (B, T, H)
loss = linear_cross_entropy(hidden, model.lm_head.weight, labels)    # labels (B, T); -100 ignored
loss.backward()
```

| Option | Meaning |
| --- | --- |
| `chunk_bytes` | Logits per chunk (default: `256 MiB` or `2048` rows, whichever is more; at least `8192` rows on CUDA `bfloat16`). |
| `recompute` | `False`: for `"mean"` and `"sum"` (not `float16`), forward also accumulates the gradients at upstream derivative 1 (3 GEMMs; peak extra memory is `grad_hidden`, the parameter gradients and one chunk). `True`, `reduction="none"` or `float16`: backward recomputes each chunk's logits (4 GEMMs; nothing saved). |
| `class_weight`, `ignore_index`, `label_smoothing` | As in `cross_entropy`; label smoothing still avoids the logits. |

- **Probability targets** have the logits' size, so the logits are computed in full.
- **`GradScaler`:** pass `recompute=True`, so that the scaled backward keeps gradient tails
  that would underflow `float32` at unit scale.
- **Invalid rows:** on CUDA, an unignored row with an out-of-range target or nonfinite
  logits makes a `"mean"` or `"sum"` loss and all parameter gradients `NaN`.

## Devices and backends

```text
explain_backend(loss, /, *args, **kwargs) -> (backend, reason)
```

`explain_backend` reports the path of the call `loss(*args, **kwargs)`, for a function or
a module:

```python
from libsdca.torch import explain_backend, topk_hinge_loss

explain_backend(topk_hinge_loss, logits, labels, k=2)
# ('kernel', 'the CPU kernels (float32 work)')
```

| `backend` | Path |
| --- | --- |
| `"auto"` (default), `"kernel"` | libsdca's kernels: the CPU kernels ([build tools](#build-tools)) or the fused Triton kernels on CUDA ($C \le 2^{25}$, $N \le 2^{28}$; the smooth top-*k* hinges $k \le 32$, the other top-*k* losses $k \le 256$ or $k=C-1$ for top-*k* cross-entropy) |
| `"composed"` | Composed tensor operations, on any device |

Where no kernel computes a call (another device, no CPU extension or native library, no
Triton, a CUDA shape beyond the kernels), `"auto"` and `"kernel"` raise
`NotImplementedError` naming `backend="composed"`; `explain_backend` raises it too.

## Precision

Loss values have dtype `promote(logits.dtype, float32)`; gradients keep `logits.dtype`.
`precision` takes `None`, `"float32"` or `"float64"` (or `torch.float32`, `torch.float64`).

| `precision` | Working arithmetic |
| --- | --- |
| `None` (default), `"float32"` | `float32` work for 16- and 32-bit logits, with `float64` row statistics and promotion of rows `float32` cannot hold ([API.md](API.md#precision)); `float64` for `float64` logits (`"float32"` raises) |
| `"float64"` | `float64` throughout, rounded once to the output dtype |

See also the [known limits](API.md#known-limits).

## Gradient checks

```text
check_gradient(logits, target, loss=None, *, weight=None, ignore_index=-100,
               reduction=None, label_smoothing=0.0, tolerance=1.0, worst=5,
               margins=(0, 4, 8, 16, 32, 64, 128)) -> GradientReport
check_loss(loss, *, kind="cross_entropy", dtypes=(torch.float32, torch.bfloat16,
           torch.float16), device="cpu", strict=False) -> LossReport
```

`check_gradient` compares the logits' gradient of a cross-entropy loss on a batch of your
run with an accurate reference; `check_loss` runs a loss on canonical inputs and checks the
invariants of its gradient. Both take CPU and CUDA tensors of every floating-point dtype,
and their reports print as a summary.

### Check your run

```python
from libsdca.torch import check_gradient

logits = torch.tensor([[0.0, -20.0], [0.0, -2.0]])
report = check_gradient(logits, torch.tensor([0, 0]))  # F.cross_entropy by default
print(report.lost)      # 1: row 0's label entry is 0, its exact value -1.03e-9
print(report.worst[0])  # row 0: target 0, margin 20, 8.146e+08 ulps at class 0 (0, ...
```

In a training loop, pass the logits of one batch and your loss
(`check_gradient(logits, y, criterion)`). Your loss gets a private copy of the logits and
target and is differentiated with respect to it, so the call writes nothing to the logits,
their `.grad` or the model, even for a loss that writes to its inputs; it also works under
`torch.no_grad()` and `torch.inference_mode()`.

The reference is `cross_entropy(..., precision="float64")`: the gradient in `float64` work,
rounded once to the logits' dtype (for `float64` logits, accurate to a few ulps).
`weight`, `ignore_index`, `reduction` and `label_smoothing` describe your loss: they go to
the reference and to the default loss, and a loss you pass applies them itself.
`reduction=None` takes `"mean"` for a loss that returns a scalar and `"none"` otherwise.

| `GradientReport` field | Meaning |
| --- | --- |
| `rows`, `entries` | Rows compared (labels other than `ignore_index`, a finite reference) and their entries; `ignored` and `invalid` count the others |
| `lost` | Entries that are `0` where the reference is not |
| `wrong_sign`, `not_finite` | Entries of the opposite sign; entries that are not finite where the reference is |
| `max_ulps`, `beyond` | The largest error in ulps of the logits' dtype (the number of values between an entry and its reference, subnormals included); entries more than `tolerance` ulps off |
| `bins` | The counts by the margin $z_y - \max_{j \ne y} z_j$ of each row's label (the most probable class for probability targets), split at `margins` |
| `worst` | Up to `worst` rows: those with lost, wrong-sign or non-finite entries first, then by their largest error |

Lost entries in the bins of large margins are the tails of confident rows that the
standard $\log(1 + \tau)$ rounds to zero ([above](#replace-pytorch-cross-entropy)). A
`"mean"` scales every entry, so a large batch moves small entries into the subnormal range,
as in training. A gradient far from the reference's scale overall warns that `reduction`
may not match the loss (pass `reduction="sum"` for a loss that sums).

**Memory:** for a loss you pass, a copy of the logits (and of probability targets); the
loss's own forward and backward; two gradients of the logits' size; and temporaries of
about $2^{20}$ entries (or one example) at a time.

### Check a loss

```python
from libsdca.torch import check_loss, distillation_loss

print(check_loss(torch.nn.functional.cross_entropy))  # a table of invariants by dtype
check_loss(my_loss, strict=True)                      # AssertionError listing the failures
check_loss(distillation_loss, kind="distillation", device="cuda")
```

`loss` is any callable `loss(logits, target)`, a function or a module, returning a loss
of any shape (the check differentiates its sum). A loss that raises for a dtype fails that
dtype's invariants with the error. `kind` selects the invariants:

- `"cross_entropy"`: `loss(logits, labels)` computes cross-entropy without class weights or
  label smoothing;
- `"labels"`: any loss of logits and labels that adding a constant to a row leaves
  unchanged (hinges, top-*k* losses), on rows of 10 or more classes;
- `"distillation"`: `loss(student, teacher)` takes two sets of logits.

| Invariant | Kinds | Inputs | Holds when |
| --- | --- | --- | --- |
| `zero_sum` | all | Random, masked and confident rows of 2, 10 and 1000 classes | Each gradient row sums to zero within the bound of [row sums](API.md#known-limits) with $c = 16$ ($128$ in `float64`) and $2\eta$ per entry |
| `confident_rows` | `cross_entropy` | Rows $[0, -m, \dots, -m]$ of 1000 classes, label 0, $m$ in steps of $1/8$ | The label's entry stays nonzero, of the right sign and within 4 ulps of the exact value until the exact value underflows |
| `identical` | `distillation` | Random, masked and confident rows | Equal student and teacher logits give an exactly zero gradient |
| `shift` | all | Integer rows plus $\pm 1$ and $\pm 2^{p-2}$ ($p$ the dtype's digits) | The loss and gradient change by at most 16 eps of the loss and of the row's largest entry |
| `extremes` | all | Finite logits up to `finfo.max` that span at most `finfo.max`, whose exact loss is finite | The loss and gradient are finite |
| `single_finite` | all | One finite logit (the label) and `-inf` elsewhere | The loss and gradient are finite, and `0` for `cross_entropy` and `distillation` |

`LossReport.invariants` holds one `Invariant(name, dtype, passed, detail)` per check, and
`passed` and `failures` summarize them. For `confident_rows`, `LossReport.confident_rows`
gives per dtype the first margin where the label's entry is lost (`first_lost`), the margin
where the exact value underflows (`underflow`), the first margin beyond 4 ulps and the
largest error, as in the [technical report](https://mlapin.github.io/libsdca/report/).
libsdca's `cross_entropy` and `distillation_loss` pass every invariant;
`torch.nn.functional.cross_entropy` fails `confident_rows`, losing the label's entry long
before its exact value underflows.

## Errors

- **Arguments:** wrong types raise `TypeError` (a non-tensor, integer logits, a boolean
  target for a single-label loss, `k=2.0`); bad values, shapes and options raise
  `ValueError` (`k=0`, `precision="fp32"` or `torch.float16`), in constructors as in calls.
- **Labels:** the CPU kernels and eager composed CPU calls raise `IndexError` for a label
  outside the classes (other than the ignored label); CUDA and compiled composed calls give
  `NaN` rows.
- **Data values:** `NaN` and `+inf` logits and invalid class weights make the affected
  examples (or a reduction over them) `NaN`, on every device and backend, without a host
  synchronization.
- **No kernel:** `backend="auto"` and `"kernel"` raise `NotImplementedError` naming
  `backend="composed"` ([backends](#devices-and-backends)).

### Masked classes

A logit of `-inf` masks its class by the rule of [API.md](API.md#masked-classes), on every
backend, in eager mode, compiled graphs and `torch.func` transforms. Finite logits give the
same results as without masking.

- A masked class that is not a label is removed, with a gradient of exactly `+0.0`.
- A masked label, a masked positive class, or a class the student masks where the teacher
  has probability gives the loss `+inf` with the limit of the gradient
  ([API.md](API.md#limits-of-the-gradient)). The CUDA kernels give this limit for the
  cross-entropy losses only, and `NaN` for the others.
- Invalid rows give `NaN`.

| Loss | A masked class | Invalid (`NaN`) |
| --- | --- | --- |
| `cross_entropy`, `topk_cross_entropy(k=1)`, `linear_cross_entropy` (a bias of `-inf`) | As `F.cross_entropy`: a masked label has loss `+inf` (gradient `-1` there and the softmax of the others); a row whose other classes are all masked has loss zero. | A row of `-inf` only; a zero class weight times `+inf`. |
| `cross_entropy` with label smoothing | As PyTorch: the loss is infinite. | |
| `cross_entropy` with probabilities | Target `0` on the class (after weights and smoothing): the loss of the row without it (PyTorch gives `NaN`). A positive target: loss `+inf`, gradient `-t` there. | Targets that are not finite and nonnegative; a row of `-inf` only. |
| `topk_cross_entropy`, `proximal_cross_entropy`, `multilabel_cross_entropy`, `multiclass_hinge_loss`, `topk_hinge_loss`, `multilabel_hinge_loss` | The loss of the row without the class. A row left with its label alone has loss zero; a top-*k* row with fewer than *k* other classes takes the limit of [API.md](API.md#masked-classes). A masked label or positive class: loss `+inf` and the limit of the gradient. | A row of `-inf` only; a zero class weight times `+inf`. |
| `distillation_loss`, `proximal_distillation_loss` | Masked by both: the loss of the row without the class. By the teacher only: teacher probability zero. By the student only: loss `+inf`, gradient `-p / T` there. | A teacher or student row of masked classes only. |

## Memory

For evaluation, use `torch.no_grad()` or `torch.inference_mode()`: the loss prepares
gradient state whenever autograd is recording and the logits require gradients
(`model.eval()` does not turn recording off).

**CPU sum or mean.** The eager CPU forward of `reduction="sum"` or `"mean"` computes the
gradient for an upstream derivative of 1 in the same pass, and `loss.backward()` returns it.
Peak memory is the logits plus their gradient, and the logits are left alone. Other
upstream gradients (a scaled loss, `reduction="none"`) compute the gradient in backward.

**Gradient over the logits (`reuse_logits`).** Every other eager backward (CUDA, and the
other CPU cases) writes the gradient over logits computed by the autograd graph when
nothing else can read them afterwards (PyTorch 2.10 or later). That holds for
`loss = criterion(net(x), y)`, and after `del logits`:

```python
logits = net(x)
loss = criterion(logits, y)
del logits       # backward writes the gradient into the logits' memory
loss.backward()
```

- **Still referenced** (by another tensor, view, Python reference, autograd node, or
  `retain_graph=True`): backward allocates a new gradient and warns once per process. Delete
  the references, pass `reuse_logits=False`, or filter the warning:
  `warnings.filterwarnings("ignore", message="libsdca: the logits are still referenced")`.
- **`reuse_logits=False`:** backward never overwrites the logits and never warns.
- **Leaf logits** (created with `requires_grad=True`, or a view of one) are never
  overwritten; their `.grad` is a new tensor.
- **No reuse and no warning:** under `torch.func` or `create_graph=True`, when the target or
  teacher requires a gradient, before PyTorch 2.10, and without the CPU extension.
- **Copied inputs** (classes not on the last dimension, as `(N, C, H, W)`; a student
  promoted to its teacher's dtype): backward reuses the copy.

**Compiled graphs.** Inside `torch.compile` with Inductor (PyTorch 2.6 or later), a backward
that computes the gradient from the saved logits (CUDA, and 16-bit logits on the CPU)
writes it over them where Inductor finds that nothing else can read them: logits computed
in the compiled graph, saved for this loss alone and not returned, as in a compiled step
`criterion(net(x), y)`. Logits that are returned, that another operation saves for its
backward (a second loss, a penalty on the logits), and backward passes with
`retain_graph=True` get a separate gradient, without a warning. So do other backends
(`aot_eager`) and `reuse_logits=False`. A forward-only use, such as an accuracy count in the
same step, does not prevent the reuse.

`linear_cross_entropy` manages its own chunks
([above](#linear-layer-and-cross-entropy-without-the-logits)); `libsdca.jax` reuses
buffers where XLA can ([JAX.md](JAX.md#memory)).

## Compilation and transformations

**`torch.compile`.** Every loss is a `torch.library` custom op and traces through
`torch.compile(..., fullgraph=True)` without graph breaks (tested from PyTorch 2.5), as does
`backend="composed"`. From PyTorch 2.6, this includes dynamic shapes: `dynamic=True`, and
the recompilation after a shape change such as a smaller last batch (libsdca 0.4.0 raised
`Unsupported` there under `fullgraph=True`; without it, the call fell back to eager code).
In a network that we compiled together with the loss, the cross-entropy kernels ran at the
memory-bandwidth limit, and a training step was nearly as fast as with `F.cross_entropy`
compiled into it ([technical report](https://mlapin.github.io/libsdca/report/)). Inductor
decides whether a compiled backward writes the gradient over the logits ([memory](#memory)).
A CUDA call with static shapes, tensors and Python scalar options is traced as one
`torch.compiler.nonstrict_trace` region where PyTorch has it, so the compiled function checks
guards on its arguments only, as for a PyTorch loss.

**Composed proximal losses.** With `backend="composed"`, `proximal_cross_entropy` and
`proximal_distillation_loss` solve for a root in a traced `torch.while_loop` (unrolled
where PyTorch lacks it), whose first compilation can take minutes. On the PyTorch 2.5.1
and 2.6.0 CPU wheels, compiling their training call can stall; use
`torch.compile(fn, backend="aot_eager", fullgraph=True)` there.

**`torch.func`.** `grad`, `vjp`, `vmap` and `jacrev` support every loss. The kernels are
first order: differentiating their gradient raises `RuntimeError`, and forward mode (`jvp`,
`jacfwd`, `hessian`) raises. With `backend="composed"`, `cross_entropy`,
`multilabel_cross_entropy`, `topk_cross_entropy` with `k = 1`, `distillation_loss` and the
nonsmooth hinges differentiate at any order and in forward mode; the others to first order.

## Distributed training

The kernels need complete class rows: local logits of DDP and FSDP2 heads work directly,
and a `DTensor` input is gathered in full on each rank (a class-sharded input allocates the
full logits per rank). A mean divides by the local count: for a global mean with different
token counts or weights across ranks, aggregate the numerators and divisors yourself.
Activation checkpointing and saved-tensor hooks (including CPU offload) are supported.

## Teacher logits and distillation

```python
from libsdca.torch import DistillationLoss

criterion = DistillationLoss(temperature=2.0)
criterion(student_logits, teacher_logits).backward()
```

- Both inputs are raw logits; no $T^2$ factor is applied.
- Equal student and teacher logits give the student an **exact zero gradient**
  ([API.md](API.md#distillation-losses)).
- A teacher that requires gradients gets PyTorch's gradient; a teacher of another
  floating-point dtype is promoted with the student's.

## Log-softmax and softmax

`log_softmax`, `softmax` and the modules `LogSoftmax`, `Softmax` replace those of
`torch.nn.functional` and `torch.nn` where one class dominates its row. PyTorch rounds the
log-probability of such a class to `0` once the other classes' probability falls below eps,
and its gradient cancels, so `nll_loss(log_softmax(x), y)` loses the target gradient
$p_y - 1$ of confident rows. The drop-ins keep both to the accuracy of the inputs.

```python
import torch.nn.functional as F
from libsdca.torch import log_softmax

loss = F.nll_loss(log_softmax(logits, dim=1), labels)
```

```text
log_softmax(input, dim=None, _stacklevel=3, dtype=None)
softmax(input, dim=None, _stacklevel=3, dtype=None)
LogSoftmax(dim=None), Softmax(dim=None)
```

- **Arguments** are PyTorch's, including its implicit `dim` (with its warning) and `dtype`;
  rows of zero classes and 0-d inputs return PyTorch's results.
- **Precision:** values and gradients are within a few eps of the exact results, relative to
  the entry, at the maximum too; the error grows with the spread of the row's scores
  ([known limits](API.md#known-limits)). 16-bit inputs are computed in `float32` and
  rounded once; under CUDA autocast they return `float32`, as PyTorch does.
- **Derivatives:** any order in reverse mode, and forward mode (`torch.func.jvp`,
  `hessian`) in eager mode; `torch.func.vmap`, `torch.compile(fullgraph=True)` and every
  device are supported.
- Eager `log_softmax` has specialized first-order CPU and CUDA kernels for ordinary
  contiguous 2-D bfloat16 tensors with more than 4,096 classes along dimension 1.
  The CPU path loads the optional native extension, building it on first use.
  CUDA uses Triton when the device supports native bfloat16 and a row fits in one
  block at 32 padded classes per thread. A device with 32-thread warps and a
  1,024-thread block limit handles up to 32,768 classes. Each width compiles separately.
  Other shapes, tensor subclasses (including `Parameter`) and architectures use
  composed tensor operations. A contiguous `(batch, time, vocabulary)` input can use
  the row kernel by calling `log_softmax(x.view(-1, x.size(-1)), dim=1).view_as(x)`.
- **Speed:** the drop-ins do more work per row than PyTorch's fused operations; prefer
  `cross_entropy` where the loss is the cross-entropy of labels or probabilities.
- **Identical logits:** `kl_div` of a `log_softmax` with itself gives a gradient of the
  order of rounding, not an exact zero; for distillation use `distillation_loss`
  ([above](#teacher-logits-and-distillation)).
