[Documentation](../README.md) › [Shared reference](../API.md) › Known limits

# Known limits

For ordinary inputs, the losses and gradients are accurate to a few rounding errors of the
working precision. This page lists where that stops: very small values, very large scores,
16-bit data, and paths other than the kernels. The tests of the library check these limits.

## In short

| Situation | What happens | What to do |
| --- | --- | --- |
| The default precision for 16-bit and `float32` data | Results are accurate to a small multiple of the `float32` rounding error ([details](#float32-work)). | Pass `precision="float64"` for correctly rounded results. |
| Results too small for the output dtype | They round to subnormal numbers or zero ([details](#very-small-values)). | Use a wider dtype. |
| Scores that differ by almost the largest finite number | Overflow gives zero, `inf` or `NaN` ([details](#very-large-scores)). | Rescale the scores. |
| JAX on the CPU | Subnormal results can become zero ([details](#jax-on-the-cpu)). | Use `float64`, or accept the flush. |
| `backend="composed"` | Less accurate at the edges than the kernels ([details](#backendcomposed)). | Use the default backend where it runs. |
| A JAX label outside the classes | The type of the error varies on the CPU ([details](#jax-errors-for-labels-out-of-range)). | Check the labels before the call. |
| An external BLAS | Solver results can differ in the last bits ([details](#external-blas)). | Build with the built-in products for bitwise reproducibility. |

The words used below:

- **eps** is the rounding error of a dtype, the distance from 1 to the next larger number.
- A **subnormal** number is smaller than the smallest normal number of a dtype and has
  fewer digits.
- The **spread** of an example is the difference between its largest and smallest finite
  score. Its **margin** is the label's score minus the largest other score.
- The symbols $z$, $t$, $p$, $q$, $T$ and $m$ are those of
  [Loss definitions](../reference/losses.md#notation).

## Accuracy

### `float32` work

`float32` work is the default for 16-bit and `float32` data.

| Result | Error bound |
| --- | --- |
| Loss value | 64 `float32` eps of the value |
| Gradient entry | 64 `float32` eps of the largest gradient entry of the example |
| Loss value, 16-bit inputs | In addition, 100 eps of $\max(\lvert \text{loss} \rvert, 1)$ |
| Gradient entry, 16-bit inputs | In addition, one unit of the 16-bit dtype and 2,000 eps of the largest entry |

**Remedy:** `precision="float64"`.

### Distillation

Each gradient entry $g_j$ is within 64 eps of

$$\lvert g_j \rvert + \frac{p_j + q_j}{T} \min\Big(1, \frac{\Delta}{T}\Big),
\qquad \Delta = \max_j \big\lvert (z_j - \max z) - (t_j - \max t) \big\rvert ,$$

in `float32` and `float64` work. $\Delta$ measures how far the student's logits are from the
teacher's.

- Entries are exactly zero where the student's and the teacher's logits agree.
- An entry whose own probabilities nearly agree, while other classes differ, is accurate
  relative to the second term and not relative to itself.

### Cancellation

A `float64` gradient entry that is the difference of two nearly equal probabilities is
accurate to eps of the probabilities, not of the difference. This occurs in distillation
where the student and the teacher nearly agree.

### Row sums

Many losses do not change when a constant is added to all the scores of an example. Their
gradient entries for one example, one row of the gradient, then sum to zero. The computed
entries sum to zero only up to rounding:

$$\Big\lvert \sum_j g_j \Big\rvert \le
c \big(\mathrm{eps}_{\mathrm{out}} \lVert g \rVert_1 + 2\ \mathrm{eps}_{\mathrm{work}}\ s\big) + m \eta .$$

| Symbol | Meaning |
| --- | --- |
| $g$ | The gradient entries of one example |
| $\mathrm{eps}_{\mathrm{out}}$, $\eta$ | The eps and the smallest subnormal of the output dtype |
| $\mathrm{eps}_{\mathrm{work}}$ | The eps of the working precision |
| $s$ | The sum of the example's target probabilities, for probability targets, label smoothing and `multilabel_cross_entropy`. It is 0 for class labels. |
| $c$ | A small constant, observed below |

The last term covers entries that round to subnormal numbers, such as the many small
entries of a confident example with many classes. On CUDA it is $2m\eta$. JAX and the optax
drop-ins add $m$ times the smallest normal number.

| Largest $c$ observed | `float32` work | `float64` work |
| --- | --- | --- |
| CPU | 1 (1.8 for distillation) | 11 |
| CUDA: top-*k*, hinge and multilabel losses | 1 | 3 |
| CUDA: cross-entropy where the label leads | 16 | 256 |
| CUDA: distillation and proximal losses | 16 | 128 |

For example, `float32` logits `[0, 1]` with their rounded softmax as targets give the
gradient `[0, 5.98e-9]`.

### Log-softmax and softmax drop-ins

The values and derivatives of `log_softmax` and `softmax` in `libsdca.torch` and
`libsdca.jax` are within $(16 + D)$ eps of the exact results, relative to each entry. $D$
is the spread of the example, and at most about 103 in `float32`.

- Terms of the sum over the classes that are smaller than the smallest positive number of
  the working precision are lost. XLA on the CPU also flushes subnormal terms.
- Upstream gradients close to the largest finite number can overflow sums inside the
  derivative. The derivatives stay finite wherever those of PyTorch and `jax.nn` are
  finite. Eager PyTorch calls on the CPU go further and return every representable
  derivative.
- One exception in JAX: the gradient of `log_softmax` is infinite when the upstream
  gradients of the classes other than the largest sum to more than the largest finite
  number.

## Very small values

### Representation

Cross-entropy and the proximal losses return losses and gradients down to the subnormal
range of the output dtype. That corresponds to margins up to about 104 in `float32` and 745
in `float64`. Beyond it:

- In a proximal loss, if the term of each other class underflows the working precision,
  these terms are zero even when their sum would not underflow.
- In `float64`, `multilabel_cross_entropy` can be off by up to $m/2$ units of the smallest
  subnormal in the entries of the correct classes, for examples with terms beyond
  `exp(-708)`.

### Gradients near the subnormal range

A gradient entry in the subnormal range of the working precision is accurate to a few
subnormal steps. A large upstream factor scales this absolute error. On CUDA with `float32`
work, entries up to $2^{24}$ times the smallest normal `float32` number lose bits.

### Tiny probability targets

`float32` work rounds `float64` probability targets to `float32`. An example whose targets
sum to less than about $m \cdot 1.2 \cdot 10^{-38}$ loses precision, and its loss is zero
when every target underflows.

**Remedy:** `float64` work.

### JAX on the CPU

The kernels keep subnormal numbers, but XLA's own operations on the CPU flush them to zero.

- A sum or mean over losses that are subnormal is zero.
- Results of `backend="composed"` below about `exp(-87.3)` in `float32`, or `exp(-708.4)`
  in `float64`, are zero. A flushed negative entry is `-0.0`.

### Proximal losses in 16-bit storage

With `float16` or `bfloat16` logits, the proximal losses lose the terms of the other
classes on very confident examples.

### Composed proximal distillation

With `backend="composed"`, the loss value of `proximal_distillation` on a confident example
can be off by several units of the smallest subnormal.

### Rows beyond the range

- A sum of losses that each underflow to zero is zero.
- An example whose loss exceeds the largest `float64` number makes a mean `+inf`.
- On CUDA, if the sum of the label weights overflows, a weighted mean can be zero or `NaN`.

## Very large scores

### Extreme spreads

Finite scores that are further apart than the largest finite number of the dtype overflow
the margins.

| Case | Result |
| --- | --- |
| The label, or every correct class, that far above the others | A zero loss and a zero gradient |
| Another class that far above the label, `cross_entropy` | `+inf` |
| The same, nonsmooth hinges | A zero gradient |
| The same, smoothed hinges, `proximal_cross_entropy`, `multilabel_cross_entropy` | `NaN` |
| The same, distillation outside the native CPU path | Can be `NaN` |

Margins that cancel are a special case: for the `float32` scores
`[max, max/2, -max/2, 0]` with the label second, the top-2 `"alpha"` hinge is 0 where the
exact value is 1.

### Sums near overflow

Some losses sum scores over the $m$ classes of an example. They can fail once the scores
span more than the largest finite number divided by $m$.

| Loss | Result |
| --- | --- |
| `topk_cross_entropy` with `k >= 3` | `NaN` on the CPU where the loss exceeds the largest finite number. On CUDA, zero with a zero gradient, or `NaN`. |
| Smoothed `multilabel_hinge`, smoothed `topk_hinge` with `k >= 2` | Wrong losses and gradients on macOS `arm64` |
| `multilabel_cross_entropy`, `proximal_distillation` | `NaN` |

`cross_entropy`, `distillation`, the nonsmooth hinges and the smoothed `multiclass_hinge`
are not affected.

### Top-*k* cross-entropy at extreme spreads

With `k >= 2`:

- The CUDA kernels can return `NaN` for examples whose finite scores span more than
  $2^{63}$, also when the label is on top.
- Examples that span many orders of magnitude lose digits: from about $10^{16}$ with
  `backend="composed"`, and on CUDA for examples whose probabilities reach the cap $1/k$.
- The CPU kernels keep their digits up to the [sums near overflow](#sums-near-overflow).

### Smoothed top-*k* hinges on masked rows

With masked classes, the smoothed `topk_hinge` can return wrong results on examples with
scores from about $10^{16}$.

### Tied top scores with probability targets

`cross_entropy` with probability targets can lose accuracy to cancellation on examples
whose largest scores are tied.

### Class weights on confident probability-target rows

With `float32` work and probability targets, the terms of classes far below the largest
score of an example are zero before the class weight scales them. "Far" is about 132 on the
CPU and about 147 on CUDA for up to 257 classes. Gradient entries are zero beyond about
103.3. This matters only for class weights above about $2^{30}$.

**Remedy:** class labels as targets, or `precision="float64"`.

## Backends and platforms

### `backend="composed"`

The composed backend uses the same formulas as the kernels, written with the operations of
PyTorch or JAX in the working precision. It can lose accuracy on confident examples, on
examples with a very large spread, near the subnormal range, and at spreads near the
largest finite number.

On some x86 CPUs, the matrix product of composed PyTorch `linear_cross_entropy` flushes
subnormal `bfloat16` inputs, which can zero a weight gradient.

### JAX label smoothing on CUDA

The CUDA kernels round `label_smoothing` to the dtype of the logits. With `float32` or
16-bit logits and `precision="float64"`, the result can differ from the CPU result by a few
`float32` eps.

### JAX forward mode with probability targets

With `backend="composed"`, `cross_entropy` with probability targets has no forward-mode
derivative: `jax.jvp` and `jax.jacfwd` raise JAX's `TypeError` for a function with a custom
reverse-mode rule. Reverse mode works, also for higher derivatives
([transformations](../jax/transformations.md#higher-derivatives-and-forward-mode)).

**Remedy:** `jax.jacrev`, or class labels.

### JAX errors for labels out of range

On the CPU, a label outside the classes stops a JAX call with the message of the other
interfaces, such as `Target 9 is out of bounds.` The type of the error is not fixed. It is
an `IndexError`, a `ValueError` or a `JaxRuntimeError`, depending on whether the call is
compiled and whether the same shapes ran before. On CUDA, and in compiled calls with
`backend="composed"`, the example is `NaN` instead ([errors](../jax/losses.md#errors)).

**Remedy:** check the labels before the call, or match the message and not the type.

### External BLAS

With the built-in products, every solver result is identical, bit for bit, for every thread
count and instruction set. An external BLAS rounds its products in its own way, so results
can differ in the last bits between BLAS libraries, their versions and their thread settings
([BLAS](blas.md#reproducibility)).

## Solver

- Tolerances below about `1e-12` in `float64` cannot be guaranteed. The fit then ends with
  `max_epoch` or `no_progress`.
- A large regularizer center $W_0$ limits the updates that the dtype can represent.
- Where `long double` has 64 bits, as on macOS `arm64` and with MSVC, the extended-precision
  solve of the two-simplex projection equals the `float64` one.
