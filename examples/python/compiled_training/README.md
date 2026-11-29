# A network compiled together with its cross-entropy

Does libsdca's cross-entropy keep up when the whole training step is compiled? Here a
two-layer MLP with a 32,000-class head is compiled together with its loss: by
`torch.compile(fullgraph=True)` with `F.cross_entropy` or `libsdca.torch.cross_entropy`, and
by `jax.jit` with Optax's cross-entropy or `libsdca.jax.cross_entropy`. The scripts time the
step, test the differences statistically, and check the gradient the loss returns.

| File | Contents |
| --- | --- |
| [network.py](network.py) | The MLP, `gelu_tanh(x @ w1 + b1) @ w2 [+ b2]`, in PyTorch and JAX, and the four cross-entropies |
| [train.py](train.py) | The data, the initial weights, the compiled step and a training loop (SGD on float32 master weights) |
| [benchmark.py](benchmark.py) | Step time over paired rounds, the statistical tests, a kernel profile and peak memory |
| [accuracy.py](accuracy.py) | The logits' gradient inside the compiled step against a float64 reference |

```bash
pip install 'libsdca[torch,jax-cuda]' optax scipy
python train.py                               # trains with each loss; --small runs on a CPU
python benchmark.py all --out results/        # alone on a CUDA GPU
python accuracy.py --out results/
```

## Setup

- **Step:** the forward and backward pass of the MLP and its mean cross-entropy: 4096 inputs
  of 512 features, 512 hidden units (tanh GELU), a 32,000-class head with and without a bias.
  The parameters and activations are bfloat16, so the logits take 262 MB. In PyTorch,
  `torch.compile(fullgraph=True)` compiles the network and the loss, and
  `torch.autograd.grad` runs AOTAutograd's compiled backward. In JAX, the step is
  `jax.jit(jax.value_and_grad(...))`.
- **Data:** standard normal inputs and labels drawn uniformly from the 32,000 classes. One
  NumPy generator (seed 0) draws them together with the initial weights (`make_problem` in
  train.py).
- **Time:** 30 rounds. In each round, every arm runs 40 steps; the order rotates by one arm
  per round. The rounds pair the arms. Each ratio is the geometric mean of the per-round
  ratios libsdca / framework, with a 95% t interval, a paired t-test and a Wilcoxon
  signed-rank test of no difference. Equivalence within ±2% is tested with TOST (two
  one-sided t-tests).
- **Kernels:** one `torch.profiler` trace of 10 steps per arm (CUPTI also records XLA's
  kernels). The copy bandwidth is that of a 512 MiB device-to-device `copy_`.
- **Memory:** one fresh process per arm; the peak device memory of a step beyond the
  parameters and inputs.
- **Hardware and versions:** two runs on two hosts, each with one A100-SXM4-40GB (1410 MHz
  SM clock) alone on its GPU: run 1 with driver 615, run 2 with driver 595 and an AMD EPYC
  9124. PyTorch 2.15.0, Triton 3.9.0 (`TRITON_DEFAULT_FP_FUSION=1`), JAX 0.12.1 (CUDA 13
  plugin), jax-triton 0.5.0, Optax 0.2.9, libsdca 0.4.0 with the `torch.compile` fix listed
  under Unreleased in the [changelog](../../../CHANGELOG.md). Run 2 used these scripts as
  published here; run 1 used the same method and data in an earlier script. In 0.4.0, `fullgraph=True` raises on CPU tensors, and
  on CUDA under dynamic shapes (as after a recompilation for a new shape).

## Step time

Medians of the 30 rounds, and the paired ratio libsdca / framework:

| Run | Framework, head | Framework CE, ms | libsdca, ms | libsdca / framework (95% CI) | t-test p | Wilcoxon p | TOST ±2% p |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: |
| 1 | PyTorch, no bias | 2.387 | 2.413 | 1.015 (1.008–1.022) | 2e-4 | 5e-8 | 0.078 |
| 2 | PyTorch, no bias | 2.799 | 2.794 | 1.002 (0.998–1.007) | 0.27 | 0.21 | 2e-9 |
| 1 | PyTorch, bias | 2.680 | 2.598 | 0.969 (0.967–0.970) | 2e-27 | 2e-9 | — |
| 2 | PyTorch, bias | 3.143 | 2.993 | 0.954 (0.952–0.956) | 5e-30 | 2e-9 | — |
| 1 | JAX, no bias | 2.550 | 2.336 | 0.916 (0.914–0.918) | 7e-36 | 2e-9 | — |
| 2 | JAX, no bias | 2.951 | 2.718 | 0.919 (0.918–0.920) | 7e-44 | 2e-9 | — |
| 1 | JAX, bias | 3.073 | 2.851 | 0.928 (0.927–0.929) | 4e-45 | 2e-9 | — |
| 2 | JAX, bias | 3.386 | 3.144 | 0.929 (0.928–0.930) | 5e-42 | 2e-9 | — |

- libsdca is faster against Optax by 7–8% and against PyTorch with a head bias by 3–5%, in
  both runs.
- PyTorch without a bias: in run 1, libsdca is 1.5% slower, and equivalence within ±2% is
  not shown (p = 0.078). In run 2, the difference is not significant and the two are
  equivalent within ±2% (p = 2e-9).
- Run 2's steps are slower throughout because its matrix products are 5–17% slower; the
  loss kernels take the same time on both hosts (below).

## Kernels and bandwidth

The loss kernels per step in run 1, in µs, with their passes over the logits and their
bandwidth against the copy's 1,359 GB/s (run 2: 1,374 GB/s, and the same kernel times within
2%, except Inductor's CE backward with the bias add, 502 µs):

| Arm | Forward | Backward (read + write) | Other loss kernels | All kernels per step |
| --- | --- | --- | --- | ---: |
| PyTorch CE | 194 (1 pass, 100%) | 406 (2 passes, 95%) | 8 | 2,266 µs |
| libsdca (PyTorch) | 206 (1 pass, 94%) | 385 (2 passes, 100%) | 22 | 2,268 µs |
| Optax CE | 207 + 198 (2 passes, 93% and 98%) | 396 (2 passes, 97%) | 15 | 2,433 µs |
| libsdca (JAX) | 205 (1 pass, 94%) | 379 (2 passes, 102%) | 16 | 2,211 µs |

- Every loss kernel runs at 93–102% of the copy bandwidth, so all four losses are limited by
  memory. They differ in the number of passes. PyTorch's compiled CE and libsdca make
  three; Optax makes four (two reductions in the forward), which accounts for libsdca's 8% in
  JAX.
- PyTorch without a bias: the kernels take the same time (2,268 against 2,266 µs per step).
  Run 1's step-time difference is idle device time between kernels (145 against 121 µs per
  step): host work of libsdca's custom operator inside the compiled graph. Run 2 shows no
  difference.
- With a bias, Inductor does not fuse the bias gradient (a column sum of the logits'
  gradient) into its CE backward. Both arms run a separate reduction (215–220 µs), and
  Inductor's CE backward with the bias add slows to 84% of the copy bandwidth (462 µs).

## Peak memory beyond parameters and inputs

The same in both runs (run 2's PyTorch CE without a bias: 313 MB). The last row is libsdca
with the change listed under Unreleased in the [changelog](../../../CHANGELOG.md), measured
the same way on a third A100 host:

| Arm | No bias | Bias |
| --- | ---: | ---: |
| PyTorch CE | 312 MB | 533 MB |
| libsdca (PyTorch), 0.4.0 | 533 MB | 533 MB |
| Optax CE | 603 MB | 620 MB |
| libsdca (JAX) | 621 MB | 638 MB |
| libsdca (PyTorch), Unreleased | 313 MB | 313 MB |

PyTorch without a bias: Inductor writes the logits' gradient over the logits, which are dead
after the loss, so its peak is the logits plus 50 MB. With a bias, the bias gradient (a
column sum of the logits' gradient) keeps it from doing so, and the peak grows by a second
logits-sized buffer: 220 MB more.

libsdca 0.4.0 always held that second buffer inside a compiled graph. Its compiled backward
now writes the gradient over the logits wherever Inductor finds that nothing else reads them
([docs/TORCH.md](../../../docs/TORCH.md#memory)). That gives PyTorch's peak without a bias, and
220 MB less than PyTorch with one, with the same kernels and step time. In JAX, libsdca needs 18 MB more (3%).

## Accuracy of the logits' gradient

From `accuracy.py` on a CPU (Apple arm64): the gradient the compiled step passes to the
head, for 1024 inputs, against float64 from the same logits rounded once to bfloat16 (head
weights scaled by 1, 8 and 24). The step runs unchanged, on weights that reproduce the
network's logits, and the gradient is read from the head's weight gradient (see the
script). Each cell gives the entries that are not correctly rounded and the largest error:

| Logit std | PyTorch CE | libsdca (PyTorch) | Optax CE | libsdca (JAX) |
| ---: | --- | --- | --- | --- |
| 0.65 | 0.014%, 1 ulp | 0.0006%, 1 ulp | 62%, 6 ulp | 0.0005%, 1 ulp |
| 5.2 | 0.073%, 1 ulp | 0.0007%, 1 ulp | 84%, 31 ulp | 0.0008%, 1 ulp |
| 15.7 | 0.020%, 1 ulp; none 0 | 0.0004%, 1 ulp; none 0 | 78%, 164 ulp; 2,319,469 entries 0 that are not | 0.0006%, 1 ulp; none 0 |

libsdca's bfloat16 gradient is within 1 ulp of the correctly rounded value. PyTorch's
compiled step saves the bfloat16 logits and recomputes their log-softmax in float32 in the
backward, so its gradient is rounded once as well. Differentiating a zero added to the
logits instead would change the program: AOTAutograd then saves the log-softmax in bfloat16
and the backward exponentiates it, as eager PyTorch does, and 84–95% of the entries are not
correctly rounded (up to 56 ulp). Optax's gradient, here, rounds its elementwise operations
to bfloat16.

float32 rows of 1000 classes whose label leads 999 equal competitors by a margin, mean over
the 5 rows, through a compiled linear layer (the label's gradient):

| Margin | Exact, rounded to float32 | PyTorch CE and Optax CE | libsdca (both) |
| ---: | ---: | ---: | ---: |
| 20 | −4.118e−7 | −3.874e−7 (6% off) | −4.118e−7 |
| 80 | −3.606e−33 | 0 | −3.606e−33 |
| 100 | −7.432e−42 | 0 | −7.432e−42 |
| 106 | −1.822e−44 | 0 | −1.822e−44 |
| 110 | 0 | 0 | 0 |

These tail rows are from the A100 runs. On the CPU, libsdca is correctly rounded in every
tail row, and the frameworks return −3.129e−7 at margin 20 and 0 from margin 80.

## Training

`train.py` with 200 SGD steps (learning rate 2) from the same initialization, run 2. The mean
cross-entropy of the batch:

| Step | PyTorch CE | libsdca (PyTorch) | Optax CE | libsdca (JAX) |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 10.5625 | 10.5925 | 10.5625 | 10.5924 |
| 40 | 0.3809 | 0.3815 | 0.3809 | 0.3811 |
| 80 | 0.0403 | 0.0402 | 0.0403 | 0.0402 |
| 120 | 0.0203 | 0.0203 | 0.0205 | 0.0203 |
| 199 | 0.0101 | 0.0101 | 0.0087 | 0.0101 |

The labels are random, so the network memorizes them; both losses train alike in both
frameworks, with or without the head bias. The frameworks return the loss in bfloat16
(10.5625), libsdca in float32.
