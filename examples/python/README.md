# Python examples

## Colab notebooks

Open a notebook in Colab and select **Runtime → Run all**. Each notebook installs what it
needs, runs on a CPU, and takes from a few seconds to a few minutes. The first loss call of
a fresh runtime compiles the CPU kernels once, which adds a few minutes. Together the
notebooks use every loss of `libsdca.torch`, and the first five train on real data.

| Notebook | Losses | Data | What to look for |
| --- | --- | --- | --- |
| [The gradient of a confident prediction](torch_ce_target_gradient.ipynb) · [Colab](https://colab.research.google.com/github/mlapin/libsdca/blob/master/examples/python/torch_ce_target_gradient.ipynb) | `CrossEntropyLoss` | None (one hand-made example) | The margin at which PyTorch's `float32` cross-entropy gradient becomes exactly zero, next to libsdca's gradient and the exact value. |
| [Six losses on MNIST](mnist_losses.ipynb) · [Colab](https://colab.research.google.com/github/mlapin/libsdca/blob/master/examples/python/mnist_losses.ipynb) | Cross-entropy, top-*k* cross-entropy, multiclass hinge, top-*k* hinge (both variants), proximal cross-entropy | MNIST | The same LeNet trained six times from the same weights and batches. See how each loss is called, what it asks of the scores, and the top-1 and top-2 accuracy of each run. |
| [Multilabel classification](multilabel_losses.ipynb) · [Colab](https://colab.research.google.com/github/mlapin/libsdca/blob/master/examples/python/multilabel_losses.ipynb) | Multilabel cross-entropy, multilabel hinge (nonsmooth and smoothed), and the SDCA solver `libsdca.fit` | `bibtex` tags (LIBSVM collection) | Tag suggestion with several correct tags per entry. Follow how well a network ranks the correct tags, epoch by epoch, then train a linear model with the solver and read its status. |
| [Distillation on MNIST](mnist_distillation.ipynb) · [Colab](https://colab.research.google.com/github/mlapin/libsdca/blob/master/examples/python/mnist_distillation.ipynb) | Distillation, proximal distillation, cross-entropy | MNIST | A small student that sees few images learns from a LeNet teacher. Train it on labels, with distillation, with the proximal variant and with a mix of labels and distillation. |
| [A language-model head without the logits](lm_head_linear_cross_entropy.ipynb) · [Colab](https://colab.research.google.com/github/mlapin/libsdca/blob/master/examples/python/lm_head_linear_cross_entropy.ipynb) | `linear_cross_entropy` | Tiny Shakespeare | Next-word prediction with a large vocabulary. Check that the loss and gradients equal those of the standard step, then train without building the logits. |
| [Distillation at equality](distillation_at_equality.ipynb) · [Colab](https://colab.research.google.com/github/mlapin/libsdca/blob/master/examples/python/distillation_at_equality.ipynb) | Distillation | None (synthetic logits) | A student that already equals its teacher. Measure the gradient that a `softmax`-based loss returns there, and how far Adam moves the student. |
| [Loss scaling in `float16`](fp16_loss_scaling.ipynb) · [Colab](https://colab.research.google.com/github/mlapin/libsdca/blob/master/examples/python/fp16_loss_scaling.ipynb) | `CrossEntropyLoss` in `float16` | None (one hand-made example) | Which small gradient entries loss scaling recovers, depending on whether the factor is applied before or after rounding. |
| [Grokking on addition modulo 31](modular_addition_grokking.ipynb) · [Colab](https://colab.research.google.com/github/mlapin/libsdca/blob/master/examples/python/modular_addition_grokking.ipynb) | Cross-entropy, smoothed multiclass hinge | None (generated sums) | A one-layer transformer on modular addition. Track training accuracy, held-out accuracy and the margin for both losses. A one-seed preview of a longer experiment. |

The notebooks are stored without outputs. To run one locally:

```bash
pip install 'libsdca[torch]' scikit-learn matplotlib nbclient ipykernel
jupyter execute examples/python/mnist_losses.ipynb
```

They download their data on first use: MNIST, the `bibtex` dataset and the Tiny Shakespeare
text.

## Python scripts

Small, deterministic scripts, one per API family. They run on CPU and use
CUDA when it is available. Install the extras they need first:

```bash
pip install 'libsdca[torch,jax,sklearn]'
python examples/python/torch_drop_in_cross_entropy.py
```

| Script | Shows | Needs |
| --- | --- | --- |
| [torch_ce_target_gradient.py](torch_ce_target_gradient.py) | The `float32` gradient of a confident prediction on the CPU, from PyTorch and from libsdca, against its analytic value. | torch |
| [torch_drop_in_cross_entropy.py](torch_drop_in_cross_entropy.py) | `libsdca.torch.CrossEntropyLoss` as a drop-in for `torch.nn.CrossEntropyLoss` in an MLP training loop. Checks the loss and gradient against PyTorch with class weights, ignored labels, label smoothing, probability targets and image-shaped inputs, then switches to top-*k*. | torch |
| [torch_losses_tour.py](torch_losses_tour.py) | Every PyTorch loss except `linear_cross_entropy`, as a module and as a function, forward and backward. Also `explain_backend`, class weights and per-example gradients with `torch.func`. | torch |
| [torch_mnist_lenet.py](torch_mnist_lenet.py) | LeNet-5 on MNIST with `torch.nn.CrossEntropyLoss`, `libsdca.torch.CrossEntropyLoss`, the smoothed multiclass hinge and top-2 cross-entropy, from one initialization. | torch |
| [torch_distillation.py](torch_distillation.py) | Distillation from a teacher, the zero gradient at equal logits, and proximal distillation, which tends to distillation as `gamma` goes to zero. | torch |
| [accuracy_inputs.py](accuracy_inputs.py) | Four `float32` inputs where the PyTorch or Optax loss returns zero or rounding noise for a value that `float32` can represent, with the exact value and the one libsdca returns. | torch or jax (optax for the JAX baseline) |
| [gradient_checks/](gradient_checks/README.md) | `check_cross_entropy_gradient` on batches of a training run, and `check_loss` on hand-written, built-in, libsdca and compiled losses, with a guide to reading the reports. | torch |
| [numpy_fit.py](numpy_fit.py) | `fit`, prediction and probabilities of the `Model`, a warm start, `loss_and_grad` and `coordinate_update`. | numpy |
| [sklearn_classifier.py](sklearn_classifier.py) | `SDCAClassifier` with string labels, in a `Pipeline` with `GridSearchCV`, with `predict_proba` and a precomputed RBF kernel. | scikit-learn |
| [compiled_training/](compiled_training/README.md) | A two-layer MLP with a large output layer, compiled together with its cross-entropy by `torch.compile` and `jax.jit`: the training step, a benchmark, peak memory and the accuracy of the gradient. | torch, jax, optax, scipy; a CUDA GPU for the benchmark |
| [jax_losses.py](jax_losses.py) | The top-2 hinge under `jit` and `value_and_grad`, class weights, label smoothing and probability targets in `cross_entropy`, `vmap`, a Hessian with `backend="composed"` and `distillation_loss`. | jax |

```bash
python examples/python/torch_mnist_lenet.py --loss all --epochs 5   # downloads MNIST
```

trains LeNet-5 with each loss from the same initialization and batches and prints test
top-1 and top-2 accuracy per loss.

See the [loss definitions](../../docs/reference/losses.md) for what each loss computes. C, C++
and Rust programs are in [examples/c](../c), [examples/cpp](../cpp) and
[rust/examples](../../rust/examples).
