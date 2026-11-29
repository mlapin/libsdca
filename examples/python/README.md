# Python examples

## Colab notebooks

Choose a notebook and select **Runtime → Run all**. You can also download the notebook
file and use **File → Upload notebook** in Colab. Each example installs its own
dependencies and runs on CPU. The longer grokking run also supports CUDA.

| Level | Notebook | What to look for |
| --- | --- | --- |
| First steps | [The confident target gradient](torch_ce_target_gradient.ipynb) · [Colab](https://colab.research.google.com/github/mlapin/libsdca/blob/master/examples/python/torch_ce_target_gradient.ipynb) | Vary the margin for a single prediction and compare two gradients with the analytic value. |
| Training | [LeNet on MNIST](mnist_losses.ipynb) · [Colab](https://colab.research.google.com/github/mlapin/libsdca/blob/master/examples/python/mnist_losses.ipynb) | Compare cross-entropy and top-2 cross-entropy from the same weights on the same images. |
| Numerical experiment | [Distillation at equality](distillation_at_equality.ipynb) · [Colab](https://colab.research.google.com/github/mlapin/libsdca/blob/master/examples/python/distillation_at_equality.ipynb) | Measure student drift from an identical teacher and check the gradient after a small perturbation. |
| Numerical experiment | [Loss scaling in fp16](fp16_loss_scaling.ipynb) · [Colab](https://colab.research.google.com/github/mlapin/libsdca/blob/master/examples/python/fp16_loss_scaling.ipynb) | Count how many competitor gradients survive when scaling takes place before or after rounding. |
| Research experiment | [Grokking on addition modulo 31](modular_addition_grokking.ipynb) · [Colab](https://colab.research.google.com/github/mlapin/libsdca/blob/master/examples/python/modular_addition_grokking.ipynb) | Track memorization, held-out accuracy, and the training margin of cross-entropy and the smooth hinge. |

## Python scripts

Small, deterministic scripts, one per API family. They run on CPU and use
CUDA when it is available. Install the extras they need first:

```bash
pip install 'libsdca[torch,jax,sklearn]'
python examples/python/torch_drop_in_cross_entropy.py
```

| Script | Shows | Needs |
| --- | --- | --- |
| [torch_ce_target_gradient.py](torch_ce_target_gradient.py) | Compares the fp32 target gradient of a confident prediction with PyTorch on CPU and checks the libsdca gradient against its analytic value. | torch |
| [torch_drop_in_cross_entropy.py](torch_drop_in_cross_entropy.py) | Replaces `torch.nn.CrossEntropyLoss` in an MLP training loop, checks the loss and gradient against PyTorch (`weight`, `ignore_index`, `label_smoothing`, probability targets, `(N, C, d1, d2)`), and switches to top-*k*. | torch |
| [torch_losses_tour.py](torch_losses_tour.py) | Runs every PyTorch loss except `linear_cross_entropy` as a module and as a function, forward and backward, with its `explain_backend` path, class weights and `torch.func` per-example gradients. | torch |
| [torch_mnist_lenet.py](torch_mnist_lenet.py) | Trains LeNet-5 on MNIST with `torch.nn.CrossEntropyLoss`, `libsdca.torch.CrossEntropyLoss`, smoothed multiclass hinge and top-2 cross-entropy from one initialization. | torch |
| [torch_distillation.py](torch_distillation.py) | Teacher-student distillation, the zero gradient at equal logits, and proximal distillation tending to distillation as `gamma -> 0`. | torch |
| [accuracy_inputs.py](accuracy_inputs.py) | Four `float32` inputs where the PyTorch or Optax loss returns zero or rounding noise for a representable value (softmax collapse, tail underflow, cancellation in distillation and in the hinge), with the exact value and libsdca's correctly rounded one. | torch or jax (optax for the JAX baseline) |
| [gradient_checks/](gradient_checks/README.md) | `check_gradient` on batches of a training run (PyTorch's cross-entropy loses the target entries of confident rows, libsdca's keeps them) and `check_loss` on hand-written, built-in, libsdca and compiled losses, with a guide to reading the reports. | torch |
| [numpy_fit.py](numpy_fit.py) | `fit`, `Model` prediction and probabilities, warm start, `loss_and_grad` and `coordinate_update` (checks its optimality condition). | numpy |
| [sklearn_classifier.py](sklearn_classifier.py) | `SDCAClassifier` with string labels, in a `Pipeline` with `GridSearchCV`, with `predict_proba` and a precomputed RBF kernel. | scikit-learn |
| [compiled_training/](compiled_training/README.md) | A two-layer MLP with a 32,000-class head compiled together with its cross-entropy (`torch.compile(fullgraph=True)`, `jax.jit`): the training step, a benchmark with paired statistical tests, peak memory and the gradient's accuracy, with results on an A100. | torch, jax, optax, scipy; a CUDA GPU for the benchmark |
| [jax_losses.py](jax_losses.py) | The top-2 hinge under `jit` and `value_and_grad`, agreement with NumPy, class weights, label smoothing and probability targets in `cross_entropy`, `vmap`, an entropy Hessian with `backend="composed"` and `distillation_loss`. | jax |

```bash
python examples/python/torch_mnist_lenet.py --loss all --epochs 5   # downloads MNIST
```

trains LeNet-5 with each loss from the same initialization and batches and prints test
top-1 and top-2 accuracy per loss.

See the [loss definitions](../../docs/API.md#loss-definitions) for what each loss computes. C, C++
and Rust programs are in [examples/c](../c), [examples/cpp](../cpp) and
[rust/examples](../../rust/examples).
