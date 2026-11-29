# Gradient checks in practice

Two functions of `libsdca.torch` check the gradient that a loss returns for your logits:

- `check_gradient(logits, target, loss)` compares the gradient of your loss on a batch of
  your run with an accurate reference, and counts the entries the loss rounds to zero by the
  margin of each row's label.
- `check_loss(loss)` runs a loss on canonical inputs and checks the invariants that every
  correct cross-entropy gradient satisfies: rows that sum to zero, the label's entry of
  confident rows, shifts, extreme logits and rows with one finite class.

Both run on the CPU and on CUDA, for every floating-point dtype. The
[reference](../../../docs/TORCH.md#gradient-checks) lists their arguments and report fields.

```bash
pip install 'libsdca[torch]'
python examples/python/gradient_checks/check_training_run.py
python examples/python/gradient_checks/check_custom_loss.py
```

| Script | Shows |
| --- | --- |
| [check_training_run.py](check_training_run.py) | `check_gradient` every 100 steps of a classifier trained with `torch.nn.CrossEntropyLoss`, then with `libsdca.torch.CrossEntropyLoss`, and the full report of the last batch |
| [check_custom_loss.py](check_custom_loss.py) | `check_loss` on four hand-written cross-entropies, `F.cross_entropy`, libsdca's loss and its compiled form, the full table of one loss, and `strict=True` for a test suite |

## Check a training run

Call `check_gradient` on the logits and labels of one batch, with the loss of your run.
It differentiates a private copy of the logits, so it writes nothing to the logits, their
`.grad` or the model, and it works under `torch.no_grad()`:

```python
from libsdca.torch import check_gradient

for step, (x, y) in enumerate(loader):
    logits = model(x)
    loss = criterion(logits, y)
    if step % 1000 == 0:
        report = check_gradient(logits, y, criterion)
        print(step, report.lost, report.max_ulps)  # print(report) for the full table
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```

- **Mixed precision.** Under autocast, call `check_gradient` inside the same autocast block
  as the loss. The check calls your loss again, and autocast changes how it runs: from bf16
  logits, it computes `F.cross_entropy` in fp32. Called after the block, the check would test
  a different computation (on the rows `[0, -8]`, `[0, -10]` and `[0, -18]` in bf16, one lost
  entry inside autocast and three outside):

  ```python
  with torch.autocast("cuda", dtype=torch.bfloat16):
      logits = model(x)
      loss = criterion(logits, y)
      if step % 1000 == 0:
          report = check_gradient(logits, y, criterion)
  ```

- **What to pass.** The logits exactly as your loss receives them, in their dtype (bf16
  under autocast, for example), with classes on dimension 1 as for `F.cross_entropy`. For the
  `(batch, time, vocabulary)` logits of a language model, pass `logits.flatten(0, 1)` and
  `y.flatten()`, or the logits with classes moved to dimension 1. If your loss uses `weight`,
  `ignore_index`, `label_smoothing` or a `reduction` other than the mean, pass the same
  values to `check_gradient`, so that the reference computes the same loss.
- **How often.** A check costs one forward and backward of your loss and of the reference,
  plus a copy of the logits and two gradients of their size. Every few hundred or thousand
  steps is enough to follow a run; the counts change as the rows become confident.

`check_training_run.py` prints one line per check. With `torch.nn.CrossEntropyLoss`, lost
entries appear once rows reach a margin of about 16 and their number grows as training
continues; with libsdca's loss, there are none at any step.

## Read the report

`print(report)` gives a summary and a table by the margin $z_y - \max_{j \ne y} z_j$ of each
row's label:

- `lost`: entries that are exactly zero where the reference is not. In the bins of large
  margins (16 and above in fp32 with 10 classes), they are mostly the label entries of
  confident rows: the loss returns zero for the target class, and the row's gradient no
  longer sums to zero. This is the softmax collapse of the
  [technical report](https://mlapin.github.io/libsdca/report/).
- `wrong_sign` and `not_finite` should be zero. Any other value points to a defect in the
  loss, not to rounding.
- `max_ulps` and `beyond`: the largest error in units of the last place of the logits'
  dtype, and the entries more than `tolerance` ulps off. In the script's run, libsdca's
  loss stays within a few dozen ulps, while each lost entry is an error of hundreds of
  millions of ulps in fp32.
- `worst`: the rows with the largest errors, with their label, margin and the entry at
  fault.

To keep those entries, replace the loss with `libsdca.torch.CrossEntropyLoss`, which takes
the arguments of `torch.nn.CrossEntropyLoss`, and run the check again.

## Check a loss before training with it

Run `check_loss` on a loss you wrote, took from another library, or wrapped in
`torch.compile`:

```python
from libsdca.torch import check_loss

print(check_loss(my_loss))                  # a table of invariants by dtype
check_loss(my_loss, strict=True)            # AssertionError listing the failures
check_loss(my_loss, device="cuda")          # the same inputs on the GPU
```

For a compiled loss, raise `torch._dynamo.config.recompile_limit` first (to 64, say;
`cache_size_limit` in PyTorch 2.6 and earlier): `check_loss` calls the loss on about ten
shapes and dtypes, more recompilations than Dynamo's default limit of 8, past which the
loss runs uncompiled.

`loss` is any callable `loss(logits, target)` that returns a loss of any shape. `kind`
selects the invariants: `"cross_entropy"` (the default), `"labels"` for other losses of
labels such as hinges and top-*k* losses, and `"distillation"` for `loss(student, teacher)`.

`check_custom_loss.py` shows that the common ways to write cross-entropy by hand
(`log(softmax(z))`, `nll_loss(log_softmax(z))`, `logsumexp(z) - z_y`) and
`F.cross_entropy` all lose the label entry of confident rows, and that their gradient rows
do not sum to zero. libsdca's loss passes every invariant, compiled or not. With
`strict=True`, the check fits into a test suite: the test fails with the list of failed
invariants.

## What the checks cover

Both checks test the gradient that the loss returns for the logits it receives. Rounding
before the loss, such as an output layer in bf16, and after it, such as fp16 loss scaling
or a cast of the gradient, is outside their scope. With mixed precision, pass the logits
in the dtype your loss receives them, and call the check in the same autocast context.
