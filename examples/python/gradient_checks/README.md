# Gradient checks in practice

Two functions of `libsdca.torch` check the gradient that a loss returns for your logits:

- `check_cross_entropy_gradient(logits, target, loss)` compares the gradient of your
  cross-entropy loss on a batch of your run with an accurate reference. It counts the
  entries that the loss rounds to zero, grouped by how confident each example is.
- `check_loss(loss)` runs any loss on a fixed set of inputs and checks the properties that
  every correct cross-entropy gradient has. For example, the gradient entries of an example
  sum to zero, and the entry of the label is not zero for a confident example.

Both run on the CPU and on CUDA, for every floating-point dtype.
[Gradient checks](../../../docs/torch/gradient-checks.md) explains how they work and lists
their parameters and report fields.

```bash
pip install 'libsdca[torch]'
python examples/python/gradient_checks/check_training_run.py
python examples/python/gradient_checks/check_custom_loss.py
```

| Script | Shows |
| --- | --- |
| [check_training_run.py](check_training_run.py) | `check_cross_entropy_gradient` every 100 steps of a classifier trained with `torch.nn.CrossEntropyLoss`, then with `libsdca.torch.CrossEntropyLoss`, and the full report of the last batch |
| [check_custom_loss.py](check_custom_loss.py) | `check_loss` on four hand-written cross-entropies, `F.cross_entropy`, libsdca's loss and its compiled form, the full table of one loss, and `strict=True` for a test suite |

## Check a training run

Call `check_cross_entropy_gradient` on the logits and labels of one batch, with the loss of
your run. It differentiates its own copy of the logits. It writes nothing to the logits,
their `.grad` or the model, and it works under `torch.no_grad()`:

```python
from libsdca.torch import check_cross_entropy_gradient

for step, (x, y) in enumerate(loader):
    logits = model(x)
    loss = criterion(logits, y)
    if step % 1000 == 0:
        report = check_cross_entropy_gradient(logits, y, criterion)
        print(step, report.lost, report.max_ulps)  # print(report) for the full table
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
```

- **Mixed precision.** Under autocast, call the check inside the same autocast block as the
  loss. The check calls your loss again, and autocast changes how the loss runs: from
  `bfloat16` logits, it computes `F.cross_entropy` in `float32`. Called after the block, the
  check would test a different computation:

  ```python
  with torch.autocast("cuda", dtype=torch.bfloat16):
      logits = model(x)
      loss = criterion(logits, y)
      if step % 1000 == 0:
          report = check_cross_entropy_gradient(logits, y, criterion)
  ```

- **What to pass.** Pass the logits exactly as your loss receives them, in their dtype,
  with classes on dimension 1 as for `F.cross_entropy`. A language model has logits of
  shape `(batch, time, vocabulary)`: pass `logits.flatten(0, 1)` and `y.flatten()`. If your
  loss uses `weight`, `ignore_index`, `label_smoothing` or a `reduction` other than the
  mean, pass the same values to the check, so that the reference computes the same loss.
- **How often.** A check costs one forward and backward pass of your loss and of the
  reference. It also needs a copy of the logits and two gradients of their size. Every few
  hundred or thousand steps is enough to follow a run. The counts change as the model
  becomes confident.

`check_training_run.py` prints one line per check. With `torch.nn.CrossEntropyLoss`, lost
entries appear once the label of an example leads by a margin of about 16, and their number
grows as training continues. With libsdca's loss, there are none at any step.

## Read the report

`print(report)` gives a summary and a table. The table groups the examples by their
margin: the score of the label minus the largest other score.

| Field | Meaning | What to expect |
| --- | --- | --- |
| `lost` | Entries that are exactly zero where the reference is not | At large margins these are mostly the entries of the label. The loss returns zero for it, and the gradient of the example no longer sums to zero. The [technical report](https://mlapin.github.io/libsdca/report/) calls this the softmax collapse. |
| `wrong_sign`, `not_finite` | Entries with the wrong sign, and `NaN` or infinite entries | Zero. Any other value points to a defect in the loss, not to rounding. |
| `max_ulps`, `beyond` | The largest error in units of the last place (ulps) of the logits' dtype, and the number of entries that are more than `tolerance` ulps off | A lost entry is a very large error in ulps. |
| `worst` | The examples with the largest errors, with their label, margin and the entry at fault | |

To keep those entries, try `libsdca.torch.CrossEntropyLoss` in place of the loss. It takes
the arguments of `torch.nn.CrossEntropyLoss`. Then run the check again.

## Check a loss before training with it

Run `check_loss` on a loss you wrote, took from another library, or wrapped in
`torch.compile`:

```python
from libsdca.torch import check_loss

print(check_loss(my_loss))                  # a table of invariants by dtype
check_loss(my_loss, strict=True)            # AssertionError listing the failures
check_loss(my_loss, device="cuda")          # the same inputs on the GPU
```

`loss` is any callable `loss(logits, target)` that returns a loss of any shape. The `kind`
argument selects the properties to check:

| `kind` | For |
| --- | --- |
| `"cross_entropy"` (default) | Cross-entropy losses |
| `"labels"` | Other losses of labels, such as hinges and top-*k* losses |
| `"distillation"` | Losses of the form `loss(student, teacher)` |

`check_loss` calls the loss on about ten shapes and dtypes. A compiled loss recompiles for
each of them, which is more than Dynamo allows by default before it runs the loss
uncompiled. Raise `torch._dynamo.config.recompile_limit` first, for example to 64
(`cache_size_limit` in PyTorch 2.6 and earlier).

`check_custom_loss.py` runs the check on the common ways to write cross-entropy by hand
(`log(softmax(z))`, `nll_loss(log_softmax(z))`, `logsumexp(z) - z_y`) and on
`F.cross_entropy`. All of them lose the entry of the label for confident examples, and
their gradients do not sum to zero. libsdca's loss passes every check, compiled or not.
With `strict=True` the check fits into a test suite: the test fails with the list of failed
properties.

## What the checks cover

Both checks test the gradient that the loss returns for the logits it receives. They do
not see rounding that happens before the loss, such as an output layer in `bfloat16`, or
after it, such as `float16` loss scaling or a cast of the gradient. With mixed precision,
pass the logits in the dtype in which your loss receives them, and call the check in the
same autocast context.
