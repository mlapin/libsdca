[Documentation](../README.md) › [PyTorch](../TORCH.md) › Memory

# Memory

The gradient of a loss has the size of its logits. For a large classification head, that is
one of the largest tensors of a training step. The losses avoid holding it next to the
logits where they can.

## What happens by default

| Case | Where the gradient goes | Peak memory |
| --- | --- | --- |
| CPU, `reduction="mean"` or `"sum"` | The forward pass computes it together with the loss. | The logits and their gradient |
| Everything else: CUDA, `reduction="none"`, a loss that is scaled before `backward` | Backward writes it into the memory of the logits, when nothing else uses them. | The logits |

Writing into the logits needs PyTorch 2.10 or later. It applies to the usual training step:

```python
loss = criterion(net(x), y)   # nothing else refers to the logits
loss.backward()               # their memory now holds the gradient
```

## If your code keeps the logits

When something still refers to the logits, such as a variable or a second loss on the same
logits, backward allocates a new gradient and warns once per process. You have three
options:

```python
logits = net(x)
loss = criterion(logits, y)
del logits                    # 1. drop the reference before backward
loss.backward()

criterion = CrossEntropyLoss(reuse_logits=False)   # 2. never reuse, never warn

import warnings               # 3. keep the logits and silence the warning
warnings.filterwarnings("ignore", message="libsdca: the logits are still referenced")
```

The logits are never overwritten in these cases, and there is no warning:

- they are a leaf tensor (created with `requires_grad=True`);
- `retain_graph=True` or `create_graph=True` is set;
- the call runs under `torch.func`;
- the target or the teacher requires a gradient;
- PyTorch is older than 2.10, or the CPU kernels could not be built
  ([build tools](backends.md#build-tools)).

## Under `torch.compile`

The compiler decides. It reuses the logits when the compiled function computes them, uses
them only for this loss and does not return them. Otherwise the gradient gets its own
memory, without a warning.

## Evaluation

Wrap the loss in `torch.no_grad()` or `torch.inference_mode()` when you only need its value.
The loss prepares for backward whenever autograd is recording, and `model.eval()` does not
turn recording off.

## Related

- [`linear_cross_entropy`](linear-cross-entropy.md) avoids the logits of a linear head
  altogether.
- Measurements of peak memory are in the
  [technical report](https://mlapin.github.io/libsdca/report/).
