[Documentation](../README.md) › [PyTorch](../TORCH.md) › Distillation

# Distillation

`distillation_loss` trains a student to match the output distribution of a teacher. It is
the cross-entropy between the teacher's and the student's softmax at a temperature.

```python
from libsdca.torch import DistillationLoss

criterion = DistillationLoss(temperature=2.0)
loss = criterion(student_logits, teacher_logits)
loss.backward()
```

The signatures are in [Losses](losses.md#distillation_loss).

## How to use it

- **Pass raw logits** for both the student and the teacher, not probabilities.
- **No temperature-squared factor** is applied. If your recipe uses one, multiply the loss
  by `temperature ** 2` yourself.
- **Detach the teacher** to train the student alone. A teacher that requires gradients
  receives PyTorch's gradient.
- **Mixed dtypes:** a teacher of another floating-point dtype is promoted with the student.
- **With labels:** a common recipe adds a label loss on the same student logits. Two losses
  then share the logits, so neither can write its gradient into their memory. Pass
  `reuse_logits=False` to both, which also avoids the warning ([memory](memory.md)):

```python
loss = alpha * distillation_loss(s, t, temperature=T, reuse_logits=False) \
    + (1 - alpha) * cross_entropy(s, y, reuse_logits=False)
```

## How it compares with `kl_div` and soft-target cross-entropy

The usual formulas compute the two distributions separately and subtract them. When the
student is close to the teacher, the two nearly cancel, and what is left is mostly rounding
error. libsdca computes the gradient from the difference of the logits instead.

- **Equal logits give an exactly zero gradient**, in every dtype. A student that matches its
  teacher stays where it is.
- **Near the teacher,** the gradient and its rounding error both shrink with the difference
  of the logits. The gradient does not stop at a rounding floor.

The loss value differs from `F.kl_div(log_softmax(s / T), softmax(t / T))` by the entropy of
the teacher, which does not depend on the student. The student's gradient is the same.

## Proximal distillation

`proximal_distillation_loss` is the Moreau envelope of the distillation loss in the scaled
logits, with the step `gamma`
([definition](../reference/losses.md#proximal-losses)):

```python
from libsdca.torch import ProximalDistillationLoss

loss = ProximalDistillationLoss(temperature=4.0, gamma=0.5)(student_logits, teacher_logits)
```

## Masked classes and limits

A teacher logit of `-inf` gives its class zero probability. A class that both mask is
removed. A class that only the student masks, where the teacher has probability, makes the
loss infinite ([Masked classes](../notes/masked-classes.md)).

The accuracy of the gradient is stated in [Known limits](../notes/limits.md#distillation).
