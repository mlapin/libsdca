"""Check a cross-entropy written by hand, or taken from another library, before training.

`check_loss` runs a loss on a fixed set of inputs: random, masked and confident examples
with 2, 10 and 1000 classes, in float32, bfloat16 and float16. It checks properties that
the gradient of a correct loss has. The gradient entries of an example sum to zero. The
entry of the label is not zero for a confident example. Shifted, extreme and masked logits
give the expected gradient. This script checks four common ways to write cross-entropy,
libsdca's loss, a compiled loss and a distillation loss, and shows `strict=True` for a
test suite.

    python check_custom_loss.py

CPU or CUDA.
"""

from collections.abc import Callable

import torch
import torch.nn.functional as F
from libsdca.torch import CrossEntropyLoss, DistillationLoss, check_loss


def softmax_then_log(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """The probabilities first, then their logarithm."""
    return -torch.log(torch.softmax(logits, dim=1).gather(1, labels[:, None])).mean()


def log_softmax_nll(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return F.nll_loss(F.log_softmax(logits, dim=1), labels)


def logsumexp_minus_target(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return (torch.logsumexp(logits, dim=1) - logits.gather(1, labels[:, None]).squeeze(1)).mean()


def show(name: str, loss: Callable[..., torch.Tensor], device: str):
    report = check_loss(loss, device=device)
    failed = sorted({f"{i.name}" for i in report.invariants if not i.passed})
    print(f"  {name:<34} {'passes' if report.passed else 'fails ' + ', '.join(failed)}")
    return report


def main() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # check_loss calls the loss on about ten shapes and dtypes: more recompilations than
    # Dynamo's default limit of 8, past which a compiled loss runs uncompiled. PyTorch 2.6
    # and earlier call the limit cache_size_limit.
    config = torch._dynamo.config
    limit = "recompile_limit" if hasattr(config, "recompile_limit") else "cache_size_limit"
    setattr(config, limit, 64)
    reports = {
        name: show(name, loss, device)
        for name, loss in [
            ("softmax, then log", softmax_then_log),
            ("log_softmax and nll_loss", log_softmax_nll),
            ("logsumexp minus the target", logsumexp_minus_target),
            ("torch.nn.functional.cross_entropy", F.cross_entropy),
            ("libsdca.torch.CrossEntropyLoss", CrossEntropyLoss()),
            ("torch.compile(CrossEntropyLoss())", torch.compile(CrossEntropyLoss())),
        ]
    }
    # The full table of one loss: each invariant by dtype, with the margins where the label's
    # entry of a confident row is first lost and where its exact value underflows.
    print()
    print(reports["log_softmax and nll_loss"])

    assert not reports["torch.nn.functional.cross_entropy"].passed
    assert not reports["softmax, then log"].passed

    # In a test suite: strict=True raises an AssertionError that lists the failed invariants.
    check_loss(CrossEntropyLoss(), device=device, strict=True)
    check_loss(torch.compile(CrossEntropyLoss()), device=device, strict=True)
    check_loss(DistillationLoss(temperature=2.0), kind="distillation", device=device, strict=True)
    print("libsdca's cross-entropy, compiled or not, and its distillation pass every invariant")


if __name__ == "__main__":
    main()
