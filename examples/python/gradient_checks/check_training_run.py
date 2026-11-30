"""Check the logits' gradient of a training run every few steps.

A classifier trains until it is confident about many of its examples. Every `--every`
steps, `audit` passes the logits and labels of the batch and the loss of the run to
`check_cross_entropy_gradient`. The check compares the gradient that the loss returns with
an accurate reference. It counts the entries that the loss rounds to zero, grouped by the
margin of each example's label. The last step is always checked. The run then repeats with
libsdca's `CrossEntropyLoss`, which keeps these entries. The last check of each run prints
in full.

    python check_training_run.py [--steps 600] [--every 100]

CPU or CUDA; the check writes nothing to the logits, their gradient or the model.
"""

import argparse
from collections.abc import Callable

import torch
from libsdca.torch import CrossEntropyLoss, check_cross_entropy_gradient
from torch import nn


def audit(
    step: int, logits: torch.Tensor, labels: torch.Tensor, criterion: Callable[..., torch.Tensor]
):
    """Print one line per check and return the report."""
    report = check_cross_entropy_gradient(logits, labels, criterion)
    confident = sum(b.lost for b in report.bins if b.low >= 16)
    print(
        f"  step {step:4d}  lost {report.lost:5d} of {report.entries:,} entries "
        f"({confident} in rows of margin >= 16)  wrong sign {report.wrong_sign}  "
        f"largest error {report.max_ulps:.3g} ulps"
    )
    return report


def train(criterion: Callable[..., torch.Tensor], steps: int, every: int, device: str) -> list:
    torch.manual_seed(0)
    X = torch.randn(1024, 32, device=device)
    y = (X @ torch.randn(32, 10, device=device)).argmax(dim=1)
    model = nn.Sequential(nn.Linear(32, 256), nn.ReLU(), nn.Linear(256, 10)).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    reports = []
    for step in range(steps + 1):
        opt.zero_grad()
        logits = model(X)
        loss = criterion(logits, y)
        if step % every == 0 or step == steps:
            reports.append(audit(step, logits, y, criterion))
        loss.backward()
        opt.step()
    print(reports[-1])
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--every", type=int, default=100)
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("torch.nn.CrossEntropyLoss")
    stock = train(nn.CrossEntropyLoss(), args.steps, args.every, device)
    print("libsdca.torch.CrossEntropyLoss")
    ours = train(CrossEntropyLoss(), args.steps, args.every, device)

    assert stock[0].lost == 0
    assert all(r.lost == 0 and r.wrong_sign == 0 for r in ours), "libsdca keeps every entry"
    # A shorter run can end before any row is confident enough to lose an entry.
    if args.steps >= parser.get_default("steps"):
        assert sum(b.lost for b in stock[-1].bins if b.low >= 16) > 0, (
            "the stock loss loses entries once rows are confident"
        )


if __name__ == "__main__":
    main()
