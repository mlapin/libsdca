"""Compare the fp32 target gradients of a confident two-class prediction on CPU."""

import math

import torch
from libsdca.torch import CrossEntropyLoss

target = torch.tensor([0])
losses = {"PyTorch": torch.nn.CrossEntropyLoss(), "libsdca": CrossEntropyLoss()}
for name, loss in losses.items():
    logits = torch.tensor([[0.0, -20.0]], dtype=torch.float32, requires_grad=True)
    loss(logits, target).backward()
    assert logits.grad is not None
    gradient = logits.grad[0, 0].item()
    print(f"{name}: {gradient:.4g}")
    if name == "libsdca":
        assert math.isclose(gradient, -1 / (1 + math.exp(20)), rel_tol=1e-6)
