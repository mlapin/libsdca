"""Every Triton launch sets enable_fp_fusion (triton/common.py FP_FUSION), so no kernel's
arithmetic follows TRITON_DEFAULT_FP_FUSION: Triton 3.9 warns on the first launch that leaves
it unset, and Triton 3.10 turns its default off. A fresh process with an empty Triton cache
compiles every kernel it launches, and a spy on Triton's fp_fusion_enabled records every
compile's request and whether libsdca made it. Each framework must compile at least one
libsdca kernel, every libsdca compile must request fusion as True (FP_FUSION), and no compile
may leave it unset."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

triton = pytest.importorskip("triton")
if not torch.cuda.is_available():
    pytest.skip("CUDA is not available", allow_module_level=True)

pytestmark = pytest.mark.cuda

COMMON = r"""
import warnings
warnings.simplefilter("always")
caught = warnings.catch_warnings(record=True)
log = caught.__enter__()
from triton import knobs
language = type(knobs.language)
enabled = language.fp_fusion_enabled
unset = []
requests = []

def spy(self, requested):
    import os, traceback
    stack = traceback.extract_stack()
    ours = any(f"{os.sep}libsdca{os.sep}" in frame.filename for frame in stack)
    requests.append({"requested": repr(requested), "libsdca": ours})
    if requested is None:
        unset.append("".join(traceback.format_list(stack[-25:])))
    return enabled(self, requested)

language.fp_fusion_enabled = spy
"""

TORCH = (
    COMMON
    + r"""
import torch
import libsdca.torch as L
from libsdca.triton.linear import scale_bfloat

g = torch.Generator(device="cuda").manual_seed(0)
for c in (7, 5000):
    z = 3 * torch.randn(65, c, device="cuda", generator=g)
    y = torch.randint(0, c, (65,), device="cuda", generator=g)
    p = torch.softmax(torch.randn(65, c, device="cuda", generator=g), 1)
    mask = torch.rand(65, c, device="cuda", generator=g) < 0.1
    teacher = z + torch.randn(65, c, device="cuda", generator=g)
    up = torch.rand(65, device="cuda", generator=g)
    for dtype in (torch.float32,) if c == 7 else (torch.float32, torch.bfloat16):
        calls = [
            (L.cross_entropy, y, {"label_smoothing": 0.1}),
            (L.cross_entropy, p, {}),
            (L.topk_cross_entropy, y, {"k": 3}),
            (L.multiclass_hinge_loss, y, {"gamma": 0.5}),
            (L.topk_hinge_loss, y, {"k": 2, "gamma": 1.0}),
            (L.multilabel_cross_entropy, mask, {}),
            (L.multilabel_hinge_loss, mask, {}),
            (L.distillation_loss, teacher.to(dtype), {"temperature": 2.0}),
        ]
        for loss, target, kw in calls:
            x = z.to(dtype).clone().requires_grad_()
            v = loss(x, target, reduction="none", reuse_logits=False, **kw)
            (v * up).sum().backward()
if torch.cuda.get_device_capability() == (8, 0):
    x = torch.randn(8, 8193, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    y = L.log_softmax(x, dim=1)
    assert "WideLogSoftmax" in type(y.grad_fn).__name__
    torch.autograd.grad(y, x, torch.ones_like(y))
gradient = torch.randn(4096, device="cuda", generator=g)
scale_bfloat(gradient, torch.full((), 0.3, device="cuda"))
torch.cuda.synchronize()
"""
)

JAX = (
    COMMON
    + r"""
import jax, jax.numpy as jnp
import libsdca.jax as L

platform = jax.default_backend()

key = jax.random.PRNGKey(0)
for c in (7, 5000):
    k1, k2, k3, key = jax.random.split(key, 4)
    z = 3 * jax.random.normal(k1, (65, c))
    y = jax.random.randint(k2, (65,), 0, c)
    teacher = z + jax.random.normal(k3, (65, c))
    for dtype in (jnp.float32, jnp.bfloat16):
        calls = [
            (L.cross_entropy, y, {"label_smoothing": 0.1}),
            (L.topk_cross_entropy, y, {"k": 3}),
            (L.multiclass_hinge_loss, y, {"gamma": 0.5}),
            (L.distillation_loss, teacher.astype(dtype), {"temperature": 2.0}),
        ]
        for loss, target, kw in calls:
            f = lambda x: loss(x, target, reduction="sum", **kw)
            jax.block_until_ready(jax.value_and_grad(f)(z.astype(dtype)))
"""
)


def _run(script: str, tmp_path: Path) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("TRITON_")}
    env["TRITON_CACHE_DIR"] = str(tmp_path / "triton")
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    tail = r"""
fusion = [str(w.message) for w in log if "FP_FUSION" in str(w.message)]
print(json.dumps({"unset": unset, "requests": requests, "fusion_warnings": fusion,
                  "platform": globals().get("platform", "gpu")}))
"""
    done = subprocess.run(
        [sys.executable, "-c", "import json\n" + script + tail],
        env=env,
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=1200,
    )
    assert done.returncode == 0, done.stderr[-4000:]
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.mark.slow
@pytest.mark.parametrize("framework", ["torch", "jax"])
def test_every_launch_sets_fp_fusion(framework: str, tmp_path: Path):
    if framework == "jax" and importlib.util.find_spec("jax") is None:
        pytest.skip("JAX is not installed")
    knobs = getattr(triton, "knobs", None)
    if not hasattr(type(getattr(knobs, "language", None)), "fp_fusion_enabled"):
        pytest.skip("this Triton resolves FP fusion without knobs.language.fp_fusion_enabled")
    result = _run(TORCH if framework == "torch" else JAX, tmp_path)
    if result["platform"] != "gpu":
        pytest.skip(f"JAX runs on {result['platform']}, not a GPU (jax[cuda] is not installed)")
    assert result["unset"] == [], result["unset"][0]
    ours = [r["requested"] for r in result["requests"] if r["libsdca"]]
    assert ours, f"no libsdca kernel compiled: {result['requests']}"
    assert set(ours) == {"True"}, ours
    assert result["fusion_warnings"] == []
