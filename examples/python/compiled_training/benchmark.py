"""Time the compiled training step of train.py: libsdca's cross-entropy against the framework's.

    python benchmark.py all --out results/          # on a CUDA GPU, alone on it
    python benchmark.py time --small --device cpu --rounds 3 --steps 2 --out smoke/

Arms: {torch, jax} x {framework, libsdca} cross-entropy x head {without, with} bias, each the
compiled forward and backward of the whole network (train.py). Modes:

  time     R rounds; in each, every arm runs S steps (the order rotated by one arm per round)
           and its step time is the round's mean. The rounds pair the arms: per framework and
           head, the ratio libsdca / framework is the geometric mean of the per-round ratios,
           with a 95% t interval, a paired t-test and a Wilcoxon signed-rank test of no
           difference, and TOST for equivalence within +-2%. On CUDA, torch.profiler then
           traces 10 steps of each arm (CUPTI records XLA's kernels too): the time per step of
           the matrix products and of the other kernels, and the bandwidth of the other
           kernels if they made the two passes a loss needs over the logits (read them, write
           their gradient), against a measured device copy.
  memory   one arm per fresh process (CUDA): the peak device memory of a step beyond what is
           held between steps (parameters, inputs, and the last step's outputs).
  all      memory, then time.

Writes OUT/time.jsonl (the rounds, then a summary), OUT/profile.jsonl and OUT/memory.jsonl,
and prints the tables of README.md. Needs scipy; JAX arms need libsdca[jax-cuda] and optax.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from train import SHAPES, make_problem, make_step

ARMS = [
    f"{fw}-{loss}-{head}"
    for head in ("nobias", "bias")
    for fw in ("torch", "jax")
    for loss in ("framework", "libsdca")
]
# kernel names of matrix products (cuBLAS, CUTLASS, Triton templates, XLA's dots)
GEMM = re.compile(r"gemm|xmma|cutlass|cublas|nvjet|sm\d\d_|ampere_|tem_fused|_mm_|dot", re.I)


def make(arm: str, shape: tuple[int, ...], device: str) -> tuple[Callable, Callable]:
    """step() -> None and sync() for one arm."""
    fw, loss, head = arm.split("-")
    f, params, sync = make_step(fw, loss, make_problem(shape, head == "bias"), device)
    last: list[Any] = [None]

    def step():
        last[0] = f(params)

    if fw == "torch":
        return step, sync
    return step, lambda: sync(last[0])


def versions(device: str) -> dict:
    found: dict = {"device": device}
    for name in ("torch", "triton", "jax", "jaxlib", "optax", "libsdca", "numpy", "scipy"):
        try:
            found[name] = __import__(name).__version__
        except ImportError:
            found[name] = None
    if device == "cuda":
        import torch

        found["gpu"] = torch.cuda.get_device_name()
    return found


def copy_bandwidth() -> float:
    """Bytes per second of a 512 MiB device-to-device copy (read + write), median of 20."""
    import torch

    a = torch.empty(2**28, dtype=torch.bfloat16, device="cuda")
    b = torch.empty_like(a)
    for _ in range(3):
        b.copy_(a)
    times = []
    for _ in range(20):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        b.copy_(a)
        e.record()
        torch.cuda.synchronize()
        times.append(s.elapsed_time(e) / 1e3)
    return 2 * a.numel() * 2 / statistics.median(times)


def profile(step: Callable, sync: Callable, calls: int = 10) -> dict:
    from torch.profiler import ProfilerActivity
    from torch.profiler import profile as trace

    sync()
    with trace(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        for _ in range(calls):
            step()
        sync()
    kernels: dict[str, list[float]] = {}
    for e in prof.events() or []:
        if str(e.device_type).endswith("CUDA") and not e.name.lower().startswith(
            ("memcpy", "memset")
        ):
            kernels.setdefault(e.name, []).append(e.time_range.elapsed_us())
    rows = sorted(
        ((sum(t) / calls, len(t) / calls, name) for name, t in kernels.items()), reverse=True
    )
    gemm = sum(us for us, _, name in rows if GEMM.search(name))
    other = sum(us for us, _, name in rows if not GEMM.search(name))
    return {
        "gemm_us": gemm,
        "other_us": other,
        "kernels_per_step": sum(c for _, c, _ in rows),
        "top": [
            {"us": round(us, 2), "per_step": c, "gemm": bool(GEMM.search(n)), "name": n[:160]}
            for us, c, n in rows[:25]
        ],
    }


def paired(lib: list[float], base: list[float], margin: float = 0.02) -> dict:
    """libsdca / framework over paired rounds: geometric-mean ratio, 95% interval, t-test,
    Wilcoxon, and TOST (two one-sided t-tests) for a ratio within 1 +- margin."""
    from scipy import stats

    d = np.log(np.asarray(lib)) - np.log(np.asarray(base))
    k, mean, se = len(d), float(d.mean()), float(d.std(ddof=1) / math.sqrt(len(d)))
    t95 = stats.t.ppf(0.975, k - 1)
    lo, hi = math.log(1 - margin), math.log(1 + margin)
    p_lower = stats.t.sf((mean - lo) / se, k - 1)  # H0: ratio <= 1 - margin
    p_upper = stats.t.cdf((mean - hi) / se, k - 1)  # H0: ratio >= 1 + margin
    ttest: Any = stats.ttest_1samp(d, 0)
    wilcoxon: Any = stats.wilcoxon(d)
    return {
        "rounds": k,
        "ratio": math.exp(mean),
        "ratio_ci95": [math.exp(mean - t95 * se), math.exp(mean + t95 * se)],
        "p_ttest": float(ttest.pvalue),
        "p_wilcoxon": float(wilcoxon.pvalue),
        "tost_margin": margin,
        "p_tost": float(max(p_lower, p_upper)),
        "median_ms_lib": 1e3 * statistics.median(lib),
        "median_ms_base": 1e3 * statistics.median(base),
    }


def mode_time(
    out: Path, shape: tuple[int, ...], device: str, rounds: int, steps: int, frameworks: list[str]
) -> None:
    arms_used = [a for a in ARMS if a.split("-")[0] in frameworks]
    arms = {a: make(a, shape, device) for a in arms_used}
    for step, sync in arms.values():  # compile and warm up
        for _ in range(5):
            step()
        sync()
    times: dict[str, list[float]] = {a: [] for a in arms_used}
    summary: dict[str, Any] = dict(versions(device), rounds=rounds, steps=steps, shape=list(shape))
    with open(out / "time.jsonl", "w") as f:
        for r in range(rounds):
            shift = r % len(arms_used)
            for a in arms_used[shift:] + arms_used[:shift]:
                step, sync = arms[a]
                sync()
                t = time.perf_counter()
                for _ in range(steps):
                    step()
                sync()
                times[a].append((time.perf_counter() - t) / steps)
                f.write(json.dumps({"round": r, "arm": a, "step_s": times[a][-1]}) + "\n")
        if device == "cuda":
            summary["copy_bytes_per_s"] = copy_bandwidth()
        for head in ("nobias", "bias"):
            for fw in frameworks:
                lib, base = times[f"{fw}-libsdca-{head}"], times[f"{fw}-framework-{head}"]
                summary[f"{fw}-{head}"] = paired(lib, base) if rounds > 2 else {}
        f.write(json.dumps({"summary": summary}) + "\n")
    print(
        "\n| Framework, head | Framework CE, ms | libsdca, ms | libsdca / framework (95% CI) |"
        " t-test p | Wilcoxon p | TOST ±2% p |"
    )
    print("| --- | ---: | ---: | --- | ---: | ---: | ---: |")
    for head in ("nobias", "bias"):
        for fw in frameworks:
            s = summary[f"{fw}-{head}"]
            if not s:
                continue
            lo, hi = s["ratio_ci95"]
            print(
                f"| {fw}, {head} | {s['median_ms_base']:.3f} | {s['median_ms_lib']:.3f} | "
                f"{s['ratio']:.3f} ({lo:.3f}–{hi:.3f}) | {s['p_ttest']:.0e} | "
                f"{s['p_wilcoxon']:.0e} | {s['p_tost']:.3f} |"
            )
    if device != "cuda":
        return
    n, _, _, v = shape
    two_passes = 2 * n * v * 2  # read the bfloat16 logits, write their gradient
    bandwidth = summary["copy_bytes_per_s"]
    print(f"\ncopy bandwidth {bandwidth / 1e9:.0f} GB/s")
    with open(out / "profile.jsonl", "w") as f:
        for a in arms_used:
            prof = profile(*arms[a])
            prof["loss_bandwidth_bytes_per_s"] = two_passes / (prof["other_us"] * 1e-6)
            prof["fraction_of_copy"] = prof["loss_bandwidth_bytes_per_s"] / bandwidth
            f.write(json.dumps(dict(arm=a, **prof)) + "\n")
            print(
                f"{a:24s} step {1e3 * statistics.median(times[a]):.3f} ms, "
                f"matrix products {prof['gemm_us']:.0f} us, other kernels "
                f"{prof['other_us']:.0f} us ({prof['fraction_of_copy']:.2f} of the copy "
                f"bandwidth for two passes), {prof['kernels_per_step']:.0f} kernels"
            )


def mode_memory(out: Path, arm: str, shape: tuple[int, ...]) -> None:
    step, sync = make(arm, shape, "cuda")
    if arm.startswith("torch"):
        import torch

        step()
        sync()
        resident = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        for _ in range(3):
            step()
        sync()
        peak = torch.cuda.max_memory_allocated()
    else:
        import jax

        dev = jax.devices()[0]
        step()
        sync()
        resident = dev.memory_stats()["bytes_in_use"]
        for _ in range(3):
            step()
        sync()
        peak = dev.memory_stats()["peak_bytes_in_use"]
    n, _, _, v = shape
    rec = {
        "arm": arm,
        "resident_bytes": resident,
        "peak_bytes": peak,
        "transient_bytes": peak - resident,
        "logits_bytes": n * v * 2,
    }
    with open(out / "memory.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"{arm:24s} {rec['transient_bytes'] / 1e6:6.0f} MB beyond parameters and inputs")


def main() -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    ap.add_argument("mode", choices=["time", "memory", "all"])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--arm", choices=ARMS, help="memory: the arm of this process")
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--framework", nargs="+", choices=["torch", "jax"], default=["torch", "jax"])
    ap.add_argument("--small", action="store_true", help="the small problem of train.py")
    ap.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    a = ap.parse_args()
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    shape = SHAPES["small" if a.small else "benchmark"]
    a.out.mkdir(parents=True, exist_ok=True)
    if a.mode == "memory":
        return mode_memory(a.out, a.arm, shape)
    if a.mode == "all":
        (a.out / "memory.jsonl").unlink(missing_ok=True)
        for arm in ARMS:
            if arm.split("-")[0] in a.framework:
                cmd = [sys.executable, __file__, "memory", "--arm", arm, "--out", str(a.out)]
                subprocess.run(cmd + (["--small"] if a.small else []), check=True)
    mode_time(a.out, shape, a.device, a.rounds, a.steps, a.framework)


if __name__ == "__main__":
    main()
