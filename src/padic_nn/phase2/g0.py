"""Cluster-only CUDA certification/benchmark; CPU certification is labelled smoke."""

import itertools
import json
from pathlib import Path
import random
import tempfile
import time

import torch

from padic_nn.arithmetic import ModRing
from .artifacts import environment, source_fingerprint
from .backend import ExactBackend, bounds, I32
from .models import Space, forward
from .search import sync


def oracle_affine(x, w, b, q):
    return [[[(sum(int(a)*int(v) for a, v in zip(row, weights))+int(bias)) % q
              for weights, bias in zip(wc, bc)] for row in xc]
            for xc, wc, bc in zip(x, w, b)]


def certify(device="cpu", modes=("safe",), seed=710):
    rng, cases = random.Random(seed), []
    tested = {mode: [] for mode in modes}
    for p, levels in ((2, (2, 4, 6, 8, 10, 31)), (3, (2, 3, 5, 6, 19)), (5, (1, 2, 3, 4, 13))):
        for level in levels:
            ring, q = ModRing(p, level), p**level
            for mode in modes:
                if mode == "triton" and q > 256:
                    continue
                engine = ExactBackend(q, mode)
                for k in (1, 31, 32, 33, 127, 512, 1024, 2209):
                    choices = [0, q-1, q//2, -1, -(q//2)]
                    batch, outputs = (33, 35) if k == 33 else (3, 4)
                    x = [[[rng.choice(choices) if rng.random() < .5 else rng.randrange(-q, q) for _ in range(k)] for _ in range(batch)] for _ in range(2)]
                    w = [[[rng.choice(choices) for _ in range(k)] for _ in range(outputs)] for _ in range(2)]
                    b = [[rng.choice(choices) for _ in range(outputs)] for _ in range(2)]
                    out = engine.public_affine(*(torch.tensor(t, dtype=torch.int64, device=device) for t in (x, w, b)))
                    if out.cpu().tolist() != oracle_affine(x, w, b, q):
                        raise AssertionError(f"bigint mismatch p={p}, L={level}, K={k}, mode={mode}")
                    cases.append({"p": p, "L": level, "K": k, "B": batch, "O": outputs, "C": 2,
                                  "mode": mode, "kind": "signed/random/edge"})
                # INT32 boundary: full-negative centered representatives, and
                # rejection of the very next K before allocation/kernel launch.
                if mode == "triton":
                    k = I32//(q//2)**2
                    bounds(q, k, mode)
                    try:
                        bounds(q, k+1, mode)
                    except OverflowError:
                        pass
                    else:
                        raise AssertionError("overflow guard failed")
                    # For small q the bound would allocate > 100M terms. Test
                    # the guard there, actual boundary dot for q>=125 only.
                    if q >= 125:
                        a = torch.full((1, 1, k), q//2, device=device, dtype=torch.int64)
                        b = torch.full((1, 1), q-1, device=device, dtype=torch.int64)
                        expected = (k*(q//2)**2+q-1) % q
                        if int(engine.public_affine(a, a, b).item()) != expected:
                            raise AssertionError("boundary accumulation mismatch")
                        cases.append({"p": p, "L": level, "K": k, "mode": mode, "kind": "INT32 boundary"})
                for family in ("affine", "scalar", "gated", "polynomial", "digit"):
                    space = Space(family, 2, 4, 2)
                    theta = [[rng.randrange(q) for _ in range(space.count(level))] for _ in range(2)]
                    x = [[rng.randrange(q) for _ in range(2)] for _ in range(5)]
                    out = forward(space, torch.tensor(theta, device=device), torch.tensor(x, device=device), ring, mode)
                    expected = [[space.reference(t, row, ring) for row in x] for t in theta]
                    if out.cpu().tolist() != expected:
                        raise AssertionError(f"{family} composition mismatch q={q} mode={mode}")
                    cases.append({"p": p, "L": level, "mode": mode, "kind": family})
                tested[mode].append(q)
    sync(device)
    return {"schema": 1, "status": "passed", "mismatches": 0, "device_type": torch.device(device).type,
            "claim": "CUDA tested cases + analytic guards" if torch.device(device).type == "cuda" else "CPU smoke only, NOT GPU certification",
            "tested_moduli": tested, "cases": cases, "seed": seed,
            "source_fingerprint": source_fingerprint(), "environment": environment(device)}


def benchmark(config, device):
    if torch.device(device).type != "cuda":
        raise ValueError("G0 performance benchmark is CUDA-only; use certify for CPU smoke")
    rows = []
    for q, batch, width, depth in itertools.product(config["moduli"], config["batches"], config["widths"], config["depths"]):
        p, level = next((p, k) for p in (2, 3, 5) for k in range(1, 32) if p**k == q)
        ring, space = ModRing(p, level), Space("gated", width, width, depth)
        for candidates in config["candidates"]:
            generator = torch.Generator(device=device).manual_seed(710)
            theta = torch.randint(q, (candidates, space.count(level)), device=device, generator=generator)
            x = torch.randint(q, (batch, width), device=device, generator=generator)
            for mode in config["backends"]:
                if mode == "triton" and q > 256:
                    continue
                sync(device)
                started = time.perf_counter()
                forward(space, theta, x, ring, mode)
                sync(device)
                compile_seconds = time.perf_counter()-started
                for _ in range(config["warmup"]):
                    forward(space, theta, x, ring, mode)
                sync(device)
                torch.cuda.reset_peak_memory_stats(device)
                begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                wall = time.perf_counter()
                begin.record()
                for _ in range(config["repeats"]):
                    forward(space, theta, x, ring, mode)
                end.record()
                sync(device)
                seconds = (time.perf_counter()-wall)/config["repeats"]
                stream_seconds = begin.elapsed_time(end)/1000/config["repeats"]
                native_peak_vram = torch.cuda.max_memory_allocated(device)
                # CUDA events include GPU idle gaps due to host scheduling;
                # profiler kernel sum below is the separate device-work metric.
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                         torch.profiler.ProfilerActivity.CUDA]) as profile:
                    forward(space, theta, x, ring, mode)
                    sync(device)
                # Chrome trace kernel events are disjoint device launches;
                # summing operator device_time_total would double-count nested ops.
                with tempfile.TemporaryDirectory(prefix="padic-profile-") as directory:
                    trace = Path(directory)/"trace.json"
                    profile.export_chrome_trace(str(trace))
                    kernel_us = sum(e.get("dur", 0) for e in json.loads(trace.read_text())["traceEvents"]
                                    if e.get("cat") == "kernel" and e.get("ph") == "X")
                try:
                    utilization = torch.cuda.utilization(device)
                    utilization_note = "NVML last sampling window; not per-kernel occupancy"
                except (ImportError, ModuleNotFoundError, RuntimeError, AttributeError) as error:
                    utilization, utilization_note = None, str(error)
                # Matching real forward uses the SAME modular polynomial graph
                # in float32, but is explicitly inexact and only a speed control.
                ftheta, fx = theta.float(), x.float()
                for _ in range(config["warmup"]):
                    forward(space, ftheta, fx, ring, "safe", relaxed=True)
                sync(device)
                fstart = time.perf_counter()
                for _ in range(config["repeats"]):
                    forward(space, ftheta, fx, ring, "safe", relaxed=True)
                sync(device)
                float_seconds = (time.perf_counter()-fstart)/config["repeats"]
                rows.append({"q": q, "batch": batch, "width": width, "depth": depth,
                             "candidates": candidates, "backend": mode, "wall_latency_seconds": seconds,
                             "cuda_stream_seconds": stream_seconds, "profile_kernel_sum_seconds": kernel_us/1e6,
                             "host_and_idle_estimate_seconds": max(0, seconds-kernel_us/1e6),
                             "first_call_including_compile_seconds": compile_seconds,
                             "samples_per_second": batch*candidates/seconds, "candidate_evals_per_second": candidates/seconds,
                             "peak_vram_bytes": native_peak_vram,
                             "utilization_percent": utilization, "utilization_note": utilization_note,
                             "float32_control_seconds": float_seconds,
                             "float32_control_exact": False, "int8_control": "triton INT8 dot is the integer control; modular epilogue included"})
    return rows
