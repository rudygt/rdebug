#!/usr/bin/env python3
"""Phase 0 PyTorch / Tensor Core / grid_sample Baseline Microbenchmark.

Measures:
  1. Small MLPs matching R^2 -> R^4 texture field I/O signature at ~4K, ~16K, ~64K params
     across FP32 (IEEE), TF32, FP16, and torch.compile(FP16) Tensor Core baselines.
  2. Single dense GEMM layers (64->64, 128->128, 256->256) in FP32, TF32, FP16.
  3. PyTorch F.grid_sample (bilinear, align_corners=True, border) across
     sizes 64^2..4096^2, queries 2^10..2^22, coherent vs random, FP32 & FP16.
"""

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl


@triton.jit
def _fused_mlp_2_64_64_4_kernel(
    x_ptr, out_ptr,
    w1_ptr, b1_ptr,   # w1: [2, 64], b1: [64]
    w2_ptr, b2_ptr,   # w2: [64, 64], b2: [64]
    w3_ptr, b3_ptr,   # w3: [64, 16] (padded from 4 for tl.dot), b3: [16]
    N,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_h = tl.arange(0, 64)

    # Load [BLOCK_N, 2] inputs
    x0 = tl.load(x_ptr + offs_n * 2 + 0, mask=mask_n, other=0.0).to(tl.float16)
    x1 = tl.load(x_ptr + offs_n * 2 + 1, mask=mask_n, other=0.0).to(tl.float16)

    # Layer 1: [BLOCK_N, 2] @ [2, 64] + b1 -> ReLU (pure registers, no HBM write)
    w1_0 = tl.load(w1_ptr + offs_h).to(tl.float16)
    w1_1 = tl.load(w1_ptr + 64 + offs_h).to(tl.float16)
    b1 = tl.load(b1_ptr + offs_h).to(tl.float16)
    h1 = x0[:, None] * w1_0[None, :] + x1[:, None] * w1_1[None, :] + b1[None, :]
    h1 = tl.maximum(h1, 0.0).to(tl.float16)

    # Layer 2: [BLOCK_N, 64] @ [64, 64] + b2 -> ReLU (Tensor Cores via tl.dot!)
    w2 = tl.load(w2_ptr + offs_h[:, None] * 64 + offs_h[None, :]).to(tl.float16)
    b2 = tl.load(b2_ptr + offs_h).to(tl.float16)
    h2 = tl.dot(h1, w2, out_dtype=tl.float32) + b2[None, :].to(tl.float32)
    h2 = tl.maximum(h2, 0.0).to(tl.float16)

    # Layer 3: [BLOCK_N, 64] @ [64, 16] + b3 -> store first 4 channels
    offs_o = tl.arange(0, 16)
    w3 = tl.load(w3_ptr + offs_h[:, None] * 16 + offs_o[None, :]).to(tl.float16)
    b3 = tl.load(b3_ptr + offs_o).to(tl.float32)
    y = tl.dot(h2, w3, out_dtype=tl.float32) + b3[None, :]
    # Store [BLOCK_N, 4]
    y_fp16 = y.to(tl.float16)
    offs_4 = tl.arange(0, 16)
    mask_o = mask_n[:, None] & (offs_4[None, :] < 4)
    tl.store(out_ptr + offs_n[:, None] * 4 + offs_4[None, :], y_fp16, mask=mask_o)


@triton.jit
def _fused_mlp_2_128_128_4_kernel(
    x_ptr, out_ptr,
    w1_ptr, b1_ptr,   # [2, 128]
    w2_ptr, b2_ptr,   # [128, 128]
    w3_ptr, b3_ptr,   # [128, 16]
    N,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_h = tl.arange(0, 128)

    x0 = tl.load(x_ptr + offs_n * 2 + 0, mask=mask_n, other=0.0).to(tl.float16)
    x1 = tl.load(x_ptr + offs_n * 2 + 1, mask=mask_n, other=0.0).to(tl.float16)

    w1_0 = tl.load(w1_ptr + offs_h).to(tl.float16)
    w1_1 = tl.load(w1_ptr + 128 + offs_h).to(tl.float16)
    b1 = tl.load(b1_ptr + offs_h).to(tl.float16)
    h1 = x0[:, None] * w1_0[None, :] + x1[:, None] * w1_1[None, :] + b1[None, :]
    h1 = tl.maximum(h1, 0.0).to(tl.float16)

    w2 = tl.load(w2_ptr + offs_h[:, None] * 128 + offs_h[None, :]).to(tl.float16)
    b2 = tl.load(b2_ptr + offs_h).to(tl.float16)
    h2 = tl.dot(h1, w2, out_dtype=tl.float32) + b2[None, :].to(tl.float32)
    h2 = tl.maximum(h2, 0.0).to(tl.float16)

    offs_o = tl.arange(0, 16)
    w3 = tl.load(w3_ptr + offs_h[:, None] * 16 + offs_o[None, :]).to(tl.float16)
    b3 = tl.load(b3_ptr + offs_o).to(tl.float32)
    y = (tl.dot(h2, w3, out_dtype=tl.float32) + b3[None, :]).to(tl.float16)
    mask_o = mask_n[:, None] & (offs_o[None, :] < 4)
    tl.store(out_ptr + offs_n[:, None] * 4 + offs_o[None, :], y, mask=mask_o)


def bench_cuda(fn, warmup=8, trials=30):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()

    gpu_ms = []
    wall_ms = []
    for _ in range(trials):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        t0 = time.perf_counter()
        ev0.record()
        fn()
        ev1.record()
        ev1.synchronize()
        t1 = time.perf_counter()
        gpu_ms.append(float(ev0.elapsed_time(ev1)))
        wall_ms.append((t1 - t0) * 1000.0)

    arr = np.array(gpu_ms, dtype=np.float64)
    warr = np.array(wall_ms, dtype=np.float64)
    return {
        "median_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(arr.min()),
        "std_ms": float(arr.std(ddof=1)),
        "wall_median_ms": float(np.percentile(warr, 50)),
    }


def make_coords_2d(n: int, random_pattern: bool, seed: int = 123) -> torch.Tensor:
    if random_pattern:
        g = torch.Generator(device="cuda").manual_seed(seed)
        return torch.rand((n, 2), generator=g, dtype=torch.float32, device="cuda")
    # Coherent 2D Morton-like / tiled scan in [0, 1]^2
    idx = np.arange(n, dtype=np.uint32)
    def compact1by1(x):
        x = x & 0x55555555
        x = (x ^ (x >> 1)) & 0x33333333
        x = (x ^ (x >> 2)) & 0x0F0F0F0F
        x = (x ^ (x >> 4)) & 0x00FF00FF
        x = (x ^ (x >> 8)) & 0x0000FFFF
        return x
    side = int(math.ceil(math.sqrt(n)))
    p2 = 1
    while p2 < side:
        p2 <<= 1
    inv = 1.0 / max(1, p2 - 1)
    mx = np.clip((compact1by1(idx).astype(np.float32) + 0.37) * inv, 0.0, 1.0)
    my = np.clip((compact1by1(idx >> 1).astype(np.float32) + 0.61) * inv, 0.0, 1.0)
    coords = np.stack([mx, my], axis=-1)
    return torch.from_numpy(coords).to(device="cuda", dtype=torch.float32)


class SmallMLP(nn.Module):
    def __init__(self, in_dim: int, hidden: int, depth: int, out_dim: int):
        super().__init__()
        layers = [nn.Linear(in_dim, hidden), nn.ReLU(inplace=True)]
        for _ in range(depth - 1):
            layers += [nn.Linear(hidden, hidden), nn.ReLU(inplace=True)]
        layers.append(nn.Linear(hidden, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def main():
    out_path = Path(sys.argv[1] if len(sys.argv) > 1 else "results/phase0/pytorch_phase0.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    device_name = torch.cuda.get_device_name(0)
    props = torch.cuda.get_device_properties(0)
    print("=== Phase 0 PyTorch / Tensor Core / grid_sample Baseline ===")
    print(f"PyTorch {torch.__version__} | CUDA {torch.version.cuda} | {device_name}\n")

    records = []
    query_counts = [1024, 16384, 65536, 1048576, 4194304]

    # ------------------------------------------------------------------
    # 1. Small MLPs (R^2 -> R^4, matching 2D float4 texture field I/O)
    # ------------------------------------------------------------------
    print("--- [1] Small MLPs (R^2 -> R^4) ---")
    mlp_specs = [
        ("mlp_4k_h64_d2",   2,  64, 2, 4),   # 4,548 params
        ("mlp_16k_h128_d2", 2, 128, 2, 4),   # 17,284 params
        ("mlp_64k_h256_d2", 2, 256, 2, 4),   # 67,332 params
    ]
    modes = [
        ("fp32", torch.float32, False, False),
        ("tf32", torch.float32, True,  False),
        ("fp16", torch.float16, True,  False),
        ("fp16_compiled", torch.float16, True, True),
    ]

    for mname, in_d, h, d, out_d in mlp_specs:
        base_model = SmallMLP(in_d, h, d, out_d).cuda().eval()
        nparams = sum(p.numel() for p in base_model.parameters())
        for mode_name, dtype, allow_tf32, use_compile in modes:
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32
            torch.backends.cudnn.allow_tf32 = allow_tf32
            model = SmallMLP(in_d, h, d, out_d).cuda().to(dtype).eval()
            if use_compile:
                try:
                    model = torch.compile(model, mode="default")
                except Exception as e:
                    print(f"  [warn] torch.compile failed for {mname}: {e}")
                    continue

            for N in query_counts:
                x = torch.rand((N, in_d), device="cuda", dtype=dtype)
                with torch.inference_mode():
                    # Extra warmup for torch.compile autotune
                    st = bench_cuda(lambda: model(x), warmup=10 if use_compile else 6, trials=25)
                gq = (N / (st["median_ms"] * 1e-3)) / 1e9
                records.append({
                    "section": "mlp_2d_to_4d",
                    "kernel": f"{mname}_{mode_name}",
                    "model": mname,
                    "format": mode_name,
                    "params": nparams,
                    "queries": N,
                    **st,
                    "gqueries_per_s": gq,
                })
                if N in (65536, 1048576, 4194304):
                    print(f"  {mname:16s} ({nparams:6d}p) {mode_name:13s} N={N:7d} | "
                          f"med={st['median_ms']:.4f}ms  p95={st['p95_ms']:.4f}ms  ({gq:.2f} GQ/s)")
            del model
            torch.cuda.empty_cache()
        del base_model
    print()

    print("--- [1b] Triton Fully-Fused Tensor Core MLPs (R^2 -> R^4, FP16 SRAM-resident) ---")
    for name, H, kernel, block_n in [
        ("mlp_4k_h64_d2",   64,  _fused_mlp_2_64_64_4_kernel,   128),
        ("mlp_16k_h128_d2", 128, _fused_mlp_2_128_128_4_kernel,  64),
    ]:
        nparams = 2 * H + H + H * H + H + H * 4 + 4
        w1 = torch.randn((2, H), device="cuda", dtype=torch.float16) * 0.1
        b1 = torch.zeros((H,), device="cuda", dtype=torch.float16)
        w2 = torch.randn((H, H), device="cuda", dtype=torch.float16) * 0.1
        b2 = torch.zeros((H,), device="cuda", dtype=torch.float16)
        w3 = torch.randn((H, 16), device="cuda", dtype=torch.float16) * 0.1
        b3 = torch.zeros((16,), device="cuda", dtype=torch.float16)
        for N in query_counts:
            x = torch.rand((N, 2), device="cuda", dtype=torch.float16)
            out = torch.empty((N, 4), device="cuda", dtype=torch.float16)
            grid = (triton.cdiv(N, block_n),)
            st = bench_cuda(
                lambda: kernel[grid](x, out, w1, b1, w2, b2, w3, b3, N, BLOCK_N=block_n),
                warmup=10, trials=30,
            )
            gq = (N / (st["median_ms"] * 1e-3)) / 1e9
            records.append({
                "section": "mlp_2d_to_4d",
                "kernel": f"{name}_triton_fused_fp16",
                "model": name,
                "format": "triton_fused_fp16",
                "params": nparams,
                "queries": N,
                **st,
                "gqueries_per_s": gq,
            })
            if N in (65536, 1048576, 4194304):
                print(f"  {name:16s} ({nparams:6d}p) triton_fused  N={N:7d} | "
                      f"med={st['median_ms']:.4f}ms  p95={st['p95_ms']:.4f}ms  ({gq:.2f} GQ/s)")
    print()

    # ------------------------------------------------------------------
    # 2. Single Dense Layer GEMM (H -> H) for Tensor Core ceiling context
    # ------------------------------------------------------------------
    print("--- [2] Single Dense Layer (Linear H->H) ---")
    for H in [64, 128, 256]:
        for mode_name, dtype, allow_tf32 in [
            ("fp32", torch.float32, False),
            ("tf32", torch.float32, True),
            ("fp16", torch.float16, True),
        ]:
            torch.backends.cuda.matmul.allow_tf32 = allow_tf32
            layer = nn.Linear(H, H).cuda().to(dtype).eval()
            for N in [65536, 1048576]:
                x = torch.rand((N, H), device="cuda", dtype=dtype)
                with torch.inference_mode():
                    st = bench_cuda(lambda: layer(x), warmup=6, trials=25)
                flops = 2.0 * N * H * H
                tflops = flops / (st["median_ms"] * 1e-3) / 1e12
                gq = (N / (st["median_ms"] * 1e-3)) / 1e9
                records.append({
                    "section": "dense_linear",
                    "kernel": f"linear_{H}x{H}_{mode_name}",
                    "format": mode_name,
                    "hidden": H,
                    "params": H * H + H,
                    "queries": N,
                    **st,
                    "gqueries_per_s": gq,
                    "tflops": tflops,
                })
                if N == 1048576:
                    print(f"  Linear({H:3d}->{H:3d}) {mode_name:4s} N=1M | "
                          f"med={st['median_ms']:.4f}ms  ({gq:.2f} GQ/s, {tflops:.2f} TFLOP/s)")
            del layer
    print()

    # ------------------------------------------------------------------
    # 3. PyTorch F.grid_sample (2D bilinear, C=4, align_corners=True)
    # ------------------------------------------------------------------
    print("--- [3] PyTorch F.grid_sample (2D bilinear, C=4) ---")
    q_coh_max = make_coords_2d(max(query_counts), random_pattern=False)
    q_rnd_max = make_coords_2d(max(query_counts), random_pattern=True)

    for S in [64, 256, 1024, 4096]:
        for fmt_name, dtype in [("fp32", torch.float32), ("fp16", torch.float16)]:
            tex = torch.rand((1, 4, S, S), device="cuda", dtype=dtype)
            for pname, q_all in [("coherent", q_coh_max), ("random", q_rnd_max)]:
                for N in query_counts:
                    # Pre-normalize to [-1, 1] and reshape [1, N, 1, 2] to isolate grid_sample itself
                    uv = (2.0 * q_all[:N] - 1.0).to(dtype).reshape(1, N, 1, 2).contiguous()
                    with torch.inference_mode():
                        st = bench_cuda(
                            lambda: F.grid_sample(tex, uv, mode="bilinear",
                                                  padding_mode="border", align_corners=True),
                            warmup=6, trials=25,
                        )
                    gq = (N / (st["median_ms"] * 1e-3)) / 1e9
                    records.append({
                        "section": "pytorch_grid_sample_2d",
                        "kernel": f"grid_sample_2d_{fmt_name}",
                        "pattern": pname,
                        "format": fmt_name,
                        "size": S,
                        "channels": 4,
                        "queries": N,
                        **st,
                        "gqueries_per_s": gq,
                    })
                    if N in (1048576, 4194304):
                        print(f"  grid_sample {S:4d}x{S:4d} {fmt_name} {pname:8s} N={N:7d} | "
                              f"med={st['median_ms']:.4f}ms  ({gq:.2f} GQ/s)")
            del tex
            torch.cuda.empty_cache()

    payload = {
        "environment": {
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "device_name": device_name,
            "sm_count": props.multi_processor_count,
            "total_memory_bytes": props.total_memory,
        },
        "records": records,
    }
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved JSON results to {out_path} ({len(records)} records)")


if __name__ == "__main__":
    main()
