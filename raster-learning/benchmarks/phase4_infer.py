#!/usr/bin/env python3
"""Phase 4 Inference Benchmark: Triton Fully-Fused Tensor Core MLP & LowRankMLP + cuBLAS Proj (D=16, 64, 128)."""

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import triton
import triton.language as tl


@triton.jit
def _fused_mlp_d_128_128_1(
    x_ptr, out_ptr,
    w1_ptr, b1_ptr,  # [D, 128]
    w2_ptr, b2_ptr,  # [128, 128]
    w3_ptr, b3_val,  # [128]
    N,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_d = tl.arange(0, D)
    offs_h = tl.arange(0, 128)

    x = tl.load(x_ptr + offs_n[:, None] * D + offs_d[None, :], mask=mask_n[:, None], other=0.0).to(tl.float16)
    w1 = tl.load(w1_ptr + offs_d[:, None] * 128 + offs_h[None, :]).to(tl.float16)
    b1 = tl.load(b1_ptr + offs_h).to(tl.float32)
    h1 = tl.maximum(tl.dot(x, w1, out_dtype=tl.float32) + b1[None, :], 0.0).to(tl.float16)

    w2 = tl.load(w2_ptr + offs_h[:, None] * 128 + offs_h[None, :]).to(tl.float16)
    b2 = tl.load(b2_ptr + offs_h).to(tl.float32)
    h2 = tl.maximum(tl.dot(h1, w2, out_dtype=tl.float32) + b2[None, :], 0.0)

    w3 = tl.load(w3_ptr + offs_h).to(tl.float32)
    y = tl.sum(h2 * w3[None, :], axis=1) + b3_val
    tl.store(out_ptr + offs_n, y, mask=mask_n)


@triton.jit
def _fused_lowrank_mlp_d_16_128_128_1(
    x_ptr, out_ptr,
    wp_ptr, bp_ptr,  # [D, 16]
    w1_ptr, b1_ptr,  # [16, 128]
    w2_ptr, b2_ptr,  # [128, 128]
    w3_ptr, b3_val,  # [128]
    N,
    D: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_d = tl.arange(0, D)
    offs_r = tl.arange(0, 16)
    offs_h = tl.arange(0, 128)

    x = tl.load(x_ptr + offs_n[:, None] * D + offs_d[None, :], mask=mask_n[:, None], other=0.0).to(tl.float16)
    wp = tl.load(wp_ptr + offs_d[:, None] * 16 + offs_r[None, :]).to(tl.float16)
    bp = tl.load(bp_ptr + offs_r).to(tl.float32)
    z = (tl.dot(x, wp, out_dtype=tl.float32) + bp[None, :]).to(tl.float16)

    w1 = tl.load(w1_ptr + offs_r[:, None] * 128 + offs_h[None, :]).to(tl.float16)
    b1 = tl.load(b1_ptr + offs_h).to(tl.float32)
    h1 = tl.maximum(tl.dot(z, w1, out_dtype=tl.float32) + b1[None, :], 0.0).to(tl.float16)

    w2 = tl.load(w2_ptr + offs_h[:, None] * 128 + offs_h[None, :]).to(tl.float16)
    b2 = tl.load(b2_ptr + offs_h).to(tl.float32)
    h2 = tl.maximum(tl.dot(h1, w2, out_dtype=tl.float32) + b2[None, :], 0.0)

    w3 = tl.load(w3_ptr + offs_h).to(tl.float32)
    y = tl.sum(h2 * w3[None, :], axis=1) + b3_val
    tl.store(out_ptr + offs_n, y, mask=mask_n)


def bench(fn, warmup=10, trials=35):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ms = []
    for _ in range(trials):
        s = torch.cuda.Event(enable_timing=True)
        e = torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        ms.append(float(s.elapsed_time(e)))
    arr = np.array(ms, dtype=np.float64)
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 95))


def main():
    records = []
    print("=== Phase 4 High-D Inference Baselines (Triton Fused Tensor Core MLP/LowRankMLP & cuBLAS Proj) ===")
    for D in [16, 64, 128]:
        w1 = torch.randn((D, 128), device="cuda", dtype=torch.float16) * 0.1
        b1 = torch.zeros((128,), device="cuda", dtype=torch.float16)
        w2 = torch.randn((128, 128), device="cuda", dtype=torch.float16) * 0.1
        b2 = torch.zeros((128,), device="cuda", dtype=torch.float16)
        w3 = torch.randn((128,), device="cuda", dtype=torch.float32) * 0.1
        wp = torch.randn((D, 16), device="cuda", dtype=torch.float16) * 0.1
        bp = torch.zeros((16,), device="cuda", dtype=torch.float16)
        w1_r = torch.randn((16, 128), device="cuda", dtype=torch.float16) * 0.1

        pt_mlp = nn.Sequential(nn.Linear(D, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 1)).cuda().half().eval()

        for N in [65536, 1048576]:
            x = torch.randn((N, D), device="cuda", dtype=torch.float16)
            out = torch.empty((N,), device="cuda", dtype=torch.float32)
            grid = (triton.cdiv(N, 64),)

            m_tf, p_tf = bench(lambda: _fused_mlp_d_128_128_1[grid](x, out, w1, b1, w2, b2, w3, 0.0, N, D=D, BLOCK_N=64))
            m_lr, p_lr = bench(lambda: _fused_lowrank_mlp_d_16_128_128_1[grid](x, out, wp, bp, w1_r, b1, w2, b2, w3, 0.0, N, D=D, BLOCK_N=64))
            with torch.inference_mode():
                m_pt, p_pt = bench(lambda: pt_mlp(x))

            for name, med, p95 in [
                ("mlp_triton_fused_fp16", m_tf, p_tf),
                ("lowrank16_triton_fused_fp16", m_lr, p_lr),
                ("mlp_gelu_pytorch_fp16", m_pt, p_pt),
            ]:
                records.append({"D": D, "K": 0, "model": name, "queries": N, "median_ms": med, "p95_ms": p95,
                                "gqueries_per_s": (N / (med * 1e-3)) / 1e9})

            # Measure standalone cuBLAS FP16 Tensor Core projection X[N, D] -> [N, 2K]
            for K in [4, 8, 16]:
                proj = nn.Linear(D, 2 * K).cuda().half().eval()
                with torch.inference_mode():
                    mp, pp = bench(lambda: proj(x))
                records.append({"D": D, "K": K, "model": "cublas_fp16_proj_only", "queries": N, "median_ms": mp, "p95_ms": pp,
                                "gqueries_per_s": (N / (mp * 1e-3)) / 1e9})

            if N == 1048576:
                p8 = next(r["median_ms"] for r in records if r["D"] == D and r["K"] == 8 and r["queries"] == N)
                print(f"  D={D:3d} N=1M | TritonMLP={m_tf:.4f}ms ({1.048576/(m_tf*1e-3):.2f} GQ/s) | "
                      f"TritonLowRank16={m_lr:.4f}ms ({1.048576/(m_lr*1e-3):.2f} GQ/s) | "
                      f"PyTorchGELU={m_pt:.4f}ms | cuBLAS_Proj(K=8)={p8:.4f}ms")

    out = Path("results/phase4/pytorch_phase4_infer.json")
    out.write_text(json.dumps({"records": records}, indent=2))
    print(f"\nSaved {out} ({len(records)} records)")


if __name__ == "__main__":
    main()
