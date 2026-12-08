#!/usr/bin/env python3
"""Phase 1 (§11) Inference Latency Benchmark for all 7 trained models (PyTorch + Triton fused).

Benchmarks N in {1024, 65536, 1048576} (coherent Morton and random) for:
  - All 7 models in PyTorch FP32 (eager)
  - MLP/SIREN/Fourier also in PyTorch FP16
  - Triton fully-fused SRAM-resident FP16 Tensor Core kernels for MLPReLU(128) and SIREN(128)
"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch
import triton
import triton.language as tl

from raster_learning.fields import build_model


@triton.jit
def _fused_mlp128_kernel(
    x_ptr, out_ptr,
    w1_ptr, b1_ptr,   # [2, 128]
    w2_ptr, b2_ptr,   # [128, 128]
    w3_ptr, b3_val,   # [128]
    N,
    IS_SIREN: tl.constexpr,
    OMEGA0: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_h = tl.arange(0, 128)

    # Normalize [0, 1] -> [-1, 1] matching MLPReLU / SIREN forward()
    x0 = (2.0 * tl.load(x_ptr + offs_n * 2 + 0, mask=mask_n, other=0.0) - 1.0).to(tl.float16)
    x1 = (2.0 * tl.load(x_ptr + offs_n * 2 + 1, mask=mask_n, other=0.0) - 1.0).to(tl.float16)

    w1_0 = tl.load(w1_ptr + offs_h).to(tl.float16)
    w1_1 = tl.load(w1_ptr + 128 + offs_h).to(tl.float16)
    b1 = tl.load(b1_ptr + offs_h).to(tl.float16)
    z1 = x0[:, None] * w1_0[None, :] + x1[:, None] * w1_1[None, :] + b1[None, :]
    if IS_SIREN:
        h1 = tl.sin(z1.to(tl.float32) * OMEGA0).to(tl.float16)
    else:
        h1 = tl.maximum(z1, 0.0).to(tl.float16)

    w2 = tl.load(w2_ptr + offs_h[:, None] * 128 + offs_h[None, :]).to(tl.float16)
    b2 = tl.load(b2_ptr + offs_h).to(tl.float32)
    z2 = tl.dot(h1, w2, out_dtype=tl.float32) + b2[None, :]
    if IS_SIREN:
        h2 = tl.sin(z2 * OMEGA0)
    else:
        h2 = tl.maximum(z2, 0.0)

    w3 = tl.load(w3_ptr + offs_h).to(tl.float32)
    y = tl.sum(h2 * w3[None, :], axis=1) + b3_val
    tl.store(out_ptr + offs_n, y, mask=mask_n)


def bench_gpu(fn, warmup=8, trials=40):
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
    return {
        "median_ms": float(np.percentile(arr, 50)),
        "p95_ms": float(np.percentile(arr, 95)),
        "min_ms": float(arr.min()),
    }


def gen_queries(n: int, random_pat: bool) -> torch.Tensor:
    if random_pat:
        g = torch.Generator(device="cuda").manual_seed(800)
        return torch.rand((n, 2), generator=g, dtype=torch.float32, device="cuda")
    idx = np.arange(n, dtype=np.uint32)
    def c1(x):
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
    mx = np.clip((c1(idx).astype(np.float32) + 0.37) * inv, 0.0, 1.0)
    my = np.clip((c1(idx >> 1).astype(np.float32) + 0.61) * inv, 0.0, 1.0)
    return torch.from_numpy(np.stack([mx, my], axis=-1)).cuda()


def main():
    ckpt_dir = Path("results/phase1/exports/S1")
    out_json = Path("results/phase1/pytorch_phase1_infer.json")

    models = [
        "tex_scalar_128",
        "tex_rgba_64",
        "tex_multires",
        "mesh_reg_128",
        "mlp_relu_16k",
        "mlp_fourier_16k",
        "siren_16k",
    ]
    ns = [1024, 65536, 1048576]
    q_coh_max = gen_queries(max(ns), False)
    q_rnd_max = gen_queries(max(ns), True)

    records = []
    print("=== Phase 1 PyTorch & Triton-Fused Inference Latency (N=1K, 64K, 1M) ===")

    for mname in models:
        m = build_model(mname, seed=0).cuda().eval()
        sd = torch.load(ckpt_dir / f"{mname}_seed0.pt", map_location="cuda", weights_only=True)
        m.load_state_dict(sd)

        for pname, q_all in [("coherent", q_coh_max), ("random", q_rnd_max)]:
            for N in ns:
                q = q_all[:N].contiguous()
                with torch.inference_mode():
                    st = bench_gpu(lambda: m(q))
                gq = (N / (st["median_ms"] * 1e-3)) / 1e9
                records.append({
                    "model": mname, "backend": "pytorch_fp32", "pattern": pname,
                    "queries": N, **st, "gqueries_per_s": gq,
                })
                if N == 1048576 and pname == "random":
                    print(f"  {mname:16s} pytorch_fp32     random   N=1M | med={st['median_ms']:.4f}ms ({gq:.2f} GQ/s)")

        # FP16 PyTorch for neural baselines
        if mname in ("mlp_relu_16k", "mlp_fourier_16k", "siren_16k"):
            m16 = build_model(mname, seed=0).cuda().half().eval()
            m16.load_state_dict({k: v.half() for k, v in sd.items()})
            for pname, q_all in [("coherent", q_coh_max), ("random", q_rnd_max)]:
                for N in ns:
                    q = q_all[:N].half().contiguous()
                    with torch.inference_mode():
                        st = bench_gpu(lambda: m16(q))
                    gq = (N / (st["median_ms"] * 1e-3)) / 1e9
                    records.append({
                        "model": mname, "backend": "pytorch_fp16", "pattern": pname,
                        "queries": N, **st, "gqueries_per_s": gq,
                    })
                    if N == 1048576 and pname == "random":
                        print(f"  {mname:16s} pytorch_fp16     random   N=1M | med={st['median_ms']:.4f}ms ({gq:.2f} GQ/s)")

        # Triton fully-fused FP16 Tensor Core kernel for MLPReLU(128) and SIREN(128)
        if mname in ("mlp_relu_16k", "siren_16k"):
            is_siren = (mname == "siren_16k")
            if is_siren:
                w1 = m.net[0].linear.weight.detach().T.contiguous().half()
                b1 = m.net[0].linear.bias.detach().contiguous().half()
                w2 = m.net[1].linear.weight.detach().T.contiguous().half()
                b2 = m.net[1].linear.bias.detach().contiguous().half()
                w3 = m.net[2].weight.detach().reshape(-1).contiguous().float()
                b3 = float(m.net[2].bias.detach().item())
            else:
                w1 = m.net[0].weight.detach().T.contiguous().half()
                b1 = m.net[0].bias.detach().contiguous().half()
                w2 = m.net[2].weight.detach().T.contiguous().half()
                b2 = m.net[2].bias.detach().contiguous().half()
                w3 = m.net[4].weight.detach().reshape(-1).contiguous().float()
                b3 = float(m.net[4].bias.detach().item())

            # Quick accuracy check of fused FP16 kernel vs PyTorch FP32 on 8192 pts
            out_chk = torch.empty((8192,), device="cuda", dtype=torch.float32)
            _fused_mlp128_kernel[(triton.cdiv(8192, 64),)](
                q_rnd_max[:8192].contiguous(), out_chk, w1, b1, w2, b2, w3, b3,
                8192, IS_SIREN=is_siren, OMEGA0=15.0, BLOCK_N=64,
            )
            with torch.inference_mode():
                ref_chk = m(q_rnd_max[:8192]).squeeze(-1)
            chk_rms = float(torch.sqrt(torch.mean((out_chk - ref_chk) ** 2)).item())

            for pname, q_all in [("coherent", q_coh_max), ("random", q_rnd_max)]:
                for N in ns:
                    q = q_all[:N].contiguous()
                    out_buf = torch.empty((N,), device="cuda", dtype=torch.float32)
                    grid = (triton.cdiv(N, 64),)
                    st = bench_gpu(
                        lambda: _fused_mlp128_kernel[grid](
                            q, out_buf, w1, b1, w2, b2, w3, b3,
                            N, IS_SIREN=is_siren, OMEGA0=15.0, BLOCK_N=64,
                        ),
                        warmup=10, trials=40,
                    )
                    gq = (N / (st["median_ms"] * 1e-3)) / 1e9
                    records.append({
                        "model": mname, "backend": "triton_fused_fp16", "pattern": pname,
                        "queries": N, **st, "gqueries_per_s": gq, "fp16_ref_rms": chk_rms,
                    })
                    if N == 1048576 and pname == "random":
                        print(f"  {mname:16s} triton_fused16   random   N=1M | med={st['median_ms']:.4f}ms ({gq:.2f} GQ/s, rms_vs_fp32={chk_rms:.2e})")

    out_json.write_text(json.dumps({"records": records}, indent=2))
    print(f"\nSaved {out_json} ({len(records)} records)")


if __name__ == "__main__":
    main()
