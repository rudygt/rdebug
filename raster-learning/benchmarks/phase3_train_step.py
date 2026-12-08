#!/usr/bin/env python3
"""Phase 3 PyTorch Training-Step Baseline (Fwd + MSE Loss + Bwd + Adam) @ bs = 2K, 16K, 64K, 256K."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from raster_learning.fields import build_model


def bench_step(fn, warmup=8, trials=30):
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
    }


def main():
    batches = [2048, 16384, 65536, 262144]
    max_b = max(batches)
    x_all = torch.rand((max_b, 2), device="cuda", dtype=torch.float32)
    y_all = torch.rand((max_b, 1), device="cuda", dtype=torch.float32)

    specs = [
        ("tex_rgba_64",  "pytorch_fp32", False),
        ("tex_multires", "pytorch_fp32", False),
        ("mlp_relu_16k", "pytorch_fp32", False),
        ("mlp_relu_16k", "pytorch_bf16_amp", True),
        ("siren_16k",    "pytorch_fp32", False),
        ("siren_16k",    "pytorch_bf16_amp", True),
    ]

    records = []
    print("=== Phase 3 PyTorch Full Training Step Benchmark (Fwd + Bwd + Adam) ===")
    for mname, backend, use_amp in specs:
        m = build_model(mname, seed=0).cuda().train()
        opt = torch.optim.Adam(m.parameters(), lr=1e-2)
        for B in batches:
            bx = x_all[:B]
            by = y_all[:B]

            def step_fn():
                opt.zero_grad(set_to_none=True)
                if use_amp:
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        pred = m(bx)
                        loss = torch.mean((pred - by) ** 2)
                else:
                    pred = m(bx)
                    loss = torch.mean((pred - by) ** 2)
                loss.backward()
                opt.step()

            st = bench_step(step_fn)
            records.append({"model": mname, "backend": backend, "batch": B, **st})
            print(f"  {mname:14s} {backend:16s} B={B:6d} | med={st['median_ms']:.4f}ms  p95={st['p95_ms']:.4f}ms")

    out = Path("results/phase3/pytorch_train_step.json")
    out.write_text(json.dumps({"records": records}, indent=2))
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
