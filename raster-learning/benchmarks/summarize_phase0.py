#!/usr/bin/env python3
"""Aggregate Phase 0 JSON outputs (CUDA, OpenGL, PyTorch) and generate a markdown report."""

import json
from pathlib import Path


def load_json(p):
    return json.loads(Path(p).read_text())


def main():
    cuda = load_json("results/phase0/cuda_phase0.json")
    gl = load_json("results/phase0/opengl_phase0.json")
    pt = load_json("results/phase0/pytorch_phase0.json")

    c_recs = cuda["records"]
    g_recs = gl["records"]
    p_recs = pt["records"]

    def find_cuda(sec, kernel, pattern, size, queries, channels=4):
        for r in c_recs:
            if (r["section"] == sec and r["kernel"] == kernel and r["pattern"] == pattern
                    and r["size"] == size and r["queries"] == queries and r["channels"] == channels):
                return r
        return None

    def find_pt(sec, kernel, queries, pattern=None, size=None):
        for r in p_recs:
            if r["section"] == sec and r["kernel"] == kernel and r["queries"] == queries:
                if pattern is not None and r.get("pattern") != pattern:
                    continue
                if size is not None and r.get("size") != size:
                    continue
                return r
        return None

    # Print key tables for verification
    print("=== Point Fetch 2D (C=4, FP32, N=4M) ===")
    for S in [64, 256, 1024, 4096]:
        for pat in ["coherent", "random"]:
            r_g = find_cuda("point_2d", "sw_point_global", pat, S, 4194304)
            r_l = find_cuda("point_2d", "sw_point_ldg", pat, S, 4194304)
            r_a = find_cuda("point_2d", "tex2d_point_array", pat, S, 4194304)
            r_p = find_cuda("point_2d", "tex2d_point_pitch", pat, S, 4194304)
            print(f"  {S:4d}^2 {pat:8s} | global={r_g['median_ms']:.3f}ms  ldg={r_l['median_ms']:.3f}ms  "
                  f"texArr={r_a['median_ms']:.3f}ms ({r_l['median_ms']/r_a['median_ms']:.2f}x)  "
                  f"texPitch={r_p['median_ms']:.3f}ms")

    print("\n=== Small Query Latency (1024x1024 random, C=4, FP32) ===")
    for N in [1024, 16384, 65536, 1048576, 4194304]:
        sw = find_cuda("bilinear_2d", "sw_bilinear_fp32", "random", 1024, N)
        tx = find_cuda("bilinear_2d", "tex2d_bilinear_fp32", "random", 1024, N)
        gs = find_pt("pytorch_grid_sample_2d", "grid_sample_2d_fp32", N, "random", 1024)
        m4 = find_pt("mlp_2d_to_4d", "mlp_4k_h64_d2_triton_fused_fp16", N)
        m16 = find_pt("mlp_2d_to_4d", "mlp_16k_h128_d2_triton_fused_fp16", N)
        print(f"  N={N:7d} | SW={sw['median_ms']:.4f}ms  TEX32={tx['median_ms']:.4f}ms ({sw['median_ms']/tx['median_ms']:.2f}x)  "
              f"grid_sample={gs['median_ms']:.4f}ms  FusedMLP4K={m4['median_ms']:.4f}ms  FusedMLP16K={m16['median_ms']:.4f}ms")

    print("\n=== 2D Bilinear Complete Comparison (N=4M, C=4) ===")
    for S in [64, 256, 1024, 4096]:
        for pat in ["coherent", "random"]:
            sw = find_cuda("bilinear_2d", "sw_bilinear_fp32", pat, S, 4194304)
            arr32 = find_cuda("bilinear_2d", "tex2d_bilinear_fp32", pat, S, 4194304)
            pit32 = find_cuda("bilinear_2d", "tex2d_bilinear_pitch_fp32", pat, S, 4194304)
            arr16 = find_cuda("bilinear_2d", "tex2d_bilinear_unorm16", pat, S, 4194304)
            arr8  = find_cuda("bilinear_2d", "tex2d_bilinear_unorm8", pat, S, 4194304)
            gs32  = find_pt("pytorch_grid_sample_2d", "grid_sample_2d_fp32", 4194304, pat, S)
            print(f"  {S:4d}^2 {pat:8s} | grid_sample={gs32['median_ms']:.3f}ms  SW={sw['median_ms']:.3f}ms  "
                  f"Pitch32={pit32['median_ms']:.3f}ms  Arr32={arr32['median_ms']:.3f}ms ({sw['median_ms']/arr32['median_ms']:.2f}x vs SW, {gs32['median_ms']/arr32['median_ms']:.2f}x vs GS)  "
                  f"Arr16={arr16['median_ms']:.3f}ms  Arr8={arr8['median_ms']:.3f}ms")


if __name__ == "__main__":
    main()
