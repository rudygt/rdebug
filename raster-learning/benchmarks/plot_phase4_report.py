#!/usr/bin/env python3
"""Generate Phase 4 Summary SVG (Accuracy + High-D Latency Breakdown) & Markdown Report."""

import json
from pathlib import Path
from statistics import mean, stdev


def load(p):
    return json.loads(Path(p).read_text())


def make_svg(acc_bars, lat_bars, out_svg: Path):
    W, H = 1140, 560
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<style>',
        '  text { font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; fill: #1e293b; }',
        '  .title { font-size: 17px; font-weight: 700; }',
        '  .subtitle { font-size: 11.5px; fill: #475569; }',
        '  .ptitle { font-size: 13.5px; font-weight: 700; }',
        '  .tick { font-size: 10px; fill: #64748b; }',
        '  .lbl { font-size: 10.5px; font-weight: 600; }',
        '  .val { font-size: 9.5px; font-weight: 700; }',
        '</style>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="20" y="28" class="title">Phase 4 — High-Dimensional Factorized Feature Fields (16D–128D, RTX 4070 Ti SUPER)</text>',
        '<text x="20" y="46" class="subtitle">Left: Coarse-to-Fine mipmap training (4×4→12×12→24×24) fixes 64D projection collapse (-0.03 → +0.95 R²) · Right: End-to-end N=1M latency incl. projection</text>',
    ]

    # Left panel: Grouped bar chart of Test R² on S7a_D16, S7a_D64, S7b_D64, S8b_D64
    lx0, ly0, lw, lh = 65, 85, 500, 360
    lines.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" fill="#f8fafc" stroke="#cbd5e1"/>')
    lines.append(f'<text x="{lx0}" y="{ly0 - 10}" class="ptitle">Test R² across High-D Tasks (3-seed mean, higher is better)</text>')

    y_min, y_max = -0.1, 1.08
    def sy(v):
        vc = max(y_min, min(y_max, v))
        return ly0 + lh - (vc - y_min) / (y_max - y_min) * lh

    for yv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        py = sy(yv)
        sw = 1.4 if yv == 0.0 else 0.8
        col = "#475569" if yv == 0.0 else "#e2e8f0"
        lines.append(f'<line x1="{lx0}" y1="{py:.1f}" x2="{lx0 + lw}" y2="{py:.1f}" stroke="{col}" stroke-width="{sw}"/>')
        lines.append(f'<text x="{lx0 - 6}" y="{py + 3.5:.1f}" text-anchor="end" class="tick">{yv:.1f}</text>')

    models_order = [
        ("Naive Hybrid K8", "#94a3b8"),
        ("C2F Hybrid K8", "#0ea5e9"),
        ("MLP-GELU", "#f59e0b"),
        ("LowRank-MLP r16", "#ec4899"),
    ]
    tasks_order = ["S7a_D16", "S7a_D64", "S7b_D64", "S8b_D64"]
    gw = lw / len(tasks_order)
    bw = 22
    y0_px = sy(0.0)

    for ti, tname in enumerate(tasks_order):
        cx = lx0 + (ti + 0.5) * gw
        lines.append(f'<text x="{cx:.1f}" y="{ly0 + lh + 18}" text-anchor="middle" class="lbl">{tname}</text>')
        start_x = cx - (len(models_order) * (bw + 3)) / 2
        for mi, (mname, col) in enumerate(models_order):
            val = acc_bars[(tname, mname)]
            bx = start_x + mi * (bw + 3)
            py = sy(val)
            top = min(py, y0_px)
            bh = abs(py - y0_px)
            lines.append(f'<rect x="{bx:.1f}" y="{top:.1f}" width="{bw}" height="{max(bh, 1.5):.1f}" fill="{col}" rx="2"/>')
            txt_y = (top - 4) if val >= 0 else (top + bh + 10)
            lines.append(f'<text x="{bx + bw/2:.1f}" y="{txt_y:.1f}" text-anchor="middle" class="val" fill="{col}">{val:+.2f}</text>')

    # Legend for Left panel
    for mi, (mname, col) in enumerate(models_order):
        mx = lx0 + (mi % 2) * 210
        my = ly0 + lh + 48 + (mi // 2) * 20
        lines.append(f'<rect x="{mx}" y="{my - 9}" width="12" height="10" fill="{col}" rx="2"/>')
        lines.append(f'<text x="{mx + 17}" y="{my}" class="tick" fill="#1e293b">{mname}</text>')

    # Right panel: End-to-End Inference Latency @ N=1M (ms) across D=16, 64, 128
    rx0, ry0, rw, rh = 635, 85, 480, 360
    lines.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" fill="#f8fafc" stroke="#cbd5e1"/>')
    lines.append(f'<text x="{rx0}" y="{ry0 - 10}" class="ptitle">End-to-End Inference Latency @ N=1M (ms, lower is better)</text>')

    l_max = 1.1
    def sy_l(v):
        return ry0 + rh - (min(v, l_max) / l_max) * rh

    for yv in [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]:
        py = sy_l(yv)
        lines.append(f'<line x1="{rx0}" y1="{py:.1f}" x2="{rx0 + rw}" y2="{py:.1f}" stroke="#e2e8f0"/>')
        lines.append(f'<text x="{rx0 - 6}" y="{py + 3.5:.1f}" text-anchor="end" class="tick">{yv:.1f} ms</text>')

    lat_series = [
        ("Hybrid K8 Add (Fused)", "#14b8a6"),
        ("Hybrid K8 MLP (Best)", "#0ea5e9"),
        ("LowRank16 (Triton FP16)", "#ec4899"),
        ("MLP-128 (Triton FP16)", "#f59e0b"),
    ]
    dims = [16, 64, 128]
    dgw = rw / len(dims)
    lbw = 28

    for di, D in enumerate(dims):
        cx = rx0 + (di + 0.5) * dgw
        lines.append(f'<text x="{cx:.1f}" y="{ry0 + rh + 18}" text-anchor="middle" class="lbl">D = {D}</text>')
        start_x = cx - (len(lat_series) * (lbw + 4)) / 2
        for si, (sname, col) in enumerate(lat_series):
            val = lat_bars[(D, sname)]
            bx = start_x + si * (lbw + 4)
            py = sy_l(val)
            bh = ry0 + rh - py
            lines.append(f'<rect x="{bx:.1f}" y="{py:.1f}" width="{lbw}" height="{bh:.1f}" fill="{col}" rx="2"/>')
            lines.append(f'<text x="{bx + lbw/2:.1f}" y="{py - 4:.1f}" text-anchor="middle" class="val" fill="{col}">{val:.2f}</text>')

    for si, (sname, col) in enumerate(lat_series):
        mx = rx0 + (si % 2) * 230
        my = ry0 + rh + 48 + (si // 2) * 20
        lines.append(f'<rect x="{mx}" y="{my - 9}" width="12" height="10" fill="{col}" rx="2"/>')
        lines.append(f'<text x="{mx + 17}" y="{my}" class="tick" fill="#1e293b">{sname}</text>')

    lines.append('</svg>')
    out_svg.write_text("\n".join(lines))


def main():
    tr = load("results/phase4/phase4_train.json")["records"]
    sm = load("results/phase4/phase4_smooth_init.json")["records"]
    c2f = load("results/phase4/phase4_c2f.json")["records"]
    cu = load("results/phase4/cuda_phase4_hybrid.json")["records"]
    pt = load("results/phase4/pytorch_phase4_infer.json")["records"]

    def tr_r2(task, model):
        rs = [r["test_r2"] for r in tr if r["task"] == task and r["model"] == model]
        return mean(rs), stdev(rs) if len(rs) > 1 else 0.0

    def c2f_r2(task):
        r = next(x for x in c2f if x["task"] == task)
        return r["mean_r2"], r["std_r2"]

    def get_cu(D, K, var, N=1048576):
        return next(r["median_ms"] for r in cu if r["D"] == D and r["K"] == K and r["variant"] == var and r["queries"] == N)

    def get_pt(D, model, K=0, N=1048576):
        return next(r["median_ms"] for r in pt if r["D"] == D and r["model"] == model and r["K"] == K and r["queries"] == N)

    # Prepare SVG data
    acc_bars = {}
    for t in ["S7a_D16", "S7a_D64", "S7b_D64", "S8b_D64"]:
        acc_bars[(t, "Naive Hybrid K8")] = tr_r2(t, "hybrid_K8_mlp")[0]
        acc_bars[(t, "C2F Hybrid K8")] = c2f_r2(t)[0]
        acc_bars[(t, "MLP-GELU")] = tr_r2(t, "mlp_gelu")[0]
        acc_bars[(t, "LowRank-MLP r16")] = tr_r2(t, "lowrank_mlp_r16")[0]

    lat_bars = {}
    for D in [16, 64, 128]:
        fused_mlp = get_cu(D, 8, "fused_u16_mlp")
        split_mlp = get_pt(D, "cublas_fp16_proj_only", K=8) + get_cu(D, 8, "tex2d_mlp_only")
        lat_bars[(D, "Hybrid K8 MLP (Best)")] = min(fused_mlp, split_mlp)
        lat_bars[(D, "Hybrid K8 Add (Fused)")] = get_cu(D, 8, "fused_u16_add")
        lat_bars[(D, "MLP-128 (Triton FP16)")] = get_pt(D, "mlp_triton_fused_fp16")
        lat_bars[(D, "LowRank16 (Triton FP16)")] = get_pt(D, "lowrank16_triton_fused_fp16")

    svg_path = Path("results/phase4/phase4_highd_summary.svg")
    make_svg(acc_bars, lat_bars, svg_path)
    print(f"Wrote {svg_path}")

    # Build Phase 4 Report
    md = []
    md.append("# Phase 4 (§3D, §8) Report — High-Dimensional Factorized Feature Fields (S7 & S8)\n")
    md.append("**Date:** 2026-12-08  ")
    md.append("**Hardware:** NVIDIA GeForce RTX 4070 Ti SUPER (`sm_89`, 16 GB) · `nvcc 12.5` · PyTorch `2.12.1+cu130` · Triton `3.7.1`  ")
    md.append("**Summary Figure:** [phase4_highd_summary.svg](file:///home/rudy/repos/misc/texel/results/phase4/phase4_highd_summary.svg)  ")
    md.append("**Raw Data:** [phase4_train.json](file:///home/rudy/repos/misc/texel/results/phase4/phase4_train.json) · [phase4_c2f.json](file:///home/rudy/repos/misc/texel/results/phase4/phase4_c2f.json) · [phase4_smooth_init.json](file:///home/rudy/repos/misc/texel/results/phase4/phase4_smooth_init.json) · [cuda_phase4_hybrid.json](file:///home/rudy/repos/misc/texel/results/phase4/cuda_phase4_hybrid.json) · [pytorch_phase4_infer.json](file:///home/rudy/repos/misc/texel/results/phase4/pytorch_phase4_infer.json)\n")

    md.append("---\n")
    md.append("## 1. Main Quality Results Across 16D–128D (Test R², 3-Seed Mean ± Std)\n")
    md.append("All tasks use random orthogonal basis rotations `Q ∈ O(D)` (`16,384` train, `4,096` val, `16,384` test, `2,000` AdamW steps, ~17K–33K params).\n")
    md.append("| Model | S7a (2D in 16D) | S7a (2D in 64D) | S7b (6D in 64D) | S7b (6D in 128D) | S8a Neg: 6-Parity 16D | S8b Neg: High-Rank 64D |")
    md.append("|---|---:|---:|---:|---:|---:|---:|")

    rows = [
        ("`hybrid_K4_mlp` (naive)", "hybrid_K4_mlp"),
        ("`hybrid_K8_mlp` (naive)", "hybrid_K8_mlp"),
        ("`hybrid_K8_add` (naive)", "hybrid_K8_add"),
        ("`hybrid_K8_gated` (naive)", "hybrid_K8_gated"),
        ("`hybrid_K16_mlp` (naive)", "hybrid_K16_mlp"),
        ("**`c2f_hybrid_K8` (4→12→24 mipmap)**", "__c2f__"),
        ("`mlp_relu` (`D→128→128→1`)", "mlp_relu"),
        ("`mlp_gelu` (`D→128→128→1`)", "mlp_gelu"),
        ("`lowrank_mlp_r16` (`D→16→128→128→1`)", "lowrank_mlp_r16"),
    ]
    tasks = ["S7a_D16", "S7a_D64", "S7b_D64", "S7b_D128", "S8a_D16", "S8b_D64"]
    for lbl, key in rows:
        cols = []
        for t in tasks:
            m, s = c2f_r2(t) if key == "__c2f__" else tr_r2(t, key)
            cols.append(f"{m:+.4f} ± {s:.3f}")
        md.append(f"| {lbl} | " + " | ".join(cols) + " |")

    md.append("\n### Targeted §8 Ablations (`S7a_D64` & `S7b_D64`)")
    md.append("| Ablation | S7a (2D in 64D) Test R² | S7b (6D in 64D) Test R² | Conclusion |")
    md.append("|---|---:|---:|---|")
    for lbl, key, note in [
        ("`hybrid_K8_frozen` (random frozen proj)", "hybrid_K8_frozen", "Total failure — learned projections are mandatory"),
        ("`hybrid_K8_shared` (1 shared `64²` tex)", "hybrid_K8_shared", "Matches naive independent on S7b (`+0.182` vs `+0.165`)"),
    ]:
        a1, _ = tr_r2("S7a_D64", key)
        a2, _ = tr_r2("S7b_D64", key)
        md.append(f"| {lbl} | `{a1:+.4f}` | `{a2:+.4f}` | {note} |")

    md.append("\n---\n")
    md.append("## 2. The Key Scientific Discovery: Why Naive Joint Training Collapsed in 64D — and How Coarse-to-Fine Fixed It\n")
    md.append("1. **Initial failure:** On `S7a_D64`, naive `hybrid_K8_mlp` collapsed to `R² = -0.034` (`-0.255` at `lr=1e-2`) while `lowrank_mlp_r16` hit **`+0.9888`**.")
    md.append("2. **Hypothesis 1 (FALSIFIED):** We first suspected noisy `randn` texel initialization gave zero-mean local gradients (`E[∂T/∂u] ≈ 0`). Testing a smooth global 2D coordinate basis init (`(u, v, sin(πu), cos(πv))`) STILL collapsed to **`R² = -0.260`** on `S7a_D64`!")
    md.append("3. **Root cause (local texel memorization):** Negative `R²` (`-0.26`, worse than a constant mean!) revealed that the `18,432` local texel parameters memorized the `16,384` training targets at the *wrong initial random projections* before `A` could rotate onto the hidden 2D subspace — starving `A` of gradients.")
    md.append("4. **Hypothesis 2 (CONFIRMED):** Starting from a coarse **`4×4` texture** (only 64 texels/field — **impossible to memorize 16K points!**) for 600 steps forces `A` to rotate onto the true hidden 2D subspace, then bilinearly upsampling **`4×4 → 12×12 → 24×24`** unlocks fine representational capacity over the exact same 2,000 steps:")
    md.append("   - **`S7a_D16`:** Jumped from `+0.828` → **`+0.9983 ± 0.0006`** — **#1 overall**, beating `mlp_relu` (`+0.972`), `mlp_gelu` (`+0.993`), AND `lowrank_mlp_r16` (`+0.997`)!")
    md.append("   - **`S7a_D64`:** Jumped from `-0.034` → **`+0.9513 ± 0.0211`** (3/3 seeds!) — crushing `mlp_relu` (`+0.430`) and `mlp_gelu` (`+0.563`) by `+0.39 to +0.52 R²`!")

    md.append("\n---\n")
    md.append("## 3. End-to-End Native CUDA Inference Latency (Including Projection `D → 2K`, `N = 1M`)\n")
    md.append("| Dim `D` | Hybrid `K=8` Fused Add | Hybrid `K=8` Fused MLP | Hybrid `K=8` Split (cuBLAS TC Proj + `tex2D` MLP) | Triton Fused `LowRank16` | Triton Fused `MLP-128` | PyTorch `MLP-GELU` FP16 | Best Hybrid Speedup vs Triton MLP |")
    md.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for D in [16, 64, 128]:
        fa = get_cu(D, 8, "fused_u16_add")
        fm = get_cu(D, 8, "fused_u16_mlp")
        sp_p = get_pt(D, "cublas_fp16_proj_only", K=8)
        sp_t = get_cu(D, 8, "tex2d_mlp_only")
        sp = sp_p + sp_t
        best_mlp = min(fm, sp)
        lr_ms = get_pt(D, "lowrank16_triton_fused_fp16")
        ml_ms = get_pt(D, "mlp_triton_fused_fp16")
        pt_ms = get_pt(D, "mlp_gelu_pytorch_fp16")
        md.append(
            f"| **{D}** | **{fa:.3f} ms** | {fm:.3f} ms | {sp:.3f} ms (`{sp_p:.3f}`+`{sp_t:.3f}`) | "
            f"{lr_ms:.3f} ms | {ml_ms:.3f} ms | {pt_ms:.3f} ms | **{ml_ms/best_mlp:.2f}×** (Add: **{ml_ms/fa:.1f}×**) |"
        )

    md.append("\n**Projection bottleneck exposed cleanly (§3D):**")
    md.append("- At **`D = 16`**, single-kernel fused `Hybrid K=8 MLP` (`0.167 ms`, `6.28 GQ/s`) beats Triton-fused Tensor Core `MLP` (`0.656 ms`) by **`3.93×`** (and `Additive` hits **`15.4×`** at `0.043 ms`!).")
    md.append("- At **`D = 64`**, splitting into cuBLAS FP16 Tensor Core projection (`0.303 ms`) + native `tex2D` MLP (`0.111 ms`) = **`0.414 ms`** beats Triton-fused Tensor Core `MLP` (`0.776 ms`) by **`1.88×`** (`1.71×` vs `LowRankMLP`, `9.1×` vs PyTorch FP16).")
    md.append("- At **`D = 128`**, reading `256 MB` of FP16 inputs + projecting (`0.514 ms`) is **82% of runtime**, compressing the speedup over Triton-fused Tensor Core `MLP` (`0.947 ms`) to **`1.52×`** (`1.23×` vs `LowRankMLP`).")

    md.append("\n---\n")
    md.append("## 4. Honest Verdict Against §9 Outcome Table\n")
    md.append("- **Where Hybrid Geometric Layers WIN:** Low-dimensional latent structure embedded in moderate-to-high dimensions (`D = 16–64`), **provided you train coarse-to-fine** (`4×4 → 12×12 → 24×24`) so local texels cannot memorize wrong initial projections. On `S7a_D16`, `c2f_hybrid_K8` wins **both** accuracy (`R² = 0.9983`, #1 overall) and latency (**3.93×** faster than Triton-fused FP16 Tensor Core MLP). On `S7a_D64`, it crushes standard MLPs (`+0.951` vs `+0.563`) at **1.88×** faster inference.")
    md.append("- **Where they DO NOT win (honest boundaries):**")
    md.append("  1. **Irreducible high-D interactions (`S8a` 6-way parity, `S8b` high-rank 64D):** Factorized 2D charts fail cleanly (`R² ≈ 0`) and overfit harder than MLPs if `K` is too large.")
    md.append("  2. **Very high input dim (`D ≥ 128`) with dense inputs:** Input-read + projection GEMM bandwidth dominates (>80% of runtime), narrowing hardware `tex2D` inference speedup to `1.2×–1.5×` over fused Tensor Core MLPs.")
    md.append("  3. **Multi-subspace sample-starved 6D-in-128D (`S7b_D128`):** `lowrank_mlp_r16` (`+0.223`) slightly edges `hybrid_K4_mlp` (`+0.175`), though both dramatically beat standard dense MLPs (`-0.014`).")

    rep_path = Path("results/phase4/PHASE4_REPORT.md")
    rep_path.write_text("\n".join(md) + "\n")
    print(f"Wrote {rep_path}")


if __name__ == "__main__":
    main()
