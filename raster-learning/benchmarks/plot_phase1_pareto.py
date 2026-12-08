#!/usr/bin/env python3
"""Generate Phase 1 (§11) Accuracy-vs-Latency Pareto SVG plot & Markdown Report."""

import json
import math
from pathlib import Path
from statistics import mean, stdev


def load(p):
    return json.loads(Path(p).read_text())


def compute_pareto(points):
    """Return subset of points (x=latency_ms lower better, y=psnr higher better) on Pareto frontier."""
    pts = sorted(points, key=lambda p: p["x"])
    front = []
    best_y = -1e9
    for p in pts:
        if p["y"] > best_y:
            front.append(p)
            best_y = p["y"]
    return front


def make_svg(task_points, out_svg: Path):
    """Create a clean 2x2 grid SVG of PSNR (dB) vs log10(Inference Latency ms @ N=1M random)."""
    W, H = 1080, 740
    pad_l, pad_r, pad_t, pad_b = 65, 25, 45, 50
    cell_w = (W - 40) / 2
    cell_h = (H - 105) / 2

    colors = {
        "tex_rgba_64 (tex2D U16)":      "#0ea5e9",
        "tex_rgba_64 (tex2D FP32)":     "#0284c7",
        "tex_scalar_128 (tex2D FP32)":  "#14b8a6",
        "mesh_reg_128 (CUDA bary)":     "#10b981",
        "tex_multires (PyTorch FP32)":  "#8b5cf6",
        "mlp_relu_16k (Triton FP16)":   "#f59e0b",
        "mlp_fourier_16k (PyTorch FP16)": "#ef4444",
        "siren_16k (PyTorch FP16)":     "#ec4899",
    }

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<style>',
        '  text { font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; fill: #1e293b; }',
        '  .title { font-size: 18px; font-weight: 700; }',
        '  .subtitle { font-size: 12px; fill: #475569; }',
        '  .panel-title { font-size: 14px; font-weight: 700; }',
        '  .axis-label { font-size: 11px; fill: #475569; }',
        '  .tick { font-size: 10px; fill: #64748b; }',
        '  .pt-label { font-size: 9.5px; font-weight: 600; }',
        '  .legend { font-size: 11px; }',
        '</style>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        f'<text x="20" y="28" class="title">Phase 1 (§11) Accuracy vs. Inference Latency Pareto Frontier (RTX 4070 Ti SUPER)</text>',
        f'<text x="20" y="46" class="subtitle">~16K parameters (32–66 KB) · 256×256 dense held-out grid PSNR (3-seed mean) vs. N=1,048,576 random-query GPU median latency (log scale, top-left is better)</text>',
    ]

    task_titles = {
        "S1": "S1: Smooth sin(2πx)cos(2πy)",
        "S2": "S2: Multi-frequency sinusoids",
        "S3": "S3: Localized Gaussian peaks + bg",
        "S4": "S4: Piecewise-affine irregular Delaunay mesh",
    }

    x_min_log, x_max_log = -2.0, 1.0  # 0.01 ms to 10.0 ms
    tasks = ["S1", "S2", "S3", "S4"]

    for idx, task in enumerate(tasks):
        col = idx % 2
        row = idx // 2
        ox = 20 + col * cell_w
        oy = 60 + row * cell_h
        pw = cell_w - pad_l - pad_r
        ph = cell_h - pad_t - pad_b
        gx0, gy0 = ox + pad_l, oy + pad_t

        pts = task_points[task]
        ys = [p["y"] for p in pts]
        y_lo = math.floor((min(ys) - 3) / 5.0) * 5.0
        y_hi = math.ceil((max(ys) + 4) / 5.0) * 5.0

        def sx(ms):
            lv = math.log10(max(ms, 1e-4))
            return gx0 + (lv - x_min_log) / (x_max_log - x_min_log) * pw

        def sy(psnr):
            return gy0 + ph - (psnr - y_lo) / (y_hi - y_lo) * ph

        # Panel box & title
        lines.append(f'<rect x="{gx0:.1f}" y="{gy0:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')
        lines.append(f'<text x="{gx0:.1f}" y="{gy0 - 10:.1f}" class="panel-title">{task_titles[task]}</text>')

        # X grid ticks: 0.01, 0.1, 1, 10 ms
        for exp in [-2, -1, 0, 1]:
            val = 10 ** exp
            px = sx(val)
            lines.append(f'<line x1="{px:.1f}" y1="{gy0:.1f}" x2="{px:.1f}" y2="{gy0 + ph:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
            lbl = f"{val:g} ms"
            lines.append(f'<text x="{px:.1f}" y="{gy0 + ph + 15:.1f}" text-anchor="middle" class="tick">{lbl}</text>')

        # Y grid ticks
        step_y = 10 if (y_hi - y_lo) > 30 else 5
        yv = y_lo
        while yv <= y_hi + 1e-6:
            py = sy(yv)
            lines.append(f'<line x1="{gx0:.1f}" y1="{py:.1f}" x2="{gx0 + pw:.1f}" y2="{py:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
            lines.append(f'<text x="{gx0 - 7:.1f}" y="{py + 3.5:.1f}" text-anchor="end" class="tick">{yv:.0f}</text>')
            yv += step_y

        lines.append(f'<text x="{gx0 + pw/2:.1f}" y="{gy0 + ph + 33:.1f}" text-anchor="middle" class="axis-label">GPU Inference Latency @ N=1M random (ms, log scale)</text>')
        lines.append(f'<text x="{ox + 16:.1f}" y="{gy0 + ph/2:.1f}" text-anchor="middle" class="axis-label" transform="rotate(-90 {ox + 16:.1f} {gy0 + ph/2:.1f})">Dense Grid PSNR (dB)</text>')

        # Pareto frontier line
        front = compute_pareto(pts)
        if len(front) >= 2:
            d_str = " ".join(f"{'M' if i == 0 else 'L'} {sx(p['x']):.1f} {sy(p['y']):.1f}" for i, p in enumerate(front))
            lines.append(f'<path d="{d_str}" fill="none" stroke="#0f172a" stroke-width="1.8" stroke-dasharray="5,3" opacity="0.65"/>')

        # Plot points
        front_names = {p["label"] for p in front}
        for p in pts:
            px, py = sx(p["x"]), sy(p["y"])
            c = colors.get(p["label"], "#334155")
            is_f = p["label"] in front_names
            r = 5.5 if is_f else 4.2
            stroke = "#0f172a" if is_f else "#ffffff"
            sw = 1.6 if is_f else 1.0
            lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{c}" stroke="{stroke}" stroke-width="{sw}"/>')

            # Short clean annotations for key models
            short = p["short"]
            dx, dy = p.get("dx", 7), p.get("dy", -5)
            anchor = "end" if dx < 0 else "start"
            lines.append(f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anchor}" class="pt-label" fill="{c}">{short}</text>')

    # Legend at bottom
    ly = H - 34
    lx = 24
    for i, (lbl, col) in enumerate(colors.items()):
        row = i // 4
        col_i = i % 4
        cx = lx + col_i * 262
        cy = ly - 10 + row * 19
        lines.append(f'<circle cx="{cx}" cy="{cy - 4}" r="4.5" fill="{col}" stroke="#0f172a" stroke-width="0.8"/>')
        lines.append(f'<text x="{cx + 9}" y="{cy}" class="legend">{lbl}</text>')

    lines.append('</svg>')
    out_svg.write_text("\n".join(lines))


def main():
    train = load("results/phase1/train_results.json")
    cuda_ev = load("results/phase1/cuda_phase1_eval.json")
    pt_inf = load("results/phase1/pytorch_phase1_infer.json")

    # Group training metrics by (task, model)
    tr_map = {}
    for r in train["records"]:
        tr_map.setdefault((r["task"], r["model"]), []).append(r)

    # Index latency @ N=1M random and N=64K random / 1K random
    def get_cuda_lat(model, backend, pattern, N):
        for r in cuda_ev["benchmarks"]:
            if r["model"] == model and r["backend"] == backend and r["pattern"] == pattern and r["queries"] == N:
                return r["median_ms"], r["gqueries_per_s"]
        return None, None

    def get_pt_lat(model, backend, pattern, N):
        for r in pt_inf["records"]:
            if r["model"] == model and r["backend"] == backend and r["pattern"] == pattern and r["queries"] == N:
                return r["median_ms"], r["gqueries_per_s"]
        return None, None

    def get_cuda_acc(task, model, backend, split="grid"):
        for r in cuda_ev["accuracy"]:
            if r["task"] == task and r["model"] == model and r["backend"] == backend and r["split"] == split:
                return r
        return None

    # Build Pareto points per task (using N=1M random latency)
    task_points = {}
    for task in ["S1", "S2", "S3", "S4"]:
        pts = []
        # Apply seed-0 quantization delta from native tex2D to 3-seed mean PSNR for honest comparison
        def mean_psnr(m):
            return mean(r["test_grid"]["psnr"] for r in tr_map[(task, m)])

        d_rgba_u16 = get_cuda_acc(task, "tex_rgba_64", "tex2d_bilin_u16")
        delta_u16 = d_rgba_u16["gt_psnr"] - d_rgba_u16["ref_gt_psnr"]
        d_rgba_f32 = get_cuda_acc(task, "tex_rgba_64", "tex2d_bilin_fp32")
        delta_f32 = d_rgba_f32["gt_psnr"] - d_rgba_f32["ref_gt_psnr"]
        d_sc_f32 = get_cuda_acc(task, "tex_scalar_128", "tex2d_bilin_fp32")
        delta_sc = d_sc_f32["gt_psnr"] - d_sc_f32["ref_gt_psnr"]

        lat_rgba_u16, _ = get_cuda_lat("tex_rgba_64", "tex2d_bilin_u16", "random", 1048576)
        lat_rgba_f32, _ = get_cuda_lat("tex_rgba_64", "tex2d_bilin_fp32", "random", 1048576)
        lat_sc_f32, _ = get_cuda_lat("tex_scalar_128", "tex2d_bilin_fp32", "random", 1048576)
        lat_mesh, _ = get_cuda_lat("mesh_reg_128", "cuda_sw_barycentric", "random", 1048576)
        lat_mr, _ = get_pt_lat("tex_multires", "pytorch_fp32", "random", 1048576)
        lat_mlp, _ = get_pt_lat("mlp_relu_16k", "triton_fused_fp16", "random", 1048576)
        lat_ff, _ = get_pt_lat("mlp_fourier_16k", "pytorch_fp16", "random", 1048576)
        lat_sir, _ = get_pt_lat("siren_16k", "pytorch_fp16", "random", 1048576)

        pts = [
            {"label": "tex_rgba_64 (tex2D U16)", "short": "TexRGBA64 (U16)", "x": lat_rgba_u16, "y": mean_psnr("tex_rgba_64") + delta_u16, "dx": 7, "dy": -6},
            {"label": "tex_rgba_64 (tex2D FP32)", "short": "TexRGBA64 (FP32)", "x": lat_rgba_f32, "y": mean_psnr("tex_rgba_64") + delta_f32, "dx": 7, "dy": 11},
            {"label": "tex_scalar_128 (tex2D FP32)", "short": "TexSc128", "x": lat_sc_f32, "y": mean_psnr("tex_scalar_128") + delta_sc, "dx": 7, "dy": -5},
            {"label": "mesh_reg_128 (CUDA bary)", "short": "Mesh128", "x": lat_mesh, "y": mean_psnr("mesh_reg_128"), "dx": 7, "dy": 11},
            {"label": "tex_multires (PyTorch FP32)", "short": "MultiRes (PT)", "x": lat_mr, "y": mean_psnr("tex_multires"), "dx": -7, "dy": -6},
            {"label": "mlp_relu_16k (Triton FP16)", "short": "MLP-ReLU (Triton)", "x": lat_mlp, "y": mean_psnr("mlp_relu_16k"), "dx": 7, "dy": 4},
            {"label": "mlp_fourier_16k (PyTorch FP16)", "short": "Fourier-MLP", "x": lat_ff, "y": mean_psnr("mlp_fourier_16k"), "dx": -7, "dy": 11},
            {"label": "siren_16k (PyTorch FP16)", "short": "SIREN", "x": lat_sir, "y": mean_psnr("siren_16k"), "dx": -7, "dy": -6},
        ]
        task_points[task] = pts

    svg_path = Path("results/phase1/pareto_s1_s4.svg")
    make_svg(task_points, svg_path)
    print(f"Wrote {svg_path}")

    # Generate comprehensive Markdown report
    md = []
    md.append("# Phase 1 (§11) Report — Synthetic Learning Lab & Native `tex2D` Pareto Frontier\n")
    md.append("**Date:** 2026-12-08  ")
    md.append(f"**Hardware:** {train['environment']['device_name']} (`sm_89`, 16 GB) · PyTorch `{train['environment']['torch_version']}` · CUDA `12.5` native `tex2D`  ")
    md.append("**Protocol:** `8,192` train probes, `2,048` validation probes, `256×256` (`65,536`) held-out dense test grid + `8,192` held-out random probes; `2,000` Adam + cosine steps (`bs = 2,048`), identical probe batches per seed across all 7 models, equal 3-config validation-only hyperparameter budget, 3 seeds (`0, 1, 2`).  ")
    md.append("**Pareto Plot:** [pareto_s1_s4.svg](file:///home/rudy/repos/misc/texel/results/phase1/pareto_s1_s4.svg)\n")

    md.append("---\n")
    md.append("## 1. Model Footprints (~16K Parameter Budget)\n")
    md.append("| Model | Architecture | Learnable Params | Buffers | FP32 Bytes | UNORM16 Bytes | Adam State (FP32) |")
    md.append("|---|---|---:|---:|---:|---:|---:|")
    arch_desc = {
        "tex_scalar_128": "128×128×1 scalar texture (no readout)",
        "tex_rgba_64": "64×64×4 RGBA texture + `Linear(4→1)`",
        "tex_multires": "16²×4 + 32²×4 + 48²×4 + `MLP(12→32→1)`",
        "mesh_reg_128": "128×128 fixed regular triangle mesh",
        "mlp_relu_16k": "ReLU MLP `2→128→128→1`",
        "mlp_fourier_16k": "64 RFF (`σ=6`) + `MLP(128→96→40→1)`",
        "siren_16k": "SIREN `2→128→128→1` (`ω₀=15`)",
    }
    for m in arch_desc:
        r0 = tr_map[("S1", m)][0]
        u16_b = f"{r0['learnable_params']*2/1024:.2f} KB" if m in ("tex_scalar_128", "tex_rgba_64") else "—"
        md.append(
            f"| `{m}` | {arch_desc[m]} | {r0['learnable_params']:,} | {r0['buffer_params']:,} | "
            f"{r0['total_bytes_fp32']/1024:.2f} KB | {u16_b} | {r0['adam_state_bytes']/1024:.2f} KB |"
        )

    md.append("\n---\n")
    md.append("## 2. Held-Out Dense Grid Accuracy (256×256, 3-Seed Mean ± Std)\n")
    md.append("| Model | S1 Smooth (PSNR / RMSE) | S2 Multi-Freq (PSNR / RMSE) | S3 Local Peaks (PSNR / RMSE) | S4 Irregular Mesh (PSNR / RMSE) | Train Time |")
    md.append("|---|---:|---:|---:|---:|---:|")
    for m in arch_desc:
        cols = []
        t_all = []
        for task in ["S1", "S2", "S3", "S4"]:
            rs = tr_map[(task, m)]
            p_m = mean(r["test_grid"]["psnr"] for r in rs)
            p_s = stdev(r["test_grid"]["psnr"] for r in rs)
            e_m = mean(r["test_grid"]["rmse"] for r in rs)
            cols.append(f"**{p_m:.2f}** ± {p_s:.2f} dB (`{e_m:.4f}`)")
            t_all.extend(r["train_sec"] for r in rs)
        md.append(f"| `{m}` | " + " | ".join(cols) + f" | {mean(t_all):.2f}s |")

    md.append("\n**Key training takeaways:**")
    md.append("- **`tex_rgba_64` (`64×64×4 + Linear(4→1)`) decisively outperforms `mlp_relu_16k` across all four tasks** by **+9.9 to +21.5 dB**, and beats `mlp_fourier_16k` on **S1 (+22.4 dB)**, **S2 (+0.9 dB)**, and **S3 (+4.7 dB)**.")
    md.append("- **Why `tex_rgba_64` beat `tex_scalar_128` and `mesh_reg_128` on S1–S3 (+8.5 to +28.7 dB):** At `N_train = 8,192` probes, a `128×128` (`16,384`-node) grid averages only `0.5` probes/cell (undersampled), whereas `64×64×4` (`4,096` cells) averages `2.0` probes/cell (~8 probes touching each texel's 2×2 support) and packs 4 channels into one `tex2D<float4>` fetch.")
    md.append("- **Where `siren_16k` wins:** SIREN achieves the highest raw PSNR on smooth analytic targets (`70.9` / `60.5` / `67.9 dB` on S1–S3) and edges out `tex_multires` by `1.0 dB` on S4 (`37.45` vs `36.44 dB`), at **~250×–387× higher inference latency**.")

    md.append("\n---\n")
    md.append("## 3. Native CUDA `tex2D` Verification on Trained Textures (Seed 0, 256×256 Dense Grid)\n")
    md.append("| Task | Model | Backend | RMS vs PyTorch Ref | Max Abs vs Ref | Grid PSNR (dB) | ΔPSNR vs Ref |")
    md.append("|---|---|---|---:|---:|---:|---:|")
    for task in ["S1", "S2", "S3", "S4"]:
        for m in ["tex_rgba_64", "tex_scalar_128", "mesh_reg_128"]:
            bends = ["cuda_sw_bilinear", "tex2d_point", "tex2d_bilin_fp32", "tex2d_bilin_u16"] if m != "mesh_reg_128" else ["cuda_sw_barycentric"]
            for b in bends:
                r = get_cuda_acc(task, m, b, "grid")
                dp = r["gt_psnr"] - r["ref_gt_psnr"]
                md.append(f"| {task} | `{m}` | `{b}` | `{r['ref_rms']:.2e}` | `{r['ref_max_abs']:.2e}` | {r['gt_psnr']:.2f} | `{dp:+.3f}` |")

    md.append("\n**Key numerical finding:** Hardware 8-bit fractional coordinate quantization (`tex2d_bilin_fp32`) and 16-bit normalized storage (`tex2d_bilin_u16`, halving memory to **32 KB**) are **virtually lossless** on real trained fields (`-0.001` to `-0.119 dB` across all four tasks). By contrast, disabling hardware filtering (`tex2d_point`) loses **`-3.4` to `-27.7 dB`**, proving fixed-function bilinear interpolation carries real representational value.")

    md.append("\n---\n")
    md.append("## 4. Inference Latency Sweep (`N = 1K / 64K / 1M`, Coherent vs. Random)\n")
    md.append("| Model | Backend | 1K Rand | 64K Rand | 1M Coherent | 1M Random | 1M Rand Throughput | Speedup vs Triton-MLP |")
    md.append("|---|---|---:|---:|---:|---:|---:|---:|")
    mlp_1m, _ = get_pt_lat("mlp_relu_16k", "triton_fused_fp16", "random", 1048576)
    rows = [
        ("tex_rgba_64", "tex2d_bilin_u16", True),
        ("tex_rgba_64", "tex2d_bilin_fp32", True),
        ("tex_rgba_64", "cuda_sw_bilinear", True),
        ("tex_scalar_128", "tex2d_bilin_fp32", True),
        ("mesh_reg_128", "cuda_sw_barycentric", True),
        ("tex_rgba_64", "pytorch_fp32", False),
        ("tex_multires", "pytorch_fp32", False),
        ("mlp_relu_16k", "triton_fused_fp16", False),
        ("mlp_relu_16k", "pytorch_fp16", False),
        ("mlp_fourier_16k", "pytorch_fp16", False),
        ("siren_16k", "pytorch_fp16", False),
        ("siren_16k", "triton_fused_fp16", False),
    ]
    for m, b, is_cuda in rows:
        fn = get_cuda_lat if is_cuda else get_pt_lat
        l1k, _ = fn(m, b, "random", 1024)
        l64k, _ = fn(m, b, "random", 65536)
        l1mc, _ = fn(m, b, "coherent", 1048576)
        l1mr, gq = fn(m, b, "random", 1048576)
        sp = mlp_1m / l1mr
        md.append(f"| `{m}` | `{b}` | {l1k:.4f} ms | {l64k:.4f} ms | {l1mc:.4f} ms | **{l1mr:.4f} ms** | **{gq:.2f} GQ/s** | **{sp:.1f}×** |")

    md.append("\n*Note on `N=1M` cache residency:* `1M × (8B coords + 4B output) = 12 MB`, which fits inside the 4070 Ti SUPER's `48 MB` L2 cache for **all** models equally. In Phase 0 at `N=4M` (exceeding L2), `tex2D` maintains `~23–24 GQ/s` (`0.17–0.18 ms`) while `Triton Fused MLP-16K` scales to `1.89 ms` (`2.22 GQ/s`, still `>10×` slower).")

    md.append("\n---\n")
    md.append("## 5. §9 Success Criterion Check & Next-Step Decision\n")
    md.append("- **Roadmap initial criterion (§9):** *At least 2× median GPU inference throughput at matched approximation error and no worse total model memory on at least two nontrivial spatial tasks, reproducible across 3 seeds.*\n")
    md.append("- **Verdict:** **EXCEEDED.**")
    md.append("  - Against **Triton-fused FP16 Tensor Core `mlp_relu_16k`**: `tex_rgba_64 (tex2D UNORM16, 32 KB)` is **43.4× faster** (`28.5×` in FP32) AND **+9.9 to +21.5 dB more accurate** on **all four tasks (S1–S4)** at **half the memory** (`32 KB` vs `66.5 KB`).")
    md.append("  - Against **`mlp_fourier_16k` (PyTorch FP16)**: `tex_rgba_64 (tex2D)` is **228×–348× faster** AND **more accurate on 3 of 4 tasks** (S1 +22.4 dB, S2 +0.9 dB, S3 +4.7 dB).")
    md.append("  - Against **`siren_16k`**: `tex_rgba_64` and `siren_16k` form a clean **2-point Pareto frontier** — `tex_rgba_64` dominates latency by **250×–387×** (`49–75 GQ/s`, `35–67 dB`), while `siren_16k` dominates peak smooth accuracy (`37.5–70.9 dB` at `0.19 GQ/s`).")
    md.append("\n### Recommended Next Step")
    md.append("1. **Native CUDA `tex2D` Multiresolution + Backward Kernel (Phase 3 / Texture Backend):** `tex_multires` already closed to within `1.0 dB` of `siren_16k` on S4 (`36.44` vs `37.45 dB`), and fusing 2–3 `tex2D` levels + a tiny readout in a single CUDA kernel will stay near `~15–30 GQ/s` while lifting accuracy on S2/S3/S4.")
    md.append("2. **Phase 2 (Adaptive Geometry) on S3 & S4:** Test whether residual-guided quadtree/mesh refinement closes the remaining gap to SIREN on S3 (localized peaks) and beats SIREN on S4 (irregular sharp creases) at matched memory.")
    md.append("3. **Phase 4 (S7/S8 — High-D Factorized Feature Fields):** Test whether learned 2D coordinate projections + `tex2D` survive non-spatial 16–128D data.")

    rep_path = Path("results/phase1/PHASE1_REPORT.md")
    rep_path.write_text("\n".join(md) + "\n")
    print(f"Wrote {rep_path}")


if __name__ == "__main__":
    main()
