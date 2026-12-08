#!/usr/bin/env python3
"""Generate Phase 3 updated Pareto SVG (with fused CUDA tex2D MultiRes) and Phase 3 Report."""

import json
import math
from pathlib import Path
from statistics import mean


def load(p):
    return json.loads(Path(p).read_text())


def compute_pareto(points):
    pts = sorted(points, key=lambda p: p["x"])
    front = []
    best_y = -1e9
    for p in pts:
        if p["y"] > best_y:
            front.append(p)
            best_y = p["y"]
    return front


def make_svg(task_points, out_svg: Path):
    W, H = 1100, 750
    pad_l, pad_r, pad_t, pad_b = 65, 25, 45, 50
    cell_w = (W - 40) / 2
    cell_h = (H - 110) / 2

    colors = {
        "TexRGBA64 (tex2D U16)":      "#0ea5e9",
        "TexSc128 (tex2D FP32)":      "#14b8a6",
        "Mesh128 (CUDA bary)":        "#10b981",
        "MultiRes (tex2D U16 fused)": "#7c3aed",
        "MultiRes (PyTorch eager)":   "#c4b5fd",
        "MLP-ReLU (Triton FP16)":     "#f59e0b",
        "Fourier-MLP (PyTorch FP16)": "#ef4444",
        "SIREN (PyTorch FP16)":       "#ec4899",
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
        f'<text x="20" y="28" class="title">Phase 3 Updated Pareto Frontier — Fused Native CUDA tex2D MultiRes (RTX 4070 Ti SUPER)</text>',
        f'<text x="20" y="46" class="subtitle">~15K–17K params (30–66 KB) · 256×256 dense grid PSNR vs. N=1,048,576 random-query latency · Purple arrow: 58.7× speedup fusing MultiRes into tex2D U16</text>',
    ]

    task_titles = {
        "S1": "S1: Smooth sin(2πx)cos(2πy)",
        "S2": "S2: Multi-frequency sinusoids",
        "S3": "S3: Localized Gaussian peaks + bg",
        "S4": "S4: Piecewise-affine irregular Delaunay mesh",
    }
    x_min_log, x_max_log = -2.0, 1.0

    for idx, task in enumerate(["S1", "S2", "S3", "S4"]):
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
            return gx0 + (math.log10(max(ms, 1e-4)) - x_min_log) / (x_max_log - x_min_log) * pw

        def sy(psnr):
            return gy0 + ph - (psnr - y_lo) / (y_hi - y_lo) * ph

        lines.append(f'<rect x="{gx0:.1f}" y="{gy0:.1f}" width="{pw:.1f}" height="{ph:.1f}" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1"/>')
        lines.append(f'<text x="{gx0:.1f}" y="{gy0 - 10:.1f}" class="panel-title">{task_titles[task]}</text>')

        for exp in [-2, -1, 0, 1]:
            px = sx(10 ** exp)
            lines.append(f'<line x1="{px:.1f}" y1="{gy0:.1f}" x2="{px:.1f}" y2="{gy0 + ph:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
            lines.append(f'<text x="{px:.1f}" y="{gy0 + ph + 15:.1f}" text-anchor="middle" class="tick">{10**exp:g} ms</text>')

        step_y = 10 if (y_hi - y_lo) > 30 else 5
        yv = y_lo
        while yv <= y_hi + 1e-6:
            py = sy(yv)
            lines.append(f'<line x1="{gx0:.1f}" y1="{py:.1f}" x2="{gx0 + pw:.1f}" y2="{py:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
            lines.append(f'<text x="{gx0 - 7:.1f}" y="{py + 3.5:.1f}" text-anchor="end" class="tick">{yv:.0f}</text>')
            yv += step_y

        lines.append(f'<text x="{gx0 + pw/2:.1f}" y="{gy0 + ph + 33:.1f}" text-anchor="middle" class="axis-label">GPU Inference Latency @ N=1M random (ms, log scale)</text>')
        lines.append(f'<text x="{ox + 16:.1f}" y="{gy0 + ph/2:.1f}" text-anchor="middle" class="axis-label" transform="rotate(-90 {ox + 16:.1f} {gy0 + ph/2:.1f})">Dense Grid PSNR (dB)</text>')

        # Arrow from MultiRes (PyTorch eager) -> MultiRes (tex2D U16 fused)
        p_old = next(p for p in pts if p["label"] == "MultiRes (PyTorch eager)")
        p_new = next(p for p in pts if p["label"] == "MultiRes (tex2D U16 fused)")
        lines.append(
            f'<line x1="{sx(p_old["x"]) - 6:.1f}" y1="{sy(p_old["y"]):.1f}" '
            f'x2="{sx(p_new["x"]) + 9:.1f}" y2="{sy(p_new["y"]):.1f}" '
            f'stroke="#7c3aed" stroke-width="1.6" stroke-dasharray="4,2" opacity="0.75"/>'
        )
        lines.append(
            f'<text x="{(sx(p_old["x"]) + sx(p_new["x"]))/2:.1f}" y="{sy(p_new["y"]) - 5:.1f}" '
            f'text-anchor="middle" class="tick" fill="#7c3aed">58.7× faster</text>'
        )

        # Pareto frontier (excluding old PyTorch MultiRes)
        active_pts = [p for p in pts if p["label"] != "MultiRes (PyTorch eager)"]
        front = compute_pareto(active_pts)
        if len(front) >= 2:
            d_str = " ".join(f"{'M' if i == 0 else 'L'} {sx(p['x']):.1f} {sy(p['y']):.1f}" for i, p in enumerate(front))
            lines.append(f'<path d="{d_str}" fill="none" stroke="#0f172a" stroke-width="1.8" stroke-dasharray="5,3" opacity="0.65"/>')

        front_names = {p["label"] for p in front}
        for p in pts:
            px, py = sx(p["x"]), sy(p["y"])
            c = colors[p["label"]]
            is_f = p["label"] in front_names
            r = 5.8 if is_f else 4.2
            stroke = "#0f172a" if is_f else "#64748b"
            sw = 1.6 if is_f else 0.9
            lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="{r}" fill="{c}" stroke="{stroke}" stroke-width="{sw}"/>')
            dx, dy = p["dx"], p["dy"]
            anchor = "end" if dx < 0 else "start"
            lines.append(f'<text x="{px + dx:.1f}" y="{py + dy:.1f}" text-anchor="{anchor}" class="pt-label" fill="{c}">{p["short"]}</text>')

    ly = H - 36
    lx = 24
    for i, (lbl, col) in enumerate(colors.items()):
        row = i // 4
        col_i = i % 4
        cx = lx + col_i * 268
        cy = ly - 10 + row * 20
        lines.append(f'<circle cx="{cx}" cy="{cy - 4}" r="4.5" fill="{col}" stroke="#0f172a" stroke-width="0.8"/>')
        lines.append(f'<text x="{cx + 9}" y="{cy}" class="legend">{lbl}</text>')

    lines.append('</svg>')
    out_svg.write_text("\n".join(lines))


def main():
    p1_train = load("results/phase1/train_results.json")
    p1_cuda = load("results/phase1/cuda_phase1_eval.json")
    p1_pt = load("results/phase1/pytorch_phase1_infer.json")
    p3_cuda = load("results/phase3/cuda_phase3.json")
    p3_pt = load("results/phase3/pytorch_train_step.json")

    tr_map = {}
    for r in p1_train["records"]:
        tr_map.setdefault((r["task"], r["model"]), []).append(r)

    def get_p1_cuda_lat(m, b, N=1048576):
        return next(r["median_ms"] for r in p1_cuda["benchmarks"]
                    if r["model"] == m and r["backend"] == b and r["pattern"] == "random" and r["queries"] == N)

    def get_p1_pt_lat(m, b, N=1048576):
        return next(r["median_ms"] for r in p1_pt["records"]
                    if r["model"] == m and r["backend"] == b and r["pattern"] == "random" and r["queries"] == N)

    mr_u16_lat = next(r["median_ms"] for r in p3_cuda["multires_inference"]
                      if r["backend"] == "tex2d_fused_u16" and r["pattern"] == "random" and r["queries"] == 1048576)
    mr_f32_lat = next(r["median_ms"] for r in p3_cuda["multires_inference"]
                      if r["backend"] == "tex2d_fused_fp32" and r["pattern"] == "random" and r["queries"] == 1048576)
    mr_sw_lat = next(r["median_ms"] for r in p3_cuda["multires_inference"]
                     if r["backend"] == "cuda_sw_fused" and r["pattern"] == "random" and r["queries"] == 1048576)

    task_points = {}
    for task in ["S1", "S2", "S3", "S4"]:
        def mp(m):
            return mean(r["test_grid"]["psnr"] for r in tr_map[(task, m)])

        mr_acc = next(r for r in p3_cuda["multires_accuracy"] if r["task"] == task and r["backend"] == "tex2d_fused_u16")
        d_mr = mr_acc["psnr"] - mr_acc["ref_psnr"]
        rgba_acc = next(r for r in p1_cuda["accuracy"] if r["task"] == task and r["model"] == "tex_rgba_64" and r["backend"] == "tex2d_bilin_u16" and r["split"] == "grid")
        d_rgba = rgba_acc["gt_psnr"] - rgba_acc["ref_gt_psnr"]

        task_points[task] = [
            {"label": "TexRGBA64 (tex2D U16)", "short": "TexRGBA64 (U16)", "x": get_p1_cuda_lat("tex_rgba_64", "tex2d_bilin_u16"), "y": mp("tex_rgba_64") + d_rgba, "dx": 7, "dy": -6},
            {"label": "TexSc128 (tex2D FP32)", "short": "TexSc128", "x": get_p1_cuda_lat("tex_scalar_128", "tex2d_bilin_fp32"), "y": mp("tex_scalar_128"), "dx": 7, "dy": -4},
            {"label": "Mesh128 (CUDA bary)", "short": "Mesh128", "x": get_p1_cuda_lat("mesh_reg_128", "cuda_sw_barycentric"), "y": mp("mesh_reg_128"), "dx": 7, "dy": 11},
            {"label": "MultiRes (tex2D U16 fused)", "short": "MultiRes (tex2D U16)", "x": mr_u16_lat, "y": mp("tex_multires") + d_mr, "dx": 7, "dy": -6 if task == "S4" else 11},
            {"label": "MultiRes (PyTorch eager)", "short": "MultiRes (PT)", "x": get_p1_pt_lat("tex_multires", "pytorch_fp32"), "y": mp("tex_multires"), "dx": -7, "dy": 12},
            {"label": "MLP-ReLU (Triton FP16)", "short": "MLP-ReLU (Triton)", "x": get_p1_pt_lat("mlp_relu_16k", "triton_fused_fp16"), "y": mp("mlp_relu_16k"), "dx": 7, "dy": 4},
            {"label": "Fourier-MLP (PyTorch FP16)", "short": "Fourier-MLP", "x": get_p1_pt_lat("mlp_fourier_16k", "pytorch_fp16"), "y": mp("mlp_fourier_16k"), "dx": -7, "dy": 11},
            {"label": "SIREN (PyTorch FP16)", "short": "SIREN", "x": get_p1_pt_lat("siren_16k", "pytorch_fp16"), "y": mp("siren_16k"), "dx": -7, "dy": -6},
        ]

    svg_path = Path("results/phase3/pareto_s1_s4_v2.svg")
    make_svg(task_points, svg_path)
    print(f"Wrote {svg_path}")

    # Build Phase 3 Markdown Report
    md = []
    md.append("# Phase 3 (§7) Report — Fused Native CUDA `tex2D` MultiRes, Backward Scatter-Add & Full Training Speed\n")
    md.append("**Date:** 2026-12-08  ")
    md.append("**Hardware:** NVIDIA GeForce RTX 4070 Ti SUPER (`sm_89`, 16 GB) · `nvcc 12.5` · PyTorch `2.12.1+cu130`  ")
    md.append("**Updated Pareto Plot:** [pareto_s1_s4_v2.svg](file:///home/rudy/repos/misc/texel/results/phase3/pareto_s1_s4_v2.svg)  ")
    md.append("**Raw Data:** [cuda_phase3.json](file:///home/rudy/repos/misc/texel/results/phase3/cuda_phase3.json) · [pytorch_train_step.json](file:///home/rudy/repos/misc/texel/results/phase3/pytorch_train_step.json)\n")

    md.append("---\n")
    md.append("## 1. Fused Native CUDA `tex2D` MultiRes Forward (`16²/32²/48²×4 + MLP 12→32→1`)\n")
    md.append("- `cuobjdump -sass` confirms **3 back-to-back hardware `TEX.SCR.LL` instructions** inside `k_tex2d_multires_fwd`, with the `12→32→1` readout (`449` floats = `1.8 KB`) held in `__constant__` memory and executed entirely in registers.")
    md.append("- For `UNORM16` (`30.4 KB` total model size), affine dequantization (`scale`, `offset`) is folded algebraically into `W1` and `b1` for **zero extra runtime ops**.\n")

    md.append("### Inference Latency (`N = 1,048,576` random queries)")
    md.append("| Backend | Median GPU ms | Throughput | Speedup vs PyTorch | Speedup vs Triton-MLP | Speedup vs SIREN |")
    md.append("|---|---:|---:|---:|---:|---:|")
    pt_mr = get_p1_pt_lat("tex_multires", "pytorch_fp32")
    tr_mlp = get_p1_pt_lat("mlp_relu_16k", "triton_fused_fp16")
    pt_sir = get_p1_pt_lat("siren_16k", "pytorch_fp16")
    for lbl, ms in [
        ("PyTorch eager `F.grid_sample` FP32", pt_mr),
        ("Fused CUDA SW bilinear + const MLP", mr_sw_lat),
        ("Fused native `tex2D` FP32 + const MLP", mr_f32_lat),
        ("**Fused native `tex2D` UNORM16 + const MLP (30 KB)**", mr_u16_lat),
    ]:
        gq = (1048576 / (ms * 1e-3)) / 1e9
        md.append(f"| {lbl} | **{ms:.4f} ms** | **{gq:.2f} GQ/s** | {pt_mr/ms:.1f}× | {tr_mlp/ms:.1f}× | {pt_sir/ms:.1f}× |")

    md.append("\n### Accuracy on Trained `tex_multires` Weights (256×256 Dense Grid, Seed 0)")
    md.append("| Task | PyTorch Ref PSNR | `cuda_sw_fused` | `tex2d_fused_fp32` (ΔPSNR) | `tex2d_fused_u16` (ΔPSNR) |")
    md.append("|---|---:|---:|---:|---:|")
    for task in ["S1", "S2", "S3", "S4"]:
        sw = next(r for r in p3_cuda["multires_accuracy"] if r["task"] == task and r["backend"] == "cuda_sw_fused")
        f32 = next(r for r in p3_cuda["multires_accuracy"] if r["task"] == task and r["backend"] == "tex2d_fused_fp32")
        u16 = next(r for r in p3_cuda["multires_accuracy"] if r["task"] == task and r["backend"] == "tex2d_fused_u16")
        md.append(f"| {task} | {sw['ref_psnr']:.2f} dB | {sw['psnr']:.2f} dB (`0.000`) | {f32['psnr']:.2f} dB (`{f32['psnr']-f32['ref_psnr']:+.3f}`) | {u16['psnr']:.2f} dB (`{u16['psnr']-u16['ref_psnr']:+.3f}`) |")

    md.append("\n---\n")
    md.append("## 2. Backward Scatter-Add: Contention, Spatial Sorting & Warp Aggregation\n")
    md.append("Comparing plain `atomicAdd` on random vs Morton-sorted coordinates against `__match_any_sync` warp-aggregated scatter-add (`N = 1,048,576`, `C = 4`):\n")
    md.append("| Texture Size | `atomic_random` | `atomic_sorted` (Morton) | `warp_agg_sorted` (`__match_any_sync`) | Speedup vs Random / Sorted |")
    md.append("|---|---:|---:|---:|---:|")
    for S in [64, 256, 1024]:
        r_rnd = next(r["median_ms"] for r in p3_cuda["backward_contention"] if r["size"] == S and r["queries"] == 1048576 and r["kernel"] == "atomic_random")
        r_srt = next(r["median_ms"] for r in p3_cuda["backward_contention"] if r["size"] == S and r["queries"] == 1048576 and r["kernel"] == "atomic_sorted")
        r_wag = next(r["median_ms"] for r in p3_cuda["backward_contention"] if r["size"] == S and r["queries"] == 1048576 and r["kernel"] == "warp_agg_sorted")
        md.append(f"| `{S}×{S}` | {r_rnd:.4f} ms | {r_srt:.4f} ms ({r_rnd/r_srt:.2f}×) | **{r_wag:.4f} ms** | **{r_rnd/r_wag:.2f}× / {r_srt/r_wag:.2f}×** |")

    md.append("\n**Key systems insight:** Naively sorting queries into Morton order **hurts** plain `atomicAdd` (`0.54×–0.78×` slower on `64²–256²`) because adjacent threads in a warp collide on the exact same 2×2 texel cell. Adding **`__match_any_sync` warp-level reduction** turns that locality into a **`2.41×–3.62×` speedup** over random atomics (`4.5×–4.7×` over naive sorted atomics), with `5.96e-8` max FP32 difference.")

    md.append("\n---\n")
    md.append("## 3. Full Training Step Comparison — Answering Research Question #6\n")
    md.append("*Does the inference advantage survive backward propagation, Adam updates, and texture staging?*\n")
    md.append("| Model / Backend | `bs = 2,048` | `bs = 16,384` | `bs = 65,536` | `bs = 262,144` | Speedup @ 262K vs `MLP BF16` |")
    md.append("|---|---:|---:|---:|---:|---:|")

    def p3_pt_ms(m, b, bs):
        return next(r["median_ms"] for r in p3_pt["records"] if r["model"] == m and r["backend"] == b and r["batch"] == bs)

    def p3_cu_row(m, field, bs):
        return next(r[field] for r in p3_cuda["step_breakdown"] if r["model"] == m and r["batch"] == bs)

    mlp_bf16_262 = p3_pt_ms("mlp_relu_16k", "pytorch_bf16_amp", 262144)
    step_rows = [
        ("**`tex_rgba_64` Native CUDA (`tex2D` Array + Staging)**", [p3_cu_row("tex_rgba_64", "arr_total_ms", b) for b in [2048, 16384, 65536, 262144]]),
        ("`tex_rgba_64` Native CUDA (`tex2D` Pitch2D, zero staging)", [p3_cu_row("tex_rgba_64", "pitch_total_ms", b) for b in [2048, 16384, 65536, 262144]]),
        ("`tex_rgba_64` Native CUDA (SW bilinear)", [p3_cu_row("tex_rgba_64", "sw_total_ms", b) for b in [2048, 16384, 65536, 262144]]),
        ("**`tex_multires` Native CUDA (`tex2D` Array + Staging)**", [p3_cu_row("tex_multires", "arr_total_ms", b) for b in [2048, 16384, 65536, 262144]]),
        ("`tex_rgba_1024` (16 MB) Native CUDA (`Pitch2D`, zero staging)", [p3_cu_row("tex_rgba_1024", "pitch_total_ms", b) for b in [2048, 16384, 65536, 262144]]),
        ("`tex_rgba_1024` (16 MB) Native CUDA (`Array` + Staging)", [p3_cu_row("tex_rgba_1024", "arr_total_ms", b) for b in [2048, 16384, 65536, 262144]]),
        ("`tex_rgba_64` PyTorch eager FP32", [p3_pt_ms("tex_rgba_64", "pytorch_fp32", b) for b in [2048, 16384, 65536, 262144]]),
        ("`tex_multires` PyTorch eager FP32", [p3_pt_ms("tex_multires", "pytorch_fp32", b) for b in [2048, 16384, 65536, 262144]]),
        ("`mlp_relu_16k` PyTorch BF16 AMP", [p3_pt_ms("mlp_relu_16k", "pytorch_bf16_amp", b) for b in [2048, 16384, 65536, 262144]]),
        ("`mlp_relu_16k` PyTorch FP32", [p3_pt_ms("mlp_relu_16k", "pytorch_fp32", b) for b in [2048, 16384, 65536, 262144]]),
        ("`siren_16k` PyTorch BF16 AMP", [p3_pt_ms("siren_16k", "pytorch_bf16_amp", b) for b in [2048, 16384, 65536, 262144]]),
        ("`siren_16k` PyTorch FP32", [p3_pt_ms("siren_16k", "pytorch_fp32", b) for b in [2048, 16384, 65536, 262144]]),
    ]
    for lbl, vals in step_rows:
        sp = mlp_bf16_262 / vals[-1]
        md.append(f"| {lbl} | {vals[0]:.4f} ms | {vals[1]:.4f} ms | {vals[2]:.4f} ms | **{vals[3]:.4f} ms** | {sp:.1f}× |")

    md.append("\n---\n")
    md.append("## 4. Real 2,000-Step End-to-End Pure-CUDA Training (Hardware `tex2D` Forward + Surrogate Backward)\n")
    md.append("| Task | Model | Training Backend | 2,000-Step Wall Time | Speedup vs PyTorch | Held-Out Grid PSNR |")
    md.append("|---|---|---|---:|---:|---:|")
    for r in p3_cuda["e2e_training"]:
        pt_sec = mean(x["train_sec"] for x in tr_map[(r["task"], r["model"])])
        sp = (pt_sec * 1000.0) / r["total_ms"]
        md.append(f"| {r['task']} | `{r['model']}` | `{r['mode']}` | **{r['total_ms']:.1f} ms** ({r['ms_per_step']:.3f} ms/step) | **{sp:.1f}×** | **{r['grid_psnr']:.2f} dB** |")

    md.append("\n---\n")
    md.append("## 5. Honest Architectural Verdict (RQ #6)\n")
    md.append("1. **Training speedup survives — dramatically:** Full 2,000-step native CUDA training finishes in **`0.13–0.21 s`** for `tex_rgba_64` (**10.7×–18.5×** faster than PyTorch) and **`~1.0 s`** for `tex_multires` (**6.5×–6.8×** faster than PyTorch). At `bs = 262K`, `tex_rgba_64` trains **18.1× faster than BF16 AMP `mlp_relu_16k`** and **27.5× faster than BF16 AMP `siren_16k`**.")
    md.append("2. **Training *through* hardware-quantized `tex2D` forward + smooth surrogate backward converges cleanly:** `S1 tex_rgba_64` hit `65.42` vs `65.55 dB` (`-0.13 dB`), and `S4 tex_multires` actually hit **`37.38 dB`** (matching `siren_16k`'s `37.45 dB` while running **153× faster** at inference!).")
    md.append("3. **Keep the two speedup sources strictly distinct:**")
    md.append("   - **During training**, backward scatter-add and Adam dominate total step time; `Pitch2D` linear textures avoid the D2D staging copy (`0.334 ms` vs `0.388 ms` on `1024²`), and the `18×–53×` win over MLPs comes primarily from **sparse 4-texel local updates + fused CUDA kernels**, not from `tex2D` hardware units alone.")
    md.append("   - **During inference**, fusing `MultiRes` into hardware `tex2D` (`UNORM16`, `30 KB`) delivers a **`58.7×`** speedup over PyTorch (`2.08 ms → 0.0355 ms`, `29.5 GQ/s`), **`1.30×`** over tuned fused CUDA SW, **`17.1×`** over Triton-fused FP16 Tensor Core `mlp_relu_16k`, and **`153×`** over `siren_16k` with **`≤ 0.24 dB`** quantization delta (and only `-0.010 dB` on S4).")

    rep_path = Path("results/phase3/PHASE3_REPORT.md")
    rep_path.write_text("\n".join(md) + "\n")
    print(f"Wrote {rep_path}")


if __name__ == "__main__":
    main()
