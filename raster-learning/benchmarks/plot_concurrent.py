#!/usr/bin/env python3
"""Generate SVG visualization & Markdown report for §7 Concurrent Compute (RQ #7)."""

import json
from pathlib import Path


def main():
    data = json.loads(Path("results/phase3/concurrent_compute.json").read_text())
    s_recs = [r for r in data["stream_overlap"] if not r["name"].startswith("pipe8_")]
    p_recs = [r for r in data["stream_overlap"] if r["name"].startswith("pipe8_")]
    i_recs = data["intra_sm_overlap"]

    # Build clean 2-panel SVG: Left = Cross-Stream Overlap % vs SM Occupancy; Right = Intra-SM Interleaved Speedup
    W, H = 1120, 520
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<style>',
        '  text { font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; fill: #1e293b; }',
        '  .title { font-size: 17px; font-weight: 700; }',
        '  .sub { font-size: 11.5px; fill: #475569; }',
        '  .pt { font-size: 13.5px; font-weight: 700; }',
        '  .tk { font-size: 10px; fill: #64748b; }',
        '  .lb { font-size: 10px; font-weight: 600; }',
        '  .vl { font-size: 10px; font-weight: 700; }',
        '</style>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="20" y="28" class="title">§7 Concurrent Compute (RQ #7): Tensor Core HMMA + Hardware tex2D Overlap (RTX 4070 Ti SUPER)</text>',
        '<text x="20" y="46" class="sub">Left: Cross-stream overlap drops from 100% → 18% as GEMM saturates SM slots · Right: Intra-SM warp-interleaved HMMA+TEX achieves 97.6%–99.1% overlap (up to 1.76×)</text>',
    ]

    # Left panel: horizontal bars of Overlap % for Cross-Stream (CUDA Graph)
    lx0, ly0, lw, lh = 215, 85, 340, 360
    lines.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" fill="#f8fafc" stroke="#cbd5e1"/>')
    lines.append(f'<text x="{lx0 - 150}" y="{ly0 - 10}" class="pt">Cross-Stream Overlap % (CUDA Graph, 2 Streams)</text>')

    for pct in [0, 25, 50, 75, 100]:
        px = lx0 + (pct / 110.0) * lw
        lines.append(f'<line x1="{px:.1f}" y1="{ly0}" x2="{px:.1f}" y2="{ly0 + lh}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{px:.1f}" y="{ly0 + lh + 16}" text-anchor="middle" class="tk">{pct}%</text>')

    short_names = [
        ("partial_sm_gemm256_k4096_L2",   "GEMM 256 (16 blks) + L2"),
        ("partial_sm_gemm512_k4096_DRAM", "GEMM 512 (64 blks) + DRAM"),
        ("partial_sm_gemm512_k4096_L2",   "GEMM 512 (64 blks) + L2"),
        ("matched_gemm1024_k4096_tex1024","GEMM 1024 (256 blks) + L2"),
        ("matched_gemm1024_k4096_tex256", "GEMM 1024 (256 blks) + 1MB"),
        ("matched_gemm1024_k4096_tex4096","GEMM 1024 (256 blks) + DRAM"),
        ("full_gpu_gemm2048_tex1024_L2",  "GEMM 2048 (1024 blks) + L2"),
        ("full_gpu_gemm2048_tex4096_DRAM","GEMM 2048 (1024 blks) + DRAM"),
    ]
    rec_map = {r["name"]: r for r in s_recs}
    rh_step = lh / len(short_names)
    for i, (key, lbl) in enumerate(short_names):
        r = rec_map[key]
        ov = min(107.0, max(0.0, r["overlap_pct"]))
        cy = ly0 + i * rh_step + 10
        bh = rh_step - 18
        bw = (ov / 110.0) * lw
        col = "#0ea5e9" if ov >= 75 else ("#f59e0b" if ov >= 40 else "#ef4444")
        lines.append(f'<text x="{lx0 - 8}" y="{cy + bh/2 + 4:.1f}" text-anchor="end" class="lb">{lbl}</text>')
        lines.append(f'<rect x="{lx0}" y="{cy:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{col}" rx="3"/>')
        lines.append(f'<text x="{lx0 + bw + 5:.1f}" y="{cy + bh/2 + 4:.1f}" class="vl" fill="{col}">{r["overlap_pct"]:.0f}% ({r["speedup_graph"]:.2f}×)</text>')

    # Right panel: Stacked Sum (HMMA + TEX) vs Interleaved bar chart
    rx0, ry0, rw, rh = 650, 85, 440, 360
    lines.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" fill="#f8fafc" stroke="#cbd5e1"/>')
    lines.append(f'<text x="{rx0}" y="{ry0 - 10}" class="pt">Intra-SM Interleaved HMMA + TEX (ms, lower is better)</text>')

    max_ms = 2.0
    def sy(v):
        return ry0 + rh - (v / max_ms) * rh

    for mv in [0.0, 0.5, 1.0, 1.5, 2.0]:
        py = sy(mv)
        lines.append(f'<line x1="{rx0}" y1="{py:.1f}" x2="{rx0 + rw}" y2="{py:.1f}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{rx0 - 6}" y="{py + 3.5:.1f}" text-anchor="end" class="tk">{mv:.1f} ms</text>')

    i_labels = ["256² L2\n(16:1)", "1024² L2\n(16:1)", "1024² L2\n(32:1)", "4096² DRAM\n(64:1)"]
    gw = rw / len(i_recs)
    bw = 30
    for idx, r in enumerate(i_recs):
        cx = rx0 + (idx + 0.5) * gw
        # Left bar: stacked HMMA + TEX sequential sum
        bx1 = cx - bw - 3
        y_top_tex = sy(r["t_sum_ms"])
        y_mid = sy(r["t_hmma_ms"])
        y_bot = sy(0.0)
        lines.append(f'<rect x="{bx1:.1f}" y="{y_mid:.1f}" width="{bw}" height="{y_bot - y_mid:.1f}" fill="#ec4899" rx="2"/>')
        lines.append(f'<rect x="{bx1:.1f}" y="{y_top_tex:.1f}" width="{bw}" height="{y_mid - y_top_tex:.1f}" fill="#38bdf8" rx="2"/>')
        lines.append(f'<text x="{bx1 + bw/2:.1f}" y="{y_top_tex - 4:.1f}" text-anchor="middle" class="tk">{r["t_sum_ms"]:.2f}</text>')

        # Right bar: Interleaved fused kernel
        bx2 = cx + 3
        y_int = sy(r["t_interleaved_ms"])
        lines.append(f'<rect x="{bx2:.1f}" y="{y_int:.1f}" width="{bw}" height="{y_bot - y_int:.1f}" fill="#10b981" rx="2"/>')
        lines.append(f'<text x="{bx2 + bw/2:.1f}" y="{y_int - 4:.1f}" text-anchor="middle" class="vl" fill="#059669">{r["t_interleaved_ms"]:.2f} ({r["speedup"]:.2f}×)</text>')

        parts = i_labels[idx].split("\n")
        lines.append(f'<text x="{cx:.1f}" y="{ry0 + rh + 16}" text-anchor="middle" class="lb">{parts[0]}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{ry0 + rh + 29}" text-anchor="middle" class="tk">{parts[1]}</text>')

    # Legend
    leg = [("#ec4899", "HMMA standalone"), ("#38bdf8", "TEX standalone (stacked sum)"), ("#10b981", "Intra-SM Interleaved (97.6%–99.1% overlap)")]
    lx = rx0
    for i, (c, txt) in enumerate(leg):
        x = lx + (i % 2) * 210
        y = ry0 + rh + 54 + (i // 2) * 18
        lines.append(f'<rect x="{x}" y="{y - 9}" width="11" height="10" fill="{c}" rx="2"/>')
        lines.append(f'<text x="{x + 15}" y="{y}" class="tk" fill="#1e293b">{txt}</text>')

    lines.append('</svg>')
    Path("results/phase3/concurrent_overlap.svg").write_text("\n".join(lines))

    # Write Markdown Report
    md = []
    md.append("# §7 Concurrent Compute Report — Tensor Core (`HMMA`) + Texture (`tex2D`) Overlap (RQ #7)\n")
    md.append("**Date:** 2026-12-08  ")
    md.append("**Hardware:** NVIDIA GeForce RTX 4070 Ti SUPER (`sm_89`, 66 SMs, 48 MB L2, 672 GB/s)  ")
    md.append("**Figure:** [concurrent_overlap.svg](file:///home/rudy/repos/misc/texel/results/phase3/concurrent_overlap.svg)  ")
    md.append("**Source & Data:** [concurrent_compute.cu](file:///home/rudy/repos/misc/texel/native/cuda_texture/concurrent_compute.cu) · [concurrent_compute.json](file:///home/rudy/repos/misc/texel/results/phase3/concurrent_compute.json)\n")
    md.append("**Verification:** `cuobjdump -sass` confirmed hardware `HMMA.16816.F32` (Tensor Cores) and `TEX.SCR.LL` (Texture Units) in all kernels; every concurrent/interleaved run verified identical outputs against standalone baselines (`OK`).\n")

    md.append("---\n")
    md.append("## 1. Intra-SM Warp-Level Overlap (Fused `HMMA` + `TEX` in the Same Warp)\n")
    md.append("| Texture Working Set | HMMA/TEX Ratio | `HMMA` Only | `TEX` Only | Sequential Sum | **Interleaved Fused** | **Speedup** | **Overlap Efficiency** |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    ratios = [16, 16, 32, 64]
    for r, rat in zip(i_recs, ratios):
        tier = "DRAM (256 MB)" if r["tex_size"] == 4096 else ("L2 (16 MB)" if r["tex_size"] == 1024 else "L2 (1 MB)")
        md.append(
            f"| `{r['tex_size']}²` {tier} | `{rat}:1` | {r['t_hmma_ms']:.3f} ms | {r['t_tex_ms']:.3f} ms | "
            f"{r['t_sum_ms']:.3f} ms | **{r['t_interleaved_ms']:.3f} ms** | **{r['speedup']:.2f}×** | **{r['overlap_pct']:.1f}%** |"
        )

    md.append("\n**Key finding:** Inside an Ada Lovelace SM, the Tensor Core (`HMMA`) pipeline and the Texture (`L1TEX`) pipeline are **genuinely independent hardware units** — interleaving them achieves **`97.6%–99.1%` overlap efficiency** (up to **`1.76×` speedup**, out of a theoretical `1.77×` ceiling when `T_HMMA = 0.488 ms` and `T_TEX = 0.634 ms`), whether `TEX` is L2-resident or DRAM-bound (`4096²`), and regardless of which pipeline is the critical path (`16:1` TEX-bound or `32:1` HMMA-bound)!\n")

    md.append("---\n")
    md.append("## 2. Cross-Stream & CUDA Graph Overlap (Separate GEMM & `tex2D` Kernels)\n")
    md.append("| Workload (Blocks) | `GEMM` Only | `TEX` Only | Sequential | 2-Stream | CUDA Graph | Speedup (Graph) | Overlap % |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in s_recs:
        blks = (r["gemm_m"] // 64) ** 2
        md.append(
            f"| `{r['name']}` (`{blks}` blks) | {r['t_gemm_ms']:.3f} ms ({r['gemm_tflops']:.0f} TF) | {r['t_tex_ms']:.3f} ms | "
            f"{r['t_seq_ms']:.3f} ms | {r['t_2stream_ms']:.3f} ms | **{r['t_graph_ms']:.3f} ms** | **{r['speedup_graph']:.2f}×** | {r['overlap_pct']:.1f}% |"
        )

    md.append("\n### 8-Stage Pipeline (`Seq8` vs `Pipe8` across 2 streams)")
    for r in p_recs:
        md.append(f"- `{r['name']}`: `Seq8 = {r['t_seq_ms']:.3f} ms` → `Pipe8 = {r['t_2stream_ms']:.3f} ms` (**`{r['speedup_2s']:.2f}×`**)")

    md.append("\n---\n")
    md.append("## 3. Answer to Research Question #7\n")
    md.append("- **YES — Tensor Cores and Texture Units CAN execute simultaneously at ~98–99% overlap efficiency**, *but* **how you schedule them determines everything:**")
    md.append("  1. **Cross-stream concurrency fails at full GPU occupancy (`18%–25%` overlap, `1.03×`):** Full-grid GEMMs (`2048²` = `1,024` blocks across `66` SMs) occupy all SM block slots wave-by-wave, starving the second stream even though the texture units are sitting idle inside those SMs. Only partial-SM kernels (`16–64` blocks) get high cross-stream overlap (`76%–107%`, `1.13×–1.49×`).")
    md.append("  2. **Intra-SM fusion (`HMMA` + `TEX` interleaved in one kernel or warp-specialized block) unlocks true dual-engine execution (`97.6%–99.1%` overlap, up to `1.76×` speedup):** Issuing `TEX.SCR.LL` and `HMMA.16816.F32` inside the same SM hides virtually 100% of the shorter pipeline's latency — directly validating fused hybrid Tensor-Core + Texture layers (like a fused `WMMA` projection + `tex2D` feature lookup + `WMMA` readout)!")

    Path("results/phase3/CONCURRENT_REPORT.md").write_text("\n".join(md) + "\n")
    print("Wrote results/phase3/concurrent_overlap.svg and results/phase3/CONCURRENT_REPORT.md")


if __name__ == "__main__":
    main()
