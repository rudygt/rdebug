#!/usr/bin/env python3
"""Generate Phase 4 (§8) Pixel Byte-Patch Text SVG & Markdown Report."""

import json
from pathlib import Path


def main():
    res = json.loads(Path("results/pixel_text/pixel_text_results.json").read_text())["records"]
    cu = json.loads(Path("results/pixel_text/cuda_tex3d_eval.json").read_text())

    # 2-panel SVG: Left = Held-out Test BPB (lower is better); Right = Inference Throughput (MB/s @ bs=256)
    W, H = 1080, 460
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<style>',
        '  text { font-family: ui-sans-serif, system-ui, -apple-system, sans-serif; fill: #1e293b; }',
        '  .title { font-size: 17px; font-weight: 700; }',
        '  .sub { font-size: 11.5px; fill: #475569; }',
        '  .pt { font-size: 13.5px; font-weight: 700; }',
        '  .tk { font-size: 10px; fill: #64748b; }',
        '  .lb { font-size: 10.5px; font-weight: 600; }',
        '  .vl { font-size: 10.5px; font-weight: 700; }',
        '</style>',
        f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
        '<text x="20" y="28" class="title">§8 Pixel Byte-Patch Text Experiment (TinyShakespeare 1.1 MB, Context = 192 Bytes)</text>',
        '<text x="20" y="46" class="sub">3× speedup comes from 3-byte patching (T=64 vs 192), not RGB encoding: PatchEmbed+LocalAR gets the full 2.7× speedup while beating Pixel RGB by -1.20 bpb</text>',
    ]

    colors = {
        "ByteLM":             "#ec4899",
        "PatchEmbed_LocalAR": "#10b981",
        "Tex3D_RGB_LocalAR":  "#0ea5e9",
        "Pixel_RGB_LocalAR":  "#f59e0b",
        "Pixel_RGB_Indep":    "#ef4444",
    }
    order = ["ByteLM", "PatchEmbed_LocalAR", "Tex3D_RGB_LocalAR", "Pixel_RGB_LocalAR", "Pixel_RGB_Indep"]
    rmap = {r["model"]: r for r in res}

    # Left panel: Test BPB (lower is better)
    lx0, ly0, lw, lh = 165, 85, 340, 290
    lines.append(f'<rect x="{lx0}" y="{ly0}" width="{lw}" height="{lh}" fill="#f8fafc" stroke="#cbd5e1"/>')
    lines.append(f'<text x="{lx0 - 100}" y="{ly0 - 10}" class="pt">Held-Out Test Bits Per Byte (lower is better)</text>')
    for bv in [0, 1, 2, 3, 4]:
        px = lx0 + (bv / 4.3) * lw
        lines.append(f'<line x1="{px:.1f}" y1="{ly0}" x2="{px:.1f}" y2="{ly0 + lh}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{px:.1f}" y="{ly0 + lh + 15}" text-anchor="middle" class="tk">{bv}.0</text>')

    step = lh / len(order)
    for i, name in enumerate(order):
        r = rmap[name]
        cy = ly0 + i * step + 12
        bh = step - 24
        bw = (r["test_bpb"] / 4.3) * lw
        c = colors[name]
        lines.append(f'<text x="{lx0 - 8}" y="{cy + bh/2 + 4:.1f}" text-anchor="end" class="lb">{name}</text>')
        lines.append(f'<rect x="{lx0}" y="{cy:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{c}" rx="3"/>')
        lines.append(f'<text x="{lx0 + bw + 6:.1f}" y="{cy + bh/2 + 4:.1f}" class="vl" fill="{c}">{r["test_bpb"]:.3f} bpb ({r["test_acc_pct"]:.1f}%)</text>')

    # Right panel: Inference Throughput (MB/s @ bs=256)
    rx0, ry0, rw, rh = 695, 85, 340, 290
    lines.append(f'<rect x="{rx0}" y="{ry0}" width="{rw}" height="{rh}" fill="#f8fafc" stroke="#cbd5e1"/>')
    lines.append(f'<text x="{rx0 - 95}" y="{ry0 - 10}" class="pt">Inference Throughput @ bs=256 (MB/s, higher is better)</text>')
    for mv in [0, 5, 10, 15, 20]:
        px = rx0 + (mv / 23.0) * rw
        lines.append(f'<line x1="{px:.1f}" y1="{ry0}" x2="{px:.1f}" y2="{ry0 + rh}" stroke="#e2e8f0" stroke-dasharray="3,3"/>')
        lines.append(f'<text x="{px:.1f}" y="{ry0 + rh + 15}" text-anchor="middle" class="tk">{mv} MB/s</text>')

    base_inf = rmap["ByteLM"]["inf_mb_s_bs256"]
    for i, name in enumerate(order):
        r = rmap[name]
        cy = ry0 + i * step + 12
        bh = step - 24
        bw = (r["inf_mb_s_bs256"] / 23.0) * rw
        c = colors[name]
        lines.append(f'<text x="{rx0 - 8}" y="{cy + bh/2 + 4:.1f}" text-anchor="end" class="lb">{name}</text>')
        lines.append(f'<rect x="{rx0}" y="{cy:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{c}" rx="3"/>')
        lines.append(f'<text x="{rx0 + bw + 6:.1f}" y="{cy + bh/2 + 4:.1f}" class="vl" fill="{c}">{r["inf_mb_s_bs256"]:.1f} MB/s ({r["inf_mb_s_bs256"]/base_inf:.2f}×)</text>')

    lines.append(
        f'<text x="20" y="{H - 22}" class="sub">Hardware note: Native CUDA tex3D (UNORM16) tokenizes raw UTF-8 triplets at '
        f'{cu["bench_1m_u16_gbps_utf8"]:.1f} GB/s (rms={cu["u16_rms"]:.2e}), but ASCII [a-z] jams into ~3.1³ cells (0.1% of the 32³ RGB cube).</text>'
    )
    lines.append('</svg>')
    Path("results/pixel_text/pixel_text_summary.svg").write_text("\n".join(lines))

    # Write Markdown Report
    md = []
    md.append("# §8 Pixel-Inspired Byte-Patch Text Experiment (TinyShakespeare 1.1 MB)\n")
    md.append("**Date:** 2026-12-08  ")
    md.append("**Dataset:** `tinyshakespeare.txt` (`1,003,854` train / `55,767` val / `55,770` test bytes — ~2,000× larger than Pixel's 512-sentence toy set), 192-byte context (`T = 192` bytes vs `T = 64` 3-byte patches), 4-layer causal Transformer (`d=192`, 6 heads, BF16 AMP, 1,200 steps, `bs=64`).  ")
    md.append("**Figure:** [pixel_text_summary.svg](file:///home/rudy/repos/misc/texel/results/pixel_text/pixel_text_summary.svg)  ")
    md.append("**Code & Data:** [pixel_text_exp.py](file:///home/rudy/repos/misc/texel/src/raster_learning/pixel_text_exp.py) · [pixel_tex3d_bench.cu](file:///home/rudy/repos/misc/texel/native/cuda_texture/pixel_tex3d_bench.cu) · [pixel_text_results.json](file:///home/rudy/repos/misc/texel/results/pixel_text/pixel_text_results.json) · [cuda_tex3d_eval.json](file:///home/rudy/repos/misc/texel/results/pixel_text/cuda_tex3d_eval.json)\n")

    md.append("---\n")
    md.append("## 1. Quantitative Comparison\n")
    md.append("| Model | Seq Len | Params | Test BPB (↓) | Byte Acc (↑) | Valid UTF-8 | Train Time (MB/s) | Inf @ bs=256 (Speedup) |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for name in order:
        r = rmap[name]
        tlen = 192 if name == "ByteLM" else 64
        sp = r["inf_mb_s_bs256"] / base_inf
        md.append(
            f"| `{name}` | {tlen} | {r['params']/1e6:.2f}M | **{r['test_bpb']:.3f}** | {r['test_acc_pct']:.1f}% | "
            f"{r['utf8_valid_pct']:.0f}% | {r['train_sec']:.2f}s ({r['train_mb_s']:.2f}) | {r['inf_mb_s_bs256']:.1f} MB/s (**{sp:.2f}×**) |"
        )

    md.append("\n## 2. Generated Samples (Temp = 0.8, Held-Out Prompts)\n")
    for name in order:
        md.append(f"- **`{name}`** (`{rmap[name]['test_bpb']:.3f} bpb`): `\"{rmap[name]['sample']}\"`")

    md.append("\n## 3. Native CUDA `tex3D` RGB-Cube Tokenizer Verification\n")
    md.append(f"- Verified on all `{cu['n_triplets']:,}` held-out Shakespeare 3-byte RGB triplets against PyTorch trilinear `grid_sample`:")
    md.append(f"  - `tex3D FP32`: `rms = {cu['fp32_rms']:.3e}`, `max_abs = {cu['fp32_max']:.3e}`, throughput **`{cu['bench_1m_fp32_gbps_utf8']:.1f} GB/s`** UTF-8 text (`{cu['bench_1m_fp32_ms']:.4f} ms` for 3.15 MB).")
    md.append(f"  - `tex3D UNORM16`: `rms = {cu['u16_rms']:.3e}`, `max_abs = {cu['u16_max']:.3e}`, throughput **`{cu['bench_1m_u16_gbps_utf8']:.1f} GB/s`** UTF-8 text (`{cu['bench_1m_u16_ms']:.4f} ms` for 3.15 MB).")

    md.append("\n## 4. What This Proves About *Pixel* & RGB Byte Packing\n")
    md.append("1. **The `2.7×–3.0×` inference speedup comes purely from 3-byte sequence patching (`T=64` vs `192`), NOT from RGB encoding:** `PatchEmbed_LocalAR` achieves the exact same `17.5 MB/s` (`2.69×`) throughput as RGB packing.")
    md.append("2. **Independent 3-byte prediction (`Pixel_RGB_Indep`) destroys language modeling (`3.863 bpb`, `+1.48 bpb` worse than `ByteLM`)** — adding a local autoregressive 3-byte decoder immediately recovers **`-0.885 bpb`** (`3.863 → 2.978 bpb`).")
    md.append("3. **Even with hardware `tex3D` running at `191 GB/s`, mapping raw ASCII bytes into RGB coordinates hurts text by `+0.31 bpb` (`2.976` vs `2.665` for `PatchEmbed_LocalAR`):** Lowercase ASCII `[a–z]` (`97–122`) jams into only `10%` of each axis (`~3.1³ = 30` texels = `0.1%` of a `32³` RGB cube), blurring unrelated characters together under an inappropriate Euclidean smoothness prior.")

    Path("results/pixel_text/PIXEL_TEXT_REPORT.md").write_text("\n".join(md) + "\n")
    print("Wrote results/pixel_text/pixel_text_summary.svg and results/pixel_text/PIXEL_TEXT_REPORT.md")


if __name__ == "__main__":
    main()
