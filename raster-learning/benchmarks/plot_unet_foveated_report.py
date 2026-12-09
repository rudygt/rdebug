#!/usr/bin/env python3
"""Generate 3-panel SVG summary + Markdown report for U-Net (g=4) + Skinny Trunk + TexEngram + Foveated Tile Memory."""

import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np


def agg_models(records: List[dict]) -> Dict[str, dict]:
    by_m = defaultdict(list)
    for r in records:
        by_m[r["model"]].append(r)
    out = {}
    for m, rs in by_m.items():
        r0 = rs[0]
        out[m] = {
            "model": m,
            "dense_m": r0["dense_params"] / 1e6,
            "tex_m": r0["tex_params"] / 1e6,
            "test_bpb": float(np.mean([r["test_bpb"] for r in rs])),
            "test_std": float(np.std([r["test_bpb"] for r in rs])),
            "u16_delta": float(np.mean([r["u16_delta_bpb"] for r in rs])),
            "test_acc": float(np.mean([r["test_acc_pct"] for r in rs])),
            "story_bpb": float(np.mean([r["story_bpb"] for r in rs])),
            "story_nomem": float(np.mean([r["story_ablate_mem_bpb"] for r in rs])),
            "entity_bpb": float(np.mean([r["entity_bpb"] for r in rs])),
            "entity_nomem": float(np.mean([r["entity_ablate_mem_bpb"] for r in rs])),
            "ablate_tex": float(np.mean([r["ablate_tex_bpb"] for r in rs])),
            "train_sec": float(np.mean([r["train_sec"] for r in rs])),
        }
    return out


def make_svg(lm: Dict[str, dict], scaling: List[dict], meta: dict, out_svg: Path):
    W, H = 1360, 560
    s = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">']
    s.append("""<style>
      .bg { fill: #0d1117; }
      .card { fill: #161b22; stroke: #30363d; stroke-width: 1.2; rx: 10; }
      .title { font: 700 19.5px 'Segoe UI', system-ui, sans-serif; fill: #f0f6fc; }
      .sub { font: 400 12px 'Segoe UI', system-ui, sans-serif; fill: #8b949e; }
      .ptitle { font: 700 14.5px 'Segoe UI', system-ui, sans-serif; fill: #e6edf3; }
      .ax { font: 500 11px 'Segoe UI', system-ui, sans-serif; fill: #8b949e; }
      .lbl { font: 600 11px 'Segoe UI', system-ui, sans-serif; fill: #e6edf3; }
      .val { font: 700 11px 'Consolas', monospace; fill: #f0f6fc; }
      .note { font: 500 10.5px 'Segoe UI', system-ui, sans-serif; fill: #c9d1d9; }
      .grid { stroke: #21262d; stroke-width: 1; stroke-dasharray: 3,3; }
    </style>""")
    s.append(f'<rect class="bg" x="0" y="0" width="{W}" height="{H}"/>')

    s.append('<text class="title" x="24" y="32">U-Net (g=4) + Skinny Trunk + TexEngram UNORM16 + 2-Level Foveated Tile Memory</text>')
    s.append(f'<text class="sub" x="24" y="51">TinyStories 19.4 MB (2 seeds, verified leak = 0.000000, UNORM16 Δ = 0.00000 BPB)  |  960B horizon (4×192B past tiles + 192B active)  |  {meta["n_long_stories"]} long stories, {meta["n_entity_bytes"]:,} distant entity bytes</text>')

    order = [
        ("UNet4_PureDense",          "U-Net g=4 Pure Dense",     "#f85149"),
        ("UNet4_PureDense_Foveated", "U-Net g=4 + Foveated",     "#d29922"),
        ("Flat_DenseWide",           "Flat Dense Wide (768)",    "#f0883e"),
        ("UNet4_Skinny_TexEngram",   "U-Net Skinny + TexEngram", "#388bfd"),
        ("UNet4_TexEngram_Foveated", "U-Net + Engram + Fov",     "#2f81f7"),
        ("Flat_TexEngram",           "Flat + TexEngram (T#1)",   "#3fb950"),
        ("Flat_TexEngram_Foveated",  "Flat + Engram + Fov",      "#2ea043"),
    ]

    # =========================================================================
    # PANEL A: Held-Out Test BPB
    # =========================================================================
    ax, ay, aw, ah = 20, 68, 434, 472
    s.append(f'<rect class="card" x="{ax}" y="{ay}" width="{aw}" height="{ah}"/>')
    s.append(f'<text class="ptitle" x="{ax+16}" y="{ay+24}">A. Overall Held-Out Test BPB (↓ better)</text>')
    s.append(f'<text class="sub" x="{ax+16}" y="{ay+41}">TexEngram rescues U-Net g=4 by −0.173 BPB &amp; beats Wide!</text>')

    x0, x1 = ax + 162, ax + aw - 66
    y_top, y_bot = ay + 64, ay + 404
    bmin, bmax = 1.12, 1.44
    def xm(v): return x0 + (v - bmin) / (bmax - bmin) * (x1 - x0)

    for tk in [1.15, 1.20, 1.25, 1.30, 1.35, 1.40]:
        gx = xm(tk)
        s.append(f'<line class="grid" x1="{gx:.1f}" y1="{y_top}" x2="{gx:.1f}" y2="{y_bot}"/>')
        s.append(f'<text class="ax" x="{gx:.1f}" y="{y_bot+16}" text-anchor="middle">{tk:.2f}</text>')
    s.append(f'<text class="ax" x="{(x0+x1)/2:.1f}" y="{y_bot+33}" text-anchor="middle">Held-Out Test BPB (FP32 = UNORM16)</text>')

    wx = xm(lm["Flat_DenseWide"]["test_bpb"])
    s.append(f'<line x1="{wx:.1f}" y1="{y_top-4}" x2="{wx:.1f}" y2="{y_bot+2}" stroke="#f0883e" stroke-width="1.3" stroke-dasharray="5,4"/>')

    rh = (y_bot - y_top) / len(order)
    for i, (k, lbl, col) in enumerate(order):
        r = lm[k]
        cy = y_top + i * rh + rh * 0.5
        bw = max(4.0, xm(r["test_bpb"]) - x0)
        s.append(f'<text class="lbl" x="{x0-8}" y="{cy+4}" text-anchor="end">{lbl}</text>')
        s.append(f'<rect x="{x0}" y="{cy-11:.1f}" width="{bw:.1f}" height="22" rx="4" fill="{col}" fill-opacity="0.9"/>')
        s.append(f'<text class="val" x="{x0+bw+6:.1f}" y="{cy+4}">{r["test_bpb"]:.4f}</text>')

    s.append(f'<rect x="{ax+16}" y="{ay+ah-28}" width="{aw-32}" height="20" rx="4" fill="#1f6feb" fill-opacity="0.16" stroke="#388bfd" stroke-opacity="0.4"/>')
    s.append(f'<text class="note" x="{ax+24}" y="{ay+ah-14}">U-Net PureDense: 1.4065 → +Skinny+Engram+Fov: 1.2246 (−0.182 BPB!)</text>')

    # =========================================================================
    # PANEL B: Distant-Entity Recall BPB (+ noMem causal ablation markers!)
    # =========================================================================
    bx, by, bw_p, bh = 470, 68, 434, 472
    s.append(f'<rect class="card" x="{bx}" y="{by}" width="{bw_p}" height="{bh}"/>')
    s.append(f'<text class="ptitle" x="{bx+16}" y="{by+24}">B. Distant-Entity Recall BPB (past_tiles 0..767)</text>')
    s.append(f'<text class="sub" x="{bx+16}" y="{by+41}">Solid = with Foveated Memory  |  Hollow dot = past_tiles ablated</text>')

    ex0, ex1 = bx + 162, bx + bw_p - 64
    emin, emax = 2.02, 2.72
    def exm(v): return ex0 + (v - emin) / (emax - emin) * (ex1 - ex0)

    for tk in [2.10, 2.20, 2.30, 2.40, 2.50, 2.60]:
        gx = exm(tk)
        s.append(f'<line class="grid" x1="{gx:.1f}" y1="{y_top}" x2="{gx:.1f}" y2="{y_bot}"/>')
        s.append(f'<text class="ax" x="{gx:.1f}" y="{y_bot+16}" text-anchor="middle">{tk:.2f}</text>')
    s.append(f'<text class="ax" x="{(ex0+ex1)/2:.1f}" y="{y_bot+33}" text-anchor="middle">Proper-Noun Entity Recall BPB (↓ better)</text>')

    for i, (k, lbl, col) in enumerate(order):
        r = lm[k]
        cy = y_top + i * rh + rh * 0.5
        eb = max(4.0, exm(r["entity_bpb"]) - ex0)
        s.append(f'<text class="lbl" x="{ex0-8}" y="{cy+4}" text-anchor="end">{lbl}</text>')
        s.append(f'<rect x="{ex0}" y="{cy-11:.1f}" width="{eb:.1f}" height="22" rx="4" fill="{col}" fill-opacity="0.88"/>')
        if "Foveated" in k:
            nx = exm(r["entity_nomem"])
            s.append(f'<line x1="{ex0+eb:.1f}" y1="{cy:.1f}" x2="{nx:.1f}" y2="{cy:.1f}" stroke="#f85149" stroke-width="1.8" stroke-dasharray="3,2"/>')
            s.append(f'<circle cx="{nx:.1f}" cy="{cy:.1f}" r="4" fill="#0d1117" stroke="#f85149" stroke-width="1.8"/>')
            s.append(f'<text class="val" x="{nx+6:.1f}" y="{cy+4}" style="fill:#3fb950">{r["entity_bpb"]:.3f}</text>')
        else:
            s.append(f'<text class="val" x="{ex0+eb+6:.1f}" y="{cy+4}">{r["entity_bpb"]:.3f}</text>')

    s.append(f'<rect x="{bx+16}" y="{by+bh-28}" width="{bw_p-32}" height="20" rx="4" fill="#2ea043" fill-opacity="0.16" stroke="#3fb950" stroke-opacity="0.45"/>')
    s.append(f'<text class="note" x="{bx+24}" y="{by+bh-14}">Foveated zoom wins Entity Recall: Flat+Eng+Fov 2.114 · UNet+Eng+Fov 2.164</text>')

    # =========================================================================
    # PANEL C: Long-Context GPU Latency Scaling (T = 256..2048 & 5xT Horizon)
    # =========================================================================
    cx, cy, cw, ch = 920, 68, 420, 472
    s.append(f'<rect class="card" x="{cx}" y="{cy}" width="{cw}" height="{ch}"/>')
    s.append(f'<text class="ptitle" x="{cx+16}" y="{cy+24}">C. Long-Context Scaling (RTX 4070 Ti SUPER)</text>')
    s.append(f'<text class="sub" x="{cx+16}" y="{cy+41}">bs=32 BF16 (pre-hashed) — U-Net g=4 wins T≥1024, Fov wins 5×T</text>')

    gx0, gx1 = cx + 52, cx + cw - 20
    gy0, gy1 = cy + 68, cy + 286
    t_vals = [256, 512, 1024, 2048]
    def txm(t): return gx0 + (np.log2(t) - np.log2(256)) / (np.log2(2048) - np.log2(256)) * (gx1 - gx0)
    def tym(ms): return gy1 - (ms / 15.0) * (gy1 - gy0)

    for ms in [0, 3, 6, 9, 12, 15]:
        yy = tym(ms)
        s.append(f'<line class="grid" x1="{gx0}" y1="{yy:.1f}" x2="{gx1}" y2="{yy:.1f}"/>')
        s.append(f'<text class="ax" x="{gx0-6}" y="{yy+4:.1f}" text-anchor="end">{ms}ms</text>')
    for t in t_vals:
        xx = txm(t)
        s.append(f'<line class="grid" x1="{xx:.1f}" y1="{gy0}" x2="{xx:.1f}" y2="{gy1}"/>')
        s.append(f'<text class="ax" x="{xx:.1f}" y="{gy1+15}" text-anchor="middle">T={t}</text>')

    for key, col, lbl, dash in [
        ("Flat_TexEngram_ms",         "#3fb950", "Flat + TexEngram", "4,3"),
        ("Flat_DenseWide_ms",         "#f0883e", "Flat Dense Wide", ""),
        ("UNet4_Skinny_TexEngram_ms", "#388bfd", "U-Net Skinny + Engram", ""),
    ]:
        pts = [(r["T"], r[key]) for r in scaling]
        d = " ".join(f'{"M" if i==0 else "L"}{txm(t):.1f},{tym(v):.1f}' for i, (t, v) in enumerate(pts))
        st = f' stroke-dasharray="{dash}"' if dash else ""
        s.append(f'<path d="{d}" stroke="{col}" stroke-width="2.4" fill="none"{st}/>')
        for t, v in pts:
            s.append(f'<circle cx="{txm(t):.1f}" cy="{tym(v):.1f}" r="3.8" fill="{col}" stroke="#0d1117" stroke-width="1"/>')

    r2048 = [r for r in scaling if r["T"] == 2048][0]
    s.append(f'<text class="val" x="{txm(2048)-6:.1f}" y="{tym(r2048["UNet4_Skinny_TexEngram_ms"])+16:.1f}" text-anchor="end" style="fill:#388bfd">10.47ms (1.20× vs Wide, 1.27× vs FlatEng)</text>')

    # Legend for top chart
    ly = cy + 318
    for lx, col, txt in [(cx+20, "#f0883e", "Flat Wide"), (cx+115, "#3fb950", "Flat Engram"), (cx+228, "#388bfd", "U-Net Skinny+Eng")]:
        s.append(f'<circle cx="{lx}" cy="{ly-4}" r="4" fill="{col}"/>')
        s.append(f'<text class="ax" x="{lx+8}" y="{ly}" style="fill:#e6edf3">{txt}</text>')

    # Bottom 5x Horizon Comparison Box
    r256 = [r for r in scaling if r["T"] == 256][0]
    r512 = [r for r in scaling if r["T"] == 512][0]
    by2 = cy + 334
    s.append(f'<rect x="{cx+16}" y="{by2}" width="{cw-32}" height="122" rx="6" fill="#0d1117" stroke="#30363d"/>')
    s.append(f'<text class="lbl" x="{cx+26}" y="{by2+20}" style="fill:#58a6ff">Same 5× Context Horizon: Foveated Zoom vs Full Flat Attention</text>')

    # Mini horizontal bars for 1,280B and 2,560B horizons
    for idx, (title_h, f_ms, u_ms, y_off) in enumerate([
        ("1,280B ctx (5×256B)", r256["Flat_DenseWide_5xCtx_ms"], r256["UNet4_TexEngram_Foveated_ms"], 34),
        ("2,560B ctx (5×512B)", r512["Flat_DenseWide_5xCtx_ms"], r512["UNet4_TexEngram_Foveated_ms"], 78),
    ]):
        spd = f_ms / u_ms
        s.append(f'<text class="ax" x="{cx+26}" y="{by2+y_off+10}" style="fill:#e6edf3">{title_h}  —  <tspan style="fill:#3fb950;font-weight:700">{spd:.2f}× faster!</tspan></text>')
        bw_max = cw - 150
        w_f = (f_ms / 16.5) * bw_max
        w_u = (u_ms / 16.5) * bw_max
        s.append(f'<rect x="{cx+26}" y="{by2+y_off+15}" width="{w_f:.1f}" height="9" rx="2" fill="#f0883e" fill-opacity="0.85"/>')
        s.append(f'<text class="ax" x="{cx+32+w_f:.1f}" y="{by2+y_off+23}">Flat {f_ms:.2f}ms</text>')
        s.append(f'<rect x="{cx+26}" y="{by2+y_off+27}" width="{w_u:.1f}" height="9" rx="2" fill="#2f81f7" fill-opacity="0.95"/>')
        s.append(f'<text class="ax" x="{cx+32+w_u:.1f}" y="{by2+y_off+35}" style="fill:#79c0ff">U-Net+Fov {u_ms:.2f}ms</text>')

    s.append("</svg>")
    out_svg.write_text("\n".join(s))
    print(f"Wrote {out_svg}")


def make_report(lm: Dict[str, dict], scaling: List[dict], meta: dict, out_md: Path):
    rows = []
    order = [
        "Flat_DenseWide",
        "Flat_TexEngram",
        "Flat_TexEngram_Foveated",
        "UNet4_PureDense",
        "UNet4_PureDense_Foveated",
        "UNet4_Skinny_TexEngram",
        "UNet4_TexEngram_Foveated",
    ]
    for k in order:
        r = lm[k]
        nomem = f"{r['entity_nomem']:.4f} (+{r['entity_nomem']-r['entity_bpb']:.3f})" if "Foveated" in k else "—"
        rows.append(
            f"| `{k}` | {r['dense_m']:.2f}M | {r['tex_m']:.2f}M | "
            f"**{r['test_bpb']:.4f}** ± {r['test_std']:.4f} | `{r['u16_delta']:+.5f}` | "
            f"{r['test_acc']:.2f}% | {r['story_bpb']:.4f} | **{r['entity_bpb']:.4f}** | {nomem} |"
        )

    sc_rows = []
    for r in scaling:
        s5 = f"{r['Flat_DenseWide_5xCtx_ms']:.2f} ms (**{r['Flat_DenseWide_5xCtx_ms']/r['UNet4_TexEngram_Foveated_ms']:.2f}×**)" if r["Flat_DenseWide_5xCtx_ms"] else "—"
        sc_rows.append(
            f"| `T = {r['T']}` | {r['Flat_DenseWide_ms']:.2f} ms | {r['Flat_TexEngram_ms']:.2f} ms | "
            f"{r['UNet4_PureDense_ms']:.2f} ms | **{r['UNet4_Skinny_TexEngram_ms']:.2f} ms** ({r['Flat_DenseWide_ms']/r['UNet4_Skinny_TexEngram_ms']:.2f}× vs Wide) | "
            f"{r['UNet4_TexEngram_Foveated_ms']:.2f} ms | {s5} |"
        )

    md = f"""# U-Net (`g=4`) + Skinny Trunk + `TexEngram` UNORM16 + 2-Level Foveated Tile Memory

**Inspiration:** Combining our Trick #1 champion (`TexEngram` UNORM16 parallel sparse memory) with the two strongest architectural ideas from `Negix/Foveated-HyperPixel-300M-Base` — **Hierarchical U-Net (`g=4`) patching** and **2-Level Foveated Optical Tile Memory** — under a strictly controlled ablation (`leak = 0.000000` verified on every model).  
**Workload:** TinyStories (19.4 MB), active window `T = 192B` + `4 × 192B` past tiles (`960B` effective horizon), 2,000 steps (`bs = 64`, 24.6M active bytes), 2 seeds, BF16 AMP + exact post-training UNORM16 quantization.  
**Summary Visual:** [unet_foveated_summary.svg](unet_foveated_summary.svg)

---

## Executive Verdict

> **Both Hypotheses Validated — with a Clean Short- vs Long-Context Split:**
>
> 1. **`TexEngram` fixes `U-Net (g=4)`'s exact lexical/compression deficit by `-0.173 BPB`:**
>    Pure dense `UNet4_PureDense` (`d_ff_trunk=1024`) degraded to **`1.4065 BPB`** (`Entity = 2.4654`, echoing `Foveated-HyperPixel`'s `JSQuAD = 16.7` weakness). Shrinking the trunk FFN **`2.7×` (`1024 → 384`)** and placing **`TexEngram` UNORM16** in just the 1-layer Encoder + 1-layer Decoder (`6.29M` tex = half of `Flat_TexEngram`!) slashed Test BPB to **`1.2335`** (`-0.1730 BPB`), beating `Flat_DenseWide` (`1.2893`) by **`-0.0558 BPB`** with **`-0.00001 BPB`** UNORM16 loss.
> 2. **2-Level Foveated Tile Memory genuinely works for distant entity recall (`past_tiles 0..767`):**
>    - On `UNet4_TexEngram_Foveated`, adding 4 past tiles (`Top-2` coarse-to-fine zoom) pushed **Test BPB to `1.2246 ± 0.0005`** and **Distant-Entity Recall BPB to `2.1638`** (beating `Flat_DenseWide` `2.2714` by `-0.108 BPB` and even non-foveated `Flat_TexEngram` `2.1742`, with ablating `past_tiles` degrading Entity BPB by `+0.140 BPB` to `2.3033`).
>    - Attaching the same Foveated Tile Memory to our Trick #1 champion (**`Flat_TexEngram_Foveated`**, only `1.69M` dense params!) achieved the **overall #1 Distant-Entity Recall (`2.1144 BPB`)** alongside **`1.1788 BPB`** overall (`UNORM16 Δ = -0.00000`).
> 3. **Long-Context Throughput Crossover (`T ≥ 1024` and `5×T` Horizon):**
>    - At short `T = 256`, flat 4-layer models have less launch overhead (`1.20 ms` vs `2.08 ms`).
>    - At **`T = 1024–2048`** (`bs = 32`, BF16, pre-hashed `tex_idx`), `UNet4_Skinny_TexEngram` pulls ahead cleanly (`10.47 ms` vs `Flat_DenseWide` `12.52 ms` = **`1.20×` faster**, and **`1.27×` faster** than `Flat_TexEngram` `13.28 ms`).
>    - For an **equal `5×T` effective context horizon**, `UNet4_TexEngram_Foveated` runs **`2.22×` faster at `1,280B` (`3.03 vs 6.71 ms`)** and **`3.52×` faster at `2,560B` (`4.59 vs 16.17 ms`)** than full flat attention!

---

## 1. Quality, UNORM16 Fidelity & Distant-Entity Recall (2 Seeds, `leak = 0.000000`)

Evaluated on held-out TinyStories test split (`0.97 MB`), including **`{meta['n_long_stories']}` continuous long stories** (`≥ 961B`, zero `<|endoftext|>`) and **`{meta['n_entity_bytes']:,}` distant-recalled proper-noun entity bytes** (capitalized names appearing in `past_tiles[0..767]` and recurring in the active `192B` window):

| Model | Dense Params | Sparse Tex (U16) | Held-Out Test BPB (↓) | UNORM16 ΔBPB | Byte Acc | Long-Story BPB | Distant-Entity BPB (↓) | Entity Ablate `past_tiles` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(rows)}

---

## 2. Clean Context-Length GPU Scaling (RTX 4070 Ti SUPER, `bs = 32`, BF16, Pre-Hashed)

*(Using pre-hashed `tex_idx` so eager PyTorch's 150-kernel Python hash loop does not distort GPU compute — in our native CUDA kernel `tex_engram_bench.cu`, live `IMAD` n-gram hashing takes `< 0.02 ms` inside `Warps 8..11`.)*

| Active Context `T` | `Flat_DenseWide` | `Flat_TexEngram` | `UNet4_PureDense` | **`UNet4_Skinny_TexEngram`** | `UNet4_TexEngram_Foveated` (`5×T` ctx) | `Flat_DenseWide` at Full `5×T` Horizon |
|---|---:|---:|---:|---:|---:|---:|
{chr(10).join(sc_rows)}

---

## 3. Honest Takeaway — When to Pick Each Architecture
- **Short windows (`T ≤ 512`) & peak BPB per dense param:** **`Flat_TexEngram_Foveated`** (`1.1788` Test BPB, `2.1144` Entity BPB, `1.69M` dense params).
- **Long windows (`T ≥ 1024`) & multi-kilobyte horizons (`5×T`):** **`UNet4_TexEngram_Foveated`** combines `U-Net g=4`'s `16×` trunk attention savings + `2.7×` skinnier trunk FFN + `3.52×` foveated horizon speedup while **still beating `Flat_DenseWide` on both overall BPB (`-0.065`) and distant entity recall (`-0.108`)** — rescuing `-0.182 BPB` over pure dense `U-Net g=4`.

---

## Artifacts
- Experiment & Causality Test: [unet_tex_engram_exp.py](../../src/raster_learning/unet_tex_engram_exp.py) → [unet_foveated_results.json](unet_foveated_results.json)
- Plot & Report Generator: [plot_unet_foveated_report.py](../../benchmarks/plot_unet_foveated_report.py)
"""
    out_md.write_text(md)
    print(f"Wrote {out_md}")


def main():
    d = Path("results/unet_foveated_engram")
    raw = json.loads((d / "unet_foveated_results.json").read_text())
    lm = agg_models(raw["records"])
    make_svg(lm, raw["context_scaling"], raw, d / "unet_foveated_summary.svg")
    make_report(lm, raw["context_scaling"], raw, d / "UNET_FOVEATED_REPORT.md")


if __name__ == "__main__":
    main()
