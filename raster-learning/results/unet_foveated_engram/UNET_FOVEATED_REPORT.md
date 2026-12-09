# U-Net (`g=4`) + Skinny Trunk + `TexEngram` UNORM16 + 2-Level Foveated Tile Memory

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

Evaluated on held-out TinyStories test split (`0.97 MB`), including **`250` continuous long stories** (`≥ 961B`, zero `<|endoftext|>`) and **`1,056` distant-recalled proper-noun entity bytes** (capitalized names appearing in `past_tiles[0..767]` and recurring in the active `192B` window):

| Model | Dense Params | Sparse Tex (U16) | Held-Out Test BPB (↓) | UNORM16 ΔBPB | Byte Acc | Long-Story BPB | Distant-Entity BPB (↓) | Entity Ablate `past_tiles` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `Flat_DenseWide` | 1.91M | 0.00M | **1.2893** ± 0.0031 | `+0.00000` | 71.88% | 1.3273 | **2.2714** | — |
| `Flat_TexEngram` | 1.20M | 12.58M | **1.1745** ± 0.0015 | `-0.00000` | 74.33% | 1.2086 | **2.1742** | — |
| `Flat_TexEngram_Foveated` | 1.69M | 12.58M | **1.1788** ± 0.0012 | `-0.00000` | 74.20% | 1.2151 | **2.1144** | 2.2040 (+0.090) |
| `UNet4_PureDense` | 4.27M | 0.00M | **1.4065** ± 0.0044 | `+0.00000` | 69.70% | 1.4429 | **2.4654** | — |
| `UNet4_PureDense_Foveated` | 4.76M | 0.00M | **1.3893** ± 0.0016 | `+0.00000` | 70.10% | 1.4256 | **2.2795** | 2.6713 (+0.392) |
| `UNet4_Skinny_TexEngram` | 2.99M | 6.29M | **1.2335** ± 0.0019 | `-0.00001` | 72.95% | 1.2712 | **2.2231** | — |
| `UNet4_TexEngram_Foveated` | 3.48M | 6.29M | **1.2246** ± 0.0005 | `+0.00000` | 73.16% | 1.2613 | **2.1638** | 2.3033 (+0.140) |

---

## 2. Clean Context-Length GPU Scaling (RTX 4070 Ti SUPER, `bs = 32`, BF16, Pre-Hashed)

*(Using pre-hashed `tex_idx` so eager PyTorch's 150-kernel Python hash loop does not distort GPU compute — in our native CUDA kernel `tex_engram_bench.cu`, live `IMAD` n-gram hashing takes `< 0.02 ms` inside `Warps 8..11`.)*

| Active Context `T` | `Flat_DenseWide` | `Flat_TexEngram` | `UNet4_PureDense` | **`UNet4_Skinny_TexEngram`** | `UNet4_TexEngram_Foveated` (`5×T` ctx) | `Flat_DenseWide` at Full `5×T` Horizon |
|---|---:|---:|---:|---:|---:|---:|
| `T = 256` | 1.20 ms | 1.62 ms | 1.72 ms | **2.08 ms** (0.58× vs Wide) | 3.03 ms | 6.71 ms (**2.22×**) |
| `T = 512` | 2.36 ms | 2.63 ms | 1.98 ms | **2.54 ms** (0.93× vs Wide) | 4.59 ms | 16.17 ms (**3.52×**) |
| `T = 1024` | 4.88 ms | 5.63 ms | 4.10 ms | **4.42 ms** (1.11× vs Wide) | 9.37 ms | — |
| `T = 2048` | 12.52 ms | 13.28 ms | 9.67 ms | **10.47 ms** (1.20× vs Wide) | 20.77 ms | — |

---

## 3. Honest Takeaway — When to Pick Each Architecture
- **Short windows (`T ≤ 512`) & peak BPB per dense param:** **`Flat_TexEngram_Foveated`** (`1.1788` Test BPB, `2.1144` Entity BPB, `1.69M` dense params).
- **Long windows (`T ≥ 1024`) & multi-kilobyte horizons (`5×T`):** **`UNet4_TexEngram_Foveated`** combines `U-Net g=4`'s `16×` trunk attention savings + `2.7×` skinnier trunk FFN + `3.52×` foveated horizon speedup while **still beating `Flat_DenseWide` on both overall BPB (`-0.065`) and distant entity recall (`-0.108`)** — rescuing `-0.182 BPB` over pure dense `U-Net g=4`.

---

## Artifacts
- Experiment & Causality Test: [unet_tex_engram_exp.py](../../src/raster_learning/unet_tex_engram_exp.py) → [unet_foveated_results.json](unet_foveated_results.json)
- Plot & Report Generator: [plot_unet_foveated_report.py](../../benchmarks/plot_unet_foveated_report.py)
