# Trick #1 Report — Parallel Texture Memory + Intra-SM Fused `HMMA || TEX` Transformer FFN (`TexFFN` & `TexEngram`)

**Hardware:** NVIDIA GeForce RTX 4070 Ti SUPER (`sm_89`, 66 SMs, 48 MB L2, 16 GB VRAM)  
**Workload:** 4-layer Byte-Level Causal Transformer (`d_model=192`, 6 heads, `T=192`, 2,000 steps, `bs=64`, 24.6M bytes) on **TinyStories (19.4 MB)** (`17.5M` train / `0.97M` val / `0.97M` test, 2 seeds).  
**Summary visual:** [tex_ffn_summary.svg](tex_ffn_summary.svg)

---

## Executive Verdict

> **Pareto Breakthrough Achieved — with One Crucial Architectural Discovery.**
>
> 1. **What FAILED first (Continuous 2D linear-projected `TexFFN`):** Projecting a 192-D hidden state linearly into 2D coordinates `(u, v)` to sample `64² × 12` bilinear textures suffered two pathologies:
>    - First, naive random fine-texel initialization + `LayerNorm` caused `F.grid_sample`'s `O(R)` spatial derivative to inject massive high-frequency gradient noise (`proj` grad norm `5.45` vs `2.54` for the entire Transformer!) backward into the residual stream `x`, stalling even training BPB at `1.85–2.16`.
>    - Second, after **completely fixing** that via smooth `8²` coarse + zero-init `64²` fine + decoupled coordinate gradients (`uv.detach()` on fine, `x.detach()` into proj), continuous 2D `TexFFN` recovered `-0.52 BPB` to **`1.3866 BPB`** — beating `DenseFFN_Small` (`1.3887`) slightly, **but still trailing an iso-dense-FLOP `DenseFFN_IsoDense_352` (`1.3539`)** because a `192 → 2` linear projection only slices 2 linear directions per texture regardless of texel count.
> 2. **What SHATTERED the Pareto Frontier (Multi-Scale N-gram `TexEngram` + Intra-SM `HMMA || TEX` Fusion):**
>    - Replacing the 2D linear projection bottleneck with **strictly causal multi-scale byte n-gram hashing (`2..6`-grams)** directly into the exact same `12 × R² × 4` UNORM16 `tex2DLayered` tables — paired with a lightweight `192→48` sigmoid context gate — **crushes even 3× wide `DenseFFN_Wide_768`**:
>      - **`TexEngram_256_Gate`** (`1.21M` dense + `12.58M` sparse tex): **`1.1738 BPB` (`74.32%` byte acc)** vs `DenseFFN_Wide_768` (`1.92M` dense): **`1.2886 BPB` (`71.94%` acc)** — **`-0.1148 BPB` better** with **`37%` fewer dense parameters**!
>      - Even **ungated `TexEngram_64_NoGate`** (`1.17M` dense — *fewer* dense params than `DenseFFN_IsoDense_352`'s `1.28M`!) beats `DenseFFN_Wide_768` by **`-0.0628 BPB`** (`1.2257` vs `1.2886`).
>      - **Exact post-training UNORM16 quantization** (16-bit texture storage, `6.0 MB/layer` at `256²×12`) costs **`+0.00001 BPB`** (zero measurable quality loss!).
>    - **Real Silicon Speedup (`tex_engram_bench.cu`, `N = 65,536` tokens):** Fusing `DenseFFN_Small` (Warps `0..7` on `HMMA` Tensor Cores) with `TexEngram` (Warps `8..11` on live n-gram hash + `12× tex2DLayered<float4>` UNORM16 + context gate) into **one warp-specialized intra-SM kernel** runs in **`0.7257 ms`** (bit-exact `0.00e+00` vs 2-kernel sequential):
>      - **`2.18×` faster than `DenseFFN_Wide_768` (`1.5808 ms`)** while achieving **`-0.1148 BPB` better language modeling**!
>      - **`1.24×` faster than 2-kernel sequential** (`0.9001 ms`), adding only **`+0.0991 ms` (`+15.8%`)** over `DenseFFN_Small` (`0.6266 ms`) with **flat `O(1)` latency from `64²` (`0.7270 ms`) to `256²` (`0.7257 ms`)**!
> 3. **Honest Silicon Attribution (`TEX` vs `__ldg`):** For discrete point-addressed Engram tables inside the fused intra-SM kernel, `tex2DLayered` UNORM16 (`0.7257 ms`) edges out global `__ldg(ushort4)` (`0.7417 ms`) by **`1.02×`** (~16 µs from free UNORM16→FP32 dequant + 2D `cudaArray` layout), because discrete point fetches do not invoke the bilinear interpolator and Warps `8..11` are already largely hidden behind Warps `0..7`'s `HMMA` work. The dominant **`2.18×` speedup + `-0.1148 BPB` win** comes from **sparse conditional memory + intra-SM warp-specialized fusion**.

---

## Part A: Language Modeling Quality on TinyStories (19.4 MB, 2 Seeds)

| Model | Dense Params | Sparse Tex Params | Train BPB | Held-Out Test BPB (FP32) | Test BPB (UNORM16) | UNORM16 ΔBPB | Test Byte Acc | Ablate Tex BPB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `DenseFFN_Small_256` | 1.14M | 0.00M | 1.3412 | 1.3887 ± 0.0153 | — | — | 69.93% | — |
| `DenseFFN_IsoDense_352` | 1.28M | 0.00M | 1.3064 | 1.3539 ± 0.0006 | — | — | 70.66% | — |
| `DenseFFN_Wide_768` (3× FFN) | 1.92M | 0.00M | 1.2382 | **1.2886** ± 0.0026 | — | — | 71.94% | — |
| `TexFFN_Cont2D_Grp12_64` | 1.17M | 0.80M | 1.3398 | 1.3866 ± 0.0053 | 1.3866 | -0.00001 | 69.97% | 1.402 (+0.015) |
| `TexEngram_64_NoGate` | 1.17M | 0.79M | 1.1596 | **1.2257** ± 0.0016 | 1.2258 | +0.00003 | 73.18% | 4.307 (+3.082) |
| `TexEngram_64_Gate` | 1.21M | 0.79M | 1.1519 | **1.2183** ± 0.0028 | 1.2183 | -0.00001 | 73.35% | 4.388 (+3.169) |
| `TexEngram_128_Gate` | 1.21M | 3.15M | 1.1060 | **1.1875** ± 0.0046 | 1.1875 | +0.00000 | 73.97% | 4.048 (+2.860) |
| **`TexEngram_256_Gate`** | **1.21M** | **12.58M** | **1.0734** | **1.1738** ± 0.0048 | **1.1738** | **+0.00001** | **74.32%** | 3.982 (+2.808) |

### Key Takeaways from Part A
1. **Clean monotonic sparse capacity scaling at O(1) compute:** Scaling the 12 layered n-gram textures from `64²` (`0.79M`) → `128²` (`3.15M`) → `256²` (`12.58M`) monotonically lowers held-out Test BPB (`1.2183` → `1.1875` → `1.1738`) with **zero change in dense FLOPs or GPU latency**.
2. **Genuine causal use (not carried by dense params):** Zeroing the texture tables at test time spikes `TexEngram_256_Gate`'s Test BPB from `1.1738` → `3.982` (`+2.808 BPB`), and even ungated `TexEngram_64_NoGate` (`1.17M` dense, less than `DenseFFN_IsoDense_352`'s `1.28M`) beats `DenseFFN_IsoDense_352` by **`-0.1282 BPB`** and `DenseFFN_Wide_768` by **`-0.0628 BPB`**.
3. **Zero UNORM16 quantization degradation:** Quantizing every layer's texture table to 16-bit `UNORM16` (`[min, max]` per layer, matching `cudaTextureObject_t` `cudaReadModeNormalizedFloat`) changes Test BPB by **`< 0.0001 BPB`** across every texture model.
4. **Universal `O(R)` Gradient Lesson for Continuous `tex2D` in Deep Networks:** Putting bilinear `F.grid_sample` textures inside a deep Transformer residual stream without decoupling fine-texel coordinate gradients (`uv.detach()` + zero-init fine + smooth coarse) causes `O(R)` spatial-derivative noise to corrupt upstream attention layers. Even once fixed, continuous `192 → 2` linear projections are capacity-limited to 2 linear directions per texture — explaining why discrete multi-key/n-gram addressing wins decisively for language modeling, whereas continuous 2D/3D `tex2D` excels on geometric/spatial fields (Phases 1–4).

---

## Part B: Real Silicon Kernel Benchmarks (RTX 4070 Ti SUPER, `N = 65,536` Tokens)

All kernels compiled with `nvcc -O3 -arch=sm_89` with **0 register spills** (`44` registers, `41.5–45.6 KB` static shared memory `< 48 KB`), SASS-verified to emit both `HMMA.16816.F32` and `TEX`/`TLD` instructions, and verified **bit-exact (`max_diff = 0.00e+00`)** against 2-kernel sequential execution.

### B1. Context-Gated `TexEngram` Intra-SM Fused Kernel (`tex_engram_bench.cu`)
- `DenseFFN_Small` (`192 → 256 → 192`, WMMA): **`0.6266 ms`**
- `DenseFFN_Wide` (`192 → 768 → 192`, WMMA): **`1.5808 ms`** (`2.52×` slower)

| Engram Table Size (`12` layers) | Params / Layer (4-Layer Total) | UNORM16 VRAM / Layer | Standalone EngramOnly | 2-Kernel Sequential | **Fused Intra-SM (`HMMA \|\| TEX`)** | Fused Intra-SM (`HMMA \|\| __ldg`) | `TEX` vs `__ldg` | Speedup vs Seq | **Speedup vs Wide-768** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `64² × 12` | 0.20M (0.79M) | 0.4 MB | 0.1463 ms | 0.8945 ms | **0.7270 ms** | 0.7404 ms | 1.02× | 1.23× | **2.17×** |
| `128² × 12` | 0.79M (3.15M) | 1.5 MB | 0.1399 ms | 0.8928 ms | **0.7337 ms** | 0.7394 ms | 1.01× | 1.22× | **2.15×** |
| `256² × 12` | 3.15M (12.58M) | 6.0 MB | 0.1403 ms | 0.9001 ms | **0.7257 ms** | 0.7417 ms | 1.02× | 1.24× | **2.18×** |

### B2. Continuous Bilinear `TexFFN` Intra-SM Fused Kernel (`tex_ffn_bench.cu`)
- `DenseFFN_Small`: **`0.6256 ms`** | `DenseFFN_Wide`: **`1.5811 ms`**

| Bilinear Texture Size (`12` layers) | Standalone TexOnly | 2-Kernel Sequential | **Fused Intra-SM (`HMMA \|\| TEX`)** | Extra over Small-256 | Speedup vs Seq | **Speedup vs Wide-768** |
|---|---:|---:|---:|---:|---:|---:|
| `64² × 12` | 0.1327 ms | 0.9882 ms | **0.7025 ms** | +0.0769 ms | 1.41× | **2.25×** |
| `128² × 12` | 0.1330 ms | 0.9820 ms | **0.6778 ms** | +0.0522 ms | 1.45× | **2.33×** |
| `256² × 12` | 0.1461 ms | 1.0022 ms | **0.7148 ms** | +0.0892 ms | 1.40× | **2.21×** |

---

## Artifacts & Reproducibility

- ML Training & UNORM16 Eval: [tex_ffn_final_exp.py](../../src/raster_learning/tex_ffn_final_exp.py) → [tex_ffn_final_results.json](tex_ffn_final_results.json)
- Diagnostic Ablation (v1 & `O(R)` gradient catch): [tex_ffn_exp.py](../../src/raster_learning/tex_ffn_exp.py), [tex_ffn_diag.py](../../src/raster_learning/tex_ffn_diag.py)
- Native CUDA Fused `TexEngram` (`HMMA || TEX` vs `HMMA || __ldg`): [tex_engram_bench.cu](../../native/cuda_texture/tex_engram_bench.cu) → [cuda_tex_engram.json](cuda_tex_engram.json)
- Native CUDA Fused Continuous `TexFFN` (`HMMA || TEX`): [tex_ffn_bench.cu](../../native/cuda_texture/tex_ffn_bench.cu) → [cuda_tex_ffn.json](cuda_tex_ffn.json)
- Plot & Report Generator: [plot_tex_ffn_report.py](../../benchmarks/plot_tex_ffn_report.py)
