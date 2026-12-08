# Phase 0 Report — Hardware Performance Envelope

**Date:** 2026-12-08  
**Hardware:** NVIDIA GeForce RTX 4070 Ti SUPER (`sm_89`, 66 SMs, 48 MB L2, 16 GB GDDR6X, 672.1 GB/s nominal)  
**Environment:** WSL2 (`6.18.58.1-microsoft-standard-WSL2`), NVIDIA Driver `620.73.04` / CUDA UMD `13.5`, `nvcc 12.5.82`, PyTorch `2.12.1+cu130`, Triton `3.7.1`, OpenGL `4.6 Core` via Mesa `25.2.8` D3D12 (`D3D12 (NVIDIA GeForce RTX 4070 Ti SUPER)`).  
**Raw Data:**
- [cuda_phase0.json](cuda_phase0.json) (423 records)
- [opengl_phase0.json](opengl_phase0.json) (30 records)
- [pytorch_phase0.json](pytorch_phase0.json) (168 records)

---

## 1. SASS & Hardware Verification

- `cuobjdump -sass native/cuda_texture/phase0_bench` confirms:
  - `k_tex2d_bilinear` emits **1× `TEX.SCR.LL`** (+ 2× `FFMA` for coordinate shift) per query.
  - `k_sw_bilinear_2d` emits **4× `LDG.E.*.CONSTANT`** + **3–12× `FFMA`** per query.
- OpenGL confirmed `GL_RENDERER = D3D12 (NVIDIA GeForce RTX 4070 Ti SUPER)` (software `llvmpipe` explicitly rejected by runtime guard).
- `cudaResourceTypePitch2D` **supports `cudaFilterModeLinear`** on RTX 4070 Ti SUPER / CUDA 12.5, enabling direct ablation of hardware filtering vs. 2D block-linear `cudaArray` tiling.

---

## 2. Numerical Accuracy vs. FP64 Exact Reference

256×256 2D bilinear (65,536 random queries) & 64³ 3D trilinear:

| Field / Primitive | Kernel | Max Abs Error | RMS Error |
|---|---|---:|---:|
| 2D Smooth (`sin*cos`) | `sw_bilinear_fp32` | `2.82e-07` | `5.27e-08` |
| 2D Smooth (`sin*cos`) | `tex2d_bilinear_fp32` | `6.52e-05` | `1.72e-05` |
| 2D Smooth (`sin*cos`) | `tex2d_bilinear_unorm16` | `7.83e-05` | `1.80e-05` |
| 2D Smooth (`sin*cos`) | `tex2d_bilinear_unorm8` | `2.02e-03` | `7.61e-04` |
| 2D Random `[0,1]` | `sw_bilinear_fp32` | `1.14e-05` | `1.57e-06` |
| 2D Random `[0,1]` | `tex2d_bilinear_fp32` | `4.99e-03` | `8.41e-04` |
| 2D Random `[0,1]` | `tex2d_bilinear_unorm16` | `4.99e-03` | `8.41e-04` |
| 2D Random `[0,1]` | `tex2d_bilinear_unorm8` | `5.90e-03` | `1.13e-03` |
| 3D Random `64³` | `sw_trilinear_fp32` | `3.04e-06` | `3.90e-07` |
| 3D Random `64³` | `tex3d_trilinear_fp32` | `6.50e-03` | `1.19e-03` |
| 2D Affine Mesh (OpenGL) | `noperspective` `GL_RGBA32F` | `5.6e-08 – 8.2e-08` | `~1e-08` |

**Key takeaway:** Hardware 8-bit fractional coordinate quantization (`1/256`) dominates 16-bit texel storage quantization (`1/65535`). Consequently, **`UNORM16` gives 2× smaller footprint/bandwidth than FP32 `tex2D` with practically identical numerical error.**

---

## 3. 2D Point & Bilinear Texture Envelope (`C=4`, `N = 4,194,304` queries)

### Point Fetch (FP32)
Across all sizes (`64²`–`4096²`) and patterns (coherent/random), `sw_point_global`, `sw_point_ldg`, `tex2d_point_array`, and `tex2d_point_pitch` are within **0.99×–1.01×** of each other (`0.17 ms` L2-resident; `0.925 ms` at `4096²` random). Point fetches share the unified L1TEX/L2 path on Ada Lovelace and gain nothing from texture instructions.

### Bilinear Interpolation (median GPU ms)

| Size (FP32 MB) | Pattern | PyTorch `grid_sample` | CUDA SW FP32 | `tex2D` Pitch2D FP32 | `tex2D` Array FP32 | `tex2D` Array UNORM16 | `tex2D` Array UNORM8 | Speedup (Arr32 vs SW / GS) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `64²` (0.06 MB) | Coherent | 0.199 | 0.169 | 0.170 | 0.169 | 0.169 | 0.169 | 1.00× / 1.18× |
| `64²` (0.06 MB) | Random | 0.183 | 0.172 | 0.175 | 0.183 | 0.173 | 0.180 | 0.94× / 1.00× |
| `256²` (1 MB) | Coherent | 0.198 | 0.174 | 0.173 | 0.174 | 0.169 | 0.169 | 1.00× / 1.14× |
| `256²` (1 MB) | Random | 0.753 | 0.251 | 0.257 | **0.173** | 0.172 | 0.170 | **1.45× / 4.36×** |
| `1024²` (16 MB) | Coherent | 0.232 | 0.199 | 0.198 | 0.196 | 0.182 | 0.175 | 1.02× / 1.19× |
| `1024²` (16 MB) | Random | 0.772 | 0.265 | 0.271 | **0.174** | 0.171 | 0.174 | **1.52× / 4.43×** |
| `4096²` (256 MB) | Coherent | 0.635 | 0.600 | 0.601 | 0.598 | 0.381 | **0.277** | 1.00× / 1.06× (2.16× U8) |
| `4096²` (256 MB) | Random | 6.936 | 2.389 | 1.831 | **1.392** | **1.109** | **0.824** | **1.72× / 4.98×** (2.90× U8) |

**Mechanism exposed by `Pitch2D` vs. `cudaArray` ablation:**
- At L2-resident sizes (`256²`, `1024²`), `Pitch2D` = `0.98×`, `cudaArray` = `1.45×–1.52×` → **the speedup is almost entirely 2D block-linear tiling** keeping 2×2 bilinear neighbors in fewer cache lines.
- Beyond L2 (`4096²` = 256 MB > 48 MB L2), `Pitch2D` adds `1.30×` (hardware `TEX` reduces L1TEX/L2 tag/request pressure) and `cudaArray` tiling adds another `1.32×` → **`1.72×` total** (`2.15×` UNORM16, `2.90×` UNORM8).
- **Channel scaling (`1024²`, `N=4M`, random):** `C=1` (**1.69×**), `C=2` (**1.68×**), `C=4` (**1.53×**), `C=16` via `tex2DLayered` (**0.90× — slower** than AoS software because 4 separate planes incur 4× more scattered cache-line misses!). Keep native textures at **≤ 4 channels per fetch**.

---

## 4. 3D Trilinear (`C=4`, FP32, `N = 4,194,304` queries)

| Volume (MB) | Coherent SW / `tex3D` | Random SW / `tex3D` | Random Speedup |
|---|---:|---:|---:|
| `32³` (0.5 MB) | 0.221 / 0.221 ms (1.00×) | 0.463 / **0.302 ms** | **1.53×** |
| `64³` (4.0 MB) | 0.223 / 0.223 ms (1.00×) | 0.500 / **0.321 ms** | **1.56×** |
| `128³` (32.0 MB) | 0.236 / 0.237 ms (1.00×) | 0.505 / **0.324 ms** | **1.56×** |
| `256³` (256.0 MB) | 0.334 / 0.333 ms (1.00×) | 4.700 / **2.206 ms** | **2.13×** |

---

## 5. Dense 2D Affine Mesh: OpenGL 4.6 Rasterization vs. CUDA Software Barycentric

Output grid: **`2048×2048` RGBA32F** (`4.19M` pixels, `64 MB` output):

| Mesh (`M×M`, tris) | Pixels / Tri | CUDA Regular (analytic) | CUDA Indexed (tri-ID buf) | OpenGL GPU (single / pipelined) | OpenGL Wall (`glFinish`) | OpenGL VBO Upload |
|---|---:|---:|---:|---:|---:|---:|
| `M=1` (2) | 2,097,152 | 0.1076 ms (39.0 Gp/s) | 0.1424 ms (29.5 Gp/s) | 0.1075 / **0.0725 ms** (57.9 Gp/s) | 0.395 ms | 0.067 ms |
| `M=16` (512) | 8,192 | 0.1075 ms (39.0 Gp/s) | 0.1434 ms (29.3 Gp/s) | 0.1075 / **0.1056 ms** (39.7 Gp/s) | 0.429 ms | 0.064 ms |
| `M=64` (8,192) | 512 | 0.1105 ms (37.9 Gp/s) | 0.1444 ms (29.1 Gp/s) | 0.1116 / **0.1068 ms** (39.3 Gp/s) | 0.410 ms | 0.068 ms |
| `M=256` (131,072) | 32 | 0.1204 ms (34.8 Gp/s) | 0.1505 ms (27.9 Gp/s) | 0.1879 / **0.1183 ms** (35.5 Gp/s) | 0.496 ms | 0.115 ms |
| `M=1024` (2,097,152) | 2 | **0.1454 ms** (28.9 Gp/s) | 0.2386 ms (17.6 Gp/s) | 1.6205 / 1.6138 ms (2.6 Gp/s) | 1.975 ms | 0.888 ms |

**Key takeaway:** Hardware rasterization beats general indexed CUDA (`1.27×–1.35×`, without needing any triangle-ID buffer or BVH!) for **unstructured meshes with ≥ ~32 pixels/triangle**, but hits a hard **~1.33 B tris/s triangle-setup / 2×2-quad-helper cliff** for tiny/subpixel triangles (`11×` slower at 2M tris). Also note a `~0.25–0.30 ms` WSL2 D3D12 host `glFinish()` sync floor.

---

## 6. Texture Field vs. Small Dense MLPs (`R² -> R⁴`, `N = 4,194,304` queries)

| Model / Primitive | Params | Precision / Backend | Median GPU ms | Throughput |
|---|---:|---|---:|---:|
| `MLP-4K` (`2→64→64→4`) | 4,612 | PyTorch FP32 | 25.525 ms | 0.16 GQ/s |
| `MLP-4K` (`2→64→64→4`) | 4,612 | PyTorch FP16 / `compile` | 10.195 ms | 0.41 GQ/s |
| `MLP-4K` (`2→64→64→4`) | 4,612 | **Triton Fused Tensor Core FP16** | **0.524 ms** | **8.00 GQ/s** |
| `MLP-16K` (`2→128→128→4`) | 17,412 | PyTorch FP16 | 14.225 ms | 0.29 GQ/s |
| `MLP-16K` (`2→128→128→4`) | 17,412 | **Triton Fused Tensor Core FP16** | **1.891 ms** | **2.22 GQ/s** |
| `MLP-64K` (`2→256→256→4`) | 67,588 | PyTorch FP16 | 28.254 ms | 0.15 GQ/s |
| `Texture 64×64×4` (random) | 16,384 | CUDA `tex2D` Array FP32 | **0.183 ms** | **22.91 GQ/s** |
| `Texture 1024×1024×4` (random) | 4,194,304 | CUDA `tex2D` Array FP32 | **0.174 ms** | **24.10 GQ/s** |
| `Texture 4096×4096×4` (random) | 67,108,864 | CUDA `tex2D` Array FP32 / UNORM8 | **1.392 / 0.824 ms** | **3.01 / 5.09 GQ/s** |

---

## 7. Staging & API Overhead

- `cudaMemcpy2DToArrayAsync` (D2D linear → `cudaArray`, `float4`):
  - `64²` (0.06 MB): `0.009 ms` | `256²` (1 MB): `0.008 ms` | `1024²` (16 MB): `0.038 ms` (888 GB/s L2) | `4096²` (256 MB): `0.876 ms` (613 GB/s DRAM).
- `cudaCreateTextureObject` + `cudaDestroyTextureObject`: `4.32 µs/call` (reusable across in-place `cudaArray` updates).

---

## 8. Phase 0 Gate Verdict: **CONDITIONAL PASS — Proceed to Phase 1**

Native graphics primitives show **repeatable, mechanism-explained hardware wins** in specific regimes—and clear non-wins in others:

1. **PASS — Random-query 2D/3D interpolation (`C ≤ 4`):** `1.45×–1.72×` (2D FP32), `2.15×–2.90×` (2D UNORM16/8), `1.53×–2.13×` (3D FP32) over tuned CUDA software bilinear/trilinear, and **`4.4×–5.0×`** over PyTorch `F.grid_sample`. Against a **Triton fully-fused FP16 Tensor Core MLP-16K**, a parameter-matched `64×64×4` texture field is **`10.3×` faster** per query (at fixed 2D inputs; accuracy-matched comparison is next in Phase 1).
2. **PASS (narrow regime) — Dense-grid hardware rasterization:** Wins `1.27×–1.35×` over indexed CUDA (and eliminates spatial lookup structures) for unstructured meshes with **≥ 32 pixels/triangle** in pipelined GPU rendering, but collapses past ~1.3B tris/s on subpixel meshes and incurs ~0.25–0.30 ms WSL2 sync overhead.
3. **DO NOT CLAIM WINS FOR:** point fetches (`1.00×`), coherent 2D/3D FP32 sweeps (`1.00×`), high-channel planar `tex2DLayered` (`0.90×` at `C=16`), or tiny/subpixel triangle meshes (`0.09×` at 2M tris).

**Next step:** Phase 1 / §11 First Experiment — test whether `TextureField` + regular mesh match or beat tuned MLPs on approximation accuracy at ~16K params across S1–S4, then plug the trained textures directly into our `tex2D` benchmark (including checking whether 8-bit fractional coordinate quantization affects learned accuracy).
