# §7 Concurrent Compute Report — Tensor Core (`HMMA`) + Texture (`tex2D`) Overlap (RQ #7)

**Date:** 2026-12-08  
**Hardware:** NVIDIA GeForce RTX 4070 Ti SUPER (`sm_89`, 66 SMs, 48 MB L2, 672 GB/s)  
**Figure:** [concurrent_overlap.svg](concurrent_overlap.svg)  
**Source & Data:** [concurrent_compute.cu](../../native/cuda_texture/concurrent_compute.cu) · [concurrent_compute.json](concurrent_compute.json)

**Verification:** `cuobjdump -sass` confirmed hardware `HMMA.16816.F32` (Tensor Cores) and `TEX.SCR.LL` (Texture Units) in all kernels; every concurrent/interleaved run verified identical outputs against standalone baselines (`OK`).

---

## 1. Intra-SM Warp-Level Overlap (Fused `HMMA` + `TEX` in the Same Warp)

| Texture Working Set | HMMA/TEX Ratio | `HMMA` Only | `TEX` Only | Sequential Sum | **Interleaved Fused** | **Speedup** | **Overlap Efficiency** |
|---|---:|---:|---:|---:|---:|---:|---:|
| `256²` L2 (1 MB) | `16:1` | 0.488 ms | 0.634 ms | 1.122 ms | **0.638 ms** | **1.76×** | **99.1%** |
| `1024²` L2 (16 MB) | `16:1` | 0.487 ms | 0.639 ms | 1.126 ms | **0.645 ms** | **1.75×** | **98.7%** |
| `1024²` L2 (16 MB) | `32:1` | 0.967 ms | 0.638 ms | 1.606 ms | **0.977 ms** | **1.64×** | **98.5%** |
| `4096²` DRAM (256 MB) | `64:1` | 0.488 ms | 1.264 ms | 1.753 ms | **1.276 ms** | **1.37×** | **97.6%** |

**Key finding:** Inside an Ada Lovelace SM, the Tensor Core (`HMMA`) pipeline and the Texture (`L1TEX`) pipeline are **genuinely independent hardware units** — interleaving them achieves **`97.6%–99.1%` overlap efficiency** (up to **`1.76×` speedup**, out of a theoretical `1.77×` ceiling when `T_HMMA = 0.488 ms` and `T_TEX = 0.634 ms`), whether `TEX` is L2-resident or DRAM-bound (`4096²`), and regardless of which pipeline is the critical path (`16:1` TEX-bound or `32:1` HMMA-bound)!

---

## 2. Cross-Stream & CUDA Graph Overlap (Separate GEMM & `tex2D` Kernels)

| Workload (Blocks) | `GEMM` Only | `TEX` Only | Sequential | 2-Stream | CUDA Graph | Speedup (Graph) | Overlap % |
|---|---:|---:|---:|---:|---:|---:|---:|
| `partial_sm_gemm256_k4096_L2` (`16` blks) | 0.081 ms (7 TF) | 0.125 ms | 0.178 ms | 0.126 ms | **0.120 ms** | **1.49×** | 107.3% |
| `partial_sm_gemm512_k4096_L2` (`64` blks) | 0.087 ms (25 TF) | 0.193 ms | 0.241 ms | 0.227 ms | **0.214 ms** | **1.13×** | 75.9% |
| `partial_sm_gemm512_k4096_DRAM` (`64` blks) | 0.087 ms (25 TF) | 0.213 ms | 0.271 ms | 0.231 ms | **0.222 ms** | **1.22×** | 89.4% |
| `matched_gemm1024_k4096_tex256` (`256` blks) | 0.172 ms (50 TF) | 0.371 ms | 0.493 ms | 0.490 ms | **0.461 ms** | **1.07×** | 47.4% |
| `matched_gemm1024_k4096_tex1024` (`256` blks) | 0.180 ms (48 TF) | 0.366 ms | 0.468 ms | 0.438 ms | **0.430 ms** | **1.09×** | 64.3% |
| `matched_gemm1024_k4096_tex4096` (`256` blks) | 0.160 ms (54 TF) | 0.265 ms | 0.406 ms | 0.349 ms | **0.353 ms** | **1.15×** | 45.2% |
| `full_gpu_gemm2048_tex1024_L2` (`1024` blks) | 0.280 ms (61 TF) | 0.642 ms | 0.882 ms | 0.861 ms | **0.852 ms** | **1.03×** | 24.9% |
| `full_gpu_gemm2048_tex4096_DRAM` (`1024` blks) | 0.274 ms (63 TF) | 1.212 ms | 1.485 ms | 1.443 ms | **1.436 ms** | **1.03×** | 18.3% |

### 8-Stage Pipeline (`Seq8` vs `Pipe8` across 2 streams)
- `pipe8_gemm512_tex1024_L2`: `Seq8 = 1.465 ms` → `Pipe8 = 1.379 ms` (**`1.06×`**)
- `pipe8_gemm1024_tex4096_DRAM`: `Seq8 = 1.701 ms` → `Pipe8 = 1.504 ms` (**`1.13×`**)

---

## 3. Answer to Research Question #7

- **YES — Tensor Cores and Texture Units CAN execute simultaneously at ~98–99% overlap efficiency**, *but* **how you schedule them determines everything:**
  1. **Cross-stream concurrency fails at full GPU occupancy (`18%–25%` overlap, `1.03×`):** Full-grid GEMMs (`2048²` = `1,024` blocks across `66` SMs) occupy all SM block slots wave-by-wave, starving the second stream even though the texture units are sitting idle inside those SMs. Only partial-SM kernels (`16–64` blocks) get high cross-stream overlap (`76%–107%`, `1.13×–1.49×`).
  2. **Intra-SM fusion (`HMMA` + `TEX` interleaved in one kernel or warp-specialized block) unlocks true dual-engine execution (`97.6%–99.1%` overlap, up to `1.76×` speedup):** Issuing `TEX.SCR.LL` and `HMMA.16816.F32` inside the same SM hides virtually 100% of the shorter pipeline's latency — directly validating fused hybrid Tensor-Core + Texture layers (like a fused `WMMA` projection + `tex2D` feature lookup + `WMMA` readout)!
