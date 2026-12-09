# Raster Learning — Graphics-Native Machine Learning on Real GPU Silicon

> **Can fixed-function GPU graphics hardware — hardware `tex2D`/`tex3D` texture units, block-linear `cudaArray` tiling, hardware triangle rasterizers, and intra-SM `HMMA || TEX` concurrency — serve as real machine-learning compute rather than just turning inputs into images?**

This folder contains the full empirical investigation, custom CUDA / OpenGL 4.6 kernels, PyTorch/Triton baselines, raw JSON measurements, and plots from testing [raster-learning-roadmap.md](raster-learning-roadmap.md) end-to-end on real desktop silicon:

- **GPU:** NVIDIA GeForce RTX 4070 Ti SUPER (`sm_89`, 66 SMs, 48 MB L2, 16 GB GDDR6X, 672.1 GB/s nominal)
- **CPU:** AMD Ryzen 7 7800X3D (used for asynchronous game-engine-style CPU→GPU mesh/topology frame building)
- **Stack:** CUDA 12.5 (`nvcc -arch=sm_89`, SASS-verified via `cuobjdump`), OpenGL 4.6 (Mesa `d3d12` hardware path), PyTorch `2.12.1+cu130`, Triton `3.7.1`

---

## Executive Summary (The Honest Verdict)

Graphics hardware is **not** a universal drop-in replacement for dense matrix multiplication on arbitrary high-dimensional data — several tempting ideas **cleanly failed** when tested rigorously (including literal RGB text packing, naive high-D textures without coarse-to-fine training, cross-stream GEMM overlap at full SM occupancy, and continuous 2D linear-projected Transformer FFNs).

**Where graphics-native ML genuinely wins on real silicon — and wins big:**

1. **Differentiable Movable-Vertex Meshes (`DiffMesh`) + OpenGL 4.6 Hardware Rasterization ([Report](results/trick5_diffmesh/TRICK5_DIFFMESH_REPORT.md)):**
   Backpropagating `dL/d(x, y)` through barycentric coordinates + exact GPU Variable-Projection + async 7800X3D error-driven edge flips snaps a blind `8×8` mesh onto sharp diagonal creases (`S4`). With just **`256` vertices (`5.8 KB` total, incl. `xy + uint16` indices)**, `DiffMesh` hits **`41.93 ± 0.38 dB`** — beating `16,384`-vertex Uniform (`35.81 dB`, `64 KB`) by **`+6.1 dB`** and `SIREN-16K` (`37.45 dB`, `65 KB`) by **`+4.5 dB`** — and renders directly on RTX 4070 Ti SUPER OpenGL 4.6 hardware at **`187.0–190.5 Gpix/s`** (`0.022 ms` for `2048×2048`, **zero BVH**, ~`1,000×` faster than `SIREN-16K`).
2. **Parallel Sparse Texture-Memory Transformer FFN (`TexEngram`) + Intra-SM `HMMA || TEX` Fusion ([Report](results/tex_ffn/TEX_FFN_REPORT.md)):**
   Keeping a compact `d_ff=256` Tensor Core FFN and running a parallel multi-scale byte n-gram lookup branch (`12 × 256² × 4` UNORM16 `tex2DLayered` tables, `+12.58M` sparse params) **simultaneously inside the same SM** (`Warps 0..7` on `HMMA.16816.F32` || `Warps 8..11` on `TEX.SCR.LL` + context gate) beats a **3× wide `DenseFFN_Wide_768`** on TinyStories by **`-0.115 BPB`** (`1.1738` vs `1.2886 BPB`, `74.32%` vs `71.94%` byte accuracy, `0.00001 BPB` UNORM16 loss) while running **`2.18×` faster (`0.7257 ms` vs `1.5808 ms`)** at flat `O(1)` latency from `64² → 256²`.
3. **2D Spatial Fields & Pure-CUDA Texture Training ([Phase 1](results/phase1/PHASE1_REPORT.md) · [Phase 3](results/phase3/PHASE3_REPORT.md) · [Concurrent](results/phase3/CONCURRENT_REPORT.md)):**
   Hardware `tex2D UNORM16` is **`2.15×–2.90×` faster** than hand-tuned CUDA software bilinear on random 2D queries (`2.13×` on random 3D `256³`), **`43.4×` faster** than Triton-fused FP16 Tensor Core MLPs on 2D fields (`S1–S4`) while being `+9.9 to +21.5 dB` more accurate, and achieves **`97.6%–99.1%` intra-SM `HMMA + TEX` hardware overlap**.

---

## Visual Highlights

### 1. Trick #5 — Differentiable Movable-Vertex Mesh (`DiffMesh`) + `187–190 Gpix/s` OpenGL 4.6

![DiffMesh Summary and Learned S4 Wireframe](results/trick5_diffmesh/diff_mesh_summary.svg)

*Left: actual learned `256`-vertex `DiffMesh` edges (cyan) snapping onto S4's true origami creases (orange) from a blind `8×8` start with zero inverted triangles (`min_det > 0`). Middle: S4 accuracy vs. vertex count showing `DiffMesh` (`41.93 dB` in `5.8 KB`) passing `SIREN-16K` (`37.45 dB`) and `16,384`-vertex uniform grids. Right: 3-way ablation proving movable vertices + data-dependent edge flips are super-additive (`+14.5 dB` combined), plus GIL-free async 7800X3D→GPU savings and `187.0–190.5 Gpix/s` OpenGL 4.6 hardware rasterization.*

### 2. Trick #1 — Parallel Sparse Texture Memory (`TexEngram`) Inside a Transformer FFN

![TexFFN and TexEngram Summary](results/tex_ffn/tex_ffn_summary.svg)

*Left: TinyStories (19.4 MB, 2 seeds) held-out Test BPB — continuous linear-projected 2D `TexFFN` hits a 2D bottleneck (`1.3866 BPB`), while discrete multi-scale n-gram `TexEngram` scales monotonically from `64²` → `256²` (`1.2183 → 1.1738 BPB`), crushing 3× wide `DenseFFN_Wide_768` (`1.2886 BPB`) with 37% fewer dense params and `0.00001 BPB` UNORM16 quantization loss. Right: real RTX 4070 Ti SUPER FFN latency (`N = 65,536` tokens, bit-exact `0.00e+00`) — warp-specialized intra-SM `HMMA || TEX` runs in `0.7257 ms` (`2.18×` faster than `Wide-768`, flat `O(1)` across `64²→256²`; honest `TEX` vs `__ldg` split = `1.02×`).*

### 3. U-Net (`g=4`) + `TexEngram` UNORM16 + 2-Level Foveated Tile Memory

![U-Net TexEngram Foveated Summary](results/unet_foveated_engram/unet_foveated_summary.svg)

*Combining Trick #1 `TexEngram` with `Foveated-HyperPixel`'s U-Net `g=4` patching and 2-level Foveated Tile Memory (`leak = 0.000000` verified): `TexEngram` in Enc/Dec rescues pure dense `U-Net g=4` by `-0.173 BPB` (`1.4065 → 1.2335`) while shrinking trunk FFN `2.7×`; 2-level Foveated zoom cuts distant-entity recall BPB to `2.164` (`U-Net`) and `2.114` (`Flat_TexEngram_Foveated`, #1 overall) while running `3.52×` faster than full flat attention at a `2,560B` (`5×T`) horizon.*

### 4. Intra-SM `HMMA || TEX` Concurrency vs. Cross-Stream Overlap

![Intra-SM HMMA + TEX Concurrency](results/phase3/concurrent_overlap.svg)

*Running Tensor Core GEMMs and `tex2D` lookups on two separate CUDA streams drops to only `18%–25%` overlap once the GEMM fills all 66 SMs. Fusing `HMMA.16816.F32` and `TEX.SCR.LL` inside the same SM recovers **`97.6%–99.1%` hardware overlap** (`1.76×` speedup, bit-verified).*

---

## Complete Experiment Index

| Experiment | Question Tested | Core Result | Honest Caveat / Falsification | Report & Figure |
|---|---|---|---|---|
| **Phase 0** | Hardware performance envelope (`tex2D`/`tex3D`, OpenGL 4.6, Triton MLP) | Random 2D `tex2D`: **1.45×–1.72×** (FP32) / **2.15×–2.90×** (UNORM16/8) vs CUDA SW (**4.4×–5.0×** vs `grid_sample`). Random 3D `256³`: **2.13×**. OpenGL 4.6 beats indexed CUDA **1.27×–1.35×** for `≥ 32 px/tri`. | Point fetch (`1.00×`), coherent FP32 sweeps (`1.00×`), planar `C=16` `tex2DLayered` (`0.90×`), and subpixel 2M-tri meshes (`0.09×`) do **not** win. | [PHASE0_REPORT.md](results/phase0/PHASE0_REPORT.md) |
| **Phase 1 (§11)** | S1–S4 2D synthetic lab (~16K params, 3 seeds, native `tex2D` eval) | `tex_rgba_64` (`tex2D UNORM16`, 32 KB) is **43.4× faster** than Triton-fused FP16 Tensor Core `mlp_relu_16k` AND **+9.9 to +21.5 dB** more accurate across S1–S4. Quantized `tex2D UNORM16` loses only `0.004–0.119 dB`. | `siren_16k` still leads peak accuracy on smooth sinusoidal targets (`S1/S2`) at **250×–387×** higher latency. | [PHASE1_REPORT.md](results/phase1/PHASE1_REPORT.md) · [SVG](results/phase1/pareto_s1_s4.svg) |
| **Phase 2 (Adaptive)** | Adaptive Delaunay meshes + async CPU→GPU frame pipeline + OpenGL 4.6 | **4×–9× fewer vertices** than uniform grids (`+8.7 dB` on S3, `+3.6 dB` on S4 at `V=1,024`). Double-buffered async CPU remeshing cuts GPU stall **`207 ms → 0.0 ms`**. OpenGL 4.6 rasterizes learned meshes at **`167.9 Gpix/s`**. | Topology metadata (`~24 B/vert`) narrows total-byte advantage; centroid-only splits stall at `34.0 dB` on S4 (solved by Trick #5). | [PHASE2_REPORT.md](results/phase2/PHASE2_REPORT.md) · [SVG](results/phase2/phase2_adaptive_summary.svg) |
| **Phase 3 (Backend)** | Fused native CUDA `tex2D` MultiRes + scatter-add backward + pure-CUDA training | Fusing `MultiResTexture` into 3× `TEX.SCR.LL` + `__constant__` MLP jumps **58.7×** (`2.08 ms → 0.0355 ms`, **29.5 GQ/s**). Pure-CUDA training *through* `tex2D` runs **7×–18× faster** than PyTorch (`18×–53×` faster/step than BF16 MLP/SIREN). | Naive Morton sorting slows `atomicAdd` backward (`0.54×`); pairing with `__match_any_sync` warp aggregation turns it into **2.4×–3.6×**. | [PHASE3_REPORT.md](results/phase3/PHASE3_REPORT.md) · [SVG](results/phase3/pareto_s1_s4_v2.svg) |
| **Phase 3 (Concurrent)** | Tensor Core `HMMA` + Texture `TEX` overlap | Intra-SM warp-level interleaving (`HMMA.16816.F32` + `TEX.SCR.LL`) hits **`97.6%–99.1%` overlap** (up to **`1.76×`** speedup, bit-verified). | Cross-stream overlap collapses to **`18%–25%`** when full-GPU GEMMs saturate all 66 SMs. Must fuse inside the SM. | [CONCURRENT_REPORT.md](results/phase3/CONCURRENT_REPORT.md) · [SVG](results/phase3/concurrent_overlap.svg) |
| **Phase 4 (S7/S8 High-D)** | Learned 2D projections + `K` textures in 16D–128D + negative controls | Naive training collapses in 64D (`R² = -0.03`); **Coarse-to-Fine mipmap training (`4→12→24`)** fixes it completely: **#1 overall** on `S7a_D16` (`R² = 0.9983`, **3.9×** faster than Triton-MLP) and **`+0.951`** on `S7a_D64` (vs `mlp_gelu` `+0.563`, **1.88×** faster). | Negative controls (`S8a` 6-way parity, `S8b` high-rank 64D) fail cleanly (`R² ≈ 0`). At `D=128`, input projection GEMM is 82% of runtime. | [PHASE4_REPORT.md](results/phase4/PHASE4_REPORT.md) · [SVG](results/phase4/phase4_highd_summary.svg) |
| **Phase 4 (MNIST)** | Real 60K/10K digit classification (~30K–35K params, batch 1..4096) | `TexInputGlimpse` hits **#1 accuracy (`98.41%`)**, beating `CompactCNN` (`98.07%`) & `MLP-109K` (`98.32%`). `TexPatch_C2F` (`83.7 KB U16`) hits **`97.63%`** with `0.00%` `tex2D UNORM16` loss in **`16.2–30.3 µs`** at batch `1–256` (**9.3×–21.9×** faster than CNN). | Honest draw: `CompactCNN` leads `TexPatch` on raw accuracy (`98.07%` vs `97.54%`), and Tensor Core `CompactMLP` wins at `bs = 4,096`. | [MNIST_REPORT.md](results/mnist/MNIST_REPORT.md) · [SVG](results/mnist/mnist_summary.svg) |
| **Phase 4 (Pixel Text)** | Pixel-inspired 3-byte RGB packing vs `PatchEmbed` vs `Tex3D` on TinyShakespeare | Native CUDA `tex3D UNORM16` tokenizes UTF-8 triplets at **`191.3 GB/s`**. Local AR decoding + learned byte palettes + compact `24×6³×4` cubes cut **`-1.169 bpb`** off literal Pixel (`3.863 → 2.694 bpb`, closing 97.5% of the gap to `PatchEmbed_LocalAR`). | **Clean falsification of RGB text packing:** the `2.7×` speedup is 100% from 3-byte patching (`T=64` vs `192`), NOT RGB encoding; ASCII `[a-z]` jams into `0.1%` of the raw RGB cube. | [PIXEL_TEXT_REPORT.md](results/pixel_text/PIXEL_TEXT_REPORT.md) · [SVG](results/pixel_text/pixel_text_summary.svg) |
| **Trick #1 (`TexEngram`)** | Transformer FFN + parallel sparse `tex2D` memory + intra-SM `HMMA \|\| TEX` kernel on TinyStories (19.4 MB) | **`TexEngram_256_Gate`** (`1.21M` dense + `12.58M` U16 tex) hits **`1.1738 BPB`** (`74.32%` acc, `0.00001 BPB` U16 loss), **beating 3× wide `DenseFFN_Wide_768` (`1.2886 BPB`)** while running **`2.18×` faster (`0.7257 ms` vs `1.5808 ms`)** at flat `O(1)` latency (`64²→256²`). | Continuous 2D linear-projected `TexFFN` hit an `O(R)` gradient corruption bug (fixed) and a 2D linear bottleneck (`1.3866 BPB`). For discrete point-addressed `TexEngram`, `TEX` edges `__ldg(ushort4)` by **`1.02×`**; the `2.18×` win comes from sparse memory + intra-SM warp specialization. | [TEX_FFN_REPORT.md](results/tex_ffn/TEX_FFN_REPORT.md) · [SVG](results/tex_ffn/tex_ffn_summary.svg) |
| **Trick #5 (`DiffMesh`)** | Differentiable movable vertices (`dL/d(x,y)`) + GPU VarPro + async 7800X3D edge flips + OpenGL 4.6 | Blind `8×8` start → **`41.93 ± 0.38 dB`** on S4 creases at `V=256` (`5.8 KB` total!) — **`+15.0 dB`** vs Phase 2 Fixed Adaptive, **`+6.1 dB`** vs Uniform `128×128`, **`+4.5 dB`** vs `SIREN-16K` — rendering at **`187.0–190.5 Gpix/s`** on OpenGL 4.6 (`0.022 ms` for `2048²`, zero BVH). | S4 peaks at `V=256` for `N_train=8,192`. Pure-Python edge flips need `ProcessPoolExecutor` to bypass the GIL (`-1.12s` real wall savings on S4); porting flips to C++ hides 100% of CPU time. | [TRICK5_DIFFMESH_REPORT.md](results/trick5_diffmesh/TRICK5_DIFFMESH_REPORT.md) · [SVG](results/trick5_diffmesh/diff_mesh_summary.svg) |
| **U-Net + `TexEngram` + Foveated** | Combining Trick #1 `TexEngram` with U-Net `g=4` patching & 2-level Foveated Tile Memory (`leak=0.000000`) | `TexEngram` rescues pure dense `U-Net g=4` by **`-0.173 BPB`** (`1.4065 → 1.2335`) with a `2.7×` skinnier trunk FFN; Foveated zoom hits **`2.1638`** distant-entity BPB (`U-Net`) & **`2.1144`** (`Flat_TexEngram_Foveated`, #1 overall, `0.00000` U16 loss). `U-Net` wins `1.20×–1.27×` at `T=2048` and **`3.52×`** at `5×T = 2,560B` horizon. | At short `T≤512`, `Flat_TexEngram_Foveated` wins on both BPB (`1.1788` vs `1.2246`) and latency; `U-Net g=4` wins once active context reaches `T≥1024` or multi-KB `5×T` horizons. | [UNET_FOVEATED_REPORT.md](results/unet_foveated_engram/UNET_FOVEATED_REPORT.md) · [SVG](results/unet_foveated_engram/unet_foveated_summary.svg) |

---

## Repository Layout

```text
raster-learning/
├── README.md                           # This write-up & executive index
├── raster-learning-roadmap.md          # Original research roadmap, falsification gates & taxonomy
├── src/raster_learning/                # Python/PyTorch models, datasets & training harnesses
│   ├── datasets.py                     # S1–S4 2D benchmarks (smooth, multifreq, peaks, irregular creases)
│   ├── fields.py                       # TextureScalar, TextureField, MultiResTexture, RegularMeshField, MLP, SIREN
│   ├── adaptive.py                     # Phase 2 adaptive Delaunay + async CPU->GPU pipeline
│   ├── diff_mesh.py                    # Trick #5: differentiable movable-vertex mesh + VarPro + async edge flips
│   ├── projections.py                  # Phase 4 high-D HybridTexField + S7/S8 tasks
│   ├── mnist_exp.py                    # Phase 4 MNIST benchmark
│   ├── pixel_text_exp.py / pixel_v2_exp.py  # Pixel v1/v2 RGB vs PatchEmbed text benchmarks
│   └── tex_ffn_final_exp.py            # Trick #1: TinyStories DenseFFN vs Cont2D TexFFN vs TexEngram
├── native/
│   ├── cuda_texture/                   # Native CUDA C++ benchmarks & fused HMMA||TEX kernels (sm_89)
│   │   ├── phase0_bench.cu
│   │   ├── phase1_eval.cu
│   │   ├── phase3_tex_backend.cu
│   │   ├── concurrent_compute.cu
│   │   ├── phase4_hybrid_bench.cu
│   │   ├── phase4_mnist_eval.cu
│   │   ├── pixel_tex3d_bench.cu
│   │   ├── tex_ffn_bench.cu            # Trick #1: warp-specialized intra-SM HMMA||TEX bilinear TexFFN
│   │   └── tex_engram_bench.cu         # Trick #1: warp-specialized intra-SM HMMA||TEX vs HMMA||__ldg TexEngram
│   └── opengl_raster/                  # Headless EGL + OpenGL 4.6 hardware rasterizers
│       ├── phase0_raster.cpp
│       ├── phase2_render_adaptive.cpp
│       └── trick5_render_diffmesh.cpp  # Trick #5: 187–190 Gpix/s zero-BVH DiffMesh rasterizer
├── benchmarks/                         # Baselines, diagnostics & pure-Python SVG/report generators
├── tests/test_fields.py                # Boundary convention & float64 finite-difference gradcheck tests
└── results/                            # Raw JSON measurements, SVG plots & phase reports
```

---

## Quick Reproduction

Requires Python 3.10+ with PyTorch (CUDA), Triton, NumPy, SciPy, CUDA toolkit (`nvcc`), and EGL/OpenGL dev headers (`libegl-dev`, `libgl-dev`). Update `-arch=sm_89` to match your GPU compute capability.

```bash
# 1. Unit & float64 finite-difference gradient tests
python tests/test_fields.py

# 2. Trick #1: TexEngram CUDA fused intra-SM HMMA||TEX benchmark (N=65,536 tokens)
nvcc -O3 -arch=sm_89 -std=c++17 native/cuda_texture/tex_engram_bench.cu -o native/cuda_texture/tex_engram_bench
./native/cuda_texture/tex_engram_bench results/tex_ffn/cuda_tex_engram.json

# 3. Trick #5: Differentiable movable-vertex mesh + OpenGL 4.6 hardware rasterization
python src/raster_learning/diff_mesh.py
g++ -O3 -std=c++17 native/opengl_raster/trick5_render_diffmesh.cpp -o native/opengl_raster/trick5_render_diffmesh -lEGL -lGL
# On WSL2 NVIDIA GPU (omit env vars on native Linux with NVIDIA EGL):
GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA LD_LIBRARY_PATH=/usr/lib/wsl/lib \
  ./native/opengl_raster/trick5_render_diffmesh
python benchmarks/plot_trick5_report.py
```

*(Note: Text and MNIST experiments expect local copies of `tinystories_valid.txt`, `tinyshakespeare.txt`, and `mnist/` — update `DATA_PATH` at the top of those scripts if running on another machine.)*

---

## Follow-Up Roadmaps (Independent Next Sessions)

1. **[Roadmap 1 — `Retrofit-TexEngram`](roadmaps/roadmap-1-retrofit-texengram.md):** Prune 50–60% of early/middle SwiGLU FFN width in a pretrained LLM (`SmolLM2-360M` / `Qwen2.5-0.5B`), retrofit subword n-gram `TexEngram` UNORM16 tables + one late-layer `FoveatedTileMemory` block, KL-distill from the unpruned teacher, and benchmark a fused intra-SM SwiGLU `HMMA || TEX` CUDA kernel.
2. **[Roadmap 2 — `Neural-to-Shader Baking`](roadmaps/roadmap-2-neural-to-shader-baking.md):** Pack pretrained vision LUTs (`DnLUT` / `SPF-LUT`) into hardware `tex3D` / OpenGL 4.6 `sampler3D` shaders for real-time 1080p/4K denoising & 4× SR, and build a C++ async edge-flipping teacher-supervised `DiffMesh` baker + live WebGPU viewer.
3. **[Roadmap 3 — `Foveated-Glimpse ViT`](roadmaps/roadmap-3-foveated-glimpse-vit.md):** Scale `TexInputGlimpse` into a 2-pass Vision/Document Transformer using hardware `tex2DLod` trilinear mipmaps to match `512²` uniform ViTs with `≤ 25%` of the tokens.

