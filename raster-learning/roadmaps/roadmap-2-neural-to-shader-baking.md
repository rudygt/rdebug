# Roadmap 2: `Neural-to-Shader Baking` — Real-Time Vision LUTs (`tex3D`) & Teacher-Supervised `DiffMesh` (`OpenGL 4.6 / WebGPU`)

**Parent project:** `texel` / `rdebug/raster-learning`  
**Status:** Ready for independent session execution  
**Target Hardware:** NVIDIA GeForce RTX 4070 Ti SUPER (`sm_89`, OpenGL 4.6 via Mesa `d3d12`, CUDA 12.5) + AMD Ryzen 7 7800X3D

---

## 1. Motivation & Proven Prior Results

Unlike LLM point-hash lookups (where `TEX` only edged `__ldg` by `1.02×`), **continuous 2D/3D spatial workloads** are where fixed-function GPU graphics units deliver **unconditional, massive hardware wins**:
1. **Hardware `tex2D`/`tex3D` interpolation (Phase 0 & Phase 1):** On random 2D queries, `tex2D UNORM16` is **`2.15×–2.90×` faster** than hand-tuned CUDA software bilinear (`4.4×–5.0×` vs `F.grid_sample`), **`43.4×` faster** than Triton-fused FP16 Tensor Core MLPs, and random 3D `256³` `tex3D` is **`2.13×` faster** than software trilinear.
2. **Differentiable Movable-Vertex Mesh (`DiffMesh`, Trick #5):** Starting from a blind `8×8` grid, GPU `dL/d(x, y)` + Variable-Projection + Dyn-Levin-Rippa data-dependent edge flips hit **`41.93 ± 0.38 dB`** on S4 sharp creases with only **`256` vertices (`5.8 KB`)** — beating `SIREN-16K` (`37.45 dB`, `65 KB`) by **`+4.5 dB`** and `16,384`-vert Uniform (`35.81 dB`, `64 KB`) by **`+6.1 dB`** — and rasterized directly on **OpenGL 4.6 hardware at `187.0–190.5 Gpix/s`** (`0.022 ms` for `2048²`, **zero BVH**, ~`1,000×` faster than `SIREN-16K`).
3. **Two known bottlenecks we already diagnosed in Trick #5:**
   - Pure-Python edge flips took `~43 ms/frame` (needing `ProcessPoolExecutor` to bypass the GIL, saving `-1.12 s` wall time but leaving `874 ms` stall); porting the ~150-line flip loop to C++ drops it to `< 2 ms` (**100% stall hidden**).
   - Fixed `N_train = 8,192` probes starved small triangles at `V = 512`; querying a **pretrained neural teacher or dense image/heightmap** provides unlimited fresh probes every step!

**Core Hypothesis of Roadmap 2:**  
We can build a **two-track Neural-to-Shader Baker** that compiles pretrained vision networks (`DnLUT` / `SPF-LUT`) and continuous spatial fields (high-res images, depth maps, SDFs, neural teachers) into **zero-PyTorch, pure OpenGL 4.6 / CUDA `tex3D` / WebGPU shader artifacts** running at hundreds to thousands of FPS at 1080p–4K!

---

## 2. Environment & Reusable Assets

- **OpenGL 4.6 Hardware Path on WSL2 (works inside sandbox!):**
  ```bash
  GALLIUM_DRIVER=d3d12 MESA_D3D12_DEFAULT_ADAPTER_NAME=NVIDIA LD_LIBRARY_PATH=/usr/lib/wsl/lib ./your_gl_binary
  ```
  Always assert `GL_RENDERER` is not `llvmpipe`/`softpipe`.
- **CUDA:** `/usr/local/cuda/bin/nvcc -O3 -arch=sm_89 -std=c++17` (verify `TEX.SCR.LL` / `TLD` via `cuobjdump -sass`).
- **Python venv:** `/home/rudy/.venvs/onelayer/bin/python`.
- **Reusable code in this repo:**
  - `src/raster_learning/diff_mesh.py` — GPU VarPro + differentiable barycentric sliding + non-inversion rollback (`min_det > 0`).
  - `native/opengl_raster/trick5_render_diffmesh.cpp` — headless EGL + OpenGL 4.6 `GL_R32F` `noperspective` rasterizer (`187–190 Gpix/s`).
  - `native/cuda_texture/phase0_bench.cu` & `pixel_tex3d_bench.cu` — native `cudaArray` `tex3D<float4>` UNORM16 setup & timing.
- **External pretrained LUT repos to pull & bake (Track 2A):**
  - **`DnLUT` (CVPR 2025):** `https://github.com/Stephen0808/DnLUT` (~500 KB color image denoiser LUTs)
  - **`SPF-LUT` / `DFC` (CVPR 2024):** `https://github.com/leenas233/DFC` (compressed 4× Super-Resolution LUTs with pretrained weights)
  - **`MuLUT` (ECCV 2022 / T-PAMI 2024):** `https://github.com/ddlee-cn/MuLUT`

---

## 3. Execution Plan

### Track 2A — Pretrained Vision LUTs (`DnLUT` / `SPF-LUT`) → Native `tex3D` & OpenGL `sampler3D` Shaders
1. **Pull & Verify Pretrained Reference:**
   - Clone `DnLUT` (color denoising, ~500 KB!) and/or `SPF-LUT` (4× super-resolution) and verify exact PyTorch PSNR/SSIM on standard test images (Set5 / Set14 / CBSD68 / Kodak).
2. **Export & Pack into Hardware 3D Textures:**
   - Map the pretrained 3D/4D LUT stages cleanly onto hardware **`tex3D<float4>` UNORM16** (CUDA) and **`GL_RGBA16` / `GL_RGBA16F` `sampler3D`** (OpenGL 4.6 fragment shader).
   - For 4D LUTs (if any stage uses 4 inputs `(a, b, c, d)`), implement 4D tetrahedral/simplex interpolation via **2 hardware `tex3D` trilinear fetches + 1 `mix()`** (cutting manual interpolation math by `8×`!).
3. **Head-to-Head Silicon Benchmark (`1080p` and `4K` frames):**
   - Verify exact pixel-level equivalence (`ΔPSNR <= 0.05 dB`, `RMSE < 1e-3`) between PyTorch reference and our OpenGL 4.6 / CUDA `tex3D` shader.
   - Benchmark steady-state frame time (ms & FPS) at `1920×1080` and `3840×2160` comparing:
     1. Original PyTorch `DnLUT` / `SPF-LUT` implementation,
     2. Compact CNN baseline (e.g., DnCNN / FSRCNN / Real-ESRGAN-tiny in FP16 PyTorch),
     3. CUDA Software Global-Memory LUT (`__ldg`), and
     4. **Native Hardware `tex3D` CUDA & OpenGL 4.6 `sampler3D` Fragment Shader!**
4. *(Optional Stretch)* Distill a stronger modern denoiser/upscaler (e.g., SwinIR-light / NAFNet) into a `DnLUT`-sized LUT bank on your 4070 Ti SUPER, then bake into the exact same OpenGL shader!

### Track 2B — C++ Async Edge Flipper + Teacher-Supervised `DiffMesh` + OpenGL/WebGPU Baker
1. **C++ Port of Data-Dependent Edge Flips (`native/cpp_mesh/edge_flips.cpp`):**
   - Port `data_dependent_edge_flips_cpu` (half-edge adjacency + vectorized probe error evaluation + sliver/min-probe guards) to clean C++17 (compiled as a `ctypes` `.so` or `pybind11` extension).
   - Benchmark per-frame CPU flip latency (`target: < 2 ms` vs Python's `43 ms` — a **>20× CPU speedup**!) and re-verify our **Async 7800X3D → 4070 Ti SUPER double-buffered pipeline** achieves **`0.0 ms` GPU stall** (100% overlap!).
2. **Teacher-Supervised Dense Probe Baking (Solving `V = 512..2048` Starvation):**
   - Replace fixed `8,192` static probes with **fresh random probes queried every frame** from:
     - S4 exact/SIREN teacher (testing if `DiffMesh` at `V = 256..512` breaks **`45–55+ dB`**!),
     - Real 2D RGB images (e.g., sharp vector art / cartoons / high-contrast photos — `RGBA` 3-channel vertex colors!),
     - Real 2D Signed Distance Fields (SDFs) / heightmaps.
   - Add an optional **hybrid `DiffMesh` + coarse `tex2D` residual atlas** mode (mesh captures sharp creases/discontinuities, tiny `32²`–`64²` UNORM16 texture captures smooth interior detail).
3. **Interactive OpenGL 4.6 & Single-File HTML WebGPU Viewer:**
   - Extend `trick5_render_diffmesh.cpp` to render **RGB `DiffMesh`** (`GL_RGBA16F` / `GL_RGBA8`, 3 channels per vertex) and measure `1080p`/`4K` throughput (`Gpix/s`).
   - Emit a tiny standalone HTML/WebGPU demo loading a `< 25 KB` baked `.mesh` binary so anyone visiting your `rdebug` blog can zoom smoothly into a baked `DiffMesh` live in their browser!

---

## 4. Strict Pass / Fail Gates (Scientific Honesty)

| Gate | Pass Criterion | What a Fail Means |
|---|---|---|
| **G1 (Vision LUT Equivalence)** | Native `tex3D` / OpenGL `sampler3D` matches PyTorch `DnLUT`/`SPF-LUT` within **`≤ 0.05 dB`** on Set5/CBSD68. | Check texel-center `0.5 + u*(R-1)` mapping or tetrahedral vs trilinear rounding. |
| **G2 (Vision Hardware Speedup)** | OpenGL `sampler3D` / CUDA `tex3D` beats PyTorch LUT by **≥ 10×** and beats CUDA software `__ldg` trilinear by **≥ 1.5×** at `1080p`/`4K` (targeting **≥ 200 FPS at 4K**). | Check texture cache thrashing (e.g., 4D slices exceeding L2) or redundant FBO passes. |
| **G3 (C++ Async `DiffMesh` Stall)** | C++ edge flipper runs in **`< 3 ms/frame`** on 7800X3D, reducing async GPU stall to **`< 2%` of total wall time**. | Profile adjacency map allocation; reuse pre-allocated flat arrays instead of `std::unordered_map`. |
| **G4 (Teacher-Baked `DiffMesh` Quality)** | With fresh teacher probes, S4 `DiffMesh` scales monotonically past **`45 dB`** at `V = 512` (zero inverted triangles, `min_det > 0`), and RGB image baking beats uniform grids by **≥ +4 dB** at matched vertex count. | Check edge-flip probe guard and VarPro regularization weight `reg`. |

---

## 5. Expected Deliverables
- `native/opengl_raster/shader_lut_bench.cpp` & `native/cuda_texture/lut_tex3d_bench.cu` (Track 2A)
- `native/cpp_mesh/edge_flips.cpp` + `src/raster_learning/diff_mesh_baker.py` + `webgpu_viewer.html` (Track 2B)
- `results/roadmap2_baking/` (JSONs, before/after visual comparisons, FPS bar charts SVG, honest Markdown report)
