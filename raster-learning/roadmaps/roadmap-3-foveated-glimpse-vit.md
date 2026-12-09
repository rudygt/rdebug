# Roadmap 3: `Foveated-Glimpse ViT` — Hardware `tex2DLod` Mipmap Attention for Vision & Document Transformers

**Parent project:** `texel` / `rdebug/raster-learning`  
**Status:** Ready for independent session execution  
**Target Hardware:** NVIDIA GeForce RTX 4070 Ti SUPER (`sm_89`, CUDA 12.5, 264 TMUs with native `tex2DLod` mipmap filtering)

---

## 1. Motivation & Proven Prior Results

Two results from our `texel` experiments point directly to a genuinely novel Vision/Multimodal Transformer drop-in:
1. **`TexInputGlimpse` beat EVERY baseline on real MNIST (Phase 4):** Instead of feeding a dense grid into a CNN or MLP, sampling the input image directly as a **hardware `tex2D` texture at 64 learned adaptive coordinates** hit **`98.41%` test accuracy** — beating `CompactCNN` (`98.07%`) AND `MLP-109K` (`98.32%`)!
2. **Coarse-to-fine + gradient decoupling solves high-res texture instability (Phase 4 & Trick #1):** We proved why naive high-resolution `grid_sample` / `tex2D` layers collapse or corrupt upstream Transformer residuals (`O(R)` spatial derivative noise), and we proved the exact fix: **start blurry/coarse, anneal sharper, and decouple fine-level coordinate gradients**.

**Why Hardware `tex2DLod` Mipmaps Are Made for Foveated Vision Transformers:**  
A standard Vision Transformer (ViT / SigLIP / Qwen-VL) slices a `512×512` image or document page into `1,024` uniform `16×16` patches — burning `O(1024²)` self-attention FLOPs on empty margins, sky, or uniform walls.  
Every NVIDIA GPU TMU has fixed-function **trilinear mipmap hardware (`tex2DLod(tex, u, v, lod)`)** that samples **any continuous `(u, v)` location at any continuous zoom scale `lod`** (Gaussian-pyramid anti-aliased!) in **one hardware instruction** — zero downsampling kernels, zero blur passes, zero coordinate-aliasing artifacts!

**Core Hypothesis of Roadmap 3:**  
Replacing a ViT's uniform dense patchifier with a **2-Pass Hardware `tex2DLod` Foveated Glimpse Patchifier** (Pass 1: coarse `8×8 = 64` peripheral mipmap tokens → router predicts `K = 64` adaptive `(u, v, lod)` zoom glimpses → Pass 2: `tex2DLod` hardware sampling feeds the standard ViT backbone) matches a full-resolution `512–1,024`-token uniform ViT using **≤ 25% of the tokens** and **≥ 2.5× faster end-to-end throughput** on high-resolution sparse-detail tasks (document OCR, small-object detection/counting, cluttered high-res classification)!

---

## 2. Environment & Reusable Assets

- **Python venv:** `/home/rudy/.venvs/onelayer/bin/python` (PyTorch `2.12.1+cu130`, Triton `3.7.1`, NumPy, SciPy). Local datasets already cached at `/home/rudy/repos/misc/learning/data/` (`mnist/`, `cifar-100-python/`).
- **CUDA:** `/usr/local/cuda/bin/nvcc -O3 -arch=sm_89 -std=c++17` (verify `TEX.SCR.LL` / `TXL` mipmap instructions via `cuobjdump -sass`).
- **Reusable code in this repo:**
  - `src/raster_learning/mnist_exp.py` — `TexInputGlimpse` adaptive coordinate sampling pattern.
  - `native/cuda_texture/phase4_mnist_eval.cu` — native `cudaArray` `tex2D` verification & batch-size latency harness.
  - `native/cuda_texture/concurrent_compute.cu` — intra-SM `HMMA || TEX` fusion pattern.

---

## 3. Execution Plan

### Phase A — High-Resolution Sparse-Detail Benchmarks (Where Foveation Actually Matters!)
*Do NOT test foveation only on `32×32` CIFAR-100 where every pixel already fits in 16 patches!* Test on a controlled progression from easy to genuinely high-resolution sparse-detail images:
1. **Task V1 (`Cluttered-HiRes-MNIST-256` & `512`):** `256×256` and `512×512` canvases containing 2–4 small digits (`18×18` px) + distractor strokes + mostly sparse background, asking for **sum / max / exact multi-digit classification** (impossible at low resolution; massive token waste for a uniform `16×16` ViT!).
2. **Task V2 (`Synthetic-DocQA / Mini-OCR-512`):** `512×512` rendered document pages with tiny sharp text lines/numbers in variable regions (directly mirroring real VLM document understanding!).
3. **Task V3 (`Real Natural Images`):** Pretrained **ViT / DeiT / SigLIP** retrofit on `224²–384²` fine-grained classification (e.g., Oxford-Pets / Food-101 / Imagenette / CIFAR-100 upscaled or high-res subset) to prove it transfers to real photographs, not just synthetic canvases.

### Phase B — Differentiable 2-Pass Mipmap Glimpse Module (PyTorch Training)
1. **Differentiable Mipmap Pyramid in PyTorch:**
   - Precompute a 4–5 level mipmap stack (`[I_0, I_1, I_2, I_3, I_4]` via 2× box/Gaussian average pooling — exact match to CUDA `cudaMallocMipmappedArray`!).
   - Given predicted continuous `(u, v) ∈ [-1, 1]²` and continuous scale `lod ∈ [0, L-1]`, sample levels `floor(lod)` and `ceil(lod)` via `F.grid_sample(..., mode='bilinear', align_corners=True)` and linearly blend by `frac(lod)` — **exact differentiable match to hardware `tex2DLod` trilinear mipmap filtering!**
2. **2-Pass Foveated Glimpse ViT Architecture:**
   - **Pass 1 (Peripheral Glance):** Sample an `8×8 = 64` coarse grid at high `lod` (`lod = 3`) → run a tiny 2-layer peripheral encoder → predict `K = 64` foveal glimpse boxes `(u_k, v_k, lod_k)` (each sampling a tiny `4×4` local patch around `(u_k, v_k)` at scale `lod_k`, plus Fourier/sinusoidal `(u_k, v_k, lod_k)` positional encoding!).
   - **Pass 2 (Standard ViT Trunk):** Concatenate the `64` coarse tokens + `64` foveal glimpse tokens (`128` tokens total vs `1,024` for a uniform `512²` ViT!) → feed into a **100% standard ViT** (or a **pretrained frozen/LoRA ViT**!).
3. **Anti-Collapse Training Guardrails (Directly From Our Phase 4 & Trick #1 Findings):**
   - **Coarse-to-fine `lod` annealing:** Clamp `lod_k >= 2.0` during early warmup epochs so glimpse coordinates receive smooth wide-basin gradients and never get trapped in flat background regions!
   - **Spatial-diversity / coverage regularizer:** Mild repulsion loss between glimpse centers `(u_k, v_k)` so all 64 glimpses don't collapse onto one single pixel!
   - **Gradient clipping / scaling on `(u, v)`** relative to the ViT trunk (`lr_coord = 0.25 * lr_trunk`) to prevent `O(R)` sharp-edge gradient spikes.
4. **Apples-to-Apples Baselines:**
   - `Uniform_ViT_LowRes` (`128` tokens total — iso-FLOP control! Proves foveal zoom actually beats simply downsampling the image!).
   - `Uniform_ViT_FullRes` (`512–1,024` tokens — accuracy ceiling & speed target!).
   - `Random_Glimpse_ViT` (`64` coarse + `64` random crops — proves the learned router actually finds informative regions!).

### Phase C — Native CUDA `tex2DLod` Hardware Mipmap Patchifier Kernel
1. Build `native/cuda_texture/foveated_mip_patchify.cu`:
   - Upload input images as **`cudaMallocMipmappedArray` (`UNORM8` / `UNORM16` RGBA)** with `cudaFilterModeLinear` + `cudaMipmapFilterModeLinear` (`tex2DLod<float4>`).
   - Fuse **glimpse coordinate decode + `4×4` local patch sampling via `16× tex2DLod<float4>` + FP16 packing** into a single CUDA kernel (SASS-verified to emit `TXL` / `TEX` mipmap instructions!), feeding directly into PyTorch/Tensor Core ViT attention.
   - Compare **exact numerical equivalence** (`max_diff < 1e-2` in UNORM8 / `< 1e-3` in UNORM16) vs PyTorch differentiable mipmap pyramid.
   - Benchmark end-to-end inference throughput (`images/s` & `ms/batch` at `bs = 1, 16, 64` for `512×512` inputs):
     - `Uniform_ViT_FullRes` (`1,024` tokens),
     - `Foveated_ViT` (PyTorch `grid_sample` mipmap),
     - **`Foveated_ViT` (Native CUDA `tex2DLod` mipmap patchifier)**, and
     - `Foveated_ViT` (CUDA software global-memory mipmap baseline — honest `TEX` vs `__ldg` attribution!).

---

## 4. Strict Pass / Fail Gates (Scientific Honesty)

| Gate | Pass Criterion | What a Fail Means |
|---|---|---|
| **G1 (Beats Iso-Token Low-Res & Random Glimpses)** | `Foveated_ViT` (128 tokens) beats BOTH `Uniform_ViT_LowRes` (128 tokens) and `Random_Glimpse_ViT` by **≥ +10% accuracy** on `V1`/`V2`. | Router is not localizing informative regions; check coarse-to-fine `lod` schedule, diversity regularizer, or reinforce/Gumbel-top-k discrete patch proposal. |
| **G2 (Matches Full-Res Uniform ViT)** | `Foveated_ViT` (128 tokens) lands within **`≤ 1.0%`** of `Uniform_ViT_FullRes` (`1,024` tokens) on `V1`/`V2` (and transfers cleanly to pretrained ViT on `V3`). | Needs 2 glimpse iterations or slightly wider glimpse patch (`6×6` instead of `4×4`). |
| **G3 (Real `tex2DLod` Hardware Win)** | Native CUDA `tex2DLod` patchifier beats PyTorch `grid_sample` mipmap by **≥ 4×** and beats CUDA software trilinear mipmap by **≥ 1.8×** (`max_diff < 1e-3` in UNORM16). | Check mipmap array layout or `tex2DLod` memory coalescing across warps. |
| **G4 (End-to-End Speedup)** | End-to-end `Foveated_ViT` (`512×512`) is **≥ 2.5× faster** than `Uniform_ViT_FullRes` at `bs = 1..64`. | Peripheral Pass-1 overhead is too heavy; shrink Pass-1 encoder to a 1-layer ConvNet/tiny ViT. |

---

## 5. Expected Deliverables
- `src/raster_learning/foveated_vit_exp.py` (differentiable mipmap `tex2DLod`, 2-pass foveated ViT, iso-token/random/full-res controls)
- `native/cuda_texture/foveated_mip_patchify.cu` (native `cudaMallocMipmappedArray` + `tex2DLod<float4>` patchifier benchmark)
- `results/roadmap3_foveated_vit/` (JSONs, SVG showing actual learned foveal glimpse boxes overlaid on `512×512` inputs + accuracy-vs-FPS Pareto plot, honest Markdown report)
