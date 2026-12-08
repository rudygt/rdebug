# Phase 4 (§8) Report — Real Data MNIST Classification (60K Train / 10K Test)

**Date:** 2026-12-08  
**Hardware:** NVIDIA GeForce RTX 4070 Ti SUPER (`sm_89`, 16 GB) · PyTorch `2.12.1+cu130` · `nvcc 12.5` native `tex2D`  
**Summary Figure:** [mnist_summary.svg](mnist_summary.svg)  
**Code & Data:** [mnist_exp.py](../../src/raster_learning/mnist_exp.py) · [phase4_mnist_eval.cu](../../native/cuda_texture/phase4_mnist_eval.cu) · [mnist_results.json](mnist_results.json) · [cuda_mnist_eval.json](cuda_mnist_eval.json)

---

## 1. Explicit Texture Role & Accuracy Comparison (15 Epochs, 3 Seeds)

| Model | What the Texture Stores | Params | FP32 / U16 Bytes | Test Acc (3-seed mean ± std) | Native `tex2D` U16 Acc (Seed 0) | Train Time |
|---|---|---:|---:|---:|---:|---:|
| `TexInputGlimpse` | **Input activations** (`28×28` image sampled at 64 adaptive coords) | 33,582 | 131.2 KB | **98.41 ± 0.04%** | — | 4.25s |
| `StandardMLP_109K` | None (dense baseline, 3.2× params) | 109,386 | 427.3 KB | **98.32 ± 0.05%** | — | 2.70s |
| `CompactCNN` | None (3-layer conv baseline) | 31,930 | 124.7 KB | **98.07 ± 0.14%** | — | 5.55s |
| `TexPatch_C2F` | **Persistent learned params** (`4×32²×4` stroke textures shared over 16 `7×7` patches) | 29,610 | 115.7 / **83.7 KB** | **97.54 ± 0.13%** | **97.63%** (`0.00%` Δ) | 4.60s |
| `CompactMLP` | None (parameter-matched dense baseline) | 34,990 | 136.7 KB | **97.48 ± 0.17%** | — | 2.38s |
| `TexGlobal_C2F` | **Persistent learned params** (`8×24²×4` textures, global `784→16` proj, C2F) | 32,378 | 126.5 / **90.5 KB** | **95.69 ± 0.07%** | **95.64%** (`0.00%` Δ vs FP32) | 4.61s |
| `TexGlobal_Naive` | **Persistent learned params** (same without coarse-to-fine ablation) | 32,378 | 126.5 KB | **94.18 ± 0.04%** | — | 4.53s |

---

## 2. Inference Latency at Batch 1 / 32 / 256 / 4096 (§8)

| Model / Backend | Batch 1 | Batch 32 | Batch 256 | Batch 4,096 | Peak Throughput |
|---|---:|---:|---:|---:|---:|
| **`TexPatch_C2F` (Native CUDA `tex2D` U16)** | **0.0164 ms** | **0.0297 ms** | **0.0303 ms** | 0.3459 ms | 11.84M img/s |
| **`TexGlobal_C2F` (Native CUDA `tex2D` U16)** | **0.0318 ms** | **0.0359 ms** | **0.0359 ms** | 0.1187 ms | 34.52M img/s |
| `CompactMLP` (PyTorch FP16) | **0.0670 ms** | **0.0672 ms** | **0.0766 ms** | 0.0573 ms | 71.43M img/s |
| `StandardMLP_109K` (PyTorch FP16) | **0.0947 ms** | **0.0952 ms** | **0.0589 ms** | 0.0720 ms | 56.88M img/s |
| `TexInputGlimpse` (PyTorch FP16) | **0.2708 ms** | **0.2593 ms** | **0.2704 ms** | 0.2384 ms | 17.18M img/s |
| `CompactCNN` (PyTorch FP16) | **0.3536 ms** | **0.2758 ms** | **0.2868 ms** | 4.2163 ms | 0.97M img/s |

---

## 3. Key Takeaways (Honest Assessment)

1. **Input-activation texture sampling (`TexInputGlimpse`, `98.41%`) won #1 accuracy overall** — beating `CompactCNN` (`98.07%`), `CompactMLP` (`97.48%`), and even the 3.2× larger `StandardMLP_109K` (`98.32%`) by dynamically routing 64 deformable 2D glimpses onto each digit's strokes.
2. **Persistent learned stroke textures (`TexPatch_C2F`, `29.6K` params — smallest model!) hit `97.54%` (seed 0: `97.63%`)**, edging out parameter-matched `CompactMLP` (`97.48%`, 35K params) with **zero convolution filters** and **0.00% quantization accuracy loss** when exported to native hardware `tex2D UNORM16` (`83.7 KB` total footprint!).
3. **Coarse-to-Fine Mipmap training transferred cleanly to real 784-D MNIST:** `TexGlobal_C2F` jumped **`+1.51%`** over `TexGlobal_Naive` (`95.69%` vs `94.18%`) with zero extra parameters or epochs.
4. **Latency nuance (small-batch win vs. huge-batch GEMM reality):**
   - At **batch 1 / 32 / 256**, single-kernel fused native CUDA `TexPatch_C2F` (`16.2 µs / 29.7 µs / 30.3 µs`) is **`9.3×–21.9×` faster than `CompactCNN`** and **`2.3×–4.1×` faster than `CompactMLP`**.
   - At **batch 4,096**, `CompactMLP` FP16 saturates Tensor Cores (`0.057 ms`, `71.4M img/s`), beating our scalar-FMA `TexPatch` warp kernel (`0.346 ms`, `11.8M img/s`) and `TexGlobal` (`0.119 ms`, `34.5M img/s`), while both remain **`12×–36×` faster than `CompactCNN`** (`4.216 ms`).
