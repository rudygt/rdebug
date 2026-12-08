# Phase 3 (§7) Report — Fused Native CUDA `tex2D` MultiRes, Backward Scatter-Add & Full Training Speed

**Date:** 2026-12-08  
**Hardware:** NVIDIA GeForce RTX 4070 Ti SUPER (`sm_89`, 16 GB) · `nvcc 12.5` · PyTorch `2.12.1+cu130`  
**Updated Pareto Plot:** [pareto_s1_s4_v2.svg](pareto_s1_s4_v2.svg)  
**Raw Data:** [cuda_phase3.json](cuda_phase3.json) · [pytorch_train_step.json](pytorch_train_step.json)

---

## 1. Fused Native CUDA `tex2D` MultiRes Forward (`16²/32²/48²×4 + MLP 12→32→1`)

- `cuobjdump -sass` confirms **3 back-to-back hardware `TEX.SCR.LL` instructions** inside `k_tex2d_multires_fwd`, with the `12→32→1` readout (`449` floats = `1.8 KB`) held in `__constant__` memory and executed entirely in registers.
- For `UNORM16` (`30.4 KB` total model size), affine dequantization (`scale`, `offset`) is folded algebraically into `W1` and `b1` for **zero extra runtime ops**.

### Inference Latency (`N = 1,048,576` random queries)
| Backend | Median GPU ms | Throughput | Speedup vs PyTorch | Speedup vs Triton-MLP | Speedup vs SIREN |
|---|---:|---:|---:|---:|---:|
| PyTorch eager `F.grid_sample` FP32 | **2.0823 ms** | **0.50 GQ/s** | 1.0× | 0.3× | 2.6× |
| Fused CUDA SW bilinear + const MLP | **0.0461 ms** | **22.76 GQ/s** | 45.2× | 13.2× | 117.6× |
| Fused native `tex2D` FP32 + const MLP | **0.0420 ms** | **24.98 GQ/s** | 49.6× | 14.5× | 129.1× |
| **Fused native `tex2D` UNORM16 + const MLP (30 KB)** | **0.0355 ms** | **29.52 GQ/s** | 58.6× | 17.1× | 152.6× |

### Accuracy on Trained `tex_multires` Weights (256×256 Dense Grid, Seed 0)
| Task | PyTorch Ref PSNR | `cuda_sw_fused` | `tex2d_fused_fp32` (ΔPSNR) | `tex2d_fused_u16` (ΔPSNR) |
|---|---:|---:|---:|---:|
| S1 | 63.67 dB | 63.67 dB (`0.000`) | 63.43 dB (`-0.241`) | 63.43 dB (`-0.241`) |
| S2 | 43.61 dB | 43.61 dB (`0.000`) | 43.59 dB (`-0.017`) | 43.59 dB (`-0.017`) |
| S3 | 53.34 dB | 53.34 dB (`0.000`) | 53.30 dB (`-0.038`) | 53.30 dB (`-0.038`) |
| S4 | 36.43 dB | 36.43 dB (`0.000`) | 36.42 dB (`-0.010`) | 36.42 dB (`-0.010`) |

---

## 2. Backward Scatter-Add: Contention, Spatial Sorting & Warp Aggregation

Comparing plain `atomicAdd` on random vs Morton-sorted coordinates against `__match_any_sync` warp-aggregated scatter-add (`N = 1,048,576`, `C = 4`):

| Texture Size | `atomic_random` | `atomic_sorted` (Morton) | `warp_agg_sorted` (`__match_any_sync`) | Speedup vs Random / Sorted |
|---|---:|---:|---:|---:|
| `64×64` | 0.4474 ms | 0.8262 ms (0.54×) | **0.1852 ms** | **2.41× / 4.46×** |
| `256×256` | 0.3962 ms | 0.5107 ms (0.78×) | **0.1093 ms** | **3.62× / 4.67×** |
| `1024×1024` | 0.3955 ms | 0.4279 ms (0.92×) | **0.2955 ms** | **1.34× / 1.45×** |

**Key systems insight:** Naively sorting queries into Morton order **hurts** plain `atomicAdd` (`0.54×–0.78×` slower on `64²–256²`) because adjacent threads in a warp collide on the exact same 2×2 texel cell. Adding **`__match_any_sync` warp-level reduction** turns that locality into a **`2.41×–3.62×` speedup** over random atomics (`4.5×–4.7×` over naive sorted atomics), with `5.96e-8` max FP32 difference.

---

## 3. Full Training Step Comparison — Answering Research Question #6

*Does the inference advantage survive backward propagation, Adam updates, and texture staging?*

| Model / Backend | `bs = 2,048` | `bs = 16,384` | `bs = 65,536` | `bs = 262,144` | Speedup @ 262K vs `MLP BF16` |
|---|---:|---:|---:|---:|---:|
| **`tex_rgba_64` Native CUDA (`tex2D` Array + Staging)** | 0.0471 ms | 0.0552 ms | 0.0707 ms | **0.1545 ms** | 18.1× |
| `tex_rgba_64` Native CUDA (`tex2D` Pitch2D, zero staging) | 0.0492 ms | 0.0492 ms | 0.0693 ms | **0.1512 ms** | 18.5× |
| `tex_rgba_64` Native CUDA (SW bilinear) | 0.0430 ms | 0.0493 ms | 0.0651 ms | **0.1526 ms** | 18.4× |
| **`tex_multires` Native CUDA (`tex2D` Array + Staging)** | 0.1311 ms | 0.2254 ms | 0.3471 ms | **1.1756 ms** | 2.4× |
| `tex_rgba_1024` (16 MB) Native CUDA (`Pitch2D`, zero staging) | 0.2222 ms | 0.2171 ms | 0.2487 ms | **0.3338 ms** | 8.4× |
| `tex_rgba_1024` (16 MB) Native CUDA (`Array` + Staging) | 0.2637 ms | 0.2570 ms | 0.2894 ms | **0.3879 ms** | 7.2× |
| `tex_rgba_64` PyTorch eager FP32 | 0.7556 ms | 0.7766 ms | 0.7751 ms | **0.8094 ms** | 3.5× |
| `tex_multires` PyTorch eager FP32 | 1.1495 ms | 1.1020 ms | 1.1043 ms | **1.8616 ms** | 1.5× |
| `mlp_relu_16k` PyTorch BF16 AMP | 1.0481 ms | 1.0502 ms | 1.0345 ms | **2.8031 ms** | 1.0× |
| `mlp_relu_16k` PyTorch FP32 | 0.9331 ms | 0.8684 ms | 1.4719 ms | **5.4456 ms** | 0.5× |
| `siren_16k` PyTorch BF16 AMP | 1.5335 ms | 1.5024 ms | 2.5237 ms | **4.2455 ms** | 0.7× |
| `siren_16k` PyTorch FP32 | 0.9030 ms | 0.9190 ms | 1.9296 ms | **8.1265 ms** | 0.3× |

---

## 4. Real 2,000-Step End-to-End Pure-CUDA Training (Hardware `tex2D` Forward + Surrogate Backward)

| Task | Model | Training Backend | 2,000-Step Wall Time | Speedup vs PyTorch | Held-Out Grid PSNR |
|---|---|---|---:|---:|---:|
| S1 | `tex_rgba_64` | `cuda_sw_ctrl` | **195.1 ms** (0.098 ms/step) | **11.6×** | **65.55 dB** |
| S1 | `tex_rgba_64` | `cuda_tex2d_arr` | **211.7 ms** (0.106 ms/step) | **10.7×** | **65.42 dB** |
| S1 | `tex_multires` | `cuda_sw_ctrl` | **976.8 ms** (0.488 ms/step) | **6.7×** | **65.21 dB** |
| S1 | `tex_multires` | `cuda_tex2d_arr` | **1011.1 ms** (0.506 ms/step) | **6.5×** | **64.64 dB** |
| S4 | `tex_rgba_64` | `cuda_sw_ctrl` | **122.0 ms** (0.061 ms/step) | **20.3×** | **32.03 dB** |
| S4 | `tex_rgba_64` | `cuda_tex2d_arr` | **134.1 ms** (0.067 ms/step) | **18.5×** | **32.02 dB** |
| S4 | `tex_multires` | `cuda_sw_ctrl` | **926.1 ms** (0.463 ms/step) | **7.2×** | **36.78 dB** |
| S4 | `tex_multires` | `cuda_tex2d_arr` | **989.2 ms** (0.495 ms/step) | **6.8×** | **37.38 dB** |

---

## 5. Honest Architectural Verdict (RQ #6)

1. **Training speedup survives — dramatically:** Full 2,000-step native CUDA training finishes in **`0.13–0.21 s`** for `tex_rgba_64` (**10.7×–18.5×** faster than PyTorch) and **`~1.0 s`** for `tex_multires` (**6.5×–6.8×** faster than PyTorch). At `bs = 262K`, `tex_rgba_64` trains **18.1× faster than BF16 AMP `mlp_relu_16k`** and **27.5× faster than BF16 AMP `siren_16k`**.
2. **Training *through* hardware-quantized `tex2D` forward + smooth surrogate backward converges cleanly:** `S1 tex_rgba_64` hit `65.42` vs `65.55 dB` (`-0.13 dB`), and `S4 tex_multires` actually hit **`37.38 dB`** (matching `siren_16k`'s `37.45 dB` while running **153× faster** at inference!).
3. **Keep the two speedup sources strictly distinct:**
   - **During training**, backward scatter-add and Adam dominate total step time; `Pitch2D` linear textures avoid the D2D staging copy (`0.334 ms` vs `0.388 ms` on `1024²`), and the `18×–53×` win over MLPs comes primarily from **sparse 4-texel local updates + fused CUDA kernels**, not from `tex2D` hardware units alone.
   - **During inference**, fusing `MultiRes` into hardware `tex2D` (`UNORM16`, `30 KB`) delivers a **`58.7×`** speedup over PyTorch (`2.08 ms → 0.0355 ms`, `29.5 GQ/s`), **`1.30×`** over tuned fused CUDA SW, **`17.1×`** over Triton-fused FP16 Tensor Core `mlp_relu_16k`, and **`153×`** over `siren_16k` with **`≤ 0.24 dB`** quantization delta (and only `-0.010 dB` on S4).
