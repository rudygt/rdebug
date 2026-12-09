# Roadmap 1: `Retrofit-TexEngram` — Prune & Distill a Real Pretrained LLM with Early-Layer `TexEngram` + Late-Layer `FoveatedTileMemory`

**Parent project:** `texel` / `rdebug/raster-learning`  
**Status:** Ready for independent session execution  
**Target Hardware:** NVIDIA GeForce RTX 4070 Ti SUPER (`sm_89`, 66 SMs, 48 MB L2, 16 GB VRAM) + AMD Ryzen 7 7800X3D

---

## 1. Motivation & Proven Prior Results

In our `texel` experiments on TinyStories (`19.4 MB`, 4-layer byte Transformer), we proved three foundational facts:
1. **Parallel discrete n-gram lookup memory (`TexEngram` UNORM16) crushes wide dense FFNs:** Adding `12 × 256² × 4` UNORM16 tables (`+12.58M` sparse params) alongside a skinny `d_ff=256` FFN beat a **3× wide `DenseFFN_Wide_768`** by **`-0.115 BPB`** (`1.1738` vs `1.2886 BPB`, `74.32%` vs `71.94%` acc) with **`37%` fewer dense parameters** and **`0.00001 BPB`** UNORM16 quantization loss.
2. **Real silicon fusion (`native/cuda_texture/tex_engram_bench.cu`):** Fusing `DenseFFN_Small` (`Warps 0..7`, `HMMA.16816.F32`) + live n-gram hash + `12× tex2DLayered<float4>` UNORM16 + context gate (`Warps 8..11`, `TEX.SCR.LL`, named `bar.sync 1, 128;`) inside a single warp-specialized SM kernel achieved **bit-exact `0.00e+00`** equivalence, **`2.18×` speedup over `DenseFFN_Wide`**, and **flat `O(1)` latency from `64² → 256²`**.
3. **Zero-invasion late-layer `FoveatedTileMemory` (`src/raster_learning/unet_tex_engram_exp.py`):** Inserting one zero-init gated 2-level coarse-to-fine tile cross-attention block (`past_tiles` → coarse `Conv1d` keys → Top-2 zoom) delivered **#1 distant-entity recall (`2.1144 BPB`, `leak = 0.000000`)** at **`3.52×` lower latency** than flat attention over the same `5×` horizon.

**Core Hypothesis of Roadmap 1:**  
We can take an **existing pretrained subword LLM** (`SmolLM2-360M` or `Qwen2.5-0.5B`), **surgically prune 50–60% of the SwiGLU FFN width** in early/middle layers (`0 .. L/2`), **retrofit zero-initialized subword n-gram `TexEngram` UNORM16 tables** in parallel + **one late-layer `FoveatedTileMemory` block**, and **KL-distill from the unpruned teacher** in a few hours on a single 16 GB RTX 4070 Ti SUPER — recovering near-teacher accuracy while cutting dense FFN FLOPs and running measurably faster in native CUDA!

---

## 2. Environment & Reusable Assets (No Rediscovery Needed)

- **Python venv:** `/home/rudy/.venvs/onelayer/bin/python` (PyTorch `2.12.1+cu130`, Triton `3.7.1`, NumPy, SciPy). Check if `transformers` / `datasets` / `safetensors` are installed; install into that venv if needed.
- **CUDA compiler:** `/usr/local/cuda/bin/nvcc -O3 -arch=sm_89 -std=c++17` (verify SASS with `cuobjdump -sass`). Note: `cublas_v2.h` is **not** installed — use `<mma.h>` (`nvcuda::wmma`) for standalone `.cu` benchmarks, or Triton/PyTorch for cuBLAS comparisons.
- **Reusable code in this repo:**
  - `src/raster_learning/tex_ffn_final_exp.py` — `EngramTexBranch`, `quantize_unorm16_inplace()`, causal n-gram hashing.
  - `src/raster_learning/unet_tex_engram_exp.py` — `FoveatedTileMemory`, `verify_zero_causality_leak()`.
  - `native/cuda_texture/tex_engram_bench.cu` — warp-specialized `HMMA || TEX` kernel (`<= 48 KB` static smem, `BM=32`, named barrier `bar.sync 1, 128;`, `TEX` vs `__ldg` A/B harness).

---

## 3. Execution Plan

### Phase A — Teacher Selection, Calibration & Structured FFN Pruning
1. Pick one clean open Apache-2.0 teacher that fits comfortably alongside the student in 16 GB VRAM:
   - Primary: **`HuggingFaceTB/SmolLM2-360M`** (`d_model=960`, 32 layers, SwiGLU `d_ff=2560`, vocab `49,152`, ~720 MB in BF16).
   - Alternate: **`Qwen/Qwen2.5-0.5B`** (`d_model=896`, 24 layers, SwiGLU `d_ff=4864`, ~990 MB in BF16).
2. Establish baseline teacher evaluation harness on **identical prompts/tokens**:
   - WikiText-2 / FineWeb-Edu held-out perplexity (PPL),
   - 0-shot/few-shot multiple-choice benchmarks (e.g., HellaSwag, PIQA, ARC-Easy, or lm-eval subset),
   - Long-context needle-in-a-haystack / entity-recall accuracy (`2K–8K` tokens).
3. Implement **activation-weighted structured SwiGLU pruning** (`50%` and `60%` FFN width cut) on early/middle layers `0 .. L/2 - 1`:
   - Keep embeddings, RoPE, Self-Attention, KV cache, LayerNorms, late FFNs `L/2 .. L-1`, and LM head **100% untouched**.
   - Score each intermediate FFN neuron `j` by `E[|silu(W_gate x)_j * (W_up x)_j|] * ||W_down[:, j]||_2` on 256 calibration sequences; keep top `d_ff_pruned` neurons (rounded to a multiple of 64 for WMMA/Tensor Core alignment).
4. **Control Baseline (`Pruned_Dense_Only`):** Save the exact pruned architecture *without* `TexEngram` so every distillation run has an airtight iso-dense-FLOP control!

### Phase B — Subword N-gram `TexEngram` Drop-In + Teacher KL-Distillation
1. Design **`SubwordEngramBranch`** for subword token IDs (`vocab ~ 50K–152K`):
   - Multi-scale strictly causal subword n-grams: **1-gram (canonical/lowercased token ID), 2-gram `(t_{i-1}, t_i)`, 3-gram `(t_{i-2}, t_{i-1}, t_i)`** across `G = 12–16` independent prime hash heads into `R × R × 4` tables (`R ∈ {128, 256}` → `1.5–6.0 MB` UNORM16 per retrofitted layer).
   - Add `RMSNorm(G*4)` + lightweight context gate `sigmoid(Linear(d_model -> G*4))` + **zero-initialized** `out_proj(G*4 -> d_model)` so at step 0 the student equals the pruned pretrained model exactly.
   - Verify `leak = 0.000000` with the causality unit test.
2. Distill **both** `Pruned_Dense_Only` (control) and `Pruned_TexEngram` (treatment) from the frozen unpruned teacher:
   - Loss: `L = α * KL(softmax(z_T / τ) || softmax(z_S / τ)) * τ² + (1 - α) * CE(z_S, y)` (`τ = 2.0`, `α = 0.7`), plus optional hidden-state cosine alignment on modified layers.
   - Separate optimizer groups: lower LR (`1e-4`–`3e-4`) on pretrained dense weights (cosine decay + warmup), higher LR (`3e-3`–`8e-3`, zero WD) on sparse `TexEngram` tables.
   - Train for `50M–200M` tokens of FineWeb-Edu / SlimPajama (~1–3 hours on RTX 4070 Ti SUPER in BF16).
3. **Exact Post-Training UNORM16 Quantization Eval:** Quantize every layer's `TexEngram` table to 16-bit `[min, max]` UNORM16 and record exact `ΔPPL` and benchmark delta.
4. **Causal Ablation:** Zero out `TexEngram` tables at test time to verify genuine reliance.

### Phase C — Late-Layer `FoveatedTileMemory` Plug-In (Long-Context Extension)
1. Insert **one** zero-init gated `FoveatedTileMemory` block right after layer `L - 2`:
   - Keep the base model's KV cache capped at a fast sliding window (e.g., `512` tokens).
   - Park older `512`-token chunks as compressed tiles (`Conv1d` + max/mean coarse keys + 4× pooled patch tokens) and zoom into Top-2 tiles via cross-attention.
2. Fine-tune only the `FoveatedTileMemory` block (keeping base weights frozen or tiny LoRA) on synthetic + natural `4K`-token story/document continuations & needle-in-a-haystack recall.
3. Measure exact needle recall & long-document PPL with vs without `past_tiles`, plus VRAM & latency vs full `4K` KV-cache attention.

### Phase D — Native CUDA Fused SwiGLU `HMMA || TEX` Kernel & Real Silicon Throughput
1. Extend `native/cuda_texture/tex_engram_bench.cu` from ReLU MLP to **SwiGLU (`SiLU(X @ W_gate) * (X @ W_up) -> @ W_down`)** at the real model's `(d_model, d_ff_full, d_ff_pruned)`:
   - Keep static `__shared__` memory `<= 48 KB` via `256`-wide hidden chunking (`BM = 32`), 0 register spills, bit-exact `max_diff < 1e-3` vs 2-kernel sequential.
   - Benchmark BOTH **prefill (`N = 8,192–65,536`)** and **batched decode (`N = 1, 16, 64`)** comparing:
     1. Unpruned Teacher SwiGLU FFN,
     2. `Pruned_Dense_Only` FFN,
     3. `Pruned_TexEngram` 2-kernel Sequential,
     4. **`Pruned_TexEngram` Fused Intra-SM (`HMMA || TEX` UNORM16)**, and
     5. **`Pruned_TexEngram` Fused Intra-SM (`HMMA || __ldg` ushort4)** (honest `TEX` vs `__ldg` attribution!).

---

## 4. Strict Pass / Fail Gates (Scientific Honesty)

| Gate | Pass Criterion | What a Fail Means |
|---|---|---|
| **G1 (Causality)** | `max_leak == 0.000000` on both `SubwordEngramBranch` and `FoveatedTileMemory`. | Hard bug — do not proceed until fixed. |
| **G2 (Quality vs Iso-Pruned Control)** | `Pruned_TexEngram` beats `Pruned_Dense_Only` by **≥ 1.0 PPL** on WikiText-2 / FineWeb-Edu and recovers **≥ 90%** of unpruned teacher's gap. | Subword n-gram tables don't compensate for pruned SwiGLU at this scale; inspect hash collisions, layer placement, or table size. |
| **G3 (UNORM16 Fidelity)** | Post-training UNORM16 quantization degrades PPL by **< 0.1%**. | Per-group (instead of per-layer) affine scale needed. |
| **G4 (Real Silicon Speedup)** | Fused intra-SM `Pruned_TexEngram` SwiGLU is **≥ 1.6× faster** than unpruned teacher SwiGLU on prefill (`N ≥ 8,192`) and beats 2-kernel sequential cleanly. | Check smem occupancy, chunk sizing, or memory-bandwidth bound at decode `bs=1`. |
| **G5 (Long-Context Foveation)** | Single late-layer `FoveatedTileMemory` improves `4K` needle/entity recall by **≥ +15% absolute** over sliding-window baseline at **≥ 2× lower latency** than full `4K` attention. | Coarse tile key pooling is losing rare entity tokens; try learned key tokens or sparse BM25/hash key routing. |

---

## 5. Expected Deliverables
- `src/raster_learning/retrofit_texengram.py` (pruning + `SubwordEngramBranch` + KL distillation + UNORM16 eval)
- `native/cuda_texture/swiglu_tex_engram_bench.cu` (fused intra-SM SwiGLU `HMMA || TEX` vs `__ldg` vs unpruned teacher)
- `results/roadmap1_retrofit/` (JSON logs, 3-panel SVG summary, honest Markdown report)
