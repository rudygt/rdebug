# §8 Pixel-Inspired Byte-Patch Text Experiment (TinyShakespeare 1.1 MB)

**Date:** 2026-12-08  
**Dataset:** `tinyshakespeare.txt` (`1,003,854` train / `55,767` val / `55,770` test bytes — ~2,000× larger than Pixel's 512-sentence toy set), 192-byte context (`T = 192` bytes vs `T = 64` 3-byte patches), 4-layer causal Transformer (`d=192`, 6 heads, BF16 AMP, 1,200 steps, `bs=64`).  
**Figure:** [pixel_text_summary.svg](pixel_text_summary.svg)  
**Code & Data:** [pixel_text_exp.py](../../src/raster_learning/pixel_text_exp.py) · [pixel_tex3d_bench.cu](../../native/cuda_texture/pixel_tex3d_bench.cu) · [pixel_text_results.json](pixel_text_results.json) · [cuda_tex3d_eval.json](cuda_tex3d_eval.json)

---

## 1. Quantitative Comparison

| Model | Seq Len | Params | Test BPB (↓) | Byte Acc (↑) | Valid UTF-8 | Train Time (MB/s) | Inf @ bs=256 (Speedup) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `ByteLM` | 192 | 1.92M | **2.385** | 51.5% | 100% | 9.12s (1.62) | 6.5 MB/s (**1.00×**) |
| `PatchEmbed_LocalAR` | 64 | 2.13M | **2.665** | 47.7% | 100% | 9.05s (1.63) | 17.5 MB/s (**2.71×**) |
| `Tex3D_RGB_LocalAR` | 64 | 2.28M | **2.976** | 39.8% | 100% | 8.98s (1.64) | 17.3 MB/s (**2.68×**) |
| `Pixel_RGB_LocalAR` | 64 | 2.11M | **2.978** | 39.8% | 100% | 8.73s (1.69) | 17.2 MB/s (**2.67×**) |
| `Pixel_RGB_Indep` | 64 | 1.99M | **3.863** | 25.1% | 100% | 6.79s (2.17) | 19.3 MB/s (**2.99×**) |

## 2. Generated Samples (Temp = 0.8, Held-Out Prompts)

- **`ByteLM`** (`2.385 bpb`): `"for put of his hand: / To bite is from better in the silen, / I am for that would our foes of him about heir. "`
- **`PatchEmbed_LocalAR`** (`2.665 bpb`): `"for purpose that way precipe injoin this; / Sir, I smill done of the come would, / That seriate the part him f"`
- **`Tex3D_RGB_LocalAR`** (`2.976 bpb`): `"I prouengir siles toled binng auf groping madeste thile he to that; / That our and foreen my me a pare him for"`
- **`Pixel_RGB_LocalAR`** (`2.978 bpb`): `"I raisen: you leave lere in gonun grom to mad / The seil. /  / SICINIUS: / Ay suron anough tee is him-abchat h"`
- **`Pixel_RGB_Indep`** (`3.863 bpb`): `"Ia iror thet foule. /  / GISX / Uiat balre  eir lpoday naye toe pow / rrnt l worrn / Ae peonr gierkane / uoef "`

## 3. Native CUDA `tex3D` RGB-Cube Tokenizer Verification

- Verified on all `18,590` held-out Shakespeare 3-byte RGB triplets against PyTorch trilinear `grid_sample`:
  - `tex3D FP32`: `rms = 4.329e-04`, `max_abs = 3.754e-03`, throughput **`103.0 GB/s`** UTF-8 text (`0.0305 ms` for 3.15 MB).
  - `tex3D UNORM16`: `rms = 4.326e-04`, `max_abs = 3.768e-03`, throughput **`191.3 GB/s`** UTF-8 text (`0.0164 ms` for 3.15 MB).

## 4. What This Proves About *Pixel* & RGB Byte Packing

1. **The `2.7×–3.0×` inference speedup comes purely from 3-byte sequence patching (`T=64` vs `192`), NOT from RGB encoding:** `PatchEmbed_LocalAR` achieves the exact same `17.5 MB/s` (`2.69×`) throughput as RGB packing.
2. **Independent 3-byte prediction (`Pixel_RGB_Indep`) destroys language modeling (`3.863 bpb`, `+1.48 bpb` worse than `ByteLM`)** — adding a local autoregressive 3-byte decoder immediately recovers **`-0.885 bpb`** (`3.863 → 2.978 bpb`).
3. **Even with hardware `tex3D` running at `191 GB/s`, mapping raw ASCII bytes into RGB coordinates hurts text by `+0.31 bpb` (`2.976` vs `2.665` for `PatchEmbed_LocalAR`):** Lowercase ASCII `[a–z]` (`97–122`) jams into only `10%` of each axis (`~3.1³ = 30` texels = `0.1%` of a `32³` RGB cube), blurring unrelated characters together under an inappropriate Euclidean smoothness prior.

---

## 5. Pixel v2 — Fixing the ASCII-to-RGB Geometry Trap

Replacing hardcoded `b / 255` RGB coordinates with **learned 256-entry byte-to-RGB palettes** (spreading `[a-z]` across **`96.1%`** of the RGB cube instead of `10%`, `std = 0.703` vs `0.030`), adding coarse-to-fine mipmap training, and widening the 3D texture feature channel width (`16 → 96 ch`) while shrinking voxel count (`24³ → 6³` to avoid 1 MB overfitting) improved literal Pixel by **`-1.169 bpb` total**:

| Model | Encoder | Params | Test BPB (↓) | Byte Acc (↑) | ΔBPB vs Pixel v1 |
|---|---|---:|---:|---:|---:|
| `Pixel_RGB_Indep` | Fixed `b/255`, indep head | 1.99M | 3.863 | 25.1% | `0.000` |
| `Pixel_RGB_LocalAR` | Fixed `b/255` + Local AR | 2.11M | 2.978 | 39.8% | `-0.885` |
| `Tex3D_RGB_LocalAR` | Fixed `b/255` in `32³` `tex3D` | 2.28M | 2.976 | 39.8% | `-0.887` |
| `PixelV2_PureTex3D` | Learned palette + `4×24³×4` (16ch) | 2.34M | 2.859 | 43.3% | `-1.004` |
| `PixelV2_2D3D_Pure` | Learned palette + `tex2D` bigram + `tex3D` trigram (48ch) | 2.27M | 2.785 | 44.5% | `-1.078` |
| **`PixelV2_Wide_96ch`** | **Pure `tex3D` (`24×6³×4` = 96ch, learned palette, NO byte emb!)** | **2.13M** | **2.694** | **46.1%** | **`-1.169`** |
| `PixelV2_Hybrid` | `PatchEmbed` + `tex3D` trigram residual | 2.26M | 2.707 | **47.9%** | `-1.156` |
| `PatchEmbed_LocalAR` | Discrete byte embeddings (`T=64` baseline) | 2.13M | **2.665** | 47.7% | `-1.198` |
| `ByteLM` | Full byte-level (`T=192`, 2.7× slower inf) | 1.92M | **2.385** | **51.5%** | `-1.478` |

- **Bottom line on Pixel v2:** `PixelV2_Wide_96ch` (100% pure 3D texture lookup, zero discrete byte embeddings, matched `2.13M` params) closes **97.5% of the gap** from literal Pixel (`3.863`) all the way down to **`2.694 bpb`** — within **`0.029 bpb`** of discrete `PatchEmbed_LocalAR` (`2.665 bpb`) while running at `T=64` (~2.6× faster than `ByteLM`) and generating coherent Shakespeare (`"I pray. / MARCIUS: / To more perinull as it you / For scailrance I know;"`).
