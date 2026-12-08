# Raster Learning — Graphics-native machine learning

**Research roadmap · December 2026**  
**Target hardware:** NVIDIA RTX 4070 Ti SUPER (16 GB)  
**Iteration budget:** 5–10 minutes per training experiment; seconds per microbenchmark  
**Status:** Exploratory hypothesis, not a demonstrated acceleration technique

## 1. Motivation

Modern GPUs are optimized for more than tensor multiplication. Texture units can fetch and interpolate spatially arranged data; graphics pipelines can transform and rasterize triangles, interpolate vertex attributes, sample mipmaps and blend fragments. Can we design a learning system whose natural operations map onto these capabilities, rather than merely encoding neural-network inputs as images?

The motivating contrast is [Pixel](https://github.com/Summer110622/Pixel), which packs three UTF-8 bytes into an RGB triplet but still uses a conventional transformer. Its reported synthetic benchmark does not establish a performance advantage. Here, the aim is to make the graphics representation computationally useful: trainable textures, geometric primitives and spatial routing become parts of the model itself.

**Central hypothesis:** For problems with learnable low-dimensional structure, spatially organized parameters and fixed-function interpolation may yield a better accuracy/latency/energy trade-off than dense arithmetic. A stronger, separate hypothesis is that learned projections and compositional geometric layers can make this useful for otherwise high-dimensional data.

Do not assume texture units or rasterizers are idle, free, faster than Tensor Cores, or independently scalable. Establish that experimentally.

## 2. Research questions

1. Can hardware texture filtering outperform equivalent software interpolation at matched numerical accuracy and memory footprint?
2. Can trainable textures or triangle meshes approximate functions more efficiently than well-optimized small MLPs?
3. Can learned coordinate transformations turn high-dimensional features into sufficiently smooth low-dimensional fields?
4. Can multiple learned spatial fields be composed without exploding memory use or losing important information?
5. Can adaptive subdivision, mipmaps, and error-driven allocation serve as model growth, hierarchy and pruning mechanisms?
6. Does any inference improvement survive backward propagation, optimizer updates, rasterization setup, data transfers and synchronization?
7. Can a hybrid texture/Tensor Core architecture exploit both resources concurrently, or are scheduling and bandwidth bottlenecks shared?

## 3. Computational primitives

### A. Trainable texture field

A texture is a grid of learned parameters, not necessarily an image or RGB colors. Use scalar or vector-valued texels (e.g. RGBA features) and a coordinate mapping:

```text
u = g_phi(x)                 # learned or fixed coordinates
z = sample(T_theta, u)       # interpolated feature vector
output = h_psi(z, x)         # optional residual / readout
```

For bilinear sampling within one cell:

```text
f(u,v) = (1-u)(1-v) T00 + u(1-v) T10
       + (1-u)v T01     + uv T11
```

The GPU texture sampler can implement this operation directly for supported formats. A 3D texture performs trilinear interpolation. A texture atlas or multiple fields allows more channels than a single four-component lookup, at the cost of more fetches.

Backpropagation to the four texels is a weighted scatter-add: `dL/dT_ij = weight_ij * dL/df`. Coordinate gradients can be obtained from adjacent texel differences in a software reference. Native texture filtering has quantized interpolation fractions (CUDA documents eight fractional bits); use finite-difference checks and explicitly distinguish the smooth surrogate gradient from the actual quantized forward operation.

### B. Trainable triangular mesh

Represent a function on a triangulated domain with feature vectors at vertices. For a query inside a triangle, use barycentric interpolation:

```text
f(x,y) = lambda0 * w0 + lambda1 * w1 + lambda2 * w2
lambda0 + lambda1 + lambda2 = 1
```

With fixed connectivity and shared vertex attributes this yields a continuous piecewise-affine field. Choose an orthographic projection and non-perspective interpolation when testing an affine field. A graphics draw can evaluate an entire regular grid of queries in one pass. Arbitrary query points require a different strategy (e.g. triangle-ID buffer plus lookup, spatial search, or an explicitly designed gather); do not conflate full-grid rasterization with arbitrary-point inference.

Initially train vertex values only. Then explore moving vertices, edge splits, refinement and coarsening. Constrain triangle area and prevent inverted or degenerate elements. Changes in triangle coverage and topology are not generally smooth; use explicit discrete refinement decisions or differentiable-rendering methods where appropriate.

### C. Multiresolution texture hierarchy

Combine coarse and fine spatial fields:

```text
z(x) = concat(sample(T_l, g_l(x)) for l in levels)
y    = small_readout(z)
```

Compare dense mip hierarchies, independently learned residual levels, and sparse/hash grids. Conventional mipmaps are deterministic filtered versions of a base texture; they are not independent trainable parameters unless explicitly implemented that way. Compare manual LOD selection and error-driven resolution selection.

### D. Hybrid geometric layer

For high-dimensional inputs, avoid a dense D-dimensional texture. Instead learn K small coordinate maps, for example `u_k = sigmoid(A_k x + b_k)` with `u_k` in 2D or 3D. Sample independent fields and combine their features with a small readout. Start with factorized additive fields; compare concatenation, products/gating and residual composition.

```text
x -> projection -> K 2D coordinate pairs -> K sampled fields
  -> aggregation / residual -> next layer or output
```

This is related to low-dimensional factorization and grid encodings, not a universal efficiency guarantee. Include the projection and aggregation costs in every benchmark. Test random orthogonal changes of basis and tasks with true high-dimensional interactions to expose projection bottlenecks.

## 4. Phase 0 — Establish a hardware performance envelope

Before training, implement an isolated CUDA C++ microbenchmark and a Vulkan/OpenGL graphics benchmark. Record GPU, driver, CUDA/toolkit, API and compiler versions; check supported texture formats and filtering features.

| Kernel | Implementations |
|---|---|
| Point fetch | Global-memory gather, texture point fetch |
| Bilinear interpolation | Four loads + software FP32 interpolation; native `tex2D` filtering |
| Trilinear interpolation | Eight loads + software interpolation; native `tex3D` |
| Dense 2D affine field | CUDA barycentric software kernel; actual graphics draw |
| Small dense layer | PyTorch/cuBLAS or optimized fused Tensor Core baseline |

Sweep texture sizes (64², 256², 1024², 4096²), channel counts (1, 2, 4, 16), query counts (2^10 through 2^22 where practical), coherent/tiled versus uniformly random queries, and supported formats. For rasterization, separately vary triangle count and pixel coverage: one large triangle, regular tessellation, many small triangles, and subpixel triangles. Disable unnecessary blending/depth/MSAA; test them separately only when a model uses them.

Measure:

- GPU execution time using CUDA events or graphics timestamp queries; also measure end-to-end wall time.
- Queries/s, pixels/s, submitted triangles/s, effective memory bandwidth, and maximum/RMS numerical error.
- Setup costs: texture upload/refresh, resource transitions, draw submission, synchronization and interop.
- Cache behavior and relevant profiler counters where available (Nsight Compute / Nsight Graphics). Inspect generated instructions to confirm actual texture fetches. A software differentiable rasterizer is **not evidence** that fixed-function graphics hardware was exercised.
- Warm-up, repeated trials, median/p95 and variance; distinguish cache-resident from large working sets.

Use actual output buffers so work cannot be optimized away. Benchmark on-device without unnecessary host transfers. Keep identical query inputs, boundary semantics and output types across implementations. Report any precision advantage or disadvantage rather than comparing unlike computations silently.

**Sanity model:** at a nominal 672 GB/s, writing 16 bytes per output alone gives an ideal ceiling of ~42 billion outputs/s before any reads, overhead or contention. This is an illustrative bandwidth upper bound, not a forecast of texture throughput. Use measured bandwidth and clocks for conclusions. Advertised texels/s and triangles/s describe specific graphics workloads and cannot directly be converted to FLOPS or learning operations/s.

**Gate:** identify where native primitives provide a repeatable advantage over equivalent software. If none do, keep geometric modeling research separate from hardware-acceleration claims.

## 5. Phase 1 — A synthetic learning laboratory

Use deterministic datasets with known generating functions, held-out query points, and controllable complexity. Train on randomly sampled coordinates; evaluate on a separate dense grid plus held-out random queries. All datasets must have explicit train/validation/test splits and seeds.

| Task | Target function / structure | What it tests |
|---|---|---|
| S1 | `sin(2πx) * cos(2πy)` | Smooth interpolation |
| S2 | Sum of sinusoids at multiple frequencies | Multiresolution capacity |
| S3 | Localized Gaussian peaks + smooth background | Adaptive spatial allocation |
| S4 | Piecewise-affine field on a known irregular mesh | Exact geometric inductive bias |
| S5 | Rotated ridges, sharp edges and discontinuities | Aliasing, boundaries, mesh alignment |
| S6 | 3D signed distance to curves/surfaces or thin tubes | Sparse spatial structure; relates to probe-based synthetic learning |
| S7 | Hidden 2D/3D structure embedded in 16–128 dimensions | Learning coordinates |
| S8 | Parity or random discrete lookup, high-dimensional interactions | Deliberate negative control; limits of smooth interpolation |

Use e.g. 8,192 training probes, 2,048 validation probes, and a 256×256 test grid for 2D tasks. Also test 512–32,768 training probes to characterize sample efficiency. For 3D, use independent uniform and near-surface samples; report reconstruction/occupancy metrics separately. No dense target grid should enter training unless a method's use of it is explicitly part of the budget.

Compare:

- MLP with ReLU and optionally Fourier features / SIREN for high-frequency tasks.
- Dense trainable texture using `torch.nn.functional.grid_sample` (software reference; not assumed to be hardware texture filtering).
- Regular triangular mesh with fixed vertices and learned attributes.
- Adaptive triangular mesh with refinement driven by validation/training residuals, not test errors.
- Multiresolution texture + small readout, plus a hash-grid baseline if available.
- Learned coordinate projections + texture fields for S7/S8.

Start with parameter budgets 4K, 16K, 64K and 256K. Count all learnable values, plus indices, geometry, texture padding and optimizer state separately in actual memory consumption. Report both parameter-matched and memory/latency-matched comparisons. Use an equal hyperparameter tuning budget, Adam/AdamW and appropriate learning rates for each model, and at least three seeds for promising configurations.

Suggested run: batches of 1,024–4,096 probes, 500–2,000 steps, capped at 5–10 minutes per run on the 4070 Ti SUPER. Reduce the workload if necessary; these are initial settings, not measured runtimes. First verify convergence on tiny tasks and ensure no silent boundary or padding bugs.

### Minimal PyTorch texture model (reference)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class TextureField(nn.Module):
    def __init__(self, resolution=64, channels=4):
        super().__init__()
        self.texture = nn.Parameter(
            torch.randn(1, channels, resolution, resolution) * 0.01
        )
        self.readout = nn.Linear(channels, 1)

    def forward(self, xy):
        # xy: [N, 2] in [0, 1]; explicit coordinate convention
        uv = (2 * xy - 1).reshape(1, -1, 1, 2)
        z = F.grid_sample(self.texture, uv, mode="bilinear",
                          padding_mode="border", align_corners=True)
        return self.readout(z[0, :, :, 0].T)
```

The reference is intentionally simple and has not been run as part of this roadmap. For CUDA texture objects, map the coordinates to matching texel centers (`u_tex = 0.5 + u*(W-1)` for unnormalized coordinates) and verify edge behavior. Train a scalar texture without the readout as an additional baseline.

## 6. Phase 2 — Adaptive learning geometry

Test the hypothesis that model capacity should follow the complexity of the target function.

1. Start with a coarse mesh or grid; fit parameters on training probes.
2. Accumulate per-cell residual, visitation count and gradient magnitude.
3. Refine cells with high estimated residual and sufficient sample coverage, under a fixed capacity budget.
4. Initialize new parameters by interpolation from the existing representation; transfer optimizer state where appropriate.
5. Merge or prune low-impact regions, with hysteresis to avoid oscillation.
6. Repeat and compare to uniform refinement and a larger fixed-size baseline.

For meshes, use conforming refinement (or explicitly handle cracks) and preserve well-shaped triangles. Compare fixed geometry to learned vertex positions. For textures, start with a dense quadtree-like allocation or separate resolution levels before introducing sparse indirection. Report topology/metadata overhead and refinement wall time.

### Information-theoretic angle

Use controlled target generators to vary bandwidth, sparsity, local variation and additive observation noise independently. For a quantized finite dataset, measure empirical symbol entropy or conditional entropy under a clearly specified representation; a compressed file size is only a codec-dependent proxy. For continuous functions, do not claim a unique information content without defining quantization, a prior, and an error tolerance.

Record rate-distortion curves: reconstruction error versus bits needed to store model parameters + geometry + metadata at specified precision. Use local residual or gradient variation as candidate refinement scores, not as interchangeable definitions of information entropy. Ask whether learned capacity allocation approaches an oracle that knows the generating geometry, with that oracle reported separately from trainable methods.

## 7. Phase 3 — Implement the actual hardware path

### Texture backend

- Implement CUDA texture-object point/linear sampling with a C++/CUDA extension or standalone benchmark.
- Compare floating-point and supported normalized integer formats; include quantization-aware training only if needed.
- Store mutable master weights separately from the sampling resource when required. Test the cost of staging/copying to CUDA arrays or compatible pitch-linear resources. Respect coherence rules: do not read through a texture while modifying its backing memory in the same kernel.
- Implement backward as CUDA scatter-adds or reductions; benchmark random and spatially sorted coordinates, contention and determinism.
- Compare actual quantized forward with a differentiable software surrogate; check value gradients and coordinate gradients independently. If approximation error is unacceptable, document the failure rather than hiding it with relaxed tolerances.

### Triangle backend

- Use nvdiffrast to prototype differentiable rasterization/interpolation; verify which backend is selected and which operations run as CUDA software.
- Build a minimal native Vulkan or OpenGL pipeline with vertex attributes, triangle geometry, orthographic rendering and floating-point render targets (e.g. RGBA32F where supported).
- Render fields directly into GPU-resident buffers/images and pass them to later stages via GPU interop where available. Include synchronization costs.
- Compare native draw to a software triangle evaluator on **the identical dense output grid**. Separately test scattered queries and include spatial lookup overhead.
- Prototype fixed-geometry backward first: scatter barycentric-weighted gradients to vertices. Moving vertices and topology optimization follow only after correctness and throughput are established.

### Scheduling experiment

Measure a small GEMM and a texture-heavy kernel independently, then run them in concurrent CUDA streams. Test sequential and pipelined execution. For native graphics + CUDA, account for queue/interop synchronization. A speedup is meaningful only if outputs, precision and total workload are identical. Investigate whether bandwidth, occupancy or shared execution resources prevent overlap.

## 8. Phase 4 — Beyond intrinsically spatial data

### Factorized feature fields

Train `K=4,8,16` low-dimensional fields with 2D learned projections from 16/64/128-D inputs. Compare learned versus random projections; additive versus nonlinear aggregation; shared versus independent textures. Use a synthetic teacher with known low-dimensional latent structure, then a teacher with irreducible cross-dimensional interactions. Compare to an equally tuned MLP and a low-rank/factorized MLP.

A strong failure on the interaction-heavy teacher is informative: this approach is only useful where the data admits efficient spatial factorization.

### Image classification / patch processing

Start with MNIST (fixed normalized images, standard split), then a small CIFAR-10 subset if the earlier results warrant it. Compare a compact CNN, MLP, and a model that uses learned coordinates to sample feature textures. Be explicit whether the texture stores persistent learned parameters, input activations or both. Do not equate spatial image inputs with hardware texture acceleration. Compare accuracy, parameter bytes, latency at batch 1/32/256 and training cost.

### Optional text experiment inspired by Pixel

Reproduce the fixed-byte-patch setup only after the hardware and function experiments. Compare byte-level baseline, RGB/byte-triplet baseline, learned patch embeddings, and a texture-backed feature layer. Retain local autoregressive decoding or another joint distribution for bytes within a patch so independence assumptions do not dominate the outcome. Use bits per byte, held-out completion accuracy, valid UTF-8 generation, throughput and equal-compute comparisons on a larger corpus than the 512-sentence toy dataset. This is a later experiment, not the primary validation of the graphics hypothesis.

## 9. Metrics and decision rules

For every run capture:

- **Quality:** MSE/MAE, max error, PSNR for bounded image fields; classification accuracy or bits per byte when relevant.
- **Generalization:** held-out random points and dense grids, sample efficiency, out-of-distribution probes, per-region errors.
- **Cost:** learnable parameter count, serialized bytes, total GPU memory, inference p50/p95, forward/backward/update times, end-to-end training time, queries/s.
- **Energy:** approximate board energy per completed workload using integrated power telemetry for sufficiently long repeated runs; report sampling resolution and idle subtraction policy. Do not infer per-kernel energy from coarse instantaneous readings.
- **Numerics:** exact-reference comparison, finite-difference gradient checks, error caused by format/interpolation precision, seed variance.

Suggested initial success criterion (a project decision, not a prediction): at least 2× median GPU inference throughput at matched approximation error and no worse total model memory on at least two nontrivial spatial tasks; separately report end-to-end speedup. Require reproducibility across three seeds and at least two workload sizes. A 20%+ repeatable improvement may warrant further tuning even if the initial target is missed. For general learning, require matching or improving quality on a non-spatial task at a meaningful measured cost advantage, including projections and decoders.

Interpret outcomes separately:

| Result | Conclusion |
|---|---|
| Native sampling wins but model quality does not | Useful kernel, not yet a useful learning architecture |
| Geometric model wins in software, native path does not | Useful inductive bias, no hardware acceleration shown |
| Inference wins but training loses | Potential inference-only deployment approach |
| Both win on low-dimensional tasks only | Specialized spatial learning system |
| Hybrid wins on non-spatial tasks | Strong evidence to investigate broader architecture |
| Nothing wins against tuned baselines | Publish negative results; revisit representation or stop |

## 10. Repository structure

```text
raster-learning/
  README.md
  ROADMAP.md
  pyproject.toml
  configs/                 # reproducible experiment settings
  src/raster_learning/
    fields.py              # reference texture and mesh fields
    projections.py         # learned low-dimensional routing
    adaptive.py            # residual-guided refinement
    datasets.py            # deterministic synthetic teachers
    train.py
    metrics.py
  native/
    cuda_texture/          # real texture sampling + backward
    vulkan_raster/         # actual graphics pipeline
  benchmarks/
    microbench.py
    compare_fields.py
    concurrent_compute.py
  tests/                   # values, boundaries, gradients, reproducibility
  results/                 # JSON/CSV + plots + environment metadata
```

Use Python/PyTorch for research, CUDA C++ and Vulkan/OpenGL for native experiments. Start with one standalone native sampler before building a large framework. Record git commit, seed, config, device, software versions and data split in every result. Preserve raw timing measurements and export plots automatically. If WSL2 graphics interop introduces problems, isolate the native benchmarks on Linux or Windows and report the environment rather than mixing timings.

## 11. First experiment to implement

**Goal:** determine if a 2D trainable field is a credible primitive, before investing in triangle topology or language modeling.

- [ ] Create S1–S4 datasets and a held-out dense test grid.
- [ ] Implement texture field, fixed regular mesh and MLP reference; test interpolation and gradients.
- [ ] Train at ~16K parameters and three seeds with identical probe batches; compare error and actual memory.
- [ ] Benchmark inference on 1K, 64K and 1M coordinates (coherent and random).
- [ ] Implement point and bilinear `tex2D` microbenchmarks using the same learned textures and coordinates.
- [ ] Compare native output to the reference, including boundaries and quantized interpolation errors.
- [ ] Produce an accuracy-vs-latency Pareto plot and decide whether to pursue native backward or rasterization next.

## 12. Prior art and reading list

- [NVIDIA CUDA C++ Programming Guide — texture and surface memory](https://docs.nvidia.com/cuda/archive/12.9.0/cuda-c-programming-guide/index.html). Texture objects, supported formats, filtering, precision and coherence caveats.
- [NVIDIA CUDA Runtime API — Texture Object Management](https://docs.nvidia.com/cuda/cuda-runtime-api/cuda_runtime_api/group__CUDART__TEXTURE__OBJECT.html). Native resource and sampler configuration.
- [NVIDIA CUDA Best Practices Guide](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html). Memory access, texture caching and timing methodology.
- [nvdiffrast — Modular Primitives for High-Performance Differentiable Rendering](https://nvlabs.github.io/nvdiffrast/). Differentiable rasterization, interpolation, texturing and antialiasing. Useful as a research backend, not proof of fixed-function acceleration.
- [Instant Neural Graphics Primitives with a Multiresolution Hash Encoding (Müller et al., 2022)](https://arxiv.org/abs/2201.05989) / [implementation](https://github.com/NVlabs/instant-ngp). Learned spatial feature grids and compact networks; not a claim that the hash-grid implementation relies on hardware texture units.
- [Pixel](https://github.com/Summer110622/Pixel). Motivating byte-packing experiment, distinct from graphics-native computation.
- [MEGABYTE](https://arxiv.org/abs/2305.07185) and [Byte Latent Transformer](https://github.com/facebookresearch/blt). Relevant to the optional byte-patch experiment, not direct evidence for raster learning.

## 13. Longer-term vision

If the experiments succeed, explore a heterogeneous learning runtime with an explicit inventory of computational primitives: tensor operations, texture sampling, rasterization, reductions and spatial routing. A compiler or search-based optimizer could select a representation and backend based on an empirical cost model and accuracy constraints. Eventually, verify the numerical contracts of individual primitives (exact reference semantics, bounded interpolation error, coordinate conventions) before composing them.

The objective is not to force all learning into triangles. It is to discover when geometry is the right abstraction for computation, and when specialized graphics hardware can evaluate that abstraction efficiently enough to justify using it.
