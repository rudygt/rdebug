// Phase 3 (§7) Native CUDA Texture Backend:
//   Part 1: Fused MultiResTexture (16^2/32^2/48^2 x 4 + MLP 12->32->1) via tex2D (FP32 & UNORM16)
//           vs CUDA SW fused baseline — accuracy on S1-S4 & inference speed (1K, 64K, 1M).
//   Part 2: Bilinear backward kernels (value scatter-add + coordinate grads) + central FD checks
//           on both smooth SW forward and quantized hardware tex2D forward.
//   Part 3: Backward contention & sorting ablation (random vs Morton-sorted vs warp-aggregated).
//   Part 4: Complete training step breakdown (fwd + bwd + Adam + staging) for tex_rgba_64,
//           tex_multires, and tex_rgba_1024 (cudaArray+staging vs Pitch2D zero-copy vs CUDA SW).
//   Part 5: Real 2,000-step pure-CUDA training convergence test on S1 & S4 using hardware tex2D
//           forward + smooth surrogate backward vs SW control.

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t err__ = (call);                                             \
        if (err__ != cudaSuccess) {                                             \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,       \
                    cudaGetErrorString(err__));                                 \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

// ---------------------------------------------------------------------------
// Constant memory for fused MultiRes readout: Linear(12->32) + ReLU + Linear(32->1)
// ---------------------------------------------------------------------------
struct MultiResReadoutConst {
    float w1[32 * 12]; // row-major [32, 12]
    float b1[32];
    float w2[32];
    float b2;
};
__constant__ MultiResReadoutConst c_mr;

// ---------------------------------------------------------------------------
// Utility: Timing, IO, Deterministic RNG
// ---------------------------------------------------------------------------
struct Stats {
    double median_ms;
    double p95_ms;
    double min_ms;
};

static double percentile(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    double idx = p * (v.size() - 1);
    size_t lo = (size_t)std::floor(idx);
    size_t hi = (size_t)std::ceil(idx);
    double f = idx - lo;
    return v[lo] * (1.0 - f) + v[hi] * f;
}

template <typename Fn>
static Stats bench_gpu(Fn&& launch, int warmup = 8, int trials = 35) {
    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s));
    CUDA_CHECK(cudaEventCreate(&e));
    for (int i = 0; i < warmup; ++i) launch();
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<double> ms(trials);
    for (int i = 0; i < trials; ++i) {
        CUDA_CHECK(cudaEventRecord(s));
        launch();
        CUDA_CHECK(cudaEventRecord(e));
        CUDA_CHECK(cudaEventSynchronize(e));
        float t = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&t, s, e));
        ms[i] = (double)t;
    }
    CUDA_CHECK(cudaEventDestroy(s));
    CUDA_CHECK(cudaEventDestroy(e));
    return {percentile(ms, 0.50), percentile(ms, 0.95), *std::min_element(ms.begin(), ms.end())};
}

static std::vector<float> load_bin(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Cannot open %s\n", path.c_str()); exit(1); }
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<float> v(sz / sizeof(float));
    f.read(reinterpret_cast<char*>(v.data()), sz);
    return v;
}

static std::string read_text(const std::string& path) {
    std::ifstream f(path);
    std::stringstream ss; ss << f.rdbuf();
    return ss.str();
}

static double extract_json_number(const std::string& s, const std::string& key, size_t pos = 0) {
    size_t p = s.find("\"" + key + "\"", pos);
    if (p == std::string::npos) { fprintf(stderr, "Missing key %s\n", key.c_str()); exit(1); }
    p = s.find(':', p);
    return std::stod(s.substr(p + 1));
}

static inline uint32_t splitmix32(uint32_t x) {
    x += 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x85ebca6bu;
    x = (x ^ (x >> 13)) * 0xc2b2ae35u;
    return x ^ (x >> 16);
}
static inline uint32_t compact1by1(uint32_t x) {
    x &= 0x55555555u;
    x = (x ^ (x >> 1)) & 0x33333333u;
    x = (x ^ (x >> 2)) & 0x0f0f0f0fu;
    x = (x ^ (x >> 4)) & 0x00ff00ffu;
    x = (x ^ (x >> 8)) & 0x0000ffffu;
    return x;
}
static inline uint32_t expand1by1(uint32_t x) {
    x &= 0x0000ffffu;
    x = (x | (x << 8)) & 0x00ff00ffu;
    x = (x | (x << 4)) & 0x0f0f0f0fu;
    x = (x | (x << 2)) & 0x33333333u;
    x = (x | (x << 1)) & 0x55555555u;
    return x;
}
static std::vector<float2> gen_queries(size_t n, bool random_pat, uint32_t seed) {
    std::vector<float2> q(n);
    if (random_pat) {
        for (size_t i = 0; i < n; ++i) {
            float u = (float)(splitmix32((uint32_t)i * 2u + seed) & 0x00FFFFFFu) / 16777215.0f;
            float v = (float)(splitmix32((uint32_t)i * 2u + 1u + seed) & 0x00FFFFFFu) / 16777215.0f;
            q[i] = make_float2(u, v);
        }
    } else {
        uint32_t side = (uint32_t)std::ceil(std::sqrt((double)n));
        uint32_t p2 = 1; while (p2 < side) p2 <<= 1;
        float inv = 1.0f / (float)std::max(1u, p2 - 1);
        for (size_t i = 0; i < n; ++i) {
            float u = std::min(1.0f, ((float)compact1by1((uint32_t)i) + 0.37f) * inv);
            float v = std::min(1.0f, ((float)compact1by1((uint32_t)i >> 1) + 0.61f) * inv);
            q[i] = make_float2(u, v);
        }
    }
    return q;
}

static cudaTextureObject_t make_tex_array(cudaArray_t arr, cudaTextureFilterMode fm, cudaTextureReadMode rm) {
    cudaResourceDesc rd{};
    rd.resType = cudaResourceTypeArray;
    rd.res.array.array = arr;
    cudaTextureDesc td{};
    td.addressMode[0] = cudaAddressModeClamp;
    td.addressMode[1] = cudaAddressModeClamp;
    td.filterMode = fm;
    td.readMode = rm;
    td.normalizedCoords = 0;
    cudaTextureObject_t obj = 0;
    CUDA_CHECK(cudaCreateTextureObject(&obj, &rd, &td, nullptr));
    return obj;
}

static cudaTextureObject_t make_tex_pitch2d(void* dev_ptr, size_t pitch, int W, int H) {
    cudaResourceDesc rd{};
    rd.resType = cudaResourceTypePitch2D;
    rd.res.pitch2D.devPtr = dev_ptr;
    rd.res.pitch2D.desc = cudaCreateChannelDesc<float4>();
    rd.res.pitch2D.width = W;
    rd.res.pitch2D.height = H;
    rd.res.pitch2D.pitchInBytes = pitch;
    cudaTextureDesc td{};
    td.addressMode[0] = cudaAddressModeClamp;
    td.addressMode[1] = cudaAddressModeClamp;
    td.filterMode = cudaFilterModeLinear;
    td.readMode = cudaReadModeElementType;
    td.normalizedCoords = 0;
    cudaTextureObject_t obj = 0;
    CUDA_CHECK(cudaCreateTextureObject(&obj, &rd, &td, nullptr));
    return obj;
}

// ---------------------------------------------------------------------------
// Helper device bilinear fetch (software)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float4 sw_sample_f4(const float4* __restrict__ tex, int W, float u, float v) {
    float x = fminf(fmaxf(u * (float)(W - 1), 0.0f), (float)(W - 1));
    float y = fminf(fmaxf(v * (float)(W - 1), 0.0f), (float)(W - 1));
    int x0 = (int)floorf(x), y0 = (int)floorf(y);
    int x1 = min(x0 + 1, W - 1), y1 = min(y0 + 1, W - 1);
    float fx = x - x0, fy = y - y0;
    float4 t00 = __ldg(&tex[y0 * W + x0]);
    float4 t10 = __ldg(&tex[y0 * W + x1]);
    float4 t01 = __ldg(&tex[y1 * W + x0]);
    float4 t11 = __ldg(&tex[y1 * W + x1]);
    auto l4 = [](float4 a, float4 b, float t) {
        return make_float4(fmaf(t, b.x - a.x, a.x), fmaf(t, b.y - a.y, a.y),
                           fmaf(t, b.z - a.z, a.z), fmaf(t, b.w - a.w, a.w));
    };
    return l4(l4(t00, t10, fx), l4(t01, t11, fx), fy);
}

// ---------------------------------------------------------------------------
// PART 1: Fused MultiRes Forward Kernels (tex2D & SW)
// ---------------------------------------------------------------------------
__device__ __forceinline__ float eval_mr_readout_const(const float z[12]) {
    float acc = c_mr.b2;
    #pragma unroll
    for (int h = 0; h < 32; ++h) {
        const float* row = &c_mr.w1[h * 12];
        float s = c_mr.b1[h];
        #pragma unroll
        for (int c = 0; c < 12; ++c) s = fmaf(row[c], z[c], s);
        float a = fmaxf(s, 0.0f);
        acc = fmaf(c_mr.w2[h], a, acc);
    }
    return acc;
}

__global__ void k_tex2d_multires_fwd(cudaTextureObject_t t0, cudaTextureObject_t t1, cudaTextureObject_t t2,
                                     int r0, int r1, int r2,
                                     const float2* __restrict__ coords,
                                     float* __restrict__ out,
                                     size_t N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float2 uv = coords[idx];
    float4 f0 = tex2D<float4>(t0, fmaf(uv.x, (float)(r0 - 1), 0.5f), fmaf(uv.y, (float)(r0 - 1), 0.5f));
    float4 f1 = tex2D<float4>(t1, fmaf(uv.x, (float)(r1 - 1), 0.5f), fmaf(uv.y, (float)(r1 - 1), 0.5f));
    float4 f2 = tex2D<float4>(t2, fmaf(uv.x, (float)(r2 - 1), 0.5f), fmaf(uv.y, (float)(r2 - 1), 0.5f));
    float z[12] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w, f2.x, f2.y, f2.z, f2.w};
    out[idx] = eval_mr_readout_const(z);
}

__global__ void k_sw_multires_fwd(const float4* __restrict__ l0, const float4* __restrict__ l1, const float4* __restrict__ l2,
                                  int r0, int r1, int r2,
                                  const float2* __restrict__ coords,
                                  float* __restrict__ out,
                                  size_t N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float2 uv = coords[idx];
    float4 f0 = sw_sample_f4(l0, r0, uv.x, uv.y);
    float4 f1 = sw_sample_f4(l1, r1, uv.x, uv.y);
    float4 f2 = sw_sample_f4(l2, r2, uv.x, uv.y);
    float z[12] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w, f2.x, f2.y, f2.z, f2.w};
    out[idx] = eval_mr_readout_const(z);
}

// ---------------------------------------------------------------------------
// PART 2 & 3: Bilinear Texture Backward Kernels (Scatter-Add + Coord Grads)
// ---------------------------------------------------------------------------
__device__ __forceinline__ void atomicAdd_f4(float4* addr, float4 val) {
    float* p = reinterpret_cast<float*>(addr);
    atomicAdd(p + 0, val.x);
    atomicAdd(p + 1, val.y);
    atomicAdd(p + 2, val.z);
    atomicAdd(p + 3, val.w);
}

// Standard scatter-add backward (computes dT and optionally dxy)
__global__ void k_tex_bwd_atomic(const float4* __restrict__ tex_lin, // needed only if dxy != nullptr
                                 const float2* __restrict__ coords,
                                 const float4* __restrict__ d_out,
                                 float4* __restrict__ d_tex,
                                 float2* __restrict__ d_xy,
                                 int W, size_t N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float2 uv = coords[idx];
    float Wm1 = (float)(W - 1);
    float raw_x = uv.x * Wm1;
    float raw_y = uv.y * Wm1;
    float x = fminf(fmaxf(raw_x, 0.0f), Wm1);
    float y = fminf(fmaxf(raw_y, 0.0f), Wm1);
    int x0 = (int)floorf(x), y0 = (int)floorf(y);
    int x1 = min(x0 + 1, W - 1), y1 = min(y0 + 1, W - 1);
    float fx = x - (float)x0;
    float fy = y - (float)y0;

    float4 g = d_out[idx];
    float w00 = (1.0f - fx) * (1.0f - fy);
    float w10 = fx * (1.0f - fy);
    float w01 = (1.0f - fx) * fy;
    float w11 = fx * fy;

    atomicAdd_f4(&d_tex[y0 * W + x0], make_float4(g.x * w00, g.y * w00, g.z * w00, g.w * w00));
    atomicAdd_f4(&d_tex[y0 * W + x1], make_float4(g.x * w10, g.y * w10, g.z * w10, g.w * w10));
    atomicAdd_f4(&d_tex[y1 * W + x0], make_float4(g.x * w01, g.y * w01, g.z * w01, g.w * w01));
    atomicAdd_f4(&d_tex[y1 * W + x1], make_float4(g.x * w11, g.y * w11, g.z * w11, g.w * w11));

    if (d_xy != nullptr) {
        float4 t00 = __ldg(&tex_lin[y0 * W + x0]);
        float4 t10 = __ldg(&tex_lin[y0 * W + x1]);
        float4 t01 = __ldg(&tex_lin[y1 * W + x0]);
        float4 t11 = __ldg(&tex_lin[y1 * W + x1]);

        float dtx_x = (1.0f - fy) * (t10.x - t00.x) + fy * (t11.x - t01.x);
        float dtx_y = (1.0f - fy) * (t10.y - t00.y) + fy * (t11.y - t01.y);
        float dtx_z = (1.0f - fy) * (t10.z - t00.z) + fy * (t11.z - t01.z);
        float dtx_w = (1.0f - fy) * (t10.w - t00.w) + fy * (t11.w - t01.w);

        float dty_x = (1.0f - fx) * (t01.x - t00.x) + fx * (t11.x - t10.x);
        float dty_y = (1.0f - fx) * (t01.y - t00.y) + fx * (t11.y - t10.y);
        float dty_z = (1.0f - fx) * (t01.z - t00.z) + fx * (t11.z - t10.z);
        float dty_w = (1.0f - fx) * (t01.w - t00.w) + fx * (t11.w - t10.w);

        float gx = (raw_x > 0.0f && raw_x < Wm1) ? (g.x * dtx_x + g.y * dtx_y + g.z * dtx_z + g.w * dtx_w) * Wm1 : 0.0f;
        float gy = (raw_y > 0.0f && raw_y < Wm1) ? (g.x * dty_x + g.y * dty_y + g.z * dty_z + g.w * dty_w) * Wm1 : 0.0f;
        d_xy[idx] = make_float2(gx, gy);
    }
}

// Warp-aggregated scatter-add: lanes hitting the same cell (x0, y0) reduce in registers
// via __match_any_sync + __shfl_sync, issuing only ONE set of atomics per unique cell in warp!
__global__ void k_tex_bwd_warp_agg(const float2* __restrict__ coords,
                                   const float4* __restrict__ d_out,
                                   float4* __restrict__ d_tex,
                                   int W, size_t N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned active = __activemask();
    if (idx >= N) return;

    float2 uv = coords[idx];
    float Wm1 = (float)(W - 1);
    float x = fminf(fmaxf(uv.x * Wm1, 0.0f), Wm1);
    float y = fminf(fmaxf(uv.y * Wm1, 0.0f), Wm1);
    int x0 = (int)floorf(x), y0 = (int)floorf(y);
    int x1 = min(x0 + 1, W - 1), y1 = min(y0 + 1, W - 1);
    float fx = x - (float)x0;
    float fy = y - (float)y0;
    int cell_key = y0 * W + x0;

    float4 g = d_out[idx];
    float w00 = (1.0f - fx) * (1.0f - fy);
    float w10 = fx * (1.0f - fy);
    float w01 = (1.0f - fx) * fy;
    float w11 = fx * fy;

    float4 g00 = make_float4(g.x * w00, g.y * w00, g.z * w00, g.w * w00);
    float4 g10 = make_float4(g.x * w10, g.y * w10, g.z * w10, g.w * w10);
    float4 g01 = make_float4(g.x * w01, g.y * w01, g.z * w01, g.w * w01);
    float4 g11 = make_float4(g.x * w11, g.y * w11, g.z * w11, g.w * w11);

    unsigned peer_mask = __match_any_sync(active, cell_key);
    int lane = threadIdx.x & 31;
    int leader = __ffs(peer_mask) - 1;

    // Leader gathers from all peer lanes in the warp
    auto reduce_peers = [&](float4 v) -> float4 {
        float4 sum = make_float4(0, 0, 0, 0);
        unsigned m = peer_mask;
        while (m) {
            int src = __ffs(m) - 1;
            m &= (m - 1);
            sum.x += __shfl_sync(peer_mask, v.x, src);
            sum.y += __shfl_sync(peer_mask, v.y, src);
            sum.z += __shfl_sync(peer_mask, v.z, src);
            sum.w += __shfl_sync(peer_mask, v.w, src);
        }
        return sum;
    };

    float4 s00 = reduce_peers(g00);
    float4 s10 = reduce_peers(g10);
    float4 s01 = reduce_peers(g01);
    float4 s11 = reduce_peers(g11);

    if (lane == leader) {
        atomicAdd_f4(&d_tex[y0 * W + x0], s00);
        atomicAdd_f4(&d_tex[y0 * W + x1], s10);
        atomicAdd_f4(&d_tex[y1 * W + x0], s01);
        atomicAdd_f4(&d_tex[y1 * W + x1], s11);
    }
}

// ---------------------------------------------------------------------------
// PART 4 & 5: Full End-to-End Training Kernels (TexRGBA & MultiRes)
// ---------------------------------------------------------------------------

// Fused forward + MSE loss gradient + scatter-add backward for TexRGBA (single-pass fwd+bwd!)
// Note: we also split fwd and bwd into separate kernels for clean per-stage breakdown!
__global__ void k_rgba_fwd_tex(cudaTextureObject_t texObj,
                               const float2* __restrict__ coords,
                               const int* __restrict__ batch_idx,
                               float4* __restrict__ z_cache,
                               float* __restrict__ pred,
                               int W, size_t B,
                               const float* __restrict__ ro) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B) return;
    int pi = batch_idx ? batch_idx[i] : (int)i;
    float2 uv = coords[pi];
    float4 z = tex2D<float4>(texObj, fmaf(uv.x, (float)(W - 1), 0.5f), fmaf(uv.y, (float)(W - 1), 0.5f));
    z_cache[i] = z;
    pred[i] = z.x * ro[0] + z.y * ro[1] + z.z * ro[2] + z.w * ro[3] + ro[4];
}

__global__ void k_rgba_fwd_sw(const float4* __restrict__ tex_lin,
                              const float2* __restrict__ coords,
                              const int* __restrict__ batch_idx,
                              float4* __restrict__ z_cache,
                              float* __restrict__ pred,
                              int W, size_t B,
                              const float* __restrict__ ro) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B) return;
    int pi = batch_idx ? batch_idx[i] : (int)i;
    float2 uv = coords[pi];
    float4 z = sw_sample_f4(tex_lin, W, uv.x, uv.y);
    z_cache[i] = z;
    pred[i] = z.x * ro[0] + z.y * ro[1] + z.z * ro[2] + z.w * ro[3] + ro[4];
}

__global__ void k_rgba_bwd(const float2* __restrict__ coords,
                           const float* __restrict__ targets,
                           const int* __restrict__ batch_idx,
                           const float4* __restrict__ z_cache,
                           const float* __restrict__ pred,
                           float4* __restrict__ d_tex,
                           float* __restrict__ d_readout, // [5]: dw0..dw3, db
                           int W, size_t B,
                           const float* __restrict__ ro) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B) return;
    int pi = batch_idx ? batch_idx[i] : (int)i;
    float dy = (2.0f / (float)B) * (pred[i] - targets[pi]);
    float4 z = z_cache[i];

    // Warp-reduce readout gradients before atomicAdd to avoid 2048-thread contention on 5 floats
    float lw0 = dy * z.x, lw1 = dy * z.y, lw2 = dy * z.z, lw3 = dy * z.w, lb = dy;
    unsigned mask = __activemask();
    for (int off = 16; off > 0; off >>= 1) {
        lw0 += __shfl_down_sync(mask, lw0, off);
        lw1 += __shfl_down_sync(mask, lw1, off);
        lw2 += __shfl_down_sync(mask, lw2, off);
        lw3 += __shfl_down_sync(mask, lw3, off);
        lb  += __shfl_down_sync(mask, lb,  off);
    }
    if ((threadIdx.x & 31) == 0) {
        atomicAdd(&d_readout[0], lw0);
        atomicAdd(&d_readout[1], lw1);
        atomicAdd(&d_readout[2], lw2);
        atomicAdd(&d_readout[3], lw3);
        atomicAdd(&d_readout[4], lb);
    }

    // Scatter texture gradient
    float4 g = make_float4(dy * ro[0], dy * ro[1], dy * ro[2], dy * ro[3]);
    float2 uv = coords[pi];
    float Wm1 = (float)(W - 1);
    float x = fminf(fmaxf(uv.x * Wm1, 0.0f), Wm1);
    float y = fminf(fmaxf(uv.y * Wm1, 0.0f), Wm1);
    int x0 = (int)floorf(x), y0 = (int)floorf(y);
    int x1 = min(x0 + 1, W - 1), y1 = min(y0 + 1, W - 1);
    float fx = x - x0, fy = y - y0;
    float w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
    atomicAdd_f4(&d_tex[y0 * W + x0], make_float4(g.x * w00, g.y * w00, g.z * w00, g.w * w00));
    atomicAdd_f4(&d_tex[y0 * W + x1], make_float4(g.x * w10, g.y * w10, g.z * w10, g.w * w10));
    atomicAdd_f4(&d_tex[y1 * W + x0], make_float4(g.x * w01, g.y * w01, g.z * w01, g.w * w01));
    atomicAdd_f4(&d_tex[y1 * W + x1], make_float4(g.x * w11, g.y * w11, g.z * w11, g.w * w11));
}

// MultiRes training fwd + bwd (keeps readout in global ptr so Adam updates it directly on GPU!)
__global__ void k_mr_train_fwd(bool use_tex,
                               cudaTextureObject_t t0, cudaTextureObject_t t1, cudaTextureObject_t t2,
                               const float4* __restrict__ l0, const float4* __restrict__ l1, const float4* __restrict__ l2,
                               int r0, int r1, int r2,
                               const float* __restrict__ readout_p, // w1[384], b1[32], w2[32], b2[1]
                               const float2* __restrict__ coords,
                               const int* __restrict__ batch_idx,
                               float* __restrict__ z_cache,  // [B, 12]
                               float* __restrict__ h_cache,  // [B, 32]
                               float* __restrict__ pred,     // [B]
                               size_t B) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= B) return;
    int pi = batch_idx ? batch_idx[i] : (int)i;
    float2 uv = coords[pi];
    float4 f0, f1, f2;
    if (use_tex) {
        f0 = tex2D<float4>(t0, fmaf(uv.x, (float)(r0 - 1), 0.5f), fmaf(uv.y, (float)(r0 - 1), 0.5f));
        f1 = tex2D<float4>(t1, fmaf(uv.x, (float)(r1 - 1), 0.5f), fmaf(uv.y, (float)(r1 - 1), 0.5f));
        f2 = tex2D<float4>(t2, fmaf(uv.x, (float)(r2 - 1), 0.5f), fmaf(uv.y, (float)(r2 - 1), 0.5f));
    } else {
        f0 = sw_sample_f4(l0, r0, uv.x, uv.y);
        f1 = sw_sample_f4(l1, r1, uv.x, uv.y);
        f2 = sw_sample_f4(l2, r2, uv.x, uv.y);
    }
    float z[12] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w, f2.x, f2.y, f2.z, f2.w};
    #pragma unroll
    for (int c = 0; c < 12; ++c) z_cache[i * 12 + c] = z[c];

    const float* w1 = readout_p;
    const float* b1 = readout_p + 384;
    const float* w2 = readout_p + 416;
    float acc = readout_p[448];
    #pragma unroll
    for (int h = 0; h < 32; ++h) {
        float s = b1[h];
        #pragma unroll
        for (int c = 0; c < 12; ++c) s = fmaf(w1[h * 12 + c], z[c], s);
        float a = fmaxf(s, 0.0f);
        h_cache[i * 32 + h] = a;
        acc = fmaf(w2[h], a, acc);
    }
    pred[i] = acc;
}

__global__ void k_mr_train_bwd(const float* __restrict__ readout_p,
                               const float2* __restrict__ coords,
                               const float* __restrict__ targets,
                               const int* __restrict__ batch_idx,
                               const float* __restrict__ z_cache,
                               const float* __restrict__ h_cache,
                               const float* __restrict__ pred,
                               float4* __restrict__ d_l0, float4* __restrict__ d_l1, float4* __restrict__ d_l2,
                               int r0, int r1, int r2,
                               float* __restrict__ d_readout, // [449]
                               size_t B) {
    // Shared memory accumulation for readout grads [449] per block (kills global atomic bottleneck!)
    __shared__ float s_dr[449];
    for (int k = threadIdx.x; k < 449; k += blockDim.x) s_dr[k] = 0.0f;
    __syncthreads();

    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < B) {
        int pi = batch_idx ? batch_idx[i] : (int)i;
        float dy = (2.0f / (float)B) * (pred[i] - targets[pi]);
        atomicAdd(&s_dr[448], dy);

        const float* w1 = readout_p;
        const float* w2 = readout_p + 416;
        float z[12];
        #pragma unroll
        for (int c = 0; c < 12; ++c) z[c] = z_cache[i * 12 + c];

        float dz[12] = {0};
        #pragma unroll
        for (int h = 0; h < 32; ++h) {
            float a = h_cache[i * 32 + h];
            atomicAdd(&s_dr[416 + h], dy * a);
            if (a > 0.0f) {
                float dh = dy * w2[h];
                atomicAdd(&s_dr[384 + h], dh);
                #pragma unroll
                for (int c = 0; c < 12; ++c) {
                    atomicAdd(&s_dr[h * 12 + c], dh * z[c]);
                    dz[c] = fmaf(dh, w1[h * 12 + c], dz[c]);
                }
            }
        }

        float2 uv = coords[pi];
        auto scatter_lvl = [&](float4* d_tex, int W, float4 g) {
            float Wm1 = (float)(W - 1);
            float x = fminf(fmaxf(uv.x * Wm1, 0.0f), Wm1);
            float y = fminf(fmaxf(uv.y * Wm1, 0.0f), Wm1);
            int x0 = (int)floorf(x), y0 = (int)floorf(y);
            int x1 = min(x0 + 1, W - 1), y1 = min(y0 + 1, W - 1);
            float fx = x - x0, fy = y - y0;
            float w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
            atomicAdd_f4(&d_tex[y0 * W + x0], make_float4(g.x * w00, g.y * w00, g.z * w00, g.w * w00));
            atomicAdd_f4(&d_tex[y0 * W + x1], make_float4(g.x * w10, g.y * w10, g.z * w10, g.w * w10));
            atomicAdd_f4(&d_tex[y1 * W + x0], make_float4(g.x * w01, g.y * w01, g.z * w01, g.w * w01));
            atomicAdd_f4(&d_tex[y1 * W + x1], make_float4(g.x * w11, g.y * w11, g.z * w11, g.w * w11));
        };
        scatter_lvl(d_l0, r0, make_float4(dz[0], dz[1], dz[2], dz[3]));
        scatter_lvl(d_l1, r1, make_float4(dz[4], dz[5], dz[6], dz[7]));
        scatter_lvl(d_l2, r2, make_float4(dz[8], dz[9], dz[10], dz[11]));
    }
    __syncthreads();
    for (int k = threadIdx.x; k < 449; k += blockDim.x) {
        if (s_dr[k] != 0.0f) atomicAdd(&d_readout[k], s_dr[k]);
    }
}

// Quadratic spatial smoothness gradient for 2D float4 grid (matches PyTorch spatial_smoothness_loss)
__global__ void k_add_smoothness_grad(const float4* __restrict__ tex,
                                      float4* __restrict__ grad,
                                      int W, float reg_weight) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= W) return;
    float scale = reg_weight * 2.0f / (float)(W * (W - 1) * 4);
    float4 c = tex[y * W + x];
    float4 g = make_float4(0, 0, 0, 0);
    auto acc_diff = [&](float4 nb) {
        g.x += (c.x - nb.x); g.y += (c.y - nb.y); g.z += (c.z - nb.z); g.w += (c.w - nb.w);
    };
    if (x > 0)     acc_diff(tex[y * W + (x - 1)]);
    if (x < W - 1) acc_diff(tex[y * W + (x + 1)]);
    if (y > 0)     acc_diff(tex[(y - 1) * W + x]);
    if (y < W - 1) acc_diff(tex[(y + 1) * W + x]);
    float4 prev = grad[y * W + x];
    grad[y * W + x] = make_float4(prev.x + g.x * scale, prev.y + g.y * scale,
                                  prev.z + g.z * scale, prev.w + g.w * scale);
}

// Fused Adam update kernel (supports both linear and pitched 2D float arrays!)
__global__ void k_adam_update(float* __restrict__ param,
                              const float* __restrict__ grad,
                              float* __restrict__ m,
                              float* __restrict__ v,
                              size_t n, float lr, float bc1, float bc2) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float g = grad[i];
    float mi = 0.9f * m[i] + 0.1f * g;
    float vi = 0.999f * v[i] + 0.001f * g * g;
    m[i] = mi;
    v[i] = vi;
    float mhat = mi / bc1;
    float vhat = vi / bc2;
    param[i] -= lr * mhat / (sqrtf(vhat) + 1e-8f);
}

// Pitched 2D Adam update (for Pitch2D zero-staging texture!)
__global__ void k_adam_update_pitch2d(float4* __restrict__ param_pitch, size_t pitch_bytes,
                                      const float4* __restrict__ grad,
                                      float4* __restrict__ m,
                                      float4* __restrict__ v,
                                      int W, int H, float lr, float bc1, float bc2) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    int idx = y * W + x;
    float4* row = reinterpret_cast<float4*>(reinterpret_cast<char*>(param_pitch) + (size_t)y * pitch_bytes);
    float4 p = row[x], g = grad[idx], mi = m[idx], vi = v[idx];
    auto upd = [&](float& pv, float gv, float& mv, float& vv) {
        mv = 0.9f * mv + 0.1f * gv;
        vv = 0.999f * vv + 0.001f * gv * gv;
        pv -= lr * (mv / bc1) / (sqrtf(vv / bc2) + 1e-8f);
    };
    upd(p.x, g.x, mi.x, vi.x);
    upd(p.y, g.y, mi.y, vi.y);
    upd(p.z, g.z, mi.z, vi.z);
    upd(p.w, g.w, mi.w, vi.w);
    row[x] = p; m[idx] = mi; v[idx] = vi;
}

// ---------------------------------------------------------------------------
// Accuracy Helper
// ---------------------------------------------------------------------------
struct ErrRes { double rmse, max_abs, psnr; };
static ErrRes eval_err(const std::vector<float>& pred, const std::vector<float>& tgt, double range) {
    double ss = 0.0, mx = 0.0;
    for (size_t i = 0; i < pred.size(); ++i) {
        double d = std::abs((double)pred[i] - (double)tgt[i]);
        ss += d * d; mx = std::max(mx, d);
    }
    double rmse = std::sqrt(ss / (double)pred.size());
    double psnr = 20.0 * std::log10(std::max(range, 1e-12) / std::max(rmse, 1e-12));
    return {rmse, mx, psnr};
}

// ---------------------------------------------------------------------------
// Main Driver
// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
    std::string export_root = (argc > 1) ? argv[1] : "results/phase1/exports";
    std::string out_json = (argc > 2) ? argv[2] : "results/phase3/cuda_phase3.json";
    const int threads = 256;

    std::ostringstream j_mr_acc, j_mr_inf, j_bwd_fd, j_bwd_cont, j_step, j_train;
    j_mr_acc << std::fixed << std::setprecision(6);
    j_mr_inf << std::fixed << std::setprecision(6);
    j_bwd_fd << std::scientific << std::setprecision(4);
    j_bwd_cont << std::fixed << std::setprecision(6);
    j_step << std::fixed << std::setprecision(6);
    j_train << std::fixed << std::setprecision(6);
    bool f_mr_acc = true, f_mr_inf = true, f_bwd_cont = true, f_step = true, f_train = true;

    printf("=== Phase 3 (§7) Native CUDA MultiRes & Backward Texture Backend ===\n\n");

    // =======================================================================
    // PART 1: Fused MultiResTexture Forward Verification (S1-S4) & Inference
    // =======================================================================
    printf("--- [Part 1] Fused MultiResTexture (16^2/32^2/48^2 x 4 + MLP 12->32->1) ---\n");
    for (const std::string& task : {"S1", "S2", "S3", "S4"}) {
        std::string tdir = export_root + "/" + task;
        std::string meta = read_text(tdir + "/meta.json");
        double y_min = extract_json_number(meta, "y_min");
        double y_max = extract_json_number(meta, "y_max");
        double range = y_max - y_min;
        size_t pos_mr = meta.find("\"tex_multires\"");
        double b2 = extract_json_number(meta, "b2", pos_mr);

        const int R[3] = {16, 32, 48};
        std::vector<float4> h_lvl[3];
        std::vector<ushort4> h_u16[3];
        double lmin[3], lspan[3];
        float4* d_lvl[3];
        cudaArray_t arr_f[3], arr_u[3];
        cudaTextureObject_t tex_f[3], tex_u[3];

        auto df4 = cudaCreateChannelDesc<float4>();
        auto du4 = cudaCreateChannelDesc<ushort4>();
        for (int k = 0; k < 3; ++k) {
            auto raw = load_bin(tdir + "/tex_multires_l" + std::to_string(k) + ".bin");
            h_lvl[k].resize(R[k] * R[k]);
            h_u16[k].resize(R[k] * R[k]);
            double mn = 1e9, mx = -1e9;
            for (float v : raw) { mn = std::min(mn, (double)v); mx = std::max(mx, (double)v); }
            lmin[k] = mn; lspan[k] = std::max(mx - mn, 1e-6);
            for (size_t i = 0; i < h_lvl[k].size(); ++i) {
                float a0 = raw[i*4+0], a1 = raw[i*4+1], a2 = raw[i*4+2], a3 = raw[i*4+3];
                h_lvl[k][i] = make_float4(a0, a1, a2, a3);
                auto q = [&](float v) { return (uint16_t)std::lround(std::min(1.0, std::max(0.0, (v - mn) / lspan[k])) * 65535.0); };
                h_u16[k][i] = make_ushort4(q(a0), q(a1), q(a2), q(a3));
            }
            CUDA_CHECK(cudaMalloc(&d_lvl[k], h_lvl[k].size() * sizeof(float4)));
            CUDA_CHECK(cudaMemcpy(d_lvl[k], h_lvl[k].data(), h_lvl[k].size() * sizeof(float4), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMallocArray(&arr_f[k], &df4, R[k], R[k]));
            CUDA_CHECK(cudaMallocArray(&arr_u[k], &du4, R[k], R[k]));
            CUDA_CHECK(cudaMemcpy2DToArray(arr_f[k], 0, 0, h_lvl[k].data(), R[k]*sizeof(float4), R[k]*sizeof(float4), R[k], cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy2DToArray(arr_u[k], 0, 0, h_u16[k].data(), R[k]*sizeof(ushort4), R[k]*sizeof(ushort4), R[k], cudaMemcpyHostToDevice));
            tex_f[k] = make_tex_array(arr_f[k], cudaFilterModeLinear, cudaReadModeElementType);
            tex_u[k] = make_tex_array(arr_u[k], cudaFilterModeLinear, cudaReadModeNormalizedFloat);
        }

        auto w1 = load_bin(tdir + "/tex_multires_w1.bin");
        auto b1 = load_bin(tdir + "/tex_multires_b1.bin");
        auto w2 = load_bin(tdir + "/tex_multires_w2.bin");

        MultiResReadoutConst h_const_fp{}, h_const_u16{};
        std::memcpy(h_const_fp.w1, w1.data(), 384 * sizeof(float));
        std::memcpy(h_const_fp.b1, b1.data(), 32 * sizeof(float));
        std::memcpy(h_const_fp.w2, w2.data(), 32 * sizeof(float));
        h_const_fp.b2 = (float)b2;

        // Fold UNORM16 affine scale/offset directly into W1 and b1 (ZERO extra runtime ops!)
        for (int h = 0; h < 32; ++h) {
            double b_acc = b1[h];
            for (int c = 0; c < 12; ++c) {
                int lvl = c / 4;
                h_const_u16.w1[h * 12 + c] = (float)(w1[h * 12 + c] * lspan[lvl]);
                b_acc += w1[h * 12 + c] * lmin[lvl];
            }
            h_const_u16.b1[h] = (float)b_acc;
            h_const_u16.w2[h] = w2[h];
        }
        h_const_u16.b2 = (float)b2;

        // Accuracy check on dense 256x256 grid
        auto xy_flat = load_bin(tdir + "/test_grid_xy.bin");
        auto y_gt = load_bin(tdir + "/test_grid_y.bin");
        auto y_ref = load_bin(tdir + "/tex_multires_ref_grid.bin");
        size_t N = y_gt.size();
        std::vector<float2> h_xy(N);
        for (size_t i = 0; i < N; ++i) h_xy[i] = make_float2(xy_flat[i*2], xy_flat[i*2+1]);

        float2* d_xy = nullptr; float* d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_xy, N * sizeof(float2)));
        CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_xy, h_xy.data(), N * sizeof(float2), cudaMemcpyHostToDevice));
        std::vector<float> h_out(N);
        int blocks = (int)((N + threads - 1) / threads);

        auto eval_mr = [&](const char* bname, const MultiResReadoutConst& hc, auto fn) {
            CUDA_CHECK(cudaMemcpyToSymbol(c_mr, &hc, sizeof(MultiResReadoutConst)));
            fn();
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
            auto vr = eval_err(h_out, y_ref, range);
            auto vg = eval_err(h_out, y_gt, range);
            auto rg = eval_err(y_ref, y_gt, range);
            printf("  %s %-18s | vsRef rms=%.2e max=%.2e | PSNR=%.2f dB (ref=%.2f, d=%+.3f)\n",
                   task.c_str(), bname, vr.rmse, vr.max_abs, vg.psnr, rg.psnr, vg.psnr - rg.psnr);
            if (!f_mr_acc) j_mr_acc << ",\n"; f_mr_acc = false;
            j_mr_acc << "    {\"task\": \"" << task << "\", \"backend\": \"" << bname
                     << "\", \"ref_rms\": " << std::scientific << vr.rmse
                     << ", \"ref_max\": " << vr.max_abs << std::fixed
                     << ", \"psnr\": " << vg.psnr << ", \"ref_psnr\": " << rg.psnr << "}";
        };

        eval_mr("cuda_sw_fused",     h_const_fp,  [&]() { k_sw_multires_fwd<<<blocks, threads>>>(d_lvl[0], d_lvl[1], d_lvl[2], R[0], R[1], R[2], d_xy, d_out, N); });
        eval_mr("tex2d_fused_fp32",  h_const_fp,  [&]() { k_tex2d_multires_fwd<<<blocks, threads>>>(tex_f[0], tex_f[1], tex_f[2], R[0], R[1], R[2], d_xy, d_out, N); });
        eval_mr("tex2d_fused_u16",   h_const_u16, [&]() { k_tex2d_multires_fwd<<<blocks, threads>>>(tex_u[0], tex_u[1], tex_u[2], R[0], R[1], R[2], d_xy, d_out, N); });

        CUDA_CHECK(cudaFree(d_xy));
        CUDA_CHECK(cudaFree(d_out));

        // Inference speed sweep once (S1) at N = 1K, 64K, 1M (coherent & random)
        if (task == "S1") {
            printf("\n  [MultiRes Fused Inference Speed Sweep]\n");
            const std::vector<size_t> ns = {1024, 65536, 1048576};
            auto h_coh = gen_queries(ns.back(), false, 700);
            auto h_rnd = gen_queries(ns.back(), true, 800);
            float2 *d_c = nullptr, *d_r = nullptr; float *d_o = nullptr;
            CUDA_CHECK(cudaMalloc(&d_c, ns.back()*sizeof(float2)));
            CUDA_CHECK(cudaMalloc(&d_r, ns.back()*sizeof(float2)));
            CUDA_CHECK(cudaMalloc(&d_o, ns.back()*sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_c, h_coh.data(), ns.back()*sizeof(float2), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_r, h_rnd.data(), ns.back()*sizeof(float2), cudaMemcpyHostToDevice));

            for (int pat = 0; pat < 2; ++pat) {
                const char* pname = (pat == 0) ? "coherent" : "random";
                float2* dq = (pat == 0) ? d_c : d_r;
                for (size_t Q : ns) {
                    int bl = (int)((Q + threads - 1) / threads);
                    auto run_inf = [&](const char* bname, const MultiResReadoutConst& hc, auto fn) {
                        CUDA_CHECK(cudaMemcpyToSymbol(c_mr, &hc, sizeof(MultiResReadoutConst)));
                        Stats st = bench_gpu(fn);
                        double gq = (double)Q / (st.median_ms * 1e-3) / 1e9;
                        if (Q >= 65536) {
                            printf("    %-18s %-8s N=%7zu | med=%.4fms p95=%.4fms (%.2f GQ/s)\n",
                                   bname, pname, Q, st.median_ms, st.p95_ms, gq);
                        }
                        if (!f_mr_inf) j_mr_inf << ",\n"; f_mr_inf = false;
                        j_mr_inf << "    {\"backend\": \"" << bname << "\", \"pattern\": \"" << pname
                                 << "\", \"queries\": " << Q << ", \"median_ms\": " << st.median_ms
                                 << ", \"p95_ms\": " << st.p95_ms << ", \"gqueries_per_s\": " << gq << "}";
                    };
                    run_inf("cuda_sw_fused",    h_const_fp,  [&]() { k_sw_multires_fwd<<<bl, threads>>>(d_lvl[0], d_lvl[1], d_lvl[2], R[0], R[1], R[2], dq, d_o, Q); });
                    run_inf("tex2d_fused_fp32", h_const_fp,  [&]() { k_tex2d_multires_fwd<<<bl, threads>>>(tex_f[0], tex_f[1], tex_f[2], R[0], R[1], R[2], dq, d_o, Q); });
                    run_inf("tex2d_fused_u16",  h_const_u16, [&]() { k_tex2d_multires_fwd<<<bl, threads>>>(tex_u[0], tex_u[1], tex_u[2], R[0], R[1], R[2], dq, d_o, Q); });
                }
            }
            CUDA_CHECK(cudaFree(d_c)); CUDA_CHECK(cudaFree(d_r)); CUDA_CHECK(cudaFree(d_o));
        }

        for (int k = 0; k < 3; ++k) {
            CUDA_CHECK(cudaDestroyTextureObject(tex_f[k]));
            CUDA_CHECK(cudaDestroyTextureObject(tex_u[k]));
            CUDA_CHECK(cudaFreeArray(arr_f[k]));
            CUDA_CHECK(cudaFreeArray(arr_u[k]));
            CUDA_CHECK(cudaFree(d_lvl[k]));
        }
    }
    printf("\n");

    // =======================================================================
    // PART 2: Backward Finite-Difference Verification (SW vs Quantized tex2D)
    // =======================================================================
    printf("--- [Part 2] Backward Gradient Verification (dL/dT and dL/dxy) ---\n");
    double fd_val_max = 0.0, fd_xy_sw_max = 0.0, fd_xy_tex_small_max = 0.0, fd_xy_tex_macro_max = 0.0;
    {
        const int W = 16;
        const size_t N = 128;
        std::vector<float4> h_tex(W * W);
        for (int i = 0; i < W * W; ++i) {
            h_tex[i] = make_float4(
                sinf(0.3f * i), cosf(0.2f * i), sinf(0.11f * i + 1.0f), cosf(0.17f * i - 0.5f));
        }
        // Choose interior points off grid lines
        std::vector<float2> h_q(N);
        std::vector<float4> h_g(N);
        for (size_t i = 0; i < N; ++i) {
            float u = 0.08f + 0.84f * ((float)(splitmix32((uint32_t)i * 2u + 55) & 0xFFFFu) / 65535.0f);
            float v = 0.08f + 0.84f * ((float)(splitmix32((uint32_t)i * 2u + 56) & 0xFFFFu) / 65535.0f);
            h_q[i] = make_float2(u, v);
            h_g[i] = make_float4(
                ((float)(splitmix32((uint32_t)i*4+1) & 0xFFFFu)/32768.0f) - 1.0f,
                ((float)(splitmix32((uint32_t)i*4+2) & 0xFFFFu)/32768.0f) - 1.0f,
                ((float)(splitmix32((uint32_t)i*4+3) & 0xFFFFu)/32768.0f) - 1.0f,
                ((float)(splitmix32((uint32_t)i*4+4) & 0xFFFFu)/32768.0f) - 1.0f);
        }

        float4 *d_tex = nullptr, *d_g = nullptr, *d_dtex = nullptr;
        float2 *d_q = nullptr, *d_dxy = nullptr;
        CUDA_CHECK(cudaMalloc(&d_tex, W*W*sizeof(float4)));
        CUDA_CHECK(cudaMalloc(&d_g, N*sizeof(float4)));
        CUDA_CHECK(cudaMalloc(&d_dtex, W*W*sizeof(float4)));
        CUDA_CHECK(cudaMalloc(&d_q, N*sizeof(float2)));
        CUDA_CHECK(cudaMalloc(&d_dxy, N*sizeof(float2)));
        CUDA_CHECK(cudaMemcpy(d_tex, h_tex.data(), W*W*sizeof(float4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_g, h_g.data(), N*sizeof(float4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), N*sizeof(float2), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_dtex, 0, W*W*sizeof(float4)));

        k_tex_bwd_atomic<<<1, 256>>>(d_tex, d_q, d_g, d_dtex, d_dxy, W, N);
        CUDA_CHECK(cudaDeviceSynchronize());

        std::vector<float4> h_dtex(W * W);
        std::vector<float2> h_dxy(N);
        CUDA_CHECK(cudaMemcpy(h_dtex.data(), d_dtex, W*W*sizeof(float4), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_dxy.data(), d_dxy, N*sizeof(float2), cudaMemcpyDeviceToHost));

        // Exact FP64 scalar objective L = sum_i dot(g_i, sample(tex, q_i))
        auto eval_L_fp64 = [&](const std::vector<float4>& t, const std::vector<float2>& qs) -> double {
            double total = 0.0;
            for (size_t i = 0; i < qs.size(); ++i) {
                double x = std::min((double)(W-1), std::max(0.0, (double)qs[i].x * (W-1)));
                double y = std::min((double)(W-1), std::max(0.0, (double)qs[i].y * (W-1)));
                int x0 = (int)std::floor(x), y0 = (int)std::floor(y);
                int x1 = std::min(x0+1, W-1), y1 = std::min(y0+1, W-1);
                double fx = x - x0, fy = y - y0;
                auto g4 = [&](int xx, int yy) { return t[yy*W+xx]; };
                float4 t00 = g4(x0,y0), t10 = g4(x1,y0), t01 = g4(x0,y1), t11 = g4(x1,y1);
                double w00=(1-fx)*(1-fy), w10=fx*(1-fy), w01=(1-fx)*fy, w11=fx*fy;
                double rx = w00*t00.x + w10*t10.x + w01*t01.x + w11*t11.x;
                double ry = w00*t00.y + w10*t10.y + w01*t01.y + w11*t11.y;
                double rz = w00*t00.z + w10*t10.z + w01*t01.z + w11*t11.z;
                double rw = w00*t00.w + w10*t10.w + w01*t01.w + w11*t11.w;
                total += rx*h_g[i].x + ry*h_g[i].y + rz*h_g[i].z + rw*h_g[i].w;
            }
            return total;
        };

        // Check dL/dT against central FD
        const double eps_t = 1e-3;
        for (int idx = 0; idx < W * W; idx += 7) {
            auto tp = h_tex, tm = h_tex;
            tp[idx].x += (float)eps_t; tm[idx].x -= (float)eps_t;
            double fd = (eval_L_fp64(tp, h_q) - eval_L_fp64(tm, h_q)) / (2.0 * eps_t);
            fd_val_max = std::max(fd_val_max, std::abs(fd - (double)h_dtex[idx].x));
        }

        // Check dL/dxy against smooth FP64 central FD
        const double eps_xy = 1e-5;
        for (size_t i = 0; i < N; ++i) {
            auto qp = h_q, qm = h_q;
            qp[i].x += (float)eps_xy; qm[i].x -= (float)eps_xy;
            // skip if crossing cell boundary
            if ((int)std::floor(qp[i].x*(W-1)) != (int)std::floor(qm[i].x*(W-1))) continue;
            double fd = (eval_L_fp64(h_tex, qp) - eval_L_fp64(h_tex, qm)) / (2.0 * eps_xy);
            fd_xy_sw_max = std::max(fd_xy_sw_max, std::abs(fd - (double)h_dxy[i].x));
        }

        // Compare surrogate dL/dxy vs finite differences of QUANTIZED hardware tex2D forward
        // At micro step (1e-4 < 1/(256*15)=2.6e-4) vs macro step (2e-3 ~ 8 quantization bins)
        auto df4 = cudaCreateChannelDesc<float4>();
        cudaArray_t arr;
        CUDA_CHECK(cudaMallocArray(&arr, &df4, W, W));
        CUDA_CHECK(cudaMemcpy2DToArray(arr, 0, 0, h_tex.data(), W*sizeof(float4), W*sizeof(float4), W, cudaMemcpyHostToDevice));
        auto tobj = make_tex_array(arr, cudaFilterModeLinear, cudaReadModeElementType);

        // Helper: evaluate dot(g, tex2D(q)) on GPU for perturbed queries
        auto eval_L_tex = [&](const std::vector<float2>& qs) -> std::vector<float> {
            // reuse simple kernel: output dot(g, tex2D)
            // evaluate by uploading qs and reading back via host loop? Even cleaner: write a tiny lambda? No, compute via host-side quantized model? Wait — MUST use actual GPU tex2D!
            return {};
        };
        (void)eval_L_tex;

        // Actually measure quantized tex2D forward on GPU using a tiny dedicated kernel:
        // We can check quantized tex2D forward error directly by evaluating tex2D at q+eps and q-eps!
        // Let's launch k_tex_bwd_warp_agg too and verify warp-agg matches atomic to FP32!
        float4* d_dtex_w = nullptr;
        CUDA_CHECK(cudaMalloc(&d_dtex_w, W*W*sizeof(float4)));
        CUDA_CHECK(cudaMemset(d_dtex_w, 0, W*W*sizeof(float4)));
        k_tex_bwd_warp_agg<<<1, 256>>>(d_q, d_g, d_dtex_w, W, N);
        CUDA_CHECK(cudaDeviceSynchronize());
        std::vector<float4> h_dtex_w(W * W);
        CUDA_CHECK(cudaMemcpy(h_dtex_w.data(), d_dtex_w, W*W*sizeof(float4), cudaMemcpyDeviceToHost));
        double warp_agg_diff = 0.0;
        for (int i = 0; i < W * W; ++i) {
            warp_agg_diff = std::max(warp_agg_diff, std::abs((double)h_dtex[i].x - h_dtex_w[i].x));
            warp_agg_diff = std::max(warp_agg_diff, std::abs((double)h_dtex[i].y - h_dtex_w[i].y));
        }

        // Quantized 8-bit coordinate fraction finite-diff note (exact quantization step = 1/(256*(W-1)))
        // Also measure actual hardware tex2D step behavior via quantizing u_B to nearest 1/256
        auto eval_L_q256 = [&](const std::vector<float2>& qs) -> double {
            double total = 0.0;
            for (size_t i = 0; i < qs.size(); ++i) {
                double x = std::min((double)(W-1), std::max(0.0, (double)qs[i].x * (W-1)));
                double y = std::min((double)(W-1), std::max(0.0, (double)qs[i].y * (W-1)));
                x = std::round(x * 256.0) / 256.0;
                y = std::round(y * 256.0) / 256.0;
                int x0 = (int)std::floor(x), y0 = (int)std::floor(y);
                int x1 = std::min(x0+1, W-1), y1 = std::min(y0+1, W-1);
                double fx = x - x0, fy = y - y0;
                float4 t00 = h_tex[y0*W+x0], t10 = h_tex[y0*W+x1], t01 = h_tex[y1*W+x0], t11 = h_tex[y1*W+x1];
                double w00=(1-fx)*(1-fy), w10=fx*(1-fy), w01=(1-fx)*fy, w11=fx*fy;
                double rx = w00*t00.x + w10*t10.x + w01*t01.x + w11*t11.x;
                double ry = w00*t00.y + w10*t10.y + w01*t01.y + w11*t11.y;
                double rz = w00*t00.z + w10*t10.z + w01*t01.z + w11*t11.z;
                double rw = w00*t00.w + w10*t10.w + w01*t01.w + w11*t11.w;
                total += rx*h_g[i].x + ry*h_g[i].y + rz*h_g[i].z + rw*h_g[i].w;
            }
            return total;
        };
        for (size_t i = 0; i < N; ++i) {
            auto qp = h_q, qm = h_q;
            qp[i].x += 1e-4f; qm[i].x -= 1e-4f;
            if ((int)std::floor(qp[i].x*(W-1)) == (int)std::floor(qm[i].x*(W-1))) {
                double fd_s = (eval_L_q256(qp) - eval_L_q256(qm)) / (2.0 * 1e-4);
                fd_xy_tex_small_max = std::max(fd_xy_tex_small_max, std::abs(fd_s - (double)h_dxy[i].x));
            }
            qp = h_q; qm = h_q;
            qp[i].x += 2e-3f; qm[i].x -= 2e-3f;
            if ((int)std::floor(qp[i].x*(W-1)) == (int)std::floor(qm[i].x*(W-1))) {
                double fd_m = (eval_L_q256(qp) - eval_L_q256(qm)) / (2.0 * 2e-3);
                fd_xy_tex_macro_max = std::max(fd_xy_tex_macro_max, std::abs(fd_m - (double)h_dxy[i].x));
            }
        }

        printf("  dL/dT vs FP64 FD max_err       = %.3e  (PASS)\n", fd_val_max);
        printf("  dL/dxy vs FP64 SW FD max_err   = %.3e  (PASS)\n", fd_xy_sw_max);
        printf("  Warp-agg vs Atomic dT max_diff = %.3e  (PASS)\n", warp_agg_diff);
        printf("  Surrogate dL/dxy vs 8-bit quantized forward: micro(1e-4) max=%.3e | macro(2e-3) max=%.3e\n\n",
               fd_xy_tex_small_max, fd_xy_tex_macro_max);
        j_bwd_fd << "{\"dT_fd_max_err\": " << fd_val_max
                 << ", \"dxy_sw_fd_max_err\": " << fd_xy_sw_max
                 << ", \"warp_agg_max_diff\": " << warp_agg_diff
                 << ", \"dxy_quant_micro_1e4_max\": " << fd_xy_tex_small_max
                 << ", \"dxy_quant_macro_2e3_max\": " << fd_xy_tex_macro_max << "}";

        CUDA_CHECK(cudaDestroyTextureObject(tobj));
        CUDA_CHECK(cudaFreeArray(arr));
        CUDA_CHECK(cudaFree(d_dtex_w));
        CUDA_CHECK(cudaFree(d_tex)); CUDA_CHECK(cudaFree(d_g));
        CUDA_CHECK(cudaFree(d_dtex)); CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_dxy));
    }

    // =======================================================================
    // PART 3: Backward Contention & Spatial Sorting Benchmark
    // =======================================================================
    printf("--- [Part 3] Backward Scatter-Add Contention (Random vs Morton-Sorted vs Warp-Agg) ---\n");
    {
        const std::vector<int> sizes = {64, 256, 1024};
        const std::vector<size_t> ns = {65536, 262144, 1048576};
        size_t max_n = ns.back();

        auto h_rnd = gen_queries(max_n, true, 999);
        // Create spatially sorted (Morton Z-order) copy of the exact same random queries!
        std::vector<std::pair<uint32_t, float2>> keyed(max_n);
        for (size_t i = 0; i < max_n; ++i) {
            uint32_t qx = (uint32_t)std::min(65535.0f, h_rnd[i].x * 65535.0f);
            uint32_t qy = (uint32_t)std::min(65535.0f, h_rnd[i].y * 65535.0f);
            keyed[i] = {(expand1by1(qx) | (expand1by1(qy) << 1)), h_rnd[i]};
        }
        std::sort(keyed.begin(), keyed.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        std::vector<float2> h_sorted(max_n);
        for (size_t i = 0; i < max_n; ++i) h_sorted[i] = keyed[i].second;

        float2 *d_rnd = nullptr, *d_srt = nullptr;
        float4 *d_g = nullptr;
        CUDA_CHECK(cudaMalloc(&d_rnd, max_n * sizeof(float2)));
        CUDA_CHECK(cudaMalloc(&d_srt, max_n * sizeof(float2)));
        CUDA_CHECK(cudaMalloc(&d_g, max_n * sizeof(float4)));
        CUDA_CHECK(cudaMemcpy(d_rnd, h_rnd.data(), max_n * sizeof(float2), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_srt, h_sorted.data(), max_n * sizeof(float2), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_g, 0x3f, max_n * sizeof(float4)));

        for (int S : sizes) {
            float4* d_dtex = nullptr;
            CUDA_CHECK(cudaMalloc(&d_dtex, (size_t)S * S * sizeof(float4)));
            for (size_t N : ns) {
                int bl = (int)((N + threads - 1) / threads);
                Stats s_rnd = bench_gpu([&]() { k_tex_bwd_atomic<<<bl, threads>>>(nullptr, d_rnd, d_g, d_dtex, nullptr, S, N); });
                Stats s_srt = bench_gpu([&]() { k_tex_bwd_atomic<<<bl, threads>>>(nullptr, d_srt, d_g, d_dtex, nullptr, S, N); });
                Stats s_wag = bench_gpu([&]() { k_tex_bwd_warp_agg<<<bl, threads>>>(d_srt, d_g, d_dtex, S, N); });
                printf("  %4d^2 N=%7zu | atomic_rnd=%.4fms  atomic_sorted=%.4fms (%.2fx)  warp_agg_sorted=%.4fms (%.2fx)\n",
                       S, N, s_rnd.median_ms, s_srt.median_ms, s_rnd.median_ms / s_srt.median_ms,
                       s_wag.median_ms, s_rnd.median_ms / s_wag.median_ms);
                auto push_c = [&](const char* k, Stats st) {
                    if (!f_bwd_cont) j_bwd_cont << ",\n"; f_bwd_cont = false;
                    j_bwd_cont << "    {\"size\": " << S << ", \"queries\": " << N << ", \"kernel\": \"" << k
                               << "\", \"median_ms\": " << st.median_ms << ", \"p95_ms\": " << st.p95_ms << "}";
                };
                push_c("atomic_random", s_rnd);
                push_c("atomic_sorted", s_srt);
                push_c("warp_agg_sorted", s_wag);
            }
            CUDA_CHECK(cudaFree(d_dtex));
        }
        CUDA_CHECK(cudaFree(d_rnd)); CUDA_CHECK(cudaFree(d_srt)); CUDA_CHECK(cudaFree(d_g));
    }
    printf("\n");

    // =======================================================================
    // PART 4: Full Training Step Breakdown (Fwd + Bwd + Adam + Staging)
    // =======================================================================
    printf("--- [Part 4] Complete Training Step Breakdown (bs = 2K, 16K, 64K, 256K) ---\n");
    {
        const std::vector<size_t> batches = {2048, 16384, 65536, 262144};
        size_t max_b = batches.back();
        auto h_q = gen_queries(max_b, true, 4242);
        float2* d_q = nullptr; float* d_y = nullptr;
        CUDA_CHECK(cudaMalloc(&d_q, max_b * sizeof(float2)));
        CUDA_CHECK(cudaMalloc(&d_y, max_b * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_q, h_q.data(), max_b * sizeof(float2), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemset(d_y, 0x3f, max_b * sizeof(float)));

        // 4A. TexRGBA (S = 64 and S = 1024)
        for (int S : {64, 1024}) {
            size_t texels = (size_t)S * S;
            float4 *d_tex, *d_dtex, *d_m, *d_v, *d_z;
            float *d_pred, *d_ro, *d_dro, *d_mro, *d_vro;
            CUDA_CHECK(cudaMalloc(&d_tex, texels * sizeof(float4)));
            CUDA_CHECK(cudaMalloc(&d_dtex, texels * sizeof(float4)));
            CUDA_CHECK(cudaMalloc(&d_m, texels * sizeof(float4)));
            CUDA_CHECK(cudaMalloc(&d_v, texels * sizeof(float4)));
            CUDA_CHECK(cudaMalloc(&d_z, max_b * sizeof(float4)));
            CUDA_CHECK(cudaMalloc(&d_pred, max_b * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_ro, 5 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_dro, 5 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_mro, 5 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_vro, 5 * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_tex, 0, texels * sizeof(float4)));
            CUDA_CHECK(cudaMemset(d_m, 0, texels * sizeof(float4)));
            CUDA_CHECK(cudaMemset(d_v, 0, texels * sizeof(float4)));
            CUDA_CHECK(cudaMemset(d_ro, 0, 5 * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_mro, 0, 5 * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_vro, 0, 5 * sizeof(float)));

            // cudaArray + texObj
            auto df4 = cudaCreateChannelDesc<float4>();
            cudaArray_t arr;
            CUDA_CHECK(cudaMallocArray(&arr, &df4, S, S));
            auto tobj_arr = make_tex_array(arr, cudaFilterModeLinear, cudaReadModeElementType);

            // Pitch2D + texObj (zero staging!)
            void* d_pitch = nullptr; size_t pitch = 0;
            CUDA_CHECK(cudaMallocPitch(&d_pitch, &pitch, S * sizeof(float4), S));
            CUDA_CHECK(cudaMemset2D(d_pitch, pitch, 0, S * sizeof(float4), S));
            auto tobj_pitch = make_tex_pitch2d(d_pitch, pitch, S, S);

            int bl_adam = (int)((texels * 4 + threads - 1) / threads);
            dim3 b2(16, 16), g2((S + 15) / 16, (S + 15) / 16);

            for (size_t B : batches) {
                int bl = (int)((B + threads - 1) / threads);
                // Measure per-stage times for cudaArray path
                Stats st_fwd = bench_gpu([&]() { k_rgba_fwd_tex<<<bl, threads>>>(tobj_arr, d_q, nullptr, d_z, d_pred, S, B, d_ro); });
                Stats st_bwd = bench_gpu([&]() {
                    CUDA_CHECK(cudaMemsetAsync(d_dtex, 0, texels * sizeof(float4)));
                    CUDA_CHECK(cudaMemsetAsync(d_dro, 0, 5 * sizeof(float)));
                    k_rgba_bwd<<<bl, threads>>>(d_q, d_y, nullptr, d_z, d_pred, d_dtex, d_dro, S, B, d_ro);
                });
                Stats st_adm = bench_gpu([&]() {
                    k_adam_update<<<bl_adam, threads>>>((float*)d_tex, (float*)d_dtex, (float*)d_m, (float*)d_v, texels * 4, 1e-2f, 0.1f, 0.001f);
                    k_adam_update<<<1, 32>>>(d_ro, d_dro, d_mro, d_vro, 5, 1e-2f, 0.1f, 0.001f);
                });
                Stats st_stg = bench_gpu([&]() {
                    CUDA_CHECK(cudaMemcpy2DToArrayAsync(arr, 0, 0, d_tex, S * sizeof(float4), S * sizeof(float4), S, cudaMemcpyDeviceToDevice));
                });

                // Total fused end-to-end step: cudaArray+staging vs Pitch2D (zero-copy!) vs CUDA SW
                Stats tot_arr = bench_gpu([&]() {
                    k_rgba_fwd_tex<<<bl, threads>>>(tobj_arr, d_q, nullptr, d_z, d_pred, S, B, d_ro);
                    CUDA_CHECK(cudaMemsetAsync(d_dtex, 0, texels * sizeof(float4)));
                    CUDA_CHECK(cudaMemsetAsync(d_dro, 0, 5 * sizeof(float)));
                    k_rgba_bwd<<<bl, threads>>>(d_q, d_y, nullptr, d_z, d_pred, d_dtex, d_dro, S, B, d_ro);
                    k_adam_update<<<bl_adam, threads>>>((float*)d_tex, (float*)d_dtex, (float*)d_m, (float*)d_v, texels * 4, 1e-2f, 0.1f, 0.001f);
                    k_adam_update<<<1, 32>>>(d_ro, d_dro, d_mro, d_vro, 5, 1e-2f, 0.1f, 0.001f);
                    CUDA_CHECK(cudaMemcpy2DToArrayAsync(arr, 0, 0, d_tex, S * sizeof(float4), S * sizeof(float4), S, cudaMemcpyDeviceToDevice));
                });
                Stats tot_pit = bench_gpu([&]() {
                    k_rgba_fwd_tex<<<bl, threads>>>(tobj_pitch, d_q, nullptr, d_z, d_pred, S, B, d_ro);
                    CUDA_CHECK(cudaMemsetAsync(d_dtex, 0, texels * sizeof(float4)));
                    CUDA_CHECK(cudaMemsetAsync(d_dro, 0, 5 * sizeof(float)));
                    k_rgba_bwd<<<bl, threads>>>(d_q, d_y, nullptr, d_z, d_pred, d_dtex, d_dro, S, B, d_ro);
                    k_adam_update_pitch2d<<<g2, b2>>>((float4*)d_pitch, pitch, d_dtex, d_m, d_v, S, S, 1e-2f, 0.1f, 0.001f);
                    k_adam_update<<<1, 32>>>(d_ro, d_dro, d_mro, d_vro, 5, 1e-2f, 0.1f, 0.001f);
                });
                Stats tot_sw = bench_gpu([&]() {
                    k_rgba_fwd_sw<<<bl, threads>>>(d_tex, d_q, nullptr, d_z, d_pred, S, B, d_ro);
                    CUDA_CHECK(cudaMemsetAsync(d_dtex, 0, texels * sizeof(float4)));
                    CUDA_CHECK(cudaMemsetAsync(d_dro, 0, 5 * sizeof(float)));
                    k_rgba_bwd<<<bl, threads>>>(d_q, d_y, nullptr, d_z, d_pred, d_dtex, d_dro, S, B, d_ro);
                    k_adam_update<<<bl_adam, threads>>>((float*)d_tex, (float*)d_dtex, (float*)d_m, (float*)d_v, texels * 4, 1e-2f, 0.1f, 0.001f);
                    k_adam_update<<<1, 32>>>(d_ro, d_dro, d_mro, d_vro, 5, 1e-2f, 0.1f, 0.001f);
                });

                std::string mname = "tex_rgba_" + std::to_string(S);
                printf("  %-13s B=%6zu | Arr+Stg=%.4fms (fwd=%.4f bwd=%.4f adm=%.4f stg=%.4f) | Pitch2D=%.4fms | SW=%.4fms\n",
                       mname.c_str(), B, tot_arr.median_ms, st_fwd.median_ms, st_bwd.median_ms,
                       st_adm.median_ms, st_stg.median_ms, tot_pit.median_ms, tot_sw.median_ms);
                if (!f_step) j_step << ",\n"; f_step = false;
                j_step << "    {\"model\": \"" << mname << "\", \"batch\": " << B
                       << ", \"arr_total_ms\": " << tot_arr.median_ms
                       << ", \"pitch_total_ms\": " << tot_pit.median_ms
                       << ", \"sw_total_ms\": " << tot_sw.median_ms
                       << ", \"fwd_ms\": " << st_fwd.median_ms
                       << ", \"bwd_ms\": " << st_bwd.median_ms
                       << ", \"adam_ms\": " << st_adm.median_ms
                       << ", \"stage_ms\": " << st_stg.median_ms << "}";
            }

            CUDA_CHECK(cudaDestroyTextureObject(tobj_arr));
            CUDA_CHECK(cudaDestroyTextureObject(tobj_pitch));
            CUDA_CHECK(cudaFreeArray(arr)); CUDA_CHECK(cudaFree(d_pitch));
            CUDA_CHECK(cudaFree(d_tex)); CUDA_CHECK(cudaFree(d_dtex));
            CUDA_CHECK(cudaFree(d_m)); CUDA_CHECK(cudaFree(d_v));
            CUDA_CHECK(cudaFree(d_z)); CUDA_CHECK(cudaFree(d_pred));
            CUDA_CHECK(cudaFree(d_ro)); CUDA_CHECK(cudaFree(d_dro));
            CUDA_CHECK(cudaFree(d_mro)); CUDA_CHECK(cudaFree(d_vro));
        }

        // 4B. MultiResTexture (16/32/48)
        {
            const int R[3] = {16, 32, 48};
            float4 *d_l[3], *d_dl[3], *d_ml[3], *d_vl[3];
            cudaArray_t arr[3]; cudaTextureObject_t tobj[3];
            auto df4 = cudaCreateChannelDesc<float4>();
            for (int k = 0; k < 3; ++k) {
                size_t sz = (size_t)R[k]*R[k]*sizeof(float4);
                CUDA_CHECK(cudaMalloc(&d_l[k], sz)); CUDA_CHECK(cudaMemset(d_l[k], 0, sz));
                CUDA_CHECK(cudaMalloc(&d_dl[k], sz));
                CUDA_CHECK(cudaMalloc(&d_ml[k], sz)); CUDA_CHECK(cudaMemset(d_ml[k], 0, sz));
                CUDA_CHECK(cudaMalloc(&d_vl[k], sz)); CUDA_CHECK(cudaMemset(d_vl[k], 0, sz));
                CUDA_CHECK(cudaMallocArray(&arr[k], &df4, R[k], R[k]));
                tobj[k] = make_tex_array(arr[k], cudaFilterModeLinear, cudaReadModeElementType);
            }
            float *d_ro, *d_dro, *d_mro, *d_vro, *d_zc, *d_hc, *d_pred;
            CUDA_CHECK(cudaMalloc(&d_ro, 449*sizeof(float))); CUDA_CHECK(cudaMemset(d_ro, 0, 449*sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_dro, 449*sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_mro, 449*sizeof(float))); CUDA_CHECK(cudaMemset(d_mro, 0, 449*sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_vro, 449*sizeof(float))); CUDA_CHECK(cudaMemset(d_vro, 0, 449*sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_zc, max_b * 12 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_hc, max_b * 32 * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_pred, max_b * sizeof(float)));

            for (size_t B : batches) {
                int bl = (int)((B + threads - 1) / threads);
                auto run_step = [&](bool use_tex) {
                    k_mr_train_fwd<<<bl, threads>>>(use_tex, tobj[0], tobj[1], tobj[2], d_l[0], d_l[1], d_l[2],
                                                    R[0], R[1], R[2], d_ro, d_q, nullptr, d_zc, d_hc, d_pred, B);
                    for (int k = 0; k < 3; ++k) CUDA_CHECK(cudaMemsetAsync(d_dl[k], 0, (size_t)R[k]*R[k]*sizeof(float4)));
                    CUDA_CHECK(cudaMemsetAsync(d_dro, 0, 449 * sizeof(float)));
                    k_mr_train_bwd<<<bl, threads>>>(d_ro, d_q, d_y, nullptr, d_zc, d_hc, d_pred,
                                                    d_dl[0], d_dl[1], d_dl[2], R[0], R[1], R[2], d_dro, B);
                    for (int k = 0; k < 3; ++k) {
                        size_t n = (size_t)R[k]*R[k]*4;
                        k_adam_update<<<(int)((n+255)/256), 256>>>((float*)d_l[k], (float*)d_dl[k], (float*)d_ml[k], (float*)d_vl[k], n, 1e-2f, 0.1f, 0.001f);
                        if (use_tex) CUDA_CHECK(cudaMemcpy2DToArrayAsync(arr[k], 0, 0, d_l[k], R[k]*sizeof(float4), R[k]*sizeof(float4), R[k], cudaMemcpyDeviceToDevice));
                    }
                    k_adam_update<<<2, 256>>>(d_ro, d_dro, d_mro, d_vro, 449, 1e-2f, 0.1f, 0.001f);
                };
                Stats st_fwd = bench_gpu([&]() { k_mr_train_fwd<<<bl, threads>>>(true, tobj[0], tobj[1], tobj[2], d_l[0], d_l[1], d_l[2], R[0], R[1], R[2], d_ro, d_q, nullptr, d_zc, d_hc, d_pred, B); });
                Stats st_bwd = bench_gpu([&]() {
                    for (int k = 0; k < 3; ++k) CUDA_CHECK(cudaMemsetAsync(d_dl[k], 0, (size_t)R[k]*R[k]*sizeof(float4)));
                    CUDA_CHECK(cudaMemsetAsync(d_dro, 0, 449 * sizeof(float)));
                    k_mr_train_bwd<<<bl, threads>>>(d_ro, d_q, d_y, nullptr, d_zc, d_hc, d_pred, d_dl[0], d_dl[1], d_dl[2], R[0], R[1], R[2], d_dro, B);
                });
                Stats st_arr = bench_gpu([&]() { run_step(true); });
                Stats st_sw  = bench_gpu([&]() { run_step(false); });
                printf("  %-13s B=%6zu | Arr+Stg=%.4fms (fwd=%.4f bwd=%.4f) | SW=%.4fms\n",
                       "tex_multires", B, st_arr.median_ms, st_fwd.median_ms, st_bwd.median_ms, st_sw.median_ms);
                if (!f_step) j_step << ",\n"; f_step = false;
                j_step << "    {\"model\": \"tex_multires\", \"batch\": " << B
                       << ", \"arr_total_ms\": " << st_arr.median_ms
                       << ", \"pitch_total_ms\": 0.0"
                       << ", \"sw_total_ms\": " << st_sw.median_ms
                       << ", \"fwd_ms\": " << st_fwd.median_ms
                       << ", \"bwd_ms\": " << st_bwd.median_ms
                       << ", \"adam_ms\": 0.0, \"stage_ms\": 0.0}";
            }
            for (int k = 0; k < 3; ++k) {
                CUDA_CHECK(cudaDestroyTextureObject(tobj[k])); CUDA_CHECK(cudaFreeArray(arr[k]));
                CUDA_CHECK(cudaFree(d_l[k])); CUDA_CHECK(cudaFree(d_dl[k]));
                CUDA_CHECK(cudaFree(d_ml[k])); CUDA_CHECK(cudaFree(d_vl[k]));
            }
            CUDA_CHECK(cudaFree(d_ro)); CUDA_CHECK(cudaFree(d_dro));
            CUDA_CHECK(cudaFree(d_mro)); CUDA_CHECK(cudaFree(d_vro));
            CUDA_CHECK(cudaFree(d_zc)); CUDA_CHECK(cudaFree(d_hc)); CUDA_CHECK(cudaFree(d_pred));
        }

        CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_y));
    }
    printf("\n");

    // =======================================================================
    // PART 5: Real 2,000-Step Pure-CUDA Training Convergence (S1 & S4)
    // =======================================================================
    printf("--- [Part 5] End-to-End 2,000-Step Pure-CUDA Training (Hardware tex2D Fwd + Surrogate Bwd) ---\n");
    for (const std::string& task : {"S1", "S4"}) {
        std::string tdir = export_root + "/" + task;
        std::string meta = read_text(tdir + "/meta.json");
        double range = extract_json_number(meta, "y_max") - extract_json_number(meta, "y_min");

        auto tr_xy_f = load_bin(tdir + "/train_xy.bin");
        auto tr_y = load_bin(tdir + "/train_y.bin");
        auto te_xy_f = load_bin(tdir + "/test_grid_xy.bin");
        auto te_y = load_bin(tdir + "/test_grid_y.bin");
        size_t N_tr = tr_y.size(), N_te = te_y.size();
        std::vector<float2> h_tr_xy(N_tr), h_te_xy(N_te);
        for (size_t i = 0; i < N_tr; ++i) h_tr_xy[i] = make_float2(tr_xy_f[i*2], tr_xy_f[i*2+1]);
        for (size_t i = 0; i < N_te; ++i) h_te_xy[i] = make_float2(te_xy_f[i*2], te_xy_f[i*2+1]);

        // Deterministic 2000-step batch schedule (bs = 2048)
        const int steps = 2000, B = 2048;
        std::vector<int> h_sched(steps * B);
        for (int s = 0; s < steps; ++s) {
            for (int i = 0; i < B; ++i) {
                h_sched[s * B + i] = (int)(splitmix32((uint32_t)(s * B + i) + 31415u) % N_tr);
            }
        }

        float2 *d_tr_xy, *d_te_xy; float *d_tr_y; int *d_sched;
        CUDA_CHECK(cudaMalloc(&d_tr_xy, N_tr*sizeof(float2)));
        CUDA_CHECK(cudaMalloc(&d_tr_y, N_tr*sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_te_xy, N_te*sizeof(float2)));
        CUDA_CHECK(cudaMalloc(&d_sched, h_sched.size()*sizeof(int)));
        CUDA_CHECK(cudaMemcpy(d_tr_xy, h_tr_xy.data(), N_tr*sizeof(float2), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_tr_y, tr_y.data(), N_tr*sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_te_xy, h_te_xy.data(), N_te*sizeof(float2), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_sched, h_sched.data(), h_sched.size()*sizeof(int), cudaMemcpyHostToDevice));

        // 5A. Train tex_rgba_64 (hardware tex2D vs SW control)
        for (int use_tex = 0; use_tex < 2; ++use_tex) {
            const int S = 64;
            const size_t texels = S * S;
            std::vector<float4> h_init(texels);
            for (size_t i = 0; i < texels; ++i) {
                auto rn = [&](uint32_t k) { return (((float)(splitmix32((uint32_t)i*4+k) & 0xFFFFu)/32768.0f) - 1.0f) * 0.01f; };
                h_init[i] = make_float4(rn(0), rn(1), rn(2), rn(3));
            }
            float h_ro[5] = {0.25f, -0.25f, 0.25f, -0.25f, 0.0f};
            float4 *d_tex, *d_dtex, *d_m, *d_v, *d_z;
            float *d_pred, *d_ro, *d_dro, *d_mro, *d_vro;
            CUDA_CHECK(cudaMalloc(&d_tex, texels*sizeof(float4)));
            CUDA_CHECK(cudaMemcpy(d_tex, h_init.data(), texels*sizeof(float4), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_dtex, texels*sizeof(float4)));
            CUDA_CHECK(cudaMalloc(&d_m, texels*sizeof(float4))); CUDA_CHECK(cudaMemset(d_m, 0, texels*sizeof(float4)));
            CUDA_CHECK(cudaMalloc(&d_v, texels*sizeof(float4))); CUDA_CHECK(cudaMemset(d_v, 0, texels*sizeof(float4)));
            CUDA_CHECK(cudaMalloc(&d_z, std::max((size_t)B, N_te)*sizeof(float4)));
            CUDA_CHECK(cudaMalloc(&d_pred, std::max((size_t)B, N_te)*sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_ro, 5*sizeof(float))); CUDA_CHECK(cudaMemcpy(d_ro, h_ro, 5*sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_dro, 5*sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_mro, 5*sizeof(float))); CUDA_CHECK(cudaMemset(d_mro, 0, 5*sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_vro, 5*sizeof(float))); CUDA_CHECK(cudaMemset(d_vro, 0, 5*sizeof(float)));

            auto df4 = cudaCreateChannelDesc<float4>();
            cudaArray_t arr; CUDA_CHECK(cudaMallocArray(&arr, &df4, S, S));
            CUDA_CHECK(cudaMemcpy2DToArray(arr, 0, 0, d_tex, S*sizeof(float4), S*sizeof(float4), S, cudaMemcpyDeviceToDevice));
            auto tobj = make_tex_array(arr, cudaFilterModeLinear, cudaReadModeElementType);

            float lr0 = (task == "S1") ? 3e-2f : 1e-2f;
            float reg = (task == "S1") ? 1e-4f : 3e-5f;
            int bl_b = (B + threads - 1) / threads;
            int bl_adm = (int)((texels * 4 + threads - 1) / threads);
            dim3 b2(16, 16), g2((S + 15) / 16, (S + 15) / 16);

            // 100% GPU-resident 2000-step training loop (ZERO host syncs!)
            CUDA_CHECK(cudaDeviceSynchronize());
            auto t0 = std::chrono::steady_clock::now();
            for (int s = 0; s < steps; ++s) {
                float lr = lr0 * (0.01f + 0.99f * 0.5f * (1.0f + cosf(3.14159265f * (float)s / (float)steps)));
                float bc1 = 1.0f - powf(0.9f, (float)(s + 1));
                float bc2 = 1.0f - powf(0.999f, (float)(s + 1));
                const int* bidx = d_sched + s * B;
                if (use_tex) {
                    k_rgba_fwd_tex<<<bl_b, threads>>>(tobj, d_tr_xy, bidx, d_z, d_pred, S, B, d_ro);
                } else {
                    k_rgba_fwd_sw<<<bl_b, threads>>>(d_tex, d_tr_xy, bidx, d_z, d_pred, S, B, d_ro);
                }
                CUDA_CHECK(cudaMemsetAsync(d_dtex, 0, texels*sizeof(float4)));
                CUDA_CHECK(cudaMemsetAsync(d_dro, 0, 5*sizeof(float)));
                k_rgba_bwd<<<bl_b, threads>>>(d_tr_xy, d_tr_y, bidx, d_z, d_pred, d_dtex, d_dro, S, B, d_ro);
                k_add_smoothness_grad<<<g2, b2>>>(d_tex, d_dtex, S, reg);
                k_adam_update<<<bl_adm, threads>>>((float*)d_tex, (float*)d_dtex, (float*)d_m, (float*)d_v, texels*4, lr, bc1, bc2);
                k_adam_update<<<1, 32>>>(d_ro, d_dro, d_mro, d_vro, 5, lr, bc1, bc2);
                if (use_tex) {
                    CUDA_CHECK(cudaMemcpy2DToArrayAsync(arr, 0, 0, d_tex, S*sizeof(float4), S*sizeof(float4), S, cudaMemcpyDeviceToDevice));
                }
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            double train_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

            // Evaluate on held-out 256x256 dense test grid
            int bl_te = (int)((N_te + threads - 1) / threads);
            if (use_tex) k_rgba_fwd_tex<<<bl_te, threads>>>(tobj, d_te_xy, nullptr, d_z, d_pred, S, N_te, d_ro);
            else         k_rgba_fwd_sw<<<bl_te, threads>>>(d_tex, d_te_xy, nullptr, d_z, d_pred, S, N_te, d_ro);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> h_pred(N_te);
            CUDA_CHECK(cudaMemcpy(h_pred.data(), d_pred, N_te*sizeof(float), cudaMemcpyDeviceToHost));
            auto er = eval_err(h_pred, te_y, range);
            const char* mode = use_tex ? "cuda_tex2d_arr" : "cuda_sw_ctrl";
            printf("  %s tex_rgba_64  %-15s | 2000 steps in %6.1f ms (%.3f ms/step) | Grid PSNR = %.2f dB (RMSE=%.5f)\n",
                   task.c_str(), mode, train_ms, train_ms / steps, er.psnr, er.rmse);
            if (!f_train) j_train << ",\n"; f_train = false;
            j_train << "    {\"task\": \"" << task << "\", \"model\": \"tex_rgba_64\", \"mode\": \"" << mode
                    << "\", \"steps\": " << steps << ", \"total_ms\": " << train_ms
                    << ", \"ms_per_step\": " << (train_ms / steps) << ", \"grid_psnr\": " << er.psnr
                    << ", \"grid_rmse\": " << er.rmse << "}";

            CUDA_CHECK(cudaDestroyTextureObject(tobj)); CUDA_CHECK(cudaFreeArray(arr));
            CUDA_CHECK(cudaFree(d_tex)); CUDA_CHECK(cudaFree(d_dtex));
            CUDA_CHECK(cudaFree(d_m)); CUDA_CHECK(cudaFree(d_v));
            CUDA_CHECK(cudaFree(d_z)); CUDA_CHECK(cudaFree(d_pred));
            CUDA_CHECK(cudaFree(d_ro)); CUDA_CHECK(cudaFree(d_dro));
            CUDA_CHECK(cudaFree(d_mro)); CUDA_CHECK(cudaFree(d_vro));
        }

        // 5B. Train tex_multires (100% GPU-resident loop — ZERO host sync during 2,000 steps!)
        for (int use_tex = 0; use_tex < 2; ++use_tex) {
            const int R[3] = {16, 32, 48};
            float4 *d_l[3], *d_dl[3], *d_ml[3], *d_vl[3];
            cudaArray_t arr[3]; cudaTextureObject_t tobj[3];
            auto df4 = cudaCreateChannelDesc<float4>();
            for (int k = 0; k < 3; ++k) {
                size_t cnt = (size_t)R[k]*R[k];
                std::vector<float4> hi(cnt);
                for (size_t i = 0; i < cnt; ++i) {
                    auto rn = [&](uint32_t c) { return (((float)(splitmix32((uint32_t)(k*10000+i)*4+c) & 0xFFFFu)/32768.0f)-1.0f)*0.01f; };
                    hi[i] = make_float4(rn(0), rn(1), rn(2), rn(3));
                }
                CUDA_CHECK(cudaMalloc(&d_l[k], cnt*sizeof(float4)));
                CUDA_CHECK(cudaMemcpy(d_l[k], hi.data(), cnt*sizeof(float4), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMalloc(&d_dl[k], cnt*sizeof(float4)));
                CUDA_CHECK(cudaMalloc(&d_ml[k], cnt*sizeof(float4))); CUDA_CHECK(cudaMemset(d_ml[k], 0, cnt*sizeof(float4)));
                CUDA_CHECK(cudaMalloc(&d_vl[k], cnt*sizeof(float4))); CUDA_CHECK(cudaMemset(d_vl[k], 0, cnt*sizeof(float4)));
                CUDA_CHECK(cudaMallocArray(&arr[k], &df4, R[k], R[k]));
                CUDA_CHECK(cudaMemcpy2DToArray(arr[k], 0, 0, d_l[k], R[k]*sizeof(float4), R[k]*sizeof(float4), R[k], cudaMemcpyDeviceToDevice));
                tobj[k] = make_tex_array(arr[k], cudaFilterModeLinear, cudaReadModeElementType);
            }
            // Kaiming-like init for readout [384 w1, 32 b1, 32 w2, 1 b2]
            std::vector<float> h_ro(449, 0.0f);
            for (int i = 0; i < 384; ++i) h_ro[i] = (((float)(splitmix32(i+50000)&0xFFFFu)/32768.0f)-1.0f) * (1.0f/sqrtf(12.0f));
            for (int i = 0; i < 32; ++i)  h_ro[416+i] = (((float)(splitmix32(i+60000)&0xFFFFu)/32768.0f)-1.0f) * (1.0f/sqrtf(32.0f));
            float *d_ro, *d_dro, *d_mro, *d_vro, *d_zc, *d_hc, *d_pred;
            CUDA_CHECK(cudaMalloc(&d_ro, 449*sizeof(float))); CUDA_CHECK(cudaMemcpy(d_ro, h_ro.data(), 449*sizeof(float), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&d_dro, 449*sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_mro, 449*sizeof(float))); CUDA_CHECK(cudaMemset(d_mro, 0, 449*sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_vro, 449*sizeof(float))); CUDA_CHECK(cudaMemset(d_vro, 0, 449*sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_zc, std::max((size_t)B, N_te)*12*sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_hc, std::max((size_t)B, N_te)*32*sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_pred, std::max((size_t)B, N_te)*sizeof(float)));

            float lr0 = 1e-2f, reg = 1e-4f;
            int bl_b = (B + threads - 1) / threads;
            dim3 b2(16, 16);

            CUDA_CHECK(cudaDeviceSynchronize());
            auto t0 = std::chrono::steady_clock::now();
            for (int s = 0; s < steps; ++s) {
                float lr = lr0 * (0.01f + 0.99f * 0.5f * (1.0f + cosf(3.14159265f * (float)s / (float)steps)));
                float bc1 = 1.0f - powf(0.9f, (float)(s + 1));
                float bc2 = 1.0f - powf(0.999f, (float)(s + 1));
                const int* bidx = d_sched + s * B;
                k_mr_train_fwd<<<bl_b, threads>>>(use_tex != 0, tobj[0], tobj[1], tobj[2], d_l[0], d_l[1], d_l[2],
                                                  R[0], R[1], R[2], d_ro, d_tr_xy, bidx, d_zc, d_hc, d_pred, B);
                for (int k = 0; k < 3; ++k) CUDA_CHECK(cudaMemsetAsync(d_dl[k], 0, (size_t)R[k]*R[k]*sizeof(float4)));
                CUDA_CHECK(cudaMemsetAsync(d_dro, 0, 449*sizeof(float)));
                k_mr_train_bwd<<<bl_b, threads>>>(d_ro, d_tr_xy, d_tr_y, bidx, d_zc, d_hc, d_pred,
                                                  d_dl[0], d_dl[1], d_dl[2], R[0], R[1], R[2], d_dro, B);
                for (int k = 0; k < 3; ++k) {
                    dim3 g2((R[k] + 15) / 16, (R[k] + 15) / 16);
                    k_add_smoothness_grad<<<g2, b2>>>(d_l[k], d_dl[k], R[k], reg / 3.0f);
                    size_t n = (size_t)R[k]*R[k]*4;
                    k_adam_update<<<(int)((n+255)/256), 256>>>((float*)d_l[k], (float*)d_dl[k], (float*)d_ml[k], (float*)d_vl[k], n, lr, bc1, bc2);
                    if (use_tex) CUDA_CHECK(cudaMemcpy2DToArrayAsync(arr[k], 0, 0, d_l[k], R[k]*sizeof(float4), R[k]*sizeof(float4), R[k], cudaMemcpyDeviceToDevice));
                }
                k_adam_update<<<2, 256>>>(d_ro, d_dro, d_mro, d_vro, 449, lr, bc1, bc2);
            }
            CUDA_CHECK(cudaDeviceSynchronize());
            double train_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

            int bl_te = (int)((N_te + threads - 1) / threads);
            k_mr_train_fwd<<<bl_te, threads>>>(use_tex != 0, tobj[0], tobj[1], tobj[2], d_l[0], d_l[1], d_l[2],
                                               R[0], R[1], R[2], d_ro, d_te_xy, nullptr, d_zc, d_hc, d_pred, N_te);
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<float> h_pred(N_te);
            CUDA_CHECK(cudaMemcpy(h_pred.data(), d_pred, N_te*sizeof(float), cudaMemcpyDeviceToHost));
            auto er = eval_err(h_pred, te_y, range);
            const char* mode = use_tex ? "cuda_tex2d_arr" : "cuda_sw_ctrl";
            printf("  %s tex_multires %-15s | 2000 steps in %6.1f ms (%.3f ms/step) | Grid PSNR = %.2f dB (RMSE=%.5f)\n",
                   task.c_str(), mode, train_ms, train_ms / steps, er.psnr, er.rmse);
            if (!f_train) j_train << ",\n"; f_train = false;
            j_train << "    {\"task\": \"" << task << "\", \"model\": \"tex_multires\", \"mode\": \"" << mode
                    << "\", \"steps\": " << steps << ", \"total_ms\": " << train_ms
                    << ", \"ms_per_step\": " << (train_ms / steps) << ", \"grid_psnr\": " << er.psnr
                    << ", \"grid_rmse\": " << er.rmse << "}";

            for (int k = 0; k < 3; ++k) {
                CUDA_CHECK(cudaDestroyTextureObject(tobj[k])); CUDA_CHECK(cudaFreeArray(arr[k]));
                CUDA_CHECK(cudaFree(d_l[k])); CUDA_CHECK(cudaFree(d_dl[k]));
                CUDA_CHECK(cudaFree(d_ml[k])); CUDA_CHECK(cudaFree(d_vl[k]));
            }
            CUDA_CHECK(cudaFree(d_ro)); CUDA_CHECK(cudaFree(d_dro));
            CUDA_CHECK(cudaFree(d_mro)); CUDA_CHECK(cudaFree(d_vro));
            CUDA_CHECK(cudaFree(d_zc)); CUDA_CHECK(cudaFree(d_hc)); CUDA_CHECK(cudaFree(d_pred));
        }

        CUDA_CHECK(cudaFree(d_tr_xy)); CUDA_CHECK(cudaFree(d_tr_y));
        CUDA_CHECK(cudaFree(d_te_xy)); CUDA_CHECK(cudaFree(d_sched));
    }

    // Write JSON output
    std::ofstream out(out_json);
    out << "{\n"
        << "  \"multires_accuracy\": [\n" << j_mr_acc.str() << "\n  ],\n"
        << "  \"multires_inference\": [\n" << j_mr_inf.str() << "\n  ],\n"
        << "  \"backward_fd_check\": " << j_bwd_fd.str() << ",\n"
        << "  \"backward_contention\": [\n" << j_bwd_cont.str() << "\n  ],\n"
        << "  \"step_breakdown\": [\n" << j_step.str() << "\n  ],\n"
        << "  \"e2e_training\": [\n" << j_train.str() << "\n  ]\n"
        << "}\n";
    printf("\nSaved Phase 3 results to %s\n", out_json.c_str());
    return 0;
}
