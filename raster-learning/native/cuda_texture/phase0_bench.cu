// Phase 0 CUDA Microbenchmark: Hardware Performance Envelope
// Benchmarks:
//   1. 2D Point fetch: global load, __ldg, tex2D(cudaArray), tex2D(Pitch2D)
//   2. 2D Bilinear: software FP32 vs tex2D(cudaArray) across sizes (64^2..4096^2),
//      channels (1, 2, 4, 16), queries (2^10..2^22), coherent vs random,
//      and formats (FP32, UNORM16, UNORM8).
//   3. 3D Trilinear: software FP32 vs tex3D(cudaArray) across 32^3..256^3.
//   4. Dense 2D Affine Triangular Mesh: analytic regular-grid software barycentric
//      and general indexed triangle-buffer barycentric (to compare vs OpenGL raster).
//   5. Staging / refresh costs: D2D cudaMemcpy2DToArrayAsync & texture object lifecycle.
//   6. Numerical accuracy vs FP64 exact reference (smooth & high-gradient fields).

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
            fprintf(stderr, "CUDA error %s:%d: %s (%d)\n", __FILE__, __LINE__,  \
                    cudaGetErrorString(err__), (int)err__);                     \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

// ---------------------------------------------------------------------------
// Utility: Timing & Statistics
// ---------------------------------------------------------------------------

struct Stats {
    double median_ms;
    double p95_ms;
    double min_ms;
    double mean_ms;
    double std_ms;
    double wall_median_ms;
    double wall_p95_ms;
};

static double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = p * (v.size() - 1);
    size_t lo = (size_t)std::floor(idx);
    size_t hi = (size_t)std::ceil(idx);
    double frac = idx - lo;
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

template <typename Fn>
static Stats benchmark_gpu(Fn&& launch, int warmup = 6, int trials = 30) {
    cudaEvent_t ev_start, ev_stop;
    CUDA_CHECK(cudaEventCreate(&ev_start));
    CUDA_CHECK(cudaEventCreate(&ev_stop));

    for (int i = 0; i < warmup; ++i) {
        launch();
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<double> gpu_ms(trials);
    std::vector<double> wall_ms(trials);

    for (int i = 0; i < trials; ++i) {
        auto t0 = std::chrono::steady_clock::now();
        CUDA_CHECK(cudaEventRecord(ev_start));
        launch();
        CUDA_CHECK(cudaEventRecord(ev_stop));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));
        auto t1 = std::chrono::steady_clock::now();

        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
        gpu_ms[i] = (double)ms;
        wall_ms[i] = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    CUDA_CHECK(cudaEventDestroy(ev_start));
    CUDA_CHECK(cudaEventDestroy(ev_stop));

    double mean = std::accumulate(gpu_ms.begin(), gpu_ms.end(), 0.0) / trials;
    double var = 0.0;
    for (double x : gpu_ms) var += (x - mean) * (x - mean);
    double sd = std::sqrt(var / std::max(1, trials - 1));

    Stats s;
    s.median_ms = percentile(gpu_ms, 0.50);
    s.p95_ms = percentile(gpu_ms, 0.95);
    s.min_ms = *std::min_element(gpu_ms.begin(), gpu_ms.end());
    s.mean_ms = mean;
    s.std_ms = sd;
    s.wall_median_ms = percentile(wall_ms, 0.50);
    s.wall_p95_ms = percentile(wall_ms, 0.95);
    return s;
}

// ---------------------------------------------------------------------------
// Deterministic Query Generation
// ---------------------------------------------------------------------------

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

static inline uint32_t compact1by2(uint32_t x) {
    x &= 0x09249249u;
    x = (x ^ (x >> 2)) & 0x030c30c3u;
    x = (x ^ (x >> 4)) & 0x0300f00fu;
    x = (x ^ (x >> 8)) & 0xff0000ffu;
    x = (x ^ (x >> 16)) & 0x000003ffu;
    return x;
}

static void generate_queries_2d(std::vector<float2>& q, size_t n, bool random_pattern, uint32_t seed) {
    q.resize(n);
    if (random_pattern) {
        for (size_t i = 0; i < n; ++i) {
            uint32_t h1 = splitmix32((uint32_t)i * 2u + seed);
            uint32_t h2 = splitmix32((uint32_t)i * 2u + 1u + seed);
            // Map to [0, 1] with non-grid-aligned fractions
            float u = (float)(h1 & 0x00FFFFFFu) / 16777215.0f;
            float v = (float)(h2 & 0x00FFFFFFu) / 16777215.0f;
            q[i] = make_float2(u, v);
        }
    } else {
        // Coherent 2D Morton Z-order walk over [0, 1]^2 (power-of-two friendly)
        size_t side = (size_t)std::ceil(std::sqrt((double)n));
        // Round side up to next power of 2 for clean Morton decoding
        uint32_t p2 = 1;
        while (p2 < side) p2 <<= 1;
        float inv = (p2 > 1) ? (1.0f / (float)(p2 - 1)) : 0.0f;
        for (size_t i = 0; i < n; ++i) {
            uint32_t mx = compact1by1((uint32_t)i);
            uint32_t my = compact1by1((uint32_t)i >> 1);
            // Add tiny deterministic jitter within half a step so queries exercise non-integer fractions
            float u = std::min(1.0f, std::max(0.0f, ((float)mx + 0.37f) * inv));
            float v = std::min(1.0f, std::max(0.0f, ((float)my + 0.61f) * inv));
            q[i] = make_float2(u, v);
        }
    }
}

static void generate_queries_3d(std::vector<float4>& q, size_t n, bool random_pattern, uint32_t seed) {
    q.resize(n);
    if (random_pattern) {
        for (size_t i = 0; i < n; ++i) {
            uint32_t h1 = splitmix32((uint32_t)i * 3u + seed);
            uint32_t h2 = splitmix32((uint32_t)i * 3u + 1u + seed);
            uint32_t h3 = splitmix32((uint32_t)i * 3u + 2u + seed);
            q[i] = make_float4(
                (float)(h1 & 0x00FFFFFFu) / 16777215.0f,
                (float)(h2 & 0x00FFFFFFu) / 16777215.0f,
                (float)(h3 & 0x00FFFFFFu) / 16777215.0f,
                0.0f);
        }
    } else {
        // Coherent 3D Morton Z-order walk over [0, 1]^3
        uint32_t side = (uint32_t)std::ceil(std::cbrt((double)n));
        uint32_t p2 = 1;
        while (p2 < side) p2 <<= 1;
        float inv = (p2 > 1) ? (1.0f / (float)(p2 - 1)) : 0.0f;
        for (size_t i = 0; i < n; ++i) {
            uint32_t mx = compact1by2((uint32_t)i);
            uint32_t my = compact1by2((uint32_t)i >> 1);
            uint32_t mz = compact1by2((uint32_t)i >> 2);
            q[i] = make_float4(
                std::min(1.0f, ((float)mx + 0.37f) * inv),
                std::min(1.0f, ((float)my + 0.61f) * inv),
                std::min(1.0f, ((float)mz + 0.23f) * inv),
                0.0f);
        }
    }
}

// ---------------------------------------------------------------------------
// Helper math ops on float / float2 / float4
// ---------------------------------------------------------------------------

__device__ __forceinline__ float lerp_val(float a, float b, float t) {
    return fmaf(t, b - a, a);
}
__device__ __forceinline__ float2 lerp_val(float2 a, float2 b, float t) {
    return make_float2(fmaf(t, b.x - a.x, a.x), fmaf(t, b.y - a.y, a.y));
}
__device__ __forceinline__ float4 lerp_val(float4 a, float4 b, float t) {
    return make_float4(
        fmaf(t, b.x - a.x, a.x),
        fmaf(t, b.y - a.y, a.y),
        fmaf(t, b.z - a.z, a.z),
        fmaf(t, b.w - a.w, a.w));
}

// ---------------------------------------------------------------------------
// 1. 2D Point Fetch Kernels
// ---------------------------------------------------------------------------

template <typename T>
__global__ void k_sw_point_global_2d(const T* __restrict__ tex,
                                     const float2* __restrict__ coords,
                                     T* __restrict__ out,
                                     int W, int H, size_t N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float2 uv = coords[idx];
    float x = fminf(fmaxf(uv.x * (float)(W - 1), 0.0f), (float)(W - 1));
    float y = fminf(fmaxf(uv.y * (float)(H - 1), 0.0f), (float)(H - 1));
    int ix = min(W - 1, max(0, (int)floorf(x + 0.5f)));
    int iy = min(H - 1, max(0, (int)floorf(y + 0.5f)));
    out[idx] = tex[(size_t)iy * W + ix];
}

template <typename T>
__global__ void k_sw_point_ldg_2d(const T* __restrict__ tex,
                                  const float2* __restrict__ coords,
                                  T* __restrict__ out,
                                  int W, int H, size_t N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float2 uv = coords[idx];
    float x = fminf(fmaxf(uv.x * (float)(W - 1), 0.0f), (float)(W - 1));
    float y = fminf(fmaxf(uv.y * (float)(H - 1), 0.0f), (float)(H - 1));
    int ix = min(W - 1, max(0, (int)floorf(x + 0.5f)));
    int iy = min(H - 1, max(0, (int)floorf(y + 0.5f)));
    out[idx] = __ldg(&tex[(size_t)iy * W + ix]);
}

template <typename T>
__global__ void k_tex2d_point(cudaTextureObject_t texObj,
                              const float2* __restrict__ coords,
                              T* __restrict__ out,
                              int W, int H, size_t N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float2 uv = coords[idx];
    float u_tex = fmaf(uv.x, (float)(W - 1), 0.5f);
    float v_tex = fmaf(uv.y, (float)(H - 1), 0.5f);
    out[idx] = tex2D<T>(texObj, u_tex, v_tex);
}

// ---------------------------------------------------------------------------
// 2. 2D Bilinear Kernels (C = 1, 2, 4, and 16)
// ---------------------------------------------------------------------------

template <typename T>
__global__ void k_sw_bilinear_2d(const T* __restrict__ tex,
                                 const float2* __restrict__ coords,
                                 T* __restrict__ out,
                                 int W, int H, size_t N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float2 uv = coords[idx];
    float x = fminf(fmaxf(uv.x * (float)(W - 1), 0.0f), (float)(W - 1));
    float y = fminf(fmaxf(uv.y * (float)(H - 1), 0.0f), (float)(H - 1));
    int x0 = (int)floorf(x);
    int y0 = (int)floorf(y);
    int x1 = min(x0 + 1, W - 1);
    int y1 = min(y0 + 1, H - 1);
    float fx = x - (float)x0;
    float fy = y - (float)y0;

    size_t row0 = (size_t)y0 * W;
    size_t row1 = (size_t)y1 * W;
    T t00 = __ldg(&tex[row0 + x0]);
    T t10 = __ldg(&tex[row0 + x1]);
    T t01 = __ldg(&tex[row1 + x0]);
    T t11 = __ldg(&tex[row1 + x1]);

    T top = lerp_val(t00, t10, fx);
    T bot = lerp_val(t01, t11, fx);
    out[idx] = lerp_val(top, bot, fy);
}

template <typename T>
__global__ void k_tex2d_bilinear(cudaTextureObject_t texObj,
                                 const float2* __restrict__ coords,
                                 T* __restrict__ out,
                                 int W, int H, size_t N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float2 uv = coords[idx];
    float u_tex = fmaf(uv.x, (float)(W - 1), 0.5f);
    float v_tex = fmaf(uv.y, (float)(H - 1), 0.5f);
    out[idx] = tex2D<T>(texObj, u_tex, v_tex);
}

// 16-channel: 4 contiguous float4 per texel (AoS layout [H, W, 4] of float4)
struct Float16 {
    float4 c0, c1, c2, c3;
};

__global__ void k_sw_bilinear_2d_c16(const float4* __restrict__ tex,
                                     const float2* __restrict__ coords,
                                     float4* __restrict__ out,
                                     int W, int H, size_t N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float2 uv = coords[idx];
    float x = fminf(fmaxf(uv.x * (float)(W - 1), 0.0f), (float)(W - 1));
    float y = fminf(fmaxf(uv.y * (float)(H - 1), 0.0f), (float)(H - 1));
    int x0 = (int)floorf(x);
    int y0 = (int)floorf(y);
    int x1 = min(x0 + 1, W - 1);
    int y1 = min(y0 + 1, H - 1);
    float fx = x - (float)x0;
    float fy = y - (float)y0;

    size_t b00 = ((size_t)y0 * W + x0) * 4;
    size_t b10 = ((size_t)y0 * W + x1) * 4;
    size_t b01 = ((size_t)y1 * W + x0) * 4;
    size_t b11 = ((size_t)y1 * W + x1) * 4;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float4 t00 = __ldg(&tex[b00 + k]);
        float4 t10 = __ldg(&tex[b10 + k]);
        float4 t01 = __ldg(&tex[b01 + k]);
        float4 t11 = __ldg(&tex[b11 + k]);
        float4 top = lerp_val(t00, t10, fx);
        float4 bot = lerp_val(t01, t11, fx);
        out[idx * 4 + k] = lerp_val(top, bot, fy);
    }
}

__global__ void k_tex2d_layered_bilinear_c16(cudaTextureObject_t texLayered,
                                             const float2* __restrict__ coords,
                                             float4* __restrict__ out,
                                             int W, int H, size_t N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float2 uv = coords[idx];
    float u_tex = fmaf(uv.x, (float)(W - 1), 0.5f);
    float v_tex = fmaf(uv.y, (float)(H - 1), 0.5f);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        out[idx * 4 + k] = tex2DLayered<float4>(texLayered, u_tex, v_tex, k);
    }
}

// ---------------------------------------------------------------------------
// 3. 3D Trilinear Kernels (float4)
// ---------------------------------------------------------------------------

__global__ void k_sw_trilinear_3d(const float4* __restrict__ tex,
                                  const float4* __restrict__ coords,
                                  float4* __restrict__ out,
                                  int D, size_t N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float4 uvw = coords[idx];
    float Dm1 = (float)(D - 1);
    float x = fminf(fmaxf(uvw.x * Dm1, 0.0f), Dm1);
    float y = fminf(fmaxf(uvw.y * Dm1, 0.0f), Dm1);
    float z = fminf(fmaxf(uvw.z * Dm1, 0.0f), Dm1);

    int x0 = (int)floorf(x);
    int y0 = (int)floorf(y);
    int z0 = (int)floorf(z);
    int x1 = min(x0 + 1, D - 1);
    int y1 = min(y0 + 1, D - 1);
    int z1 = min(z0 + 1, D - 1);
    float fx = x - (float)x0;
    float fy = y - (float)y0;
    float fz = z - (float)z0;

    size_t stride_z = (size_t)D * D;
    size_t o00 = (size_t)z0 * stride_z + (size_t)y0 * D;
    size_t o01 = (size_t)z0 * stride_z + (size_t)y1 * D;
    size_t o10 = (size_t)z1 * stride_z + (size_t)y0 * D;
    size_t o11 = (size_t)z1 * stride_z + (size_t)y1 * D;

    float4 c000 = __ldg(&tex[o00 + x0]);
    float4 c100 = __ldg(&tex[o00 + x1]);
    float4 c010 = __ldg(&tex[o01 + x0]);
    float4 c110 = __ldg(&tex[o01 + x1]);
    float4 c001 = __ldg(&tex[o10 + x0]);
    float4 c101 = __ldg(&tex[o10 + x1]);
    float4 c011 = __ldg(&tex[o11 + x0]);
    float4 c111 = __ldg(&tex[o11 + x1]);

    float4 c00 = lerp_val(c000, c100, fx);
    float4 c10 = lerp_val(c010, c110, fx);
    float4 c01 = lerp_val(c001, c101, fx);
    float4 c11 = lerp_val(c011, c111, fx);

    float4 c0 = lerp_val(c00, c10, fy);
    float4 c1 = lerp_val(c01, c11, fy);
    out[idx] = lerp_val(c0, c1, fz);
}

__global__ void k_tex3d_trilinear(cudaTextureObject_t texObj,
                                  const float4* __restrict__ coords,
                                  float4* __restrict__ out,
                                  int D, size_t N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float4 uvw = coords[idx];
    float Dm1 = (float)(D - 1);
    float u_tex = fmaf(uvw.x, Dm1, 0.5f);
    float v_tex = fmaf(uvw.y, Dm1, 0.5f);
    float w_tex = fmaf(uvw.z, Dm1, 0.5f);
    out[idx] = tex3D<float4>(texObj, u_tex, v_tex, w_tex);
}

// ---------------------------------------------------------------------------
// 4. Dense 2D Affine Triangular Mesh (CUDA Software Barycentric)
// ---------------------------------------------------------------------------
// Evaluates an M x M quad grid split along diagonal (0,0)-(1,1) into 2*M*M
// triangles onto an R x R pixel grid with pixel centers at (px+0.5)/R.
// Matches the OpenGL orthographic rasterizer with noperspective interpolation.

__global__ void k_sw_barycentric_regular(const float4* __restrict__ verts,
                                         float4* __restrict__ out,
                                         int M, int R) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= R || py >= R) return;

    float u = ((float)px + 0.5f) / (float)R;
    float v = ((float)py + 0.5f) / (float)R;
    float gx = u * (float)M;
    float gy = v * (float)M;
    int cx = min(M - 1, (int)floorf(gx));
    int cy = min(M - 1, (int)floorf(gy));
    float fx = gx - (float)cx;
    float fy = gy - (float)cy;

    int stride = M + 1;
    int v00 = cy * stride + cx;
    int v10 = v00 + 1;
    int v01 = v00 + stride;
    int v11 = v01 + 1;

    float4 a, b, c;
    float l0, l1, l2;
    if (fx >= fy) {
        // Lower-right triangle: (0,0), (1,0), (1,1)
        a = __ldg(&verts[v00]);
        b = __ldg(&verts[v10]);
        c = __ldg(&verts[v11]);
        l0 = 1.0f - fx;
        l1 = fx - fy;
        l2 = fy;
    } else {
        // Upper-left triangle: (0,0), (1,1), (0,1)
        a = __ldg(&verts[v00]);
        b = __ldg(&verts[v11]);
        c = __ldg(&verts[v01]);
        l0 = 1.0f - fy;
        l1 = fx;
        l2 = fy - fx;
    }

    out[(size_t)py * R + px] = make_float4(
        l0 * a.x + l1 * b.x + l2 * c.x,
        l0 * a.y + l1 * b.y + l2 * c.y,
        l0 * a.z + l1 * b.z + l2 * c.z,
        l0 * a.w + l1 * b.w + l2 * c.w);
}

// General unstructured mesh evaluation given a precomputed triangle-ID buffer:
// reads tri_id, fetches 3 vertex positions + 3 vertex attributes, computes barycentrics.
__global__ void k_sw_barycentric_indexed(const float2* __restrict__ vert_pos,
                                         const float4* __restrict__ vert_attr,
                                         const int4* __restrict__ tri_indices,
                                         const int* __restrict__ tri_id_buf,
                                         float4* __restrict__ out,
                                         int R) {
    int px = blockIdx.x * blockDim.x + threadIdx.x;
    int py = blockIdx.y * blockDim.y + threadIdx.y;
    if (px >= R || py >= R) return;
    size_t idx = (size_t)py * R + px;
    int tid = __ldg(&tri_id_buf[idx]);
    int4 t = __ldg(&tri_indices[tid]);

    float2 p0 = __ldg(&vert_pos[t.x]);
    float2 p1 = __ldg(&vert_pos[t.y]);
    float2 p2 = __ldg(&vert_pos[t.z]);

    float ux = ((float)px + 0.5f) / (float)R;
    float uy = ((float)py + 0.5f) / (float)R;

    float v0x = p1.x - p0.x, v0y = p1.y - p0.y;
    float v1x = p2.x - p0.x, v1y = p2.y - p0.y;
    float v2x = ux - p0.x,   v2y = uy - p0.y;

    float inv_denom = 1.0f / (v0x * v1y - v1x * v0y);
    float l1 = (v2x * v1y - v1x * v2y) * inv_denom;
    float l2 = (v0x * v2y - v2x * v0y) * inv_denom;
    float l0 = 1.0f - l1 - l2;

    float4 a = __ldg(&vert_attr[t.x]);
    float4 b = __ldg(&vert_attr[t.y]);
    float4 c = __ldg(&vert_attr[t.z]);

    out[idx] = make_float4(
        l0 * a.x + l1 * b.x + l2 * c.x,
        l0 * a.y + l1 * b.y + l2 * c.y,
        l0 * a.z + l1 * b.z + l2 * c.z,
        l0 * a.w + l1 * b.w + l2 * c.w);
}

// ---------------------------------------------------------------------------
// Reference FP64 Evaluation for Numerical Error Checks
// ---------------------------------------------------------------------------

struct ErrorMetrics {
    double max_abs;
    double rms;
};

static ErrorMetrics check_bilinear_fp64_error(const std::vector<float4>& tex,
                                              int W, int H,
                                              const std::vector<float2>& coords,
                                              const std::vector<float4>& gpu_out,
                                              size_t check_n) {
    size_t n = std::min(check_n, coords.size());
    double max_e = 0.0;
    double sum_sq = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double x = std::min((double)(W - 1), std::max(0.0, (double)coords[i].x * (W - 1)));
        double y = std::min((double)(H - 1), std::max(0.0, (double)coords[i].y * (H - 1)));
        int x0 = (int)std::floor(x);
        int y0 = (int)std::floor(y);
        int x1 = std::min(x0 + 1, W - 1);
        int y1 = std::min(y0 + 1, H - 1);
        double fx = x - x0;
        double fy = y - y0;

        float4 t00 = tex[(size_t)y0 * W + x0];
        float4 t10 = tex[(size_t)y0 * W + x1];
        float4 t01 = tex[(size_t)y1 * W + x0];
        float4 t11 = tex[(size_t)y1 * W + x1];

        double w00 = (1.0 - fx) * (1.0 - fy);
        double w10 = fx * (1.0 - fy);
        double w01 = (1.0 - fx) * fy;
        double w11 = fx * fy;

        double rx = w00 * t00.x + w10 * t10.x + w01 * t01.x + w11 * t11.x;
        double ry = w00 * t00.y + w10 * t10.y + w01 * t01.y + w11 * t11.y;
        double rz = w00 * t00.z + w10 * t10.z + w01 * t01.z + w11 * t11.z;
        double rw = w00 * t00.w + w10 * t10.w + w01 * t01.w + w11 * t11.w;

        double diffs[4] = {
            std::abs((double)gpu_out[i].x - rx),
            std::abs((double)gpu_out[i].y - ry),
            std::abs((double)gpu_out[i].z - rz),
            std::abs((double)gpu_out[i].w - rw)
        };
        for (int c = 0; c < 4; ++c) {
            max_e = std::max(max_e, diffs[c]);
            sum_sq += diffs[c] * diffs[c];
        }
    }
    return {max_e, std::sqrt(sum_sq / (double)(n * 4))};
}

static ErrorMetrics check_trilinear_fp64_error(const std::vector<float4>& tex,
                                               int D,
                                               const std::vector<float4>& coords,
                                               const std::vector<float4>& gpu_out,
                                               size_t check_n) {
    size_t n = std::min(check_n, coords.size());
    double max_e = 0.0;
    double sum_sq = 0.0;
    size_t sz = (size_t)D * D;
    for (size_t i = 0; i < n; ++i) {
        double x = std::min((double)(D - 1), std::max(0.0, (double)coords[i].x * (D - 1)));
        double y = std::min((double)(D - 1), std::max(0.0, (double)coords[i].y * (D - 1)));
        double z = std::min((double)(D - 1), std::max(0.0, (double)coords[i].z * (D - 1)));
        int x0 = (int)std::floor(x), y0 = (int)std::floor(y), z0 = (int)std::floor(z);
        int x1 = std::min(x0 + 1, D - 1), y1 = std::min(y0 + 1, D - 1), z1 = std::min(z0 + 1, D - 1);
        double fx = x - x0, fy = y - y0, fz = z - z0;

        auto get = [&](int ix, int iy, int iz) -> float4 {
            return tex[(size_t)iz * sz + (size_t)iy * D + ix];
        };
        float4 c000 = get(x0, y0, z0), c100 = get(x1, y0, z0);
        float4 c010 = get(x0, y1, z0), c110 = get(x1, y1, z0);
        float4 c001 = get(x0, y0, z1), c101 = get(x1, y0, z1);
        float4 c011 = get(x0, y1, z1), c111 = get(x1, y1, z1);

        auto tri = [&](double a000, double a100, double a010, double a110,
                       double a001, double a101, double a011, double a111) {
            double c00 = a000 * (1 - fx) + a100 * fx;
            double c10 = a010 * (1 - fx) + a110 * fx;
            double c01 = a001 * (1 - fx) + a101 * fx;
            double c11 = a011 * (1 - fx) + a111 * fx;
            double c0 = c00 * (1 - fy) + c10 * fy;
            double c1 = c01 * (1 - fy) + c11 * fy;
            return c0 * (1 - fz) + c1 * fz;
        };
        double rx = tri(c000.x, c100.x, c010.x, c110.x, c001.x, c101.x, c011.x, c111.x);
        double ry = tri(c000.y, c100.y, c010.y, c110.y, c001.y, c101.y, c011.y, c111.y);
        double rz = tri(c000.z, c100.z, c010.z, c110.z, c001.z, c101.z, c011.z, c111.z);
        double rw = tri(c000.w, c100.w, c010.w, c110.w, c001.w, c101.w, c011.w, c111.w);

        double diffs[4] = {
            std::abs((double)gpu_out[i].x - rx),
            std::abs((double)gpu_out[i].y - ry),
            std::abs((double)gpu_out[i].z - rz),
            std::abs((double)gpu_out[i].w - rw)
        };
        for (int c = 0; c < 4; ++c) {
            max_e = std::max(max_e, diffs[c]);
            sum_sq += diffs[c] * diffs[c];
        }
    }
    return {max_e, std::sqrt(sum_sq / (double)(n * 4))};
}

// ---------------------------------------------------------------------------
// Texture Creation Helpers
// ---------------------------------------------------------------------------

template <typename T>
static cudaTextureObject_t create_tex2d_array(cudaArray_t arr,
                                              cudaTextureFilterMode filter,
                                              cudaTextureReadMode readMode = cudaReadModeElementType) {
    cudaResourceDesc resDesc{};
    resDesc.resType = cudaResourceTypeArray;
    resDesc.res.array.array = arr;

    cudaTextureDesc texDesc{};
    texDesc.addressMode[0] = cudaAddressModeClamp;
    texDesc.addressMode[1] = cudaAddressModeClamp;
    texDesc.filterMode = filter;
    texDesc.readMode = readMode;
    texDesc.normalizedCoords = 0;

    cudaTextureObject_t obj = 0;
    CUDA_CHECK(cudaCreateTextureObject(&obj, &resDesc, &texDesc, nullptr));
    return obj;
}

// ---------------------------------------------------------------------------
// JSON Builder
// ---------------------------------------------------------------------------

struct JsonRecord {
    std::string section;
    std::string kernel;
    std::string pattern;
    std::string format;
    int size;
    int channels;
    size_t queries;
    int extra_param; // e.g. mesh M or output R
    Stats stats;
    double gqueries_per_s;
    double io_bw_gbps;
    double max_abs_err;
    double rms_err;
};

static void write_json(const std::string& path,
                       const cudaDeviceProp& prop,
                       int driver_ver,
                       int runtime_ver,
                       double nominal_bw_gbps,
                       bool pitch2d_linear_supported,
                       const std::vector<JsonRecord>& recs) {
    std::ofstream f(path);
    f << std::fixed << std::setprecision(6);
    f << "{\n";
    f << "  \"device\": {\n";
    f << "    \"name\": \"" << prop.name << "\",\n";
    f << "    \"compute_capability\": \"" << prop.major << "." << prop.minor << "\",\n";
    f << "    \"sm_count\": " << prop.multiProcessorCount << ",\n";
    f << "    \"l2_cache_bytes\": " << prop.l2CacheSize << ",\n";
    f << "    \"global_mem_bytes\": " << (uint64_t)prop.totalGlobalMem << ",\n";
    f << "    \"memory_bus_width_bits\": " << prop.memoryBusWidth << ",\n";
    f << "    \"nominal_bw_gbps\": " << nominal_bw_gbps << ",\n";
    f << "    \"cuda_driver_version\": " << driver_ver << ",\n";
    f << "    \"cuda_runtime_version\": " << runtime_ver << ",\n";
    f << "    \"max_texture_2d\": [" << prop.maxTexture2D[0] << ", " << prop.maxTexture2D[1] << "],\n";
    f << "    \"max_texture_3d\": [" << prop.maxTexture3D[0] << ", " << prop.maxTexture3D[1] << ", " << prop.maxTexture3D[2] << "],\n";
    f << "    \"pitch2d_linear_filter_supported\": " << (pitch2d_linear_supported ? "true" : "false") << "\n";
    f << "  },\n";
    f << "  \"records\": [\n";
    for (size_t i = 0; i < recs.size(); ++i) {
        const auto& r = recs[i];
        f << "    {"
          << "\"section\": \"" << r.section << "\", "
          << "\"kernel\": \"" << r.kernel << "\", "
          << "\"pattern\": \"" << r.pattern << "\", "
          << "\"format\": \"" << r.format << "\", "
          << "\"size\": " << r.size << ", "
          << "\"channels\": " << r.channels << ", "
          << "\"queries\": " << r.queries << ", "
          << "\"extra_param\": " << r.extra_param << ", "
          << "\"median_ms\": " << r.stats.median_ms << ", "
          << "\"p95_ms\": " << r.stats.p95_ms << ", "
          << "\"min_ms\": " << r.stats.min_ms << ", "
          << "\"std_ms\": " << r.stats.std_ms << ", "
          << "\"wall_median_ms\": " << r.stats.wall_median_ms << ", "
          << "\"gqueries_per_s\": " << r.gqueries_per_s << ", "
          << "\"io_bw_gbps\": " << r.io_bw_gbps << ", "
          << "\"max_abs_err\": " << std::scientific << r.max_abs_err << ", "
          << "\"rms_err\": " << r.rms_err << std::fixed
          << "}" << (i + 1 < recs.size() ? "," : "") << "\n";
    }
    f << "  ]\n";
    f << "}\n";
}

// ---------------------------------------------------------------------------
// Main Benchmark Driver
// ---------------------------------------------------------------------------

int main(int argc, char** argv) {
    std::string out_json = "results/phase0/cuda_phase0.json";
    if (argc > 1) out_json = argv[1];

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int driver_ver = 0, runtime_ver = 0;
    CUDA_CHECK(cudaDriverGetVersion(&driver_ver));
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime_ver));
    int mem_clock_khz = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, 0));
    double nominal_bw_gbps = 2.0 * (double)mem_clock_khz * 1e3 * ((double)prop.memoryBusWidth / 8.0) / 1e9;

    printf("=== Phase 0 CUDA Hardware Envelope ===\n");
    printf("GPU: %s (sm_%d%d), SMs=%d, L2=%.1f MB, VRAM=%.2f GB, Nominal BW=%.1f GB/s\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           prop.l2CacheSize / (1024.0 * 1024.0),
           prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
           nominal_bw_gbps);
    printf("CUDA Driver=%d, Runtime=%d, MaxTex2D=%dx%d, MaxTex3D=%dx%dx%d\n",
           driver_ver, runtime_ver,
           prop.maxTexture2D[0], prop.maxTexture2D[1],
           prop.maxTexture3D[0], prop.maxTexture3D[1], prop.maxTexture3D[2]);

    // Test whether Pitch2D supports linear filtering on this GPU/CUDA runtime
    bool pitch2d_linear_supported = false;
    {
        void* d_pitch = nullptr;
        size_t pitch = 0;
        CUDA_CHECK(cudaMallocPitch(&d_pitch, &pitch, 64 * sizeof(float4), 64));
        cudaResourceDesc rd{};
        rd.resType = cudaResourceTypePitch2D;
        rd.res.pitch2D.devPtr = d_pitch;
        rd.res.pitch2D.desc = cudaCreateChannelDesc<float4>();
        rd.res.pitch2D.width = 64;
        rd.res.pitch2D.height = 64;
        rd.res.pitch2D.pitchInBytes = pitch;
        cudaTextureDesc td{};
        td.addressMode[0] = cudaAddressModeClamp;
        td.addressMode[1] = cudaAddressModeClamp;
        td.filterMode = cudaFilterModeLinear;
        td.readMode = cudaReadModeElementType;
        td.normalizedCoords = 0;
        cudaTextureObject_t test_obj = 0;
        cudaError_t e = cudaCreateTextureObject(&test_obj, &rd, &td, nullptr);
        if (e == cudaSuccess) {
            pitch2d_linear_supported = true;
            cudaDestroyTextureObject(test_obj);
        } else {
            cudaGetLastError(); // clear
        }
        cudaFree(d_pitch);
    }
    printf("Pitch2D linear filtering supported: %s\n\n", pitch2d_linear_supported ? "YES" : "NO");

    std::vector<JsonRecord> recs;
    const int threads = 256;

    // -----------------------------------------------------------------------
    // PART A: Numerical Accuracy Check (Smooth field + Random high-gradient)
    // -----------------------------------------------------------------------
    printf("--- [A] Numerical Accuracy vs FP64 Exact Reference (256x256, 65536 random queries) ---\n");
    {
        const int W = 256, H = 256;
        const size_t N = 65536;
        std::vector<float2> h_coords;
        generate_queries_2d(h_coords, N, true, 42);
        float2* d_coords = nullptr;
        CUDA_CHECK(cudaMalloc(&d_coords, N * sizeof(float2)));
        CUDA_CHECK(cudaMemcpy(d_coords, h_coords.data(), N * sizeof(float2), cudaMemcpyHostToDevice));

        float4* d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float4)));
        std::vector<float4> h_out(N);

        for (int field_type = 0; field_type < 2; ++field_type) {
            std::string fname = (field_type == 0) ? "smooth_sin" : "random_unit";
            std::vector<float4> h_tex(W * H);
            std::vector<ushort4> h_u16(W * H);
            std::vector<uchar4> h_u8(W * H);
            for (int y = 0; y < H; ++y) {
                for (int x = 0; x < W; ++x) {
                    float4 v;
                    if (field_type == 0) {
                        float fx = (float)x / (W - 1);
                        float fy = (float)y / (H - 1);
                        v.x = 0.5f + 0.45f * sinf(6.2831853f * fx) * cosf(6.2831853f * fy);
                        v.y = 0.5f + 0.45f * cosf(12.5663706f * fx + 6.2831853f * fy);
                        v.z = 0.5f + 0.45f * sinf(18.8495559f * fy);
                        v.w = 0.5f + 0.45f * (fx * fy * 2.0f - 1.0f);
                    } else {
                        uint32_t base = ((uint32_t)y * W + x) * 4u + 1337u;
                        v.x = (float)(splitmix32(base + 0) & 0xFFFFu) / 65535.0f;
                        v.y = (float)(splitmix32(base + 1) & 0xFFFFu) / 65535.0f;
                        v.z = (float)(splitmix32(base + 2) & 0xFFFFu) / 65535.0f;
                        v.w = (float)(splitmix32(base + 3) & 0xFFFFu) / 65535.0f;
                    }
                    h_tex[y * W + x] = v;
                    h_u16[y * W + x] = make_ushort4(
                        (unsigned short)std::lround(v.x * 65535.0f),
                        (unsigned short)std::lround(v.y * 65535.0f),
                        (unsigned short)std::lround(v.z * 65535.0f),
                        (unsigned short)std::lround(v.w * 65535.0f));
                    h_u8[y * W + x] = make_uchar4(
                        (unsigned char)std::lround(v.x * 255.0f),
                        (unsigned char)std::lround(v.y * 255.0f),
                        (unsigned char)std::lround(v.z * 255.0f),
                        (unsigned char)std::lround(v.w * 255.0f));
                }
            }

            float4* d_tex = nullptr;
            CUDA_CHECK(cudaMalloc(&d_tex, W * H * sizeof(float4)));
            CUDA_CHECK(cudaMemcpy(d_tex, h_tex.data(), W * H * sizeof(float4), cudaMemcpyHostToDevice));

            cudaChannelFormatDesc desc_f4 = cudaCreateChannelDesc<float4>();
            cudaChannelFormatDesc desc_u16 = cudaCreateChannelDesc<ushort4>();
            cudaChannelFormatDesc desc_u8 = cudaCreateChannelDesc<uchar4>();
            cudaArray_t arr_f4, arr_u16, arr_u8;
            CUDA_CHECK(cudaMallocArray(&arr_f4, &desc_f4, W, H));
            CUDA_CHECK(cudaMallocArray(&arr_u16, &desc_u16, W, H));
            CUDA_CHECK(cudaMallocArray(&arr_u8, &desc_u8, W, H));
            CUDA_CHECK(cudaMemcpy2DToArray(arr_f4, 0, 0, h_tex.data(), W * sizeof(float4), W * sizeof(float4), H, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy2DToArray(arr_u16, 0, 0, h_u16.data(), W * sizeof(ushort4), W * sizeof(ushort4), H, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy2DToArray(arr_u8, 0, 0, h_u8.data(), W * sizeof(uchar4), W * sizeof(uchar4), H, cudaMemcpyHostToDevice));

            auto t_f4 = create_tex2d_array<float4>(arr_f4, cudaFilterModeLinear, cudaReadModeElementType);
            auto t_u16 = create_tex2d_array<float4>(arr_u16, cudaFilterModeLinear, cudaReadModeNormalizedFloat);
            auto t_u8 = create_tex2d_array<float4>(arr_u8, cudaFilterModeLinear, cudaReadModeNormalizedFloat);

            int blocks = (int)((N + threads - 1) / threads);
            auto eval_and_print = [&](const char* label, auto fn) {
                fn();
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N * sizeof(float4), cudaMemcpyDeviceToHost));
                ErrorMetrics em = check_bilinear_fp64_error(h_tex, W, H, h_coords, h_out, N);
                printf("  %-12s %-24s max_abs=%.3e  rms=%.3e\n", fname.c_str(), label, em.max_abs, em.rms);
                recs.push_back({"accuracy_2d", label, fname, label, W, 4, N, 0, {}, 0.0, 0.0, em.max_abs, em.rms});
            };

            eval_and_print("sw_bilinear_fp32", [&]() { k_sw_bilinear_2d<float4><<<blocks, threads>>>(d_tex, d_coords, d_out, W, H, N); });
            eval_and_print("tex2d_bilinear_fp32", [&]() { k_tex2d_bilinear<float4><<<blocks, threads>>>(t_f4, d_coords, d_out, W, H, N); });
            eval_and_print("tex2d_bilinear_unorm16", [&]() { k_tex2d_bilinear<float4><<<blocks, threads>>>(t_u16, d_coords, d_out, W, H, N); });
            eval_and_print("tex2d_bilinear_unorm8", [&]() { k_tex2d_bilinear<float4><<<blocks, threads>>>(t_u8, d_coords, d_out, W, H, N); });

            CUDA_CHECK(cudaDestroyTextureObject(t_f4));
            CUDA_CHECK(cudaDestroyTextureObject(t_u16));
            CUDA_CHECK(cudaDestroyTextureObject(t_u8));
            CUDA_CHECK(cudaFreeArray(arr_f4));
            CUDA_CHECK(cudaFreeArray(arr_u16));
            CUDA_CHECK(cudaFreeArray(arr_u8));
            CUDA_CHECK(cudaFree(d_tex));
        }
        CUDA_CHECK(cudaFree(d_coords));
        CUDA_CHECK(cudaFree(d_out));
    }
    printf("\n");

    // -----------------------------------------------------------------------
    // PART B: 2D Point & Bilinear Sweep (float4: sizes 64..4096, queries 2^10..2^22)
    // -----------------------------------------------------------------------
    printf("--- [B] 2D Point & Bilinear Sweep (C=4, FP32/UNORM16/UNORM8) ---\n");
    {
        const std::vector<int> sizes = {64, 256, 1024, 4096};
        const std::vector<size_t> query_counts = {1024, 16384, 65536, 1048576, 4194304};
        const size_t max_q = query_counts.back();

        std::vector<float2> h_q_coh, h_q_rnd;
        generate_queries_2d(h_q_coh, max_q, false, 100);
        generate_queries_2d(h_q_rnd, max_q, true, 200);

        float2 *d_q_coh = nullptr, *d_q_rnd = nullptr;
        CUDA_CHECK(cudaMalloc(&d_q_coh, max_q * sizeof(float2)));
        CUDA_CHECK(cudaMalloc(&d_q_rnd, max_q * sizeof(float2)));
        CUDA_CHECK(cudaMemcpy(d_q_coh, h_q_coh.data(), max_q * sizeof(float2), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_q_rnd, h_q_rnd.data(), max_q * sizeof(float2), cudaMemcpyHostToDevice));

        float4* d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_out, max_q * sizeof(float4)));

        for (int S : sizes) {
            size_t texels = (size_t)S * S;
            std::vector<float4> h_tex(texels);
            std::vector<ushort4> h_u16(texels);
            std::vector<uchar4> h_u8(texels);
            for (size_t i = 0; i < texels; ++i) {
                float v0 = (float)(splitmix32((uint32_t)i * 4u + 0) & 0xFFFFu) / 65535.0f;
                float v1 = (float)(splitmix32((uint32_t)i * 4u + 1) & 0xFFFFu) / 65535.0f;
                float v2 = (float)(splitmix32((uint32_t)i * 4u + 2) & 0xFFFFu) / 65535.0f;
                float v3 = (float)(splitmix32((uint32_t)i * 4u + 3) & 0xFFFFu) / 65535.0f;
                h_tex[i] = make_float4(v0, v1, v2, v3);
                h_u16[i] = make_ushort4((unsigned short)(v0 * 65535.0f), (unsigned short)(v1 * 65535.0f),
                                        (unsigned short)(v2 * 65535.0f), (unsigned short)(v3 * 65535.0f));
                h_u8[i] = make_uchar4((unsigned char)(v0 * 255.0f), (unsigned char)(v1 * 255.0f),
                                      (unsigned char)(v2 * 255.0f), (unsigned char)(v3 * 255.0f));
            }

            float4* d_tex = nullptr;
            CUDA_CHECK(cudaMalloc(&d_tex, texels * sizeof(float4)));
            CUDA_CHECK(cudaMemcpy(d_tex, h_tex.data(), texels * sizeof(float4), cudaMemcpyHostToDevice));

            // Pitch2D for point fetch (and linear if supported)
            void* d_pitch = nullptr;
            size_t pitch_bytes = 0;
            CUDA_CHECK(cudaMallocPitch(&d_pitch, &pitch_bytes, S * sizeof(float4), S));
            CUDA_CHECK(cudaMemcpy2D(d_pitch, pitch_bytes, h_tex.data(), S * sizeof(float4), S * sizeof(float4), S, cudaMemcpyHostToDevice));
            cudaResourceDesc rd_pitch{};
            rd_pitch.resType = cudaResourceTypePitch2D;
            rd_pitch.res.pitch2D.devPtr = d_pitch;
            rd_pitch.res.pitch2D.desc = cudaCreateChannelDesc<float4>();
            rd_pitch.res.pitch2D.width = S;
            rd_pitch.res.pitch2D.height = S;
            rd_pitch.res.pitch2D.pitchInBytes = pitch_bytes;
            cudaTextureDesc td_pt{};
            td_pt.addressMode[0] = cudaAddressModeClamp;
            td_pt.addressMode[1] = cudaAddressModeClamp;
            td_pt.filterMode = cudaFilterModePoint;
            td_pt.readMode = cudaReadModeElementType;
            td_pt.normalizedCoords = 0;
            cudaTextureObject_t tex_pitch_pt = 0;
            CUDA_CHECK(cudaCreateTextureObject(&tex_pitch_pt, &rd_pitch, &td_pt, nullptr));

            cudaTextureObject_t tex_pitch_lin = 0;
            if (pitch2d_linear_supported) {
                cudaTextureDesc td_lin = td_pt;
                td_lin.filterMode = cudaFilterModeLinear;
                CUDA_CHECK(cudaCreateTextureObject(&tex_pitch_lin, &rd_pitch, &td_lin, nullptr));
            }

            // cudaArrays (FP32, UNORM16, UNORM8)
            auto df4 = cudaCreateChannelDesc<float4>();
            auto du16 = cudaCreateChannelDesc<ushort4>();
            auto du8 = cudaCreateChannelDesc<uchar4>();
            cudaArray_t arr_f4, arr_u16, arr_u8;
            CUDA_CHECK(cudaMallocArray(&arr_f4, &df4, S, S));
            CUDA_CHECK(cudaMallocArray(&arr_u16, &du16, S, S));
            CUDA_CHECK(cudaMallocArray(&arr_u8, &du8, S, S));
            CUDA_CHECK(cudaMemcpy2DToArray(arr_f4, 0, 0, h_tex.data(), S * sizeof(float4), S * sizeof(float4), S, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy2DToArray(arr_u16, 0, 0, h_u16.data(), S * sizeof(ushort4), S * sizeof(ushort4), S, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy2DToArray(arr_u8, 0, 0, h_u8.data(), S * sizeof(uchar4), S * sizeof(uchar4), S, cudaMemcpyHostToDevice));

            auto tex_arr_pt = create_tex2d_array<float4>(arr_f4, cudaFilterModePoint);
            auto tex_arr_lin_f4 = create_tex2d_array<float4>(arr_f4, cudaFilterModeLinear, cudaReadModeElementType);
            auto tex_arr_lin_u16 = create_tex2d_array<float4>(arr_u16, cudaFilterModeLinear, cudaReadModeNormalizedFloat);
            auto tex_arr_lin_u8 = create_tex2d_array<float4>(arr_u8, cudaFilterModeLinear, cudaReadModeNormalizedFloat);

            // Measure staging cost: D2D cudaMemcpy2DToArrayAsync from linear buffer -> cudaArray
            {
                Stats st_stage = benchmark_gpu([&]() {
                    CUDA_CHECK(cudaMemcpy2DToArrayAsync(arr_f4, 0, 0, d_tex, S * sizeof(float4),
                                                        S * sizeof(float4), S, cudaMemcpyDeviceToDevice, 0));
                });
                double bytes = (double)texels * sizeof(float4) * 2.0; // read + write
                double bw = bytes / (st_stage.median_ms * 1e-3) / 1e9;
                recs.push_back({"staging_2d", "d2d_memcpy2d_to_array", "linear_to_array", "fp32",
                                S, 4, texels, 0, st_stage, (double)texels / (st_stage.median_ms * 1e-3) / 1e9, bw, 0.0, 0.0});
                printf("  [Stage %4dx%4d float4 (%.1f MB)] D2D->cudaArray: %.4f ms (p95 %.4f ms, %.1f GB/s)\n",
                       S, S, texels * 16.0 / (1024.0 * 1024.0), st_stage.median_ms, st_stage.p95_ms, bw);
            }

            // Measure texture object create+destroy overhead once for S=1024
            if (S == 1024) {
                auto t0 = std::chrono::steady_clock::now();
                const int iters = 200;
                for (int i = 0; i < iters; ++i) {
                    auto tmp = create_tex2d_array<float4>(arr_f4, cudaFilterModeLinear);
                    CUDA_CHECK(cudaDestroyTextureObject(tmp));
                }
                auto t1 = std::chrono::steady_clock::now();
                double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
                Stats s{}; s.median_ms = us * 1e-3; s.wall_median_ms = us * 1e-3;
                recs.push_back({"staging_2d", "texobj_create_destroy", "host_api", "fp32", S, 4, 1, 0, s, 0.0, 0.0, 0.0, 0.0});
                printf("  [API Overhead] cudaCreateTextureObject + Destroy: %.2f us/call\n", us);
            }

            for (int pat = 0; pat < 2; ++pat) {
                const char* pname = (pat == 0) ? "coherent" : "random";
                float2* d_q = (pat == 0) ? d_q_coh : d_q_rnd;

                for (size_t N : query_counts) {
                    int blocks = (int)((N + threads - 1) / threads);
                    // Minimum I/O bytes per query = 8B coord read + 16B output write = 24B
                    // (excluding texture reads since cache hit rate depends on working set & pattern)
                    auto record = [&](const char* sec, const char* kname, const char* fmt, auto fn) {
                        Stats st = benchmark_gpu(fn);
                        double gq = (double)N / (st.median_ms * 1e-3) / 1e9;
                        double io_bw = (double)N * (sizeof(float2) + sizeof(float4)) / (st.median_ms * 1e-3) / 1e9;
                        recs.push_back({sec, kname, pname, fmt, S, 4, N, 0, st, gq, io_bw, 0.0, 0.0});
                        return st;
                    };

                    // Point fetches (run for 64K, 1M, 4M to keep runtime crisp)
                    if (N == 65536 || N == 1048576 || N == 4194304) {
                        record("point_2d", "sw_point_global", "fp32", [&]() { k_sw_point_global_2d<float4><<<blocks, threads>>>(d_tex, d_q, d_out, S, S, N); });
                        record("point_2d", "sw_point_ldg", "fp32", [&]() { k_sw_point_ldg_2d<float4><<<blocks, threads>>>(d_tex, d_q, d_out, S, S, N); });
                        record("point_2d", "tex2d_point_array", "fp32", [&]() { k_tex2d_point<float4><<<blocks, threads>>>(tex_arr_pt, d_q, d_out, S, S, N); });
                        record("point_2d", "tex2d_point_pitch", "fp32", [&]() { k_tex2d_point<float4><<<blocks, threads>>>(tex_pitch_pt, d_q, d_out, S, S, N); });
                    }

                    // Bilinear
                    Stats s_sw  = record("bilinear_2d", "sw_bilinear_fp32", "fp32", [&]() { k_sw_bilinear_2d<float4><<<blocks, threads>>>(d_tex, d_q, d_out, S, S, N); });
                    Stats s_t32 = record("bilinear_2d", "tex2d_bilinear_fp32", "fp32", [&]() { k_tex2d_bilinear<float4><<<blocks, threads>>>(tex_arr_lin_f4, d_q, d_out, S, S, N); });
                    Stats s_tpitch{};
                    if (pitch2d_linear_supported) {
                        s_tpitch = record("bilinear_2d", "tex2d_bilinear_pitch_fp32", "fp32", [&]() { k_tex2d_bilinear<float4><<<blocks, threads>>>(tex_pitch_lin, d_q, d_out, S, S, N); });
                    }
                    Stats s_t16 = record("bilinear_2d", "tex2d_bilinear_unorm16", "unorm16", [&]() { k_tex2d_bilinear<float4><<<blocks, threads>>>(tex_arr_lin_u16, d_q, d_out, S, S, N); });
                    Stats s_t8  = record("bilinear_2d", "tex2d_bilinear_unorm8", "unorm8", [&]() { k_tex2d_bilinear<float4><<<blocks, threads>>>(tex_arr_lin_u8, d_q, d_out, S, S, N); });

                    if (N == 1048576 || N == 4194304) {
                        double sp32 = s_sw.median_ms / s_t32.median_ms;
                        double sp_p = pitch2d_linear_supported ? (s_sw.median_ms / s_tpitch.median_ms) : 0.0;
                        double sp8  = s_sw.median_ms / s_t8.median_ms;
                        printf("  %4dx%4d %-8s N=%7zu | SW=%.3fms  ARR32=%.3fms (%.2fx)  PITCH32=%.3fms (%.2fx)  ARR16=%.3fms  ARR8=%.3fms (%.2fx)\n",
                               S, S, pname, N, s_sw.median_ms, s_t32.median_ms, sp32, s_tpitch.median_ms, sp_p, s_t16.median_ms, s_t8.median_ms, sp8);
                    }
                }
            }

            if (pitch2d_linear_supported) CUDA_CHECK(cudaDestroyTextureObject(tex_pitch_lin));
            CUDA_CHECK(cudaDestroyTextureObject(tex_pitch_pt));
            CUDA_CHECK(cudaDestroyTextureObject(tex_arr_pt));
            CUDA_CHECK(cudaDestroyTextureObject(tex_arr_lin_f4));
            CUDA_CHECK(cudaDestroyTextureObject(tex_arr_lin_u16));
            CUDA_CHECK(cudaDestroyTextureObject(tex_arr_lin_u8));
            CUDA_CHECK(cudaFreeArray(arr_f4));
            CUDA_CHECK(cudaFreeArray(arr_u16));
            CUDA_CHECK(cudaFreeArray(arr_u8));
            CUDA_CHECK(cudaFree(d_pitch));
            CUDA_CHECK(cudaFree(d_tex));
        }

        CUDA_CHECK(cudaFree(d_q_coh));
        CUDA_CHECK(cudaFree(d_q_rnd));
        CUDA_CHECK(cudaFree(d_out));
    }
    printf("\n");

    // -----------------------------------------------------------------------
    // PART C: Channel Count Sweep (C = 1, 2, 4, 16) at 1024x1024, N=1M & 4M
    // -----------------------------------------------------------------------
    printf("--- [C] Channel Count Sweep (1024x1024, C=1,2,4,16, FP32) ---\n");
    {
        const int S = 1024;
        const size_t texels = (size_t)S * S;
        const std::vector<size_t> qs = {1048576, 4194304};
        const size_t max_q = qs.back();

        std::vector<float2> h_q_coh, h_q_rnd;
        generate_queries_2d(h_q_coh, max_q, false, 300);
        generate_queries_2d(h_q_rnd, max_q, true, 400);
        float2 *d_q_coh = nullptr, *d_q_rnd = nullptr;
        CUDA_CHECK(cudaMalloc(&d_q_coh, max_q * sizeof(float2)));
        CUDA_CHECK(cudaMalloc(&d_q_rnd, max_q * sizeof(float2)));
        CUDA_CHECK(cudaMemcpy(d_q_coh, h_q_coh.data(), max_q * sizeof(float2), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_q_rnd, h_q_rnd.data(), max_q * sizeof(float2), cudaMemcpyHostToDevice));

        auto run_ch = [&](int C) {
            if (C == 1 || C == 2 || C == 4) {
                size_t elem_bytes = (size_t)C * sizeof(float);
                void* d_tex = nullptr;
                void* d_out = nullptr;
                CUDA_CHECK(cudaMalloc(&d_tex, texels * elem_bytes));
                CUDA_CHECK(cudaMalloc(&d_out, max_q * elem_bytes));
                CUDA_CHECK(cudaMemset(d_tex, 0x3f, texels * elem_bytes));

                cudaChannelFormatDesc cdesc = (C == 1) ? cudaCreateChannelDesc<float>()
                                            : (C == 2) ? cudaCreateChannelDesc<float2>()
                                                       : cudaCreateChannelDesc<float4>();
                cudaArray_t arr;
                CUDA_CHECK(cudaMallocArray(&arr, &cdesc, S, S));
                CUDA_CHECK(cudaMemcpy2DToArray(arr, 0, 0, d_tex, S * elem_bytes, S * elem_bytes, S, cudaMemcpyDeviceToDevice));
                auto tobj = create_tex2d_array<float>(arr, cudaFilterModeLinear);

                for (int pat = 0; pat < 2; ++pat) {
                    const char* pname = (pat == 0) ? "coherent" : "random";
                    float2* d_q = (pat == 0) ? d_q_coh : d_q_rnd;
                    for (size_t N : qs) {
                        int blocks = (int)((N + threads - 1) / threads);
                        Stats s_sw, s_tx;
                        if (C == 1) {
                            s_sw = benchmark_gpu([&]() { k_sw_bilinear_2d<float><<<blocks, threads>>>((float*)d_tex, d_q, (float*)d_out, S, S, N); });
                            s_tx = benchmark_gpu([&]() { k_tex2d_bilinear<float><<<blocks, threads>>>(tobj, d_q, (float*)d_out, S, S, N); });
                        } else if (C == 2) {
                            s_sw = benchmark_gpu([&]() { k_sw_bilinear_2d<float2><<<blocks, threads>>>((float2*)d_tex, d_q, (float2*)d_out, S, S, N); });
                            s_tx = benchmark_gpu([&]() { k_tex2d_bilinear<float2><<<blocks, threads>>>(tobj, d_q, (float2*)d_out, S, S, N); });
                        } else {
                            s_sw = benchmark_gpu([&]() { k_sw_bilinear_2d<float4><<<blocks, threads>>>((float4*)d_tex, d_q, (float4*)d_out, S, S, N); });
                            s_tx = benchmark_gpu([&]() { k_tex2d_bilinear<float4><<<blocks, threads>>>(tobj, d_q, (float4*)d_out, S, S, N); });
                        }
                        double io_sw = (double)N * (sizeof(float2) + elem_bytes) / (s_sw.median_ms * 1e-3) / 1e9;
                        double io_tx = (double)N * (sizeof(float2) + elem_bytes) / (s_tx.median_ms * 1e-3) / 1e9;
                        recs.push_back({"channels_2d", "sw_bilinear_fp32", pname, "fp32", S, C, N, 0, s_sw,
                                        (double)N / (s_sw.median_ms * 1e-3) / 1e9, io_sw, 0.0, 0.0});
                        recs.push_back({"channels_2d", "tex2d_bilinear_fp32", pname, "fp32", S, C, N, 0, s_tx,
                                        (double)N / (s_tx.median_ms * 1e-3) / 1e9, io_tx, 0.0, 0.0});
                        if (N == 4194304) {
                            printf("  C=%2d %-8s N=4M | SW=%.3fms (%.1f GB/s IO)  TEX=%.3fms (%.2fx)\n",
                                   C, pname, s_sw.median_ms, io_sw, s_tx.median_ms, s_sw.median_ms / s_tx.median_ms);
                        }
                    }
                }
                CUDA_CHECK(cudaDestroyTextureObject(tobj));
                CUDA_CHECK(cudaFreeArray(arr));
                CUDA_CHECK(cudaFree(d_tex));
                CUDA_CHECK(cudaFree(d_out));
            } else if (C == 16) {
                float4* d_tex = nullptr;
                float4* d_out = nullptr;
                CUDA_CHECK(cudaMalloc(&d_tex, texels * 4 * sizeof(float4)));
                CUDA_CHECK(cudaMalloc(&d_out, max_q * 4 * sizeof(float4)));
                CUDA_CHECK(cudaMemset(d_tex, 0x3f, texels * 4 * sizeof(float4)));

                cudaChannelFormatDesc cdesc = cudaCreateChannelDesc<float4>();
                cudaExtent ext = make_cudaExtent(S, S, 4);
                cudaArray_t arr_layered;
                CUDA_CHECK(cudaMalloc3DArray(&arr_layered, &cdesc, ext, cudaArrayLayered));
                cudaMemcpy3DParms cp{};
                cp.srcPtr = make_cudaPitchedPtr(d_tex, S * sizeof(float4), S, S);
                cp.dstArray = arr_layered;
                cp.extent = ext;
                cp.kind = cudaMemcpyDeviceToDevice;
                CUDA_CHECK(cudaMemcpy3D(&cp));

                cudaResourceDesc rd{};
                rd.resType = cudaResourceTypeArray;
                rd.res.array.array = arr_layered;
                cudaTextureDesc td{};
                td.addressMode[0] = cudaAddressModeClamp;
                td.addressMode[1] = cudaAddressModeClamp;
                td.filterMode = cudaFilterModeLinear;
                td.readMode = cudaReadModeElementType;
                td.normalizedCoords = 0;
                cudaTextureObject_t tobj = 0;
                CUDA_CHECK(cudaCreateTextureObject(&tobj, &rd, &td, nullptr));

                for (int pat = 0; pat < 2; ++pat) {
                    const char* pname = (pat == 0) ? "coherent" : "random";
                    float2* d_q = (pat == 0) ? d_q_coh : d_q_rnd;
                    for (size_t N : qs) {
                        int blocks = (int)((N + threads - 1) / threads);
                        Stats s_sw = benchmark_gpu([&]() { k_sw_bilinear_2d_c16<<<blocks, threads>>>(d_tex, d_q, d_out, S, S, N); });
                        Stats s_tx = benchmark_gpu([&]() { k_tex2d_layered_bilinear_c16<<<blocks, threads>>>(tobj, d_q, d_out, S, S, N); });
                        size_t elem_bytes = 16 * sizeof(float);
                        double io_sw = (double)N * (sizeof(float2) + elem_bytes) / (s_sw.median_ms * 1e-3) / 1e9;
                        double io_tx = (double)N * (sizeof(float2) + elem_bytes) / (s_tx.median_ms * 1e-3) / 1e9;
                        recs.push_back({"channels_2d", "sw_bilinear_fp32", pname, "fp32", S, 16, N, 0, s_sw,
                                        (double)N / (s_sw.median_ms * 1e-3) / 1e9, io_sw, 0.0, 0.0});
                        recs.push_back({"channels_2d", "tex2d_layered_bilinear_fp32", pname, "fp32", S, 16, N, 0, s_tx,
                                        (double)N / (s_tx.median_ms * 1e-3) / 1e9, io_tx, 0.0, 0.0});
                        if (N == 4194304) {
                            printf("  C=%2d %-8s N=4M | SW=%.3fms (%.1f GB/s IO)  TEX_LAYERED=%.3fms (%.2fx)\n",
                                   C, pname, s_sw.median_ms, io_sw, s_tx.median_ms, s_sw.median_ms / s_tx.median_ms);
                        }
                    }
                }
                CUDA_CHECK(cudaDestroyTextureObject(tobj));
                CUDA_CHECK(cudaFreeArray(arr_layered));
                CUDA_CHECK(cudaFree(d_tex));
                CUDA_CHECK(cudaFree(d_out));
            }
        };

        run_ch(1);
        run_ch(2);
        run_ch(4);
        run_ch(16);

        CUDA_CHECK(cudaFree(d_q_coh));
        CUDA_CHECK(cudaFree(d_q_rnd));
    }
    printf("\n");

    // -----------------------------------------------------------------------
    // PART D: 3D Trilinear Sweep (32^3, 64^3, 128^3, 256^3, float4)
    // -----------------------------------------------------------------------
    printf("--- [D] 3D Trilinear Sweep (C=4, FP32) ---\n");
    {
        const std::vector<int> dims = {32, 64, 128, 256};
        const std::vector<size_t> qs = {65536, 1048576, 4194304};
        const size_t max_q = qs.back();

        std::vector<float4> h_q_coh, h_q_rnd;
        generate_queries_3d(h_q_coh, max_q, false, 500);
        generate_queries_3d(h_q_rnd, max_q, true, 600);
        float4 *d_q_coh = nullptr, *d_q_rnd = nullptr, *d_out = nullptr;
        CUDA_CHECK(cudaMalloc(&d_q_coh, max_q * sizeof(float4)));
        CUDA_CHECK(cudaMalloc(&d_q_rnd, max_q * sizeof(float4)));
        CUDA_CHECK(cudaMalloc(&d_out, max_q * sizeof(float4)));
        CUDA_CHECK(cudaMemcpy(d_q_coh, h_q_coh.data(), max_q * sizeof(float4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_q_rnd, h_q_rnd.data(), max_q * sizeof(float4), cudaMemcpyHostToDevice));

        for (int D : dims) {
            size_t voxels = (size_t)D * D * D;
            std::vector<float4> h_vol(voxels);
            for (size_t i = 0; i < voxels; ++i) {
                uint32_t b = (uint32_t)i * 4u + 777u;
                h_vol[i] = make_float4(
                    (float)(splitmix32(b + 0) & 0xFFFFu) / 65535.0f,
                    (float)(splitmix32(b + 1) & 0xFFFFu) / 65535.0f,
                    (float)(splitmix32(b + 2) & 0xFFFFu) / 65535.0f,
                    (float)(splitmix32(b + 3) & 0xFFFFu) / 65535.0f);
            }

            float4* d_vol = nullptr;
            CUDA_CHECK(cudaMalloc(&d_vol, voxels * sizeof(float4)));
            CUDA_CHECK(cudaMemcpy(d_vol, h_vol.data(), voxels * sizeof(float4), cudaMemcpyHostToDevice));

            cudaChannelFormatDesc cdesc = cudaCreateChannelDesc<float4>();
            cudaExtent ext = make_cudaExtent(D, D, D);
            cudaArray_t arr3d;
            CUDA_CHECK(cudaMalloc3DArray(&arr3d, &cdesc, ext));
            cudaMemcpy3DParms cp{};
            cp.srcPtr = make_cudaPitchedPtr(d_vol, D * sizeof(float4), D, D);
            cp.dstArray = arr3d;
            cp.extent = ext;
            cp.kind = cudaMemcpyDeviceToDevice;
            CUDA_CHECK(cudaMemcpy3D(&cp));

            cudaResourceDesc rd{};
            rd.resType = cudaResourceTypeArray;
            rd.res.array.array = arr3d;
            cudaTextureDesc td{};
            td.addressMode[0] = cudaAddressModeClamp;
            td.addressMode[1] = cudaAddressModeClamp;
            td.addressMode[2] = cudaAddressModeClamp;
            td.filterMode = cudaFilterModeLinear;
            td.readMode = cudaReadModeElementType;
            td.normalizedCoords = 0;
            cudaTextureObject_t tobj = 0;
            CUDA_CHECK(cudaCreateTextureObject(&tobj, &rd, &td, nullptr));

            // Check numerical accuracy at D=64
            ErrorMetrics em_sw{0, 0}, em_tx{0, 0};
            if (D == 64) {
                std::vector<float4> h_out(65536);
                int blocks = (int)((65536 + threads - 1) / threads);
                k_sw_trilinear_3d<<<blocks, threads>>>(d_vol, d_q_rnd, d_out, D, 65536);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, 65536 * sizeof(float4), cudaMemcpyDeviceToHost));
                em_sw = check_trilinear_fp64_error(h_vol, D, h_q_rnd, h_out, 65536);

                k_tex3d_trilinear<<<blocks, threads>>>(tobj, d_q_rnd, d_out, D, 65536);
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, 65536 * sizeof(float4), cudaMemcpyDeviceToHost));
                em_tx = check_trilinear_fp64_error(h_vol, D, h_q_rnd, h_out, 65536);
                printf("  [Accuracy 64^3 random] SW max=%.3e rms=%.3e | TEX3D max=%.3e rms=%.3e\n",
                       em_sw.max_abs, em_sw.rms, em_tx.max_abs, em_tx.rms);
            }

            // Staging cost
            {
                Stats st_stage = benchmark_gpu([&]() {
                    CUDA_CHECK(cudaMemcpy3DAsync(&cp, 0));
                });
                double bw = (double)voxels * sizeof(float4) * 2.0 / (st_stage.median_ms * 1e-3) / 1e9;
                recs.push_back({"staging_3d", "d2d_memcpy3d_to_array", "linear_to_array", "fp32",
                                D, 4, voxels, 0, st_stage, (double)voxels / (st_stage.median_ms * 1e-3) / 1e9, bw, 0.0, 0.0});
            }

            for (int pat = 0; pat < 2; ++pat) {
                const char* pname = (pat == 0) ? "coherent" : "random";
                float4* d_q = (pat == 0) ? d_q_coh : d_q_rnd;
                for (size_t N : qs) {
                    int blocks = (int)((N + threads - 1) / threads);
                    Stats s_sw = benchmark_gpu([&]() { k_sw_trilinear_3d<<<blocks, threads>>>(d_vol, d_q, d_out, D, N); });
                    Stats s_tx = benchmark_gpu([&]() { k_tex3d_trilinear<<<blocks, threads>>>(tobj, d_q, d_out, D, N); });
                    double io_sw = (double)N * (sizeof(float4) + sizeof(float4)) / (s_sw.median_ms * 1e-3) / 1e9;
                    double io_tx = (double)N * (sizeof(float4) + sizeof(float4)) / (s_tx.median_ms * 1e-3) / 1e9;
                    recs.push_back({"trilinear_3d", "sw_trilinear_fp32", pname, "fp32", D, 4, N, 0, s_sw,
                                    (double)N / (s_sw.median_ms * 1e-3) / 1e9, io_sw,
                                    (D == 64 && pat == 1 && N == 65536) ? em_sw.max_abs : 0.0,
                                    (D == 64 && pat == 1 && N == 65536) ? em_sw.rms : 0.0});
                    recs.push_back({"trilinear_3d", "tex3d_trilinear_fp32", pname, "fp32", D, 4, N, 0, s_tx,
                                    (double)N / (s_tx.median_ms * 1e-3) / 1e9, io_tx,
                                    (D == 64 && pat == 1 && N == 65536) ? em_tx.max_abs : 0.0,
                                    (D == 64 && pat == 1 && N == 65536) ? em_tx.rms : 0.0});
                    if (N == 4194304) {
                        printf("  %3d^3 (%.1f MB) %-8s N=4M | SW=%.3fms  TEX3D=%.3fms (%.2fx)\n",
                               D, voxels * 16.0 / (1024.0 * 1024.0), pname, s_sw.median_ms, s_tx.median_ms,
                               s_sw.median_ms / s_tx.median_ms);
                    }
                }
            }

            CUDA_CHECK(cudaDestroyTextureObject(tobj));
            CUDA_CHECK(cudaFreeArray(arr3d));
            CUDA_CHECK(cudaFree(d_vol));
        }

        CUDA_CHECK(cudaFree(d_q_coh));
        CUDA_CHECK(cudaFree(d_q_rnd));
        CUDA_CHECK(cudaFree(d_out));
    }
    printf("\n");

    // -----------------------------------------------------------------------
    // PART E: Dense 2D Affine Triangular Mesh (Software CUDA Barycentric)
    // -----------------------------------------------------------------------
    printf("--- [E] Dense 2D Affine Field (CUDA Software Barycentric) ---\n");
    {
        const std::vector<int> resolutions = {512, 1024, 2048};
        const std::vector<int> mesh_divs = {1, 16, 64, 256, 1024};

        for (int R : resolutions) {
            size_t pixels = (size_t)R * R;
            float4* d_out = nullptr;
            CUDA_CHECK(cudaMalloc(&d_out, pixels * sizeof(float4)));
            dim3 block(16, 16);
            dim3 grid((R + 15) / 16, (R + 15) / 16);

            for (int M : mesh_divs) {
                size_t nverts = (size_t)(M + 1) * (M + 1);
                size_t ntris = (size_t)2 * M * M;
                std::vector<float2> h_pos(nverts);
                std::vector<float4> h_attr(nverts);
                for (int y = 0; y <= M; ++y) {
                    for (int x = 0; x <= M; ++x) {
                        float fx = (float)x / (float)M;
                        float fy = (float)y / (float)M;
                        h_pos[(size_t)y * (M + 1) + x] = make_float2(fx, fy);
                        h_attr[(size_t)y * (M + 1) + x] = make_float4(
                            0.5f + 0.45f * sinf(6.2831853f * fx) * cosf(6.2831853f * fy),
                            fx, fy, 1.0f - 0.5f * (fx + fy));
                    }
                }

                float4* d_attr = nullptr;
                CUDA_CHECK(cudaMalloc(&d_attr, nverts * sizeof(float4)));
                CUDA_CHECK(cudaMemcpy(d_attr, h_attr.data(), nverts * sizeof(float4), cudaMemcpyHostToDevice));

                Stats s_reg = benchmark_gpu([&]() {
                    k_sw_barycentric_regular<<<grid, block>>>(d_attr, d_out, M, R);
                });
                double gpix_reg = (double)pixels / (s_reg.median_ms * 1e-3) / 1e9;
                double bw_reg = (double)pixels * sizeof(float4) / (s_reg.median_ms * 1e-3) / 1e9;
                recs.push_back({"affine_mesh_2d", "cuda_sw_barycentric_regular", "dense_grid", "fp32",
                                R, 4, pixels, (int)ntris, s_reg, gpix_reg, bw_reg, 0.0, 0.0});

                // Also test general indexed triangle-ID buffer lookup (skip M=1024 for R=2048? No, 2M tris = 24MB, easy!)
                std::vector<int4> h_tris(ntris);
                for (int y = 0; y < M; ++y) {
                    for (int x = 0; x < M; ++x) {
                        int v00 = y * (M + 1) + x;
                        int v10 = v00 + 1;
                        int v01 = v00 + (M + 1);
                        int v11 = v01 + 1;
                        size_t cell = (size_t)y * M + x;
                        h_tris[cell * 2 + 0] = make_int4(v00, v10, v11, 0);
                        h_tris[cell * 2 + 1] = make_int4(v00, v11, v01, 0);
                    }
                }
                std::vector<int> h_tid(pixels);
                for (int py = 0; py < R; ++py) {
                    for (int px = 0; px < R; ++px) {
                        float u = ((float)px + 0.5f) / (float)R;
                        float v = ((float)py + 0.5f) / (float)R;
                        int cx = std::min(M - 1, (int)std::floor(u * M));
                        int cy = std::min(M - 1, (int)std::floor(v * M));
                        float fx = u * M - cx;
                        float fy = v * M - cy;
                        int t = ((cy * M + cx) * 2) + ((fx >= fy) ? 0 : 1);
                        h_tid[(size_t)py * R + px] = t;
                    }
                }
                float2* d_pos = nullptr;
                int4* d_tris = nullptr;
                int* d_tid = nullptr;
                CUDA_CHECK(cudaMalloc(&d_pos, nverts * sizeof(float2)));
                CUDA_CHECK(cudaMalloc(&d_tris, ntris * sizeof(int4)));
                CUDA_CHECK(cudaMalloc(&d_tid, pixels * sizeof(int)));
                CUDA_CHECK(cudaMemcpy(d_pos, h_pos.data(), nverts * sizeof(float2), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_tris, h_tris.data(), ntris * sizeof(int4), cudaMemcpyHostToDevice));
                CUDA_CHECK(cudaMemcpy(d_tid, h_tid.data(), pixels * sizeof(int), cudaMemcpyHostToDevice));

                Stats s_idx = benchmark_gpu([&]() {
                    k_sw_barycentric_indexed<<<grid, block>>>(d_pos, d_attr, d_tris, d_tid, d_out, R);
                });
                double gpix_idx = (double)pixels / (s_idx.median_ms * 1e-3) / 1e9;
                double bw_idx = (double)pixels * (sizeof(float4) + sizeof(int)) / (s_idx.median_ms * 1e-3) / 1e9;
                recs.push_back({"affine_mesh_2d", "cuda_sw_barycentric_indexed", "dense_grid", "fp32",
                                R, 4, pixels, (int)ntris, s_idx, gpix_idx, bw_idx, 0.0, 0.0});

                if (R == 1024 || R == 2048) {
                    printf("  R=%4dx%4d  M=%4d (%7zu tris) | Regular=%.4fms (%.2f Gpix/s)  Indexed=%.4fms (%.2f Gpix/s)\n",
                           R, R, M, ntris, s_reg.median_ms, gpix_reg, s_idx.median_ms, gpix_idx);
                }

                CUDA_CHECK(cudaFree(d_pos));
                CUDA_CHECK(cudaFree(d_tris));
                CUDA_CHECK(cudaFree(d_tid));
                CUDA_CHECK(cudaFree(d_attr));
            }
            CUDA_CHECK(cudaFree(d_out));
        }
    }

    write_json(out_json, prop, driver_ver, runtime_ver, nominal_bw_gbps, pitch2d_linear_supported, recs);
    printf("\nSaved JSON results to %s (%zu records)\n", out_json.c_str(), recs.size());
    return 0;
}
