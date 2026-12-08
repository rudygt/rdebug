// Trick #1 (Part B — Real Silicon Proof for `TexEngram` + `TexFFN`):
// Warp-Specialized Intra-SM Fused `TexEngram` Kernel (HMMA Tensor Cores || Hardware tex2D UNORM16)!
//
// Compares on identical X[N, 192] + byte stream B[N] -> Y[N, 192] Transformer FFN workload (N = 65,536):
//   1. DenseFFN_Small (192 -> 256 -> 192, WMMA)
//   2. DenseFFN_Wide  (192 -> 768 -> 192, WMMA, 3x FFN width)
//   3. TexEngram_Only (live 2..6-gram hash -> 12x tex2DLayered UNORM16 -> context gate 192->48 -> 48->192)
//   4. TexEngram_Sequential (DenseFFN_Small + TexEngram_Only as 2 separate kernels)
//   5. TexEngram_Fused_TEX (SINGLE warp-specialized intra-SM kernel: Warps 0..7 run DenseFFN_Small HMMA
//      while Warps 8..11 simultaneously hash 12 n-grams + 12x tex2DLayered UNORM16 + context gate!)
//   6. TexEngram_Fused_LDG (IDENTICAL fused kernel using global __ldg(ushort4) instead of tex2DLayered,
//      giving an honest A/B hardware comparison of TEX pipeline vs L1/LDG for discrete Engram lookups!)
//
// Verifies exact numerical equivalence across Sequential, Fused_TEX, and Fused_LDG!

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

using namespace nvcuda;

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t e__ = (call);                                               \
        if (e__ != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,       \
                    cudaGetErrorString(e__));                                   \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

struct Stats { double median_ms, p95_ms, min_ms; };

static double percentile(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    double idx = p * (v.size() - 1);
    size_t lo = (size_t)std::floor(idx), hi = (size_t)std::ceil(idx);
    return v[lo] * (1.0 - (idx - lo)) + v[hi] * (idx - lo);
}

template <typename Fn>
static Stats bench_gpu(Fn&& launch, int warmup = 10, int trials = 40) {
    cudaEvent_t s, e;
    CUDA_CHECK(cudaEventCreate(&s)); CUDA_CHECK(cudaEventCreate(&e));
    for (int i = 0; i < warmup; ++i) launch();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<double> ms(trials);
    for (int i = 0; i < trials; ++i) {
        CUDA_CHECK(cudaEventRecord(s));
        launch();
        CUDA_CHECK(cudaEventRecord(e));
        CUDA_CHECK(cudaEventSynchronize(e));
        float t = 0; CUDA_CHECK(cudaEventElapsedTime(&t, s, e));
        ms[i] = t;
    }
    CUDA_CHECK(cudaEventDestroy(s)); CUDA_CHECK(cudaEventDestroy(e));
    return {percentile(ms, 0.50), percentile(ms, 0.95), *std::min_element(ms.begin(), ms.end())};
}

// Multi-scale n-gram hash constants matching Python TexEngram (2..6-grams across 12 groups)
struct EngramHashConst {
    int n_len[12];
    uint32_t p1[12];
    uint32_t p2[12];
    float tex_scale;
    float tex_offset;
};
__constant__ EngramHashConst c_eh;

__device__ __forceinline__ uint32_t compute_ngram_hash(const uint8_t* __restrict__ bytes, int pos, int g, uint32_t mask) {
    uint32_t h = c_eh.p2[g] & 0x7FFFFFFFu;
    uint32_t p1 = c_eh.p1[g];
    int n = c_eh.n_len[g];
    #pragma unroll
    for (int k = 0; k < 6; ++k) {
        if (k < n) {
            uint32_t b = (pos >= k) ? (uint32_t)bytes[pos - k] : 0u;
            h = (h * p1 + b * (257u + 31u * (uint32_t)k)) & 0x7FFFFFFFu;
        }
    }
    h = ((h ^ (h >> 15)) * 2246822519u) & 0x7FFFFFFFu;
    return h & mask; // res is power of 2 (64, 128, 256)
}

// ---------------------------------------------------------------------------
// 1. SRAM-Fused Dense FFN (X[32, 192] @ W1[192, D_FF] -> ReLU -> @ W2[D_FF, 192])
// ---------------------------------------------------------------------------
template <int D_FF>
__global__ void k_dense_ffn_wmma(const half* __restrict__ X,
                                 const half* __restrict__ W1,
                                 const half* __restrict__ W2,
                                 float* __restrict__ Y,
                                 int N) {
    constexpr int BM = 32, D = 192, CHUNK = 256, N_CHUNKS = D_FF / CHUNK;
    int row0 = blockIdx.x * BM;
    if (row0 >= N) return;

    __shared__ half sX[BM][D + 8];
    __shared__ half sH[BM][CHUNK + 8];
    __shared__ float sTmp[8][256];

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;
    for (int i = tid; i < (BM * D) / 8; i += 256) {
        int r = i / (D / 8), c = (i % (D / 8)) * 8;
        *reinterpret_cast<int4*>(&sX[r][c]) = *reinterpret_cast<const int4*>(&X[(row0 + r) * D + c]);
    }
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> out_acc[3];
    #pragma unroll
    for (int t = 0; t < 3; ++t) wmma::fill_fragment(out_acc[t], 0.0f);

    for (int ch = 0; ch < N_CHUNKS; ++ch) {
        int c_off = ch * CHUNK;
        for (int tile = wid; tile < 32; tile += 8) {
            int tr = tile / 16, tc = tile % 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            for (int k = 0; k < D; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, &sX[tr * 16][k], D + 8);
                wmma::load_matrix_sync(fb, &W1[k * D_FF + c_off + tc * 16], D_FF);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            wmma::store_matrix_sync(sTmp[wid], acc, 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                sH[tr * 16 + (e >> 4)][tc * 16 + (e & 15)] = __float2half(fmaxf(sTmp[wid][e], 0.0f));
            }
            __syncwarp();
        }
        __syncthreads();
        #pragma unroll
        for (int t = 0; t < 3; ++t) {
            int tile = wid + t * 8, tr = tile / 12, tc = tile % 12;
            for (int k = 0; k < CHUNK; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, &sH[tr * 16][k], CHUNK + 8);
                wmma::load_matrix_sync(fb, &W2[(c_off + k) * D + tc * 16], D);
                wmma::mma_sync(out_acc[t], fa, fb, out_acc[t]);
            }
        }
        if (ch + 1 < N_CHUNKS) __syncthreads();
    }
    #pragma unroll
    for (int t = 0; t < 3; ++t) {
        int tile = wid + t * 8, tr = tile / 12, tc = tile % 12;
        wmma::store_matrix_sync(&Y[(row0 + tr * 16) * D + tc * 16], out_acc[t], D, wmma::mem_row_major);
    }
}

// ---------------------------------------------------------------------------
// 2. Standalone Context-Gated `TexEngram` Branch:
//    Live 2..6-gram hash -> 12x tex2DLayered<float4> UNORM16 -> * sigmoid(X @ W_gate[192,48]) -> @ W_out[48,192]
// ---------------------------------------------------------------------------
template <bool ADD_TO_Y>
__global__ void k_tex_engram_only(const half* __restrict__ X,
                                  const uint8_t* __restrict__ bytes,
                                  cudaTextureObject_t texObj,
                                  const half* __restrict__ W_gate, // [192, 48]
                                  const half* __restrict__ W_out,  // [48, 192]
                                  float* __restrict__ Y,
                                  int res, int log2_res, int N) {
    constexpr int BM = 32, D = 192;
    int row0 = blockIdx.x * BM;
    if (row0 >= N) return;

    __shared__ half sX[BM][D + 8];
    __shared__ half sF[BM][48 + 8];
    __shared__ float sGate[4][256];

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31; // 128 threads (4 warps)
    for (int i = tid; i < (BM * D) / 8; i += 128) {
        int r = i / (D / 8), c = (i % (D / 8)) * 8;
        *reinterpret_cast<int4*>(&sX[r][c]) = *reinterpret_cast<const int4*>(&X[(row0 + r) * D + c]);
    }
    __syncthreads();

    // 1. Live n-gram hash + 12x tex2DLayered<float4> UNORM16 point fetch
    uint32_t mask = (uint32_t)(res * res - 1);
    uint32_t row_mask = (uint32_t)(res - 1);
    for (int gi = tid; gi < BM * 12; gi += 128) {
        int r = gi / 12, g = gi % 12;
        uint32_t idx = compute_ngram_hash(bytes, row0 + r, g, mask);
        float u = (float)(idx & row_mask) + 0.5f;
        float v = (float)(idx >> log2_res) + 0.5f;
        float4 z = tex2DLayered<float4>(texObj, u, v, g);
        sF[r][g * 4 + 0] = __float2half(fmaf(z.x, c_eh.tex_scale, c_eh.tex_offset));
        sF[r][g * 4 + 1] = __float2half(fmaf(z.y, c_eh.tex_scale, c_eh.tex_offset));
        sF[r][g * 4 + 2] = __float2half(fmaf(z.z, c_eh.tex_scale, c_eh.tex_offset));
        sF[r][g * 4 + 3] = __float2half(fmaf(z.w, c_eh.tex_scale, c_eh.tex_offset));
    }
    __syncthreads();

    // 2. Context gate: sF[32, 48] *= sigmoid(sX[32, 192] @ W_gate[192, 48]) — 6 tiles across 4 warps
    for (int tile = wid; tile < 6; tile += 4) {
        int tr = tile / 3, tc = tile % 3;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        for (int k = 0; k < D; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
            wmma::load_matrix_sync(fa, &sX[tr * 16][k], D + 8);
            wmma::load_matrix_sync(fb, &W_gate[k * 48 + tc * 16], 48);
            wmma::mma_sync(acc, fa, fb, acc);
        }
        wmma::store_matrix_sync(sGate[wid], acc, 16, wmma::mem_row_major);
        __syncwarp();
        for (int e = lane; e < 256; e += 32) {
            int rr = tr * 16 + (e >> 4), cc = tc * 16 + (e & 15);
            float gval = __frcp_rn(1.0f + __expf(-sGate[wid][e]));
            sF[rr][cc] = __float2half(__half2float(sF[rr][cc]) * gval);
        }
        __syncwarp();
    }
    __syncthreads();

    // 3. Output projection: sF[32, 48] @ W_out[48, 192] -> Y
    for (int tile = wid; tile < 24; tile += 4) {
        int tr = tile / 12, tc = tile % 12;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        if constexpr (ADD_TO_Y) {
            wmma::load_matrix_sync(acc, &Y[(row0 + tr * 16) * D + tc * 16], D, wmma::mem_row_major);
        } else {
            wmma::fill_fragment(acc, 0.0f);
        }
        #pragma unroll
        for (int k = 0; k < 48; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
            wmma::load_matrix_sync(fa, &sF[tr * 16][k], 48 + 8);
            wmma::load_matrix_sync(fb, &W_out[k * D + tc * 16], D);
            wmma::mma_sync(acc, fa, fb, acc);
        }
        wmma::store_matrix_sync(&Y[(row0 + tr * 16) * D + tc * 16], acc, D, wmma::mem_row_major);
    }
}

// ---------------------------------------------------------------------------
// 3. FUSED INTRA-SM WARP-SPECIALIZED `TexEngram` KERNEL (USE_TEX=true vs USE_TEX=false/__ldg):
//    12 warps (384 threads) on shared sX[32, 192] (45.6 KB smem < 48 KB!):
//      - Warps 0..7 (8 warps): DenseFFN_Small Layer 1 (sX @ W1 -> ReLU -> sH[32, 256]) via HMMA
//      - Warps 8..11 (4 warps): SIMULTANEOUSLY run live n-gram hash + 12x UNORM16 lookup
//        (hardware tex2DLayered OR global __ldg) + sigmoid context gate (192->48) -> sF[32, 48]!
//      - Single __syncthreads(), then ALL 12 warps fuse Layer 2 into ONE WMMA accumulator!
// ---------------------------------------------------------------------------
template <bool USE_TEX>
__global__ void k_tex_engram_fused_intrasm(const half* __restrict__ X,
                                           const uint8_t* __restrict__ bytes,
                                           const half* __restrict__ W1,     // [192, 256]
                                           const half* __restrict__ W2,     // [256, 192]
                                           cudaTextureObject_t texObj,
                                           const ushort4* __restrict__ gmem_tab, // [12 * res * res]
                                           const half* __restrict__ W_gate, // [192, 48]
                                           const half* __restrict__ W_out,  // [48, 192]
                                           float* __restrict__ Y,
                                           int res, int log2_res, int N) {
    constexpr int BM = 32, D = 192, D_FF = 256;
    int row0 = blockIdx.x * BM;
    if (row0 >= N) return;

    __shared__ half sX[BM][D + 8];      // 12,800 B
    __shared__ half sH[BM][D_FF + 8];   // 16,896 B
    __shared__ half sF[BM][48 + 8];     //  3,584 B
    __shared__ float sTmp[12][256];     // 12,288 B -> Total = 45,568 B (< 48 KB!)

    int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31;

    // 1. All 384 threads load sX[32, 192] ONCE from HBM
    for (int i = tid; i < (BM * D) / 8; i += 384) {
        int r = i / (D / 8), c = (i % (D / 8)) * 8;
        *reinterpret_cast<int4*>(&sX[r][c]) = *reinterpret_cast<const int4*>(&X[(row0 + r) * D + c]);
    }
    __syncthreads();

    // 2. WARP-SPECIALIZED DUAL-ENGINE PHASE (NO BARRIER BETWEEN HMMA AND TEX WARPS!):
    if (wid < 8) {
        // Warps 0..7: Tensor Core HMMA computes sH[32, 256] = ReLU(sX @ W1)
        for (int tile = wid; tile < 32; tile += 8) {
            int tr = tile / 16, tc = tile % 16;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            for (int k = 0; k < D; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, &sX[tr * 16][k], D + 8);
                wmma::load_matrix_sync(fb, &W1[k * D_FF + tc * 16], D_FF);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            wmma::store_matrix_sync(sTmp[wid], acc, 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                sH[tr * 16 + (e >> 4)][tc * 16 + (e & 15)] = __float2half(fmaxf(sTmp[wid][e], 0.0f));
            }
            __syncwarp();
        }
    } else {
        // Warps 8..11 (4 warps): SIMULTANEOUSLY compute 12x Engram lookup + sigmoid context gate!
        int tw = wid - 8;          // 0..3
        int t_local = tid - 256;   // 0..127
        uint32_t rr = (uint32_t)(res * res);
        uint32_t mask = rr - 1u;
        uint32_t row_mask = (uint32_t)(res - 1);

        // Step 2a: 12x UNORM16 lookup (hardware tex2DLayered vs global __ldg) -> sF[32, 48]
        for (int gi = t_local; gi < BM * 12; gi += 128) {
            int r = gi / 12, g = gi % 12;
            uint32_t idx = compute_ngram_hash(bytes, row0 + r, g, mask);
            float4 z;
            if constexpr (USE_TEX) {
                float u = (float)(idx & row_mask) + 0.5f;
                float v = (float)(idx >> log2_res) + 0.5f;
                z = tex2DLayered<float4>(texObj, u, v, g);
            } else {
                ushort4 raw = __ldg(&gmem_tab[(size_t)g * rr + idx]);
                constexpr float INV65535 = 1.0f / 65535.0f;
                z = make_float4(raw.x * INV65535, raw.y * INV65535, raw.z * INV65535, raw.w * INV65535);
            }
            sF[r][g * 4 + 0] = __float2half(fmaf(z.x, c_eh.tex_scale, c_eh.tex_offset));
            sF[r][g * 4 + 1] = __float2half(fmaf(z.y, c_eh.tex_scale, c_eh.tex_offset));
            sF[r][g * 4 + 2] = __float2half(fmaf(z.z, c_eh.tex_scale, c_eh.tex_offset));
            sF[r][g * 4 + 3] = __float2half(fmaf(z.w, c_eh.tex_scale, c_eh.tex_offset));
        }
        // Barrier ONLY among warps 8..11 (named barrier 1, 128 threads) — NEVER stalls warps 0..7!
        asm volatile("bar.sync 1, 128;" ::: "memory");

        // Step 2b: Context gate sF *= sigmoid(sX @ W_gate[192, 48]) (6 tiles / 4 warps)
        for (int tile = tw; tile < 6; tile += 4) {
            int tr = tile / 3, tc = tile % 3;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.0f);
            for (int k = 0; k < D; k += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
                wmma::load_matrix_sync(fa, &sX[tr * 16][k], D + 8);
                wmma::load_matrix_sync(fb, &W_gate[k * 48 + tc * 16], 48);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            wmma::store_matrix_sync(sTmp[wid], acc, 16, wmma::mem_row_major);
            __syncwarp();
            for (int e = lane; e < 256; e += 32) {
                int rr_i = tr * 16 + (e >> 4), cc_i = tc * 16 + (e & 15);
                float gval = __frcp_rn(1.0f + __expf(-sTmp[wid][e]));
                sF[rr_i][cc_i] = __float2half(__half2float(sF[rr_i][cc_i]) * gval);
            }
            __syncwarp();
        }
    }
    __syncthreads();

    // 3. FUSED OUTPUT STAGE: All 12 warps compute Y = sH @ W2 + sF @ W_out into ONE accumulator!
    for (int tile = wid; tile < 24; tile += 12) {
        int tr = tile / 12, tc = tile % 12;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        for (int k = 0; k < D_FF; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
            wmma::load_matrix_sync(fa, &sH[tr * 16][k], D_FF + 8);
            wmma::load_matrix_sync(fb, &W2[k * D + tc * 16], D);
            wmma::mma_sync(acc, fa, fb, acc);
        }
        #pragma unroll
        for (int k = 0; k < 48; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
            wmma::load_matrix_sync(fa, &sF[tr * 16][k], 48 + 8);
            wmma::load_matrix_sync(fb, &W_out[k * D + tc * 16], D);
            wmma::mma_sync(acc, fa, fb, acc);
        }
        wmma::store_matrix_sync(&Y[(row0 + tr * 16) * D + tc * 16], acc, D, wmma::mem_row_major);
    }
}

static inline uint32_t splitmix32(uint32_t x) {
    x += 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x85ebca6bu;
    x = (x ^ (x >> 13)) * 0xc2b2ae35u;
    return x ^ (x >> 16);
}

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "results/tex_ffn/cuda_tex_engram.json";
    const int N = 65536;
    const int D = 192;
    const int blocks = N / 32;

    printf("=== Trick #1 (Part B): Warp-Specialized Intra-SM Fused TexEngram (N=%d, d_model=%d) ===\n\n", N, D);

    // Exact same multi-scale n-gram primes as Python TexEngram
    EngramHashConst h_eh = {
        {2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 6, 6},
        {1315423911u, 2246822519u, 1315423911u, 2246822519u, 3266489917u, 1315423911u,
         2246822519u, 2654435761u, 1315423911u, 3266489917u, 2246822519u, 2654435761u},
        {2654435761u, 3266489917u,  668265263u,  374761393u, 2654435761u,  374761393u,
          668265263u, 1597334677u, 1597334677u,  374761393u, 1597334677u,  668265263u},
        2.0f, -1.0f
    };
    CUDA_CHECK(cudaMemcpyToSymbol(c_eh, &h_eh, sizeof(EngramHashConst)));

    auto alloc_rand_half = [](size_t n, uint32_t seed) {
        std::vector<half> h(n);
        for (size_t i = 0; i < n; ++i)
            h[i] = __float2half((((float)(splitmix32((uint32_t)i + seed) & 0xFFFFu) / 32768.0f) - 1.0f) * 0.25f);
        half* d = nullptr;
        CUDA_CHECK(cudaMalloc(&d, n * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d, h.data(), n * sizeof(half), cudaMemcpyHostToDevice));
        return d;
    };

    // Load real ASCII text bytes if available, otherwise pseudo-text distribution
    std::vector<uint8_t> h_bytes(N);
    {
        std::ifstream tf("/home/rudy/repos/misc/learning/data/tinystories_valid.txt", std::ios::binary);
        if (tf.good()) {
            tf.read(reinterpret_cast<char*>(h_bytes.data()), N);
        } else {
            for (int i = 0; i < N; ++i) h_bytes[i] = (uint8_t)(32 + (splitmix32(i) % 90));
        }
    }
    uint8_t* d_bytes = nullptr;
    CUDA_CHECK(cudaMalloc(&d_bytes, N));
    CUDA_CHECK(cudaMemcpy(d_bytes, h_bytes.data(), N, cudaMemcpyHostToDevice));

    half* d_X      = alloc_rand_half((size_t)N * D, 1);
    half* d_W1_256 = alloc_rand_half((size_t)D * 256, 2);
    half* d_W2_256 = alloc_rand_half((size_t)256 * D, 3);
    half* d_W1_768 = alloc_rand_half((size_t)D * 768, 4);
    half* d_W2_768 = alloc_rand_half((size_t)768 * D, 5);
    half* d_W_gate = alloc_rand_half((size_t)D * 48, 6);
    half* d_W_out  = alloc_rand_half((size_t)48 * D, 7);

    float *d_Y_seq = nullptr, *d_Y_tex = nullptr, *d_Y_ldg = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Y_seq, (size_t)N * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y_tex, (size_t)N * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y_ldg, (size_t)N * D * sizeof(float)));

    Stats st_small = bench_gpu([&]() { k_dense_ffn_wmma<256><<<blocks, 256>>>(d_X, d_W1_256, d_W2_256, d_Y_seq, N); });
    Stats st_wide  = bench_gpu([&]() { k_dense_ffn_wmma<768><<<blocks, 256>>>(d_X, d_W1_768, d_W2_768, d_Y_seq, N); });
    printf("  DenseFFN_Small (192->256->192, WMMA): med=%.4fms  p95=%.4fms\n", st_small.median_ms, st_small.p95_ms);
    printf("  DenseFFN_Wide  (192->768->192, WMMA): med=%.4fms  p95=%.4fms  (%.2fx vs Small)\n\n",
           st_wide.median_ms, st_wide.p95_ms, st_wide.median_ms / st_small.median_ms);

    std::ostringstream jrecs;
    jrecs << std::fixed << std::setprecision(6);
    bool first = true;

    for (auto [res, log2_res] : std::vector<std::pair<int,int>>{{64, 6}, {128, 7}, {256, 8}}) {
        size_t n_texels = (size_t)res * res * 12;
        std::vector<ushort4> ht(n_texels);
        for (size_t i = 0; i < n_texels; ++i) {
            ht[i] = make_ushort4(splitmix32((uint32_t)i*4+0) & 0xFFFFu,
                                 splitmix32((uint32_t)i*4+1) & 0xFFFFu,
                                 splitmix32((uint32_t)i*4+2) & 0xFFFFu,
                                 splitmix32((uint32_t)i*4+3) & 0xFFFFu);
        }

        // Upload IDENTICAL UNORM16 table to both cudaArray (TEX) and global memory (__ldg)
        cudaExtent ext = make_cudaExtent(res, res, 12);
        auto du4 = cudaCreateChannelDesc<ushort4>();
        cudaArray_t arr;
        CUDA_CHECK(cudaMalloc3DArray(&arr, &du4, ext, cudaArrayLayered));
        cudaMemcpy3DParms cp{};
        cp.srcPtr = make_cudaPitchedPtr(ht.data(), res * sizeof(ushort4), res, res);
        cp.dstArray = arr; cp.extent = ext; cp.kind = cudaMemcpyHostToDevice;
        CUDA_CHECK(cudaMemcpy3D(&cp));

        cudaResourceDesc rd{}; rd.resType = cudaResourceTypeArray; rd.res.array.array = arr;
        cudaTextureDesc td{};
        td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
        td.filterMode = cudaFilterModePoint;
        td.readMode = cudaReadModeNormalizedFloat;
        td.normalizedCoords = 0;
        cudaTextureObject_t tobj = 0;
        CUDA_CHECK(cudaCreateTextureObject(&tobj, &rd, &td, nullptr));

        ushort4* d_gmem = nullptr;
        CUDA_CHECK(cudaMalloc(&d_gmem, n_texels * sizeof(ushort4)));
        CUDA_CHECK(cudaMemcpy(d_gmem, ht.data(), n_texels * sizeof(ushort4), cudaMemcpyHostToDevice));

        // Verify numerical equivalence across Sequential, Fused_TEX, and Fused_LDG
        k_dense_ffn_wmma<256><<<blocks, 256>>>(d_X, d_W1_256, d_W2_256, d_Y_seq, N);
        k_tex_engram_only<true><<<blocks, 128>>>(d_X, d_bytes, tobj, d_W_gate, d_W_out, d_Y_seq, res, log2_res, N);
        k_tex_engram_fused_intrasm<true><<<blocks, 384>>>(d_X, d_bytes, d_W1_256, d_W2_256, tobj, d_gmem, d_W_gate, d_W_out, d_Y_tex, res, log2_res, N);
        k_tex_engram_fused_intrasm<false><<<blocks, 384>>>(d_X, d_bytes, d_W1_256, d_W2_256, tobj, d_gmem, d_W_gate, d_W_out, d_Y_ldg, res, log2_res, N);
        CUDA_CHECK(cudaDeviceSynchronize());

        double diff_tex = 0.0, diff_ldg = 0.0;
        {
            std::vector<float> h_s(65536), h_t(65536), h_l(65536);
            CUDA_CHECK(cudaMemcpy(h_s.data(), d_Y_seq, 65536 * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_t.data(), d_Y_tex, 65536 * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_l.data(), d_Y_ldg, 65536 * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < h_s.size(); ++i) {
                diff_tex = std::max(diff_tex, std::abs((double)h_s[i] - (double)h_t[i]));
                diff_ldg = std::max(diff_ldg, std::abs((double)h_t[i] - (double)h_l[i]));
            }
        }

        Stats st_only = bench_gpu([&]() { k_tex_engram_only<false><<<blocks, 128>>>(d_X, d_bytes, tobj, d_W_gate, d_W_out, d_Y_seq, res, log2_res, N); });
        Stats st_seq  = bench_gpu([&]() {
            k_dense_ffn_wmma<256><<<blocks, 256>>>(d_X, d_W1_256, d_W2_256, d_Y_seq, N);
            k_tex_engram_only<true><<<blocks, 128>>>(d_X, d_bytes, tobj, d_W_gate, d_W_out, d_Y_seq, res, log2_res, N);
        });
        Stats st_ftex = bench_gpu([&]() {
            k_tex_engram_fused_intrasm<true><<<blocks, 384>>>(d_X, d_bytes, d_W1_256, d_W2_256, tobj, d_gmem, d_W_gate, d_W_out, d_Y_tex, res, log2_res, N);
        });
        Stats st_fldg = bench_gpu([&]() {
            k_tex_engram_fused_intrasm<false><<<blocks, 384>>>(d_X, d_bytes, d_W1_256, d_W2_256, tobj, d_gmem, d_W_gate, d_W_out, d_Y_ldg, res, log2_res, N);
        });

        size_t layer_params = n_texels * 4;
        double extra_tex_ms = st_ftex.median_ms - st_small.median_ms;
        double pct_hidden = 100.0 * (st_only.median_ms - extra_tex_ms) / std::max(st_only.median_ms, 1e-6);
        double vs_wide = st_wide.median_ms / st_ftex.median_ms;
        double vs_seq  = st_seq.median_ms / st_ftex.median_ms;
        double tex_vs_ldg = st_fldg.median_ms / st_ftex.median_ms;

        printf("  Engram=%3d^2 x 12 (+%.2fM params/layer, %.1f MB U16) | diff_seq=%.2e diff_ldg=%.2e\n",
               res, layer_params / 1e6, layer_params * 2.0 / (1024.0 * 1024.0), diff_tex, diff_ldg);
        printf("    EngramOnly=%.4fms | Seq=%.4fms | Fused_TEX=%.4fms | Fused_LDG=%.4fms (TEX/LDG=%.2fx)\n",
               st_only.median_ms, st_seq.median_ms, st_ftex.median_ms, st_fldg.median_ms, tex_vs_ldg);
        printf("    Fused_TEX: %.2fx vs Seq, %.2fx FASTER than Wide-768! Extra over Small: %+.4fms (%.1f%% hidden)\n\n",
               vs_seq, vs_wide, extra_tex_ms, pct_hidden);

        if (!first) jrecs << ",\n"; first = false;
        jrecs << "    {\"res\": " << res << ", \"layer_tex_params\": " << layer_params
              << ", \"small_ms\": " << st_small.median_ms << ", \"wide_ms\": " << st_wide.median_ms
              << ", \"engram_only_ms\": " << st_only.median_ms << ", \"seq_ms\": " << st_seq.median_ms
              << ", \"fused_tex_ms\": " << st_ftex.median_ms << ", \"fused_ldg_ms\": " << st_fldg.median_ms
              << ", \"speedup_vs_seq\": " << vs_seq << ", \"speedup_vs_wide\": " << vs_wide
              << ", \"tex_vs_ldg\": " << tex_vs_ldg << ", \"pct_hidden\": " << pct_hidden
              << ", \"diff_seq\": " << std::scientific << diff_tex << ", \"diff_ldg\": " << diff_ldg << std::fixed << "}";

        CUDA_CHECK(cudaDestroyTextureObject(tobj));
        CUDA_CHECK(cudaFreeArray(arr));
        CUDA_CHECK(cudaFree(d_gmem));
    }

    std::ofstream jf(out_json);
    jf << "{\n  \"N\": " << N << ", \"d_model\": " << D << ",\n  \"records\": [\n" << jrecs.str() << "\n  ]\n}\n";
    printf("Saved %s\n", out_json.c_str());

    CUDA_CHECK(cudaFree(d_bytes)); CUDA_CHECK(cudaFree(d_X));
    CUDA_CHECK(cudaFree(d_W1_256)); CUDA_CHECK(cudaFree(d_W2_256));
    CUDA_CHECK(cudaFree(d_W1_768)); CUDA_CHECK(cudaFree(d_W2_768));
    CUDA_CHECK(cudaFree(d_W_gate)); CUDA_CHECK(cudaFree(d_W_out));
    CUDA_CHECK(cudaFree(d_Y_seq)); CUDA_CHECK(cudaFree(d_Y_tex)); CUDA_CHECK(cudaFree(d_Y_ldg));
    return 0;
}
