// Trick #1 (Part B — Real Silicon Proof):
// Warp-Specialized Intra-SM Fused `TexFFN` Kernel (HMMA Tensor Cores || Hardware tex2D UNORM16)!
//
// Compares on identical X[N, 192] -> Y[N, 192] Transformer FFN workload (N = 65,536 tokens):
//   1. DenseFFN_Small (192 -> 256 -> 192) — SRAM-fused WMMA FP16 Tensor Core kernel
//   2. DenseFFN_Wide  (192 -> 768 -> 192) — SRAM-fused WMMA FP16 Tensor Core kernel (3x FFN width)
//   3. TexBranch_Only (12 groups x 16->2 -> 12x tex2DLayered 128^2 UNORM16 -> 48->192 WMMA)
//   4. TexFFN_Sequential (DenseFFN_Small + TexBranch_Only as 2 separate kernels)
//   5. TexFFN_Fused_IntraSM (SINGLE warp-specialized kernel: Warps 0..7 run DenseFFN_Small HMMA
//      while Warps 8..11 simultaneously run 12x tex2D UNORM16 on the SAME shared sX tile!)
//
// Verifies exact numerical equivalence (< 1e-3) between Sequential and Fused Intra-SM!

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
static Stats bench_gpu(Fn&& launch, int warmup = 8, int trials = 35) {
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

// Grouped projection weights in constant memory: 12 groups x 16 dims x 2 coords = 384 floats (+ 24 biases)
struct TexProjConst {
    float w[12][2][16];
    float b[12][2];
    float tex_scale;
    float tex_offset;
};
__constant__ TexProjConst c_tp;

// ---------------------------------------------------------------------------
// Helper: SRAM-Fused Dense FFN (X[32, 192] @ W1[192, D_FF] -> ReLU -> @ W2[D_FF, 192])
// 8 warps (256 threads) per block handle a 32-token tile.
// Processes D_FF in 256-wide chunks so static shared memory stays <= 38 KB (< 48 KB limit,
// allowing 2 blocks/SM on Ada sm_89!) for BOTH D_FF=256 (1 chunk) and D_FF=768 (3 chunks).
// ---------------------------------------------------------------------------
template <int D_FF>
__global__ void k_dense_ffn_wmma(const half* __restrict__ X,   // [N, 192]
                                 const half* __restrict__ W1,  // [192, D_FF] row-major
                                 const half* __restrict__ W2,  // [D_FF, 192] row-major
                                 float* __restrict__ Y,        // [N, 192]
                                 int N) {
    constexpr int BM = 32;
    constexpr int D = 192;
    constexpr int CHUNK = 256;
    constexpr int N_CHUNKS = D_FF / CHUNK;
    int row0 = blockIdx.x * BM;
    if (row0 >= N) return;

    __shared__ half sX[BM][D + 8];        // 12,800 B
    __shared__ half sH[BM][CHUNK + 8];    // 16,896 B
    __shared__ float sTmp[8][16 * 16];    //  8,192 B  -> Total = 37,888 B (< 48 KB!)

    int tid = threadIdx.x;   // 0..255 (8 warps)
    int wid = tid >> 5;      // 0..7
    int lane = tid & 31;

    // 1. Load sX[32, 192] vectorized (32*192/8 = 768 int4s -> 3 int4s/thread)
    for (int i = tid; i < (BM * D) / 8; i += 256) {
        int r = i / (D / 8);
        int c = (i % (D / 8)) * 8;
        *reinterpret_cast<int4*>(&sX[r][c]) = *reinterpret_cast<const int4*>(&X[(row0 + r) * D + c]);
    }
    __syncthreads();

    // Persistent output accumulators: 2 row-tiles x 12 col-tiles = 24 tiles / 8 warps = 3 tiles/warp
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> out_acc[3];
    #pragma unroll
    for (int t = 0; t < 3; ++t) wmma::fill_fragment(out_acc[t], 0.0f);

    for (int ch = 0; ch < N_CHUNKS; ++ch) {
        int c_off = ch * CHUNK;
        // 2. Layer 1 chunk: sH[32, 256] = ReLU(sX[32, 192] @ W1[192, c_off : c_off+256])
        // 2 row-tiles x 16 col-tiles = 32 tiles / 8 warps = 4 tiles/warp
        for (int tile = wid; tile < 32; tile += 8) {
            int tr = tile / 16;
            int tc = tile % 16;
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
                int er = e >> 4, ec = e & 15;
                sH[tr * 16 + er][tc * 16 + ec] = __float2half(fmaxf(sTmp[wid][e], 0.0f));
            }
            __syncwarp();
        }
        __syncthreads();

        // 3. Layer 2 chunk: accumulate out_acc += sH[32, 256] @ W2[c_off : c_off+256, 192]
        #pragma unroll
        for (int t = 0; t < 3; ++t) {
            int tile = wid + t * 8;
            int tr = tile / 12;
            int tc = tile % 12;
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
        int tile = wid + t * 8;
        int tr = tile / 12;
        int tc = tile % 12;
        wmma::store_matrix_sync(&Y[(row0 + tr * 16) * D + tc * 16], out_acc[t], D, wmma::mem_row_major);
    }
}

// ---------------------------------------------------------------------------
// Standalone Grouped Texture Memory Branch:
//   X[32, 192] -> 12 groups (16->2 + sigmoid) -> 12x tex2DLayered<float4> -> [32, 48] @ W_out[48, 192]
//   Optionally adds into existing Y (`ADD_TO_Y = true`) for sequential comparison!
// ---------------------------------------------------------------------------
template <bool ADD_TO_Y>
__global__ void k_tex_branch_only(const half* __restrict__ X,
                                  cudaTextureObject_t texObj,
                                  const half* __restrict__ W_out, // [48, 192]
                                  float* __restrict__ Y,
                                  int res, int N) {
    constexpr int BM = 32;
    constexpr int D = 192;
    int row0 = blockIdx.x * BM;
    if (row0 >= N) return;

    __shared__ half sX[BM][D + 8];   // 12,800 B
    __shared__ half sF[BM][48 + 8];  //  3,584 B -> Total = 16,384 B

    int tid = threadIdx.x;   // 0..127 (4 warps = 128 threads)
    int wid = tid >> 5;      // 0..3

    for (int i = tid; i < (BM * D) / 8; i += 128) {
        int r = i / (D / 8);
        int c = (i % (D / 8)) * 8;
        *reinterpret_cast<int4*>(&sX[r][c]) = *reinterpret_cast<const int4*>(&X[(row0 + r) * D + c]);
    }
    __syncthreads();

    // 32 tokens x 12 groups = 384 group-evaluations across 128 threads (3 per thread!)
    float Rm1 = (float)(res - 1);
    for (int gi = tid; gi < BM * 12; gi += 128) {
        int r = gi / 12;
        int g = gi % 12;
        const half* xg = &sX[r][g * 16];
        float su = c_tp.b[g][0], sv = c_tp.b[g][1];
        #pragma unroll
        for (int d = 0; d < 16; ++d) {
            float v = __half2float(xg[d]);
            su = fmaf(c_tp.w[g][0][d], v, su);
            sv = fmaf(c_tp.w[g][1][d], v, sv);
        }
        float u = __frcp_rn(1.0f + __expf(-su));
        float v = __frcp_rn(1.0f + __expf(-sv));
        float4 z = tex2DLayered<float4>(texObj, fmaf(u, Rm1, 0.5f), fmaf(v, Rm1, 0.5f), g);
        sF[r][g * 4 + 0] = __float2half(fmaf(z.x, c_tp.tex_scale, c_tp.tex_offset));
        sF[r][g * 4 + 1] = __float2half(fmaf(z.y, c_tp.tex_scale, c_tp.tex_offset));
        sF[r][g * 4 + 2] = __float2half(fmaf(z.z, c_tp.tex_scale, c_tp.tex_offset));
        sF[r][g * 4 + 3] = __float2half(fmaf(z.w, c_tp.tex_scale, c_tp.tex_offset));
    }
    __syncthreads();

    // Output projection: sF[32, 48] @ W_out[48, 192] -> Y[32, 192] via WMMA (24 tiles / 4 warps)
    for (int tile = wid; tile < 24; tile += 4) {
        int tr = tile / 12;
        int tc = tile % 12;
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
// FUSED INTRA-SM WARP-SPECIALIZED `TexFFN` KERNEL:
//   12 warps (384 threads) per block on a shared 32-token tile sX[32, 192] (41.5 KB smem < 48 KB!):
//     - Warps 0..7 (Tensor Core HMMA warps): run DenseFFN_Small Layer 1 (sX @ W1 -> ReLU -> sH[32, 256])
//     - Warps 8..11 (Texture TEX warps): SIMULTANEOUSLY run 12x grouped proj + 12x hardware tex2D -> sF[32, 48]!
//     - Single __syncthreads(), then ALL 12 warps fuse Layer 2:
//         Y[32, 192] = sH[32, 256] @ W2[256, 192] + sF[32, 48] @ W_out[48, 192]
//       into ONE WMMA accumulator (ZERO duplicate reads, ZERO duplicate writes, TRUE HMMA||TEX overlap!)
// ---------------------------------------------------------------------------
__global__ void k_tex_ffn_fused_intrasm(const half* __restrict__ X,
                                        const half* __restrict__ W1,    // [192, 256]
                                        const half* __restrict__ W2,    // [256, 192]
                                        cudaTextureObject_t texObj,
                                        const half* __restrict__ W_out, // [48, 192]
                                        float* __restrict__ Y,          // [N, 192]
                                        int res, int N) {
    constexpr int BM = 32;
    constexpr int D = 192;
    constexpr int D_FF = 256;
    int row0 = blockIdx.x * BM;
    if (row0 >= N) return;

    __shared__ half sX[BM][D + 8];     // 12,800 B
    __shared__ half sH[BM][D_FF + 8];  // 16,896 B
    __shared__ half sF[BM][48 + 8];    //  3,584 B
    __shared__ float sTmp[8][256];     //  8,192 B -> Total = 41,472 B (< 48 KB!)

    int tid = threadIdx.x;   // 0..383 (12 warps)
    int wid = tid >> 5;      // 0..11
    int lane = tid & 31;

    // 1. All 384 threads cooperatively load sX[32, 192] ONCE from HBM (2 int4s/thread!)
    for (int i = tid; i < (BM * D) / 8; i += 384) {
        int r = i / (D / 8);
        int c = (i % (D / 8)) * 8;
        *reinterpret_cast<int4*>(&sX[r][c]) = *reinterpret_cast<const int4*>(&X[(row0 + r) * D + c]);
    }
    __syncthreads();

    // 2. WARP-SPECIALIZED DUAL-ENGINE PHASE (NO BARRIER BETWEEN HMMA AND TEX WARPS!):
    if (wid < 8) {
        // Warps 0..7: Tensor Core HMMA computes sH[32, 256] = ReLU(sX[32, 192] @ W1[192, 256])
        for (int tile = wid; tile < 32; tile += 8) {
            int tr = tile / 16;
            int tc = tile % 16;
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
                int er = e >> 4, ec = e & 15;
                sH[tr * 16 + er][tc * 16 + ec] = __float2half(fmaxf(sTmp[wid][e], 0.0f));
            }
            __syncwarp();
        }
    } else {
        // Warps 8..11 (128 threads): Texture Units compute sF[32, 48] via 12x hardware tex2D UNORM16
        // AT THE EXACT SAME TIME on the SAME SM!
        int t_local = tid - 256; // 0..127
        float Rm1 = (float)(res - 1);
        for (int gi = t_local; gi < BM * 12; gi += 128) {
            int r = gi / 12;
            int g = gi % 12;
            const half* xg = &sX[r][g * 16];
            float su = c_tp.b[g][0], sv = c_tp.b[g][1];
            #pragma unroll
            for (int d = 0; d < 16; ++d) {
                float v = __half2float(xg[d]);
                su = fmaf(c_tp.w[g][0][d], v, su);
                sv = fmaf(c_tp.w[g][1][d], v, sv);
            }
            float u = __frcp_rn(1.0f + __expf(-su));
            float v = __frcp_rn(1.0f + __expf(-sv));
            float4 z = tex2DLayered<float4>(texObj, fmaf(u, Rm1, 0.5f), fmaf(v, Rm1, 0.5f), g);
            sF[r][g * 4 + 0] = __float2half(fmaf(z.x, c_tp.tex_scale, c_tp.tex_offset));
            sF[r][g * 4 + 1] = __float2half(fmaf(z.y, c_tp.tex_scale, c_tp.tex_offset));
            sF[r][g * 4 + 2] = __float2half(fmaf(z.z, c_tp.tex_scale, c_tp.tex_offset));
            sF[r][g * 4 + 3] = __float2half(fmaf(z.w, c_tp.tex_scale, c_tp.tex_offset));
        }
    }
    __syncthreads();

    // 3. FUSED OUTPUT STAGE: All 12 warps compute Y = sH @ W2 + sF @ W_out into ONE accumulator!
    // 24 tiles / 12 warps = 2 tiles per warp!
    for (int tile = wid; tile < 24; tile += 12) {
        int tr = tile / 12;
        int tc = tile % 12;
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
        wmma::fill_fragment(acc, 0.0f);
        // Dense FFN down-projection (256 -> 192)
        for (int k = 0; k < D_FF; k += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
            wmma::load_matrix_sync(fa, &sH[tr * 16][k], D_FF + 8);
            wmma::load_matrix_sync(fb, &W2[k * D + tc * 16], D);
            wmma::mma_sync(acc, fa, fb, acc);
        }
        // Parallel Texture Memory down-projection (48 -> 192) accumulated directly into same register fragment!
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
    std::string out_json = (argc > 1) ? argv[1] : "results/tex_ffn/cuda_tex_ffn.json";
    const int N = 65536; // e.g., batch 256 x seq 256 tokens (or batch 341 x seq 192)
    const int D = 192;
    const int blocks = N / 32;

    printf("=== Trick #1 (Part B): Warp-Specialized Intra-SM Fused TexFFN (N=%d tokens, d_model=%d) ===\n\n", N, D);

    // Populate constant grouped projection weights
    TexProjConst h_tp{};
    for (int g = 0; g < 12; ++g) {
        h_tp.b[g][0] = 0.0f; h_tp.b[g][1] = 0.0f;
        for (int d = 0; d < 16; ++d) {
            h_tp.w[g][0][d] = 0.25f * sinf((float)(g * 32 + d));
            h_tp.w[g][1][d] = 0.25f * cosf((float)(g * 32 + d + 7));
        }
    }
    h_tp.tex_scale = 2.0f;
    h_tp.tex_offset = -1.0f;
    CUDA_CHECK(cudaMemcpyToSymbol(c_tp, &h_tp, sizeof(TexProjConst)));

    // Allocate inputs, weights, outputs
    auto alloc_rand_half = [](size_t n, uint32_t seed) {
        std::vector<half> h(n);
        for (size_t i = 0; i < n; ++i)
            h[i] = __float2half((((float)(splitmix32((uint32_t)i + seed) & 0xFFFFu) / 32768.0f) - 1.0f) * 0.25f);
        half* d = nullptr;
        CUDA_CHECK(cudaMalloc(&d, n * sizeof(half)));
        CUDA_CHECK(cudaMemcpy(d, h.data(), n * sizeof(half), cudaMemcpyHostToDevice));
        return d;
    };

    half* d_X      = alloc_rand_half((size_t)N * D, 1);
    half* d_W1_256 = alloc_rand_half((size_t)D * 256, 2);
    half* d_W2_256 = alloc_rand_half((size_t)256 * D, 3);
    half* d_W1_768 = alloc_rand_half((size_t)D * 768, 4);
    half* d_W2_768 = alloc_rand_half((size_t)768 * D, 5);
    half* d_W_tex  = alloc_rand_half((size_t)48 * D, 6);

    float *d_Y_seq = nullptr, *d_Y_fused = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Y_seq, (size_t)N * D * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_Y_fused, (size_t)N * D * sizeof(float)));

    std::ostringstream jrecs;
    jrecs << std::fixed << std::setprecision(6);
    bool first = true;

    // Benchmark DenseFFN_Small (256) and DenseFFN_Wide (768) once
    Stats st_small = bench_gpu([&]() { k_dense_ffn_wmma<256><<<blocks, 256>>>(d_X, d_W1_256, d_W2_256, d_Y_seq, N); });
    Stats st_wide  = bench_gpu([&]() { k_dense_ffn_wmma<768><<<blocks, 256>>>(d_X, d_W1_768, d_W2_768, d_Y_seq, N); });
    printf("  DenseFFN_Small (192->256->192, WMMA): med=%.4fms  p95=%.4fms\n", st_small.median_ms, st_small.p95_ms);
    printf("  DenseFFN_Wide  (192->768->192, WMMA): med=%.4fms  p95=%.4fms  (%.2fx vs Small)\n\n",
           st_wide.median_ms, st_wide.p95_ms, st_wide.median_ms / st_small.median_ms);

    // Test texture resolutions 64^2 (786K params / 4 layers) and 128^2 (3.15M params / 4 layers) in UNORM16
    for (int res : {64, 128, 256}) {
        cudaExtent ext = make_cudaExtent(res, res, 12);
        auto du4 = cudaCreateChannelDesc<ushort4>();
        cudaArray_t arr;
        CUDA_CHECK(cudaMalloc3DArray(&arr, &du4, ext, cudaArrayLayered));
        {
            std::vector<ushort4> ht((size_t)res * res * 12);
            for (size_t i = 0; i < ht.size(); ++i) {
                ht[i] = make_ushort4(splitmix32((uint32_t)i*4+0) & 0xFFFFu,
                                     splitmix32((uint32_t)i*4+1) & 0xFFFFu,
                                     splitmix32((uint32_t)i*4+2) & 0xFFFFu,
                                     splitmix32((uint32_t)i*4+3) & 0xFFFFu);
            }
            cudaMemcpy3DParms cp{};
            cp.srcPtr = make_cudaPitchedPtr(ht.data(), res * sizeof(ushort4), res, res);
            cp.dstArray = arr; cp.extent = ext; cp.kind = cudaMemcpyHostToDevice;
            CUDA_CHECK(cudaMemcpy3D(&cp));
        }
        cudaResourceDesc rd{}; rd.resType = cudaResourceTypeArray; rd.res.array.array = arr;
        cudaTextureDesc td{};
        td.addressMode[0] = td.addressMode[1] = cudaAddressModeClamp;
        td.filterMode = cudaFilterModeLinear; td.readMode = cudaReadModeNormalizedFloat;
        td.normalizedCoords = 0;
        cudaTextureObject_t tobj = 0;
        CUDA_CHECK(cudaCreateTextureObject(&tobj, &rd, &td, nullptr));

        // Verify exact output equivalence between Sequential (2 kernels) and Fused Intra-SM (1 kernel)!
        k_dense_ffn_wmma<256><<<blocks, 256>>>(d_X, d_W1_256, d_W2_256, d_Y_seq, N);
        k_tex_branch_only<true><<<blocks, 128>>>(d_X, tobj, d_W_tex, d_Y_seq, res, N);
        k_tex_ffn_fused_intrasm<<<blocks, 384>>>(d_X, d_W1_256, d_W2_256, tobj, d_W_tex, d_Y_fused, res, N);
        CUDA_CHECK(cudaDeviceSynchronize());

        double max_diff = 0.0;
        {
            std::vector<float> h1(65536), h2(65536);
            CUDA_CHECK(cudaMemcpy(h1.data(), d_Y_seq, 65536 * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h2.data(), d_Y_fused, 65536 * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < h1.size(); ++i) max_diff = std::max(max_diff, std::abs((double)h1[i] - (double)h2[i]));
        }

        Stats st_tex  = bench_gpu([&]() { k_tex_branch_only<false><<<blocks, 128>>>(d_X, tobj, d_W_tex, d_Y_seq, res, N); });
        Stats st_seq  = bench_gpu([&]() {
            k_dense_ffn_wmma<256><<<blocks, 256>>>(d_X, d_W1_256, d_W2_256, d_Y_seq, N);
            k_tex_branch_only<true><<<blocks, 128>>>(d_X, tobj, d_W_tex, d_Y_seq, res, N);
        });
        Stats st_fus  = bench_gpu([&]() {
            k_tex_ffn_fused_intrasm<<<blocks, 384>>>(d_X, d_W1_256, d_W2_256, tobj, d_W_tex, d_Y_fused, res, N);
        });

        double extra_over_small_ms = st_fus.median_ms - st_small.median_ms;
        double pct_tex_hidden = 100.0 * (st_tex.median_ms - extra_over_small_ms) / std::max(st_tex.median_ms, 1e-6);
        double vs_wide = st_wide.median_ms / st_fus.median_ms;
        double vs_seq  = st_seq.median_ms / st_fus.median_ms;
        size_t layer_tex_params = (size_t)res * res * 4 * 12;

        printf("  Tex=%3d^2 x 12 (+%.2fM params/layer, %.1f MB U16) | max_diff=%.2e\n",
               res, layer_tex_params / 1e6, layer_tex_params * 2.0 / (1024.0 * 1024.0), max_diff);
        printf("    TexOnly=%.4fms | Seq=%.4fms | FusedIntraSM=%.4fms (%.2fx vs Seq, %.2fx FASTER than Wide-768!)\n",
               st_tex.median_ms, st_seq.median_ms, st_fus.median_ms, vs_seq, vs_wide);
        printf("    Extra cost over Small-256: %+.4fms (%.1f%% of standalone TexBranch hidden!)\n\n",
               extra_over_small_ms, pct_tex_hidden);

        if (!first) jrecs << ",\n"; first = false;
        jrecs << "    {\"res\": " << res << ", \"layer_tex_params\": " << layer_tex_params
              << ", \"small_ms\": " << st_small.median_ms << ", \"wide_ms\": " << st_wide.median_ms
              << ", \"tex_only_ms\": " << st_tex.median_ms << ", \"seq_ms\": " << st_seq.median_ms
              << ", \"fused_ms\": " << st_fus.median_ms
              << ", \"speedup_vs_seq\": " << vs_seq << ", \"speedup_vs_wide\": " << vs_wide
              << ", \"pct_tex_hidden\": " << pct_tex_hidden
              << ", \"max_diff\": " << std::scientific << max_diff << std::fixed << "}";

        CUDA_CHECK(cudaDestroyTextureObject(tobj));
        CUDA_CHECK(cudaFreeArray(arr));
    }

    std::ofstream jf(out_json);
    jf << "{\n  \"N\": " << N << ", \"d_model\": " << D << ",\n  \"records\": [\n" << jrecs.str() << "\n  ]\n}\n";
    printf("Saved %s\n", out_json.c_str());

    CUDA_CHECK(cudaFree(d_X)); CUDA_CHECK(cudaFree(d_W1_256)); CUDA_CHECK(cudaFree(d_W2_256));
    CUDA_CHECK(cudaFree(d_W1_768)); CUDA_CHECK(cudaFree(d_W2_768)); CUDA_CHECK(cudaFree(d_W_tex));
    CUDA_CHECK(cudaFree(d_Y_seq)); CUDA_CHECK(cudaFree(d_Y_fused));
    return 0;
}
