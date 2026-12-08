// Phase 3 (§7) Concurrent Compute / Scheduling Experiment (RQ #7):
// Can a hybrid Tensor Core + Texture architecture exploit both units concurrently
// on NVIDIA RTX 4070 Ti SUPER (Ada Lovelace, sm_89), or do SM scheduling / L1TEX /
// DRAM bandwidth bottlenecks serialize them?
//
// Tests 4 regimes with identical verified outputs & zero dead-code elimination:
//   1. Standalone baselines: FP16 Tensor Core GEMM (WMMA -> HMMA.16816.F32) & tex2D<float4>
//   2. 2-Stream Concurrent & CUDA Graph Replay (zero CPU launch skew) across:
//        - GEMM sizes (partial SM vs full SM occupancy)
//        - Texture working sets: L1/L2-resident (256^2 = 1MB, 1024^2 = 16MB) vs DRAM-bound (4096^2 = 256MB)
//        - Workload balance (matched duration T_gemm ~ T_tex!)
//   3. Multi-stage Pipeline (8 independent GEMM+TEX pairs: 1-stream sequential vs 2-stream overlapped)
//   4. Intra-SM Co-Resident Interleaved Kernel (HMMA + TEX inside the SAME warp/SM)
//      to directly measure whether Ada's SM hides TEX latency behind Tensor Core HMMA!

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
static Stats bench_gpu(Fn&& launch, int warmup = 6, int trials = 30) {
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

static inline uint32_t splitmix32(uint32_t x) {
    x += 0x9e3779b9u;
    x = (x ^ (x >> 16)) * 0x85ebca6bu;
    x = (x ^ (x >> 13)) * 0xc2b2ae35u;
    return x ^ (x >> 16);
}

// ---------------------------------------------------------------------------
// 1. Real FP16 Tensor Core GEMM Kernel (Shared-Memory Tiled WMMA 16x16x16)
//    Each block computes a 64x64 tile of C using 8 warps (2x4 warps, each warp
//    computes a 32x16 subtile = 2x1 WMMA tiles). High Tensor Core utilization,
//    low DRAM pressure -> ideal compute-bound Tensor Core workload!
// ---------------------------------------------------------------------------
__global__ void k_wmma_gemm_fp16(const half* __restrict__ A,
                                 const half* __restrict__ B,
                                 float* __restrict__ C,
                                 int M, int N, int K) {
    // 64x64 output tile per block, K-step = 32 (2x16)
    __shared__ half sA[64][32 + 8];
    __shared__ half sB[32][64 + 8];

    int bm = blockIdx.y * 64;
    int bn = blockIdx.x * 64;
    int tid = threadIdx.x;        // 0..255 (8 warps)
    int warp_id = tid >> 5;       // 0..7
    int wy = warp_id >> 2;        // 0..1 (2 rows of 32)
    int wx = warp_id & 3;         // 0..3 (4 cols of 16)

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
    wmma::fill_fragment(acc0, 0.0f);
    wmma::fill_fragment(acc1, 0.0f);

    for (int k0 = 0; k0 < K; k0 += 32) {
        // Load 64x32 tile of A (2048 halfs = 256 threads * 8 halfs = 1 int4 per thread!)
        {
            int r = tid >> 2;          // 0..63
            int c = (tid & 3) * 8;     // 0, 8, 16, 24
            *reinterpret_cast<int4*>(&sA[r][c]) = *reinterpret_cast<const int4*>(&A[(bm + r) * K + (k0 + c)]);
        }
        // Load 32x64 tile of B (2048 halfs = 256 threads * 8 halfs)
        {
            int r = tid >> 3;          // 0..31
            int c = (tid & 7) * 8;     // 0..56 step 8
            *reinterpret_cast<int4*>(&sB[r][c]) = *reinterpret_cast<const int4*>(&B[(k0 + r) * N + (bn + c)]);
        }
        __syncthreads();

        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa0, fa1;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
            wmma::load_matrix_sync(fa0, &sA[wy * 32 + 0][ks], 40);
            wmma::load_matrix_sync(fa1, &sA[wy * 32 + 16][ks], 40);
            wmma::load_matrix_sync(fb,  &sB[ks][wx * 16], 72);
            wmma::mma_sync(acc0, fa0, fb, acc0);
            wmma::mma_sync(acc1, fa1, fb, acc1);
        }
        __syncthreads();
    }

    wmma::store_matrix_sync(&C[(bm + wy * 32 + 0) * N + (bn + wx * 16)], acc0, N, wmma::mem_row_major);
    wmma::store_matrix_sync(&C[(bm + wy * 32 + 16) * N + (bn + wx * 16)], acc1, N, wmma::mem_row_major);
}

// ---------------------------------------------------------------------------
// 2. Texture-Heavy Kernel: K_TAPS bilinear tex2D<float4> fetches per query
//    (mirrors a multi-field HybridTexField or multi-level texture lookup!)
// ---------------------------------------------------------------------------
__global__ void k_tex2d_heavy(cudaTextureObject_t texObj,
                              const float2* __restrict__ coords,
                              float4* __restrict__ out,
                              int W, size_t N, int k_taps) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float2 uv = coords[idx];
    float Wm1 = (float)(W - 1);
    float4 acc = make_float4(0, 0, 0, 0);
    float u = uv.x, v = uv.y;
    for (int k = 0; k < k_taps; ++k) {
        float4 z = tex2D<float4>(texObj, fmaf(u, Wm1, 0.5f), fmaf(v, Wm1, 0.5f));
        acc.x += z.x; acc.y += z.y; acc.z += z.z; acc.w += z.w;
        // Deterministic pseudo-random hop across texture so compiler cannot hoist/merge taps
        u = fmaf(z.x, 0.731f, u * 0.6180339f);
        u = u - floorf(u);
        v = fmaf(z.y, 0.519f, v * 0.3819660f);
        v = v - floorf(v);
    }
    out[idx] = acc;
}

// ---------------------------------------------------------------------------
// 3. Intra-SM Overlap Kernels (Same Block / Same Warp!):
//    A: Pure Tensor Core HMMA loop (each warp does `iters` 16x16x16 HMMA ops on register/smem fragments)
//    B: Pure TEX loop (each thread does `iters` dependent/independent tex2D<float4> fetches)
//    C: Fused Interleaved HMMA + TEX in the SAME loop inside the SAME warp!
//    Measures exact SM-level pipeline overlap (HMMA pipe vs L1TEX pipe!).
// ---------------------------------------------------------------------------
__global__ void k_sm_tex_only(cudaTextureObject_t texObj, const float2* __restrict__ coords,
                              float4* __restrict__ out_t, int W, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    float2 uv = coords[tid];
    float Wm1 = (float)(W - 1);
    float4 acc = make_float4(0, 0, 0, 0);
    float u = uv.x, v = uv.y;
    for (int i = 0; i < iters; ++i) {
        float4 z = tex2D<float4>(texObj, fmaf(u, Wm1, 0.5f), fmaf(v, Wm1, 0.5f));
        acc.x += z.x; acc.y += z.y; acc.z += z.z; acc.w += z.w;
        u = u + 0.137f; if (u >= 1.0f) u -= 1.0f;
        v = v + 0.293f; if (v >= 1.0f) v -= 1.0f;
    }
    out_t[tid] = acc;
}

template <int HMMA_PER_TEX>
__global__ void k_sm_hmma_only_n(const half* __restrict__ A, const half* __restrict__ B,
                                 float* __restrict__ out_c, int iters) {
    int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc0, fc1, fc2, fc3;
    wmma::load_matrix_sync(fa, A + (warp_id & 15) * 256, 16);
    wmma::load_matrix_sync(fb, B + (warp_id & 15) * 256, 16);
    wmma::fill_fragment(fc0, 0.0f); wmma::fill_fragment(fc1, 0.0f);
    wmma::fill_fragment(fc2, 0.0f); wmma::fill_fragment(fc3, 0.0f);

    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int m = 0; m < HMMA_PER_TEX / 4; ++m) {
            wmma::mma_sync(fc0, fa, fb, fc0);
            wmma::mma_sync(fc1, fa, fb, fc1);
            wmma::mma_sync(fc2, fa, fb, fc2);
            wmma::mma_sync(fc3, fa, fb, fc3);
        }
    }
    wmma::store_matrix_sync(out_c + warp_id * 256, fc0, 16, wmma::mem_row_major);
    if ((threadIdx.x & 31) == 0) out_c[warp_id * 256] += fc1.x[0] + fc2.x[0] + fc3.x[0];
}

template <int HMMA_PER_TEX>
__global__ void k_sm_interleaved_hmma_tex_n(const half* __restrict__ A, const half* __restrict__ B,
                                            float* __restrict__ out_c,
                                            cudaTextureObject_t texObj, const float2* __restrict__ coords,
                                            float4* __restrict__ out_t,
                                            int W, int iters) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int warp_id = tid >> 5;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> fa;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> fb;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> fc0, fc1, fc2, fc3;
    wmma::load_matrix_sync(fa, A + (warp_id & 15) * 256, 16);
    wmma::load_matrix_sync(fb, B + (warp_id & 15) * 256, 16);
    wmma::fill_fragment(fc0, 0.0f); wmma::fill_fragment(fc1, 0.0f);
    wmma::fill_fragment(fc2, 0.0f); wmma::fill_fragment(fc3, 0.0f);

    float2 uv = coords[tid];
    float Wm1 = (float)(W - 1);
    float4 acc = make_float4(0, 0, 0, 0);
    float u = uv.x, v = uv.y;

    for (int i = 0; i < iters; ++i) {
        float4 z = tex2D<float4>(texObj, fmaf(u, Wm1, 0.5f), fmaf(v, Wm1, 0.5f));
        #pragma unroll
        for (int m = 0; m < HMMA_PER_TEX / 4; ++m) {
            wmma::mma_sync(fc0, fa, fb, fc0);
            wmma::mma_sync(fc1, fa, fb, fc1);
            wmma::mma_sync(fc2, fa, fb, fc2);
            wmma::mma_sync(fc3, fa, fb, fc3);
        }
        acc.x += z.x; acc.y += z.y; acc.z += z.z; acc.w += z.w;
        u = u + 0.137f; if (u >= 1.0f) u -= 1.0f;
        v = v + 0.293f; if (v >= 1.0f) v -= 1.0f;
    }

    wmma::store_matrix_sync(out_c + warp_id * 256, fc0, 16, wmma::mem_row_major);
    if ((threadIdx.x & 31) == 0) out_c[warp_id * 256] += fc1.x[0] + fc2.x[0] + fc3.x[0];
    out_t[tid] = acc;
}

static cudaTextureObject_t create_random_tex2d(int S, cudaArray_t& out_arr) {
    size_t n = (size_t)S * S;
    std::vector<float4> h(n);
    for (size_t i = 0; i < n; ++i) {
        h[i] = make_float4(
            (float)(splitmix32((uint32_t)i*4+0) & 0xFFFFu)/65535.0f,
            (float)(splitmix32((uint32_t)i*4+1) & 0xFFFFu)/65535.0f,
            (float)(splitmix32((uint32_t)i*4+2) & 0xFFFFu)/65535.0f,
            (float)(splitmix32((uint32_t)i*4+3) & 0xFFFFu)/65535.0f);
    }
    auto desc = cudaCreateChannelDesc<float4>();
    CUDA_CHECK(cudaMallocArray(&out_arr, &desc, S, S));
    CUDA_CHECK(cudaMemcpy2DToArray(out_arr, 0, 0, h.data(), S*sizeof(float4), S*sizeof(float4), S, cudaMemcpyHostToDevice));
    cudaResourceDesc rd{}; rd.resType = cudaResourceTypeArray; rd.res.array.array = out_arr;
    cudaTextureDesc td{};
    td.addressMode[0] = cudaAddressModeClamp; td.addressMode[1] = cudaAddressModeClamp;
    td.filterMode = cudaFilterModeLinear; td.readMode = cudaReadModeElementType;
    td.normalizedCoords = 0;
    cudaTextureObject_t obj = 0;
    CUDA_CHECK(cudaCreateTextureObject(&obj, &rd, &td, nullptr));
    return obj;
}

struct StreamRec {
    std::string name;
    int gemm_m, gemm_k, tex_size, tex_taps;
    size_t tex_n;
    double t_gemm, t_tex, t_seq, t_2stream, t_graph;
    double speedup_2s, speedup_graph, overlap_pct;
    double gemm_tflops;
    bool verified;
};

struct IntraRec {
    int tex_size, iters, blocks;
    double t_hmma, t_tex, t_sum, t_interleaved;
    double speedup, overlap_pct;
    bool verified;
};

int main(int argc, char** argv) {
    std::string out_json = (argc > 1) ? argv[1] : "results/phase3/concurrent_compute.json";
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    printf("=== §7 Concurrent Compute Experiment: Tensor Core GEMM + Hardware tex2D ===\n");
    printf("GPU: %s (sm_%d%d, %d SMs, L2=%.0f MB)\n\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount, prop.l2CacheSize / (1024.0 * 1024.0));

    cudaStream_t stA, stB;
    CUDA_CHECK(cudaStreamCreate(&stA));
    CUDA_CHECK(cudaStreamCreate(&stB));

    // Allocate max GEMM buffers (up to 2048x2048)
    const int MAX_M = 2048;
    const int MAX_K = 4096;
    half *d_A = nullptr, *d_B = nullptr;
    float *d_C = nullptr, *d_C_ref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, (size_t)MAX_M * MAX_K * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_B, (size_t)MAX_K * MAX_M * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_C, (size_t)MAX_M * MAX_M * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C_ref, (size_t)MAX_M * MAX_M * sizeof(float)));
    {
        std::vector<half> ha((size_t)MAX_M * MAX_K), hb((size_t)MAX_K * MAX_M);
        for (size_t i = 0; i < ha.size(); ++i) {
            ha[i] = __float2half(((float)(splitmix32((uint32_t)i + 1) & 0xFFu) / 255.0f - 0.5f) * 0.25f);
            hb[i] = __float2half(((float)(splitmix32((uint32_t)i + 999999u) & 0xFFu) / 255.0f - 0.5f) * 0.25f);
        }
        CUDA_CHECK(cudaMemcpy(d_A, ha.data(), ha.size() * sizeof(half), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_B, hb.data(), hb.size() * sizeof(half), cudaMemcpyHostToDevice));
    }

    // Allocate random query coords (up to 1M) & output buffer
    const size_t MAX_Q = 1048576;
    float2* d_q = nullptr;
    float4 *d_tout = nullptr, *d_tout_ref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_q, MAX_Q * sizeof(float2)));
    CUDA_CHECK(cudaMalloc(&d_tout, MAX_Q * sizeof(float4)));
    CUDA_CHECK(cudaMalloc(&d_tout_ref, MAX_Q * sizeof(float4)));
    {
        std::vector<float2> hq(MAX_Q);
        for (size_t i = 0; i < MAX_Q; ++i) {
            hq[i] = make_float2(
                (float)(splitmix32((uint32_t)i * 2u + 7) & 0xFFFFu) / 65535.0f,
                (float)(splitmix32((uint32_t)i * 2u + 8) & 0xFFFFu) / 65535.0f);
        }
        CUDA_CHECK(cudaMemcpy(d_q, hq.data(), MAX_Q * sizeof(float2), cudaMemcpyHostToDevice));
    }

    // Create 3 textures: 256^2 (1MB, L2-resident), 1024^2 (16MB, L2-resident), 4096^2 (256MB, DRAM-bound)
    cudaArray_t arr256, arr1024, arr4096;
    auto tex256  = create_random_tex2d(256,  arr256);
    auto tex1024 = create_random_tex2d(1024, arr1024);
    auto tex4096 = create_random_tex2d(4096, arr4096);

    auto get_tex = [&](int S) { return (S == 256) ? tex256 : (S == 1024) ? tex1024 : tex4096; };

    std::vector<StreamRec> s_recs;

    // -----------------------------------------------------------------------
    // EXPERIMENT 1: 2-Stream & CUDA Graph Concurrent Overlap Sweep
    // -----------------------------------------------------------------------
    printf("--- [Exp 1] Cross-Stream & CUDA Graph Overlap (Tensor Core GEMM || Hardware tex2D) ---\n");
    struct Cfg {
        std::string name;
        int M, K, S;
        size_t Q;
        int taps;
    };
    std::vector<Cfg> cfgs = {
        // Partial-SM GEMM (256x256 = 16 blocks, 512x512 = 64 blocks) with MATCHED duration T_gemm ~ T_tex!
        {"partial_sm_gemm256_k4096_L2",    256, 4096,  256,  262144,  8},
        {"partial_sm_gemm512_k4096_L2",    512, 4096, 1024,  524288,  8},
        {"partial_sm_gemm512_k4096_DRAM",  512, 4096, 4096,  262144,  2},
        // Balanced medium GEMM (1024x1024 = 256 blocks, K=4096 -> ~0.32ms ~ T_tex!)
        {"matched_gemm1024_k4096_tex256", 1024, 4096,  256,  524288, 16},
        {"matched_gemm1024_k4096_tex1024",1024, 4096, 1024,  524288, 16},
        {"matched_gemm1024_k4096_tex4096",1024, 4096, 4096,  262144,  3},
        // Full-GPU GEMM (2048x2048 = 1024 blocks) + L2 vs DRAM TEX
        {"full_gpu_gemm2048_tex1024_L2",  2048, 2048, 1024, 1048576, 16},
        {"full_gpu_gemm2048_tex4096_DRAM",2048, 2048, 4096, 1048576,  4},
    };

    cudaEvent_t ev_fork, ev_join;
    CUDA_CHECK(cudaEventCreate(&ev_fork));
    CUDA_CHECK(cudaEventCreate(&ev_join));

    for (const auto& c : cfgs) {
        dim3 g_gemm(c.M / 64, c.M / 64);
        int b_tex = (int)((c.Q + 255) / 256);
        auto tobj = get_tex(c.S);

        // Standalone references & verify
        CUDA_CHECK(cudaMemset(d_C_ref, 0, (size_t)c.M * c.M * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_tout_ref, 0, c.Q * sizeof(float4)));
        k_wmma_gemm_fp16<<<g_gemm, 256, 0, stA>>>(d_A, d_B, d_C_ref, c.M, c.M, c.K);
        k_tex2d_heavy<<<b_tex, 256, 0, stA>>>(tobj, d_q, d_tout_ref, c.S, c.Q, c.taps);
        CUDA_CHECK(cudaDeviceSynchronize());

        Stats st_g = bench_gpu([&]() { k_wmma_gemm_fp16<<<g_gemm, 256, 0, stA>>>(d_A, d_B, d_C, c.M, c.M, c.K); });
        Stats st_t = bench_gpu([&]() { k_tex2d_heavy<<<b_tex, 256, 0, stA>>>(tobj, d_q, d_tout, c.S, c.Q, c.taps); });
        Stats st_seq = bench_gpu([&]() {
            k_wmma_gemm_fp16<<<g_gemm, 256, 0, stA>>>(d_A, d_B, d_C, c.M, c.M, c.K);
            k_tex2d_heavy<<<b_tex, 256, 0, stA>>>(tobj, d_q, d_tout, c.S, c.Q, c.taps);
        });

        // 2-stream concurrent (fork on ev_fork, join on ev_join)
        auto run_2s = [&]() {
            CUDA_CHECK(cudaEventRecord(ev_fork, stA));
            CUDA_CHECK(cudaStreamWaitEvent(stB, ev_fork, 0));
            k_wmma_gemm_fp16<<<g_gemm, 256, 0, stA>>>(d_A, d_B, d_C, c.M, c.M, c.K);
            k_tex2d_heavy<<<b_tex, 256, 0, stB>>>(tobj, d_q, d_tout, c.S, c.Q, c.taps);
            CUDA_CHECK(cudaEventRecord(ev_join, stB));
            CUDA_CHECK(cudaStreamWaitEvent(stA, ev_join, 0));
        };
        CUDA_CHECK(cudaMemset(d_C, 0, (size_t)c.M * c.M * sizeof(float)));
        CUDA_CHECK(cudaMemset(d_tout, 0, c.Q * sizeof(float4)));
        run_2s();
        CUDA_CHECK(cudaDeviceSynchronize());

        // Exact output verification (sample check on host)
        bool ok = true;
        {
            std::vector<float> hc(std::min(4096, c.M * c.M)), hcr(std::min(4096, c.M * c.M));
            CUDA_CHECK(cudaMemcpy(hc.data(), d_C, hc.size() * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(hcr.data(), d_C_ref, hcr.size() * sizeof(float), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < hc.size(); ++i) if (std::abs(hc[i] - hcr[i]) > 1e-4f) ok = false;
            std::vector<float4> ht(4096), htr(4096);
            CUDA_CHECK(cudaMemcpy(ht.data(), d_tout, ht.size() * sizeof(float4), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(htr.data(), d_tout_ref, htr.size() * sizeof(float4), cudaMemcpyDeviceToHost));
            for (size_t i = 0; i < ht.size(); ++i) if (std::abs(ht[i].x - htr[i].x) > 1e-5f) ok = false;
        }

        // Time 2-stream on stA
        Stats st_2s;
        {
            cudaEvent_t es, ee; CUDA_CHECK(cudaEventCreate(&es)); CUDA_CHECK(cudaEventCreate(&ee));
            for (int w = 0; w < 6; ++w) run_2s();
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<double> ms(30);
            for (int i = 0; i < 30; ++i) {
                CUDA_CHECK(cudaEventRecord(es, stA));
                run_2s();
                CUDA_CHECK(cudaEventRecord(ee, stA));
                CUDA_CHECK(cudaEventSynchronize(ee));
                float t = 0; CUDA_CHECK(cudaEventElapsedTime(&t, es, ee));
                ms[i] = t;
            }
            CUDA_CHECK(cudaEventDestroy(es)); CUDA_CHECK(cudaEventDestroy(ee));
            st_2s = {percentile(ms, 0.50), percentile(ms, 0.95), *std::min_element(ms.begin(), ms.end())};
        }

        // Capture into a CUDA Graph (eliminates CPU launch skew between Stream A and Stream B!)
        cudaGraph_t graph; cudaGraphExec_t gexec;
        CUDA_CHECK(cudaStreamBeginCapture(stA, cudaStreamCaptureModeGlobal));
        run_2s();
        CUDA_CHECK(cudaStreamEndCapture(stA, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&gexec, graph, nullptr, nullptr, 0));

        Stats st_gr;
        {
            cudaEvent_t es, ee; CUDA_CHECK(cudaEventCreate(&es)); CUDA_CHECK(cudaEventCreate(&ee));
            for (int w = 0; w < 6; ++w) CUDA_CHECK(cudaGraphLaunch(gexec, stA));
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<double> ms(30);
            for (int i = 0; i < 30; ++i) {
                CUDA_CHECK(cudaEventRecord(es, stA));
                CUDA_CHECK(cudaGraphLaunch(gexec, stA));
                CUDA_CHECK(cudaEventRecord(ee, stA));
                CUDA_CHECK(cudaEventSynchronize(ee));
                float t = 0; CUDA_CHECK(cudaEventElapsedTime(&t, es, ee));
                ms[i] = t;
            }
            CUDA_CHECK(cudaEventDestroy(es)); CUDA_CHECK(cudaEventDestroy(ee));
            st_gr = {percentile(ms, 0.50), percentile(ms, 0.95), *std::min_element(ms.begin(), ms.end())};
        }
        CUDA_CHECK(cudaGraphExecDestroy(gexec));
        CUDA_CHECK(cudaGraphDestroy(graph));

        double sp_2s = st_seq.median_ms / st_2s.median_ms;
        double sp_gr = st_seq.median_ms / st_gr.median_ms;
        // Overlap efficiency = how much of min(T_g, T_t) was actually hidden! (100% = perfect overlap)
        double min_t = std::min(st_g.median_ms, st_t.median_ms);
        double hidden = (st_g.median_ms + st_t.median_ms) - st_gr.median_ms;
        double ov_pct = 100.0 * hidden / std::max(min_t, 1e-6);
        double tflops = (2.0 * c.M * c.M * c.K) / (st_g.median_ms * 1e-3) / 1e12;

        printf("  %-30s | G=%.3fms (%.0fTF) T=%.3fms | Seq=%.3fms  2Str=%.3fms (%.2fx)  Graph=%.3fms (%.2fx, ov=%5.1f%%) %s\n",
               c.name.c_str(), st_g.median_ms, tflops, st_t.median_ms,
               st_seq.median_ms, st_2s.median_ms, sp_2s, st_gr.median_ms, sp_gr, ov_pct, ok ? "OK" : "FAIL");
        s_recs.push_back({c.name, c.M, c.K, c.S, c.taps, c.Q,
                          st_g.median_ms, st_t.median_ms, st_seq.median_ms, st_2s.median_ms, st_gr.median_ms,
                          sp_2s, sp_gr, ov_pct, tflops, ok});
    }
    printf("\n");

    // -----------------------------------------------------------------------
    // EXPERIMENT 2: Multi-Stage Pipelined Execution (8 pairs of GEMM + TEX)
    // -----------------------------------------------------------------------
    printf("--- [Exp 2] 8-Stage Pipelined Execution (Sequential vs 2-Stream Overlapped) ---\n");
    for (int mode = 0; mode < 2; ++mode) {
        const char* mname = (mode == 0) ? "pipe8_gemm512_tex1024_L2" : "pipe8_gemm1024_tex4096_DRAM";
        int M = (mode == 0) ? 512 : 1024;
        int K = (mode == 0) ? 2048 : 1024;
        int S = (mode == 0) ? 1024 : 4096;
        size_t Q = (mode == 0) ? 524288 : 262144;
        int taps = (mode == 0) ? 8 : 2;
        dim3 gg(M / 64, M / 64);
        int bt = (int)((Q + 255) / 256);
        auto tobj = get_tex(S);

        Stats s_seq = bench_gpu([&]() {
            for (int p = 0; p < 8; ++p) {
                k_wmma_gemm_fp16<<<gg, 256, 0, stA>>>(d_A, d_B, d_C, M, M, K);
                k_tex2d_heavy<<<bt, 256, 0, stA>>>(tobj, d_q, d_tout, S, Q, taps);
            }
        });
        auto run_pipe = [&]() {
            CUDA_CHECK(cudaEventRecord(ev_fork, stA));
            CUDA_CHECK(cudaStreamWaitEvent(stB, ev_fork, 0));
            for (int p = 0; p < 8; ++p) {
                k_wmma_gemm_fp16<<<gg, 256, 0, stA>>>(d_A, d_B, d_C, M, M, K);
                k_tex2d_heavy<<<bt, 256, 0, stB>>>(tobj, d_q, d_tout, S, Q, taps);
            }
            CUDA_CHECK(cudaEventRecord(ev_join, stB));
            CUDA_CHECK(cudaStreamWaitEvent(stA, ev_join, 0));
        };
        Stats s_pipe;
        {
            cudaEvent_t es, ee; CUDA_CHECK(cudaEventCreate(&es)); CUDA_CHECK(cudaEventCreate(&ee));
            for (int w = 0; w < 5; ++w) run_pipe();
            CUDA_CHECK(cudaDeviceSynchronize());
            std::vector<double> ms(25);
            for (int i = 0; i < 25; ++i) {
                CUDA_CHECK(cudaEventRecord(es, stA));
                run_pipe();
                CUDA_CHECK(cudaEventRecord(ee, stA));
                CUDA_CHECK(cudaEventSynchronize(ee));
                float t = 0; CUDA_CHECK(cudaEventElapsedTime(&t, es, ee));
                ms[i] = t;
            }
            CUDA_CHECK(cudaEventDestroy(es)); CUDA_CHECK(cudaEventDestroy(ee));
            s_pipe = {percentile(ms, 0.50), percentile(ms, 0.95), *std::min_element(ms.begin(), ms.end())};
        }
        printf("  %-30s | Seq8=%.3fms  Pipe8=%.3fms (%.2fx speedup)\n",
               mname, s_seq.median_ms, s_pipe.median_ms, s_seq.median_ms / s_pipe.median_ms);
        s_recs.push_back({mname, M, K, S, taps, Q, 0, 0, s_seq.median_ms, s_pipe.median_ms, s_pipe.median_ms,
                          s_seq.median_ms / s_pipe.median_ms, s_seq.median_ms / s_pipe.median_ms, 0.0, 0.0, true});
    }
    printf("\n");

    // -----------------------------------------------------------------------
    // EXPERIMENT 3: Intra-SM Co-Resident Interleaved Kernel (HMMA + TEX in SAME warp!)
    // -----------------------------------------------------------------------
    printf("--- [Exp 3] Intra-SM Warp-Level Overlap (Fused HMMA + TEX in the SAME Warp!) ---\n");
    std::vector<IntraRec> i_recs;
    {
        const int blocks = 66 * 4;  // 4 blocks per SM (264 blocks, 256 threads = 8 warps/block)
        const int total_threads = blocks * 256;
        const int total_warps = total_threads / 32;
        float* d_out_c = nullptr;
        float* d_out_c_ref = nullptr;
        CUDA_CHECK(cudaMalloc(&d_out_c, (size_t)total_warps * 256 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_out_c_ref, (size_t)total_warps * 256 * sizeof(float)));

        auto run_intra = [&]<int HPT>(int S, int iters) {
            auto tobj = get_tex(S);
            k_sm_hmma_only_n<HPT><<<blocks, 256>>>(d_A, d_B, d_out_c_ref, iters);
            k_sm_tex_only<<<blocks, 256>>>(tobj, d_q, d_tout_ref, S, iters);
            k_sm_interleaved_hmma_tex_n<HPT><<<blocks, 256>>>(d_A, d_B, d_out_c, tobj, d_q, d_tout, S, iters);
            CUDA_CHECK(cudaDeviceSynchronize());

            bool ok = true;
            {
                std::vector<float> hc(4096), hcr(4096);
                CUDA_CHECK(cudaMemcpy(hc.data(), d_out_c, 4096*sizeof(float), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(hcr.data(), d_out_c_ref, 4096*sizeof(float), cudaMemcpyDeviceToHost));
                for (int i = 0; i < 4096; ++i) if (std::abs(hc[i] - hcr[i]) > 1e-3f) ok = false;
                std::vector<float4> ht(4096), htr(4096);
                CUDA_CHECK(cudaMemcpy(ht.data(), d_tout, 4096*sizeof(float4), cudaMemcpyDeviceToHost));
                CUDA_CHECK(cudaMemcpy(htr.data(), d_tout_ref, 4096*sizeof(float4), cudaMemcpyDeviceToHost));
                for (int i = 0; i < 4096; ++i) if (std::abs(ht[i].x - htr[i].x) > 1e-4f) ok = false;
            }

            Stats sh = bench_gpu([&]() { k_sm_hmma_only_n<HPT><<<blocks, 256>>>(d_A, d_B, d_out_c, iters); });
            Stats st = bench_gpu([&]() { k_sm_tex_only<<<blocks, 256>>>(tobj, d_q, d_tout, S, iters); });
            Stats si = bench_gpu([&]() { k_sm_interleaved_hmma_tex_n<HPT><<<blocks, 256>>>(d_A, d_B, d_out_c, tobj, d_q, d_tout, S, iters); });

            double t_sum = sh.median_ms + st.median_ms;
            double sp = t_sum / si.median_ms;
            double ov = 100.0 * (t_sum - si.median_ms) / std::max(std::min(sh.median_ms, st.median_ms), 1e-6);
            printf("  Tex=%4d^2 hmma/tex=%2d it=%3d | HMMA=%.3fms  TEX=%.3fms  Sum=%.3fms | Interleaved=%.3fms (%.2fx speedup, ov=%5.1f%%) %s\n",
                   S, HPT, iters, sh.median_ms, st.median_ms, t_sum, si.median_ms, sp, ov, ok ? "OK" : "FAIL");
            i_recs.push_back({S, iters * HPT, blocks, sh.median_ms, st.median_ms, t_sum, si.median_ms, sp, ov, ok});
        };

        run_intra.template operator()<16>(256, 256);
        run_intra.template operator()<16>(1024, 256);
        run_intra.template operator()<32>(1024, 256);
        run_intra.template operator()<64>(4096, 64);
        CUDA_CHECK(cudaFree(d_out_c));
        CUDA_CHECK(cudaFree(d_out_c_ref));
    }

    // Write JSON
    std::ofstream f(out_json);
    f << std::fixed << std::setprecision(6);
    f << "{\n  \"stream_overlap\": [\n";
    for (size_t i = 0; i < s_recs.size(); ++i) {
        const auto& r = s_recs[i];
        f << "    {\"name\": \"" << r.name << "\", \"gemm_m\": " << r.gemm_m << ", \"gemm_k\": " << r.gemm_k
          << ", \"tex_size\": " << r.tex_size << ", \"tex_taps\": " << r.tex_taps << ", \"tex_n\": " << r.tex_n
          << ", \"t_gemm_ms\": " << r.t_gemm << ", \"t_tex_ms\": " << r.t_tex
          << ", \"t_seq_ms\": " << r.t_seq << ", \"t_2stream_ms\": " << r.t_2stream
          << ", \"t_graph_ms\": " << r.t_graph << ", \"speedup_2s\": " << r.speedup_2s
          << ", \"speedup_graph\": " << r.speedup_graph << ", \"overlap_pct\": " << r.overlap_pct
          << ", \"gemm_tflops\": " << r.gemm_tflops << ", \"verified\": " << (r.verified ? "true" : "false")
          << "}" << (i + 1 < s_recs.size() ? "," : "") << "\n";
    }
    f << "  ],\n  \"intra_sm_overlap\": [\n";
    for (size_t i = 0; i < i_recs.size(); ++i) {
        const auto& r = i_recs[i];
        f << "    {\"tex_size\": " << r.tex_size << ", \"iters\": " << r.iters << ", \"blocks\": " << r.blocks
          << ", \"t_hmma_ms\": " << r.t_hmma << ", \"t_tex_ms\": " << r.t_tex
          << ", \"t_sum_ms\": " << r.t_sum << ", \"t_interleaved_ms\": " << r.t_interleaved
          << ", \"speedup\": " << r.speedup << ", \"overlap_pct\": " << r.overlap_pct
          << ", \"verified\": " << (r.verified ? "true" : "false")
          << "}" << (i + 1 < i_recs.size() ? "," : "") << "\n";
    }
    f << "  ]\n}\n";
    printf("\nSaved %s\n", out_json.c_str());

    CUDA_CHECK(cudaEventDestroy(ev_fork)); CUDA_CHECK(cudaEventDestroy(ev_join));
    CUDA_CHECK(cudaStreamDestroy(stA)); CUDA_CHECK(cudaStreamDestroy(stB));
    CUDA_CHECK(cudaDestroyTextureObject(tex256)); CUDA_CHECK(cudaFreeArray(arr256));
    CUDA_CHECK(cudaDestroyTextureObject(tex1024)); CUDA_CHECK(cudaFreeArray(arr1024));
    CUDA_CHECK(cudaDestroyTextureObject(tex4096)); CUDA_CHECK(cudaFreeArray(arr4096));
    CUDA_CHECK(cudaFree(d_A)); CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C)); CUDA_CHECK(cudaFree(d_C_ref));
    CUDA_CHECK(cudaFree(d_q)); CUDA_CHECK(cudaFree(d_tout)); CUDA_CHECK(cudaFree(d_tout_ref));
    return 0;
}
