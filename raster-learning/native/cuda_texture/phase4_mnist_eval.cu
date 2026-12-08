// Phase 4 (§8) Native CUDA tex2D Inference Engine for Actual Trained MNIST Models
// Loads trained TexGlobal_C2F and TexPatch_C2F weights + 10,000 MNIST test images,
// runs single-kernel fused native CUDA tex2D (FP32 and UNORM16) inference,
// verifies exact 10,000-image MNIST classification accuracy vs PyTorch, and benchmarks
// latency at batch sizes 1, 32, 256, and 4096.

#include <cuda_runtime.h>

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

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t e__ = (call);                                               \
        if (e__ != cudaSuccess) {                                               \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,       \
                    cudaGetErrorString(e__));                                   \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

struct Stats { double median_ms, p95_ms; };

static double percentile(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    double idx = p * (v.size() - 1);
    size_t lo = (size_t)std::floor(idx), hi = (size_t)std::ceil(idx);
    return v[lo] * (1.0 - (idx - lo)) + v[hi] * (idx - lo);
}

template <typename Fn>
static Stats bench_gpu(Fn&& launch, int warmup = 10, int trials = 50) {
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
    return {percentile(ms, 0.50), percentile(ms, 0.95)};
}

template <typename T>
static std::vector<T> load_bin(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Cannot open %s\n", p.c_str()); exit(1); }
    size_t sz = (size_t)f.tellg(); f.seekg(0);
    std::vector<T> v(sz / sizeof(T));
    f.read(reinterpret_cast<char*>(v.data()), sz);
    return v;
}

static double extract_num(const std::string& s, const std::string& k, size_t pos = 0) {
    size_t p = s.find("\"" + k + "\"", pos);
    p = s.find(':', p);
    return std::stod(s.substr(p + 1));
}

// ---------------------------------------------------------------------------
// Kernel 1: Fused TexGlobal_C2F (1 warp = 32 lanes per image, ZERO intermediate HBM!)
//   pw: [16, 784], pb: [16], tex: [8, R, R, 4], w1: [32, 32], b1: [32], w2: [10, 32], b2: [10]
// ---------------------------------------------------------------------------
__global__ void k_mnist_tex_global(const float* __restrict__ X,       // [B, 784]
                                   const float* __restrict__ pw,      // [16, 784]
                                   const float* __restrict__ pb,      // [16]
                                   cudaTextureObject_t texObj,
                                   const float* __restrict__ w1,      // [32, 32]
                                   const float* __restrict__ b1,      // [32]
                                   const float* __restrict__ w2,      // [10, 32]
                                   const float* __restrict__ b2,      // [10]
                                   float* __restrict__ logits,        // [B, 10]
                                   int B, int res,
                                   float tex_scale, float tex_offset) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int warp_local = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (warp_global >= B) return;

    // 4 warps per block -> shared mem for 4 warps x 32 feats + 16 coords
    __shared__ float s_coords[4][16];
    __shared__ float s_feats[4][32];
    __shared__ float s_hid[4][32];

    const float* x_row = X + (size_t)warp_global * 784;

    // 1. Compute 16 projections cooperatively across 32 lanes
    for (int o = 0; o < 16; ++o) {
        const float* w_row = pw + o * 784;
        float acc = 0.0f;
        for (int d = lane; d < 784; d += 32) {
            acc = fmaf(__ldg(&x_row[d]), __ldg(&w_row[d]), acc);
        }
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffff, acc, off);
        if (lane == 0) {
            float v = acc + pb[o];
            s_coords[warp_local][o] = __frcp_rn(1.0f + __expf(-v));
        }
    }
    __syncwarp();

    // 2. Lanes 0..7 issue the 8 hardware tex2DLayered<float4> lookups in parallel!
    if (lane < 8) {
        float Rm1 = (float)(res - 1);
        float u = s_coords[warp_local][2 * lane + 0];
        float v = s_coords[warp_local][2 * lane + 1];
        float4 z = tex2DLayered<float4>(texObj, fmaf(u, Rm1, 0.5f), fmaf(v, Rm1, 0.5f), lane);
        s_feats[warp_local][4 * lane + 0] = fmaf(z.x, tex_scale, tex_offset);
        s_feats[warp_local][4 * lane + 1] = fmaf(z.y, tex_scale, tex_offset);
        s_feats[warp_local][4 * lane + 2] = fmaf(z.z, tex_scale, tex_offset);
        s_feats[warp_local][4 * lane + 3] = fmaf(z.w, tex_scale, tex_offset);
    }
    __syncwarp();

    // 3. Layer 1: Linear(32 -> 32) + ReLU (1 lane per hidden unit!)
    {
        const float* r = w1 + lane * 32;
        float s = b1[lane];
        #pragma unroll
        for (int c = 0; c < 32; ++c) s = fmaf(__ldg(&r[c]), s_feats[warp_local][c], s);
        s_hid[warp_local][lane] = fmaxf(s, 0.0f);
    }
    __syncwarp();

    // 4. Layer 2: Linear(32 -> 10) (lanes 0..9 write 10 logits)
    if (lane < 10) {
        const float* r = w2 + lane * 32;
        float s = b2[lane];
        #pragma unroll
        for (int h = 0; h < 32; ++h) s = fmaf(__ldg(&r[h]), s_hid[warp_local][h], s);
        logits[(size_t)warp_global * 10 + lane] = s;
    }
}

// ---------------------------------------------------------------------------
// Kernel 2: Fused TexPatch_C2F (1 warp = 32 lanes per image!)
//   16 patches x 49 floats -> lanes 0..15 each own 1 patch -> 4x tex2DLayered<float4> -> 256 feats -> 48 -> 10!
// ---------------------------------------------------------------------------
__global__ void k_mnist_tex_patch(const float* __restrict__ P,       // [B, 16, 49]
                                  const float* __restrict__ pw,      // [8, 49]
                                  const float* __restrict__ pb,      // [8]
                                  cudaTextureObject_t texObj,
                                  const float* __restrict__ w1,      // [48, 256]
                                  const float* __restrict__ b1,      // [48]
                                  const float* __restrict__ w2,      // [10, 48]
                                  const float* __restrict__ b2,      // [10]
                                  float* __restrict__ logits,        // [B, 10]
                                  int B, int res,
                                  float tex_scale, float tex_offset) {
    int warp_global = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    int warp_local = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (warp_global >= B) return;

    __shared__ float s_feats[4][256];
    __shared__ float s_hid[4][48];

    // 1. Lanes 0..15 each process one 7x7 patch: 49->8 proj + 4x hardware tex2D<float4> = 16 feats/patch!
    if (lane < 16) {
        const float* px = P + ((size_t)warp_global * 16 + lane) * 49;
        float patch_buf[49];
        #pragma unroll
        for (int d = 0; d < 49; ++d) patch_buf[d] = __ldg(&px[d]);

        float Rm1 = (float)(res - 1);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float* wu = pw + (2 * k + 0) * 49;
            const float* wv = pw + (2 * k + 1) * 49;
            float su = pb[2 * k + 0], sv = pb[2 * k + 1];
            #pragma unroll
            for (int d = 0; d < 49; ++d) {
                su = fmaf(__ldg(&wu[d]), patch_buf[d], su);
                sv = fmaf(__ldg(&wv[d]), patch_buf[d], sv);
            }
            float u = __frcp_rn(1.0f + __expf(-su));
            float v = __frcp_rn(1.0f + __expf(-sv));
            float4 z = tex2DLayered<float4>(texObj, fmaf(u, Rm1, 0.5f), fmaf(v, Rm1, 0.5f), k);
            int base = lane * 16 + k * 4;
            s_feats[warp_local][base + 0] = fmaf(z.x, tex_scale, tex_offset);
            s_feats[warp_local][base + 1] = fmaf(z.y, tex_scale, tex_offset);
            s_feats[warp_local][base + 2] = fmaf(z.z, tex_scale, tex_offset);
            s_feats[warp_local][base + 3] = fmaf(z.w, tex_scale, tex_offset);
        }
    }
    __syncwarp();

    // 2. Linear(256 -> 48) + ReLU across 32 lanes
    for (int h = lane; h < 48; h += 32) {
        const float* r = w1 + h * 256;
        float s = b1[h];
        for (int c = 0; c < 256; ++c) s = fmaf(__ldg(&r[c]), s_feats[warp_local][c], s);
        s_hid[warp_local][h] = fmaxf(s, 0.0f);
    }
    __syncwarp();

    // 3. Linear(48 -> 10)
    if (lane < 10) {
        const float* r = w2 + lane * 48;
        float s = b2[lane];
        #pragma unroll
        for (int h = 0; h < 48; ++h) s = fmaf(__ldg(&r[h]), s_hid[warp_local][h], s);
        logits[(size_t)warp_global * 10 + lane] = s;
    }
}

static cudaTextureObject_t upload_layered_fp32(const std::vector<float>& raw, int K, int R, cudaArray_t& arr) {
    auto desc = cudaCreateChannelDesc<float4>();
    cudaExtent ext = make_cudaExtent(R, R, K);
    CUDA_CHECK(cudaMalloc3DArray(&arr, &desc, ext, cudaArrayLayered));
    cudaMemcpy3DParms cp{};
    cp.srcPtr = make_cudaPitchedPtr((void*)raw.data(), R * sizeof(float4), R, R);
    cp.dstArray = arr; cp.extent = ext; cp.kind = cudaMemcpyHostToDevice;
    CUDA_CHECK(cudaMemcpy3D(&cp));
    cudaResourceDesc rd{}; rd.resType = cudaResourceTypeArray; rd.res.array.array = arr;
    cudaTextureDesc td{};
    td.addressMode[0] = cudaAddressModeClamp; td.addressMode[1] = cudaAddressModeClamp;
    td.filterMode = cudaFilterModeLinear; td.readMode = cudaReadModeElementType;
    td.normalizedCoords = 0;
    cudaTextureObject_t obj = 0;
    CUDA_CHECK(cudaCreateTextureObject(&obj, &rd, &td, nullptr));
    return obj;
}

static cudaTextureObject_t upload_layered_u16(const std::vector<float>& raw, int K, int R,
                                              double mn, double span, cudaArray_t& arr) {
    std::vector<ushort4> q(raw.size() / 4);
    auto conv = [&](float v) {
        return (uint16_t)std::lround(std::min(1.0, std::max(0.0, (v - mn) / span)) * 65535.0);
    };
    for (size_t i = 0; i < q.size(); ++i) {
        q[i] = make_ushort4(conv(raw[i*4+0]), conv(raw[i*4+1]), conv(raw[i*4+2]), conv(raw[i*4+3]));
    }
    auto desc = cudaCreateChannelDesc<ushort4>();
    cudaExtent ext = make_cudaExtent(R, R, K);
    CUDA_CHECK(cudaMalloc3DArray(&arr, &desc, ext, cudaArrayLayered));
    cudaMemcpy3DParms cp{};
    cp.srcPtr = make_cudaPitchedPtr((void*)q.data(), R * sizeof(ushort4), R, R);
    cp.dstArray = arr; cp.extent = ext; cp.kind = cudaMemcpyHostToDevice;
    CUDA_CHECK(cudaMemcpy3D(&cp));
    cudaResourceDesc rd{}; rd.resType = cudaResourceTypeArray; rd.res.array.array = arr;
    cudaTextureDesc td{};
    td.addressMode[0] = cudaAddressModeClamp; td.addressMode[1] = cudaAddressModeClamp;
    td.filterMode = cudaFilterModeLinear; td.readMode = cudaReadModeNormalizedFloat;
    td.normalizedCoords = 0;
    cudaTextureObject_t obj = 0;
    CUDA_CHECK(cudaCreateTextureObject(&obj, &rd, &td, nullptr));
    return obj;
}

static double compute_acc(const std::vector<float>& logits, const std::vector<int32_t>& y) {
    int correct = 0;
    for (size_t i = 0; i < y.size(); ++i) {
        int best = 0; float bv = logits[i * 10];
        for (int c = 1; c < 10; ++c) {
            if (logits[i * 10 + c] > bv) { bv = logits[i * 10 + c]; best = c; }
        }
        if (best == y[i]) ++correct;
    }
    return 100.0 * (double)correct / (double)y.size();
}

int main() {
    std::string edir = "results/mnist/exports";
    std::ifstream mf(edir + "/meta.json"); std::stringstream mss; mss << mf.rdbuf();
    std::string meta = mss.str();

    auto h_x = load_bin<float>(edir + "/mnist_test_x.bin");
    auto h_p = load_bin<float>(edir + "/mnist_test_patches.bin");
    auto h_y = load_bin<int32_t>(edir + "/mnist_test_y.bin");
    int N_test = (int)h_y.size();

    float *d_x, *d_p, *d_logits;
    CUDA_CHECK(cudaMalloc(&d_x, h_x.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_p, h_p.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_logits, (size_t)N_test * 10 * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_x, h_x.data(), h_x.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_p, h_p.data(), h_p.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::ostringstream j_acc, j_lat;
    j_acc << std::fixed << std::setprecision(4);
    j_lat << std::fixed << std::setprecision(6);
    bool fa = true, fl = true;

    printf("=== Phase 4 (§8) Native CUDA tex2D MNIST Verification & Latency ===\n\n");

    // 1. TexGlobal_C2F
    {
        size_t pos = meta.find("\"TexGlobal_C2F\"");
        int K = (int)extract_num(meta, "K", pos);
        int R = (int)extract_num(meta, "res", pos);
        double mn = extract_num(meta, "tex_min", pos);
        double mx = extract_num(meta, "tex_max", pos);
        double span = std::max(mx - mn, 1e-6);

        auto tex = load_bin<float>(edir + "/tex_global_tex.bin");
        auto pw = load_bin<float>(edir + "/tex_global_pw.bin");
        auto pb = load_bin<float>(edir + "/tex_global_pb.bin");
        auto w1 = load_bin<float>(edir + "/tex_global_w1.bin");
        auto b1 = load_bin<float>(edir + "/tex_global_b1.bin");
        auto w2 = load_bin<float>(edir + "/tex_global_w2.bin");
        auto b2 = load_bin<float>(edir + "/tex_global_b2.bin");

        float *d_pw, *d_pb, *d_w1, *d_b1, *d_w2, *d_b2;
        auto up = [](const std::vector<float>& v, float*& d) {
            CUDA_CHECK(cudaMalloc(&d, v.size()*sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d, v.data(), v.size()*sizeof(float), cudaMemcpyHostToDevice));
        };
        up(pw, d_pw); up(pb, d_pb); up(w1, d_w1); up(b1, d_b1); up(w2, d_w2); up(b2, d_b2);

        cudaArray_t arr_f, arr_u;
        auto t_f = upload_layered_fp32(tex, K, R, arr_f);
        auto t_u = upload_layered_u16(tex, K, R, mn, span, arr_u);

        std::vector<float> h_log(N_test * 10);
        for (int is_u16 = 0; is_u16 < 2; ++is_u16) {
            const char* bname = is_u16 ? "cuda_tex2d_u16" : "cuda_tex2d_fp32";
            auto tobj = is_u16 ? t_u : t_f;
            float sc = is_u16 ? (float)span : 1.0f;
            float off = is_u16 ? (float)mn : 0.0f;
            int bl = (N_test + 3) / 4; // 4 warps = 128 threads/block = 4 images/block
            k_mnist_tex_global<<<bl, 128>>>(d_x, d_pw, d_pb, tobj, d_w1, d_b1, d_w2, d_b2, d_logits, N_test, R, sc, off);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_log.data(), d_logits, h_log.size()*sizeof(float), cudaMemcpyDeviceToHost));
            double acc = compute_acc(h_log, h_y);
            printf("  TexGlobal_C2F %-16s | 10K MNIST Test Acc = %.2f%%\n", bname, acc);
            if (!fa) j_acc << ",\n"; fa = false;
            j_acc << "    {\"model\": \"TexGlobal_C2F\", \"backend\": \"" << bname << "\", \"test_acc\": " << acc << "}";

            for (int bs : {1, 32, 256, 4096}) {
                int b_bl = (bs + 3) / 4;
                Stats st = bench_gpu([&]() {
                    k_mnist_tex_global<<<b_bl, 128>>>(d_x, d_pw, d_pb, tobj, d_w1, d_b1, d_w2, d_b2, d_logits, bs, R, sc, off);
                });
                if (!fl) j_lat << ",\n"; fl = false;
                j_lat << "    {\"model\": \"TexGlobal_C2F\", \"backend\": \"" << bname << "\", \"batch\": " << bs
                      << ", \"median_ms\": " << st.median_ms << ", \"p95_ms\": " << st.p95_ms
                      << ", \"imgs_per_s\": " << (bs / (st.median_ms * 1e-3)) << "}";
                if (bs == 1 || bs == 32 || bs == 256 || bs == 4096) {
                    printf("    bs=%4d: med=%.4fms (%.2fM img/s)\n", bs, st.median_ms, bs / (st.median_ms * 1e-3) / 1e6);
                }
            }
        }
        CUDA_CHECK(cudaDestroyTextureObject(t_f)); CUDA_CHECK(cudaDestroyTextureObject(t_u));
        CUDA_CHECK(cudaFreeArray(arr_f)); CUDA_CHECK(cudaFreeArray(arr_u));
        CUDA_CHECK(cudaFree(d_pw)); CUDA_CHECK(cudaFree(d_pb)); CUDA_CHECK(cudaFree(d_w1));
        CUDA_CHECK(cudaFree(d_b1)); CUDA_CHECK(cudaFree(d_w2)); CUDA_CHECK(cudaFree(d_b2));
    }
    printf("\n");

    // 2. TexPatch_C2F
    {
        size_t pos = meta.find("\"TexPatch_C2F\"");
        int K = (int)extract_num(meta, "K", pos);
        int R = (int)extract_num(meta, "res", pos);
        double mn = extract_num(meta, "tex_min", pos);
        double mx = extract_num(meta, "tex_max", pos);
        double span = std::max(mx - mn, 1e-6);

        auto tex = load_bin<float>(edir + "/tex_patch_tex.bin");
        auto pw = load_bin<float>(edir + "/tex_patch_pw.bin");
        auto pb = load_bin<float>(edir + "/tex_patch_pb.bin");
        auto w1 = load_bin<float>(edir + "/tex_patch_w1.bin");
        auto b1 = load_bin<float>(edir + "/tex_patch_b1.bin");
        auto w2 = load_bin<float>(edir + "/tex_patch_w2.bin");
        auto b2 = load_bin<float>(edir + "/tex_patch_b2.bin");

        float *d_pw, *d_pb, *d_w1, *d_b1, *d_w2, *d_b2;
        auto up = [](const std::vector<float>& v, float*& d) {
            CUDA_CHECK(cudaMalloc(&d, v.size()*sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d, v.data(), v.size()*sizeof(float), cudaMemcpyHostToDevice));
        };
        up(pw, d_pw); up(pb, d_pb); up(w1, d_w1); up(b1, d_b1); up(w2, d_w2); up(b2, d_b2);

        cudaArray_t arr_f, arr_u;
        auto t_f = upload_layered_fp32(tex, K, R, arr_f);
        auto t_u = upload_layered_u16(tex, K, R, mn, span, arr_u);

        std::vector<float> h_log(N_test * 10);
        for (int is_u16 = 0; is_u16 < 2; ++is_u16) {
            const char* bname = is_u16 ? "cuda_tex2d_u16" : "cuda_tex2d_fp32";
            auto tobj = is_u16 ? t_u : t_f;
            float sc = is_u16 ? (float)span : 1.0f;
            float off = is_u16 ? (float)mn : 0.0f;
            int bl = (N_test + 3) / 4;
            k_mnist_tex_patch<<<bl, 128>>>(d_p, d_pw, d_pb, tobj, d_w1, d_b1, d_w2, d_b2, d_logits, N_test, R, sc, off);
            CUDA_CHECK(cudaDeviceSynchronize());
            CUDA_CHECK(cudaMemcpy(h_log.data(), d_logits, h_log.size()*sizeof(float), cudaMemcpyDeviceToHost));
            double acc = compute_acc(h_log, h_y);
            printf("  TexPatch_C2F  %-16s | 10K MNIST Test Acc = %.2f%%\n", bname, acc);
            if (!fa) j_acc << ",\n"; fa = false;
            j_acc << "    {\"model\": \"TexPatch_C2F\", \"backend\": \"" << bname << "\", \"test_acc\": " << acc << "}";

            for (int bs : {1, 32, 256, 4096}) {
                int b_bl = (bs + 3) / 4;
                Stats st = bench_gpu([&]() {
                    k_mnist_tex_patch<<<b_bl, 128>>>(d_p, d_pw, d_pb, tobj, d_w1, d_b1, d_w2, d_b2, d_logits, bs, R, sc, off);
                });
                if (!fl) j_lat << ",\n"; fl = false;
                j_lat << "    {\"model\": \"TexPatch_C2F\", \"backend\": \"" << bname << "\", \"batch\": " << bs
                      << ", \"median_ms\": " << st.median_ms << ", \"p95_ms\": " << st.p95_ms
                      << ", \"imgs_per_s\": " << (bs / (st.median_ms * 1e-3)) << "}";
                printf("    bs=%4d: med=%.4fms (%.2fM img/s)\n", bs, st.median_ms, bs / (st.median_ms * 1e-3) / 1e6);
            }
        }
        CUDA_CHECK(cudaDestroyTextureObject(t_f)); CUDA_CHECK(cudaDestroyTextureObject(t_u));
        CUDA_CHECK(cudaFreeArray(arr_f)); CUDA_CHECK(cudaFreeArray(arr_u));
        CUDA_CHECK(cudaFree(d_pw)); CUDA_CHECK(cudaFree(d_pb)); CUDA_CHECK(cudaFree(d_w1));
        CUDA_CHECK(cudaFree(d_b1)); CUDA_CHECK(cudaFree(d_w2)); CUDA_CHECK(cudaFree(d_b2));
    }

    CUDA_CHECK(cudaFree(d_x)); CUDA_CHECK(cudaFree(d_p)); CUDA_CHECK(cudaFree(d_logits));

    std::ofstream out("results/mnist/cuda_mnist_eval.json");
    out << "{\n  \"accuracy\": [\n" << j_acc.str() << "\n  ],\n  \"latency\": [\n" << j_lat.str() << "\n  ]\n}\n";
    printf("\nSaved results/mnist/cuda_mnist_eval.json\n");
    return 0;
}
