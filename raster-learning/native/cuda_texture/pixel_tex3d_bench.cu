// Phase 4 (§8) Native CUDA tex3D Verification & Throughput on Trained RGB-Cube Text Texture
// Loads the trained 32^3 x 4 RGB-cube texture + real Shakespeare 3-byte RGB triplets,
// compares native hardware tex3D<float4> (FP32 & UNORM16) vs PyTorch trilinear reference,
// and measures text tokenization throughput (GB/s of UTF-8 text!).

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

template <typename T>
static std::vector<T> load_bin(const std::string& p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "Cannot open %s\n", p.c_str()); exit(1); }
    size_t sz = (size_t)f.tellg(); f.seekg(0);
    std::vector<T> v(sz / sizeof(T));
    f.read(reinterpret_cast<char*>(v.data()), sz);
    return v;
}

static double extract_num(const std::string& s, const std::string& k) {
    size_t p = s.find("\"" + k + "\"");
    p = s.find(':', p);
    return std::stod(s.substr(p + 1));
}

__global__ void k_tex3d_rgb_tokenize(cudaTextureObject_t tex3d,
                                     const float* __restrict__ rgb_coords, // [N, 3] in [0, 1]
                                     float4* __restrict__ out,
                                     int D, size_t N,
                                     float scale, float offset) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float Dm1 = (float)(D - 1);
    float u = fmaf(rgb_coords[idx * 3 + 0], Dm1, 0.5f);
    float v = fmaf(rgb_coords[idx * 3 + 1], Dm1, 0.5f);
    float w = fmaf(rgb_coords[idx * 3 + 2], Dm1, 0.5f);
    float4 z = tex3D<float4>(tex3d, u, v, w);
    out[idx] = make_float4(fmaf(z.x, scale, offset), fmaf(z.y, scale, offset),
                           fmaf(z.z, scale, offset), fmaf(z.w, scale, offset));
}

// Direct raw UTF-8 byte stream -> tex3D (no float coordinate pre-conversion!)
__global__ void k_tex3d_raw_utf8(cudaTextureObject_t tex3d,
                                 const uint8_t* __restrict__ bytes, // [N * 3]
                                 float4* __restrict__ out,
                                 int D, size_t N,
                                 float scale, float offset) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float s = (float)(D - 1) / 255.0f;
    float u = fmaf((float)bytes[idx * 3 + 0], s, 0.5f);
    float v = fmaf((float)bytes[idx * 3 + 1], s, 0.5f);
    float w = fmaf((float)bytes[idx * 3 + 2], s, 0.5f);
    float4 z = tex3D<float4>(tex3d, u, v, w);
    out[idx] = make_float4(fmaf(z.x, scale, offset), fmaf(z.y, scale, offset),
                           fmaf(z.z, scale, offset), fmaf(z.w, scale, offset));
}

template <typename Fn>
static double bench_med_ms(Fn&& fn, int warm = 10, int trials = 40) {
    cudaEvent_t s, e; CUDA_CHECK(cudaEventCreate(&s)); CUDA_CHECK(cudaEventCreate(&e));
    for (int i = 0; i < warm; ++i) fn();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<double> ms(trials);
    for (int i = 0; i < trials; ++i) {
        CUDA_CHECK(cudaEventRecord(s)); fn(); CUDA_CHECK(cudaEventRecord(e));
        CUDA_CHECK(cudaEventSynchronize(e));
        float t = 0; CUDA_CHECK(cudaEventElapsedTime(&t, s, e)); ms[i] = t;
    }
    CUDA_CHECK(cudaEventDestroy(s)); CUDA_CHECK(cudaEventDestroy(e));
    std::sort(ms.begin(), ms.end());
    return ms[trials / 2];
}

int main() {
    std::string dir = "results/pixel_text/exports";
    std::ifstream mf(dir + "/meta.json"); std::stringstream mss; mss << mf.rdbuf();
    std::string meta = mss.str();
    int D = (int)extract_num(meta, "D");
    double mn = extract_num(meta, "min");
    double mx = extract_num(meta, "max");
    double span = std::max(mx - mn, 1e-6);

    auto h_tex = load_bin<float>(dir + "/tex32_rgb.bin");
    auto h_coords = load_bin<float>(dir + "/test_rgb_coords.bin");
    auto h_ref = load_bin<float>(dir + "/tex32_ref_out.bin");
    size_t N = h_coords.size() / 3;

    // Upload FP32 & UNORM16 3D cudaArrays
    cudaExtent ext = make_cudaExtent(D, D, D);
    auto df4 = cudaCreateChannelDesc<float4>();
    auto du4 = cudaCreateChannelDesc<ushort4>();
    cudaArray_t arr_f, arr_u;
    CUDA_CHECK(cudaMalloc3DArray(&arr_f, &df4, ext));
    CUDA_CHECK(cudaMalloc3DArray(&arr_u, &du4, ext));
    {
        cudaMemcpy3DParms cp{};
        cp.srcPtr = make_cudaPitchedPtr((void*)h_tex.data(), D * sizeof(float4), D, D);
        cp.dstArray = arr_f; cp.extent = ext; cp.kind = cudaMemcpyHostToDevice;
        CUDA_CHECK(cudaMemcpy3D(&cp));

        std::vector<ushort4> qu(h_tex.size() / 4);
        auto q16 = [&](float v) { return (uint16_t)std::lround(std::min(1.0, std::max(0.0, (v - mn) / span)) * 65535.0); };
        for (size_t i = 0; i < qu.size(); ++i)
            qu[i] = make_ushort4(q16(h_tex[i*4+0]), q16(h_tex[i*4+1]), q16(h_tex[i*4+2]), q16(h_tex[i*4+3]));
        cp.srcPtr = make_cudaPitchedPtr((void*)qu.data(), D * sizeof(ushort4), D, D);
        cp.dstArray = arr_u;
        CUDA_CHECK(cudaMemcpy3D(&cp));
    }
    auto mk = [](cudaArray_t a, cudaTextureReadMode rm) {
        cudaResourceDesc rd{}; rd.resType = cudaResourceTypeArray; rd.res.array.array = a;
        cudaTextureDesc td{};
        td.addressMode[0] = td.addressMode[1] = td.addressMode[2] = cudaAddressModeClamp;
        td.filterMode = cudaFilterModeLinear; td.readMode = rm; td.normalizedCoords = 0;
        cudaTextureObject_t o = 0; CUDA_CHECK(cudaCreateTextureObject(&o, &rd, &td, nullptr));
        return o;
    };
    auto t_f = mk(arr_f, cudaReadModeElementType);
    auto t_u = mk(arr_u, cudaReadModeNormalizedFloat);

    float* d_coords = nullptr; float4* d_out = nullptr;
    CUDA_CHECK(cudaMalloc(&d_coords, h_coords.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float4)));
    CUDA_CHECK(cudaMemcpy(d_coords, h_coords.data(), h_coords.size() * sizeof(float), cudaMemcpyHostToDevice));

    int bl = (int)((N + 255) / 256);
    std::vector<float4> h_out(N);

    printf("=== Native CUDA tex3D RGB-Cube Verification on Real Shakespeare Byte Triplets (%zu patches) ===\n", N);
    double rms_f = 0, max_f = 0, rms_u = 0, max_u = 0;
    for (int is_u = 0; is_u < 2; ++is_u) {
        k_tex3d_rgb_tokenize<<<bl, 256>>>(is_u ? t_u : t_f, d_coords, d_out, D, N,
                                          is_u ? (float)span : 1.0f, is_u ? (float)mn : 0.0f);
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N * sizeof(float4), cudaMemcpyDeviceToHost));
        double ss = 0, mx_e = 0;
        for (size_t i = 0; i < N; ++i) {
            float v[4] = {h_out[i].x, h_out[i].y, h_out[i].z, h_out[i].w};
            for (int c = 0; c < 4; ++c) {
                double d = std::abs((double)v[c] - (double)h_ref[i * 4 + c]);
                ss += d * d; mx_e = std::max(mx_e, d);
            }
        }
        double rms = std::sqrt(ss / (double)(N * 4));
        if (!is_u) { rms_f = rms; max_f = mx_e; } else { rms_u = rms; max_u = mx_e; }
        printf("  tex3D %-7s vs PyTorch trilinear | rms=%.3e  max_abs=%.3e\n",
               is_u ? "UNORM16" : "FP32", rms, mx_e);
    }

    // Throughput benchmark on 1M RGB triplets = 3 MB of raw UTF-8 text!
    const size_t N_bench = 1048576;
    std::vector<uint8_t> h_bytes(N_bench * 3);
    for (size_t i = 0; i < N_bench * 3; ++i) h_bytes[i] = (uint8_t)std::lround(h_coords[i % h_coords.size()] * 255.0f);
    uint8_t* d_bytes = nullptr; float4* d_bout = nullptr;
    CUDA_CHECK(cudaMalloc(&d_bytes, h_bytes.size()));
    CUDA_CHECK(cudaMalloc(&d_bout, N_bench * sizeof(float4)));
    CUDA_CHECK(cudaMemcpy(d_bytes, h_bytes.data(), h_bytes.size(), cudaMemcpyHostToDevice));

    int bl_b = (int)((N_bench + 255) / 256);
    double ms_f = bench_med_ms([&]() { k_tex3d_raw_utf8<<<bl_b, 256>>>(t_f, d_bytes, d_bout, D, N_bench, 1.0f, 0.0f); });
    double ms_u = bench_med_ms([&]() { k_tex3d_raw_utf8<<<bl_b, 256>>>(t_u, d_bytes, d_bout, D, N_bench, (float)span, (float)mn); });
    double gbps_f = (double)(N_bench * 3) / (ms_f * 1e-3) / 1e9;
    double gbps_u = (double)(N_bench * 3) / (ms_u * 1e-3) / 1e9;
    printf("\n  Raw UTF-8 -> tex3D<float4> (1M triplets = 3.15 MB text):\n");
    printf("    FP32:    %.4f ms (%.1f GB/s UTF-8 text, %.1f G triplets/s)\n", ms_f, gbps_f, N_bench / (ms_f * 1e-3) / 1e9);
    printf("    UNORM16: %.4f ms (%.1f GB/s UTF-8 text, %.1f G triplets/s)\n", ms_u, gbps_u, N_bench / (ms_u * 1e-3) / 1e9);

    std::ofstream jf("results/pixel_text/cuda_tex3d_eval.json");
    jf << std::scientific << std::setprecision(4)
       << "{\n"
       << "  \"n_triplets\": " << N << ",\n"
       << "  \"fp32_rms\": " << rms_f << ", \"fp32_max\": " << max_f << ",\n"
       << "  \"u16_rms\": " << rms_u << ", \"u16_max\": " << max_u << ",\n"
       << std::fixed << std::setprecision(6)
       << "  \"bench_1m_fp32_ms\": " << ms_f << ", \"bench_1m_fp32_gbps_utf8\": " << gbps_f << ",\n"
       << "  \"bench_1m_u16_ms\": " << ms_u << ", \"bench_1m_u16_gbps_utf8\": " << gbps_u << "\n"
       << "}\n";

    CUDA_CHECK(cudaDestroyTextureObject(t_f)); CUDA_CHECK(cudaDestroyTextureObject(t_u));
    CUDA_CHECK(cudaFreeArray(arr_f)); CUDA_CHECK(cudaFreeArray(arr_u));
    CUDA_CHECK(cudaFree(d_coords)); CUDA_CHECK(cudaFree(d_out));
    CUDA_CHECK(cudaFree(d_bytes)); CUDA_CHECK(cudaFree(d_bout));
    return 0;
}
