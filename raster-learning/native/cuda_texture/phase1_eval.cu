// Phase 1 (§11) Native CUDA Evaluation & Inference Benchmark on Trained Textures
// Loads actual trained textures/meshes exported by src/raster_learning/train.py,
// verifies native tex2D (point, bilinear FP32, bilinear UNORM16) vs PyTorch reference
// and ground truth on S1-S4 (dense 256x256 grid + random probes), and benchmarks
// inference at N = 1K, 64K, 1M (coherent Morton and uniformly random).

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
static Stats bench_gpu(Fn&& launch, int warmup = 8, int trials = 40) {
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
    if (!f) {
        fprintf(stderr, "Failed to open %s\n", path.c_str());
        exit(1);
    }
    size_t sz = (size_t)f.tellg();
    f.seekg(0);
    std::vector<float> buf(sz / sizeof(float));
    f.read(reinterpret_cast<char*>(buf.data()), sz);
    return buf;
}

static std::string read_text(const std::string& path) {
    std::ifstream f(path);
    std::stringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

static double extract_json_number(const std::string& s, const std::string& key, size_t start_pos = 0) {
    size_t p = s.find("\"" + key + "\"", start_pos);
    if (p == std::string::npos) {
        fprintf(stderr, "Key %s not found in meta.json\n", key.c_str());
        exit(1);
    }
    p = s.find(':', p);
    return std::stod(s.substr(p + 1));
}

static std::vector<double> extract_json_array4(const std::string& s, const std::string& key, size_t start_pos = 0) {
    size_t p = s.find("\"" + key + "\"", start_pos);
    p = s.find('[', p);
    size_t q = s.find(']', p);
    std::string inner = s.substr(p + 1, q - p - 1);
    std::vector<double> out;
    std::stringstream ss(inner);
    std::string item;
    while (std::getline(ss, item, ',')) out.push_back(std::stod(item));
    return out;
}

// ---------------------------------------------------------------------------
// Query Generators (Coherent Morton vs Random)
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
        uint32_t p2 = 1;
        while (p2 < side) p2 <<= 1;
        float inv = 1.0f / (float)std::max(1u, p2 - 1);
        for (size_t i = 0; i < n; ++i) {
            float u = std::min(1.0f, ((float)compact1by1((uint32_t)i) + 0.37f) * inv);
            float v = std::min(1.0f, ((float)compact1by1((uint32_t)i >> 1) + 0.61f) * inv);
            q[i] = make_float2(u, v);
        }
    }
    return q;
}

// ---------------------------------------------------------------------------
// Kernels
// ---------------------------------------------------------------------------

__global__ void k_sw_scalar_bilinear(const float* __restrict__ tex,
                                     const float2* __restrict__ coords,
                                     float* __restrict__ out,
                                     int W, size_t N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float2 uv = coords[idx];
    float x = fminf(fmaxf(uv.x * (float)(W - 1), 0.0f), (float)(W - 1));
    float y = fminf(fmaxf(uv.y * (float)(W - 1), 0.0f), (float)(W - 1));
    int x0 = (int)floorf(x), y0 = (int)floorf(y);
    int x1 = min(x0 + 1, W - 1), y1 = min(y0 + 1, W - 1);
    float fx = x - x0, fy = y - y0;
    float t00 = __ldg(&tex[y0 * W + x0]);
    float t10 = __ldg(&tex[y0 * W + x1]);
    float t01 = __ldg(&tex[y1 * W + x0]);
    float t11 = __ldg(&tex[y1 * W + x1]);
    float top = fmaf(fx, t10 - t00, t00);
    float bot = fmaf(fx, t11 - t01, t01);
    out[idx] = fmaf(fy, bot - top, top);
}

__global__ void k_tex2d_scalar(cudaTextureObject_t texObj,
                               const float2* __restrict__ coords,
                               float* __restrict__ out,
                               int W, size_t N,
                               float scale, float offset) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float2 uv = coords[idx];
    float u = fmaf(uv.x, (float)(W - 1), 0.5f);
    float v = fmaf(uv.y, (float)(W - 1), 0.5f);
    float val = tex2D<float>(texObj, u, v);
    out[idx] = fmaf(val, scale, offset);
}

__global__ void k_sw_rgba_readout(const float4* __restrict__ tex,
                                  const float2* __restrict__ coords,
                                  float* __restrict__ out,
                                  int W, size_t N,
                                  float4 w, float b) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float2 uv = coords[idx];
    float x = fminf(fmaxf(uv.x * (float)(W - 1), 0.0f), (float)(W - 1));
    float y = fminf(fmaxf(uv.y * (float)(W - 1), 0.0f), (float)(W - 1));
    int x0 = (int)floorf(x), y0 = (int)floorf(y);
    int x1 = min(x0 + 1, W - 1), y1 = min(y0 + 1, W - 1);
    float fx = x - x0, fy = y - y0;
    float4 t00 = __ldg(&tex[y0 * W + x0]);
    float4 t10 = __ldg(&tex[y0 * W + x1]);
    float4 t01 = __ldg(&tex[y1 * W + x0]);
    float4 t11 = __ldg(&tex[y1 * W + x1]);
    auto lerp4 = [](float4 a, float4 c, float t) {
        return make_float4(fmaf(t, c.x - a.x, a.x), fmaf(t, c.y - a.y, a.y),
                           fmaf(t, c.z - a.z, a.z), fmaf(t, c.w - a.w, a.w));
    };
    float4 z = lerp4(lerp4(t00, t10, fx), lerp4(t01, t11, fx), fy);
    out[idx] = z.x * w.x + z.y * w.y + z.z * w.z + z.w * w.w + b;
}

__global__ void k_tex2d_rgba_readout(cudaTextureObject_t texObj,
                                     const float2* __restrict__ coords,
                                     float* __restrict__ out,
                                     int W, size_t N,
                                     float4 w_eff, float b_eff) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    float2 uv = coords[idx];
    float u = fmaf(uv.x, (float)(W - 1), 0.5f);
    float v = fmaf(uv.y, (float)(W - 1), 0.5f);
    float4 z = tex2D<float4>(texObj, u, v);
    // Note: for UNORM16 affine quantization (z_real = z_norm * scale + offset),
    // w_eff = w * scale and b_eff = b + offset * (w.x + w.y + w.z + w.w), so ZERO extra ops!
    out[idx] = z.x * w_eff.x + z.y * w_eff.y + z.z * w_eff.z + z.w * w_eff.w + b_eff;
}

__global__ void k_sw_mesh_barycentric(const float* __restrict__ verts,
                                      const float2* __restrict__ coords,
                                      float* __restrict__ out,
                                      int G, size_t N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N) return;
    int Gm1 = G - 1;
    float2 uv = coords[idx];
    float gx = fminf(fmaxf(uv.x, 0.0f), 1.0f) * (float)Gm1;
    float gy = fminf(fmaxf(uv.y, 0.0f), 1.0f) * (float)Gm1;
    int x0 = min(Gm1 - 1, (int)floorf(gx));
    int y0 = min(Gm1 - 1, (int)floorf(gy));
    float fx = gx - (float)x0;
    float fy = gy - (float)y0;
    float v00 = __ldg(&verts[y0 * G + x0]);
    float v10 = __ldg(&verts[y0 * G + x0 + 1]);
    float v01 = __ldg(&verts[(y0 + 1) * G + x0]);
    float v11 = __ldg(&verts[(y0 + 1) * G + x0 + 1]);
    if (fx >= fy) {
        out[idx] = (1.0f - fx) * v00 + (fx - fy) * v10 + fy * v11;
    } else {
        out[idx] = (1.0f - fy) * v00 + fx * v11 + (fy - fx) * v01;
    }
}

static cudaTextureObject_t make_tex_obj(cudaArray_t arr, cudaTextureFilterMode fm, cudaTextureReadMode rm) {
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

struct ErrStats {
    double rmse;
    double max_abs;
    double psnr;
};

static ErrStats compare_vec(const std::vector<float>& pred, const std::vector<float>& target, double data_range) {
    double ss = 0.0, mx = 0.0;
    for (size_t i = 0; i < pred.size(); ++i) {
        double d = std::abs((double)pred[i] - (double)target[i]);
        ss += d * d;
        mx = std::max(mx, d);
    }
    double rmse = std::sqrt(ss / (double)pred.size());
    double psnr = 20.0 * std::log10(std::max(data_range, 1e-12) / std::max(rmse, 1e-12));
    return {rmse, mx, psnr};
}

struct AccRec {
    std::string task;
    std::string model;
    std::string split;
    std::string backend;
    double ref_max_abs;
    double ref_rms;
    double gt_rmse;
    double gt_psnr;
    double ref_gt_psnr;
};

struct BenchRec {
    std::string model;
    std::string backend;
    std::string pattern;
    size_t queries;
    Stats st;
    double gq_s;
};

int main(int argc, char** argv) {
    std::string export_root = (argc > 1) ? argv[1] : "results/phase1/exports";
    std::string out_json = (argc > 2) ? argv[2] : "results/phase1/cuda_phase1_eval.json";

    const std::vector<std::string> tasks = {"S1", "S2", "S3", "S4"};
    std::vector<AccRec> acc_recs;
    std::vector<BenchRec> bench_recs;
    const int threads = 256;

    printf("=== Phase 1 (§11) Native CUDA Evaluation on Trained Textures ===\n\n");

    for (const auto& task : tasks) {
        std::string tdir = export_root + "/" + task;
        std::string meta = read_text(tdir + "/meta.json");
        double y_min = extract_json_number(meta, "y_min");
        double y_max = extract_json_number(meta, "y_max");
        double data_range = y_max - y_min;

        size_t pos_sc = meta.find("\"tex_scalar_128\"");
        int res_sc = (int)extract_json_number(meta, "res", pos_sc);
        double sc_min = extract_json_number(meta, "min", pos_sc);
        double sc_max = extract_json_number(meta, "max", pos_sc);
        double sc_span = std::max(sc_max - sc_min, 1e-6);

        size_t pos_rgba = meta.find("\"tex_rgba_64\"");
        int res_rgba = (int)extract_json_number(meta, "res", pos_rgba);
        auto rw = extract_json_array4(meta, "readout_w", pos_rgba);
        double rb = extract_json_number(meta, "readout_b", pos_rgba);
        double rgba_min = extract_json_number(meta, "min", pos_rgba);
        double rgba_max = extract_json_number(meta, "max", pos_rgba);
        double rgba_span = std::max(rgba_max - rgba_min, 1e-6);

        size_t pos_mesh = meta.find("\"mesh_reg_128\"");
        int G_mesh = (int)extract_json_number(meta, "grid_verts", pos_mesh);

        // Load trained parameters
        auto h_sc = load_bin(tdir + "/tex_scalar_128.bin");
        auto h_rgba_flat = load_bin(tdir + "/tex_rgba_64.bin");
        auto h_mesh = load_bin(tdir + "/mesh_reg_128.bin");

        // Prepare quantized UNORM16 arrays
        std::vector<uint16_t> h_sc_u16(h_sc.size());
        for (size_t i = 0; i < h_sc.size(); ++i) {
            double norm = std::min(1.0, std::max(0.0, (h_sc[i] - sc_min) / sc_span));
            h_sc_u16[i] = (uint16_t)std::lround(norm * 65535.0);
        }
        std::vector<float4> h_rgba(res_rgba * res_rgba);
        std::vector<ushort4> h_rgba_u16(res_rgba * res_rgba);
        for (size_t i = 0; i < h_rgba.size(); ++i) {
            float a0 = h_rgba_flat[i * 4 + 0], a1 = h_rgba_flat[i * 4 + 1],
                  a2 = h_rgba_flat[i * 4 + 2], a3 = h_rgba_flat[i * 4 + 3];
            h_rgba[i] = make_float4(a0, a1, a2, a3);
            auto q16 = [&](float v) {
                double norm = std::min(1.0, std::max(0.0, (v - rgba_min) / rgba_span));
                return (uint16_t)std::lround(norm * 65535.0);
            };
            h_rgba_u16[i] = make_ushort4(q16(a0), q16(a1), q16(a2), q16(a3));
        }

        // Upload device resources
        float *d_sc = nullptr, *d_mesh = nullptr;
        float4 *d_rgba = nullptr;
        CUDA_CHECK(cudaMalloc(&d_sc, h_sc.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_sc, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_rgba, h_rgba.size() * sizeof(float4)));
        CUDA_CHECK(cudaMemcpy(d_rgba, h_rgba.data(), h_rgba.size() * sizeof(float4), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&d_mesh, h_mesh.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_mesh, h_mesh.data(), h_mesh.size() * sizeof(float), cudaMemcpyHostToDevice));

        auto df1 = cudaCreateChannelDesc<float>();
        auto du1 = cudaCreateChannelDesc<uint16_t>();
        auto df4 = cudaCreateChannelDesc<float4>();
        auto du4 = cudaCreateChannelDesc<ushort4>();

        cudaArray_t arr_sc_f, arr_sc_u16, arr_rgba_f, arr_rgba_u16;
        CUDA_CHECK(cudaMallocArray(&arr_sc_f, &df1, res_sc, res_sc));
        CUDA_CHECK(cudaMallocArray(&arr_sc_u16, &du1, res_sc, res_sc));
        CUDA_CHECK(cudaMallocArray(&arr_rgba_f, &df4, res_rgba, res_rgba));
        CUDA_CHECK(cudaMallocArray(&arr_rgba_u16, &du4, res_rgba, res_rgba));

        CUDA_CHECK(cudaMemcpy2DToArray(arr_sc_f, 0, 0, h_sc.data(), res_sc * sizeof(float), res_sc * sizeof(float), res_sc, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy2DToArray(arr_sc_u16, 0, 0, h_sc_u16.data(), res_sc * sizeof(uint16_t), res_sc * sizeof(uint16_t), res_sc, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy2DToArray(arr_rgba_f, 0, 0, h_rgba.data(), res_rgba * sizeof(float4), res_rgba * sizeof(float4), res_rgba, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy2DToArray(arr_rgba_u16, 0, 0, h_rgba_u16.data(), res_rgba * sizeof(ushort4), res_rgba * sizeof(ushort4), res_rgba, cudaMemcpyHostToDevice));

        auto t_sc_pt  = make_tex_obj(arr_sc_f, cudaFilterModePoint, cudaReadModeElementType);
        auto t_sc_lin = make_tex_obj(arr_sc_f, cudaFilterModeLinear, cudaReadModeElementType);
        auto t_sc_u16 = make_tex_obj(arr_sc_u16, cudaFilterModeLinear, cudaReadModeNormalizedFloat);

        auto t_rgba_pt  = make_tex_obj(arr_rgba_f, cudaFilterModePoint, cudaReadModeElementType);
        auto t_rgba_lin = make_tex_obj(arr_rgba_f, cudaFilterModeLinear, cudaReadModeElementType);
        auto t_rgba_u16 = make_tex_obj(arr_rgba_u16, cudaFilterModeLinear, cudaReadModeNormalizedFloat);

        float4 w_fp = make_float4((float)rw[0], (float)rw[1], (float)rw[2], (float)rw[3]);
        float b_fp = (float)rb;
        float4 w_u16 = make_float4((float)(rw[0] * rgba_span), (float)(rw[1] * rgba_span),
                                   (float)(rw[2] * rgba_span), (float)(rw[3] * rgba_span));
        float b_u16 = (float)(rb + rgba_min * (rw[0] + rw[1] + rw[2] + rw[3]));

        printf("--- Task %s (range=%.3f) ---\n", task.c_str(), data_range);

        // Evaluate on dense grid + random test splits
        for (const std::string& sp : {"grid", "rand"}) {
            auto xy_flat = load_bin(tdir + "/test_" + sp + "_xy.bin");
            auto y_gt = load_bin(tdir + "/test_" + sp + "_y.bin");
            size_t N = y_gt.size();
            std::vector<float2> h_xy(N);
            for (size_t i = 0; i < N; ++i) h_xy[i] = make_float2(xy_flat[i * 2], xy_flat[i * 2 + 1]);

            float2* d_xy = nullptr;
            float* d_out = nullptr;
            CUDA_CHECK(cudaMalloc(&d_xy, N * sizeof(float2)));
            CUDA_CHECK(cudaMalloc(&d_out, N * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_xy, h_xy.data(), N * sizeof(float2), cudaMemcpyHostToDevice));
            int blocks = (int)((N + threads - 1) / threads);
            std::vector<float> h_out(N);

            auto eval_model = [&](const std::string& mname, const std::string& bname,
                                  const std::vector<float>& ref_pred, auto fn) {
                fn();
                CUDA_CHECK(cudaDeviceSynchronize());
                CUDA_CHECK(cudaMemcpy(h_out.data(), d_out, N * sizeof(float), cudaMemcpyDeviceToHost));
                auto vs_ref = compare_vec(h_out, ref_pred, data_range);
                auto vs_gt = compare_vec(h_out, y_gt, data_range);
                auto ref_gt = compare_vec(ref_pred, y_gt, data_range);
                acc_recs.push_back({task, mname, sp, bname, vs_ref.max_abs, vs_ref.rmse, vs_gt.rmse, vs_gt.psnr, ref_gt.psnr});
                if (sp == "grid") {
                    printf("  %-14s %-20s | vsRef: rms=%.2e max=%.2e | Grid PSNR=%.2f dB (ref=%.2f dB, d=%.3f)\n",
                           mname.c_str(), bname.c_str(), vs_ref.rmse, vs_ref.max_abs,
                           vs_gt.psnr, ref_gt.psnr, vs_gt.psnr - ref_gt.psnr);
                }
            };

            auto ref_sc = load_bin(tdir + "/tex_scalar_128_ref_" + sp + ".bin");
            eval_model("tex_scalar_128", "cuda_sw_bilinear", ref_sc, [&]() { k_sw_scalar_bilinear<<<blocks, threads>>>(d_sc, d_xy, d_out, res_sc, N); });
            eval_model("tex_scalar_128", "tex2d_point",      ref_sc, [&]() { k_tex2d_scalar<<<blocks, threads>>>(t_sc_pt, d_xy, d_out, res_sc, N, 1.0f, 0.0f); });
            eval_model("tex_scalar_128", "tex2d_bilin_fp32", ref_sc, [&]() { k_tex2d_scalar<<<blocks, threads>>>(t_sc_lin, d_xy, d_out, res_sc, N, 1.0f, 0.0f); });
            eval_model("tex_scalar_128", "tex2d_bilin_u16",  ref_sc, [&]() { k_tex2d_scalar<<<blocks, threads>>>(t_sc_u16, d_xy, d_out, res_sc, N, (float)sc_span, (float)sc_min); });

            auto ref_rgba = load_bin(tdir + "/tex_rgba_64_ref_" + sp + ".bin");
            eval_model("tex_rgba_64", "cuda_sw_bilinear", ref_rgba, [&]() { k_sw_rgba_readout<<<blocks, threads>>>(d_rgba, d_xy, d_out, res_rgba, N, w_fp, b_fp); });
            eval_model("tex_rgba_64", "tex2d_point",      ref_rgba, [&]() { k_tex2d_rgba_readout<<<blocks, threads>>>(t_rgba_pt, d_xy, d_out, res_rgba, N, w_fp, b_fp); });
            eval_model("tex_rgba_64", "tex2d_bilin_fp32", ref_rgba, [&]() { k_tex2d_rgba_readout<<<blocks, threads>>>(t_rgba_lin, d_xy, d_out, res_rgba, N, w_fp, b_fp); });
            eval_model("tex_rgba_64", "tex2d_bilin_u16",  ref_rgba, [&]() { k_tex2d_rgba_readout<<<blocks, threads>>>(t_rgba_u16, d_xy, d_out, res_rgba, N, w_u16, b_u16); });

            auto ref_mesh = load_bin(tdir + "/mesh_reg_128_ref_" + sp + ".bin");
            eval_model("mesh_reg_128", "cuda_sw_barycentric", ref_mesh, [&]() { k_sw_mesh_barycentric<<<blocks, threads>>>(d_mesh, d_xy, d_out, G_mesh, N); });

            CUDA_CHECK(cudaFree(d_xy));
            CUDA_CHECK(cudaFree(d_out));
        }

        // Run inference timing sweep once (using S1's trained weights) on 1K, 64K, 1M coherent & random
        if (task == "S1") {
            printf("\n--- Inference Latency Benchmark (trained S1 textures, N = 1K / 64K / 1M) ---\n");
            const std::vector<size_t> ns = {1024, 65536, 1048576};
            const size_t max_n = ns.back();
            auto h_coh = gen_queries(max_n, false, 700);
            auto h_rnd = gen_queries(max_n, true, 800);
            float2 *d_coh = nullptr, *d_rnd = nullptr;
            float *d_out = nullptr;
            CUDA_CHECK(cudaMalloc(&d_coh, max_n * sizeof(float2)));
            CUDA_CHECK(cudaMalloc(&d_rnd, max_n * sizeof(float2)));
            CUDA_CHECK(cudaMalloc(&d_out, max_n * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(d_coh, h_coh.data(), max_n * sizeof(float2), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(d_rnd, h_rnd.data(), max_n * sizeof(float2), cudaMemcpyHostToDevice));

            for (int pat = 0; pat < 2; ++pat) {
                std::string pname = (pat == 0) ? "coherent" : "random";
                float2* d_q = (pat == 0) ? d_coh : d_rnd;
                for (size_t N : ns) {
                    int blocks = (int)((N + threads - 1) / threads);
                    auto run_b = [&](const std::string& m, const std::string& b, auto fn) {
                        Stats st = bench_gpu(fn);
                        double gq = (double)N / (st.median_ms * 1e-3) / 1e9;
                        bench_recs.push_back({m, b, pname, N, st, gq});
                        if (N == 65536 || N == 1048576) {
                            printf("  %-14s %-20s %-8s N=%7zu | med=%.4fms p95=%.4fms (%.2f GQ/s)\n",
                                   m.c_str(), b.c_str(), pname.c_str(), N, st.median_ms, st.p95_ms, gq);
                        }
                    };
                    run_b("tex_scalar_128", "cuda_sw_bilinear", [&]() { k_sw_scalar_bilinear<<<blocks, threads>>>(d_sc, d_q, d_out, res_sc, N); });
                    run_b("tex_scalar_128", "tex2d_point",      [&]() { k_tex2d_scalar<<<blocks, threads>>>(t_sc_pt, d_q, d_out, res_sc, N, 1.0f, 0.0f); });
                    run_b("tex_scalar_128", "tex2d_bilin_fp32", [&]() { k_tex2d_scalar<<<blocks, threads>>>(t_sc_lin, d_q, d_out, res_sc, N, 1.0f, 0.0f); });
                    run_b("tex_scalar_128", "tex2d_bilin_u16",  [&]() { k_tex2d_scalar<<<blocks, threads>>>(t_sc_u16, d_q, d_out, res_sc, N, (float)sc_span, (float)sc_min); });

                    run_b("tex_rgba_64", "cuda_sw_bilinear", [&]() { k_sw_rgba_readout<<<blocks, threads>>>(d_rgba, d_q, d_out, res_rgba, N, w_fp, b_fp); });
                    run_b("tex_rgba_64", "tex2d_point",      [&]() { k_tex2d_rgba_readout<<<blocks, threads>>>(t_rgba_pt, d_q, d_out, res_rgba, N, w_fp, b_fp); });
                    run_b("tex_rgba_64", "tex2d_bilin_fp32", [&]() { k_tex2d_rgba_readout<<<blocks, threads>>>(t_rgba_lin, d_q, d_out, res_rgba, N, w_fp, b_fp); });
                    run_b("tex_rgba_64", "tex2d_bilin_u16",  [&]() { k_tex2d_rgba_readout<<<blocks, threads>>>(t_rgba_u16, d_q, d_out, res_rgba, N, w_u16, b_u16); });

                    run_b("mesh_reg_128", "cuda_sw_barycentric", [&]() { k_sw_mesh_barycentric<<<blocks, threads>>>(d_mesh, d_q, d_out, G_mesh, N); });
                }
            }
            CUDA_CHECK(cudaFree(d_coh));
            CUDA_CHECK(cudaFree(d_rnd));
            CUDA_CHECK(cudaFree(d_out));
        }

        CUDA_CHECK(cudaDestroyTextureObject(t_sc_pt));
        CUDA_CHECK(cudaDestroyTextureObject(t_sc_lin));
        CUDA_CHECK(cudaDestroyTextureObject(t_sc_u16));
        CUDA_CHECK(cudaDestroyTextureObject(t_rgba_pt));
        CUDA_CHECK(cudaDestroyTextureObject(t_rgba_lin));
        CUDA_CHECK(cudaDestroyTextureObject(t_rgba_u16));
        CUDA_CHECK(cudaFreeArray(arr_sc_f));
        CUDA_CHECK(cudaFreeArray(arr_sc_u16));
        CUDA_CHECK(cudaFreeArray(arr_rgba_f));
        CUDA_CHECK(cudaFreeArray(arr_rgba_u16));
        CUDA_CHECK(cudaFree(d_sc));
        CUDA_CHECK(cudaFree(d_rgba));
        CUDA_CHECK(cudaFree(d_mesh));
        printf("\n");
    }

    // Write JSON
    std::ofstream f(out_json);
    f << std::fixed << std::setprecision(6);
    f << "{\n  \"accuracy\": [\n";
    for (size_t i = 0; i < acc_recs.size(); ++i) {
        const auto& r = acc_recs[i];
        f << "    {\"task\": \"" << r.task << "\", \"model\": \"" << r.model
          << "\", \"split\": \"" << r.split << "\", \"backend\": \"" << r.backend
          << "\", \"ref_max_abs\": " << std::scientific << r.ref_max_abs
          << ", \"ref_rms\": " << r.ref_rms
          << ", \"gt_rmse\": " << r.gt_rmse << std::fixed
          << ", \"gt_psnr\": " << r.gt_psnr
          << ", \"ref_gt_psnr\": " << r.ref_gt_psnr
          << "}" << (i + 1 < acc_recs.size() ? "," : "") << "\n";
    }
    f << "  ],\n  \"benchmarks\": [\n";
    for (size_t i = 0; i < bench_recs.size(); ++i) {
        const auto& r = bench_recs[i];
        f << "    {\"model\": \"" << r.model << "\", \"backend\": \"" << r.backend
          << "\", \"pattern\": \"" << r.pattern << "\", \"queries\": " << r.queries
          << ", \"median_ms\": " << r.st.median_ms
          << ", \"p95_ms\": " << r.st.p95_ms
          << ", \"min_ms\": " << r.st.min_ms
          << ", \"gqueries_per_s\": " << r.gq_s
          << "}" << (i + 1 < bench_recs.size() ? "," : "") << "\n";
    }
    f << "  ]\n}\n";
    printf("Saved %s (%zu accuracy, %zu bench records)\n", out_json.c_str(), acc_recs.size(), bench_recs.size());
    return 0;
}
