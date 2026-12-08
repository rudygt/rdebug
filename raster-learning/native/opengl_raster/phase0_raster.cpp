// Phase 0 Native Graphics Rasterization Benchmark (Headless EGL + OpenGL 4.5)
// Renders the identical dense 2D affine triangular mesh as the CUDA barycentric
// baseline into an RGBA32F FBO using noperspective barycentric interpolation.
// Sweeps output resolution R in {512, 1024, 2048} and mesh subdivision M in
// {1, 16, 64, 256, 1024} (2 to 2,097,152 triangles), verifies numerical
// accuracy against exact FP64 affine reference, and measures GPU GL_TIME_ELAPSED,
// end-to-end glFinish wall time, and VBO vertex-attribute update cost.

#define GL_GLEXT_PROTOTYPES
#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GL/gl.h>
#include <GL/glext.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <string>
#include <vector>

static void gl_check(const char* where) {
    GLenum err = glGetError();
    if (err != GL_NO_ERROR) {
        fprintf(stderr, "GL error 0x%x at %s\n", (unsigned)err, where);
        exit(1);
    }
}

static double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = p * (v.size() - 1);
    size_t lo = (size_t)std::floor(idx);
    size_t hi = (size_t)std::ceil(idx);
    double frac = idx - lo;
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

static GLuint compile_shader(GLenum type, const char* src) {
    GLuint sh = glCreateShader(type);
    glShaderSource(sh, 1, &src, nullptr);
    glCompileShader(sh);
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[2048];
        glGetShaderInfoLog(sh, sizeof(log), nullptr, log);
        fprintf(stderr, "Shader compile error:\n%s\n", log);
        exit(1);
    }
    return sh;
}

static GLuint create_program() {
    const char* vs_src = R"(
        #version 330 core
        layout(location = 0) in vec2 in_pos;
        layout(location = 1) in vec4 in_attr;
        noperspective out vec4 v_attr;
        void main() {
            gl_Position = vec4(in_pos * 2.0 - 1.0, 0.0, 1.0);
            v_attr = in_attr;
        }
    )";
    const char* fs_src = R"(
        #version 330 core
        noperspective in vec4 v_attr;
        layout(location = 0) out vec4 frag_color;
        void main() {
            frag_color = v_attr;
        }
    )";
    GLuint vs = compile_shader(GL_VERTEX_SHADER, vs_src);
    GLuint fs = compile_shader(GL_FRAGMENT_SHADER, fs_src);
    GLuint prog = glCreateProgram();
    glAttachShader(prog, vs);
    glAttachShader(prog, fs);
    glLinkProgram(prog);
    GLint ok = 0;
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[2048];
        glGetProgramInfoLog(prog, sizeof(log), nullptr, log);
        fprintf(stderr, "Program link error:\n%s\n", log);
        exit(1);
    }
    glDeleteShader(vs);
    glDeleteShader(fs);
    return prog;
}

struct Vertex {
    float x, y;
    float r, g, b, a;
};

struct RasterRecord {
    std::string kernel;
    int R;
    int M;
    size_t ntris;
    size_t pixels;
    double gpu_median_ms;
    double gpu_p95_ms;
    double gpu_min_ms;
    double wall_median_ms;
    double gpix_per_s;
    double mtris_per_s;
    double vbo_update_ms;
    double max_abs_err;
    double rms_err;
};

static void verify_affine_fbo(const std::vector<float>& fb,
                              const std::vector<Vertex>& verts,
                              int M, int R,
                              double& out_max_err, double& out_rms) {
    double max_e = 0.0;
    double sum_sq = 0.0;
    size_t count = 0;
    int stride = M + 1;
    // Sample every pixel (or stride 1 for R<=1024, stride 2 for R=2048)
    int step = (R > 1024) ? 2 : 1;
    for (int py = 0; py < R; py += step) {
        for (int px = 0; px < R; px += step) {
            double u = ((double)px + 0.5) / (double)R;
            double v = ((double)py + 0.5) / (double)R;
            double gx = u * M;
            double gy = v * M;
            int cx = std::min(M - 1, (int)std::floor(gx));
            int cy = std::min(M - 1, (int)std::floor(gy));
            double fx = gx - cx;
            double fy = gy - cy;

            int v00 = cy * stride + cx;
            int v10 = v00 + 1;
            int v01 = v00 + stride;
            int v11 = v01 + 1;

            const Vertex *a, *b, *c;
            double l0, l1, l2;
            if (fx >= fy) {
                a = &verts[v00]; b = &verts[v10]; c = &verts[v11];
                l0 = 1.0 - fx; l1 = fx - fy; l2 = fy;
            } else {
                a = &verts[v00]; b = &verts[v11]; c = &verts[v01];
                l0 = 1.0 - fy; l1 = fx; l2 = fy - fx;
            }
            double ref[4] = {
                l0 * a->r + l1 * b->r + l2 * c->r,
                l0 * a->g + l1 * b->g + l2 * c->g,
                l0 * a->b + l1 * b->b + l2 * c->b,
                l0 * a->a + l1 * b->a + l2 * c->a
            };
            size_t base = ((size_t)py * R + px) * 4;
            for (int k = 0; k < 4; ++k) {
                double e = std::abs((double)fb[base + k] - ref[k]);
                max_e = std::max(max_e, e);
                sum_sq += e * e;
            }
            count += 4;
        }
    }
    out_max_err = max_e;
    out_rms = std::sqrt(sum_sq / (double)count);
}

static std::string json_escape(const std::string& s) {
    std::string out;
    for (char c : s) {
        if (c == '"' || c == '\\') out.push_back('\\');
        out.push_back(c);
    }
    return out;
}

static bool init_egl_context(EGLDisplay& out_dpy, EGLContext& out_ctx, EGLSurface& out_surf) {
    out_dpy = EGL_NO_DISPLAY;
    out_ctx = EGL_NO_CONTEXT;
    out_surf = EGL_NO_SURFACE;

    auto queryDevices = (PFNEGLQUERYDEVICESEXTPROC)eglGetProcAddress("eglQueryDevicesEXT");
    auto getPlatformDisplay = (PFNEGLGETPLATFORMDISPLAYEXTPROC)eglGetProcAddress("eglGetPlatformDisplayEXT");

    std::vector<EGLDisplay> candidates;
    if (queryDevices && getPlatformDisplay) {
        EGLDeviceEXT devs[16];
        EGLint ndev = 0;
        if (queryDevices(16, devs, &ndev) && ndev > 0) {
            printf("Found %d EGL device(s)\n", ndev);
            for (int i = 0; i < ndev; ++i) {
                EGLDisplay d = getPlatformDisplay(EGL_PLATFORM_DEVICE_EXT, devs[i], nullptr);
                if (d != EGL_NO_DISPLAY) candidates.push_back(d);
            }
        }
    }
    if (getPlatformDisplay) {
        EGLDisplay d = getPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nullptr);
        if (d != EGL_NO_DISPLAY) candidates.push_back(d);
    }
    candidates.push_back(eglGetDisplay(EGL_DEFAULT_DISPLAY));

    // Try each candidate; prefer hardware (non-llvmpipe / non-softpipe)
    EGLDisplay fallback_dpy = EGL_NO_DISPLAY;
    EGLContext fallback_ctx = EGL_NO_CONTEXT;
    EGLSurface fallback_surf = EGL_NO_SURFACE;

    for (EGLDisplay dpy : candidates) {
        if (dpy == EGL_NO_DISPLAY) continue;
        EGLint maj = 0, min = 0;
        if (!eglInitialize(dpy, &maj, &min)) continue;
        if (!eglBindAPI(EGL_OPENGL_API)) { eglTerminate(dpy); continue; }

        const EGLint cfg_pbuf[] = {
            EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
            EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT,
            EGL_RED_SIZE, 8, EGL_GREEN_SIZE, 8, EGL_BLUE_SIZE, 8,
            EGL_NONE
        };
        EGLConfig cfg = nullptr;
        EGLint ncfg = 0;
        EGLSurface surf = EGL_NO_SURFACE;
        bool use_no_cfg = false;

        if (eglChooseConfig(dpy, cfg_pbuf, &cfg, 1, &ncfg) && ncfg > 0) {
            const EGLint pbuf_attr[] = { EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE };
            surf = eglCreatePbufferSurface(dpy, cfg, pbuf_attr);
        } else {
            // Try EGL_KHR_no_config_context
            cfg = EGL_NO_CONFIG_KHR;
            use_no_cfg = true;
        }

        const EGLint ctx_attribs[] = {
            EGL_CONTEXT_MAJOR_VERSION, 4,
            EGL_CONTEXT_MINOR_VERSION, 5,
            EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
            EGL_NONE
        };
        EGLContext ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctx_attribs);
        if (ctx == EGL_NO_CONTEXT) {
            // Fallback to OpenGL 3.3 Core if 4.5 unavailable
            const EGLint ctx33[] = {
                EGL_CONTEXT_MAJOR_VERSION, 3,
                EGL_CONTEXT_MINOR_VERSION, 3,
                EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT,
                EGL_NONE
            };
            ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctx33);
        }
        if (ctx == EGL_NO_CONTEXT) {
            if (surf != EGL_NO_SURFACE) eglDestroySurface(dpy, surf);
            eglTerminate(dpy);
            continue;
        }
        EGLSurface target = use_no_cfg ? EGL_NO_SURFACE : surf;
        if (!eglMakeCurrent(dpy, target, target, ctx)) {
            eglDestroyContext(dpy, ctx);
            if (surf != EGL_NO_SURFACE) eglDestroySurface(dpy, surf);
            eglTerminate(dpy);
            continue;
        }

        const char* ren = (const char*)glGetString(GL_RENDERER);
        std::string ren_s = ren ? ren : "";
        printf("  EGL candidate renderer: %s\n", ren_s.c_str());
        bool is_sw = (ren_s.find("llvmpipe") != std::string::npos ||
                      ren_s.find("softpipe") != std::string::npos ||
                      ren_s.find("swrast") != std::string::npos);
        if (!is_sw) {
            if (fallback_dpy != EGL_NO_DISPLAY) {
                eglDestroyContext(fallback_dpy, fallback_ctx);
                if (fallback_surf != EGL_NO_SURFACE) eglDestroySurface(fallback_dpy, fallback_surf);
                eglTerminate(fallback_dpy);
            }
            out_dpy = dpy; out_ctx = ctx; out_surf = target;
            return true;
        }
        if (fallback_dpy == EGL_NO_DISPLAY) {
            fallback_dpy = dpy; fallback_ctx = ctx; fallback_surf = target;
            eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        } else {
            eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
            eglDestroyContext(dpy, ctx);
            if (surf != EGL_NO_SURFACE) eglDestroySurface(dpy, surf);
            eglTerminate(dpy);
        }
    }

    if (fallback_dpy != EGL_NO_DISPLAY) {
        eglMakeCurrent(fallback_dpy, fallback_surf, fallback_surf, fallback_ctx);
        out_dpy = fallback_dpy; out_ctx = fallback_ctx; out_surf = fallback_surf;
        return true;
    }
    return false;
}

int main(int argc, char** argv) {
    std::string out_json = "results/phase0/opengl_phase0.json";
    if (argc > 1) out_json = argv[1];

    EGLDisplay dpy = EGL_NO_DISPLAY;
    EGLContext ctx = EGL_NO_CONTEXT;
    EGLSurface surf = EGL_NO_SURFACE;
    if (!init_egl_context(dpy, ctx, surf)) {
        fprintf(stderr, "Failed to initialize any EGL OpenGL context\n");
        return 1;
    }
    EGLint major = 1, minor = 5;
    (void)surf;

    std::string gl_vendor = (const char*)glGetString(GL_VENDOR);
    std::string gl_renderer = (const char*)glGetString(GL_RENDERER);
    std::string gl_version = (const char*)glGetString(GL_VERSION);
    printf("=== Phase 0 Native OpenGL Rasterization Benchmark ===\n");
    printf("EGL: %d.%d | Vendor: %s | Renderer: %s | GL: %s\n\n",
           major, minor, gl_vendor.c_str(), gl_renderer.c_str(), gl_version.c_str());

    if (gl_renderer.find("llvmpipe") != std::string::npos ||
        gl_renderer.find("softpipe") != std::string::npos) {
        fprintf(stderr, "ERROR: OpenGL fell back to software renderer (%s). Refusing to report software rasterization as hardware GPU.\n",
                gl_renderer.c_str());
        return 2;
    }

    // Disable all unneeded fixed-function stages
    glDisable(GL_DEPTH_TEST);
    glDisable(GL_STENCIL_TEST);
    glDisable(GL_BLEND);
    glDisable(GL_CULL_FACE);
    glDisable(GL_MULTISAMPLE);
    glDisable(GL_DITHER);
    glDisable(GL_SCISSOR_TEST);

    GLuint prog = create_program();
    glUseProgram(prog);

    GLuint q_time = 0;
    glGenQueries(1, &q_time);

    const std::vector<int> resolutions = {512, 1024, 2048};
    const std::vector<int> mesh_divs = {1, 16, 64, 256, 1024};
    std::vector<RasterRecord> recs;

    for (int R : resolutions) {
        // Create RGBA32F FBO
        GLuint fbo = 0, tex = 0;
        glGenFramebuffers(1, &fbo);
        glBindFramebuffer(GL_FRAMEBUFFER, fbo);
        glGenTextures(1, &tex);
        glBindTexture(GL_TEXTURE_2D, tex);
        glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA32F, R, R);
        glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
        GLenum status = glCheckFramebufferStatus(GL_FRAMEBUFFER);
        if (status != GL_FRAMEBUFFER_COMPLETE) {
            fprintf(stderr, "FBO incomplete for R=%d: 0x%x\n", R, status);
            return 1;
        }
        glViewport(0, 0, R, R);
        gl_check("FBO setup");

        for (int M : mesh_divs) {
            size_t nverts = (size_t)(M + 1) * (M + 1);
            size_t ntris = (size_t)2 * M * M;
            std::vector<Vertex> verts(nverts);
            for (int y = 0; y <= M; ++y) {
                for (int x = 0; x <= M; ++x) {
                    float fx = (float)x / (float)M;
                    float fy = (float)y / (float)M;
                    verts[(size_t)y * (M + 1) + x] = {
                        fx, fy,
                        0.5f + 0.45f * sinf(6.2831853f * fx) * cosf(6.2831853f * fy),
                        fx, fy, 1.0f - 0.5f * (fx + fy)
                    };
                }
            }
            std::vector<uint32_t> indices;
            indices.reserve(ntris * 3);
            for (int y = 0; y < M; ++y) {
                for (int x = 0; x < M; ++x) {
                    uint32_t v00 = (uint32_t)(y * (M + 1) + x);
                    uint32_t v10 = v00 + 1;
                    uint32_t v01 = v00 + (uint32_t)(M + 1);
                    uint32_t v11 = v01 + 1;
                    // Triangle 0: lower-right (fx >= fy)
                    indices.push_back(v00); indices.push_back(v10); indices.push_back(v11);
                    // Triangle 1: upper-left (fx < fy)
                    indices.push_back(v00); indices.push_back(v11); indices.push_back(v01);
                }
            }

            GLuint vao = 0, vbo = 0, ebo = 0;
            glGenVertexArrays(1, &vao);
            glBindVertexArray(vao);
            glGenBuffers(1, &vbo);
            glBindBuffer(GL_ARRAY_BUFFER, vbo);
            glBufferData(GL_ARRAY_BUFFER, verts.size() * sizeof(Vertex), verts.data(), GL_DYNAMIC_DRAW);
            glGenBuffers(1, &ebo);
            glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
            glBufferData(GL_ELEMENT_ARRAY_BUFFER, indices.size() * sizeof(uint32_t), indices.data(), GL_STATIC_DRAW);

            glEnableVertexAttribArray(0);
            glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)0);
            glEnableVertexAttribArray(1);
            glVertexAttribPointer(1, 4, GL_FLOAT, GL_FALSE, sizeof(Vertex), (void*)(2 * sizeof(float)));
            gl_check("VAO setup");

            // Warmup + verify numerical correctness
            for (int w = 0; w < 6; ++w) {
                glDrawElements(GL_TRIANGLES, (GLsizei)indices.size(), GL_UNSIGNED_INT, nullptr);
            }
            glFinish();

            double max_err = 0.0, rms_err = 0.0;
            {
                std::vector<float> fb((size_t)R * R * 4);
                glReadPixels(0, 0, R, R, GL_RGBA, GL_FLOAT, fb.data());
                verify_affine_fbo(fb, verts, M, R, max_err, rms_err);
            }

            // Timed trials: batch draws if fast, plus measure single-draw GPU timestamp
            const int trials = 30;
            std::vector<double> gpu_ms(trials);
            std::vector<double> wall_ms(trials);

            for (int i = 0; i < trials; ++i) {
                auto t0 = std::chrono::steady_clock::now();
                glBeginQuery(GL_TIME_ELAPSED, q_time);
                glDrawElements(GL_TRIANGLES, (GLsizei)indices.size(), GL_UNSIGNED_INT, nullptr);
                glEndQuery(GL_TIME_ELAPSED);
                glFinish();
                auto t1 = std::chrono::steady_clock::now();

                GLuint64 ns = 0;
                glGetQueryObjectui64v(q_time, GL_QUERY_RESULT, &ns);
                gpu_ms[i] = (double)ns * 1e-6;
                wall_ms[i] = std::chrono::duration<double, std::milli>(t1 - t0).count();
            }

            // Also measure pipelined GPU draw throughput (10 draws back-to-back in one query)
            std::vector<double> pipe_gpu_ms(15);
            const int batch_draws = 10;
            for (int i = 0; i < 15; ++i) {
                glBeginQuery(GL_TIME_ELAPSED, q_time);
                for (int b = 0; b < batch_draws; ++b) {
                    glDrawElements(GL_TRIANGLES, (GLsizei)indices.size(), GL_UNSIGNED_INT, nullptr);
                }
                glEndQuery(GL_TIME_ELAPSED);
                glFinish();
                GLuint64 ns = 0;
                glGetQueryObjectui64v(q_time, GL_QUERY_RESULT, &ns);
                pipe_gpu_ms[i] = ((double)ns * 1e-6) / batch_draws;
            }

            // Measure VBO upload cost (vertex update as in training step)
            std::vector<double> vbo_ms(15);
            for (int i = 0; i < 15; ++i) {
                auto t0 = std::chrono::steady_clock::now();
                glBufferSubData(GL_ARRAY_BUFFER, 0, verts.size() * sizeof(Vertex), verts.data());
                glFinish();
                auto t1 = std::chrono::steady_clock::now();
                vbo_ms[i] = std::chrono::duration<double, std::milli>(t1 - t0).count();
            }

            double med_gpu = percentile(gpu_ms, 0.50);
            double p95_gpu = percentile(gpu_ms, 0.95);
            double min_gpu = *std::min_element(gpu_ms.begin(), gpu_ms.end());
            double med_wall = percentile(wall_ms, 0.50);
            double med_pipe = percentile(pipe_gpu_ms, 0.50);
            double med_vbo = percentile(vbo_ms, 0.50);

            size_t pixels = (size_t)R * R;
            double gpix_single = (double)pixels / (med_gpu * 1e-3) / 1e9;
            double gpix_pipe   = (double)pixels / (med_pipe * 1e-3) / 1e9;
            double mtris_pipe  = (double)ntris / (med_pipe * 1e-3) / 1e6;

            recs.push_back({"gl_raster_single", R, M, ntris, pixels,
                            med_gpu, p95_gpu, min_gpu, med_wall, gpix_single,
                            (double)ntris / (med_gpu * 1e-3) / 1e6, med_vbo, max_err, rms_err});
            recs.push_back({"gl_raster_pipelined", R, M, ntris, pixels,
                            med_pipe, percentile(pipe_gpu_ms, 0.95),
                            *std::min_element(pipe_gpu_ms.begin(), pipe_gpu_ms.end()),
                            med_wall, gpix_pipe, mtris_pipe, med_vbo, max_err, rms_err});

            printf("  R=%4dx%4d M=%4d (%7zu tris) | GPU=%.4fms (pipe=%.4fms, %.2f Gpix/s, %.1f Mtri/s) | Wall=%.3fms | VBO=%.3fms | maxErr=%.2e\n",
                   R, R, M, ntris, med_gpu, med_pipe, gpix_pipe, mtris_pipe, med_wall, med_vbo, max_err);

            glDeleteBuffers(1, &ebo);
            glDeleteBuffers(1, &vbo);
            glDeleteVertexArrays(1, &vao);
        }

        glDeleteTextures(1, &tex);
        glDeleteFramebuffers(1, &fbo);
    }

    glDeleteQueries(1, &q_time);
    glDeleteProgram(prog);
    eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroyContext(dpy, ctx);
    eglTerminate(dpy);

    // Write JSON
    std::ofstream f(out_json);
    f << std::fixed << std::setprecision(6);
    f << "{\n";
    f << "  \"graphics\": {\n";
    f << "    \"egl_version\": \"" << major << "." << minor << "\",\n";
    f << "    \"gl_vendor\": \"" << json_escape(gl_vendor) << "\",\n";
    f << "    \"gl_renderer\": \"" << json_escape(gl_renderer) << "\",\n";
    f << "    \"gl_version\": \"" << json_escape(gl_version) << "\"\n";
    f << "  },\n";
    f << "  \"records\": [\n";
    for (size_t i = 0; i < recs.size(); ++i) {
        const auto& r = recs[i];
        f << "    {"
          << "\"kernel\": \"" << r.kernel << "\", "
          << "\"R\": " << r.R << ", "
          << "\"M\": " << r.M << ", "
          << "\"ntris\": " << r.ntris << ", "
          << "\"pixels\": " << r.pixels << ", "
          << "\"gpu_median_ms\": " << r.gpu_median_ms << ", "
          << "\"gpu_p95_ms\": " << r.gpu_p95_ms << ", "
          << "\"gpu_min_ms\": " << r.gpu_min_ms << ", "
          << "\"wall_median_ms\": " << r.wall_median_ms << ", "
          << "\"gpix_per_s\": " << r.gpix_per_s << ", "
          << "\"mtris_per_s\": " << r.mtris_per_s << ", "
          << "\"vbo_update_ms\": " << r.vbo_update_ms << ", "
          << "\"max_abs_err\": " << std::scientific << r.max_abs_err << ", "
          << "\"rms_err\": " << r.rms_err << std::fixed
          << "}" << (i + 1 < recs.size() ? "," : "") << "\n";
    }
    f << "  ]\n";
    f << "}\n";
    printf("\nSaved JSON results to %s (%zu records)\n", out_json.c_str(), recs.size());
    return 0;
}
