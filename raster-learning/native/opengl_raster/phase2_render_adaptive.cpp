// Phase 2 Hardware OpenGL 4.6 Rasterizer for Actual Learned Adaptive Irregular Meshes
// Loads exported adaptive Delaunay meshes (S3, S4) from results/phase2/exports/{S3,S4}/,
// renders them with noperspective barycentric interpolation on RTX 4070 Ti SUPER (D3D12),
// verifies exact dense 256x256 PSNR against ground truth, and benchmarks dense-grid
// inference at 256^2, 1024^2, and 2048^2 (ZERO BVH / ZERO triangle-ID buffer required!).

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
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

static double percentile(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    double idx = p * (v.size() - 1);
    size_t lo = (size_t)std::floor(idx), hi = (size_t)std::ceil(idx);
    return v[lo] * (1.0 - (idx - lo)) + v[hi] * (idx - lo);
}

static bool init_egl_hw(EGLDisplay& out_dpy, EGLContext& out_ctx, EGLSurface& out_surf) {
    auto queryDevices = (PFNEGLQUERYDEVICESEXTPROC)eglGetProcAddress("eglQueryDevicesEXT");
    auto getPlatformDisplay = (PFNEGLGETPLATFORMDISPLAYEXTPROC)eglGetProcAddress("eglGetPlatformDisplayEXT");
    std::vector<EGLDisplay> cands;
    if (queryDevices && getPlatformDisplay) {
        EGLDeviceEXT devs[16]; EGLint n = 0;
        if (queryDevices(16, devs, &n)) {
            for (int i = 0; i < n; ++i) {
                EGLDisplay d = getPlatformDisplay(EGL_PLATFORM_DEVICE_EXT, devs[i], nullptr);
                if (d != EGL_NO_DISPLAY) cands.push_back(d);
            }
        }
    }
    if (getPlatformDisplay) {
        EGLDisplay d = getPlatformDisplay(EGL_PLATFORM_SURFACELESS_MESA, EGL_DEFAULT_DISPLAY, nullptr);
        if (d != EGL_NO_DISPLAY) cands.push_back(d);
    }
    for (EGLDisplay dpy : cands) {
        EGLint maj = 0, min = 0;
        if (!eglInitialize(dpy, &maj, &min)) continue;
        if (!eglBindAPI(EGL_OPENGL_API)) { eglTerminate(dpy); continue; }
        const EGLint cfg_a[] = { EGL_SURFACE_TYPE, EGL_PBUFFER_BIT, EGL_RENDERABLE_TYPE, EGL_OPENGL_BIT, EGL_NONE };
        EGLConfig cfg = nullptr; EGLint nc = 0; EGLSurface surf = EGL_NO_SURFACE;
        if (eglChooseConfig(dpy, cfg_a, &cfg, 1, &nc) && nc > 0) {
            const EGLint pa[] = { EGL_WIDTH, 16, EGL_HEIGHT, 16, EGL_NONE };
            surf = eglCreatePbufferSurface(dpy, cfg, pa);
        } else {
            cfg = EGL_NO_CONFIG_KHR;
        }
        const EGLint ctx_a[] = {
            EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 3,
            EGL_CONTEXT_OPENGL_PROFILE_MASK, EGL_CONTEXT_OPENGL_CORE_PROFILE_BIT, EGL_NONE
        };
        EGLContext ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctx_a);
        if (ctx == EGL_NO_CONTEXT) { if (surf != EGL_NO_SURFACE) eglDestroySurface(dpy, surf); eglTerminate(dpy); continue; }
        if (!eglMakeCurrent(dpy, surf, surf, ctx)) { eglDestroyContext(dpy, ctx); eglTerminate(dpy); continue; }
        std::string ren = (const char*)glGetString(GL_RENDERER);
        if (ren.find("llvmpipe") == std::string::npos && ren.find("softpipe") == std::string::npos) {
            out_dpy = dpy; out_ctx = ctx; out_surf = surf;
            return true;
        }
        eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
        eglDestroyContext(dpy, ctx);
        if (surf != EGL_NO_SURFACE) eglDestroySurface(dpy, surf);
        eglTerminate(dpy);
    }
    return false;
}

static GLuint make_prog() {
    const char* vs_s = R"(
        #version 330 core
        layout(location = 0) in vec2 in_pos;
        layout(location = 1) in float in_val;
        noperspective out float v_val;
        void main() {
            gl_Position = vec4(in_pos * 2.0 - 1.0, 0.0, 1.0);
            v_val = in_val;
        }
    )";
    const char* fs_s = R"(
        #version 330 core
        noperspective in float v_val;
        layout(location = 0) out vec4 frag_color;
        void main() {
            frag_color = vec4(v_val, 0.0, 0.0, 1.0);
        }
    )";
    auto comp = [](GLenum t, const char* src) {
        GLuint s = glCreateShader(t);
        glShaderSource(s, 1, &src, nullptr);
        glCompileShader(s);
        GLint ok = 0; glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
        if (!ok) { char b[1024]; glGetShaderInfoLog(s, 1024, nullptr, b); fprintf(stderr, "%s\n", b); exit(1); }
        return s;
    };
    GLuint vs = comp(GL_VERTEX_SHADER, vs_s), fs = comp(GL_FRAGMENT_SHADER, fs_s);
    GLuint p = glCreateProgram();
    glAttachShader(p, vs); glAttachShader(p, fs); glLinkProgram(p);
    glDeleteShader(vs); glDeleteShader(fs);
    return p;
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

static double extract_num(const std::string& s, const std::string& k) {
    size_t p = s.find("\"" + k + "\"");
    p = s.find(':', p);
    return std::stod(s.substr(p + 1));
}

int main() {
    EGLDisplay dpy = EGL_NO_DISPLAY; EGLContext ctx = EGL_NO_CONTEXT; EGLSurface surf = EGL_NO_SURFACE;
    if (!init_egl_hw(dpy, ctx, surf)) {
        fprintf(stderr, "ERROR: Could not create hardware EGL/OpenGL context.\n");
        return 2;
    }
    std::string ren = (const char*)glGetString(GL_RENDERER);
    printf("=== Phase 2 Hardware OpenGL 4.6 Rasterization of Learned Adaptive Meshes ===\n");
    printf("Renderer: %s | GL: %s\n\n", ren.c_str(), (const char*)glGetString(GL_VERSION));

    glDisable(GL_DEPTH_TEST); glDisable(GL_BLEND); glDisable(GL_CULL_FACE);
    glDisable(GL_MULTISAMPLE); glDisable(GL_DITHER);
    GLuint prog = make_prog(); glUseProgram(prog);
    GLuint q_time = 0; glGenQueries(1, &q_time);

    std::ostringstream jout;
    jout << std::fixed << std::setprecision(6) << "{\n  \"renderer\": \"" << ren << "\",\n  \"records\": [\n";
    bool first = true;

    for (const std::string& task : {"S3", "S4"}) {
        std::string dir = "results/phase2/exports/" + task;
        std::ifstream mf(dir + "/meta.json"); std::stringstream mss; mss << mf.rdbuf();
        std::string meta = mss.str();
        double range = extract_num(meta, "y_max") - extract_num(meta, "y_min");
        double py_psnr = extract_num(meta, "python_grid_psnr");

        auto verts = load_bin<float>(dir + "/adaptive_verts.bin");   // [V * 3]: x, y, val
        auto tris  = load_bin<uint32_t>(dir + "/adaptive_tris.bin"); // [T * 3]
        auto gt    = load_bin<float>(dir + "/test_grid_y.bin");      // [256 * 256]
        size_t n_verts = verts.size() / 3;
        size_t n_tris  = tris.size() / 3;

        GLuint vao = 0, vbo = 0, ebo = 0;
        glGenVertexArrays(1, &vao); glBindVertexArray(vao);
        glGenBuffers(1, &vbo); glBindBuffer(GL_ARRAY_BUFFER, vbo);
        glBufferData(GL_ARRAY_BUFFER, verts.size() * sizeof(float), verts.data(), GL_STATIC_DRAW);
        glGenBuffers(1, &ebo); glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo);
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, tris.size() * sizeof(uint32_t), tris.data(), GL_STATIC_DRAW);
        glEnableVertexAttribArray(0);
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 3 * sizeof(float), (void*)0);
        glEnableVertexAttribArray(1);
        glVertexAttribPointer(1, 1, GL_FLOAT, GL_FALSE, 3 * sizeof(float), (void*)(2 * sizeof(float)));

        printf("--- %s Learned Adaptive Mesh (%zu verts, %zu tris) ---\n", task.c_str(), n_verts, n_tris);

        for (int R : {256, 1024, 2048}) {
            GLuint fbo = 0, tex = 0;
            glGenFramebuffers(1, &fbo); glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            glGenTextures(1, &tex); glBindTexture(GL_TEXTURE_2D, tex);
            glTexStorage2D(GL_TEXTURE_2D, 1, GL_R32F, R, R);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
            glViewport(0, 0, R, R);

            for (int w = 0; w < 6; ++w) glDrawElements(GL_TRIANGLES, (GLsizei)tris.size(), GL_UNSIGNED_INT, nullptr);
            glFinish();

            double gl_psnr = 0.0, gl_rmse = 0.0;
            if (R == 256) {
                std::vector<float> fb(256 * 256);
                glReadPixels(0, 0, 256, 256, GL_RED, GL_FLOAT, fb.data());
                double ss = 0.0;
                for (size_t i = 0; i < gt.size(); ++i) {
                    double d = (double)fb[i] - (double)gt[i];
                    ss += d * d;
                }
                gl_rmse = std::sqrt(ss / (double)gt.size());
                gl_psnr = 20.0 * std::log10(range / std::max(gl_rmse, 1e-12));
            }

            // Pipelined GPU draw timing (10 draws per query, 20 trials)
            std::vector<double> pipe_ms(20);
            for (int t = 0; t < 20; ++t) {
                glBeginQuery(GL_TIME_ELAPSED, q_time);
                for (int b = 0; b < 10; ++b) glDrawElements(GL_TRIANGLES, (GLsizei)tris.size(), GL_UNSIGNED_INT, nullptr);
                glEndQuery(GL_TIME_ELAPSED);
                glFinish();
                GLuint64 ns = 0; glGetQueryObjectui64v(q_time, GL_QUERY_RESULT, &ns);
                pipe_ms[t] = ((double)ns * 1e-6) / 10.0;
            }
            double med = percentile(pipe_ms, 0.50);
            double gpix = ((double)R * R) / (med * 1e-3) / 1e9;
            printf("  R=%4dx%4d | GPU_pipe=%.4fms (%.2f Gpix/s)", R, R, med, gpix);
            if (R == 256) printf(" | GL_PSNR=%.3f dB (Python_ref=%.3f dB, d=%+.4f dB)", gl_psnr, py_psnr, gl_psnr - py_psnr);
            printf("\n");

            if (!first) jout << ",\n"; first = false;
            jout << "    {\"task\": \"" << task << "\", \"n_verts\": " << n_verts << ", \"n_tris\": " << n_tris
                 << ", \"R\": " << R << ", \"gpu_pipe_ms\": " << med << ", \"gpix_per_s\": " << gpix
                 << ", \"gl_psnr\": " << gl_psnr << ", \"py_psnr\": " << py_psnr << "}";

            glDeleteTextures(1, &tex); glDeleteFramebuffers(1, &fbo);
        }
        glDeleteBuffers(1, &ebo); glDeleteBuffers(1, &vbo); glDeleteVertexArrays(1, &vao);
        printf("\n");
    }

    jout << "\n  ]\n}\n";
    std::ofstream out("results/phase2/opengl_adaptive.json");
    out << jout.str();
    printf("Saved results/phase2/opengl_adaptive.json\n");

    glDeleteQueries(1, &q_time); glDeleteProgram(prog);
    eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroyContext(dpy, ctx);
    if (surf != EGL_NO_SURFACE) eglDestroySurface(dpy, surf);
    eglTerminate(dpy);
    return 0;
}
