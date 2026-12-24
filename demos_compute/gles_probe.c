// demos_compute/gles_probe.c — Test 02b: probe EGL/GLES sobre virpipe (termux-x11)
// 1) versiones/renderer  2) compute shader ES 3.1 real (dispatch + SSBO readback)
// Build: clang -O2 gles_probe.c -o gles_probe -lEGL -lGLESv2
#include <EGL/egl.h>
#include <GLES3/gl31.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#define CHK(cond, msg) do { if (!(cond)) { \
    printf("FALLO: %s (EGL err=0x%x)\n", msg, eglGetError()); return 1; } } while (0)

int main(void) {
    EGLDisplay dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    CHK(dpy != EGL_NO_DISPLAY, "eglGetDisplay");
    EGLint major, minor;
    CHK(eglInitialize(dpy, &major, &minor), "eglInitialize");
    printf("EGL %d.%d\n", major, minor);

    EGLint cfgAttr[] = {
        EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
        EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT,
        EGL_NONE
    };
    EGLConfig cfg; EGLint ncfg;
    CHK(eglChooseConfig(dpy, cfgAttr, &cfg, 1, &ncfg) && ncfg >= 1, "config ES3");

    EGLint ctxAttr[] = { EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE };
    EGLContext ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctxAttr);
    CHK(ctx != EGL_NO_CONTEXT, "eglCreateContext ES3");

    // pbuffer mínimo para hacer current
    EGLint pbAttr[] = { EGL_WIDTH, 8, EGL_HEIGHT, 8, EGL_NONE };
    EGLSurface surf = eglCreatePbufferSurface(dpy, cfg, pbAttr);
    CHK(surf != EGL_NO_SURFACE, "eglCreatePbufferSurface");
    CHK(eglMakeCurrent(dpy, surf, surf, ctx), "eglMakeCurrent");

    printf("GL_VERSION  : %s\n", (const char*)glGetString(GL_VERSION));
    printf("GL_RENDERER : %s\n", (const char*)glGetString(GL_RENDERER));
    printf("GLSL        : %s\n", (const char*)glGetString(GL_SHADING_LANGUAGE_VERSION));

    // ¿es ES 3.1 de verdad? (compute = core en 3.1)
    GLint glMajor = 0, glMinor = 0;
    glGetIntegerv(GL_MAJOR_VERSION, &glMajor);
    glGetIntegerv(GL_MINOR_VERSION, &glMinor);
    printf("ES version : %d.%d %s\n", glMajor, glMinor,
           (glMajor > 3 || (glMajor == 3 && glMinor >= 1)) ? "(compute soportado por spec)" : "(<3.1: SIN compute)");

    // ---------- test real: compute shader ----------
    const char* src =
        "#version 310 es\n"
        "layout(local_size_x = 1) in;\n"
        "layout(std430, binding = 0) buffer Out { float v[]; } outb;\n"
        "void main() {\n"
        "  uint id = gl_GlobalInvocationID.x;\n"
        "  outb.v[id] = float(id) * 2.0 + 0.5;\n"
        "}\n";
    GLuint sh = glCreateShader(GL_COMPUTE_SHADER);
    glShaderSource(sh, 1, &src, NULL);
    glCompileShader(sh);
    GLint ok = 0;
    glGetShaderiv(sh, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024]; glGetShaderInfoLog(sh, 1024, NULL, log);
        printf("FALLO: compilar compute: %s\n", log);
        return 2;
    }
    GLuint prog = glCreateProgram();
    glAttachShader(prog, sh);
    glLinkProgram(prog);
    glGetProgramiv(prog, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[1024]; glGetProgramInfoLog(prog, 1024, NULL, log);
        printf("FALLO: link compute: %s\n", log);
        return 2;
    }

    GLuint ssbo;
    glGenBuffers(1, &ssbo);
    glBindBuffer(GL_SHADER_STORAGE_BUFFER, ssbo);
    float init[4] = {-1, -1, -1, -1};
    glBufferData(GL_SHADER_STORAGE_BUFFER, sizeof(init), init, GL_DYNAMIC_COPY);
    glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, ssbo);

    glUseProgram(prog);
    glDispatchCompute(4, 1, 1);  // 4 workgroups × local_size_x=1 → v[0..3]
    glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);
    float* res = (float*)glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, sizeof(init),
                                          GL_MAP_READ_BIT);
    int pass = res && res[0] == 0.5f && res[1] == 2.5f && res[2] == 4.5f && res[3] == 6.5f;
    printf("compute dispatch + readback: %s  [%.1f %.1f %.1f %.1f]\n",
           pass ? "OK ✓" : "FALLO ✗",
           res ? res[0] : -99, res ? res[1] : -99, res ? res[2] : -99, res ? res[3] : -99);
    if (res) glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);

    // extensiones de interés para los tests
    const char* exts = (const char*)glGetString(GL_EXTENSIONS);
    const char* keys[] = {"GL_EXT_texture_filter_anisotropic", "GL_OES_depth24",
                          "GL_EXT_color_buffer_float", "GL_KHR_debug", NULL};
    printf("extensiones clave:");
    for (int i = 0; keys[i]; i++)
        if (strstr(exts, keys[i])) printf(" %s", keys[i]);
    printf("\n");

    eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroySurface(dpy, surf);
    eglDestroyContext(dpy, ctx);
    eglTerminate(dpy);
    return pass ? 0 : 3;
}
