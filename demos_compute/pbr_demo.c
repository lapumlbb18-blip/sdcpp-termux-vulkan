// demos_compute/pbr_demo.c — Test 02/02b: PBR raster vs PBR-fake (GLES 3.1, virpipe)
// Escena clásica: rejilla 5×5 esferas (metal/rough variables) + suelo, 3 luces puntuales
// + direccional. Modo 'fake' = misma malla, shading lambert barato (sin BRDF/tonemap).
// Mide ms/frame con GL_EXT_disjoint_timer_query (fallback glFinish+wall), guarda PPM.
// Build: clang -O2 pbr_demo.c -o pbr_demo -lEGL -lGLESv2 -lm
// Run:   DISPLAY=:0 GALLIUM_DRIVER=virpipe ./pbr_demo
#include <EGL/egl.h>
#include <GLES3/gl31.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <unistd.h>

#ifndef GL_TIME_ELAPSED_EXT
#define GL_TIME_ELAPSED_EXT 0x88BF
#endif
#ifndef GL_QUERY_RESULT_EXT
#define GL_QUERY_RESULT_EXT 0x8866
#endif

typedef void (GL_APIENTRYP PFNGLGETQUERYOBJECTUI64VEXTPROC)(GLuint, GLenum, GLuint64*);

#define CHK(c, m) do { if (!(c)) { printf("FALLO: %s (EGL=0x%x GL=0x%x)\n", m, \
    eglGetError(), glGetError()); return 1; } } while (0)

// ---------------- matrices (column-major) ----------------
typedef struct { float m[16]; } mat4;
typedef struct { float m[9]; } mat3;

static mat4 perspective(float fovy, float aspect, float zn, float zf) {
    float f = 1.0f / tanf(fovy / 2.0f);
    mat4 r = {{f/aspect,0,0,0, 0,f,0,0, 0,0,(zf+zn)/(zn-zf),-1, 0,0,2*zf*zn/(zn-zf),0}};
    return r;
}
static mat4 lookAt(const float* e, const float* c, const float* up) {
    float fx=c[0]-e[0], fy=c[1]-e[1], fz=c[2]-e[2];
    float fl=sqrtf(fx*fx+fy*fy+fz*fz); fx/=fl; fy/=fl; fz/=fl;
    float sx=fy*up[2]-fz*up[1], sy=fz*up[0]-fx*up[2], sz=fx*up[1]-fy*up[0];
    float sl=sqrtf(sx*sx+sy*sy+sz*sz); sx/=sl; sy/=sl; sz/=sl;
    float ux=sy*fz-sz*fy, uy=sz*fx-sx*fz, uz=sx*fy-sy*fx;
    mat4 r = {{sx,ux,-fx,0, sy,uy,-fy,0, sz,uz,-fz,0,
               -(sx*e[0]+sy*e[1]+sz*e[2]), -(ux*e[0]+uy*e[1]+uz*e[2]),
                (fx*e[0]+fy*e[1]+fz*e[2]), 1}};
    return r;
}
static mat4 modelTS(float tx, float ty, float tz, float s) {
    mat4 r = {{s,0,0,0, 0,s,0,0, 0,0,s,0, tx,ty,tz,1}};
    return r;
}

// ---------------- shaders ----------------
static const char* VS =
    "#version 310 es\n"
    "precision highp float;\n"
    "in vec3 aPos; in vec3 aNormal;\n"
    "uniform mat4 uProj, uView, uModel;\n"
    "uniform mat3 uNormalMat;\n"
    "out vec3 vWorldPos; out vec3 vNormal;\n"
    "void main(){\n"
    "  vec4 wp = uModel * vec4(aPos,1.0);\n"
    "  vWorldPos = wp.xyz;\n"
    "  vNormal = normalize(uNormalMat * aNormal);\n"
    "  gl_Position = uProj * uView * wp;\n"
    "}\n";

static const char* FS_PBR =
    "#version 310 es\n"
    "precision highp float;\n"
    "in vec3 vWorldPos; in vec3 vNormal;\n"
    "uniform vec3 uCamPos, uAlbedo, uDirDir, uDirCol;\n"
    "uniform float uMetal, uRough;\n"
    "uniform vec3 uPointPos[3]; uniform vec3 uPointCol[3];\n"
    "out vec4 outColor;\n"
    "const float PI = 3.14159265;\n"
    "float D_GGX(float NoH, float a){ float a2=a*a; float d=NoH*(a2-1.0)+1.0; return a2/(PI*d*d); }\n"
    "float G_Smith(float NoV, float NoL, float a){ float k=a*0.5;\n"
    "  return (NoV/(NoV*(1.0-k)+k))*(NoL/(NoL*(1.0-k)+k)); }\n"
    "vec3 F_Schlick(float VoH, vec3 F0){ return F0+(1.0-F0)*pow(1.0-VoH,5.0); }\n"
    "vec3 shade(vec3 N, vec3 V, vec3 L, vec3 rad, vec3 alb, float m, float r){\n"
    "  float NoL = dot(N,L); if (NoL <= 0.0) return vec3(0.0);\n"
    "  NoL = 1.0;\n"  // re-normalize abajo
    "  vec3 H = normalize(V+L);\n"
    "  float NoLr = max(dot(N,L),0.0);\n"
    "  float NoV = max(dot(N,V),1e-4), NoH = max(dot(N,H),0.0), VoH = max(dot(V,H),0.0);\n"
    "  float a = max(r*r, 0.002);\n"
    "  vec3 F0 = mix(vec3(0.04), alb, m);\n"
    "  vec3 F = F_Schlick(VoH, F0);\n"
    "  vec3 spec = D_GGX(NoH,a)*G_Smith(NoV,NoLr,a)*F/(4.0*NoV*NoLr+1e-4);\n"
    "  vec3 kd = (1.0-F)*(1.0-m);\n"
    "  return (kd*alb/PI + spec)*rad*NoLr;\n"
    "}\n"
    "void main(){\n"
    "  vec3 N = normalize(vNormal), V = normalize(uCamPos - vWorldPos);\n"
    "  vec3 col = shade(N,V,normalize(uDirDir),uDirCol,uAlbedo,uMetal,uRough);\n"
    "  for (int i=0;i<3;i++){\n"
    "    vec3 d = uPointPos[i]-vWorldPos; float dist=length(d);\n"
    "    float att = 1.0/(1.0+0.09*dist+0.032*dist*dist);\n"
    "    col += shade(N,V,d/dist,uPointCol[i]*att,uAlbedo,uMetal,uRough);\n"
    "  }\n"
    "  col += uAlbedo*0.03*(1.0-uMetal);\n"
    "  col = col/(col+vec3(0.55));\n"
    "  outColor = vec4(pow(col, vec3(1.0/2.2)), 1.0);\n"
    "}\n";

static const char* FS_FAKE =
    "#version 310 es\n"
    "precision highp float;\n"
    "in vec3 vWorldPos; in vec3 vNormal;\n"
    "uniform vec3 uCamPos, uAlbedo, uDirDir, uDirCol;\n"
    "uniform float uMetal, uRough;\n"
    "uniform vec3 uPointPos[3]; uniform vec3 uPointCol[3];\n"
    "out vec4 outColor;\n"
    "void main(){\n"
    "  vec3 N = normalize(vNormal);\n"
    "  float ndl = max(dot(N, normalize(uDirDir)), 0.0);\n"
    "  vec3 col = uAlbedo*(0.18 + 0.82*ndl)*vec3(1.0,0.97,0.92);\n"
    "  outColor = vec4(col, 1.0);\n"   // sin especular, sin tonemap, 1 luz
    "}\n";

// ---------------- gl helpers ----------------
static GLuint compile(GLenum type, const char* src) {
    GLuint s = glCreateShader(type);
    glShaderSource(s, 1, &src, NULL);
    glCompileShader(s);
    GLint ok = 0; glGetShaderiv(s, GL_COMPILE_STATUS, &ok);
    if (!ok) { char log[1024]; glGetShaderInfoLog(s, 1024, NULL, log);
        printf("FALLO compilar: %s\n", log); exit(2); }
    return s;
}
static GLuint linkProg(const char* fs) {
    GLuint p = glCreateProgram();
    GLuint v = compile(GL_VERTEX_SHADER, VS), f = compile(GL_FRAGMENT_SHADER, fs);
    glAttachShader(p, v); glAttachShader(p, f);
    glBindAttribLocation(p, 0, "aPos"); glBindAttribLocation(p, 1, "aNormal");
    glLinkProgram(p);
    GLint ok = 0; glGetProgramiv(p, GL_LINK_STATUS, &ok);
    if (!ok) { char log[1024]; glGetProgramInfoLog(p, 1024, NULL, log);
        printf("FALLO link: %s\n", log); exit(2); }
    glDeleteShader(v); glDeleteShader(f);
    return p;
}

// ---------------- geometría: esfera UV ----------------
#define SEG_U 32, SEG_V 24
static int buildSphere(float** pos, float** nrm, unsigned short** idx) {
    const int U = 32, V = 24;
    int nv = (U + 1) * (V + 1);
    *pos = malloc(nv * 3 * sizeof(float));
    *nrm = malloc(nv * 3 * sizeof(float));
    int k = 0;
    for (int v = 0; v <= V; v++) {
        float phi = (float)v / V * (float)M_PI;
        for (int u = 0; u <= U; u++) {
            float th = (float)u / U * 2.0f * (float)M_PI;
            float x = sinf(phi) * cosf(th), y = cosf(phi), z = sinf(phi) * sinf(th);
            (*pos)[k*3] = x; (*pos)[k*3+1] = y; (*pos)[k*3+2] = z;
            (*nrm)[k*3] = x; (*nrm)[k*3+1] = y; (*nrm)[k*3+2] = z;
            k++;
        }
    }
    int ni = U * V * 6;
    *idx = malloc(ni * sizeof(unsigned short));
    int j = 0;
    for (int v = 0; v < V; v++)
        for (int u = 0; u < U; u++) {
            int a = v*(U+1)+u, b = a+1, c = a+(U+1), d = c+1;
            (*idx)[j++]=a; (*idx)[j++]=c; (*idx)[j++]=b;
            (*idx)[j++]=b; (*idx)[j++]=c; (*idx)[j++]=d;
        }
    return ni;
}

static double now_s(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

static int savePPM(const char* path, int w, int h) {
    unsigned char* px = malloc((size_t)w * h * 4);
    glReadPixels(0, 0, w, h, GL_RGBA, GL_UNSIGNED_BYTE, px);
    FILE* f = fopen(path, "wb");
    if (!f) { free(px); return -1; }
    fprintf(f, "P6\n%d %d\n255\n", w, h);
    for (int y = h - 1; y >= 0; y--)          // flip
        for (int x = 0; x < w; x++) {
            unsigned char* p = px + ((size_t)y*w + x)*4;
            fputc(p[0], f); fputc(p[1], f); fputc(p[2], f);
        }
    fclose(f); free(px);
    return 0;
}

// ---------------- main ----------------
int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);   // salida en vivo para observar el proceso
    printf("[init] pbr_demo arrancando (pid=%d)\n", getpid());
    EGLDisplay dpy = eglGetDisplay(EGL_DEFAULT_DISPLAY);
    CHK(dpy != EGL_NO_DISPLAY, "eglGetDisplay");
    EGLint maj, min; CHK(eglInitialize(dpy, &maj, &min), "eglInitialize");
    EGLint cfgA[] = { EGL_SURFACE_TYPE, EGL_PBUFFER_BIT,
                      EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT, EGL_NONE };
    EGLConfig cfg; EGLint nc;
    CHK(eglChooseConfig(dpy, cfgA, &cfg, 1, &nc) && nc >= 1, "config");
    EGLint ctxA[] = { EGL_CONTEXT_CLIENT_VERSION, 3, EGL_NONE };
    EGLContext ctx = eglCreateContext(dpy, cfg, EGL_NO_CONTEXT, ctxA);
    CHK(ctx != EGL_NO_CONTEXT, "context");
    EGLint pbA[] = { EGL_WIDTH, 8, EGL_HEIGHT, 8, EGL_NONE };
    EGLSurface surf = eglCreatePbufferSurface(dpy, cfg, pbA);
    CHK(surf != EGL_NO_SURFACE, "pbuffer");
    CHK(eglMakeCurrent(dpy, surf, surf, ctx), "makeCurrent");

    printf("GL_VERSION  : %s\n", (const char*)glGetString(GL_VERSION));
    printf("GL_RENDERER : %s\n", (const char*)glGetString(GL_RENDERER));
    const char* exts = (const char*)glGetString(GL_EXTENSIONS);
    int haveTimer = exts && strstr(exts, "GL_EXT_disjoint_timer_query");
    PFNGLGETQUERYOBJECTUI64VEXTPROC gq = NULL;
    if (haveTimer)
        gq = (PFNGLGETQUERYOBJECTUI64VEXTPROC)
             eglGetProcAddress("glGetQueryObjectui64vEXT");
    if (!haveTimer || !gq) { haveTimer = 0;
        printf("timer query: NO disponible → wall-clock con glFinish\n"); }
    else if (!getenv("PBR_TIMER")) {
        // glGetQueryObjectui64vEXT puede girar para siempre en virgl (bugado)
        haveTimer = 0;
        printf("timer query: disponible pero DESACTIVADO (wall-clock; "
               "PBR_TIMER=1 para forzar — OJO: puede colgarse en virgl)\n");
    } else printf("timer query: GL_EXT_disjoint_timer_query OK (forzado)\n");

    // geometría
    float *spos, *snrm; unsigned short* sidx;
    int nidx = buildSphere(&spos, &snrm, &sidx);
    // suelo 24×24
    float gpos[] = {-12,0,-12, 12,0,-12, 12,0,12, -12,0,12};
    float gnrm[] = {0,1,0, 0,1,0, 0,1,0, 0,1,0};
    unsigned short gidx[] = {0,2,1, 0,3,2};

    GLuint vao, vbo[3], ebo;
    glGenVertexArrays(1, &vao); glBindVertexArray(vao);
    glGenBuffers(3, vbo);
    glBindBuffer(GL_ARRAY_BUFFER, vbo[0]); glBufferData(GL_ARRAY_BUFFER, nidx*0 + 0, NULL, GL_STATIC_DRAW);
    // esfera
    glBindBuffer(GL_ARRAY_BUFFER, vbo[0]);
    glBufferData(GL_ARRAY_BUFFER, 825*3*sizeof(float), spos, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0); glVertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,0,0);
    glBindBuffer(GL_ARRAY_BUFFER, vbo[1]);
    glBufferData(GL_ARRAY_BUFFER, 825*3*sizeof(float), snrm, GL_STATIC_DRAW);
    glEnableVertexAttribArray(1); glVertexAttribPointer(1,3,GL_FLOAT,GL_FALSE,0,0);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebo = vbo[2]);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, nidx*sizeof(unsigned short), sidx, GL_STATIC_DRAW);

    GLuint gvao, gvbo[2], gebo;
    glGenVertexArrays(1, &gvao);
    glGenBuffers(2, gvbo);
    glBindVertexArray(gvao);
    glBindBuffer(GL_ARRAY_BUFFER, gvbo[0]);
    glBufferData(GL_ARRAY_BUFFER, sizeof(gpos), gpos, GL_STATIC_DRAW);
    glEnableVertexAttribArray(0); glVertexAttribPointer(0,3,GL_FLOAT,GL_FALSE,0,0);
    glBindBuffer(GL_ARRAY_BUFFER, gvbo[1]);
    glBufferData(GL_ARRAY_BUFFER, sizeof(gnrm), gnrm, GL_STATIC_DRAW);
    glEnableVertexAttribArray(1); glVertexAttribPointer(1,3,GL_FLOAT,GL_FALSE,0,0);
    glGenBuffers(1, &gebo);
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, gebo);
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, sizeof(gidx), gidx, GL_STATIC_DRAW);

    GLuint progPBR = linkProg(FS_PBR), progFAKE = linkProg(FS_FAKE);
    GLint uProj, uView, uModel, uNMat, uCam, uAlb, uMet, uRgh, uDirD, uDirC, uPP, uPC;
    GLint uProj2, uView2, uModel2, uNMat2, uCam2, uAlb2, uMet2, uRgh2, uDirD2, uDirC2, uPP2, uPC2;
    uProj=glGetUniformLocation(progPBR,"uProj"); uView=glGetUniformLocation(progPBR,"uView");
    uModel=glGetUniformLocation(progPBR,"uModel"); uNMat=glGetUniformLocation(progPBR,"uNormalMat");
    uCam=glGetUniformLocation(progPBR,"uCamPos"); uAlb=glGetUniformLocation(progPBR,"uAlbedo");
    uMet=glGetUniformLocation(progPBR,"uMetal"); uRgh=glGetUniformLocation(progPBR,"uRough");
    uDirD=glGetUniformLocation(progPBR,"uDirDir"); uDirC=glGetUniformLocation(progPBR,"uDirCol");
    uPP=glGetUniformLocation(progPBR,"uPointPos"); uPC=glGetUniformLocation(progPBR,"uPointCol");
    uProj2=glGetUniformLocation(progFAKE,"uProj"); uView2=glGetUniformLocation(progFAKE,"uView");
    uModel2=glGetUniformLocation(progFAKE,"uModel"); uNMat2=glGetUniformLocation(progFAKE,"uNormalMat");
    uCam2=glGetUniformLocation(progFAKE,"uCamPos"); uAlb2=glGetUniformLocation(progFAKE,"uAlbedo");
    uMet2=glGetUniformLocation(progFAKE,"uMetal"); uRgh2=glGetUniformLocation(progFAKE,"uRough");
    uDirD2=glGetUniformLocation(progFAKE,"uDirDir"); uDirC2=glGetUniformLocation(progFAKE,"uDirCol");
    uPP2=glGetUniformLocation(progFAKE,"uPointPos"); uPC2=glGetUniformLocation(progFAKE,"uPointCol");

    glEnable(GL_DEPTH_TEST);

    const float eye[3] = {0, 3.2f, 13.0f}, ctr[3] = {0, 0.6f, 0}, up[3] = {0,1,0};
    mat4 View = lookAt(eye, ctr, up);
    float dirDir[3] = {-0.4f, -1.0f, -0.3f};
    float dirCol[3] = {2.4f, 2.3f, 2.1f};
    float ptPos[9] = {-6,2.5f,-4, 6,2.5f,-4, 0,1.5f,6};
    float ptCol[9] = {18,4,4, 4,16,4, 4,6,18};

    printf("\n%-6s %5s %7s %9s %8s %9s\n", "mode", "res", "ms/frame", "fps", "verify", "guardado");
    const char* modes[] = {"pbr", "fake"};
    const int ress[] = {512, 1024};
    GLuint q = 0;
    if (haveTimer) { glGenQueries(1, &q); }

    for (int mi = 0; mi < 2; mi++) {
        for (int ri = 0; ri < 2; ri++) {
            int R = ress[ri], W = R, H = R;
            // FBO
            GLuint tex, depth, fbo;
            glGenTextures(1, &tex);
            glBindTexture(GL_TEXTURE_2D, tex);
            glTexStorage2D(GL_TEXTURE_2D, 1, GL_RGBA8, W, H);
            glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
            glGenRenderbuffers(1, &depth);
            glBindRenderbuffer(GL_RENDERBUFFER, depth);
            glRenderbufferStorage(GL_RENDERBUFFER, GL_DEPTH_COMPONENT24, W, H);
            glGenFramebuffers(1, &fbo);
            glBindFramebuffer(GL_FRAMEBUFFER, fbo);
            glFramebufferTexture2D(GL_FRAMEBUFFER, GL_COLOR_ATTACHMENT0, GL_TEXTURE_2D, tex, 0);
            glFramebufferRenderbuffer(GL_FRAMEBUFFER, GL_DEPTH_ATTACHMENT, GL_RENDERBUFFER, depth);
            CHK(glCheckFramebufferStatus(GL_FRAMEBUFFER)==GL_FRAMEBUFFER_COMPLETE, "fbo");
            glViewport(0, 0, W, H);
            printf("[%s %d] fbo OK (GL err=0x%x)\n", modes[mi], R, glGetError());

            mat4 Proj = perspective(50.0f*(float)M_PI/180.0f, (float)W/H, 0.1f, 100.0f);
            GLuint prog = mi == 0 ? progPBR : progFAKE;
            GLint P = mi == 0 ? uProj : uProj2, Vn = mi == 0 ? uView : uView2;
            GLint M = mi == 0 ? uModel : uModel2, NM = mi == 0 ? uNMat : uNMat2;
            GLint CP = mi == 0 ? uCam : uCam2, AL = mi == 0 ? uAlb : uAlb2;
            GLint ME = mi == 0 ? uMet : uMet2, RO = mi == 0 ? uRgh : uRgh2;
            GLint DD = mi == 0 ? uDirD : uDirD2, DC = mi == 0 ? uDirC : uDirC2;
            GLint PP = mi == 0 ? uPP : uPP2, PC = mi == 0 ? uPC : uPC2;

            #define DRAW_SCENE() do { \
                glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT); \
                glUseProgram(prog); \
                glUniformMatrix4fv(P,1,GL_FALSE,Proj.m); \
                glUniformMatrix4fv(Vn,1,GL_FALSE,View.m); \
                glUniform3f(CP, eye[0], eye[1], eye[2]); \
                glUniform3f(DD, dirDir[0], dirDir[1], dirDir[2]); \
                glUniform3f(DC, dirCol[0], dirCol[1], dirCol[2]); \
                glUniform3fv(PP, 3, ptPos); \
                glUniform3fv(PC, 3, ptCol); \
                glBindVertexArray(gvao); \
                { mat4 m = modelTS(0,0,0,1); \
                  glUniformMatrix4fv(M,1,GL_FALSE,m.m); \
                  float nm[9]={1,0,0,0,1,0,0,0,1}; \
                  glUniformMatrix3fv(NM,1,GL_FALSE,nm); \
                  glUniform3f(AL,0.32f,0.33f,0.35f); \
                  glUniform1f(ME,0.0f); glUniform1f(RO,0.9f); \
                  glDrawElements(GL_TRIANGLES,6,GL_UNSIGNED_SHORT,0); } \
                glBindVertexArray(vao); \
                for (int gy=0; gy<5; gy++) for (int gx=0; gx<5; gx++) { \
                    float tx=(gx-2)*2.6f, tz=(gy-2)*2.6f; \
                    mat4 m = modelTS(tx, 1.1f, tz, 1.1f); \
                    glUniformMatrix4fv(M,1,GL_FALSE,m.m); \
                    float nm[9]={1,0,0,0,1,0,0,0,1}; \
                    glUniformMatrix3fv(NM,1,GL_FALSE,nm); \
                    float al[3] = {0.95f,0.55f,0.12f}; \
                    glUniform3fv(AL,1,al); \
                    glUniform1f(ME,(float)gx/4.0f); \
                    glUniform1f(RO,0.08f + 0.9f*(float)gy/4.0f); \
                    glDrawElements(GL_TRIANGLES,nidx,GL_UNSIGNED_SHORT,0); } \
            } while(0)

            // warmup 10 frames
            for (int i = 0; i < 10; i++) DRAW_SCENE();
            glFinish();
            printf("[%s %d] warmup 10 frames OK (GL err=0x%x)\n", modes[mi], R, glGetError());

            const int FR = 60;
            double gpu_ms = -1, wall_ms;
            if (haveTimer) {
                printf("[%s %d] timed loop (timer query)...\n", modes[mi], R);
                glBeginQuery(GL_TIME_ELAPSED_EXT, q);
                double t0 = now_s();
                for (int i = 0; i < FR; i++) {
                    DRAW_SCENE();
                    if (i % 10 == 9) printf("[%s %d]   frame %d/%d (%.1f s)\n",
                                            modes[mi], R, i+1, FR, now_s()-t0);
                }
                glEndQuery(GL_TIME_ELAPSED_EXT);
                printf("[%s %d] glEndQuery OK, glFinish...\n", modes[mi], R);
                glFinish();
                wall_ms = (now_s() - t0) * 1000.0;
                printf("[%s %d] glGetQueryObjectui64vEXT...\n", modes[mi], R);
                GLuint64 ns = 0; gq(q, GL_QUERY_RESULT_EXT, &ns);
                gpu_ms = ns / 1e6 / FR;
                printf("[%s %d] query result = %.2f ms/frame\n", modes[mi], R, gpu_ms);
            } else {
                double t0 = now_s();
                for (int i = 0; i < FR; i++) {
                    DRAW_SCENE();
                    if (i % 10 == 9) printf("[%s %d]   frame %d/%d (%.1f s)\n",
                                            modes[mi], R, i+1, FR, now_s()-t0);
                }
                glFinish();
                wall_ms = (now_s() - t0) * 1000.0;
            }
            double ms = (gpu_ms > 0 ? gpu_ms : wall_ms / FR);

            // verificación + PPM (1 frame final)
            printf("[%s %d] readback + PPM...\n", modes[mi], R);
            DRAW_SCENE();
            glFinish();
            unsigned char px[4] = {0,0,0,0};
            glReadPixels(W/2, H/2, 1, 1, GL_RGBA, GL_UNSIGNED_BYTE, px);
            int verify = px[0]+px[1]+px[2] > 10;
            char path[64];
            snprintf(path, sizeof path, "pbr_%s_%d.ppm", modes[mi], R);
            savePPM(path, W, H);

            printf("%-6s %5d %8.2f %8.1f %8s %9s%s\n",
                   modes[mi], R, ms, 1000.0/ms,
                   verify ? "OK" : "FALLO", path,
                   haveTimer ? "" : " (wall)");
            if (haveTimer) printf("        (wall total %.0f ms / %d frames = %.2f ms/frame)\n",
                                  wall_ms, FR, wall_ms/FR);

            glDeleteFramebuffers(1, &fbo);
            glDeleteRenderbuffers(1, &depth);
            glDeleteTextures(1, &tex);
        }
    }

    eglMakeCurrent(dpy, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
    eglDestroySurface(dpy, surf);
    eglDestroyContext(dpy, ctx);
    eglTerminate(dpy);
    return 0;
}
