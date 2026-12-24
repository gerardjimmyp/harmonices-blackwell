// BLACKWELL COSMOS — Native C++20 NVIDIA RTX 5070 Blackwell GPU Engine
// Direct OpenGL 4.6 Compute Shaders (1,048,576 live gravitating particles in GDDR7 VRAM) +
// CUDA 13.0 PTX Silicon Benchmark + NVML Live Silicon Telemetry + PipeWire 48 kHz Stereo Synth.

#include "blackwell_abi.hpp"
#include "bitmap_hud.hpp"
#include "cuda_ptx_benchmark.hpp"
#include "glsl_blackwell_shaders.hpp"
#include "harmonices_import.hpp"
#include "pipewire_synth.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

constexpr uint32_t kMaxGpuParticles = 1048576; // 1,048,576 particles in GDDR7 VRAM!
constexpr uint32_t kMaxBodies = 64;
constexpr uint32_t kMaxRibbons = 24000;

struct Mat4 {
  float m[16]{};
};

Mat4 mat4Identity() {
  Mat4 r{};
  r.m[0] = r.m[5] = r.m[10] = r.m[15] = 1.0f;
  return r;
}

Mat4 mat4PerspectiveGL(float fovY, float aspect, float zn, float zf) {
  float f = 1.0f / std::tan(fovY * 0.5f);
  Mat4 r{};
  r.m[0] = f / std::max(0.1f, aspect);
  r.m[5] = f;
  r.m[10] = (zf + zn) / (zn - zf);
  r.m[11] = -1.0f;
  r.m[14] = (2.0f * zf * zn) / (zn - zf);
  return r;
}

Mat4 mat4LookAtGL(Vec3f eye, Vec3f target, Vec3f upHint) {
  float fx = target.x - eye.x, fy = target.y - eye.y, fz = target.z - eye.z;
  float fl = std::sqrt(fx * fx + fy * fy + fz * fz);
  if (fl < 1e-5f) fl = 1.0f;
  fx /= fl; fy /= fl; fz /= fl;

  float rx = fy * upHint.z - fz * upHint.y;
  float ry = fz * upHint.x - fx * upHint.z;
  float rz = fx * upHint.y - fy * upHint.x;
  float rl = std::sqrt(rx * rx + ry * ry + rz * rz);
  if (rl < 1e-5f) { rx = 1; ry = 0; rz = 0; rl = 1; }
  rx /= rl; ry /= rl; rz /= rl;

  float ux = ry * fz - rz * fy;
  float uy = rz * fx - rx * fz;
  float uz = rx * fy - ry * fx;

  Mat4 r{};
  r.m[0] = rx; r.m[4] = ry; r.m[8]  = rz; r.m[12] = -(rx * eye.x + ry * eye.y + rz * eye.z);
  r.m[1] = ux; r.m[5] = uy; r.m[9]  = uz; r.m[13] = -(ux * eye.x + uy * eye.y + uz * eye.z);
  r.m[2] = -fx; r.m[6] = -fy; r.m[10] = -fz; r.m[14] = (fx * eye.x + fy * eye.y + fz * eye.z);
  r.m[15] = 1.0f;
  return r;
}

Mat4 mat4Mul(const Mat4& a, const Mat4& b) {
  Mat4 out{};
  for (int c = 0; c < 4; ++c) {
    for (int r = 0; r < 4; ++r) {
      out.m[c * 4 + r] =
          a.m[0 * 4 + r] * b.m[c * 4 + 0] +
          a.m[1 * 4 + r] * b.m[c * 4 + 1] +
          a.m[2 * 4 + r] * b.m[c * 4 + 2] +
          a.m[3 * 4 + r] * b.m[c * 4 + 3];
    }
  }
  return out;
}

Mat4 mat4Invert(const Mat4& m_in) {
  const float* m = m_in.m;
  Mat4 out{};
  double b00 = (double)m[0]*m[5] - (double)m[1]*m[4];
  double b01 = (double)m[0]*m[6] - (double)m[2]*m[4];
  double b02 = (double)m[0]*m[7] - (double)m[3]*m[4];
  double b03 = (double)m[1]*m[6] - (double)m[2]*m[5];
  double b04 = (double)m[1]*m[7] - (double)m[3]*m[5];
  double b05 = (double)m[2]*m[7] - (double)m[3]*m[6];
  double b06 = (double)m[8]*m[13] - (double)m[9]*m[12];
  double b07 = (double)m[8]*m[14] - (double)m[10]*m[12];
  double b08 = (double)m[8]*m[15] - (double)m[11]*m[12];
  double b09 = (double)m[9]*m[14] - (double)m[10]*m[13];
  double b10 = (double)m[9]*m[15] - (double)m[11]*m[13];
  double b11 = (double)m[10]*m[15] - (double)m[11]*m[14];
  double det = b00*b11 - b01*b10 + b02*b09 + b03*b08 - b04*b07 + b05*b06;
  if (std::abs(det) < 1e-12) return mat4Identity();
  double invDet = 1.0 / det;
  out.m[0]  = (float)((m[5]*b11 - m[6]*b10 + m[7]*b09) * invDet);
  out.m[1]  = (float)((m[2]*b10 - m[1]*b11 - m[3]*b09) * invDet);
  out.m[2]  = (float)((m[13]*b05 - m[14]*b04 + m[15]*b03) * invDet);
  out.m[3]  = (float)((m[10]*b04 - m[9]*b05 - m[11]*b03) * invDet);
  out.m[4]  = (float)((m[6]*b08 - m[4]*b11 - m[7]*b07) * invDet);
  out.m[5]  = (float)((m[0]*b11 - m[2]*b08 + m[3]*b07) * invDet);
  out.m[6]  = (float)((m[14]*b02 - m[12]*b05 - m[15]*b01) * invDet);
  out.m[7]  = (float)((m[8]*b05 - m[10]*b02 + m[11]*b01) * invDet);
  out.m[8]  = (float)((m[4]*b10 - m[5]*b08 + m[7]*b06) * invDet);
  out.m[9]  = (float)((m[1]*b08 - m[0]*b10 - m[3]*b06) * invDet);
  out.m[10] = (float)((m[12]*b04 - m[13]*b02 + m[15]*b00) * invDet);
  out.m[11] = (float)((m[9]*b02 - m[8]*b04 - m[11]*b00) * invDet);
  out.m[12] = (float)((m[5]*b07 - m[4]*b09 - m[6]*b06) * invDet);
  out.m[13] = (float)((m[0]*b09 - m[1]*b07 + m[2]*b06) * invDet);
  out.m[14] = (float)((m[13]*b01 - m[12]*b03 - m[14]*b00) * invDet);
  out.m[15] = (float)((m[8]*b03 - m[9]*b01 + m[10]*b00) * invDet);
  return out;
}

GLuint compileGlShader(const Gl46Api& gl, GLenum type, const char* src, const char* label) {
  GLuint sh = gl.glCreateShader(type);
  gl.glShaderSource(sh, 1, &src, nullptr);
  gl.glCompileShader(sh);
  GLint ok = 0;
  gl.glGetShaderiv(sh, GL_COMPILE_STATUS_V, &ok);
  if (!ok) {
    char log[2048] = {0};
    gl.glGetShaderInfoLog(sh, sizeof(log), nullptr, log);
    std::fprintf(stderr, "GLSL compile error [%s]:\n%s\n", label, log);
    std::exit(1);
  }
  return sh;
}

GLuint linkGlProgram(const Gl46Api& gl, const std::vector<GLuint>& shaders, const char* label) {
  GLuint prog = gl.glCreateProgram();
  for (GLuint s : shaders) gl.glAttachShader(prog, s);
  gl.glLinkProgram(prog);
  GLint ok = 0;
  gl.glGetProgramiv(prog, GL_LINK_STATUS_V, &ok);
  if (!ok) {
    char log[2048] = {0};
    gl.glGetProgramInfoLog(prog, sizeof(log), nullptr, log);
    std::fprintf(stderr, "GLSL link error [%s]:\n%s\n", label, log);
    std::exit(1);
  }
  for (GLuint s : shaders) gl.glDeleteShader(s);
  return prog;
}

void buildSphereMesh(std::vector<float>& verts, std::vector<uint32_t>& idx, int latB = 22, int lonB = 32) {
  verts.clear();
  idx.clear();
  for (int lat = 0; lat <= latB; ++lat) {
    float th = (lat * 3.14159265f) / latB;
    float st = std::sin(th), ct = std::cos(th);
    for (int lon = 0; lon <= lonB; ++lon) {
      float ph = (lon * 6.2831853f) / lonB;
      float nx = std::cos(ph) * st, ny = std::sin(ph) * st, nz = ct;
      verts.insert(verts.end(), {nx, ny, nz, nx, ny, nz});
    }
  }
  int stride = lonB + 1;
  for (int lat = 0; lat < latB; ++lat) {
    for (int lon = 0; lon < lonB; ++lon) {
      uint32_t f = lat * stride + lon;
      uint32_t s = f + stride;
      idx.insert(idx.end(), {f, s, f + 1, s, s + 1, f + 1});
    }
  }
}

std::string formatWithCommas(uint32_t v) {
  std::string s = std::to_string(v);
  int insertPos = static_cast<int>(s.length()) - 3;
  while (insertPos > 0) {
    s.insert(static_cast<size_t>(insertPos), ",");
    insertPos -= 3;
  }
  return s;
}

} // namespace

int main(int argc, char** argv) {
  bool benchmarkOnly = false;
  std::string importArg;
  std::string recordMp4Path;
  int recordSeconds = 8;
  int maxFrames = 0;
  uint32_t activeParticles = 524288; // Default 524K live particles (press 4 for 1,048,576!)

  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--benchmark" || a == "-b") {
      benchmarkOnly = true;
    } else if ((a == "--import" || a == "-i") && i + 1 < argc) {
      importArg = argv[++i];
    } else if (a == "--particles" && i + 1 < argc) {
      activeParticles = std::clamp<uint32_t>(std::atoi(argv[++i]), 16384, kMaxGpuParticles);
    } else if (a == "--record" && i + 1 < argc) {
      recordMp4Path = argv[++i];
    } else if (a == "--seconds" && i + 1 < argc) {
      recordSeconds = std::max(1, std::atoi(argv[++i]));
    } else if (a == "--frames" && i + 1 < argc) {
      maxFrames = std::max(1, std::atoi(argv[++i]));
    } else if (a == "--help" || a == "-h") {
      std::printf(
          "BLACKWELL COSMOS — Native RTX 5070 Blackwell GPU Studio\n"
          "Usage:\n"
          "  ./bin/blackwell-cosmos                       Launch interactive native RTX 5070 window\n"
          "  ./bin/blackwell-cosmos --benchmark           Run bare-metal CUDA 13.0 PTX silicon benchmark\n"
          "  ./bin/blackwell-cosmos --import '<url|json>' Load any harmonices.app ?u= link or .json file\n"
          "  ./bin/blackwell-cosmos --particles 1048576   Start directly with 1.05M GDDR7 particles\n"
          "  ./bin/blackwell-cosmos --record out.mp4      Record 60 FPS hardware MP4 video\n");
      return 0;
    }
  }

  if (benchmarkOnly) {
    return runBlackwellCudaBenchmark();
  }

  // Self-bootstrap NVIDIA PRIME Render Offload BEFORE libGL.so.1 is opened so XWayland/X11
  // binds 100% directly to the NVIDIA GeForce RTX 5070 Laptop GPU with zero terminal env flags!
  const char* primeEnv = std::getenv("__NV_PRIME_RENDER_OFFLOAD");
  if (!primeEnv || std::string(primeEnv) != "1") {
    setenv("__NV_PRIME_RENDER_OFFLOAD", "1", 1);
    setenv("__GLX_VENDOR_LIBRARY_NAME", "nvidia", 1);
    setenv("__VK_LAYER_NV_optimus", "NVIDIA_only", 1);
    execv("/proc/self/exe", argv);
  }

  Display* dpy = XOpenDisplay(nullptr);
  if (!dpy) {
    std::fprintf(stderr, "No X11/XWayland DISPLAY detected — running headless CUDA PTX Silicon Benchmark:\n");
    return runBlackwellCudaBenchmark();
  }

  Gl46Api gl;
  if (!gl.loadGlx()) {
    std::fprintf(stderr, "Failed to load libGL.so.1 / GLX.\n");
    return 1;
  }

  int screen = DefaultScreen(dpy);
  int fbAttribs[] = {
      GLX_X_RENDERABLE_V, True,
      GLX_DRAWABLE_TYPE_V, GLX_WINDOW_BIT_V,
      GLX_RENDER_TYPE_V, GLX_RGBA_BIT_V,
      GLX_X_VISUAL_TYPE_V, GLX_TRUE_COLOR_V,
      GLX_RED_SIZE_V, 8,
      GLX_GREEN_SIZE_V, 8,
      GLX_BLUE_SIZE_V, 8,
      GLX_ALPHA_SIZE_V, 8,
      GLX_DEPTH_SIZE_V, 24,
      GLX_DOUBLEBUFFER_V, True,
      None};

  int fbCount = 0;
  GLXFBConfig* fbc = gl.glXChooseFBConfig(dpy, screen, fbAttribs, &fbCount);
  if (!fbc || fbCount == 0) {
    std::fprintf(stderr, "Failed to choose GLX FBConfig.\n");
    return 1;
  }
  XVisualInfo* vi = gl.glXGetVisualFromFBConfig(dpy, fbc[0]);

  int winW = 1560, winH = 920;
  XSetWindowAttributes swa{};
  swa.colormap = XCreateColormap(dpy, RootWindow(dpy, vi->screen), vi->visual, AllocNone);
  swa.event_mask = ExposureMask | KeyPressMask | ButtonPressMask | ButtonReleaseMask |
                   PointerMotionMask | StructureNotifyMask;

  Window win = XCreateWindow(
      dpy, RootWindow(dpy, vi->screen), 40, 40, winW, winH, 0, vi->depth, InputOutput,
      vi->visual, CWColormap | CWEventMask, &swa);

  Atom wmDelete = XInternAtom(dpy, "WM_DELETE_WINDOW", False);
  XSetWMProtocols(dpy, win, &wmDelete, 1);
  XStoreName(dpy, win, "BLACKWELL COSMOS — Native NVIDIA RTX 5070 1M-Particle GPU Observatory");
  XMapWindow(dpy, win);

  int ctxAttribs[] = {
      GLX_CONTEXT_MAJOR_VERSION_ARB_V, 4,
      GLX_CONTEXT_MINOR_VERSION_ARB_V, 6,
      GLX_CONTEXT_PROFILE_MASK_ARB_V, GLX_CONTEXT_CORE_PROFILE_BIT_ARB_V,
      None};
  GLXContext ctx = gl.glXCreateContextAttribsARB(dpy, fbc[0], nullptr, True, ctxAttribs);
  XFree(fbc);
  XFree(vi);
  if (!ctx) {
    std::fprintf(stderr, "Failed to create OpenGL 4.6 Core context.\n");
    return 1;
  }
  gl.glXMakeCurrent(dpy, win, ctx);
  if (!gl.loadFunctions()) return 1;

  bool vsyncEnabled = false; // Default uncapped so user immediately sees true 200-500+ FPS Blackwell speed!
  if (gl.glXSwapIntervalEXT) {
    gl.glXSwapIntervalEXT(dpy, win, vsyncEnabled ? 1 : 0);
  }

  std::string gpuRenderer = reinterpret_cast<const char*>(gl.glGetString(GL_RENDERER_V));
  std::string gpuVersion = reinterpret_cast<const char*>(gl.glGetString(GL_VERSION_V));
  std::printf("BLACKWELL COSMOS initialized on: %s (%s)\n", gpuRenderer.c_str(), gpuVersion.c_str());

  NvmlApi nvml;
  nvml.init();

  PipeWireSynthesizer synth;
  if (recordMp4Path.empty() && maxFrames == 0) {
    synth.start();
  }

  // Compile GLSL 4.60 Compute + Multi-Pass HDR Programs
  GLuint progCompute = linkGlProgram(
      gl, {compileGlShader(gl, GL_COMPUTE_SHADER_V, BlackwellShaders::kParticleComputeGlsl, "ParticleCompute")},
      "ParticleComputeProg");
  GLuint progBg = linkGlProgram(
      gl, {compileGlShader(gl, GL_VERTEX_SHADER_V, BlackwellShaders::kFullscreenVs, "FullVs"),
           compileGlShader(gl, GL_FRAGMENT_SHADER_V, BlackwellShaders::kSpacetimeBgFs, "SpacetimeBgFs")},
      "SpacetimeBgProg");
  GLuint progParticles = linkGlProgram(
      gl, {compileGlShader(gl, GL_VERTEX_SHADER_V, BlackwellShaders::kParticleVs, "ParticleVs"),
           compileGlShader(gl, GL_FRAGMENT_SHADER_V, BlackwellShaders::kParticleFs, "ParticleFs")},
      "ParticlesProg");
  GLuint progSphere = linkGlProgram(
      gl, {compileGlShader(gl, GL_VERTEX_SHADER_V, BlackwellShaders::kSphereVs, "SphereVs"),
           compileGlShader(gl, GL_FRAGMENT_SHADER_V, BlackwellShaders::kSphereFs, "SphereFs")},
      "SphereProg");
  GLuint progRibbon = linkGlProgram(
      gl, {compileGlShader(gl, GL_VERTEX_SHADER_V, BlackwellShaders::kRibbonVs, "RibbonVs"),
           compileGlShader(gl, GL_FRAGMENT_SHADER_V, BlackwellShaders::kRibbonFs, "RibbonFs")},
      "RibbonProg");
  GLuint progBloom = linkGlProgram(
      gl, {compileGlShader(gl, GL_VERTEX_SHADER_V, BlackwellShaders::kFullscreenVs, "BloomVs"),
           compileGlShader(gl, GL_FRAGMENT_SHADER_V, BlackwellShaders::kBloomBlurFs, "BloomFs")},
      "BloomProg");
  GLuint progComposite = linkGlProgram(
      gl, {compileGlShader(gl, GL_VERTEX_SHADER_V, BlackwellShaders::kFullscreenVs, "CompVs"),
           compileGlShader(gl, GL_FRAGMENT_SHADER_V, BlackwellShaders::kCompositeFs, "CompFs")},
      "CompositeProg");
  GLuint progHud = linkGlProgram(
      gl, {compileGlShader(gl, GL_VERTEX_SHADER_V, BlackwellShaders::kFullscreenVs, "HudVs"),
           compileGlShader(gl, GL_FRAGMENT_SHADER_V, BlackwellShaders::kHudTexFs, "HudFs")},
      "HudProg");

  // Allocate GDDR7 SSBOs for 1,048,576 particles + 64 massive bodies
  GLuint ssboPos = 0, ssboVel = 0, ssboBodies = 0;
  gl.glGenBuffers(1, &ssboPos);
  gl.glBindBuffer(GL_SHADER_STORAGE_BUFFER_V, ssboPos);
  gl.glBufferData(GL_SHADER_STORAGE_BUFFER_V, kMaxGpuParticles * 4 * sizeof(float), nullptr, GL_DYNAMIC_DRAW_V);

  gl.glGenBuffers(1, &ssboVel);
  gl.glBindBuffer(GL_SHADER_STORAGE_BUFFER_V, ssboVel);
  gl.glBufferData(GL_SHADER_STORAGE_BUFFER_V, kMaxGpuParticles * 4 * sizeof(float), nullptr, GL_DYNAMIC_DRAW_V);

  gl.glGenBuffers(1, &ssboBodies);
  gl.glBindBuffer(GL_SHADER_STORAGE_BUFFER_V, ssboBodies);
  gl.glBufferData(GL_SHADER_STORAGE_BUFFER_V, kMaxBodies * 8 * sizeof(float), nullptr, GL_DYNAMIC_DRAW_V);

  gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_V, 0, ssboPos);
  gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_V, 1, ssboVel);
  gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_V, 2, ssboBodies);

  GLuint emptyVao = 0;
  gl.glGenVertexArrays(1, &emptyVao);

  // Sphere VAO
  std::vector<float> sphereVerts;
  std::vector<uint32_t> sphereIdx;
  buildSphereMesh(sphereVerts, sphereIdx, 22, 32);
  GLuint sphereVao = 0, sphereVbo = 0, sphereEbo = 0;
  gl.glGenVertexArrays(1, &sphereVao);
  gl.glBindVertexArray(sphereVao);
  gl.glGenBuffers(1, &sphereVbo);
  gl.glBindBuffer(GL_ARRAY_BUFFER_V, sphereVbo);
  gl.glBufferData(GL_ARRAY_BUFFER_V, sphereVerts.size() * sizeof(float), sphereVerts.data(), GL_STATIC_DRAW_V);
  gl.glGenBuffers(1, &sphereEbo);
  gl.glBindBuffer(GL_ELEMENT_ARRAY_BUFFER_V, sphereEbo);
  gl.glBufferData(GL_ELEMENT_ARRAY_BUFFER_V, sphereIdx.size() * sizeof(uint32_t), sphereIdx.data(), GL_STATIC_DRAW_V);
  gl.glEnableVertexAttribArray(0);
  gl.glVertexAttribPointer(0, 3, GL_FLOAT_V, GL_FALSE_V, 24, reinterpret_cast<void*>(0));
  gl.glEnableVertexAttribArray(1);
  gl.glVertexAttribPointer(1, 3, GL_FLOAT_V, GL_FALSE_V, 24, reinterpret_cast<void*>(12));

  // Instanced 3D Ribbon VAO
  GLuint ribbonVao = 0, ribbonVbo = 0;
  gl.glGenVertexArrays(1, &ribbonVao);
  gl.glBindVertexArray(ribbonVao);
  gl.glGenBuffers(1, &ribbonVbo);
  gl.glBindBuffer(GL_ARRAY_BUFFER_V, ribbonVbo);
  gl.glBufferData(GL_ARRAY_BUFFER_V, kMaxRibbons * 12 * sizeof(float), nullptr, GL_DYNAMIC_DRAW_V);
  for (GLuint loc = 0; loc < 3; ++loc) {
    gl.glEnableVertexAttribArray(loc);
    gl.glVertexAttribPointer(loc, 4, GL_FLOAT_V, GL_FALSE_V, 48, reinterpret_cast<void*>(static_cast<uintptr_t>(loc * 16)));
    gl.glVertexAttribDivisor(loc, 1);
  }

  // HUD Texture
  BitmapHudBuffer hud(696, 168);
  GLuint hudTex = 0;
  gl.glGenTextures(1, &hudTex);
  gl.glBindTexture(GL_TEXTURE_2D_V, hudTex);
  gl.glTexImage2D(GL_TEXTURE_2D_V, 0, GL_RGBA8_V, hud.width, hud.height, 0, GL_RGBA_V, GL_UNSIGNED_BYTE_V, hud.rgba.data());
  gl.glTexParameteri(GL_TEXTURE_2D_V, GL_TEXTURE_MIN_FILTER_V, GL_NEAREST_V);
  gl.glTexParameteri(GL_TEXTURE_2D_V, GL_TEXTURE_MAG_FILTER_V, GL_NEAREST_V);

  // Offscreen RGBA16F HDR & Half-Res Bloom Framebuffers
  GLuint hdrFbo = 0, hdrColorTex = 0, hdrDepthRbo = 0;
  GLuint bloomFboA = 0, bloomTexA = 0, bloomFboB = 0, bloomTexB = 0;
  int fboW = 0, fboH = 0;

  auto ensureFbos = [&](int w, int h) {
    if (w == fboW && h == fboH && hdrFbo != 0) return;
    if (hdrFbo) {
      gl.glDeleteFramebuffers(1, &hdrFbo);
      gl.glDeleteTextures(1, &hdrColorTex);
      gl.glDeleteRenderbuffers(1, &hdrDepthRbo);
      gl.glDeleteFramebuffers(1, &bloomFboA);
      gl.glDeleteTextures(1, &bloomTexA);
      gl.glDeleteFramebuffers(1, &bloomFboB);
      gl.glDeleteTextures(1, &bloomTexB);
    }
    fboW = std::max(64, w);
    fboH = std::max(64, h);
    int bw = std::max(32, fboW / 2), bh = std::max(32, fboH / 2);

    auto makeHdrTex = [&](GLuint& tex, int tw, int th) {
      gl.glGenTextures(1, &tex);
      gl.glBindTexture(GL_TEXTURE_2D_V, tex);
      gl.glTexImage2D(GL_TEXTURE_2D_V, 0, GL_RGBA16F_V, tw, th, 0, GL_RGBA_V, GL_FLOAT_V, nullptr);
      gl.glTexParameteri(GL_TEXTURE_2D_V, GL_TEXTURE_MIN_FILTER_V, GL_LINEAR_V);
      gl.glTexParameteri(GL_TEXTURE_2D_V, GL_TEXTURE_MAG_FILTER_V, GL_LINEAR_V);
      gl.glTexParameteri(GL_TEXTURE_2D_V, GL_TEXTURE_WRAP_S_V, GL_CLAMP_TO_EDGE_V);
      gl.glTexParameteri(GL_TEXTURE_2D_V, GL_TEXTURE_WRAP_T_V, GL_CLAMP_TO_EDGE_V);
    };

    makeHdrTex(hdrColorTex, fboW, fboH);
    gl.glGenRenderbuffers(1, &hdrDepthRbo);
    gl.glBindRenderbuffer(GL_RENDERBUFFER_V, hdrDepthRbo);
    gl.glRenderbufferStorage(GL_RENDERBUFFER_V, GL_DEPTH_COMPONENT24_V, fboW, fboH);

    gl.glGenFramebuffers(1, &hdrFbo);
    gl.glBindFramebuffer(GL_FRAMEBUFFER_V, hdrFbo);
    gl.glFramebufferTexture2D(GL_FRAMEBUFFER_V, GL_COLOR_ATTACHMENT0_V, GL_TEXTURE_2D_V, hdrColorTex, 0);
    gl.glFramebufferRenderbuffer(GL_FRAMEBUFFER_V, GL_DEPTH_ATTACHMENT_V, GL_RENDERBUFFER_V, hdrDepthRbo);

    makeHdrTex(bloomTexA, bw, bh);
    gl.glGenFramebuffers(1, &bloomFboA);
    gl.glBindFramebuffer(GL_FRAMEBUFFER_V, bloomFboA);
    gl.glFramebufferTexture2D(GL_FRAMEBUFFER_V, GL_COLOR_ATTACHMENT0_V, GL_TEXTURE_2D_V, bloomTexA, 0);

    makeHdrTex(bloomTexB, bw, bh);
    gl.glGenFramebuffers(1, &bloomFboB);
    gl.glBindFramebuffer(GL_FRAMEBUFFER_V, bloomFboB);
    gl.glFramebufferTexture2D(GL_FRAMEBUFFER_V, GL_COLOR_ATTACHMENT0_V, GL_TEXTURE_2D_V, bloomTexB, 0);

    gl.glBindFramebuffer(GL_FRAMEBUFFER_V, 0);
  };

  // Load Presets (+ optional --import HARMONICES universe!)
  std::vector<BlackwellPreset> presets = buildBlackwellPresets();
  if (!importArg.empty()) {
    BlackwellPreset imported;
    if (importHarmonicesUniverse(importArg, imported)) {
      presets.insert(presets.begin(), imported);
      std::printf("Imported HARMONICES universe (%zu bodies)!\n", presets[0].bodies.size());
    } else {
      std::fprintf(stderr, "Warning: Could not parse --import argument; starting default preset.\n");
    }
  }

  int presetIdx = 0;
  std::vector<MassiveBody> bodies;

  static const float kPalette[6][3] = {
      {1.00f, 0.72f, 0.18f},
      {0.32f, 0.88f, 0.62f},
      {0.42f, 0.65f, 1.00f},
      {0.98f, 0.36f, 0.44f},
      {0.82f, 0.48f, 1.00f},
      {1.00f, 0.86f, 0.42f},
  };

  auto seedParticlesForPreset = [&](const BlackwellPreset& p) {
    bodies = p.bodies;
    double hubM = 0.0, hx = 0.0, hy = 0.0, hz = 0.0;
    for (const auto& b : bodies) {
      if (b.kind == 0 || bodies.size() <= 3) {
        hubM += b.mass;
        hx += b.mass * b.px;
        hy += b.mass * b.py;
        hz += b.mass * b.pz;
      }
    }
    if (hubM <= 0.0) hubM = 20000.0;
    else { hx /= hubM; hy /= hubM; hz /= hubM; }

    std::vector<float> initPos(kMaxGpuParticles * 4);
    std::vector<float> initVel(kMaxGpuParticles * 4);
    std::mt19937 rng(20261224 + presetIdx * 97);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    for (uint32_t i = 0; i < kMaxGpuParticles; ++i) {
      float t = u01(rng);
      float r = p.diskInnerR + std::pow(t, 0.82f) * (p.diskOuterR - p.diskInnerR);
      float ang = u01(rng) * 6.2831853f;
      float tilt = 0.14f * std::sin(ang + r * 0.008f);
      float z = gauss(rng) * (p.diskThickness * (0.25f + 0.75f * (r / p.diskOuterR))) + r * tilt;

      float px = static_cast<float>(hx) + r * std::cos(ang);
      float py = static_cast<float>(hy) + r * std::sin(ang);
      float pz = static_cast<float>(hz) + z;

      float dir = (p.counterRotateOuterDisk && r > 200.0f) ? -1.0f : 1.0f;
      float speed = std::sqrt(static_cast<float>(hubM) / std::max(20.0f, r));
      float vx = -std::sin(ang) * speed * dir;
      float vy = std::cos(ang) * speed * dir;
      float vz = std::cos(ang) * speed * tilt * 0.35f;

      initPos[i * 4 + 0] = px;
      initPos[i * 4 + 1] = py;
      initPos[i * 4 + 2] = pz;
      initPos[i * 4 + 3] = dir;

      initVel[i * 4 + 0] = vx;
      initVel[i * 4 + 1] = vy;
      initVel[i * 4 + 2] = vz;
      initVel[i * 4 + 3] = speed * 0.04f;
    }

    gl.glBindBuffer(GL_SHADER_STORAGE_BUFFER_V, ssboPos);
    gl.glBufferSubData(GL_SHADER_STORAGE_BUFFER_V, 0, initPos.size() * sizeof(float), initPos.data());
    gl.glBindBuffer(GL_SHADER_STORAGE_BUFFER_V, ssboVel);
    gl.glBufferSubData(GL_SHADER_STORAGE_BUFFER_V, 0, initVel.size() * sizeof(float), initVel.data());

    // Prewarm 80 Yoshida steps so 3D orbital ribbons are immediately visible!
    for (int s = 0; s < 80; ++s) {
      stepYoshida4_3D(bodies, 0.025, 1.0, p.softening);
      for (auto& b : bodies) {
        b.trail.push_back({(float)b.px, (float)b.py, (float)b.pz});
      }
    }
  };

  seedParticlesForPreset(presets[presetIdx]);

  // Optional FFmpeg hardware NVENC / x264 recorder pipe
  FILE* ffmpegPipe = nullptr;
  std::vector<uint8_t> recordFrameBuf;
  int totalRecordFrames = recordSeconds * 60;
  if (!recordMp4Path.empty()) {
    std::string cmd = "ffmpeg -y -f rawvideo -pix_fmt rgba -s " + std::to_string(winW) + "x" +
                      std::to_string(winH) + " -r 60 -i - -vf vflip -c:v h264_nvenc -preset p4 -b:v 18M -pix_fmt yuv420p '" +
                      recordMp4Path + "' 2>/dev/null || ffmpeg -y -f rawvideo -pix_fmt rgba -s " +
                      std::to_string(winW) + "x" + std::to_string(winH) + " -r 60 -i - -vf vflip -c:v libx264 -preset fast -crf 18 -pix_fmt yuv420p '" +
                      recordMp4Path + "' 2>/dev/null";
    ffmpegPipe = popen(cmd.c_str(), "w");
    recordFrameBuf.resize(static_cast<size_t>(winW) * winH * 4);
    maxFrames = totalRecordFrames;
  }

  // Camera & interactive state
  float camYaw = -0.54f;
  float camPitch = 0.56f;
  float camDist = 790.0f;
  bool autoSpin = true;
  bool paused = false;
  bool showGrid = true;
  bool showBloom = true;
  bool showHud = true;
  bool dragging = false;
  int lastMouseX = 0, lastMouseY = 0;

  std::vector<float> bodyUpload(kMaxBodies * 8, 0.0f);
  std::vector<float> ribbonData(kMaxRibbons * 12, 0.0f);

  auto tPrev = std::chrono::steady_clock::now();
  auto tFpsStart = tPrev;
  int fpsFrames = 0;
  float displayFps = 120.0f;
  float displayMs = 8.3f;
  double simTime = 0.0;
  int renderedFrames = 0;
  NvmlTelemetrySnapshot nvmlSnap = nvml.sample();

  bool running = true;
  while (running) {
    while (XPending(dpy) > 0) {
      XEvent ev;
      XNextEvent(dpy, &ev);
      if (ev.type == ClientMessage && static_cast<Atom>(ev.xclient.data.l[0]) == wmDelete) {
        running = false;
      } else if (ev.type == ConfigureNotify) {
        if (recordMp4Path.empty()) {
          winW = std::max(320, ev.xconfigure.width);
          winH = std::max(240, ev.xconfigure.height);
        }
      } else if (ev.type == ButtonPress) {
        if (ev.xbutton.button == Button1) {
          dragging = true;
          lastMouseX = ev.xbutton.x;
          lastMouseY = ev.xbutton.y;
          autoSpin = false;
        } else if (ev.xbutton.button == Button4) {
          camDist = std::max(140.0f, camDist * 0.89f);
        } else if (ev.xbutton.button == Button5) {
          camDist = std::min(2800.0f, camDist * 1.12f);
        }
      } else if (ev.type == ButtonRelease && ev.xbutton.button == Button1) {
        dragging = false;
      } else if (ev.type == MotionNotify && dragging) {
        int dx = ev.xmotion.x - lastMouseX;
        int dy = ev.xmotion.y - lastMouseY;
        lastMouseX = ev.xmotion.x;
        lastMouseY = ev.xmotion.y;
        camYaw -= dx * 0.0065f;
        camPitch = std::clamp(camPitch + dy * 0.0055f, -1.30f, 1.45f);
      } else if (ev.type == KeyPress) {
        KeySym ks = XLookupKeysym(&ev.xkey, 0);
        if (ks == XK_Escape || ks == XK_q || ks == XK_Q) running = false;
        else if (ks == XK_space) paused = !paused;
        else if (ks == XK_1) activeParticles = 131072;
        else if (ks == XK_2) activeParticles = 262144;
        else if (ks == XK_3) activeParticles = 524288;
        else if (ks == XK_4) activeParticles = 1048576;
        else if (ks == XK_p || ks == XK_P) {
          presetIdx = (presetIdx + 1) % static_cast<int>(presets.size());
          seedParticlesForPreset(presets[presetIdx]);
        } else if (ks == XK_r || ks == XK_R) {
          seedParticlesForPreset(presets[presetIdx]);
        } else if (ks == XK_v || ks == XK_V) {
          vsyncEnabled = !vsyncEnabled;
          if (gl.glXSwapIntervalEXT) gl.glXSwapIntervalEXT(dpy, win, vsyncEnabled ? 1 : 0);
        } else if (ks == XK_m || ks == XK_M) {
          synth.toggleMute();
        } else if (ks == XK_g || ks == XK_G) {
          showGrid = !showGrid;
        } else if (ks == XK_b || ks == XK_B) {
          showBloom = !showBloom;
        } else if (ks == XK_h || ks == XK_H) {
          showHud = !showHud;
        } else if (ks == XK_a || ks == XK_A) {
          autoSpin = !autoSpin;
        }
      }
    }

    auto tNow = std::chrono::steady_clock::now();
    float rawDt = std::chrono::duration<float>(tNow - tPrev).count();
    tPrev = tNow;
    if (!recordMp4Path.empty()) rawDt = 1.0f / 60.0f;
    rawDt = std::clamp(rawDt, 0.0005f, 0.04f);

    ensureFbos(winW, winH);
    const BlackwellPreset& curPreset = presets[presetIdx];

    if (!paused) {
      if (autoSpin) camYaw += rawDt * 0.12f;
      double simDt = rawDt * 6.0 * curPreset.timeScale;
      simTime += simDt;

      // 8-substep 4th-order 3D Symplectic Yoshida integration for massive bodies
      int sub = 8;
      double h = simDt / sub;
      for (int s = 0; s < sub; ++s) {
        stepYoshida4_3D(bodies, h, 1.0, curPreset.softening);
      }

      // Meridian spoke crossings -> PipeWire polyphonic Keplerian chimes!
      if (!bodies.empty()) {
        double hx = bodies[0].px, hy = bodies[0].py, hz = bodies[0].pz;
        for (size_t i = 1; i < bodies.size(); ++i) {
          auto& b = bodies[i];
          double rx = b.px - hx, ry = b.py - hy, rz = b.pz - hz;
          double r = std::sqrt(rx * rx + ry * ry + rz * rz);
          double ang = std::atan2(ry, rx);
          if (b.prevAngle < 10.0 && simTime - b.lastPluckTime > 0.18) {
            // 4 cardinal spokes (-pi/2, 0, pi/2, pi)
            static const double spokes[4] = {-1.5707963, 0.0, 1.5707963, 3.1415926};
            for (double sp : spokes) {
              double d0 = std::atan2(std::sin(b.prevAngle - sp), std::cos(b.prevAngle - sp));
              double d1 = std::atan2(std::sin(ang - sp), std::cos(ang - sp));
              if (((d0 < 0 && d1 >= 0) || (d0 > 0 && d1 <= 0)) && std::abs(d1 - d0) < 1.2) {
                float hzNote = mapOrbitToKeplerHz(r, b.voiceOffset);
                float pan = std::clamp(static_cast<float>(rx / 280.0), -0.75f, 0.75f);
                float vel = std::clamp(static_cast<float>(std::sqrt(b.vx*b.vx + b.vy*b.vy) / 18.0), 0.2f, 1.0f);
                synth.triggerPluck(hzNote, pan, vel);
                b.lastPluckTime = simTime;
                b.pulseGlow = 1.4f;
                break;
              }
            }
          }
          b.prevAngle = ang;
          b.pulseGlow = std::max(0.0f, b.pulseGlow - rawDt * 1.8f);
        }
      }

      for (auto& b : bodies) {
        b.trail.push_back({(float)b.px, (float)b.py, (float)b.pz});
        if (b.trail.size() > 220) b.trail.pop_front();
      }
    }

    // Upload massive bodies to SSBO binding 2
    int bCount = std::min<int>(static_cast<int>(bodies.size()), kMaxBodies);
    Vec3f hubPos{0, 0, 0};
    double totM = 0.0;
    for (int i = 0; i < bCount; ++i) {
      const auto& b = bodies[i];
      totM += b.mass;
      hubPos.x += static_cast<float>(b.mass * b.px);
      hubPos.y += static_cast<float>(b.mass * b.py);
      hubPos.z += static_cast<float>(b.mass * b.pz);

      const float* col = kPalette[b.colorIndex % 6];
      bodyUpload[i * 8 + 0] = static_cast<float>(b.px);
      bodyUpload[i * 8 + 1] = static_cast<float>(b.py);
      bodyUpload[i * 8 + 2] = static_cast<float>(b.pz);
      bodyUpload[i * 8 + 3] = static_cast<float>(b.mass);
      bodyUpload[i * 8 + 4] = col[0] * (1.0f + b.pulseGlow * 0.8f);
      bodyUpload[i * 8 + 5] = col[1] * (1.0f + b.pulseGlow * 0.8f);
      bodyUpload[i * 8 + 6] = col[2] * (1.0f + b.pulseGlow * 0.8f);
      bodyUpload[i * 8 + 7] = b.radius;
    }
    if (totM > 0.0) {
      hubPos.x /= static_cast<float>(totM);
      hubPos.y /= static_cast<float>(totM);
      hubPos.z /= static_cast<float>(totM);
    }
    gl.glBindBuffer(GL_SHADER_STORAGE_BUFFER_V, ssboBodies);
    gl.glBufferSubData(GL_SHADER_STORAGE_BUFFER_V, 0, bCount * 8 * sizeof(float), bodyUpload.data());

    // 1. DISPATCH GLSL 4.60 GPU COMPUTE SHADER ON BLACKWELL SMs (up to 1,048,576 particles!)
    if (!paused) {
      gl.glUseProgram(progCompute);
      gl.glUniform1i(gl.glGetUniformLocation(progCompute, "uParticleCount"), static_cast<int>(activeParticles));
      gl.glUniform1i(gl.glGetUniformLocation(progCompute, "uBodyCount"), bCount);
      gl.glUniform1f(gl.glGetUniformLocation(progCompute, "uDt"), static_cast<float>(rawDt * 6.0 * curPreset.timeScale));
      gl.glUniform1f(gl.glGetUniformLocation(progCompute, "uSoftening2"), static_cast<float>(curPreset.softening * curPreset.softening + 4.0));
      gl.glUniform3f(gl.glGetUniformLocation(progCompute, "uHubPos"), hubPos.x, hubPos.y, hubPos.z);

      GLuint groups = (activeParticles + 255) / 256;
      gl.glDispatchCompute(groups, 1, 1);
      gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT_V | GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT_V);
    }

    // Build 3D Camera Matrices
    float cp = std::cos(camPitch), sp = std::sin(camPitch);
    float cy = std::cos(camYaw), sy = std::sin(camYaw);
    Vec3f camEye{
        hubPos.x + sy * cp * camDist,
        hubPos.y - cy * cp * camDist,
        hubPos.z + sp * camDist};
    Vec3f upHint = (std::abs(camPitch) > 1.36f)
                       ? Vec3f{-sy * (camPitch > 0 ? 1.0f : -1.0f), cy * (camPitch > 0 ? 1.0f : -1.0f), 0.15f}
                       : Vec3f{0.0f, 0.0f, 1.0f};
    Mat4 view = mat4LookAtGL(camEye, hubPos, upHint);
    Mat4 proj = mat4PerspectiveGL(46.0f * 3.14159265f / 180.0f, static_cast<float>(fboW) / fboH, 4.0f, 9500.0f);
    Mat4 viewProj = mat4Mul(proj, view);
    Mat4 invViewProj = mat4Invert(viewProj);

    // Build 3D Ribbon Instances (Trails + Meridian Spokes + Elevation Stems)
    uint32_t ribbonCount = 0;
    auto pushRibbon = [&](Vec3f p0, Vec3f p1, float r, float g, float b, float a, float hw, float boost) {
      if (ribbonCount >= kMaxRibbons) return;
      size_t base = static_cast<size_t>(ribbonCount) * 12;
      ribbonData[base + 0] = p0.x; ribbonData[base + 1] = p0.y; ribbonData[base + 2] = p0.z; ribbonData[base + 3] = hw;
      ribbonData[base + 4] = p1.x; ribbonData[base + 5] = p1.y; ribbonData[base + 6] = p1.z; ribbonData[base + 7] = boost;
      ribbonData[base + 8] = r;    ribbonData[base + 9] = g;    ribbonData[base + 10] = b;   ribbonData[base + 11] = a;
      ++ribbonCount;
    };

    // 4 Cardinal Meridian Harp Spokes
    for (int s = 0; s < 4; ++s) {
      float a = -1.5707963f + s * 1.5707963f;
      Vec3f p0{hubPos.x + std::cos(a) * 24.0f, hubPos.y + std::sin(a) * 24.0f, hubPos.z};
      Vec3f p1{hubPos.x + std::cos(a) * 440.0f, hubPos.y + std::sin(a) * 440.0f, hubPos.z};
      pushRibbon(p0, p1, 0.55f, 0.65f, 1.0f, 0.48f, 1.8f, 1.3f);
    }

    for (int i = 0; i < bCount; ++i) {
      const auto& b = bodies[i];
      const float* col = kPalette[b.colorIndex % 6];
      size_t tLen = b.trail.size();
      for (size_t k = 1; k < tLen; ++k) {
        float t = static_cast<float>(k) / tLen;
        pushRibbon(b.trail[k - 1], b.trail[k], col[0], col[1], col[2], 0.14f + t * t * 0.95f, 1.3f + t * 1.8f, 1.5f);
      }
      if (std::abs(b.pz - hubPos.z) > 3.0) {
        pushRibbon({(float)b.px, (float)b.py, hubPos.z}, {(float)b.px, (float)b.py, (float)b.pz},
                   col[0], col[1], col[2], 0.65f, 1.4f, 1.3f);
      }
    }
    if (ribbonCount > 0) {
      gl.glBindBuffer(GL_ARRAY_BUFFER_V, ribbonVbo);
      gl.glBufferSubData(GL_ARRAY_BUFFER_V, 0, ribbonCount * 12 * sizeof(float), ribbonData.data());
    }

    // 2. RENDER HDR SCENE PASS -> hdrFbo (RGBA16F)
    gl.glBindFramebuffer(GL_FRAMEBUFFER_V, hdrFbo);
    gl.glViewport(0, 0, fboW, fboH);
    gl.glDepthMask(GL_TRUE_V);
    gl.glClearColor(0.003f, 0.005f, 0.015f, 1.0f);
    gl.glClear(GL_COLOR_BUFFER_BIT_V | GL_DEPTH_BUFFER_BIT_V);

    // 2A: Lensed Starfield + Curved 3D Spacetime Geodesic Funnel
    gl.glDisable(GL_DEPTH_TEST_V);
    gl.glDisable(GL_BLEND_V);
    gl.glUseProgram(progBg);
    gl.glUniformMatrix4fv(gl.glGetUniformLocation(progBg, "uInvViewProj"), 1, GL_FALSE_V, invViewProj.m);
    gl.glUniform3f(gl.glGetUniformLocation(progBg, "uCamEye"), camEye.x, camEye.y, camEye.z);
    gl.glUniform3f(gl.glGetUniformLocation(progBg, "uHubPos"), hubPos.x, hubPos.y, hubPos.z);
    gl.glUniform1i(gl.glGetUniformLocation(progBg, "uBodyCount"), bCount);
    gl.glUniform1f(gl.glGetUniformLocation(progBg, "uTime"), static_cast<float>(simTime));
    gl.glUniform1i(gl.glGetUniformLocation(progBg, "uShowGrid"), showGrid ? 1 : 0);
    gl.glBindVertexArray(emptyVao);
    gl.glDrawArrays(GL_TRIANGLES_V, 0, 3);

    // 2B: Multi-Star Lit 3D Celestial Spheres (writes depth)
    gl.glEnable(GL_DEPTH_TEST_V);
    gl.glDepthFunc(GL_LESS_V);
    gl.glDepthMask(GL_TRUE_V);
    if (bCount > 0) {
      gl.glUseProgram(progSphere);
      gl.glUniformMatrix4fv(gl.glGetUniformLocation(progSphere, "uViewProj"), 1, GL_FALSE_V, viewProj.m);
      gl.glUniform3f(gl.glGetUniformLocation(progSphere, "uCamEye"), camEye.x, camEye.y, camEye.z);
      gl.glUniform1i(gl.glGetUniformLocation(progSphere, "uBodyCount"), bCount);
      gl.glUniform1f(gl.glGetUniformLocation(progSphere, "uTime"), static_cast<float>(simTime));
      gl.glBindVertexArray(sphereVao);
      gl.glDrawElementsInstanced(GL_TRIANGLES_V, static_cast<GLsizei>(sphereIdx.size()), GL_UNSIGNED_INT_V, nullptr, bCount);
    }

    // 2C: 1,048,576 Relativistic Doppler Stardust Particles (additive HDR, depth-tested!)
    gl.glDepthMask(GL_FALSE_V);
    gl.glEnable(GL_BLEND_V);
    gl.glBlendFunc(GL_ONE_V, GL_ONE_V);
    gl.glEnable(GL_PROGRAM_POINT_SIZE_V);
    gl.glUseProgram(progParticles);
    gl.glUniformMatrix4fv(gl.glGetUniformLocation(progParticles, "uViewProj"), 1, GL_FALSE_V, viewProj.m);
    gl.glUniform3f(gl.glGetUniformLocation(progParticles, "uCamEye"), camEye.x, camEye.y, camEye.z);
    float ptScale = (activeParticles >= 1000000) ? 880.0f : (activeParticles >= 500000 ? 1050.0f : 1280.0f);
    gl.glUniform1f(gl.glGetUniformLocation(progParticles, "uPointScale"), ptScale);
    gl.glBindVertexArray(emptyVao);
    gl.glDrawArrays(GL_POINTS_V, 0, static_cast<GLsizei>(activeParticles));

    // 2D: Instanced Anti-Aliased 3D HDR Orbital Ribbons
    if (ribbonCount > 0) {
      gl.glUseProgram(progRibbon);
      gl.glUniformMatrix4fv(gl.glGetUniformLocation(progRibbon, "uViewProj"), 1, GL_FALSE_V, viewProj.m);
      gl.glUniform2f(gl.glGetUniformLocation(progRibbon, "uViewport"), static_cast<float>(fboW), static_cast<float>(fboH));
      gl.glBindVertexArray(ribbonVao);
      gl.glDrawArraysInstanced(GL_TRIANGLES_V, 0, 6, static_cast<GLsizei>(ribbonCount));
    }

    // 3. DUAL-PASS SEPARABLE RGBA16F HDR GAUSSIAN BLOOM
    int bw = std::max(32, fboW / 2), bh = std::max(32, fboH / 2);
    gl.glDisable(GL_BLEND_V);
    gl.glDisable(GL_DEPTH_TEST_V);
    gl.glBindVertexArray(emptyVao);

    if (showBloom) {
      gl.glBindFramebuffer(GL_FRAMEBUFFER_V, bloomFboA);
      gl.glViewport(0, 0, bw, bh);
      gl.glUseProgram(progBloom);
      gl.glActiveTexture(GL_TEXTURE0_V);
      gl.glBindTexture(GL_TEXTURE_2D_V, hdrColorTex);
      gl.glUniform1i(gl.glGetUniformLocation(progBloom, "uTex"), 0);
      gl.glUniform2f(gl.glGetUniformLocation(progBloom, "uStep"), 1.35f / fboW, 0.0f);
      gl.glUniform1i(gl.glGetUniformLocation(progBloom, "uBrightPass"), 1);
      gl.glDrawArrays(GL_TRIANGLES_V, 0, 3);

      gl.glBindFramebuffer(GL_FRAMEBUFFER_V, bloomFboB);
      gl.glBindTexture(GL_TEXTURE_2D_V, bloomTexA);
      gl.glUniform2f(gl.glGetUniformLocation(progBloom, "uStep"), 0.0f, 1.35f / bh);
      gl.glUniform1i(gl.glGetUniformLocation(progBloom, "uBrightPass"), 0);
      gl.glDrawArrays(GL_TRIANGLES_V, 0, 3);
    }

    // 4. ACES FILMIC COMPOSITE -> DEFAULT SWAPCHAIN
    gl.glBindFramebuffer(GL_FRAMEBUFFER_V, 0);
    gl.glViewport(0, 0, fboW, fboH);
    gl.glUseProgram(progComposite);
    gl.glActiveTexture(GL_TEXTURE0_V);
    gl.glBindTexture(GL_TEXTURE_2D_V, hdrColorTex);
    gl.glUniform1i(gl.glGetUniformLocation(progComposite, "uHdrTex"), 0);
    gl.glActiveTexture(GL_TEXTURE1_V);
    gl.glBindTexture(GL_TEXTURE_2D_V, bloomTexB);
    gl.glUniform1i(gl.glGetUniformLocation(progComposite, "uBloomTex"), 1);
    gl.glUniform1f(gl.glGetUniformLocation(progComposite, "uBloomStrength"), showBloom ? 0.92f : 0.0f);
    gl.glUniform1f(gl.glGetUniformLocation(progComposite, "uExposure"), 1.08f);
    gl.glDrawArrays(GL_TRIANGLES_V, 0, 3);

    // 5. LIVE NVML BLACKWELL SILICON TELEMETRY HUD OVERLAY
    fpsFrames++;
    float fpsElapsed = std::chrono::duration<float>(tNow - tFpsStart).count();
    if (fpsElapsed >= 0.35f || renderedFrames == 0) {
      if (fpsElapsed >= 0.35f) {
        displayFps = fpsFrames / fpsElapsed;
        displayMs = 1000.0f / std::max(1.0f, displayFps);
        fpsFrames = 0;
        tFpsStart = tNow;
        nvmlSnap = nvml.sample();
      }

      hud.clearCard();
      hud.drawText(18, 16, "BLACKWELL COSMOS - NATIVE GPU OBSERVATORY", 185, 198, 255, 2);

      auto slashPos = gpuRenderer.find('/');
      std::string cleanGpu = (slashPos != std::string::npos) ? gpuRenderer.substr(0, slashPos) : gpuRenderer;
      std::string shortGpu = cleanGpu.substr(0, std::min<size_t>(48, cleanGpu.size()));
      hud.drawText(18, 38, "GPU: " + shortGpu, 93, 218, 158, 2);

      char line3[128];
      std::snprintf(line3, sizeof(line3), "FPS: %.0f (%.2f MS) | PARTICLES: %s",
                    displayFps, displayMs, formatWithCommas(activeParticles).c_str());
      hud.drawText(18, 60, line3, 255, 212, 102, 2);

      char line4[128];
      if (nvmlSnap.available) {
        std::snprintf(line4, sizeof(line4), "NVML: %u%% LOAD | %.1f W | %u C | %u MHZ | %u/%u MIB",
                      nvmlSnap.gpuUtilPct, nvmlSnap.powerWatts, nvmlSnap.tempC,
                      nvmlSnap.smClockMHz, nvmlSnap.vramUsedMiB, nvmlSnap.vramTotalMiB);
      } else {
        std::snprintf(line4, sizeof(line4), "VSYNC: %s | AUDIO: %s",
                      vsyncEnabled ? "ON" : "UNCAPPED", synth.isMuted() ? "MUTED" : "PIPEWIRE 48KHZ");
      }
      hud.drawText(18, 82, line4, 158, 206, 255, 2);

      char line5[128];
      std::snprintf(line5, sizeof(line5), "WORLD [%d/%zu]: %s",
                    presetIdx + 1, presets.size(), curPreset.title.c_str());
      hud.drawText(18, 106, line5, 240, 242, 252, 2);

      hud.drawText(18, 132, "[1-4] 131K..1.05M  [P] PRESET  [V] VSYNC  [M] AUDIO  [SPACE] PAUSE",
                   165, 174, 212, 1);

      gl.glActiveTexture(GL_TEXTURE0_V);
      gl.glBindTexture(GL_TEXTURE_2D_V, hudTex);
      gl.glTexSubImage2D(GL_TEXTURE_2D_V, 0, 0, 0, hud.width, hud.height, GL_RGBA_V, GL_UNSIGNED_BYTE_V, hud.rgba.data());
    }

    if (showHud) {
      gl.glViewport(14, std::max(0, fboH - hud.height - 14), hud.width, hud.height);
      gl.glEnable(GL_BLEND_V);
      gl.glBlendFunc(GL_SRC_ALPHA_V, GL_ONE_MINUS_SRC_ALPHA_V);
      gl.glUseProgram(progHud);
      gl.glActiveTexture(GL_TEXTURE0_V);
      gl.glBindTexture(GL_TEXTURE_2D_V, hudTex);
      gl.glUniform1i(gl.glGetUniformLocation(progHud, "uHudTex"), 0);
      gl.glDrawArrays(GL_TRIANGLES_V, 0, 3);
      gl.glDisable(GL_BLEND_V);
    }

    if (ffmpegPipe) {
      gl.glViewport(0, 0, fboW, fboH);
      gl.glReadPixels(0, 0, fboW, fboH, GL_RGBA_V, GL_UNSIGNED_BYTE_V, recordFrameBuf.data());
      std::fwrite(recordFrameBuf.data(), 1, recordFrameBuf.size(), ffmpegPipe);
    }

    gl.glXSwapBuffers(dpy, win);

    renderedFrames++;
    if (maxFrames > 0 && renderedFrames >= maxFrames) {
      running = false;
    }
  }

  if (ffmpegPipe) {
    pclose(ffmpegPipe);
    std::printf("Saved 60 FPS hardware MP4 recording to: %s\n", recordMp4Path.c_str());
  }

  synth.stop();
  gl.glXMakeCurrent(dpy, None, nullptr);
  gl.glXDestroyContext(dpy, ctx);
  XDestroyWindow(dpy, win);
  XCloseDisplay(dpy);
  return 0;
}
