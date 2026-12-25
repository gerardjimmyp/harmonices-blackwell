// BLACKWELL COSMOS v2.0 — Native C++20 NVIDIA RTX 5070 Blackwell GPU Astrophysics Sandbox
// Combines ALL FOUR bare-metal GPU pillars in GDDR7 VRAM (Zero Browser):
//  1) 1,048,576-Particle 3D Multigrid Poisson Self-Gravity (Milky Way x Andromeda Mergers)
//  2) 3D Compressible Gas Particle-Grid Hydrodynamics & Shock Heating
//  3) True General Relativistic Kerr Spinning Black Hole Null-Geodesic Ray-Tracer + Polar Jets
//  4) Interactive 3D Rogue Black Hole / Magnetar Pulsar Slingshot & Supernova Blast Sandbox

#include "app_options.hpp"
#include "blackwell_abi.hpp"
#include "bitmap_hud.hpp"
#include "cuda_ptx_benchmark.hpp"
#include "glsl_blackwell_shaders.hpp"
#include "harmonices_import.hpp"
#include "pipewire_synth.hpp"
#include "video_recorder.hpp"

#include <X11/cursorfont.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

constexpr uint32_t kMaxGpuParticles = 1048576; // 1,048,576 self-gravitating gas particles in GDDR7!
constexpr uint32_t kMaxBodies = 64;
constexpr uint32_t kMaxRibbons = 32000;
constexpr int kGridDim = 128;
constexpr int kGridVoxels = kGridDim * kGridDim * kGridDim; // 2,097,152 voxels
constexpr int kRhoPyramidFloats = 2097152 + 262144 + 32768 + 4096; // 2,396,160 floats

// Pyramid offsets for 128^3 -> 64^3 -> 32^3 -> 16^3 cascadic multigrid
constexpr int kOff128 = 0;
constexpr int kOff64  = 2097152;
constexpr int kOff32  = 2097152 + 262144;
constexpr int kOff16  = 2097152 + 262144 + 32768;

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

Vec3f unprojectScreenToPlaneZ(int mx, int my, int winW, int winH,
                              const Mat4& invViewProj, Vec3f camEye, float planeZ) {
  float nx = (2.0f * static_cast<float>(mx)) / std::max(1, winW) - 1.0f;
  float ny = 1.0f - (2.0f * static_cast<float>(my)) / std::max(1, winH);

  auto mulPt = [&](float zNdc) -> Vec3f {
    const float* m = invViewProj.m;
    float x = m[0]*nx + m[4]*ny + m[8]*zNdc + m[12];
    float y = m[1]*nx + m[5]*ny + m[9]*zNdc + m[13];
    float z = m[2]*nx + m[6]*ny + m[10]*zNdc + m[14];
    float w = m[3]*nx + m[7]*ny + m[11]*zNdc + m[15];
    float invW = (std::abs(w) > 1e-6f) ? (1.0f / w) : 1.0f;
    return {x * invW, y * invW, z * invW};
  };

  Vec3f farPt = mulPt(1.0f);
  float dx = farPt.x - camEye.x;
  float dy = farPt.y - camEye.y;
  float dz = farPt.z - camEye.z;
  float len = std::sqrt(dx*dx + dy*dy + dz*dz);
  if (len > 1e-5f) { dx /= len; dy /= len; dz /= len; }

  float t = 750.0f;
  if (std::abs(dz) > 0.035f) {
    float tPlane = (planeZ - camEye.z) / dz;
    if (tPlane > 15.0f && tPlane < 3600.0f) t = tPlane;
  }
  Vec3f hit{camEye.x + dx * t, camEye.y + dy * t, planeZ};
  hit.x = std::clamp(hit.x, -620.0f, 620.0f);
  hit.y = std::clamp(hit.y, -620.0f, 620.0f);
  return hit;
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

void buildSphereMesh(std::vector<float>& verts, std::vector<uint32_t>& indices, int stacks, int slices) {
  constexpr float kPi = 3.14159265359f;
  for (int i = 0; i <= stacks; ++i) {
    float v = static_cast<float>(i) / stacks;
    float phi = v * kPi;
    for (int j = 0; j <= slices; ++j) {
      float u = static_cast<float>(j) / slices;
      float theta = u * 2.0f * kPi;
      float x = std::sin(phi) * std::cos(theta);
      float y = std::sin(phi) * std::sin(theta);
      float z = std::cos(phi);
      verts.insert(verts.end(), {x, y, z, x, y, z});
    }
  }
  for (int i = 0; i < stacks; ++i) {
    for (int j = 0; j < slices; ++j) {
      uint32_t a = i * (slices + 1) + j;
      uint32_t b = a + slices + 1;
      indices.insert(indices.end(), {a, b, a + 1, b, b + 1, a + 1});
    }
  }
}

std::string formatWithCommas(uint32_t val) {
  std::string s = std::to_string(val);
  int ins = static_cast<int>(s.length()) - 3;
  while (ins > 0) {
    s.insert(static_cast<size_t>(ins), ",");
    ins -= 3;
  }
  return s;
}

// True only when NVIDIA's kernel driver is loaded and the user has not chosen a GPU themselves.
bool shouldForceNvidiaGlx(const char* driverFile, const char* primeEnv, const char* vendorEnv) {
  return !primeEnv && !vendorEnv && access(driverFile, R_OK) == 0;
}

} // namespace

int main(int argc, char** argv) {
  std::signal(SIGPIPE, SIG_IGN);

  bool benchmarkOnly = false;
  CommonOptions options;
  std::string recordMp4Path;
  int recordSeconds = 8;
  constexpr int kDefaultW = 1560, kDefaultH = 920;
  int videoW = kDefaultW, videoH = kDefaultH;
  bool videoSizeGiven = false;
  int maxFrames = 0;

  for (int i = 1; i < argc; ++i) {
    if (parseCommonOption(argc, argv, i, options)) continue;
    std::string a = argv[i];
    if (a == "--benchmark" || a == "-b") {
      benchmarkOnly = true;
    } else if (a == "--record" && i + 1 < argc) {
      recordMp4Path = argv[++i];
    } else if (a == "--size" && i + 1 < argc) {
      if (!parseVideoSize(argv[++i], videoW, videoH)) {
        std::fprintf(stderr, "--size needs WIDTHxHEIGHT with even numbers from 320 to 4096, for example 3840x2160 (got '%s')\n", argv[i]);
        return 1;
      }
      videoSizeGiven = true;
    } else if (a == "--record" || a == "--size") {
      std::fprintf(stderr, "%s needs a value\n", a.c_str());
      return 1;
    } else if (a == "--seconds" && i + 1 < argc) {
      recordSeconds = std::max(1, std::atoi(argv[++i]));
    } else if (a == "--frames" && i + 1 < argc) {
      maxFrames = std::max(1, std::atoi(argv[++i]));
    } else if (a == "--help" || a == "-h") {
      std::printf(
          "BLACKWELL COSMOS v2.0 — Native RTX 5070 Relativistic Self-Gravitating Gas & Kerr Black Hole Studio\n"
          "Usage:\n"
          "  ./bin/blackwell-cosmos                       Launch interactive 1M-particle RTX 5070 studio\n"
          "  ./bin/blackwell-cosmos --benchmark           Run bare-metal CUDA 13.0 PTX silicon benchmark\n"
          "  ./bin/blackwell-cosmos --import '<url|json>' Load any harmonices.app ?u= link or .json file\n"
          "  ./bin/blackwell-cosmos --particles 1048576   Set initial GDDR7 particle count\n"
          "  ./bin/blackwell-cosmos --record out.mp4      Record 60 FPS MP4 video, without sound (8 seconds at 1560x920)\n"
          "      --seconds 20                             Length of the recording\n"
          "      --size 3840x2160                         Record in 4K (or another size), without the on-screen controls\n");
      return 0;
    }
  }

  const bool recording = !recordMp4Path.empty();
  if (videoSizeGiven && !recording) {
    std::fprintf(stderr, "--size works only together with --record\n");
    return 1;
  }

  uint32_t activeParticles = options.particles;

  if (benchmarkOnly) {
    return runBlackwellCudaBenchmark();
  }

  // On NVIDIA systems (including hybrid laptops), select the NVIDIA GPU BEFORE libGL.so.1 loads.
  if (shouldForceNvidiaGlx("/proc/driver/nvidia/version", std::getenv("__NV_PRIME_RENDER_OFFLOAD"),
                           std::getenv("__GLX_VENDOR_LIBRARY_NAME"))) {
    setenv("__NV_PRIME_RENDER_OFFLOAD", "1", 1);
    setenv("__GLX_VENDOR_LIBRARY_NAME", "nvidia", 1);
    setenv("__VK_LAYER_NV_optimus", "NVIDIA_only", 1);
    execv("/proc/self/exe", argv);
  }

  Display* dpy = XOpenDisplay(nullptr);
  if (!dpy && recording) {
    std::fprintf(stderr, "No X11/XWayland display: cannot record\n");
    return 1;
  }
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

  int winW = kDefaultW, winH = kDefaultH; // Real window size; follows the desktop
  if (videoSizeGiven) { // Same proportions as the video, so the preview is not stretched
    const double fit = std::min(static_cast<double>(kDefaultW) / videoW, static_cast<double>(kDefaultH) / videoH);
    winW = static_cast<int>(std::lround(videoW * fit));
    winH = static_cast<int>(std::lround(videoH * fit));
  }
  XSetWindowAttributes swa{};
  swa.colormap = XCreateColormap(dpy, RootWindow(dpy, vi->screen), vi->visual, AllocNone);
  swa.event_mask = ExposureMask | KeyPressMask | ButtonPressMask | ButtonReleaseMask |
                   PointerMotionMask | LeaveWindowMask | StructureNotifyMask;

  Window win = XCreateWindow(
      dpy, RootWindow(dpy, vi->screen), 30, 30, winW, winH, 0, vi->depth, InputOutput,
      vi->visual, CWColormap | CWEventMask, &swa);

  Cursor arrowCursor = XCreateFontCursor(dpy, XC_left_ptr);
  Cursor handCursor = XCreateFontCursor(dpy, XC_hand2);
  Cursor crossCursor = XCreateFontCursor(dpy, XC_crosshair);
  int currentCursorMode = 0; // 0=arrow, 1=hand, 2=crosshair
  XDefineCursor(dpy, win, arrowCursor);

  Atom wmDelete = XInternAtom(dpy, "WM_DELETE_WINDOW", False);
  XSetWMProtocols(dpy, win, &wmDelete, 1);
  XStoreName(dpy, win, "BLACKWELL COSMOS v2.0 — Relativistic Kerr Ray-Tracer, 1M Self-Gravitating Gas & Rogue Black Hole Sandbox");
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

  bool vsyncEnabled = false;
  if (gl.glXSwapIntervalEXT) {
    gl.glXSwapIntervalEXT(dpy, win, vsyncEnabled ? 1 : 0);
  }

  std::string gpuRenderer = reinterpret_cast<const char*>(gl.glGetString(GL_RENDERER_V));
  std::string gpuVersion = reinterpret_cast<const char*>(gl.glGetString(GL_VERSION_V));
  std::printf("BLACKWELL COSMOS v2.0 initialized on: %s (%s)\n", gpuRenderer.c_str(), gpuVersion.c_str());

  NvmlApi nvml;
  nvml.init();

  PipeWireSynthesizer synth;
  if (!recording && maxFrames == 0) {
    synth.start();
  }

  // Compile all 9 GLSL 4.60 GPU Compute Kernels + 7 Multi-Pass HDR Render Programs!
  GLuint progGridClear = linkGlProgram(
      gl, {compileGlShader(gl, GL_COMPUTE_SHADER_V, BlackwellShaders::kGridClearCs, "GridClearCs")}, "GridClearProg");
  GLuint progGridDeposit = linkGlProgram(
      gl, {compileGlShader(gl, GL_COMPUTE_SHADER_V, BlackwellShaders::kGridDepositCs, "GridDepositCs")}, "GridDepositProg");
  GLuint progGridFluidL0 = linkGlProgram(
      gl, {compileGlShader(gl, GL_COMPUTE_SHADER_V, BlackwellShaders::kGridFluidAndL0Cs, "GridFluidL0Cs")}, "GridFluidL0Prog");
  GLuint progMgRestrict = linkGlProgram(
      gl, {compileGlShader(gl, GL_COMPUTE_SHADER_V, BlackwellShaders::kMultigridRestrictCs, "MgRestrictCs")}, "MgRestrictProg");
  GLuint progCoarse16 = linkGlProgram(
      gl, {compileGlShader(gl, GL_COMPUTE_SHADER_V, BlackwellShaders::kCoarseExactPoisson16Cs, "Coarse16Cs")}, "Coarse16Prog");
  GLuint progMgProlong = linkGlProgram(
      gl, {compileGlShader(gl, GL_COMPUTE_SHADER_V, BlackwellShaders::kMultigridProlongCs, "MgProlongCs")}, "MgProlongProg");
  GLuint progPoissonJacobi = linkGlProgram(
      gl, {compileGlShader(gl, GL_COMPUTE_SHADER_V, BlackwellShaders::kPoissonJacobiCs, "PoissonJacobiCs")}, "PoissonJacobiProg");
  GLuint progCompute = linkGlProgram(
      gl, {compileGlShader(gl, GL_COMPUTE_SHADER_V, BlackwellShaders::kParticleComputeGlsl, "ParticleCompute")}, "ParticleComputeProg");
  GLuint progSupernova = linkGlProgram(
      gl, {compileGlShader(gl, GL_COMPUTE_SHADER_V, BlackwellShaders::kSupernovaBlastCs, "SupernovaCs")}, "SupernovaProg");

  GLuint progBg = linkGlProgram(
      gl, {compileGlShader(gl, GL_VERTEX_SHADER_V, BlackwellShaders::kFullscreenVs, "FullVs"),
           compileGlShader(gl, GL_FRAGMENT_SHADER_V, BlackwellShaders::kSpacetimeBgFs, "SpacetimeBgFs")}, "SpacetimeBgProg");
  GLuint progParticles = linkGlProgram(
      gl, {compileGlShader(gl, GL_VERTEX_SHADER_V, BlackwellShaders::kParticleVs, "ParticleVs"),
           compileGlShader(gl, GL_FRAGMENT_SHADER_V, BlackwellShaders::kParticleFs, "ParticleFs")}, "ParticlesProg");
  GLuint progSphere = linkGlProgram(
      gl, {compileGlShader(gl, GL_VERTEX_SHADER_V, BlackwellShaders::kSphereVs, "SphereVs"),
           compileGlShader(gl, GL_FRAGMENT_SHADER_V, BlackwellShaders::kSphereFs, "SphereFs")}, "SphereProg");
  GLuint progRibbon = linkGlProgram(
      gl, {compileGlShader(gl, GL_VERTEX_SHADER_V, BlackwellShaders::kRibbonVs, "RibbonVs"),
           compileGlShader(gl, GL_FRAGMENT_SHADER_V, BlackwellShaders::kRibbonFs, "RibbonFs")}, "RibbonProg");
  GLuint progBloom = linkGlProgram(
      gl, {compileGlShader(gl, GL_VERTEX_SHADER_V, BlackwellShaders::kFullscreenVs, "BloomVs"),
           compileGlShader(gl, GL_FRAGMENT_SHADER_V, BlackwellShaders::kBloomBlurFs, "BloomFs")}, "BloomProg");
  GLuint progComposite = linkGlProgram(
      gl, {compileGlShader(gl, GL_VERTEX_SHADER_V, BlackwellShaders::kFullscreenVs, "CompVs"),
           compileGlShader(gl, GL_FRAGMENT_SHADER_V, BlackwellShaders::kCompositeFs, "CompFs")}, "CompositeProg");
  GLuint progHud = linkGlProgram(
      gl, {compileGlShader(gl, GL_VERTEX_SHADER_V, BlackwellShaders::kFullscreenVs, "HudVs"),
           compileGlShader(gl, GL_FRAGMENT_SHADER_V, BlackwellShaders::kHudTexFs, "HudFs")}, "HudProg");

  // Allocate GDDR7 SSBOs (~121 MiB total in GDDR7 VRAM!)
  auto allocSsbo = [&](size_t bytes) -> GLuint {
    GLuint id = 0;
    gl.glGenBuffers(1, &id);
    gl.glBindBuffer(GL_SHADER_STORAGE_BUFFER_V, id);
    gl.glBufferData(GL_SHADER_STORAGE_BUFFER_V, static_cast<GLsizeiptr>(bytes), nullptr, GL_DYNAMIC_DRAW_V);
    return id;
  };

  GLuint ssboPos       = allocSsbo(kMaxGpuParticles * 4 * sizeof(float));
  GLuint ssboVel       = allocSsbo(kMaxGpuParticles * 4 * sizeof(float));
  GLuint ssboBodies    = allocSsbo(kMaxBodies * 16 * sizeof(float)); // 4 vec4s = 64B per GpuBody
  GLuint ssboGridAccum = allocSsbo(static_cast<size_t>(kGridVoxels) * 4 * sizeof(int32_t));
  GLuint ssboGridFluid = allocSsbo(static_cast<size_t>(kGridVoxels) * 4 * sizeof(float));
  GLuint ssboRhoPyr    = allocSsbo(static_cast<size_t>(kRhoPyramidFloats) * sizeof(float));
  GLuint ssboPhiA      = allocSsbo(static_cast<size_t>(kGridVoxels) * sizeof(float));
  GLuint ssboPhiB      = allocSsbo(static_cast<size_t>(kGridVoxels) * sizeof(float));

  gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_V, 0, ssboPos);
  gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_V, 1, ssboVel);
  gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_V, 2, ssboBodies);
  gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_V, 3, ssboGridAccum);
  gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_V, 4, ssboGridFluid);
  gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_V, 5, ssboRhoPyr);
  gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_V, 6, ssboPhiA);
  gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_V, 7, ssboPhiB);

  GLuint emptyVao = 0;
  gl.glGenVertexArrays(1, &emptyVao);

  // Sphere VAO
  std::vector<float> sphereVerts;
  std::vector<uint32_t> sphereIdx;
  buildSphereMesh(sphereVerts, sphereIdx, 24, 36);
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

  // Full-Window Interactive Studio UI Overlay Texture
  BitmapHudBuffer hud(winW, winH);
  GLuint hudTex = 0;
  gl.glGenTextures(1, &hudTex);
  gl.glBindTexture(GL_TEXTURE_2D_V, hudTex);
  gl.glTexImage2D(GL_TEXTURE_2D_V, 0, GL_RGBA8_V, hud.width, hud.height, 0, GL_RGBA_V, GL_UNSIGNED_BYTE_V, hud.rgba.data());
  gl.glTexParameteri(GL_TEXTURE_2D_V, GL_TEXTURE_MIN_FILTER_V, GL_NEAREST_V);
  gl.glTexParameteri(GL_TEXTURE_2D_V, GL_TEXTURE_MAG_FILTER_V, GL_NEAREST_V);
  bool uiDirty = true;
  int prevTopUploadH = winH;
  int prevBotUploadY = 0;

  // HUD image size: the window's, except when the HUD is part of a default-size video
  int uiW = winW, uiH = winH;
  auto ensureHud = [&]() {
    uiW = std::max(64, recording && !videoSizeGiven ? videoW : winW);
    uiH = std::max(64, recording && !videoSizeGiven ? videoH : winH);
    if (uiW == hud.width && uiH == hud.height) return;
    hud.resize(uiW, uiH);
    gl.glBindTexture(GL_TEXTURE_2D_V, hudTex);
    gl.glTexImage2D(GL_TEXTURE_2D_V, 0, GL_RGBA8_V, hud.width, hud.height, 0, GL_RGBA_V, GL_UNSIGNED_BYTE_V, hud.rgba.data());
    uiDirty = true;
    prevTopUploadH = uiH;
    prevBotUploadY = 0;
  };

  // Offscreen RGBA16F HDR & Half-Res Bloom Framebuffers, at the size of the scene (the video's when recording)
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

  // Load 7 Presets (+ optional --import HARMONICES universe!)
  std::vector<BlackwellPreset> presets = buildBlackwellPresets();
  if (!options.importArg.empty()) {
    BlackwellPreset imported;
    std::string error;
    if (importHarmonicesUniverse(options.importArg, imported, &error)) {
      presets.insert(presets.begin(), imported);
      std::printf("Imported HARMONICES universe (%zu bodies)!\n", presets[0].bodies.size());
    } else {
      std::fprintf(stderr, "Warning: --import failed: %s. Starting with the built-in worlds.\n", error.c_str());
    }
  }

  int presetIdx = std::clamp(options.presetOneBased - 1, 0, std::max(0, static_cast<int>(presets.size()) - 1));
  std::vector<MassiveBody> bodies;
  std::vector<SupernovaRing> blastRings;

  static const float kPalette[6][3] = {
      {1.00f, 0.72f, 0.18f},
      {0.32f, 0.88f, 0.62f},
      {0.42f, 0.68f, 1.00f},
      {0.98f, 0.36f, 0.44f},
      {0.82f, 0.48f, 1.00f},
      {1.00f, 0.86f, 0.42f},
  };

  auto seedParticlesForPreset = [&](const BlackwellPreset& p) {
    bodies = p.bodies;
    blastRings.clear();

    std::vector<float> initPos(kMaxGpuParticles * 4);
    std::vector<float> initVel(kMaxGpuParticles * 4);
    std::mt19937 rng(20261224 + presetIdx * 97);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::normal_distribution<float> gauss(0.0f, 1.0f);

    if (p.dualGalaxyCollision && bodies.size() >= 2) {
      // Seed Two 524,288-Star Self-Gravitating Spiral Galaxies (Milky Way + Andromeda) on Collision Course!
      for (uint32_t i = 0; i < kMaxGpuParticles; ++i) {
        bool galB = (i >= kMaxGpuParticles / 2);
        const auto& core = bodies[galB ? 1 : 0];
        float tiltX = galB ? -0.34f : 0.42f;
        float tiltY = galB ? 0.38f : -0.22f;
        float cx = std::cos(tiltX), sx = std::sin(tiltX);
        float cy = std::cos(tiltY), sy = std::sin(tiltY);

        // 2-arm logarithmic spiral density concentration
        float u = u01(rng);
        float r = p.diskInnerR + std::pow(u, 0.78f) * (p.diskOuterR - p.diskInnerR);
        int arm = (i & 1);
        float spiralAngle = std::log(std::max(10.0f, r) / 28.0f) * 2.55f + (arm ? 3.14159265f : 0.0f);
        float scatter = gauss(rng) * (0.28f + 0.38f * (r / p.diskOuterR));
        float ang = spiralAngle + scatter;
        float zLocal = gauss(rng) * (p.diskThickness * (0.25f + 0.65f * (r / p.diskOuterR)));

        float lx = r * std::cos(ang);
        float ly = r * std::sin(ang);
        float lz = zLocal;

        // Enclosed SMBH + self-gravitating disk halo rotation curve
        float enclosedGm = static_cast<float>(core.mass) + 3200.0f * (r / p.diskOuterR);
        float vCirc = std::sqrt(enclosedGm / std::max(18.0f, r));
        float lvx = -std::sin(ang) * vCirc;
        float lvy = std::cos(ang) * vCirc;
        float lvz = 0.0f;

        auto rot3 = [&](float x, float y, float z, float& ox, float& oy, float& oz) {
          float y1 = y * cx - z * sx;
          float z1 = y * sx + z * cx;
          ox = x * cy + z1 * sy;
          oy = y1;
          oz = -x * sy + z1 * cy;
        };

        float wx, wy, wz, wvx, wvy, wvz;
        rot3(lx, ly, lz, wx, wy, wz);
        rot3(lvx, lvy, lvz, wvx, wvy, wvz);

        initPos[i * 4 + 0] = static_cast<float>(core.px) + wx;
        initPos[i * 4 + 1] = static_cast<float>(core.py) + wy;
        initPos[i * 4 + 2] = static_cast<float>(core.pz) + wz;
        initPos[i * 4 + 3] = galB ? -1.0f : 1.0f;

        initVel[i * 4 + 0] = static_cast<float>(core.vx) + wvx;
        initVel[i * 4 + 1] = static_cast<float>(core.vy) + wvy;
        initVel[i * 4 + 2] = static_cast<float>(core.vz) + wvz;
        initVel[i * 4 + 3] = 0.35f + 0.30f * (1.0f - r / p.diskOuterR);
      }
    } else {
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

      for (uint32_t i = 0; i < kMaxGpuParticles; ++i) {
        float t = u01(rng);
        float r = p.diskInnerR + std::pow(t, 0.82f) * (p.diskOuterR - p.diskInnerR);
        float ang = u01(rng) * 6.2831853f;
        float tilt = 0.12f * std::sin(ang + r * 0.008f);
        float z = gauss(rng) * (p.diskThickness * (0.25f + 0.75f * (r / p.diskOuterR))) + r * tilt;

        float px = static_cast<float>(hx) + r * std::cos(ang);
        float py = static_cast<float>(hy) + r * std::sin(ang);
        float pz = static_cast<float>(hz) + z;

        float dir = (p.counterRotateOuterDisk && r > 200.0f) ? -1.0f : 1.0f;
        float speed = std::sqrt((static_cast<float>(hubM) + 2200.0f * (r / p.diskOuterR)) / std::max(20.0f, r));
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
        initVel[i * 4 + 3] = std::clamp(speed * 0.025f, 0.2f, 0.95f);
      }
    }

    gl.glBindBuffer(GL_SHADER_STORAGE_BUFFER_V, ssboPos);
    gl.glBufferSubData(GL_SHADER_STORAGE_BUFFER_V, 0, initPos.size() * sizeof(float), initPos.data());
    gl.glBindBuffer(GL_SHADER_STORAGE_BUFFER_V, ssboVel);
    gl.glBufferSubData(GL_SHADER_STORAGE_BUFFER_V, 0, initVel.size() * sizeof(float), initVel.data());

    // Prewarm 45 Yoshida steps for crisp initial 3D orbital ribbons (skip prewarm on Dual-Galaxy Merger so user watches full inspiral!)
    if (!p.dualGalaxyCollision) {
      for (int s = 0; s < 45; ++s) {
        stepYoshida4_3D(bodies, 0.025, 1.0, p.softening);
        for (auto& b : bodies) {
          b.trail.push_back({(float)b.px, (float)b.py, (float)b.pz});
        }
      }
    }
  };

  seedParticlesForPreset(presets[presetIdx]);

  // Optional video recording: frames are read from their own framebuffer, never from the window
  VideoRecorder recorder;
  std::vector<uint8_t> recordFrameBuf;
  GLuint videoFbo = 0, videoTex = 0;
  int recordedFrames = 0;
  bool recordFailed = false;
  // Keeps particles, lines and glow in proportion when the video is larger than the default window
  const float displayScale = videoSizeGiven ? static_cast<float>(videoH) / kDefaultH : 1.0f;
  if (recording) {
    std::string error;
    if (!recorder.start(recordMp4Path, videoW, videoH, error)) {
      std::fprintf(stderr, "Cannot record: %s\n", error.c_str());
      return 1;
    }
    recordFrameBuf.resize(static_cast<size_t>(videoW) * videoH * 4);
    maxFrames = recordSeconds * 60;
    gl.glGenTextures(1, &videoTex);
    gl.glBindTexture(GL_TEXTURE_2D_V, videoTex);
    gl.glTexImage2D(GL_TEXTURE_2D_V, 0, GL_RGBA8_V, videoW, videoH, 0, GL_RGBA_V, GL_UNSIGNED_BYTE_V, nullptr);
    gl.glTexParameteri(GL_TEXTURE_2D_V, GL_TEXTURE_MIN_FILTER_V, GL_NEAREST_V);
    gl.glTexParameteri(GL_TEXTURE_2D_V, GL_TEXTURE_MAG_FILTER_V, GL_NEAREST_V);
    gl.glGenFramebuffers(1, &videoFbo);
    gl.glBindFramebuffer(GL_FRAMEBUFFER_V, videoFbo);
    gl.glFramebufferTexture2D(GL_FRAMEBUFFER_V, GL_COLOR_ATTACHMENT0_V, GL_TEXTURE_2D_V, videoTex, 0);
    const bool complete = gl.glCheckFramebufferStatus(GL_FRAMEBUFFER_V) == GL_FRAMEBUFFER_COMPLETE_V;
    gl.glBindFramebuffer(GL_FRAMEBUFFER_V, 0);
    if (!complete) {
      std::fprintf(stderr, "Cannot record: the GPU refused a %dx%d image\n", videoW, videoH);
      return 1;
    }
  }

  // Camera, Physics Engines & Interactive Sandbox Weapon State
  float camYaw = -0.52f;
  float camPitch = presets[presetIdx].kerrShowcase ? 0.20f : 0.44f; // Low inclination highlights Kerr Over/Under Lensed Arches!
  float camDist = presets[presetIdx].dualGalaxyCollision ? 740.0f : 610.0f;
  float simSpeedMul = 1.0f;
  bool autoSpin = true;
  bool paused = false;
  bool showGrid = true;
  bool showBloom = true;
  bool showHud = true;
  bool enableSelfGravity = true;
  bool enableSphShocks = true;
  int kerrMode = 2; // 0=OFF, 1=ON (30-step), 2=ULTRA (54-step Blackwell Geodesic Ray-Tracer!)

  enum class SandboxTool : int {
    OrbitCam = 0,
    SlingBlackHole = 1,
    SlingPulsar = 2,
    ClickSupernova = 3
  };
  SandboxTool activeTool = SandboxTool::OrbitCam;

  bool draggingCamera = false;
  bool aimingSlingshot = false;
  SandboxTool aimingWeapon = SandboxTool::SlingBlackHole;
  Vec3f slingSpawn3D{0, 0, 0};
  Vec3f slingTarget3D{0, 0, 0};

  int lastMouseX = 0, lastMouseY = 0;
  int hoverBtnId = -1;
  int pressedBtnId = -1;
  int rogueCounter = 1;
  Vec3f hubPos{0, 0, 0};
  Vec3f camEye{0, -660, 240};
  Mat4 invViewProj = mat4Identity();

  enum UiActionId : int {
    BTN_TOGGLE_HUD = 1,
    BTN_PLAY_PAUSE = 2,
    BTN_SPEED_05 = 3,
    BTN_SPEED_10 = 4,
    BTN_SPEED_20 = 5,
    BTN_SPEED_40 = 6,
    BTN_PART_131K = 10,
    BTN_PART_262K = 11,
    BTN_PART_524K = 12,
    BTN_PART_1M = 13,
    BTN_AUTO_ORBIT = 20,
    BTN_ZOOM_IN = 21,
    BTN_ZOOM_OUT = 22,
    BTN_SPACETIME = 23,
    BTN_BLOOM = 24,
    BTN_AUDIO = 25,
    BTN_VSYNC = 26,
    BTN_RESEED = 30,
    BTN_RECENTER = 31,
    BTN_QUIT = 32,
    BTN_SELF_GRAV = 40,
    BTN_SPH_SHOCK = 41,
    BTN_KERR_MODE = 42,
    BTN_TOOL_ORBIT = 50,
    BTN_TOOL_BH = 51,
    BTN_TOOL_PULSAR = 52,
    BTN_TOOL_NOVA = 53,
    BTN_FIRE_RANDOM_BH = 54,
    BTN_BOOM_NOVA = 55,
    BTN_CLEAR_ROGUES = 56,
    BTN_PRESET_BASE = 100
  };

  auto setWindowCursor = [&](int mode) {
    if (mode == currentCursorMode) return;
    currentCursorMode = mode;
    XDefineCursor(dpy, win, mode == 1 ? handCursor : (mode == 2 ? crossCursor : arrowCursor));
  };

  auto detonateSupernovaAt = [&](Vec3f blastPos, bool spawnRemnantPulsar) {
    blastRings.push_back(SupernovaRing{blastPos});
    float pan = std::clamp((blastPos.x - hubPos.x) / 320.0f, -0.75f, 0.75f);
    synth.triggerSupernovaBoom(pan);

    if (spawnRemnantPulsar && bodies.size() < kMaxBodies - 1) {
      MassiveBody rem;
      rem.name = "Remnant Pulsar #" + std::to_string(rogueCounter++);
      rem.kind = 0;
      rem.mass = 2600.0;
      rem.radius = 5.8f;
      rem.px = blastPos.x;
      rem.py = blastPos.y;
      rem.pz = blastPos.z;
      rem.vx = 0.0;
      rem.vy = 0.0;
      rem.vz = 4.0;
      rem.colorIndex = 2;
      rem.voiceOffset = 12;
      rem.isPulsar = true;
      rem.isRogue = true;
      rem.pulseGlow = 2.0f;
      bodies.push_back(rem);
    }
  };

  auto launchRogueObject = [&](Vec3f spawnPos, Vec3f launchVel, bool blackHole) {
    if (bodies.size() >= kMaxBodies - 1) {
      // Recycle oldest rogue body if at capacity
      for (auto it = bodies.begin(); it != bodies.end(); ++it) {
        if (it->isRogue) { bodies.erase(it); break; }
      }
    }
    if (bodies.size() >= kMaxBodies) return;

    MassiveBody rb;
    rb.name = (blackHole ? "Rogue Kerr BH #" : "Rogue Magnetar #") + std::to_string(rogueCounter++);
    rb.kind = 0;
    rb.mass = blackHole ? 12500.0 : 5400.0;
    rb.radius = blackHole ? 14.5f : 6.4f;
    rb.px = spawnPos.x;
    rb.py = spawnPos.y;
    rb.pz = spawnPos.z;
    rb.vx = launchVel.x;
    rb.vy = launchVel.y;
    rb.vz = launchVel.z;
    rb.colorIndex = blackHole ? 0 : 2;
    rb.voiceOffset = blackHole ? -12 : 9;
    rb.isBlackHole = blackHole;
    rb.isPulsar = !blackHole;
    rb.isRogue = true;
    rb.kerrSpin = 0.94f;
    rb.spinAxis = {0.22f, -0.18f, 0.96f};
    rb.pulseGlow = 1.8f;
    bodies.push_back(rb);

    float pan = std::clamp((spawnPos.x - hubPos.x) / 320.0f, -0.75f, 0.75f);
    synth.triggerGravitationalChirp(pan, blackHole);
    uiDirty = true;
  };

  std::vector<float> bodyUpload(kMaxBodies * 16, 0.0f);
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

  auto triggerUiAction = [&](int id) {
    if (id >= BTN_PRESET_BASE && id < BTN_PRESET_BASE + static_cast<int>(presets.size())) {
      int targetIdx = id - BTN_PRESET_BASE;
      presetIdx = targetIdx;
      seedParticlesForPreset(presets[presetIdx]);
      camPitch = presets[presetIdx].kerrShowcase ? 0.24f : 0.48f;
      camDist = presets[presetIdx].dualGalaxyCollision ? 760.0f : 660.0f;
      uiDirty = true;
      return;
    }
    switch (id) {
      case BTN_TOGGLE_HUD: showHud = !showHud; break;
      case BTN_PLAY_PAUSE: paused = !paused; break;
      case BTN_SPEED_05: simSpeedMul = 0.5f; break;
      case BTN_SPEED_10: simSpeedMul = 1.0f; break;
      case BTN_SPEED_20: simSpeedMul = 2.0f; break;
      case BTN_SPEED_40: simSpeedMul = 4.0f; break;
      case BTN_PART_131K: activeParticles = 131072; break;
      case BTN_PART_262K: activeParticles = 262144; break;
      case BTN_PART_524K: activeParticles = 524288; break;
      case BTN_PART_1M: activeParticles = 1048576; break;
      case BTN_AUTO_ORBIT: autoSpin = !autoSpin; break;
      case BTN_ZOOM_IN: camDist = std::max(115.0f, camDist * 0.80f); break;
      case BTN_ZOOM_OUT: camDist = std::min(2800.0f, camDist * 1.25f); break;
      case BTN_SPACETIME: showGrid = !showGrid; break;
      case BTN_BLOOM: showBloom = !showBloom; break;
      case BTN_AUDIO: synth.toggleMute(); break;
      case BTN_VSYNC:
        vsyncEnabled = !vsyncEnabled;
        if (gl.glXSwapIntervalEXT) gl.glXSwapIntervalEXT(dpy, win, vsyncEnabled ? 1 : 0);
        break;
      case BTN_SELF_GRAV: enableSelfGravity = !enableSelfGravity; break;
      case BTN_SPH_SHOCK: enableSphShocks = !enableSphShocks; break;
      case BTN_KERR_MODE: kerrMode = (kerrMode + 1) % 3; break;
      case BTN_TOOL_ORBIT: activeTool = SandboxTool::OrbitCam; break;
      case BTN_TOOL_BH: activeTool = SandboxTool::SlingBlackHole; break;
      case BTN_TOOL_PULSAR: activeTool = SandboxTool::SlingPulsar; break;
      case BTN_TOOL_NOVA: activeTool = SandboxTool::ClickSupernova; break;
      case BTN_FIRE_RANDOM_BH: {
        float ang = static_cast<float>(rogueCounter) * 2.15f;
        Vec3f sp{hubPos.x + std::cos(ang) * 370.0f, hubPos.y + std::sin(ang) * 370.0f, hubPos.z + 22.0f};
        // Grazing chord velocity straight through inner accretion disk!
        Vec3f tg{hubPos.x - std::sin(ang) * 75.0f, hubPos.y + std::cos(ang) * 75.0f, hubPos.z};
        Vec3f vel{(tg.x - sp.x) * 0.14f, (tg.y - sp.y) * 0.14f, -3.5f};
        launchRogueObject(sp, vel, true);
        paused = false;
        break;
      }
      case BTN_BOOM_NOVA: {
        float ang = static_cast<float>(rogueCounter++) * 1.85f + static_cast<float>(simTime) * 0.3f;
        float rad = 145.0f + 55.0f * std::sin(ang * 1.7f);
        Vec3f bp{hubPos.x + std::cos(ang) * rad, hubPos.y + std::sin(ang) * rad, hubPos.z};
        detonateSupernovaAt(bp, true);
        paused = false;
        break;
      }
      case BTN_CLEAR_ROGUES: {
        bodies.erase(std::remove_if(bodies.begin(), bodies.end(),
                                    [](const MassiveBody& b) { return b.isRogue; }),
                     bodies.end());
        blastRings.clear();
        break;
      }
      case BTN_RESEED: seedParticlesForPreset(presets[presetIdx]); break;
      case BTN_RECENTER:
        camYaw = -0.52f;
        camPitch = presets[presetIdx].kerrShowcase ? 0.24f : 0.42f;
        camDist = presets[presetIdx].dualGalaxyCollision ? 760.0f : 660.0f;
        autoSpin = true;
        break;
      case BTN_QUIT: running = false; break;
      default: break;
    }
    uiDirty = true;
  };

  while (running) {
    while (XPending(dpy) > 0) {
      XEvent ev;
      XNextEvent(dpy, &ev);
      // The HUD and the scene can differ in size from the window while recording: use HUD positions from here on
      if (ev.type == ButtonPress || ev.type == ButtonRelease) {
        ev.xbutton.x = static_cast<int>(static_cast<int64_t>(ev.xbutton.x) * uiW / winW);
        ev.xbutton.y = static_cast<int>(static_cast<int64_t>(ev.xbutton.y) * uiH / winH);
      } else if (ev.type == MotionNotify) {
        ev.xmotion.x = static_cast<int>(static_cast<int64_t>(ev.xmotion.x) * uiW / winW);
        ev.xmotion.y = static_cast<int>(static_cast<int64_t>(ev.xmotion.y) * uiH / winH);
      }
      if (ev.type == ClientMessage && static_cast<Atom>(ev.xclient.data.l[0]) == wmDelete) {
        running = false;
      } else if (ev.type == ConfigureNotify) {
        winW = std::max(recording ? 1 : 320, ev.xconfigure.width);
        winH = std::max(recording ? 1 : 240, ev.xconfigure.height);
        ensureHud();
      } else if (ev.type == LeaveNotify) {
        if (hoverBtnId != -1) {
          hoverBtnId = -1;
          uiDirty = true;
        }
        setWindowCursor(0);
      } else if (ev.type == ButtonPress) {
        if (ev.xbutton.button == Button1) {
          int hit = hud.hitTest(ev.xbutton.x, ev.xbutton.y);
          if (hit >= 0) {
            pressedBtnId = hit;
            draggingCamera = false;
            aimingSlingshot = false;
            uiDirty = true;
          } else if (activeTool == SandboxTool::ClickSupernova) {
            Vec3f hit3D = unprojectScreenToPlaneZ(ev.xbutton.x, ev.xbutton.y, uiW, uiH, invViewProj, camEye, hubPos.z);
            detonateSupernovaAt(hit3D, true);
            paused = false;
          } else if (activeTool == SandboxTool::SlingBlackHole || activeTool == SandboxTool::SlingPulsar) {
            aimingSlingshot = true;
            aimingWeapon = activeTool;
            slingSpawn3D = unprojectScreenToPlaneZ(ev.xbutton.x, ev.xbutton.y, uiW, uiH, invViewProj, camEye, hubPos.z);
            slingTarget3D = slingSpawn3D;
          } else {
            pressedBtnId = -1;
            draggingCamera = true;
            lastMouseX = ev.xbutton.x;
            lastMouseY = ev.xbutton.y;
            if (autoSpin) { autoSpin = false; uiDirty = true; }
          }
        } else if (ev.xbutton.button == Button3) {
          // Right-drag orbits camera if in weapon mode, OR slingshots a Rogue Black Hole if in OrbitCam mode!
          if (activeTool == SandboxTool::OrbitCam) {
            aimingSlingshot = true;
            aimingWeapon = SandboxTool::SlingBlackHole;
            slingSpawn3D = unprojectScreenToPlaneZ(ev.xbutton.x, ev.xbutton.y, uiW, uiH, invViewProj, camEye, hubPos.z);
            slingTarget3D = slingSpawn3D;
          } else {
            draggingCamera = true;
            lastMouseX = ev.xbutton.x;
            lastMouseY = ev.xbutton.y;
            if (autoSpin) { autoSpin = false; uiDirty = true; }
          }
        } else if (ev.xbutton.button == Button4) {
          camDist = std::max(115.0f, camDist * 0.89f);
        } else if (ev.xbutton.button == Button5) {
          camDist = std::min(2800.0f, camDist * 1.12f);
        }
      } else if (ev.type == ButtonRelease) {
        if (ev.xbutton.button == Button1 && pressedBtnId >= 0) {
          int releasedHit = hud.hitTest(ev.xbutton.x, ev.xbutton.y);
          int fireId = (releasedHit == pressedBtnId) ? pressedBtnId : -1;
          pressedBtnId = -1;
          uiDirty = true;
          if (fireId >= 0) triggerUiAction(fireId);
        }
        if ((ev.xbutton.button == Button1 || ev.xbutton.button == Button3) && aimingSlingshot) {
          aimingSlingshot = false;
          Vec3f dv{
              (slingTarget3D.x - slingSpawn3D.x) * 0.24f,
              (slingTarget3D.y - slingSpawn3D.y) * 0.24f,
              0.0f};
          float spd = std::sqrt(dv.x * dv.x + dv.y * dv.y);
          if (spd < 4.0f) {
            // Single click without drag -> give clean tangential orbital/infall velocity toward hub!
            float rx = hubPos.x - slingSpawn3D.x;
            float ry = hubPos.y - slingSpawn3D.y;
            float rl = std::max(10.0f, std::sqrt(rx * rx + ry * ry));
            dv.x = (rx / rl) * 28.0f - (ry / rl) * 18.0f;
            dv.y = (ry / rl) * 28.0f + (rx / rl) * 18.0f;
          }
          launchRogueObject(slingSpawn3D, dv, aimingWeapon == SandboxTool::SlingBlackHole);
          paused = false;
        }
        if (ev.xbutton.button == Button1 || ev.xbutton.button == Button3) {
          draggingCamera = false;
        }
      } else if (ev.type == MotionNotify) {
        if (draggingCamera) {
          int dx = ev.xmotion.x - lastMouseX;
          int dy = ev.xmotion.y - lastMouseY;
          lastMouseX = ev.xmotion.x;
          lastMouseY = ev.xmotion.y;
          camYaw -= dx * 0.0065f;
          camPitch = std::clamp(camPitch + dy * 0.0055f, -1.30f, 1.45f);
        } else if (aimingSlingshot) {
          slingTarget3D = unprojectScreenToPlaneZ(ev.xmotion.x, ev.xmotion.y, uiW, uiH, invViewProj, camEye, hubPos.z);
        } else {
          int newHover = hud.hitTest(ev.xmotion.x, ev.xmotion.y);
          if (newHover != hoverBtnId) {
            hoverBtnId = newHover;
            uiDirty = true;
          }
          if (newHover >= 0) setWindowCursor(1);
          else if (activeTool != SandboxTool::OrbitCam) setWindowCursor(2);
          else setWindowCursor(0);
        }
      } else if (ev.type == KeyPress) {
        KeySym ks = XLookupKeysym(&ev.xkey, 0);
        if (ks == XK_Escape || ks == XK_q || ks == XK_Q) running = false;
        else if (ks == XK_space) { paused = !paused; uiDirty = true; }
        else if (ks == XK_1) { activeParticles = 131072; uiDirty = true; }
        else if (ks == XK_2) { activeParticles = 262144; uiDirty = true; }
        else if (ks == XK_3) { activeParticles = 524288; uiDirty = true; }
        else if (ks == XK_4) { activeParticles = 1048576; uiDirty = true; }
        else if (ks == XK_p || ks == XK_P || ks == XK_n || ks == XK_N) {
          presetIdx = (presetIdx + 1) % static_cast<int>(presets.size());
          seedParticlesForPreset(presets[presetIdx]);
          uiDirty = true;
        } else if (ks == XK_r || ks == XK_R) {
          seedParticlesForPreset(presets[presetIdx]);
          uiDirty = true;
        } else if (ks == XK_v || ks == XK_V) {
          vsyncEnabled = !vsyncEnabled;
          if (gl.glXSwapIntervalEXT) gl.glXSwapIntervalEXT(dpy, win, vsyncEnabled ? 1 : 0);
          uiDirty = true;
        } else if (ks == XK_m || ks == XK_M) {
          synth.toggleMute();
          uiDirty = true;
        } else if (ks == XK_g || ks == XK_G) {
          showGrid = !showGrid;
          uiDirty = true;
        } else if (ks == XK_b || ks == XK_B) {
          showBloom = !showBloom;
          uiDirty = true;
        } else if (ks == XK_h || ks == XK_H) {
          showHud = !showHud;
          uiDirty = true;
        } else if (ks == XK_a || ks == XK_A) {
          autoSpin = !autoSpin;
          uiDirty = true;
        }
      }
    }

    auto tNow = std::chrono::steady_clock::now();
    float rawDt = std::chrono::duration<float>(tNow - tPrev).count();
    tPrev = tNow;
    if (recording) rawDt = 1.0f / 60.0f;
    rawDt = std::clamp(rawDt, 0.0005f, 0.033f);

    ensureHud();
    ensureFbos(recording ? videoW : winW, recording ? videoH : winH);
    const BlackwellPreset& curPreset = presets[presetIdx];
    float physDt = static_cast<float>(rawDt * 6.0 * curPreset.timeScale * simSpeedMul);

    if (!paused) {
      if (autoSpin) camYaw += rawDt * 0.11f;
      simTime += physDt;

      // 8-substep 4th-order 3D Symplectic Yoshida integration for massive bodies & black holes
      int sub = 8;
      double h = physDt / sub;
      for (int s = 0; s < sub; ++s) {
        stepYoshida4_3D(bodies, h, 1.0, curPreset.softening);
        if (curPreset.dualGalaxyCollision) applyCoreDynamicalFriction(bodies, h);
      }

      // Black hole mergers (galaxy cores and slung rogues), each with a blast.
      Vec3f mergedPos;
      while (mergeOneBlackHolePair(bodies, curPreset.dualGalaxyCollision, mergedPos)) {
        detonateSupernovaAt(mergedPos, false);
        uiDirty = true;
      }

      // Meridian spoke crossings -> PipeWire polyphonic Keplerian chimes!
      updateOrbitChimes(bodies, simTime, rawDt,
                        [&](float hz, float pan, float velocity) { synth.triggerPluck(hz, pan, velocity); });

      for (auto& b : bodies) {
        b.trail.push_back({(float)b.px, (float)b.py, (float)b.pz});
        if (b.trail.size() > 200) b.trail.pop_front();
      }
    }

    // Upload massive bodies (4 vec4s = 16 floats per body) to SSBO binding 2
    int bCount = std::min<int>(static_cast<int>(bodies.size()), kMaxBodies);
    hubPos = {0, 0, 0};
    double totM = 0.0;
    for (int i = 0; i < bCount; ++i) {
      const auto& b = bodies[i];
      if (!b.isRogue) {
        totM += b.mass;
        hubPos.x += static_cast<float>(b.mass * b.px);
        hubPos.y += static_cast<float>(b.mass * b.py);
        hubPos.z += static_cast<float>(b.mass * b.pz);
      }

      const float* col = kPalette[b.colorIndex % 6];
      float bodyType = b.isBlackHole ? 1.0f : (b.isPulsar ? 2.0f : (b.kind == 0 ? 0.0f : 3.0f));
      size_t base = static_cast<size_t>(i) * 16;
      bodyUpload[base + 0] = static_cast<float>(b.px);
      bodyUpload[base + 1] = static_cast<float>(b.py);
      bodyUpload[base + 2] = static_cast<float>(b.pz);
      bodyUpload[base + 3] = static_cast<float>(b.mass);

      bodyUpload[base + 4] = col[0] * (1.0f + b.pulseGlow * 0.8f);
      bodyUpload[base + 5] = col[1] * (1.0f + b.pulseGlow * 0.8f);
      bodyUpload[base + 6] = col[2] * (1.0f + b.pulseGlow * 0.8f);
      bodyUpload[base + 7] = b.radius;

      bodyUpload[base + 8]  = static_cast<float>(b.vx);
      bodyUpload[base + 9]  = static_cast<float>(b.vy);
      bodyUpload[base + 10] = static_cast<float>(b.vz);
      bodyUpload[base + 11] = bodyType;

      bodyUpload[base + 12] = b.spinAxis.x;
      bodyUpload[base + 13] = b.spinAxis.y;
      bodyUpload[base + 14] = b.spinAxis.z;
      bodyUpload[base + 15] = b.kerrSpin;
    }
    if (totM > 0.0) {
      hubPos.x /= static_cast<float>(totM);
      hubPos.y /= static_cast<float>(totM);
      hubPos.z /= static_cast<float>(totM);
    }
    gl.glBindBuffer(GL_SHADER_STORAGE_BUFFER_V, ssboBodies);
    gl.glBufferSubData(GL_SHADER_STORAGE_BUFFER_V, 0, bCount * 16 * sizeof(float), bodyUpload.data());

    // ========================================================================
    // 1. BLACKWELL GDDR7 GPU COMPUTE PIPELINE:
    //    128^3 3D Multigrid Poisson Self-Gravity + Grid-Based Gas Shockwaves +
    //    1,048,576-Particle Relativistic Integrator & Black Hole Polar Jets!
    // ========================================================================
    constexpr float kDomainSize = 1280.0f; // [-640, +640]^3 around hubPos
    constexpr float kCellSize = kDomainSize / kGridDim; // 10.0 world units/voxel
    constexpr float kInvCellSize = 1.0f / kCellSize;    // 0.1
    Vec3f gridOrigin{hubPos.x - 640.0f, hubPos.y - 640.0f, hubPos.z - 640.0f};

    if (!paused) {
      if (enableSelfGravity || enableSphShocks) {
        // Pass A1: Clear 128^3 fixed-point mass & momentum grid
        const int totalInts = kGridVoxels * 4;
        gl.glUseProgram(progGridClear);
        gl.glUniform1i(gl.glGetUniformLocation(progGridClear, "uTotalInts"), totalInts);
        gl.glDispatchCompute((totalInts + 255) / 256, 1, 1);
        gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT_V);

        // Pass A2: Atomic 3D mass & momentum deposition from 1,048,576 particles
        gl.glUseProgram(progGridDeposit);
        gl.glUniform1i(gl.glGetUniformLocation(progGridDeposit, "uParticleCount"), static_cast<int>(activeParticles));
        gl.glUniform3f(gl.glGetUniformLocation(progGridDeposit, "uGridOrigin"), gridOrigin.x, gridOrigin.y, gridOrigin.z);
        gl.glUniform1f(gl.glGetUniformLocation(progGridDeposit, "uInvCellSize"), kInvCellSize);
        gl.glDispatchCompute((activeParticles + 255) / 256, 1, 1);
        gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT_V);

        // Pass A3: Build L0 mass density + particle-grid polytropic & shock pressure
        float totalSwarmGm = 6800.0f * curPreset.selfGravityStrength;
        float perParticleGm = totalSwarmGm / static_cast<float>(std::max<uint32_t>(32768, activeParticles));
        float expectedCellCnt = std::max(4.0f, static_cast<float>(activeParticles) / 14000.0f);
        gl.glUseProgram(progGridFluidL0);
        gl.glUniform1f(gl.glGetUniformLocation(progGridFluidL0, "uParticleMass"), perParticleGm);
        gl.glUniform1f(gl.glGetUniformLocation(progGridFluidL0, "uPressureScale"), curPreset.sphPressureStrength);
        gl.glUniform1f(gl.glGetUniformLocation(progGridFluidL0, "uExpectedCellCount"), expectedCellCnt);
        gl.glDispatchCompute((kGridVoxels + 255) / 256, 1, 1);
        gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT_V);
      }

      if (enableSelfGravity) {
        // Pass B1: Restrict 128^3 -> 64^3 -> 32^3 -> 16^3 mass pyramid
        gl.glUseProgram(progMgRestrict);
        auto restrictLevel = [&](int dstDim, int srcOff, int dstOff) {
          int count = dstDim * dstDim * dstDim;
          gl.glUniform1i(gl.glGetUniformLocation(progMgRestrict, "uDstDim"), dstDim);
          gl.glUniform1i(gl.glGetUniformLocation(progMgRestrict, "uSrcOffset"), srcOff);
          gl.glUniform1i(gl.glGetUniformLocation(progMgRestrict, "uDstOffset"), dstOff);
          gl.glDispatchCompute((count + 255) / 256, 1, 1);
          gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT_V);
        };
        restrictLevel(64, kOff128, kOff64);
        restrictLevel(32, kOff64,  kOff32);
        restrictLevel(16, kOff32,  kOff16);

        // Pass B2: All-pairs 1/r open-boundary Green's function on 16^3 (4096x4096 in shared memory!)
        gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_V, 6, ssboPhiA);
        gl.glUseProgram(progCoarse16);
        gl.glUniform1i(gl.glGetUniformLocation(progCoarse16, "uRhoOffset16"), kOff16);
        gl.glUniform1f(gl.glGetUniformLocation(progCoarse16, "uCoarseCellSize"), kDomainSize / 16.0f);
        gl.glDispatchCompute(4096 / 256, 1, 1);
        gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT_V);

        // Pass B3 + B4: Cascadic Multigrid Prolongation + Damped Jacobi Poisson Relaxation (32^3 -> 64^3 -> 128^3)
        auto solveFineLevel = [&](int fineDim, int rhoOff) {
          int count = fineDim * fineDim * fineDim;
          GLuint groups = static_cast<GLuint>((count + 255) / 256);

          // Prolongate ssboPhiA (coarse) -> ssboPhiB (fine)
          gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_V, 6, ssboPhiA);
          gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_V, 7, ssboPhiB);
          gl.glUseProgram(progMgProlong);
          gl.glUniform1i(gl.glGetUniformLocation(progMgProlong, "uFineDim"), fineDim);
          gl.glDispatchCompute(groups, 1, 1);
          gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT_V);

          // Ping-pong Jacobi sweeps, B->A then A->B; an odd count finishes in ssboPhiA
          gl.glUseProgram(progPoissonJacobi);
          gl.glUniform1i(gl.glGetUniformLocation(progPoissonJacobi, "uDim"), fineDim);
          gl.glUniform1i(gl.glGetUniformLocation(progPoissonJacobi, "uRhoOffset"), rhoOff);
          gl.glUniform1f(gl.glGetUniformLocation(progPoissonJacobi, "uCellSize"), kDomainSize / fineDim);

          for (int it = 0; it < poissonSweeps(fineDim); ++it) {
            bool even = (it % 2 == 0);
            gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_V, 6, even ? ssboPhiB : ssboPhiA);
            gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_V, 7, even ? ssboPhiA : ssboPhiB);
            gl.glDispatchCompute(groups, 1, 1);
            gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT_V);
          }
        };

        solveFineLevel(32,  kOff32);
        solveFineLevel(64,  kOff64);
        solveFineLevel(128, kOff128);
        gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_V, 6, ssboPhiA);
      }

      // Sweep live supernova fronts through the swarm before the particle step
      for (auto& ring : blastRings) {
        float r0 = ring.radius;
        float growth = ring.advance(physDt);
        gl.glUseProgram(progSupernova);
        gl.glUniform1i(gl.glGetUniformLocation(progSupernova, "uParticleCount"), static_cast<int>(activeParticles));
        gl.glUniform3f(gl.glGetUniformLocation(progSupernova, "uBlastCenter"), ring.center.x, ring.center.y, ring.center.z);
        gl.glUniform1f(gl.glGetUniformLocation(progSupernova, "uBlastRadius"), r0);
        gl.glUniform1f(gl.glGetUniformLocation(progSupernova, "uGrowthRate"), growth);
        gl.glDispatchCompute((activeParticles + 255) / 256, 1, 1);
        gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT_V);
      }
      blastRings.erase(std::remove_if(blastRings.begin(), blastRings.end(),
                                      [](const SupernovaRing& r) { return r.finished(); }),
                       blastRings.end());

      // Pass C: Evolve all 1,048,576 particles with N-body + 1PN + Kerr Frame-Drag + Self-Gravity + Gas Shocks + Polar Jets!
      gl.glUseProgram(progCompute);
      gl.glUniform1i(gl.glGetUniformLocation(progCompute, "uParticleCount"), static_cast<int>(activeParticles));
      gl.glUniform1i(gl.glGetUniformLocation(progCompute, "uBodyCount"), bCount);
      gl.glUniform1f(gl.glGetUniformLocation(progCompute, "uDt"), physDt);
      gl.glUniform1f(gl.glGetUniformLocation(progCompute, "uSoftening2"), static_cast<float>(curPreset.softening * curPreset.softening + 4.0));
      gl.glUniform3f(gl.glGetUniformLocation(progCompute, "uHubPos"), hubPos.x, hubPos.y, hubPos.z);
      gl.glUniform3f(gl.glGetUniformLocation(progCompute, "uGridOrigin"), gridOrigin.x, gridOrigin.y, gridOrigin.z);
      gl.glUniform1f(gl.glGetUniformLocation(progCompute, "uCellSize"), kCellSize);
      gl.glUniform1f(gl.glGetUniformLocation(progCompute, "uInvCellSize"), kInvCellSize);
      gl.glUniform1i(gl.glGetUniformLocation(progCompute, "uEnableSelfGrav"), enableSelfGravity ? 1 : 0);
      gl.glUniform1i(gl.glGetUniformLocation(progCompute, "uEnableSphShocks"), enableSphShocks ? 1 : 0);
      gl.glUniform1f(gl.glGetUniformLocation(progCompute, "uTime"), static_cast<float>(simTime));

      gl.glDispatchCompute((activeParticles + 255) / 256, 1, 1);
      gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT_V | GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT_V);
    }

    // Build 3D Camera Matrices
    float cp = std::cos(camPitch), sp = std::sin(camPitch);
    float cy = std::cos(camYaw), sy = std::sin(camYaw);
    camEye = {
        hubPos.x + sy * cp * camDist,
        hubPos.y - cy * cp * camDist,
        hubPos.z + sp * camDist};
    Vec3f upHint = (std::abs(camPitch) > 1.36f)
                       ? Vec3f{-sy * (camPitch > 0 ? 1.0f : -1.0f), cy * (camPitch > 0 ? 1.0f : -1.0f), 0.15f}
                       : Vec3f{0.0f, 0.0f, 1.0f};
    Mat4 view = mat4LookAtGL(camEye, hubPos, upHint);
    Mat4 proj = mat4PerspectiveGL(46.0f * 3.14159265f / 180.0f, static_cast<float>(fboW) / fboH, 4.0f, 9500.0f);
    Mat4 viewProj = mat4Mul(proj, view);
    invViewProj = mat4Invert(viewProj);

    // Build 3D Ribbon Instances (Trails + Spokes + Pulsar Beams + Supernova Rings + Live Slingshot Aim Arc!)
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
      Vec3f p0{hubPos.x + std::cos(a) * 26.0f, hubPos.y + std::sin(a) * 26.0f, hubPos.z};
      Vec3f p1{hubPos.x + std::cos(a) * 440.0f, hubPos.y + std::sin(a) * 440.0f, hubPos.z};
      pushRibbon(p0, p1, 0.50f, 0.62f, 1.0f, 0.36f, 1.6f, 1.2f);
    }

    // Massive body trails + Magnetar Pulsar sweeping relativistic lighthouse beams!
    for (int i = 0; i < bCount; ++i) {
      const auto& b = bodies[i];
      const float* col = kPalette[b.colorIndex % 6];
      size_t tLen = b.trail.size();
      for (size_t k = 1; k < tLen; ++k) {
        float t = static_cast<float>(k) / tLen;
        pushRibbon(b.trail[k - 1], b.trail[k], col[0], col[1], col[2], 0.14f + t * t * 0.95f, 1.3f + t * 1.8f, 1.5f);
      }
      if (b.isPulsar) {
        float spinA = static_cast<float>(simTime) * 4.8f + i * 1.7f;
        Vec3f bDir{std::cos(spinA) * 0.55f, std::sin(spinA) * 0.55f, 0.835f};
        Vec3f center{(float)b.px, (float)b.py, (float)b.pz};
        Vec3f tipN{center.x + bDir.x * 185.0f, center.y + bDir.y * 185.0f, center.z + bDir.z * 185.0f};
        Vec3f tipS{center.x - bDir.x * 185.0f, center.y - bDir.y * 185.0f, center.z - bDir.z * 185.0f};
        pushRibbon(center, tipN, 0.35f, 0.95f, 1.0f, 0.85f, 2.8f, 2.4f);
        pushRibbon(center, tipS, 0.35f, 0.95f, 1.0f, 0.85f, 2.8f, 2.4f);
      }
    }

    // Expanding Supernova 3D Shockwave Rings
    for (const auto& ring : blastRings) {
      float fade = std::clamp(1.0f - ring.radius / ring.maxRadius, 0.0f, 1.0f);
      const int segs = 40;
      for (int s = 0; s < segs; ++s) {
        float a0 = (s * 6.2831853f) / segs;
        float a1 = ((s + 1) * 6.2831853f) / segs;
        Vec3f p0{ring.center.x + std::cos(a0) * ring.radius, ring.center.y + std::sin(a0) * ring.radius, ring.center.z};
        Vec3f p1{ring.center.x + std::cos(a1) * ring.radius, ring.center.y + std::sin(a1) * ring.radius, ring.center.z};
        pushRibbon(p0, p1, 0.35f, 0.92f, 1.0f, fade * 0.95f, 3.2f, 2.6f);
      }
    }

    // Live Interactive 3D Slingshot Aiming Reticle & Curved Gravitational Trajectory Preview!
    if (aimingSlingshot) {
      bool isBh = (aimingWeapon == SandboxTool::SlingBlackHole);
      float cr = isBh ? 1.0f : 0.30f;
      float cg = isBh ? 0.65f : 0.96f;
      float cb = isBh ? 0.18f : 1.0f;

      // Spawn reticle ring
      const int rSegs = 24;
      float rr = isBh ? 18.0f : 11.0f;
      for (int s = 0; s < rSegs; ++s) {
        float a0 = (s * 6.2831853f) / rSegs;
        float a1 = ((s + 1) * 6.2831853f) / rSegs;
        pushRibbon({slingSpawn3D.x + std::cos(a0) * rr, slingSpawn3D.y + std::sin(a0) * rr, slingSpawn3D.z},
                   {slingSpawn3D.x + std::cos(a1) * rr, slingSpawn3D.y + std::sin(a1) * rr, slingSpawn3D.z},
                   cr, cg, cb, 0.95f, 2.4f, 2.2f);
      }
      // Direct aim vector line
      pushRibbon(slingSpawn3D, slingTarget3D, 1.0f, 0.95f, 0.85f, 0.85f, 2.0f, 1.8f);

      // 52-step forward-integrated curved gravitational slingshot preview arc!
      Vec3f simP = slingSpawn3D;
      Vec3f simV{(slingTarget3D.x - slingSpawn3D.x) * 0.24f,
                 (slingTarget3D.y - slingSpawn3D.y) * 0.24f, 0.0f};
      const float dtArc = 0.22f;
      for (int step = 0; step < 52; ++step) {
        Vec3f acc{0, 0, 0};
        for (int i = 0; i < bCount; ++i) {
          float dx = static_cast<float>(bodies[i].px) - simP.x;
          float dy = static_cast<float>(bodies[i].py) - simP.y;
          float dz = static_cast<float>(bodies[i].pz) - simP.z;
          float r2 = dx * dx + dy * dy + dz * dz + 36.0f;
          float invR = 1.0f / std::sqrt(r2);
          float s = static_cast<float>(bodies[i].mass) * invR * invR * invR;
          acc.x += dx * s; acc.y += dy * s; acc.z += dz * s;
        }
        simV.x += acc.x * dtArc; simV.y += acc.y * dtArc; simV.z += acc.z * dtArc;
        Vec3f nextP{simP.x + simV.x * dtArc, simP.y + simV.y * dtArc, simP.z + simV.z * dtArc};
        float fade = 1.0f - static_cast<float>(step) / 52.0f;
        pushRibbon(simP, nextP, cr, cg, cb, fade * 0.92f, 2.6f * fade + 1.0f, 2.2f);
        simP = nextP;
      }
    }

    if (ribbonCount > 0) {
      gl.glBindBuffer(GL_ARRAY_BUFFER_V, ribbonVbo);
      gl.glBufferSubData(GL_ARRAY_BUFFER_V, 0, ribbonCount * 12 * sizeof(float), ribbonData.data());
    }

    // ========================================================================
    // 2. RENDER HDR SCENE PASS -> hdrFbo (RGBA16F)
    // ========================================================================
    gl.glBindFramebuffer(GL_FRAMEBUFFER_V, hdrFbo);
    gl.glViewport(0, 0, fboW, fboH);
    gl.glDepthMask(GL_TRUE_V);
    gl.glClearColor(0.003f, 0.005f, 0.015f, 1.0f);
    gl.glClear(GL_COLOR_BUFFER_BIT_V | GL_DEPTH_BUFFER_BIT_V);

    // 2A: General Relativistic Kerr Null-Geodesic Ray-Tracer + Volumetric Torus + Curved 3D Spacetime
    gl.glDisable(GL_DEPTH_TEST_V);
    gl.glDisable(GL_BLEND_V);
    gl.glUseProgram(progBg);
    gl.glUniformMatrix4fv(gl.glGetUniformLocation(progBg, "uInvViewProj"), 1, GL_FALSE_V, invViewProj.m);
    gl.glUniform3f(gl.glGetUniformLocation(progBg, "uCamEye"), camEye.x, camEye.y, camEye.z);
    gl.glUniform3f(gl.glGetUniformLocation(progBg, "uHubPos"), hubPos.x, hubPos.y, hubPos.z);
    gl.glUniform1i(gl.glGetUniformLocation(progBg, "uBodyCount"), bCount);
    gl.glUniform1f(gl.glGetUniformLocation(progBg, "uTime"), static_cast<float>(simTime));
    gl.glUniform1i(gl.glGetUniformLocation(progBg, "uShowGrid"), showGrid ? 1 : 0);
    gl.glUniform1i(gl.glGetUniformLocation(progBg, "uKerrMode"), kerrMode);
    gl.glBindVertexArray(emptyVao);
    gl.glDrawArrays(GL_TRIANGLES_V, 0, 3);

    // 2B: 3D Event Horizon Occluders, Magnetar Pulsars, Stars & Worlds (writes depth)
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

    // 2C: 1,048,576 Self-Gravitating Relativistic Doppler + Shock-Heated Plasma Particles
    gl.glDepthMask(GL_FALSE_V);
    gl.glEnable(GL_BLEND_V);
    gl.glBlendFunc(GL_ONE_V, GL_ONE_V);
    gl.glEnable(GL_PROGRAM_POINT_SIZE_V);
    gl.glUseProgram(progParticles);
    gl.glUniformMatrix4fv(gl.glGetUniformLocation(progParticles, "uViewProj"), 1, GL_FALSE_V, viewProj.m);
    gl.glUniform3f(gl.glGetUniformLocation(progParticles, "uCamEye"), camEye.x, camEye.y, camEye.z);
    float ptScale = (activeParticles >= 1000000) ? 760.0f : (activeParticles >= 500000 ? 940.0f : 1180.0f);
    float densityGain = std::clamp(std::sqrt(240000.0f / static_cast<float>(activeParticles)), 0.38f, 1.15f);
    gl.glUniform1f(gl.glGetUniformLocation(progParticles, "uPointScale"), ptScale);
    gl.glUniform1f(gl.glGetUniformLocation(progParticles, "uDensityGain"), densityGain);
    gl.glUniform1f(gl.glGetUniformLocation(progParticles, "uDisplayScale"), displayScale);
    gl.glBindVertexArray(emptyVao);
    gl.glDrawArrays(GL_POINTS_V, 0, static_cast<GLsizei>(activeParticles));

    // 2D: Instanced Anti-Aliased 3D HDR Ribbons (Orbits, Pulsar Beams, Shock Rings, Slingshot Arc)
    if (ribbonCount > 0) {
      gl.glUseProgram(progRibbon);
      gl.glUniformMatrix4fv(gl.glGetUniformLocation(progRibbon, "uViewProj"), 1, GL_FALSE_V, viewProj.m);
      gl.glUniform2f(gl.glGetUniformLocation(progRibbon, "uViewport"), fboW / displayScale, fboH / displayScale);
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
      gl.glUniform2f(gl.glGetUniformLocation(progBloom, "uStep"), 1.35f * displayScale / fboW, 0.0f);
      gl.glUniform1i(gl.glGetUniformLocation(progBloom, "uBrightPass"), 1);
      gl.glDrawArrays(GL_TRIANGLES_V, 0, 3);

      gl.glBindFramebuffer(GL_FRAMEBUFFER_V, bloomFboB);
      gl.glBindTexture(GL_TEXTURE_2D_V, bloomTexA);
      gl.glUniform2f(gl.glGetUniformLocation(progBloom, "uStep"), 0.0f, 1.35f * displayScale / bh);
      gl.glUniform1i(gl.glGetUniformLocation(progBloom, "uBrightPass"), 0);
      gl.glDrawArrays(GL_TRIANGLES_V, 0, 3);
    }

    // ========================================================================
    // 5. INTERACTIVE NATIVE STUDIO UI & LIVE NVML BLACKWELL SILICON TELEMETRY
    // ========================================================================
    fpsFrames++;
    float fpsElapsed = std::chrono::duration<float>(tNow - tFpsStart).count();
    if (fpsElapsed >= 0.35f) {
      displayFps = fpsFrames / fpsElapsed;
      displayMs = 1000.0f / std::max(1.0f, displayFps);
      fpsFrames = 0;
      tFpsStart = tNow;
      nvmlSnap = nvml.sample();
      if (showHud) uiDirty = true;
    }

    if (uiDirty || renderedFrames == 0) {
      uiDirty = false;
      hud.beginFrame();

      int topUploadH = 60;
      int botUploadY = hud.height;

      if (!showHud) {
        hud.addButton(BTN_TOGGLE_HUD, 14, 14, 196, 34, "SHOW CONTROLS",
                      UiBtnStyle::ActiveGold, hoverBtnId, pressedBtnId, 2);
        topUploadH = std::min(hud.height, 64);
      } else {
        // --- PANEL 1: TOP-LEFT BLACKWELL SILICON TELEMETRY CARD ---
        const int tlX = 14, tlY = 14, tlW = 564, tlH = 158;
        hud.drawPanel(tlX, tlY, tlW, tlH, 8);
        hud.drawText(tlX + 16, tlY + 14, "BLACKWELL COSMOS v2.0", 192, 206, 255, 2);
        hud.addButton(BTN_TOGGLE_HUD, tlX + tlW - 120, tlY + 8, 106, 28, "HIDE UI",
                      UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);

        auto slashPos = gpuRenderer.find('/');
        std::string cleanGpu = (slashPos != std::string::npos) ? gpuRenderer.substr(0, slashPos) : gpuRenderer;
        std::string shortGpu = cleanGpu.substr(0, std::min<size_t>(39, cleanGpu.size()));
        hud.drawText(tlX + 16, tlY + 42, "GPU: " + shortGpu, 93, 224, 164, 2);

        char line3[128];
        std::snprintf(line3, sizeof(line3), "FPS: %.0f (%.2f MS) | SWARM: %s",
                      displayFps, displayMs, formatWithCommas(activeParticles).c_str());
        hud.drawText(tlX + 16, tlY + 64, line3, 255, 214, 104, 2);

        char line4[128];
        if (nvmlSnap.available) {
          std::snprintf(line4, sizeof(line4), "NVML: %u%% | %.1fW | %uC | %uMHZ | %uMB",
                        nvmlSnap.gpuUtilPct, nvmlSnap.powerWatts, nvmlSnap.tempC,
                        nvmlSnap.smClockMHz, nvmlSnap.vramUsedMiB);
        } else {
          std::snprintf(line4, sizeof(line4), "SELF-GRAV: %s | GAS: %s | KERR: %d",
                        enableSelfGravity ? "ON" : "OFF", enableSphShocks ? "ON" : "OFF", kerrMode);
        }
        hud.drawText(tlX + 16, tlY + 86, line4, 158, 206, 255, 2);

        if (nvmlSnap.available) {
          hud.drawText(tlX + 16, tlY + 111, "SM LOAD", 160, 176, 220, 1);
          hud.drawProgressBar(tlX + 66, tlY + 110, 178, 10, nvmlSnap.gpuUtilPct / 100.0f, 78, 228, 172);
          hud.drawText(tlX + 260, tlY + 111, "POWER", 160, 176, 220, 1);
          hud.drawProgressBar(tlX + 300, tlY + 110, 246, 10, nvmlSnap.powerWatts / 115.0f, 255, 196, 72);
        }

        const char* toolTip =
            (activeTool == SandboxTool::SlingBlackHole) ? "ACTIVE: LEFT-DRAG IN SPACE TO AIM + SLING A ROGUE KERR BLACK HOLE! (RIGHT-DRAG ORBITS)" :
            (activeTool == SandboxTool::SlingPulsar)    ? "ACTIVE: LEFT-DRAG IN SPACE TO AIM + SLING A MAGNETAR PULSAR! (RIGHT-DRAG ORBITS)" :
            (activeTool == SandboxTool::ClickSupernova) ? "ACTIVE: CLICK ANYWHERE IN THE GALAXY TO DETONATE A SUPERNOVA!" :
                                                          "ORBIT MODE: LEFT-DRAG ORBITS 3D CAMERA  |  RIGHT-DRAG ANYTIME TO SLING A BLACK HOLE!";
        hud.drawText(tlX + 16, tlY + 134, toolTip, 255, 214, 130, 1);

        // --- PANEL 2: TOP-RIGHT CLICKABLE ASTROPHYSICAL WORLD SELECTOR ---
        const int nPresets = std::min<int>(8, static_cast<int>(presets.size()));
        const int trW = 508;
        const int trH = 48 + nPresets * 34 + 44;
        const int trX = std::max(tlX + tlW + 16, hud.width - trW - 14);
        const int trY = 14;
        if (trX + trW <= hud.width) {
          hud.drawPanel(trX, trY, trW, trH, 8);
          hud.drawText(trX + 16, trY + 16, "ASTROPHYSICAL WORLDS", 192, 206, 255, 2);

          for (int i = 0; i < nPresets; ++i) {
            bool isCur = (i == presetIdx);
            std::string t = presets[i].title;
            if (t.size() > 33) t = t.substr(0, 33);
            std::string label = (isCur ? "> " : "  ") + std::to_string(i + 1) + ". " + t;
            hud.addButton(BTN_PRESET_BASE + i,
                          trX + 14, trY + 42 + i * 34, trW - 28, 30,
                          label,
                          isCur ? UiBtnStyle::ActiveGold : UiBtnStyle::Neutral,
                          hoverBtnId, pressedBtnId, 2, true);
          }

          int utilY = trY + 46 + nPresets * 34;
          hud.addButton(BTN_ZOOM_IN,  trX + 14,  utilY, 114, 32, "ZOOM +",  UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_ZOOM_OUT, trX + 136, utilY, 114, 32, "ZOOM -",  UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_RESEED,   trX + 258, utilY, 114, 32, "RE-SEED", UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_RECENTER, trX + 380, utilY, 114, 32, "CENTER",  UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
        }
        topUploadH = std::min(hud.height, std::max(tlY + tlH, trY + trH) + 8);

        // --- PANEL 3: 3-ROW BOTTOM INTERACTIVE SANDBOX & BLACKWELL ENGINE DOCK ---
        const int dockW = std::min(hud.width - 20, 1200);
        const int dockH = 138;
        const int dockX = std::max(10, (hud.width - dockW) / 2);
        const int dockY = std::max(topUploadH + 8, hud.height - dockH - 12);
        if (dockW >= 900 && dockY + dockH <= hud.height) {
          hud.drawPanel(dockX, dockY, dockW, dockH, 10);

          // ROW 1: Interactive Mouse Sandbox Weapons + 1-Click Rogue Black Hole & Supernova Triggers!
          const int ry1 = dockY + 10;
          hud.drawText(dockX + 16, ry1 + 10, "SANDBOX:", 255, 212, 118, 2);
          hud.addButton(BTN_TOOL_ORBIT, dockX + 122, ry1, 136, 34, "ORBIT CAM",
                        activeTool == SandboxTool::OrbitCam ? UiBtnStyle::ActiveEmerald : UiBtnStyle::Neutral,
                        hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_TOOL_BH, dockX + 266, ry1, 142, 34, "+SLING BH",
                        activeTool == SandboxTool::SlingBlackHole ? UiBtnStyle::ActiveGold : UiBtnStyle::Neutral,
                        hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_TOOL_PULSAR, dockX + 416, ry1, 124, 34, "+PULSAR",
                        activeTool == SandboxTool::SlingPulsar ? UiBtnStyle::ActiveGold : UiBtnStyle::Neutral,
                        hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_TOOL_NOVA, dockX + 548, ry1, 152, 34, "+SUPERNOVA",
                        activeTool == SandboxTool::ClickSupernova ? UiBtnStyle::Danger : UiBtnStyle::Neutral,
                        hoverBtnId, pressedBtnId, 2);

          hud.addButton(BTN_FIRE_RANDOM_BH, dockX + 716, ry1, 152, 34, "! FIRE BH",
                        UiBtnStyle::WarningAmber, hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_BOOM_NOVA, dockX + 876, ry1, 146, 34, "* DETONATE",
                        UiBtnStyle::Danger, hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_CLEAR_ROGUES, dockX + 1030, ry1, 154, 34, "CLEAR ROGUES",
                        UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);

          // ROW 2: Transport Play/Pause + Speed Multipliers + GDDR7 Swarm Particle Tiers
          const int ry2 = dockY + 52;
          hud.addButton(BTN_PLAY_PAUSE, dockX + 16, ry2, 134, 34,
                        paused ? "> RESUME" : "|| PAUSE",
                        paused ? UiBtnStyle::WarningAmber : UiBtnStyle::ActiveEmerald,
                        hoverBtnId, pressedBtnId, 2);

          hud.drawText(dockX + 168, ry2 + 10, "SPEED:", 172, 186, 232, 2);
          struct SpeedOpt { int id; float val; const char* lbl; };
          static const SpeedOpt kSpeeds[4] = {
              {BTN_SPEED_05, 0.5f, "0.5X"},
              {BTN_SPEED_10, 1.0f, "1.0X"},
              {BTN_SPEED_20, 2.0f, "2.0X"},
              {BTN_SPEED_40, 4.0f, "4.0X"},
          };
          for (int i = 0; i < 4; ++i) {
            bool act = std::abs(simSpeedMul - kSpeeds[i].val) < 0.05f;
            hud.addButton(kSpeeds[i].id, dockX + 248 + i * 76, ry2, 70, 34,
                          kSpeeds[i].lbl,
                          act ? UiBtnStyle::ActiveGold : UiBtnStyle::Neutral,
                          hoverBtnId, pressedBtnId, 2);
          }

          hud.drawText(dockX + 572, ry2 + 10, "PARTICLES:", 172, 186, 232, 2);
          struct PartOpt { int id; uint32_t count; int w; const char* lbl; };
          static const PartOpt kParts[4] = {
              {BTN_PART_131K, 131072, 108, "131K"},
              {BTN_PART_262K, 262144, 108, "262K"},
              {BTN_PART_524K, 524288, 108, "524K"},
              {BTN_PART_1M, 1048576, 126, "1.05M"},
          };
          int px = dockX + 706;
          for (int i = 0; i < 4; ++i) {
            bool act = (activeParticles == kParts[i].count);
            hud.addButton(kParts[i].id, px, ry2, kParts[i].w, 34,
                          kParts[i].lbl,
                          act ? UiBtnStyle::ActiveGold : UiBtnStyle::Neutral,
                          hoverBtnId, pressedBtnId, 2);
            px += kParts[i].w + 9;
          }

          // ROW 3: Live Blackwell GPU Physics Subsystems (Self-Gravity, Gas Shocks, Kerr Geodesics) & System
          const int ry3 = dockY + 94;
          int rx = dockX + 16;
          auto nextX = [&](int w) { int cur = rx; rx += w + 8; return cur; };

          hud.addButton(BTN_SELF_GRAV, nextX(160), ry3, 160, 34,
                        enableSelfGravity ? "SELF-GRAV:ON" : "SELF-GRAV:OFF",
                        enableSelfGravity ? UiBtnStyle::ActiveEmerald : UiBtnStyle::Neutral,
                        hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_SPH_SHOCK, nextX(160), ry3, 160, 34,
                        enableSphShocks ? "GAS SHOCK:ON" : "GAS SHOCK:OFF",
                        enableSphShocks ? UiBtnStyle::ActiveEmerald : UiBtnStyle::Neutral,
                        hoverBtnId, pressedBtnId, 2);

          const char* kerrLbl = (kerrMode == 2) ? "KERR:ULTRA" : ((kerrMode == 1) ? "KERR:ON" : "KERR:OFF");
          UiBtnStyle kerrSt = (kerrMode == 2) ? UiBtnStyle::ActiveGold : ((kerrMode == 1) ? UiBtnStyle::ActiveEmerald : UiBtnStyle::Neutral);
          hud.addButton(BTN_KERR_MODE, nextX(138), ry3, 138, 34, kerrLbl, kerrSt, hoverBtnId, pressedBtnId, 2);

          hud.addButton(BTN_AUTO_ORBIT, nextX(114), ry3, 114, 34,
                        autoSpin ? "SPIN:ON" : "SPIN:OFF",
                        autoSpin ? UiBtnStyle::ActiveEmerald : UiBtnStyle::Neutral,
                        hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_SPACETIME, nextX(102), ry3, 102, 34,
                        showGrid ? "GRID:ON" : "GRID:OFF",
                        showGrid ? UiBtnStyle::ActiveEmerald : UiBtnStyle::Neutral,
                        hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_BLOOM, nextX(114), ry3, 114, 34,
                        showBloom ? "BLOOM:ON" : "BLOOM:OFF",
                        showBloom ? UiBtnStyle::ActiveEmerald : UiBtnStyle::Neutral,
                        hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_AUDIO, nextX(114), ry3, 114, 34,
                        synth.isMuted() ? "AUDIO:OFF" : "AUDIO:ON",
                        synth.isMuted() ? UiBtnStyle::Neutral : UiBtnStyle::ActiveEmerald,
                        hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_VSYNC, nextX(126), ry3, 126, 34,
                        vsyncEnabled ? "VSYNC:60HZ" : "VSYNC:MAX",
                        vsyncEnabled ? UiBtnStyle::Neutral : UiBtnStyle::ActiveGold,
                        hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_QUIT, nextX(76), ry3, 76, 34, "QUIT",
                        UiBtnStyle::Danger, hoverBtnId, pressedBtnId, 2);

          botUploadY = std::max(topUploadH, dockY - 4);
        }
      }

      int uploadTop = std::min(hud.height, std::max(topUploadH, prevTopUploadH));
      int uploadBot = std::max(uploadTop, std::min(botUploadY, prevBotUploadY));
      prevTopUploadH = topUploadH;
      prevBotUploadY = botUploadY;

      gl.glActiveTexture(GL_TEXTURE0_V);
      gl.glBindTexture(GL_TEXTURE_2D_V, hudTex);
      if (uploadTop > 0) {
        gl.glTexSubImage2D(GL_TEXTURE_2D_V, 0, 0, 0, hud.width, uploadTop,
                           GL_RGBA_V, GL_UNSIGNED_BYTE_V, hud.rgba.data());
      }
      if (uploadBot < hud.height) {
        gl.glTexSubImage2D(GL_TEXTURE_2D_V, 0, 0, uploadBot, hud.width, hud.height - uploadBot,
                           GL_RGBA_V, GL_UNSIGNED_BYTE_V,
                           &hud.rgba[static_cast<size_t>(uploadBot) * hud.width * 4]);
      }
    }

    // 6. FINAL PASSES: ACES filmic composite, then the HUD
    auto present = [&](GLuint target, int width, int height, bool withHud) {
      gl.glBindFramebuffer(GL_FRAMEBUFFER_V, target);
      gl.glViewport(0, 0, width, height);
      gl.glUseProgram(progComposite);
      gl.glActiveTexture(GL_TEXTURE0_V);
      gl.glBindTexture(GL_TEXTURE_2D_V, hdrColorTex);
      gl.glUniform1i(gl.glGetUniformLocation(progComposite, "uHdrTex"), 0);
      gl.glActiveTexture(GL_TEXTURE1_V);
      gl.glBindTexture(GL_TEXTURE_2D_V, bloomTexB);
      gl.glUniform1i(gl.glGetUniformLocation(progComposite, "uBloomTex"), 1);
      gl.glUniform1f(gl.glGetUniformLocation(progComposite, "uBloomStrength"), showBloom ? 0.94f : 0.0f);
      gl.glUniform1f(gl.glGetUniformLocation(progComposite, "uExposure"), 1.08f);
      gl.glDrawArrays(GL_TRIANGLES_V, 0, 3);

      if (!withHud) return;
      gl.glEnable(GL_BLEND_V);
      gl.glBlendFunc(GL_SRC_ALPHA_V, GL_ONE_MINUS_SRC_ALPHA_V);
      gl.glUseProgram(progHud);
      gl.glActiveTexture(GL_TEXTURE0_V);
      gl.glBindTexture(GL_TEXTURE_2D_V, hudTex);
      gl.glUniform1i(gl.glGetUniformLocation(progHud, "uHudTex"), 0);
      gl.glDrawArrays(GL_TRIANGLES_V, 0, 3);
      gl.glDisable(GL_BLEND_V);
    };

    if (recording) {
      present(videoFbo, videoW, videoH, !videoSizeGiven);
      gl.glReadPixels(0, 0, videoW, videoH, GL_RGBA_V, GL_UNSIGNED_BYTE_V, recordFrameBuf.data());
      if (recorder.writeFrame(recordFrameBuf.data())) {
        ++recordedFrames;
      } else {
        recordFailed = true;
        running = false;
      }
    }
    present(0, winW, winH, true);

    gl.glXSwapBuffers(dpy, win);

    renderedFrames++;
    if (maxFrames > 0 && renderedFrames >= maxFrames) {
      running = false;
    }
  }

  if (recording) {
    std::string error;
    if (recorder.finish(error) && !recordFailed) {
      std::printf("Saved %d frames (%.1f s) at %dx%d to: %s\n", recordedFrames, recordedFrames / 60.0, videoW, videoH, recordMp4Path.c_str());
    } else {
      recordFailed = true;
      std::fprintf(stderr, "Recording failed: %s. The file may be missing or incomplete: %s\n", error.c_str(), recordMp4Path.c_str());
    }
  }

  synth.stop();
  gl.glXMakeCurrent(dpy, None, nullptr);
  gl.glXDestroyContext(dpy, ctx);
  XFreeCursor(dpy, arrowCursor);
  XFreeCursor(dpy, handCursor);
  XFreeCursor(dpy, crossCursor);
  XDestroyWindow(dpy, win);
  XCloseDisplay(dpy);
  return recordFailed ? 1 : 0;
}
