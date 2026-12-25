// BLACKWELL COSMOS v2.0 — Native Windows 10/11 (x64) Win32 + WGL OpenGL 4.6 Compute + WinMM Audio Engine
// Zero external DLLs or SDKs required (links only user32, gdi32, opengl32, winmm).
// Automatically selects High-Performance NVIDIA RTX / AMD Radeon discrete GPU on hybrid laptops!

#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif

#include <windows.h>
#include <windowsx.h>
#include <GL/gl.h>

#include "app_options.hpp"
#include "bitmap_hud.hpp"
#include "glsl_blackwell_shaders.hpp"
#include "harmonices_import.hpp"
#include "portable_synth.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <type_traits>
#include <vector>

#ifndef GL_RGBA8
#define GL_RGBA8 0x8058
#endif

// Force NVIDIA Optimus & AMD PowerXpress on Windows laptops to bind directly to the discrete GPU!
extern "C" {
__declspec(dllexport) DWORD NvOptimusEnablement = 0x00000001;
__declspec(dllexport) int AmdPowerXpressRequestHighPerformance = 1;
}

namespace {

using GLchar = char;
using GLsizeiptr = ptrdiff_t;
using GLintptr = ptrdiff_t;

constexpr GLenum GL_COMPUTE_SHADER_W = 0x91B9;
constexpr GLenum GL_VERTEX_SHADER_W = 0x8B31;
constexpr GLenum GL_FRAGMENT_SHADER_W = 0x8B30;
constexpr GLenum GL_COMPILE_STATUS_W = 0x8B81;
constexpr GLenum GL_LINK_STATUS_W = 0x8B82;
constexpr GLenum GL_ARRAY_BUFFER_W = 0x8892;
constexpr GLenum GL_ELEMENT_ARRAY_BUFFER_W = 0x8893;
constexpr GLenum GL_SHADER_STORAGE_BUFFER_W = 0x90D2;
constexpr GLenum GL_STATIC_DRAW_W = 0x88E4;
constexpr GLenum GL_DYNAMIC_DRAW_W = 0x88E8;
constexpr GLenum GL_FRAMEBUFFER_W = 0x8D40;
constexpr GLenum GL_RENDERBUFFER_W = 0x8D41;
constexpr GLenum GL_COLOR_ATTACHMENT0_W = 0x8CE0;
constexpr GLenum GL_DEPTH_ATTACHMENT_W = 0x8D00;
constexpr GLenum GL_DEPTH_COMPONENT24_W = 0x81A6;
constexpr GLenum GL_RGBA16F_W = 0x881A;
constexpr GLenum GL_TEXTURE0_W = 0x84C0;
constexpr GLenum GL_TEXTURE1_W = 0x84C1;
constexpr GLenum GL_CLAMP_TO_EDGE_W = 0x812F;
constexpr GLenum GL_PROGRAM_POINT_SIZE_W = 0x8642;
constexpr GLbitfield GL_SHADER_STORAGE_BARRIER_BIT_W = 0x00002000;
constexpr GLbitfield GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT_W = 0x00000001;

constexpr int WGL_CONTEXT_MAJOR_VERSION_ARB = 0x2091;
constexpr int WGL_CONTEXT_MINOR_VERSION_ARB = 0x2092;
constexpr int WGL_CONTEXT_PROFILE_MASK_ARB = 0x9126;
constexpr int WGL_CONTEXT_CORE_PROFILE_BIT_ARB = 0x00000001;

struct WinGl46 {
  HGLRC (WINAPI *wglCreateContextAttribsARB)(HDC, HGLRC, const int*) = nullptr;
  BOOL  (WINAPI *wglSwapIntervalEXT)(int) = nullptr;
  GLuint (APIENTRY *glCreateShader)(GLenum) = nullptr;
  void (APIENTRY *glShaderSource)(GLuint, GLsizei, const GLchar* const*, const GLint*) = nullptr;
  void (APIENTRY *glCompileShader)(GLuint) = nullptr;
  void (APIENTRY *glGetShaderiv)(GLuint, GLenum, GLint*) = nullptr;
  void (APIENTRY *glGetShaderInfoLog)(GLuint, GLsizei, GLsizei*, GLchar*) = nullptr;
  void (APIENTRY *glDeleteShader)(GLuint) = nullptr;
  GLuint (APIENTRY *glCreateProgram)() = nullptr;
  void (APIENTRY *glAttachShader)(GLuint, GLuint) = nullptr;
  void (APIENTRY *glLinkProgram)(GLuint) = nullptr;
  void (APIENTRY *glGetProgramiv)(GLuint, GLenum, GLint*) = nullptr;
  void (APIENTRY *glGetProgramInfoLog)(GLuint, GLsizei, GLsizei*, GLchar*) = nullptr;
  void (APIENTRY *glUseProgram)(GLuint) = nullptr;
  GLint (APIENTRY *glGetUniformLocation)(GLuint, const GLchar*) = nullptr;
  void (APIENTRY *glUniform1i)(GLint, GLint) = nullptr;
  void (APIENTRY *glUniform1f)(GLint, GLfloat) = nullptr;
  void (APIENTRY *glUniform2f)(GLint, GLfloat, GLfloat) = nullptr;
  void (APIENTRY *glUniform3f)(GLint, GLfloat, GLfloat, GLfloat) = nullptr;
  void (APIENTRY *glUniformMatrix4fv)(GLint, GLsizei, GLboolean, const GLfloat*) = nullptr;
  void (APIENTRY *glGenBuffers)(GLsizei, GLuint*) = nullptr;
  void (APIENTRY *glBindBuffer)(GLenum, GLuint) = nullptr;
  void (APIENTRY *glBufferData)(GLenum, GLsizeiptr, const void*, GLenum) = nullptr;
  void (APIENTRY *glBufferSubData)(GLenum, GLintptr, GLsizeiptr, const void*) = nullptr;
  void (APIENTRY *glBindBufferBase)(GLenum, GLuint, GLuint) = nullptr;
  void (APIENTRY *glGenVertexArrays)(GLsizei, GLuint*) = nullptr;
  void (APIENTRY *glBindVertexArray)(GLuint) = nullptr;
  void (APIENTRY *glEnableVertexAttribArray)(GLuint) = nullptr;
  void (APIENTRY *glVertexAttribPointer)(GLuint, GLint, GLenum, GLboolean, GLsizei, const void*) = nullptr;
  void (APIENTRY *glVertexAttribDivisor)(GLuint, GLuint) = nullptr;
  void (APIENTRY *glDrawArraysInstanced)(GLenum, GLint, GLsizei, GLsizei) = nullptr;
  void (APIENTRY *glDrawElementsInstanced)(GLenum, GLsizei, GLenum, const void*, GLsizei) = nullptr;
  void (APIENTRY *glDispatchCompute)(GLuint, GLuint, GLuint) = nullptr;
  void (APIENTRY *glMemoryBarrier)(GLbitfield) = nullptr;
  void (APIENTRY *glActiveTexture)(GLenum) = nullptr;
  void (APIENTRY *glGenFramebuffers)(GLsizei, GLuint*) = nullptr;
  void (APIENTRY *glDeleteFramebuffers)(GLsizei, const GLuint*) = nullptr;
  void (APIENTRY *glBindFramebuffer)(GLenum, GLuint) = nullptr;
  void (APIENTRY *glFramebufferTexture2D)(GLenum, GLenum, GLenum, GLuint, GLint) = nullptr;
  void (APIENTRY *glGenRenderbuffers)(GLsizei, GLuint*) = nullptr;
  void (APIENTRY *glDeleteRenderbuffers)(GLsizei, const GLuint*) = nullptr;
  void (APIENTRY *glBindRenderbuffer)(GLenum, GLuint) = nullptr;
  void (APIENTRY *glRenderbufferStorage)(GLenum, GLenum, GLsizei, GLsizei) = nullptr;
  void (APIENTRY *glFramebufferRenderbuffer)(GLenum, GLenum, GLenum, GLuint) = nullptr;

  bool load() {
    auto gp = [](auto& fn, const char* name) {
      PROC p = wglGetProcAddress(name);
      if (!p) {
        static HMODULE ogl = GetModuleHandleA("opengl32.dll");
        if (ogl) p = GetProcAddress(ogl, name);
      }
      fn = reinterpret_cast<std::decay_t<decltype(fn)>>(p);
      return fn != nullptr;
    };
    gp(wglSwapIntervalEXT, "wglSwapIntervalEXT");
    return gp(glCreateShader, "glCreateShader") && gp(glShaderSource, "glShaderSource") &&
           gp(glCompileShader, "glCompileShader") && gp(glGetShaderiv, "glGetShaderiv") &&
           gp(glGetShaderInfoLog, "glGetShaderInfoLog") && gp(glDeleteShader, "glDeleteShader") &&
           gp(glCreateProgram, "glCreateProgram") && gp(glAttachShader, "glAttachShader") &&
           gp(glLinkProgram, "glLinkProgram") && gp(glGetProgramiv, "glGetProgramiv") &&
           gp(glGetProgramInfoLog, "glGetProgramInfoLog") && gp(glUseProgram, "glUseProgram") &&
           gp(glGetUniformLocation, "glGetUniformLocation") && gp(glUniform1i, "glUniform1i") &&
           gp(glUniform1f, "glUniform1f") && gp(glUniform2f, "glUniform2f") &&
           gp(glUniform3f, "glUniform3f") && gp(glUniformMatrix4fv, "glUniformMatrix4fv") &&
           gp(glGenBuffers, "glGenBuffers") && gp(glBindBuffer, "glBindBuffer") &&
           gp(glBufferData, "glBufferData") && gp(glBufferSubData, "glBufferSubData") &&
           gp(glBindBufferBase, "glBindBufferBase") && gp(glGenVertexArrays, "glGenVertexArrays") &&
           gp(glBindVertexArray, "glBindVertexArray") && gp(glEnableVertexAttribArray, "glEnableVertexAttribArray") &&
           gp(glVertexAttribPointer, "glVertexAttribPointer") && gp(glVertexAttribDivisor, "glVertexAttribDivisor") &&
           gp(glDrawArraysInstanced, "glDrawArraysInstanced") && gp(glDrawElementsInstanced, "glDrawElementsInstanced") &&
           gp(glDispatchCompute, "glDispatchCompute") && gp(glMemoryBarrier, "glMemoryBarrier") &&
           gp(glActiveTexture, "glActiveTexture") && gp(glGenFramebuffers, "glGenFramebuffers") &&
           gp(glDeleteFramebuffers, "glDeleteFramebuffers") && gp(glBindFramebuffer, "glBindFramebuffer") &&
           gp(glFramebufferTexture2D, "glFramebufferTexture2D") && gp(glGenRenderbuffers, "glGenRenderbuffers") &&
           gp(glDeleteRenderbuffers, "glDeleteRenderbuffers") && gp(glBindRenderbuffer, "glBindRenderbuffer") &&
           gp(glRenderbufferStorage, "glRenderbufferStorage") && gp(glFramebufferRenderbuffer, "glFramebufferRenderbuffer");
  }
};

constexpr uint32_t kMaxGpuParticles = 1048576;
constexpr uint32_t kMaxBodies = 64;
constexpr uint32_t kMaxRibbons = 32000;
constexpr int kGridDim = 128;
constexpr int kGridVoxels = kGridDim * kGridDim * kGridDim;
constexpr int kRhoPyramidFloats = 2097152 + 262144 + 32768 + 4096;
constexpr int kOff128 = 0, kOff64 = 2097152, kOff32 = 2097152 + 262144, kOff16 = 2097152 + 262144 + 32768;

struct Mat4 { float m[16]{}; };
Mat4 mat4Identity() { Mat4 r{}; r.m[0]=r.m[5]=r.m[10]=r.m[15]=1.0f; return r; }
Mat4 mat4PerspectiveGL(float fovY, float aspect, float zn, float zf) {
  float f = 1.0f / std::tan(fovY * 0.5f);
  Mat4 r{}; r.m[0] = f / std::max(0.1f, aspect); r.m[5] = f;
  r.m[10] = (zf + zn) / (zn - zf); r.m[11] = -1.0f; r.m[14] = (2.0f * zf * zn) / (zn - zf);
  return r;
}
Mat4 mat4LookAtGL(Vec3f eye, Vec3f target, Vec3f upHint) {
  float fx=target.x-eye.x, fy=target.y-eye.y, fz=target.z-eye.z;
  float fl=std::max(1e-5f, std::sqrt(fx*fx+fy*fy+fz*fz)); fx/=fl; fy/=fl; fz/=fl;
  float rx=fy*upHint.z-fz*upHint.y, ry=fz*upHint.x-fx*upHint.z, rz=fx*upHint.y-fy*upHint.x;
  float rl=std::sqrt(rx*rx+ry*ry+rz*rz); if(rl<1e-5f){rx=1;ry=0;rz=0;rl=1;} rx/=rl; ry/=rl; rz/=rl;
  float ux=ry*fz-rz*fy, uy=rz*fx-rx*fz, uz=rx*fy-ry*fx;
  Mat4 r{};
  r.m[0]=rx; r.m[4]=ry; r.m[8]=rz; r.m[12]=-(rx*eye.x+ry*eye.y+rz*eye.z);
  r.m[1]=ux; r.m[5]=uy; r.m[9]=uz; r.m[13]=-(ux*eye.x+uy*eye.y+uz*eye.z);
  r.m[2]=-fx; r.m[6]=-fy; r.m[10]=-fz; r.m[14]=(fx*eye.x+fy*eye.y+fz*eye.z);
  r.m[15]=1.0f; return r;
}
Mat4 mat4Mul(const Mat4& a, const Mat4& b) {
  Mat4 out{};
  for(int c=0;c<4;++c) for(int r=0;r<4;++r)
    out.m[c*4+r]=a.m[0*4+r]*b.m[c*4+0]+a.m[1*4+r]*b.m[c*4+1]+a.m[2*4+r]*b.m[c*4+2]+a.m[3*4+r]*b.m[c*4+3];
  return out;
}
Mat4 mat4Invert(const Mat4& m_in) {
  const float* m = m_in.m; Mat4 out{};
  double b00=(double)m[0]*m[5]-(double)m[1]*m[4], b01=(double)m[0]*m[6]-(double)m[2]*m[4];
  double b02=(double)m[0]*m[7]-(double)m[3]*m[4], b03=(double)m[1]*m[6]-(double)m[2]*m[5];
  double b04=(double)m[1]*m[7]-(double)m[3]*m[5], b05=(double)m[2]*m[7]-(double)m[3]*m[6];
  double b06=(double)m[8]*m[13]-(double)m[9]*m[12], b07=(double)m[8]*m[14]-(double)m[10]*m[12];
  double b08=(double)m[8]*m[15]-(double)m[11]*m[12], b09=(double)m[9]*m[14]-(double)m[10]*m[13];
  double b10=(double)m[9]*m[15]-(double)m[11]*m[13], b11=(double)m[10]*m[15]-(double)m[11]*m[14];
  double det=b00*b11-b01*b10+b02*b09+b03*b08-b04*b07+b05*b06;
  if(std::abs(det)<1e-12) return mat4Identity();
  double id=1.0/det;
  out.m[0]=(float)((m[5]*b11-m[6]*b10+m[7]*b09)*id); out.m[1]=(float)((m[2]*b10-m[1]*b11-m[3]*b09)*id);
  out.m[2]=(float)((m[13]*b05-m[14]*b04+m[15]*b03)*id); out.m[3]=(float)((m[10]*b04-m[9]*b05-m[11]*b03)*id);
  out.m[4]=(float)((m[6]*b08-m[4]*b11-m[7]*b07)*id); out.m[5]=(float)((m[0]*b11-m[2]*b08+m[3]*b07)*id);
  out.m[6]=(float)((m[14]*b02-m[12]*b05-m[15]*b01)*id); out.m[7]=(float)((m[8]*b05-m[10]*b02+m[11]*b01)*id);
  out.m[8]=(float)((m[4]*b10-m[5]*b08+m[7]*b06)*id); out.m[9]=(float)((m[1]*b08-m[0]*b10-m[3]*b06)*id);
  out.m[10]=(float)((m[12]*b04-m[13]*b02+m[15]*b00)*id); out.m[11]=(float)((m[9]*b02-m[8]*b04-m[11]*b00)*id);
  out.m[12]=(float)((m[5]*b07-m[4]*b09-m[6]*b06)*id); out.m[13]=(float)((m[0]*b09-m[1]*b07+m[2]*b06)*id);
  out.m[14]=(float)((m[13]*b01-m[12]*b03-m[14]*b00)*id); out.m[15]=(float)((m[8]*b03-m[9]*b01+m[10]*b00)*id);
  return out;
}

Vec3f unprojectScreenToPlaneZ(int mx, int my, int winW, int winH, const Mat4& invVP, Vec3f camEye, float planeZ) {
  float nx = (2.0f * mx) / std::max(1, winW) - 1.0f;
  float ny = 1.0f - (2.0f * my) / std::max(1, winH);
  const float* m = invVP.m;
  float x = m[0]*nx + m[4]*ny + m[8] + m[12], y = m[1]*nx + m[5]*ny + m[9] + m[13];
  float z = m[2]*nx + m[6]*ny + m[10] + m[14], w = m[3]*nx + m[7]*ny + m[11] + m[15];
  float iw = (std::abs(w) > 1e-6f) ? (1.0f / w) : 1.0f;
  float dx = x*iw - camEye.x, dy = y*iw - camEye.y, dz = z*iw - camEye.z;
  float len = std::max(1e-5f, std::sqrt(dx*dx + dy*dy + dz*dz));
  dx /= len; dy /= len; dz /= len;
  float t = 750.0f;
  if (std::abs(dz) > 0.035f) {
    float tp = (planeZ - camEye.z) / dz;
    if (tp > 15.0f && tp < 3600.0f) t = tp;
  }
  return {std::clamp(camEye.x + dx*t, -620.f, 620.f), std::clamp(camEye.y + dy*t, -620.f, 620.f), planeZ};
}

GLuint compileGl(const WinGl46& gl, GLenum type, const char* src, const char* lbl) {
  GLuint sh = gl.glCreateShader(type);
  gl.glShaderSource(sh, 1, &src, nullptr);
  gl.glCompileShader(sh);
  GLint ok = 0; gl.glGetShaderiv(sh, GL_COMPILE_STATUS_W, &ok);
  if (!ok) {
    char log[2048]{}; gl.glGetShaderInfoLog(sh, sizeof(log), nullptr, log);
    MessageBoxA(nullptr, log, lbl, MB_ICONERROR); std::exit(1);
  }
  return sh;
}
GLuint linkGl(const WinGl46& gl, const std::vector<GLuint>& shs, const char* lbl) {
  GLuint p = gl.glCreateProgram();
  for (GLuint s : shs) gl.glAttachShader(p, s);
  gl.glLinkProgram(p);
  GLint ok = 0; gl.glGetProgramiv(p, GL_LINK_STATUS_W, &ok);
  if (!ok) {
    char log[2048]{}; gl.glGetProgramInfoLog(p, sizeof(log), nullptr, log);
    MessageBoxA(nullptr, log, lbl, MB_ICONERROR); std::exit(1);
  }
  for (GLuint s : shs) gl.glDeleteShader(s);
  return p;
}

void buildSphereMesh(std::vector<float>& verts, std::vector<uint32_t>& indices, int stacks, int slices) {
  constexpr float kPi = 3.14159265359f;
  for (int i = 0; i <= stacks; ++i) {
    float phi = (static_cast<float>(i) / stacks) * kPi;
    for (int j = 0; j <= slices; ++j) {
      float th = (static_cast<float>(j) / slices) * 2.0f * kPi;
      float x = std::sin(phi)*std::cos(th), y = std::sin(phi)*std::sin(th), z = std::cos(phi);
      verts.insert(verts.end(), {x, y, z, x, y, z});
    }
  }
  for (int i = 0; i < stacks; ++i)
    for (int j = 0; j < slices; ++j) {
      uint32_t a = i*(slices+1)+j, b = a+slices+1;
      indices.insert(indices.end(), {a, b, a+1, b, b+1, a+1});
    }
}

std::string formatWithCommas(uint32_t val) {
  std::string s = std::to_string(val);
  int ins = static_cast<int>(s.length()) - 3;
  while (ins > 0) { s.insert(static_cast<size_t>(ins), ","); ins -= 3; }
  return s;
}

struct WinEvent {
  enum Type { Resize, LDown, LUp, RDown, RUp, Move, Wheel, Key } type;
  int x = 0, y = 0, delta = 0;
  WPARAM key = 0;
};

std::vector<WinEvent> gEvents;
bool gQuit = false;
bool gHandCursor = false;

LRESULT CALLBACK WndProc(HWND hwnd, UINT msg, WPARAM wp, LPARAM lp) {
  switch (msg) {
    case WM_CLOSE: case WM_DESTROY: gQuit = true; PostQuitMessage(0); return 0;
    case WM_SETCURSOR:
      if (LOWORD(lp) == HTCLIENT) {
        SetCursor(LoadCursor(nullptr, gHandCursor ? IDC_HAND : IDC_ARROW));
        return TRUE;
      }
      break;
    case WM_SIZE: gEvents.push_back({WinEvent::Resize, LOWORD(lp), HIWORD(lp), 0, 0}); return 0;
    case WM_LBUTTONDOWN: SetCapture(hwnd); gEvents.push_back({WinEvent::LDown, GET_X_LPARAM(lp), GET_Y_LPARAM(lp), 0, 0}); return 0;
    case WM_LBUTTONUP: ReleaseCapture(); gEvents.push_back({WinEvent::LUp, GET_X_LPARAM(lp), GET_Y_LPARAM(lp), 0, 0}); return 0;
    case WM_RBUTTONDOWN: SetCapture(hwnd); gEvents.push_back({WinEvent::RDown, GET_X_LPARAM(lp), GET_Y_LPARAM(lp), 0, 0}); return 0;
    case WM_RBUTTONUP: ReleaseCapture(); gEvents.push_back({WinEvent::RUp, GET_X_LPARAM(lp), GET_Y_LPARAM(lp), 0, 0}); return 0;
    case WM_MOUSEMOVE: gEvents.push_back({WinEvent::Move, GET_X_LPARAM(lp), GET_Y_LPARAM(lp), 0, 0}); return 0;
    case WM_MOUSEWHEEL: gEvents.push_back({WinEvent::Wheel, 0, 0, GET_WHEEL_DELTA_WPARAM(wp), 0}); return 0;
    case WM_KEYDOWN: gEvents.push_back({WinEvent::Key, 0, 0, 0, wp}); return 0;
  }
  return DefWindowProcA(hwnd, msg, wp, lp);
}

} // namespace

int WINAPI WinMain(HINSTANCE hInst, HINSTANCE, LPSTR, int) {
  CommonOptions options;
  for (int i = 1; i < __argc; ++i) parseCommonOption(__argc, __argv, i, options);

  int winW = 1560, winH = 920;
  WNDCLASSA wc{};
  wc.style = CS_OWNDC;
  wc.lpfnWndProc = WndProc;
  wc.hInstance = hInst;
  wc.lpszClassName = "BlackwellCosmosWinClass";
  RegisterClassA(&wc);

  RECT wr{0, 0, winW, winH};
  AdjustWindowRect(&wr, WS_OVERLAPPEDWINDOW, FALSE);
  HWND hwnd = CreateWindowExA(0, wc.lpszClassName,
                              "BLACKWELL COSMOS v2.0 — Native Windows x64 OpenGL 4.6 GPU Astrophysics Studio",
                              WS_OVERLAPPEDWINDOW | WS_VISIBLE,
                              40, 40, wr.right - wr.left, wr.bottom - wr.top,
                              nullptr, nullptr, hInst, nullptr);
  HDC hdc = GetDC(hwnd);
  PIXELFORMATDESCRIPTOR pfd{};
  pfd.nSize = sizeof(pfd); pfd.nVersion = 1;
  pfd.dwFlags = PFD_DRAW_TO_WINDOW | PFD_SUPPORT_OPENGL | PFD_DOUBLEBUFFER;
  pfd.iPixelType = PFD_TYPE_RGBA; pfd.cColorBits = 32; pfd.cDepthBits = 24;
  int pf = ChoosePixelFormat(hdc, &pfd);
  SetPixelFormat(hdc, pf, &pfd);

  HGLRC bootstrap = wglCreateContext(hdc);
  wglMakeCurrent(hdc, bootstrap);
  auto createAttribs = reinterpret_cast<HGLRC(WINAPI*)(HDC, HGLRC, const int*)>(
      wglGetProcAddress("wglCreateContextAttribsARB"));
  if (!createAttribs) {
    MessageBoxA(hwnd, "OpenGL 4.6 Core Context requires a modern GPU driver (NVIDIA/AMD/Intel).", "GPU Error", MB_ICONERROR);
    return 1;
  }
  const int attribs[] = {
      WGL_CONTEXT_MAJOR_VERSION_ARB, 4,
      WGL_CONTEXT_MINOR_VERSION_ARB, 6,
      WGL_CONTEXT_PROFILE_MASK_ARB, WGL_CONTEXT_CORE_PROFILE_BIT_ARB, 0};
  HGLRC ctx = createAttribs(hdc, nullptr, attribs);
  wglMakeCurrent(nullptr, nullptr);
  wglDeleteContext(bootstrap);
  wglMakeCurrent(hdc, ctx);

  WinGl46 gl;
  if (!gl.load()) return 1;
  bool vsyncEnabled = false;
  if (gl.wglSwapIntervalEXT) gl.wglSwapIntervalEXT(0);

  std::string gpuRenderer = reinterpret_cast<const char*>(glGetString(GL_RENDERER));

  GLuint progGridClear = linkGl(gl, {compileGl(gl, GL_COMPUTE_SHADER_W, BlackwellShaders::kGridClearCs, "Clear")}, "ClearP");
  GLuint progGridDeposit = linkGl(gl, {compileGl(gl, GL_COMPUTE_SHADER_W, BlackwellShaders::kGridDepositCs, "Dep")}, "DepP");
  GLuint progGridFluidL0 = linkGl(gl, {compileGl(gl, GL_COMPUTE_SHADER_W, BlackwellShaders::kGridFluidAndL0Cs, "Fl")}, "FlP");
  GLuint progMgRestrict = linkGl(gl, {compileGl(gl, GL_COMPUTE_SHADER_W, BlackwellShaders::kMultigridRestrictCs, "Res")}, "ResP");
  GLuint progCoarse16 = linkGl(gl, {compileGl(gl, GL_COMPUTE_SHADER_W, BlackwellShaders::kCoarseExactPoisson16Cs, "C16")}, "C16P");
  GLuint progMgProlong = linkGl(gl, {compileGl(gl, GL_COMPUTE_SHADER_W, BlackwellShaders::kMultigridProlongCs, "Pro")}, "ProP");
  GLuint progPoissonJacobi = linkGl(gl, {compileGl(gl, GL_COMPUTE_SHADER_W, BlackwellShaders::kPoissonJacobiCs, "Jac")}, "JacP");
  GLuint progCompute = linkGl(gl, {compileGl(gl, GL_COMPUTE_SHADER_W, BlackwellShaders::kParticleComputeGlsl, "Step")}, "StepP");
  GLuint progSupernova = linkGl(gl, {compileGl(gl, GL_COMPUTE_SHADER_W, BlackwellShaders::kSupernovaBlastCs, "Nova")}, "NovaP");

  GLuint progBg = linkGl(gl, {compileGl(gl, GL_VERTEX_SHADER_W, BlackwellShaders::kFullscreenVs, "FVs"),
                              compileGl(gl, GL_FRAGMENT_SHADER_W, BlackwellShaders::kSpacetimeBgFs, "BgFs")}, "BgP");
  GLuint progParticles = linkGl(gl, {compileGl(gl, GL_VERTEX_SHADER_W, BlackwellShaders::kParticleVs, "PVs"),
                                     compileGl(gl, GL_FRAGMENT_SHADER_W, BlackwellShaders::kParticleFs, "PFs")}, "PP");
  GLuint progSphere = linkGl(gl, {compileGl(gl, GL_VERTEX_SHADER_W, BlackwellShaders::kSphereVs, "SVs"),
                                  compileGl(gl, GL_FRAGMENT_SHADER_W, BlackwellShaders::kSphereFs, "SFs")}, "SP");
  GLuint progRibbon = linkGl(gl, {compileGl(gl, GL_VERTEX_SHADER_W, BlackwellShaders::kRibbonVs, "RVs"),
                                  compileGl(gl, GL_FRAGMENT_SHADER_W, BlackwellShaders::kRibbonFs, "RFs")}, "RP");
  GLuint progBloom = linkGl(gl, {compileGl(gl, GL_VERTEX_SHADER_W, BlackwellShaders::kFullscreenVs, "BVs"),
                                 compileGl(gl, GL_FRAGMENT_SHADER_W, BlackwellShaders::kBloomBlurFs, "BFs")}, "BP");
  GLuint progComposite = linkGl(gl, {compileGl(gl, GL_VERTEX_SHADER_W, BlackwellShaders::kFullscreenVs, "CVs"),
                                     compileGl(gl, GL_FRAGMENT_SHADER_W, BlackwellShaders::kCompositeFs, "CFs")}, "CP");
  GLuint progHud = linkGl(gl, {compileGl(gl, GL_VERTEX_SHADER_W, BlackwellShaders::kFullscreenVs, "HVs"),
                               compileGl(gl, GL_FRAGMENT_SHADER_W, BlackwellShaders::kHudTexFs, "HFs")}, "HP");

  auto allocSsbo = [&](size_t bytes) -> GLuint {
    GLuint id = 0; gl.glGenBuffers(1, &id);
    gl.glBindBuffer(GL_SHADER_STORAGE_BUFFER_W, id);
    gl.glBufferData(GL_SHADER_STORAGE_BUFFER_W, static_cast<GLsizeiptr>(bytes), nullptr, GL_DYNAMIC_DRAW_W);
    return id;
  };
  GLuint ssboPos = allocSsbo(kMaxGpuParticles * 16), ssboVel = allocSsbo(kMaxGpuParticles * 16);
  GLuint ssboBodies = allocSsbo(kMaxBodies * 64), ssboGridAccum = allocSsbo(static_cast<size_t>(kGridVoxels) * 16);
  GLuint ssboGridFluid = allocSsbo(static_cast<size_t>(kGridVoxels) * 16), ssboRhoPyr = allocSsbo(static_cast<size_t>(kRhoPyramidFloats) * 4);
  GLuint ssboPhiA = allocSsbo(static_cast<size_t>(kGridVoxels) * 4), ssboPhiB = allocSsbo(static_cast<size_t>(kGridVoxels) * 4);
  gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_W, 0, ssboPos);
  gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_W, 1, ssboVel);
  gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_W, 2, ssboBodies);
  gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_W, 3, ssboGridAccum);
  gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_W, 4, ssboGridFluid);
  gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_W, 5, ssboRhoPyr);
  gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_W, 6, ssboPhiA);
  gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_W, 7, ssboPhiB);

  GLuint emptyVao = 0; gl.glGenVertexArrays(1, &emptyVao);
  std::vector<float> sphereVerts; std::vector<uint32_t> sphereIdx;
  buildSphereMesh(sphereVerts, sphereIdx, 24, 36);
  GLuint sphereVao = 0, sphereVbo = 0, sphereEbo = 0;
  gl.glGenVertexArrays(1, &sphereVao); gl.glBindVertexArray(sphereVao);
  gl.glGenBuffers(1, &sphereVbo); gl.glBindBuffer(GL_ARRAY_BUFFER_W, sphereVbo);
  gl.glBufferData(GL_ARRAY_BUFFER_W, sphereVerts.size()*4, sphereVerts.data(), GL_STATIC_DRAW_W);
  gl.glGenBuffers(1, &sphereEbo); gl.glBindBuffer(GL_ELEMENT_ARRAY_BUFFER_W, sphereEbo);
  gl.glBufferData(GL_ELEMENT_ARRAY_BUFFER_W, sphereIdx.size()*4, sphereIdx.data(), GL_STATIC_DRAW_W);
  gl.glEnableVertexAttribArray(0); gl.glVertexAttribPointer(0, 3, GL_FLOAT, GL_FALSE, 24, nullptr);
  gl.glEnableVertexAttribArray(1); gl.glVertexAttribPointer(1, 3, GL_FLOAT, GL_FALSE, 24, reinterpret_cast<void*>(12));

  GLuint ribbonVao = 0, ribbonVbo = 0;
  gl.glGenVertexArrays(1, &ribbonVao); gl.glBindVertexArray(ribbonVao);
  gl.glGenBuffers(1, &ribbonVbo); gl.glBindBuffer(GL_ARRAY_BUFFER_W, ribbonVbo);
  gl.glBufferData(GL_ARRAY_BUFFER_W, kMaxRibbons * 48, nullptr, GL_DYNAMIC_DRAW_W);
  for (GLuint loc = 0; loc < 3; ++loc) {
    gl.glEnableVertexAttribArray(loc);
    gl.glVertexAttribPointer(loc, 4, GL_FLOAT, GL_FALSE, 48, reinterpret_cast<void*>(static_cast<uintptr_t>(loc * 16)));
    gl.glVertexAttribDivisor(loc, 1);
  }

  BitmapHudBuffer hud(winW, winH);
  GLuint hudTex = 0; glGenTextures(1, &hudTex);
  glBindTexture(GL_TEXTURE_2D, hudTex);
  glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, hud.width, hud.height, 0, GL_RGBA, GL_UNSIGNED_BYTE, hud.rgba.data());
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
  glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);

  GLuint hdrFbo = 0, hdrColorTex = 0, hdrDepthRbo = 0, bloomFboA = 0, bloomTexA = 0, bloomFboB = 0, bloomTexB = 0;
  int fboW = 0, fboH = 0;
  bool uiDirty = true;

  auto ensureFbos = [&](int w, int h) {
    w = std::max(64, w); h = std::max(64, h);
    if (w == fboW && h == fboH && hdrFbo != 0) return;
    if (hdrFbo) {
      gl.glDeleteFramebuffers(1, &hdrFbo); glDeleteTextures(1, &hdrColorTex); gl.glDeleteRenderbuffers(1, &hdrDepthRbo);
      gl.glDeleteFramebuffers(1, &bloomFboA); glDeleteTextures(1, &bloomTexA);
      gl.glDeleteFramebuffers(1, &bloomFboB); glDeleteTextures(1, &bloomTexB);
    }
    fboW = w; fboH = h;
    hud.resize(fboW, fboH);
    glBindTexture(GL_TEXTURE_2D, hudTex);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, hud.width, hud.height, 0, GL_RGBA, GL_UNSIGNED_BYTE, hud.rgba.data());
    uiDirty = true;
    int bw = std::max(32, fboW / 2), bh = std::max(32, fboH / 2);
    auto mkHdr = [&](GLuint& tex, int tw, int th) {
      glGenTextures(1, &tex); glBindTexture(GL_TEXTURE_2D, tex);
      glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA16F_W, tw, th, 0, GL_RGBA, GL_FLOAT, nullptr);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_CLAMP_TO_EDGE_W);
      glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_CLAMP_TO_EDGE_W);
    };
    mkHdr(hdrColorTex, fboW, fboH);
    gl.glGenRenderbuffers(1, &hdrDepthRbo); gl.glBindRenderbuffer(GL_RENDERBUFFER_W, hdrDepthRbo);
    gl.glRenderbufferStorage(GL_RENDERBUFFER_W, GL_DEPTH_COMPONENT24_W, fboW, fboH);
    gl.glGenFramebuffers(1, &hdrFbo); gl.glBindFramebuffer(GL_FRAMEBUFFER_W, hdrFbo);
    gl.glFramebufferTexture2D(GL_FRAMEBUFFER_W, GL_COLOR_ATTACHMENT0_W, GL_TEXTURE_2D, hdrColorTex, 0);
    gl.glFramebufferRenderbuffer(GL_FRAMEBUFFER_W, GL_DEPTH_ATTACHMENT_W, GL_RENDERBUFFER_W, hdrDepthRbo);
    mkHdr(bloomTexA, bw, bh); gl.glGenFramebuffers(1, &bloomFboA); gl.glBindFramebuffer(GL_FRAMEBUFFER_W, bloomFboA);
    gl.glFramebufferTexture2D(GL_FRAMEBUFFER_W, GL_COLOR_ATTACHMENT0_W, GL_TEXTURE_2D, bloomTexA, 0);
    mkHdr(bloomTexB, bw, bh); gl.glGenFramebuffers(1, &bloomFboB); gl.glBindFramebuffer(GL_FRAMEBUFFER_W, bloomFboB);
    gl.glFramebufferTexture2D(GL_FRAMEBUFFER_W, GL_COLOR_ATTACHMENT0_W, GL_TEXTURE_2D, bloomTexB, 0);
    gl.glBindFramebuffer(GL_FRAMEBUFFER_W, 0);
  };

  PortableSynthesizer synth;
  synth.start();

  std::vector<BlackwellPreset> presets = buildBlackwellPresets();
  if (!options.importArg.empty()) {
    BlackwellPreset imported;
    std::string error;
    if (importHarmonicesUniverse(options.importArg, imported, &error)) presets.insert(presets.begin(), imported);
    else MessageBoxA(hwnd, ("--import failed: " + error + ". Starting with the built-in worlds.").c_str(), "Import", MB_ICONWARNING);
  }
  int presetIdx = std::clamp(options.presetOneBased - 1, 0, static_cast<int>(presets.size()) - 1);
  uint32_t activeParticles = options.particles;
  std::vector<MassiveBody> bodies;
  std::vector<SupernovaRing> blastRings;
  static const float kPalette[6][3] = {
      {1.00f,0.72f,0.18f},{0.32f,0.88f,0.62f},{0.42f,0.68f,1.00f},
      {0.98f,0.36f,0.44f},{0.82f,0.48f,1.00f},{1.00f,0.86f,0.42f},
  };

  auto seedParticlesForPreset = [&](const BlackwellPreset& p) {
    bodies = p.bodies; blastRings.clear();
    std::vector<float> initPos(kMaxGpuParticles * 4), initVel(kMaxGpuParticles * 4);
    std::mt19937 rng(20261224 + presetIdx * 97);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::normal_distribution<float> gauss(0.0f, 1.0f);
    if (p.dualGalaxyCollision && bodies.size() >= 2) {
      for (uint32_t i = 0; i < kMaxGpuParticles; ++i) {
        bool galB = (i >= kMaxGpuParticles / 2);
        const auto& core = bodies[galB ? 1 : 0];
        float tx = galB ? -0.34f : 0.42f, ty = galB ? 0.38f : -0.22f;
        float cx = std::cos(tx), sx = std::sin(tx), cy = std::cos(ty), sy = std::sin(ty);
        float r = p.diskInnerR + std::pow(u01(rng), 0.78f) * (p.diskOuterR - p.diskInnerR);
        float ang = std::log(std::max(10.f, r)/28.f)*2.55f + ((i&1)?3.14159265f:0.f) + gauss(rng)*(0.28f+0.38f*(r/p.diskOuterR));
        float lz = gauss(rng)*(p.diskThickness*(0.25f+0.65f*(r/p.diskOuterR)));
        float lx = r*std::cos(ang), ly = r*std::sin(ang);
        float vc = std::sqrt(((float)core.mass + 3200.f*(r/p.diskOuterR)) / std::max(18.f, r));
        float lvx = -std::sin(ang)*vc, lvy = std::cos(ang)*vc;
        auto rot3 = [&](float x, float y, float z, float& ox, float& oy, float& oz) {
          float y1 = y*cx - z*sx, z1 = y*sx + z*cx; ox = x*cy + z1*sy; oy = y1; oz = -x*sy + z1*cy;
        };
        float wx, wy, wz, wvx, wvy, wvz;
        rot3(lx, ly, lz, wx, wy, wz); rot3(lvx, lvy, 0.f, wvx, wvy, wvz);
        initPos[i*4+0]=(float)core.px+wx; initPos[i*4+1]=(float)core.py+wy; initPos[i*4+2]=(float)core.pz+wz; initPos[i*4+3]=galB?-1.f:1.f;
        initVel[i*4+0]=(float)core.vx+wvx; initVel[i*4+1]=(float)core.vy+wvy; initVel[i*4+2]=(float)core.vz+wvz; initVel[i*4+3]=0.35f+0.30f*(1.f-r/p.diskOuterR);
      }
    } else {
      double hubM = 0, hx = 0, hy = 0, hz = 0;
      for (const auto& b : bodies) if (b.kind == 0 || bodies.size() <= 3) { hubM += b.mass; hx += b.mass*b.px; hy += b.mass*b.py; hz += b.mass*b.pz; }
      if (hubM <= 0) hubM = 20000; else { hx /= hubM; hy /= hubM; hz /= hubM; }
      for (uint32_t i = 0; i < kMaxGpuParticles; ++i) {
        float r = p.diskInnerR + std::pow(u01(rng), 0.82f) * (p.diskOuterR - p.diskInnerR);
        float ang = u01(rng) * 6.2831853f, tilt = 0.12f * std::sin(ang + r * 0.008f);
        float z = gauss(rng) * (p.diskThickness * (0.25f + 0.75f * (r / p.diskOuterR))) + r * tilt;
        float dir = (p.counterRotateOuterDisk && r > 200.f) ? -1.f : 1.f;
        float spd = std::sqrt(((float)hubM + 2200.f*(r/p.diskOuterR)) / std::max(20.f, r));
        initPos[i*4+0]=(float)hx+r*std::cos(ang); initPos[i*4+1]=(float)hy+r*std::sin(ang); initPos[i*4+2]=(float)hz+z; initPos[i*4+3]=dir;
        initVel[i*4+0]=-std::sin(ang)*spd*dir; initVel[i*4+1]=std::cos(ang)*spd*dir; initVel[i*4+2]=std::cos(ang)*spd*tilt*0.35f; initVel[i*4+3]=std::clamp(spd*0.025f,0.2f,0.95f);
      }
      for (int s = 0; s < 45; ++s) {
        stepYoshida4_3D(bodies, 0.025, 1.0, p.softening);
        for (auto& b : bodies) b.trail.push_back({(float)b.px, (float)b.py, (float)b.pz});
      }
    }
    gl.glBindBuffer(GL_SHADER_STORAGE_BUFFER_W, ssboPos); gl.glBufferSubData(GL_SHADER_STORAGE_BUFFER_W, 0, initPos.size()*4, initPos.data());
    gl.glBindBuffer(GL_SHADER_STORAGE_BUFFER_W, ssboVel); gl.glBufferSubData(GL_SHADER_STORAGE_BUFFER_W, 0, initVel.size()*4, initVel.data());
  };

  seedParticlesForPreset(presets[presetIdx]);

  float camYaw = -0.52f, simSpeedMul = 1.0f;
  float camPitch = presets[presetIdx].kerrShowcase ? 0.20f : 0.44f;
  float camDist = presets[presetIdx].dualGalaxyCollision ? 740.0f : 610.0f;
  bool autoSpin = true, paused = false, showGrid = true, showBloom = true, showHud = true;
  bool enableSelfGravity = true, enableSphShocks = true;
  int kerrMode = 2, hoverBtnId = -1, pressedBtnId = -1, rogueCounter = 1, lastMX = 0, lastMY = 0;
  enum class SandboxTool : int { OrbitCam = 0, SlingBlackHole = 1, SlingPulsar = 2, ClickSupernova = 3 };
  SandboxTool activeTool = SandboxTool::OrbitCam, aimingWeapon = SandboxTool::SlingBlackHole;
  bool draggingCamera = false, aimingSlingshot = false;
  Vec3f slingSpawn3D{}, slingTarget3D{}, hubPos{}, camEye{0, -610, 200};
  Mat4 invViewProj = mat4Identity();

  enum UiActionId : int {
    BTN_TOGGLE_HUD = 1, BTN_PLAY_PAUSE = 2, BTN_SPEED_05 = 3, BTN_SPEED_10 = 4, BTN_SPEED_20 = 5, BTN_SPEED_40 = 6,
    BTN_PART_131K = 10, BTN_PART_262K = 11, BTN_PART_524K = 12, BTN_PART_1M = 13,
    BTN_AUTO_ORBIT = 20, BTN_ZOOM_IN = 21, BTN_ZOOM_OUT = 22, BTN_SPACETIME = 23,
    BTN_BLOOM = 24, BTN_AUDIO = 25, BTN_VSYNC = 26, BTN_RESEED = 30, BTN_RECENTER = 31, BTN_QUIT = 32,
    BTN_SELF_GRAV = 40, BTN_SPH_SHOCK = 41, BTN_KERR_MODE = 42,
    BTN_TOOL_ORBIT = 50, BTN_TOOL_BH = 51, BTN_TOOL_PULSAR = 52, BTN_TOOL_NOVA = 53,
    BTN_FIRE_RANDOM_BH = 54, BTN_BOOM_NOVA = 55, BTN_CLEAR_ROGUES = 56, BTN_PRESET_BASE = 100
  };

  auto detonateSupernovaAt = [&](Vec3f bp, bool spawnRemnant) {
    blastRings.push_back(SupernovaRing{bp});
    synth.triggerSupernovaBoom(std::clamp((bp.x - hubPos.x) / 320.f, -0.75f, 0.75f));
    if (spawnRemnant && bodies.size() < kMaxBodies - 1) {
      MassiveBody rem{"Remnant Pulsar #" + std::to_string(rogueCounter++), 0, 2600.0, 5.8f, bp.x, bp.y, bp.z, 0, 0, 4.0, 2, 12};
      rem.isPulsar = true; rem.isRogue = true; rem.pulseGlow = 2.0f; bodies.push_back(rem);
    }
  };

  auto launchRogueObject = [&](Vec3f sp, Vec3f lv, bool bh) {
    if (bodies.size() >= kMaxBodies - 1)
      for (auto it = bodies.begin(); it != bodies.end(); ++it) if (it->isRogue) { bodies.erase(it); break; }
    MassiveBody rb{(bh ? "Rogue Kerr BH #" : "Rogue Magnetar #") + std::to_string(rogueCounter++),
                   0, bh ? 12500.0 : 5400.0, bh ? 14.5f : 6.4f, sp.x, sp.y, sp.z, lv.x, lv.y, lv.z, bh ? 0 : 2, bh ? -12 : 9};
    rb.isBlackHole = bh; rb.isPulsar = !bh; rb.isRogue = true; rb.kerrSpin = 0.94f; rb.pulseGlow = 1.8f;
    bodies.push_back(rb);
    synth.triggerGravitationalChirp(std::clamp((sp.x - hubPos.x) / 320.f, -0.75f, 0.75f), bh);
    uiDirty = true;
  };

  auto triggerUiAction = [&](int id) {
    if (id >= BTN_PRESET_BASE && id < BTN_PRESET_BASE + static_cast<int>(presets.size())) {
      presetIdx = id - BTN_PRESET_BASE;
      seedParticlesForPreset(presets[presetIdx]);
      camPitch = presets[presetIdx].kerrShowcase ? 0.20f : 0.44f;
      camDist = presets[presetIdx].dualGalaxyCollision ? 740.f : 610.f;
      uiDirty = true; return;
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
      case BTN_ZOOM_IN: camDist = std::max(115.f, camDist * 0.80f); break;
      case BTN_ZOOM_OUT: camDist = std::min(2800.f, camDist * 1.25f); break;
      case BTN_SPACETIME: showGrid = !showGrid; break;
      case BTN_BLOOM: showBloom = !showBloom; break;
      case BTN_AUDIO: synth.toggleMute(); break;
      case BTN_VSYNC: vsyncEnabled = !vsyncEnabled; if (gl.wglSwapIntervalEXT) gl.wglSwapIntervalEXT(vsyncEnabled ? 1 : 0); break;
      case BTN_SELF_GRAV: enableSelfGravity = !enableSelfGravity; break;
      case BTN_SPH_SHOCK: enableSphShocks = !enableSphShocks; break;
      case BTN_KERR_MODE: kerrMode = (kerrMode + 1) % 3; break;
      case BTN_TOOL_ORBIT: activeTool = SandboxTool::OrbitCam; break;
      case BTN_TOOL_BH: activeTool = SandboxTool::SlingBlackHole; break;
      case BTN_TOOL_PULSAR: activeTool = SandboxTool::SlingPulsar; break;
      case BTN_TOOL_NOVA: activeTool = SandboxTool::ClickSupernova; break;
      case BTN_FIRE_RANDOM_BH: {
        float a = rogueCounter * 2.15f;
        Vec3f sp{hubPos.x + std::cos(a)*370.f, hubPos.y + std::sin(a)*370.f, hubPos.z + 22.f};
        Vec3f tg{hubPos.x - std::sin(a)*75.f, hubPos.y + std::cos(a)*75.f, hubPos.z};
        launchRogueObject(sp, {(tg.x-sp.x)*0.14f, (tg.y-sp.y)*0.14f, -3.5f}, true);
        paused = false; break;
      }
      case BTN_BOOM_NOVA: {
        float a = rogueCounter++ * 1.85f;
        detonateSupernovaAt({hubPos.x + std::cos(a)*165.f, hubPos.y + std::sin(a)*165.f, hubPos.z}, true);
        paused = false; break;
      }
      case BTN_CLEAR_ROGUES:
        bodies.erase(std::remove_if(bodies.begin(), bodies.end(), [](const MassiveBody& b){ return b.isRogue; }), bodies.end());
        blastRings.clear(); break;
      case BTN_RESEED: seedParticlesForPreset(presets[presetIdx]); break;
      case BTN_RECENTER: camYaw = -0.52f; camPitch = presets[presetIdx].kerrShowcase ? 0.20f : 0.44f; camDist = presets[presetIdx].dualGalaxyCollision ? 740.f : 610.f; autoSpin = true; break;
      case BTN_QUIT: gQuit = true; break;
    }
    uiDirty = true;
  };

  std::vector<float> bodyUpload(kMaxBodies * 16, 0.f), ribbonData(kMaxRibbons * 12, 0.f);
  auto tPrev = std::chrono::steady_clock::now(), tFpsStart = tPrev;
  int fpsFrames = 0, renderedFrames = 0;
  float displayFps = 120.f, displayMs = 8.3f;
  double simTime = 0.0;

  while (!gQuit) {
    MSG msg;
    while (PeekMessageA(&msg, nullptr, 0, 0, PM_REMOVE)) {
      if (msg.message == WM_QUIT) gQuit = true;
      TranslateMessage(&msg);
      DispatchMessageA(&msg);
    }
    for (const auto& ev : gEvents) {
      if (ev.type == WinEvent::Resize) { winW = std::max(320, ev.x); winH = std::max(240, ev.y); }
      else if (ev.type == WinEvent::LDown) {
        int hit = hud.hitTest(ev.x, ev.y);
        if (hit >= 0) { pressedBtnId = hit; draggingCamera = false; aimingSlingshot = false; uiDirty = true; }
        else if (activeTool == SandboxTool::ClickSupernova) { detonateSupernovaAt(unprojectScreenToPlaneZ(ev.x, ev.y, fboW, fboH, invViewProj, camEye, hubPos.z), true); paused = false; }
        else if (activeTool == SandboxTool::SlingBlackHole || activeTool == SandboxTool::SlingPulsar) {
          aimingSlingshot = true; aimingWeapon = activeTool;
          slingSpawn3D = slingTarget3D = unprojectScreenToPlaneZ(ev.x, ev.y, fboW, fboH, invViewProj, camEye, hubPos.z);
        } else { draggingCamera = true; lastMX = ev.x; lastMY = ev.y; if (autoSpin) { autoSpin = false; uiDirty = true; } }
      } else if (ev.type == WinEvent::RDown) {
        if (activeTool == SandboxTool::OrbitCam) {
          aimingSlingshot = true; aimingWeapon = SandboxTool::SlingBlackHole;
          slingSpawn3D = slingTarget3D = unprojectScreenToPlaneZ(ev.x, ev.y, fboW, fboH, invViewProj, camEye, hubPos.z);
        } else { draggingCamera = true; lastMX = ev.x; lastMY = ev.y; if (autoSpin) { autoSpin = false; uiDirty = true; } }
      } else if (ev.type == WinEvent::LUp || ev.type == WinEvent::RUp) {
        if (ev.type == WinEvent::LUp && pressedBtnId >= 0) {
          int fire = (hud.hitTest(ev.x, ev.y) == pressedBtnId) ? pressedBtnId : -1;
          pressedBtnId = -1; uiDirty = true;
          if (fire >= 0) triggerUiAction(fire);
        }
        if (aimingSlingshot) {
          aimingSlingshot = false;
          Vec3f dv{(slingTarget3D.x - slingSpawn3D.x)*0.24f, (slingTarget3D.y - slingSpawn3D.y)*0.24f, 0.f};
          if (std::hypot(dv.x, dv.y) < 4.f) {
            float rx = hubPos.x - slingSpawn3D.x, ry = hubPos.y - slingSpawn3D.y, rl = std::max(10.f, std::hypot(rx, ry));
            dv.x = (rx/rl)*28.f - (ry/rl)*18.f; dv.y = (ry/rl)*28.f + (rx/rl)*18.f;
          }
          launchRogueObject(slingSpawn3D, dv, aimingWeapon == SandboxTool::SlingBlackHole);
          paused = false;
        }
        draggingCamera = false;
      } else if (ev.type == WinEvent::Move) {
        if (draggingCamera) {
          camYaw -= (ev.x - lastMX) * 0.0065f;
          camPitch = std::clamp(camPitch + (ev.y - lastMY) * 0.0055f, -1.30f, 1.45f);
          lastMX = ev.x; lastMY = ev.y;
        } else if (aimingSlingshot) {
          slingTarget3D = unprojectScreenToPlaneZ(ev.x, ev.y, fboW, fboH, invViewProj, camEye, hubPos.z);
        } else {
          int nh = hud.hitTest(ev.x, ev.y);
          if (nh != hoverBtnId) { hoverBtnId = nh; gHandCursor = (nh >= 0); uiDirty = true; }
        }
      } else if (ev.type == WinEvent::Wheel) {
        camDist = std::clamp(camDist * (ev.delta > 0 ? 0.89f : 1.12f), 115.f, 2800.f);
      } else if (ev.type == WinEvent::Key) {
        if (ev.key == VK_ESCAPE || ev.key == 'Q') gQuit = true;
        else if (ev.key == VK_SPACE) { paused = !paused; uiDirty = true; }
      }
    }
    gEvents.clear();

    ensureFbos(winW, winH);
    auto tNow = std::chrono::steady_clock::now();
    float rawDt = std::clamp(std::chrono::duration<float>(tNow - tPrev).count(), 0.0005f, 0.033f);
    tPrev = tNow;
    const BlackwellPreset& curPreset = presets[presetIdx];
    float physDt = static_cast<float>(rawDt * 6.0 * curPreset.timeScale * simSpeedMul);

    if (!paused) {
      if (autoSpin) camYaw += rawDt * 0.11f;
      simTime += physDt;
      for (int s = 0; s < 8; ++s) {
        stepYoshida4_3D(bodies, physDt / 8.0, 1.0, curPreset.softening);
        if (curPreset.dualGalaxyCollision) applyCoreDynamicalFriction(bodies, physDt / 8.0);
      }
      Vec3f mergedPos;
      while (mergeOneBlackHolePair(bodies, curPreset.dualGalaxyCollision, mergedPos)) {
        detonateSupernovaAt(mergedPos, false);
        uiDirty = true;
      }
      updateOrbitChimes(bodies, simTime, rawDt,
                        [&](float hz, float pan, float velocity) { synth.triggerPluck(hz, pan, velocity); });
      for (auto& b : bodies) { b.trail.push_back({(float)b.px, (float)b.py, (float)b.pz}); if (b.trail.size() > 200) b.trail.pop_front(); }
    }

    int bCount = std::min<int>(static_cast<int>(bodies.size()), kMaxBodies);
    hubPos = {0,0,0}; double totM = 0;
    for (int i = 0; i < bCount; ++i) {
      const auto& b = bodies[i];
      if (!b.isRogue) { totM += b.mass; hubPos.x += (float)(b.mass*b.px); hubPos.y += (float)(b.mass*b.py); hubPos.z += (float)(b.mass*b.pz); }
      const float* col = kPalette[b.colorIndex % 6];
      float bt = b.isBlackHole ? 1.f : (b.isPulsar ? 2.f : (b.kind == 0 ? 0.f : 3.f));
      size_t base = static_cast<size_t>(i)*16;
      bodyUpload[base+0]=(float)b.px; bodyUpload[base+1]=(float)b.py; bodyUpload[base+2]=(float)b.pz; bodyUpload[base+3]=(float)b.mass;
      bodyUpload[base+4]=col[0]*(1+b.pulseGlow*0.8f); bodyUpload[base+5]=col[1]*(1+b.pulseGlow*0.8f);
      bodyUpload[base+6]=col[2]*(1+b.pulseGlow*0.8f); bodyUpload[base+7]=b.radius;
      bodyUpload[base+8]=(float)b.vx; bodyUpload[base+9]=(float)b.vy; bodyUpload[base+10]=(float)b.vz; bodyUpload[base+11]=bt;
      bodyUpload[base+12]=b.spinAxis.x; bodyUpload[base+13]=b.spinAxis.y; bodyUpload[base+14]=b.spinAxis.z; bodyUpload[base+15]=b.kerrSpin;
    }
    if (totM > 0) { hubPos.x /= (float)totM; hubPos.y /= (float)totM; hubPos.z /= (float)totM; }
    gl.glBindBuffer(GL_SHADER_STORAGE_BUFFER_W, ssboBodies);
    gl.glBufferSubData(GL_SHADER_STORAGE_BUFFER_W, 0, bCount * 64, bodyUpload.data());

    constexpr float kDomainSize = 1280.f, kCellSize = kDomainSize / kGridDim, kInvCellSize = 1.f / kCellSize;
    Vec3f gridOrigin{hubPos.x - 640.f, hubPos.y - 640.f, hubPos.z - 640.f};

    if (!paused) {
      if (enableSelfGravity || enableSphShocks) {
        int totalInts = kGridVoxels * 4;
        gl.glUseProgram(progGridClear);
        gl.glUniform1i(gl.glGetUniformLocation(progGridClear, "uTotalInts"), totalInts);
        gl.glDispatchCompute((totalInts + 255) / 256, 1, 1);
        gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT_W);

        gl.glUseProgram(progGridDeposit);
        gl.glUniform1i(gl.glGetUniformLocation(progGridDeposit, "uParticleCount"), (int)activeParticles);
        gl.glUniform3f(gl.glGetUniformLocation(progGridDeposit, "uGridOrigin"), gridOrigin.x, gridOrigin.y, gridOrigin.z);
        gl.glUniform1f(gl.glGetUniformLocation(progGridDeposit, "uInvCellSize"), kInvCellSize);
        gl.glDispatchCompute((activeParticles + 255) / 256, 1, 1);
        gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT_W);

        gl.glUseProgram(progGridFluidL0);
        gl.glUniform1f(gl.glGetUniformLocation(progGridFluidL0, "uParticleMass"), (6800.f * curPreset.selfGravityStrength) / std::max<uint32_t>(32768, activeParticles));
        gl.glUniform1f(gl.glGetUniformLocation(progGridFluidL0, "uPressureScale"), curPreset.sphPressureStrength);
        gl.glUniform1f(gl.glGetUniformLocation(progGridFluidL0, "uExpectedCellCount"), std::max(4.f, activeParticles / 14000.f));
        gl.glDispatchCompute((kGridVoxels + 255) / 256, 1, 1);
        gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT_W);
      }
      if (enableSelfGravity) {
        gl.glUseProgram(progMgRestrict);
        auto resL = [&](int d, int sO, int dO) {
          gl.glUniform1i(gl.glGetUniformLocation(progMgRestrict, "uDstDim"), d);
          gl.glUniform1i(gl.glGetUniformLocation(progMgRestrict, "uSrcOffset"), sO);
          gl.glUniform1i(gl.glGetUniformLocation(progMgRestrict, "uDstOffset"), dO);
          gl.glDispatchCompute((d*d*d + 255) / 256, 1, 1);
          gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT_W);
        };
        resL(64, kOff128, kOff64); resL(32, kOff64, kOff32); resL(16, kOff32, kOff16);

        gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_W, 6, ssboPhiA);
        gl.glUseProgram(progCoarse16);
        gl.glUniform1i(gl.glGetUniformLocation(progCoarse16, "uRhoOffset16"), kOff16);
        gl.glUniform1f(gl.glGetUniformLocation(progCoarse16, "uCoarseCellSize"), kDomainSize / 16.f);
        gl.glDispatchCompute(4096 / 256, 1, 1);
        gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT_W);

        auto solveF = [&](int fd, int rO) {
          GLuint gr = static_cast<GLuint>((fd*fd*fd + 255) / 256);
          gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_W, 6, ssboPhiA);
          gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_W, 7, ssboPhiB);
          gl.glUseProgram(progMgProlong);
          gl.glUniform1i(gl.glGetUniformLocation(progMgProlong, "uFineDim"), fd);
          gl.glDispatchCompute(gr, 1, 1);
          gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT_W);

          gl.glUseProgram(progPoissonJacobi);
          gl.glUniform1i(gl.glGetUniformLocation(progPoissonJacobi, "uDim"), fd);
          gl.glUniform1i(gl.glGetUniformLocation(progPoissonJacobi, "uRhoOffset"), rO);
          gl.glUniform1f(gl.glGetUniformLocation(progPoissonJacobi, "uCellSize"), kDomainSize / fd);
          for (int it = 0; it < poissonSweeps(fd); ++it) {
            bool ev = (it % 2 == 0);
            gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_W, 6, ev ? ssboPhiB : ssboPhiA);
            gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_W, 7, ev ? ssboPhiA : ssboPhiB);
            gl.glDispatchCompute(gr, 1, 1);
            gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT_W);
          }
        };
        solveF(32, kOff32); solveF(64, kOff64); solveF(128, kOff128);
        gl.glBindBufferBase(GL_SHADER_STORAGE_BUFFER_W, 6, ssboPhiA);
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
        gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT_W);
      }
      blastRings.erase(std::remove_if(blastRings.begin(), blastRings.end(),
                                      [](const SupernovaRing& r) { return r.finished(); }),
                       blastRings.end());

      gl.glUseProgram(progCompute);
      gl.glUniform1i(gl.glGetUniformLocation(progCompute, "uParticleCount"), (int)activeParticles);
      gl.glUniform1i(gl.glGetUniformLocation(progCompute, "uBodyCount"), bCount);
      gl.glUniform1f(gl.glGetUniformLocation(progCompute, "uDt"), physDt);
      gl.glUniform1f(gl.glGetUniformLocation(progCompute, "uSoftening2"), (float)(curPreset.softening*curPreset.softening + 4.0));
      gl.glUniform3f(gl.glGetUniformLocation(progCompute, "uHubPos"), hubPos.x, hubPos.y, hubPos.z);
      gl.glUniform3f(gl.glGetUniformLocation(progCompute, "uGridOrigin"), gridOrigin.x, gridOrigin.y, gridOrigin.z);
      gl.glUniform1f(gl.glGetUniformLocation(progCompute, "uCellSize"), kCellSize);
      gl.glUniform1f(gl.glGetUniformLocation(progCompute, "uInvCellSize"), kInvCellSize);
      gl.glUniform1i(gl.glGetUniformLocation(progCompute, "uEnableSelfGrav"), enableSelfGravity ? 1 : 0);
      gl.glUniform1i(gl.glGetUniformLocation(progCompute, "uEnableSphShocks"), enableSphShocks ? 1 : 0);
      gl.glUniform1f(gl.glGetUniformLocation(progCompute, "uTime"), (float)simTime);
      gl.glDispatchCompute((activeParticles + 255) / 256, 1, 1);
      gl.glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT_W | GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT_W);
    }

    float cp = std::cos(camPitch), sp = std::sin(camPitch), cy = std::cos(camYaw), sy = std::sin(camYaw);
    camEye = {hubPos.x + sy*cp*camDist, hubPos.y - cy*cp*camDist, hubPos.z + sp*camDist};
    Mat4 view = mat4LookAtGL(camEye, hubPos, {0,0,1});
    Mat4 proj = mat4PerspectiveGL(46.f * 3.14159265f / 180.f, (float)fboW / fboH, 4.f, 9500.f);
    Mat4 viewProj = mat4Mul(proj, view);
    invViewProj = mat4Invert(viewProj);

    uint32_t ribbonCount = 0;
    auto pushR = [&](Vec3f p0, Vec3f p1, float r, float g, float b, float a, float hw, float boost) {
      if (ribbonCount >= kMaxRibbons) return;
      size_t base = static_cast<size_t>(ribbonCount++) * 12;
      ribbonData[base+0]=p0.x; ribbonData[base+1]=p0.y; ribbonData[base+2]=p0.z; ribbonData[base+3]=hw;
      ribbonData[base+4]=p1.x; ribbonData[base+5]=p1.y; ribbonData[base+6]=p1.z; ribbonData[base+7]=boost;
      ribbonData[base+8]=r; ribbonData[base+9]=g; ribbonData[base+10]=b; ribbonData[base+11]=a;
    };
    for (int i = 0; i < bCount; ++i) {
      const auto& b = bodies[i]; const float* col = kPalette[b.colorIndex % 6];
      for (size_t k = 1; k < b.trail.size(); ++k) {
        float t = (float)k / b.trail.size();
        pushR(b.trail[k-1], b.trail[k], col[0], col[1], col[2], 0.14f + t*t*0.95f, 1.3f + t*1.8f, 1.5f);
      }
      if (b.isPulsar) {
        float sa = (float)simTime * 4.8f + i * 1.7f;
        Vec3f bd{std::cos(sa)*0.55f, std::sin(sa)*0.55f, 0.835f}, c{(float)b.px, (float)b.py, (float)b.pz};
        pushR(c, {c.x+bd.x*185.f, c.y+bd.y*185.f, c.z+bd.z*185.f}, 0.35f, 0.95f, 1.f, 0.85f, 2.8f, 2.4f);
        pushR(c, {c.x-bd.x*185.f, c.y-bd.y*185.f, c.z-bd.z*185.f}, 0.35f, 0.95f, 1.f, 0.85f, 2.8f, 2.4f);
      }
    }
    if (ribbonCount > 0) {
      gl.glBindBuffer(GL_ARRAY_BUFFER_W, ribbonVbo);
      gl.glBufferSubData(GL_ARRAY_BUFFER_W, 0, ribbonCount * 48, ribbonData.data());
    }

    gl.glBindFramebuffer(GL_FRAMEBUFFER_W, hdrFbo);
    glViewport(0, 0, fboW, fboH);
    glDepthMask(GL_TRUE);
    glClearColor(0.003f, 0.005f, 0.015f, 1.f);
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT);

    glDisable(GL_DEPTH_TEST); glDisable(GL_BLEND);
    gl.glUseProgram(progBg);
    gl.glUniformMatrix4fv(gl.glGetUniformLocation(progBg, "uInvViewProj"), 1, GL_FALSE, invViewProj.m);
    gl.glUniform3f(gl.glGetUniformLocation(progBg, "uCamEye"), camEye.x, camEye.y, camEye.z);
    gl.glUniform3f(gl.glGetUniformLocation(progBg, "uHubPos"), hubPos.x, hubPos.y, hubPos.z);
    gl.glUniform1i(gl.glGetUniformLocation(progBg, "uBodyCount"), bCount);
    gl.glUniform1f(gl.glGetUniformLocation(progBg, "uTime"), (float)simTime);
    gl.glUniform1i(gl.glGetUniformLocation(progBg, "uShowGrid"), showGrid ? 1 : 0);
    gl.glUniform1i(gl.glGetUniformLocation(progBg, "uKerrMode"), kerrMode);
    gl.glBindVertexArray(emptyVao);
    glDrawArrays(GL_TRIANGLES, 0, 3);

    glEnable(GL_DEPTH_TEST); glDepthFunc(GL_LESS); glDepthMask(GL_TRUE);
    if (bCount > 0) {
      gl.glUseProgram(progSphere);
      gl.glUniformMatrix4fv(gl.glGetUniformLocation(progSphere, "uViewProj"), 1, GL_FALSE, viewProj.m);
      gl.glUniform3f(gl.glGetUniformLocation(progSphere, "uCamEye"), camEye.x, camEye.y, camEye.z);
      gl.glUniform1i(gl.glGetUniformLocation(progSphere, "uBodyCount"), bCount);
      gl.glUniform1f(gl.glGetUniformLocation(progSphere, "uTime"), (float)simTime);
      gl.glBindVertexArray(sphereVao);
      gl.glDrawElementsInstanced(GL_TRIANGLES, (GLsizei)sphereIdx.size(), GL_UNSIGNED_INT, nullptr, bCount);
    }

    glDepthMask(GL_FALSE); glEnable(GL_BLEND); glBlendFunc(GL_ONE, GL_ONE); glEnable(GL_PROGRAM_POINT_SIZE_W);
    gl.glUseProgram(progParticles);
    gl.glUniformMatrix4fv(gl.glGetUniformLocation(progParticles, "uViewProj"), 1, GL_FALSE, viewProj.m);
    gl.glUniform3f(gl.glGetUniformLocation(progParticles, "uCamEye"), camEye.x, camEye.y, camEye.z);
    gl.glUniform1f(gl.glGetUniformLocation(progParticles, "uPointScale"), activeParticles >= 1000000 ? 760.f : 940.f);
    gl.glUniform1f(gl.glGetUniformLocation(progParticles, "uDensityGain"), std::clamp(std::sqrt(240000.f / activeParticles), 0.38f, 1.15f));
    gl.glBindVertexArray(emptyVao);
    glDrawArrays(GL_POINTS, 0, (GLsizei)activeParticles);

    if (ribbonCount > 0) {
      gl.glUseProgram(progRibbon);
      gl.glUniformMatrix4fv(gl.glGetUniformLocation(progRibbon, "uViewProj"), 1, GL_FALSE, viewProj.m);
      gl.glUniform2f(gl.glGetUniformLocation(progRibbon, "uViewport"), (float)fboW, (float)fboH);
      gl.glBindVertexArray(ribbonVao);
      gl.glDrawArraysInstanced(GL_TRIANGLES, 0, 6, (GLsizei)ribbonCount);
    }

    int bw = std::max(32, fboW / 2), bh = std::max(32, fboH / 2);
    glDisable(GL_BLEND); glDisable(GL_DEPTH_TEST); gl.glBindVertexArray(emptyVao);
    if (showBloom) {
      gl.glBindFramebuffer(GL_FRAMEBUFFER_W, bloomFboA); glViewport(0, 0, bw, bh);
      gl.glUseProgram(progBloom); gl.glActiveTexture(GL_TEXTURE0_W); glBindTexture(GL_TEXTURE_2D, hdrColorTex);
      gl.glUniform1i(gl.glGetUniformLocation(progBloom, "uTex"), 0);
      gl.glUniform2f(gl.glGetUniformLocation(progBloom, "uStep"), 1.35f / fboW, 0.f);
      gl.glUniform1i(gl.glGetUniformLocation(progBloom, "uBrightPass"), 1);
      glDrawArrays(GL_TRIANGLES, 0, 3);

      gl.glBindFramebuffer(GL_FRAMEBUFFER_W, bloomFboB); glBindTexture(GL_TEXTURE_2D, bloomTexA);
      gl.glUniform2f(gl.glGetUniformLocation(progBloom, "uStep"), 0.f, 1.35f / bh);
      gl.glUniform1i(gl.glGetUniformLocation(progBloom, "uBrightPass"), 0);
      glDrawArrays(GL_TRIANGLES, 0, 3);
    }

    gl.glBindFramebuffer(GL_FRAMEBUFFER_W, 0); glViewport(0, 0, fboW, fboH);
    gl.glUseProgram(progComposite);
    gl.glActiveTexture(GL_TEXTURE0_W); glBindTexture(GL_TEXTURE_2D, hdrColorTex);
    gl.glUniform1i(gl.glGetUniformLocation(progComposite, "uHdrTex"), 0);
    gl.glActiveTexture(GL_TEXTURE1_W); glBindTexture(GL_TEXTURE_2D, bloomTexB);
    gl.glUniform1i(gl.glGetUniformLocation(progComposite, "uBloomTex"), 1);
    gl.glUniform1f(gl.glGetUniformLocation(progComposite, "uBloomStrength"), showBloom ? 0.94f : 0.f);
    gl.glUniform1f(gl.glGetUniformLocation(progComposite, "uExposure"), 1.08f);
    glDrawArrays(GL_TRIANGLES, 0, 3);

    fpsFrames++;
    float el = std::chrono::duration<float>(tNow - tFpsStart).count();
    if (el >= 0.35f) { displayFps = fpsFrames / el; displayMs = 1000.f / std::max(1.f, displayFps); fpsFrames = 0; tFpsStart = tNow; if (showHud) uiDirty = true; }

    if (uiDirty || renderedFrames == 0) {
      uiDirty = false; hud.beginFrame();
      if (!showHud) {
        hud.addButton(BTN_TOGGLE_HUD, 14, 14, 196, 34, "SHOW CONTROLS", UiBtnStyle::ActiveGold, hoverBtnId, pressedBtnId, 2);
      } else {
        hud.drawPanel(14, 14, 564, 140, 8);
        hud.drawText(30, 28, "BLACKWELL COSMOS v2.0 - WINDOWS X64", 192, 206, 255, 2);
        hud.addButton(BTN_TOGGLE_HUD, 458, 22, 106, 28, "HIDE UI", UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
        hud.drawText(30, 58, "GPU: " + gpuRenderer.substr(0, 38), 93, 224, 164, 2);
        char l3[128]; std::snprintf(l3, sizeof(l3), "FPS: %.0f (%.2f MS) | SWARM: %s", displayFps, displayMs, formatWithCommas(activeParticles).c_str());
        hud.drawText(30, 84, l3, 255, 214, 104, 2);
        hud.drawText(30, 116, "LEFT-DRAG ORBITS 3D CAMERA  |  RIGHT-DRAG OR USE SANDBOX BAR TO SLING BLACK HOLES!", 255, 214, 130, 1);

        int nP = std::min<int>(8, (int)presets.size()), trW = 508, trH = 48 + nP*34 + 44, trX = std::max(594, hud.width - trW - 14);
        if (trX + trW <= hud.width) {
          hud.drawPanel(trX, 14, trW, trH, 8);
          hud.drawText(trX + 16, 30, "ASTROPHYSICAL WORLDS", 192, 206, 255, 2);
          for (int i = 0; i < nP; ++i) {
            bool cur = (i == presetIdx);
            hud.addButton(BTN_PRESET_BASE + i, trX + 14, 56 + i*34, trW - 28, 30,
                          (cur ? "> " : "  ") + std::to_string(i + 1) + ". " + presets[i].title.substr(0, 33),
                          cur ? UiBtnStyle::ActiveGold : UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2, true);
          }
          int uy = 60 + nP*34;
          hud.addButton(BTN_ZOOM_IN,  trX+14,  uy, 114, 32, "ZOOM +",  UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_ZOOM_OUT, trX+136, uy, 114, 32, "ZOOM -",  UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_RESEED,   trX+258, uy, 114, 32, "RE-SEED", UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_RECENTER, trX+380, uy, 114, 32, "CENTER",  UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
        }

        int dockW = std::min(hud.width - 20, 1200), dockH = 138, dockX = std::max(10, (hud.width - dockW)/2), dockY = std::max(300, hud.height - dockH - 12);
        if (dockW >= 900 && dockY + dockH <= hud.height) {
          hud.drawPanel(dockX, dockY, dockW, dockH, 10);
          int ry1 = dockY + 10;
          hud.drawText(dockX+16, ry1+10, "SANDBOX:", 255, 212, 118, 2);
          hud.addButton(BTN_TOOL_ORBIT, dockX+122, ry1, 136, 34, "ORBIT CAM", activeTool==SandboxTool::OrbitCam?UiBtnStyle::ActiveEmerald:UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_TOOL_BH, dockX+266, ry1, 142, 34, "+SLING BH", activeTool==SandboxTool::SlingBlackHole?UiBtnStyle::ActiveGold:UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_TOOL_PULSAR, dockX+416, ry1, 124, 34, "+PULSAR", activeTool==SandboxTool::SlingPulsar?UiBtnStyle::ActiveGold:UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_TOOL_NOVA, dockX+548, ry1, 152, 34, "+SUPERNOVA", activeTool==SandboxTool::ClickSupernova?UiBtnStyle::Danger:UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_FIRE_RANDOM_BH, dockX+716, ry1, 152, 34, "! FIRE BH", UiBtnStyle::WarningAmber, hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_BOOM_NOVA, dockX+876, ry1, 146, 34, "* DETONATE", UiBtnStyle::Danger, hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_CLEAR_ROGUES, dockX+1030, ry1, 154, 34, "CLEAR ROGUES", UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);

          int ry2 = dockY + 52;
          hud.addButton(BTN_PLAY_PAUSE, dockX+16, ry2, 134, 34, paused?"> RESUME":"|| PAUSE", paused?UiBtnStyle::WarningAmber:UiBtnStyle::ActiveEmerald, hoverBtnId, pressedBtnId, 2);
          hud.drawText(dockX+168, ry2+10, "SPEED:", 172, 186, 232, 2);
          const int spIds[4]={BTN_SPEED_05,BTN_SPEED_10,BTN_SPEED_20,BTN_SPEED_40}; const float spV[4]={0.5f,1.f,2.f,4.f}; const char* spL[4]={"0.5X","1.0X","2.0X","4.0X"};
          for(int i=0;i<4;++i) hud.addButton(spIds[i], dockX+248+i*76, ry2, 70, 34, spL[i], std::abs(simSpeedMul-spV[i])<0.05f?UiBtnStyle::ActiveGold:UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
          hud.drawText(dockX+572, ry2+10, "PARTICLES:", 172, 186, 232, 2);
          const int pIds[4]={BTN_PART_131K,BTN_PART_262K,BTN_PART_524K,BTN_PART_1M}; const uint32_t pC[4]={131072,262144,524288,1048576}; const int pW[4]={108,108,108,126}; const char* pL[4]={"131K","262K","524K","1.05M"};
          int px = dockX + 706;
          for(int i=0;i<4;++i){ hud.addButton(pIds[i], px, ry2, pW[i], 34, pL[i], activeParticles==pC[i]?UiBtnStyle::ActiveGold:UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2); px += pW[i]+9; }

          int ry3 = dockY + 94, rx = dockX + 16; auto nx = [&](int w){ int c = rx; rx += w + 8; return c; };
          hud.addButton(BTN_SELF_GRAV, nx(160), ry3, 160, 34, enableSelfGravity?"SELF-GRAV:ON":"SELF-GRAV:OFF", enableSelfGravity?UiBtnStyle::ActiveEmerald:UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_SPH_SHOCK, nx(160), ry3, 160, 34, enableSphShocks?"GAS SHOCK:ON":"GAS SHOCK:OFF", enableSphShocks?UiBtnStyle::ActiveEmerald:UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_KERR_MODE, nx(138), ry3, 138, 34, kerrMode==2?"KERR:ULTRA":(kerrMode==1?"KERR:ON":"KERR:OFF"), kerrMode==2?UiBtnStyle::ActiveGold:(kerrMode==1?UiBtnStyle::ActiveEmerald:UiBtnStyle::Neutral), hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_AUTO_ORBIT, nx(114), ry3, 114, 34, autoSpin?"SPIN:ON":"SPIN:OFF", autoSpin?UiBtnStyle::ActiveEmerald:UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_SPACETIME, nx(102), ry3, 102, 34, showGrid?"GRID:ON":"GRID:OFF", showGrid?UiBtnStyle::ActiveEmerald:UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_BLOOM, nx(114), ry3, 114, 34, showBloom?"BLOOM:ON":"BLOOM:OFF", showBloom?UiBtnStyle::ActiveEmerald:UiBtnStyle::Neutral, hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_AUDIO, nx(114), ry3, 114, 34, synth.isMuted()?"AUDIO:OFF":"AUDIO:ON", synth.isMuted()?UiBtnStyle::Neutral:UiBtnStyle::ActiveEmerald, hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_VSYNC, nx(126), ry3, 126, 34, vsyncEnabled?"VSYNC:60HZ":"VSYNC:MAX", vsyncEnabled?UiBtnStyle::Neutral:UiBtnStyle::ActiveGold, hoverBtnId, pressedBtnId, 2);
          hud.addButton(BTN_QUIT, nx(76), ry3, 76, 34, "QUIT", UiBtnStyle::Danger, hoverBtnId, pressedBtnId, 2);
        }
      }
      gl.glActiveTexture(GL_TEXTURE0_W); glBindTexture(GL_TEXTURE_2D, hudTex);
      glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, hud.width, hud.height, GL_RGBA, GL_UNSIGNED_BYTE, hud.rgba.data());
    }

    glEnable(GL_BLEND); glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA);
    gl.glUseProgram(progHud); gl.glActiveTexture(GL_TEXTURE0_W); glBindTexture(GL_TEXTURE_2D, hudTex);
    gl.glUniform1i(gl.glGetUniformLocation(progHud, "uHudTex"), 0);
    glDrawArrays(GL_TRIANGLES, 0, 3);
    glDisable(GL_BLEND);

    SwapBuffers(hdc);
    renderedFrames++;
  }

  synth.stop();
  wglMakeCurrent(nullptr, nullptr);
  wglDeleteContext(ctx);
  ReleaseDC(hwnd, hdc);
  DestroyWindow(hwnd);
  return 0;
}

