#pragma once
// Self-contained dynamic C ABI declarations for NVIDIA CUDA Driver API (libcuda.so.1),
// NVML Silicon Telemetry (libnvidia-ml.so.1), and OpenGL 4.6 Core + Compute via GLX (libGL.so.1).
// Zero external -dev headers required beyond standard Linux X11 (<X11/Xlib.h>, <X11/Xutil.h>).

#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/keysym.h>
#include <cstddef>
#include <cstdint>
#include <dlfcn.h>
#include <cstdio>
#include <type_traits>

// ============================================================================
// 1. NVIDIA CUDA 13.0 Driver API (libcuda.so.1)
// ============================================================================
using CUresult = int;
using CUdevice = int;
using CUcontext = void*;
using CUmodule = void*;
using CUfunction = void*;
using CUstream = void*;
using CUevent = void*;
using CUdeviceptr = unsigned long long;

constexpr CUresult CUDA_SUCCESS = 0;
constexpr int CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT = 16;
constexpr int CU_DEVICE_ATTRIBUTE_CLOCK_RATE = 13;
constexpr int CU_DEVICE_ATTRIBUTE_MEMORY_CLOCK_RATE = 36;
constexpr int CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH = 37;
constexpr int CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE = 38;
constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75;
constexpr int CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR = 76;

struct CudaDriverApi {
  void* handle = nullptr;
  CUresult (*cuInit)(unsigned int) = nullptr;
  CUresult (*cuDeviceGet)(CUdevice*, int) = nullptr;
  CUresult (*cuDeviceGetName)(char*, int, CUdevice) = nullptr;
  CUresult (*cuDeviceTotalMem_v2)(size_t*, CUdevice) = nullptr;
  CUresult (*cuDeviceGetAttribute)(int*, int, CUdevice) = nullptr;
  CUresult (*cuDriverGetVersion)(int*) = nullptr;
  CUresult (*cuCtxCreate_v2)(CUcontext*, unsigned int, CUdevice) = nullptr;
  CUresult (*cuCtxDestroy_v2)(CUcontext) = nullptr;
  CUresult (*cuCtxSynchronize)() = nullptr;
  CUresult (*cuModuleLoadDataEx)(CUmodule*, const void*, unsigned int, void*, void**) = nullptr;
  CUresult (*cuModuleUnload)(CUmodule) = nullptr;
  CUresult (*cuModuleGetFunction)(CUfunction*, CUmodule, const char*) = nullptr;
  CUresult (*cuMemAlloc_v2)(CUdeviceptr*, size_t) = nullptr;
  CUresult (*cuMemFree_v2)(CUdeviceptr) = nullptr;
  CUresult (*cuMemcpyHtoD_v2)(CUdeviceptr, const void*, size_t) = nullptr;
  CUresult (*cuMemcpyDtoH_v2)(void*, CUdeviceptr, size_t) = nullptr;
  CUresult (*cuLaunchKernel)(
      CUfunction,
      unsigned int, unsigned int, unsigned int,
      unsigned int, unsigned int, unsigned int,
      unsigned int, CUstream, void**, void**) = nullptr;
  CUresult (*cuEventCreate)(CUevent*, unsigned int) = nullptr;
  CUresult (*cuEventDestroy_v2)(CUevent) = nullptr;
  CUresult (*cuEventRecord)(CUevent, CUstream) = nullptr;
  CUresult (*cuEventSynchronize)(CUevent) = nullptr;
  CUresult (*cuEventElapsedTime)(float*, CUevent, CUevent) = nullptr;

  bool load() {
    handle = dlopen("libcuda.so.1", RTLD_LAZY);
    if (!handle) return false;
    auto sym = [&](auto& fn, const char* name) {
      fn = reinterpret_cast<std::decay_t<decltype(fn)>>(dlsym(handle, name));
      return fn != nullptr;
    };
    return sym(cuInit, "cuInit") &&
           sym(cuDeviceGet, "cuDeviceGet") &&
           sym(cuDeviceGetName, "cuDeviceGetName") &&
           sym(cuDeviceTotalMem_v2, "cuDeviceTotalMem_v2") &&
           sym(cuDeviceGetAttribute, "cuDeviceGetAttribute") &&
           sym(cuDriverGetVersion, "cuDriverGetVersion") &&
           sym(cuCtxCreate_v2, "cuCtxCreate_v2") &&
           sym(cuCtxDestroy_v2, "cuCtxDestroy_v2") &&
           sym(cuCtxSynchronize, "cuCtxSynchronize") &&
           sym(cuModuleLoadDataEx, "cuModuleLoadDataEx") &&
           sym(cuModuleUnload, "cuModuleUnload") &&
           sym(cuModuleGetFunction, "cuModuleGetFunction") &&
           sym(cuMemAlloc_v2, "cuMemAlloc_v2") &&
           sym(cuMemFree_v2, "cuMemFree_v2") &&
           sym(cuMemcpyHtoD_v2, "cuMemcpyHtoD_v2") &&
           sym(cuMemcpyDtoH_v2, "cuMemcpyDtoH_v2") &&
           sym(cuLaunchKernel, "cuLaunchKernel") &&
           sym(cuEventCreate, "cuEventCreate") &&
           sym(cuEventDestroy_v2, "cuEventDestroy_v2") &&
           sym(cuEventRecord, "cuEventRecord") &&
           sym(cuEventSynchronize, "cuEventSynchronize") &&
           sym(cuEventElapsedTime, "cuEventElapsedTime");
  }
};

// ============================================================================
// 2. NVIDIA Management Library NVML (libnvidia-ml.so.1) — Live Silicon Telemetry
// ============================================================================
using nvmlReturn_t = int;
using nvmlDevice_t = void*;

struct nvmlUtilization_t {
  unsigned int gpu;
  unsigned int memory;
};

struct nvmlMemory_t {
  unsigned long long total;
  unsigned long long free;
  unsigned long long used;
};

struct NvmlTelemetrySnapshot {
  bool available = false;
  unsigned int gpuUtilPct = 0;
  unsigned int memUtilPct = 0;
  unsigned int tempC = 0;
  float powerWatts = 0.0f;
  unsigned int smClockMHz = 0;
  unsigned int memClockMHz = 0;
  unsigned int vramUsedMiB = 0;
  unsigned int vramTotalMiB = 0;
};

struct NvmlApi {
  void* handle = nullptr;
  nvmlDevice_t dev = nullptr;
  nvmlReturn_t (*nvmlInit_v2)() = nullptr;
  nvmlReturn_t (*nvmlShutdown)() = nullptr;
  nvmlReturn_t (*nvmlDeviceGetHandleByIndex_v2)(unsigned int, nvmlDevice_t*) = nullptr;
  nvmlReturn_t (*nvmlDeviceGetTemperature)(nvmlDevice_t, int, unsigned int*) = nullptr;
  nvmlReturn_t (*nvmlDeviceGetPowerUsage)(nvmlDevice_t, unsigned int*) = nullptr;
  nvmlReturn_t (*nvmlDeviceGetUtilizationRates)(nvmlDevice_t, nvmlUtilization_t*) = nullptr;
  nvmlReturn_t (*nvmlDeviceGetClockInfo)(nvmlDevice_t, int, unsigned int*) = nullptr;
  nvmlReturn_t (*nvmlDeviceGetMemoryInfo)(nvmlDevice_t, nvmlMemory_t*) = nullptr;

  bool init() {
    handle = dlopen("libnvidia-ml.so.1", RTLD_LAZY);
    if (!handle) return false;
    auto sym = [&](auto& fn, const char* name) {
      fn = reinterpret_cast<std::decay_t<decltype(fn)>>(dlsym(handle, name));
      return fn != nullptr;
    };
    if (!sym(nvmlInit_v2, "nvmlInit_v2") ||
        !sym(nvmlShutdown, "nvmlShutdown") ||
        !sym(nvmlDeviceGetHandleByIndex_v2, "nvmlDeviceGetHandleByIndex_v2") ||
        !sym(nvmlDeviceGetTemperature, "nvmlDeviceGetTemperature") ||
        !sym(nvmlDeviceGetPowerUsage, "nvmlDeviceGetPowerUsage") ||
        !sym(nvmlDeviceGetUtilizationRates, "nvmlDeviceGetUtilizationRates") ||
        !sym(nvmlDeviceGetClockInfo, "nvmlDeviceGetClockInfo") ||
        !sym(nvmlDeviceGetMemoryInfo, "nvmlDeviceGetMemoryInfo")) {
      return false;
    }
    if (nvmlInit_v2() != 0) return false;
    return nvmlDeviceGetHandleByIndex_v2(0, &dev) == 0;
  }

  NvmlTelemetrySnapshot sample() const {
    NvmlTelemetrySnapshot s{};
    if (!dev) return s;
    s.available = true;
    nvmlUtilization_t u{};
    if (nvmlDeviceGetUtilizationRates(dev, &u) == 0) {
      s.gpuUtilPct = u.gpu;
      s.memUtilPct = u.memory;
    }
    unsigned int t = 0;
    if (nvmlDeviceGetTemperature(dev, 0, &t) == 0) s.tempC = t;
    unsigned int mw = 0;
    if (nvmlDeviceGetPowerUsage(dev, &mw) == 0) s.powerWatts = mw / 1000.0f;
    unsigned int clk = 0;
    if (nvmlDeviceGetClockInfo(dev, 1 /*SM*/, &clk) == 0) s.smClockMHz = clk;
    if (nvmlDeviceGetClockInfo(dev, 2 /*MEM*/, &clk) == 0) s.memClockMHz = clk;
    nvmlMemory_t mem{};
    if (nvmlDeviceGetMemoryInfo(dev, &mem) == 0) {
      s.vramUsedMiB = static_cast<unsigned int>(mem.used / (1024ULL * 1024ULL));
      s.vramTotalMiB = static_cast<unsigned int>(mem.total / (1024ULL * 1024ULL));
    }
    return s;
  }
};

// ============================================================================
// 3. OpenGL 4.6 Core + Compute Shader & GLX Dynamic Loader (libGL.so.1)
// ============================================================================
using GLenum = unsigned int;
using GLboolean = unsigned char;
using GLbitfield = unsigned int;
using GLint = int;
using GLuint = unsigned int;
using GLsizei = int;
using GLfloat = float;
using GLchar = char;
using GLsizeiptr = ptrdiff_t;
using GLintptr = ptrdiff_t;
using GLubyte = unsigned char;
using GLXContext = void*;
using GLXFBConfig = void*;
using GLXDrawable = XID;

constexpr GLenum GL_FALSE_V = 0;
constexpr GLenum GL_TRUE_V = 1;
constexpr GLenum GL_COLOR_BUFFER_BIT_V = 0x00004000;
constexpr GLenum GL_DEPTH_BUFFER_BIT_V = 0x00000100;
constexpr GLenum GL_TRIANGLES_V = 0x0004;
constexpr GLenum GL_POINTS_V = 0x0000;
constexpr GLenum GL_LINES_V = 0x0001;
constexpr GLenum GL_FLOAT_V = 0x1406;
constexpr GLenum GL_UNSIGNED_BYTE_V = 0x1401;
constexpr GLenum GL_UNSIGNED_INT_V = 0x1405;
constexpr GLenum GL_BLEND_V = 0x0BE2;
constexpr GLenum GL_DEPTH_TEST_V = 0x0B71;
constexpr GLenum GL_PROGRAM_POINT_SIZE_V = 0x8642;
constexpr GLenum GL_ONE_V = 1;
constexpr GLenum GL_SRC_ALPHA_V = 0x0302;
constexpr GLenum GL_ONE_MINUS_SRC_ALPHA_V = 0x0303;
constexpr GLenum GL_LESS_V = 0x0201;
constexpr GLenum GL_LEQUAL_V = 0x0203;
constexpr GLenum GL_VENDOR_V = 0x1F00;
constexpr GLenum GL_RENDERER_V = 0x1F01;
constexpr GLenum GL_VERSION_V = 0x1F02;

constexpr GLenum GL_ARRAY_BUFFER_V = 0x8892;
constexpr GLenum GL_ELEMENT_ARRAY_BUFFER_V = 0x8893;
constexpr GLenum GL_UNIFORM_BUFFER_V = 0x8A11;
constexpr GLenum GL_SHADER_STORAGE_BUFFER_V = 0x90D2;
constexpr GLenum GL_STATIC_DRAW_V = 0x88E4;
constexpr GLenum GL_DYNAMIC_DRAW_V = 0x88E8;

constexpr GLenum GL_VERTEX_SHADER_V = 0x8B31;
constexpr GLenum GL_FRAGMENT_SHADER_V = 0x8B30;
constexpr GLenum GL_COMPUTE_SHADER_V = 0x91B9;
constexpr GLenum GL_COMPILE_STATUS_V = 0x8B81;
constexpr GLenum GL_LINK_STATUS_V = 0x8B82;

constexpr GLenum GL_TEXTURE_2D_V = 0x0DE1;
constexpr GLenum GL_TEXTURE0_V = 0x84C0;
constexpr GLenum GL_TEXTURE1_V = 0x84C1;
constexpr GLenum GL_RGBA_V = 0x1908;
constexpr GLenum GL_RGB_V = 0x1907;
constexpr GLenum GL_RGBA8_V = 0x8058;
constexpr GLenum GL_RGBA16F_V = 0x881A;
constexpr GLenum GL_DEPTH_COMPONENT24_V = 0x81A6;
constexpr GLenum GL_TEXTURE_MIN_FILTER_V = 0x2801;
constexpr GLenum GL_TEXTURE_MAG_FILTER_V = 0x2800;
constexpr GLenum GL_TEXTURE_WRAP_S_V = 0x2802;
constexpr GLenum GL_TEXTURE_WRAP_T_V = 0x2803;
constexpr GLenum GL_LINEAR_V = 0x2601;
constexpr GLenum GL_NEAREST_V = 0x2600;
constexpr GLenum GL_CLAMP_TO_EDGE_V = 0x812F;

constexpr GLenum GL_FRAMEBUFFER_V = 0x8D40;
constexpr GLenum GL_RENDERBUFFER_V = 0x8D41;
constexpr GLenum GL_COLOR_ATTACHMENT0_V = 0x8CE0;
constexpr GLenum GL_DEPTH_ATTACHMENT_V = 0x8D00;
constexpr GLenum GL_FRAMEBUFFER_COMPLETE_V = 0x8CD5;
constexpr GLbitfield GL_SHADER_STORAGE_BARRIER_BIT_V = 0x00002000;
constexpr GLbitfield GL_VERTEX_ATTRIB_ARRAY_BARRIER_BIT_V = 0x00000001;

// GLX tokens
constexpr int GLX_X_RENDERABLE_V = 0x8012;
constexpr int GLX_DRAWABLE_TYPE_V = 0x8010;
constexpr int GLX_WINDOW_BIT_V = 0x00000001;
constexpr int GLX_RENDER_TYPE_V = 0x8011;
constexpr int GLX_RGBA_BIT_V = 0x00000001;
constexpr int GLX_X_VISUAL_TYPE_V = 0x22;
constexpr int GLX_TRUE_COLOR_V = 0x8002;
constexpr int GLX_RED_SIZE_V = 8;
constexpr int GLX_GREEN_SIZE_V = 9;
constexpr int GLX_BLUE_SIZE_V = 10;
constexpr int GLX_ALPHA_SIZE_V = 11;
constexpr int GLX_DEPTH_SIZE_V = 12;
constexpr int GLX_DOUBLEBUFFER_V = 5;
constexpr int GLX_CONTEXT_MAJOR_VERSION_ARB_V = 0x2091;
constexpr int GLX_CONTEXT_MINOR_VERSION_ARB_V = 0x2092;
constexpr int GLX_CONTEXT_PROFILE_MASK_ARB_V = 0x9126;
constexpr int GLX_CONTEXT_CORE_PROFILE_BIT_ARB_V = 0x00000001;

struct Gl46Api {
  void* lib = nullptr;
  void* (*glXGetProcAddressARB)(const GLubyte*) = nullptr;
  GLXFBConfig* (*glXChooseFBConfig)(Display*, int, const int*, int*) = nullptr;
  XVisualInfo* (*glXGetVisualFromFBConfig)(Display*, GLXFBConfig) = nullptr;
  GLXContext (*glXCreateContextAttribsARB)(Display*, GLXFBConfig, GLXContext, Bool, const int*) = nullptr;
  Bool (*glXMakeCurrent)(Display*, GLXDrawable, GLXContext) = nullptr;
  void (*glXSwapBuffers)(Display*, GLXDrawable) = nullptr;
  void (*glXDestroyContext)(Display*, GLXContext) = nullptr;
  void (*glXSwapIntervalEXT)(Display*, GLXDrawable, int) = nullptr;

  const GLubyte* (*glGetString)(GLenum) = nullptr;
  void (*glViewport)(GLint, GLint, GLsizei, GLsizei) = nullptr;
  void (*glClearColor)(GLfloat, GLfloat, GLfloat, GLfloat) = nullptr;
  void (*glClear)(GLbitfield) = nullptr;
  void (*glEnable)(GLenum) = nullptr;
  void (*glDisable)(GLenum) = nullptr;
  void (*glBlendFunc)(GLenum, GLenum) = nullptr;
  void (*glDepthMask)(GLboolean) = nullptr;
  void (*glDepthFunc)(GLenum) = nullptr;
  void (*glReadPixels)(GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, void*) = nullptr;

  GLuint (*glCreateShader)(GLenum) = nullptr;
  void (*glShaderSource)(GLuint, GLsizei, const GLchar* const*, const GLint*) = nullptr;
  void (*glCompileShader)(GLuint) = nullptr;
  void (*glGetShaderiv)(GLuint, GLenum, GLint*) = nullptr;
  void (*glGetShaderInfoLog)(GLuint, GLsizei, GLsizei*, GLchar*) = nullptr;
  void (*glDeleteShader)(GLuint) = nullptr;
  GLuint (*glCreateProgram)() = nullptr;
  void (*glAttachShader)(GLuint, GLuint) = nullptr;
  void (*glLinkProgram)(GLuint) = nullptr;
  void (*glGetProgramiv)(GLuint, GLenum, GLint*) = nullptr;
  void (*glGetProgramInfoLog)(GLuint, GLsizei, GLsizei*, GLchar*) = nullptr;
  void (*glUseProgram)(GLuint) = nullptr;
  GLint (*glGetUniformLocation)(GLuint, const GLchar*) = nullptr;
  void (*glUniform1i)(GLint, GLint) = nullptr;
  void (*glUniform1f)(GLint, GLfloat) = nullptr;
  void (*glUniform2f)(GLint, GLfloat, GLfloat) = nullptr;
  void (*glUniform3f)(GLint, GLfloat, GLfloat, GLfloat) = nullptr;
  void (*glUniform4f)(GLint, GLfloat, GLfloat, GLfloat, GLfloat) = nullptr;
  void (*glUniformMatrix4fv)(GLint, GLsizei, GLboolean, const GLfloat*) = nullptr;

  void (*glGenVertexArrays)(GLsizei, GLuint*) = nullptr;
  void (*glBindVertexArray)(GLuint) = nullptr;
  void (*glGenBuffers)(GLsizei, GLuint*) = nullptr;
  void (*glBindBuffer)(GLenum, GLuint) = nullptr;
  void (*glBufferData)(GLenum, GLsizeiptr, const void*, GLenum) = nullptr;
  void (*glBufferSubData)(GLenum, GLintptr, GLsizeiptr, const void*) = nullptr;
  void (*glBindBufferBase)(GLenum, GLuint, GLuint) = nullptr;
  void (*glEnableVertexAttribArray)(GLuint) = nullptr;
  void (*glVertexAttribPointer)(GLuint, GLint, GLenum, GLboolean, GLsizei, const void*) = nullptr;
  void (*glVertexAttribDivisor)(GLuint, GLuint) = nullptr;

  void (*glDrawArrays)(GLenum, GLint, GLsizei) = nullptr;
  void (*glDrawArraysInstanced)(GLenum, GLint, GLsizei, GLsizei) = nullptr;
  void (*glDrawElementsInstanced)(GLenum, GLsizei, GLenum, const void*, GLsizei) = nullptr;
  void (*glDispatchCompute)(GLuint, GLuint, GLuint) = nullptr;
  void (*glMemoryBarrier)(GLbitfield) = nullptr;

  void (*glGenTextures)(GLsizei, GLuint*) = nullptr;
  void (*glDeleteTextures)(GLsizei, const GLuint*) = nullptr;
  void (*glBindTexture)(GLenum, GLuint) = nullptr;
  void (*glActiveTexture)(GLenum) = nullptr;
  void (*glTexImage2D)(GLenum, GLint, GLint, GLsizei, GLsizei, GLint, GLenum, GLenum, const void*) = nullptr;
  void (*glTexSubImage2D)(GLenum, GLint, GLint, GLint, GLsizei, GLsizei, GLenum, GLenum, const void*) = nullptr;
  void (*glTexParameteri)(GLenum, GLenum, GLint) = nullptr;

  void (*glGenFramebuffers)(GLsizei, GLuint*) = nullptr;
  void (*glDeleteFramebuffers)(GLsizei, const GLuint*) = nullptr;
  void (*glBindFramebuffer)(GLenum, GLuint) = nullptr;
  void (*glFramebufferTexture2D)(GLenum, GLenum, GLenum, GLuint, GLint) = nullptr;
  void (*glGenRenderbuffers)(GLsizei, GLuint*) = nullptr;
  void (*glDeleteRenderbuffers)(GLsizei, const GLuint*) = nullptr;
  void (*glBindRenderbuffer)(GLenum, GLuint) = nullptr;
  void (*glRenderbufferStorage)(GLenum, GLenum, GLsizei, GLsizei) = nullptr;
  void (*glFramebufferRenderbuffer)(GLenum, GLenum, GLenum, GLuint) = nullptr;
  GLenum (*glCheckFramebufferStatus)(GLenum) = nullptr;

  bool loadGlx() {
    lib = dlopen("libGL.so.1", RTLD_LAZY | RTLD_GLOBAL);
    if (!lib) return false;
    glXGetProcAddressARB = reinterpret_cast<decltype(glXGetProcAddressARB)>(
        dlsym(lib, "glXGetProcAddressARB"));
    if (!glXGetProcAddressARB) return false;
    auto gp = [&](auto& fn, const char* name) {
      void* p = glXGetProcAddressARB(reinterpret_cast<const GLubyte*>(name));
      if (!p) p = dlsym(lib, name);
      fn = reinterpret_cast<std::decay_t<decltype(fn)>>(p);
      return fn != nullptr;
    };
    gp(glXSwapIntervalEXT, "glXSwapIntervalEXT"); // Optional extension
    return gp(glXChooseFBConfig, "glXChooseFBConfig") &&
           gp(glXGetVisualFromFBConfig, "glXGetVisualFromFBConfig") &&
           gp(glXCreateContextAttribsARB, "glXCreateContextAttribsARB") &&
           gp(glXMakeCurrent, "glXMakeCurrent") &&
           gp(glXSwapBuffers, "glXSwapBuffers") &&
           gp(glXDestroyContext, "glXDestroyContext");
  }

  bool loadFunctions() {
    auto gp = [&](auto& fn, const char* name) {
      void* p = glXGetProcAddressARB(reinterpret_cast<const GLubyte*>(name));
      if (!p) p = dlsym(lib, name);
      fn = reinterpret_cast<std::decay_t<decltype(fn)>>(p);
      if (!fn) std::fprintf(stderr, "Missing GL proc: %s\n", name);
      return fn != nullptr;
    };
    return gp(glGetString, "glGetString") &&
           gp(glViewport, "glViewport") &&
           gp(glClearColor, "glClearColor") &&
           gp(glClear, "glClear") &&
           gp(glEnable, "glEnable") &&
           gp(glDisable, "glDisable") &&
           gp(glBlendFunc, "glBlendFunc") &&
           gp(glDepthMask, "glDepthMask") &&
           gp(glDepthFunc, "glDepthFunc") &&
           gp(glReadPixels, "glReadPixels") &&
           gp(glCreateShader, "glCreateShader") &&
           gp(glShaderSource, "glShaderSource") &&
           gp(glCompileShader, "glCompileShader") &&
           gp(glGetShaderiv, "glGetShaderiv") &&
           gp(glGetShaderInfoLog, "glGetShaderInfoLog") &&
           gp(glDeleteShader, "glDeleteShader") &&
           gp(glCreateProgram, "glCreateProgram") &&
           gp(glAttachShader, "glAttachShader") &&
           gp(glLinkProgram, "glLinkProgram") &&
           gp(glGetProgramiv, "glGetProgramiv") &&
           gp(glGetProgramInfoLog, "glGetProgramInfoLog") &&
           gp(glUseProgram, "glUseProgram") &&
           gp(glGetUniformLocation, "glGetUniformLocation") &&
           gp(glUniform1i, "glUniform1i") &&
           gp(glUniform1f, "glUniform1f") &&
           gp(glUniform2f, "glUniform2f") &&
           gp(glUniform3f, "glUniform3f") &&
           gp(glUniform4f, "glUniform4f") &&
           gp(glUniformMatrix4fv, "glUniformMatrix4fv") &&
           gp(glGenVertexArrays, "glGenVertexArrays") &&
           gp(glBindVertexArray, "glBindVertexArray") &&
           gp(glGenBuffers, "glGenBuffers") &&
           gp(glBindBuffer, "glBindBuffer") &&
           gp(glBufferData, "glBufferData") &&
           gp(glBufferSubData, "glBufferSubData") &&
           gp(glBindBufferBase, "glBindBufferBase") &&
           gp(glEnableVertexAttribArray, "glEnableVertexAttribArray") &&
           gp(glVertexAttribPointer, "glVertexAttribPointer") &&
           gp(glVertexAttribDivisor, "glVertexAttribDivisor") &&
           gp(glDrawArrays, "glDrawArrays") &&
           gp(glDrawArraysInstanced, "glDrawArraysInstanced") &&
           gp(glDrawElementsInstanced, "glDrawElementsInstanced") &&
           gp(glDispatchCompute, "glDispatchCompute") &&
           gp(glMemoryBarrier, "glMemoryBarrier") &&
           gp(glGenTextures, "glGenTextures") &&
           gp(glDeleteTextures, "glDeleteTextures") &&
           gp(glBindTexture, "glBindTexture") &&
           gp(glActiveTexture, "glActiveTexture") &&
           gp(glTexImage2D, "glTexImage2D") &&
           gp(glTexSubImage2D, "glTexSubImage2D") &&
           gp(glTexParameteri, "glTexParameteri") &&
           gp(glGenFramebuffers, "glGenFramebuffers") &&
           gp(glDeleteFramebuffers, "glDeleteFramebuffers") &&
           gp(glBindFramebuffer, "glBindFramebuffer") &&
           gp(glFramebufferTexture2D, "glFramebufferTexture2D") &&
           gp(glGenRenderbuffers, "glGenRenderbuffers") &&
           gp(glDeleteRenderbuffers, "glDeleteRenderbuffers") &&
           gp(glBindRenderbuffer, "glBindRenderbuffer") &&
           gp(glRenderbufferStorage, "glRenderbufferStorage") &&
           gp(glFramebufferRenderbuffer, "glFramebufferRenderbuffer") &&
           gp(glCheckFramebufferStatus, "glCheckFramebufferStatus");
  }
};
