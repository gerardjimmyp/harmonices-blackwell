#pragma once
// Bare-Metal NVIDIA CUDA 13.0 Driver API + PTX JIT Silicon Stress Benchmark
// Compiles PTX 8.0 directly into native Blackwell (sm_120) SASS via libnvidia-ptxjitcompiler.so.1
// and benchmarks:
//  1) 2,097,152-particle (2M) 3D Symplectic Accretion Swarm vs 64 Massive Attractors
//  2) 32,768 x 32,768 All-Pairs Direct O(N^2) 3D Gravitational N-Body Compute Stress Test

#include "blackwell_abi.hpp"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

// Hand-tuned PTX 7.8 / 8.0 kernels JIT-compiled by the NVIDIA driver to native Blackwell SASS!
static const char* kBlackwellGravityPtx = R"PTX(
.version 7.8
.target sm_80
.address_size 64

// Kernel 1: Update N particles against M massive bodies with a 3D symplectic Euler (kick-drift) step
// Each body is float4(px, py, pz, G*mass). Each particle has pos(float4) and vel(float4).
.visible .entry blackwell_accretion_step(
    .param .u64 param_pos,
    .param .u64 param_vel,
    .param .u64 param_bodies,
    .param .u32 param_num_particles,
    .param .u32 param_num_bodies,
    .param .f32 param_dt,
    .param .f32 param_eps2
)
{
    .reg .pred %p<4>;
    .reg .b32 %r<8>;
    .reg .b64 %rd<12>;
    .reg .f32 %f<28>;

    ld.param.u64 %rd1, [param_pos];
    ld.param.u64 %rd2, [param_vel];
    ld.param.u64 %rd3, [param_bodies];
    ld.param.u32 %r1, [param_num_particles];
    ld.param.u32 %r2, [param_num_bodies];
    ld.param.f32 %f1, [param_dt];
    ld.param.f32 %f2, [param_eps2];

    mov.u32 %r3, %ctaid.x;
    mov.u32 %r4, %ntid.x;
    mov.u32 %r5, %tid.x;
    mad.lo.s32 %r6, %r3, %r4, %r5;
    setp.ge.u32 %p1, %r6, %r1;
    @%p1 bra DONE;

    mul.wide.u32 %rd4, %r6, 16;
    add.u64 %rd5, %rd1, %rd4;
    add.u64 %rd6, %rd2, %rd4;

    ld.global.v4.f32 {%f3, %f4, %f5, %f6}, [%rd5];
    ld.global.v4.f32 {%f7, %f8, %f9, %f10}, [%rd6];

    mov.f32 %f11, 0f00000000; // ax
    mov.f32 %f12, 0f00000000; // ay
    mov.f32 %f13, 0f00000000; // az

    mov.u32 %r7, 0;
    mov.u64 %rd7, %rd3;

LOOP_BODIES:
    setp.ge.u32 %p2, %r7, %r2;
    @%p2 bra END_BODIES;

    ld.global.v4.f32 {%f14, %f15, %f16, %f17}, [%rd7];
    sub.f32 %f18, %f14, %f3; // dx
    sub.f32 %f19, %f15, %f4; // dy
    sub.f32 %f20, %f16, %f5; // dz

    mov.f32 %f21, %f2;
    fma.rn.f32 %f21, %f18, %f18, %f21;
    fma.rn.f32 %f21, %f19, %f19, %f21;
    fma.rn.f32 %f21, %f20, %f20, %f21;

    rsqrt.approx.ftz.f32 %f22, %f21;
    mul.f32 %f23, %f22, %f22;
    mul.f32 %f23, %f23, %f22; // invR^3
    mul.f32 %f24, %f17, %f23; // gm * invR^3

    fma.rn.f32 %f11, %f18, %f24, %f11;
    fma.rn.f32 %f12, %f19, %f24, %f12;
    fma.rn.f32 %f13, %f20, %f24, %f13;

    add.u64 %rd7, %rd7, 16;
    add.u32 %r7, %r7, 1;
    bra LOOP_BODIES;

END_BODIES:
    fma.rn.f32 %f7, %f11, %f1, %f7;
    fma.rn.f32 %f8, %f12, %f1, %f8;
    fma.rn.f32 %f9, %f13, %f1, %f9;

    fma.rn.f32 %f3, %f7, %f1, %f3;
    fma.rn.f32 %f4, %f8, %f1, %f4;
    fma.rn.f32 %f5, %f9, %f1, %f5;

    st.global.v4.f32 [%rd5], {%f3, %f4, %f5, %f6};
    st.global.v4.f32 [%rd6], {%f7, %f8, %f9, %f10};

DONE:
    ret;
}

// Kernel 2: All-Pairs O(N^2) 3D Gravitational N-Body Compute Stress Test (20 FLOPs / pair)
.visible .entry blackwell_allpairs_nbody(
    .param .u64 param_in_pos,
    .param .u64 param_out_acc,
    .param .u32 param_n,
    .param .f32 param_eps2
)
{
    .reg .pred %p<3>;
    .reg .b32 %r<7>;
    .reg .b64 %rd<8>;
    .reg .f32 %f<22>;

    ld.param.u64 %rd1, [param_in_pos];
    ld.param.u64 %rd2, [param_out_acc];
    ld.param.u32 %r1, [param_n];
    ld.param.f32 %f1, [param_eps2];

    mov.u32 %r2, %ctaid.x;
    mov.u32 %r3, %ntid.x;
    mov.u32 %r4, %tid.x;
    mad.lo.s32 %r5, %r2, %r3, %r4;
    setp.ge.u32 %p1, %r5, %r1;
    @%p1 bra EXIT_NBODY;

    mul.wide.u32 %rd3, %r5, 16;
    add.u64 %rd4, %rd1, %rd3;
    ld.global.v4.f32 {%f2, %f3, %f4, %f5}, [%rd4];

    mov.f32 %f6, 0f00000000;
    mov.f32 %f7, 0f00000000;
    mov.f32 %f8, 0f00000000;

    mov.u32 %r6, 0;
    mov.u64 %rd5, %rd1;

PAIR_LOOP:
    setp.ge.u32 %p2, %r6, %r1;
    @%p2 bra PAIR_DONE;

    ld.global.v4.f32 {%f9, %f10, %f11, %f12}, [%rd5];
    sub.f32 %f13, %f9, %f2;
    sub.f32 %f14, %f10, %f3;
    sub.f32 %f15, %f11, %f4;

    mov.f32 %f16, %f1;
    fma.rn.f32 %f16, %f13, %f13, %f16;
    fma.rn.f32 %f16, %f14, %f14, %f16;
    fma.rn.f32 %f16, %f15, %f15, %f16;

    rsqrt.approx.ftz.f32 %f17, %f16;
    mul.f32 %f18, %f17, %f17;
    mul.f32 %f18, %f18, %f17;
    mul.f32 %f19, %f12, %f18;

    fma.rn.f32 %f6, %f13, %f19, %f6;
    fma.rn.f32 %f7, %f14, %f19, %f7;
    fma.rn.f32 %f8, %f15, %f19, %f8;

    add.u64 %rd5, %rd5, 16;
    add.u32 %r6, %r6, 1;
    bra PAIR_LOOP;

PAIR_DONE:
    add.u64 %rd6, %rd2, %rd3;
    st.global.v4.f32 [%rd6], {%f6, %f7, %f8, 0f00000000};

EXIT_NBODY:
    ret;
}
)PTX";

inline int runBlackwellCudaBenchmark() {
  CudaDriverApi cuda;
  if (!cuda.load()) {
    std::fprintf(stderr, "Error: Could not load libcuda.so.1 (NVIDIA CUDA Driver API).\n");
    return 1;
  }
  if (cuda.cuInit(0) != CUDA_SUCCESS) {
    std::fprintf(stderr, "Error: cuInit(0) failed.\n");
    return 1;
  }

  NvmlApi nvml;
  nvml.init();

  CUdevice dev = 0;
  cuda.cuDeviceGet(&dev, 0);
  char name[256] = {0};
  cuda.cuDeviceGetName(name, sizeof(name), dev);
  size_t totalMem = 0;
  cuda.cuDeviceTotalMem_v2(&totalMem, dev);

  int smCount = 0, ccMajor = 0, ccMinor = 0, clkKHz = 0, memBusBits = 0, l2Bytes = 0, drvVer = 0;
  cuda.cuDeviceGetAttribute(&smCount, CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT, dev);
  cuda.cuDeviceGetAttribute(&ccMajor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR, dev);
  cuda.cuDeviceGetAttribute(&ccMinor, CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR, dev);
  cuda.cuDeviceGetAttribute(&clkKHz, CU_DEVICE_ATTRIBUTE_CLOCK_RATE, dev);
  cuda.cuDeviceGetAttribute(&memBusBits, CU_DEVICE_ATTRIBUTE_GLOBAL_MEMORY_BUS_WIDTH, dev);
  cuda.cuDeviceGetAttribute(&l2Bytes, CU_DEVICE_ATTRIBUTE_L2_CACHE_SIZE, dev);
  cuda.cuDriverGetVersion(&drvVer);

  std::printf("================================================================================\n");
  std::printf("  BLACKWELL COSMOS — Native CUDA %d.%d PTX Silicon Benchmark (Zero Browser)\n",
              drvVer / 1000, (drvVer % 1000) / 10);
  std::printf("================================================================================\n");
  std::printf("  GPU Device:          %s\n", name);
  std::printf("  Architecture:        Compute Capability %d.%d (%d SMs / %d FP32 CUDA Cores)\n",
              ccMajor, ccMinor, smCount, smCount * 128);
  std::printf("  GDDR7 Memory:        %.0f MiB (%d-bit bus, %.1f MiB L2 Cache)\n",
              totalMem / (1024.0 * 1024.0), memBusBits, l2Bytes / (1024.0 * 1024.0));
  std::printf("  Max Boost Clock:     %.0f MHz\n", clkKHz / 1000.0);
  std::printf("--------------------------------------------------------------------------------\n");

  CUcontext ctx = nullptr;
  if (cuda.cuCtxCreate_v2(&ctx, 0, dev) != CUDA_SUCCESS) {
    std::fprintf(stderr, "Error: cuCtxCreate_v2 failed.\n");
    return 1;
  }

  CUmodule mod = nullptr;
  CUresult modRes = cuda.cuModuleLoadDataEx(&mod, kBlackwellGravityPtx, 0, nullptr, nullptr);
  if (modRes != CUDA_SUCCESS) {
    std::fprintf(stderr, "Error: PTX JIT compilation failed (CUresult=%d).\n", modRes);
    cuda.cuCtxDestroy_v2(ctx);
    return 1;
  }

  CUfunction fnAccretion = nullptr, fnAllPairs = nullptr;
  cuda.cuModuleGetFunction(&fnAccretion, mod, "blackwell_accretion_step");
  cuda.cuModuleGetFunction(&fnAllPairs, mod, "blackwell_allpairs_nbody");

  // --------------------------------------------------------------------------
  // Benchmark 1: 2,097,152 (2 Million) 3D Symplectic Accretion Particles x 64 Bodies
  // --------------------------------------------------------------------------
  const uint32_t numParticles = 2097152; // 2M particles!
  const uint32_t numBodies = 64;
  const int accretionSteps = 500;

  std::vector<float> hPos(numParticles * 4), hVel(numParticles * 4), hBodies(numBodies * 4);
  std::mt19937 rng(20261224);
  std::uniform_real_distribution<float> distR(50.0f, 450.0f), distAng(0.0f, 6.2831853f);
  for (uint32_t i = 0; i < numParticles; ++i) {
    float r = distR(rng), a = distAng(rng);
    hPos[i * 4 + 0] = r * std::cos(a);
    hPos[i * 4 + 1] = r * std::sin(a);
    hPos[i * 4 + 2] = (distAng(rng) - 3.14f) * 3.0f;
    hPos[i * 4 + 3] = 1.0f;
    float v = std::sqrt(22000.0f / r);
    hVel[i * 4 + 0] = -std::sin(a) * v;
    hVel[i * 4 + 1] = std::cos(a) * v;
    hVel[i * 4 + 2] = 0.0f;
    hVel[i * 4 + 3] = 0.0f;
  }
  for (uint32_t b = 0; b < numBodies; ++b) {
    float r = 20.0f + b * 6.0f;
    hBodies[b * 4 + 0] = r * std::cos(b * 1.1f);
    hBodies[b * 4 + 1] = r * std::sin(b * 1.1f);
    hBodies[b * 4 + 2] = 0.0f;
    hBodies[b * 4 + 3] = (b == 0) ? 22000.0f : 45.0f;
  }

  CUdeviceptr dPos = 0, dVel = 0, dBodies = 0;
  cuda.cuMemAlloc_v2(&dPos, hPos.size() * sizeof(float));
  cuda.cuMemAlloc_v2(&dVel, hVel.size() * sizeof(float));
  cuda.cuMemAlloc_v2(&dBodies, hBodies.size() * sizeof(float));
  cuda.cuMemcpyHtoD_v2(dPos, hPos.data(), hPos.size() * sizeof(float));
  cuda.cuMemcpyHtoD_v2(dVel, hVel.data(), hVel.size() * sizeof(float));
  cuda.cuMemcpyHtoD_v2(dBodies, hBodies.data(), hBodies.size() * sizeof(float));

  float dt = 0.016f, eps2 = 2.25f;
  uint32_t nP = numParticles, nB = numBodies;
  void* args1[] = {&dPos, &dVel, &dBodies, &nP, &nB, &dt, &eps2};
  uint32_t block1 = 256;
  uint32_t grid1 = (numParticles + block1 - 1) / block1;

  // Warmup (ramp GPU from idle P8 state to full Blackwell P0 Boost Clock)
  for (int w = 0; w < 150; ++w) {
    cuda.cuLaunchKernel(fnAccretion, grid1, 1, 1, block1, 1, 1, 0, nullptr, args1, nullptr);
  }
  cuda.cuCtxSynchronize();

  CUevent evStart = nullptr, evStop = nullptr;
  cuda.cuEventCreate(&evStart, 0);
  cuda.cuEventCreate(&evStop, 0);

  cuda.cuEventRecord(evStart, nullptr);
  for (int s = 0; s < accretionSteps; ++s) {
    cuda.cuLaunchKernel(fnAccretion, grid1, 1, 1, block1, 1, 1, 0, nullptr, args1, nullptr);
  }
  cuda.cuEventRecord(evStop, nullptr);
  std::this_thread::sleep_for(std::chrono::milliseconds(80));
  NvmlTelemetrySnapshot snap1 = nvml.sample();
  cuda.cuEventSynchronize(evStop);

  float ms1 = 0.0f;
  cuda.cuEventElapsedTime(&ms1, evStart, evStop);

  double totalInteractions1 = static_cast<double>(numParticles) * numBodies * accretionSteps;
  double billionInterPerSec1 = (totalInteractions1 / (ms1 / 1000.0)) / 1e9;
  double tflops1 = (totalInteractions1 * 20.0 / (ms1 / 1000.0)) / 1e12;
  double equivFps1 = 1000.0 / (ms1 / accretionSteps);

  std::printf("  [1] 2,097,152-Particle 3D Accretion Swarm x 64 Attractors (%d steps):\n", accretionSteps);
  std::printf("      Step Time:       %.3f ms/step (Equivalent Physics Rate: %.0f FPS!)\n",
              ms1 / accretionSteps, equivFps1);
  std::printf("      Gravity Rate:    %.2f Billion 3D force evaluations/sec (%.2f TFLOP/s)\n",
              billionInterPerSec1, tflops1);

  // --------------------------------------------------------------------------
  // Benchmark 2: 32,768 x 32,768 All-Pairs Direct O(N^2) 3D N-Body Compute Stress
  // --------------------------------------------------------------------------
  const uint32_t nAll = 32768;
  const int allPairsSteps = 320;
  CUdeviceptr dAllOut = 0;
  cuda.cuMemAlloc_v2(&dAllOut, nAll * 4 * sizeof(float));
  uint32_t nA = nAll;
  void* args2[] = {&dPos, &dAllOut, &nA, &eps2};
  uint32_t grid2 = (nAll + 255) / 256;

  for (int w = 0; w < 40; ++w) {
    cuda.cuLaunchKernel(fnAllPairs, grid2, 1, 1, 256, 1, 1, 0, nullptr, args2, nullptr);
  }
  cuda.cuCtxSynchronize();

  cuda.cuEventRecord(evStart, nullptr);
  for (int s = 0; s < allPairsSteps; ++s) {
    cuda.cuLaunchKernel(fnAllPairs, grid2, 1, 1, 256, 1, 1, 0, nullptr, args2, nullptr);
  }
  cuda.cuEventRecord(evStop, nullptr);
  std::this_thread::sleep_for(std::chrono::milliseconds(250));
  NvmlTelemetrySnapshot snap2 = nvml.sample();
  cuda.cuEventSynchronize(evStop);

  float ms2 = 0.0f;
  cuda.cuEventElapsedTime(&ms2, evStart, evStop);

  double totalPairs = static_cast<double>(nAll) * static_cast<double>(nAll) * allPairsSteps;
  double billionPairsPerSec = (totalPairs / (ms2 / 1000.0)) / 1e9;
  double tflops2 = (totalPairs * 20.0 / (ms2 / 1000.0)) / 1e12;

  std::printf("--------------------------------------------------------------------------------\n");
  std::printf("  [2] 32,768 x 32,768 All-Pairs O(N^2) 3D N-Body Stress (%d steps, 1.07B pairs/step):\n",
              allPairsSteps);
  std::printf("      Pairwise Rate:   %.2f Billion 3D gravity pairs/sec\n", billionPairsPerSec);
  std::printf("      Sustained Math:  %.2f FP32 TFLOP/s on Blackwell SMs\n", tflops2);
  if (snap2.available || snap1.available) {
    const auto& s = snap2.powerWatts >= snap1.powerWatts ? snap2 : snap1;
    std::printf("--------------------------------------------------------------------------------\n");
    std::printf("  [NVML Live Silicon]  SM Clock: %u MHz | Power: %.1f W | Temp: %u C | VRAM: %u / %u MiB\n",
                s.smClockMHz, s.powerWatts, s.tempC, s.vramUsedMiB, s.vramTotalMiB);
  }
  std::printf("================================================================================\n");

  cuda.cuEventDestroy_v2(evStart);
  cuda.cuEventDestroy_v2(evStop);
  cuda.cuMemFree_v2(dAllOut);
  cuda.cuMemFree_v2(dPos);
  cuda.cuMemFree_v2(dVel);
  cuda.cuMemFree_v2(dBodies);
  cuda.cuModuleUnload(mod);
  cuda.cuCtxDestroy_v2(ctx);
  return 0;
}
