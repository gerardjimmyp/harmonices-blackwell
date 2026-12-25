#pragma once
// Native Apple Metal 3 Shading Language (MSL) Kernels & Shaders for Apple Silicon (M1 / M2 / M3 / M4 / M5)
// Runs 100% natively on Unified Memory (24 GB M5 -> < 150 MB GPU footprint, zero PCIe copy overhead):
//  - 9 Metal Compute Kernels: 128^3 Multigrid Poisson Self-Gravity + 128^3 Compressible Gas Shocks +
//    1,048,576 Relativistic Particles + Kerr Polar Jets + Sedov-Taylor Supernova Blastwave
//  - 7 Metal HDR Render Shaders: 54-Step Kerr Null-Geodesic Ray-Tracer, Doppler/Shock Particles,
//    3D Event Horizon/Pulsar/World Spheres, Anti-Aliased 3D Ribbons, RGBA16Float Bloom, ACES & Interactive UI

namespace MetalBlackwellShaders {

static const char* kMetalSource = R"METAL(
#include <metal_stdlib>
using namespace metal;

struct GpuBody {
  float4 posGm;     // xyz = pos, w = G * mass
  float4 colorRad;  // rgb = color, w = radius
  float4 velType;   // xyz = vel, w = type (0=star, 1=Kerr BH, 2=Pulsar, 3=Planet)
  float4 spinExtra; // xyz = spinAxis, w = kerrSpin
};

struct SimParams {
  float4 gridOriginInvH; // xyz = gridOrigin, w = invCellSize (0.1)
  float4 hubAndDt;       // xyz = hubPos, w = physDt
  uint4  counts;         // x = particleCount, y = bodyCount, z = enableSelfGrav, w = enableSphShocks
  float4 scales;         // x = particleMass, y = pressureScale, z = expectedCellCount, w = simTime
  float4 extra;          // x = softening2, y = cellSize (10.0), z = pointScale, w = densityGain
  float4 display;        // x = pixels per point (2 on Retina)
};

struct LevelParams {
  uint4  dims;   // x = dim, y = srcOffset, z = dstOffset, w = total
  float4 metric; // x = cellSize
};

struct BlastParams {
  float4 centerRad;   // xyz = blastCenter, w = front radius at the start of this step
  float4 growthCount; // x = radial speed / radius inside the front, y = particleCount
};

struct CameraUniforms {
  float4x4 viewProj;
  float4x4 invViewProj;
  float4   camEyeTime;   // xyz = camEye, w = simTime
  float4   hubBodyCount; // xyz = hubPos, w = bodyCount
  float4   viewportOpts; // xy = viewportWH, z = showGrid, w = kerrMode
  float4   postOpts;     // xy = blurStep, z = bloomStrength, w = exposure
};

// Must match the C++ side in main_macos_metal.mm
static_assert(sizeof(GpuBody) == 64, "GpuBody layout");
static_assert(sizeof(SimParams) == 96, "SimParams layout");
static_assert(sizeof(LevelParams) == 32, "LevelParams layout");
static_assert(sizeof(BlastParams) == 32, "BlastParams layout");
static_assert(sizeof(CameraUniforms) == 192, "CameraUniforms layout");

// ============================================================================
// 1. METAL COMPUTE KERNELS
// ============================================================================
kernel void csGridClear(
    device int* gridAccum [[buffer(0)]],
    constant uint& totalInts [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid < totalInts) {
    gridAccum[gid] = 0;
  }
}

kernel void csGridDeposit(
    device const float4* positions [[buffer(0)]],
    device const float4* velocities [[buffer(1)]],
    device atomic_int* gridAccum [[buffer(2)]],
    constant SimParams& sim [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= sim.counts.x) return;
  float3 p = positions[gid].xyz;
  float3 v = clamp(velocities[gid].xyz, float3(-350.0f), float3(350.0f));
  float3 gc = (p - sim.gridOriginInvH.xyz) * sim.gridOriginInvH.w;
  int3 ic = int3(floor(gc));
  if (any(ic < int3(1)) || any(ic >= int3(127))) return;

  int base = ((ic.z * 128 + ic.y) * 128 + ic.x) * 4;
  atomic_fetch_add_explicit(&gridAccum[base + 0], 64, memory_order_relaxed);
  atomic_fetch_add_explicit(&gridAccum[base + 1], int(v.x * 64.0f), memory_order_relaxed);
  atomic_fetch_add_explicit(&gridAccum[base + 2], int(v.y * 64.0f), memory_order_relaxed);
  atomic_fetch_add_explicit(&gridAccum[base + 3], int(v.z * 64.0f), memory_order_relaxed);
}

inline float4 readCellVelMtl(device const int* gridAccum, int c) {
  int base = c * 4;
  int m = gridAccum[base + 0];
  float cnt = float(m) * (1.0f / 64.0f);
  if (m <= 0) return float4(0.0f);
  float invM = 1.0f / float(m);
  return float4(float(gridAccum[base + 1]) * invM,
                float(gridAccum[base + 2]) * invM,
                float(gridAccum[base + 3]) * invM,
                cnt);
}

kernel void csGridFluidL0(
    device const int* gridAccum [[buffer(0)]],
    device float4* gridFluid [[buffer(1)]],
    device float* rhoPyr [[buffer(2)]],
    constant SimParams& sim [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= 2097152u) return;
  int c = int(gid);
  int ix = c & 127;
  int iy = (c >> 7) & 127;
  int iz = c >> 14;

  float4 selfV = readCellVelMtl(gridAccum, c);
  float nSelf = selfV.w;
  rhoPyr[c] = nSelf * sim.scales.x;

  if (nSelf < 0.5f || ix == 0 || ix == 127 || iy == 0 || iy == 127 || iz == 0 || iz == 127) {
    gridFluid[c] = float4(selfV.xyz, 0.0f);
    return;
  }

  float4 xp = readCellVelMtl(gridAccum, c + 1);
  float4 xm = readCellVelMtl(gridAccum, c - 1);
  float4 yp = readCellVelMtl(gridAccum, c + 128);
  float4 ym = readCellVelMtl(gridAccum, c - 128);
  float4 zp = readCellVelMtl(gridAccum, c + 16384);
  float4 zm = readCellVelMtl(gridAccum, c - 16384);

  float dvx = ((xp.w > 0.5f ? xp.x : selfV.x) - (xm.w > 0.5f ? xm.x : selfV.x)) * 0.5f;
  float dvy = ((yp.w > 0.5f ? yp.y : selfV.y) - (ym.w > 0.5f ? ym.y : selfV.y)) * 0.5f;
  float dvz = ((zp.w > 0.5f ? zp.z : selfV.z) - (zm.w > 0.5f ? zm.z : selfV.z)) * 0.5f;
  float divU = dvx + dvy + dvz;

  float rhoNorm = min(nSelf / max(1.0f, sim.scales.z), 8.0f);
  float pPoly = pow(rhoNorm, 1.6667f) * 0.42f;
  float compression = max(0.0f, -divU - 1.6f);
  float qShock = rhoNorm * min(compression * compression * 0.14f, 24.0f);
  gridFluid[c] = float4(selfV.xyz, (pPoly + qShock) * sim.scales.y);
}

kernel void csMgRestrict(
    device float* rhoPyr [[buffer(0)]],
    constant LevelParams& lvl [[buffer(1)]],
    uint gid [[thread_position_in_grid]]) {
  uint dDim = lvl.dims.x;
  uint total = dDim * dDim * dDim;
  if (gid >= total) return;

  uint dx = gid % dDim;
  uint dy = (gid / dDim) % dDim;
  uint dz = gid / (dDim * dDim);
  uint sDim = dDim * 2u;
  uint sx = dx * 2u, sy = dy * 2u, sz = dz * 2u;

  float sumM = 0.0f;
  for (uint oz = 0u; oz < 2u; ++oz) {
    for (uint oy = 0u; oy < 2u; ++oy) {
      uint base = lvl.dims.y + ((sz + oz) * sDim + (sy + oy)) * sDim + sx;
      sumM += rhoPyr[base] + rhoPyr[base + 1u];
    }
  }
  rhoPyr[lvl.dims.z + gid] = sumM;
}

kernel void csCoarseExact16(
    device const float* rhoPyr [[buffer(0)]],
    device float* phiOut [[buffer(1)]],
    constant LevelParams& lvl [[buffer(2)]],
    uint gid [[thread_position_in_grid]],
    uint lid [[thread_position_in_threadgroup]]) {
  threadgroup float4 shTile[256];
  float h = lvl.metric.x;
  uint ix = gid & 15u;
  uint iy = (gid >> 4u) & 15u;
  uint iz = gid >> 8u;
  float3 myPos = (float3(ix, iy, iz) + 0.5f) * h;
  // Potential at a cell's own centre: mean 1/r over a uniform cube is 2.38 / h
  float selfInvR = 2.38f / h;

  float psi = 0.0f;
  for (uint tile = 0u; tile < 4096u; tile += 256u) {
    uint q = tile + lid;
    uint qx = q & 15u, qy = (q >> 4u) & 15u, qz = q >> 8u;
    shTile[lid] = float4((float3(qx, qy, qz) + 0.5f) * h, rhoPyr[lvl.dims.y + q]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = 0u; j < 256u; ++j) {
      float4 s = shTile[j];
      float3 d = s.xyz - myPos;
      psi += s.w * ((tile + j) == gid ? selfInvR : rsqrt(max(dot(d, d), 1.0f)));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (gid < 4096u) {
    phiOut[gid] = psi;
  }
}

inline float sampleCoarseMtl(device const float* phiCoarse, int cx, int cy, int cz, int cDim) {
  cx = clamp(cx, 0, cDim - 1);
  cy = clamp(cy, 0, cDim - 1);
  cz = clamp(cz, 0, cDim - 1);
  return phiCoarse[(cz * cDim + cy) * cDim + cx];
}

kernel void csMgProlong(
    device const float* phiCoarse [[buffer(0)]],
    device float* phiFine [[buffer(1)]],
    constant LevelParams& lvl [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  uint fDim = lvl.dims.x;
  uint total = fDim * fDim * fDim;
  if (gid >= total) return;

  uint fx = gid % fDim;
  uint fy = (gid / fDim) % fDim;
  uint fz = gid / (fDim * fDim);
  int cDim = int(fDim / 2u);

  float3 cCoord = (float3(fx, fy, fz) + 0.5f) * 0.5f - 0.5f;
  int3 c0 = int3(floor(cCoord));
  float3 t = cCoord - float3(c0);

  float c000 = sampleCoarseMtl(phiCoarse, c0.x,     c0.y,     c0.z,     cDim);
  float c100 = sampleCoarseMtl(phiCoarse, c0.x + 1, c0.y,     c0.z,     cDim);
  float c010 = sampleCoarseMtl(phiCoarse, c0.x,     c0.y + 1, c0.z,     cDim);
  float c110 = sampleCoarseMtl(phiCoarse, c0.x + 1, c0.y + 1, c0.z,     cDim);
  float c001 = sampleCoarseMtl(phiCoarse, c0.x,     c0.y,     c0.z + 1, cDim);
  float c101 = sampleCoarseMtl(phiCoarse, c0.x + 1, c0.y,     c0.z + 1, cDim);
  float c011 = sampleCoarseMtl(phiCoarse, c0.x,     c0.y + 1, c0.z + 1, cDim);
  float c111 = sampleCoarseMtl(phiCoarse, c0.x + 1, c0.y + 1, c0.z + 1, cDim);

  float c00 = mix(c000, c100, t.x);
  float c10 = mix(c010, c110, t.x);
  float c01 = mix(c001, c101, t.x);
  float c11 = mix(c011, c111, t.x);
  phiFine[gid] = mix(mix(c00, c10, t.y), mix(c01, c11, t.y), t.z);
}

kernel void csPoissonJacobi(
    device const float* rhoPyr [[buffer(0)]],
    device const float* phiIn [[buffer(1)]],
    device float* phiOut [[buffer(2)]],
    constant LevelParams& lvl [[buffer(3)]],
    uint gid [[thread_position_in_grid]]) {
  uint dim = lvl.dims.x;
  uint total = dim * dim * dim;
  if (gid >= total) return;

  uint ix = gid % dim;
  uint iy = (gid / dim) % dim;
  uint iz = gid / (dim * dim);
  if (ix == 0u || ix == dim - 1u || iy == 0u || iy == dim - 1u || iz == 0u || iz == dim - 1u) {
    phiOut[gid] = phiIn[gid];
    return;
  }
  uint sy = dim, sz = dim * dim;
  float sumNb = phiIn[gid - 1u] + phiIn[gid + 1u] +
                phiIn[gid - sy] + phiIn[gid + sy] +
                phiIn[gid - sz] + phiIn[gid + sz];
  float src = 12.5663706f * rhoPyr[lvl.dims.y + gid] / lvl.metric.x;
  phiOut[gid] = mix(phiIn[gid], (sumNb + src) * (1.0f / 6.0f), 0.86f);
}

inline float hash11Mtl(float p) {
  p = fract(p * 0.1031f);
  p *= p + 33.33f;
  p *= p + p;
  return fract(p);
}

kernel void csParticleStep(
    device float4* positions [[buffer(0)]],
    device float4* velocities [[buffer(1)]],
    constant GpuBody* bodies [[buffer(2)]],
    device const float4* gridFluid [[buffer(3)]],
    device const float* phi128 [[buffer(4)]],
    constant SimParams& sim [[buffer(5)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= sim.counts.x) return;

  float4 p = positions[gid];
  float4 v = velocities[gid];
  uint bodyCount = min(64u, sim.counts.y);
  float dt = sim.hubAndDt.w;
  float3 hubPos = sim.hubAndDt.xyz;
  float soft2 = sim.extra.x;
  float simTime = sim.scales.w;

  float3 acc = float3(0.0f);
  int capturedBh = -1;
  float minStarR2 = 1e12f;

  for (uint i = 0u; i < bodyCount; ++i) {
    GpuBody b = bodies[i];
    float3 d = b.posGm.xyz - p.xyz;
    float d2 = dot(d, d);
    float r2 = d2 + soft2;
    float invR = rsqrt(r2);
    float invR3 = invR * invR * invR;

    bool isBh = (b.velType.w > 0.5f && b.velType.w < 1.5f);
    float horizonR = isBh ? max(10.0f, b.colorRad.w * 1.18f) : max(4.5f, b.colorRad.w * 0.65f);
    if (d2 < horizonR * horizonR) {
      if (isBh) capturedBh = int(i);
      else minStarR2 = d2;
    }

    float pnBoost = 1.0f + clamp(b.posGm.w * invR * 0.00022f, 0.0f, 0.65f);
    acc += d * (b.posGm.w * invR3 * pnBoost);

    if (isBh && d2 < 22000.0f) {
      float3 spinDir = normalize(b.spinExtra.xyz + float3(0.0f, 0.0f, 1e-4f));
      float3 relVel = v.xyz - b.velType.xyz;
      // Gravitomagnetic dipole: repels prograde equatorial orbits, attracts retrograde ones
      float3 rHat = d * rsqrt(max(d2, 1e-4f));
      float3 dipole = 3.0f * dot(spinDir, rHat) * rHat - spinDir;
      acc += cross(dipole, relVel) * (b.spinExtra.w * b.posGm.w * invR3 * 0.045f);
    }
  }

  float shockHeatAdd = 0.0f;
  float invH = sim.gridOriginInvH.w;
  float3 gc = (p.xyz - sim.gridOriginInvH.xyz) * invH;
  int3 ic = int3(floor(gc));
  if (all(ic >= int3(2)) && all(ic < int3(126))) {
    int c = (ic.z * 128 + ic.y) * 128 + ic.x;
    float inv2H = 0.5f * invH;

    if (sim.counts.z != 0u) {
      float3 gSelf = float3((phi128[c + 1] - phi128[c - 1]) * inv2H,
                            (phi128[c + 128] - phi128[c - 128]) * inv2H,
                            (phi128[c + 16384] - phi128[c - 16384]) * inv2H);
      acc += clamp(gSelf, float3(-180.0f), float3(180.0f));
    }
    if (sim.counts.w != 0u) {
      float4 flSelf = gridFluid[c];
      float3 gradP = float3((gridFluid[c + 1].w - gridFluid[c - 1].w) * inv2H,
                            (gridFluid[c + 128].w - gridFluid[c - 128].w) * inv2H,
                            (gridFluid[c + 16384].w - gridFluid[c - 16384].w) * inv2H);
      acc -= clamp(gradP * 0.90f, float3(-16.0f), float3(16.0f));
      float3 dvFluid = flSelf.xyz - v.xyz;
      float dvMag2 = dot(dvFluid, dvFluid);
      if (flSelf.w > 0.25f) {
        float shockFactor = clamp((flSelf.w - 0.6f) * 0.18f, 0.0f, 1.0f);
        float visc = clamp(0.45f * dt * (0.25f + shockFactor), 0.0f, 0.16f);
        v.xyz += dvFluid * visc;
        if (shockFactor > 0.05f || dvMag2 > 420.0f) {
          shockHeatAdd = clamp(shockFactor * 1.45f + max(0.0f, dvMag2 - 420.0f) * 0.0014f, 0.0f, 2.2f) * dt * 2.6f;
        }
      }
    }
  }

  float baseTemp = clamp(length(v.xyz) * 0.018f, 0.08f, 0.95f);
  v.w = min(4.0f, max(baseTemp, v.w * exp(-dt * 0.42f) + shockHeatAdd));

  float3 relHub = p.xyz - hubPos;
  bool escaped = dot(relHub, relHub) > 8500000.0f;

  if (capturedBh >= 0) {
    GpuBody bh = bodies[capturedBh];
    float h1 = hash11Mtl(float(gid) * 0.173f + simTime * 13.7f);
    float h2 = hash11Mtl(float(gid) * 0.719f + simTime * 7.3f);
    if (h1 < 0.25f) {
      float3 axis = normalize(bh.spinExtra.xyz + float3(0.0f, 0.0f, 1e-4f));
      float pole = (h1 < 0.125f) ? 1.0f : -1.0f;
      float3 o1 = normalize(abs(axis.z) < 0.9f ? cross(axis, float3(0, 0, 1)) : cross(axis, float3(1, 0, 0)));
      float3 o2 = cross(axis, o1);
      float ang = h2 * 6.2831853f;
      float rCol = 2.5f + 4.0f * fract(h1 * 31.7f);
      float3 ringOff = (o1 * cos(ang) + o2 * sin(ang)) * rCol;
      float jetSpeed = clamp(sqrt(max(4000.0f, bh.posGm.w) / max(10.0f, bh.colorRad.w)) * 2.35f, 72.0f, 185.0f);

      p.xyz = bh.posGm.xyz + axis * (pole * (bh.colorRad.w * 1.30f + 5.0f)) + ringOff;
      v.xyz = bh.velType.xyz + axis * (pole * jetSpeed) + cross(axis, ringOff) * (pole * 1.8f);
      v.w = 3.4f;
      p.w = 2.0f * pole;
    } else {
      float r = mix(max(135.0f, bh.colorRad.w * 4.2f), 420.0f, h2);
      float ang = h1 * 15.70796f;
      float vc = sqrt(max(500.0f, bh.posGm.w) / r);
      p.xyz = bh.posGm.xyz + float3(cos(ang) * r, sin(ang) * r, (h2 - 0.5f) * 14.0f);
      v.xyz = bh.velType.xyz + float3(-sin(ang) * vc, cos(ang) * vc, 0.0f);
      v.w = 0.35f;
      p.w = 1.0f;
    }
  } else if (escaped || minStarR2 < 20.0f) {
    float h1 = hash11Mtl(float(gid) * 0.317f + simTime);
    float h2 = hash11Mtl(float(gid) * 0.913f - simTime);
    // Body 1 is galaxy B's core only while it is a black hole (not after a merger or in other presets)
    bool hasCoreB = bodyCount > 1u && bodies[1].velType.w > 0.5f && bodies[1].velType.w < 1.5f;
    uint anchor = (hasCoreB && p.w < 0.0f) ? 1u : 0u;
    float3 cPos = (bodyCount > 0u) ? bodies[anchor].posGm.xyz : hubPos;
    float3 cVel = (bodyCount > 0u) ? bodies[anchor].velType.xyz : float3(0.0f);
    float gm = (bodyCount > 0u) ? max(1500.0f, bodies[anchor].posGm.w) : 18000.0f;
    float r = mix(65.0f, 360.0f, h1);
    float ang = h2 * 6.2831853f;
    float vc = sqrt(gm / r);
    p.xyz = cPos + float3(cos(ang) * r, sin(ang) * r, (h1 - 0.5f) * 14.0f);
    v.xyz = cVel + float3(-sin(ang) * vc, cos(ang) * vc, 0.0f);
    v.w = 0.3f;
  } else {
    v.xyz += acc * dt;
    p.xyz += v.xyz * dt;
    if (abs(p.w) > 1.5f && v.w < 1.2f) p.w = sign(p.w);
  }

  positions[gid] = p;
  velocities[gid] = v;
}

kernel void csSupernovaBlast(
    device const float4* positions [[buffer(0)]],
    device float4* velocities [[buffer(1)]],
    constant BlastParams& blast [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  if (gid >= uint(blast.growthCount.y + 0.5f)) return;
  float3 d = positions[gid].xyz - blast.centerRad.xyz;
  float rad = blast.centerRad.w;
  float growth = blast.growthCount.x;
  float r = length(d);
  if (r > rad || r < 1e-3f) return;

  // Sedov-Taylor interior: replace the radial velocity with one proportional to radius
  float3 dir = d / r;
  float4 v = velocities[gid];
  v.xyz += dir * (growth * r - dot(v.xyz, dir));

  // Shock heating scales with speed squared; the floor just keeps the front visible (artistic)
  float s = growth * rad / 118.0f;
  float heat = 4.0f * min(1.0f, s * s);
  if (r > 0.8f * rad) heat = max(heat, 1.2f);
  v.w = max(v.w, heat);
  velocities[gid] = v;
}

// ============================================================================
// 2. METAL RENDER PIPELINES
// ============================================================================
struct FullscreenOut {
  float4 pos [[position]];
  float2 uv;
  float2 ndc;
};

vertex FullscreenOut vsFullscreen(uint vid [[vertex_id]]) {
  const float2 corners[3] = {float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f)};
  float2 c = corners[vid];
  FullscreenOut out;
  out.pos = float4(c, 0.9999f, 1.0f);
  out.ndc = c;
  out.uv = float2(c.x * 0.5f + 0.5f, 0.5f - c.y * 0.5f); // Metal texture top-left origin!
  return out;
}

inline float hash13Mtl(float3 p3) {
  p3 = fract(p3 * 0.1031f);
  p3 += dot(p3, p3.zyx + 31.32f);
  return fract((p3.x + p3.y) * p3.z);
}

inline float noise3Mtl(float3 x) {
  float3 i = floor(x);
  float3 f = fract(x);
  float3 u = f * f * (3.0f - 2.0f * f);
  return mix(
    mix(mix(hash13Mtl(i), hash13Mtl(i + float3(1,0,0)), u.x),
        mix(hash13Mtl(i + float3(0,1,0)), hash13Mtl(i + float3(1,1,0)), u.x), u.y),
    mix(mix(hash13Mtl(i + float3(0,0,1)), hash13Mtl(i + float3(1,0,1)), u.x),
        mix(hash13Mtl(i + float3(0,1,1)), hash13Mtl(i + float3(1,1,1)), u.x), u.y), u.z);
}

inline float evalSheetZMtl(float2 xy, float baseZ, constant GpuBody* bodies, int bodyCount) {
  float sink = 0.0f;
  for (int i = 0; i < bodyCount; ++i) {
    float2 d = xy - bodies[i].posGm.xy;
    float w = clamp(log(max(1.5f, bodies[i].posGm.w)) * 0.35f, 0.3f, 7.2f);
    float boost = (bodies[i].velType.w > 0.5f && bodies[i].velType.w < 1.5f) ? 1.55f : 1.0f;
    sink += (28.0f * w * boost) * rsqrt(dot(d, d) + 460.0f);
  }
  return baseZ - min(290.0f, sink);
}

inline float3 sampleDeepCosmosMtl(float3 lDir, float uTime) {
  float3 galN = normalize(float3(0.24f, -0.38f, 0.89f));
  float band = exp(-pow(abs(dot(lDir, galN)), 2.0f) * 14.0f);
  float neb1 = noise3Mtl(lDir * 5.0f + float3(0.0f, 0.0f, uTime * 0.008f));
  float neb2 = noise3Mtl(lDir * 11.5f - float3(uTime * 0.005f, 0.0f, 0.0f));
  float3 col = float3(0.004f, 0.006f, 0.018f) +
               float3(0.045f, 0.068f, 0.165f) * band * smoothstep(0.22f, 0.85f, neb1) +
               float3(0.09f, 0.035f, 0.08f) * band * smoothstep(0.45f, 0.92f, neb2);

  const float scales[2] = {84.0f, 186.0f};
  for (int l = 0; l < 2; ++l) {
    float3 sp = lDir * scales[l];
    float3 cell = floor(sp);
    float3 lp = fract(sp) - 0.5f;
    float rnd = hash13Mtl(cell + float(l) * 19.7f);
    float th = (l == 0) ? 0.970f : 0.985f;
    if (rnd > th) {
      float3 jit = (float3(hash13Mtl(cell + 3.1f), hash13Mtl(cell + 8.3f), hash13Mtl(cell + 4.7f)) - 0.5f) * 0.55f;
      float d = length(lp - jit);
      float core = exp(-d * d * ((l == 0) ? 54.0f : 88.0f));
      float3 tint = mix(float3(0.62f, 0.78f, 1.0f), float3(1.0f, 0.86f, 0.62f), fract(rnd * 37.3f));
      col += tint * core * ((l == 0) ? 2.5f : 1.5f) * ((rnd - th) / (1.0f - th));
    }
  }
  return col;
}

// ---- Kerr null geodesics in Cartesian Kerr-Schild coordinates (exact for one hole; several are superposed) ----
struct KerrHole {
  float3 pos;
  float3 axis;
  float rs;    // 2M
  float a;     // spin length, negated: rays are traced backwards in time from the camera
  float rPlus; // horizon radius
};

// Boyer-Lindquist radius of world point x
float kerrRadius(KerrHole h, float3 x) {
  float3 X = x - h.pos;
  float z = dot(X, h.axis);
  float R2 = dot(X, X) - h.a * h.a;
  return sqrt(max(1e-4f, 0.5f * (R2 + sqrt(R2 * R2 + 4.0f * h.a * h.a * z * z))));
}

// Metric is eta + f l l; returns f and the null vector l
float kerrSchild(KerrHole h, float3 x, thread float3& l) {
  float3 X = x - h.pos;
  float z = dot(X, h.axis);
  float r = kerrRadius(h, x);
  float r2 = r * r;
  l = (r * (X - z * h.axis) + h.a * cross(X, h.axis)) / (r2 + h.a * h.a) + h.axis * (z / r);
  return h.rs * r2 * r / (r2 * r2 + h.a * h.a * z * z);
}

// Hamilton's equations for a photon with momentum p and energy E
void kerrDeriv(thread const KerrHole* holes, int bhCount, float3 x, float3 p, float E, thread float3& dx, thread float3& dp) {
  dx = p;
  dp = float3(0.0f);
  for (int k = 0; k < bhCount; ++k) {
    KerrHole h = holes[k];
    float a = h.a, a2 = a * a;
    float3 X = x - h.pos;
    float z = dot(X, h.axis);
    float R2 = dot(X, X) - a2;
    float D = max(1e-4f, sqrt(R2 * R2 + 4.0f * a2 * z * z));
    float r2 = max(1e-4f, 0.5f * (R2 + D));
    float r = sqrt(r2);
    float Q = r2 * r2 + a2 * z * z;
    float d = r2 + a2;
    float f = h.rs * r2 * r / Q;

    float3 perp = X - z * h.axis;
    float3 swirl = cross(X, h.axis);
    float pz = dot(p, h.axis);
    float pPerp = dot(p, perp);
    float N = r * pPerp + a * dot(p, swirl);
    float3 l = (r * perp + a * swirl) / d + h.axis * (z / r);
    float L = E + N / d + z * pz / r;

    float3 gradR = (r2 * X + a2 * z * h.axis) / (r * D);
    float3 gradF = (f / r) * (3.0f - 4.0f * r2 * r2 / Q) * gradR - h.axis * (2.0f * a2 * z * f / Q);
    float3 gradLp = (pPerp * gradR + r * (p - pz * h.axis) + a * cross(h.axis, p)) / d
                - gradR * (2.0f * r * N / (d * d)) + h.axis * (pz / r) - gradR * (z * pz / r2);
    dx -= f * L * l;
    dp += 0.5f * L * L * gradF + f * L * gradLp;
  }
}

fragment float4 fsKerrSpacetimeBg(
    FullscreenOut in [[stage_in]],
    constant CameraUniforms& cam [[buffer(0)]],
    constant GpuBody* bodies [[buffer(1)]]) {
  float3 camEye = cam.camEyeTime.xyz;
  float uTime = cam.camEyeTime.w;
  float3 hubPos = cam.hubBodyCount.xyz;
  int bodyCount = min(64, int(cam.hubBodyCount.w + 0.5f));
  int showGrid = int(cam.viewportOpts.z + 0.5f);
  int kerrMode = int(cam.viewportOpts.w + 0.5f);

  float4 farClip = cam.invViewProj * float4(in.ndc, 1.0f, 1.0f);
  float3 farWorld = farClip.xyz / max(1e-6f, abs(farClip.w));
  float3 rd = normalize(farWorld - camEye);

  int bhIndices[8];
  int bhCount = 0;
  float minImpactRatio = 1e9f;
  float entryT = 1e9f;

  for (int i = 0; i < bodyCount; ++i) {
    if (bodies[i].velType.w > 0.5f && bodies[i].velType.w < 1.5f && bhCount < 8) {
      bhIndices[bhCount++] = i;
      float3 toB = bodies[i].posGm.xyz - camEye;
      float tp = dot(toB, rd);
      if (tp > 0.0f) {
        float rs = clamp(bodies[i].colorRad.w * 1.18f, 8.0f, 36.0f);
        float b = length(camEye + rd * tp - bodies[i].posGm.xyz);
        minImpactRatio = min(minImpactRatio, b / rs);
        float sphereR = rs * 13.5f;
        if (b < sphereR) {
          entryT = min(entryT, max(2.0f, tp - sqrt(max(0.0f, sphereR * sphereR - b * b))));
        }
      }
    }
  }

  float3 accumPlasma = float3(0.0f);
  float transmittance = 1.0f;
  bool swallowed = false;
  float3 rayDir = rd;

  if (kerrMode > 0 && bhCount > 0 && minImpactRatio < 13.5f) {
    int maxSteps = (kerrMode >= 2) ? 54 : 30;
    float maxStride = (kerrMode >= 2) ? 0.95f : 1.5f; // in units of Rs
    KerrHole holes[8];
    for (int k = 0; k < bhCount; ++k) {
      GpuBody bh = bodies[bhIndices[k]];
      float rs = clamp(bh.colorRad.w * 1.18f, 8.0f, 36.0f);
      float aSpin = clamp(bh.spinExtra.w, 0.0f, 0.96f);
      holes[k].pos = bh.posGm.xyz;
      holes[k].axis = normalize(bh.spinExtra.xyz + float3(0.0f, 0.0f, 1e-4f));
      holes[k].rs = rs;
      holes[k].a = -0.5f * aSpin * rs;
      holes[k].rPlus = 0.5f * rs * (1.0f + sqrt(1.0f - aSpin * aSpin));
    }

    // Photon momentum p and energy E such that the starting velocity points along the pixel ray
    float3 rayPos = camEye + rd * entryT;
    float sF = 0.0f, sFk = 0.0f, sFkk = 0.0f;
    float3 l;
    for (int k = 0; k < bhCount; ++k) {
      float f = kerrSchild(holes[k], rayPos, l);
      float lk = dot(l, rd);
      sF += f; sFk += f * lk; sFkk += f * lk * lk;
    }
    float qa = max(0.05f, 1.0f - sF);
    float vt = (sFk + sqrt(sFk * sFk + qa * (1.0f + sFkk))) / qa;
    float3 p = rd;
    float E = vt;
    for (int k = 0; k < bhCount; ++k) {
      float f = kerrSchild(holes[k], rayPos, l);
      float L = vt + dot(l, rd);
      p += f * L * l;
      E -= f * L;
    }

    for (int step = 0; step < maxSteps; ++step) {
      float nearestRatio = 1e9f;
      float nearestR = 0.0f;
      int near = 0;
      for (int k = 0; k < bhCount; ++k) {
        float r = kerrRadius(holes[k], rayPos);
        if (r <= 1.02f * holes[k].rPlus) swallowed = true;
        if (r / holes[k].rs < nearestRatio) { nearestRatio = r / holes[k].rs; nearestR = r; near = k; }
      }
      // A ray still circling close to a hole when the budget ends is captured, not background
      if (step == maxSteps - 1 && nearestRatio < 1.6f) swallowed = true;
      if (swallowed) { transmittance = 0.0f; break; }

      // RK4 step, sized by distance to the nearest horizon
      float3 v1, v2, v3, v4, f1, f2, f3, f4;
      kerrDeriv(holes, bhCount, rayPos, p, E, v1, f1);
      float stride = clamp(0.6f * (nearestR - 0.6f * holes[near].rPlus), 0.03f * holes[near].rs, maxStride * holes[near].rs);
      float h = stride / max(1e-4f, length(v1));
      kerrDeriv(holes, bhCount, rayPos + 0.5f * h * v1, p + 0.5f * h * f1, E, v2, f2);
      kerrDeriv(holes, bhCount, rayPos + 0.5f * h * v2, p + 0.5f * h * f2, E, v3, f3);
      kerrDeriv(holes, bhCount, rayPos + h * v3, p + h * f3, E, v4, f4);
      float3 nextPos = rayPos + (h / 6.0f) * (v1 + 2.0f * v2 + 2.0f * v3 + v4);
      p += (h / 6.0f) * (f1 + 2.0f * f2 + 2.0f * f3 + f4);

      // Volumetric disk: 3 samples per segment so long steps cannot jump over it
      float3 seg = nextPos - rayPos;
      float ds = length(seg) / 3.0f;
      rayDir = normalize(seg);
      for (int sub = 0; sub < 3; ++sub) {
      float3 segMid = rayPos + seg * ((float(sub) + 0.5f) / 3.0f);
      for (int k = 0; k < bhCount; ++k) {
        GpuBody bh = bodies[bhIndices[k]];
        float rs = clamp(bh.colorRad.w * 1.18f, 8.0f, 36.0f);
        float3 sAxis = normalize(bh.spinExtra.xyz + float3(0.0f, 0.0f, 1e-4f));
        float aSpin = clamp(bh.spinExtra.w, 0.0f, 0.96f);

        float3 rel = segMid - bh.posGm.xyz;
        float r = length(rel);
        float zEq = dot(rel, sAxis);
        float3 eqVec = rel - sAxis * zEq;
        float rhoEq = length(eqVec);
        float rIsco = rs * mix(2.4f, 1.38f, aSpin);
        float rOuter = rs * 6.4f;

        if (rhoEq > rIsco * 0.88f && rhoEq < rOuter) {
          float flareH = rs * (0.14f + 0.16f * ((rhoEq - rIsco) / max(1.0f, rOuter - rIsco)));
          float vFade = exp(-(zEq * zEq) / max(0.5f, flareH * flareH));
          if (vFade > 0.015f) {
            float radNorm = clamp((rhoEq - rIsco) / max(1.0f, rOuter - rIsco), 0.0f, 1.0f);
            float rFade = smoothstep(0.0f, 0.10f, radNorm) * (1.0f - smoothstep(0.55f, 1.0f, radNorm));
            float3 o1 = normalize(abs(sAxis.z) < 0.9f ? cross(sAxis, float3(0, 0, 1)) : cross(sAxis, float3(1, 0, 0)));
            float3 o2 = cross(sAxis, o1);
            float phi = atan2(dot(eqVec, o2), dot(eqVec, o1));
            float omega = 1.6f * pow(rs / max(rs, rhoEq), 1.35f);
            float sp = phi - uTime * omega + log(max(1.0f, rhoEq)) * 3.8f;
            float mri = 0.52f + 0.48f * noise3Mtl(float3(cos(sp) * 3.2f, sin(sp) * 3.2f, rhoEq * 0.09f - uTime * 0.45f));
            float rings = 0.72f + 0.28f * sin(rhoEq * 0.85f - sp * 2.0f);

            float3 orbDir = normalize(cross(sAxis, eqVec + float3(1e-4f)));
            float beta = clamp(sqrt(0.52f * rs / max(0.5f * rs, rhoEq - 0.35f * aSpin * rs)), 0.08f, 0.70f);
            float gamma = rsqrt(1.0f - beta * beta);
            float doppler = 1.0f / (gamma * (1.0f + beta * dot(orbDir, rayDir)));
            float gravRed = sqrt(clamp(1.0f - 0.86f * rs / max(rs * 0.9f, r), 0.10f, 1.0f));
            float shift = doppler * gravRed;
            float beam = clamp(pow(shift, 3.1f), 0.12f, 8.5f);

            float3 pCol = mix(float3(0.92f, 0.20f, 0.05f), float3(1.00f, 0.66f, 0.22f), clamp((shift - 0.55f) * 1.35f, 0.0f, 1.0f));
            pCol = mix(pCol, float3(0.58f, 0.84f, 1.00f), clamp((shift - 1.15f) * 0.95f, 0.0f, 0.88f));

            float dens = vFade * rFade * mri * rings * 0.095f * (ds / max(4.0f, rs * 0.35f));
            accumPlasma += transmittance * pCol * (dens * beam * 3.6f);
            transmittance *= exp(-dens * 0.85f);
          }
        }
      }
      }
      rayPos = nextPos;
      if (transmittance < 0.015f || (nearestRatio > 14.5f && step > 10)) break;
    }
    if (!swallowed) {
      float3 vEnd, fEnd;
      kerrDeriv(holes, bhCount, rayPos, p, E, vEnd, fEnd);
      rayDir = normalize(vEnd);
    }
  } else {
    float3 deflect = float3(0.0f);
    for (int i = 0; i < bodyCount; ++i) {
      float3 bPos = bodies[i].posGm.xyz;
      float3 toB = bPos - camEye;
      float tp = dot(toB, rd);
      if (tp > 0.0f) {
        float3 cl = camEye + rd * tp - bPos;
        float b2 = dot(cl, cl);
        float w = clamp(log(max(1.5f, bodies[i].posGm.w)) * 0.38f, 0.25f, 6.8f);
        float rEin = bodies[i].colorRad.w * (1.2f + 0.45f * w);
        deflect -= normalize(cl + float3(1e-4f)) * (w * 26.0f / (b2 + rEin * rEin + 85.0f));
      }
    }
    rayDir = normalize(rd + deflect * 0.25f);
  }

  float3 col = accumPlasma;
  if (!swallowed && transmittance > 0.005f) {
    float3 bg = sampleDeepCosmosMtl(rayDir, uTime);
    if (showGrid != 0 && abs(rayDir.z) > 0.022f) {
      float baseZ = hubPos.z - 24.0f;
      float tHit = (baseZ - camEye.z) / rayDir.z;
      if (tHit > 4.0f && tHit < 4600.0f) {
        for (int it = 0; it < 5; ++it) {
          float2 xy = camEye.xy + rayDir.xy * tHit;
          float hz = evalSheetZMtl(xy, baseZ, bodies, bodyCount);
          tHit -= ((camEye.z + rayDir.z * tHit) - hz) / rayDir.z * 0.72f;
        }
        float3 hitP = camEye + rayDir * tHit;
        float fz = evalSheetZMtl(hitP.xy, baseZ, bodies, bodyCount);
        float2 rel = hitP.xy - hubPos.xy;
        float rad = length(rel);
        float fade = 1.0f - smoothstep(480.0f, 920.0f, rad);
        if (tHit > 4.0f && abs(hitP.z - fz) < 13.0f && fade > 0.005f) {
          float pxW = max(0.85f, tHit * 0.0016f);
          float ringD = abs(fract(rad / 58.0f + 0.5f) - 0.5f) * 58.0f;
          float ringL = 1.0f - smoothstep(pxW * 0.35f, pxW * 1.35f, ringD);
          float ang = atan2(rel.y, rel.x);
          float arcS = max(6.0f, 6.2831853f * rad / 16.0f);
          float spkD = abs(fract((ang / 6.2831853f) * 16.0f + 0.5f) - 0.5f) * arcS;
          float spkL = (1.0f - smoothstep(pxW * 0.35f, pxW * 1.3f, spkD)) * smoothstep(20.0f, 48.0f, rad);
          float cxD = abs(fract(rel.x / 68.0f + 0.5f) - 0.5f) * 68.0f;
          float cyD = abs(fract(rel.y / 68.0f + 0.5f) - 0.5f) * 68.0f;
          float cartL = (1.0f - smoothstep(pxW * 0.3f, pxW * 1.25f, min(cxD, cyD))) * 0.48f;
          float pat = max(max(ringL * 0.9f, spkL * 0.72f), cartL);
          float sinkAmt = clamp((baseZ - fz) * 0.013f, 0.0f, 2.0f);
          float3 gridCol = mix(float3(0.22f, 0.32f, 0.78f), float3(0.98f, 0.68f, 0.24f), clamp(sinkAmt * 0.55f, 0.0f, 1.0f));
          bg += gridCol * fade * (pat * (0.28f + 0.55f * sinkAmt) + 0.02f * sinkAmt);
        }
      }
    }
    col += transmittance * bg;
  }
  return float4(col, 1.0f);
}

// Particles (Native Metal Point Primitives!)
struct ParticleOut {
  float4 pos [[position]];
  float  ptSize [[point_size]];
  float3 color;
};

vertex ParticleOut vsParticles(
    uint vid [[vertex_id]],
    device const float4* positions [[buffer(0)]],
    device const float4* velocities [[buffer(1)]],
    constant CameraUniforms& cam [[buffer(2)]],
    constant SimParams& sim [[buffer(3)]]) {
  float4 p = positions[vid];
  float4 v = velocities[vid];
  float4 clip = cam.viewProj * float4(p.xyz, 1.0f);

  ParticleOut out;
  out.pos = clip;
  float temp = clamp(v.w, 0.0f, 4.0f);
  bool isJet = abs(p.w) > 1.5f;
  float sizeBoost = isJet ? 1.45f : (1.0f + clamp(temp - 1.0f, 0.0f, 2.5f) * 0.25f);
  out.ptSize = clamp((sim.extra.z * sizeBoost) / max(32.0f, clip.w), 1.2f, 5.4f) * sim.display.x;

  float3 viewDir = normalize(p.xyz - cam.camEyeTime.xyz);
  float doppler = clamp(-dot(normalize(v.xyz + float3(1e-4f)), viewDir), -1.0f, 1.0f);

  float3 coolDust = (p.w < -0.5f) ? float3(0.28f, 0.48f, 1.0f) : float3(1.0f, 0.44f, 0.12f);
  float3 warmStar = (p.w < -0.5f) ? float3(0.52f, 0.78f, 1.0f) : float3(1.0f, 0.80f, 0.42f);
  float3 shockCyan = float3(0.08f, 0.82f, 1.0f);
  float3 xrayViolet = float3(0.68f, 0.28f, 1.0f);

  float3 base = mix(coolDust, warmStar, clamp(temp * 0.75f, 0.0f, 1.0f));
  base = mix(base, float3(0.24f, 0.72f, 1.0f), clamp(doppler * 0.42f + 0.10f, 0.0f, 0.68f));
  if (temp > 1.15f) base = mix(base, shockCyan, clamp((temp - 1.15f) * 0.65f, 0.0f, 0.92f));
  if (temp > 2.35f) base = mix(base, xrayViolet, clamp((temp - 2.35f) * 0.55f, 0.0f, 0.85f));

  float beaming = 1.0f + doppler * 0.42f;
  float lum = (0.16f + min(temp, 1.5f) * 0.18f + max(0.0f, temp - 1.5f) * 0.16f) * beaming * sim.extra.w;
  out.color = base * lum;
  return out;
}

fragment float4 fsParticles(ParticleOut in [[stage_in]], float2 ptCoord [[point_coord]]) {
  float2 c = ptCoord * 2.0f - 1.0f;
  float r2 = dot(c, c);
  if (r2 > 1.0f) discard_fragment();
  float falloff = exp(-r2 * 3.3f);
  return float4(in.color * falloff, falloff);
}

// 3D Spheres
struct SphereVert {
  packed_float3 pos;
  packed_float3 normal;
};
static_assert(sizeof(SphereVert) == 24, "SphereVert layout");

struct SphereOut {
  float4 pos [[position]];
  float3 worldPos;
  float3 normal;
  uint   bodyIdx [[flat]];
};

vertex SphereOut vsSphere(
    uint vid [[vertex_id]],
    uint iid [[instance_id]],
    device const SphereVert* verts [[buffer(0)]],
    constant CameraUniforms& cam [[buffer(1)]],
    constant GpuBody* bodies [[buffer(2)]]) {
  GpuBody b = bodies[iid];
  bool isBh = (b.velType.w > 0.5f && b.velType.w < 1.5f);
  float r = isBh ? clamp(b.colorRad.w * 1.12f, 7.5f, 34.0f) : max(2.2f, b.colorRad.w);
  float3 lp = float3(verts[vid].pos);
  float3 wp = b.posGm.xyz + lp * r;

  SphereOut out;
  out.pos = cam.viewProj * float4(wp, 1.0f);
  out.worldPos = wp;
  out.normal = normalize(float3(verts[vid].normal));
  out.bodyIdx = iid;
  return out;
}

fragment float4 fsSphere(
    SphereOut in [[stage_in]],
    constant CameraUniforms& cam [[buffer(0)]],
    constant GpuBody* bodies [[buffer(1)]]) {
  GpuBody b = bodies[in.bodyIdx];
  float3 n = normalize(in.normal);
  float3 v = normalize(cam.camEyeTime.xyz - in.worldPos);
  float ndotv = clamp(dot(n, v), 0.0f, 1.0f);
  float3 baseCol = b.colorRad.rgb;
  float bType = b.velType.w;
  float uTime = cam.camEyeTime.w;
  int bodyCount = min(64, int(cam.hubBodyCount.w + 0.5f));

  if (bType > 0.5f && bType < 1.5f) {
    float photonRing = pow(1.0f - ndotv, 8.5f);
    float3 ringCol = mix(float3(1.0f, 0.72f, 0.28f), float3(0.75f, 0.90f, 1.0f), 0.45f) * photonRing * 5.2f;
    return float4(ringCol, 1.0f);
  }
  if (bType > 1.5f && bType < 2.5f) {
    float pulse = 0.85f + 0.35f * sin(uTime * 22.0f + float(in.bodyIdx));
    return float4(float3(0.55f, 0.95f, 1.0f) * 5.5f * pulse + float3(0.25f, 0.65f, 1.0f) * pow(1.0f - ndotv, 1.8f) * 3.5f, 1.0f);
  }
  if (b.posGm.w > 2000.0f || bType < 0.5f) {
    float gran = 0.5f + 0.5f * sin(n.x * 13.0f + uTime * 1.4f) * cos(n.y * 13.0f - uTime * 1.1f);
    float3 core = mix(baseCol * 1.8f, float3(1.0f, 0.96f, 0.86f) * 4.2f, pow(ndotv, 0.65f));
    float3 limb = pow(1.0f - ndotv, 2.2f) * baseCol * 2.8f;
    return float4(core * (0.9f + 0.25f * gran) + limb, 1.0f);
  }

  float3 diff = float3(0.18f) * baseCol;
  for (int i = 0; i < bodyCount; ++i) {
    if (i == int(in.bodyIdx) || bodies[i].posGm.w <= 1500.0f) continue;
    float3 lDir = normalize(bodies[i].posGm.xyz - in.worldPos);
    float wrap = clamp((dot(n, lDir) + 0.2f) / 1.2f, 0.0f, 1.0f);
    float3 h = normalize(lDir + v);
    diff += baseCol * wrap * 1.35f + float3(0.45f) * pow(max(0.0f, dot(n, h)), 28.0f);
  }
  float bands = 0.86f + 0.24f * sin(n.z * 16.0f + float(in.bodyIdx) * 2.1f);
  float3 rim = mix(baseCol, float3(0.85f, 0.94f, 1.0f), 0.3f) * pow(1.0f - ndotv, 2.6f) * 1.1f;
  return float4(diff * bands + rim, 1.0f);
}

// 3D Instanced Ribbons
struct RibbonInst {
  float4 p0Width;
  float4 p1Glow;
  float4 color;
};
static_assert(sizeof(RibbonInst) == 48, "RibbonInst layout");

struct RibbonOut {
  float4 pos [[position]];
  float4 color;
  float2 edgeGlow;
};

vertex RibbonOut vsRibbon(
    uint vid [[vertex_id]],
    uint iid [[instance_id]],
    device const RibbonInst* insts [[buffer(0)]],
    constant CameraUniforms& cam [[buffer(1)]]) {
  const float endArr[6] = {0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 0.0f};
  const float sideArr[6] = {-1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f};
  float endT = endArr[vid];
  float side = sideArr[vid];

  RibbonInst in = insts[iid];
  float4 c0 = cam.viewProj * float4(in.p0Width.xyz, 1.0f);
  float4 c1 = cam.viewProj * float4(in.p1Glow.xyz, 1.0f);

  RibbonOut out;
  if (c0.w < 1.0f && c1.w < 1.0f) {
    out.pos = float4(2.0f, 2.0f, 2.0f, 1.0f);
    out.color = float4(0.0f);
    out.edgeGlow = float2(0.0f);
    return out;
  }
  if (c0.w < 1.0f) c0 = mix(c0, c1, (1.0f - c0.w) / max(1e-4f, c1.w - c0.w));
  else if (c1.w < 1.0f) c1 = mix(c1, c0, (1.0f - c1.w) / max(1e-4f, c0.w - c1.w));

  float2 vp = max(float2(64.0f), cam.viewportOpts.xy);
  float2 px0 = (c0.xy / c0.w) * vp * 0.5f;
  float2 px1 = (c1.xy / c1.w) * vp * 0.5f;
  float2 d = px1 - px0;
  float len = length(d);
  float2 dir = (len > 1e-3f) ? (d / len) : float2(1.0f, 0.0f);
  float2 nrm = float2(-dir.y, dir.x);

  float hw = max(1.0f, in.p0Width.w);
  float cap = (endT > 0.5f) ? 1.0f : -1.0f;
  float2 offNdc = ((nrm * (side * hw) + dir * (cap * hw * 0.25f)) * 2.0f) / vp;
  float4 bc = mix(c0, c1, endT);
  out.pos = float4(bc.xy + offNdc * bc.w, bc.z, bc.w);
  out.color = in.color;
  out.edgeGlow = float2(side, in.p1Glow.w);
  return out;
}

fragment float4 fsRibbon(RibbonOut in [[stage_in]]) {
  float d = abs(in.edgeGlow.x);
  float outer = smoothstep(1.0f, 0.14f, d);
  float core = exp(-d * d * 6.2f);
  float3 tint = mix(in.color.rgb, float3(1.0f, 0.98f, 0.94f), core * 0.38f);
  return float4(tint * (in.color.a * (outer * 0.62f + core * 0.88f) * in.edgeGlow.y), in.color.a * outer);
}

// Separable Gaussian Bloom + ACES Composite + Interactive Studio UI Overlay
inline float3 extractBrightMtl(float3 c) {
  float lum = max(c.r, max(c.g, c.b));
  float soft = clamp(lum - 0.78f + 0.4f, 0.0f, 0.8f);
  soft = (soft * soft) / 1.6f;
  float k = max(soft, lum - 0.78f) / max(lum, 1e-4f);
  return min(c * k, float3(20.0f));
}

fragment float4 fsBloomBlur(
    FullscreenOut in [[stage_in]],
    texture2d<float> srcTex [[texture(0)]],
    sampler linSamp [[sampler(0)]],
    constant CameraUniforms& cam [[buffer(0)]]) {
  const float w[5] = {0.227027f, 0.1945946f, 0.1216216f, 0.054054f, 0.016216f};
  bool bright = cam.postOpts.z > 0.5f;
  float2 stepUv = cam.postOpts.xy;

  float3 c0 = srcTex.sample(linSamp, in.uv).rgb;
  if (bright) c0 = extractBrightMtl(c0);
  float3 acc = c0 * w[0];
  for (int i = 1; i < 5; ++i) {
    float2 off = stepUv * (float(i) * 1.45f);
    float3 cp = srcTex.sample(linSamp, in.uv + off).rgb;
    float3 cn = srcTex.sample(linSamp, in.uv - off).rgb;
    if (bright) { cp = extractBrightMtl(cp); cn = extractBrightMtl(cn); }
    acc += (cp + cn) * w[i];
  }
  return float4(acc, 1.0f);
}

fragment float4 fsComposite(
    FullscreenOut in [[stage_in]],
    texture2d<float> hdrTex [[texture(0)]],
    texture2d<float> bloomTex [[texture(1)]],
    sampler linSamp [[sampler(0)]],
    constant CameraUniforms& cam [[buffer(0)]]) {
  float3 hdr = hdrTex.sample(linSamp, in.uv).rgb;
  float3 bloom = bloomTex.sample(linSamp, in.uv).rgb;
  float2 c = in.uv - 0.5f;
  float vig = clamp(1.0f - dot(c, c) * 0.36f, 0.60f, 1.0f);
  float3 x = (hdr + bloom * cam.postOpts.z) * cam.postOpts.w * vig;
  float3 mapped = clamp((x * (2.51f * x + 0.03f)) / (x * (2.43f * x + 0.59f) + 0.14f), float3(0.0f), float3(1.0f));
  return float4(pow(max(float3(0.0f), mapped), float3(1.0f / 2.2f)), 1.0f);
}

// Copies the point-resolution background into the full-resolution HDR target
fragment float4 fsCopy(
    FullscreenOut in [[stage_in]],
    texture2d<float> srcTex [[texture(0)]],
    sampler linSamp [[sampler(0)]]) {
  return srcTex.sample(linSamp, in.uv);
}

fragment float4 fsHudOverlay(
    FullscreenOut in [[stage_in]],
    texture2d<float> hudTex [[texture(0)]],
    sampler nearSamp [[sampler(0)]]) {
  return hudTex.sample(nearSamp, in.uv);
}
)METAL";

} // namespace MetalBlackwellShaders

