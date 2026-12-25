#pragma once
// Native GLSL 4.60 Shaders for BLACKWELL COSMOS v2.0 (NVIDIA GeForce RTX 5070):
//  1) 3D Particle-Mesh Multigrid Poisson Self-Gravity Solver (128^3 -> 64^3 -> 32^3 -> 16^3 direct sum, cascadic multigrid)
//  2) 3D Compressible Gas Particle-Grid Hydrodynamics & Von Neumann-Richtmyer Shock Heating
//  3) 1,048,576-Particle Relativistic Symplectic Integrator + Kerr Black Hole Accretion Polar Jets
//  4) Cataclysmic Type-II Supernova Sedov-Taylor Blastwave Compute Kernel
//  5) General Relativistic Kerr Spinning Black Hole Null-Geodesic Ray-Tracer (Interstellar Torus + Shadow)
//  6) Thermal Shock + Doppler-Beamed HDR Plasma Particle, Multi-Body Sphere, Ribbon, Bloom & ACES Shaders

namespace BlackwellShaders {

// ============================================================================
// PASS A1: Clear 128^3 Fixed-Point Mass & Momentum Grid (8,388,608 int32s)
// ============================================================================
static const char* kGridClearCs = R"GLSL(
#version 460 core
layout(local_size_x = 256) in;
layout(std430, binding = 3) writeonly buffer GridAccumBuffer {
  int gridAccum[];
};
uniform int uTotalInts;
void main() {
  uint idx = gl_GlobalInvocationID.x;
  if (idx < uint(uTotalInts)) {
    gridAccum[idx] = 0;
  }
}
)GLSL";

// ============================================================================
// PASS A2: Deposit 1,048,576 Particles into 128^3 Mass & Momentum Voxels
// ============================================================================
static const char* kGridDepositCs = R"GLSL(
#version 460 core
layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer PosBuffer {
  vec4 positions[];
};
layout(std430, binding = 1) readonly buffer VelBuffer {
  vec4 velocities[];
};
layout(std430, binding = 3) buffer GridAccumBuffer {
  int gridAccum[];
};

uniform int uParticleCount;
uniform vec3 uGridOrigin; // world min corner (e.g. hubPos - vec3(640))
uniform float uInvCellSize; // 128.0 / 1280.0 = 0.1

void main() {
  uint idx = gl_GlobalInvocationID.x;
  if (idx >= uint(uParticleCount)) return;

  vec3 p = positions[idx].xyz;
  vec3 v = clamp(velocities[idx].xyz, vec3(-350.0), vec3(350.0));

  vec3 gc = (p - uGridOrigin) * uInvCellSize;
  ivec3 ic = ivec3(floor(gc));
  if (any(lessThan(ic, ivec3(1))) || any(greaterThanEqual(ic, ivec3(127)))) return;

  int cell = (ic.z * 128 + ic.y) * 128 + ic.x;
  int base = cell * 4;
  atomicAdd(gridAccum[base + 0], 64);
  atomicAdd(gridAccum[base + 1], int(v.x * 64.0));
  atomicAdd(gridAccum[base + 2], int(v.y * 64.0));
  atomicAdd(gridAccum[base + 3], int(v.z * 64.0));
}
)GLSL";

// ============================================================================
// PASS A3: Build L0 Mass Field (128^3) + Particle-Grid Shock Pressure
// ============================================================================
static const char* kGridFluidAndL0Cs = R"GLSL(
#version 460 core
layout(local_size_x = 256) in;

layout(std430, binding = 3) readonly buffer GridAccumBuffer {
  int gridAccum[];
};
layout(std430, binding = 4) writeonly buffer GridFluidBuffer {
  vec4 gridFluid[]; // xyz = mean fluid velocity, w = polytropic + shock pressure
};
layout(std430, binding = 5) writeonly buffer RhoPyramidBuffer {
  float rhoPyr[];
};

uniform float uParticleMass;
uniform float uPressureScale;
uniform float uExpectedCellCount;

vec3 readCellVel(int c, out float countOut) {
  int base = c * 4;
  int m = gridAccum[base + 0];
  countOut = float(m) * (1.0 / 64.0);
  if (m <= 0) return vec3(0.0);
  float invM = 1.0 / float(m);
  return vec3(float(gridAccum[base + 1]) * invM,
              float(gridAccum[base + 2]) * invM,
              float(gridAccum[base + 3]) * invM);
}

void main() {
  uint idx = gl_GlobalInvocationID.x;
  if (idx >= 2097152u) return;

  int c = int(idx);
  int ix = c & 127;
  int iy = (c >> 7) & 127;
  int iz = c >> 14;

  float nSelf = 0.0;
  vec3 uSelf = readCellVel(c, nSelf);
  rhoPyr[c] = nSelf * uParticleMass;

  if (nSelf < 0.5 || ix == 0 || ix == 127 || iy == 0 || iy == 127 || iz == 0 || iz == 127) {
    gridFluid[c] = vec4(uSelf, 0.0);
    return;
  }

  float nxp, nxm, nyp, nym, nzp, nzm;
  vec3 uxp = readCellVel(c + 1, nxp);
  vec3 uxm = readCellVel(c - 1, nxm);
  vec3 uyp = readCellVel(c + 128, nyp);
  vec3 uym = readCellVel(c - 128, nym);
  vec3 uzp = readCellVel(c + 16384, nzp);
  vec3 uzm = readCellVel(c - 16384, nzm);

  // Only take divergence across populated neighbor cells to avoid vacuum edge artifacts
  float dvx = ((nxp > 0.5 ? uxp.x : uSelf.x) - (nxm > 0.5 ? uxm.x : uSelf.x)) * 0.5;
  float dvy = ((nyp > 0.5 ? uyp.y : uSelf.y) - (nym > 0.5 ? uym.y : uSelf.y)) * 0.5;
  float dvz = ((nzp > 0.5 ? uzp.z : uSelf.z) - (nzm > 0.5 ? uzm.z : uSelf.z)) * 0.5;
  float divU = dvx + dvy + dvz;

  // Polytropic gamma = 5/3 gas pressure (sub-Keplerian c_s/v_K ~ 0.06 so disks stay thin & bound!)
  // + Von Neumann-Richtmyer shock pressure ONLY in genuine supersonic converging collisions (divU < -1.6)
  float rhoNorm = min(nSelf / max(1.0, uExpectedCellCount), 8.0);
  float pPoly = pow(rhoNorm, 1.6667) * 0.42;
  float compression = max(0.0, -divU - 1.6);
  float qShock = rhoNorm * min(compression * compression * 0.14, 24.0);

  gridFluid[c] = vec4(uSelf, (pPoly + qShock) * uPressureScale);
}
)GLSL";

// ============================================================================
// PASS B1: Multigrid 2x2x2 Mass Restriction (128^3 -> 64^3 -> 32^3 -> 16^3)
// ============================================================================
static const char* kMultigridRestrictCs = R"GLSL(
#version 460 core
layout(local_size_x = 256) in;

layout(std430, binding = 5) buffer RhoPyramidBuffer {
  float rhoPyr[];
};

uniform int uDstDim;    // 64, 32, or 16
uniform int uSrcOffset;
uniform int uDstOffset;

void main() {
  uint idx = gl_GlobalInvocationID.x;
  int total = uDstDim * uDstDim * uDstDim;
  if (idx >= uint(total)) return;

  int d = int(idx);
  int dx = d % uDstDim;
  int dy = (d / uDstDim) % uDstDim;
  int dz = d / (uDstDim * uDstDim);

  int sDim = uDstDim * 2;
  int sx = dx * 2;
  int sy = dy * 2;
  int sz = dz * 2;

  float sumM = 0.0;
  for (int oz = 0; oz < 2; ++oz) {
    for (int oy = 0; oy < 2; ++oy) {
      int base = uSrcOffset + ((sz + oz) * sDim + (sy + oy)) * sDim + sx;
      sumM += rhoPyr[base] + rhoPyr[base + 1];
    }
  }
  rhoPyr[uDstOffset + d] = sumM;
}
)GLSL";

// ============================================================================
// PASS B2: Open-Boundary All-Pairs 1/r Newtonian Green's Function on 16^3
// ============================================================================
static const char* kCoarseExactPoisson16Cs = R"GLSL(
#version 460 core
layout(local_size_x = 256) in;

layout(std430, binding = 5) readonly buffer RhoPyramidBuffer {
  float rhoPyr[];
};
layout(std430, binding = 6) writeonly buffer PhiOutBuffer {
  float phiOut[];
};

uniform int uRhoOffset16; // 2392064
uniform float uCoarseCellSize; // 1280.0 / 16.0 = 80.0

shared vec4 shTile[256]; // xyz = cell center in grid units, w = mass

void main() {
  uint idx = gl_GlobalInvocationID.x;
  uint lid = gl_LocalInvocationID.x;

  int ix = int(idx) & 15;
  int iy = (int(idx) >> 4) & 15;
  int iz = int(idx) >> 8;
  vec3 myPos = (vec3(ix, iy, iz) + 0.5) * uCoarseCellSize;
  // Potential at a cell's own centre: mean 1/r over a uniform cube is 2.38 / h
  float selfInvR = 2.38 / uCoarseCellSize;

  float psi = 0.0;
  for (int tile = 0; tile < 4096; tile += 256) {
    int q = tile + int(lid);
    int qx = q & 15;
    int qy = (q >> 4) & 15;
    int qz = q >> 8;
    shTile[lid] = vec4((vec3(qx, qy, qz) + 0.5) * uCoarseCellSize, rhoPyr[uRhoOffset16 + q]);
    barrier();

    for (int j = 0; j < 256; ++j) {
      vec4 s = shTile[j];
      vec3 d = s.xyz - myPos;
      psi += s.w * (uint(tile + j) == idx ? selfInvR : inversesqrt(max(dot(d, d), 1.0)));
    }
    barrier();
  }

  if (idx < 4096u) {
    phiOut[idx] = psi;
  }
}
)GLSL";

// ============================================================================
// PASS B3: Trilinear Multigrid Prolongation (16->32, 32->64, 64->128)
// ============================================================================
static const char* kMultigridProlongCs = R"GLSL(
#version 460 core
layout(local_size_x = 256) in;

layout(std430, binding = 6) readonly buffer PhiCoarseBuffer {
  float phiCoarse[];
};
layout(std430, binding = 7) writeonly buffer PhiFineBuffer {
  float phiFine[];
};

uniform int uFineDim; // 32, 64, or 128

float sampleCoarse(int cx, int cy, int cz, int cDim) {
  cx = clamp(cx, 0, cDim - 1);
  cy = clamp(cy, 0, cDim - 1);
  cz = clamp(cz, 0, cDim - 1);
  return phiCoarse[(cz * cDim + cy) * cDim + cx];
}

void main() {
  uint idx = gl_GlobalInvocationID.x;
  int total = uFineDim * uFineDim * uFineDim;
  if (idx >= uint(total)) return;

  int f = int(idx);
  int fx = f % uFineDim;
  int fy = (f / uFineDim) % uFineDim;
  int fz = f / (uFineDim * uFineDim);
  int cDim = uFineDim / 2;

  vec3 cCoord = (vec3(fx, fy, fz) + 0.5) * 0.5 - 0.5;
  ivec3 c0 = ivec3(floor(cCoord));
  vec3 t = cCoord - vec3(c0);

  float c000 = sampleCoarse(c0.x,     c0.y,     c0.z,     cDim);
  float c100 = sampleCoarse(c0.x + 1, c0.y,     c0.z,     cDim);
  float c010 = sampleCoarse(c0.x,     c0.y + 1, c0.z,     cDim);
  float c110 = sampleCoarse(c0.x + 1, c0.y + 1, c0.z,     cDim);
  float c001 = sampleCoarse(c0.x,     c0.y,     c0.z + 1, cDim);
  float c101 = sampleCoarse(c0.x + 1, c0.y,     c0.z + 1, cDim);
  float c011 = sampleCoarse(c0.x,     c0.y + 1, c0.z + 1, cDim);
  float c111 = sampleCoarse(c0.x + 1, c0.y + 1, c0.z + 1, cDim);

  float c00 = mix(c000, c100, t.x);
  float c10 = mix(c010, c110, t.x);
  float c01 = mix(c001, c101, t.x);
  float c11 = mix(c011, c111, t.x);
  phiFine[f] = mix(mix(c00, c10, t.y), mix(c01, c11, t.y), t.z);
}
)GLSL";

// ============================================================================
// PASS B4: 3D Jacobi-Damped Poisson Relaxation (-Laplacian(Psi) = 4*pi*G*rho)
// ============================================================================
static const char* kPoissonJacobiCs = R"GLSL(
#version 460 core
layout(local_size_x = 256) in;

layout(std430, binding = 5) readonly buffer RhoPyramidBuffer {
  float rhoPyr[];
};
layout(std430, binding = 6) readonly buffer PhiInBuffer {
  float phiIn[];
};
layout(std430, binding = 7) writeonly buffer PhiOutBuffer {
  float phiOut[];
};

uniform int uDim;
uniform int uRhoOffset;
uniform float uCellSize;

void main() {
  uint idx = gl_GlobalInvocationID.x;
  int total = uDim * uDim * uDim;
  if (idx >= uint(total)) return;

  int c = int(idx);
  int ix = c % uDim;
  int iy = (c / uDim) % uDim;
  int iz = c / (uDim * uDim);

  // Preserve open-boundary Dirichlet potential from the coarse Green's function on outer shell!
  if (ix == 0 || ix == uDim - 1 || iy == 0 || iy == uDim - 1 || iz == 0 || iz == uDim - 1) {
    phiOut[c] = phiIn[c];
    return;
  }

  int strideY = uDim;
  int strideZ = uDim * uDim;
  float sumNb = phiIn[c - 1] + phiIn[c + 1] +
                phiIn[c - strideY] + phiIn[c + strideY] +
                phiIn[c - strideZ] + phiIn[c + strideZ];

  // Discrete source: h^2 * 4 * pi * (M_cell / h^3) = 12.5663706 * M_cell / h
  float src = 12.5663706 * rhoPyr[uRhoOffset + c] / uCellSize;
  float jacobi = (sumNb + src) * (1.0 / 6.0);
  phiOut[c] = mix(phiIn[c], jacobi, 0.86);
}
)GLSL";

// ============================================================================
// PASS C: Unified 1,048,576-Particle Relativistic Gravity + Self-Gravity +
//         Compressible Gas Shocks + Kerr Black Hole Polar Relativistic Jets!
// ============================================================================
static const char* kParticleComputeGlsl = R"GLSL(
#version 460 core
layout(local_size_x = 256) in;

struct GpuBody {
  vec4 posGm;     // xyz = pos, w = G * mass
  vec4 colorRad;  // rgb = color, w = radius
  vec4 velType;   // xyz = vel, w = type (0=star, 1=Kerr BH, 2=Pulsar, 3=Planet)
  vec4 spinExtra; // xyz = spinAxis, w = kerrSpin
};

layout(std430, binding = 0) buffer PosBuffer {
  vec4 positions[]; // xyz = world pos, w = galaxy/jet tag
};
layout(std430, binding = 1) buffer VelBuffer {
  vec4 velocities[]; // xyz = world vel, w = plasma temperature (0..4)
};
layout(std430, binding = 2) readonly buffer BodyBuffer {
  GpuBody bodies[];
};
layout(std430, binding = 4) readonly buffer GridFluidBuffer {
  vec4 gridFluid[];
};
layout(std430, binding = 6) readonly buffer PhiBuffer {
  float phi128[];
};

uniform int uParticleCount;
uniform int uBodyCount;
uniform float uDt;
uniform float uSoftening2;
uniform vec3 uHubPos;
uniform vec3 uGridOrigin;
uniform float uCellSize;      // 10.0
uniform float uInvCellSize;   // 0.1
uniform int uEnableSelfGrav;
uniform int uEnableSphShocks;
uniform float uTime;

float hash11(float p) {
  p = fract(p * 0.1031);
  p *= p + 33.33;
  p *= p + p;
  return fract(p);
}

void main() {
  uint idx = gl_GlobalInvocationID.x;
  if (idx >= uint(uParticleCount)) return;

  vec4 p = positions[idx];
  vec4 v = velocities[idx];

  vec3 acc = vec3(0.0);
  int capturedBhIdx = -1;
  float minStarR2 = 1e12;

  // 1. Direct N-body + 1PN General Relativistic Schwarzschild Precession + Kerr Frame-Dragging
  for (int i = 0; i < uBodyCount; ++i) {
    GpuBody b = bodies[i];
    vec3 d = b.posGm.xyz - p.xyz;
    float d2 = dot(d, d);
    float r2 = d2 + uSoftening2;
    float invR = inversesqrt(r2);
    float invR3 = invR * invR * invR;

    bool isBh = (b.velType.w > 0.5 && b.velType.w < 1.5);
    float horizonR = isBh ? max(10.0, b.colorRad.w * 1.18) : max(4.5, b.colorRad.w * 0.65);
    if (d2 < horizonR * horizonR) {
      if (isBh) capturedBhIdx = i;
      else minStarR2 = d2;
    }

    // 1PN Schwarzschild perihelion precession boost
    float pnBoost = 1.0 + clamp(b.posGm.w * invR * 0.00022, 0.0, 0.65);
    acc += d * (b.posGm.w * invR3 * pnBoost);

    // Lense-Thirring Kerr frame-dragging swirl near spinning black holes!
    if (isBh && d2 < 22000.0) {
      vec3 spinDir = normalize(b.spinExtra.xyz + vec3(0.0, 0.0, 1e-4));
      vec3 relVel = v.xyz - b.velType.xyz;
      // Gravitomagnetic dipole: repels prograde equatorial orbits, attracts retrograde ones
      vec3 rHat = d * inversesqrt(max(d2, 1e-4));
      vec3 dipole = 3.0 * dot(spinDir, rHat) * rHat - spinDir;
      vec3 gravMag = cross(dipole, relVel) * (b.spinExtra.w * b.posGm.w * invR3 * 0.045);
      acc += gravMag;
    }
  }

  // 2. 128^3 3D Self-Gravity (-grad(Phi) == +grad(Psi)) & Compressible Gas Shockwaves
  float shockHeatAdd = 0.0;
  vec3 gc = (p.xyz - uGridOrigin) * uInvCellSize;
  ivec3 ic = ivec3(floor(gc));
  if (all(greaterThanEqual(ic, ivec3(2))) && all(lessThan(ic, ivec3(126)))) {
    int c = (ic.z * 128 + ic.y) * 128 + ic.x;

    if (uEnableSelfGrav != 0) {
      float inv2H = 0.5 * uInvCellSize;
      vec3 gSelf = vec3(
          (phi128[c + 1] - phi128[c - 1]) * inv2H,
          (phi128[c + 128] - phi128[c - 128]) * inv2H,
          (phi128[c + 16384] - phi128[c - 16384]) * inv2H);
      acc += clamp(gSelf, vec3(-180.0), vec3(180.0));
    }

    if (uEnableSphShocks != 0) {
      vec4 flSelf = gridFluid[c];
      float inv2H = 0.5 * uInvCellSize;
      vec3 gradP = vec3(
          (gridFluid[c + 1].w - gridFluid[c - 1].w) * inv2H,
          (gridFluid[c + 128].w - gridFluid[c - 128].w) * inv2H,
          (gridFluid[c + 16384].w - gridFluid[c - 16384].w) * inv2H);

      // Repulsive pressure-gradient acceleration + drag toward the grid's mean gas velocity
      acc -= clamp(gradP * 0.90, vec3(-16.0), vec3(16.0));
      vec3 dvFluid = flSelf.xyz - v.xyz;
      float dvMag2 = dot(dvFluid, dvFluid);
      if (flSelf.w > 0.25) {
        float shockFactor = clamp((flSelf.w - 0.6) * 0.18, 0.0, 1.0);
        float visc = clamp(0.45 * uDt * (0.25 + shockFactor), 0.0, 0.16);
        v.xyz += dvFluid * visc;
        // Heat only where compression or velocity spread is strong (temperature is a unitless 0-4 value)
        if (shockFactor > 0.05 || dvMag2 > 420.0) {
          shockHeatAdd = clamp(shockFactor * 1.45 + max(0.0, dvMag2 - 420.0) * 0.0014, 0.0, 2.2) * uDt * 2.6;
        }
      }
    }
  }

  // Exponential cooling + shock heating
  float baseTemp = clamp(length(v.xyz) * 0.018, 0.08, 0.95);
  v.w = max(baseTemp, v.w * exp(-uDt * 0.42) + shockHeatAdd);
  v.w = min(v.w, 4.0);

  // 3. Kerr Black Hole Event Horizon Capture -> Relativistic Bipolar Astrophysical Jets!!
  vec3 relHub = p.xyz - uHubPos;
  bool escaped = dot(relHub, relHub) > 8500000.0;

  if (capturedBhIdx >= 0) {
    GpuBody bh = bodies[capturedBhIdx];
    float h1 = hash11(float(idx) * 0.173 + uTime * 13.7);
    float h2 = hash11(float(idx) * 0.719 + uTime * 7.3);
    // 25% of swallowed plasma is magnetically collimated & fired out of North/South Spin Poles as Relativistic Jets!
    if (h1 < 0.25) {
      vec3 axis = normalize(bh.spinExtra.xyz + vec3(0.0, 0.0, 1e-4));
      float pole = (h1 < 0.125) ? 1.0 : -1.0;
      vec3 ortho1 = normalize(abs(axis.z) < 0.9 ? cross(axis, vec3(0, 0, 1)) : cross(axis, vec3(1, 0, 0)));
      vec3 ortho2 = cross(axis, ortho1);
      float ang = h2 * 6.2831853;
      float rCol = 2.5 + 4.0 * fract(h1 * 31.7);
      vec3 ringOff = (ortho1 * cos(ang) + ortho2 * sin(ang)) * rCol;
      float jetSpeed = clamp(sqrt(max(4000.0, bh.posGm.w) / max(10.0, bh.colorRad.w)) * 2.35, 72.0, 185.0);

      p.xyz = bh.posGm.xyz + axis * (pole * (bh.colorRad.w * 1.30 + 5.0)) + ringOff;
      v.xyz = bh.velType.xyz + axis * (pole * jetSpeed) + cross(axis, ringOff) * (pole * 1.8);
      v.w = 3.4; // Hot end of the unitless 0-4 scale: cyan-violet jet
      p.w = 2.0 * pole;
    } else {
      // Replenish outer accretion reservoir around this Black Hole
      float r = mix(max(135.0, bh.colorRad.w * 4.2), 420.0, h2);
      float ang = h1 * 15.70796;
      p.xyz = bh.posGm.xyz + vec3(cos(ang) * r, sin(ang) * r, (h2 - 0.5) * 14.0);
      float vc = sqrt(max(500.0, bh.posGm.w) / r);
      v.xyz = bh.velType.xyz + vec3(-sin(ang) * vc, cos(ang) * vc, 0.0);
      v.w = 0.35;
      p.w = 1.0;
    }
  } else if (escaped || minStarR2 < 20.0) {
    float h1 = hash11(float(idx) * 0.317 + uTime);
    float h2 = hash11(float(idx) * 0.913 - uTime);
    // Body 1 is galaxy B's core only while it is a black hole (not after a merger or in other presets)
    bool hasCoreB = uBodyCount > 1 && bodies[1].velType.w > 0.5 && bodies[1].velType.w < 1.5;
    int anchor = (hasCoreB && p.w < 0.0) ? 1 : 0;
    vec3 cPos = (uBodyCount > 0) ? bodies[anchor].posGm.xyz : uHubPos;
    vec3 cVel = (uBodyCount > 0) ? bodies[anchor].velType.xyz : vec3(0.0);
    float gm = (uBodyCount > 0) ? max(1500.0, bodies[anchor].posGm.w) : 18000.0;
    float r = mix(65.0, 360.0, h1);
    float ang = h2 * 6.2831853;
    p.xyz = cPos + vec3(cos(ang) * r, sin(ang) * r, (h1 - 0.5) * 14.0);
    float vc = sqrt(gm / r);
    v.xyz = cVel + vec3(-sin(ang) * vc, cos(ang) * vc, 0.0);
    v.w = 0.3;
  } else {
    v.xyz += acc * uDt;
    p.xyz += v.xyz * uDt;
    if (abs(p.w) > 1.5 && v.w < 1.2) p.w = sign(p.w);
  }

  positions[idx] = p;
  velocities[idx] = v;
}
)GLSL";

// ============================================================================
// PASS D: Cataclysmic Type-II Supernova Sedov-Taylor Blastwave Kernel
// ============================================================================
static const char* kSupernovaBlastCs = R"GLSL(
#version 460 core
layout(local_size_x = 256) in;

layout(std430, binding = 0) readonly buffer PosBuffer {
  vec4 positions[];
};
layout(std430, binding = 1) buffer VelBuffer {
  vec4 velocities[];
};

uniform int uParticleCount;
uniform vec3 uBlastCenter;
uniform float uBlastRadius; // front radius at the start of this step
uniform float uGrowthRate;  // radial speed / radius for gas inside the front

void main() {
  uint idx = gl_GlobalInvocationID.x;
  if (idx >= uint(uParticleCount)) return;

  vec3 d = positions[idx].xyz - uBlastCenter;
  float r = length(d);
  if (r > uBlastRadius || r < 1e-3) return;

  // Sedov-Taylor interior: replace the radial velocity with one proportional to radius
  vec3 dir = d / r;
  vec4 v = velocities[idx];
  v.xyz += dir * (uGrowthRate * r - dot(v.xyz, dir));

  // Shock heating scales with speed squared; the floor just keeps the front visible (artistic)
  float s = uGrowthRate * uBlastRadius / 118.0;
  float heat = 4.0 * min(1.0, s * s);
  if (r > 0.8 * uBlastRadius) heat = max(heat, 1.2);
  v.w = max(v.w, heat);
  velocities[idx] = v;
}
)GLSL";

// ============================================================================
// RENDER PASS 1: Full-Screen General Relativistic Kerr Spinning Black Hole
//                Null-Geodesic Ray-Tracer + Volumetric Torus + Spacetime Grid!
// ============================================================================
static const char* kFullscreenVs = R"GLSL(
#version 460 core
out vec2 vUv;
out vec2 vNdc;
void main() {
  vec2 corners[3] = vec2[3](vec2(-1.0, -1.0), vec2(3.0, -1.0), vec2(-1.0, 3.0));
  vec2 c = corners[gl_VertexID];
  gl_Position = vec4(c, 0.9999, 1.0);
  vNdc = c;
  vUv = c * 0.5 + 0.5;
}
)GLSL";

static const char* kSpacetimeBgFs = R"GLSL(
#version 460 core
in vec2 vUv;
in vec2 vNdc;
out vec4 fragColor;

struct GpuBody {
  vec4 posGm;
  vec4 colorRad;
  vec4 velType;
  vec4 spinExtra;
};

layout(std430, binding = 2) readonly buffer BodyBuffer {
  GpuBody bodies[];
};

uniform mat4 uInvViewProj;
uniform vec3 uCamEye;
uniform vec3 uHubPos;
uniform int uBodyCount;
uniform float uTime;
uniform int uShowGrid;
uniform int uKerrMode; // 0 = fast weak-field, 1 = 30-step GR Kerr Geodesic, 2 = 54-step ULTRA Kerr Geodesic

float hash13(vec3 p3) {
  p3 = fract(p3 * 0.1031);
  p3 += dot(p3, p3.zyx + 31.32);
  return fract((p3.x + p3.y) * p3.z);
}

float noise3(vec3 x) {
  vec3 i = floor(x);
  vec3 f = fract(x);
  vec3 u = f * f * (3.0 - 2.0 * f);
  return mix(
    mix(mix(hash13(i), hash13(i + vec3(1,0,0)), u.x),
        mix(hash13(i + vec3(0,1,0)), hash13(i + vec3(1,1,0)), u.x), u.y),
    mix(mix(hash13(i + vec3(0,0,1)), hash13(i + vec3(1,0,1)), u.x),
        mix(hash13(i + vec3(0,1,1)), hash13(i + vec3(1,1,1)), u.x), u.y), u.z);
}

float evalSheetZ(vec2 xy, float baseZ) {
  float sink = 0.0;
  for (int i = 0; i < uBodyCount; ++i) {
    vec2 d = xy - bodies[i].posGm.xy;
    float w = clamp(log(max(1.5, bodies[i].posGm.w)) * 0.35, 0.3, 7.2);
    float boost = (bodies[i].velType.w > 0.5 && bodies[i].velType.w < 1.5) ? 1.55 : 1.0;
    sink += (28.0 * w * boost) * inversesqrt(dot(d, d) + 460.0);
  }
  return baseZ - min(290.0, sink);
}

vec3 sampleDeepCosmos(vec3 lDir) {
  vec3 galN = normalize(vec3(0.24, -0.38, 0.89));
  float band = exp(-pow(abs(dot(lDir, galN)), 2.0) * 14.0);
  float neb1 = noise3(lDir * 5.0 + vec3(0.0, 0.0, uTime * 0.008));
  float neb2 = noise3(lDir * 11.5 - vec3(uTime * 0.005, 0.0, 0.0));
  vec3 col = vec3(0.004, 0.006, 0.018) +
             vec3(0.045, 0.068, 0.165) * band * smoothstep(0.22, 0.85, neb1) +
             vec3(0.09, 0.035, 0.08) * band * smoothstep(0.45, 0.92, neb2);

  float scales[2] = float[2](84.0, 186.0);
  for (int l = 0; l < 2; ++l) {
    vec3 sp = lDir * scales[l];
    vec3 cell = floor(sp);
    vec3 lp = fract(sp) - 0.5;
    float rnd = hash13(cell + float(l) * 19.7);
    float th = (l == 0) ? 0.970 : 0.985;
    if (rnd > th) {
      vec3 jit = (vec3(hash13(cell + 3.1), hash13(cell + 8.3), hash13(cell + 4.7)) - 0.5) * 0.55;
      float d = length(lp - jit);
      float core = exp(-d * d * ((l == 0) ? 54.0 : 88.0));
      vec3 tint = mix(vec3(0.62, 0.78, 1.0), vec3(1.0, 0.86, 0.62), fract(rnd * 37.3));
      col += tint * core * ((l == 0) ? 2.5 : 1.5) * ((rnd - th) / (1.0 - th));
    }
  }
  return col;
}

// ---- Kerr null geodesics in Cartesian Kerr-Schild coordinates (exact for one hole; several are superposed) ----
struct KerrHole {
  vec3 pos;
  vec3 axis;
  float rs;    // 2M
  float a;     // spin length, negated: rays are traced backwards in time from the camera
  float rPlus; // horizon radius
};
KerrHole holes[8];
int bhCount = 0;

// Boyer-Lindquist radius of world point x
float kerrRadius(KerrHole h, vec3 x) {
  vec3 X = x - h.pos;
  float z = dot(X, h.axis);
  float R2 = dot(X, X) - h.a * h.a;
  return sqrt(max(1e-4, 0.5 * (R2 + sqrt(R2 * R2 + 4.0 * h.a * h.a * z * z))));
}

// Metric is eta + f l l; returns f and the null vector l
float kerrSchild(KerrHole h, vec3 x, out vec3 l) {
  vec3 X = x - h.pos;
  float z = dot(X, h.axis);
  float r = kerrRadius(h, x);
  float r2 = r * r;
  l = (r * (X - z * h.axis) + h.a * cross(X, h.axis)) / (r2 + h.a * h.a) + h.axis * (z / r);
  return h.rs * r2 * r / (r2 * r2 + h.a * h.a * z * z);
}

// Hamilton's equations for a photon with momentum p and energy E
void kerrDeriv(vec3 x, vec3 p, float E, out vec3 dx, out vec3 dp) {
  dx = p;
  dp = vec3(0.0);
  for (int k = 0; k < bhCount; ++k) {
    KerrHole h = holes[k];
    float a = h.a, a2 = a * a;
    vec3 X = x - h.pos;
    float z = dot(X, h.axis);
    float R2 = dot(X, X) - a2;
    float D = max(1e-4, sqrt(R2 * R2 + 4.0 * a2 * z * z));
    float r2 = max(1e-4, 0.5 * (R2 + D));
    float r = sqrt(r2);
    float Q = r2 * r2 + a2 * z * z;
    float d = r2 + a2;
    float f = h.rs * r2 * r / Q;

    vec3 perp = X - z * h.axis;
    vec3 swirl = cross(X, h.axis);
    float pz = dot(p, h.axis);
    float pPerp = dot(p, perp);
    float N = r * pPerp + a * dot(p, swirl);
    vec3 l = (r * perp + a * swirl) / d + h.axis * (z / r);
    float L = E + N / d + z * pz / r;

    vec3 gradR = (r2 * X + a2 * z * h.axis) / (r * D);
    vec3 gradF = (f / r) * (3.0 - 4.0 * r2 * r2 / Q) * gradR - h.axis * (2.0 * a2 * z * f / Q);
    vec3 gradLp = (pPerp * gradR + r * (p - pz * h.axis) + a * cross(h.axis, p)) / d
                - gradR * (2.0 * r * N / (d * d)) + h.axis * (pz / r) - gradR * (z * pz / r2);
    dx -= f * L * l;
    dp += 0.5 * L * L * gradF + f * L * gradLp;
  }
}

void main() {
  vec4 farClip = uInvViewProj * vec4(vNdc, 1.0, 1.0);
  vec3 farWorld = farClip.xyz / max(1e-6, abs(farClip.w));
  vec3 rd = normalize(farWorld - uCamEye);

  // Collect up to 8 active Kerr Black Holes for General Relativistic Null-Geodesic Ray-Tracing!
  int bhIndices[8];
  float minImpactRatio = 1e9;
  float entryT = 1e9;

  for (int i = 0; i < uBodyCount; ++i) {
    if (bodies[i].velType.w > 0.5 && bodies[i].velType.w < 1.5 && bhCount < 8) {
      bhIndices[bhCount++] = i;
      vec3 toB = bodies[i].posGm.xyz - uCamEye;
      float tp = dot(toB, rd);
      if (tp > 0.0) {
        float rs = clamp(bodies[i].colorRad.w * 1.18, 8.0, 36.0);
        float b = length(uCamEye + rd * tp - bodies[i].posGm.xyz);
        minImpactRatio = min(minImpactRatio, b / rs);
        float sphereR = rs * 13.5;
        if (b < sphereR) {
          entryT = min(entryT, max(2.0, tp - sqrt(max(0.0, sphereR * sphereR - b * b))));
        }
      }
    }
  }

  vec3 accumPlasma = vec3(0.0);
  float transmittance = 1.0;
  bool swallowedByHorizon = false;
  vec3 rayDir = rd;

  // Kerr null-geodesic ray marching
  if (uKerrMode > 0 && bhCount > 0 && minImpactRatio < 13.5) {
    int maxSteps = (uKerrMode >= 2) ? 54 : 30;
    float maxStride = (uKerrMode >= 2) ? 0.95 : 1.5; // in units of Rs
    for (int k = 0; k < bhCount; ++k) {
      GpuBody bh = bodies[bhIndices[k]];
      float rs = clamp(bh.colorRad.w * 1.18, 8.0, 36.0);
      float aSpin = clamp(bh.spinExtra.w, 0.0, 0.96);
      holes[k].pos = bh.posGm.xyz;
      holes[k].axis = normalize(bh.spinExtra.xyz + vec3(0.0, 0.0, 1e-4));
      holes[k].rs = rs;
      holes[k].a = -0.5 * aSpin * rs;
      holes[k].rPlus = 0.5 * rs * (1.0 + sqrt(1.0 - aSpin * aSpin));
    }

    // Photon momentum p and energy E such that the starting velocity points along the pixel ray
    vec3 rayPos = uCamEye + rd * entryT;
    float sF = 0.0, sFk = 0.0, sFkk = 0.0;
    vec3 l;
    for (int k = 0; k < bhCount; ++k) {
      float f = kerrSchild(holes[k], rayPos, l);
      float lk = dot(l, rd);
      sF += f; sFk += f * lk; sFkk += f * lk * lk;
    }
    float qa = max(0.05, 1.0 - sF);
    float vt = (sFk + sqrt(sFk * sFk + qa * (1.0 + sFkk))) / qa;
    vec3 p = rd;
    float E = vt;
    for (int k = 0; k < bhCount; ++k) {
      float f = kerrSchild(holes[k], rayPos, l);
      float L = vt + dot(l, rd);
      p += f * L * l;
      E -= f * L;
    }

    for (int step = 0; step < maxSteps; ++step) {
      float nearestRatio = 1e9;
      float nearestR = 0.0;
      int near = 0;
      for (int k = 0; k < bhCount; ++k) {
        float r = kerrRadius(holes[k], rayPos);
        if (r <= 1.02 * holes[k].rPlus) swallowedByHorizon = true;
        if (r / holes[k].rs < nearestRatio) { nearestRatio = r / holes[k].rs; nearestR = r; near = k; }
      }
      // A ray still circling close to a hole when the budget ends is captured, not background
      if (step == maxSteps - 1 && nearestRatio < 1.6) swallowedByHorizon = true;
      if (swallowedByHorizon) { transmittance = 0.0; break; }

      // RK4 step, sized by distance to the nearest horizon
      vec3 v1, v2, v3, v4, f1, f2, f3, f4;
      kerrDeriv(rayPos, p, E, v1, f1);
      float stride = clamp(0.6 * (nearestR - 0.6 * holes[near].rPlus), 0.03 * holes[near].rs, maxStride * holes[near].rs);
      float h = stride / max(1e-4, length(v1));
      kerrDeriv(rayPos + 0.5 * h * v1, p + 0.5 * h * f1, E, v2, f2);
      kerrDeriv(rayPos + 0.5 * h * v2, p + 0.5 * h * f2, E, v3, f3);
      kerrDeriv(rayPos + h * v3, p + h * f3, E, v4, f4);
      vec3 nextPos = rayPos + (h / 6.0) * (v1 + 2.0 * v2 + 2.0 * v3 + v4);
      p += (h / 6.0) * (f1 + 2.0 * f2 + 2.0 * f3 + f4);

      // Volumetric disk: 3 samples per segment so long steps cannot jump over it
      vec3 seg = nextPos - rayPos;
      float ds = length(seg) / 3.0;
      rayDir = normalize(seg);
      for (int sub = 0; sub < 3; ++sub) {
      vec3 segMid = rayPos + seg * ((float(sub) + 0.5) / 3.0);
      for (int k = 0; k < bhCount; ++k) {
        GpuBody bh = bodies[bhIndices[k]];
        float rs = clamp(bh.colorRad.w * 1.18, 8.0, 36.0);
        vec3 sAxis = normalize(bh.spinExtra.xyz + vec3(0.0, 0.0, 1e-4));
        float aSpin = clamp(bh.spinExtra.w, 0.0, 0.96);

        vec3 rel = segMid - bh.posGm.xyz;
        float r = length(rel);
        float zEq = dot(rel, sAxis);
        vec3 eqVec = rel - sAxis * zEq;
        float rhoEq = length(eqVec);

        float rIsco = rs * mix(2.4, 1.38, aSpin);
        float rOuter = rs * 6.4;
        if (rhoEq > rIsco * 0.88 && rhoEq < rOuter) {
          float flareH = rs * (0.14 + 0.16 * ((rhoEq - rIsco) / max(1.0, rOuter - rIsco)));
          float vFade = exp(-(zEq * zEq) / max(0.5, flareH * flareH));
          if (vFade > 0.015) {
            float radNorm = clamp((rhoEq - rIsco) / max(1.0, rOuter - rIsco), 0.0, 1.0);
            float rFade = smoothstep(0.0, 0.10, radNorm) * (1.0 - smoothstep(0.55, 1.0, radNorm));

            // Magneto-rotational spiral turbulence rotating at prograde Keplerian angular frequency
            vec3 o1 = normalize(abs(sAxis.z) < 0.9 ? cross(sAxis, vec3(0, 0, 1)) : cross(sAxis, vec3(1, 0, 0)));
            vec3 o2 = cross(sAxis, o1);
            float phi = atan(dot(eqVec, o2), dot(eqVec, o1));
            float omega = 1.6 * pow(rs / max(rs, rhoEq), 1.35);
            float spiralPhase = phi - uTime * omega + log(max(1.0, rhoEq)) * 3.8;
            float mri = 0.52 + 0.48 * noise3(vec3(cos(spiralPhase) * 3.2, sin(spiralPhase) * 3.2, rhoEq * 0.09 - uTime * 0.45));
            float rings = 0.72 + 0.28 * sin(rhoEq * 0.85 - spiralPhase * 2.0);

            // Relativistic Doppler Beaming D^3 + Gravitational Redshift sqrt(1 - Rs/r)
            vec3 orbDir = normalize(cross(sAxis, eqVec + vec3(1e-4)));
            float beta = clamp(sqrt(0.52 * rs / max(0.5 * rs, rhoEq - 0.35 * aSpin * rs)), 0.08, 0.70);
            float gamma = inversesqrt(1.0 - beta * beta);
            float doppler = 1.0 / (gamma * (1.0 + beta * dot(orbDir, rayDir)));
            float gravRed = sqrt(clamp(1.0 - 0.86 * rs / max(rs * 0.9, r), 0.10, 1.0));
            float shift = doppler * gravRed;
            float beam = clamp(pow(shift, 3.1), 0.12, 8.5);

            // Blackbody temperature shift: crimson-orange receding -> gold -> white-sapphire approaching!
            vec3 coldRed = vec3(0.92, 0.20, 0.05);
            vec3 warmGold = vec3(1.00, 0.66, 0.22);
            vec3 hotBlue = vec3(0.58, 0.84, 1.00);
            vec3 pCol = mix(coldRed, warmGold, clamp((shift - 0.55) * 1.35, 0.0, 1.0));
            pCol = mix(pCol, hotBlue, clamp((shift - 1.15) * 0.95, 0.0, 0.88));

            float dens = vFade * rFade * mri * rings * 0.095 * (ds / max(4.0, rs * 0.35));
            accumPlasma += transmittance * pCol * (dens * beam * 3.6);
            transmittance *= exp(-dens * 0.85);
          }
        }
      }

      }
      rayPos = nextPos;
      if (transmittance < 0.015 || (nearestRatio > 14.5 && step > 10)) break;
    }
    if (!swallowedByHorizon) {
      vec3 vEnd, fEnd;
      kerrDeriv(rayPos, p, E, vEnd, fEnd);
      rayDir = normalize(vEnd);
    }
  } else {
    // Fast weak-field Einstein deflection for stars, planets, and distant rays
    vec3 deflect = vec3(0.0);
    for (int i = 0; i < uBodyCount; ++i) {
      vec3 bPos = bodies[i].posGm.xyz;
      vec3 toB = bPos - uCamEye;
      float tp = dot(toB, rd);
      if (tp > 0.0) {
        vec3 cl = uCamEye + rd * tp - bPos;
        float b2 = dot(cl, cl);
        float w = clamp(log(max(1.5, bodies[i].posGm.w)) * 0.38, 0.25, 6.8);
        float rEin = bodies[i].colorRad.w * (1.2 + 0.45 * w);
        deflect -= normalize(cl + vec3(1e-4)) * (w * 26.0 / (b2 + rEin * rEin + 85.0));
      }
    }
    rayDir = normalize(rd + deflect * 0.25);
  }

  vec3 col = accumPlasma;
  if (!swallowedByHorizon && transmittance > 0.005) {
    vec3 bg = sampleDeepCosmos(rayDir);

    // Analytic 5-step curved 3D spacetime geodesic funnel along lensed rayDir!
    if (uShowGrid != 0 && abs(rayDir.z) > 0.022) {
      float baseZ = uHubPos.z - 24.0;
      float tHit = (baseZ - uCamEye.z) / rayDir.z;
      if (tHit > 4.0 && tHit < 4600.0) {
        for (int it = 0; it < 5; ++it) {
          vec2 xy = uCamEye.xy + rayDir.xy * tHit;
          float hz = evalSheetZ(xy, baseZ);
          tHit -= ((uCamEye.z + rayDir.z * tHit) - hz) / rayDir.z * 0.72;
        }
        vec3 hitP = uCamEye + rayDir * tHit;
        float fz = evalSheetZ(hitP.xy, baseZ);
        vec2 rel = hitP.xy - uHubPos.xy;
        float rad = length(rel);
        float fade = 1.0 - smoothstep(480.0, 920.0, rad);
        if (tHit > 4.0 && abs(hitP.z - fz) < 13.0 && fade > 0.005) {
          float pxW = max(0.85, tHit * 0.0016);
          float ringD = abs(fract(rad / 58.0 + 0.5) - 0.5) * 58.0;
          float ringL = 1.0 - smoothstep(pxW * 0.35, pxW * 1.35, ringD);
          float ang = atan(rel.y, rel.x);
          float arcS = max(6.0, 6.2831853 * rad / 16.0);
          float spkD = abs(fract((ang / 6.2831853) * 16.0 + 0.5) - 0.5) * arcS;
          float spkL = (1.0 - smoothstep(pxW * 0.35, pxW * 1.3, spkD)) * smoothstep(20.0, 48.0, rad);
          float cxD = abs(fract(rel.x / 68.0 + 0.5) - 0.5) * 68.0;
          float cyD = abs(fract(rel.y / 68.0 + 0.5) - 0.5) * 68.0;
          float cartL = (1.0 - smoothstep(pxW * 0.3, pxW * 1.25, min(cxD, cyD))) * 0.48;
          float pat = max(max(ringL * 0.9, spkL * 0.72), cartL);
          float sinkAmt = clamp((baseZ - fz) * 0.013, 0.0, 2.0);
          vec3 gridCol = mix(vec3(0.22, 0.32, 0.78), vec3(0.98, 0.68, 0.24), clamp(sinkAmt * 0.55, 0.0, 1.0));
          bg += gridCol * fade * (pat * (0.28 + 0.55 * sinkAmt) + 0.02 * sinkAmt);
        }
      }
    }

    col += transmittance * bg;
  }

  fragColor = vec4(col, 1.0);
}
)GLSL";

// ============================================================================
// RENDER PASS 2: 1,048,576 Relativistic Doppler + Shock-Heated Particles
// ============================================================================
static const char* kParticleVs = R"GLSL(
#version 460 core
layout(std430, binding = 0) readonly buffer PosBuffer {
  vec4 positions[];
};
layout(std430, binding = 1) readonly buffer VelBuffer {
  vec4 velocities[];
};

uniform mat4 uViewProj;
uniform vec3 uCamEye;
uniform float uPointScale;
uniform float uDisplayScale = 1.0; // Above 1 when recording larger than the default window
uniform float uDensityGain; // auto-scales additive HDR energy so 1,048,576 particles never blow out white!

out vec3 vColor;

void main() {
  uint idx = uint(gl_VertexID);
  vec4 p = positions[idx];
  vec4 v = velocities[idx];

  vec4 clip = uViewProj * vec4(p.xyz, 1.0);
  gl_Position = clip;

  float temp = clamp(v.w, 0.0, 4.0);
  bool isJet = abs(p.w) > 1.5;
  float dist = max(32.0, clip.w);
  float sizeBoost = isJet ? 1.45 : (1.0 + clamp(temp - 1.0, 0.0, 2.5) * 0.25);
  gl_PointSize = clamp((uPointScale * sizeBoost) / dist, 1.15, 5.4) * uDisplayScale;

  // Relativistic Doppler beaming + Multi-Million-Kelvin Shockwave Blackbody Spectrum!
  vec3 viewDir = normalize(p.xyz - uCamEye);
  float doppler = clamp(-dot(normalize(v.xyz + vec3(1e-4)), viewDir), -1.0, 1.0);

  // Distinct warm gold vs sapphire-indigo tint for Dual-Galaxy Merger (p.w > 0 vs p.w < 0)
  vec3 coolDust = (p.w < -0.5) ? vec3(0.28, 0.48, 1.0) : vec3(1.0, 0.44, 0.12);
  vec3 warmStar = (p.w < -0.5) ? vec3(0.52, 0.78, 1.0) : vec3(1.0, 0.80, 0.42);
  vec3 shockCyan = vec3(0.08, 0.82, 1.0);
  vec3 xrayViolet = vec3(0.68, 0.28, 1.0);

  vec3 base = mix(coolDust, warmStar, clamp(temp * 0.75, 0.0, 1.0));
  base = mix(base, vec3(0.24, 0.72, 1.0), clamp(doppler * 0.42 + 0.10, 0.0, 0.68));

  // Supersonic gas shockwaves & Supernova / Polar Jet plasma erupt in rich electric cyan -> violet
  if (temp > 1.15) {
    base = mix(base, shockCyan, clamp((temp - 1.15) * 0.65, 0.0, 0.92));
  }
  if (temp > 2.35) {
    base = mix(base, xrayViolet, clamp((temp - 2.35) * 0.55, 0.0, 0.85));
  }

  float beaming = 1.0 + doppler * 0.42;
  float lum = (0.16 + min(temp, 1.5) * 0.18 + max(0.0, temp - 1.5) * 0.16) * beaming * uDensityGain;
  vColor = base * lum;
}
)GLSL";

static const char* kParticleFs = R"GLSL(
#version 460 core
in vec3 vColor;
out vec4 fragColor;
void main() {
  vec2 c = gl_PointCoord * 2.0 - 1.0;
  float r2 = dot(c, c);
  if (r2 > 1.0) discard;
  float falloff = exp(-r2 * 3.3);
  fragColor = vec4(vColor * falloff, falloff);
}
)GLSL";

// ============================================================================
// RENDER PASS 3: 3D Spheres (Kerr Event Horizon Shadow, Magnetar Pulsars, Stars, Worlds)
// ============================================================================
static const char* kSphereVs = R"GLSL(
#version 460 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;

struct GpuBody {
  vec4 posGm;
  vec4 colorRad;
  vec4 velType;
  vec4 spinExtra;
};
layout(std430, binding = 2) readonly buffer BodyBuffer {
  GpuBody bodies[];
};

uniform mat4 uViewProj;

out vec3 vWorldPos;
out vec3 vNormal;
flat out int vBodyIdx;

void main() {
  GpuBody b = bodies[gl_InstanceID];
  bool isBh = (b.velType.w > 0.5 && b.velType.w < 1.5);
  float r = isBh ? clamp(b.colorRad.w * 1.12, 7.5, 34.0) : max(2.2, b.colorRad.w);
  vec3 wp = b.posGm.xyz + aPos * r;
  gl_Position = uViewProj * vec4(wp, 1.0);
  vWorldPos = wp;
  vNormal = normalize(aNormal);
  vBodyIdx = gl_InstanceID;
}
)GLSL";

static const char* kSphereFs = R"GLSL(
#version 460 core
in vec3 vWorldPos;
in vec3 vNormal;
flat in int vBodyIdx;
out vec4 fragColor;

struct GpuBody {
  vec4 posGm;
  vec4 colorRad;
  vec4 velType;
  vec4 spinExtra;
};
layout(std430, binding = 2) readonly buffer BodyBuffer {
  GpuBody bodies[];
};

uniform vec3 uCamEye;
uniform int uBodyCount;
uniform float uTime;

void main() {
  GpuBody b = bodies[vBodyIdx];
  vec3 n = normalize(vNormal);
  vec3 v = normalize(uCamEye - vWorldPos);
  float ndotv = clamp(dot(n, v), 0.0, 1.0);
  vec3 baseCol = b.colorRad.rgb;
  float bType = b.velType.w;

  // 1) Spinning Kerr Black Hole Event Horizon: Pitch-black 3D occluder + razor-thin photon ring!
  if (bType > 0.5 && bType < 1.5) {
    float photonRing = pow(1.0 - ndotv, 8.5);
    vec3 ringCol = mix(vec3(1.0, 0.72, 0.28), vec3(0.75, 0.90, 1.0), 0.45) * photonRing * 5.2;
    fragColor = vec4(ringCol, 1.0);
    return;
  }

  // 2) Magnetar / Relativistic Pulsar Neutron Star
  if (bType > 1.5 && bType < 2.5) {
    float pulse = 0.85 + 0.35 * sin(uTime * 22.0 + float(vBodyIdx));
    vec3 core = vec3(0.55, 0.95, 1.0) * 5.5 * pulse;
    vec3 halo = vec3(0.25, 0.65, 1.0) * pow(1.0 - ndotv, 1.8) * 3.5;
    fragColor = vec4(core + halo, 1.0);
    return;
  }

  // 3) Luminous Main-Sequence Star
  if (b.posGm.w > 2000.0 || bType < 0.5) {
    float gran = 0.5 + 0.5 * sin(n.x * 13.0 + uTime * 1.4) * cos(n.y * 13.0 - uTime * 1.1);
    vec3 core = mix(baseCol * 1.8, vec3(1.0, 0.96, 0.86) * 4.2, pow(ndotv, 0.65));
    vec3 limb = pow(1.0 - ndotv, 2.2) * baseCol * 2.8;
    fragColor = vec4(core * (0.9 + 0.25 * gran) + limb, 1.0);
    return;
  }

  // 4) Illuminated Gas Giant / Exoplanet
  vec3 diff = vec3(0.18) * baseCol;
  for (int i = 0; i < uBodyCount; ++i) {
    if (i == vBodyIdx || bodies[i].posGm.w <= 1500.0) continue;
    vec3 lDir = normalize(bodies[i].posGm.xyz - vWorldPos);
    float wrap = clamp((dot(n, lDir) + 0.2) / 1.2, 0.0, 1.0);
    vec3 h = normalize(lDir + v);
    float spec = pow(max(0.0, dot(n, h)), 28.0);
    diff += baseCol * wrap * 1.35 + vec3(0.45) * spec;
  }
  float bands = 0.86 + 0.24 * sin(n.z * 16.0 + float(vBodyIdx) * 2.1);
  vec3 rim = mix(baseCol, vec3(0.85, 0.94, 1.0), 0.3) * pow(1.0 - ndotv, 2.6) * 1.1;
  fragColor = vec4(diff * bands + rim, 1.0);
}
)GLSL";

// ============================================================================
// RENDER PASS 4: Anti-Aliased 3D Ribbons (Orbits, Slingshot Trajectory, Pulsar Beams, Shock Rings)
// ============================================================================
static const char* kRibbonVs = R"GLSL(
#version 460 core
layout(location = 0) in vec4 aP0Width;
layout(location = 1) in vec4 aP1Glow;
layout(location = 2) in vec4 aColor;

uniform mat4 uViewProj;
uniform vec2 uViewport;

out vec4 vColor;
out vec2 vEdgeGlow;

void main() {
  float endArr[6] = float[6](0.0, 1.0, 1.0, 0.0, 1.0, 0.0);
  float sideArr[6] = float[6](-1.0, -1.0, 1.0, -1.0, 1.0, 1.0);
  float endT = endArr[gl_VertexID];
  float side = sideArr[gl_VertexID];

  vec4 c0 = uViewProj * vec4(aP0Width.xyz, 1.0);
  vec4 c1 = uViewProj * vec4(aP1Glow.xyz, 1.0);

  if (c0.w < 1.0 && c1.w < 1.0) {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    vColor = vec4(0.0);
    vEdgeGlow = vec2(0.0);
    return;
  }
  if (c0.w < 1.0) {
    float t = (1.0 - c0.w) / max(1e-4, c1.w - c0.w);
    c0 = mix(c0, c1, t);
  } else if (c1.w < 1.0) {
    float t = (1.0 - c1.w) / max(1e-4, c0.w - c1.w);
    c1 = mix(c1, c0, t);
  }

  vec2 px0 = (c0.xy / c0.w) * uViewport * 0.5;
  vec2 px1 = (c1.xy / c1.w) * uViewport * 0.5;
  vec2 d = px1 - px0;
  float len = length(d);
  vec2 dir = (len > 1e-3) ? (d / len) : vec2(1.0, 0.0);
  vec2 nrm = vec2(-dir.y, dir.x);

  float hw = max(1.0, aP0Width.w);
  float cap = (endT > 0.5) ? 1.0 : -1.0;
  vec2 offNdc = ((nrm * (side * hw) + dir * (cap * hw * 0.25)) * 2.0) / uViewport;
  vec4 bc = mix(c0, c1, endT);
  gl_Position = vec4(bc.xy + offNdc * bc.w, bc.z, bc.w);
  vColor = aColor;
  vEdgeGlow = vec2(side, aP1Glow.w);
}
)GLSL";

static const char* kRibbonFs = R"GLSL(
#version 460 core
in vec4 vColor;
in vec2 vEdgeGlow;
out vec4 fragColor;
void main() {
  float d = abs(vEdgeGlow.x);
  float outer = smoothstep(1.0, 0.14, d);
  float core = exp(-d * d * 6.2);
  vec3 tint = mix(vColor.rgb, vec3(1.0, 0.98, 0.94), core * 0.38);
  vec3 rad = tint * (vColor.a * (outer * 0.62 + core * 0.88) * vEdgeGlow.y);
  fragColor = vec4(rad, vColor.a * outer);
}
)GLSL";

// ============================================================================
// RENDER PASS 5: Separable RGBA16F HDR Bloom + ACES Filmic Composite + UI Overlay
// ============================================================================
static const char* kBloomBlurFs = R"GLSL(
#version 460 core
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uTex;
uniform vec2 uStep;
uniform int uBrightPass;

vec3 extractBright(vec3 c) {
  float lum = max(c.r, max(c.g, c.b));
  float soft = clamp(lum - 0.78 + 0.4, 0.0, 0.8);
  soft = (soft * soft) / 1.6;
  float k = max(soft, lum - 0.78) / max(lum, 1e-4);
  return min(c * k, vec3(20.0));
}

void main() {
  float w[5] = float[5](0.227027, 0.1945946, 0.1216216, 0.054054, 0.016216);
  vec3 c0 = texture(uTex, vUv).rgb;
  if (uBrightPass != 0) c0 = extractBright(c0);
  vec3 acc = c0 * w[0];
  for (int i = 1; i < 5; ++i) {
    vec2 off = uStep * (float(i) * 1.45);
    vec3 cp = texture(uTex, vUv + off).rgb;
    vec3 cn = texture(uTex, vUv - off).rgb;
    if (uBrightPass != 0) {
      cp = extractBright(cp);
      cn = extractBright(cn);
    }
    acc += (cp + cn) * w[i];
  }
  fragColor = vec4(acc, 1.0);
}
)GLSL";

static const char* kCompositeFs = R"GLSL(
#version 460 core
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uHdrTex;
uniform sampler2D uBloomTex;
uniform float uBloomStrength;
uniform float uExposure;

vec3 aces(vec3 x) {
  return clamp((x * (2.51 * x + 0.03)) / (x * (2.43 * x + 0.59) + 0.14), vec3(0.0), vec3(1.0));
}

void main() {
  vec3 hdr = texture(uHdrTex, vUv).rgb;
  vec3 bloom = texture(uBloomTex, vUv).rgb;
  vec2 c = vUv - 0.5;
  float vig = clamp(1.0 - dot(c, c) * 0.36, 0.60, 1.0);
  vec3 mapped = aces((hdr + bloom * uBloomStrength) * uExposure * vig);
  vec3 srgb = pow(max(vec3(0.0), mapped), vec3(1.0 / 2.2));
  fragColor = vec4(srgb, 1.0);
}
)GLSL";

static const char* kHudTexFs = R"GLSL(
#version 460 core
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uHudTex;
void main() {
  vec4 c = texture(uHudTex, vec2(vUv.x, 1.0 - vUv.y));
  fragColor = c;
}
)GLSL";

} // namespace BlackwellShaders
