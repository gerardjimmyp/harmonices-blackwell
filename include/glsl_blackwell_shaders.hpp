#pragma once
// Native GLSL 4.60 Shaders for NVIDIA GeForce RTX 5070 Blackwell:
//  1) GPU Compute Shader evolving up to 1,048,576 3D gravitating particles in GDDR7 VRAM
//  2) Relativistic Einstein-Lensed Starfield + Curved 3D Spacetime Metric Funnel
//  3) Doppler-Shifted HDR Stardust Filament Renderer (zero PCIe copy from SSBO)
//  4) Multi-Star Lit 3D Celestial Spheres + Anti-Aliased 3D Orbital Ribbons
//  5) Dual-Pass Separable RGBA16F Gaussian Bloom + ACES Filmic Composite + GPU Bitmap HUD

namespace BlackwellShaders {

static const char* kParticleComputeGlsl = R"GLSL(
#version 460 core
layout(local_size_x = 256) in;

struct GpuBody {
  vec4 posGm;    // xyz = world pos, w = G * mass
  vec4 colorRad; // rgb = linear color, w = radius
};

layout(std430, binding = 0) buffer PosBuffer {
  vec4 positions[]; // xyz = world pos, w = angularMomentumTag
};

layout(std430, binding = 1) buffer VelBuffer {
  vec4 velocities[]; // xyz = world vel, w = heat
};

layout(std430, binding = 2) readonly buffer BodyBuffer {
  GpuBody bodies[];
};

uniform int uParticleCount;
uniform int uBodyCount;
uniform float uDt;
uniform float uSoftening2;
uniform vec3 uHubPos;

void main() {
  uint idx = gl_GlobalInvocationID.x;
  if (idx >= uint(uParticleCount)) return;

  vec4 p = positions[idx];
  vec4 v = velocities[idx];

  vec3 acc = vec3(0.0);
  float minR2 = 1e12;

  for (int i = 0; i < uBodyCount; ++i) {
    vec4 bg = bodies[i].posGm;
    vec3 d = bg.xyz - p.xyz;
    float r2 = dot(d, d) + uSoftening2;
    minR2 = min(minR2, r2);
    float invR = inversesqrt(r2);
    float invR3 = invR * invR * invR;
    // Relativistic 1PN Schwarzschild periapsis precession boost near massive cores
    float pnBoost = 1.0 + clamp(bg.w * invR * 0.00018, 0.0, 0.45);
    acc += d * (bg.w * invR3 * pnBoost);
  }

  // Symplectic kick-drift update in GDDR7 VRAM
  v.xyz += acc * uDt;
  // Gentle radial respawn if flung > 2800 units or swallowed inside core horizon
  vec3 rel = p.xyz - uHubPos;
  float distHub2 = dot(rel, rel);
  if (distHub2 > 6400000.0 || minR2 < 24.0) {
    // Re-inject onto outer resonant ring using deterministic hash of idx
    float h1 = fract(sin(float(idx) * 12.9898) * 43758.5453);
    float h2 = fract(sin(float(idx) * 78.2331) * 29432.1357);
    float r = mix(62.0, 420.0, h1);
    float ang = h2 * 6.2831853;
    p.xyz = uHubPos + vec3(cos(ang) * r, sin(ang) * r, (h1 - 0.5) * 12.0);
    float vCirc = sqrt(max(100.0, bodies[0].posGm.w) / r);
    v.xyz = vec3(-sin(ang) * vCirc, cos(ang) * vCirc, 0.0);
  } else {
    p.xyz += v.xyz * uDt;
  }

  float speed = length(v.xyz);
  v.w = clamp(speed * 0.042, 0.0, 2.2);
  positions[idx] = p;
  velocities[idx] = v;
}
)GLSL";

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
    float w = clamp(log(max(1.5, bodies[i].posGm.w)) * 0.35, 0.3, 6.5);
    sink += (28.0 * w) * inversesqrt(dot(d, d) + 520.0);
  }
  return baseZ - min(250.0, sink);
}

void main() {
  vec4 farClip = uInvViewProj * vec4(vNdc, 1.0, 1.0);
  vec3 farWorld = farClip.xyz / max(1e-6, abs(farClip.w));
  vec3 rd = normalize(farWorld - uCamEye);

  // Einstein gravitational lensing deflection
  vec3 deflect = vec3(0.0);
  vec3 ringGlow = vec3(0.0);
  for (int i = 0; i < uBodyCount; ++i) {
    vec3 bPos = bodies[i].posGm.xyz;
    vec3 toB = bPos - uCamEye;
    float tp = dot(toB, rd);
    if (tp > 0.0) {
      vec3 cl = uCamEye + rd * tp - bPos;
      float b2 = dot(cl, cl);
      float w = clamp(log(max(1.5, bodies[i].posGm.w)) * 0.38, 0.25, 6.5);
      float rEin = bodies[i].colorRad.w * (1.2 + 0.45 * w);
      deflect -= normalize(cl + vec3(1e-4)) * (w * 24.0 / (b2 + rEin * rEin + 90.0));
      float rdDist = abs(sqrt(b2) - rEin * 1.3);
      ringGlow += bodies[i].colorRad.rgb * exp(-rdDist * rdDist * 0.014) * clamp(w * 0.14, 0.0, 0.85) * 0.32;
    }
  }

  vec3 lDir = normalize(rd + deflect * 0.24);
  vec3 galN = normalize(vec3(0.24, -0.38, 0.89));
  float band = exp(-pow(abs(dot(lDir, galN)), 2.0) * 14.0);
  float neb = noise3(lDir * 5.0 + vec3(0.0, 0.0, uTime * 0.01));
  vec3 col = vec3(0.004, 0.006, 0.018) + vec3(0.04, 0.06, 0.15) * band * smoothstep(0.25, 0.85, neb) + ringGlow;

  float scales[2] = float[2](82.0, 180.0);
  for (int l = 0; l < 2; ++l) {
    vec3 sp = lDir * scales[l];
    vec3 cell = floor(sp);
    vec3 lp = fract(sp) - 0.5;
    float rnd = hash13(cell + float(l) * 19.7);
    float th = (l == 0) ? 0.972 : 0.986;
    if (rnd > th) {
      vec3 jit = (vec3(hash13(cell + 3.1), hash13(cell + 8.3), hash13(cell + 4.7)) - 0.5) * 0.55;
      float d = length(lp - jit);
      float core = exp(-d * d * ((l == 0) ? 54.0 : 88.0));
      vec3 tint = mix(vec3(0.64, 0.78, 1.0), vec3(1.0, 0.86, 0.62), fract(rnd * 37.3));
      col += tint * core * ((l == 0) ? 2.4 : 1.4) * ((rnd - th) / (1.0 - th));
    }
  }

  // Analytic 5-step curved 3D spacetime geodesic funnel
  if (uShowGrid != 0 && abs(rd.z) > 0.022) {
    float baseZ = uHubPos.z - 22.0;
    float tHit = (baseZ - uCamEye.z) / rd.z;
    if (tHit > 4.0 && tHit < 4600.0) {
      for (int it = 0; it < 5; ++it) {
        vec2 xy = uCamEye.xy + rd.xy * tHit;
        float hz = evalSheetZ(xy, baseZ);
        tHit -= ((uCamEye.z + rd.z * tHit) - hz) / rd.z * 0.72;
      }
      vec3 hitP = uCamEye + rd * tHit;
      float fz = evalSheetZ(hitP.xy, baseZ);
      vec2 rel = hitP.xy - uHubPos.xy;
      float rad = length(rel);
      float fade = 1.0 - smoothstep(460.0, 880.0, rad);
      if (tHit > 4.0 && abs(hitP.z - fz) < 12.0 && fade > 0.005) {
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
        float sinkAmt = clamp((baseZ - fz) * 0.012, 0.0, 1.8);
        vec3 gridCol = mix(vec3(0.22, 0.32, 0.78), vec3(0.95, 0.68, 0.25), clamp(sinkAmt * 0.55, 0.0, 1.0));
        col += gridCol * fade * (pat * (0.28 + 0.55 * sinkAmt) + 0.02 * sinkAmt);
      }
    }
  }

  fragColor = vec4(col, 1.0);
}
)GLSL";

// Million-Particle Relativistic Doppler Filament Shader (reads directly from Compute SSBOs!)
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

out vec3 vColor;

void main() {
  uint idx = uint(gl_VertexID);
  vec4 p = positions[idx];
  vec4 v = velocities[idx];

  vec4 clip = uViewProj * vec4(p.xyz, 1.0);
  gl_Position = clip;

  float dist = max(35.0, clip.w);
  gl_PointSize = clamp(uPointScale / dist, 1.15, 4.2);

  // Relativistic Doppler beaming: approaching gas shifts sapphire-cyan, receding shifts amber-crimson!
  vec3 viewDir = normalize(p.xyz - uCamEye);
  float doppler = clamp(-dot(normalize(v.xyz + vec3(1e-4)), viewDir), -1.0, 1.0);
  float heat = clamp(v.w, 0.0, 1.8);

  vec3 warmAmber = vec3(1.0, 0.48, 0.14);
  vec3 hotGold = vec3(1.0, 0.84, 0.52);
  vec3 blueShift = vec3(0.32, 0.74, 1.0);

  vec3 base = mix(warmAmber, hotGold, clamp(heat * 0.65, 0.0, 1.0));
  base = mix(base, blueShift, clamp(doppler * 0.55 + 0.18, 0.0, 0.88));
  float beaming = 1.0 + doppler * 0.48;
  vColor = base * (0.28 + heat * 0.42) * beaming;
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
  float falloff = exp(-r2 * 3.4);
  fragColor = vec4(vColor * falloff, falloff);
}
)GLSL";

static const char* kSphereVs = R"GLSL(
#version 460 core
layout(location = 0) in vec3 aPos;
layout(location = 1) in vec3 aNormal;

struct GpuBody {
  vec4 posGm;
  vec4 colorRad;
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
  float r = max(2.2, b.colorRad.w);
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

  // Massive star / compact object (G*M > 2000)
  if (b.posGm.w > 2000.0) {
    float gran = 0.5 + 0.5 * sin(n.x * 13.0 + uTime * 1.4) * cos(n.y * 13.0 - uTime * 1.1);
    vec3 core = mix(baseCol * 1.8, vec3(1.0, 0.96, 0.86) * 4.2, pow(ndotv, 0.65));
    vec3 limb = pow(1.0 - ndotv, 2.2) * baseCol * 2.8;
    fragColor = vec4(core * (0.9 + 0.25 * gran) + limb, 1.0);
    return;
  }

  vec3 diff = vec3(0.18) * baseCol;
  for (int i = 0; i < uBodyCount; ++i) {
    if (i == vBodyIdx || bodies[i].posGm.w <= 2000.0) continue;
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

static const char* kBloomBlurFs = R"GLSL(
#version 460 core
in vec2 vUv;
out vec4 fragColor;
uniform sampler2D uTex;
uniform vec2 uStep;
uniform int uBrightPass;

vec3 extractBright(vec3 c) {
  float lum = max(c.r, max(c.g, c.b));
  float soft = clamp(lum - 0.82 + 0.4, 0.0, 0.8);
  soft = (soft * soft) / 1.6;
  float k = max(soft, lum - 0.82) / max(lum, 1e-4);
  return min(c * k, vec3(18.0));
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
  float vig = clamp(1.0 - dot(c, c) * 0.38, 0.58, 1.0);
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
  // Flip Y so top-down CPU RGBA HUD buffer renders top-left cleanly
  vec4 c = texture(uHudTex, vec2(vUv.x, 1.0 - vUv.y));
  fragColor = c;
}
)GLSL";

} // namespace BlackwellShaders
