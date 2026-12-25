#pragma once
// Symplectic 4th-Order 3D Yoshida Physics, Astrophysical Presets, PipeWire Audio Pitch Mapping,
// and HARMONICES (?u= base64url / .json) Universe Importer for BLACKWELL COSMOS.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

struct Vec3f {
  float x = 0.0f;
  float y = 0.0f;
  float z = 0.0f;
};

struct MassiveBody {
  std::string name;
  int kind = 2; // 0=star/compact, 1=giant, 2=terrestrial, 3=moon, 4=comet
  double mass = 1.0;
  float radius = 5.0f;
  double px = 0.0, py = 0.0, pz = 0.0;
  double vx = 0.0, vy = 0.0, vz = 0.0;
  int colorIndex = 0;
  int voiceOffset = 0;
  double prevAngle = 999.0;
  double lastPluckTime = -10.0;
  float pulseGlow = 0.0f;
  std::deque<Vec3f> trail = {};
  bool isBlackHole = false;
  bool isPulsar = false;
  bool isRogue = false;
  float kerrSpin = 0.92f;
  Vec3f spinAxis = {0.0f, 0.16f, 0.987f};
  bool isGalaxyCore = false; // Set only on the two cores of a dual-galaxy preset
};

struct BlackwellPreset {
  std::string id;
  std::string title;
  std::string subtitle;
  double softening = 1.5;
  double timeScale = 1.0;
  float inclinationDeg = 22.0f;
  float diskInnerR = 48.0f;
  float diskOuterR = 430.0f;
  float diskThickness = 14.0f;
  bool counterRotateOuterDisk = false;
  bool dualGalaxyCollision = false;
  bool kerrShowcase = false;
  float selfGravityStrength = 1.0f;
  float sphPressureStrength = 1.0f;
  std::vector<MassiveBody> bodies;
};

inline void zeroBarycenter3D(std::vector<MassiveBody>& bodies) {
  if (bodies.empty()) return;
  double totM = 0.0, cx = 0.0, cy = 0.0, cz = 0.0, cvx = 0.0, cvy = 0.0, cvz = 0.0;
  for (const auto& b : bodies) {
    totM += b.mass;
    cx += b.mass * b.px;
    cy += b.mass * b.py;
    cz += b.mass * b.pz;
    cvx += b.mass * b.vx;
    cvy += b.mass * b.vy;
    cvz += b.mass * b.vz;
  }
  if (totM <= 0.0) return;
  cx /= totM; cy /= totM; cz /= totM;
  cvx /= totM; cvy /= totM; cvz /= totM;
  for (auto& b : bodies) {
    b.px -= cx; b.py -= cy; b.pz -= cz;
    b.vx -= cvx; b.vy -= cvy; b.vz -= cvz;
  }
}

inline MassiveBody makeOrbiter(
    const std::string& name, int kind, double mass, float radius,
    double a, double phase, double enclosedMass, int colorIndex,
    int voiceOffset = 0, double incRad = 0.0, double nodeRad = 0.0,
    double eccFactor = 1.0, bool retrograde = false) {
  double xFlat = a * std::cos(phase);
  double yFlat = a * std::sin(phase);
  double speed = std::sqrt((enclosedMass + mass) / a) * eccFactor;
  double dir = retrograde ? -1.0 : 1.0;
  double vxFlat = -std::sin(phase) * speed * dir;
  double vyFlat = std::cos(phase) * speed * dir;

  // Rotate orbital plane around line of nodes (cos(node), sin(node), 0) by incRad
  double ux = std::cos(nodeRad), uy = std::sin(nodeRad);
  auto rot = [&](double x, double y, double z, double& ox, double& oy, double& oz) {
    double c = std::cos(incRad), s = std::sin(incRad);
    double dot = ux * x + uy * y;
    double crx = -uy * z;
    double cry = ux * z;
    double crz = ux * y - uy * x;
    ox = x * c + crx * s + ux * dot * (1.0 - c);
    oy = y * c + cry * s + uy * dot * (1.0 - c);
    oz = z * c + crz * s;
  };

  MassiveBody b;
  b.name = name;
  b.kind = kind;
  b.mass = mass;
  b.radius = radius;
  b.colorIndex = colorIndex;
  b.voiceOffset = voiceOffset;
  rot(xFlat, yFlat, 0.0, b.px, b.py, b.pz);
  rot(vxFlat, vyFlat, 0.0, b.vx, b.vy, b.vz);
  return b;
}

inline void stepYoshida4_3D(std::vector<MassiveBody>& bodies, double h, double G, double softening) {
  const size_t n = bodies.size();
  if (n == 0 || h == 0.0) return;
  static const double cbrt2 = std::cbrt(2.0);
  static const double w1 = 1.0 / (2.0 - cbrt2);
  static const double w0 = -cbrt2 / (2.0 - cbrt2);
  static const double c[4] = {w1 * 0.5, (w0 + w1) * 0.5, (w0 + w1) * 0.5, w1 * 0.5};
  static const double d[3] = {w1, w0, w1};
  const double eps2 = softening * softening;

  std::vector<double> ax(n, 0.0), ay(n, 0.0), az(n, 0.0);
  auto accel = [&]() {
    std::fill(ax.begin(), ax.end(), 0.0);
    std::fill(ay.begin(), ay.end(), 0.0);
    std::fill(az.begin(), az.end(), 0.0);
    for (size_t i = 0; i < n; ++i) {
      for (size_t j = i + 1; j < n; ++j) {
        double dx = bodies[j].px - bodies[i].px;
        double dy = bodies[j].py - bodies[i].py;
        double dz = bodies[j].pz - bodies[i].pz;
        double r2 = std::max(1e-8, dx * dx + dy * dy + dz * dz + eps2);
        double invR = 1.0 / std::sqrt(r2);
        double s = G * invR * invR * invR;
        ax[i] += dx * s * bodies[j].mass;
        ay[i] += dy * s * bodies[j].mass;
        az[i] += dz * s * bodies[j].mass;
        ax[j] -= dx * s * bodies[i].mass;
        ay[j] -= dy * s * bodies[i].mass;
        az[j] -= dz * s * bodies[i].mass;
      }
    }
  };

  for (int stage = 0; stage < 3; ++stage) {
    for (size_t i = 0; i < n; ++i) {
      bodies[i].px += c[stage] * h * bodies[i].vx;
      bodies[i].py += c[stage] * h * bodies[i].vy;
      bodies[i].pz += c[stage] * h * bodies[i].vz;
    }
    accel();
    for (size_t i = 0; i < n; ++i) {
      bodies[i].vx += d[stage] * h * ax[i];
      bodies[i].vy += d[stage] * h * ay[i];
      bodies[i].vz += d[stage] * h * az[i];
    }
  }
  for (size_t i = 0; i < n; ++i) {
    bodies[i].px += c[3] * h * bodies[i].vx;
    bodies[i].py += c[3] * h * bodies[i].vy;
    bodies[i].pz += c[3] * h * bodies[i].vz;
  }
}

// Jacobi sweeps per level of the cascadic multigrid Poisson solver (32^3, 64^3, 128^3 grids). Most of the
// work is done on the cheap coarse levels. Counts must be odd: the ping-pong has to finish in PhiA.
constexpr int poissonSweeps(int gridDim) { return gridDim <= 32 ? 41 : (gridDim <= 64 ? 21 : 7); }

// Expanding blast front following the Sedov-Taylor law R = Rmax (t / T)^(2/5) in simulation time.
// Starts at R = 47, where the gas behind the front moves at about 118 units per time unit.
struct SupernovaRing {
  static constexpr float kStartRadius = 47.0f, kMaxRadius = 225.0f, kDuration = 6.0f;
  Vec3f center;
  float radius = kStartRadius;
  float maxRadius = kMaxRadius;
  float age = kDuration * std::pow(kStartRadius / kMaxRadius, 2.5f);

  // Advances the front and returns the rate g for this step: gas inside the old radius moves outward at
  // g * r, so it follows r ~ R^(3/4) (post-shock gas moves at 3/4 of the front speed for gamma = 5/3).
  float advance(float dt) {
    float r0 = radius;
    age += dt;
    radius = std::min(maxRadius, maxRadius * std::pow(age / kDuration, 0.4f));
    return dt > 0.0f ? (std::pow(radius / r0, 0.75f) - 1.0f) / dt : 0.0f;
  }
  bool finished() const { return radius >= maxRadius; }
};

// Simplified dynamical friction between two galaxy cores: while their stellar haloes overlap, the cores'
// relative velocity decays exponentially. Stands in for the drag of the star swarm, which exerts no force
// on the cores. The rate is tuned, not derived from the live star density. Conserves momentum.
inline void applyCoreDynamicalFriction(std::vector<MassiveBody>& bodies, double h) {
  constexpr double kRate = 0.01, kHaloRadius = 265.0, kFalloff = 80.0;
  MassiveBody* a = nullptr;
  MassiveBody* b = nullptr;
  for (auto& body : bodies) {
    if (!body.isGalaxyCore) continue;
    if (!a) a = &body;
    else { b = &body; break; }
  }
  if (!b) return;
  double dx = b->px - a->px, dy = b->py - a->py, dz = b->pz - a->pz;
  double r = std::sqrt(dx * dx + dy * dy + dz * dz);
  double overlap = r < kHaloRadius ? 1.0 : std::exp(-(r - kHaloRadius) / kFalloff);
  double k = std::expm1(-kRate * overlap * h);
  double wx = b->vx - a->vx, wy = b->vy - a->vy, wz = b->vz - a->vz;
  double fa = b->mass / (a->mass + b->mass), fb = 1.0 - fa;
  a->vx -= fa * k * wx; a->vy -= fa * k * wy; a->vz -= fa * k * wz;
  b->vx += fb * k * wx; b->vy += fb * k * wy; b->vz += fb * k * wz;
}

// Merges at most one touching pair that includes a black hole. Returns true and the merged position if it
// did; call until it returns false. Outside dual-galaxy presets only pairs involving a rogue can merge.
inline bool mergeOneBlackHolePair(std::vector<MassiveBody>& bodies, bool dualGalaxy, Vec3f& mergedPos) {
  for (size_t i = 0; i < bodies.size(); ++i) {
    for (size_t j = i + 1; j < bodies.size(); ++j) {
      MassiveBody& a = bodies[i];
      const MassiveBody& b = bodies[j];
      if (!a.isBlackHole && !b.isBlackHole) continue;
      if (!a.isRogue && !b.isRogue && !dualGalaxy) continue;
      double dx = b.px - a.px, dy = b.py - a.py, dz = b.pz - a.pz;
      if (std::sqrt(dx * dx + dy * dy + dz * dz) >= (a.radius + b.radius) * 0.72) continue;

      double m1 = a.mass, m2 = b.mass, mt = m1 + m2;
      a.px = (m1 * a.px + m2 * b.px) / mt;
      a.py = (m1 * a.py + m2 * b.py) / mt;
      a.pz = (m1 * a.pz + m2 * b.pz) / mt;
      a.vx = (m1 * a.vx + m2 * b.vx) / mt;
      a.vy = (m1 * a.vy + m2 * b.vy) / mt;
      a.vz = (m1 * a.vz + m2 * b.vz) / mt;
      a.mass = std::min(65000.0, mt);
      a.radius = std::min(28.0f, std::cbrt(static_cast<float>(mt / 1000.0)) * 6.8f);
      a.isBlackHole = true;
      a.isPulsar = false;
      a.isRogue = a.isRogue && b.isRogue;
      a.isGalaxyCore = a.isGalaxyCore || b.isGalaxyCore;
      a.kerrSpin = 0.95f;
      a.pulseGlow = 2.5f;
      mergedPos = {static_cast<float>(a.px), static_cast<float>(a.py), static_cast<float>(a.pz)};
      bodies.erase(bodies.begin() + static_cast<std::ptrdiff_t>(j));
      return true;
    }
  }
  return false;
}

inline std::vector<BlackwellPreset> buildBlackwellPresets() {
  std::vector<BlackwellPreset> out;

  // 1. Gargantua Kerr Spinning Black Hole + Relativistic Plasma Torus (Full GR Geodesic Ray-Tracer!)
  {
    BlackwellPreset p;
    p.id = "gargantua_kerr";
    p.title = "Gargantua Kerr Black Hole";
    p.subtitle = "Spinning a=0.94 Black Hole Geodesic Ray-Tracer + Self-Gravitating Plasma";
    p.softening = 2.6;
    p.timeScale = 1.0;
    p.diskInnerR = 148.0f;
    p.diskOuterR = 440.0f;
    p.diskThickness = 8.5f;
    p.kerrShowcase = true;
    p.selfGravityStrength = 0.85f;
    p.sphPressureStrength = 1.0f;

    MassiveBody bh{"Gargantua Singularity", 0, 32000.0, 29.0f, 0, 0, 0, 0, 0, 0, 0, -12};
    bh.isBlackHole = true;
    bh.kerrSpin = 0.94f;
    bh.spinAxis = {0.0f, 0.12f, 0.993f};
    p.bodies.push_back(bh);

    auto pulsar = makeOrbiter("Miller Relativistic Pulsar", 0, 520.0, 6.2f, 172.0, 0.6, 32000.0, 2, 7, 0.18, 0.4, 0.96);
    pulsar.isPulsar = true;
    p.bodies.push_back(pulsar);

    p.bodies.push_back(makeOrbiter("Mann Tidal Giant", 1, 460.0, 9.6f, 256.0, -1.7, 32520.0, 1, 0, -0.20, 2.1));
    p.bodies.push_back(makeOrbiter("Edmunds Outer World", 2, 180.0, 7.2f, 355.0, 2.3, 32980.0, 5, -5, 0.15, 4.0));
    zeroBarycenter3D(p.bodies);
    out.push_back(p);
  }

  // 2. Milky Way x Andromeda 1-Million-Star Self-Gravitating Galaxy Merger & Gas Shockwaves!
  {
    BlackwellPreset p;
    p.id = "milkyway_andromeda";
    p.title = "Milky Way x Andromeda Merger";
    p.subtitle = "Two 524K-Star Self-Gravitating Spiral Galaxies + Supersonic Shock Fronts";
    p.softening = 3.6;
    p.timeScale = 0.95;
    p.diskInnerR = 46.0f;
    p.diskOuterR = 265.0f;
    p.diskThickness = 9.5f;
    p.dualGalaxyCollision = true;
    p.selfGravityStrength = 1.35f;
    p.sphPressureStrength = 1.15f;

    // Galaxy A Core (Sagittarius A* SMBH) and Galaxy B Core (Andromeda M31* SMBH) on a bound, decaying orbit.
    MassiveBody sgrA{"Sagittarius A* SMBH", 0, 14500.0, 15.0f, -215.0, -95.0, 28.0, 5.2, 13.5, -1.4, 0, -12};
    sgrA.isBlackHole = true;
    sgrA.kerrSpin = 0.88f;
    sgrA.spinAxis = {0.18f, -0.28f, 0.94f};

    MassiveBody m31{"Andromeda M31* SMBH", 0, 16500.0, 16.0f, 215.0, 95.0, -28.0, -4.6, -12.0, 1.2, 2, -7};
    m31.isBlackHole = true;
    m31.kerrSpin = 0.91f;
    m31.spinAxis = {-0.24f, 0.22f, 0.94f};

    sgrA.isGalaxyCore = m31.isGalaxyCore = true;

    // Keep the approach direction but rescale the relative speed to 0.65 of circular, so the pair is bound.
    {
      double M = sgrA.mass + m31.mass;
      double dx = m31.px - sgrA.px, dy = m31.py - sgrA.py, dz = m31.pz - sgrA.pz;
      double wx = m31.vx - sgrA.vx, wy = m31.vy - sgrA.vy, wz = m31.vz - sgrA.vz;
      double r = std::sqrt(dx * dx + dy * dy + dz * dz);
      double k = 0.65 * std::sqrt(M / r) / std::sqrt(wx * wx + wy * wy + wz * wz);
      double fa = m31.mass / M, fb = sgrA.mass / M;
      sgrA.vx = -fa * k * wx; sgrA.vy = -fa * k * wy; sgrA.vz = -fa * k * wz;
      m31.vx = fb * k * wx; m31.vy = fb * k * wy; m31.vz = fb * k * wz;
    }
    p.bodies.push_back(sgrA);
    p.bodies.push_back(m31);

    // Companion globular cluster / dwarf galaxy cores
    MassiveBody lmc{"LMC Cluster Core", 1, 520.0, 7.6f, -310.0, 62.0, 52.0, 14.5, 18.0, -2.0, 4, 4};
    MassiveBody m32{"M32 Satellite Core", 1, 560.0, 7.8f, 305.0, -68.0, -46.0, -14.0, -17.5, 2.2, 1, 2};
    p.bodies.push_back(lmc);
    p.bodies.push_back(m32);

    zeroBarycenter3D(p.bodies);
    out.push_back(p);
  }

  // 3. TRAPPIST-1 Protoplanetary Disk (7 resonant worlds carving real gravitational Lindblad gaps!)
  {
    BlackwellPreset p;
    p.id = "trappist_disk";
    p.title = "TRAPPIST-1 Protoplanetary Disk";
    p.subtitle = "7 Resonant Exoplanets Carving Live Gravitational Rings";
    p.softening = 1.5;
    p.timeScale = 1.05;
    p.diskInnerR = 44.0f;
    p.diskOuterR = 395.0f;
    p.diskThickness = 10.0f;

    MassiveBody star{"TRAPPIST-1a", 0, 22000.0, 17.5f, 0, 0, 0, 0, 0, 0, 0, -12};
    p.bodies.push_back(star);
    const double beats[7] = {24, 15, 9, 6, 4, 3, 2};
    const char* names[7] = {"1b", "1c", "1d", "1e", "1f", "1g", "1h"};
    const double masses[7] = {18.0, 22.0, 14.0, 26.0, 32.0, 38.0, 19.0}; // Enhanced disk-sculpting mass
    const float radii[7] = {5.4f, 5.3f, 4.4f, 4.9f, 5.2f, 5.6f, 4.2f};
    const double phases[7] = {-1.45, 0.4, 2.2, -0.7, 1.15, -2.5, 0.85};
    double enc = star.mass;
    for (int i = 0; i < 7; ++i) {
      double a = 64.0 * std::pow(beats[0] / beats[i], 2.0 / 3.0);
      double inc = ((i % 2 == 0) ? 1.0 : -1.0) * (0.16 + 0.03 * (i % 3));
      auto b = makeOrbiter(std::string("TRAPPIST-") + names[i], 2, masses[i], radii[i], a, phases[i], enc, (i + 1) % 6, 0, inc, i * 2.39996);
      enc += masses[i];
      p.bodies.push_back(b);
    }
    zeroBarycenter3D(p.bodies);
    out.push_back(p);
  }

  // 2. Gargantua Binary Kerr Accretion Storm
  {
    BlackwellPreset p;
    p.id = "gargantua_binary";
    p.title = "Gargantua Binary Accretion";
    p.subtitle = "Twin Supermassive Cores Shredding a Relativistic Spiral Torus";
    p.softening = 2.2;
    p.timeScale = 1.1;
    p.diskInnerR = 78.0f;
    p.diskOuterR = 470.0f;
    p.diskThickness = 18.0f;

    double sep = 62.0;
    double m1 = 15500.0, m2 = 11500.0;
    double tot = m1 + m2;
    double r1 = sep * (m2 / tot), r2 = sep * (m1 / tot);
    double omega = std::sqrt(tot / (sep * sep * sep));

    MassiveBody s1{"Gargantua A", 0, m1, 16.5f, -r1, 0, 6.0, 0, -r1 * omega, 1.2, 0, -12};
    s1.isBlackHole = true;
    s1.kerrSpin = 0.90f;
    MassiveBody s2{"Gargantua B", 0, m2, 14.0f, r2, 0, -6.0, 0, r2 * omega, -1.5, 3, -7};
    s2.isBlackHole = true;
    s2.kerrSpin = 0.86f;
    p.bodies.push_back(s1);
    p.bodies.push_back(s2);
    p.bodies.push_back(makeOrbiter("Helios Circumbinary I", 1, 210.0, 9.6f, 168.0, 0.7, tot, 2, 0, 0.28, 0.6));
    p.bodies.push_back(makeOrbiter("Aether Circumbinary II", 1, 180.0, 9.0f, 258.0, -1.8, tot + 210.0, 1, -4, -0.32, 2.1));
    p.bodies.push_back(makeOrbiter("Nyx Outer Sentinel", 2, 35.0, 6.0f, 355.0, 2.4, tot + 390.0, 4, -8, 0.22, 4.0, 1.0, true));
    zeroBarycenter3D(p.bodies);
    out.push_back(p);
  }

  // 3. Hyperion Shepherd Moon Rings
  {
    BlackwellPreset p;
    p.id = "hyperion_rings";
    p.title = "Hyperion Shepherd Moon Choir";
    p.subtitle = "Twin Gas Giants & Hill-Sphere Moons Sculpting Braided Rings";
    p.softening = 1.4;
    p.timeScale = 1.0;
    p.diskInnerR = 55.0f;
    p.diskOuterR = 420.0f;
    p.diskThickness = 11.0f;

    MassiveBody star{"Hyperion Prime", 0, 24000.0, 18.0f, 0, 0, 0, 0, 0, 0, 0, -12};
    p.bodies.push_back(star);
    auto g1 = makeOrbiter("Atlas I", 1, 340.0, 10.0f, 128.0, 0.45, 24000.0, 1, 0, 0.24, 0.5);
    MassiveBody m1{"Lyra Ia", 3, 0.4, 3.8f, g1.px + 15.8, g1.py, g1.pz + 2.5, g1.vx, g1.vy + std::sqrt(340.4 / 15.8), g1.vz, 4, 11};
    auto g2 = makeOrbiter("Okeanos II", 1, 485.0, 11.0f, 248.0, -1.7, 24340.0, 2, -6, -0.28, 2.4);
    MassiveBody m2{"Siren IIa", 3, 0.5, 4.0f, g2.px + 21.0, g2.py, g2.pz - 3.0, g2.vx, g2.vy - std::sqrt(485.5 / 21.0), g2.vz, 5, 4};
    auto outer = makeOrbiter("Vesper Halo", 2, 42.0, 6.2f, 340.0, 1.3, 24825.0, 3, -4, 0.34, 4.1, 1.0, true);
    p.bodies.push_back(g1);
    p.bodies.push_back(m1);
    p.bodies.push_back(g2);
    p.bodies.push_back(m2);
    p.bodies.push_back(outer);
    zeroBarycenter3D(p.bodies);
    out.push_back(p);
  }

  // 4. Orpheus Counter-Rotating Spiral Density Wave
  {
    BlackwellPreset p;
    p.id = "orpheus_spiral";
    p.title = "Orpheus Counter-Rotating Galaxy";
    p.subtitle = "Counter-Revolving Giants Driving Two-Arm Spiral Density Waves";
    p.softening = 1.6;
    p.timeScale = 1.05;
    p.diskInnerR = 46.0f;
    p.diskOuterR = 450.0f;
    p.diskThickness = 13.0f;
    p.counterRotateOuterDisk = true;

    MassiveBody star{"Orpheus Core", 0, 25000.0, 18.0f, 0, 0, 0, 0, 0, 0, 0, -12};
    p.bodies.push_back(star);
    p.bodies.push_back(makeOrbiter("Eurydice Inner", 2, 24.0, 5.5f, 72.0, 0.2, 25000.0, 5, 7, 0.18, 0.0));
    p.bodies.push_back(makeOrbiter("Lyra Resonance", 1, 290.0, 9.8f, 136.0, 1.9, 25024.0, 1, 2, -0.22, 1.7));
    p.bodies.push_back(makeOrbiter("Counter-Giant I", 1, 410.0, 10.6f, 224.0, -0.9, 25314.0, 3, -4, 0.26, 3.2, 0.96, true));
    p.bodies.push_back(makeOrbiter("Counter-Halo II", 1, 190.0, 8.6f, 332.0, 2.5, 25724.0, 2, -9, -0.30, 4.9, 1.0, true));
    zeroBarycenter3D(p.bodies);
    out.push_back(p);
  }

  // 5. Figure-8 Three-Body Tidal Storm
  {
    BlackwellPreset p;
    p.id = "figure8_storm";
    p.title = "Chenciner-Montgomery 3-Star Storm";
    p.subtitle = "Equal-Mass Figure-8 Choreography Slinging Relativistic Tidal Streams";
    p.softening = 2.0;
    p.timeScale = 0.95;
    p.diskInnerR = 120.0f;
    p.diskOuterR = 480.0f;
    p.diskThickness = 26.0f;

    const double L = 175.0;
    const double M = 7600.0;
    const double vScale = std::sqrt(M / L);
    const double x1 = 0.97000436 * L, y1 = -0.24308753 * L;
    const double vx3 = -0.93240737 * vScale, vy3 = -0.86473146 * vScale;
    p.bodies.push_back({"Alpha Tri", 0, M, 14.5f, x1, y1, 14.0, -0.5 * vx3, -0.5 * vy3, 1.2, 0, -5});
    p.bodies.push_back({"Beta Tri", 0, M, 14.5f, -x1, -y1, -14.0, -0.5 * vx3, -0.5 * vy3, 1.2, 2, 0});
    p.bodies.push_back({"Gamma Tri", 0, M, 14.5f, 0.0, 0.0, 0.0, vx3, vy3, -2.4, 3, 4});
    zeroBarycenter3D(p.bodies);
    out.push_back(p);
  }

  return out;
}

// ============================================================================
// HARMONICES ?u= Base64URL & JSON Universe Decoder (100% compatible with harmonices.app)
// ============================================================================
inline std::string base64UrlDecode(const std::string& input) {
  std::string b64;
  b64.reserve(input.size() + 4);
  for (char c : input) {
    if (c == '-') b64.push_back('+');
    else if (c == '_') b64.push_back('/');
    else if ((c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '+' || c == '/')
      b64.push_back(c);
  }
  while (b64.size() % 4 != 0) b64.push_back('=');

  auto val = [](char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
  };

  std::string out;
  for (size_t i = 0; i + 3 < b64.size(); i += 4) {
    int a = val(b64[i]), b = val(b64[i + 1]), c = val(b64[i + 2]), d = val(b64[i + 3]);
    if (a < 0 || b < 0) break;
    out.push_back(static_cast<char>((a << 2) | (b >> 4)));
    if (b64[i + 2] != '=' && c >= 0) {
      out.push_back(static_cast<char>(((b & 15) << 4) | (c >> 2)));
      if (b64[i + 3] != '=' && d >= 0) {
        out.push_back(static_cast<char>(((c & 3) << 6) | d));
      }
    }
  }
  return out;
}

// Loads a universe from a file, a harmonices.app link, or JSON text. The input is untrusted: anything over the
// limits below, any number that is not finite, or a body list that is cut off rejects the whole import.
// On failure returns false and, if error is given, says why.
inline bool importHarmonicesUniverse(const std::string& arg, BlackwellPreset& outPreset, std::string* error = nullptr) {
  constexpr size_t kMaxBytes = 1000000;
  constexpr size_t kMaxImportBodies = 63; // One of the 64 drawn bodies stays free for a flung object
  constexpr double kMaxPosition = 100000.0, kMaxVelocity = 10000.0;
  auto fail = [&](const std::string& why) {
    if (error) *error = why;
    return false;
  };

  std::string jsonText;
  auto firstChar = arg.find_first_not_of(" \t\r\n");
  if (firstChar != std::string::npos && arg[firstChar] == '{') {
    jsonText = arg;
  } else if (std::ifstream f(arg, std::ios::binary); f.good()) {
    jsonText.resize(kMaxBytes + 1);
    f.read(jsonText.data(), static_cast<std::streamsize>(jsonText.size()));
    jsonText.resize(static_cast<size_t>(f.gcount()));
  } else {
    auto pos = arg.find("u=");
    std::string token = (pos != std::string::npos) ? arg.substr(pos + 2) : arg;
    token = token.substr(0, token.find('&'));
    jsonText = (!token.empty() && token.front() == '{') ? token : base64UrlDecode(token);
  }
  if (jsonText.size() > kMaxBytes) return fail("the universe is larger than 1 MB");

  auto bKey = jsonText.find("\"b\"");
  auto outerOpen = (bKey == std::string::npos) ? std::string::npos : jsonText.find('[', bKey);
  if (outerOpen == std::string::npos) return fail("no file, link or JSON with a list of bodies was found");

  std::vector<MassiveBody> bodies;
  size_t cur = outerOpen + 1;
  while (true) {
    cur = jsonText.find_first_not_of(" \n\r\t,", cur);
    if (cur == std::string::npos) return fail("the list of bodies is cut off");
    if (jsonText[cur] == ']') break;
    if (jsonText[cur] != '[') return fail("the list of bodies is malformed");

    // Split the body into fields. Commas and brackets inside quotes belong to the text.
    std::vector<std::string> fields(1);
    bool quoted = false, closed = false;
    for (++cur; cur < jsonText.size() && !closed; ++cur) {
      char c = jsonText[cur];
      if (c == '"') quoted = !quoted;
      if (!quoted && c == ']') closed = true;
      else if (!quoted && c == ',') fields.emplace_back();
      else fields.back().push_back(c);
    }
    if (!closed) return fail("the list of bodies is cut off");

    // Body format: ["Name", kind (0..4 or "star"/...), mass, radius, x, y, vx, vy, colorIndex, voiceOffset, optional z, optional vz]
    auto unquote = [](const std::string& text, std::string& out) {
      size_t q1 = text.find('"'), q2 = text.rfind('"');
      if (q1 == std::string::npos || q2 == q1) return false;
      out = text.substr(q1 + 1, q2 - q1 - 1);
      return true;
    };
    MassiveBody mb;
    if (fields.size() < 10 || !unquote(fields[0], mb.name)) continue;

    double nums[11] = {}; // kind, mass, radius, x, y, vx, vy, color, voice, z, vz
    bool complete = true;
    std::string kindName;
    const bool namedKind = unquote(fields[1], kindName);
    if (namedKind) nums[0] = kindName == "star" ? 0 : kindName == "giant" ? 1 : kindName == "moon" ? 3 : kindName == "comet" ? 4 : 2;
    for (size_t k = namedKind ? 1 : 0; k < 11 && k + 1 < fields.size(); ++k) {
      const char* text = fields[k + 1].c_str();
      char* end = nullptr;
      double value = std::strtod(text, &end);
      if (end == text) {
        if (k < 9) complete = false; // z and vz are optional and stay 0
        continue;
      }
      if (!std::isfinite(value)) return fail("a body has a number that is too large or not a number");
      nums[k] = value;
    }
    if (!complete) continue;
    if (std::max({std::abs(nums[3]), std::abs(nums[4]), std::abs(nums[9])}) > kMaxPosition)
      return fail("a body is more than 100,000 units from the centre");
    if (std::max({std::abs(nums[5]), std::abs(nums[6]), std::abs(nums[10])}) > kMaxVelocity)
      return fail("a body is faster than 10,000 units");
    if (bodies.size() == kMaxImportBodies) return fail("the universe has more than 63 bodies");

    mb.kind = static_cast<int>(std::clamp(nums[0], 0.0, 4.0));
    mb.mass = std::clamp(nums[1], 0.01, 60000.0);
    mb.radius = static_cast<float>(std::clamp(nums[2], 2.5, 28.0));
    mb.px = nums[3];
    mb.py = nums[4];
    mb.vx = nums[5];
    mb.vy = nums[6];
    mb.colorIndex = static_cast<int>(std::clamp(nums[7], 0.0, 5.0));
    mb.voiceOffset = static_cast<int>(std::clamp(nums[8], -24.0, 24.0));
    mb.pz = nums[9];
    mb.vz = nums[10];
    bodies.push_back(mb);
  }

  if (bodies.empty()) return fail("no usable bodies were found");
  zeroBarycenter3D(bodies);
  outPreset.id = "imported_harmonices";
  outPreset.title = "Imported HARMONICES Universe";
  outPreset.subtitle = std::to_string(bodies.size()) + " Worlds + GPU Accretion Swarm";
  outPreset.softening = 1.5;
  outPreset.timeScale = 1.0;
  outPreset.diskInnerR = 48.0f;
  outPreset.diskOuterR = 430.0f;
  outPreset.diskThickness = 14.0f;
  outPreset.bodies = std::move(bodies);
  return true;
}

// Kepler Just Intonation pitch mapper (matches harmonices.app D3 = 146.832 Hz)
inline float mapOrbitToKeplerHz(double rHub, int voiceOffset) {
  static constexpr double ratios[7] = {1.0, 9.0 / 8.0, 5.0 / 4.0, 4.0 / 3.0, 3.0 / 2.0, 5.0 / 3.0, 15.0 / 8.0};
  double clamped = std::clamp(rHub, 32.0, 460.0);
  double norm = 1.0 - std::log(clamped / 32.0) / std::log(460.0 / 32.0);
  int rawStep = static_cast<int>(std::lround(norm * (7.0 * 2.4))) + voiceOffset / 2;
  rawStep = std::clamp(rawStep, -7, 20);
  int oct = (rawStep >= 0) ? (rawStep / 7) : ((rawStep - 6) / 7);
  int deg = ((rawStep % 7) + 7) % 7;
  double freq = 146.832 * std::pow(2.0, oct) * ratios[deg];
  return static_cast<float>(std::clamp(freq, 65.0, 1760.0));
}

// Plays a chime whenever a body crosses one of the four meridian spokes around body 0, and fades each body's
// glow. Calls pluck(freqHz, pan, velocity) per chime. Call once per frame after merges, not while paused.
template <class Pluck>
void updateOrbitChimes(std::vector<MassiveBody>& bodies, double simTime, float wallDt, Pluck&& pluck) {
  for (auto& b : bodies) b.pulseGlow = std::max(0.0f, b.pulseGlow - wallDt * 1.8f);
  for (size_t i = 1; i < bodies.size(); ++i) {
    MassiveBody& b = bodies[i];
    double rx = b.px - bodies[0].px, ry = b.py - bodies[0].py, rz = b.pz - bodies[0].pz;
    double ang = std::atan2(ry, rx);
    if (b.prevAngle < 10.0 && simTime - b.lastPluckTime > 0.18) {
      static const double spokes[4] = {-1.5707963, 0.0, 1.5707963, 3.1415926};
      for (double sp : spokes) {
        double d0 = std::atan2(std::sin(b.prevAngle - sp), std::cos(b.prevAngle - sp));
        double d1 = std::atan2(std::sin(ang - sp), std::cos(ang - sp));
        if (((d0 < 0 && d1 >= 0) || (d0 > 0 && d1 <= 0)) && std::abs(d1 - d0) < 1.2) {
          double r = std::sqrt(rx * rx + ry * ry + rz * rz);
          pluck(mapOrbitToKeplerHz(r, b.voiceOffset), std::clamp(static_cast<float>(rx / 280.0), -0.75f, 0.75f),
                std::clamp(static_cast<float>(std::sqrt(b.vx * b.vx + b.vy * b.vy) / 18.0), 0.2f, 1.0f));
          b.lastPluckTime = simTime;
          b.pulseGlow = 1.4f;
          break;
        }
      }
    }
    b.prevAngle = ang;
  }
}
