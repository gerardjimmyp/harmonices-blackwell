// CPU checks for the shared body physics. Build and run with: make test
#include "harmonices_import.hpp"
#include <cstdio>

static int failures = 0;
static void check(bool ok, const char* what, double value) {
  std::printf("%s  %s (%.4g)\n", ok ? "ok  " : "FAIL", what, value);
  if (!ok) ++failures;
}

static double separation(const std::vector<MassiveBody>& b) {
  return std::sqrt(std::pow(b[1].px - b[0].px, 2) + std::pow(b[1].py - b[0].py, 2) + std::pow(b[1].pz - b[0].pz, 2));
}

// Runs a preset frame by frame like the apps do; returns wall seconds of the first merge, or -1.
static double runPreset(const BlackwellPreset& p, double fps, double speed, double seconds, std::vector<MassiveBody>& b) {
  b = p.bodies;
  double dt = 6.0 * p.timeScale * speed / fps;
  for (int f = 1; f <= seconds * fps; ++f) {
    for (int s = 0; s < 8; ++s) {
      stepYoshida4_3D(b, dt / 8, 1.0, p.softening);
      if (p.dualGalaxyCollision) applyCoreDynamicalFriction(b, dt / 8);
    }
    Vec3f pos;
    if (mergeOneBlackHolePair(b, p.dualGalaxyCollision, pos)) return f / fps;
  }
  return -1;
}

int main() {
  auto presets = buildBlackwellPresets();
  std::vector<MassiveBody> b;
  for (const auto& p : presets) {
    if (!p.dualGalaxyCollision) {
      check(runPreset(p, 60, 1, 30, b) < 0, (p.id + ": no spontaneous merge").c_str(), 0);
      continue;
    }
    const auto& q = p.bodies;
    double v2 = std::pow(q[1].vx - q[0].vx, 2) + std::pow(q[1].vy - q[0].vy, 2) + std::pow(q[1].vz - q[0].vz, 2);
    double energy = 0.5 * v2 - (q[0].mass + q[1].mass) / separation(q);
    check(energy < 0, "galaxy cores start bound: energy", energy);
    for (double fps : {30.0, 60.0, 144.0})
      for (double speed : {0.5, 1.0, 2.0, 4.0}) {
        double t = runPreset(p, fps, speed, 90 / speed, b);
        char label[80];
        std::snprintf(label, sizeof label, "merge at %.0f fps, %.1fx: seconds", fps, speed);
        check(t > 0, label, t);
        double mom = 0, scale = 0;
        for (auto& m : b) { mom += m.mass * m.vx; scale += m.mass * std::abs(m.vx); }
        check(std::abs(mom) < 1e-9 * scale, "  momentum conserved: relative drift", std::abs(mom) / scale);
      }
  }

  // Supernova: t^(2/5) front, gas stays behind it, and the outcome barely depends on frame rate.
  double finalR[3][2];
  int row = 0;
  for (double fps : {30.0, 60.0, 144.0}) {
    SupernovaRing ring;
    double r[2] = {20.0, 100.0}, overshoot = -1e9, lawError = 0;
    bool swept[2] = {false, false};
    float dt = static_cast<float>(6.0 / fps);
    while (!ring.finished()) {
      float r0 = ring.radius, g = ring.advance(dt);
      for (int i = 0; i < 2; ++i) {
        if (r[i] <= r0) { r[i] += r[i] * g * dt; swept[i] = true; }
        if (swept[i]) overshoot = std::max(overshoot, r[i] - ring.radius);
      }
      if (!ring.finished()) lawError = std::max(lawError, std::abs(ring.radius / 225.0 - std::pow(ring.age / 6.0, 0.4)));
    }
    check(lawError < 1e-4, "blast follows t^(2/5): error", lawError);
    check(overshoot < 0.01, "blast gas stays behind front: overshoot", overshoot);
    finalR[row][0] = r[0]; finalR[row++][1] = r[1];
  }
  for (int i = 0; i < 2; ++i) {
    double lo = std::min({finalR[0][i], finalR[1][i], finalR[2][i]}), hi = std::max({finalR[0][i], finalR[1][i], finalR[2][i]});
    check(hi - lo < 15, "blast radius spread across 30/60/144 fps", hi - lo);
  }

  // Two separate rogue pairs touching in the same frame are both reported.
  std::vector<MassiveBody> four(4);
  for (int i = 0; i < 4; ++i) {
    four[i].mass = 1000; four[i].radius = 10; four[i].isBlackHole = four[i].isRogue = true;
    four[i].px = (i / 2) * 500.0 + (i % 2) * 5.0;
  }
  Vec3f pos;
  int merges = 0;
  while (mergeOneBlackHolePair(four, false, pos)) ++merges;
  check(merges == 2 && four.size() == 2, "simultaneous merges", merges);
  return failures ? 1 : 0;
}
