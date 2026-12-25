// CPU checks for the shared physics, chimes and options. Build and run with: make test
#include "app_options.hpp"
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

  // One body on a circular orbit: one chime per spoke, so four per turn, with sensible pitch and loudness.
  for (double fps : {30.0, 60.0, 144.0}) {
    std::vector<MassiveBody> pair(2);
    pair[0].pulseGlow = 2.0f;
    int chimes = 0, bad = 0, turns = 5;
    double period = 40.0, w = 6.283185307 / period, dt = 6.0 / fps;
    for (double t = 0; t < turns * period; t += dt) {
      double a = 0.4 + w * t;
      pair[1].px = 150 * std::cos(a); pair[1].py = 150 * std::sin(a);
      pair[1].vx = -150 * w * std::sin(a); pair[1].vy = 150 * w * std::cos(a);
      updateOrbitChimes(pair, t, static_cast<float>(1.0 / fps), [&](float hz, float pan, float velocity) {
        ++chimes;
        if (hz < 65 || hz > 1760 || std::abs(pan) > 0.75f || velocity < 0.2f || velocity > 1.0f) ++bad;
      });
    }
    check(chimes == 4 * turns && bad == 0, "chimes in five turns", chimes);
    check(pair[0].pulseGlow == 0.0f, "glow of the central body fades", pair[0].pulseGlow);
  }

  auto parse = [](std::vector<std::string> args) {
    std::vector<char*> argv{const_cast<char*>("app")};
    for (auto& a : args) argv.push_back(a.data());
    CommonOptions o;
    for (int i = 1; i < static_cast<int>(argv.size()); ++i) parseCommonOption(static_cast<int>(argv.size()), argv.data(), i, o);
    return o;
  };
  CommonOptions o = parse({"--preset", "3", "--unknown", "--particles", "200000", "-i", "file.json"});
  check(o.presetOneBased == 3 && o.particles == 200000 && o.importArg == "file.json", "options are read", o.particles);
  check(parse({"--particles", "-5"}).particles == 16384, "negative particle count", parse({"--particles", "-5"}).particles);
  check(parse({"--particles", "99999999999999999999"}).particles == 1048576, "huge particle count", 0);
  check(parse({"--particles"}).particles == 1048576 && parse({}).presetOneBased == 1, "missing value keeps defaults", 0);

  // Universe import: a valid body, then the same body with one field replaced by hostile values.
  auto body = [](int field, const std::string& value, const std::string& name = "A") {
    std::vector<std::string> f{"\"" + name + "\"", "2", "50", "6", "100", "20", "1", "2", "3", "4", "5", "6"};
    if (field >= 0) f[field] = value;
    std::string s;
    for (auto& x : f) s += (s.empty() ? "[" : ",") + x;
    return s + "]";
  };
  auto universe = [](const std::string& b) { return "{\"v\":1,\"b\":[" + b + "]}"; };
  auto load = [](const std::string& arg, size_t want) { // want = 0 means rejected with a reason
    BlackwellPreset p;
    std::string why;
    bool ok = importHarmonicesUniverse(arg, p, &why);
    return want ? (ok && p.bodies.size() == want) : (!ok && !why.empty());
  };
  auto base64 = [](const std::string& in) {
    const char* t = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789-_";
    std::string out;
    unsigned acc = 0; int bits = 0;
    for (unsigned char c : in) { acc = (acc << 8) | c; bits += 8; while (bits >= 6) { bits -= 6; out += t[(acc >> bits) & 63]; } }
    if (bits) out += t[(acc << (6 - bits)) & 63];
    return out;
  };
  const std::string two = universe(body(-1, "") + ", " + body(1, "\"giant\"", "B & [C], D"));
  check(load(two, 2), "import JSON, names with & , [ ]", 2);
  check(load("https://harmonices.app/?u=" + base64(two) + "&x=1", 2) && load(base64(two), 2), "import link and token", 2);
  { std::ofstream("bin/test-universe.json") << two; }
  check(load("bin/test-universe.json", 2), "import file", 2);
  std::remove("bin/test-universe.json");
  BlackwellPreset one;
  const bool oneOk = importHarmonicesUniverse(universe(body(10, "null")), one);
  check(oneOk && one.bodies[0].name == "A" && one.bodies[0].mass == 50 &&
        one.bodies[0].kind == 2 && one.bodies[0].colorIndex == 3 && one.bodies[0].voiceOffset == 4, "import field values", oneOk);

  std::string many;
  for (int i = 0; i < 63; ++i) many += body(-1, "") + ",";
  check(load(universe(many), 63) && load(universe(many + body(-1, "")), 0), "63 bodies load, 64 are refused", 63);
  check(load(two + std::string(1000001 - two.size(), ' '), 0) && load(two + std::string(1000000 - two.size(), ' '), 2), "1 MB limit", 1000000);
  int wrong = 0;
  for (int f = 1; f <= 11; ++f)
    for (const char* v : {"1e400", "-1e400", "nan", "inf"}) wrong += !load(universe(body(f, v)), 0);
  check(wrong == 0, "infinite and NaN fields are refused: missed", wrong);
  wrong = 0;
  for (int f = 1; f <= 11; ++f)
    for (const char* v : {"1e300", "-1e308"}) wrong += !load(universe(body(f, v)), (f >= 4 && f <= 7) || f >= 10 ? 0 : 1);
  check(wrong == 0, "huge fields are clamped or refused: wrong", wrong);
  wrong = 0;
  for (size_t n = 0; n < two.size() - 2; ++n) wrong += !load(two.substr(0, n), 0);
  check(wrong == 0, "truncated input is refused: missed", wrong);
  check(load(universe("5," + body(-1, "")), 0) && load("no-such-file.json", 0) && load("", 0), "malformed input is refused", 0);
  check(load(universe(body(4, "null") + "," + body(-1, "")), 1), "body without a required number is skipped", 1);
  return failures ? 1 : 0;
}
