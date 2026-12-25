// Linux: the synthesizer must stay silent, not crash or spin, when pw-cat is missing or dies. Run with: make test
#include "pipewire_synth.hpp"
#include <chrono>
#include <cstdlib>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <string>

static void sleepMs(int ms) { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); }

int main() {
  namespace fs = std::filesystem;
  std::string dir = (fs::temp_directory_path() / "blackwell-audio-test-XXXXXX").string();
  if (!mkdtemp(dir.data())) return 1;
  const std::string path = std::getenv("PATH") ? std::getenv("PATH") : "/usr/bin:/bin";
  auto fakePwCat = [&](const char* script) {
    std::ofstream(dir + "/pw-cat") << "#!/bin/sh\n" << script << "\n";
    fs::permissions(dir + "/pw-cat", fs::perms::owner_all);
  };

  setenv("PATH", dir.c_str(), 1); // No pw-cat at all
  for (int i = 0; i < 150; ++i) { PipeWireSynthesizer s; s.start(); sleepMs(i % 8); }
  std::puts("ok    pw-cat missing: 150 runs without a crash");

  setenv("PATH", (dir + ":" + path).c_str(), 1);
  fakePwCat("exit 0");
  for (int i = 0; i < 100; ++i) { PipeWireSynthesizer s; s.start(); sleepMs(i % 8); s.stop(); s.start(); }
  std::puts("ok    pw-cat exits at once: 100 runs with a restart");

  fakePwCat("head -c 100000 > /dev/null");
  {
    PipeWireSynthesizer s;
    s.start();
    sleepMs(300);
    std::clock_t c0 = std::clock();
    sleepMs(700);
    double cpu = static_cast<double>(std::clock() - c0) / CLOCKS_PER_SEC;
    std::printf("%s  pw-cat dies later: %.3f s CPU in 0.7 s\n", cpu < 0.1 ? "ok  " : "FAIL", cpu);
    if (cpu >= 0.1) { fs::remove_all(dir); return 1; }
  }
  fs::remove_all(dir);
  return 0;
}
