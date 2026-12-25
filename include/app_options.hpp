#pragma once
// Command-line options shared by the Linux, Windows and macOS front ends.

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <string>

struct CommonOptions {
  static constexpr long kMinParticles = 16384, kMaxParticles = 1048576;
  std::string importArg; // Empty = no import
  uint32_t particles = static_cast<uint32_t>(kMaxParticles);
  int presetOneBased = 1;
};

// Handles argv[i] if it is a shared option followed by a value: stores the value, moves i onto it and
// returns true. Otherwise returns false and changes nothing.
inline bool parseCommonOption(int argc, char** argv, int& i, CommonOptions& options) {
  if (i + 1 >= argc) return false;
  const std::string name = argv[i];
  const char* value = argv[i + 1];
  if (name == "--import" || name == "-i") {
    options.importArg = value;
  } else if (name == "--particles") {
    options.particles = static_cast<uint32_t>(
        std::clamp(std::strtol(value, nullptr, 10), CommonOptions::kMinParticles, CommonOptions::kMaxParticles));
  } else if (name == "--preset") {
    options.presetOneBased = static_cast<int>(std::clamp(std::strtol(value, nullptr, 10), 1L, 1000L));
  } else {
    return false;
  }
  ++i;
  return true;
}
