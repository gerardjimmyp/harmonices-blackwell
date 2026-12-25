#pragma once
// Native 48 kHz Stereo Float32 Polyphonic Keplerian Synthesizer + Virial Tidal Drone
// Streams directly to Linux PipeWire (/usr/bin/pw-cat) on a dedicated background thread.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <mutex>
#include <thread>
#include <vector>

class PipeWireSynthesizer {
 public:
  struct Voice {
    bool active = false;
    float freq = 220.0f;
    float freqGlidePerSample = 0.0f;
    float phase1 = 0.0f;
    float phase2 = 0.0f;
    float phase3 = 0.0f;
    float env = 0.0f;
    float decayPerSample = 0.99994f;
    float panL = 0.7f;
    float panR = 0.7f;
  };

  ~PipeWireSynthesizer() { stop(); }

  void start() {
    if (running_.load()) return;
    stop(); // Joins a worker that ended on its own because pw-cat went away
    std::signal(SIGPIPE, SIG_IGN);
    pipe_ = popen("pw-cat --playback --raw --rate 48000 --channels 2 --format f32 --latency 40ms - 2>/dev/null", "w");
    if (!pipe_) return;
    running_.store(true);
    worker_ = std::thread([this]() { audioLoop(); });
  }

  void stop() {
    running_.store(false);
    if (worker_.joinable()) worker_.join();
    if (pipe_) {
      pclose(pipe_);
      pipe_ = nullptr;
    }
  }

  void setMuted(bool m) { muted_.store(m); }
  bool isMuted() const { return muted_.load(); }
  void toggleMute() { muted_.store(!muted_.load()); }

  void triggerPluck(float freqHz, float pan, float velocity) {
    if (muted_.load() || !running_.load()) return;
    std::lock_guard<std::mutex> lk(mtx_);
    int slot = 0;
    float minEnv = 999.0f;
    for (int i = 0; i < kMaxVoices; ++i) {
      if (!voices_[i].active) {
        slot = i;
        break;
      }
      if (voices_[i].env < minEnv) {
        minEnv = voices_[i].env;
        slot = i;
      }
    }
    Voice& v = voices_[slot];
    v.active = true;
    v.freq = freqHz;
    v.freqGlidePerSample = 0.0f;
    v.phase1 = 0.0f;
    v.phase2 = 0.0f;
    v.phase3 = 0.0f;
    v.env = std::min(0.28f, 0.09f + velocity * 0.16f);
    v.decayPerSample = 0.999945f; // ~1.9s crystalline decay at 48 kHz
    float p = std::max(-0.75f, std::min(0.75f, pan));
    v.panL = std::sqrt(0.5f * (1.0f - p));
    v.panR = std::sqrt(0.5f * (1.0f + p));
  }

  // LIGO-inspired gravitational-wave inspiral chirp when launching a Rogue Black Hole / Pulsar!
  void triggerGravitationalChirp(float pan, bool heavyBlackHole = true) {
    if (muted_.load() || !running_.load()) return;
    triggerGlideVoice(heavyBlackHole ? 52.0f : 140.0f, heavyBlackHole ? 0.0038f : 0.0085f,
                      0.30f, 0.999935f, pan);
    triggerGlideVoice(heavyBlackHole ? 78.0f : 210.0f, heavyBlackHole ? 0.0052f : 0.0110f,
                      0.18f, 0.999930f, -pan * 0.5f);
  }

  // Cataclysmic Type-II Supernova sub-bass shock rumble + harmonic crystalline cluster!
  void triggerSupernovaBoom(float pan) {
    if (muted_.load() || !running_.load()) return;
    triggerGlideVoice(64.0f, -0.00045f, 0.36f, 0.999968f, pan * 0.4f);
    triggerGlideVoice(44.0f, -0.00020f, 0.34f, 0.999972f, 0.0f);
    triggerGlideVoice(293.66f, 0.0008f, 0.16f, 0.999950f, pan);
    triggerGlideVoice(440.0f, -0.0012f, 0.14f, 0.999945f, -pan);
  }

 private:
  static constexpr int kSampleRate = 48000;
  static constexpr int kMaxVoices = 24;
  static constexpr int kChunkFrames = 512;

  FILE* pipe_ = nullptr;
  std::atomic<bool> running_{false};
  std::atomic<bool> muted_{false};
  std::mutex mtx_;
  Voice voices_[kMaxVoices]{};
  std::thread worker_;

  void triggerGlideVoice(float startFreq, float glidePerSample, float amp, float decay, float pan) {
    std::lock_guard<std::mutex> lk(mtx_);
    int slot = 0;
    float minEnv = 999.0f;
    for (int i = 0; i < kMaxVoices; ++i) {
      if (!voices_[i].active) { slot = i; break; }
      if (voices_[i].env < minEnv) { minEnv = voices_[i].env; slot = i; }
    }
    Voice& v = voices_[slot];
    v.active = true;
    v.freq = startFreq;
    v.freqGlidePerSample = glidePerSample;
    v.phase1 = v.phase2 = v.phase3 = 0.0f;
    v.env = amp;
    v.decayPerSample = decay;
    float p = std::max(-0.75f, std::min(0.75f, pan));
    v.panL = std::sqrt(0.5f * (1.0f - p));
    v.panR = std::sqrt(0.5f * (1.0f + p));
  }

  void audioLoop() {
    std::vector<float> buf(kChunkFrames * 2, 0.0f);
    std::vector<float> delayL(16800, 0.0f); // 350ms stereo cosmic delay
    std::vector<float> delayR(27180, 0.0f); // 566ms golden-ratio right tap
    size_t idxL = 0, idxR = 0;
    float droneP1 = 0.0f, droneP2 = 0.0f, droneP3 = 0.0f;
    constexpr float twoPi = 6.283185307f;

    while (running_.load()) {
      const bool muted = muted_.load();
      {
        std::lock_guard<std::mutex> lk(mtx_);
        for (int f = 0; f < kChunkFrames; ++f) {
          float sL = 0.0f, sR = 0.0f;
          if (!muted) {
            // Warm D2 (73.416 Hz) + A2 (110 Hz) + D3 (146.832 Hz) tidal drone
            droneP1 += twoPi * 73.416f / kSampleRate;
            droneP2 += twoPi * 110.0f / kSampleRate;
            droneP3 += twoPi * 146.832f / kSampleRate;
            if (droneP1 > twoPi) droneP1 -= twoPi;
            if (droneP2 > twoPi) droneP2 -= twoPi;
            if (droneP3 > twoPi) droneP3 -= twoPi;
            float drone = (std::sin(droneP1) * 0.45f + std::sin(droneP2) * 0.30f + std::sin(droneP3) * 0.25f) * 0.045f;
            sL += drone;
            sR += drone;

            for (int i = 0; i < kMaxVoices; ++i) {
              Voice& v = voices_[i];
              if (!v.active) continue;
              v.freq = std::max(28.0f, std::min(2400.0f, v.freq + v.freqGlidePerSample));
              v.phase1 += twoPi * v.freq / kSampleRate;
              v.phase2 += twoPi * (v.freq * 2.0f) / kSampleRate;
              v.phase3 += twoPi * (v.freq * 3.99f) / kSampleRate;
              if (v.phase1 > twoPi) v.phase1 -= twoPi;
              if (v.phase2 > twoPi) v.phase2 -= twoPi;
              if (v.phase3 > twoPi) v.phase3 -= twoPi;

              float sample = (std::sin(v.phase1) + 0.32f * std::sin(v.phase2) + 0.12f * std::sin(v.phase3) * v.env * 3.0f) * v.env;
              sL += sample * v.panL;
              sR += sample * v.panR;
              v.env *= v.decayPerSample;
              if (v.env < 0.00015f) v.active = false;
            }
          }

          // Stereo ping-pong shimmer delay
          float dL = delayL[idxL];
          float dR = delayR[idxR];
          delayL[idxL] = sL + dR * 0.30f;
          delayR[idxR] = sR + dL * 0.30f;
          idxL = (idxL + 1) % delayL.size();
          idxR = (idxR + 1) % delayR.size();

          float outL = std::tanh((sL + dL * 0.32f) * 0.9f);
          float outR = std::tanh((sR + dR * 0.32f) * 0.9f);
          buf[f * 2 + 0] = outL;
          buf[f * 2 + 1] = outR;
        }
      }

      if (pipe_) {
        size_t written = std::fwrite(buf.data(), sizeof(float) * 2, kChunkFrames, pipe_);
        if (written < static_cast<size_t>(kChunkFrames) || std::fflush(pipe_) != 0) {
          running_.store(false); // pw-cat is missing or has died: stay silent
          break;
        }
      }
    }
  }
};

