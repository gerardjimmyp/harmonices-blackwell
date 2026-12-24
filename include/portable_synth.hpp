#pragma once
// Zero-Dependency Cross-Platform 48 kHz Stereo Polyphonic Keplerian & Gravitational Synthesizer
// - macOS (Apple Silicon M1-M5): Native CoreAudio AudioToolbox (AudioQueue.h)
// - Windows 10/11 (x64):         Native WinMM waveOut (mmsystem.h)

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

#if defined(__APPLE__)
#include <AudioToolbox/AudioQueue.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <mmsystem.h>
#endif

class PortableSynthesizer {
 public:
  struct Voice {
    bool active = false;
    float freq = 220.0f;
    float freqGlidePerSample = 0.0f;
    float phase1 = 0.0f;
    float phase2 = 0.0f;
    float phase3 = 0.0f;
    float env = 0.0f;
    float decayPerSample = 0.999945f;
    float panL = 0.7f;
    float panR = 0.7f;
  };

  PortableSynthesizer() : delayL_(16800, 0.0f), delayR_(27180, 0.0f) {}
  ~PortableSynthesizer() { stop(); }

  void setMuted(bool m) { muted_.store(m); }
  bool isMuted() const { return muted_.load(); }
  void toggleMute() { muted_.store(!muted_.load()); }

  void triggerPluck(float freqHz, float pan, float velocity) {
    if (muted_.load() || !running_.load()) return;
    triggerGlideVoice(freqHz, 0.0f, std::min(0.28f, 0.09f + velocity * 0.16f), 0.999945f, pan);
  }

  void triggerGravitationalChirp(float pan, bool heavyBlackHole = true) {
    if (muted_.load() || !running_.load()) return;
    triggerGlideVoice(heavyBlackHole ? 52.0f : 140.0f, heavyBlackHole ? 0.0038f : 0.0085f, 0.30f, 0.999935f, pan);
    triggerGlideVoice(heavyBlackHole ? 78.0f : 210.0f, heavyBlackHole ? 0.0052f : 0.0110f, 0.18f, 0.999930f, -pan * 0.5f);
  }

  void triggerSupernovaBoom(float pan) {
    if (muted_.load() || !running_.load()) return;
    triggerGlideVoice(64.0f, -0.00045f, 0.36f, 0.999968f, pan * 0.4f);
    triggerGlideVoice(44.0f, -0.00020f, 0.34f, 0.999972f, 0.0f);
    triggerGlideVoice(293.66f, 0.0008f, 0.16f, 0.999950f, pan);
    triggerGlideVoice(440.0f, -0.0012f, 0.14f, 0.999945f, -pan);
  }

  void renderFloatStereo(float* outInterleaved, int frames) {
    const bool muted = muted_.load();
    constexpr float twoPi = 6.283185307f;
    std::lock_guard<std::mutex> lk(mtx_);

    for (int f = 0; f < frames; ++f) {
      float sL = 0.0f, sR = 0.0f;
      if (!muted) {
        droneP1_ += twoPi * 73.416f / kSampleRate;
        droneP2_ += twoPi * 110.0f / kSampleRate;
        droneP3_ += twoPi * 146.832f / kSampleRate;
        if (droneP1_ > twoPi) droneP1_ -= twoPi;
        if (droneP2_ > twoPi) droneP2_ -= twoPi;
        if (droneP3_ > twoPi) droneP3_ -= twoPi;
        float drone = (std::sin(droneP1_) * 0.45f + std::sin(droneP2_) * 0.30f + std::sin(droneP3_) * 0.25f) * 0.045f;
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

      float dL = delayL_[idxL_];
      float dR = delayR_[idxR_];
      delayL_[idxL_] = sL + dR * 0.30f;
      delayR_[idxR_] = sR + dL * 0.30f;
      idxL_ = (idxL_ + 1) % delayL_.size();
      idxR_ = (idxR_ + 1) % delayR_.size();

      outInterleaved[f * 2 + 0] = std::tanh((sL + dL * 0.32f) * 0.9f);
      outInterleaved[f * 2 + 1] = std::tanh((sR + dR * 0.32f) * 0.9f);
    }
  }

#if defined(__APPLE__)
  void start() {
    if (running_.load()) return;
    AudioStreamBasicDescription fmt{};
    fmt.mSampleRate = kSampleRate;
    fmt.mFormatID = kAudioFormatLinearPCM;
    fmt.mFormatFlags = kAudioFormatFlagIsFloat | kAudioFormatFlagIsPacked;
    fmt.mBytesPerPacket = 8;
    fmt.mFramesPerPacket = 1;
    fmt.mBytesPerFrame = 8;
    fmt.mChannelsPerFrame = 2;
    fmt.mBitsPerChannel = 32;

    if (AudioQueueNewOutput(&fmt, &PortableSynthesizer::appleCallback, this, nullptr, nullptr, 0, &queue_) != noErr) {
      return;
    }
    running_.store(true);
    for (int i = 0; i < 3; ++i) {
      AudioQueueAllocateBuffer(queue_, kChunkFrames * 8, &buffers_[i]);
      appleCallback(this, queue_, buffers_[i]);
    }
    AudioQueueStart(queue_, nullptr);
  }

  void stop() {
    if (!running_.exchange(false)) return;
    if (queue_) {
      AudioQueueStop(queue_, true);
      AudioQueueDispose(queue_, true);
      queue_ = nullptr;
    }
  }

 private:
  AudioQueueRef queue_ = nullptr;
  AudioQueueBufferRef buffers_[3]{};

  static void appleCallback(void* userData, AudioQueueRef q, AudioQueueBufferRef buf) {
    auto* self = static_cast<PortableSynthesizer*>(userData);
    if (!self->running_.load()) return;
    self->renderFloatStereo(static_cast<float*>(buf->mAudioData), kChunkFrames);
    buf->mAudioDataByteSize = kChunkFrames * 8;
    AudioQueueEnqueueBuffer(q, buf, 0, nullptr);
  }

#elif defined(_WIN32)
  void start() {
    if (running_.load()) return;
    WAVEFORMATEX wfx{};
    wfx.wFormatTag = WAVE_FORMAT_PCM;
    wfx.nChannels = 2;
    wfx.nSamplesPerSec = kSampleRate;
    wfx.wBitsPerSample = 16;
    wfx.nBlockAlign = 4;
    wfx.nAvgBytesPerSec = kSampleRate * 4;

    if (waveOutOpen(&hWaveOut_, WAVE_MAPPER, &wfx, reinterpret_cast<DWORD_PTR>(&PortableSynthesizer::winCallback),
                    reinterpret_cast<DWORD_PTR>(this), CALLBACK_FUNCTION) != MMSYSERR_NOERROR) {
      return;
    }
    running_.store(true);
    for (int i = 0; i < 4; ++i) {
      pcmBufs_[i].resize(kChunkFrames * 2, 0);
      std::memset(&headers_[i], 0, sizeof(WAVEHDR));
      headers_[i].lpData = reinterpret_cast<LPSTR>(pcmBufs_[i].data());
      headers_[i].dwBufferLength = kChunkFrames * 4;
      waveOutPrepareHeader(hWaveOut_, &headers_[i], sizeof(WAVEHDR));
      fillAndWriteWinBuffer(i);
    }
  }

  void stop() {
    if (!running_.exchange(false)) return;
    if (hWaveOut_) {
      waveOutReset(hWaveOut_);
      for (int i = 0; i < 4; ++i) {
        waveOutUnprepareHeader(hWaveOut_, &headers_[i], sizeof(WAVEHDR));
      }
      waveOutClose(hWaveOut_);
      hWaveOut_ = nullptr;
    }
  }

 private:
  HWAVEOUT hWaveOut_ = nullptr;
  WAVEHDR headers_[4]{};
  std::vector<int16_t> pcmBufs_[4];

  void fillAndWriteWinBuffer(int slot) {
    if (!running_.load()) return;
    std::vector<float> tmp(kChunkFrames * 2);
    renderFloatStereo(tmp.data(), kChunkFrames);
    for (int i = 0; i < kChunkFrames * 2; ++i) {
      float cl = std::max(-1.0f, std::min(1.0f, tmp[i]));
      pcmBufs_[slot][i] = static_cast<int16_t>(cl * 32760.0f);
    }
    waveOutWrite(hWaveOut_, &headers_[slot], sizeof(WAVEHDR));
  }

  static void CALLBACK winCallback(HWAVEOUT, UINT uMsg, DWORD_PTR dwInstance, DWORD_PTR dwParam1, DWORD_PTR) {
    if (uMsg != WOM_DONE) return;
    auto* self = reinterpret_cast<PortableSynthesizer*>(dwInstance);
    if (!self || !self->running_.load()) return;
    auto* hdr = reinterpret_cast<WAVEHDR*>(dwParam1);
    for (int i = 0; i < 4; ++i) {
      if (&self->headers_[i] == hdr) {
        self->fillAndWriteWinBuffer(i);
        break;
      }
    }
  }
#else
 public:
  void start() {}
  void stop() {}
#endif

 private:
  static constexpr int kSampleRate = 48000;
  static constexpr int kMaxVoices = 24;
  static constexpr int kChunkFrames = 1024;

  std::atomic<bool> running_{false};
  std::atomic<bool> muted_{false};
  std::mutex mtx_;
  Voice voices_[kMaxVoices]{};
  std::vector<float> delayL_;
  std::vector<float> delayR_;
  size_t idxL_ = 0;
  size_t idxR_ = 0;
  float droneP1_ = 0.0f, droneP2_ = 0.0f, droneP3_ = 0.0f;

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
};

