# BLACKWELL COSMOS — Native C++20 NVIDIA RTX 5070 1M-Particle GPU Observatory

A zero-browser, bare-metal **C++20 + NVIDIA CUDA 13.0 Driver API (PTX JIT) + OpenGL 4.6 Compute Shader + NVML + PipeWire** celestial observatory built specifically to push your **NVIDIA GeForce RTX 5070 Laptop GPU (8 GB GDDR7, Blackwell `sm_120`)** to its true hardware limit.

## Why This Unlocks Your RTX 5070 Blackwell

- **Automatic Direct NVIDIA PRIME Offload (`__NV_PRIME_RENDER_OFFLOAD=1`)**: The binary self-bootstraps directly onto your RTX 5070 (`libnvidia-glcore.so.580.196.07` & `libcuda.so.1`) on startup—zero browser sandbox, zero Chrome flags, and zero Optimus PCIe frame readback.
- **Up to `1,048,576` (`1.05 Million`) Live 3D Gravitating Particles in GDDR7 VRAM**: A native GLSL 4.60 Compute Shader (`local_size_x = 256`) evolves over **1 million** 3D relativistic protoplanetary/accretion particles entirely inside GDDR7 SSBOs alongside 8-substep 4th-order Symplectic Yoshida massive stars, black holes, gas giants, and shepherd moons, colored by live relativistic Doppler blue/redshift.
- **Bare-Metal CUDA 13.0 PTX Silicon Benchmark (`--benchmark`)**: Compiles PTX kernels directly to native Blackwell `sm_120` SASS via `libnvidia-ptxjitcompiler.so.1` to benchmark **2,097,152 accretion particles × 64 attractors** and **32,768 × 32,768 all-pairs $O(N^2)$ 3D gravity** (`> 1 Billion` pairwise 3D force evaluations/step), reporting real **FP32 TFLOP/s** and **NVML Silicon Telemetry** (`SM Clock MHz`, `Watts`, `°C`, `VRAM`).
- **Live NVML Silicon HUD & Native 48 kHz PipeWire Audio**: Queries `libnvidia-ml.so.1` live for GPU load, wattage, temperature, SM clock, and GDDR7 usage while streaming 48 kHz stereo float32 Keplerian Just-Intonation chimes directly to Linux PipeWire (`pw-cat`).
- **100% HARMONICES `?u=` & `.json` Import**: Load any universe created on `https://harmonices.app` directly into a 1-million-particle native GPU simulation!

## Quick Start

```bash
cd /home/gerard-paraison/Projects/harmonices-blackwell
make

# 1. Launch the interactive native RTX 5070 window (524K particles; press '4' for 1,048,576!)
./bin/blackwell-cosmos

# 2. Launch directly with 1,048,576 live GDDR7 particles
make million

# 3. Run the bare-metal CUDA 13.0 PTX Silicon Benchmark (TFLOP/s & Billion pairs/sec)
make benchmark

# 4. Import any https://harmonices.app/?u=... share link or .json file
./bin/blackwell-cosmos --import 'https://harmonices.app/?u=...'

# 5. Record a 60 FPS hardware NVENC MP4 cinema clip
./bin/blackwell-cosmos --particles 1048576 --record blackwell-1m.mp4 --seconds 10
```

## Interactive Controls

| Key / Mouse | Action |
| --- | --- |
| **Left-Drag** / **Scroll Wheel** | 360° 3D Orbit Camera / Zoom (`140` – `2,800` units) |
| **`1` / `2` / `3` / `4`** | Scale live GDDR7 GPU particles: **`131K` / `262K` / `524K` / `1,048,576`** |
| **`P`** / **`R`** | Cycle Astrophysical Presets (`TRAPPIST-1 Disk`, `Gargantua Binary`, `Hyperion Rings`, `Orpheus Spiral`, `Figure-8 Storm`) / Reset |
| **`V`** | Toggle VSync (`Uncapped 200–500+ FPS` vs `Display Sync`) |
| **`M`** | Mute / Unmute 48 kHz Stereo PipeWire Keplerian Synthesizer |
| **`B`** / **`G`** / **`H`** / **`A`** | Toggle HDR Bloom / 3D Spacetime Funnel / Silicon HUD / Auto-Spin |
| **`Space`** / **`Esc`** | Pause Simulation / Quit |

