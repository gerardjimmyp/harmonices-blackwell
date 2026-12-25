# BLACKWELL COSMOS v2.0

**Cross-Platform Bare-Metal GPU Astrophysics Sandbox** (Apple Silicon **M1–M5 Metal 3**, **NVIDIA RTX 5070 Blackwell CUDA 13.0 / OpenGL 4.6**, and **Windows x64**), plus a zero-install WebGPU Compute edition live at **[https://harmonices.app](https://harmonices.app)** (*3D WebGPU* view).

## Four Combined GPU Compute & Relativistic Rendering Pillars

1. **General Relativistic Kerr Spinning Black Hole Geodesic Ray-Tracer (`KERR:ULTRA`):**
   Per-pixel photon paths (up to 54 RK4 steps) through the Kerr metric in Kerr–Schild coordinates, around up to 8 moving black holes ($a/M \le 0.96$). Exact Kerr geometry for a single hole; several holes are superposed, which is an approximation. Renders the asymmetric D-shaped shadow (measured edges within 2% of the Kerr values at $a/M = 0.94$ in `ULTRA`), Lense–Thirring frame-dragging, approximately $D^3$ Doppler beaming, *Interstellar*-style over/under lensed disk arches, and stylized bipolar polar jets.
2. **1,048,576-Particle 3D Multigrid Poisson Self-Gravity (`SELF-GRAV:ON`):**
   `128³ → 64³ → 32³ → 16³` mass pyramid, a direct all-pairs $1/r$ solve with open boundaries on `16³`, then cascadic multigrid (damped Jacobi relaxation, coarse to fine). Measured acceleration error is about 6% against an exact grid solve. Drives the **Milky Way × Andromeda** preset: a close pass, tidal arms and a merger. The two galaxy cores lose orbital energy through a simplified dynamical-friction model. Simulation buffers use about 121 MiB of GPU memory; the whole process uses about 200 MiB.
3. **3D Compressible Gas & Shock Heating (`GAS SHOCK:ON`):**
   Grid-based (particle-in-cell style) gas with polytropic $\gamma = 5/3$ pressure and Von Neumann–Richtmyer artificial viscosity where the flow compresses ($\nabla \cdot \vec{u} < 0$). Shocked gas glows cyan to violet; temperature is a unitless visual scale, not kelvin.
4. **Interactive Sandbox Weapons & 48 kHz Polyphonic Audio:**
   Click-and-drag in 3D space (with live 52-step curved trajectory preview) to sling **Rogue Spinning Kerr Black Holes** or **Magnetar Pulsars**, or detonate **supernovae** whose blast front follows the Sedov–Taylor law $R \propto t^{2/5}$, paired with 48 kHz stereo gravitational-wave chirps and shock booms (CoreAudio on macOS, WinMM on Windows, PipeWire on Linux), plus Keplerian modal chimes.

---

## Packaging & Running Across macOS (M1–M5), Windows, and Linux

### 1. macOS Apple Silicon (M1 / M2 / M3 / M4 / M5 — Native Metal 3 `.dmg`)
Requires only standard Xcode Command Line Tools (`xcode-select --install`), zero third-party libraries:
```bash
bash scripts/package-macos-dmg.sh
open dist/BlackwellCosmos.app
# Redistributable installer generated at:
#   dist/BlackwellCosmos-v2.0.0-macOS-AppleSilicon-arm64.dmg
```
*(When sharing an unsigned `.dmg` with another Mac user, have them run `xattr -cr /Applications/BlackwellCosmos.app` before first launch. **Right-Click → Open** also works on macOS 14 and earlier.)*

On Retina displays, particles, bodies and trails render at full resolution; the ray-traced background stays at one pixel per point to keep it fast. Options for the app binary (`BlackwellCosmos.app/Contents/MacOS/BlackwellCosmos`): `--no-retina` turns full resolution off, and `--check-shaders` compiles every GPU pipeline and exits.

### 2. Linux (`x86_64` — NVIDIA RTX / AMD / Intel)
```bash
# Quick local build & launch:
make && ./bin/blackwell-cosmos

# Record a 4K, 60 fps video without the on-screen controls (needs ffmpeg; no sound):
./bin/blackwell-cosmos --preset 2 --record merger.mp4 --seconds 20 --size 3840x2160

# Bare-metal NVIDIA CUDA 13.0 PTX silicon benchmark:
./bin/blackwell-cosmos --benchmark

# Build redistributable portable Linux bundle (dist/BlackwellCosmos-v2.0.0-Linux-x86_64.tar.gz):
bash scripts/package-linux.sh
```

Options, file sizes, sound and troubleshooting for recording: [docs/recording-video.md](docs/recording-video.md). `make test` runs the physics, import, audio and recording checks.

### 3. Windows 10 / 11 (`x64` — Native Win32 + OpenGL 4.6 `.exe`)
```powershell
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release
.\build\Release\BlackwellCosmos.exe
```

### 4. Automated Multi-OS Releases (GitHub Actions)
Push this repository to GitHub and push a version tag (e.g. `git tag v2.0.0 && git push --tags`) or trigger **Actions → Build Cross-Platform Releases** (`.github/workflows/release-cross-platform.yml`) to automatically compile and attach:
* `BlackwellCosmos-v2.0.0-macOS-AppleSilicon-arm64.dmg`
* `BlackwellCosmos-v2.0.0-Windows-x64.zip`
* `BlackwellCosmos-v2.0.0-Linux-x86_64.tar.gz`
