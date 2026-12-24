# BLACKWELL COSMOS v2.0

**Cross-Platform Bare-Metal GPU Astrophysics Sandbox** (Apple Silicon **M1–M5 Metal 3**, **NVIDIA RTX 5070 Blackwell CUDA 13.0 / OpenGL 4.6**, and **Windows x64**), plus a zero-install WebGPU Compute edition live at **[https://harmonices.app](https://harmonices.app)** (*3D WebGPU* view).

## Four Combined GPU Compute & Relativistic Rendering Pillars

1. **General Relativistic Kerr Spinning Black Hole Geodesic Ray-Tracer (`KERR:ULTRA`):**
   54-step per-pixel curved-photon null-geodesic integration around up to 8 simultaneous moving Kerr black holes ($a/M \le 0.96$), rendering the asymmetric D-shaped Event Horizon shadow, $r = 1.5 R_s$ photon sphere, Lense-Thirring frame-dragging, $D^3$ Doppler beaming, *Interstellar* over/under lensed accretion arches, and **relativistic bipolar synchrotron polar jets**.
2. **1,048,576-Particle 3D Multigrid Poisson Self-Gravity (`SELF-GRAV:ON`):**
   `128³ → 64³ → 32³ → 16³` 3D mass pyramid with shared-memory exact open-boundary $1/r$ Green's function on `16³` + Multigrid V-cycle Jacobi Poisson relaxation—powering true **Milky Way × Andromeda** 1-million-star spiral galaxy collisions and mergers (`~140 MB` total GPU memory footprint).
3. **3D Compressible Gas Hydrodynamics & Supersonic Shockwaves (`GAS SHOCK:ON`):**
   Polytropic $\gamma = 5/3$ gas pressure + Von Neumann–Richtmyer supersonic shock heating ($\nabla \cdot \vec{u} < 0$), igniting colliding galaxy gas arms and bow shocks into **10,000,000 K cyan-violet plasma**.
4. **Interactive Sandbox Weapons & 48 kHz Polyphonic Audio:**
   Click-and-drag in 3D space (with live 52-step curved trajectory preview) to sling **Rogue Spinning Kerr Black Holes** or **Magnetar Pulsars**, or detonate **Sedov-Taylor Type-II Supernovae**, paired with 48 kHz stereo Keplerian modal chimes, gravitational-wave chirps, and shock booms (CoreAudio on macOS, WinMM on Windows, PipeWire on Linux).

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
*(When sharing an unsigned `.dmg` with another Mac user, have them **Right-Click → Open** on first launch, or run `xattr -cr /Applications/BlackwellCosmos.app`.)*

### 2. Linux (`x86_64` — NVIDIA RTX / AMD / Intel)
```bash
# Quick local build & launch:
make && ./bin/blackwell-cosmos

# Bare-metal NVIDIA CUDA 13.0 PTX silicon benchmark:
./bin/blackwell-cosmos --benchmark

# Build redistributable portable Linux bundle (dist/BlackwellCosmos-v2.0.0-Linux-x86_64.tar.gz):
bash scripts/package-linux.sh
```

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
