# Blackwell Cosmos — Software Architecture

Status: approved
Revision: 4
Date: 2026-12-26
Mode: change (baseline as-built, rev 2)
System architecture: reconstructed — see §1.3
Standard: ASPICE SWE.2 (work product 04-04 Software architectural design) with IEEE 42010 / IEEE 1016 conformance map (§14)
Phase gate: detail design and implementation are blocked until Status: approved.

## Executive summary
Blackwell Cosmos is a single-process desktop GPU sandbox with three native front ends (Linux, Windows, macOS) over shared C++ headers and two shader sets. This document describes the structure of the code: 15 components and 14 interfaces in five layers, with dependencies pointing down only. The counts include revision 4.

**Decision:** keep this structure (Option A), and move shared logic out of the front ends one piece at a time towards a common core (Option B). Option B scores slightly higher on paper (3.48 against 3.41), but adopting it in one step would rewrite macOS and Windows code that cannot be tested here.

**Top targets:** at least 122 fps on the Linux reference machine, at least 30 fps on a Retina Mac, every Metal pipeline built in CI. **Top risk:** macOS behaviour and speed have never been observed on a real Mac. Revision 3 covers bug fixes in audio shutdown, imports, Windows chimes and options, and macOS window handling; revision 4 adds video recording at a chosen size, up to 4K, on Linux (§13).

## 1. Introduction
### 1.1 Purpose and scope
Blackwell Cosmos is a desktop GPU astrophysics sandbox: one process, one window, up to 1,048,576 particles around up to 64 drawn massive bodies. This document covers the application, its tests, and its packaging. The harmonices.app website is out of scope.
### 1.2 Definitions and references
- **Front end:** the platform source file that owns the window, graphics API and frame loop. **HUD:** the on-screen controls. **MSL:** Metal Shading Language. **Point / pixel:** a macOS layout unit and a physical display pixel; Retina displays have 2 pixels per point. **mm:** `src/main_macos_metal.mm`.
- Detail designs: `docs/design/*.md`. User documentation: `README.md`.
### 1.3 Upstream inputs
No system architecture or requirements document exists. The context is reconstructed from `README.md`, `CMakeLists.txt`, `Makefile`, `scripts/`, the release workflow and the code. Requirement IDs (ASR-nn) are assigned here.
### 1.4 As-built basis
Baseline: commit `18208c2` on `fix/physics-claims`. Read through entry points, the include graph, shader entry points and the frame loops. **Covered deeply:** SWC-03, SWC-08 and what they use (the pending features touch them). **Catalogue level:** SWC-01, SWC-02, SWC-07, SWC-09 to SWC-12. **[planned r4]** marks behaviour added by revision 4 (video recording); its baseline is commit `d65f0e2`.

Items marked **[planned]** are not in the baseline. They are the interface changes this document authorises. Those of revision 2 (shader check, frame wait, Retina) were implemented in `1d9c796` and `1a1c7f0`. Those of revision 3 are marked **[planned r3]**; they are now in the code, but the macOS and Windows parts have not been run. They resolve D-5, D-8, D-9 and part of D-1.

Line references (`mm:`, `main.cpp:` and so on) are to the baseline commit `18208c2`; the files have changed since.

Deviations from the intended structure:

| ID | Deviation | Evidence |
|---|---|---|
| D-1 | Application logic (seeding, UI actions, HUD layout, frame step) is copied into each front end instead of shared, and has drifted: Windows has no orbit chimes and ignores its command line; macOS and Windows have only quit and pause keys; chime loudness is fixed on macOS | seeding `main.cpp:583`, `main_win32.cpp:486`, `mm:421`; actions `main.cpp:871`, `main_win32.cpp:576`, `mm:535`; chimes `main.cpp:1139`, `mm:731`, none in `main_win32.cpp`; keys `main.cpp:1057` |
| D-2 | **Resolved in `1d9c796`** (frame wait). On macOS the CPU rewrites buffers and the HUD texture that earlier, uncompleted frames may still read. No semaphore, completion handler or wait exists. Found by reading; no visible effect has been reported | bodies `mm:749`, ribbons `mm:914`, HUD `mm:1153`, particles on re-seed `mm:424` |
| D-3 | **Resolved in `1d9c796`** (size assertions; `SphereVert` follows in revision 3). CPU structs that mirror shader structs are kept in step by hand, with no size or offset check | `mm:169-194`, `metal_blackwell_shaders.hpp:15-47`; raw float writes for bodies `mm:762-767` and ribbons `mm:914-920` |
| D-4 | Physics and rendering are written twice, in GLSL and MSL, with no parity test. One known difference: minimum particle size 1.15 versus 1.2 pixels | `glsl_blackwell_shaders.hpp:996`, `vsParticles` in `metal_blackwell_shaders.hpp` |
| D-5 | The importer has no limits on file size, body count or number range, and shares a header with the simulation | `harmonices_import.hpp:520-611` |
| D-6 | **[fix planned r4: SWC-15 starts `ffmpeg` without a shell]** The `--record` path is pasted into a shell command unescaped | `main.cpp:710-715` |
| D-8 | On macOS, mouse presses, releases, moves, drags and scrolls are never passed on to the system, so the title-bar buttons may not respond; and the loop ends when the window is not visible, so hiding or minimising it quits the app. Found by reading; needs a check on a Mac | `mm:600`, `mm:611-678` |
| D-9 | On Linux, if `pw-cat` is missing or dies, the audio thread clears `running_` itself, so `stop()` returns without joining it and the program can abort on exit. Flush errors are ignored, so the thread can also spin. Reproduced with the header alone | `pipewire_synth.hpp:39-46`, `:192-198` |
| D-7 | **Resolved in `1d9c796`** (names checked, check mode opens no window). On macOS, missing shader functions are not checked by name, and shaders compile after the window opens | `mm:275`, `mm:299-300`, `mm:246-272` |

## 2. Stakeholders and concerns
| Stakeholder | Concerns (what they need this architecture to answer) | Addressed in § |
|---|---|---|
| Owner and developer | Where does a change go? What must be repeated per platform? | 5, 13 |
| Users | Does it start on my machine, look right and run smoothly? | 7, 8 |
| Tester / integrator | What can be checked without a Mac or a GPU? | 6, 11 |
| Security reviewer | What untrusted input exists, and what runs external programs? | 9.1 |
| Detail designers | Which interfaces and limits apply to my component? | 6, 13 |

## 3. Architecturally significant requirements
### 3.1 Allocated requirements
| ASR-ID | Source (system REQ / subsystem / AC) | Requirement | Why architecturally significant |
|---|---|---|---|
| ASR-01 | README, platforms | Run natively on Linux x86_64 (OpenGL 4.6), Windows x64 (OpenGL 4.6) and macOS on Apple Silicon (Metal) | Two graphics APIs, three window systems |
| ASR-02 | README, item 2 | Simulate and draw up to 1,048,576 particles on the GPU with self-gravity and gas shocks | Particle data stays on the GPU |
| ASR-03 | README, item 1 | Render ray-traced Kerr black holes, up to 8 at once | Dominant per-pixel cost |
| ASR-04 | README, sandbox | Let the user orbit the camera, fling objects, detonate supernovae and change settings live | Input, HUD and simulation share the frame loop |
| ASR-05 | README, audio | Play 48 kHz stereo sound driven by the simulation | Needs its own thread or callback |
| ASR-06 | README, import | Load harmonices.app universes from a file, link or JSON (Windows from revision 3) | The only untrusted input |
| ASR-07 | README, usage | Offer a CUDA benchmark and MP4 recording on Linux | Optional libraries and external programs |
| ASR-11 | User request 2026-12-26 | Record video on Linux at a chosen size, at least 3840x2160, whatever the screen or window size, at 60 frames per second of video with no frame lost **[planned r4]** | Scene size separate from window size |
| ASR-08 | User request 2026-12-25 | Render at full Retina resolution on MacBook Pro without tracing the background at that resolution | Separates points from pixels across the front end |
| ASR-09 | User request 2026-12-25 | Detect Metal shader errors in the GitHub build | Needs a mode that starts no window |
| ASR-10 | Derived from ASR-08 and D-2 | On macOS, never overwrite data an earlier frame still uses | Constrains the whole frame loop |
### 3.2 Quality targets
| ID | Attribute | Target (measurable) | Source (system doc target ID) |
|---|---|---|---|
| QT-01 | Frame rate, Linux reference | ≥ 122 fps on preset 1 (measured 136) | Measured baseline, less 10% |
| QT-02 | Frame rate, macOS Retina | ≥ 30 fps at 1M particles | Proposed: simulation time is capped at 33 ms per frame (`mm:700`) |
| QT-03 | GPU memory, macOS at 2x, default window | ≤ 350 MiB | Proposed |
| QT-04 | Physics correctness | 100% of physics checks pass | `tests/test_physics.cpp` |
| QT-05 | Shader validity, macOS | 100% of pipelines build in CI | ASR-09 |
### 3.3 Constraints
C++20 and Objective-C++; no third-party libraries; one translation unit per platform with header-only sharing; graphics, CUDA and telemetry libraries loaded at run time on Linux; ad-hoc signed macOS app; one developer; no Mac available locally, so CI is the only macOS evidence. CI runs only on version tags and manual dispatch. No safety or regulatory standard applies.
### 3.4 Assumptions
| A-ID | Assumption | Value used | Confidence | Impact if wrong |
|---|---|---|---|---|
| A-01 | Minimum Mac | M1, macOS 13 (`LSMinimumSystemVersion`) | medium | Retina may need to be off by default |
| A-02 | GitHub's macOS runner offers a Metal device | yes | medium | The shader check fails visibly and an offline compiler is needed |
| A-03 | Intel Macs | not supported | medium (question open with the user) | New system architecture work |
| A-04 | Differences between platforms in D-1 | unintended | medium | Parity work is unnecessary |

## 4. Architecture analysis and decision
### 4.1 Evaluation criteria and weights
| Criterion | Weight | Why this weight (source requirement/constraint) |
|---|---|---|
| Migration cost and risk | 25 | One developer, no local Mac (§3.3); working releases exist |
| Modularity / changeability | 20 | D-1: every feature is written three times |
| Testability | 20 | QT-04, QT-05; front-end logic is unreachable by tests |
| Performance and resource fit | 15 | ASR-02, ASR-03, QT-01 to QT-03 |
| Interface clarity | 10 | D-3 |
| Fit with constraints and team | 5 | §3.3 |
| Security | 5 | ASR-06; low exposure, no network |
### 4.2 Candidate architectures
#### Option A — As-built: layered headers under three monolithic front ends
**Style and layer model** — Front ends at the top; shared modules, shader sources and a platform loader below. Dependencies point down only.
**Frameworks per layer** — X11/GLX, Win32/WGL and Cocoa/Metal in the front ends; standard C++ below. All already in use.
**Module decomposition sketch** — The 13 components of §5.2, joined by direct calls. Each front end owns all application state as locals of `main`.
**Quality targets / KPIs** — Meets QT-01 as measured. No call or abstraction overhead.
**Modularity** — Shared modules are independent. Coupling concentrates in the front ends (1,817, 1,190 and 1,030 lines), and shared behaviour is copied.
**Testability / security / safety** — Only the simulation core has tests. The importer can be hardened in place.
**Migration cost** — None. Rules and the corrections in §12 can be applied one at a time.
**Best when** — Few further features are expected, or a change is confined to one platform, as both pending features are.
**Key risks** — Drift between platforms continues (D-1).
#### Option B — Functional core with platform shells
**Style and layer model** — A graphics-free application core (`CosmosApp`: state, actions, seeding, frame step, HUD layout, body packing) that turns events and elapsed time into a frame description. Shells feed events in and draw the result. The core never depends on a shell.
**Frameworks per layer** — Standard C++ for the core; the same platform APIs in the shells.
**Module decomposition sketch** — Core, simulation, importer and HUD in headers; three shells that own only windows, GPU resources, passes and audio start-up.
**Quality targets / KPIs** — The same GPU work, so QT-01 should hold; frame data is built once per frame on the CPU.
**Modularity** — One copy of application behaviour. Coupling concentrates in the frame description, which every shell must follow.
**Testability / security / safety** — Seeding, actions, input and the frame step become testable without a GPU.
**Migration cost** — High: an estimated 400 to 600 lines per front end move, with macOS and Windows behaviour not checkable locally.
**Best when** — Features keep arriving on all three platforms.
**Key risks** — Regressions on platforms that cannot be run here.
#### Option C — Ports and adapters with a renderer interface
**Style and layer model** — Option B's core, plus ports for rendering, audio, recording and import. OpenGL, Metal, PipeWire and the rest become adapters selected at build time. Dependencies point inward.
**Frameworks per layer** — An in-house GPU abstraction (buffers, pipelines, passes) with GL and Metal adapters.
**Module decomposition sketch** — One renderer and pass list written against the abstraction, two GPU adapters, three window adapters, two audio adapters, one recorder adapter.
**Quality targets / KPIs** — Can match today's speed, but Metal's shared memory and OpenGL's driver-ordered updates need different synchronisation behind one interface.
**Modularity** — Highest: an adapter can be replaced alone. Coupling concentrates in the GPU abstraction.
**Testability / security / safety** — A fake renderer allows full frame-loop tests; external programs start in one place.
**Migration cost** — Very high: all three front ends are rewritten. Shaders still exist twice unless a cross-compiler, a third-party dependency, is added.
**Best when** — More back ends are planned, such as Vulkan or an Intel Mac build.
**Key risks** — More abstraction than one developer needs; a long period with unverified Mac rendering.
### 4.3 Expert panel
Four independent reviewers gave input before the candidates existed, then scored them.

| Seat | Key input (condensed) | Showstoppers raised | Preferred option |
|---|---|---|---|
| Lead software architect | Application logic is copied three times and has drifted. Dissents if A is chosen without a binding extraction rule | B if done in one step; C at this team size | A now, B as the target |
| Test and integration | Only the simulation core is testable. Struct layouts are unchecked. A's lead is small; wants checks on every push | B if done in one step; C without a Mac | A with the placement rule enforced |
| Performance and resources | Confirmed D-2 by reading. Kerr tracing dominates; memory at 2x is about 293 MiB. Opposes C, and B as one rewrite | none | A now, towards B |
| Security | Import limits and the `ffmpeg` command are local fixes in any option. Security is no reason to choose C | none | A |
### 4.4 Trade-off matrix
Scores are the average of the four seats, with the spread where they differ.

| Criterion | Weight | A | B | C | Notes / spread |
|---|---|---|---|---|---|
| Migration cost and risk | 25 | 5 | 2 | 1 | Unanimous |
| Modularity / changeability | 20 | 2 | 4.25 | 4.5 | B 4 to 5, C 4 to 5 |
| Testability | 20 | 2 | 4 | 4.5 | C 4 to 5 |
| Performance and resource fit | 15 | 4.75 | 4 | 3 | A 4 to 5 |
| Interface clarity | 10 | 2.5 | 4 | 3.75 | A 2 to 3, C 3 to 4 |
| Fit with constraints and team | 5 | 5 | 3.25 | 1.25 | B 3 to 4, C 1 to 2 |
| Security | 5 | 3 | 3.25 | 4 | B 3 to 4 |
| **Weighted total** | 100 | 3.41 | 3.48 | 3.14 | B leads A by 0.06; seat totals A/B/C: architect 3.40/3.65/2.85, test 3.50/3.40/2.95, performance 3.25/3.40/3.35, security 3.50/3.45/3.40 |
### 4.5 Sensitivity
A and B are effectively tied. Raising migration risk from 25 to 30 at the expense of modularity puts A ahead (3.56 to 3.36). If the front ends could be tested on every platform, B's migration score would rise and B would win clearly. C does not win under any small change.
### 4.6 Decision
Chosen: Option A — as-built layered headers under three front ends, with incremental extraction towards Option B.

Reasoning: the totals do not separate A and B, so the conditional showstopper decides. Two seats reject B as a single migration because macOS and Windows behaviour cannot be checked here (§3.3), and all four seats prefer A as the starting point. Both pending features (ASR-08, ASR-09) live entirely in the macOS front end and its shaders, so B would delay them without making them simpler.

Binding extraction rule: when a change touches logic that exists in more than one front end, that logic moves to a shared module with a CPU test as part of the change. Detail-design review checks this. Changes that touch only one platform's window, input or GPU code are exempt, and so are command-line options that exist on one platform only.

Trade-offs accepted: duplication (D-1) remains until each piece is next changed, and front-end logic stays untestable until then.

Revisit triggers: a feature that changes behaviour on all three platforms; regular access to a Mac for testing; a fourth graphics back end or an Intel Mac build (then reconsider C); a drift bug reported by a user.

## 5. Static architecture
### 5.1 Layer model
- **Front end:** window, input, GPU resources, passes, frame loop, and today all application state.
- **Shared modules:** platform-independent logic, plus modules that hide one platform facility: audio (SWC-09, SWC-10) and, **[planned r4]**, the external video encoder (SWC-15).
- **Shader sources:** GPU programs held as strings. They contain no CPU logic.
- **Platform loader:** run-time loading of Linux libraries.
- **Tests:** programs that exercise shared modules.

| From \ To | Front end | Shared modules | Shader sources | Platform loader | Tests |
|---|---|---|---|---|---|
| Front end | forbidden (between front ends) | allowed | via IF only (IF-04, IF-05) | allowed (Linux only) | forbidden |
| Shared modules | forbidden | allowed: SWC-05 to SWC-04 only | forbidden | allowed: SWC-12 only | forbidden |
| Shader sources | forbidden | forbidden | forbidden | forbidden | forbidden |
| Platform loader | forbidden | forbidden | forbidden | allowed | forbidden |
| Tests | forbidden | allowed | allowed | forbidden | allowed |

The baseline include graph has no violation of this matrix. D-1 is duplication, not a forbidden dependency.

Rule for new work: logic that is not specific to a window system or graphics API goes in a shared module, never copied into a front end. Existing copies follow the extraction rule in §4.6.
### 5.2 Component catalog
Criticality is QM (no safety relevance) for every component.

| SWC-ID | Component | Layer | Responsibility (one) | Owned data | Provides IF | Requires IF | Criticality | Source location | Detail-design doc |
|---|---|---|---|---|---|---|---|---|---|
| SWC-01 | Linux front end | Front end | Run the app on X11 and OpenGL | App state, GL resources | IF-09, IF-10 | IF-01, IF-02, IF-03, IF-04, IF-06, IF-07, IF-08; IF-13 [planned r3]; IF-14 [planned r4] | QM | `src/main.cpp` | `docs/design/linux-glx-selection.md`, `docs/design/video-recording.md` |
| SWC-02 | Windows front end | Front end | Run the app on Win32 and OpenGL | App state, GL resources | IF-10; IF-09 [planned r3] | IF-01, IF-03, IF-04, IF-06; IF-02, IF-13 [planned r3] | QM | `src/main_win32.cpp` | none |
| SWC-03 | macOS front end | Front end | Run the app on Cocoa and Metal | App state, Metal resources | IF-09, IF-10 | IF-01, IF-02, IF-03, IF-05, IF-06; IF-13 [planned r3] | QM | `src/main_macos_metal.mm` | `docs/design/mac-retina-rendering.md`, `docs/design/metal-shader-check.md`, `docs/design/metal-frame-sync.md` |
| SWC-04 | Simulation core | Shared modules | Advance massive bodies and define presets | Preset definitions, tuning constants | IF-01 | none | QM | `include/harmonices_import.hpp` (all but the importer) | `docs/design/galaxy-merger.md`, `docs/design/supernova-blast.md` |
| SWC-05 | Universe importer | Shared modules | Turn a file, link or JSON into a preset | none | IF-02 | IF-01 | QM | `include/harmonices_import.hpp:485-612` | none |
| SWC-06 | HUD canvas | Shared modules | Draw controls into an RGBA image and hit-test them | Image, button list | IF-03 | none | QM | `include/bitmap_hud.hpp` | none |
| SWC-07 | GLSL shader set | Shader sources | GPU simulation and rendering for OpenGL | none | IF-04 | none | QM | `include/glsl_blackwell_shaders.hpp` | `docs/design/kerr-ray-tracer.md`, `docs/design/poisson-solver.md` |
| SWC-08 | Metal shader set | Shader sources | GPU simulation and rendering for Metal | none | IF-05 | none | QM | `include/metal_blackwell_shaders.hpp` | same as SWC-07, plus the SWC-03 docs |
| SWC-09 | Portable synthesizer | Shared modules | Generate and play sound on macOS and Windows | Voices, delay lines, audio queue | IF-06, IF-12 | none | QM | `include/portable_synth.hpp` | none |
| SWC-10 | PipeWire synthesizer | Shared modules | Generate and play sound on Linux | Voices, delay lines, `pw-cat` pipe | IF-06, IF-12 | none | QM | `include/pipewire_synth.hpp` | none |
| SWC-11 | Linux library loader | Platform loader | Load OpenGL, CUDA and NVML at run time | Library handles | IF-07 | none | QM | `include/blackwell_abi.hpp` | none |
| SWC-12 | CUDA benchmark | Shared modules | Measure CUDA throughput | PTX program | IF-08 | IF-07 | QM | `include/cuda_ptx_benchmark.hpp` | none |
| SWC-13 | CPU tests | Tests | Check shared modules without a window or GPU | none | none | IF-01; **[planned r3]** IF-02, IF-06, IF-13; **[planned r4]** IF-14 | QM | `tests/` | none |
| SWC-14 | Common options [planned r3] | Shared modules | Parse the options every front end shares | none | IF-13 | none | QM | `include/app_options.hpp` | `docs/design/shared-front-end-logic.md` |
| SWC-15 | Video recorder [planned r4] | Shared modules | Turn RGBA frames into an MP4 file through `ffmpeg` | `ffmpeg` process and pipe | IF-14, IF-11 | none | QM | `include/video_recorder.hpp` (Linux only, like SWC-10) | `docs/design/video-recording.md` |

Accepted coupling: SWC-04 and SWC-05 share a header. `MassiveBody` also carries fields that only the front ends use (`trail`, `prevAngle`, `lastPluckTime`, `pulseGlow`); in the baseline the front ends own them. **[planned r3]** SWC-04 owns `prevAngle`, `lastPluckTime` and `pulseGlow` through `updateOrbitChimes`; front ends set only a new body's first glow and keep `trail`. Both should be separated if Option B's core is extracted.
### 5.3 Component diagram
```mermaid
flowchart TB
  subgraph FE[Front ends]
    L[SWC-01 Linux]
    W[SWC-02 Windows]
    M[SWC-03 macOS]
  end
  subgraph SH[Shared modules]
    SIM[SWC-04 Simulation]
    IMP[SWC-05 Importer]
    HUD[SWC-06 HUD]
    PS[SWC-09 Portable synth]
    PW[SWC-10 PipeWire synth]
    CB[SWC-12 CUDA benchmark]
  end
  subgraph SS[Shader sources]
    GLSL[SWC-07 GLSL]
    MSL[SWC-08 Metal]
  end
  ABI[SWC-11 Library loader]
  T[SWC-13 CPU tests]
  L & W & M -->|IF-01| SIM
  L & M -->|IF-02| IMP
  L & W & M -->|IF-03| HUD
  L & W -->|IF-04| GLSL
  M -->|IF-05| MSL
  L -->|IF-06| PW
  W & M -->|IF-06| PS
  L -->|IF-07| ABI
  L -->|IF-08| CB
  CB -->|IF-07| ABI
  IMP -->|IF-01| SIM
  T -->|IF-01| SIM
  T -->|IF-02| IMP
  T -->|IF-06| PW
  OPT[SWC-14 Common options]
  L & W & M -->|IF-13| OPT
  T -->|IF-13| OPT
  W -->|IF-02| IMP
  REC[SWC-15 Video recorder]
  L -->|IF-14| REC
  T -->|IF-14| REC
```
### 5.4 Frameworks and technology per layer
| Layer | Framework / library / runtime | Version policy | Why |
|---|---|---|---|
| Front end | X11/GLX, Win32/WGL, Cocoa/Metal/QuartzCore | OpenGL 4.6 core; macOS 13 or later | Native window and GPU access without dependencies |
| Shared modules | C++20 standard library; AudioQueue, waveOut, `pw-cat` | C++20 | Shipped with each platform |
| Shader sources | GLSL 4.60, MSL | Compiled by the driver at start-up | No shader build step |
| Platform loader | `dlopen` | System libraries | The app starts without CUDA or NVML |
| Build and release | Make and `scripts/package-linux.sh`, `scripts/package-macos-dmg.sh`, CMake (Windows), GitHub Actions | Runner defaults; actions pinned by tag | Three packages from one workflow |
### 5.5 Data and information view
Nothing is saved between runs. The only output file is the MP4 recording.

| Data | Owner | Location | Notes |
|---|---|---|---|
| Massive bodies, camera, settings | Each front end | CPU, main thread | Copied to the GPU body buffer each frame (64 bodies x 64 bytes) |
| Particle positions and velocities | Each front end | GPU | 2 x 16 MiB; written by the CPU only when seeding |
| Mass grid, gas field, density pyramid, potential | Each front end | GPU | 128 cubed grid; rebuilt every step |
| Render targets | Each front end | GPU | Resized with the window |
| HUD image | SWC-06 | CPU, copied to a texture when changed | In points on macOS |
| Voices | SWC-09, SWC-10 | CPU, shared with the audio thread | Guarded by a mutex |
### 5.6 Mapping to system architecture
| SWC-ID | System element (subsystem / node / ECU / container) | Notes |
|---|---|---|
| SWC-01, SWC-07, SWC-10, SWC-11, SWC-12 | Linux executable `blackwell-cosmos` | plus SWC-04 to SWC-06 |
| SWC-02, SWC-07, SWC-09 | Windows executable `BlackwellCosmos.exe` | plus SWC-04 to SWC-06; the importer is called from revision 3 on |
| SWC-14 | All three executables [planned r3] | none |
| SWC-15 | Linux executable [planned r4] | `ffmpeg` |
| SWC-03, SWC-08, SWC-09 | macOS app `BlackwellCosmos.app` (arm64) | plus SWC-04 to SWC-06 |
| SWC-13 | Developer test programs `bin/test-physics` and, on Linux, `bin/test-audio` [planned r3] | Not shipped |

## 6. Interfaces
### 6.1 Interface catalog
| IF-ID | Name | Provider | Consumers | Kind (call / message / event / shared data / REST / IPC / signal) | Layer crossing | Internal / external |
|---|---|---|---|---|---|---|
| IF-01 | Simulation API | SWC-04 | SWC-01, SWC-02, SWC-03, SWC-05, SWC-13 | call, shared data | Front end to shared | internal |
| IF-02 | Universe import | SWC-05 | SWC-01, SWC-03; SWC-02 and SWC-13 [planned r3] | call | Front end to shared | internal |
| IF-03 | HUD canvas | SWC-06 | SWC-01, SWC-02, SWC-03 | call, shared data | Front end to shared | internal |
| IF-04 | GLSL program contract | SWC-07 | SWC-01, SWC-02 | shared data | Front end to shaders | internal |
| IF-05 | Metal program contract | SWC-08 | SWC-03 | shared data | Front end to shaders | internal |
| IF-06 | Synthesizer API | SWC-09, SWC-10 | SWC-01, SWC-02, SWC-03; SWC-13 [planned r3] | call | Front end to shared | internal |
| IF-07 | Linux library API | SWC-11 | SWC-01, SWC-12 | call | Down to loader | internal |
| IF-08 | Benchmark entry | SWC-12 | SWC-01 | call | Front end to shared | internal |
| IF-09 | Command line | SWC-01, SWC-03; SWC-02 [planned r3] | User, CI | call | Boundary | external |
| IF-10 | Window and input | SWC-01, SWC-02, SWC-03 | User | event | Boundary | external |
| IF-11 | Video recording | SWC-15 (SWC-01 until r4) | `ffmpeg` | IPC (pipe) | Boundary | external |
| IF-12 | Audio output | SWC-09, SWC-10 | Operating system | callback, IPC (pipe) | Boundary | external |
| IF-13 | Common options [planned r3] | SWC-14 | SWC-01, SWC-02, SWC-03, SWC-13 | call | Front end to shared | internal |
| IF-14 | Recorder API [planned r4] | SWC-15 | SWC-01, SWC-13 | call | Front end to shared | internal |
### 6.2 Interface specifications
#### IF-01 — Simulation API
- **Operations / messages:** `buildBlackwellPresets()`; `stepYoshida4_3D(bodies, h, G, softening)`; `applyCoreDynamicalFriction(bodies, h)`; `mergeOneBlackHolePair(bodies, dualGalaxy, mergedPos) -> bool`; `poissonSweeps(gridDim) -> int`; `SupernovaRing::advance(dt) -> float`, `finished()`; `zeroBarycenter3D(bodies)`; `mapOrbitToKeplerHz(r, voiceOffset) -> Hz`; **[planned r3]** `updateOrbitChimes(bodies, simTime, wallDt, pluck)`, which calls `pluck(freqHz, pan, velocity)` for each spoke crossing and maintains `prevAngle`, `lastPluckTime` and the decay of `pulseGlow`. Crossings are measured around body 0, `simTime` is in simulation time units and `wallDt` in seconds. Call once per frame after merges, and not while paused.
- **Data types:** `MassiveBody`, `BlackwellPreset`, `Vec3f`, `SupernovaRing`. Units are the simulation's own (G = 1); merged mass is capped at 65,000 and merged radius at 28.
- **Pre / postconditions:** per frame, 8 substeps of motion, with core friction after each in dual-galaxy presets; then merge calls until `false`. `poissonSweeps` returns an odd count so the result ends in the first potential buffer.
- **Error model:** no errors are reported. Values must be finite; NaN propagates.
- **Timing:** once per frame. Cost grows with the square of the body count.
- **Concurrency:** not thread-safe; main thread only.
- **Versioning / compatibility:** built together with its callers.
- **Security:** trusts its input. IF-02 must validate first.
#### IF-02 — Universe import
- **Operations / messages:** `importHarmonicesUniverse(arg, outPreset, error = nullptr) -> bool`; the optional `std::string* error` receives a reason **[planned r3]**.
- **Data types:** `arg` is a file path, a link containing `u=`, base64url or JSON. Mass is clamped to 0.01–60,000, radius to 2.5–28, colour to 0–5, voice to ±24. Position and velocity are not limited in the baseline (D-5). **[planned r3]** at most 1 MB of input, 63 bodies, every number finite, positions within ±100,000 and velocities within ±10,000; anything beyond rejects the whole import.
- **Pre / postconditions:** on `true`, the preset has at least one body and is centred on its barycentre, unless extreme values overflow (D-5).
- **Error model:** returns `false`; a body that cannot be parsed is skipped, and the front end starts without a failed import. Baseline: no reason is given, and macOS says nothing. **[planned r3]** a broken limit rejects the import with a reason, which every front end shows.
- **Timing:** once at start-up. Baseline: no size limit, so a large input can stall start-up (D-5).
- **Concurrency:** main thread only.
- **Versioning / compatibility:** accepts the site's body lists with a numeric or named kind.
- **Security:** the only trust boundary for content. The limits above apply before any value is used (RSK-03).
#### IF-03 — HUD canvas
- **Operations / messages:** `resize(w, h)`, `beginFrame()`, `drawPanel`, `drawText`, `drawProgressBar`, `addButton(id, x, y, w, h, label, style, hoverId, pressedId, scale, leftAlign)`, `measureTextWidth(text, scale)`, `hitTest(mx, my) -> id or -1`.
- **Data types:** `rgba` is `width x height x 4` bytes, top-left origin. All coordinates are integers in canvas units, minimum 64 x 64. **On macOS canvas units are points, never pixels.**
- **Pre / postconditions:** `beginFrame` clears the buttons; hit tests use the last drawn layout. `resize` blanks the image but keeps the old buttons, so redraw straight after it. Mouse positions must be in canvas units.
- **Error model:** out-of-range drawing is clipped; no errors.
- **Timing:** redrawn only when something changes and on the frame-rate refresh, at most every 0.35 s when idle.
- **Concurrency:** main thread only.
- **Versioning / compatibility:** built together with its callers.
- **Security:** no external input beyond preset titles.
#### IF-04 — GLSL program contract
- **Operations / messages:** 20 GLSL strings: 9 compute programs and the vertex and fragment stages of the render programs.
- **Data types:** storage bindings 0 positions, 1 velocities, 2 bodies, 3 mass accumulator, 4 gas field, 5 density pyramid, 6 and 7 potential buffers. Other inputs are named uniforms.
- **Pre / postconditions:** barriers between dependent dispatches are the front end's job.
- **Error model:** a compile or link error prints a log (a message box on Windows) and exits with code 1. A misspelled uniform name is silently ignored.
- **Timing:** compiled once at start-up.
- **Concurrency:** GPU; ordering by the OpenGL driver.
- **Versioning / compatibility:** GLSL 4.60. Behaviour must match IF-05. **[planned r4]** `uDisplayScale` (default 1.0) multiplies the particle size, like `display` in IF-05; a front end that never sets it is unaffected.
- **Security:** fixed strings; no external input.
#### IF-05 — Metal program contract
- **Operations / messages:** `kMetalSource`. Compute: `csGridClear`, `csGridDeposit`, `csGridFluidL0`, `csMgRestrict`, `csCoarseExact16`, `csMgProlong`, `csPoissonJacobi`, `csParticleStep`, `csSupernovaBlast`. Vertex: `vsFullscreen`, `vsParticles`, `vsSphere`, `vsRibbon`. Fragment: `fsKerrSpacetimeBg`, `fsParticles`, `fsSphere`, `fsRibbon`, `fsBloomBlur`, `fsComposite`, `fsHudOverlay`. **[planned]** `fsCopy`: texture 0, sampler 0.
- **Data types:** see the binding table below. Mirrored structs: `SimParams` (80 bytes; **[planned]** 96, with `float4 display` appended, x = pixels per point), `LevelParams` (32), `BlastParams` (32), `CameraUniforms` (192), `GpuBody` (64), `RibbonInst` (48), `SphereVert` (24). `viewportOpts`: xy = viewport **in points**, z = grid on, w = Kerr mode. `postOpts`: xy = blur step in texture coordinates; z = bright-pass flag in the bloom passes and bloom strength in the composite; w = exposure (composite only).
- **Pre / postconditions:** a pipeline's colour and depth formats must match the pass that uses it. The final potential is in the first potential buffer.
- **Error model:** a library compile or pipeline error prints to stderr and exits with code 1. **[planned]** a missing function does the same, by name. **[planned, with Retina]** a `static_assert` on the size of every mirrored struct, on both sides; the C++ side gets a type or a named size constant where it writes raw floats today (`GpuBody`, `RibbonInst`, `SphereVert`).
- **Timing:** compiled once at start-up.
- **Concurrency:** command buffers run in commit order. The CPU must not write a resource that an uncompleted command buffer uses; the baseline breaks this rule (D-2).
- **Versioning / compatibility:** behaviour must match IF-04.
- **Security:** fixed string; no external input.

| Function | Buffers | Textures and samplers |
|---|---|---|
| `csGridClear` | 0 accumulator, 1 count | none |
| `csGridDeposit` | 0 positions, 1 velocities, 2 accumulator, 3 `SimParams` | none |
| `csGridFluidL0` | 0 accumulator, 1 gas field, 2 density pyramid, 3 `SimParams` | none |
| `csMgRestrict` | 0 density pyramid, 1 `LevelParams` | none |
| `csCoarseExact16`, `csMgProlong` | 0 input, 1 output, 2 `LevelParams` | none |
| `csPoissonJacobi` | 0 density pyramid, 1 potential in, 2 potential out, 3 `LevelParams` | none |
| `csParticleStep` | 0 positions, 1 velocities, 2 bodies, 3 gas field, 4 potential, 5 `SimParams` | none |
| `csSupernovaBlast` | 0 positions, 1 velocities, 2 `BlastParams` | none |
| `vsParticles` | 0 positions, 1 velocities, 2 `CameraUniforms`, 3 `SimParams` | none |
| `vsSphere` | 0 `SphereVert`, 1 `CameraUniforms`, 2 bodies | none |
| `vsRibbon` | 0 `RibbonInst`, 1 `CameraUniforms` | none |
| `fsKerrSpacetimeBg`, `fsSphere` | 0 `CameraUniforms`, 1 bodies | none |
| `fsBloomBlur` | 0 `CameraUniforms` | texture 0 source, sampler 0 linear |
| `fsComposite` | 0 `CameraUniforms` | texture 0 scene, texture 1 bloom, sampler 0 linear |
| `fsHudOverlay` | none | texture 0 HUD, sampler 0 nearest |
| `fsCopy` [planned] | none | texture 0 background, sampler 0 linear |

#### IF-06 — Synthesizer API
- **Operations / messages:** `start()`, `stop()`, `setMuted`, `isMuted`, `toggleMute`, `triggerPluck(freqHz, pan, velocity)`, `triggerGravitationalChirp(pan, heavy)`, `triggerSupernovaBoom(pan)`.
- **Data types:** frequency in Hz, pan from -1 to 1, velocity from 0 to 1. Output is 48 kHz stereo.
- **Pre / postconditions:** `start` may be called once until `stop`.
- **Error model:** if no audio device or `pw-cat` is available, `start` must return quietly and the app runs silent. Required on Linux too: always join the thread, and stop on any write or flush error. The baseline can abort on exit instead (D-9).
- **Timing:** triggers return after taking a short lock.
- **Concurrency:** triggers come from the main thread; sound is generated on an audio thread or callback. Voices are guarded by a mutex, flags are atomic.
- **Versioning / compatibility:** SWC-09 and SWC-10 offer the same calls.
- **Security:** `pw-cat` runs from a fixed command.
#### IF-07 — Linux library API
- **Operations / messages:** `Gl46Api::loadGlx()` first, then `Gl46Api::loadFunctions()` once a context is current; `CudaDriverApi::load()`, `NvmlApi::init()` and `sample()`; then direct calls through the loaded pointers.
- **Data types:** the libraries' own types, redeclared; `NvmlTelemetrySnapshot`.
- **Pre / postconditions:** use pointers only after a successful load.
- **Error model:** `false` if a library or symbol is missing. OpenGL is required, so the app exits; CUDA and NVML are optional.
- **Timing:** loaded once at start-up.
- **Concurrency:** main thread only.
- **Versioning / compatibility:** OpenGL 4.6, CUDA driver API, `libnvidia-ml.so.1`.
- **Security:** standard library search path, running as the user.
#### IF-08 — Benchmark entry
- **Operations / messages:** `runBlackwellCudaBenchmark() -> int`.
- **Data types:** none; prints its results.
- **Pre / postconditions:** runs before any window opens.
- **Error model:** prints the reason and returns 1.
- **Timing:** seconds; one-off.
- **Concurrency:** main thread only.
- **Versioning / compatibility:** needs an NVIDIA driver.
- **Security:** fixed program; no external input.
#### IF-09 — Command line
- **Operations / messages:** Linux: `--benchmark`/`-b`, `--import`/`-i`, `--particles`, `--record`, `--seconds`, `--frames`, `--preset`, `--help`/`-h`; **[planned r4]** `--size WxH`. macOS: `--import`/`-i`, `--particles`, `--preset`; **[planned]** `--check-shaders`, `--no-retina`. Windows: none in the baseline; **[planned r3]** `--import`/`-i`, `--particles`, `--preset`.
- **Data types:** particles 16,384–1,048,576 (clamped); preset from 1. **[planned r4]** `--size`: width and height, even numbers from 320 to 4096 (the H.264 limit of NVENC); used only with `--record`.
- **Pre / postconditions:** **[planned]** `--check-shaders` opens no window and starts no audio.
- **Error model:** unknown options are ignored. Exit code 0 for a normal end, 1 for a start-up failure. On Linux without a display the benchmark runs instead and its result is returned. **[planned]** `--check-shaders` returns 0 only if every pipeline was built. **[planned r4]** An invalid `--size`, `--size` without `--record`, a recorder that cannot start, or a recording that fails, prints the reason and returns 1. `--record` without a display also returns 1 instead of running the benchmark.
- **Timing:** read once at start-up. CI must set a time limit, because a misspelled option starts the app.
- **Concurrency:** not applicable.
- **Versioning / compatibility:** existing options keep their meaning.
- **Security:** typed by the user. `--check-shaders` takes no path.
#### IF-10 — Window and input
- **Operations / messages:** mouse press, drag, release and scroll; keys Esc/Q (quit) and Space (pause) everywhere, more on Linux; resize; close (by mouse on macOS: see D-8).
- **Data types:** positions from the top-left, in window units: pixels on Linux, points on macOS, client units on Windows (the process does not declare DPI awareness). **[planned r4]** While recording with `--size`, the app asks for a window with the video's proportions and shows the whole scene scaled to the window, with the controls on top. If the desktop gives another size, the preview follows it and is stretched; the video is unaffected. Positions stay in window units, for hit tests and for mapping to the scene.
- **Pre / postconditions:** input is handled before the simulation step of the same frame.
- **Error model:** unknown events go to the system's default handling. On macOS, mouse presses, releases, moves, drags and scrolls do not in the baseline (D-8); **[planned r3]** those outside the content view, with no interaction in progress, do.
- **Timing:** polled once per frame.
- **Concurrency:** main thread only.
- **Versioning / compatibility:** macOS minimum layout 320 x 240 points.
- **Security:** local user only.
#### IF-11 — Video recording
- **Operations / messages:** raw RGBA frames written to `ffmpeg` at 60 frames per second of video.
- **Data types:** width x height x 4 bytes, bottom row first. Baseline: the window size. **[planned r4]** the size given with `--size`, else 1560x920; independent of the window.
- **Pre / postconditions:** an existing file is overwritten. The frame size is fixed when recording starts; window size changes never affect the video. Recording lasts `--seconds` x 60 frames (default 8 s), overrides `--frames`, runs without sound, and then ends the app. Closing the window early keeps the frames written so far. **[planned r4]** with `--size` the video holds the scene without the on-screen controls; without it, the controls are included as before.
- **Error model:** baseline: if `ffmpeg` is missing or fails, the app still runs to the end and prints that it saved the file. **[planned r4]** both cases are reported and end the app with code 1 (IF-14, SM-01). A failed recording may leave an incomplete file, which the message names.
- **Timing:** each frame waits for the pipe, so recording may run slower than real time; the simulation advances 1/60 s per frame regardless.
- **Concurrency:** main thread only.
- **Versioning / compatibility:** baseline: tries NVENC, then x264 on the same pipe. **[planned r4]** a one-frame trial picks NVENC or x264 before recording starts.
- **Security:** baseline: the output path reaches a shell unescaped (D-6). **[planned r4]** no shell; the path is one argument with a `file:` prefix, so it cannot be read as an option or another protocol.
#### IF-12 — Audio output
- **Operations / messages:** AudioQueue callback (macOS), waveOut callback (Windows), pipe to `pw-cat` (Linux).
- **Data types:** 48 kHz stereo; 32-bit float, or 16-bit on Windows.
- **Pre / postconditions:** buffers are refilled until `stop`.
- **Error model:** a failure must mean silence, never an exit. The Linux baseline breaks this (D-9).
- **Timing:** refills must finish within one buffer.
- **Concurrency:** runs on the system's audio thread or a worker thread.
- **Versioning / compatibility:** system APIs.
- **Security:** no external input.

#### IF-13 — Common options
- **Operations / messages:** **[planned r3]** `parseCommonOption(argc, argv, i, options) -> bool`: if `argv[i]` is a shared option with a value, stores it, moves `i` past the value and returns `true`.
- **Data types:** `CommonOptions`: import text (empty = none), particles 16,384–1,048,576 (default 1,048,576), preset from 1 (default 1).
- **Pre / postconditions:** called once per argument; the caller handles its own flags when it returns `false`.
- **Error model:** out-of-range numbers are limited; an option without its value, or an unknown one, returns `false`.
- **Timing:** once at start-up.
- **Concurrency:** main thread only.
- **Versioning / compatibility:** built together with its callers.
- **Security:** the import text is untrusted and goes only to IF-02.
#### IF-14 — Recorder API
- **Operations / messages:** **[planned r4]** `parseVideoSize(text, w, h) -> bool`; `VideoRecorder::start(path, w, h, error) -> bool`; `writeFrame(rgba) -> bool`; `finish(error) -> bool`.
- **Data types:** width and height in pixels, even, 320–4096; frames of width x height x 4 bytes, RGBA, bottom row first; error as text for the user.
- **Pre / postconditions:** `start` once, then `writeFrame` once per video frame, then `finish` once. `finish` waits for `ffmpeg` to complete the file. The destructor finishes an open recording.
- **Error model:** `false` with a reason. After a failed `writeFrame`, later calls return `false` at once and `finish` reports the failure. `start` leaves no process behind when it fails. Never throws or aborts.
- **Timing:** `start` may take a few seconds (encoder trial); `writeFrame` blocks until the pipe has taken the frame; `finish` until the file is closed. No time limit: if `ffmpeg` hangs, the app waits, and the user can stop it with Ctrl+C. Accepted for a tool the user starts and watches.
- **Concurrency:** one thread. SIGPIPE must be ignored in the caller's process; the recorder restores its default in the child.
- **Versioning / compatibility:** built together with its callers; needs `ffmpeg` on the PATH.
- **Security:** the path comes from the user's own command line and never reaches a shell.

## 7. Dynamic architecture
### 7.1 State machines
#### SM-01 — Application lifecycle
Held in the locals `running` and `paused` of each front end.
```mermaid
stateDiagram-v2
  [*] --> Starting
  [*] --> OneShot: help, benchmark, no display without --record, shader check [planned]
  Starting --> Running: ready
  Starting --> Failed: start-up error
  OneShot --> Stopped: success
  OneShot --> Failed: error
  Running --> Paused: pause
  Paused --> Running: resume, detonate or fling
  Running --> Hidden: minimised or hidden (macOS) [planned r3]
  Paused --> Hidden: minimised or hidden (macOS) [planned r3]
  Hidden --> Running: shown, was running
  Hidden --> Paused: shown, was paused
  Hidden --> Stopping: close
  Running --> Stopping: quit, close or frame limit
  Paused --> Stopping: quit, close or frame limit
  Running --> Stopping: recording failed (Linux) [planned r4]
  Paused --> Stopping: recording failed (Linux) [planned r4]
  Stopping --> Failed: recording failed (Linux) [planned r4]
  Stopping --> Stopped
  Failed --> [*]
  Stopped --> [*]
```
| State | Meaning | Entry action | Exit action | Active components |
|---|---|---|---|---|
| Starting | Window, GPU, shaders, buffers, audio, presets, seeding | Read options | none | Front end and all shared modules |
| OneShot | Do one job without a window: Linux `--help`, `--benchmark` or no display (with `--record`, no display is a start-up error **[planned r4]**); **[planned]** macOS `--check-shaders` | Run the job | Print the result | SWC-01 with SWC-11 and SWC-12, or SWC-03 with SWC-08 |
| Running | Simulate and draw every frame | none | none | All except SWC-12, SWC-13 |
| Paused | Draw every frame; time stands still | none | none | Same as Running |
| Hidden [planned r3] | macOS window minimised or app hidden: handle events, wait up to 0.1 s at a time for events, draw nothing, time stands still, sound continues | Cancel a held button, camera drag or aim | Reset the frame clock | SWC-03, SWC-09 |
| Stopping | Stop audio, finish recording, release the window | Leave the loop | none | Front end, synthesizer |
| Failed | Exit code 1, normally with a message (§7.4) | Report | none | Front end |
| Stopped | Process ended; exit code 0 | none | none | none |

<!-- state-matrix -->
| State \ Event | Job or start-up done | Error | Pause toggled | Detonate / fling | Preset or re-seed | Quit / close | Window hidden (macOS) | Window shown (macOS) | Frame limit (Linux) |
|---|---|---|---|---|---|---|---|---|---|
| Starting | → Running / first frame | → Failed / exit 1 | ignored (no input yet) | ignored (no input yet) | ignored (no input yet) | ignored (handled in the first frame) | ignored (checked when the loop starts) | ignored | ignored |
| OneShot | → Stopped / exit 0 | → Failed / exit 1 | ignored (no window) | ignored (no window) | ignored (no window) | ignored (no window) | ignored (no window) | ignored (no window) | ignored |
| Running | ignored (cannot occur) | stays / macOS prints the first GPU error; OpenGL errors are not detected; **[planned r4]** a failed `writeFrame` → Stopping / leave loop, remember the failure | → Paused / redraw HUD | → Running / add object | → Running / reload bodies and particles | → Stopping / leave loop | → Hidden / stop drawing [planned r3]; baseline quits (D-8) | ignored (already shown) | → Stopping / leave loop |
| Paused | ignored (cannot occur) | stays / macOS prints the first GPU error; OpenGL errors are not detected; **[planned r4]** a failed `writeFrame` → Stopping / leave loop, remember the failure | → Running / redraw HUD | → Running / add object | → Paused / reload bodies and particles | → Stopping / leave loop | → Hidden / stop drawing [planned r3]; baseline quits (D-8) | ignored (already shown) | → Stopping / leave loop |
| Hidden [planned r3] | ignored (cannot occur) | ignored (no GPU work) | → Hidden / a pause key still toggles the state to return to | ignored (no window; an aim in progress was cancelled on entry) | ignored (no window to click) | → Stopping / leave loop | ignored (already hidden) | → Running or Paused, as before | ignored (Linux only) |
| Stopping | → Stopped / exit 0 | **[planned r3]** dead audio is ignored: it is joined; baseline can abort on Linux (D-9). **[planned r4]** recording failed or `finish` returned `false` → Failed / exit 1, after audio, window and NVML are released as usual | ignored (loop ended) | ignored (loop ended) | ignored (loop ended) | ignored | ignored | ignored | ignored |
| Failed | ignored (process ending) | ignored | ignored | ignored | ignored | ignored | ignored | ignored | ignored |
| Stopped | ignored (process ended) | ignored | ignored | ignored | ignored | ignored | ignored | ignored | ignored |

The *! FIRE BH* and *\* DETONATE* buttons and the mouse tools all resume a paused simulation. On macOS, if no drawable is available the frame is skipped after the bodies have already advanced (`mm:771`).
#### SM-02 — Mouse interaction
All front ends use the same three variables with nearly the same logic, so this is a candidate for the extraction rule in §4.6. The matrix describes macOS; on Linux an orbit press also forgets a remembered control (`main.cpp:982`). Derived from `pressedBtnId`, `draggingCamera` and `aimingSlingshot` (`mm:606-690`). These are three separate variables, so a second mouse button can combine them.
```mermaid
stateDiagram-v2
  [*] --> Idle
  Idle --> ButtonHeld: left press on a control
  Idle --> CameraDrag: press on the scene (orbit)
  Idle --> Aiming: press on the scene (fling)
  ButtonHeld --> Idle: left release
  ButtonHeld --> Aiming: right press, orbit tool
  ButtonHeld --> CameraDrag: right press, other tools
  CameraDrag --> ButtonHeld: left press on a control
  Aiming --> ButtonHeld: left press on a control
  Aiming --> CameraDrag: second press that starts a camera drag
  CameraDrag --> Idle: release
  Aiming --> Idle: release / launch
```
| State | Meaning | Entry action | Exit action | Active components |
|---|---|---|---|---|
| Idle | Moving highlights controls | none | none | SWC-03, SWC-06 |
| ButtonHeld | A control is pressed | Redraw HUD | Run the action if released on the same control | SWC-03, SWC-06 |
| CameraDrag | Dragging orbits the camera | Turn auto-spin off | none | SWC-03 |
| Aiming | Dragging sets direction and speed; the path is previewed | Store the start point | Launch the object | SWC-03, SWC-04, SWC-06 |

<!-- state-matrix -->
| State \ Event | Left press on control | Left press on scene | Right press | Move / drag | Left release | Right release |
|---|---|---|---|---|---|---|
| Idle | → ButtonHeld / remember control | → CameraDrag, or Aiming with a fling tool; supernova tool detonates and stays Idle | → Aiming with the orbit tool, otherwise CameraDrag | → Idle / update highlight | ignored | ignored |
| ButtonHeld | ignored (button already down) | ignored (button already down) | → Aiming or CameraDrag / the control stays remembered, so the next left release runs its action as well | → ButtonHeld / update highlight | → Idle / run action if on the same control | ignored |
| CameraDrag | → ButtonHeld / stop dragging | → CameraDrag, or aim flag added with a fling tool; supernova tool detonates and keeps the state | → CameraDrag / aim flag added with the orbit tool; camera drag wins | → CameraDrag / rotate camera | → Idle / launch if also aiming, and run the action of a remembered control | → Idle, or ButtonHeld if a control is remembered / launch if also aiming |
| Aiming | → ButtonHeld / cancel aim | → CameraDrag with the orbit tool (aim flag kept, launches on release); → Aiming / restart aim with a fling tool; supernova tool detonates and keeps the state | → Aiming / restart aim with the orbit tool; → CameraDrag with other tools (aim flag kept, launches on release) | → Aiming / update target | → Idle / launch, and run the action of a remembered control | → Idle, or ButtonHeld if a control is remembered / launch |
### 7.2 Key sequences
One macOS frame, as built, with the planned background pass:
```mermaid
sequenceDiagram
  participant U as User
  participant M as SWC-03 macOS front end
  participant S as SWC-04 Simulation
  participant H as SWC-06 HUD
  participant A as SWC-09 Synth
  participant G as GPU (SWC-08)
  M->>G: [planned] wait for the previous frame
  U->>M: events (IF-10)
  M->>H: hitTest in points (IF-03)
  M->>M: resize targets if size or scale changed
  M->>S: 8 substeps, friction, merges (IF-01)
  M->>A: chimes, booms (IF-06)
  M->>G: write bodies, encode compute (IF-05)
  M->>G: [planned] background pass in points
  M->>G: scene pass, bloom
  M->>H: redraw if changed
  M->>G: composite, HUD, present, commit
```
Shader check **[planned]**: `--check-shaders` (IF-09) → create device → compile `kMetalSource` → build every pipeline (IF-05) → print the count → exit 0. Any failure prints the name and exits 1.
### 7.3 Concurrency and execution model
- **Main thread:** input, simulation, HUD, command encoding, one frame at a time. OpenGL drivers may queue several frames; macOS has at most one in flight.
- **Audio:** a system callback on macOS and Windows, a worker thread on Linux. Only voices, delay lines and flags are shared.
- **GPU:** runs behind the CPU. OpenGL drivers order buffer updates. Metal does not, so the macOS loop waits for the previous frame before it handles input or writes shared data (`metal-frame-sync.md`). This adds no memory but ends the overlap between CPU and GPU work.
### 7.4 Error handling and degradation
- Missing GPU, shader or pipeline: message and exit code 1. Two exceptions: Linux without a display runs the benchmark (unless `--record` is given **[planned r4]**), and Windows exits with 1 but no message if OpenGL functions cannot be loaded (`main_win32.cpp:355`).
- Missing audio, NVML or `ffmpeg`: the feature is absent and the app runs on. On Linux, missing audio can still abort the app on exit (D-9). **[planned r4]** With `--record`, a missing or failing `ffmpeg` is an error: message and exit code 1.
- Failed import: the app starts with the built-in presets; **[planned r3]** every front end shows the reason.
- Run-time GPU errors: macOS prints the first one and carries on; the OpenGL front ends do not detect them (RSK-05).

## 8. KPIs and resource budgets
### 8.1 KPIs
Targets for macOS are proposals. **No macOS value has ever been measured.**

| KPI-ID | KPI | Definition | Target | Threshold | Unit | Measurement method | Test level | Constrains SWC | Traces to |
|---|---|---|---|---|---|---|---|---|---|
| KPI-01 | Linux frame rate | Preset 1, 1,048,576 particles, 1560 x 920, KERR:ULTRA, no vsync, RTX 5070 Laptop | ≥ 136 (baseline 136) | ≥ 122 | fps | Two `--frames` runs of different length: extra frames divided by extra time, which removes start-up | system | SWC-01, SWC-07 | QT-01 |
| KPI-02 | macOS Retina frame rate | Same scene at 2x on the oldest supported Mac | ≥ 60 (unmeasured) | ≥ 30 | fps | On-screen fps, vsync off, on a real Mac | system | SWC-03, SWC-08 | QT-02 |
| KPI-03 | Retina cost | Frame time at 2x divided by frame time with `--no-retina` | ≤ 1.5 (unmeasured) | ≤ 2.0 | ratio | Same Mac, same scene, two runs | system | SWC-03, SWC-08 | QT-02 |
| KPI-04 | macOS GPU memory | Metal's allocated size at 2x, default window | ≤ 300 (estimate 293) | ≤ 350 | MiB | HUD memory line (`currentAllocatedSize`); confirm on a Mac that it includes drawables (66 MiB of the estimate) | system | SWC-03 | QT-03 |
| KPI-05 | Metal pipelines built | Pipelines built by `--check-shaders` over pipelines used | 100 (17 of 17) | 100 | % | macOS CI job | integration | SWC-03, SWC-08 | QT-05 |
| KPI-06 | CPU checks | Passing checks in `make test` | 100 (40 of 40 at baseline) | 100 | % | `make test` | unit | SWC-04, SWC-05, SWC-10, SWC-14, SWC-15 | QT-04 |
| KPI-07 | Mirrored struct checks | Structs in IF-05 with a size assertion on both sides, out of 7 | 100 (7 of 7 once `SphereVert` has a compile-time check in C++, revision 3; 6 of 7 in `1a1c7f0`) | 100 | % | Compilation and `--check-shaders` | unit | SWC-03, SWC-08 | QT-05 |
### 8.2 Resource budgets
macOS, 1560 x 920 points at 2x. Memory is calculated from the buffer and texture sizes and assumes 3 drawables.

| SWC-ID | CPU | GPU memory | Latency share | Storage | Network | Notes |
|---|---|---|---|---|---|---|
| SWC-03 and SWC-04 CPU work | main thread | 0 MiB | proposed 3 ms | none | none | Steps, encoding, HUD redraw; added to GPU time by frame synchronisation |
| SWC-03 simulation buffers | main thread | 123 MiB | proposed 4 ms | none | none | Includes bodies and ribbons |
| SWC-03 HDR, depth and bloom at pixels | main thread | 88 MiB | proposed 4 ms | none | none | 22 MiB at 1x |
| SWC-08 background at points [planned] | none | 11 MiB | proposed 3 ms | none | none | Does not grow with scale |
| SWC-06 HUD texture | main thread, when changed | 5 MiB | proposed 0.5 ms | none | none | In points |
| SWC-03 drawables | none | 66 MiB | proposed 1 ms | none | none | 16 MiB at 1x |
| **Total** | one core | 293 MiB | 15.5 ms | none | none | Within QT-03. Shares are proposals, not measurements; they leave about 1 ms of a 16.7 ms frame. Only the 30 fps threshold is required |

## 9. Cross-cutting concerns
### 9.1 Security
One process with the user's rights, no network. The only untrusted content is `--import` (D-5). On Linux the app may restart itself once with the NVIDIA driver selected (`main.cpp:289-294`). External programs: `pw-cat` with a fixed command and `ffmpeg` with the user's path (through a shell in the baseline, D-6; as a plain argument **[planned r4]**). No link or file type opens the app; adding one would make the command line untrusted and requires fixing D-5 and D-6 first. Release: actions are pinned by tag, not commit, and one job can write releases; downloads have no published checksums and the macOS app is not notarized.
### 9.2 Safety (freedom from interference, if mixed criticality)
Not applicable: no safety function.
### 9.3 Logging, observability, diagnostics
Start-up information and errors go to standard output and error, or a message box on Windows shader errors. The HUD shows frame rate and memory, and on Linux with NVIDIA also load, temperature and power.
### 9.4 Configuration and variants
Command-line options at start-up and HUD settings while running; nothing is saved. Variants are chosen by which front-end file is compiled.
### 9.5 Error-reporting conventions
Shared modules return `bool` or do nothing; they never exit. Only front ends exit. Fatal messages name the thing that failed; the one silent exit is noted in §7.4.

## 10. Traceability
### 10.1 Requirements → components
| ASR-ID | SWC-ID(s) | IF-ID(s) | KPI-ID(s) |
|---|---|---|---|
| ASR-01 | SWC-01, SWC-02, SWC-03, SWC-11 | IF-04, IF-05, IF-07, IF-10 | KPI-01, KPI-02; Windows speed is unmeasured (no Windows machine available) |
| ASR-02 | SWC-04, SWC-07, SWC-08 | IF-01, IF-04, IF-05 | KPI-01, KPI-06 |
| ASR-03 | SWC-07, SWC-08 | IF-04, IF-05 | KPI-01, KPI-02 |
| ASR-04 | SWC-01, SWC-02, SWC-03, SWC-04, SWC-06 | IF-01, IF-03, IF-10 | KPI-06 |
| ASR-05 | SWC-09, SWC-10 | IF-06, IF-12 | none: heard, not measured |
| ASR-06 | SWC-05, SWC-14 | IF-02, IF-09, IF-13 | KPI-06 |
| ASR-07 | SWC-01, SWC-11, SWC-12, SWC-15 | IF-07, IF-08, IF-09, IF-11, IF-14 | none: optional tools |
| ASR-08 | SWC-03, SWC-08 | IF-03, IF-05, IF-09, IF-10 | KPI-02, KPI-03, KPI-04, KPI-07 |
| ASR-09 | SWC-03, SWC-08 | IF-05, IF-09 | KPI-05, KPI-07 |
| ASR-10 | SWC-03 | IF-05 | none: verified by review (§11) |
| ASR-11 | SWC-15, SWC-01, SWC-07 | IF-14, IF-11, IF-09, IF-04 | KPI-06; no speed target, because recording need not run in real time |

SWC-13 exists for QT-04.
### 10.2 System elements → components
See §5.6.
### 10.3 Components → detail design
| SWC-ID | Detail-design doc | Status |
|---|---|---|
| SWC-01 | `docs/design/linux-glx-selection.md` | reviewed |
| SWC-03, SWC-08 | `docs/design/mac-retina-rendering.md` | implemented |
| SWC-03 | `docs/design/metal-shader-check.md` | implemented |
| SWC-03 | `docs/design/metal-frame-sync.md` | implemented |
| SWC-04 | `docs/design/galaxy-merger.md`, `docs/design/supernova-blast.md` | reviewed |
| SWC-07, SWC-08 | `docs/design/kerr-ray-tracer.md`, `docs/design/poisson-solver.md` | reviewed |
| SWC-04, SWC-14, SWC-02 | `docs/design/shared-front-end-logic.md` | implemented (rev 3) |
| SWC-15, SWC-01 | `docs/design/video-recording.md` | implemented (rev 4) |
| SWC-05 | `docs/design/universe-import-limits.md` | implemented (rev 3) |
| SWC-10 | `docs/design/pipewire-shutdown.md` | implemented (rev 3) |
| SWC-03 | `docs/design/mac-window-events.md` | implemented (rev 3) |
| SWC-06, SWC-09, SWC-11, SWC-12, SWC-13 | none | Written when next changed |

## 11. Verification criteria
| Item | How it is verified | Where |
|---|---|---|
| IF-01 | `make test` | Any machine |
| IF-02 | Import a file, a link and malformed input; **[planned r3]** limits in `make test` | Any machine |
| IF-03, IF-10, SM-02 | On Linux by use; on a Mac, click each control and aim at the window's corners at 1x and 2x | Manual |
| IF-04 | Start with `--frames 5` on each preset | Linux with a GPU |
| IF-05, IF-09, OneShot state | `--check-shaders` returns 0 and reports every pipeline: 16 when the check is added, 17 once `fsCopy` exists | macOS CI |
| IF-05 struct sizes | `static_assert` in C++ (build) and in MSL (`--check-shaders`) | macOS CI |
| IF-05 CPU write rule | Code review: no CPU write to a shared resource before the wait; then repeated re-seeding on a Mac | Review, manual |
| IF-06, IF-12 | Listen; start with no audio device; **[planned r3]** shutdown test with a missing or dying `pw-cat` | Manual; Linux |
| IF-13 | `make test` [planned r3] | Any machine |
| IF-14 | `make test` [planned r4]: size parsing, a short real recording read back with `ffprobe`, a hostile file name, a missing or dying `ffmpeg`. Without `ffmpeg` installed, the real-recording check is skipped and says so; the rest runs. By hand: exit code of the app when recording fails; KPI-01 again after the shader change | Linux with `ffmpeg` |
| Hidden state | Minimise, hide and restore on a Mac [planned r3] | Manual |
| IF-07, IF-08 | `--benchmark`; start on the Intel GPU | Linux |
| IF-11 | Record a clip and play it; **[planned r4]** at 3840x2160 check size, frame count and that no controls show | Linux |
| SM-01 | `--frames` ends with code 0; pause, resume, detonate while paused, quit | Linux; manual on macOS |
| KPIs | As in §8.1. The shader check cannot find wrong images or a pipeline used in a mismatched pass, so a manual run on a Mac is still needed | see §8.1 |

## 12. Risks and open questions
| RSK-ID | Risk | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|---|
| RSK-01 | Closed by the frame wait. D-2: flicker or corrupted seeding on macOS; slower Retina frames make it more likely | medium | medium | Fix frame synchronisation in its own design before enabling Retina | SWC-03 |
| RSK-02 | Retina is too slow on older Macs | medium | medium | Background stays in points; `--no-retina`; measure on a real Mac | SWC-03 |
| RSK-03 | D-5: a large or extreme import hangs the app or produces NaN | low | medium | Add the limits in IF-02 | SWC-05 |
| RSK-04 | D-1 and D-4: platforms drift further apart | high | medium | Placement rule in §5.1; the binding extraction rule in §4.6, checked in detail-design review | all front ends |
| RSK-05 | Run-time GPU errors go unnoticed on Linux and Windows (fixed on macOS) | low | medium | Check `glGetError` in a debug mode | SWC-01, SWC-02 |
| RSK-06 | A changed GitHub action alters a release | low | high | Pin actions to commits | release workflow |
| RSK-08 | D-8: the macOS close button does not work, or minimising quits | medium | medium | Confirm on a Mac, then pass mouse events the app does not use to the system | SWC-03 |
| RSK-09 | D-9: crash on exit on Linux without working audio | medium | medium | Always join the audio thread; stop on flush errors | SWC-10 |
| RSK-10 | The Windows audio callback calls `waveOutWrite`, which may deadlock on some systems (not verified) | low | medium | Check the documentation when SWC-09 is next changed | SWC-09 |
| RSK-07 | D-6: a quote in the recording path breaks or alters the command | low | low | Start `ffmpeg` without a shell (r4) | SWC-01 |

| OQ-ID | Open question | Blocks? | Needed by |
|---|---|---|---|
| OQ-01 | Which MacBook Pro must be supported, and can someone test on it? | no | KPI-02, KPI-03 |
| OQ-02 | Are the missing Windows features (chimes, options) intended? Answered 2026-12-25: no, the user asked for them to be fixed (rev 3) | no | closed |
| OQ-04 | Must Intel MacBook Pros be supported (A-03)? | no | Any Intel Mac work |
| OQ-03 | Should tests and the shader check run on every push? | no | Next CI change |

## 13. Handoff to detail design
| Order | SWC-ID | Must honour (IFs, layer rules, SM states, KPI budgets) | Notes |
|---|---|---|---|
| 1 | SWC-03, SWC-08 | IF-05 error model, IF-09, OneShot state, KPI-05 | `metal-shader-check.md`: no window, no audio; missing functions reported by name |
| 2 | SWC-03 | IF-05 concurrency rule, §7.3 | `metal-frame-sync.md`: bodies, ribbons, HUD texture and re-seeding |
| 3 | SWC-03, SWC-08 | IF-03 and IF-10 stay in points; IF-05 `display` and `fsCopy`; KPI-02 to KPI-04, KPI-07 | `mac-retina-rendering.md` |

Revision 3, any order (independent of each other):

| SWC-ID | Must honour | Design |
|---|---|---|
| SWC-10 | IF-06 and IF-12 error models | `pipewire-shutdown.md` |
| SWC-05 | IF-02 limits | `universe-import-limits.md` |
| SWC-04, SWC-14, SWC-01, SWC-02, SWC-03 | IF-01, IF-13, extraction rule | `shared-front-end-logic.md` |
| SWC-03 | IF-10, SM-01 Hidden state | `mac-window-events.md` |

Revision 4:

| SWC-ID | Must honour | Design |
|---|---|---|
| SWC-15, SWC-01, SWC-07 | IF-14, IF-11, IF-10, IF-09, SM-01 failure path | `video-recording.md`: video frames come from an offscreen target, never from the window; scene size separate from window size; pixel-sized effects keep their proportions; IF-04 gains one uniform with a default, so Windows is unchanged |

## 14. Standards conformance map
| Standard item | Satisfied by § |
|---|---|
| ASPICE SWE.2 v4.0 BP1 Specify static aspects | §5, §6 |
| ASPICE SWE.2 v4.0 BP2 Specify dynamic aspects | §7 |
| ASPICE SWE.2 v4.0 BP3 Analyze software architecture | §4, §8 |
| ASPICE SWE.2 v4.0 BP4 Consistency and bidirectional traceability | §10, §11 (requirements are reconstructed, §1.3) |
| ASPICE SWE.2 v4.0 BP5 Communicate agreed architecture | Revision history, §13 |
| IEEE 42010 stakeholders and concerns | §2 |
| IEEE 42010 viewpoints / views | §5, §6, §7, §5.6 |
| IEEE 42010 correspondences | §10 |
| IEEE 42010 decisions and rationale | §4.6 |
| IEEE 1016 viewpoints | §1.3, §5.1, §5.2, §5.5, §6, §7.1, §7.2, §8.2 |

## Review
### Review — rev 1 — 2026-12-25
Verdict: changes-requested
Board: lead software architect; modularity, interfaces and code conformance; dynamic behaviour and performance
Checker: OK
Summary: The structure, dependency rules, decision and memory budget hold up against the code. Four claims did not: the mouse state matrix, the audio error model on Linux, the latency budget and the list of mirrored structs. All needed document corrections only.

| ID | Lens | Severity | Finding | Evidence | Required change |
|---|---|---|---|---|---|
| SR1-1 | E | Blocking | SM-02 kept Aiming where a second press starts a camera drag, which then wins | `mm:621-633`, `mm:662-668` | Correct the cells |
| SR1-2 | D, E | Blocking | Linux audio failure can abort the app; the document said it is silent. Reproduced by two reviewers | `pipewire_synth.hpp:39-46`, `:191-198` | Record a deviation; state the required behaviour |
| SR1-3 | F | Blocking | The latency budget had no CPU share although frames will wait for the GPU | §7.3, §8.2 | Add a CPU row |
| SR1-4 | D | Blocking | `RibbonInst` and `SphereVert` missing from IF-05; `GpuBody` has no C++ type to assert | `mm:762-767`, `mm:914-920` | List them; make the size check possible |
| SR1-5 | E | Advisory | SM-02 diagram and one release cell incomplete; all front ends share the logic | `mm:614-644` | Complete and relabel |
| SR1-6 | D | Advisory | IF-03, IF-05, IF-07 and IF-10 lacked details | reviewers' tables | Complete the specifications |
| SR1-7 | C | Advisory | Front-end state inside `MassiveBody` not named as coupling | `harmonices_import.hpp:31-34` | Name it |
| SR1-8 | A, B, I | Advisory | Frame synchronisation untraced; extraction rule unclear for one-platform options; seat totals missing; Intel question missing | §3.1, §4.4, §4.6, §12 | Add them |
| SR1-9 | E, F | Advisory | Windows audio callback may deadlock; Windows speed has no KPI | `portable_synth.hpp`, §8.1 | Record both |

Conditions carried into detail design: SWC-03 and SWC-08, `static_assert` belongs to the Retina change; SWC-03, the wait comes before event handling.

### Review — rev 2 — 2026-12-25
Verdict: approved
Board: modularity, interfaces and code conformance; dynamic behaviour and performance (the architect seat had no blocking finding on rev 1)
Checker: OK
Summary: All blocking findings are resolved and match the code. Two wording advisories were applied (right release with a remembered control; IF-06 error model).

Prior findings: SR1-1 to SR1-9 resolved.
Conditions carried into detail design: unchanged from rev 1.

### Review — rev 3 — 2026-12-25
Verdict: changes-requested
Board: modularity, interfaces and code conformance (change limited to small additions)
Checker: OK
Summary: The additions are sound. Text about the frame wait still described the baseline.

| ID | Lens | Severity | Finding | Evidence | Required change |
|---|---|---|---|---|---|
| SR3-1 | conformance | Blocking | §7.3, §7.4 and SM-01 said macOS neither waits nor reports GPU errors | `finishLastFrame` in `main_macos_metal.mm` | Update the text and mark resolved deviations |
| SR3-2 | conformance | Advisory | `SphereVert` has only a run-time check in C++ | KPI-07 | Record it, or add a compile-time check |
| SR3-3 | D | Advisory | IF-02 mixed baseline and new behaviour | IF-02 | Label both |
| SR3-4 | C, D | Advisory | Component and interface lists disagreed | §5.2, §5.3, §5.6, §6.1 | Align |
| SR3-5 | C, D | Advisory | Ownership of chime fields and preconditions unclear | IF-01, §5.2 | Reassign and state |
| SR3-6 | E | Advisory | Hidden state omitted its wait and an aim in progress | SM-01 | Add both |

### Review — rev 3, second pass — 2026-12-25
Verdict: approved
Board: modularity, interfaces and code conformance
Summary: SR3-1 to SR3-6 resolved. Three wording advisories applied.

### Review — rev 4 — 2026-12-26
Verdict: changes-requested
Board: one independent reviewer in three seats (lead architect; modularity and interfaces; dynamic behaviour)
Checker: OK
Summary: placement, layer rules, the shader uniform and all baseline claims are sound. The lifecycle did not carry the new failure contract.

| ID | Lens | Severity | Finding | Evidence | Required change |
|----|------|----------|---------|----------|-----------------|
| SR4-1 | E | Blocking | SM-01 keeps running and exits 0 when recording fails, against IF-09, IF-11 and §7.4 | §7.1 | Add the failure transitions and clean-up |
| SR4-2 | D | Advisory | Preview and mouse mapping undefined when scene and window differ | IF-10, IF-11 | Define both; offscreen target |
| SR4-3 | D | Advisory | `--record` without a display can return 0 with no video | IF-09 | Return 1 |
| SR4-4 | D | Advisory | Overwriting, leftovers and a hanging `ffmpeg` unstated | IF-11, IF-14 | State them |
| SR4-5 | A | Advisory | No requirement for the 4K request | §3.1 | Add one |
| SR4-6 | F | Advisory | KPI-06 and verification incomplete | §8.1, §11 | Complete |
| SR4-7 | H | Advisory | Stale summary, layer, security and handoff text | several | Update |

### Review — rev 4, second pass — 2026-12-26
Verdict: approved
Board: the same reviewer
Summary: SR4-1 to SR4-7 resolved. Two new advisories applied: SR4-8 (no display with `--record` is a start-up error in SM-01 and §7.4 too) and SR4-9 (window proportions are requested, not guaranteed; the preview follows the real window).

## Response to review
| Finding ID | Decision (accepted / partial / rejected) | Change made or evidence for rejection |
|---|---|---|
| SR1-1 | accepted | SM-02 matrix and diagram corrected |
| SR1-2 | accepted | D-9, RSK-09, IF-06, IF-12, §7.4 and SM-01 updated |
| SR1-3 | accepted | CPU row added; GPU shares reduced; 60 fps marked as a proposal |
| SR1-4 | accepted | IF-05, D-3 and KPI-07 updated; C++ types or named size constants planned |
| SR1-5 | accepted | Diagram, cells and label updated |
| SR1-6 | accepted | Binding table, field meanings, signatures, load order and units added |
| SR1-7 | accepted | Added to accepted coupling in §5.2 |
| SR1-8 | accepted | ASR-10, seat totals, exemption and OQ-04 added |
| SR1-9 | accepted | RSK-10 added; Windows noted as unmeasured in §10.1 |
| SR3-1 to SR3-6 | accepted | Text, lists, ownership and the Hidden state corrected; the compile-time check is part of revision 3 |
| SR4-1 | accepted | SM-01 diagram and matrix: writer failure stops the loop; a failed recording ends in Failed after normal clean-up |
| SR4-2 to SR4-7 | accepted | IF-09, IF-10, IF-11, IF-14, ASR-11, KPI-06, §1.4, §5.1, §9.1, §11 and §13 updated |

## Revision history
- 2026-12-25 rev 1: created (as-built); corrected after panel round 2 before review
- 2026-12-25 rev 1: reviewed — changes requested (SR1-1 to SR1-4)
- 2026-12-25 rev 2: revised against all nine findings
- 2026-12-25 rev 2: reviewed — approved
- 2026-12-25 rev 3: reviewed — approved; the import limit was then set to 63 bodies, not 64, in detail-design review
- 2026-12-25 rev 3: reviewed — changes requested (stale text about the frame wait, SR3-1); all six findings accepted and corrected
- 2026-12-25 rev 3: change mode, bug fixes requested by the user: SWC-14 and IF-13 added; IF-01, IF-02, IF-09 and IF-10 extended; Hidden state added to SM-01. The §4 decision is unchanged; the extraction rule is applied for the first time
- 2026-12-26 rev 4: change mode, 4K recording requested by the user: SWC-15 and IF-14 added; IF-09 and IF-11 extended; IF-04 gains a defaulted uniform. The §4 decision is unchanged
- 2026-12-26 rev 4: reviewed — changes requested (SR4-1 failure path missing from SM-01); all seven findings accepted and corrected
- 2026-12-26 rev 4: reviewed — approved
