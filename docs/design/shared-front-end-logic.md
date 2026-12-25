# Shared chimes and common options

Status: reviewed
Owner-unit: updateOrbitChimes in include/harmonices_import.hpp; new include/app_options.hpp
Architecture: docs/architecture/software/blackwell-cosmos.md — SWC-04 (IF-01 gains `updateOrbitChimes`), new SWC-14 Common options (IF-13), consumers SWC-01, SWC-02, SWC-03

## Context
Windows has no orbit chimes, no glow on a chime, and ignores its command line (D-1). Chimes and the options `--import`, `--particles` and `--preset` exist as separate copies on Linux and macOS, which already differ in loudness. The extraction rule (architecture section 4.6) applies: changing them means sharing them, with CPU tests.

## Options considered
### Option A - One function per concern in shared headers, sound passed in as a callback
`updateOrbitChimes(bodies, simTime, wallDt, pluck)` detects crossings and updates glow; `pluck(freqHz, pan, velocity)` is called for each. `parseCommonOption(argc, argv, i, options)` handles one shared option and returns whether it did; each front end keeps its own extra flags. Falls down: front ends still write the loop over arguments.
### Option B - Copy the Linux code to Windows
Quick. Falls down: breaks the extraction rule and creates a third copy to drift.
### Option C - One full option table with per-platform availability
Also covers platform-only flags and help. Falls down: the shared module would need to know about each platform.

## Decision
Chosen: Option A.
- Loudness follows Linux: speed / 18, limited to 0.2 to 1.0. macOS changes from a fixed 0.75.
- Windows multiplies body colour by the glow, as the other two do.
- Windows reads `__argc` and `__argv`, provided by both MSVC and MinGW for windowed programs. A failed import shows a message box.
- Particle counts are parsed as signed numbers before limiting, so a negative value gives the minimum.
Reasoning: the shared parts are pure logic, testable without a window, and the callback keeps the simulation core free of audio.
Trade-offs accepted: Windows paths outside the system code page cannot be imported; macOS chimes sound slightly different.

## Verification
CPU tests: one chime per spoke crossing, none twice within 0.18 time units, loudness range, glow decay; option parsing including negative, missing and unknown values. Windows compiles in CI; sound and options need a run on Windows.

## Review — 2026-12-25
Verdict: reviewed
Reasoning check: the two chime copies match in everything but loudness.
Option diversity: three distinct options.
Modularity & decoupling: the callback keeps audio out of the simulation core.
Dependency impact: three front ends; Linux behaviour unchanged.
Architecture conformance: meets IF-01, IF-13 and the extraction rule.
Issues found: none blocking; notes applied: Windows takes its starting camera from the chosen preset; glow fades on every body, including the first; numbers are parsed with `strtol`.

## Decision log
- 2026-12-25: new doc
- 2026-12-25: reviewed — approved
- 2026-12-25: implemented; CPU tests pass; Windows and macOS not yet compiled
