# Metal shader check

Status: reviewed
Owner-unit: startup in src/main_macos_metal.mm; macOS job in .github/workflows/release-cross-platform.yml
Architecture: docs/architecture/software/blackwell-cosmos.md — SWC-03 macOS front end; provides IF-09 (planned `--check-shaders`); requires IF-05

## Context
Metal shaders are compiled from an embedded string when the app starts, so CI passes even if they are broken.
Constraints: must test the source that ships; must run on GitHub's arm64 macOS runners.

## Options considered

### Option A - `--check-shaders` flag in the app
Compile the library, create every compute and render pipeline, print the result and exit before opening a window. Tests the real code path, including pipeline creation. Falls down: needs a Metal device on the runner; if there is none the check fails rather than passing silently.

### Option B - Extract the source and run `xcrun metal`
Needs no GPU. Falls down: recent Xcode versions ship the Metal toolchain as a separate download; does not test pipeline creation or match the runtime compiler settings.

### Option C - Launch the full app for a few frames
Also exercises the GPU work. Falls down: needs a window session and drawables on the runner, where failures would often be the environment's fault.

## Decision
Chosen: Option A. Window creation moves after pipeline creation so the check never opens a window. The macOS job runs the packaged binary with the flag after building the .dmg. Every `newFunctionWithName:` result in makeCompute and makeRender is nil-checked, printing the name and exiting 1 (Metal accepts a nil fragment function, so without this a misspelled one would pass). A missing device, a library compile error and a pipeline error already exit 1. The flag exits 0 right after the last pipeline is built, before NSApplication setup, buffers and audio. The CI step has a timeout, because an unrecognised flag would start the app, and runs before the artifact upload.
Reasoning: it checks the binary and shader source users run (not their GPU driver), with one flag and one CI line.
Trade-offs accepted: finds compile and pipeline errors only, not wrong images, slow frames or a pipeline used in a pass with different attachment formats. The workflow runs only on version tags and manual dispatch, so ordinary pushes stay unchecked. If a runner has no Metal device the job fails, and Option B would be the fallback.

## Verification
CI passes on the branch (manual dispatch). A deliberately broken shader on a throwaway local copy cannot be tested here, so the failure path is checked by reading the exit codes.

## Review — 2026-12-25
Verdict: reviewed
Reasoning check: claims match the code; compile and pipeline errors already exit 1, functions were unchecked.
Option diversity: three distinct options.
Modularity & decoupling: local to start-up and one CI step.
Dependency impact: the view is first used after the pipelines, so the window can move.
Architecture conformance: meets IF-09, the OneShot state and KPI-05.
Issues found: none blocking; implementation notes applied: NSApplication setup also moves below the check; render pipeline errors name their functions; the pipeline count is printed.

## Decision log
- 2026-12-25: new doc
- 2026-12-25: reviewed — sent back: a nil fragment function would have passed; nil checks, exit point and CI timeout added
- 2026-12-25: reviewed — approved; architecture doc approved (rev 2)
