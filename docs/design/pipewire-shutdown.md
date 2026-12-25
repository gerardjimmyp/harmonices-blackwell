# PipeWire audio shutdown

Status: reviewed
Owner-unit: PipeWireSynthesizer in include/pipewire_synth.hpp
Architecture: docs/architecture/software/blackwell-cosmos.md — SWC-10 PipeWire synthesizer; provides IF-06, IF-12

## Context
If `pw-cat` is missing or dies, the audio thread clears `running_` and ends. `stop()` then returns early without joining it, so destroying the thread object aborts the program (D-9, reproduced). Flush errors are ignored, so the thread can also spin at full speed. IF-06 requires silence, never an exit.

## Options considered
### Option A - Make stop() unconditional, treat any write or flush error as the end
`stop()` clears the flag, joins if the thread is joinable, closes the pipe if open. Small and covers every order of events. Falls down: audio does not come back if `pw-cat` dies.
### Option B - Detach the thread
No join needed. Falls down: the thread can use the object after it is destroyed.
### Option C - Restart pw-cat when it fails
Audio recovers. Falls down: retry timing and limits for a rare event; still needs Option A's shutdown.

## Decision
Chosen: Option A. `start()` first calls `stop()` if an ended thread is still attached. A short write or failed flush ends the loop.
Reasoning: it is the smallest change that makes every path end in a join.
Trade-offs accepted: a `pw-cat` that dies leaves the app silent until restarted.

## Verification
`tests/test_audio_shutdown.cpp` runs the real header: with `pw-cat` off PATH, with one that exits at once and with one that dies later, many start/stop cycles must end without an abort, and the thread must use little CPU after the failure.

## Review — 2026-12-25
Verdict: reviewed
Reasoning check: D-9 is described correctly; every failure, stop and restart order ends in a join.
Option diversity: three distinct options.
Modularity & decoupling: contained in one class.
Dependency impact: one caller, unchanged calls.
Architecture conformance: meets IF-06 and IF-12.
Issues found: none blocking; notes applied: the loop still clears `running_` when it fails, so a restart works. Known limit: if `pw-cat` is alive but stops reading, a write blocks and `stop()` waits with it, as before.

## Decision log
- 2026-12-25: new doc
- 2026-12-25: reviewed — approved
- 2026-12-25: implemented; the test passes; with the old header it fails, because the thread uses a full core after `pw-cat` dies
