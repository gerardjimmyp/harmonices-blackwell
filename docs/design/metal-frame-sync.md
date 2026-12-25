# Metal frame synchronisation

Status: reviewed
Owner-unit: frame loop in src/main_macos_metal.mm
Architecture: docs/architecture/software/blackwell-cosmos.md — SWC-03 macOS front end; requires IF-05 (concurrency rule), IF-03

## Context
The macOS loop commits a command buffer and starts the next frame without waiting. The CPU then rewrites the body buffer, ribbon buffer and HUD texture, and on a preset change or re-seed the particle buffers, while an earlier frame may still read or write them (deviation D-2). Found by reading; no visible effect has been reported. Slower Retina frames make an overlap more likely. GPU run-time errors are also never checked.
Constraints: no Mac to test on, so the fix must be easy to verify by reading; the loop has an early `continue` when no drawable is available.

## Options considered

### Option A - Wait for the previous frame at the top of the loop
Keep the last committed command buffer; at the start of each frame, before input is handled, call `waitUntilCompleted`. Covers every shared resource, including re-seeding from a button. Falls down: CPU and GPU work no longer overlap, so each frame takes CPU time plus GPU time.

### Option B - Three copies of per-frame resources and a counting semaphore
Keeps the overlap. Falls down: bodies, ribbons and the HUD texture need three copies (the HUD is only redrawn on change, so stale copies must be tracked), re-seeding still needs a full wait, and the early `continue` can leak a semaphore count and freeze the app.

### Option C - Send small data inside the command buffer
Bodies (4 KiB) could go through `setBytes`, whose limit is 4 KiB. Falls down: ribbons (up to 1.5 MiB) and the HUD need staging buffers and copies, and re-seeding still needs a wait.

## Decision
Chosen: Option A. A strong `lastCmd` is declared outside the loop and assigned at commit. At the top of each iteration it is waited on, its status is checked, and it is cleared. The first GPU error is printed to stderr with its description; later ones are not repeated.
Reasoning: the GPU does nearly all the work in this app, so little overlap is lost, and one wait in one place protects every resource with no counting to get wrong.
Trade-offs accepted: the CPU part of each frame (simulation of a few bodies, HUD redraw, encoding) is added to the frame time. It has not been measured on a Mac. If it proves significant, Option B is the next step.

## Verification
By reading: no CPU write to a shared resource can happen between a commit and the wait. Compiles in CI. On a Mac: frame rate, and repeated re-seeding without stray particles.

## Review — 2026-12-25
Verdict: reviewed
Reasoning check: the wait covers every CPU write, including re-seeding from a button; the early `continue` is safe because nothing was committed.
Option diversity: three distinct options.
Modularity & decoupling: one variable and one wait.
Dependency impact: resizing and loop exit are safe; the command buffer retains its resources.
Architecture conformance: meets the IF-05 concurrency rule and section 7.3.
Issues found: none blocking; implementation notes applied: guard a nil buffer; wait and check once more after the loop; with vsync on, CPU plus GPU time over one refresh drops to the next divisor (60 to 30 fps). A later step before Option B is to wait only before the body write and inside seeding.

## Decision log
- 2026-12-25: new doc
- 2026-12-25: reviewed — approved; architecture doc approved (rev 2)
