# Linux GLX vendor selection

Status: reviewed
Owner-unit: PRIME bootstrap block in src/main.cpp
Architecture: none yet (bug fix, see Context)

## Context
At startup the Linux build always sets __GLX_VENDOR_LIBRARY_NAME=nvidia and re-executes itself, so GLX setup fails on AMD or Intel machines, which the README lists as supported.
Constraints: hybrid laptops must still pick the NVIDIA GPU without user action; user-set variables must win.

## Options considered

### Option A - Detect the NVIDIA kernel driver
Set the variables only if /proc/driver/nvidia/version exists. Falls down: a loaded kernel driver with missing GL libraries would still fail.

### Option B - Try NVIDIA, fall back on failure
Re-execute without the variables if context creation fails. Falls down: the failure can surface as an X error that ends the process, so it needs a child process or an error handler.

### Option C - Never set them; document it
Falls down: hybrid laptops would silently use the integrated GPU.

## Decision
Chosen: Option A, and skip it when the user has already set either variable.
The decision is a pure function of the file path and the two environment values.
Reasoning: NVIDIA's driver (proprietary or open kernel modules) always creates that file and nouveau does not, so one file check separates the cases.
Trade-offs accepted: broken partial NVIDIA installs still fail, now with an override available.

## Verification
Run on this NVIDIA machine; run with a user-set vendor to confirm it is respected; test the decision function with the file absent. AMD/Intel startup is not tested on hardware.

## Review — 2026-12-25
Verdict: reviewed
Reasoning check: matches src/main.cpp:290-297 and README:30.
Option diversity: distinct.
Modularity & decoupling: self-contained.
Dependency impact: Linux only; no re-exec loop; a user's offload=0 is now respected.
Architecture conformance: n/a: bug fix, no SW architecture doc.
Issues found: none blocking.

## Decision log
- 2026-12-25: new doc
- 2026-12-25: reviewed — approved
