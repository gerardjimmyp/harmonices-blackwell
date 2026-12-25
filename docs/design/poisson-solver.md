# Poisson self-gravity solver

Status: reviewed
Owner-unit: coarse and Jacobi kernels in both shader headers; level-solve loops in the three main files
Architecture: none yet (bug fix, see Context)

## Context
The solver restricts mass to 16^3, solves there with a Green's function softened by 54 units, then prolongs with 3 damped Jacobi sweeps per level. That leaves large smooth errors: mass-weighted RMS acceleration error 30% (disk) and 38% (Gaussian blob), with gravity up to 40% too weak. It is not a V-cycle. No software architecture doc exists; no interface changes.
Constraints: runs every frame on GPUs down to integrated ones; ping-pong between two buffers, so sweep counts must be odd to finish in PhiA.

Measured error, sweeps at 32/64/128:

| sweeps | coarse kernel | disk | blob |
|---|---|---|---|
| 3/3/3 | softened (today) | 29.6% | 37.6% |
| 3/3/3 | point mass | 23.9% | 25.3% |
| 25/13/5 | point mass | 7.3% | 7.3% |
| 41/21/7 | point mass | 4.9% | 4.9% |
| 61/31/9 | point mass | 4.4% | 3.6% |

## Options considered

### Option A - Cascadic multigrid
Keep the one-way structure but do most sweeps on the cheap coarse levels and remove the coarse softening. Only constants and one kernel line change. Falls down: converges more slowly than a V-cycle if much higher accuracy is ever needed.

### Option B - True V-cycles
Add residual restriction and coarse correction. Best convergence per unit of work. Falls down: needs a potential pyramid, a right-hand-side pyramid and two new kernels in both shader languages, for accuracy beyond what 10-unit cells and nearest-cell deposit can use.

### Option C - FFT convolution
Solves the grid equation exactly with open boundaries. Falls down: needs a zero-padded 256^3 complex FFT (about 128 MiB more memory, doubling the footprint) and an FFT written twice.

## Decision
Chosen: Option A with 41/21/7 sweeps. Coarse kernel uses 1/r between cells and 2.38/h for a cell's own mass (the mean 1/r at a uniform cube's centre).
Reasoning: under 5% error is comparable to the grid's own discretisation error, with no new buffers or pipelines in three ports. B and C buy accuracy the deposit step cannot use.
Trade-offs accepted: the README must say "cascadic multigrid", not "V-cycle". Relaxation work rises about 3x (69 dispatches instead of 9, about 10.3 fine-grid sweeps instead of 3.4). Self-gravity becomes stronger than today, so disks may look slightly more clumped.

## Verification
Python reimplementation against FFT and analytic references; a readback of the potential from the actual GLSL kernels on this GPU; frame rate before and after.

## Review — 2026-12-25
Verdict: reviewed
Reasoning check: error table reproduced independently; self term 2.380/h confirmed; gravity today is 0.63-0.74 of the correct strength, and 0.95-0.96 after.
Option diversity: distinct.
Modularity & decoupling: no new buffers or pipelines.
Dependency impact: odd sweep counts end in PhiA on all three platforms; presets see stronger self-gravity.
Architecture conformance: n/a: bug fix, no SW architecture doc.
Issues found: none blocking; self cell must be selected by index to avoid NaN.

## Decision log
- 2026-12-25: new doc
- 2026-12-25: reviewed — approved
