# Kerr ray tracer

Status: reviewed
Owner-unit: kSpacetimeBgFs (include/glsl_blackwell_shaders.hpp), fsKerrSpacetimeBg (include/metal_blackwell_shaders.hpp); frame-drag term in both particle kernels
Architecture: none yet (bug fix, see Context)

## Context
The shader integrates the Schwarzschild bending law plus an ad hoc spin term proportional to Rs^2/r^4. The correct leading term falls as 1/r^3, so spin has almost no effect: at a/M = 0.94 the equatorial shadow edges are 2.32 and 2.35 Rs, where Kerr gives 1.32 and 3.45. Coarse stepping also shrinks the non-spinning shadow (2.34 against 2.60). No software architecture doc exists; no interface changes.
Constraints: at most 54 steps (ULTRA) or 30 (ON); up to 8 holes; disk shading samples the same path segments; no new uniforms.

## Options considered

### Option A - Correct the weak-field term
Replace the spin term with the gravitomagnetic dipole, 0.5 a Rs^2/r^3. A few lines. Falls down: it is a far-field expansion used at the photon orbit, where it is not valid, so the shadow would be asymmetric but not the Kerr shadow the README names.

### Option B - Kerr-Schild Hamiltonian geodesics
Integrate position and momentum in Cartesian Kerr-Schild coordinates with an analytic gradient and a Runge-Kutta integrator. Exact for one hole. Horizon-regular. Falls down: 4 metric evaluations per hole per step (RK4) instead of 1; for several holes the metrics are superposed, which is approximate.

### Option C - Precomputed deflection table
Tabulate the Kerr deflection by impact parameter and inclination. Very cheap per pixel. Falls down: gives no path to sample the volumetric disk along, cannot handle several holes, and adds a texture asset to three ports.

## Decision
Chosen: Option B, RK4.
Details:
- M = Rs/2, spin length a = aSpin x M. Rays are traced backwards from the camera, so by time reversal the shader uses -a in ingoing coordinates; this lets captured rays cross the horizon smoothly.
- Initial momentum is solved from the null condition so that the starting velocity is along the pixel ray.
- Affine step h = L/|dx/dlambda| at the step's start, with L = clamp(0.6 (r - 0.6 r+), 0.03 Rs, 0.95 Rs) in ULTRA; the upper limit is 1.5 Rs in ON so 30 steps can cross the region. r, r+ and Rs come from the nearest hole by r/Rs. This replaces today's absolute 2-26 unit clamp.
- Capture when Boyer-Lindquist r <= 1.02 r+, with r+ = M(1 + sqrt(1 - a^2)). This replaces the invented horizon shape.
- A ray that ends its steps still inside 1.6 Rs of a hole counts as captured, not as background.
- Measured edges against Kerr's 1.32 and 3.45: ULTRA 1.345 and 3.435 (2%); ON 1.425 and 3.44 (8% on the prograde edge). Median direction error at the closest zoom is 0.7 degrees in ULTRA. RK2 (measured with h = L) gave 1.24 and 3.30, and 19 degrees.
- Disk shading takes 3 samples per segment, each weighted by its world-space sub-segment length. One sample per segment would skip the thin disk at steep camera pitch (22% of disk pixels in ON); three keeps the loss under 1%.
- Doppler, sky and grid use the normalised velocity dx/dlambda, not the momentum.
- Particle kernels: replace the constant-direction spin term with the dipole form 3(S.r)r - S, which repels prograde equatorial orbits as Kerr does. Strength constant 0.045 is unchanged and remains artistic.
Reasoning: only B makes the "Kerr null geodesic" claim true, and it still yields path segments for the existing disk shading. RK4 keeps the ULTRA shadow edges within 2% and stays accurate close in, which RK2 does not.
Trade-offs accepted: superposition is approximate for binaries (README will say so); three widely spread holes can exhaust the step budget (17% of rays in ULTRA and 42% in ON, measured with RK2); more work per step than today; holes behind the camera do not start a trace, as before; the README's 1.5 Rs photon sphere applies only without spin and will be reworded; deflection beyond 13.5 Rs is ignored, as before; disk inner radius and colours remain artistic.

## Verification
Numerical test of the shader's formulas against finite-difference gradients and the analytic Kerr critical impact parameters; renders at 1M particles at default and steep pitch; frame rate before and after.

## Review — 2026-12-25
Verdict: reviewed (second pass, conditional on changing 0.4 to 0.6 and quoting its measurements; applied exactly). First pass was needs-revision.
Reasoning check: critical impact parameters, time-reversal argument, null start and dipole sign confirmed; RK2's claimed 3% accuracy was not.
Option diversity: distinct.
Modularity & decoupling: stays inside the shaders; no new uniforms or bindings.
Dependency impact: kerrMode 0 and hole-free scenes are untouched; single-hole and binary presets finish at least 99.8% of rays.
Architecture conformance: n/a: bug fix, no SW architecture doc.
Issues found: RK2 too inaccurate; one disk sample per segment skips the thin disk.

## Decision log
- 2026-12-25: new doc
- 2026-12-25: reviewed — sent back; switched RK2 to RK4 and added disk sub-samples
- 2026-12-25: reviewed — approved with step factor 0.6
