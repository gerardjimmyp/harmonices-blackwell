# macOS Retina rendering

Status: reviewed
Owner-unit: src/main_macos_metal.mm (render targets, passes); vsParticles and a new copy shader in include/metal_blackwell_shaders.hpp
Architecture: docs/architecture/software/blackwell-cosmos.md — SWC-03 macOS front end, SWC-08 Metal shader set; provides IF-05 (planned `fsCopy`, `display`), IF-09 (planned `--no-retina`), IF-10; requires IF-03

## Context
The Mac window renders one pixel per point and lets macOS stretch it, so it looks soft on a Retina display (2 pixels per point). The HUD, mouse handling and hit tests all work in points.
Constraints: the Kerr background costs most of the frame. On an RTX 5070 Laptop, replacing the old ray tracer with the Kerr one took preset 1 from 296 to 136 fps at 1560x920 (timed on this branch before the change was committed); at 2x it would cover 4 times the pixels. No Mac is available here to measure on. The look must stay the same apart from sharpness. Displays can change while running.

## Options considered

### Option A - Everything at native resolution
Sharpest and simplest. Falls down: 4 times the ray-tracing work, likely too slow on base M-series chips.

### Option B - Background at point resolution, everything else native
Trace the smooth background into its own texture at one pixel per point, as today, and copy it into the native HDR target with linear filtering. Particles, spheres, ribbons and the composite are native. Falls down: background stars and grid lines stay as soft as today; one more pass and texture.

### Option C - Dynamic resolution
Adjust the scale of the whole scene to hold a frame rate. Adapts to any chip. Falls down: needs a controller tuned on real hardware we do not have, and visibly changes sharpness while running.

## Decision
Chosen: Option B, with `--no-retina` to force 1 pixel per point.
- fboW/fboH stay in points (HUD, mouse, aspect, ray tracing). New pixW/pixH = points x scale, scale = window.backingScaleFactor, read every frame. Targets are rebuilt when size or scale changes; the layer's contentsScale and drawableSize are set together.
- Background: its own pass into texBg (RGBA16Float, points, no depth; its pipeline uses MTLPixelFormatInvalid for depth), then a full-screen copy (fsCopy, linear sampler, RGBA16Float + Depth32Float pipeline, depthOffState) as the first draw of the HDR pass.
- HDR colour, depth and bloom textures are sized from pixels.
- Pixel-sized effects keep their physical size: ribbons keep using the viewport in points; particle size is multiplied by the scale (a float4 `display` appended to both SimParams and SimParamsMtl) after clamping; the bloom step stays 1.35/points for the first pass and 1.35/(points/2) for the second.
- Every struct mirrored between C++ and Metal gets a `static_assert` on its size on both sides (KPI-07), so a mismatch fails the build or the shader check.
- Depends on metal-frame-sync.md, implemented first: slower frames would make the existing overlap between CPU writes and GPU reads more likely.
- The HUD texture stays in points and is drawn with nearest sampling, so at 2x each HUD pixel is an exact 2x2 block.
Reasoning: it sharpens what has fine detail (particles, spheres, ribbons) without multiplying the dominant cost.
Trade-offs accepted: background sharpness is unchanged, including the black hole's disk and shadow edge; fill cost of particles, composite, bloom and HUD rises 4x; bloom taps are about 4 texels apart at 2x, so thin highlights may ghost or shimmer; the frame rate on real Macs is unmeasured.

## Verification
Builds and passes the shader check in CI. On a MacBook Pro: sharpness, bloom around thin highlights, HUD clicks, sling aiming, moving between displays, frame rate with and without `--no-retina`.

## Review — 2026-12-25
Verdict: reviewed
Reasoning check: points and pixels are assigned correctly; formats and bloom steps are consistent.
Option diversity: three distinct options.
Modularity & decoupling: contained in the front end and shader set; `display` also reaches compute kernels, harmlessly.
Dependency impact: every SimParams bind uses sizeof, so all follow the size change.
Architecture conformance: meets IF-03, IF-05, IF-09 and IF-10; KPI-02 to KPI-04 stay unmeasured.
Issues found: none blocking; implementation notes applied: compare scale in the early return and keep uiDirty on a scale-only rebuild; pixels are points times scale; the second bloom step stays in points; `display` is set every frame; named size constants for structs without a C++ type.

## Decision log
- 2026-12-25: new doc
- 2026-12-25: reviewed — design sound; notes applied. Status stays proposed until the as-built software architecture doc is approved
- 2026-12-25: reviewed — approved; architecture doc approved (rev 2)
