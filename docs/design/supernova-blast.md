# Supernova blast

Status: reviewed
Owner-unit: supernova kernels in both shader headers; blast ring state in the three main files
Architecture: none yet (bug fix, see Context)

## Context
The "Sedov-Taylor" blast is one instantaneous kick whose profile peaks at 31% of the radius and is zero at the front, with a ring growing at constant speed. A Sedov-Taylor front follows R proportional to t^(2/5), with post-shock gas speed 3/4 of the front speed for gamma = 5/3. No software architecture doc exists; no component interface changes.
Constraints: blasts are triggered from UI code and from mergers; several may overlap; the ring and the particle push must agree; must respect pause and simulation speed.

## Options considered

### Option A - Fix the one-shot profile
Keep one dispatch with a profile rising to the front. Falls down: every particle within 215 units is still pushed at the same instant, so there is no travelling front.

### Option B - Travelling front, shell push
Each frame advance R(t) and act only on particles in the shell the front crossed. Falls down: pushed gas keeps its speed while the front slows, so gas swept at r = 47 would end near 740 against a front at 225; infalling particles can also slip through the shell test.

### Option D - Travelling front, interior velocity profile
Each frame advance R(t) and set the radial speed of every particle inside it to (3/4) Rdot (r/R), raising or braking as needed. Falls down: one extra dispatch per live blast per frame, for about a second each; overrides other radial motion inside the blast while it lasts.

### Option C - Inject energy into the gas grid
Let the pressure solver create the blast. Falls down: the grid has no energy equation and clamps pressure acceleration to 16, so no strong shock can form.

## Decision
Chosen: Option D.
- Shared `SupernovaRing` in harmonices_import.hpp with `advance(dt)`: R = 225 (t/6)^(2/5), t in simulation time, so a blast lasts about 1 s at 1x.
- A ring starts at R = 47 (t = 6 (47/225)^2.5, about 0.12), where the gas speed is 118. Starting there removes the need for a cap and stops the first frame's jump depending on frame rate.
- Each frame the CPU advances R0 to R1 over dt and computes g = ((R1/R0)^0.75 - 1)/dt, the discrete form of (3/4) Rdot/R. Kernel inputs: centre, R0, g, particle count.
- For r <= R0: replace the radial velocity component with g r; leave the tangential component alone; skip particles at r near 0. Gas then follows r proportional to R^0.75 and cannot pass the front. u below means g R0.
- Temperature: max(current, 4 (u/118)^2), with a floor of 1.2 in the outer 20% of the radius so the front stays visible. The floor is artistic.
- Order each unpaused frame: advance (R clamped to 225), dispatch before the particle step with the same dt, then erase finished rings, so the last step is applied. When blasts overlap, the last one dispatched wins. On Metal, advancing and erasing happen only once a drawable exists and the step is encoded.
- The three local SupernovaRing definitions are deleted. Metal's pendingBlasts queue is replaced by iterating live rings. GLSL uniforms change for both Linux and Windows callers; Metal's BlastParams and BlastParamsMtl change together.
- Reseed and "clear rogues" already clear rings, and now also cancel a live push. That is intended.
Reasoning: it is the only option where the visible ring and the particle motion both follow the law the README names.
Trade-offs accepted: assumes a uniform, static medium; the radial part of orbital motion inside the blast is overridden for about a second; at 4x speed and 30 fps outer gas can differ by about 50 units from the fine-step result.

## Verification
CPU check of the exponent and total travel; a before/after recording of a detonation; a particle test showing swept gas stays behind the front and final radii agree within 15 units at 30, 60 and 144 fps at 1x, with other forces off.

## Review — 2026-12-25
Verdict: reviewed (third pass). Earlier passes were needs-revision; their issues are resolved in the text above.
Reasoning check: exponent, 3/4 factor and grid clamp correct. Shell push did not follow the law; the cap reaches r = 47, not a few units; 118 is a multiplier, not today's peak.
Option diversity: distinct.
Modularity & decoupling: shared ring struct is sound if the three local copies go.
Dependency impact: GLSL kernel has two callers; Metal can skip a frame on a nil drawable.
Architecture conformance: n/a: bug fix, no SW architecture doc.
Issues found: overtaking gas; missed infalling particles; wrong cap claims; invisible heating; unspecified order of operations.

## Decision log
- 2026-12-25: new doc (Option B)
- 2026-12-25: reviewed — sent back; superseded by Option D because shell-pushed gas outruns the front
- 2026-12-25: reviewed again — first-frame jump made the result depend on frame rate; start radius and discrete growth rate added
- 2026-12-25: reviewed — approved
