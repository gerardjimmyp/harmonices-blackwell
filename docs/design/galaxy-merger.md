# Galaxy merger

Status: reviewed
Owner-unit: include/harmonices_import.hpp (preset 2, new shared core-dynamics helpers); callers src/main.cpp, src/main_win32.cpp, src/main_macos_metal.mm; reseed anchor in both particle kernels
Architecture: none yet (bug fix, see Context)

## Context
The "Milky Way x Andromeda Merger" preset never merges. Relative core energy is +311 (unbound); closest approach is 322 units against a 22.3-unit merge threshold. Swarm particles exert no force on the cores, so no orbital energy is lost. The Windows and macOS ports contain no merge code at all; only src/main.cpp does. No software architecture doc exists; no component interface changes.
Constraints: deterministic CPU body integrator shared by all ports; watchable in well under a minute at 1x; no friction and no non-rogue merges in the other six presets; momentum conserved.

Prototype (relative speed = vf x circular; K = drag rate; 60 fps, 1x speed):

| vf | K | result |
|---|---|---|
| 0.50 | 0 | 3 passes, no merge in 90 s |
| 0.65 | 0 | 3 passes, no merge in 90 s |
| 0.65 | 0.01 | one pass at 35 units, merge at 14.4 s |
| 0.65 | 0.02 | direct plunge, merge at 9.5 s |
| 0.35 | 0 | direct plunge, merge at 9.6 s |

## Options considered

### Option A - Bound orbit only
Lower the initial velocities. Smallest diff. Falls down: at vf >= 0.5 the cores orbit indefinitely, and at vf = 0.35 they collide head-on without the tidal passage the preset exists to show.

### Option B - Bound orbit plus momentum-conserving drag between the two cores
Apply an exponential decay to the cores' relative velocity while their haloes overlap, standing in for dynamical friction. Shared CPU helper, no GPU change. Falls down: the rate is a tuned constant, not derived from the live star density.

### Option C - Real back-reaction from the star swarm
Sample the 128^3 potential at each core and read it back. Physically best. Falls down: needs a GPU readback in three graphics APIs (a stall or a frame of latency), and 10-unit cells smear the wake that actually causes friction, so it would still need tuning.

## Decision
Chosen: Option B. The cores keep the direction of their current relative velocity (a tangential start would take 25.8 s and three passes), rescaled to vf = 0.65; dwarf velocities are unchanged and the barycentre is re-zeroed. Friction: K = 0.01 per time unit, full strength inside 265 units (disk outer radius) and fading as exp(-(R-265)/80) beyond.
- New shared helpers: `applyCoreDynamicalFriction(bodies, h)`, called after each Yoshida substep for dual-galaxy presets, acting only on the two bodies flagged `isGalaxyCore` by the preset (so rogues never qualify); and `mergeOneBlackHolePair(bodies, dualGalaxy, mergedPos)`, main.cpp's existing merge rule, which merges at most one pair and returns true. Ports loop until it returns false, so several merges in a frame each get a blast. The survivor is rogue only if both were, and is a core if either was.
- Each port calls both and triggers its existing blast on merge.
- Intended side effect: rogue black holes now also merge on Windows and macOS, in every preset, as they already do on Linux.
- Reseed anchor: kernels send stars tagged p.w < 0 to bodies[1]. After a merge bodies[1] is a dwarf core, so use index 1 only when it is a black hole, else 0. This also stops counter-rotating presets, and stars from south-pole jets, reseeding around a planet.
Reasoning: it gives a pass, a tidal phase and a coalescence on every platform with no new GPU synchronisation. A alone cannot do that; C costs three readback paths and still needs tuning.
Trade-offs accepted: friction is a documented approximation and does not respond to particle count.

## Verification
CPU test using the real header: E < 0 at start; merges at 30, 60 and 144 fps steps and at 0.5x-4x speed; momentum drift under 1e-9 relative; other presets have no friction and no non-rogue merges; two simultaneous merges are both reported. Recorded run on Linux.

## Review — 2026-12-25
Verdict: reviewed (second pass). First pass was needs-revision; its four issues are resolved in the text above.
Reasoning check: energy, closest approach and the prototype table reproduced; merge confirmed at 30/60/144 fps and 0.5x-4x. The stated threshold (21.7) was wrong; it is 22.3.
Option diversity: distinct.
Modularity & decoupling: shared CPU helpers are sound; blasts stay in the ports.
Dependency impact: merge loop existed only in main.cpp; other ports gain rogue merges in all presets.
Architecture conformance: n/a: bug fix, no SW architecture doc.
Issues found: wrong threshold; one position cannot report several merges; start direction unspecified; preset scope overstated.

## Decision log
- 2026-12-25: new doc
- 2026-12-25: reviewed — sent back for revision; revised as listed in Review
- 2026-12-25: reviewed — approved
