# Universe import limits

Status: reviewed
Owner-unit: importHarmonicesUniverse in include/harmonices_import.hpp
Architecture: docs/architecture/software/blackwell-cosmos.md — SWC-05 Universe importer; provides IF-02 (revision 3: error text)

## Context
`--import` accepts any size, any number of bodies and any finite number (D-5). Thousands of bodies hang the app, because the physics cost grows with the square of the count; 1e308 turns into NaN after one step; converting a huge number to `int` before clamping is undefined behaviour. Only 64 bodies can be drawn. A number too large to represent (1e400) stops parsing, which silently drops the body or zeroes its z position. An input cut off in the middle loads the bodies before the cut. A name containing `&` or `]` breaks the parse.

## Options considered
### Option A - Reject the whole import with a reason
At most 1 MB of input, 63 bodies (leaving one of the 64 drawn for an object the user flings), positions within 100,000 and velocities within 10,000 units (the simulated grid is 1,280 across). Anything beyond fails with a message. Falls down: a universe with 64 or more bodies no longer loads.
### Option B - Clamp and truncate
Always loads something. Falls down: silently shows a different universe from the one requested; orbits with clamped positions are meaningless.
### Option C - Raise the limits by making the physics cheaper
Falls down: a much larger change, and bodies past 64 still cannot be drawn.

## Decision
Chosen: Option A. The function gains an optional `std::string* error`. 
- Reading stops at 1 MB plus one byte.
- Each number field is parsed on its own. Every number used must be finite, checked before any clamp, or the import is rejected; this covers 1e400, `inf` and `nan`. All clamps are done as `double` before conversion.
- A body with a missing or non-numeric required field is still skipped, as today. An empty or non-numeric optional z or vz counts as 0. Extra fields are ignored.
- The body list must be complete: a missing closing bracket rejects the import.
- The end of a body is searched for after its name, and only link text is cut at `&`.
 Every front end shows the reason and starts with the built-in presets.
Reasoning: an import that is wrong should say so.
Trade-offs accepted: 64 or more bodies are refused; escaped quotes in names are still not understood.

## Verification
CPU tests: a valid universe in each input form, 63 and 64 bodies, input over 1 MB, 1e308, 1e300, 1e400 and `nan` in every number, truncated input, names with `&` and `]`. Built with `-fsanitize=address,undefined,float-cast-overflow` (the last is not part of `undefined` in GCC).

## Review — 2026-12-25
Verdict: reviewed (second pass)
Reasoning check: overflow, NaN, truncation and sanitizer claims corrected after the first pass.
Option diversity: three distinct options.
Modularity & decoupling: contained in one function.
Dependency impact: three front ends; the new argument is optional.
Architecture conformance: matches IF-02.
Issues found: none blocking; notes applied: fields parsed with `strtod`, so `nan` is refused; an unexpected character in the list rejects the import. With 63 imported bodies a detonation leaves no remnant pulsar.

## Decision log
- 2026-12-25: new doc
- 2026-12-25: reviewed — sent back: overflow, NaN and truncated input were not covered; revised, limit lowered to 63
- 2026-12-25: reviewed — approved
- 2026-12-25: implemented; CPU tests and sanitizers pass
