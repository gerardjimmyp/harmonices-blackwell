# macOS window buttons and hiding

Status: reviewed
Owner-unit: event handling and loop condition in src/main_macos_metal.mm
Architecture: docs/architecture/software/blackwell-cosmos.md — SWC-03 macOS front end; provides IF-10; SM-01 (revision 3: Hidden state)

## Context
The loop takes every event itself and never passes mouse events on, so the title-bar buttons, title-bar dragging and edge resizing probably do not work (D-8). It also ends when the window is not visible, so minimising or hiding quits the app. Found by reading; no Mac is available here.

## Options considered
### Option A - Pass on mouse events outside the content view, detect closing by notification
A mouse event belongs to the app if it is inside the content view or an interaction (button held, camera drag, aim) is in progress; anything else goes to `[NSApp sendEvent:]`. Falls down: the app must also bring its window forward on a click, which AppKit would otherwise do.
### Option B - Pass on every mouse event as well as handling it
Falls down: a press on a resize edge runs AppKit's own tracking loop, which swallows the release and leaves the camera dragging.
### Option C - Handle input in NSView methods and run the standard AppKit loop with a display link
The conventional structure. Falls down: rewrites the frame loop with no Mac to test on.

## Decision
Chosen: Option A.
- "Inside" means the event's window is ours and the point lies in the view's bounds. Forwarded mouse events clear any hover highlight; other forwarded events do not.
- A press inside the view when the window is not key activates the app and brings the window forward with `makeKeyAndOrderFront:`. That click also acts on the app.
- `NSWindowWillCloseNotification` sets a separate `__block` flag, not `running`, which C++ lambdas already hold by reference; the loop then ends without drawing again and the observer is removed. `releasedWhenClosed` is NO, because the variable owns the window.
- The loop no longer tests visibility. While the window is minimised or hidden it waits for events for up to 0.1 s at a time, draws nothing, cancels any held button, camera drag or aim, and resets the frame clock and FPS counter, so the simulation stands still and resumes without a jump. Sound continues.
- The hidden state is checked again before each wait, and the event a wait returns is handled like any other.
- `[NSApp finishLaunching]` is called once, straight after the activation policy is set and before the window appears, as custom event loops are expected to.
Reasoning: it fixes both problems inside the present loop.
Trade-offs accepted: still no menu bar, so Cmd-M and Cmd-W do nothing (Cmd-Q quits, because Q does). Drawing freezes while a title-bar button, the title bar or an edge is held. AppKit's resize zone probably reaches slightly inside the content; presses there go to the app, so only its outer part resizes.

## Verification
Compiles in CI. On a Mac: close, minimise and restore, hide and show, drag the title bar, resize from an edge, click a control after switching back from another app.

## Review — 2026-12-25
Verdict: reviewed (second pass)
Reasoning check: false Cmd-Q claim corrected; AppKit behaviour is from reading, not observation.
Option diversity: three distinct options.
Modularity & decoupling: contained in the macOS front end.
Dependency impact: none outside the event loop.
Architecture conformance: matches IF-10 and the Hidden state of SM-01.
Issues found: none blocking; notes applied: the closed flag is declared outside the loop and never captured by a C++ lambda.

## Decision log
- 2026-12-25: new doc
- 2026-12-25: reviewed — sent back: false claim about Cmd-Q; cancelling interactions on hiding was missing; revised
- 2026-12-25: reviewed — approved
- 2026-12-25: implemented; not yet compiled or run on a Mac
