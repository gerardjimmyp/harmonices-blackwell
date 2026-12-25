# Video recording at a chosen size

Status: reviewed
Owner-unit: `include/video_recorder.hpp` (new), `src/main.cpp`, one uniform in `include/glsl_blackwell_shaders.hpp`; also `Makefile`, `--help` text, README
Architecture: docs/architecture/software/blackwell-cosmos.md rev 4 — SWC-15 Video recorder, SWC-01 Linux front end, SWC-07 GLSL; provides IF-14, IF-11; extends IF-09; uses IF-03, IF-04, IF-10

## Context
The user wants 4K video from the Linux app. `--record` always saves 1560x920, the size of the window, because frames are read from the window's framebuffer (`main.cpp:1505`, `:1763`). A window cannot be relied on to be 3840x2160: the desktop decides its size, and pixels that are off screen or covered are undefined. The recorder also pastes the path into a shell command, falls back from NVENC to x264 on a pipe that has already lost data, and reports success when it failed.

Facts used:
- `fboW`/`fboH` serve three purposes: scene size, HUD size and mouse mapping. Only the first should follow the video.
- Three effects are sized in pixels: particle size (clamped to 1.15–5.4 px in the shader), ribbon width (through `uViewport`) and the bloom step.
- On the test laptop NVENC accepts H.264 up to 4096x4096, and `ffmpeg` took 60 blank 4K frames from a pipe in 1.4 s.

## Options considered

### Option A — Offscreen video target, window as preview
Draw the scene into HDR buffers of the video's size, compose into an RGBA8 framebuffer of the same size, read the frame there, then show the same scene scaled in the window with the HUD on top. Independent of screen, window manager and overlap. Costs one more target (33 MB at 4K) and one more pass, and scene size and window size must be told apart in the front end.

### Option B — Make the window as large as the video
Create a 3840x2160 borderless window and keep the rest. Few changes. Fails on any screen smaller than the video, depends on the desktop honouring the size, leaves covered pixels undefined, and controls stay in the picture or have to be hidden.

### Option C — Draw at window size and let `ffmpeg` enlarge
One filter in the command. The file is 3840x2160 but holds no more detail than today, which is not what was asked.

### Option D — Render tiles and stitch
Allows any size within small buffers. Bloom crosses tile borders and every pass would need tile offsets. Pointless: 4K buffers fit easily in GPU memory.

## Decision
Chosen: Option A.

Reasoning: it is the only option that gives real detail at 4K on any screen, and it also fixes the undefined pixels of plain `--record`.

**Sizes in `main.cpp`**
- `sceneW`/`sceneH`: size of the scene, bloom (half) and video buffers. When recording: `--size`, else 1560x920. Otherwise the window size, as today.
- `winW`/`winH`: the real window size. Always follows `ConfigureNotify`, also while recording. The 320x240 minimum applies only when not recording; while recording the minimum is 1x1, because a wide video gives a very low window.
- `uiW`/`uiH`: size of the HUD image. Equal to the window, except in plain `--record`, where the HUD is part of the video and stays 1560x920.
- Mouse positions are converted once, where events arrive: `x * uiW / winW`, `y * uiH / winH`. Hit tests, dragging and unprojection use the converted position with `uiW`/`uiH`. In interactive use the factors are 1.
- With `--size`, the app asks for a window with the video's proportions, fitted inside 1560x920. If the desktop gives another size, the preview is stretched to it and clicks still map correctly; the video is unaffected.
- The projection matrix uses the aspect of `sceneW`/`sceneH`. Scene buffers are rebuilt only when the scene size changes, the HUD texture only when the HUD size changes.
- `displayScale = sceneH / 920` when recording with `--size`, else 1. Particle size is multiplied by it after clamping (`uniform float uDisplayScale = 1.0;`, so Windows is unchanged), `uViewport` is divided by it, and the bloom steps are multiplied by it. Particles, lines and glow then keep the proportions of the default window. This matches the Retina rule in `mac-retina-rendering.md`, with the same accepted cost: bloom samples lie further apart, so glow around thin highlights may look slightly grainy. Below 920 pixels high the match ends: OpenGL draws points no smaller than 1 px, so particles look relatively larger.

**Frame order**: scene → bloom → final passes. The final passes are one local function, `present(framebuffer, width, height, withHud)`: bind, set the viewport, compose with blending off (alpha 1), then draw the HUD over it with blending if asked.
- Not recording: `present(0, winW, winH, true)`, the same calls as today.
- Recording: `present(videoFbo, sceneW, sceneH, !sized)`, read the frame, then `present(0, winW, winH, true)` for the preview. The controls are in the video only without `--size`, as today.

Composing twice instead of copying the video target needs no copy shader (the HUD shader flips rows, so it cannot copy a framebuffer) and costs one full-screen pass at window size. The HUD image is prepared before either call.

**`VideoRecorder`** (`include/video_recorder.hpp`, Linux, no OpenGL)
- `parseVideoSize("WxH")`: whole string must match; both even, 320–4096.
- `start`: opens a pipe with `O_CLOEXEC`; runs a one-frame NVENC trial at the real size with `posix_spawnp`; picks `h264_nvenc -preset p4` or `libx264 -preset fast -crf 18`; starts `ffmpeg` with an argument list, no shell, path prefixed with `file:`. SIGPIPE is reset to default in the child. If `ffmpeg` is not found, `start` fails with that reason. The recording `ffmpeg` runs with `-loglevel error`, so its own message reaches the terminal; the trial's output is discarded, because failing there is normal without an NVIDIA GPU.
- Bit rate for NVENC: 20 Mbit/s at 1560x920, growing with the pixel count to the power 0.75, never below 20 (about 75 Mbit/s at 4K).
- `writeFrame`: loops over partial writes and `EINTR`; an error marks the recording failed.
- `finish`: closes the pipe, waits for `ffmpeg`, and returns `false` if writing failed or the exit status is not 0. The destructor calls it.
- An unwritable path is only noticed by `ffmpeg` after it starts, so the first or second `writeFrame` fails and the app stops there.

**Failure path** (SM-01): bad `--size`, `--size` or `--record` without a value, `--size` without `--record`, no display with `--record`, or a failed `start` → message and exit 1, before the simulation starts. A failed `writeFrame` leaves the loop. After the usual clean-up the app returns 1 if `finish(error)` failed, printing the reason and naming the file, which may be incomplete. "Saved" is printed only on success, with size and frame count.

`-vf vflip` stays. Colour stays as in current recordings.

Trade-offs accepted: no sound; one more pass and an 8-bit target while recording; recording at 4K runs slower than real time on slow GPUs; portrait sizes give a small preview whose controls may not all fit.

## Verification
- `make test` (new `tests/test_recorder.cpp`): size parsing (valid, odd, zero, huge, trailing text, missing part); a 10-frame recording to a name with a quote, spaces and `$(…)`, read back with `ffprobe`; frame orientation (first row of the buffer ends at the bottom); missing `ffmpeg` (PATH pointing to an empty folder); the test program ignores SIGPIPE as IF-14 requires; a fake `ffmpeg` that dies; an unwritable folder. The real recordings are skipped with a message when `ffmpeg` is not installed.
- By hand on the RTX 5070: 3840x2160 clip has the right size and frame count and shows no controls; a frame scaled to 920 high looks like the default recording; plain `--record` looks as before; a recording with the window forced to another size, checking preview and clicks; exit codes; interactive use, clicks and frame rate unchanged.

## Review — 2026-12-26
Verdict: needs-revision
Reasoning check: facts match the code; one check compared by width instead of height.
Option diversity: four distinct options.
Modularity & decoupling: the recorder has no OpenGL; the uniform has a default.
Dependency impact: Windows and macOS unaffected; `Makefile`, `--help` and README were missing from the list.
Architecture conformance: resizes were ignored while recording, against IF-10.
Issues found: blocking: preview and clicks go wrong when the desktop imposes a window size. Ten advisories.
Suggested changes: follow the real window size, convert mouse positions, and the advisories. All applied above.

### Second pass — 2026-12-26
Verdict: reviewed
The blocking finding is resolved and no new one was found. Implementation notes followed: HUD minimum of 64 px, HUD texture reset kept with the HUD resize, drag positions converted too. The preview may shimmer slightly; the video is unaffected.

## Decision log
- 2026-12-26: new doc
- 2026-12-26: reviewed — sent back for revision (window resizes while recording); revised, Option A kept
- 2026-12-26: reviewed — approved
- 2026-12-26: implemented. Checked on the RTX 5070: a 20 s 3840x2160 clip of world 2 has 1,200 frames, no controls, and took 59 s; the default recording matches the previous version; with the window forced to 1200x900 the preview fills it and a click on HIDE UI lands, with and without `--size`; 600 interactive frames take 4.7 s before and after
