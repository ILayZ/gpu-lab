# Original synthetic graphics smoke (Game Pilot GP-42 adjacent, #102)

Free development/CI only; no provider secrets, remote service, game, game
files, Steam account, licensed assets, or paid deployment. This isolated
experiment is independent of the Madrona and ALoMa controller and does not
activate or modify any rental workflow. Requested in
[game-pilot #102](https://github.com/ILayZ/game-pilot/issues/102).

## What it tests

* Headless Vulkan: enumerate one unambiguously matched NVIDIA discrete GPU
  (in software CI: one CPU implementation) by nonzero Vulkan 1.1 device UUID,
  not ICD enumeration row count. Duplicate rows for the same UUID are
  allowed; distinct eligible UUIDs or missing eligible UUIDs fail closed.
  Every enumerated device records its name, type, vendor ID, UUID (or null),
  and mode eligibility, even when no device matches. Create a device and graphics
  queue, allocate a 64x64 offscreen color attachment and host-visible staging
  buffer, compile our original vertex/fragment shaders, render one triangle
  via vkCmdDraw, wait for the fence, copy the image and verify actual
  center/corner pixels. No X11, OpenGL, display or surface required.
* Optional OpenGL/GLX: only on explicit --isolated-display, create one
  small window on the dedicated display. A software renderer is separately
  identified and cannot qualify as an NVIDIA OpenGL result; an unknown or
  mismatched hardware renderer fails closed. Paint and verify the original
  colored triangle in this process's window only; no desktop capture.
* Input: XSendEvent targets **only the window owned by this process**;
  application receives that event, toggles the triangle color, renders and
  captures it again. No focus changes, global XTest/uinput or input to
  another process. This tests that controlled X11 event/capture path, not
  global input into a game. Twelve local input-to-validated-capture samples
  are recorded. The PPM files demonstrate the two verified colors.
* Report explicitly distinguishes CPU diagnostic and hardware verification.
  CPU CI does not establish NVIDIA, container-host graphics compatibility,
  performance in a commercial game, remote streaming, OS-wide controls, or
  permission to automate a game. The 64x64 timing is neither network RTT
  nor a full game/VLM latency benchmark.

## Reproduce the free test (Ubuntu 24.04 CI)

The GitHub workflow runs only this experiment on a hosted ephemeral CPU
runner. A separate native CI check uses two private copies of the Mesa ICD
manifest and verifies one unique CPU UUID, plus diagnostics for rejected
hardware mode. Its installed dependencies are permitted solely inside that CI
runner, not on a rented host. Local equivalent if dependencies already
available: C compiler and X11/OpenGL/Vulkan 1.1+ development files,
Mesa software Vulkan/GLX, glslang-tools, Xvfb and xauth. No external Python dependencies.

```sh
cd experiments/graphics_smoke
python3 -m unittest -v test_smoke
env -u DISPLAY -u XAUTHORITY python3 run.py --software-ci --out /tmp/graphics-headless
xvfb-run -a python3 run.py --software-ci --isolated-display --out /tmp/graphics-cpu
```

The headless and X11 CPU diagnostic should produce status complete and
hardware_verified=false. Default hardware mode on a CPU-only machine must
fail closed. The separate window status is skipped by default; if explicitly
requested but unavailable, the overall status is partial (exit 2), preserving
the successful Vulkan result. Reports retain completed native stages (device,
full enumeration inventory, raw driver/API versions, queue, resources, pipeline, submission, pixels,
display/renderer/capture) even if later stages fail or time out. The top-level
hardware_verified refers only to the independently validated Vulkan draw,
not OpenGL or game compatibility; window.hardware_verified is independent.
Each invocation requires a new output directory; vulkan.ppm, optional
before.ppm/after.ppm and report.json are local and bounded.

## Future read-only GPU rehearsal, NOT authorization

Only after a **separate owner-approved quote and reviewed live runner**:
choose a single Lium GPU with provider graphics support; prepare the
dependencies in a pinned user-space image before rental. A provider may
offer no working X11/GLX even when CUDA works. Headless Vulkan does not require
X11 libraries or display. No secrets/Steam login or new storage on an
untrusted host. For the optional window test only, use an existing isolated
local X11 display; the probe does not set one up, elevate privileges, change
permissions, load kernel modules, modify a host driver, expose any port,
or create /dev devices. Confirm graphics support with provider before
choosing the offer. If missing, stop rather than circumvent the container.

```sh
python3 experiments/graphics_smoke/run.py --out /tmp/graphics-gpu
# Optional, if a dedicated local display already exists:
python3 experiments/graphics_smoke/run.py --isolated-display --out /tmp/graphics-gpu-window
```

To adapt into GPU Lab later, reuse a reviewed single-rent controller with
exact ownership, TTL, bounded cost, SSH, stable allowlisted telemetry and
verified deletion. Do not copy credentials into the experiment environment.
A 15-minute window on a $0.20/hr node costs at most about $0.05 compute
*if that actual rate and duration are available*, before other charges.
Do not start based on this estimate or this PR. No new runner/keys/volumes
or live workflow in this change.

Steam Subscriber Agreement §4.C describes broad automation restrictions:
https://store.steampowered.com/agreement/?l=english . This synthetic
test requires no commercial game or Steam interaction. A future real-game
experiment would require independent publisher/platform authorization
and licensing, plus the owner's own approval. Never bypass DRM, session
or idle restrictions.
