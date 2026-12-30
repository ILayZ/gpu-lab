# Original synthetic graphics smoke (Game Pilot GP-42 adjacent, #102)

Free development/CI only; no provider secrets, remote service, game, game
files, Steam account, licensed assets, or paid deployment. This isolated
experiment is independent of the Madrona and ALoMa controller and does not
activate or modify any rental workflow. Requested in
[game-pilot #102](https://github.com/ILayZ/game-pilot/issues/102).

## What it tests

* Vulkan: enumerate one unambiguously matched NVIDIA discrete physical GPU
  (in software CI: one CPU implementation), find a graphics-capable queue,
  create a device and submit an empty operation, wait for the fence. This
  is **not a Vulkan rendered frame or DirectX/Proton compatibility test**.
* OpenGL/GLX: create one small X11 window on the dedicated display and a
  direct NVIDIA context whose renderer identifies that Vulkan device in
  hardware mode. Reject CPU/indirect or mismatching renderers. Paint a
  synthetic original colored triangle; capture only that process's window
  via XGetImage and verify expected center/corner pixels. No screen-wide
  capture. No real game data, FNAF lookalike or third-party assets.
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
runner. Its installed dependencies are permitted solely inside that CI
runner, not on a rented host. Local equivalent if dependencies already
available: C compiler and X11/OpenGL/Vulkan development files,
Mesa software Vulkan/GLX, Xvfb and xauth. No external Python dependencies.

```sh
cd experiments/graphics_smoke
python3 -m unittest -v test_smoke
xvfb-run -a python3 run.py --software-ci --isolated-display --out /tmp/graphics-cpu
```

The CPU diagnostic should produce status complete and
hardware_verified=false. Default hardware mode on that CPU display must
fail closed. Each invocation requires a new output directory; artifacts
before.ppm, after.ppm and report.json are local and bounded.

## Future read-only GPU rehearsal, NOT authorization

Only after a **separate owner-approved quote and reviewed live runner**:
choose a single Lium GPU with provider graphics support; prepare the
dependencies in a pinned user-space image before rental. A provider may
offer no working X11/GLX even when CUDA works. No secrets/Steam login or
new storage on an untrusted host. Use an existing isolated, local X11
display; the probe does not set one up, elevate privileges, change
permissions, load kernel modules, modify a host driver, expose any port,
or create /dev devices. Confirm graphics support and display provision
with provider before choosing the offer. If missing, stop and collect
blocked report instead of attempting to circumvent the container.

```sh
python3 experiments/graphics_smoke/run.py --isolated-display --out /tmp/graphics-gpu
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
