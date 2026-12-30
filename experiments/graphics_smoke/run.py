#!/usr/bin/env python3
"""Synthetic graphics smoke on an already-authorized isolated Linux display.

No network, provider API, rental, host configuration, or desktop-wide input.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import stat
import statistics
import subprocess
import sys
import tempfile
import time

SIZE = 64
SAMPLES = 12
HERE = Path(__file__).resolve().parent
PPM_HEADER = b"P6\n64 64\n255\n"
PPM_SIZE = len(PPM_HEADER) + SIZE * SIZE * 3


def verify_ppm(path: Path, *, green: bool) -> dict:
    if not stat.S_ISREG(path.lstat().st_mode) or path.stat().st_size != PPM_SIZE:
        raise ValueError(f"{path.name}: not fixed-size regular PPM")
    data = path.read_bytes()
    if not data.startswith(PPM_HEADER):
        raise ValueError(f"{path.name}: wrong PPM header")
    off = len(PPM_HEADER) + (SIZE // 2 * SIZE + SIZE // 2) * 3
    r, g, b = data[off:off+3]
    if green:
        ok = g >= 180 and r <= 90 and b <= 110
    else:
        ok = r >= 180 and g <= 90 and b <= 90
    corner = len(PPM_HEADER) + (SIZE + 1) * 3
    if not ok or max(data[corner:corner+3]) > 20:
        raise ValueError(f"{path.name}: unexpected scene pixels")
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "center_rgb": [r, g, b]}


def validate_native(doc: dict, mode: str, out: Path) -> dict:
    if not isinstance(doc, dict):
        raise ValueError("native report must be an object")
    expected_hw = mode == "hardware"
    if doc.get("mode") != mode or doc.get("hardware_verified") is not expected_hw:
        raise ValueError("native mode does not match request")
    if doc.get("vulkan_graphics_queue_submitted") is not True:
        raise ValueError("Vulkan graphics queue was not validated")
    for key in ("vulkan_device", "gl_vendor", "gl_renderer", "gl_version"):
        if not isinstance(doc.get(key), str) or not doc[key] or len(doc[key]) > 1024:
            raise ValueError(f"missing renderer identity: {key}")
    sw = re.compile(r"llvmpipe|lavapipe|softpipe|swiftshader|software", re.I)
    if expected_hw:
        if (doc.get("vulkan_vendor_id") != 0x10DE
                or doc.get("vulkan_device_type") != 2
                or doc.get("gl_direct") is not True
                or "NVIDIA" not in doc["gl_vendor"]
                or doc["vulkan_device"] not in doc["gl_renderer"]
                or sw.search(doc["vulkan_device"]) or sw.search(doc["gl_renderer"])):
            raise ValueError("not a matched hardware NVIDIA graphics device")
    else:
        if doc.get("vulkan_device_type") != 4 or not sw.search(doc["gl_renderer"]) or not sw.search(doc["vulkan_device"]):
            raise ValueError("software CI must use CPU Vulkan/OpenGL renderers")
    values = doc.get("input_to_capture_ms")
    if (not isinstance(values, list) or len(values) != SAMPLES or any(
            type(x) not in (int, float) or not math.isfinite(x) or x < 0 for x in values)):
        raise ValueError("invalid input-to-window capture latency samples")
    before = verify_ppm(out / "before.ppm", green=False)
    after = verify_ppm(out / "after.ppm", green=True)
    if before["sha256"] == after["sha256"]:
        raise ValueError("original scene pixels did not change")
    doc = dict(doc)
    doc.update(
        sample_count=len(values),
        input_to_capture_p50_ms=statistics.median(values),
        input_to_capture_p95_ms=sorted(values)[math.ceil(.95 * len(values))-1],
        artifacts={"before.ppm": before, "after.ppm": after},
    )
    return doc


def clean_env(env: dict[str, str]) -> dict[str, str]:
    # Only ordinary compiler/runtime/display configuration, never provider creds.
    # Do not let Vulkan/GL override knobs fake the requested hardware renderer.
    allow = ("PATH", "HOME", "LANG", "LC_ALL", "DISPLAY", "XAUTHORITY",
             "XDG_RUNTIME_DIR", "TMPDIR", "LD_LIBRARY_PATH")
    return {k: env[k] for k in allow if k in env}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path, help="new directory for bounded artifacts")
    p.add_argument("--isolated-display", action="store_true", required=True,
                   help="confirm DISPLAY is a dedicated test X server")
    p.add_argument("--software-ci", action="store_true",
                   help="explicit CPU diagnostic; never hardware verification")
    args = p.parse_args(argv)
    mode = "software_ci" if args.software_ci else "hardware"
    out = args.out.resolve()
    # Do not overwrite any previously collected results.
    out.mkdir(parents=True, exist_ok=False)
    report = {"schema": 1, "mode": mode, "status": "blocked",
              "hardware_verified": False}
    started = time.monotonic()
    stage = "display_preflight"
    env = clean_env(dict(os.environ))
    try:
        # X11 Unix sockets only; no remotely forwarded desktop or discovery.
        if not re.fullmatch(r":[0-9]+(?:\.[0-9]+)?", env.get("DISPLAY", "")):
            raise ValueError("local isolated DISPLAY required (e.g. :99); do not change host to create one")
        if not args.software_ci:
            stage = "device_preflight"
            def is_char(path: Path) -> bool:
                try:
                    return stat.S_ISCHR(path.stat().st_mode)
                except OSError:
                    return False
            gpu_nodes = [p for p in Path("/dev").glob("nvidia*")
                         if re.fullmatch(r"nvidia[0-9]+", p.name) and is_char(p)]
            if not is_char(Path("/dev/nvidiactl")) or not gpu_nodes:
                raise ValueError("NVIDIA character devices not present; no host configuration attempted")
        stage = "compile"
        with tempfile.TemporaryDirectory(prefix="graphics-smoke-") as tmp:
            binary = Path(tmp) / "probe"
            built = subprocess.run(
                ["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                 str(HERE / "probe.c"), "-o", str(binary),
                 "-lX11", "-lGL", "-lvulkan"],
                cwd=tmp, env=env, capture_output=True, timeout=30, check=False)
            if built.returncode:
                raise RuntimeError("compile failure: " + built.stderr.decode(errors="replace")[-2000:])
            stage = "native_probe"
            # Software mode forces software GL and allows Vulkan CPU only.
            if args.software_ci:
                env["LIBGL_ALWAYS_SOFTWARE"] = "1"
            process = subprocess.run(
                [str(binary)] + (["--software-ci"] if args.software_ci else []),
                cwd=out, env=env, capture_output=True, timeout=30, check=False)
            if process.returncode:
                raise RuntimeError("native probe failed: " + process.stderr.decode(errors="replace")[-2000:])
            stage = "validate"
            data = validate_native(json.loads(process.stdout), mode, out)
            report = dict(data, schema=1, status="complete")
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        report.update(stage=stage, error=str(exc)[:2048])
    report["wall_ms"] = (time.monotonic()-started)*1000
    (out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, allow_nan=False))
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
