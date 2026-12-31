#!/usr/bin/env python3
"""Synthetic graphics smoke headless, optionally on an authorized isolated Linux display.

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


SW = re.compile(r"llvmpipe|lavapipe|softpipe|swiftshader|software", re.I)


def events_from(data: bytes) -> list[dict]:
    events = []
    for line in data.splitlines():
        try:
            event = json.loads(line)
            if isinstance(event, dict) and isinstance(event.get("event"), str):
                events.append(event)
        except (ValueError, UnicodeError):
            # A timeout may leave a partial final line. Keep completed stages.
            continue
    return events


def exact_events(events, names):
    if [x.get("event") for x in events] != names:
        raise ValueError("incomplete or unexpected native stage sequence")
    return {x["event"]: x for x in events}


def positive_int(x):
    return type(x) is int and x > 0


def validate_vulkan(events: list, mode: str, out: Path) -> dict:
    by = exact_events(events, ["instance","enumeration","device","queue","resources",
                              "pipeline","draw_submitted","pixels_verified"])
    doc = by["device"]
    name = doc.get("vulkan_device")
    if not isinstance(name, str) or not name or len(name)>1024:
        raise ValueError("invalid Vulkan device name")
    expected_hw = mode == "hardware"
    if expected_hw:
        if doc.get("vulkan_vendor_id") != 0x10DE or doc.get("vulkan_device_type") != 2 or SW.search(name):
            raise ValueError("Vulkan did not use an NVIDIA discrete GPU")
    elif doc.get("vulkan_device_type") != 4 or not SW.search(name):
        raise ValueError("CPU Vulkan diagnostic did not use recognized software")
    en = by["enumeration"]
    devices = en.get("devices")
    if not isinstance(devices, list) or not 1 <= len(devices) <= 64:
        raise ValueError("missing Vulkan device inventory")
    def valid_uuid(value):
        return isinstance(value, str) and bool(re.fullmatch(r"[0-9a-f]{32}", value)) and value != "0"*32
    eligible = []
    for item in devices:
        if (not isinstance(item, dict) or not isinstance(item.get("name"), str)
                or not item["name"] or len(item["name"]) > 1024
                or type(item.get("vendor_id")) is not int or not 0 <= item["vendor_id"] <= 0xffffffff
                or type(item.get("device_type")) is not int or not 0 <= item["device_type"] <= 4
                or (item.get("device_uuid") is not None and not valid_uuid(item["device_uuid"]))):
            raise ValueError("invalid Vulkan device inventory")
        software = bool(SW.search(item["name"]))
        matches = (item["device_type"] == 2 and item["vendor_id"] == 0x10DE and not software
                   if expected_hw else item["device_type"] == 4 and software)
        if item.get("eligible") is not matches:
            raise ValueError("inconsistent Vulkan device eligibility")
        if matches:
            if not valid_uuid(item.get("device_uuid")):
                raise ValueError("eligible Vulkan device has no stable UUID")
            eligible.append(item)
    identities = {item["device_uuid"] for item in eligible}
    if (len(identities) != 1 or type(en.get("matched")) is not int or en["matched"] != 1
            or type(en.get("missing_uuid")) is not int or en["missing_uuid"] != 0
            or not valid_uuid(doc.get("device_uuid")) or doc["device_uuid"] not in identities
            or not any(item["name"] == name and item["vendor_id"] == doc.get("vulkan_vendor_id")
                       and item["device_type"] == doc.get("vulkan_device_type")
                       and item["device_uuid"] == doc.get("device_uuid") for item in eligible)
            or not positive_int(doc.get("driver_version_raw")) or not positive_int(doc.get("api_version_raw"))):
        raise ValueError("ambiguous device or missing driver/API receipt")
    queue = by["queue"]
    if type(queue.get("family")) is not int or queue["family"] < 0 or not positive_int(queue.get("flags")) or not queue["flags"] & 1:
        raise ValueError("graphics queue not validated")
    if by["resources"].get("width") != SIZE or by["resources"].get("height") != SIZE:
        raise ValueError("wrong offscreen dimensions")
    if by["draw_submitted"].get("vertices") != 3 or by["draw_submitted"].get("fence_complete") is not True:
        raise ValueError("triangle GPU submission did not finish")
    artifact = verify_ppm(out/"vulkan.ppm", green=False)
    return dict(doc, hardware_verified=expected_hw, vulkan_triangle_verified=True,
                artifact=artifact, queue_family=queue["family"])


def validate_window(events: list, mode: str, vk_name: str, out: Path) -> dict:
    by = exact_events(events, ["display","renderer","baseline_capture","capture_verified"])
    doc = by["renderer"]
    for key in ("gl_vendor", "gl_renderer", "gl_version"):
        if not isinstance(doc.get(key), str) or not doc[key] or len(doc[key])>1024:
            raise ValueError(f"missing renderer identity: {key}")
    is_sw = bool(SW.search(doc["gl_renderer"]))
    matched_hw = (mode=="hardware" and doc.get("gl_direct") is True
                  and "NVIDIA" in doc["gl_vendor"] and vk_name in doc["gl_renderer"]
                  and not is_sw)
    if (doc.get("gl_hardware_verified") is not matched_hw or doc.get("gl_software") is not is_sw
            or not (is_sw or matched_hw)):
        raise ValueError("unknown or mismatched X11 renderer")
    values = by["capture_verified"].get("input_to_capture_ms")
    if (not isinstance(values, list) or len(values) != SAMPLES or any(
            type(x) not in (int,float) or not math.isfinite(x) or x < 0 for x in values)):
        raise ValueError("invalid input-to-window capture latency samples")
    before = verify_ppm(out/"before.ppm", green=False)
    after = verify_ppm(out/"after.ppm", green=True)
    if before["sha256"] == after["sha256"]:
        raise ValueError("original scene pixels did not change")
    return dict(doc, status="complete", renderer_mode="hardware" if matched_hw else "software",
                window_hardware_verified=matched_hw, sample_count=len(values),
                input_to_capture_ms=values, input_to_capture_p50_ms=statistics.median(values),
                input_to_capture_p95_ms=sorted(values)[math.ceil(.95*len(values))-1],
                artifacts={"before.ppm":before,"after.ppm":after})


def clean_env(env: dict[str, str]) -> dict[str, str]:
    allow = ("PATH", "HOME", "LANG", "LC_ALL", "DISPLAY", "XAUTHORITY",
             "XDG_RUNTIME_DIR", "TMPDIR", "LD_LIBRARY_PATH")
    return {k: env[k] for k in allow if k in env}


def run_step(command, cwd, env, receipt, stage, *, native=False):
    receipt["stage"] = stage
    try:
        process = subprocess.run(command, cwd=cwd, env=env, capture_output=True,
                                 timeout=30, check=False)
    except subprocess.TimeoutExpired as exc:
        if native:
            receipt["events"] = events_from(exc.stdout or b"")
        raise
    if native:
        receipt["events"] = events_from(process.stdout)
    if process.returncode:
        raise RuntimeError(f"{stage} failed ({process.returncode}): "+
                           process.stderr.decode(errors="replace")[-2000:])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",required=True,type=Path,help="new bounded artifact directory")
    p.add_argument("--isolated-display",action="store_true",help="opt in to X11 check on dedicated local display")
    p.add_argument("--software-ci",action="store_true",help="explicit CPU diagnostic; never hardware verification")
    args = p.parse_args(argv)
    mode = "software_ci" if args.software_ci else "hardware"
    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    vk = {"status":"blocked","events":[]}
    window = {"status":"not_run" if args.isolated_display else "skipped",
              "hardware_verified":False,"events":[]}
    report = {"schema":2, "mode":mode,"status":"blocked","hardware_verified":False,
              "vulkan":vk,"window":window}
    env = clean_env(dict(os.environ))
    started = time.monotonic()
    headless_env = {k:v for k,v in env.items() if k not in ("DISPLAY","XAUTHORITY")}
    exceptions = (OSError,ValueError,RuntimeError,subprocess.TimeoutExpired)
    with tempfile.TemporaryDirectory(prefix="graphics-smoke-") as tmp:
        tmp = Path(tmp)
        try:
            vk["stage"]="device_preflight"
            if not args.software_ci:
                def is_char(path):
                    try: return stat.S_ISCHR(path.stat().st_mode)
                    except OSError: return False
                nodes=[p for p in Path("/dev").glob("nvidia*") if re.fullmatch(r"nvidia[0-9]+",p.name) and is_char(p)]
                vk["device_nodes"] = {"control":is_char(Path("/dev/nvidiactl")), "gpu_count":len(nodes)}
                if not vk["device_nodes"]["control"] or not nodes:
                    raise ValueError("NVIDIA character devices not present; no host configuration attempted")
            binary=tmp/"vk_probe"
            run_step(["cc","-std=c11","-O2","-Wall","-Wextra","-Werror",
                      str(HERE/"vk_probe.c"),"-o",str(binary),"-lvulkan"],tmp,headless_env,vk,"compile")
            for shader in ("triangle.vert","triangle.frag"):
                run_step(["glslangValidator","-V",str(HERE/shader),"-o",str(tmp/(shader+".spv"))],
                         tmp,headless_env,vk,"compile_"+shader)
            run_step([str(binary),mode,str(tmp/"triangle.vert.spv"),str(tmp/"triangle.frag.spv")],
                     out,headless_env,vk,"native_vulkan",native=True)
            vk["stage"]="validate"
            data=validate_vulkan(vk["events"],mode,out)
            vk.update(data,status="complete")
            report.update(status="complete", hardware_verified=data["hardware_verified"])
        except exceptions as exc:
            vk["error"]=str(exc)[:2048]
        # Always preserve the completed headless result; optional X11 cannot erase it.
        if args.isolated_display and vk["status"]=="complete":
            window["status"]="blocked"
            try:
                window["stage"]="display_preflight"
                if not re.fullmatch(r":[0-9]+(?:\.[0-9]+)?",env.get("DISPLAY","")):
                    raise ValueError("local isolated DISPLAY required; no host changes")
                if args.software_ci: env["LIBGL_ALWAYS_SOFTWARE"]="1"
                binary=tmp/"window_probe"
                run_step(["cc","-std=c11","-O2","-Wall","-Wextra","-Werror",
                          str(HERE/"probe.c"),"-o",str(binary),"-lX11","-lGL"],tmp,env,window,"compile")
                run_step([str(binary),vk["vulkan_device"]],out,env,window,"native_window",native=True)
                window["stage"]="validate"
                data=validate_window(window["events"],mode,vk["vulkan_device"],out)
                window.update(data,hardware_verified=data["window_hardware_verified"])
            except exceptions as exc:
                window["error"]=str(exc)[:2048]
                report["status"]="partial"
    report["wall_ms"]=(time.monotonic()-started)*1000
    (out/"report.json").write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(json.dumps(report,allow_nan=False))
    return 0 if report["status"]=="complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
