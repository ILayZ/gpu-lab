#!/usr/bin/env python3
"""Build a tiny headless Vulkan bundle on CPU; execute on compatible user-space only.

No provider API, network access, package installs, display, Steam, or rentals.
The controller must pin the manifest digest from the trusted CPU artifact and
independently enforce its approved quote, exact GPU UUID, budget and deletion.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import stat
import subprocess
import tempfile
import time

from run import HERE, clean_env, run_step, validate_vulkan

FILES = ("vk_probe", "triangle.vert.spv", "triangle.frag.spv")
LIMIT = 2 * 1024 * 1024


def digest(data):
    return hashlib.sha256(data).hexdigest()


def regular_bytes(path, limit):
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_size > limit or st.st_size <= 0:
        raise ValueError(f"{path.name}: not a small regular file")
    data = path.read_bytes()
    if len(data) != st.st_size:
        raise ValueError(f"{path.name}: size changed")
    return data


def abi():
    # Build and execution must use the same userspace distribution and architecture.
    release = platform.freedesktop_os_release()
    return {"machine": platform.machine(), "distribution": release["ID"],
            "release": release["VERSION_ID"], "libc": list(platform.libc_ver())}


def local_env():
    return {k: v for k, v in clean_env(dict(os.environ)).items()
            if k not in ("DISPLAY", "XAUTHORITY")}


def build(dest):
    dest.mkdir(parents=True, exist_ok=False)
    env = local_env()
    stages = {}
    run_step(["cc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
              str(HERE/"vk_probe.c"), "-o", str(dest/"vk_probe"), "-lvulkan"],
             dest, env, stages, "compile")
    for shader in ("triangle.vert", "triangle.frag"):
        run_step(["glslangValidator", "-V", str(HERE/shader),
                  "-o", str(dest/(shader+".spv"))], dest, env, stages, "compile_"+shader)
    files = {}
    for name in FILES:
        data = regular_bytes(dest/name, LIMIT)
        files[name] = {"bytes": len(data), "sha256": digest(data)}
    if sum(f["bytes"] for f in files.values()) > LIMIT:
        raise ValueError("bundle exceeds 2 MiB limit")
    manifest = json.dumps({"schema": 1, "abi": abi(), "files": files},
                          sort_keys=True, indent=2).encode()+b"\n"
    (dest/"manifest.json").write_bytes(manifest)
    return digest(manifest)


def checked_copy(bundle, pin, dest):
    if not re.fullmatch(r"[a-f0-9]{64}", pin):
        raise ValueError("expected SHA-256 manifest digest")
    raw = regular_bytes(bundle/"manifest.json", 16384)
    if digest(raw) != pin:
        raise ValueError("manifest digest mismatch")
    manifest = json.loads(raw)
    if not isinstance(manifest, dict) or set(manifest) != {"schema", "abi", "files"}:
        raise ValueError("unexpected manifest structure")
    if manifest["schema"] != 1 or manifest["abi"] != abi():
        raise ValueError("incompatible build/execution ABI")
    entries = manifest["files"]
    if not isinstance(entries, dict) or set(entries) != set(FILES):
        raise ValueError("unexpected file list")
    total = 0
    for name in FILES:
        expected = entries[name]
        data = regular_bytes(bundle/name, LIMIT-total)
        if expected != {"bytes":len(data), "sha256":digest(data)}:
            raise ValueError(f"{name}: bundle digest mismatch")
        total += len(data)
        # Execute a freshly copied verified file, not a mutable mounted object.
        path = dest/name
        path.write_bytes(data)
        path.chmod(0o700 if name == "vk_probe" else 0o600)
    return total


def execute(bundle, pin, out, *, software=False, gpu_uuid=None):
    if software and gpu_uuid:
        raise ValueError("CPU diagnostic cannot claim a GPU UUID")
    if not software and (not gpu_uuid or not re.fullmatch(r"[a-f0-9]{32}", gpu_uuid)
                         or gpu_uuid == "0"*32):
        raise ValueError("hardware mode requires the controller's expected Vulkan GPU UUID")
    out.mkdir(parents=True, exist_ok=False)
    vk = {"status": "blocked", "events": []}
    report = {"schema": 2, "mode": "software_ci" if software else "hardware",
              "status": "blocked", "hardware_verified": False, "vulkan": vk,
              "window": {"status":"skipped", "hardware_verified":False, "events":[]},
              "prepared_manifest_sha256": pin}
    started = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="graphics-prepared-") as tmp:
            tmp = Path(tmp)
            vk["stage"] = "bundle_preflight"
            report["prepared_bytes"] = checked_copy(bundle, pin, tmp)
            if not software:
                vk["stage"] = "device_preflight"
                def char(p):
                    try:
                        return stat.S_ISCHR(p.stat().st_mode)
                    except OSError:
                        return False
                nodes = [p for p in Path("/dev").glob("nvidia*")
                         if re.fullmatch(r"nvidia[0-9]+", p.name) and char(p)]
                vk["device_nodes"] = {"control": char(Path("/dev/nvidiactl")), "gpu_count":len(nodes)}
                if not vk["device_nodes"]["control"] or len(nodes) != 1:
                    raise ValueError("exactly one NVIDIA GPU character device required")
            run_step([str(tmp/"vk_probe"), report["mode"], str(tmp/"triangle.vert.spv"),
                      str(tmp/"triangle.frag.spv")], out, local_env(), vk, "native_vulkan", native=True)
            vk["stage"] = "validate"
            data = validate_vulkan(vk["events"], report["mode"], out)
            if not software and data["device_uuid"] != gpu_uuid:
                raise ValueError("rendered GPU UUID differs from controller's expected UUID")
            vk.update(data, status="complete")
            report.update(status="complete", hardware_verified=data["hardware_verified"])
    except (OSError, ValueError, RuntimeError, KeyError, subprocess.TimeoutExpired) as exc:
        vk["error"] = str(exc)[:2048]
    report["wall_ms"] = (time.monotonic()-started)*1000
    (out/"report.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(json.dumps(report, allow_nan=False))
    return 0 if report["status"] == "complete" else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    b = subs.add_parser("build")
    b.add_argument("--out", type=Path, required=True)
    r = subs.add_parser("run")
    r.add_argument("--bundle", type=Path, required=True)
    r.add_argument("--manifest-sha256", required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--software-ci", action="store_true")
    r.add_argument("--gpu-uuid", help="expected Vulkan UUID, 32 lowercase hex digits")
    args = parser.parse_args()
    if args.action == "build":
        print(build(args.out.resolve()))
        return 0
    return execute(args.bundle.resolve(), args.manifest_sha256, args.out.resolve(),
                   software=args.software_ci, gpu_uuid=args.gpu_uuid)


if __name__ == "__main__":
    raise SystemExit(main())
