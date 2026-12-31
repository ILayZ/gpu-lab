#!/usr/bin/env python3
"""Read-only, fail-closed GPU Lab compatibility evidence evaluator (not a runner)."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone, timedelta
from decimal import Decimal, InvalidOperation
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import sys
import time
import uuid

HERE = Path(__file__).resolve().parent
LIMIT = 1024 * 1024
MISSING = object()


def decode_json(raw):
    size = len(raw.encode("utf-8")) if isinstance(raw, str) else len(raw)
    if size > LIMIT:
        raise ValueError("JSON too large")
    def unique(pairs):
        obj = {}
        for k, v in pairs:
            if k in obj:
                raise ValueError("duplicate key")
            obj[k] = v
        return obj
    def nonfinite(_):
        raise ValueError("nonfinite JSON")
    return json.loads(raw, object_pairs_hook=unique, parse_constant=nonfinite)


def load_json(path: Path):
    with path.open("rb") as f:
        return decode_json(f.read(LIMIT + 1))


def get(obj, *path):
    for key in path:
        if not isinstance(obj, dict) or key not in obj:
            return MISSING
        obj = obj[key]
    return obj


def known(value):
    return value is not MISSING and value is not None and value != ""


def integer(value):
    return type(value) is int and value >= 0


def version(value, parts=3):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]+(?:\.[0-9]+){1,2}", value):
        raise ValueError("invalid version")
    values = tuple(int(x) for x in value.split("."))
    if len(values) > parts or any(x > 10000 for x in values):
        raise ValueError("invalid version")
    return values + (0,) * (parts - len(values))


def money(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]+(?:\.[0-9]{1,6})?", value):
        raise ValueError("money must be decimal string")
    try:
        n = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError("invalid money") from exc
    if not n.is_finite() or n <= 0 or n > 1000:
        raise ValueError("invalid money")
    return n


def timepoint(value):
    if not isinstance(value, str):
        raise ValueError("timestamp absent")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError("timestamp must be timezone aware")
    return parsed.astimezone(timezone.utc)


def uuid_ok(value):
    try:
        return isinstance(value, str) and str(uuid.UUID(value)) == value
    except (ValueError, AttributeError):
        return False


def digest_ok(value):
    return isinstance(value, str) and re.fullmatch(r"sha256:[0-9a-f]{64}", value) is not None


def sha_ok(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{40}", value) is not None


def sha256(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def manifest_error(matrix):
    if not isinstance(matrix, dict) or type(matrix.get("schema_version")) is not int or matrix["schema_version"] != 1:
        return "unsupported matrix version"
    profiles = matrix.get("profiles")
    if not isinstance(profiles, dict) or not profiles:
        return "profiles absent"
    for row in profiles.values():
        if not isinstance(row, dict) or row.get("state") not in {"unknown", "historical_reference", "reviewed"}:
            return "invalid profile"
        if not isinstance(row.get("unresolved"), list) or not all(isinstance(x,str) for x in row["unresolved"]):
            return "unresolved list absent"
        if row["state"] == "unknown":
            continue
        if row.get("validator") != "madrona_v1":
            return "no reviewed workload-specific validator"
        rel, hw = row.get("release"), row.get("hardware")
        if not isinstance(rel, dict) or not isinstance(hw, dict):
            return "release / hardware absent"
        if not sha_ok(rel.get("code_sha")) or not digest_ok(rel.get("image_digest")) or not isinstance(rel.get("image"), str) or not rel["image"].endswith("@" + rel["image_digest"]):
            return "unpinned code/image"
        if not isinstance(rel.get("runtime"), dict) or not isinstance(rel.get("source_pins"), dict) or not isinstance(rel.get("source_git_blobs"), dict):
            return "runtime/source pins absent"
        if not all(sha_ok(x) for x in rel["source_pins"].values()) or not all(sha_ok(x) for x in rel["source_git_blobs"].values()):
            return "invalid source pin"
        if not isinstance(row.get("historical_evidence"), dict):
            return "evidence history absent"
        runtime=rel["runtime"]
        for key in ("python_major_minor","torch","torch_cuda","cuda_toolkit","nvcc","nvrtc_api","nvjitlink_api","toolkit_root","kernel_arch"):
            if not isinstance(runtime.get(key),str) or not runtime[key]:
                return "runtime value missing"
        for key in ("packages","python_pins"):
            value=runtime.get(key)
            if not isinstance(value,dict) or not value or not all(isinstance(k,str) and isinstance(v,str) and v for k,v in value.items()):
                return "dependency pins missing"
        for key in ("fast_flags","lto_flags","blocked_toolkit_prefixes"):
            if not isinstance(runtime.get(key),list) or not all(isinstance(x,str) for x in runtime[key]):
                return "runtime flags absent"
        if not integer(runtime.get("expected_nvrtc_tus")) or runtime["expected_nvrtc_tus"]<1:
            return "invalid TU count"
        for key in ("gpu_memory_mib_min","gpu_free_mib_min","host_ram_total_mib_min","host_ram_available_mib_min","free_disk_bytes_min","vcpus_min","network_mbps_min","count","ttl_seconds_max"):
            if not integer(hw.get(key)) or hw[key]<1:
                return "hardware minimum missing"
        for key in ("provider","vendor","model","architecture","os_id","os_version","sm","driver_min","driver_cuda_max_min","container_kind"):
            if not isinstance(hw.get(key),str) or not hw[key]:
                return "hardware value missing"
        for key in ("required_capabilities","required_devices","allowed_tiers"):
            if not isinstance(hw.get(key),list) or not hw[key] or not all(isinstance(x,str) and x for x in hw[key]):
                return "hardware lists missing"
        try:
            money(hw.get("whole_pod_rate_usd_max"))
            money(hw.get("total_usd_max"))
            version(hw["driver_min"])
            version(hw["driver_cuda_max_min"],2)
        except (ValueError,TypeError):
            return "invalid cost/driver bounds"
        if row["state"] == "reviewed":
            lock = rel.get("dependency_lock_sha256")
            if row["unresolved"] or rel.get("dependency_lock_status") != "complete" or not isinstance(lock, str) or not re.fullmatch(r"[0-9a-f]{64}", lock):
                return "reviewed profile needs complete lock and no unresolved requirements"
    return None


class Checks:
    def __init__(self):
        self.missing = []
        self.mismatch = []

    def require(self, name, actual, predicate):
        if not known(actual):
            self.missing.append(name)
        else:
            try:
                if not predicate(actual):
                    self.mismatch.append(name)
            except (ValueError, TypeError, KeyError, ArithmeticError, OverflowError):
                self.mismatch.append(name)

    def exact(self, name, actual, expected):
        self.require(name, actual, lambda v: type(v) is type(expected) and v == expected)

    def minimum(self, name, actual, expected):
        self.require(name, actual, lambda v: integer(v) and v >= expected)

    def maximum(self, name, actual, expected):
        self.require(name, actual, lambda v: integer(v) and 0 < v <= expected)

    def version_min(self, name, actual, expected, parts=3):
        self.require(name, actual, lambda v: version(v, parts) >= version(expected, parts))

    def superset(self, name, actual, expected):
        self.require(name, actual, lambda v: isinstance(v, list) and all(isinstance(s, str) for s in v) and set(expected) <= set(v))


def timestamp_check(check, ev, now, max_age=300):
    def fresh(v):
        age = (now - timepoint(v)).total_seconds()
        return 0 <= age <= max_age
    check.require("observed_at", get(ev, "observed_at"), fresh)


def runtime_check(check, rel, rt):
    required = rel["runtime"]
    for field in ("python_major_minor", "torch", "torch_cuda", "cuda_toolkit",
                  "nvcc", "nvrtc_api", "nvjitlink_api", "toolkit_root"):
        check.exact("runtime." + field, get(rt, field), required[field])
    toolkit = get(rt, "cuda_toolkit")
    if known(toolkit):
        check.require("runtime.workload_toolkit_not_blocked", toolkit,
                      lambda v: isinstance(v, str) and not any(
                          v == p or v.startswith(p+".") for p in required["blocked_toolkit_prefixes"]))
    for field in ("packages", "python_pins"):
        for package, expected in required[field].items():
            check.exact(f"runtime.{field}.{package}", get(rt, field, package), expected)


def identity_check(check, rel, ev):
    check.exact("release.code_sha", get(ev, "code_sha"), rel["code_sha"])
    check.exact("release.image_digest", get(ev, "image_digest"), rel["image_digest"])
    for key, value in rel["source_pins"].items():
        check.exact("release.source_pins." + key, get(ev, "source_pins", key), value)
    lock = rel.get("dependency_lock_sha256")
    if lock is not None:
        check.exact("release.dependency_lock_sha256", get(ev, "dependency_lock_sha256"), lock)


def raw_artifact(check, ev, name):
    text = get(ev, "artifacts", name, "text")
    hash_value = get(ev, "artifacts", name, "sha256")
    check.require("artifact."+name+".text", text, lambda v: isinstance(v, str) and 0 < len(v.encode("utf-8")) <= LIMIT)
    if not isinstance(text, str) or not text:
        return ""
    check.require("artifact."+name+".sha256", hash_value, lambda v: v == sha256(text))
    return text


def build_checks(check, rel, ev):
    identity_check(check, rel, ev)
    runtime_check(check, rel, get(ev, "runtime"))
    rt = rel["runtime"]
    check.exact("kernel_arch", get(ev, "kernel_arch"), rt["kernel_arch"])
    check.exact("fast_flags", get(ev, "fast_flags"), rt["fast_flags"])
    check.exact("lto_flags", get(ev, "lto_flags"), rt["lto_flags"])
    check.exact("nvrtc_tus", get(ev, "nvrtc_tus"), rt["expected_nvrtc_tus"])
    # Verify the original witness, native source compilation and link evidence;
    # neither free CI nor a compiler report means the physical GPU has run.
    witness = raw_artifact(check, ev, "nvrtc-witness.log")
    sources = raw_artifact(check, ev, "nvrtc-sources.log")
    linked = raw_artifact(check, ev, "cuda-build.ok")
    check.require("witness.contents", witness, lambda v:
        bool(re.search(r"NVRTC version \(12, 8\)", v)) and
        bool(re.search(r"atomic_witness.cu: PTX [1-9][0-9]* bytes", v)) and
        bool(re.search(r"atomic_witness.cu: LTOIR [1-9][0-9]* bytes", v)) and
        bool(re.search(r"atomic witness: linked cubin [1-9][0-9]* bytes", v)))
    expected = rt["expected_nvrtc_tus"]
    check.require("sources.contents", sources, lambda v:
        bool(re.search(rf"NVRTC compiled {expected} real TUs in both passes; 3 init symbols, [1-9][0-9]* user entry symbol occurrences; GPU execution not tested", v)))
    check.require("link.contents", linked, lambda v: "GPU execution not tested" in v and "compile/link passed" in v)


def quote_checks(check, hw, rel, ev, now):
    check.exact("provider", get(ev, "provider"), hw["provider"])
    check.require("node_id", get(ev, "node_id"), uuid_ok)
    check.require("quote_id", get(ev, "quote_id"), lambda v: isinstance(v, str) and 0 < len(v) <= 128)
    check.exact("requested_image_digest", get(ev, "requested_image_digest"), rel["image_digest"])
    check.exact("availability", get(ev, "available"), True)
    check.minimum("available_gpu_count", get(ev, "available_gpu_count"), hw["count"])
    check.maximum("min_rentable_gpu_count", get(ev, "min_rentable_gpu_count"), hw["count"])
    check.exact("requested_gpu_count", get(ev, "requested_gpu_count"), hw["count"])
    check.require("expires_at", get(ev, "expires_at"), lambda v: now < timepoint(v) <= now + timedelta(minutes=5))
    check.require("tier", get(ev, "tier"), lambda v: v in hw["allowed_tiers"])
    check.maximum("ttl_seconds", get(ev, "ttl_seconds"), hw["ttl_seconds_max"])
    check.require("whole_pod_rate_usd", get(ev, "whole_pod_rate_usd"), lambda v: money(v) <= money(hw["whole_pod_rate_usd_max"]))
    check.require("total_usd", get(ev, "total_usd"), lambda v: money(v) <= money(hw["total_usd_max"]) and
                  money(v)*3600 >= money(get(ev,"whole_pod_rate_usd"))*get(ev,"ttl_seconds"))
    for name in ("vendor","model","architecture","sm","container_kind","os_id","os_version"):
        check.exact("advertised."+name, get(ev, "advertised", name), hw[name])
    for name, requirement in (("gpu_memory_mib","gpu_memory_mib_min"),("host_ram_total_mib","host_ram_total_mib_min"),
                              ("free_disk_bytes","free_disk_bytes_min"),("vcpus","vcpus_min"),("download_mbps","network_mbps_min"),("upload_mbps","network_mbps_min")):
        check.minimum("advertised."+name, get(ev,"advertised",name), hw[requirement])
    check.version_min("advertised.driver", get(ev,"advertised","driver"), hw["driver_min"])
    check.version_min("advertised.driver_cuda_max", get(ev,"advertised","driver_cuda_max"), hw["driver_cuda_max_min"],2)
    check.superset("advertised.capabilities", get(ev,"advertised","capabilities"), hw["required_capabilities"])
    # Toolkit/VRAM free/actual digest/device validation are deliberately deferred.


def parse_gpu_csv(text):
    if not isinstance(text, str):
        raise ValueError("GPU query absent")
    rows = list(csv.reader(text.splitlines(), skipinitialspace=True))
    out = []
    for row in rows:
        if len(row) != 6:
            raise ValueError("GPU query fields")
        name, gpu_uuid, driver, total, free, compute = [x.strip() for x in row]
        if not gpu_uuid.startswith("GPU-") or not uuid_ok(gpu_uuid[4:]):
            raise ValueError("GPU UUID")
        if not re.fullmatch(r"[0-9]+\.[0-9]+", compute):
            raise ValueError("compute capability")
        if not re.fullmatch(r"[0-9]+", total) or not re.fullmatch(r"[0-9]+", free):
            raise ValueError("GPU memory query")
        if int(free) > int(total):
            raise ValueError("contradictory VRAM")
        out.append(dict(model=name.removeprefix("NVIDIA GeForce "),uuid=gpu_uuid,driver=driver,
                        memory_mib=int(total),free_mib=int(free),sm="sm_"+compute.replace(".","")))
    return out


def parse_pairs(text):
    if not isinstance(text, str):
        raise ValueError("command output absent")
    out = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if not sep or not key or not value or key in out:
            raise ValueError("invalid or duplicate package output")
        out[key] = value
    return out


def actual_checks(check, hw, rel, ev):
    identity_check(check, rel, ev)
    check.exact("provider", get(ev,"provider"), hw["provider"])
    for field in ("node_id","pod_id"):
        check.require(field,get(ev,field),uuid_ok)
    # This attestation must come from the trusted outer runner/provider, not
    # environment variables or the requested image. This tool is not an
    # attestation verifier; absence never becomes proof.
    bind = get(ev,"deployment_attestation")
    check.exact("deployment_attestation.source",get(bind,"source"),"provider_deployment_readback")
    for field in ("node_id","pod_id","run_id"):
        check.require("binding."+field,get(ev,field),lambda x:isinstance(x,str) and bool(x))
        check.require("deployment_attestation."+field,get(bind,field),lambda x:x==get(ev,field))
    check.exact("deployment_attestation.actual_image_digest",get(bind,"actual_image_digest"),rel["image_digest"])
    check.exact("deployment_attestation.container_kind",get(bind,"container_kind"),hw["container_kind"])
    raw = get(ev,"local_observation")
    check.exact("local_observation.source",get(raw,"source"),"local_read_only_commands")
    check.require("local_observation.observed_at",get(raw,"observed_at"),lambda v:
                  abs((timepoint(v)-timepoint(get(ev,"observed_at"))).total_seconds())<=300)
    # Reparse raw nvidia-smi and NVCC outputs instead of trusting labels.
    query = get(raw,"nvidia_smi_query")
    check.require("nvidia_smi_query",query,lambda v: len(parse_gpu_csv(v))==hw["count"])
    try:
        gpu = parse_gpu_csv(query)
        card = gpu[0] if len(gpu)==1 else {}
    except (ValueError,TypeError):
        card = {}
    for field in ("model","sm"):
        check.exact("actual.gpu."+field,get(card,field),hw[field])
    check.version_min("actual.driver",get(card,"driver"),hw["driver_min"])
    smi = get(raw,"nvidia_smi")
    def capacity(v):
        match = re.findall(r"CUDA Version:\s*([0-9]+\.[0-9]+)",v)
        driver = re.findall(r"Driver Version:\s*([0-9]+(?:\.[0-9]+){1,2})",v)
        return len(match)==1 and len(driver)==1 and driver[0]==get(card,"driver") and version(match[0],2)>=version(hw["driver_cuda_max_min"],2)
    check.require("actual.driver_cuda_max_header",smi,capacity)
    check.minimum("actual.vram_total_mib",get(card,"memory_mib"),hw["gpu_memory_mib_min"])
    check.minimum("actual.vram_free_mib",get(card,"free_mib"),hw["gpu_free_mib_min"])
    for field in ("architecture","os_id","os_version"):
        check.exact("actual."+field,get(raw,field),hw[field])
    for field,need in (("ram_total_mib","host_ram_total_mib_min"),("ram_available_mib","host_ram_available_mib_min"),
                        ("free_disk_bytes","free_disk_bytes_min"),("vcpus","vcpus_min")):
        check.minimum("actual."+field,get(raw,field),hw[need])
    check.superset("actual.char_devices",get(raw,"char_devices"),hw["required_devices"])
    check.require("actual.gpu_character_device",get(raw,"char_devices"),lambda v:
                  isinstance(v,list) and any(isinstance(x,str) and re.fullmatch(r"/dev/nvidia[0-9]+",x) for x in v))
    check.superset("actual.capabilities",get(raw,"capabilities"),hw["required_capabilities"])
    rt=get(raw,"runtime")
    runtime_check(check,rel,rt)
    nvcc=get(raw,"nvcc_output")
    check.require("actual.nvcc_raw",nvcc,lambda v:
                  isinstance(v,str) and bool(re.search(r"\bV"+re.escape(rel["runtime"]["nvcc"])+r"\b",v)))
    try:
        raw_packages=parse_pairs(get(raw,"dpkg_query"))
    except ValueError:
        raw_packages={}
    for package, expected in rel["runtime"]["packages"].items():
        check.exact("actual.dpkg."+package,get(raw_packages,package),expected)
    # Mandatory actual workload result. GPU smoke must be bound to the same
    # run/pod/GPU, never a quote, historical report, CPU fallback, or just
    # torch.cuda.is_available().
    functional=get(ev,"functional")
    check.exact("functional.source",get(functional,"source"),"madrona_gpu_smoke")
    for field in ("run_id","pod_id"):
        check.require("functional."+field,get(functional,field),lambda x:x==get(ev,field))
    check.require("functional.gpu_uuid",get(functional,"gpu_uuid"),lambda x:x==get(card,"uuid"))
    check.require("functional.observed_at",get(functional,"observed_at"),lambda v:
                  abs((timepoint(v)-timepoint(get(ev,"observed_at"))).total_seconds())<=300)
    smoke=raw_artifact(check,ev,"gpu-smoke.json")
    try:
        sample=decode_json(smoke)
    except (ValueError,TypeError):
        sample={}
    for field,expected in (("backend","gpu"),("worlds",1),("steps_per_repeat",10),("repeats",1),
                           ("agents_per_world",2),("upstream",rel["source_pins"]["application"]),
                           ("engine",rel["source_pins"]["engine"]),("torch_version",rel["runtime"]["torch"]),
                           ("torch_cuda_version",rel["runtime"]["torch_cuda"]),
                           ("render",False)):
        check.exact("functional.report."+field,get(sample,field),expected)
    check.require("functional.report.gpu_name",get(sample,"gpu_name"),lambda v:
                  isinstance(v,str) and v.removeprefix("NVIDIA GeForce ")==hw["model"])
    check.require("functional.report.median_world_steps_per_s",get(sample,"median_world_steps_per_s"),lambda v:
                  type(v) in (float,int) and math.isfinite(v) and v>0)
    check.require("functional.report.memory",get(sample,"gpu_memory_free_total_bytes_after_run"),lambda v:
                  isinstance(v,list) and len(v)==2 and all(integer(x) for x in v) and 0<v[0]<=v[1] and v[1]>=hw["gpu_memory_mib_min"]*1024*1024)


def evaluate(matrix, profile, stage, evidence, *, now=None):
    now=now or datetime.now(timezone.utc)
    result=dict(schema_version=1,profile=profile,stage=stage,compatibility_status="unknown",checks_match=False,
                hardware_verified=False,ready_to_quote=False,live_execution_authorized=False,missing=[],mismatch=[],unresolved=[])
    invalid=manifest_error(matrix)
    row=get(matrix,"profiles",profile)
    if invalid:
        result.update(compatibility_status="blocked",mismatch=[invalid]);return result
    if not isinstance(row,dict) or row.get("state")=="unknown":
        result["unresolved"]=(row.get("unresolved",[]) if isinstance(row,dict) else ["unknown profile"])
        return result
    result["unresolved"]=list(row["unresolved"])
    kinds={"build":"ci_build","quote":"provider_quote","actual":"runtime_evidence"}
    if stage not in kinds or not isinstance(evidence,dict):
        result.update(compatibility_status="blocked",mismatch=["invalid stage/evidence"]);return result
    check=Checks()
    check.exact("evidence.kind",get(evidence,"kind"),kinds[stage])
    check.exact("evidence.profile",get(evidence,"profile"),profile)
    check.require("evidence.mock",get(evidence,"mock"),lambda v:type(v) is bool)
    timestamp_check(check,evidence,now,max_age=3600 if stage=="build" else 300)
    rel,hw=row["release"],row["hardware"]
    try:
        if stage=="build":
            build_checks(check,rel,evidence)
        elif stage=="quote":
            quote_checks(check,hw,rel,evidence,now)
        else:
            actual_checks(check,hw,rel,evidence)
    except (TypeError,ValueError,KeyError,AttributeError,ArithmeticError,OverflowError):
        check.mismatch.append("malformed evidence or manifest")
    result.update(missing=sorted(set(check.missing)),mismatch=sorted(set(check.mismatch)))
    result["checks_match"]=not (check.missing or check.mismatch)
    if check.mismatch:
        result["compatibility_status"]="blocked"
    # A match cannot authorize anything. Quotes are never actual proof,
    # mocks never verified, historical/incomplete profiles cannot promote.
    if result["checks_match"] and evidence.get("mock") is False and row["state"]=="reviewed":
        if stage=="build":
            result.update(compatibility_status="verified")
            result["unresolved"].append("independent exact review/quote approval handled externally")
        elif stage=="actual":
            # Verification is scoped to the supplied evidence; no signer or
            # external provider trust anchor exists in this isolated module.
            # Do not promote runtime until a separately reviewed adapter
            # verifies attestation authenticity and binds exact workload.
            result["unresolved"].append("actual evidence authenticity requires trusted outer adapter")
    return result

def utc_now():
    return datetime.now(timezone.utc).isoformat()


def command(argv, errors, name, *, timeout=20):
    """Fixed, read-only command surface; no shell, network, install or host edits."""
    try:
        # Keep standard executable/library locations; pass no API secrets.
        env = {k: os.environ[k] for k in ("PATH","LANG","LC_ALL","HOME","LD_LIBRARY_PATH","CUDA_VISIBLE_DEVICES")
               if k in os.environ}
        process=subprocess.run(argv,env=env,capture_output=True,timeout=timeout,check=False)
        if process.returncode or len(process.stdout)>LIMIT:
            errors[name]="command_failed"
            return None
        return process.stdout.decode("utf-8",errors="strict")
    except subprocess.TimeoutExpired:
        errors[name]="command_timeout"
        return None
    except (OSError,ValueError):
        errors[name]="command_unavailable"
        return None


def read_small(path):
    try:
        with Path(path).open("r",encoding="utf-8") as f:
            s=f.read(LIMIT+1)
        return s if len(s)<=LIMIT else None
    except (OSError,ValueError):
        return None


def char_devices():
    output=[]
    for p in Path("/dev").glob("nvidia*"):
        if not re.fullmatch(r"nvidia(?:ctl|[0-9]+|\-uvm)",p.name):
            continue
        try:
            if stat.S_ISCHR(p.stat().st_mode):
                output.append(str(p))
        except OSError:
            pass
    return sorted(output)


def ram_capacity():
    """Conservative cgroup-v2 limit and currently available memory, not just host RAM."""
    mem=read_small("/proc/meminfo") or ""
    values={}
    for key in ("MemTotal","MemAvailable"):
        m=re.search(rf"^{key}:\s*([0-9]+)\s*kB$",mem,re.M)
        if m:
            values[key]=int(m[1])*1024
    cap=read_small("/sys/fs/cgroup/memory.max")
    current=read_small("/sys/fs/cgroup/memory.current")
    if len(values)!=2 or cap is None or current is None or not current.strip().isdigit():
        return None,None
    if cap.strip()=="max":
        total,available=values["MemTotal"],values["MemAvailable"]
    elif cap.strip().isdigit():
        lim=int(cap.strip())
        total=min(lim,values["MemTotal"])
        available=min(max(0,lim-int(current.strip())),values["MemAvailable"])
    else:
        return None,None
    return total//(1024*1024),available//(1024*1024)


def cpu_capacity():
    try:
        cores=len(os.sched_getaffinity(0))
    except (OSError,AttributeError):
        return None
    quota=read_small("/sys/fs/cgroup/cpu.max")
    if quota is None:
        return None
    p=quota.split()
    if len(p)!=2 or not p[1].isdigit() or int(p[1])<=0:
        return None
    if p[0]=="max":
        return cores
    if not p[0].isdigit():
        return None
    return min(cores,int(p[0])//int(p[1]))


def collect(matrix, profile, disk_path):
    """Collect just local observations on an already provided machine.

    Does not acquire credentials, query provider, launch a kernel, change
    host/containers, install dependencies, or produce a trusted attestation.
    """
    if manifest_error(matrix):
        raise ValueError("invalid built-in matrix")
    row=get(matrix,"profiles",profile)
    if not isinstance(row,dict) or row.get("state")=="unknown":
        raise ValueError("profile not configured")
    rt=row["release"]["runtime"]
    errors={}
    raw={"source":"local_read_only_commands","observed_at":utc_now(),
         "architecture":platform.machine(),"char_devices":char_devices(),"runtime":{},"capabilities":[],"errors":errors}
    release=read_small("/etc/os-release") or ""
    for key,field in (("ID","os_id"),("VERSION_ID","os_version")):
        m=re.search(rf"^{key}=([^\n]+)$",release,re.M)
        raw[field]=m[1].strip('"') if m else None
    raw["ram_total_mib"],raw["ram_available_mib"]=ram_capacity()
    raw["vcpus"]=cpu_capacity()
    try:
        raw["free_disk_bytes"]=shutil.disk_usage(disk_path).free
    except OSError:
        raw["free_disk_bytes"]=None
    raw["nvidia_smi_query"]=command(["nvidia-smi","--query-gpu=name,uuid,driver_version,memory.total,memory.free,compute_cap","--format=csv,noheader,nounits"],errors,"nvidia_smi_query")
    raw["nvidia_smi"]=command(["nvidia-smi"],errors,"nvidia_smi")
    if raw["nvidia_smi_query"] is not None and raw["nvidia_smi"] is not None:
        try:
            if parse_gpu_csv(raw["nvidia_smi_query"]):
                raw["capabilities"].append("nvml")
        except ValueError:
            errors["nvidia_smi_query"]="invalid_fields"
    root=Path(rt["toolkit_root"])
    raw["runtime"]["toolkit_root"]=str(root) if root.is_dir() else None
    raw["nvcc_output"]=command([str(root/"bin/nvcc"),"--version"],errors,"nvcc")
    match=re.search(r"release ([0-9]+\.[0-9]+), V([0-9]+\.[0-9]+\.[0-9]+)",raw["nvcc_output"] or "")
    raw["runtime"]["cuda_toolkit"]=match[1] if match else None
    raw["runtime"]["nvcc"]=match[2] if match else None
    verified={}
    package_errors={}
    deadline=time.monotonic()+20
    timed_out=False
    for name in rt["packages"]:
        remaining=deadline-time.monotonic()
        if timed_out or remaining<=0:
            package_errors[name]="deadline_exhausted"
            continue
        out=command(["dpkg-query","-W","-f=${Package}\\t${Version}\\t${db:Status-Status}\\n",name],
                    package_errors,name,timeout=remaining)
        if out is None:
            timed_out=package_errors[name]=="command_timeout"
            continue
        rows=out.splitlines()
        fields=rows[0].split("\t") if len(rows)==1 else []
        if len(fields)!=3 or fields[0]!=name or not re.fullmatch(r"[0-9][A-Za-z0-9.+:~\-]*",fields[1]):
            package_errors[name]="invalid_package_output"
        elif fields[2]!="installed":
            package_errors[name]="not_installed"
        else:
            verified[name]=fields[1]
    raw["dpkg_query"]="".join(f"{n}={verified[n]}\n" for n in rt["packages"] if n in verified)
    raw["runtime"]["packages"]=verified
    raw["dpkg_missing_packages"]=sorted(n for n in rt["packages"] if n not in verified)
    raw["dpkg_package_errors"]=package_errors
    if package_errors:
        errors["dpkg_query"]="incomplete_package_output"
    raw["runtime"]["python_major_minor"]=f"{sys.version_info.major}.{sys.version_info.minor}"
    raw["runtime"]["python_pins"]={}
    for package in rt["python_pins"]:
        try:
            raw["runtime"]["python_pins"][package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            pass
    # Fixed import probe; no tensor allocation/kernel. Actual minimal
    # workload execution is a separately bound mandatory receipt.
    py="import json,torch; print(json.dumps({'torch':torch.__version__,'torch_cuda':torch.version.cuda,'available':bool(torch.cuda.is_available())}))"
    response=command([sys.executable,"-c",py],errors,"torch")
    try:
        t=decode_json(response)
        raw["runtime"]["torch"]=t["torch"]
        raw["runtime"]["torch_cuda"]=t["torch_cuda"]
        if t["available"] is True:
            raw["capabilities"].append("cuda")
    except (TypeError,ValueError,KeyError):
        errors["torch"]="missing_or_invalid"
    for filename,symbol,field,ctype in (("libnvrtc.so.12","nvrtcVersion","nvrtc_api","c_int"),
                                       ("libnvJitLink.so.12","nvJitLinkVersion","nvjitlink_api","c_uint")):
        path=root/"targets/x86_64-linux/lib"/filename
        script=("import ctypes as c,sys;lib=c.CDLL(sys.argv[1]);fn=getattr(lib,sys.argv[2]);"
                "typ=getattr(c,sys.argv[3]);fn.argtypes=[c.POINTER(typ),c.POINTER(typ)];"
                "fn.restype=c.c_int;a,b=typ(),typ();rc=fn(c.byref(a),c.byref(b));"
                "assert rc==0;print(f'{a.value}.{b.value}')")
        result=command([sys.executable,"-c",script,str(path),symbol,ctype],errors,field)
        if isinstance(result,str) and re.fullmatch(r"[0-9]+\.[0-9]+",result.strip()):
            raw["runtime"][field]=result.strip()
        else:
            errors[field]="library_unavailable"
    return raw


def verify_source_blobs(matrix, repo):
    problems=[]
    for row in matrix["profiles"].values():
        if row["state"]!="unknown":
            for name,expected in row["release"]["source_git_blobs"].items():
                path=(repo/name).resolve()
                if not path.is_relative_to(repo.resolve()) or not path.is_file():
                    problems.append(name);continue
                with path.open("rb") as f:
                    content=f.read(LIMIT+1)
                if len(content)>LIMIT:
                    problems.append(name);continue
                blob=hashlib.sha1(b"blob "+str(len(content)).encode()+b"\x00"+content).hexdigest()
                if blob!=expected:
                    problems.append(name)
    return problems


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    check=sub.add_parser("check")
    check.add_argument("profile")
    check.add_argument("stage",choices=("build","quote","actual"))
    check.add_argument("evidence",type=Path)
    read=sub.add_parser("collect")
    read.add_argument("profile")
    read.add_argument("--disk-path",type=Path,required=True)
    sub.add_parser("validate-matrix")
    args=p.parse_args(argv)
    try:
        matrix=load_json(HERE/"matrix.json")
        problem=manifest_error(matrix)
        if problem:
            raise ValueError(problem)
        if args.command=="validate-matrix":
            differences=verify_source_blobs(matrix,HERE.parents[1])
            print(json.dumps({"valid":not differences,"source_blob_mismatch":differences}))
            return 0 if not differences else 2
        if args.command=="collect":
            data=collect(matrix,args.profile,args.disk_path)
            print(json.dumps({"schema_version":1,"local_observation":data,
                              "compatibility_status":"unknown","hardware_verified":False,
                              "live_execution_authorized":False}))
            # Collection cannot satisfy an outer compatibility gate on its own.
            return 2
        result=evaluate(matrix,args.profile,args.stage,load_json(args.evidence))
        print(json.dumps(result,allow_nan=False))
        return 0 if result["compatibility_status"]=="verified" and args.stage=="build" else 2
    except (OSError,ValueError,TypeError):
        print(json.dumps({"compatibility_status":"blocked","hardware_verified":False,
                          "live_execution_authorized":False,"error":"invalid file, manifest or command evidence"}))
        return 2


if __name__=="__main__":
    raise SystemExit(main())
