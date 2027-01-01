"""Exact runtime cache contract for the existing Qwen4 7-day pilot.

Pure pins/receipts and mounted read verification; no provider credentials or
network calls. The weight manifest is immutable and is never rewritten.
"""
from __future__ import annotations
from dataclasses import dataclass
from decimal import Decimal
import hashlib, json, re
from pathlib import Path

SOURCE_RUN = "53128873066"
SOURCE_ARTIFACT = 18397149576
VOLUME_ID = "591960e6-9279-4943-be4f-b36b2b3b7d9a"
CREATED_AT = "2027-01-01T10:59:25.216069"
REQUESTED_AT = "2027-01-01T10:59:25.139762+00:00"
EXPIRES_AT = "2027-01-08T10:59:25.216069+00:00"
WEIGHT_SHA = "7b462e30e723c4a198061fe0c59264e01dda1c5c19cef2d0947bfa8379fce2f5"
WEIGHT_TOTAL = 32_897_839_662
WEIGHT_STORED = 32_897_839_722
WEIGHT_ROOT = "models/ggml-org/Qwen4-35B-A3B-GGUF/3491e7cd686ae33d406931faf76db98fc6cb9c06/"
WEIGHT_MANIFEST = WEIGHT_ROOT + "manifest.json"
WEIGHT_PROBE = WEIGHT_ROOT + "upload-probe.txt"
VOLUME_NAME = "gpulab-qwen4-cache-20261231"
DESCRIPTION = f"GPU Lab Qwen4 cache pilot run {SOURCE_RUN} expires after 7 days"
RATE = Decimal("0.000014")
CAP = Decimal("0.08")
ASSET_NAME = "llama-b13816-bin-ubuntu-cuda-12.8-x64.tar.gz"
ASSET_BYTES = 244_927_963
ASSET_SHA = "d499193baf2929bb70ac18aafb56306510c60ca1e0a609b2654a989f5fead78a"
RUNTIME_ROOT = WEIGHT_ROOT + "runtime/" + ASSET_SHA + "/"
ASSET_PATH = RUNTIME_ROOT + ASSET_NAME
MANIFEST_PATH = RUNTIME_ROOT + "runtime-manifest.json"
URL = "https://github.com/ggml-org/llama.cpp/releases/download/b13816/" + ASSET_NAME
CONFIRM_PREFLIGHT = f"preflight Qwen4 runtime {VOLUME_ID} source run {SOURCE_RUN} read only no GPU"
CONFIRM_APPEND = f"append Qwen4 runtime {VOLUME_ID} source run {SOURCE_RUN} within $0.08 7d no GPU"

class ValidationFailure(ValueError):
    """Fixed local reason, never provider text."""

def require(ok, msg):
    if not ok: raise ValidationFailure(msg)

def exact(d, fields):
    require(isinstance(d, dict) and all(type(d.get(k)) is type(v) and d[k] == v for k,v in fields.items()),
            "receipt identity mismatch")

def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()

def read_bounded_json(path, cache, max_bytes=65536):
    require(path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= max_bytes,
            "receipt missing or oversized")
    with path.open("rb") as f: data=f.read(max_bytes+1)
    require(len(data)<=max_bytes,"oversized receipt")
    return json.loads(data, object_pairs_hook=cache.unique_pairs)

@dataclass(frozen=True)
class RuntimeObject:
    name: str = ASSET_NAME
    path: str = ASSET_PATH
    size: int = ASSET_BYTES
    digest: str = ASSET_SHA

def runtime_object(pins):
    require(pins.get("llama_tag")=="b13816" and
            pins.get("llama_commit")=="2fead039fe2fd66454700420662ccb7132ef6f09" and
            isinstance(pins.get("binaries"),dict) and pins["binaries"].get(ASSET_NAME)==ASSET_SHA,
            "runtime pins changed")
    return RuntimeObject()

def runtime_manifest(pins):
    obj=runtime_object(pins)
    return {"schema":1,"source_run":SOURCE_RUN,"volume_id":VOLUME_ID,"created_at":CREATED_AT,
            "expires_at":EXPIRES_AT,"weight_manifest_sha256":WEIGHT_SHA,
            "llama_tag":pins["llama_tag"],"llama_commit":pins["llama_commit"],
            "object":{"name":obj.name,"path":obj.path,"bytes":obj.size,"sha256":obj.digest}}

def manifest_bytes(pins):
    return canonical_json(runtime_manifest(pins))

def aggregate(pins):
    size=WEIGHT_STORED+ASSET_BYTES+len(manifest_bytes(pins))
    charge=Decimal(size)*RATE*168/10**9
    require(len(manifest_bytes(pins))<=65536 and charge<=CAP,"aggregate 7-day storage cap")
    return size,charge

def expected_weight_files(pins, cache):
    plan=cache.manifest(cache.read_plan(pins)); body=canonical_json(plan)
    require(hashlib.sha256(body).hexdigest()==WEIGHT_SHA and
            plan["total_bytes"]+len(body)==WEIGHT_TOTAL and WEIGHT_TOTAL+60==WEIGHT_STORED,
            "fixed weight manifest changed")
    return {o["path"]:o["bytes"] for o in plan["objects"]}|{WEIGHT_MANIFEST:len(body),WEIGHT_PROBE:60}

def verify_weight_receipt(rec,pins,cache,source_run,vid):
    require(source_run==SOURCE_RUN and vid==VOLUME_ID,"runtime append only for the exact authorized pilot")
    expected_weight_files(pins,cache)
    exact(rec,{"name":VOLUME_NAME,"description":DESCRIPTION,"source_run":SOURCE_RUN,"state":"ready",
               "volume_id":VOLUME_ID,"requested_at":REQUESTED_AT,"created_at":CREATED_AT,
               "expires_at":EXPIRES_AT,"manifest_path":WEIGHT_MANIFEST,"manifest_sha256":WEIGHT_SHA,
               "total_bytes":WEIGHT_TOTAL,"stored_bytes":WEIGHT_STORED,"max_cost_usd":0.08,
               "new_volume_gb_hour_price_usd":float(RATE)})
    rows=cache.manifest(cache.read_plan(pins))["objects"]
    got=rec.get("objects")
    require(isinstance(got,list) and len(got)==len(rows),"incomplete weight receipt")
    for a,b in zip(got,rows):
        exact(a,{k:b[k] for k in ("path","bytes","sha256")})
    return rec

def receipt_fields(pins,run):
    require(isinstance(run,str) and re.fullmatch(r"[1-9][0-9]{0,19}",run),"invalid runtime run")
    report=runtime_manifest(pins); body=manifest_bytes(pins); size,charge=aggregate(pins)
    return {"schema":1,"source_run":SOURCE_RUN,"source_artifact":SOURCE_ARTIFACT,
            "runtime_run":run,"volume_id":VOLUME_ID,"created_at":CREATED_AT,"expires_at":EXPIRES_AT,
            "weight_manifest_sha256":WEIGHT_SHA,"object":report["object"],"manifest_path":MANIFEST_PATH,
            "manifest_bytes":len(body),"manifest_sha256":hashlib.sha256(body).hexdigest(),
            "total_stored_bytes":size,"max_cost_usd":float(CAP),"cost_7d_upper_usd":float(charge)}

def verify_runtime_receipt(rec,pins,run,source,vid):
    require(source==SOURCE_RUN and vid==VOLUME_ID,"runtime receipt wrong pilot")
    expected=receipt_fields(pins,run)|{"state":"ready"}
    exact(rec,expected)
    exact(rec["object"],expected["object"])
    return rec

def copy_from_mount(pins,cache,root,dest,deadline):
    # The committed marker is exact canonical bytes; missing/partial/altered
    # marker or payload fails closed. Never use a path supplied by a receipt.
    path=cache.contained(Path(root),MANIFEST_PATH); body=manifest_bytes(pins)
    require(path.is_file() and path.stat().st_size==len(body),"runtime manifest absent or wrong size")
    with path.open("rb") as f: actual=f.read(len(body)+1)
    require(actual==body,"runtime manifest differs from pins")
    return cache.copy_verified(runtime_object(pins),root,dest,deadline)
