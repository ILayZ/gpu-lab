"""Offline pre-rental transfer planner. No provider/API calls or credentials."""
import argparse
import json
import re
from fractions import Fraction

MAX_COLD_BYTES = 2_000_000_000
MAX_COLD_SECONDS = 120
KINDS = {"weight", "dependency", "image"}
SOURCES = {"cold", "volume", "local", "provider_free"}
CATEGORIES = {"weight", "dependency", "image"}

def positive_int(x):
    return type(x) is int and x > 0

def digest(x):
    return isinstance(x, str) and re.fullmatch(r"[a-f0-9]{64}", x) is not None

def nonempty(x):
    return isinstance(x, str) and bool(x.strip())

def seconds(n, mbps):
    # Use 60% of measured throughput as a conservative planning rate.
    return Fraction(n * 8 * 5, mbps * 1_000_000 * 3)

def ceil(x):
    return -(-x.numerator // x.denominator)

def evaluate(manifest):
    """Report a deterministic disposition; a valid manifest is not an authorization."""
    fail = []
    if not isinstance(manifest, dict):
        return {"allow_paid_pod": False, "reasons": ["invalid_manifest"]}
    target = manifest.get("target_seconds")
    if not positive_int(target):
        fail.append("target_seconds_unknown")
    if manifest.get("inventory_complete") is not True:
        fail.append("inventory_incomplete")
    if manifest.get("cold_fallback_disabled") is not True:
        fail.append("cold_fallback_not_disabled")
    lock = manifest.get("inventory_lock_sha256")
    if not digest(lock):
        fail.append("inventory_lock_missing")
    scope = manifest.get("scope")
    if not nonempty(scope):
        fail.append("provider_node_image_scope_unknown")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        fail.append("artifact_inventory_missing")
        artifacts = []
    totals = dict.fromkeys(SOURCES, 0)
    seen = set()
    categories = set()
    for a in artifacts:
        if not isinstance(a, dict):
            fail.append("invalid_artifact")
            continue
        name = a.get("id")
        if not nonempty(name) or name in seen:
            fail.append("invalid_or_duplicate_artifact_id")
            continue
        seen.add(name)
        kind, source, size = a.get("kind"), a.get("source"), a.get("bytes")
        if not isinstance(kind, str) or kind not in KINDS:
            fail.append(f"{name}:unknown_kind")
            continue
        categories.add(kind)
        if not isinstance(source, str) or source not in SOURCES:
            fail.append(f"{name}:unknown_source")
            continue
        if not positive_int(size):
            fail.append(f"{name}:unknown_bytes")
            continue
        totals[source] += size
        if not digest(a.get("sha256")):
            fail.append(f"{name}:unpinned_digest")
        # Cache evidence is supplied by the trusted preflight adapter, never
        # inferred from a path or mere existence. It must match all fields.
        if source != "cold":
            proof = a.get("proof")
            if (not isinstance(proof, dict) or proof.get("verified") is not True
                or proof.get("sha256") != a.get("sha256") or proof.get("bytes") != size
                or proof.get("scope") != scope or proof.get("source") != source
                or not nonempty(proof.get("receipt"))):
                fail.append(f"{name}:verified_source_evidence_missing")
            if source == "provider_free" and (kind != "image" or not isinstance(proof, dict)
                    or proof.get("prebilling_confirmed") is not True):
                fail.append(f"{name}:provider_free_boot_unproven")
    # Explicit reviewed none entries allow experiments without weights etc.
    absent = manifest.get("not_applicable", [])
    if not isinstance(absent, list) or any(not isinstance(x, str) or x not in CATEGORIES for x in absent):
        fail.append("invalid_not_applicable")
        absent = []
    if categories & set(absent) or categories | set(absent) != CATEGORIES:
        fail.append("inventory_categories_unaccounted")
    rates = manifest.get("measured_mbps")
    rates = rates if isinstance(rates, dict) else {}
    times = {}
    for source, size in totals.items():
        if size == 0:
            times[source] = Fraction(0)
            continue
        rate = rates.get(source)
        if not isinstance(rate, dict) or not positive_int(rate.get("mbps")) or not nonempty(rate.get("receipt")) or rate.get("scope") != scope:
            fail.append(f"{source}:measured_throughput_unknown")
            times[source] = None
        else:
            times[source] = seconds(size, rate["mbps"])
    cold = times["cold"]
    if totals["cold"] > MAX_COLD_BYTES:
        fail.append("cold_bytes_exceeds_2GB_cache_required")
    if cold is not None:
        if cold > MAX_COLD_SECONDS:
            fail.append("cold_time_exceeds_120s_cache_required")
        if positive_int(target) and cold * 5 > target:
            fail.append("cold_time_exceeds_20pct_cache_required")
    # Volume and local reads may still occupy paid GPU time. Do not ignore
    # their staging cost just because no upstream download is needed.
    paid = [times[s] for s in ("cold", "volume", "local")]
    paid_seconds = sum(paid, Fraction(0)) if None not in paid else None
    if paid_seconds is not None and positive_int(target) and paid_seconds >= target:
        fail.append("paid_transfer_consumes_entire_target")
    return {"allow_paid_pod": not fail, "reasons": fail, "bytes_by_source": totals,
            "seconds_by_source": {s: None if v is None else ceil(v) for s,v in times.items()},
            "paid_transfer_seconds": None if paid_seconds is None else ceil(paid_seconds)}

def unique_object(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError("duplicate manifest key")
        obj[key] = value
    return obj

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest")
    args = parser.parse_args()
    try:
        with open(args.manifest, encoding="utf-8") as f:
            report = evaluate(json.load(f, object_pairs_hook=unique_object))
    except (OSError, ValueError, RecursionError):
        report = {"allow_paid_pod": False, "reasons": ["manifest_unreadable"]}
    print(json.dumps(report, sort_keys=True))
    return 0 if report["allow_paid_pod"] else 2

if __name__ == "__main__":
    raise SystemExit(main())
