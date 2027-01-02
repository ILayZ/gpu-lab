"""Offline pre-rental transfer planner. No provider/API calls or credentials."""
import argparse
import json
import re
from fractions import Fraction

MAX_COLD_BYTES = 2_000_000_000
MAX_COLD_SECONDS = 120
MAX_IMAGE_START_SECONDS = 240  # no launch may allow a longer estimate for a missing image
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

def image_start_cost(row, scope, reserve):
    """The image is not on the node and is pulled during a paid start, under a named rule."""
    estimate = row.get("estimated_seconds") if isinstance(row, dict) else None
    limit = row.get("limit_seconds") if isinstance(row, dict) else None
    boot = row.get("boot_limit_seconds") if isinstance(row, dict) else None
    return (positive_int(limit) and limit <= MAX_IMAGE_START_SECONDS and positive_int(boot) and boot >= limit
            and type(estimate) in (int, float) and 0 <= estimate <= limit
            and nonempty(row.get("name")) and nonempty(scope) and row.get("scope") == scope
            and row.get("image_cached") is False and row.get("slow_node") is False
            and positive_int(row.get("paid_transfer_bytes"))
            and isinstance(reserve, dict) and positive_int(reserve.get("load")) and reserve["load"] >= boot)

def evaluate(manifest):
    """Report a deterministic disposition; a valid manifest is not an authorization."""
    fail = []
    if not isinstance(manifest, dict):
        return {"allow_paid_pod": False, "reasons": ["invalid_manifest"]}
    target = manifest.get("target_seconds")
    if not positive_int(target):
        fail.append("target_seconds_unknown")
    reserve = manifest.get("reserve_seconds")
    stages = ("load", "inference", "cleanup")
    reserve_total = None
    if not isinstance(reserve, dict) or set(reserve) != set(stages) or not all(positive_int(reserve.get(stage)) for stage in stages):
        fail.append("positive_stage_reserves_required")
    else:
        reserve_total = sum(reserve.values())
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
    pull = manifest.get("image_start_rule")
    if pull is not None:
        # Not "nothing to transfer": the bytes are paid and reported, and the
        # whole boot limit, not the estimate, is in the load reserve.
        if not image_start_cost(pull, scope, reserve) or "image" in categories | set(absent):
            fail.append("invalid_image_start_rule")
        categories = categories | {"image"}
    if categories & set(absent) or categories | set(absent) != CATEGORIES:
        fail.append("inventory_categories_unaccounted")
    rates = manifest.get("measured_mbps")
    rates = rates if isinstance(rates, dict) else {}
    times = {}
    volume_trial = manifest.get("volume_trial")
    volume_trial_cap = None
    if volume_trial is not None:
        if (not isinstance(volume_trial, dict)
            or volume_trial.get("mode") != "first_measurement"
            or not positive_int(volume_trial.get("hard_cap_seconds"))
            or volume_trial.get("cleanup_on_timeout") is not True
            or totals["volume"] == 0):
            fail.append("invalid_volume_first_measurement")
        else:
            volume_trial_cap = volume_trial["hard_cap_seconds"]
    free_deadline = manifest.get("provider_free_deadline_seconds")
    if totals["provider_free"] and not positive_int(free_deadline):
        fail.append("provider_free_deadline_missing")
    for source, size in totals.items():
        if size == 0:
            times[source] = Fraction(0)
            continue
        rate = rates.get(source)
        if not isinstance(rate, dict) or not positive_int(rate.get("mbps")) or not nonempty(rate.get("receipt")) or rate.get("scope") != scope:
            # Only a verified volume's first bounded measurement and a
            # proven pre-billing image boot may have an unknown forecast.
            if source not in ("volume", "provider_free") or (
                source == "volume" and volume_trial_cap is None):
                fail.append(f"{source}:measured_throughput_unknown")
            # A supplied but invalid/wrong-scope receipt is never silently
            # downgraded into a first measurement.
            elif rate is not None:
                fail.append(f"{source}:invalid_throughput_evidence")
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
    if volume_trial_cap is not None and times["volume"] is not None:
        fail.append("volume_trial_requires_unknown_rate")
    if (totals["provider_free"] and positive_int(free_deadline)
            and times["provider_free"] is not None
            and times["provider_free"] > free_deadline):
        fail.append("provider_free_forecast_exceeds_deadline")
    # Volume and local reads may still occupy paid GPU time. Do not ignore
    # their staging cost just because no upstream download is needed.
    paid = [times[s] for s in ("cold", "volume", "local")]
    paid_seconds = sum(paid, Fraction(0)) if None not in paid else None
    # A first measurement is not a forecast. Charge its full hard cap
    # to the transfer budget, and report forecast uncertainty separately.
    budgets = [times["cold"], times["local"],
               Fraction(volume_trial_cap) if volume_trial_cap is not None else times["volume"]]
    paid_budget = sum(budgets, Fraction(0)) if None not in budgets else None
    if (paid_budget is not None and reserve_total is not None and positive_int(target)
            and ceil(paid_budget) + reserve_total > target):
        fail.append("paid_transfer_plus_reserve_exceeds_target")
    return {"allow_paid_pod": not fail, "reasons": fail, "bytes_by_source": totals,
            "seconds_by_source": {s: None if v is None else ceil(v) for s,v in times.items()},
            "paid_transfer_seconds": None if paid_seconds is None else ceil(paid_seconds),
            "paid_transfer_budget_seconds": None if paid_budget is None else ceil(paid_budget),
            "reserve_seconds": reserve_total,
            "volume_trial_hard_cap_seconds": volume_trial_cap,
            "provider_free_deadline_seconds": free_deadline if totals["provider_free"] else None,
            "image_start_rule": pull}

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
