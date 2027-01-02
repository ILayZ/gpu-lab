"""One globally selected Lium 4090 rental, with TTL and unconditional cleanup.
No secret is forwarded to the isolated benchmark host.
"""
import datetime as dt
from decimal import Decimal
import io
import hashlib
import importlib.util
import ipaddress
import json
import math
import statistics
import os
from pathlib import Path
import re
import resource
import shlex
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import urllib.parse
import uuid

API = "https://lium.io/api"
MAX_PRICE = .30
MIN_RAM = 24
MIN_ALLOC_RAM = 24  # provider's allocatable RAM floor; distinct from public headline RAM
MIN_DISK = 80
MIN_DOWN = 100
TARGET_MINUTES = 60
TARGET_TIER = None
VOLUME_ID = None  # staged weights, attached read-only by convention; Qwen4 only
SOURCE_RUN = None  # the staging run that filled it, whose receipt must say "ready"
RUNTIME_SOURCE_RUN = None  # exact append workflow receipt for the runtime-ready pilot
PILOT_RUNTIME_RUN = "53148463957"  # only successful one-shot append for this volume
TARGET_GPU = None  # BiRefNet and the cache fill rent the SKU named in the dispatch
BIREFNET_COLD_BYTES = 1565535100
BIREFNET_RESULTS = {"install.log", "gpu.csv", "resources.json", "v2-lite.json", "v1.json", "isnet.json"}
# Explicit SKU allowlist: Ampere, Ada, Blackwell with >=12 GiB catalogue VRAM.
BIREFNET_MODELS = {"RTX 3060", "RTX 3080", "RTX 3080 Ti", "RTX 3090", "RTX 3090 Ti", "RTX 4060 Ti", "RTX 4070", "RTX 4070 SUPER", "RTX 4070 Ti", "RTX 4070 Ti SUPER", "RTX 4080", "RTX 4080 SUPER", "RTX 4090", "RTX A2000", "RTX A4000", "RTX A4500", "RTX A5000", "RTX A6000", "L4", "A10", "A10G", "A40", "A100"}
MAX_RENT_ATTEMPTS = 3
SKIP_NODES = frozenset()
PROVEN_NODES = frozenset()  # asked and taken first, whatever a cheaper one costs; every check still applies
DEFINITE_REJECTIONS = {"node_unavailable", "node_rent_in_progress", "node_paused_by_provider", "provider_banned", "price_changed"}
KNOWN_ERROR_CODES = DEFINITE_REJECTIONS | {"node_below_bandwidth_floor", "idempotency_in_progress", "idempotency_outcome_unknown", "idempotency_key_invalid", "idempotency_key_reused", "no_executor_matches_spec", "node_not_found", "conflict", "gpu_count_invalid", "gpu_split_not_allowed", "template_invalid", "own_rent_in_progress", "image_needs_newer_driver", "client_error", "validation_error", "account_unfunded", "insufficient_balance", "upstream_unavailable", "internal_error"}
TEMPLATE = "cbc0ffdc-aa35-441a-abaa-170a87c51a64"
TAG = "2.11.0-py3.12-cuda12.8-devel-ubuntu24.04-dind-lium1"
CONFIRM = "rent cheapest RTX4090 1h max $0.30"
QUOTE_CONFIRM = "quote only RTX4090 max $0.30"
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
REMOTE = "/tmp/madrona-bench"
WORKLOAD = "madrona"
STANDALONE = {"aloma", "qwen4", "birefnet", "cachefill"}  # own workflow, strict result files
TIERED = {"qwen4", "birefnet", "cachefill"}  # exact tier and target time from the dispatch
PICKED_GPU = {"birefnet", "cachefill"}
# Secure Qwen4 takes any card the model fits on (20.7 GB used in run 53203653135):
# 24 GB or more, GeForce 30 series / RTX A or newer. Older 24 GB cards are slow
# and an unknown name may be one, so both are refused.
MIN_VRAM = 24
SETTINGS = None  # what this launch chose, for the receipt
# Price per hour. The owner moves the limit in the GitHub repository variable
# QWEN4_PRICE_LIMIT; without it the limit below holds. Nothing passes the ceiling.
PRICE_DEFAULT, PRICE_LEAST, PRICE_LIMIT, PRICE_CEILING = .40, .05, .50, 1.00
QWEN_GPU = re.compile(r"RTX (?:[345]0[6-9]0(?: Ti)?(?: SUPER)?|A[0-9]{4}|PRO [0-9]{4}[A-Za-z0-9 -]{0,30}|[0-9]{4} Ada(?: Generation)?)")
POD_PREFIX = "madrona-bench-"
PACKAGE_FILES = ("run.sh", "bench.py", "nvrtc_probe.py")
RUN_MODE = "gpu"
FILL_RESULTS = {"fill-report.json", "events.jsonl"}
QWEN_BOOT_MINUTES = 8  # hard limit, with or without the image on the node
BIREFNET_BOOT_MINUTES, BIREFNET_WORK_S, BIREFNET_CLEANUP_S = 5, 240, 180
IMAGE_START_S = 120  # longest start the provider may estimate; a Qwen4 launch may set max_image_start_s
IMAGE_BYTES = 6491891139
# Owner's standing rule: these two, on a secure node, may start without the image
# on the node if the provider promises the start within IMAGE_START_S. The pull
# is paid and counted. No other workload can.
IMAGE_RULE = {"birefnet": "BiRefNet, owner rule 2027-01-02", "qwen4": "Qwen4, owner rule 2027-01-02"}
QWEN_NODES = 10  # free questions, three requests each
SEARCH_S = 90  # all questions together: shorter than IMAGE_EVIDENCE_S and the quote step
CALL_S = 10
QWEN_CONTAINER_GB = 10  # Qwen4 writes to the local volume, hardly anything to the container itself
IMAGE_EVIDENCE_S = 180  # from the provider's answer to the rent request
QWEN_RESULTS = {"install.log", "versions.txt", "gpu.csv", "events.jsonl", "resources.json", "transfer.json", "qwen-report.json", "thinking.jsonl", "server.log"}
ALOMA_RESULTS = {"install.log", "versions.txt", "gpu.csv", "aloma-report.json", "aloma-report.log"}
MAX_ARTIFACT = 40 * 1024 * 1024
SNAPSHOT_SECONDS = 45
MAX_LOG_LINES, MAX_LOG_CHARS = 300, 6000
# Replies that prove a dry-run request was refused and created nothing.
DRY_RUN_REFUSALS = {(409, "no_executor_matches_spec"), (422, "validation_error")}
# Written by the controller; a pod must never replace them.
OWN_FILES = {"controller.json", "controller.tmp", "quote-only.json", "quote-only.tmp", "remote.log"}


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


class LiumAPIError(RuntimeError):
    def __init__(self, status, method, code=None, request_id=None, validation=None, unexpected_response=False, unexpected_ids=None):
        super().__init__(f"Lium API HTTP {status} ({method})")
        self.status = status
        self.method = method
        self.code = code if isinstance(code, str) and code in KNOWN_ERROR_CODES else None
        self.request_id = request_id
        self.validation = validation or []
        self.unexpected_response = unexpected_response
        self.unexpected_ids = unexpected_ids or []

    def diagnostic(self):
        result = {"http_status": self.status, "error_code": self.code or "unclassified",
                  "request_id": self.request_id}
        if self.validation:
            result["validation"] = self.validation
        return result

    def definitely_rejected_rent(self):
        return self.method == "POST" and self.status in (400, 409) and self.code in DEFINITE_REJECTIONS


def safe_error_fields(raw, header_request_id=None):
    """Retain only known machine codes and UUID/hex request identifiers."""
    try:
        body = json.loads(raw)
    except (ValueError, UnicodeError):
        body = {}
    if not isinstance(body, dict):
        body = {}
    nested = body.get("error")
    detail = body.get("detail")
    error = nested if isinstance(nested, dict) else detail if isinstance(detail, dict) else body
    code = error.get("code")
    contradictory = any(("success" in d and d["success"] is not False) or d.get("pod_id") is not None
                        for d in (body, error))
    if contradictory or not isinstance(code, str) or code not in KNOWN_ERROR_CODES:
        code = None
    request_id = error.get("request_id") or body.get("request_id") or header_request_id
    if not isinstance(request_id, str) or not re.fullmatch(r"[a-fA-F0-9]{16,64}|[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}", request_id):
        request_id = None
    return code, request_id


VALIDATION_FIELDS = {
    "body", "query", "header", "path", "__root__", "model", "pod_name", "template_id", "gpu_type", "dockerfile_content",
    "gpu_count", "min_vram_gb", "min_ram_gb", "min_disk_gb", "min_download_mbps",
    "max_price_per_gpu_hour", "user_public_key", "rent_as_spot", "dry_run",
    "termination_hours", "enable_jupyter", "enable_backups", "initial_port_count",
    "move_on_failed_start", "skip_add_agent_ssh_key", "idempotency_key",
    "Idempotency-Key", "idempotency-key", "enable_volume_encryption", "volume_id",
}
VALIDATION_TYPES = {"missing", "extra_forbidden", "value_error", "string_type", "string_pattern_mismatch",
                    "uuid_parsing", "uuid_version", "uuid_type", "bool_type", "bool_parsing",
                    "int_type", "int_parsing", "float_type", "float_parsing", "greater_than_equal",
                    "less_than_equal", "greater_than", "less_than", "literal_error", "enum",
                    "list_type", "union_tag_invalid", "json_invalid", "too_short", "too_long"}


def validation_reason(message):
    """Classify a validation message without ever emitting its text or values."""
    if not isinstance(message, str):
        return None
    msg = message[:1024].lower()
    categories = (
        ("template_or_dockerfile", ("template_id", "dockerfile_content")),
        ("ssh_key_required_or_invalid", ("public_key",)),
        ("ssh_key_required_or_invalid", ("ssh", "key")),
        ("jupyter_key_constraint", ("jupyter",)),
        ("termination_constraint", ("termination_hours",)),
        ("reservation_constraint", ("reserved",)),
        ("spot_backup_constraint", ("spot", "backup")),
        ("spot_migration_constraint", ("spot", "move")),
        ("spot_migration_constraint", ("spot", "migration")),
        ("spot_constraint", ("spot",)),
        ("gpu_type_constraint", ("gpu_type",)),
        ("price_constraint", ("price",)),
        ("resource_constraint", ("min_ram",)),
        ("resource_constraint", ("min_disk",)),
        ("resource_constraint", ("min_vram",)),
        ("dry_run_constraint", ("dry_run",)),
        ("idempotency_constraint", ("idempotency",)),
    )
    return next((reason for reason, words in categories
                 if all(word in msg for word in words)), None)


def safe_validation_fields(raw):
    """Report only allowlisted field locations/types, never msg/input/context."""
    try:
        body = json.loads(raw)
    except (ValueError, UnicodeError):
        return []
    if not isinstance(body, dict):
        return []
    rows = []
    for container in (body, body.get("error"), body.get("detail")):
        if isinstance(container, list):
            rows.extend(container[:20])
        elif isinstance(container, dict):
            for name in ("detail", "validation_errors"):
                errors = container.get(name)
                if isinstance(errors, list):
                    rows.extend(errors[:20])
                elif isinstance(errors, dict):
                    rows.extend({"loc": [k]} for k in list(errors)[:20])
    result = []
    for row in rows[:40]:
        if not isinstance(row, dict):
            continue
        loc = row.get("loc") or row.get("field")
        if isinstance(loc, str):
            loc = [loc]
        if not isinstance(loc, (tuple, list)):
            continue
        path = [v if isinstance(v, str) and v in VALIDATION_FIELDS
                else v if type(v) is int and 0 <= v < 100
                else "other" for v in loc[:6]]
        kind = row.get("type")
        kind = kind if isinstance(kind, str) and kind in VALIDATION_TYPES else "other"
        item = {"loc": path, "type": kind}
        reason = validation_reason(row.get("msg")) or validation_reason(row.get("message"))
        if reason is not None:
            item["reason"] = reason
        if item not in result:
            result.append(item)
    return result[:20]


def response_pod_identity(raw):
    """Extract canonical pod IDs only, plus a flag for any malformed non-null ID."""
    try:
        body = json.loads(raw)
    except (ValueError, UnicodeError):
        return False, []
    if not isinstance(body, dict):
        return False, []
    values = [d["pod_id"] for d in (body, body.get("error"), body.get("detail"))
              if isinstance(d, dict) and d.get("pod_id") is not None]
    ids = set()
    for value in values:
        try:
            ids.add(str(uuid.UUID(value)))
        except (ValueError, TypeError, AttributeError):
            pass
    return bool(values), sorted(ids)


def api(path, method="GET", body=None, key=None, idem=None, timeout=30):
    if not path.startswith("/") or path.startswith("//"):
        raise ValueError("relative API path required")
    headers = {"Accept": "application/json", "Content-Type": "application/json"}
    if key:
        headers["X-API-Key"] = key
    if idem:
        headers["Idempotency-Key"] = idem
    req = urllib.request.Request(API + path, method=method, headers=headers,
                                 data=json.dumps(body).encode() if body is not None else None)
    try:
        with urllib.request.build_opener(NoRedirect()).open(req, timeout=timeout) as resp:
            raw = resp.read(8 * 1024 * 1024 + 1)
            if len(raw) > 8 * 1024 * 1024:
                raise RuntimeError("API response too large")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        # Never publish response bodies/messages or credentials. Read only a
        # bounded body to extract a known code and safe request identifier.
        try:
            raw = e.read(65537)
            raw = raw if len(raw) <= 65536 else b""
            code, request_id = safe_error_fields(raw, e.headers.get("X-Request-ID"))
            validation = safe_validation_fields(raw) if e.code == 422 else []
            unexpected, ids = response_pod_identity(raw) if path == "/executors/rent-by-spec" else (False, [])
        except Exception:
            code, request_id, validation, unexpected, ids = None, None, [], False, []
        raise LiumAPIError(e.code, method, code, request_id, validation, unexpected, ids) from None


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def at_least(value, minimum):
    return finite_number(value) and value >= minimum


def cuda_supported(value):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9]+\.[0-9]+(?:\.[0-9]+)?", value):
        return False
    return tuple(map(int, value.split(".")[:2])) >= (12, 8)


def valid_price(price):
    return finite_number(price) and 0 < price <= MAX_PRICE


def candidate_offers(feed):
    """Select one globally available exact 24 GB card; never lease a cluster."""
    if not isinstance(feed, dict) or not isinstance(feed.get("nodes"), list):
        raise RuntimeError("unexpected public inventory envelope")
    rows = feed["nodes"]
    if feed.get("count") != len(rows) or not all(isinstance(n, dict) for n in rows):
        raise RuntimeError("unexpected public inventory")
    candidates = []
    seen = set()
    for n in rows:
        try:
            node_id = str(uuid.UUID(n["id"]))
        except (KeyError, ValueError, TypeError, AttributeError):
            continue
        if node_id in seen:
            raise RuntimeError("duplicate node identity in inventory")
        seen.add(node_id)
        if next(rejections(n), None) is not None:
            continue
        # OpenAPI: actual Spot nodes rent at their listed rate regardless
        # of rent_as_spot. Defer the distinct Secure-as-Spot offer mode.
        candidates.append({**n, "id": node_id, "selected_price": n["price_per_gpu_hour"],
                           "rent_as_spot": False, "selected_tier": n["tier"]})
    return sorted(candidates, key=offer_order)


def pod_share(n, field):
    """What a one-GPU pod gets of a whole-node catalogue figure, or None.

    Lium documents ram_gb and disk_gb as whole-node values that a partial
    rental shares in proportion to its GPUs. Applying the same share to
    disk_free_gb is our conservative assumption.
    """
    total, value = n.get("gpu_count"), n.get(field)
    if type(total) is not int or total < 1 or not finite_number(value):
        return None
    return value / total


def any_gpu():
    """Secure Qwen4 picks by memory; its spot dry run has to name one model."""
    return WORKLOAD == "qwen4" and TARGET_TIER == "secure"


def wanted_model(model):
    if any_gpu():
        return isinstance(model, str) and QWEN_GPU.fullmatch(model) is not None
    return model == (TARGET_GPU if WORKLOAD in PICKED_GPU else "RTX 4090")


def rejections(n):
    """Yield every unmet rental condition; an eligible node yields nothing.

    The only definition of eligibility: selection stops at the first reason,
    the quote summary counts them all, so the two cannot disagree.
    """
    if not wanted_model(n.get("gpu_model")):
        yield "model"
    if (not at_least(n.get("gpu_memory_gb"), MIN_VRAM if any_gpu() else 12) if WORKLOAD in PICKED_GPU or any_gpu() else n.get("gpu_memory_gb") != 24):
        yield "gpu_memory"
    if n.get("available_now") is not True or not at_least(n.get("available_gpu_count"), 1):
        yield "busy"
    if type(n.get("min_rentable_gpu_count")) is not int or n["min_rentable_gpu_count"] != 1:
        yield "no_single_gpu"
    if not at_least(n.get("disk_free_gb"), MIN_DISK):
        yield "disk"
    elif (TARGET_TIER is not None or WORKLOAD == "birefnet") and not at_least(pod_share(n, "disk_free_gb"), MIN_DISK):
        yield "disk_share"
    if not at_least(n.get("ram_gb"), MIN_RAM):
        yield "ram"
    elif (TARGET_TIER is not None or WORKLOAD == "birefnet") and not at_least(pod_share(n, "ram_gb"), MIN_RAM):
        # Run 52899912753 passed on whole-node figures, then one GPU got
        # 27 GiB RAM and 86 GB disk. An unknown GPU count is refused too.
        yield "ram_share"
    if not cuda_supported(n.get("cuda_driver")):
        yield "cuda_driver"
    if (any(finite_number(n.get(k)) and n[k] < 100 for k in ("network_upload_mbps", "network_download_mbps"))
            or (TARGET_TIER is not None or WORKLOAD == "birefnet") and not at_least(n.get("network_download_mbps"), MIN_DOWN)
            # Every byte of a cache fill also leaves the node for the volume.
            or WORKLOAD == "cachefill" and not at_least(n.get("network_upload_mbps"), MIN_DOWN)):
        yield "network"
    if n.get("tier") not in ("secure", "spot") or TARGET_TIER not in (None, n["tier"]):
        yield "tier"
    if WORKLOAD == "birefnet":
        rate=n.get("network_download_mbps")
        # Stop on unknown rate, >2 GB or >2 min at 60% advertised throughput;
        # 20% of 15m is 180s, so the 120s limit dominates.
        if BIREFNET_COLD_BYTES>2_000_000_000 or not at_least(rate,1) or BIREFNET_COLD_BYTES*8/(rate*1_000_000*.60)>min(120,TARGET_MINUTES*60*.20):
            yield "cold_transfer_budget"
    if not valid_price(n.get("price_per_gpu_hour")):
        yield "price"


def catalogue_summary(feed):
    """Why nodes were rejected: fixed labels, checked model names and numbers only.

    A node counts under every reason it fails. `only_blocker` holds nodes that
    fail exactly one, i.e. what relaxing that single condition would add.
    """
    rejected, blockers, total, qualifying, models = {}, {}, 0, 0, {}
    for n in feed["nodes"]:
        if not wanted_model(n.get("gpu_model")) or any_gpu() and not at_least(n.get("gpu_memory_gb"), MIN_VRAM):
            continue
        total += 1
        reasons = list(rejections(n))
        try:
            uuid.UUID(n["id"])
        except (KeyError, ValueError, TypeError, AttributeError):
            reasons.append("identity")
        for reason in reasons:
            rejected[reason] = rejected.get(reason, 0) + 1
        qualifying += not reasons
        if any_gpu():
            row = models.setdefault(n["gpu_model"], {"nodes": 0, "qualifying": 0, "cheapest_single_usd_per_hour": None})
            row["nodes"] += 1
            row["qualifying"] += not reasons
            price, known = n.get("price_per_gpu_hour"), row["cheapest_single_usd_per_hour"]
            if not {"busy", "no_single_gpu"} & set(reasons) and finite_number(price) and price > 0:
                row["cheapest_single_usd_per_hour"] = price if known is None else min(known, price)
        if len(reasons) == 1:
            row = blockers.setdefault(reasons[0], {"nodes": 0, "cheapest_usd_per_hour": None})
            row["nodes"] += 1
            price = n.get("price_per_gpu_hour")
            if finite_number(price) and price > 0:
                known = row["cheapest_usd_per_hour"]
                row["cheapest_usd_per_hour"] = price if known is None else min(known, price)
    label = "matching_memory_nodes" if any_gpu() else "matching_model_nodes" if WORKLOAD in PICKED_GPU else "rtx4090_nodes"
    return {label: total, "qualifying": qualifying, **({"models": dict(sorted(models.items()))} if any_gpu() else {}),
            "limits": {"tier": TARGET_TIER or "any", "max_usd_per_hour": MAX_PRICE, "min_download_mbps": MIN_DOWN,
                       "min_disk_gb": MIN_DISK, "min_ram_gb": MIN_RAM} | ({"min_vram_gb": MIN_VRAM} if any_gpu() else {}),
            "rejected_by": dict(sorted(rejected.items())), "only_blocker": dict(sorted(blockers.items()))}


def report_catalogue(feed, receipt):
    """Diagnostic only: a summary failure must never change the quote."""
    try:
        summary = catalogue_summary(feed)
        print("Catalogue summary:", json.dumps(summary, allow_nan=False), flush=True)
        receipt["catalogue_summary"] = summary
    except Exception:
        print("Catalogue summary unavailable", flush=True)


def native_summary(feed, matching, quotes, selected):
    """Why provider quotes were not usable: fixed labels and counts only."""
    rows = {canonical_uuid(n.get("id")): n for n in feed["nodes"]}
    wanted, reasons = {n["id"] for n in matching}, {}

    def why(node):
        if node in wanted:
            return []
        if node not in rows:
            return ["not_in_catalogue"]
        return sorted(set(rejections(rows[node]))) or ["excluded"]

    for node in quotes:
        for reason in why(node):
            reasons[reason] = reasons.get(reason, 0) + 1
    return {"catalogue_matches": len(wanted), "provider_offers": len(quotes),
            "usable": len(wanted & set(quotes)), "rejected_by": dict(sorted(reasons.items())),
            "provider_choice": "unpriced" if selected not in quotes else why(selected) or "usable"}


def report_native(feed, matching, quotes, selected, receipt):
    """Diagnostic only: a summary failure must never change the quote."""
    try:
        summary = native_summary(feed, matching, quotes, selected)
        print("Provider quote summary:", json.dumps(summary, allow_nan=False), flush=True)
        if receipt is not None:
            receipt["native_summary"] = summary
    except Exception:
        print("Provider quote summary unavailable", flush=True)


def offer_order(n):
    reliability = n.get("reliability_score")
    return (n["id"] not in PROVEN_NODES, n["selected_price"], n["selected_tier"] != "secure",
            -(reliability if finite_number(reliability) else -1),
            not bool(n.get("city") and n.get("country_code")), -n["disk_free_gb"],
            n["id"])


def validate_offer(feed):
    candidates = candidate_offers(feed)
    if not candidates:
        raise RuntimeError("no qualifying worldwide 4090 within price/resource cap; no rental")
    return candidates[0]


def volume_field():
    return {} if VOLUME_ID is None else {"volume_id": VOLUME_ID}


def cache_manifest():
    """The staged objects this reviewed commit expects, from the same pins."""
    cache = load_module("model_cache", HERE.parent / "model_cache" / "cache.py")
    pins = json.loads((HERE / "pins.json").read_text())
    return cache.manifest(cache.read_plan(pins))


def staging_receipt(plan):
    """The finished staging run's own receipt: no proven upload, no rent.

    The workflow downloads it from the successful run SOURCE_RUN of the
    staging workflow on main. Names and sizes in a volume listing would also
    match a failed or altered upload.
    """
    try:
        proof = json.loads((HERE / "cache" / "cache-receipt.json").read_text())
    except (OSError, ValueError):
        raise RuntimeError("staging receipt missing or unreadable; no rent") from None
    body = json.dumps(plan, sort_keys=True, separators=(",", ":")).encode()
    expected = {"state": "ready", "source_run": SOURCE_RUN, "volume_id": VOLUME_ID,
                "manifest_path": f"models/{plan['model_repo']}/{plan['model_revision']}/manifest.json",
                "manifest_sha256": hashlib.sha256(body).hexdigest(), "total_bytes": plan["total_bytes"] + len(body)}
    wrong = [k for k, v in expected.items() if not isinstance(proof, dict) or type(proof.get(k)) is not type(v) or proof[k] != v]
    if wrong:
        raise RuntimeError(f"staging receipt mismatch: {', '.join(wrong)}; no rent")
    fields = ("path", "bytes", "sha256")
    uploaded = proof.get("objects")
    if not isinstance(uploaded, list) or [[o.get(k) if isinstance(o, dict) else None for k in fields] for o in uploaded] != [[o[k] for k in fields] for o in plan["objects"]]:
        raise RuntimeError("staging receipt mismatch: objects; no rent")
    return proof


LISTING_SECONDS = 90  # for a file the pod has just written
CACHE_READ_SECRET = "LIUM_CACHE_ACCOUNT_READ_KEY"  # Read scope, whole account; never sent to a pod


def require_unattached(reader, text):
    """Lium lets several pods mount one volume, so every pod of the account counts."""
    for pod in list_pods(reader):
        if "volume" not in pod or pod["volume"] is not None and not isinstance(pod["volume"], dict):
            raise RuntimeError("unknown pod attachment; no rent")
        if pod["volume"] is not None and canonical_uuid(pod["volume"].get("id")) in (None, VOLUME_ID):
            raise RuntimeError(text)


def verify_new_volume(key, receipt):
    """The fill writes only to the detached volume this same run has created."""
    try:
        made = json.loads((HERE / "cache-receipt.json").read_text())
    except (OSError, ValueError):
        raise RuntimeError("no receipt of a created volume; no rent") from None
    run = os.environ.get("GITHUB_RUN_ID")
    if not isinstance(made, dict) or made.get("state") != "uploading" or made.get("fill") != "pod" or made.get("source_run") != run or made.get("volume_id") != VOLUME_ID:
        raise RuntimeError("volume was not created for this fill; no rent")
    rows = api("/volumes", key=key)
    own = [v for v in rows if isinstance(v, dict) and v.get("id") == VOLUME_ID] if isinstance(rows, list) else []
    if len(own) != 1 or any(own[0].get(k) != made.get(k) for k in ("name", "description", "created_at")):
        raise RuntimeError("created volume not found; no rent")
    if "pod" not in own[0] or own[0]["pod"] is not None:
        raise RuntimeError("created volume is attached elsewhere; no rent")
    require_unattached(key, "created volume is attached elsewhere; no rent")
    receipt["cache"] = {"state": "new_volume", "source_run": run}


def verify_cache(key, receipt):
    """Free check before any quote and again before the rent request.

    The staging receipt proves what was uploaded, the listing that it is still
    there. The pod itself compares the manifest and every SHA-256. All of it is
    read with the account-wide Read key: Lium asks for that visibility to list
    files, and the rental key sees only its own pods.
    """
    if VOLUME_ID is None:
        return
    reader = os.environ.get(CACHE_READ_SECRET)
    if not reader or reader == key:
        raise RuntimeError("separate account-wide read key required; no rent")
    receipt["cache"] = {"state": "not_verified"}
    if WORKLOAD == "cachefill":
        return verify_new_volume(reader, receipt)
    plan = cache_manifest()
    proof = staging_receipt(plan)
    rows = api("/volumes", key=reader)
    if not isinstance(rows, list):
        raise RuntimeError("invalid volume listing; no rent")
    own = [v for v in rows if isinstance(v, dict) and v.get("id") == VOLUME_ID]
    if len(own) != 1:
        raise RuntimeError("model cache volume not found; no rent")
    if "pod" not in own[0] or own[0]["pod"] is not None:
        raise RuntimeError("model cache volume is attached elsewhere; no rent")
    require_unattached(reader, "model cache volume is attached elsewhere; no rent")
    # The staging job's own name, and time left for a full rental hour and cleanup.
    if own[0].get("description") != f"GPU Lab Qwen4 cache pilot run {SOURCE_RUN} expires after 7 days":
        raise RuntimeError("not a volume of the staging job; no rent")
    created = utc(own[0]["created_at"])
    if created != utc(proof.get("created_at")) or utc(proof.get("expires_at")) != created + dt.timedelta(days=7):
        raise RuntimeError("staging receipt mismatch: dates; no rent")
    now = dt.datetime.now(dt.timezone.utc)
    if not created <= now + dt.timedelta(minutes=5) or now + dt.timedelta(hours=2) > created + dt.timedelta(days=7):
        raise RuntimeError("model cache volume expires too soon; no rent")
    root = f"models/{plan['model_repo']}/{plan['model_revision']}/"
    wanted = {o["path"]: o["bytes"] for o in plan["objects"]}
    found = {}
    for prefix in [root] + [path.rsplit("/", 1)[0] + "/" for path in wanted]:
        query = urllib.parse.urlencode({"prefix": prefix, "limit": 1000})
        page = api(f"/volumes/{VOLUME_ID}/files?{query}", key=reader)
        if not isinstance(page, dict) or not isinstance(page.get("files"), list) or page.get("next_cursor"):
            raise RuntimeError("incomplete model cache listing; no rent")
        found.update({f["name"]: f.get("size") for f in page["files"] if isinstance(f, dict) and isinstance(f.get("name"), str)})
    # The exact bytes stage_lium.py writes; the pod compares the content.
    wanted[root + "manifest.json"] = len(json.dumps(plan, sort_keys=True, separators=(",", ":")).encode())
    if any(found.get(path) != n for path, n in wanted.items()):
        raise RuntimeError("model cache incomplete; no rent")
    receipt["cache"] = {"state": "receipt_and_sizes_match", "source_run": SOURCE_RUN, "attachment_scope": "account",
                        "manifest_sha256": proof["manifest_sha256"], "objects": len(plan["objects"]), "bytes": plan["total_bytes"]}
    if WORKLOAD == "qwen4" and RUNTIME_SOURCE_RUN:
        verify_runtime_cache(reader,receipt,proof)


def verify_runtime_cache(reader, receipt, weight_proof):
    """Read-only proof of the separately sealed runtime for this exact pilot."""
    rc=load_module("runtime_cache",HERE.parent/"model_cache/runtime_cache.py")
    cache=load_module("model_cache",HERE.parent/"model_cache/cache.py")
    pins=json.loads((HERE/"pins.json").read_text())
    try:
        if RUNTIME_SOURCE_RUN!=PILOT_RUNTIME_RUN:raise ValueError("not exact successful append")
        rc.verify_weight_receipt(weight_proof,pins,cache,SOURCE_RUN,VOLUME_ID)
        proof=rc.read_bounded_json(HERE/"cache/runtime-cache-receipt.json",cache)
        rc.verify_runtime_receipt(proof,pins,RUNTIME_SOURCE_RUN,SOURCE_RUN,VOLUME_ID)
    except (OSError,ValueError,TypeError,KeyError):
        raise RuntimeError("runtime staging receipt missing or mismatched; no rent") from None
    query=urllib.parse.urlencode({"prefix":rc.RUNTIME_ROOT,"limit":1000})
    page=api(f"/volumes/{VOLUME_ID}/files?{query}",key=reader)
    if (not isinstance(page,dict) or not isinstance(page.get("files"),list) or page.get("folders")!=[]
            or page.get("next_cursor") is not None and page.get("next_cursor")!=""):
        raise RuntimeError("incomplete runtime cache listing; no rent")
    wanted={rc.ASSET_PATH:rc.ASSET_BYTES,rc.MANIFEST_PATH:len(rc.manifest_bytes(pins))};found={}
    for item in page["files"]:
        if cache.folder_entry(item,rc.ASSET_PATH):continue
        if (not isinstance(item,dict) or not isinstance(item.get("name"),str) or item["name"] in found
                or type(item.get("size")) is not int):
            raise RuntimeError("invalid or duplicate runtime cache object; no rent")
        found[item["name"]]=item["size"]
    if found!=wanted:raise RuntimeError("runtime cache incomplete or unexpected object; no rent")
    receipt["cache"]["runtime"]={"state":"receipt_and_sizes_match","source_run":RUNTIME_SOURCE_RUN,
                                  "volume_id":VOLUME_ID,"weight_source_run":SOURCE_RUN,
                                  "weight_manifest_sha256":proof["weight_manifest_sha256"],
                                  "bytes":rc.ASSET_BYTES,"sha256":rc.ASSET_SHA,
                                  "manifest_sha256":proof["manifest_sha256"],
                                  "checked_utc":dt.datetime.now(dt.timezone.utc).isoformat()}


def volume_attached(status):
    """False while the provider has not reported a volume; a wrong one raises."""
    if VOLUME_ID is None:
        return True
    volume = status.get("volume")
    if volume is None:
        return False
    if not isinstance(volume, dict) or volume.get("id") != VOLUME_ID:
        raise RuntimeError("wrong volume attached")
    return True


def dryrun_payload(pubkey, run_id):
    # Explicit true, never use this endpoint to provision a paid rental.
    # Actual Spot nodes use their listed prices in the default rental mode.
    # Backups and migration default to true in OpenAPI; disable both.
    return {"dry_run": True, "pod_name": pod_name(run_id), "user_public_key": pubkey,
            "gpu_type": TARGET_GPU if WORKLOAD in PICKED_GPU else "RTX 4090", "gpu_count": 1,
            "min_vram_gb": 12 if WORKLOAD in PICKED_GPU else 24, "min_ram_gb": MIN_ALLOC_RAM, "min_disk_gb": MIN_DISK,
            "min_download_mbps": MIN_DOWN, "max_price_per_gpu_hour": MAX_PRICE,
            "termination_hours": 1, "enable_backups": False,
            "move_on_failed_start": False} | volume_field()


def dryrun_quotes(response):
    if (not isinstance(response, dict) or response.get("success") is not True
            or response.get("dry_run") is not True or response.get("pod_id") is not None):
        raise RuntimeError("unexpected dry-run response; do not rent")
    selected = response.get("selected_executor")
    alternatives = response.get("alternatives_considered")
    if not isinstance(selected, dict) or not isinstance(alternatives, list):
        raise RuntimeError("dry-run candidate receipt missing")
    rows = [{"id": selected.get("id"), "price_per_hour": response.get("price_per_hour")}]
    rows.extend(alternatives)
    quotes = {}
    for row in rows:
        try:
            node = str(uuid.UUID(row["id"]))
            price = row["price_per_hour"]
        except (KeyError, ValueError, TypeError, AttributeError):
            raise RuntimeError("invalid native candidate receipt") from None
        if not valid_price(price):
            continue
        if node in quotes and quotes[node] != price:
            raise RuntimeError("conflicting native quote")
        quotes[node] = price
    return quotes


def remember_unexpected_dry_run(receipt, path, values, from_response=False):
    """Persist observed canonical IDs before any later read or exception."""
    if receipt is None:
        return
    known = set(receipt.get("unexpected_dry_run_pods", []))
    invalid = False
    for value in values:
        try:
            known.add(str(uuid.UUID(value)))
        except (ValueError, TypeError, AttributeError):
            invalid = True
    if known:
        receipt["unexpected_dry_run_pods"] = sorted(known)
    if from_response or invalid:
        receipt["unexpected_dry_run_response"] = True
    save_receipt(receipt, path)


def set_dry_run_unknown(receipt, path, unknown):
    """Saved as True before the POST, so even a killed controller leaves it.

    Cleared only by a valid dry-run reply or an explicit known refusal.
    """
    if receipt is not None:
        receipt["dry_run_outcome_unknown"] = unknown
        save_receipt(receipt, path)


def refuse_dry_run_pod(key, name, receipt=None, path=None):
    """Stop before any further POST if a dry run left a pod in the account."""
    own = [r["id"] for r in list_pods(key) if r["pod_name"] == name]
    if own:
        remember_unexpected_dry_run(receipt, path, own)
        raise RuntimeError("dry run created a pod; do not rent")


def call_time(end):
    """Time limit of one request in a search that stops at `end`, if there is one."""
    if end is None:return {}
    left=min(CALL_S,end-time.monotonic())
    if left<=0:raise RuntimeError("search time spent; no rent")
    return {"timeout":left}

def image_answer(estimate):
    """Why an image was refused: only known fields, flags and numbers."""
    estimate=estimate if isinstance(estimate,dict) else {}
    flag=lambda k:estimate[k] if type(estimate.get(k)) is bool else None
    seconds=estimate.get("estimated_seconds")
    return {"cached":flag("is_cached_template"),"estimated_s":seconds if finite_number(seconds) else None,
            "slow_node":flag("is_slow_machine"),"expected_size":estimate.get("docker_image_size")==6491891139}

def image_start_cost(offer, seconds):
    """What a missing image costs at most: the pull is paid and bounded by the boot limit."""
    boot=60*(BIREFNET_BOOT_MINUTES if WORKLOAD=="birefnet" else QWEN_BOOT_MINUTES)
    return {"name":IMAGE_RULE[WORKLOAD],"image_cached":False,"paid_transfer_bytes":IMAGE_BYTES,
            "estimated_seconds":seconds,"limit_seconds":IMAGE_START_S,"slow_node":False,"boot_limit_seconds":boot,
            "max_start_usd":round(offer["selected_price"]*boot/3600,4),
            "max_rental_usd":offer["selected_price"]}  # the provider removes the pod after an hour at the latest

def missing_image_allowed():
    """Owner's rule of 2027-01-02: a missing image is fine if the provider promises a fast start."""
    return WORKLOAD in IMAGE_RULE and TARGET_TIER=="secure"

def allocation_answer(allocation, gpu_count):
    """The offered share of a node against what we need: our numbers and its numbers."""
    allocation=allocation if isinstance(allocation,dict) else {}
    number=lambda k:allocation[k] if type(allocation.get(k)) in (int,float) and 0<=allocation[k]<=10**9 else None
    need={"ram_gb":MIN_ALLOC_RAM,"local_volume_gb":MIN_DISK,"storage_gb":QWEN_CONTAINER_GB if WORKLOAD=="qwen4" else MIN_DISK}
    got={k:number(k) for k in (*need,"share")}
    short=[k for k,least in need.items() if not at_least(got[k],least)]
    # storage_gb is the limit of the container's own filesystem, null when the
    # node cannot impose one; local_volume_gb is the volume at /root
    # (JobQuoteAllocation in https://lium.io/api/openapi.json). Qwen4 keeps
    # everything in /root, and the pod checks that mount and its free space.
    unknown=WORKLOAD=="qwen4" and TARGET_TIER=="secure" and "storage_gb" in allocation and allocation["storage_gb"] is None and "local_volume_gb" not in short
    if unknown:short.remove("storage_gb")
    share=1/gpu_count
    if got["share"] is None or not math.isclose(got["share"],share,rel_tol=1e-6,abs_tol=0):short.append("share")
    return {"offered":got,"needed":need|{"share":round(share,6)},"failed":short}|({"container_limit":"not stated","data_on":"local volume"} if unknown else {})

def verify_cached_image(offer, key, receipt, end=None):
    """The tested CUDA12.8 image is >2GB: reject an unknown billable cold pull.
    Secure BiRefNet and Qwen4 also accept an image that is not on the node:
    start estimated within IMAGE_START_S, node not called slow.
    Default-image API is keyed by exact full GPU name and driver; every
    image needs the exact provider estimate. That is an estimate, not a
    guarantee; actual boot remains bounded.
    """
    gpu=offer["gpu_model"]
    full=("NVIDIA GeForce " if re.match(r"RTX [0-9]{4}(?! Ada)",gpu) else "NVIDIA ")+gpu
    driver=offer.get("gpu_driver")
    if not isinstance(driver,str) or not re.fullmatch(r"[0-9]+\.[0-9]+\.?[0-9]*",driver):
        raise RuntimeError("unknown driver for default image check")
    q=urllib.parse.urlencode({"gpu_model":full,"driver_version":driver})
    defaults=api("/executors/default-docker-image?"+q,key=key,**call_time(end))
    if not isinstance(defaults,list) or not defaults or not all(isinstance(x,dict) for x in defaults):
        raise RuntimeError("default image unverified; no rent")
    # Default-image metadata (including pre_pull=False) does not prove a
    # cached image or free pull. Require the exact provider estimate always.
    default=any(x.get("docker_image")=="daturaai/pytorch" and x.get("docker_image_tag")==TAG for x in defaults)
    q=urllib.parse.urlencode({"template_id":TEMPLATE,"executor_id":offer["id"]})
    estimate=api("/executors/deployment-estimate?"+q,key=key,**call_time(end))
    cached=estimate.get("is_cached_template") if isinstance(estimate,dict) else None
    known=cached is True or cached is False and missing_image_allowed()
    if not known or estimate.get("docker_image_size")!=6491891139 or not finite_number(estimate.get("estimated_seconds")) or not 0<=estimate["estimated_seconds"]<=IMAGE_START_S or estimate.get("is_slow_machine") is not False:
        if receipt is not None:receipt["image_preflight"]={"mode":"cache_not_verified","image_bytes":6491891139,"matches_default":default,"provider_answer":image_answer(estimate)}
        raise RuntimeError("6.49GB template not verified cached; no rent")
    info={"mode":"provider_reports_cached_template" if cached else "provider_estimates_image_start","image_bytes":6491891139,"deployment_estimated_s":estimate["estimated_seconds"],"matches_default":default,"cache_guarantee":False}
    if not cached:info["rule"]=image_start_cost(offer,estimate["estimated_seconds"])
    if receipt is not None:
        receipt["image_preflight"]=info|{"node":offer["id"],"template":TEMPLATE,"tag":TAG,"checked_utc":dt.datetime.now(dt.timezone.utc).isoformat()}
    print("Image preflight:",json.dumps(info,allow_nan=False),flush=True)

def secure_node_quotes(matching,key,receipt,receipt_path=None):
    """Exact-node pricing GET, not a rent-by-spec alternative selection.

    Official GET /executors/{id}/quote returns the actual per-pod allocation
    and one-hour line items; it does NOT reserve capacity. Fresh catalogue
    eligibility, authenticated cache estimate and named rent's own checks all
    still apply. The number of free candidates and SEARCH_S bound the time;
    when it is spent, nodes found so far are used and the rest are not asked.
    Returns every usable (offer, image proof, quote).
    """
    if not exact_quotes():
        raise RuntimeError("secure BiRefNet or Qwen4 only")
    limit=QWEN_NODES if WORKLOAD=="qwen4" else 3
    end=time.monotonic()+SEARCH_S
    confirmed=[]
    diagnostics=[]
    if receipt is not None:receipt["exact_node_quote_candidates"]=diagnostics
    fixed_reasons={
        "exact quote identity unverified","exact quote cost unverified","quote lines missing",
        "compute line unverified","unexpected additional charges","exact quote resources unverified",
        "unknown driver for default image check","default image unverified; no rent",
        "6.49GB template not verified cached; no rent","search time spent; no rent",
    }
    def record_diagnostics():
        print("Exact read-only node quote candidates:",json.dumps(diagnostics,allow_nan=False),flush=True)
    for number,n in enumerate(sorted(matching,key=offer_order)[:limit],1):
        node=canonical_uuid(n.get("id"))
        # The Qwen4 log is public and needs no node identity.
        name={"candidate":number} if WORKLOAD=="qwen4" else {"node":node}
        temp={};share=None
        if node is None or n.get("tier")!="secure" or list(rejections(n)):
            raise RuntimeError("invalid secure catalogue node")
        if time.monotonic()>=end:
            diagnostics.append({**name,"status":"not_asked","reason":"search time spent; no rent"})
            continue
        phase="quote_api"
        try:
            q=urllib.parse.urlencode({"hours":1,"gpu_count":1,"template_id":TEMPLATE})
            quote=api(f"/executors/{node}/quote?"+q,key=key,**call_time(end))
            phase="quote_identity"
            if not isinstance(quote,dict) or canonical_uuid(quote.get("executor_id"))!=node or type(quote.get("gpu_count")) is not int or quote["gpu_count"]!=1 or not finite_number(quote.get("hours")) or quote["hours"]!=1:
                raise RuntimeError("exact quote identity unverified")
            phase="quote_cost"
            rate,total=quote.get("price_per_hour"),quote.get("total_usd")
            if not valid_price(rate) or not valid_price(total) or not math.isclose(rate,total,rel_tol=0,abs_tol=1e-8):
                raise RuntimeError("exact quote cost unverified")
            lines=quote.get("lines")
            if not isinstance(lines,list) or not all(isinstance(x,dict) for x in lines):raise RuntimeError("quote lines missing")
            compute=[x for x in lines if x.get("item")=="compute"]
            extras=[x for x in lines if x.get("item")!="compute"]
            if len(compute)!=1 or compute[0].get("unit")!="hour" or not all(finite_number(compute[0].get(k)) for k in ("rate_usd","quantity","amount_usd")) or compute[0]["quantity"]!=1 or not math.isclose(compute[0]["rate_usd"],rate,rel_tol=0,abs_tol=1e-8) or not math.isclose(compute[0]["amount_usd"],total,rel_tol=0,abs_tol=1e-8):
                raise RuntimeError("compute line unverified")
            if any(x.get("item") not in ("volume","backup","egress") or not finite_number(x.get("quantity")) or x["quantity"]!=0 or x.get("amount_usd") not in (0,None) for x in extras):
                raise RuntimeError("unexpected additional charges")
            phase="quote_allocation"
            allocation=quote.get("allocation")
            share=allocation_answer(allocation,n["gpu_count"])
            if share["failed"]:
                raise RuntimeError("exact quote resources unverified")
            phase="image_cache"
            candidate={**n,"catalogue_price":n["selected_price"],"selected_price":rate}
            verify_cached_image(candidate,key,temp,end)
            confirmed.append((candidate,temp["image_preflight"],{"mode":"exact_node_get","hours":1,"gpu_count":1,"total_usd":total,"allocated_ram_gb":allocation["ram_gb"],"allocated_local_volume_gb":allocation["local_volume_gb"],"allocated_storage_gb":allocation["storage_gb"],"reservation":False}|({"volume_checked":False,"container_limit":"not stated" if allocation["storage_gb"] is None else "stated","data_on":"local volume, free space not measured yet"} if WORKLOAD=="qwen4" else {})))
            diagnostics.append({**name,"status":"usable","rate":rate})
        except LiumAPIError as err:
            # diagnostic() retains only the sanitized provider status/code/ID.
            diagnostics.append({**name,"status":"rejected","phase":phase,"reason":"provider HTTP refusal",**err.diagnostic()})
            if err.status in (401,403):
                record_diagnostics()
                raise
        except (RuntimeError,ValueError,TypeError,KeyError,urllib.error.URLError,TimeoutError) as err:
            # Only known local constant messages; never remote response text.
            reason=str(err) if type(err) is RuntimeError and str(err) in fixed_reasons else type(err).__name__
            answer=temp.get("image_preflight",{}).get("provider_answer")
            extra={"image":answer} if answer else {"allocation":share} if phase=="quote_allocation" and share else {}
            diagnostics.append({**name,"status":"rejected","phase":phase,"reason":reason}|extra)
        # Kept even if the step is stopped from outside.
        if receipt is not None and receipt_path is not None:save_receipt(receipt,receipt_path)
    record_diagnostics()
    if not confirmed:raise RuntimeError("no exact secure GPU quote with verified allocation and cached image; no rent")
    return sorted(confirmed,key=lambda x:offer_order(x[0]))

def exact_quotes():
    """Secure nodes that are asked one by one instead of through a dry run."""
    return WORKLOAD in ("birefnet","qwen4") and TARGET_TIER=="secure"

def secure_birefnet_node_quote(matching,key,receipt,receipt_path=None):
    chosen,cache,info=secure_node_quotes(matching,key,receipt,receipt_path)[0]
    receipt={} if receipt is None else receipt
    receipt.update(image_preflight=cache,exact_node_quote=info)
    print("Exact read-only node quote:",json.dumps(info,allow_nan=False),flush=True)
    cold_gate(chosen,receipt)
    return chosen

def named_nodes(variable):
    nodes = os.getenv(variable, "").split()
    if len(nodes) > 8 or any(canonical_uuid(n) != n for n in nodes):
        raise SystemExit(f"{variable} must be at most 8 exact UUIDs; no rent")
    return set(nodes)


def skipped_nodes():
    """Machines a person named in the launch, for example with a slow volume."""
    return named_nodes("QWEN_SKIP_NODES")


def proven_nodes():
    """Machines a person named because they have copied the whole model before."""
    nodes = named_nodes("QWEN_PROVEN_NODES")
    if nodes & SKIP_NODES:
        raise SystemExit("a node is both proven and skipped; no rent")
    return nodes


def select_live_offer(pubkey, run_id, attempt, excluded, key, receipt=None, receipt_path=None, explain=False):
    # Native dry run confirms real pod-sized resources and server-side live
    # feasibility; cross-check exact model/24 GB/driver with public catalogue.
    feed = api("/public/v1/nodes")
    candidates = candidate_offers(feed)
    if explain:
        report_catalogue(feed, receipt)
    if not candidates:
        raise RuntimeError("no qualifying catalogue offer; no rent")
    excluded = excluded | SKIP_NODES
    matching = [n for n in candidates if n["id"] not in excluded]
    if not matching:
        raise RuntimeError("no fresh eligible catalogue offer; no rent")
    if exact_quotes():
        chosen=(secure_qwen_node_quote if WORKLOAD=="qwen4" else secure_birefnet_node_quote)(matching,key,receipt,receipt_path)
        refuse_dry_run_pod(key,pod_name(run_id),receipt,receipt_path)
        return chosen
    try:
        # Official SDK deliberately omits Idempotency-Key on a dry run.
        # Default mode also quotes actual Spot nodes at their listed price.
        payload = dryrun_payload(pubkey, run_id)
        if payload.get("dry_run") is not True:
            raise RuntimeError("native quote must be a dry run")
        set_dry_run_unknown(receipt, receipt_path, True)
        response = api("/executors/rent-by-spec", "POST", payload, key)
    except LiumAPIError as err:
        if err.unexpected_response:
            remember_unexpected_dry_run(receipt, receipt_path, err.unexpected_ids, from_response=True)
            raise
        if (err.status, err.code) in DRY_RUN_REFUSALS:
            set_dry_run_unknown(receipt, receipt_path, False)
        print("Dry run response:", json.dumps(err.diagnostic()), flush=True)
        if err.status == 409 and err.code == "no_executor_matches_spec":
            refuse_dry_run_pod(key, pod_name(run_id), receipt, receipt_path)
        raise
    if isinstance(response, dict) and response.get("pod_id") is not None:
        remember_unexpected_dry_run(receipt, receipt_path, [response["pod_id"]], from_response=True)
        raise RuntimeError("native dry-run returned a pod; do not rent")
    quotes = dryrun_quotes(response)
    set_dry_run_unknown(receipt, receipt_path, False)
    refuse_dry_run_pod(key, pod_name(run_id), receipt, receipt_path)
    report_native(feed, matching, quotes, canonical_uuid(response["selected_executor"].get("id")), receipt)
    if WORKLOAD == "birefnet":
        selected = canonical_uuid(response["selected_executor"].get("id"))
        matching = [n for n in matching if n["id"] == selected]
    confirmed = [{**n, "catalogue_price": n["selected_price"],
                  "selected_price": quotes[n["id"]]} for n in matching if n["id"] in quotes]
    if not confirmed:
        raise RuntimeError("no provider-confirmed exact GPU offer; no rent" if WORKLOAD in PICKED_GPU else "no provider-confirmed exact 4090 offer; no rent")
    if WORKLOAD == "qwen4":
        return qwen_ready_offer(confirmed, key, receipt)
    chosen=min(confirmed, key=offer_order)
    if WORKLOAD in PICKED_GPU:verify_cached_image(chosen,key,receipt)
    return chosen


def qwen_ready_offer(confirmed, key, receipt):
    """Cheapest of up to three nodes that already hold the image and pass the gate."""
    receipt = {} if receipt is None else receipt
    refusal = None
    for offer in sorted(confirmed, key=offer_order)[:3]:
        receipt.pop("image_preflight", None)  # never the answer for another node
        try:
            verify_cached_image(offer, key, receipt)
            cold_gate(offer, receipt)
            return offer
        except LiumAPIError:
            raise
        except RuntimeError as err:  # our own fixed texts
            refusal = err
    raise refusal


def refresh_image(offer, key, receipt):
    """Ask again when the proof for this node is missing or too old; no answer, no rent."""
    if image_evidence(offer, receipt) is None:
        receipt.pop("image_preflight", None)
        verify_cached_image(offer, key, receipt)


def secure_qwen_node_quote(matching, key, receipt, receipt_path=None):
    """Cheapest usable node, of all that were asked, that also passes the gate."""
    receipt = {} if receipt is None else receipt
    refusal = None
    for offer, image, info in secure_node_quotes(matching, key, receipt, receipt_path):
        receipt.update(image_preflight=image, exact_node_quote=info)
        print("Exact read-only node quote:", json.dumps(info, allow_nan=False), flush=True)
        try:
            refresh_image(offer, key, receipt)
            cold_gate(offer, receipt)
            return offer
        except LiumAPIError:
            raise
        except RuntimeError as err:  # our own fixed texts
            refusal = err
    raise refusal


def image_evidence(offer, receipt):
    """The fresh provider answer about our image on exactly this node, or None."""
    seen = receipt.get("image_preflight")
    modes = ("provider_reports_cached_template",) + (("provider_estimates_image_start",) if missing_image_allowed() else ())
    if not isinstance(seen, dict) or seen.get("mode") not in modes:
        return None
    wanted = {"mode": seen["mode"], "image_bytes": 6491891139,
              "node": offer["id"], "template": TEMPLATE, "tag": TAG}
    if any(seen.get(k) != v for k, v in wanted.items()):
        return None
    try:
        age = (dt.datetime.now(dt.timezone.utc) - utc(seen["checked_utc"])).total_seconds()
    except (KeyError, TypeError, ValueError, AttributeError):
        return None
    return wanted | {"checked_utc": seen["checked_utc"]} if 0 <= age <= IMAGE_EVIDENCE_S else None


def cold_manifest(offer, receipt):
    """Everything the paid hour has to move, in the format of gpulab/cold_gate.py."""
    bench = load_module("qwen_bench", HERE / "bench.py")
    plan = cache_manifest()
    pins = json.loads((HERE / "pins.json").read_text())
    runtime = f"llama-{pins['llama_tag']}-bin-ubuntu-cuda-12.8-x64.tar.gz"
    scope = f"lium node {offer['id']}, template {TEMPLATE}, image tag {TAG}"
    cache = receipt.get("cache") or {}
    # The pod still compares every SHA-256 while copying.
    verified = (cache.get("state") == "receipt_and_sizes_match" and cache.get("source_run") == SOURCE_RUN
                and cache.get("bytes") == plan["total_bytes"])
    artifacts = [{"id": o["name"], "kind": "weight", "source": "volume", "bytes": o["bytes"], "sha256": o["sha256"],
                  "proof": {"verified": verified, "sha256": o["sha256"], "bytes": o["bytes"], "scope": scope,
                            "source": "volume", "receipt": f"staging run {SOURCE_RUN}"}} for o in plan["objects"]]
    rc=load_module("runtime_cache",HERE.parent/"model_cache/runtime_cache.py")
    # Supplying or requiring a runtime proof makes this a volume-only path.
    # An absent/stale/moved proof remains an explicitly UNVERIFIED artifact,
    # never silently downgraded into the formerly approved cold dependency.
    runtime_required=bool(RUNTIME_SOURCE_RUN) or VOLUME_ID==rc.VOLUME_ID or SOURCE_RUN==rc.SOURCE_RUN
    runtime_proof=cache.get("runtime")
    if runtime_required:
        obj=rc.runtime_object(pins)
        expected={"state":"receipt_and_sizes_match","source_run":RUNTIME_SOURCE_RUN,
                  "volume_id":VOLUME_ID,"weight_source_run":SOURCE_RUN,
                  "weight_manifest_sha256":rc.WEIGHT_SHA,
                  "bytes":obj.size,"sha256":obj.digest,
                  "manifest_sha256":hashlib.sha256(rc.manifest_bytes(pins)).hexdigest()}
        try:
            age=(dt.datetime.now(dt.timezone.utc)-utc(runtime_proof["checked_utc"])).total_seconds()
        except (KeyError,TypeError,ValueError,AttributeError):
            age=-1
        verified_runtime=(verified and cache.get("manifest_sha256")==rc.WEIGHT_SHA and
                          VOLUME_ID==rc.VOLUME_ID and SOURCE_RUN==rc.SOURCE_RUN and
                          RUNTIME_SOURCE_RUN==PILOT_RUNTIME_RUN and
                          isinstance(runtime_proof,dict) and
                          all(type(runtime_proof.get(k)) is type(v) and runtime_proof[k]==v for k,v in expected.items()) and
                          0<=age<=IMAGE_EVIDENCE_S)
        artifacts.append({"id":obj.name,"kind":"dependency","source":"volume","bytes":obj.size,"sha256":obj.digest,
                          "proof":{"verified":verified_runtime,"sha256":obj.digest,"bytes":obj.size,"scope":scope,
                                   "source":"volume","receipt":f"runtime append run {RUNTIME_SOURCE_RUN}"}})
    else:
        artifacts.append({"id": runtime, "kind": "dependency", "source": "cold", "bytes": bench.RUNTIME_BYTES,
                          "sha256": pins["binaries"][runtime]})
    image = image_evidence(offer, receipt)
    pull = receipt["image_preflight"].get("rule") if image else None
    lock = {"template": TEMPLATE, "image_tag": TAG, "image_evidence": image, "image_start_rule": pull,
            "runtime_run": RUNTIME_SOURCE_RUN,
            "artifacts": [[a["id"],a["source"],a["bytes"],a["sha256"],a.get("proof")] for a in artifacts]}
    speed = offer.get("network_download_mbps")
    return {
        "scope": scope, "target_seconds": TARGET_MINUTES * 60, "inventory_complete": True,
        "inventory_lock_sha256": hashlib.sha256(json.dumps(lock, sort_keys=True).encode()).hexdigest(),
        "cold_fallback_disabled": True, "artifacts": artifacts,
        # Nothing is transferred for an image the provider reports on this node.
        # That is a report, not a guarantee, and the start is paid, so the boot
        # limit is in the reserve. Without the evidence the gate blocks.
        # An image that is not on the node is a paid pull, never "not applicable".
        "not_applicable": ["image"] if image and not pull else [],
        **({"image_start_rule": pull | {"scope": scope}} if pull else {}),
        # The catalogue's estimate for this node, not our measurement; the gate plans with 60%.
        "measured_mbps": {"cold": {"mbps": int(speed) if finite_number(speed) else None, "scope": scope,
                                   "receipt": "provider catalogue estimate, not measured by us"}},
        # The volume's speed is unknown until the first copy, so its limit counts.
        # Runtime and weights are separate, bounded mount copies. Charge both
        # full hard limits, not a forecast; retain the 60s install reserve too
        # for archive extraction/CLI startup rather than double-purpose it.
        "volume_trial": {"mode":"first_measurement",
                         "hard_cap_seconds":bench.COPY_LIMIT_S+(bench.RUNTIME_LIMIT_S if runtime_required else 0),
                         "cleanup_on_timeout":True},
        "reserve_seconds": {"load": QWEN_BOOT_MINUTES*60 + bench.RUNTIME_LIMIT_S + bench.LOAD_LIMIT_S,
                            "inference":bench.INFERENCE_MIN_S,"cleanup":600}}


def birefnet_manifest(offer, receipt):
    """The paid quarter of an hour of BiRefNet in the same format."""
    items = load_module("birefnet_fetch", HERE / "fetch.py").ITEMS
    wheels = load_module("birefnet_wheels", HERE / "fetch_wheels.py").preflight()
    scope = f"lium node {offer['id']}, template {TEMPLATE}, image tag {TAG}"
    artifacts = [{"id": name, "kind": "weight", "source": "cold", "bytes": size, "sha256": sha} for name, _, size, sha in items]
    artifacts += [{"id": w["filename"], "kind": "dependency", "source": "cold", "bytes": w["bytes"], "sha256": w["sha256"]} for w in wheels]
    image = image_evidence(offer, receipt)
    pull = receipt["image_preflight"].get("rule") if image else None
    lock = {"template": TEMPLATE, "image_tag": TAG, "image_evidence": image, "image_start_rule": pull, "artifacts": artifacts}
    speed = offer.get("network_download_mbps")
    return {
        "scope": scope, "target_seconds": TARGET_MINUTES * 60, "inventory_complete": True,
        "inventory_lock_sha256": hashlib.sha256(json.dumps(lock, sort_keys=True).encode()).hexdigest(),
        "cold_fallback_disabled": True, "artifacts": artifacts,
        # An image that is not on the node is a paid pull, never "not applicable".
        "not_applicable": ["image"] if image and not pull else [],
        **({"image_start_rule": pull | {"scope": scope}} if pull else {}),
        "measured_mbps": {"cold": {"mbps": int(speed) if finite_number(speed) else None, "scope": scope,
                                   "receipt": "provider catalogue estimate, not measured by us"}},
        "reserve_seconds": {"load": BIREFNET_BOOT_MINUTES*60, "inference": BIREFNET_WORK_S, "cleanup": BIREFNET_CLEANUP_S}}


def cold_gate(offer, receipt):
    """Last free decision before a rent request: too much to move means no rent."""
    report = load_module("cold_gate", HERE.parent / "gpulab" / "cold_gate.py").evaluate((birefnet_manifest if WORKLOAD == "birefnet" else cold_manifest)(offer, receipt))
    receipt["cold_gate"] = report
    print("Cold transfer gate:", json.dumps(report, allow_nan=False), flush=True)
    if report["allow_paid_pod"] is not True:
        raise RuntimeError("cold transfer gate refused: " + ", ".join(report["reasons"]) + "; no rent")


def validate_template(rows):
    selected = [x for x in rows if x.get("id") == TEMPLATE]
    if len(selected) != 1 or selected[0].get("docker_image") != "daturaai/pytorch" or selected[0].get("docker_image_tag") != TAG:
        raise RuntimeError("template changed; no rental")


def parse_ssh(command):
    """Recognize only SSH, port, optional host-key alias, and root@IPv4."""
    words = shlex.split(command)
    if not words or words.pop(0) != "ssh":
        raise ValueError("unexpected connection command")
    port, host = None, None
    while words:
        w = words.pop(0)
        if w == "-p" and words and port is None:
            port = int(words.pop(0))
        elif w == "-o" and words and re.fullmatch(r"HostKeyAlias=lium-[a-zA-Z0-9-]+", words[0]):
            words.pop(0)
        elif w.startswith("root@") and host is None:
            host = str(ipaddress.IPv4Address(w[5:]))
            if not ipaddress.ip_address(host).is_global:
                raise ValueError("not a public endpoint")
        else:
            raise ValueError("unexpected SSH argument")
    if host is None or port is None or not 1 <= port <= 65535:
        raise ValueError("missing SSH host/port")
    return host, port


def safe_extract(raw, dest):
    if len(raw) > MAX_ARTIFACT:
        raise ValueError("compressed result too large")
    size = 0
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:gz") as t:
        for member in t:
            path = Path(member.name)
            if member.isdir() and path == Path("results"):
                continue
            if (not member.isfile() or path.parent != Path("results")
                    or not re.fullmatch(r"[a-zA-Z0-9_.-]+", path.name)):
                raise ValueError("unexpected result entry")
            size += member.size
            if size > MAX_ARTIFACT:
                raise ValueError("results too large")
            out = dest / path.name
            if out.exists():
                raise ValueError("duplicate result entry")
            out.write_bytes(t.extractfile(member).read())


def replace_results(raw, dest):
    """Validate a whole snapshot first, then replace files from older ones."""
    with tempfile.TemporaryDirectory(prefix=".snapshot-", dir=dest) as staging:
        staging = Path(staging)
        safe_extract(raw, staging)
        files = sorted(staging.iterdir())
        if WORKLOAD in STANDALONE and any(f.name not in workload_results() for f in files):
            raise ValueError("unexpected standalone telemetry file")
        if any(f.name in OWN_FILES for f in files):
            raise ValueError("pod result uses a controller file name")
        for f in files:
            f.replace(dest / f.name)
    return len(files)


def mark(receipt, stage, **fields):
    """Controller timeline, printed and kept in the receipt; never raises."""
    try:
        now = dt.datetime.now(dt.timezone.utc)
        rows = receipt.setdefault("timeline", [])
        first = utc(rows[0]["utc"]) if rows else now
        row = {"stage": stage, "utc": now.isoformat(), "elapsed_s": round((now - first).total_seconds(), 1), **fields}
        rows.append(row)
        print("Stage:", json.dumps(row), flush=True)
    except Exception:
        pass


class Telemetry:
    """Copy results from the pod during the run and once more before deletion.

    complete: the last copy was made after the remote run had ended.
    partial: some copy was saved, but the run or the last copy was cut short.
    unavailable: nothing could be copied.
    A failed copy never raises: deletion must not depend on it.
    """

    def __init__(self, ssh, receipt):
        self.ssh = ssh
        self.receipt = receipt
        self.closed = False
        self.shown = 0
        self.info = receipt["telemetry"] = {"status": "unavailable", "snapshots": 0, "failed_copies": 0}

    def copy(self, timeout):
        """Return True only for a consistent archive."""
        try:
            with tempfile.TemporaryFile() as transfer:
                rc = subprocess.run(self.ssh + [f"tar -czf - -C {REMOTE} results"], env=child_env(),
                                    stdout=transfer, stderr=subprocess.DEVNULL, timeout=timeout,
                                    preexec_fn=limit_file).returncode
                # GNU tar returns 1 if a log grew while read; the archive is valid.
                if rc not in (0, 1) or (WORKLOAD in STANDALONE and rc != 0):
                    raise RuntimeError("remote tar failed")
                transfer.seek(0)
                raw = transfer.read(MAX_ARTIFACT + 1)
            files = replace_results(raw, RESULTS)
            manifest = aloma_manifest(RESULTS) if WORKLOAD in STANDALONE else None
        except Exception as err:
            self.info["failed_copies"] += 1
            self.info["last_error"] = type(err).__name__
            self.save()
            return False
        self.info.update(status="partial", snapshots=self.info["snapshots"] + 1, files=files,
                         last_copy_utc=dt.datetime.now(dt.timezone.utc).isoformat())
        if manifest is not None:
            self.info["manifest"] = manifest
        self.save()
        return rc == 0

    def show_output(self):
        """Echo new Qwen4/BiRefNet output into the job log; works even if copies fail.

        Pod text is untrusted: JSON escaping keeps it on one prefixed line and
        "##[" is broken up, so it cannot act as an Actions workflow command.
        """
        if WORKLOAD not in TIERED:
            return
        try:
            path = RESULTS / "remote.log"
            if not path.is_file():
                return
            # The last item is empty or a line still being written.
            lines = path.read_text(errors="replace").split("\n")[:-1]
            for line in lines[self.shown:MAX_LOG_LINES]:
                self.shown += 1
                try:
                    text = json.dumps(json.loads(line))
                except ValueError:
                    text = json.dumps(line)
                print("Pod:", text[:MAX_LOG_CHARS].replace("##[", "# #["), flush=True)
        except Exception as err:
            print("Pod output:", type(err).__name__, flush=True)

    def finish(self, run_ended, timeout=45, attempts=2):
        """Last copy before deletion, bounded in time and made only once."""
        if self.closed:
            return
        self.show_output()
        for attempt in range(attempts):
            if self.copy(timeout):
                if run_ended:
                    self.info["status"] = "complete"
                break
            if attempt + 1 < attempts:
                time.sleep(5)
        self.closed = True
        self.save()

    def save(self):
        try:
            save_receipt(self.receipt)
        except OSError as err:
            print("Telemetry receipt:", type(err).__name__, flush=True)


def prove_listing(ssh, receipt):
    """Before 33 GB: the pod writes 512 bytes and Lium must list exactly them.

    The upload API answered 404 for volumes that exist. If the listing does the
    same for a file written by a pod, the volume could never become ready, so
    the rental ends here. The Read key stays on this runner.
    """
    fill, cache = load_module("cache_fill", HERE / "fill.py"), load_module("model_cache", HERE / "cache.py")
    done = subprocess.run(ssh + [f"timeout 60 bash {REMOTE}/run.sh marker 60"], env=child_env(),
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=75)
    if done.returncode:
        raise RuntimeError("small write to the volume failed; no download")
    mark(receipt, "marker_written")
    reader = os.environ.get(CACHE_READ_SECRET)
    query = urllib.parse.urlencode({"prefix": fill.MARKER.rsplit("/", 1)[0] + "/", "limit": 1000})
    end = time.monotonic() + LISTING_SECONDS
    proof = receipt["listing_proof"] = {"state": "not_listed", "polls": 0}
    while True:
        proof["polls"] += 1
        try:
            page = api(f"/volumes/{VOLUME_ID}/files?{query}", key=reader)
        except LiumAPIError as err:
            proof["last_status"] = err.status
            save_receipt(receipt)
            if err.status != 404:
                raise
        else:
            proof["last_status"] = 200
            if not isinstance(page, dict) or not isinstance(page.get("files"), list) or page.get("next_cursor"):
                raise RuntimeError("incomplete listing of the small file; no download")
            files = [f for f in page["files"] if not cache.folder_entry(f, fill.MARKER)]
            if files:
                file = files[0]
                if len(files) != 1 or not isinstance(file, dict) or file.get("name") != fill.MARKER or type(file.get("size")) is not int or file["size"] != len(fill.MARK):
                    raise RuntimeError(f"small file is listed differently: {cache.describe_entries(files, fill.MARKER)}; no download")
                proof["state"] = "listed"
                mark(receipt, "marker_listed", polls=proof["polls"])
                return
        if time.monotonic() >= end:
            raise RuntimeError("Lium does not list a file written by the pod; no download")
        time.sleep(5)


def run_remote(command, log, limit, telemetry):
    """Run the benchmark over SSH and copy its results at intervals."""
    end = time.monotonic() + limit
    proc = subprocess.Popen(command, env=child_env(), stdout=log, stderr=subprocess.STDOUT,
                            preexec_fn=limit_file)
    try:
        while True:
            left = end - time.monotonic()
            if left <= 0:
                return 124
            try:
                return proc.wait(timeout=min(SNAPSHOT_SECONDS, left))
            except subprocess.TimeoutExpired:
                if end - time.monotonic() > 0:
                    telemetry.show_output()
                    telemetry.copy(timeout=20)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def child_env():
    return {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "LC_ALL") if k in os.environ}


def pod_name(run_id):
    return POD_PREFIX + run_id


def own_name(name):
    return isinstance(name,str) and re.fullmatch(re.escape(POD_PREFIX)+r"[0-9]+",name) is not None


def provision_payload(pubkey, run_id, offer):
    if not valid_price(offer.get("selected_price")):
        raise ValueError("quote exceeds the rental cap")
    # Lium permits increases up to $0.01 above expected price. Clamp the
    # expected price to cap - $0.01 so even that tolerance cannot exceed the cap.
    return {"pod_name": pod_name(run_id), "user_public_key": pubkey,
            "template_id": TEMPLATE, "gpu_count": 1, "termination_hours": 1,
            "enable_jupyter": False, "enable_backups": False,
            "initial_port_count": 0, "move_on_failed_start": False,
            "rent_as_spot": offer["rent_as_spot"], "skip_add_agent_ssh_key": True,
            "expected_price_per_gpu_hour": float(min(Decimal(str(offer["selected_price"])), Decimal(str(MAX_PRICE)) - Decimal("0.01"))), "reserved": False} | volume_field()



def utc(value):
    parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    # Lium schedule-removal documents UTC timestamps. Its actual GET
    # returned the same field without a UTC offset (run 52760232316).
    # Attach UTC explicitly; never use the runner's local timezone.
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def canonical_uuid(value):
    """Only canonical UUIDs, never publish an invalid provider string."""
    try:
        return str(uuid.UUID(value))
    except (ValueError, TypeError, AttributeError):
        return None


def billed_gpu_count(value):
    # Lium PodDetailResponse.gpu_count is a string; the SDK parses int().
    # Accept only an integer or decimal digits, never bool/float/host count.
    if type(value) is int and 0 <= value <= 1024:
        return value
    if isinstance(value, str) and re.fullmatch(r"[0-9]{1,4}", value.strip()):
        return int(value.strip())
    return None


def exactly_one_gpu(value):
    return billed_gpu_count(value) == 1


def observed_executor(row):
    """OpenAPI includes top-level executor_id and nested executor.id.
    SDK reads the latter. Reject malformed or contradictory supplied IDs.
    """
    top_raw = row.get("executor_id")
    nested = row.get("executor")
    nested_raw = nested.get("id") if isinstance(nested, dict) else None
    top_id, nested_id = canonical_uuid(top_raw), canonical_uuid(nested_raw)
    invalid = ((top_raw is not None and top_id is None)
               or (nested is not None and not isinstance(nested, dict))
               or (nested_raw is not None and nested_id is None))
    conflict = top_id is not None and nested_id is not None and top_id != nested_id
    return top_id, nested_id, invalid or conflict


BOOT_STATES = {"PENDING", "STARTING", "PROVISIONING", "CREATING", "DEPLOYING"}
SAFE_STATES = BOOT_STATES | {"RUNNING", "CREATION_FAILED", "DELETING", "DELETED", "TERMINATED",
                            "STOPPED", "FAILED", "REBOOTING", "REBOOT_FAILED", "BROKEN"}


def validate_rented_identity(status, pod, node, name, selected_tier, receipt):
    """Record sanitized evidence before every guard rejection or boot wait."""
    if not isinstance(status, dict):
        receipt["identity_check"] = {"result": "invalid_response"}
        save_receipt(receipt)
        raise RuntimeError("wrong rented node: invalid_response")
    top, nested, invalid = observed_executor(status)
    state = status.get("status")
    state = state if isinstance(state, str) and state in SAFE_STATES else None
    tier_raw = status.get("rental_tier")
    tier = tier_raw.lower().strip() if isinstance(tier_raw, str) else None
    # Qwen requires exact tier at the runnable boundary. Only an absent/null
    # or whitespace-only string can represent unpopulated boot metadata.
    if WORKLOAD in TIERED:
        tier = tier_raw.lower() if isinstance(tier_raw, str) else None
    tier = tier if tier in ("secure", "spot", "flex") else None
    tier_field = ("missing" if tier_raw is None else
                  "blank" if isinstance(tier_raw, str) and not tier_raw.strip() else
                  "recognized" if tier is not None else
                  "invalid_string" if isinstance(tier_raw, str) else "invalid_type")
    tier_pending = WORKLOAD in TIERED and tier_field in ("missing", "blank") and state in BOOT_STATES
    count_raw = status.get("gpu_count")
    count = billed_gpu_count(count_raw)
    count_pending = count_raw is None or isinstance(count_raw, str) and not count_raw.strip()
    observed_pod = canonical_uuid(status.get("id"))
    reason = None
    if observed_pod != canonical_uuid(pod):
        reason = "pod_uuid_mismatch"
    elif invalid:
        reason = "executor_uuid_invalid_or_conflicting"
    elif (top or nested) != canonical_uuid(node):
        reason = "executor_uuid_mismatch_or_missing"
    elif status.get("pod_name") != name:
        reason = "pod_name_mismatch"
    elif WORKLOAD in TIERED and not tier_pending and tier != selected_tier:
        reason = "rental_tier_mismatch"
    elif WORKLOAD not in TIERED and tier_raw not in (None, "") and tier != selected_tier:
        reason = "rental_tier_mismatch"
    elif count == 1:
        reason = "rental_tier_pending" if tier_pending else "identity_confirmed"
    elif count_pending and state in BOOT_STATES:
        reason = "gpu_count_pending"
    else:
        reason = "gpu_count_mismatch_or_invalid"
    receipt["identity_check"] = {
        "result": reason, "expected_pod_uuid": pod, "expected_node_uuid": node,
        "observed_pod_uuid": observed_pod, "observed_executor_id": top,
        "observed_nested_executor_id": nested, "observed_billed_gpu_count": count,
        "gpu_count_pending": count_pending, "pod_name_matches": status.get("pod_name") == name,
        "expected_tier": selected_tier, "observed_tier": tier, "observed_status": state,
        "tier_field": tier_field, "rental_tier_pending": tier_pending,
    }
    save_receipt(receipt)
    if reason not in ("identity_confirmed", "gpu_count_pending", "rental_tier_pending"):
        raise RuntimeError(f"wrong rented node: {reason}")
    return reason == "identity_confirmed"


def list_pods(key):
    rows = api("/pods", key=key)
    if not isinstance(rows, list) or not all(isinstance(r, dict) and isinstance(r.get("id"),str) and isinstance(r.get("pod_name"),str) for r in rows):
        raise RuntimeError("unexpected account pod list")
    return rows


def match_new_pod(rows, name, started, node):
    # Unique name preflight, exact node, time and UUID. Never delete using a name alone.
    matches = [r for r in rows if r.get("pod_name") == name]
    if not matches:
        return None
    if len(matches) != 1:
        raise RuntimeError("ambiguous pod name")
    row = matches[0]
    assert row.get("pod_name") == name
    template = row.get("template") or {}
    # Lium copies a selected source template per pod; source_template_id is
    # the authoritative source identity when reported (rent-by-spec schema).
    template_source = template.get("source_template_id") or template.get("id")
    top, nested, invalid = observed_executor(row)
    if (invalid or (top or nested) != canonical_uuid(node) or not exactly_one_gpu(row.get("gpu_count"))
            or not row.get("created_at") or not started - dt.timedelta(seconds=30) <= utc(row["created_at"]) <= dt.datetime.now(dt.timezone.utc) + dt.timedelta(seconds=30)
            or (template_source is not None and template_source != TEMPLATE)):
        raise RuntimeError("pod identity cannot be reconciled")
    return str(uuid.UUID(row["id"]))


def recover_pod(key, name, started, node):
    # The only paid POST was sent once; read-after-error cannot create a second pod.
    for _ in range(6):
        try:
            pod = match_new_pod(list_pods(key), name, started, node)
            if pod:
                return pod
        except (RuntimeError, ValueError, KeyError, OSError):
            pass
        time.sleep(5)
    return None


def delete_and_verify(key, pod, name, acknowledged=None):
    """Delete only the own-rent UUID; Lium checks expected_name atomically.

    Do not require GET before DELETE: an incorrect GPU/node is precisely a
    reason to terminate our rental, and read failures must not block removal.
    UUID is obtained from our rent response or strict lost-response recovery.
    acknowledged: optional set that collects UUIDs whose DELETE Lium accepted.
    With it, an empty listing counts as absence only after such a DELETE.
    """
    if not own_name(name):
        return "identity_mismatch_check_dashboard"
    pod = str(uuid.UUID(pod))
    accepted = acknowledged is None
    for attempt in range(6):
        if attempt in (0, 2, 4):
            try:
                api(f"/pods/{pod}?expected_name={urllib.parse.quote(name, safe='')}", "DELETE", key=key)
                accepted = True
                if acknowledged is not None:
                    acknowledged.add(pod)
                print("Cleanup DELETE accepted; checking account listing", flush=True)
            except Exception as err:
                detail = str(err)
                known = re.fullmatch(r"Lium API HTTP [0-9]+ \([A-Z]+\)", detail)
                print("Cleanup:", detail if known else type(err).__name__, flush=True)
                if detail == "Lium API HTTP 409 (DELETE)":
                    return "identity_mismatch_check_dashboard"
        try:
            if accepted and not any(r.get("id") == pod or r.get("pod_name") == name for r in list_pods(key)):
                return "verified_absent"
        except Exception as err:
            print("Cleanup listing:", type(err).__name__, flush=True)
        time.sleep(5)
    try:
        if accepted and not any(r.get("id") == pod or r.get("pod_name") == name for r in list_pods(key)):
            return "verified_absent"
    except Exception:
        pass
    return "not_confirmed_check_dashboard"


def check_price(status, end_at):
    price = status.get("price")
    # Future price changes still matter when a booting pod omits current price.
    for value, when in (("pending_price", "price_change_effective_at"), ("intro_normal_price", "intro_ends_at")):
        rate = status.get(value)
        if rate is None:
            continue
        if not finite_number(rate) or rate <= 0:
            raise RuntimeError("invalid future billed hourly rate")
        if not valid_price(rate):
            if not status.get(when) or utc(status[when]) <= end_at:
                raise RuntimeError("price increase overlaps rental")
    if price is None and status.get("status") in BOOT_STATES:
        return None
    if not valid_price(price):
        raise RuntimeError("unexpected billed hourly rate")
    return price


def billing_record(key, pod):
    try:
        record = api(f"/pods/{pod}/record", key=key)
        if record.get("pod_id") != pod or record.get("removed") is not True:
            return None
        result = {k: record.get(k) for k in ("pod_id", "removed", "removed_at", "billed_seconds", "total")}
        result["executor_id"] = canonical_uuid(record.get("executor_id"))
        result["gpu_count"] = billed_gpu_count(record.get("gpu_count"))
        name = record.get("pod_name")
        result["pod_name"] = name if own_name(name) else None
        return result
    except Exception:
        return None


def validate_report(path, backend, worlds, steps=400, repeats=3):
    r = json.loads(path.read_text())
    for k, expected in {
        "backend": backend, "worlds": worlds, "steps_per_repeat": steps, "repeats": repeats,
        "agents_per_world": 2, "warmup_steps": 20, "seed": 17, "world_seed": 5,
        "auto_reset": True, "render": False,
        "upstream": "21f674951c68888045c824b5b981e158975f9e90",
        "engine": "b46e6ab782cfd06956c35cb2ae42351a3fb5f38c",
    }.items():
        if r.get(k) != expected:
            raise RuntimeError(f"invalid report field: {k}")
    secs = r.get("seconds")
    values = r.get("world_steps_per_s")
    if not isinstance(secs, list) or not isinstance(values, list) or len(secs) != repeats or len(values) != repeats:
        raise RuntimeError("invalid repeat data")
    for t, rate in zip(secs, values):
        if not (math.isfinite(t) and t > 0 and math.isfinite(rate) and math.isclose(rate, worlds * steps / t, rel_tol=1e-8)):
            raise RuntimeError("invalid rate")
    if not math.isclose(r["median_world_steps_per_s"], statistics.median(values), rel_tol=1e-8):
        raise RuntimeError("invalid median")
    if backend == "gpu" and "RTX 4090" not in str(r.get("gpu_name")):
        raise RuntimeError("unexpected GPU")


def validate_matched_results(dest):
    validate_report(dest / "gpu-smoke.json", "gpu", 1, 10, 1)
    for n in (1, 64, 256):
        for backend in ("cpu", "gpu"):
            validate_report(dest / f"{backend}-{n}.json", backend, n)


def limit_file():
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_ARTIFACT + 1, MAX_ARTIFACT + 1))

def save_receipt(receipt, path=None):
    target = path if path is not None else RESULTS / "controller.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(receipt, indent=2) + "\n")
    tmp.replace(target)


def checked_context(expected_confirmation=None):
    if expected_confirmation is None:
        expected_confirmation = CONFIRM
    if WORKLOAD in STANDALONE and (os.getenv("GITHUB_WORKFLOW_REF") != f"ILayZ/gpu-lab/.github/workflows/{'model-cache-stage' if WORKLOAD == 'cachefill' else WORKLOAD + '-gpu'}.yml@refs/heads/main"
            or os.getenv("GITHUB_EVENT_NAME") != "workflow_dispatch"
            or os.getenv("GITHUB_ACTOR") != "ILayZ" or os.getenv("GITHUB_TRIGGERING_ACTOR") != "ILayZ"):
        raise SystemExit("explicit owner standalone workflow required")
    if (os.getenv("CONFIRM") != expected_confirmation or os.getenv("GITHUB_REPOSITORY") != "ILayZ/gpu-lab"
            or os.getenv("GITHUB_REF") != "refs/heads/main" or os.getenv("GITHUB_RUN_ATTEMPT") != "1"):
        raise SystemExit("explicit first-attempt main-only GPU dispatch required")
    run_id = os.environ.get("GITHUB_RUN_ID", "")
    if not re.fullmatch(r"[0-9]+", run_id):
        raise SystemExit("invalid run ID")
    key = os.environ.get("LIUM_API_KEY")
    if not key:
        raise SystemExit("protected Lium key unavailable")
    return run_id, key


def cleanup_after_dry_run(key, name, receipt, path=None):
    """Delete only pods with the run's preflight-unique name; guard each UUID.

    Preserve known unexpected IDs and an identity mismatch through fallback
    cleanup. A renamed pod cannot be silently counted as absent.
    """
    if receipt.get("cleanup") == "identity_mismatch_check_dashboard":
        return "identity_mismatch_check_dashboard"
    try:
        known = {str(uuid.UUID(x)) for x in receipt.get("unexpected_dry_run_pods", [])}
    except (ValueError, TypeError, AttributeError):
        return "identity_mismatch_check_dashboard"
    absent = False
    # After a lost response a new pod may appear late: poll longer.
    for _ in range(6 if receipt.get("dry_run_outcome_unknown") else 3):
        try:
            rows = list_pods(key)
            own = [str(uuid.UUID(r["id"])) for r in rows if r["pod_name"] == name]
            if any(r["id"] in known and r["pod_name"] != name for r in rows):
                return "identity_mismatch_check_dashboard"
            absent = not own
        except Exception as err:
            print("Dry-run listing:", type(err).__name__, flush=True)
            own, absent = [], False
        if own or known:
            known.update(own)
            receipt["unexpected_dry_run_pods"] = sorted(known)
            save_receipt(receipt, path)
            # An observed UUID may be missing from a lagging or failed listing.
            # Delete it anyway; Lium still checks expected_name (409).
            acknowledged = set()
            results = [delete_and_verify(key, pod, name, acknowledged) for pod in sorted(known)]
            if "identity_mismatch_check_dashboard" in results:
                return "identity_mismatch_check_dashboard"
            # Every known UUID must be absent, not merely the last same-name pod.
            try:
                rows = list_pods(key)
                if any(r["id"] in known and r["pod_name"] != name for r in rows):
                    return "identity_mismatch_check_dashboard"
                if known <= acknowledged and not any(r["pod_name"] == name or r["id"] in known for r in rows):
                    return "verified_absent"
            except Exception:
                pass
            return "unknown_check_dashboard_do_not_retry"
        time.sleep(5)
    # An unreadable pod ID or an unknown dry-run outcome leaves nothing to
    # delete by UUID, and an empty listing may lag: a person must look.
    unclear = receipt.get("unexpected_dry_run_response") or receipt.get("dry_run_outcome_unknown")
    return "verified_absent" if absent and not unclear else "unknown_check_dashboard_do_not_retry"


def cleanup_only():
    """Always-run Actions step; use trusted local receipt, never rent."""
    run_id, key = checked_context()
    path = RESULTS / "controller.json"
    if not path.is_file():
        print("No controller receipt; no recorded rent request")
        return
    receipt = json.loads(path.read_text())
    if WORKLOAD in STANDALONE and receipt.get("workload") != WORKLOAD:
        raise SystemExit("standalone receipt workload mismatch")
    if WORKLOAD in TIERED and (receipt.get("target_minutes") != TARGET_MINUTES or receipt.get("target_tier") != TARGET_TIER or (WORKLOAD in PICKED_GPU and receipt.get("target_gpu") != TARGET_GPU)):
        raise SystemExit("Qwen4 receipt scope mismatch")
    if receipt.get("state") == "not_rented" or (receipt.get("state") == "rent_rejected" and receipt.get("cleanup") == "verified_absent"):
        return
    name = pod_name(run_id)
    if receipt.get("state") == "dry_run_requested":
        if receipt.get("pod_name") != name:
            raise SystemExit("Receipt identity invalid; inspect dashboard")
        if receipt.get("cleanup") != "verified_absent":
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            receipt["cleanup"] = cleanup_after_dry_run(key, name, receipt)
            save_receipt(receipt)
        if receipt["cleanup"] != "verified_absent":
            raise SystemExit("Cleanup not confirmed; inspect dashboard")
        return
    try:
        node = str(uuid.UUID(receipt["node"]))
    except (ValueError, KeyError, TypeError, AttributeError):
        raise SystemExit("Receipt node identity invalid; inspect dashboard") from None
    if (receipt.get("template") != TEMPLATE or receipt.get("template_tag") != TAG
            or receipt.get("pod_name") != name or not valid_price(receipt.get("quote_usd_per_hour"))
            or receipt.get("selected_tier") not in {"secure", "spot"}):
        raise SystemExit("Receipt identity invalid; inspect dashboard")
    if receipt.get("cleanup") == "identity_mismatch_check_dashboard":
        raise SystemExit("Previous cleanup name guard refused; inspect dashboard")
    if receipt.get("cleanup") == "verified_absent" and receipt.get("billing_record"):
        print("Existing receipt confirms removal and billing")
        return
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    pod = receipt.get("pod_id")
    if pod is None:
        pod = recover_pod(key, name, utc(receipt["request_utc"]), node)
    if pod is None:
        receipt["cleanup"] = "unknown_check_dashboard_do_not_retry"
        save_receipt(receipt)
        raise SystemExit("No confirmed UUID; inspect dashboard")
    pod = str(uuid.UUID(pod))
    receipt["pod_id"] = pod
    receipt["cleanup"] = delete_and_verify(key, pod, name)
    receipt["billing_record"] = billing_record(key, pod)
    save_receipt(receipt)
    if receipt["cleanup"] != "verified_absent":
        raise SystemExit("Cleanup not confirmed; inspect dashboard")


def record_offer(receipt, offer):
    receipt.update(node=offer["id"], quote_usd_per_hour=offer["selected_price"],
                   catalogue_price_usd_per_hour=offer.get("catalogue_price"),
                   selected_tier=offer["selected_tier"], selected_model=offer["gpu_model"],
                   selected_gpu_memory_gb=offer["gpu_memory_gb"], selected_gpu_count=1,
                   selected_city=offer.get("city"), selected_region=offer.get("region_name") or offer.get("region"),
                   selected_country=offer.get("country_code"), selected_ram_gb=offer["ram_gb"],
                   selected_disk_free_gb=offer["disk_free_gb"], selected_cuda_driver=offer["cuda_driver"])


def finish_quote_cleanup(key, name, receipt, path):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    receipt["cleanup"] = cleanup_after_dry_run(key, name, receipt, path)
    absent = receipt["cleanup"] == "verified_absent"
    receipt["account_own_name_absent"] = True if absent else None
    if receipt.get("unexpected_dry_run_pods") or receipt.get("unexpected_dry_run_response"):
        receipt["state"] = "unexpected_quote_pod_removed" if absent else "unexpected_quote_pod_check_dashboard"
        # Provider bug may have billed an unintended pod; do not claim zero cost.
        receipt["paid_rental"] = None
    elif absent:
        receipt["state"] = "quote_confirmed_no_pod" if receipt.get("quote_validated") else "quote_failed_no_named_rent"
        receipt["paid_rental"] = False
    else:
        receipt["state"] = "quote_account_check_failed"
        receipt["paid_rental"] = None
    save_receipt(receipt, path)
    if not absent or receipt.get("unexpected_dry_run_pods") or receipt.get("unexpected_dry_run_response"):
        raise SystemExit("Quote-only cleanup or unexpected pod; inspect dashboard, no paid run")


def quote_only():
    """Authenticated no-rent preflight; never invokes the named rent endpoint."""
    run_id, key = checked_context(QUOTE_CONFIRM)
    RESULTS.mkdir(exist_ok=True)
    name = pod_name(run_id)
    receipt = {"state": "not_rented", "pod_name": name, "named_rent_requests": 0,
               "workload": WORKLOAD,
               "paid_rental": None, "quote_validated": False,
               "cleanup": "not_needed", "price_cap_usd_per_hour": MAX_PRICE, **({"settings": SETTINGS} if SETTINGS else {}),
               "skipped_nodes": sorted(SKIP_NODES), "proven_nodes": sorted(PROVEN_NODES)}
    if WORKLOAD in TIERED:
        receipt.update(target_minutes=TARGET_MINUTES, target_tier=TARGET_TIER)
        if WORKLOAD in PICKED_GPU:receipt["target_gpu"]=TARGET_GPU
    path = RESULTS / "quote-only.json"
    save_receipt(receipt, path)
    try:
        validate_template(api("/templates", key=key))
        verify_cache(key, receipt)
        if any(p.get("pod_name") == name for p in list_pods(key)):
            raise RuntimeError("quote-only name conflict")
        with tempfile.TemporaryDirectory(prefix="madrona-quote-") as workdir:
            priv = Path(workdir) / "key"
            subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "madrona-quote-" + run_id, "-f", str(priv)],
                           env=child_env(), check=True, timeout=15)
            pubkey = priv.with_suffix(".pub").read_text().strip()
            receipt.update(state="dry_run_requested", cleanup="unknown_check_dashboard_do_not_retry")
            save_receipt(receipt, path)
            offer = select_live_offer(pubkey, run_id, 1, set(), key, receipt, path, explain=True)
            record_offer(receipt, offer)
            receipt["quote_validated"] = True
            save_receipt(receipt, path)
    except LiumAPIError as err:
        receipt.update(err.diagnostic())
        raise
    finally:
        if receipt["state"] == "dry_run_requested":
            finish_quote_cleanup(key, name, receipt, path)
        else:
            save_receipt(receipt, path)
    print("Native quote confirmed; no named rental submitted", flush=True)


def cleanup_quote_only():
    """Separate always-run free-quote cleanup, never a named rent."""
    run_id, key = checked_context(QUOTE_CONFIRM)
    name = pod_name(run_id)
    path = RESULTS / "quote-only.json"
    if not path.is_file():
        print("No quote receipt; no recorded dry run")
        return
    receipt = json.loads(path.read_text())
    if receipt.get("pod_name") != name or receipt.get("named_rent_requests") != 0 or (WORKLOAD in STANDALONE and receipt.get("workload")!=WORKLOAD):
        raise SystemExit("Quote receipt identity invalid; inspect dashboard")
    if WORKLOAD in TIERED and (receipt.get("target_minutes") != TARGET_MINUTES or receipt.get("target_tier") != TARGET_TIER or (WORKLOAD in PICKED_GPU and receipt.get("target_gpu") != TARGET_GPU)):
        raise SystemExit("Qwen4 quote scope mismatch")
    if receipt.get("state") == "not_rented":
        return
    if receipt.get("state") not in {"dry_run_requested", "quote_confirmed_no_pod", "quote_failed_no_named_rent",
                                    "unexpected_quote_pod_removed", "unexpected_quote_pod_check_dashboard", "quote_account_check_failed"}:
        raise SystemExit("Quote receipt state invalid; inspect dashboard")
    if receipt.get("cleanup") == "verified_absent":
        if receipt.get("unexpected_dry_run_pods") or receipt.get("unexpected_dry_run_response"):
            raise SystemExit("Unexpected dry-run pod was removed; no paid run")
        return
    finish_quote_cleanup(key, name, receipt, path)


def main():
    run_id, key = checked_context()
    RESULTS.mkdir(exist_ok=True)
    validate_template(api("/templates", key=key))
    name = pod_name(run_id)
    if any(p.get("pod_name") == name for p in list_pods(key)):
        raise RuntimeError("experiment name already exists; refusing new rent")
    receipt = {"template": TEMPLATE, "template_tag": TAG, "price_cap_usd_per_hour": MAX_PRICE, **({"settings": SETTINGS} if SETTINGS else {}),
               "workload": WORKLOAD, "skipped_nodes": sorted(SKIP_NODES), "proven_nodes": sorted(PROVEN_NODES),
               "max_requested_hours": 1, "state": "not_rented", "cleanup": "not_needed",
               "attempts": []}
    if WORKLOAD in TIERED:
        receipt.update(target_minutes=TARGET_MINUTES, target_tier=TARGET_TIER)
        if WORKLOAD in PICKED_GPU:receipt["target_gpu"]=TARGET_GPU
    save_receipt(receipt)
    try:
        verify_cache(key, receipt)
    finally:
        save_receipt(receipt)  # a refusal leaves its record too
    pod_id = None
    started = None
    node = None
    telemetry = None
    interrupted_run = False
    excluded = set()
    with tempfile.TemporaryDirectory(prefix="madrona-ssh-") as workdir:
        priv = Path(workdir) / "key"
        known = Path(workdir) / "known_hosts"
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "madrona-" + run_id, "-f", str(priv)],
                       env=child_env(), check=True, timeout=15)
        pubkey = priv.with_suffix(".pub").read_text().strip()
        try:
            for attempt in range(1, MAX_RENT_ATTEMPTS + 1):
                # Before any paid request obtain a live dry-run quote, then
                # bind this attempt to one exact validated node.
                receipt.update(state="dry_run_requested", pod_name=name,
                               cleanup="unknown_check_dashboard_do_not_retry")
                save_receipt(receipt)
                offer = select_live_offer(pubkey, run_id, attempt, excluded, key, receipt)
                node = offer["id"]
                if node in excluded:
                    raise RuntimeError("refusing previously rejected node")
                record_offer(receipt, offer)
                mark(receipt, "offer_selected", proven=offer["id"] in PROVEN_NODES, tier=offer["selected_tier"], usd_per_hour=offer["selected_price"],
                     node_gpus=offer.get("gpu_count"), ram_share_gb=pod_share(offer, "ram_gb"),
                     disk_share_gb=pod_share(offer, "disk_free_gb"))
                verify_cache(key, receipt)  # still there and still unattached
                if WORKLOAD == "qwen4":
                    if missing_image_allowed():
                        receipt.pop("image_preflight", None)  # asked again right before the rent request
                    refresh_image(offer, key, receipt)
                    cold_gate(offer, receipt)  # on the evidence as it is now
                elif WORKLOAD == "birefnet" and TARGET_TIER == "secure":
                    verify_cached_image(offer, key, receipt)  # asked again right before the rent request
                    cold_gate(offer, receipt)
                started = dt.datetime.now(dt.timezone.utc)
                deadline = time.monotonic() + (TARGET_MINUTES-(3 if WORKLOAD == "birefnet" else 10)) * 60
                end_at = started + dt.timedelta(minutes=TARGET_MINUTES-(1 if WORKLOAD == "birefnet" else 6))
                # SDK uses UUID4 for the paid request; persist before sending.
                request_key = str(uuid.uuid4())
                current = {"number": attempt, "node": node, "quote_usd_per_hour": offer["selected_price"],
                           "tier": offer["selected_tier"], "request_utc": started.isoformat(),
                           "idempotency_key": request_key}
                receipt["attempts"].append(current)
                receipt.update(state="rent_requested", cleanup="unknown_check_dashboard_do_not_retry",
                               pod_name=name, request_utc=started.isoformat())
                save_receipt(receipt)
                try:
                    resp = api(f"/executors/{node}/rent", "POST",
                               provision_payload(pubkey, run_id, offer), key,
                               idem=request_key)
                except LiumAPIError as err:
                    current.update(err.diagnostic())
                    save_receipt(receipt)
                    print("Rent response:", json.dumps(err.diagnostic()), flush=True)
                    # Only allowlisted documented rejected requests may advance,
                    # and only after an authoritative list shows no own pod.
                    if not err.definitely_rejected_rent():
                        raise
                    if any(p.get("pod_name") == name for p in list_pods(key)):
                        raise RuntimeError("rent rejection conflicts with account listing; inspect dashboard")
                    current["outcome"] = "definitively_rejected_no_pod"
                    receipt.update(state="rent_rejected", cleanup="verified_absent")
                    save_receipt(receipt)
                    started = None
                    excluded.add(node)
                    if attempt == MAX_RENT_ATTEMPTS:
                        raise RuntimeError("all bounded rent attempts definitively rejected; no rental") from None
                    continue
                if resp.get("success") is not True:
                    raise RuntimeError("rental not confirmed; inspect account before retry")
                pod_id = str(uuid.UUID(resp["pod_id"]))
                current["outcome"] = "rented"
                receipt.update(pod_id=pod_id, state="rented", cleanup="ttl_only")
                save_receipt(receipt)
                mark(receipt, "rented")
                break
            if pod_id is None:
                raise RuntimeError("no confirmed rental; inspect receipt")
            # ALoMa never schedule an unverified response UUID. Lium schedule
            # endpoint has no expected_name guard; verify exact owner first.
            if WORKLOAD in STANDALONE:
                pre_schedule = api(f"/pods/{pod_id}", key=key)
                if (not isinstance(pre_schedule,dict) or canonical_uuid(pre_schedule.get("id")) != pod_id
                        or pre_schedule.get("pod_name") != name):
                    raise RuntimeError("ALoMa pre-schedule identity mismatch")
            # Absolute clock cap includes boot. If scheduling fails, finally deletes.
            api(f"/pods/{pod_id}/schedule-removal", "POST",
                {"removal_scheduled_at": end_at.isoformat()}, key)
            status = api(f"/pods/{pod_id}", key=key)
            scheduled = status.get("removal_scheduled_at")
            if not scheduled or utc(scheduled) > end_at + dt.timedelta(seconds=5):
                raise RuntimeError("absolute termination not confirmed")
            receipt["scheduled_end_utc"] = utc(scheduled).isoformat()
            save_receipt(receipt)
            # Confirm the paid asset, and do not move or automatically retry.
            while True:
                identity_confirmed = validate_rented_identity(status, pod_id, node, name, offer["selected_tier"], receipt)
                # Qwen target schedule is not the hard provider TTL; check the full hour.
                price = check_price(status, started + dt.timedelta(hours=1) if WORKLOAD in TIERED else end_at)
                if price is not None:
                    receipt["reported_hourly_price"] = price
                if status.get("status") == "RUNNING" and identity_confirmed and volume_attached(status):
                    break
                if status.get("status") in {"CREATION_FAILED", "DELETING", "DELETED", "TERMINATED"} or time.monotonic() > deadline - ((TARGET_MINUTES-3-BIREFNET_BOOT_MINUTES) if WORKLOAD == "birefnet" else (TARGET_MINUTES-10-8) if WORKLOAD == "cachefill" else (TARGET_MINUTES-10-QWEN_BOOT_MINUTES) if WORKLOAD == "qwen4" else (TARGET_MINUTES-25))*60:
                    raise RuntimeError("boot failed or exceeded its limit")
                time.sleep(10)
                status = api(f"/pods/{pod_id}", key=key)
            mark(receipt, "pod_running")
            host, port = parse_ssh(status["ssh_connect_cmd"])
            ssh = ["ssh", "-F", "/dev/null", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
                   "-o", f"UserKnownHostsFile={known}", "-o", "GlobalKnownHostsFile=/dev/null",
                   "-o", "ClearAllForwardings=yes", "-o", "IdentitiesOnly=yes",
                   "-o", "ForwardAgent=no", "-o", "ConnectTimeout=10",
                   "-o", "ServerAliveInterval=20", "-o", "ServerAliveCountMax=2",
                   "-p", str(port), "-i", str(priv), f"root@{host}"]
            for _ in range(12):
                if subprocess.run(ssh + ["true"], env=child_env(), stdout=subprocess.DEVNULL,
                                  stderr=subprocess.DEVNULL, timeout=20).returncode == 0:
                    break
                time.sleep(5)
            else:
                raise RuntimeError("SSH inaccessible")
            mark(receipt, "ssh_ready")
            package = io.BytesIO()
            with tarfile.open(fileobj=package, mode="w:gz") as tar:
                for filename in PACKAGE_FILES:
                    tar.add(HERE / filename, arcname=Path(filename).name)
                if WORKLOAD == "qwen4":
                    raw = json.dumps(launch_choice(offer)).encode()
                    row = tarfile.TarInfo("launch.json")
                    row.size = len(raw)
                    tar.addfile(row, io.BytesIO(raw))
            subprocess.run(ssh + [f"mkdir -p {REMOTE} && tar -xzf - -C {REMOTE}"], input=package.getvalue(),
                           env=child_env(), check=True, timeout=30, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            receipt["state"] = "running"
            save_receipt(receipt)
            # Remote stdout goes to remote.log; the job log gets an inert, bounded echo.
            if WORKLOAD == "cachefill":
                telemetry = Telemetry(ssh, receipt)
                prove_listing(ssh, receipt)
            left = int(deadline - time.monotonic()) - 90
            if left < 60:
                raise RuntimeError("not enough time for benchmark")
            telemetry = telemetry or Telemetry(ssh, receipt)
            mark(receipt, "benchmark_started", limit_s=left)
            with (RESULTS / "remote.log").open("wb") as log:
                remote_args = f"{RUN_MODE} {left}" if WORKLOAD in ("qwen4", "cachefill") else RUN_MODE
                if WORKLOAD == "birefnet":
                    import shlex
                    remote_args = f"cuda {shlex.quote(TARGET_GPU)}"
                rc = run_remote(ssh + [f"timeout {left} bash {REMOTE}/run.sh {remote_args}"], log, left + 15, telemetry)
            receipt["remote_exit_code"] = rc
            mark(receipt, "benchmark_ended", exit_code=rc)
            telemetry.finish(run_ended=rc not in (124, 255))
            receipt["state"] = "partial_or_failure"
            if rc:
                raise RuntimeError("benchmark incomplete; inspect artifacts")
            if telemetry.info["status"] != "complete":
                raise RuntimeError("results not fully copied; inspect artifacts")
            if WORKLOAD == "qwen4":
                validate_qwen_results(RESULTS, receipt["selected_model"])
            elif WORKLOAD == "aloma":
                validate_aloma_results(RESULTS)
            elif WORKLOAD == "birefnet":
                validate_birefnet_results(RESULTS)
            elif WORKLOAD == "cachefill":
                load_module("cache_fill", HERE / "fill.py").validate(RESULTS, load_module("model_cache", HERE / "cache.py"), json.loads((HERE.parent / "qwen4" / "pins.json").read_text()))
            else:
                validate_matched_results(RESULTS)
            receipt["state"] = "finished"
        except KeyboardInterrupt:
            interrupted_run = True
            raise
        finally:
            # Protect bounded cleanup from a second SIGTERM/SIGINT. A dedicated
            # always() step and external watchdog cover abrupt runner loss.
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            if telemetry is not None:
                # GitHub kills a cancelled step after about 10 s, so leave time
                # for DELETE. Earlier copies are already saved.
                if interrupted_run:
                    telemetry.finish(run_ended=False, timeout=5, attempts=1)
                else:
                    telemetry.finish(run_ended=False)
            # Reconcile a lost paid response using the preflight-unique name, exact
            # node, UUID and creation window. Never repeat the rent.
            if pod_id is None and started is not None:
                pod_id = recover_pod(key, name, started, node)
                if pod_id:
                    receipt.update(pod_id=pod_id, recovered_after_ambiguous_rent=True)
            if pod_id:
                if WORKLOAD in STANDALONE:
                    finalized = refresh_aloma_manifest(receipt, RESULTS)
                    if not finalized and receipt.get("state") == "finished":
                        receipt["state"] = "partial_or_failure"
                    try:
                        save_receipt(receipt)
                    except OSError as err:
                        receipt["final_manifest_receipt_write_error"] = type(err).__name__
                        if receipt.get("state") == "finished":
                            receipt["state"] = "partial_or_failure"
                        print("ALoMa final telemetry receipt:",type(err).__name__,flush=True)
                if telemetry is not None:
                    mark(receipt, "telemetry_saved", status=telemetry.info["status"], snapshots=telemetry.info["snapshots"],
                         failed_copies=telemetry.info["failed_copies"],
                         files={k: v["bytes"] for k, v in telemetry.info.get("manifest", {}).items()})
                receipt["cleanup"] = delete_and_verify(key, pod_id, name)
                mark(receipt, "pod_removal", result=receipt["cleanup"])
                receipt["billing_record"] = billing_record(key, pod_id)
            elif receipt["state"] == "dry_run_requested":
                receipt["cleanup"] = cleanup_after_dry_run(key, name, receipt)
            elif receipt["state"] == "rent_requested":
                receipt["cleanup"] = "unknown_check_dashboard_do_not_retry"
            save_receipt(receipt)
    if receipt["cleanup"] != "verified_absent":
        raise SystemExit("Cleanup not confirmed; check Lium dashboard")
    if WORKLOAD in STANDALONE and receipt.get("state") != "finished":
        raise SystemExit("ALoMa final telemetry/result not confirmed; pod absent")
    print("Benchmark finished; pod absent from account listing. See artifacts.")


def workload_results():
    return QWEN_RESULTS if WORKLOAD == "qwen4" else FILL_RESULTS if WORKLOAD == "cachefill" else BIREFNET_RESULTS if WORKLOAD == "birefnet" else ALOMA_RESULTS


def aloma_manifest(dest):
    """Hash only bounded known aggregate/log files kept on this runner."""
    result = {}
    for name in sorted(workload_results() | {"remote.log"}):
        path = dest / name
        if not path.is_file() or path.is_symlink():
            continue
        with path.open("rb") as f:
            raw=f.read(MAX_ARTIFACT+1)
        if len(raw)>MAX_ARTIFACT:
            raise ValueError("ALoMa telemetry exceeds size limit")
        result[name] = {"bytes":len(raw),"sha256":hashlib.sha256(raw).hexdigest()}
    return result


def refresh_aloma_manifest(receipt,dest):
    """Final local manifest after remote.log closes, even if capture failed."""
    info=receipt.setdefault("telemetry",{"status":"unavailable","snapshots":0,"failed_copies":0,
                                         "last_error":"no_verified_ssh_capture"})
    try:
        info["manifest"]=aloma_manifest(dest)
        required = {"v2-lite.json", "v1.json", "isnet.json", "resources.json"} if WORKLOAD == "birefnet" else {"fill-report.json"} if WORKLOAD == "cachefill" else {"qwen-report.json" if WORKLOAD == "qwen4" else "aloma-report.json"}
        if receipt.get("state")=="finished" and not required <= set(info["manifest"]):
            raise ValueError("final report missing from manifest")
        return True
    except Exception as err:
        info.pop("manifest",None)
        info["manifest_error"]=type(err).__name__
        if info["status"]=="complete":
            info["status"]="partial"
        return False
    # This never raises, and cannot block exact pod removal.


def validate_aloma_results(dest):
    # Fixed local repository file, never remote-provided executable.
    spec = importlib.util.spec_from_file_location("aloma_receipt_validator",HERE/"validate.py")
    validator = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(validator)
    validator.validate((dest/"aloma-report.json").read_bytes(),"cuda")


def configure_aloma():
    """Only explicit standalone CLI, never competing with default Madrona."""
    global WORKLOAD, POD_PREFIX, PACKAGE_FILES, RUN_MODE, HERE, RESULTS, REMOTE, CONFIRM, QUOTE_CONFIRM, MAX_RENT_ATTEMPTS
    if WORKLOAD != "madrona":
        raise RuntimeError("workload already configured")
    WORKLOAD = "aloma"
    POD_PREFIX = "aloma-bench-"
    PACKAGE_FILES = ("run.sh","bench.py","validate.py","requirements.txt","weights.json")
    RUN_MODE = "cuda"
    HERE = HERE.parent / "aloma"
    RESULTS = HERE / "results"
    REMOTE = "/tmp/aloma-bench"
    CONFIRM = "rent ALoMa RTX4090 1h max $0.30"
    QUOTE_CONFIRM = "quote only ALoMa RTX4090 max $0.30"
    MAX_RENT_ATTEMPTS = 1


def launch_choice(offer):
    """What this launch paid for; the pod compares itself with it before the copy."""
    return {"gpu_model": offer["gpu_model"], "min_vram_gb": MIN_VRAM, "min_ram_gb": MIN_RAM, "min_disk_gb": MIN_DISK,
            "min_volume_mb_s": SETTINGS["min_volume_mb_s"], "copy_streams": SETTINGS["copy_streams"], "task_set": SETTINGS["task_set"]}


def validate_qwen_results(dest, model=None):
    # Fixed local code only, never remote-provided executable.
    validator=load_module("qwen_validator", HERE/"bench.py")
    if SETTINGS:  # otherwise only a report on the default set is accepted
        validator.select_tasks(SETTINGS["task_set"])
    report=validator.validate_directory(dest)
    if model is not None and not re.fullmatch("NVIDIA (?:GeForce )?"+re.escape(model),json.loads((dest/"resources.json").read_text())["gpu"]):
        raise RuntimeError("the pod had another GPU than the one we rented")
    if RUNTIME_SOURCE_RUN:validator.validate_runtime_result(dest,report)


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclasses look their module up here
    spec.loader.exec_module(mod)
    return mod


def price_limit(mod):
    """The owner's limit from the repository variable; a broken one stops the launch."""
    text = os.getenv("JOB_PRICE_LIMIT", "")
    try:
        return mod.Setting(PRICE_LIMIT, PRICE_LEAST, PRICE_CEILING, 2).read("price limit variable", text) if text else PRICE_LIMIT
    except ValueError as err:
        raise SystemExit(f"{err}; no rent") from None


def read_settings(hardware):
    """The launch's own choice inside the limits; anything else is no rent."""
    mod = load_module("settings", Path(__file__).resolve().parent.parent / "gpulab" / "settings.py")
    limit = price_limit(mod)
    table = {"max_price": mod.Setting(min(PRICE_DEFAULT, limit), PRICE_LEAST, limit, 2)}
    own = json.loads(hardware.read_text())
    table |= {k: mod.Setting(**v) for k, v in (own["request"] | own["image"] | own["copy"]).items()}
    table |= {k: mod.Choice(v["default"], tuple(v["options"])) for k, v in own["tasks"].items()}
    text, price = os.getenv("JOB_SETTINGS", ""), os.getenv("JOB_MAX_PRICE", "")
    if text != " ".join(text.split()):
        raise SystemExit("settings: one space between them, none around; no rent")
    try:
        return mod.read(table, f"max_price={price} {text}" if price else text) | {"price_limit": limit}
    except ValueError as err:
        raise SystemExit(f"{err}; no rent") from None


def configure_qwen():
    global WORKLOAD, POD_PREFIX, PACKAGE_FILES, RUN_MODE, HERE, RESULTS, REMOTE, CONFIRM, QUOTE_CONFIRM, MAX_RENT_ATTEMPTS
    global MAX_PRICE, MIN_RAM, MIN_ALLOC_RAM, MIN_DISK, MIN_DOWN, TARGET_MINUTES, TARGET_TIER, VOLUME_ID, SOURCE_RUN, RUNTIME_SOURCE_RUN, MIN_VRAM, SETTINGS, SKIP_NODES, PROVEN_NODES, IMAGE_START_S
    if WORKLOAD != "madrona":
        raise RuntimeError("workload already configured")
    SKIP_NODES = skipped_nodes()
    PROVEN_NODES = proven_nodes()
    tier, minutes = os.getenv("QWEN_TIER"), os.getenv("QWEN_MINUTES")
    if tier not in ("secure", "spot") or minutes not in ("30", "60"):
        raise SystemExit("explicit Qwen tier and duration required")
    volume = os.getenv("QWEN_VOLUME")
    if volume is None or canonical_uuid(volume) != volume:
        raise SystemExit("exact model cache volume UUID required; Qwen4 never rents without its cache")
    SOURCE_RUN = os.getenv("QWEN_SOURCE_RUN", "")
    if not re.fullmatch(r"[0-9]{1,20}", SOURCE_RUN):
        raise SystemExit("staging run number required; Qwen4 never rents without its cache")
    VOLUME_ID = volume
    RUNTIME_SOURCE_RUN = os.getenv("QWEN_RUNTIME_SOURCE_RUN", "") or None
    rc=load_module("runtime_cache",HERE.parent/"model_cache/runtime_cache.py")
    # The current pilot must use its known runtime receipt. Legacy other volumes
    # retain the old explicit cold-runtime mode; no implicit downgrade here.
    if volume==rc.VOLUME_ID or SOURCE_RUN==rc.SOURCE_RUN:
        if volume!=rc.VOLUME_ID or SOURCE_RUN!=rc.SOURCE_RUN or RUNTIME_SOURCE_RUN!=PILOT_RUNTIME_RUN:
            raise SystemExit("exact runtime staging run required for this pilot; no rent")
    elif RUNTIME_SOURCE_RUN:
        raise SystemExit("runtime receipt only supports the authorized pilot; no rent")
    WORKLOAD, POD_PREFIX = "qwen4", "qwen4-bench-"
    PACKAGE_FILES, RUN_MODE = ("run.sh", "bench.py", "pins.json", "tasks.json", "gp_tasks.json", "gp_review.json", "gp_bugs.json", "hardware.json", "../model_cache/cache.py"), "cuda"
    if RUNTIME_SOURCE_RUN:
        PACKAGE_FILES+=("../model_cache/runtime_cache.py",);RUN_MODE="cuda-cache"
    HERE = HERE.parent / "qwen4"
    # /root is the local volume, whose size the quote states; /tmp is not.
    RESULTS, REMOTE = HERE / "results", "/root/qwen4-bench"
    SETTINGS = read_settings(HERE / "hardware.json")
    MAX_PRICE, MIN_VRAM, MIN_DISK, MIN_DOWN = (SETTINGS[k] for k in ("max_price", "min_vram_gb", "min_disk_gb", "min_download_mbps"))
    MIN_RAM = MIN_ALLOC_RAM = SETTINGS["min_ram_gb"]
    IMAGE_START_S = SETTINGS["max_image_start_s"]
    if tier == "spot" and MIN_VRAM != 24:
        raise SystemExit("min_vram_gb is for secure only; no rent")
    TARGET_MINUTES, TARGET_TIER, MAX_RENT_ATTEMPTS = int(minutes), tier, 1
    CONFIRM = f"rent Qwen4 {tier} {minutes}m target 1h max ${MAX_PRICE:.2f}"
    QUOTE_CONFIRM = f"quote only Qwen4 {tier} {minutes}m target max ${MAX_PRICE:.2f}"
    if RUNTIME_SOURCE_RUN:
        suffix=f" runtime cache run {RUNTIME_SOURCE_RUN}"
        CONFIRM+=suffix;QUOTE_CONFIRM+=suffix
    # The sentence names the settings too: an approval holds for one choice only.
    suffix = f" with {os.getenv('JOB_SETTINGS') or 'default settings'}"
    CONFIRM+=suffix;QUOTE_CONFIRM+=suffix



def configure_cache_fill():
    """Fill a new volume from a cheap pod: public weights, no secret, no GPU work."""
    global WORKLOAD, POD_PREFIX, PACKAGE_FILES, RUN_MODE, HERE, RESULTS, REMOTE, CONFIRM, QUOTE_CONFIRM, MAX_RENT_ATTEMPTS
    global MAX_PRICE, MIN_RAM, MIN_ALLOC_RAM, MIN_DISK, MIN_DOWN, TARGET_MINUTES, TARGET_TIER, TARGET_GPU, VOLUME_ID
    if WORKLOAD != "madrona":
        raise RuntimeError("workload already configured")
    gpu, tier = os.getenv("FILL_GPU"), os.getenv("FILL_TIER")
    if gpu not in BIREFNET_MODELS or tier not in ("secure", "spot"):
        raise SystemExit("explicit GPU SKU and tier required")
    HERE = HERE.parent / "model_cache"
    WORKLOAD, POD_PREFIX, TARGET_GPU = "cachefill", "cache-fill-", gpu
    PACKAGE_FILES, RUN_MODE = ("run.sh", "fill.py", "cache.py", "../qwen4/pins.json"), "fill"
    RESULTS, REMOTE = HERE / "results", "/tmp/cache-fill"
    MAX_PRICE, MIN_RAM, MIN_ALLOC_RAM, MIN_DISK, MIN_DOWN = .20, 16, 12, 60, 300
    TARGET_MINUTES, TARGET_TIER, MAX_RENT_ATTEMPTS = 60, tier, 1
    CONFIRM = f"fill Qwen4 cache {gpu} {tier} 1h max $0.20 volume 7d max $0.08 total max $0.28"
    QUOTE_CONFIRM = f"quote only Qwen4 cache fill {gpu} {tier} 1h max $0.20"


def use_created_volume():
    """A paid fill takes its volume from the receipt, never from an input."""
    global VOLUME_ID
    try:
        VOLUME_ID = canonical_uuid(json.loads((HERE / "cache-receipt.json").read_text())["volume_id"])
    except (OSError, ValueError, KeyError, TypeError):
        VOLUME_ID = None
    if VOLUME_ID is None:
        raise SystemExit("no created volume in the receipt; no rent")


def validate_birefnet_results(dest):
    spec = importlib.util.spec_from_file_location("birefnet_validator", HERE/"validate.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.validate(dest, TARGET_GPU)


def configure_birefnet():
    global WORKLOAD, POD_PREFIX, PACKAGE_FILES, RUN_MODE, HERE, RESULTS, REMOTE, CONFIRM, QUOTE_CONFIRM, MAX_RENT_ATTEMPTS
    global MAX_PRICE, MIN_RAM, MIN_ALLOC_RAM, MIN_DISK, MIN_DOWN, TARGET_MINUTES, TARGET_TIER, TARGET_GPU
    if WORKLOAD != "madrona":
        raise RuntimeError("workload already configured")
    gpu, tier = os.getenv("BIREFNET_GPU"), os.getenv("BIREFNET_TIER")
    if gpu not in BIREFNET_MODELS or tier not in ("secure", "spot"):
        raise SystemExit("explicit BiRefNet GPU SKU and tier required")
    WORKLOAD, POD_PREFIX, TARGET_GPU = "birefnet", "birefnet-bench-", gpu
    PACKAGE_FILES, RUN_MODE = ("run.sh","preflight-cuda.sh","requirements-cpu.txt","fetch.py","synthetic_bench.py","test_bench.py","validate.py","resources.py","fetch_wheels.py","wheels.json"), "cuda"
    HERE = HERE.parent / "birefnet"
    RESULTS, REMOTE = HERE / "results", "/tmp/birefnet-bench"
    # Verify both static exact manifests before any provider API or key.
    spec=importlib.util.spec_from_file_location("birefnet_fetch",HERE/"fetch.py")
    src=importlib.util.module_from_spec(spec);spec.loader.exec_module(src)
    spec=importlib.util.spec_from_file_location("birefnet_wheels",HERE/"fetch_wheels.py")
    wheels=importlib.util.module_from_spec(spec);spec.loader.exec_module(wheels)
    if sum(x[2] for x in src.ITEMS)+sum(x["bytes"] for x in wheels.preflight())!=BIREFNET_COLD_BYTES:
        raise SystemExit("unknown or changed cold transfer plan")
    MAX_PRICE, MIN_RAM, MIN_ALLOC_RAM, MIN_DISK, MIN_DOWN = .30, 20, 16, 25, 200
    TARGET_MINUTES, TARGET_TIER, MAX_RENT_ATTEMPTS = 15, tier, 1
    CONFIRM = f"rent BiRefNet {gpu} {tier} 15m target 1h max $0.30"
    QUOTE_CONFIRM = f"quote only BiRefNet {gpu} {tier} 15m target max $0.30"

def interrupted(*_):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    args = sys.argv[1:]
    if args[:1] == ["--aloma"]:
        configure_aloma()
        args = args[1:]
    elif args[:1] == ["--qwen4"]:
        configure_qwen()
        args = args[1:]
    elif args[:1] == ["--birefnet"]:
        configure_birefnet()
        args = args[1:]
    elif args[:1] == ["--cache-fill"]:
        configure_cache_fill()
        args = args[1:]
        if not args:
            use_created_volume()
    if args == ["--cleanup-only"]:
        cleanup_only()
    elif args == ["--quote-only"]:
        quote_only()
    elif args == ["--cleanup-quote-only"]:
        cleanup_quote_only()
    elif not args:
        main()
    else:
        raise SystemExit("unexpected argument")
