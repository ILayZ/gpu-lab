"""GPU Lab phase B: test-only cleanup core. No live credentials or CLI.

All I/O is supplied by the future protected workflow. Ownership and expiry
are checked twice; telemetry is durably preserved before guarded removal.
"""
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import re
import time
from pathlib import Path
import tempfile

from experiments.madrona.lium_job import canonical_uuid, observed_executor, utc, safe_extract

REPO = "ILayZ/lumine2-fnaf"
RUN_PATH = ".github/workflows/gpu-lab-experiment.yml"
NAME = re.compile(r"gpulab-([1-9][0-9]{0,19})-([a-f0-9]{32})")
LEASE = timedelta(minutes=50)
HARD_TTL = timedelta(minutes=60)
MAX_CAPTURE = 90
DELETE_RESERVE = 30
MAX_BYTES = 40 * 1024 * 1024
# Fixed safe filenames for the first supported experiment. Do not fetch
# env, credentials, private keys, arbitrary paths or game footage.
FILES = re.compile(r"(?:apt(?:-cuda)?|build|clone|cmake-install|configure|install|nvrtc-(?:sources|witness)|remote|gpu-smoke|(?:cpu|gpu|render)-[0-9]{1,6})\.log|(?:cpu|gpu|render)-[0-9]{1,6}\.json|gpu-smoke\.json|(?:gpu|gpu-telemetry|stages)\.csv|gpu-telemetry\.err|(?:cuda-ldd|cuda-link|cuda-packages|nvcc|submodules|versions)\.txt|exit\.json|aloma-report\.(?:json|log)")

@dataclass(frozen=True)
class Owned:
    pod: str
    node: str
    name: str
    run: int
    created: datetime
    hard_end: datetime
    sha: str


def lease_name(run_id, key):
    """Future Phase C supplies a protected independent ownership key."""
    if type(run_id) is not int or not 1 <= run_id < 10**20 or not isinstance(key, bytes) or len(key) < 32:
        raise ValueError("invalid run ID or ownership key")
    domain = f"gpulab-v1:{REPO}:{run_id}".encode()
    return f"gpulab-{run_id}-" + hmac.new(key, domain, hashlib.sha256).hexdigest()[:32]


def owned(row, run, key, now):
    """A prefix alone is never authorization. Exact run provenance too."""
    try:
        name = row["pod_name"]
        m = NAME.fullmatch(name)
        if not m:
            return None
        run_id = int(m[1])
        if not hmac.compare_digest(name, lease_name(run_id, key)):
            return None
        if (type(run["id"]) is not int or run["id"] != run_id or
            run["repository"]["full_name"] != REPO or run["head_repository"]["full_name"] != REPO or
            run["path"] != RUN_PATH or run["head_branch"] != "main" or
            run["event"] != "workflow_dispatch" or run["run_attempt"] != 1 or
            run["actor"]["login"] != "ILayZ" or run["triggering_actor"]["login"] != "ILayZ" or
            run["status"] != "completed" or not re.fullmatch(r"[a-f0-9]{40}", run["head_sha"])):
            return None
        created = utc(row["created_at"])
        start, end = utc(run["run_started_at"]), utc(run["updated_at"])
        if not start <= created <= end <= now or now < created + LEASE:
            return None
        pod = canonical_uuid(row["id"])
        top, nested, invalid = observed_executor(row)
        node = top or nested
        if invalid or not pod or not node or (top and nested and top != nested):
            return None
        hard_end = created + HARD_TTL
        scheduled = row.get("removal_scheduled_at")
        if scheduled:
            hard_end = min(hard_end, utc(scheduled))
        return Owned(pod, node, name, run_id, created, hard_end, run["head_sha"])
    except (KeyError, ValueError, TypeError, AttributeError):
        return None


def checked_files(files):
    """Validate bounded names/types before preserving any archive."""
    if not isinstance(files, dict) or not all(isinstance(n, str) and FILES.fullmatch(n) and isinstance(v, bytes) for n, v in files.items()):
        raise ValueError("unexpected telemetry entry")
    if sum(map(len, files.values())) > MAX_BYTES:
        raise ValueError("telemetry exceeds limit")
    return dict(files)


def decode_archive(raw):
    """Reuse the existing hardened tar reader (no links/traversal)."""
    with tempfile.TemporaryDirectory() as work:
        path = Path(work)
        safe_extract(raw, path)
        return checked_files({p.name:p.read_bytes() for p in path.iterdir()})


def file_digest(value):
    return {"bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}


def manifest(files):
    return {n: file_digest(v) for n, v in sorted(files.items())}


def durable_ack(receipt_bytes, files):
    return {"receipt": file_digest(receipt_bytes), "files": manifest(files)}


def sweep(provider, lookup_run, key, prior, capture, preserve, finalize,
          *, now=lambda: datetime.now(timezone.utc), clock=time.monotonic):
    """I/O contracts for Phase C:
    provider.list/get, delete(pod, expected_name) atomic, billing(pod)
      All calls MUST have finite network timeouts.
    prior(Owned) -> validated bytes from durable snapshots, no private frames
    capture(Owned, seconds) -> (file map, archive_consistent, producer_ended)
      MUST enforce timeout (including SSH connection); no credentials in output
    preserve(receipt_bytes, files) -> independently read-back verified receipt digest and file manifest
    finalize(receipt) -> persist resulting cleanup/billing state.
    No rent surface. If preservation is unavailable, no DELETE; hard TTL
    remains the backstop. Network adapters are deliberately not wired in B.
    """
    receipts = []
    rows = provider.list()  # authoritative; exception aborts before mutation
    if not isinstance(rows, list) or not all(isinstance(r, dict) and canonical_uuid(r.get("id")) and isinstance(r.get("pod_name"), str) for r in rows):
        raise ValueError("invalid listing")
    for row in rows:
        try:
            m = NAME.fullmatch(row.get("pod_name", ""))
        except TypeError:
            continue
        if not m or not hmac.compare_digest(row["pod_name"], lease_name(int(m[1]), key)):
            continue
        run = lookup_run(int(m[1]))
        asset = owned(row, run, key, now())
        if not asset:
            continue
        # Both UUID and name must be unique; any conflicting observation
        # means do not touch the listing, even if a different UUID matches.
        if sum(r.get("pod_name") == asset.name for r in rows) != 1 or sum(canonical_uuid(r.get("id")) == asset.pod for r in rows) != 1:
            continue
        receipt = {"schema": 1, "pod_id": asset.pod, "node": asset.node, "pod_name": asset.name,
                   "run_id": asset.run, "head_sha": asset.sha, "cleanup": "planned",
                   "telemetry": {"status":"unavailable", "attempts":0, "reasons":[]}}
        receipts.append(receipt)
        info = receipt["telemetry"]
        def still_owned():
            current = provider.get(asset.pod)
            # Exact same identity incl. timestamps and deadline.
            return owned(current, run, key, now()) == asset
        try:
            if not still_owned():
                receipt["cleanup"] = "identity_mismatch"
                finalize(receipt)
                continue
        except Exception:
            receipt["cleanup"] = "identity_unavailable"
            finalize(receipt)
            continue
        files = {}
        try:
            files.update(checked_files(prior(asset)))
        except Exception:
            info["reasons"].append("prior_snapshot_unavailable")
        # No more than 90 seconds of attempt time and no delay past TTL.
        budget = min(MAX_CAPTURE, max(0, int((asset.hard_end - now()).total_seconds()) - DELETE_RESERVE))
        stop = clock() + budget
        for _ in range(2):
            left = int(stop - clock())
            if left < 1:
                info["reasons"].append("ttl_or_capture_deadline")
                break
            info["attempts"] += 1
            try:
                snapshot, consistent, ended = capture(asset, min(left, 45))
                snapshot = checked_files(snapshot)
                if consistent is not True:
                    info["reasons"].append("capture_inconsistent")
                    continue  # never overwrite a prior valid file with unstable bytes
                files = checked_files({**files, **snapshot})
                if snapshot and ended is True:
                    info["status"] = "complete"
                    break
                info["reasons"].append("capture_incomplete")
            except Exception:
                info["reasons"].append("capture_unavailable")
        if info["status"] != "complete" and files:
            info["status"] = "partial"
        info["manifest"] = manifest(files)
        try:
            # Positive durable acknowledgement with exact SHA and size is
            # mandatory. A mismatch or failed upload never looks clean.
            receipt["cleanup"] = "preservation_pending"
            serialized = json.dumps(receipt, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
            expected = durable_ack(serialized, files)
            if preserve(serialized, dict(files)) != expected:
                raise RuntimeError("manifest mismatch")
        except Exception:
            receipt["cleanup"] = "preservation_unconfirmed_ttl_only"
            finalize(receipt)
            continue
        receipt["cleanup"] = "telemetry_preserved"
        try:
            if not still_owned():
                receipt["cleanup"] = "identity_mismatch"
            elif provider.delete(asset.pod, expected_name=asset.name) is not True:
                receipt["cleanup"] = "delete_unconfirmed"
            else:
                listing = provider.list()
                if not isinstance(listing, list) or not all(isinstance(r, dict) and canonical_uuid(r.get("id")) and isinstance(r.get("pod_name"),str) for r in listing):
                    raise ValueError("invalid final listing")
                if any(canonical_uuid(r["id"]) == asset.pod or r["pod_name"] == asset.name for r in listing):
                    receipt["cleanup"] = "delete_unconfirmed"
                else:
                    receipt["cleanup"] = "verified_absent"
                    try:
                        record = provider.billing(asset.pod)
                        # Avoid copying arbitrary API messages/fields.
                        if isinstance(record, dict) and canonical_uuid(record.get("pod_id")) == asset.pod and record.get("removed") is True:
                            total, seconds = record.get("total"), record.get("billed_seconds")
                            if type(total) in (float,int) and 0 <= total < 100 and type(seconds) is int and seconds >= 0:
                                receipt["billing"] = {"total": total, "billed_seconds": seconds}
                    except Exception:
                        pass
        except Exception:
            receipt["cleanup"] = "delete_unconfirmed"
        finalize(receipt)
    return receipts
