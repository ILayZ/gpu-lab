"""One exact Grenoble rental, with provider-side TTL and unconditional cleanup.
No secret is forwarded to the isolated benchmark host.
"""
import datetime as dt
import io
import ipaddress
import json
import os
from pathlib import Path
import re
import shlex
import signal
import subprocess
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import uuid

API = "https://lium.io/api"
NODE = "b76fbf9d-d729-4b0f-8e51-6f09b33414d6"
TEMPLATE = "337fa40e-c9fd-4743-9698-6973d88e0dfc"
TAG = "2.12.0-py3.12-cuda12.6-devel-ubuntu24.04-dind-lium1"
CONFIRM = "rent Grenoble 4090 1h"
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
REMOTE = "/tmp/madrona-bench"
MAX_ARTIFACT = 40 * 1024 * 1024


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def api(path, method="GET", body=None, key=None, idem=None):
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
        with urllib.request.build_opener(NoRedirect()).open(req, timeout=30) as resp:
            raw = resp.read(8 * 1024 * 1024 + 1)
            if len(raw) > 8 * 1024 * 1024:
                raise RuntimeError("API response too large")
            return json.loads(raw) if raw else {}
    except urllib.error.HTTPError as e:
        # Never publish response bodies or credentials.
        raise RuntimeError(f"Lium API HTTP {e.code} ({method})") from None


def validate_offer(rows):
    if not isinstance(rows, list):
        raise RuntimeError("unexpected public inventory")
    found = [n for n in rows if n.get("id") == NODE]
    if len(found) != 1:
        raise RuntimeError("Grenoble unavailable")
    n = found[0]
    if not (n.get("country_code") == "FR" and n.get("city") == "Saint-Martin-le-Vinoux"
            and n.get("gpu_model") == "RTX 4090" and n.get("gpu_memory_gb") == 24
            and n.get("tier") == "spot" and n.get("available_now") is True
            and n.get("available_gpu_count", 0) >= 1
            and n.get("min_rentable_gpu_count") == 1
            and 0 < n.get("price_per_gpu_hour", 99) <= .26
            and n.get("disk_free_gb", 0) >= 80
            and n.get("ram_gb", 0) >= 24 and float(n.get("cuda_driver") or 0) >= 12.6):
        raise RuntimeError("specific offer no longer fits; no rental")
    return n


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


def child_env():
    return {k: os.environ[k] for k in ("PATH", "HOME", "LANG", "LC_ALL") if k in os.environ}


def provision_payload(pubkey, run_id):
    return {"pod_name": "madrona-bench-" + run_id, "user_public_key": pubkey,
            "template_id": TEMPLATE, "gpu_count": 1, "termination_hours": 1,
            "enable_jupyter": False, "enable_backups": False,
            "initial_port_count": 0, "move_on_failed_start": False,
            "expected_price_per_gpu_hour": .26, "reserved": False}


def save_receipt(receipt):
    tmp = RESULTS / "controller.tmp"
    tmp.write_text(json.dumps(receipt, indent=2) + "\n")
    tmp.replace(RESULTS / "controller.json")


def main():
    if (os.getenv("CONFIRM") != CONFIRM or os.getenv("GITHUB_REPOSITORY") != "ILayZ/lumine2-fnaf"
            or os.getenv("GITHUB_REF") != "refs/heads/main" or os.getenv("GITHUB_RUN_ATTEMPT") != "1"):
        raise SystemExit("explicit first-attempt main-only GPU dispatch required")
    run_id = os.environ.get("GITHUB_RUN_ID", "")
    if not re.fullmatch(r"[0-9]+", run_id):
        raise SystemExit("invalid run ID")
    key = os.environ.get("LIUM_API_KEY")
    if not key:
        raise SystemExit("protected Lium key unavailable")
    RESULTS.mkdir(exist_ok=True)
    data = api("/public/v1/nodes")
    validate_offer(data)
    validate_template(api("/templates"))
    receipt = {"node": NODE, "template": TEMPLATE, "template_tag": TAG,
               "quote_usd_per_hour": .26, "max_requested_hours": 1,
               "state": "not_rented", "cleanup": "not_needed"}
    save_receipt(receipt)
    pod_id = None
    deadline = time.monotonic() + 52 * 60
    end_at = dt.datetime.now(dt.timezone.utc) + dt.timedelta(minutes=55)
    with tempfile.TemporaryDirectory(prefix="madrona-ssh-") as workdir:
        priv = Path(workdir) / "key"
        known = Path(workdir) / "known_hosts"
        subprocess.run(["ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-C", "madrona-" + run_id, "-f", str(priv)],
                       env=child_env(), check=True, timeout=15)
        try:
            # One request only; never retry an ambiguous paid mutation.
            receipt["state"] = "rent_requested"
            save_receipt(receipt)
            resp = api(f"/executors/{NODE}/rent", "POST",
                       provision_payload(priv.with_suffix(".pub").read_text().strip(), run_id),
                       key, idem="madrona-" + run_id)
            if resp.get("success") is not True:
                raise RuntimeError("rental not confirmed; inspect account before retry")
            pod_id = str(uuid.UUID(resp["pod_id"]))
            receipt.update(pod_id=pod_id, state="rented", cleanup="ttl_only")
            save_receipt(receipt)
            # Absolute clock cap includes boot. If scheduling fails, finally deletes.
            api(f"/pods/{pod_id}/schedule-removal", "POST",
                {"removal_scheduled_at": end_at.isoformat()}, key)
            status = api(f"/pods/{pod_id}", key=key)
            scheduled = status.get("removal_scheduled_at")
            if not scheduled or dt.datetime.fromisoformat(scheduled.replace("Z", "+00:00")) > end_at + dt.timedelta(seconds=5):
                raise RuntimeError("absolute termination not confirmed")
            receipt["scheduled_end_utc"] = scheduled
            save_receipt(receipt)
            # Confirm the paid asset, and do not move or automatically retry.
            while True:
                if status.get("executor_id") != NODE or status.get("gpu_count") != 1:
                    raise RuntimeError("wrong rented node")
                if status.get("price") is None or not 0 < status["price"] <= .27:
                    raise RuntimeError("unexpected billed hourly rate")
                receipt["reported_hourly_price"] = status["price"]
                if status.get("status") == "RUNNING":
                    break
                if status.get("status") in {"CREATION_FAILED", "DELETING", "DELETED", "TERMINATED"} or time.monotonic() > deadline - 37*60:
                    raise RuntimeError("boot failed or exceeded 15 minutes")
                time.sleep(10)
                status = api(f"/pods/{pod_id}", key=key)
            host, port = parse_ssh(status["ssh_connect_cmd"])
            ssh = ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new",
                   "-o", f"UserKnownHostsFile={known}", "-o", "IdentitiesOnly=yes",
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
            package = io.BytesIO()
            with tarfile.open(fileobj=package, mode="w:gz") as tar:
                for name in ("run.sh", "bench.py"):
                    tar.add(HERE / name, arcname=name)
            subprocess.run(ssh + [f"mkdir -p {REMOTE} && tar -xzf - -C {REMOTE}"], input=package.getvalue(),
                           env=child_env(), check=True, timeout=30, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            receipt["state"] = "running"
            save_receipt(receipt)
            # No remote stdout in Actions commands. Collect only bounded results afterwards.
            left = int(deadline - time.monotonic()) - 90
            if left < 60:
                raise RuntimeError("not enough time for benchmark")
            with (RESULTS / "remote.log").open("wb") as log:
                # The user's approved execution window includes build.
                try:
                    proc = subprocess.run(ssh + [f"timeout {left} bash {REMOTE}/run.sh gpu"],
                                          env=child_env(), stdout=log, stderr=subprocess.STDOUT, timeout=left+15)
                    rc = proc.returncode
                except subprocess.TimeoutExpired:
                    rc = 124
            receipt["remote_exit_code"] = rc
            transfer = subprocess.run(ssh + [f"tar -czf - -C {REMOTE} results"], env=child_env(),
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, timeout=45, check=True)
            safe_extract(transfer.stdout, RESULTS)
            receipt["state"] = "finished" if rc == 0 else "partial_or_failure"
            if rc or not (RESULTS / "gpu-256.json").exists():
                raise RuntimeError("benchmark incomplete; inspect artifacts")
        finally:
            # Delete only the confirmed ID. Provider's TTL/absolute schedule handles
            # process kill, runner loss, ambiguous create response, or failed delete.
            if pod_id:
                try:
                    api(f"/pods/{pod_id}", "DELETE", key=key)
                    receipt["cleanup"] = "delete_request_accepted"
                except Exception:
                    receipt["cleanup"] = "not_confirmed_check_dashboard"
                save_receipt(receipt)
            elif receipt["state"] == "rent_requested":
                receipt["cleanup"] = "unknown_check_dashboard_do_not_retry"
                save_receipt(receipt)
    if receipt["cleanup"] != "delete_request_accepted":
        raise SystemExit("Cleanup not confirmed; check Lium dashboard")
    print("Benchmark finished; deletion request accepted. See artifacts.")


def interrupted(*_):
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    main()
