"""Common manifest-driven lease lifecycle; mock-only integration in C.

No live entrypoint; production needs owner-proven approval, a shared ledger,
trusted provider/SSH adapters and durable storage. One rent request only.
"""
from dataclasses import asdict
from datetime import datetime, timedelta, timezone
import uuid
import time
from experiments.gpulab.cleanup import checked_files, durable_ack, lease_name, manifest
from experiments.gpulab.lium import Rejected, Ambiguous
from experiments.gpulab.model import canonical, micros
from experiments.madrona.lium_job import canonical_uuid


def execute(exp, *, ledger, provider, run, sha, ownership_key, pubkey,
            owner_approved, workload, capture, preserve, validate_reports,
            now=lambda:datetime.now(timezone.utc), sleep=time.sleep):
    """Workload(endpoint, experiment, absolute deadline, snapshot callback)
    returns (exit_code, final_files, consistent, ended).
    All adapter calls, including preserve read-back, MUST enforce timeouts.
    Periodic snapshots use the same verified durable sink.
    """
    name=lease_name(run,ownership_key)
    start=now()
    receipt=ledger.reserve(run,start,exp,sha,name,owner_approved)
    files={}
    pod=None
    offer=None
    request_id=str(uuid.uuid4())
    try:
        # Even a dry-run can return a pod: reserve and journal intent first.
        receipt=ledger.update(run,"requested",stage="quote",request_id=request_id)
        offer=provider.quote(exp,name,pubkey)
        receipt=ledger.update(run,"requested",stage="rent",offer=asdict(offer))
        pod=provider.rent(exp,offer,name,pubkey,request_id)
        receipt=ledger.update(run,"active",stage="boot",pod_id=pod)
    except Rejected:
        return ledger.update(run,"rejected",now=now(),charged=0,stage="definitely_rejected")
    except Exception as err:
        # No retry on ambiguous or transport failure; keep daily reserve.
        return ledger.update(run,"unknown",stage="provider_outcome_unknown",
                             unexpected_pod_id=pod or (err.pod if isinstance(err,Ambiguous) else None))
    hard_end=start+timedelta(minutes=min(exp.minutes,54))
    work_end=start+timedelta(minutes=min(exp.minutes,50))
    status="unavailable"
    successful=False
    endpoint=None
    def snapshot(new,consistent=True):
        nonlocal files,status,receipt
        if consistent is not True:
            return False
        candidate=checked_files({**files,**checked_files(new)})
        r={**receipt,"telemetry_state":"partial","telemetry_kind":"periodic","telemetry_manifest":manifest(candidate)}
        packed=canonical(r)
        if preserve(packed,dict(candidate))!=durable_ack(packed,candidate):
            return False
        files=candidate
        if files:
            status="partial"
        return True
    try:
        provider.schedule(pod,hard_end)
        boot_end=min(start+timedelta(minutes=15),work_end)
        endpoint=None
        for _ in range(90):  # even if a test clock does not advance, finite
            if now()>=boot_end:
                break
            endpoint=provider.ready(exp,offer,pod,name,hard_end)
            if endpoint:
                break
            sleep(10)
        if not endpoint:
            raise RuntimeError("boot unavailable")
        receipt=ledger.update(run,"active",stage="workload",scheduled_end=hard_end.isoformat())
        code,final,consistent,ended=workload(endpoint,exp,work_end,snapshot)
        if consistent is True:
            candidate=checked_files({**files,**checked_files(final)})
            files=candidate
            status="complete" if final and ended is True else "partial" if files else "unavailable"
        successful=code==0 and status=="complete" and all(r in files for r in exp.reports) and validate_reports(exp,dict(files)) is True
    except Exception:
        successful=False
    # Best-effort final capture after a lost/failed workload; don't access an
    # unverified endpoint or wait past the hard deadline. Older good bytes survive.
    if endpoint and status != "complete":
        left=min(45,int((hard_end-now()).total_seconds())-30)
        if left>0:
            try:
                final,consistent,ended=capture(endpoint,exp,left)
                if consistent is True:
                    files=checked_files({**files,**checked_files(final)})
                    status="complete" if final and ended is True else "partial" if files else "unavailable"
            except Exception:
                pass
    # Preserve last known valid data/receipt before DELETE, even on failure.
    receipt=ledger.update(run,"closing",stage="preservation_pending",
                          telemetry_state=status,telemetry_manifest=manifest(files),workload_success=successful)
    packed=canonical(receipt)
    try:
        if preserve(packed,dict(files))!=durable_ack(packed,files):
            raise RuntimeError("preservation unconfirmed")
    except Exception:
        return ledger.update(run,"unknown",stage="preservation_unconfirmed_ttl_only")
    try:
        if provider.delete(pod,expected_name=name) is not True:
            raise RuntimeError("delete not acknowledged")
        if any(canonical_uuid(r["id"])==pod or r["pod_name"]==name for r in provider.list()):
            raise RuntimeError("still visible")
    except Exception:
        return ledger.update(run,"unknown",stage="delete_unconfirmed")
    # Account absence established, but unknown final bill retains full
    # reserve until later reconciliation. Never record zero as a guess.
    receipt=ledger.update(run,"closing",stage="verified_absent")
    try:
        bill=provider.billing(pod)
        if not isinstance(bill,dict) or bill.get("pod_name")!=name:
            raise RuntimeError("bill unavailable")
        charge=micros(bill["total"])
        if type(bill.get("billed_seconds")) is not int or bill["billed_seconds"]<0:
            raise RuntimeError("bill malformed")
    except Exception:
        return ledger.update(run,"unknown",stage="verified_absent_billing_pending")
    return ledger.update(run,"closed",now=now(),charged=charge,stage="verified_absent",
                         billed_seconds=bill["billed_seconds"],over_budget=charge>exp.maximum)



def reconcile(ledger, provider, run, proof, *, now):
    """Close unknown reservation only against trusted durable cleanup proof.

    Production must read the B receipt through the authenticated durable
    store; untrusted user-uploaded proof is not authorization. No mutation
    at provider, even if proof is incomplete. Unknown charge remains held.
    """
    from experiments.madrona.lium_job import canonical_uuid
    r=ledger.get(run)
    if not r or r["state"]!="unknown" or not isinstance(proof,dict):
        return r
    pod=canonical_uuid(proof.get("pod_id"))
    if (not pod or proof.get("cleanup")!="verified_absent" or proof.get("run_id")!=run or
        proof.get("pod_name")!=r["name"] or proof.get("head_sha")!=r["head_sha"] or
        proof.get("node")!=r.get("offer",{}).get("node") or
        (r.get("pod_id") and r["pod_id"]!=pod) or
        (r.get("unexpected_pod_id") and r["unexpected_pod_id"]!=pod)):
        return r
    try:
        if any(canonical_uuid(x["id"])==pod or x["pod_name"]==r["name"] for x in provider.list()):
            return r
        bill=provider.billing(pod)
        if not isinstance(bill,dict) or bill.get("pod_name")!=r["name"] or type(bill.get("billed_seconds")) is not int or bill["billed_seconds"]<0:
            return r
        charged=micros(bill["total"])
    except Exception:
        return r
    ledger.update(run,"closing",stage="verified_absent",pod_id=pod)
    return ledger.update(run,"closed",now=now,charged=charged,stage="verified_absent",
                         billed_seconds=bill["billed_seconds"],over_budget=charged>r["maximum_micros"])
