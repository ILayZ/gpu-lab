import datetime as dt
import json
from pathlib import Path
import tempfile
import unittest
from dataclasses import replace
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import Mock
from experiments.gpulab.model import Experiment, Ledger, DAILY_CAP, micros
from experiments.gpulab.lium import Lium
from experiments.gpulab.controller import execute, reconcile
from experiments.gpulab.cleanup import durable_ack, lease_name, sweep, REPO, RUN_PATH
from experiments.gpulab.madrona import validate_reports

NOW=dt.datetime(2026,12,30,17,0,tzinfo=dt.timezone.utc)
KEY=b"synthetic-only-key-"*2
NODE="55555555-4444-4333-8222-111111111111"
POD="11111111-2222-4333-8444-555555555555"
MANIFEST=Path(__file__).parent/"manifests/madrona.json"

def reports(exp):
    """Invented fixture, NOT actual GPU benchmark evidence."""
    out={}
    for name in exp.reports:
        if name=="gpu-smoke.json":
            backend,n,steps,repeats="gpu",1,10,1
        else:
            backend,worlds=name[:-5].split("-")
            n,steps,repeats=int(worlds),400,3
        out[name]=json.dumps({"backend":backend,"worlds":n,"steps_per_repeat":steps,
            "repeats":repeats,"agents_per_world":2,"warmup_steps":20,"seed":17,
            "world_seed":5,"auto_reset":True,"render":False,
            "upstream":"21f674951c68888045c824b5b981e158975f9e90",
            "engine":"b46e6ab782cfd06956c35cb2ae42351a3fb5f38c",
            "seconds":[1.0]*repeats,"world_steps_per_s":[n*steps]*repeats,
            "median_world_steps_per_s":n*steps,"gpu_name":"RTX 4090" if backend=="gpu" else None}).encode()
    return out


class Fake:
    def __init__(self,exp,ledger):
        self.exp=exp; self.ledger=ledger
        self.pods=[]; self.calls=[]; self.events=[]
        self.run_id=1; self.unknown_rent=False; self.quote_pod=False
        self.wrong_node=False; self.no_bill=False; self.boot_fields={}
    def __call__(self,path,method,body,idem):
        self.calls.append((path,method,body,idem))
        name=lease_name(self.run_id,KEY)
        if path=="/templates":
            return [{"id":self.exp.template_id,"docker_image":self.exp.image,"docker_image_tag":self.exp.tag}]
        if path=="/pods":return list(self.pods)
        if path=="/public/v1/nodes":
            return {"count":1,"nodes":[{"id":NODE,"tier":"secure","gpu_model":self.exp.gpu,
                "gpu_memory_gb":self.exp.vram_gb,"available_now":True,"available_gpu_count":1,
                "min_rentable_gpu_count":1,"disk_free_gb":100,"ram_gb":32,"cuda_driver":"13.2",
                "price_per_gpu_hour":.30}]}
        if path=="/executors/rent-by-spec":
            assert body["dry_run"] is True and self.ledger.get(self.run_id)["stage"]=="quote"
            return {"success":True,"dry_run":True,"pod_id":POD if self.quote_pod else None,
                    "selected_executor":{"id":NODE},"price_per_hour":.30,"alternatives_considered":[]}
        if path==f"/executors/{NODE}/rent":
            assert self.ledger.get(self.run_id)["stage"]=="rent"
            assert self.ledger.get(self.run_id)["request_id"]==idem
            assert body["expected_price_per_gpu_hour"]==.29
            self.pods=[{"id":POD,"pod_name":name,"executor_id":NODE,
                        "status":"RUNNING","gpu_count":1,"rental_tier":"secure",
                        "created_at":NOW.isoformat(),"price":.30,
                        "ssh_connect_cmd":"ssh -p 12345 root@8.8.8.8"}]
            self.pods[0].update(self.boot_fields)
            if self.wrong_node:self.pods[0]["executor_id"]="99999999-4444-4333-8222-111111111111"
            if self.unknown_rent:raise TimeoutError()
            return {"success":True,"pod_id":POD}
        if path==f"/pods/{POD}/schedule-removal":
            assert self.ledger.get(self.run_id)["pod_id"]==POD
            self.pods[0].update(body)
            return {}
        if path==f"/pods/{POD}":
            return dict(self.pods[0])
        if path.startswith(f"/pods/{POD}?expected_name=") and method=="DELETE":
            assert path.endswith(name)
            self.events.append("delete")
            self.pods=[]
            return {"success":True}
        if path==f"/pods/{POD}/record":
            return None if self.no_bill else {"pod_id":POD,"pod_name":name,"removed":True,"total":.0357,"billed_seconds":428}
        raise AssertionError(path)


class Tests(unittest.TestCase):
    def setUp(self):
        self.exp=Experiment.load(MANIFEST)
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.ledger=Ledger(Path(self.temp.name)/"ledger.sqlite")
        self.addCleanup(self.ledger.db.close)
        self.http=Fake(self.exp,self.ledger)
        self.provider=Lium(self.http,lambda image,tag,digest:(image,tag,digest)==(self.exp.image,self.exp.tag,self.exp.digest))
        self.snapshots=[]
        def preserve(receipt,files):
            self.http.events.append("preserve")
            self.snapshots.append((json.loads(receipt),dict(files)))
            return durable_ack(receipt,files)
        self.preserve=Mock(side_effect=preserve)
        def workload(endpoint,exp,deadline,snapshot):
            self.assertEqual(endpoint,("8.8.8.8",12345))
            self.assertEqual(exp.entrypoint,"run.sh")
            self.assertTrue(snapshot({"remote.log":b"safe synthetic log"}))
            return 0,reports(exp),True,True
        self.workload=Mock(side_effect=workload)
        self.capture=Mock(return_value=({},False,False))

    def invoke(self,run=1,approved=True):
        self.http.run_id=run
        return execute(self.exp,ledger=self.ledger,provider=self.provider,run=run,
                       sha="a"*40,ownership_key=KEY,pubkey="ssh-ed25519 synthetic",
                       owner_approved=approved,workload=self.workload,capture=self.capture,
                       preserve=self.preserve,validate_reports=validate_reports,
                       now=lambda:NOW,sleep=lambda _:None)

    def test_end_to_end(self):
        r=self.invoke()
        self.assertEqual(r["state"],"closed")
        self.assertEqual(r["charged_micros"],35700)
        self.assertTrue(r["workload_success"])
        self.assertEqual(self.http.events,["preserve","preserve","delete"])
        self.assertEqual(self.ledger.used(NOW),35700)
        self.assertEqual(len([c for c in self.http.calls if c[0].endswith("/rent")]),1)
        self.assertEqual(self.snapshots[-1][0]["stage"],"preservation_pending")
        self.assertIn("remote.log",self.snapshots[-1][1])
        self.assertEqual(self.http.pods,[])
        with self.assertRaises(Exception):self.invoke()
        self.assertEqual(len([c for c in self.http.calls if c[0].endswith("/rent")]),1)

    def test_no_owner_permission(self):
        with self.assertRaises(PermissionError):self.invoke(approved=False)
        self.assertEqual(self.http.calls,[])

    def test_unknown_rent_never_retry(self):
        self.http.unknown_rent=True
        r=self.invoke()
        self.assertEqual(r["state"],"unknown")
        self.assertEqual(self.ledger.used(NOW),300000)
        self.workload.assert_not_called()
        self.assertFalse(any(c[1]=="DELETE" for c in self.http.calls))

    def test_unexpected_quote_pod(self):
        self.http.quote_pod=True
        r=self.invoke()
        self.assertEqual(r["unexpected_pod_id"],POD)
        self.assertFalse(any(c[0].endswith("/rent") for c in self.http.calls))
        self.assertEqual(self.ledger.used(NOW),300000)

    def test_wrong_identity_no_workload(self):
        self.http.wrong_node=True
        r=self.invoke()
        self.workload.assert_not_called()
        self.assertFalse(r["workload_success"])
        self.assertEqual(self.http.events,["preserve","delete"])

    def test_preservation_failure_no_delete(self):
        self.preserve.side_effect=None
        self.preserve.return_value={}
        r=self.invoke()
        self.assertEqual(r["state"],"unknown")
        self.assertFalse(any(c[1]=="DELETE" for c in self.http.calls))

    def test_failed_workload_final_capture(self):
        self.workload.side_effect=TimeoutError
        self.capture.return_value=({"remote.log":b"last"},True,False)
        r=self.invoke()
        self.assertEqual(r["state"],"closed")
        self.assertEqual(r["telemetry_state"],"partial")
        self.capture.assert_called_once()
        self.assertEqual(self.http.events,["preserve","delete"])

    def test_missing_bill_retains_reserve(self):
        self.http.no_bill=True
        r=self.invoke()
        self.assertEqual(r["stage"],"verified_absent_billing_pending")
        self.assertEqual(self.ledger.used(NOW),300000)

    def test_budget_across_midnight_and_reopen(self):
        for run in (1,2,3):
            self.ledger.reserve(run,NOW,self.exp,"a"*40,lease_name(run,KEY),True)
        self.assertEqual(self.ledger.used(NOW),900000)
        tomorrow=NOW+dt.timedelta(days=1)
        with self.assertRaises(RuntimeError):
            self.ledger.reserve(4,tomorrow,self.exp,"a"*40,lease_name(4,KEY),True)
        again=Ledger(Path(self.temp.name)/"ledger.sqlite")
        try:self.assertEqual(again.used(tomorrow),900000)
        finally:again.db.close()
        self.assertEqual(self.http.calls,[])

    def test_concurrent_budget_reservation(self):
        exp=replace(self.exp,max_hourly_micros=600000)
        barrier=Barrier(2)
        def contender(run):
            db=Ledger(Path(self.temp.name)/"ledger.sqlite")
            try:
                barrier.wait(timeout=5)
                try:
                    db.reserve(run,NOW,exp,"a"*40,lease_name(run,KEY),True)
                    return "accepted"
                except RuntimeError:
                    return "rejected"
            finally:db.db.close()
        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes=list(pool.map(contender,(1,2)))
        self.assertCountEqual(outcomes,["accepted","rejected"])
        self.assertEqual(self.ledger.used(NOW),600000)

    def test_orphan_cleaner_adapter_integration(self):
        self.http.unknown_rent=True
        self.invoke()  # provider has created a pod but lost the response
        self.assertEqual(len(self.http.pods),1)
        later=NOW+dt.timedelta(minutes=52)
        run={"id":1,"repository":{"full_name":REPO},"head_repository":{"full_name":REPO},
             "path":RUN_PATH,"head_branch":"main","event":"workflow_dispatch","run_attempt":1,
             "actor":{"login":"ILayZ"},"triggering_actor":{"login":"ILayZ"},
             "status":"completed","head_sha":"a"*40,"run_started_at":NOW.isoformat(),
             "updated_at":(NOW+dt.timedelta(minutes=1)).isoformat()}
        closed=sweep(self.provider,lambda _:run,KEY,lambda _:{"remote.log":b"prior"},
                     lambda *_:({},False,False),self.preserve,lambda _:None,
                     now=lambda:later,clock=lambda:0)
        self.assertEqual(closed[0]["cleanup"],"verified_absent")
        self.assertEqual(closed[0]["telemetry"]["status"],"partial")
        self.assertEqual(self.http.events,["preserve","delete"])
        # Ledger reconciliation is deliberately explicit, not inferred from absence.
        self.assertEqual(self.ledger.get(1)["state"],"unknown")
        wrong={**closed[0],"pod_name":"other"}
        self.assertEqual(reconcile(self.ledger,self.provider,1,wrong,now=later)["state"],"unknown")
        self.assertEqual(reconcile(self.ledger,self.provider,1,closed[0],now=later)["state"],"closed")
        self.assertEqual(self.ledger.used(later),35700)

    def test_boot_over_limit_current_and_future(self):
        for run, fields in enumerate((
            {"status":"PENDING","price":.31},
            {"status":"STARTING","price":None,"pending_price":.31,
             "price_change_effective_at":(NOW+dt.timedelta(minutes=20)).isoformat()},
            {"status":"STARTING","price":"bad"},
        ),start=10):
            self.http.boot_fields=fields
            before=self.workload.call_count
            r=self.invoke(run)
            self.assertEqual(self.workload.call_count,before)
            self.assertFalse(r["workload_success"])
            self.assertEqual(r["stage"],"verified_absent")

    def test_quote_anomaly_requires_manual_reconciliation(self):
        self.http.quote_pod=True
        r=self.invoke()
        proof={"pod_id":POD,"pod_name":r["name"],"head_sha":r["head_sha"],
               "cleanup":"verified_absent","run_id":1,"node":NODE}
        self.assertEqual(reconcile(self.ledger,self.provider,1,proof,now=NOW)["state"],"unknown")
        self.assertEqual(self.ledger.used(NOW),300000)

    def test_digest_mismatch_no_native_quote(self):
        self.provider.verify_image=lambda *_:False
        r=self.invoke()
        self.assertEqual(r["state"],"rejected")
        self.assertFalse(any(c[1]=="POST" for c in self.http.calls))

if __name__=="__main__":
    unittest.main()
