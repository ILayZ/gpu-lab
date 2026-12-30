"""Standalone ALoMa mode tests; real API never called."""
import datetime as dt
import hashlib
import io
import json
import os
import subprocess
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import lium_job as job
from test_job import FakeRun, NODE, SafetyTests, results_archive

POD="123e4567-e89b-12d3-a456-426614174000"


class Standalone(unittest.TestCase):
    def setUp(self):
        names=("WORKLOAD","POD_PREFIX","PACKAGE_FILES","RUN_MODE","HERE","RESULTS","REMOTE","CONFIRM","QUOTE_CONFIRM","MAX_RENT_ATTEMPTS")
        restore=patch.multiple(job,**{n:getattr(job,n) for n in names})
        restore.start();self.addCleanup(restore.stop)
        job.configure_aloma()
        self.env={"CONFIRM":job.CONFIRM,"GITHUB_REPOSITORY":"ILayZ/lumine2-fnaf","GITHUB_REF":"refs/heads/main",
                  "GITHUB_WORKFLOW_REF":"ILayZ/lumine2-fnaf/.github/workflows/aloma-gpu.yml@refs/heads/main",
                  "GITHUB_EVENT_NAME":"workflow_dispatch","GITHUB_ACTOR":"ILayZ","GITHUB_TRIGGERING_ACTOR":"ILayZ",
                  "GITHUB_RUN_ATTEMPT":"1","GITHUB_RUN_ID":"123","LIUM_API_KEY":"fake"}
        self.name="aloma-bench-123"
        self.template=dict(id=job.TEMPLATE,docker_image="daturaai/pytorch",docker_image_tag=job.TAG)
        self.node=SafetyTests().node()
        self.quote=SafetyTests().quote()

    def test_explicit_context_and_namespace(self):
        self.assertEqual(job.MAX_RENT_ATTEMPTS,1)
        self.assertEqual(job.pod_name("123"),self.name)
        self.assertTrue(all((job.HERE/f).is_file() for f in job.PACKAGE_FILES))
        with patch.object(job,"api") as api:
            self.assertEqual(job.delete_and_verify("fake",POD,"madrona-bench-123"),"identity_mismatch_check_dashboard")
            with patch.dict(os.environ,self.env | {"GITHUB_WORKFLOW_REF":"other"},clear=True),self.assertRaises(SystemExit):
                job.main()
            with patch.dict(os.environ,self.env | {"CONFIRM":"rent cheapest RTX4090 1h max $0.30"},clear=True),self.assertRaises(SystemExit):
                job.main()
            api.assert_not_called()

    def test_remote_failure_retains_hash_and_deletes_exact_own_pod(self):
        row=dict(id=POD,pod_name=self.name,executor_id=NODE,gpu_count="1",status="RUNNING",rental_tier="spot",
                 price=.26,ssh_connect_cmd="ssh -p 40100 root@85.247.15.144",
                 removal_scheduled_at=dt.datetime.now(dt.timezone.utc).isoformat())
        replies=[[self.template],[],{"count":1,"nodes":[self.node]},self.quote,[],
                 {"success":True,"pod_id":POD},row,{},row,{},[],{"pod_id":POD,"removed":True}]
        contents=b"synthetic ALoMa failure"
        copies=0
        def fake_run(cmd,**kwargs):
            nonlocal copies
            if cmd[0]=="ssh-keygen":
                Path(cmd[-1]+".pub").write_text("ssh-ed25519 fake")
            elif "mkdir -p" in cmd[-1]:
                with tarfile.open(fileobj=io.BytesIO(kwargs["input"]),mode="r:gz") as t:
                    self.assertEqual(t.getnames(),list(job.PACKAGE_FILES))
            elif "tar -czf" in cmd[-1]:
                copies+=1
                if copies>1:return type("Result",(),{"returncode":255})()
                kwargs["stdout"].write(results_archive({"aloma-report.log":contents}))
            return type("Result",(),{"returncode":0})()
        def fake_popen(cmd,**kwargs):
            self.assertIn("run.sh cuda",cmd[-1])
            class GrowingLog(FakeRun):
                def wait(self,timeout=None):
                    if len(self.steps)==1:
                        kwargs["stdout"].write(b"last log")
                        kwargs["stdout"].flush()
                    return super().wait(timeout)
            kwargs["stdout"].write(b"first log")
            kwargs["stdout"].flush()
            return GrowingLog(subprocess.TimeoutExpired("ssh",45),1)
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,self.env,clear=True):
            with patch.object(job,"RESULTS",Path(d)),patch.object(job,"api",side_effect=replies) as api,patch.object(job.subprocess,"run",side_effect=fake_run),patch.object(job.subprocess,"Popen",side_effect=fake_popen),patch.object(job.signal,"signal"),patch.object(job.time,"sleep"):
                with self.assertRaisesRegex(RuntimeError,"benchmark incomplete"):
                    job.main()
                r=json.loads((Path(d)/"controller.json").read_text())
                self.assertEqual(r["workload"],"aloma")
                self.assertEqual(r["cleanup"],"verified_absent")
                self.assertEqual(r["telemetry"]["manifest"]["aloma-report.log"],{"bytes":len(contents),"sha256":hashlib.sha256(contents).hexdigest()})
                self.assertEqual(r["telemetry"]["status"],"partial")
                self.assertEqual(r["telemetry"]["manifest"]["remote.log"],{"bytes":len(b"first loglast log"),"sha256":hashlib.sha256(b"first loglast log").hexdigest()})
                rents=[c for c in api.call_args_list if c.args[0].endswith("/rent")]
                self.assertEqual(len(rents),1)
                self.assertEqual(rents[0].args[2]["pod_name"],self.name)
                deletes=[c for c in api.call_args_list if c.args[1:2]==("DELETE",)]
                self.assertEqual(len(deletes),1)
                self.assertEqual(deletes[0].args[0],f"/pods/{POD}?expected_name={self.name}")

    def test_wrong_response_uuid_not_scheduled(self):
        row={"id":POD,"pod_name":"unrelated"}
        replies=[[self.template],[],{"count":1,"nodes":[self.node]},self.quote,[],
                 {"success":True,"pod_id":POD},row,RuntimeError("Lium API HTTP 409 (DELETE)")]
        def keygen(cmd,**kwargs):Path(cmd[-1]+".pub").write_text("ssh-ed25519 fake")
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,self.env,clear=True):
            with patch.object(job,"RESULTS",Path(d)),patch.object(job,"api",side_effect=replies) as api,patch.object(job.subprocess,"run",side_effect=keygen),patch.object(job.signal,"signal"),patch.object(job.time,"sleep"):
                with self.assertRaisesRegex(RuntimeError,"pre-schedule identity mismatch"):
                    job.main()
                self.assertFalse(any(c.args[0].endswith("schedule-removal") for c in api.call_args_list))
                deletes=[c for c in api.call_args_list if c.args[1:2]==("DELETE",)]
                self.assertEqual(deletes[0].args[0],f"/pods/{POD}?expected_name={self.name}")
                r=json.loads((Path(d)/"controller.json").read_text())
                self.assertEqual(r["cleanup"],"identity_mismatch_check_dashboard")
                self.assertEqual(r["telemetry"]["status"],"unavailable")

    def test_final_manifest_error_still_deletes_but_fails_success_gate(self):
        row=dict(id=POD,pod_name=self.name,executor_id=NODE,gpu_count="1",status="RUNNING",rental_tier="spot",
                 price=.26,ssh_connect_cmd="ssh -p 40100 root@85.247.15.144",
                 removal_scheduled_at=dt.datetime.now(dt.timezone.utc).isoformat())
        replies=[[self.template],[],{"count":1,"nodes":[self.node]},self.quote,[],
                 {"success":True,"pod_id":POD},row,{},row,{},[],{"pod_id":POD,"removed":True}]
        def fake_run(cmd,**kwargs):
            if cmd[0]=="ssh-keygen":Path(cmd[-1]+".pub").write_text("ssh-ed25519 fake")
            elif "tar -czf" in cmd[-1]:kwargs["stdout"].write(results_archive({"aloma-report.json":b"{}"}))
            return type("Result",(),{"returncode":0})()
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,self.env,clear=True):
            with patch.object(job,"RESULTS",Path(d)),patch.object(job,"api",side_effect=replies) as api,patch.object(job.subprocess,"run",side_effect=fake_run),patch.object(job.subprocess,"Popen",FakeRun(0)),patch.object(job,"validate_aloma_results"),patch.object(job,"aloma_manifest",side_effect=[{"aloma-report.json":{"bytes":2,"sha256":"0"*64}},OSError()]),patch.object(job.signal,"signal"),patch.object(job.time,"sleep"):
                with self.assertRaisesRegex(SystemExit,"final telemetry/result not confirmed"):
                    job.main()
                r=json.loads((Path(d)/"controller.json").read_text())
                self.assertEqual(r["cleanup"],"verified_absent")
                self.assertEqual(r["state"],"partial_or_failure")
                self.assertNotIn("manifest",r["telemetry"])
                self.assertTrue(any(c.args[1:2]==("DELETE",) for c in api.call_args_list))

    def test_quote_only_never_names_rent(self):
        replies=[[self.template],[],{"count":1,"nodes":[self.node]},self.quote,[],[],[],[]]
        def keygen(cmd,**kwargs):Path(cmd[-1]+".pub").write_text("ssh-ed25519 fake")
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,self.env | {"CONFIRM":job.QUOTE_CONFIRM},clear=True):
            with patch.object(job,"RESULTS",Path(d)),patch.object(job,"api",side_effect=replies) as api,patch.object(job.subprocess,"run",side_effect=keygen),patch.object(job.signal,"signal"),patch.object(job.time,"sleep"):
                job.quote_only()
                receipt=json.loads((Path(d)/"quote-only.json").read_text())
                self.assertEqual(receipt["paid_rental"],False)
                self.assertEqual(receipt["named_rent_requests"],0)
                self.assertFalse(any(c.args[0].endswith("/rent") for c in api.call_args_list))

    def test_definitive_rejection_no_second_paid_post(self):
        replies=[[self.template],[],{"count":1,"nodes":[self.node]},self.quote,[],
                 job.LiumAPIError(409,"POST","node_unavailable"),[]]
        def keygen(cmd,**kwargs):Path(cmd[-1]+".pub").write_text("ssh-ed25519 fake")
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,self.env,clear=True):
            with patch.object(job,"RESULTS",Path(d)),patch.object(job,"api",side_effect=replies) as api,patch.object(job.subprocess,"run",side_effect=keygen),patch.object(job.signal,"signal"),patch.object(job.time,"sleep"):
                with self.assertRaisesRegex(RuntimeError,"all bounded rent attempts"):
                    job.main()
                rents=[c for c in api.call_args_list if c.args[0].endswith("/rent")]
                self.assertEqual(len(rents),1)

    def test_inconsistent_archive_keeps_previous_bytes(self):
        with tempfile.TemporaryDirectory() as d,patch.object(job,"RESULTS",Path(d)):
            p=Path(d)/"aloma-report.log";p.write_bytes(b"valid")
            def fake_run(cmd,**kw):
                kw["stdout"].write(results_archive({"aloma-report.log":b"truncated"}))
                return type("Result",(),{"returncode":1})()
            with patch.object(job.subprocess,"run",side_effect=fake_run):
                t=job.Telemetry(["ssh"],{})
                self.assertFalse(t.copy(1))
                self.assertEqual(p.read_bytes(),b"valid")
            with self.assertRaises(ValueError):
                job.replace_results(results_archive({"secret.txt":b"no"}),Path(d))

if __name__=="__main__":
    unittest.main()
