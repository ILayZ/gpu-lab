import datetime as dt
import io
import json
import os
import shlex
from pathlib import Path
import subprocess
import tarfile
import tempfile
import time
import unittest
import uuid
from unittest.mock import patch

import bench
import lium_job as job
import nvrtc_probe

NODE = 'b76fbf9d-d729-4b0f-8e51-6f09b33414d6'
OTHER_NODE = '60f40ce2-0dcf-4438-9788-6f65cedc3178'


def results_archive(files):
    raw = io.BytesIO()
    with tarfile.open(fileobj=raw, mode="w:gz") as t:
        for name, content in files.items():
            item = tarfile.TarInfo("results/" + name)
            item.size = len(content)
            t.addfile(item, io.BytesIO(content))
    return raw.getvalue()


class FakeRun:
    """Remote benchmark: each step is a wait() result or exception."""
    def __init__(self, *steps):
        self.steps, self.killed = list(steps), False

    def __call__(self, cmd, **kwargs):
        return self

    def wait(self, timeout=None):
        if self.killed:
            return -9
        step = self.steps.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step

    def poll(self):
        return -9 if self.killed else None if self.steps else 0

    def kill(self):
        self.killed = True


TICK = subprocess.TimeoutExpired("ssh", 45)


class SafetyTests(unittest.TestCase):
    def node(self):
        return dict(id=NODE, country_code="FR", city="Saint-Martin-le-Vinoux",
                    gpu_model="RTX 4090", gpu_memory_gb=24, tier="spot",
                    available_now=True, available_gpu_count=1, min_rentable_gpu_count=1,
                    price_per_gpu_hour=.26, disk_free_gb=246, ram_gb=31, cuda_driver="13.2")

    def test_exact_offer_requirements_without_geography(self):
        node = self.node()
        self.assertEqual(job.validate_offer({"count":1,"nodes":[node]})["id"], NODE)
        foreign = node | {"id":OTHER_NODE,"country_code":"US","city":"New York","price_per_gpu_hour":.20}
        self.assertEqual(job.validate_offer({"count":2,"nodes":[node,foreign]})["id"],OTHER_NODE)
        for k, v in (("id", "invalid"), ("price_per_gpu_hour", .31), ("available_now", False),
                     ("gpu_memory_gb", 48), ("min_rentable_gpu_count", 2),
                     ("disk_free_gb", 79), ("ram_gb",23), ("cuda_driver","12.7"), ("tier","unknown"),
                     ("gpu_model","RTX 4090 48GB"), ("available_gpu_count",0), ("price_per_gpu_hour",float("nan"))):
            with self.subTest(k=k), self.assertRaises(RuntimeError):
                job.validate_offer({"count":1,"nodes":[node | {k:v}]})

    def test_secure_regular_and_spot_price_selection(self):
        node=self.node()
        secure=node | {"id":OTHER_NODE,"tier":"secure","price_per_gpu_hour":.30,"spot_price_per_gpu_hour":.21,"spot_available_gpu_count":1}
        selected=job.validate_offer({"count":2,"nodes":[node,secure]})
        self.assertEqual((selected["id"],selected["selected_price"],selected["rent_as_spot"],selected["selected_tier"]),(NODE,.26,False,"spot"))
        secure["available_gpu_count"]=0
        with self.assertRaises(RuntimeError):
            job.validate_offer({"count":1,"nodes":[secure]})
        secure["available_gpu_count"]=1
        secure["spot_available_gpu_count"]=0
        self.assertEqual(job.validate_offer({"count":2,"nodes":[node,secure]})["id"],NODE)
        selected=job.validate_offer({"count":1,"nodes":[secure]})
        self.assertEqual((selected["selected_price"],selected["rent_as_spot"],selected["selected_tier"]),(.30,False,"secure"))
        payload=job.provision_payload("ssh-ed25519 fake","123",selected)
        self.assertEqual(payload["expected_price_per_gpu_hour"],.29)
        self.assertFalse(payload["rent_as_spot"])

    def test_equal_rate_prefer_secure_then_reliability_and_disk(self):
        node=self.node()
        secure=node | {"id":OTHER_NODE,"tier":"secure"}
        selected=job.validate_offer({"count":2,"nodes":[node,secure]})
        self.assertEqual(selected["id"],OTHER_NODE)
        secure["tier"]="spot"
        secure["reliability_score"]=99
        self.assertEqual(job.validate_offer({"count":2,"nodes":[node,secure]})["id"],OTHER_NODE)
        secure["reliability_score"]=None
        secure["disk_free_gb"]=300
        self.assertEqual(job.validate_offer({"count":2,"nodes":[node,secure]})["id"],OTHER_NODE)
        with self.assertRaises(RuntimeError):
            job.validate_offer({"count":2,"nodes":[node,node]})

    def test_template(self):
        row = dict(id=job.TEMPLATE, docker_image="daturaai/pytorch", docker_image_tag=job.TAG)
        job.validate_template([row])
        with self.assertRaises(RuntimeError):
            job.validate_template([row | {"docker_image_tag": "latest"}])

    def test_ssh_arguments(self):
        self.assertEqual(job.parse_ssh("ssh -o HostKeyAlias=lium-abc -p 40100 root@85.247.15.144"),
                         ("85.247.15.144", 40100))
        for bad in ("ssh -p 22 root@127.0.0.1", "ssh -p 22 root@8.8.8.8 -o ProxyCommand=evil",
                    "sh -p 22 root@8.8.8.8", "ssh -p 22 root@8.8.8.8 echo bad",
                    "ssh -p 65536 root@8.8.8.8", "ssh -p 22 user@8.8.8.8"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                job.parse_ssh(bad)

    def test_payload_bounded(self):
        selected = job.validate_offer({"count":1,"nodes":[self.node()]})
        p = job.provision_payload("ssh-ed25519 example", "123", selected)
        self.assertEqual(p["gpu_count"], 1)
        self.assertEqual(p["termination_hours"], 1)
        self.assertFalse(p["move_on_failed_start"])
        self.assertFalse(p["enable_backups"])
        self.assertFalse(p["enable_jupyter"])
        self.assertFalse(p["reserved"])
        self.assertEqual(p["expected_price_per_gpu_hour"], .26)
        self.assertFalse(p["rent_as_spot"])

    def test_unconfirmed_main_no_api(self):
        with patch.dict(os.environ, {"CONFIRM": "", "GITHUB_REF": "refs/heads/main"}, clear=True):
            with patch.object(job, "api") as api, self.assertRaises(SystemExit):
                job.main()
            api.assert_not_called()

    def quote(self, node=NODE, price=.26, alternatives=()):
        return {"success":True,"dry_run":True,"pod_id":None,"template_id":job.TEMPLATE,
                "selected_executor":{"id":node},"price_per_hour":price,
                "alternatives_considered":list(alternatives)}

    def test_native_dryrun_intersection_and_bandwidth(self):
        node=self.node()
        foreign=node | {"id":OTHER_NODE,"tier":"spot","price_per_gpu_hour":.25}
        unsupported="123e4567-e89b-12d3-a456-426614174111"
        wrong=node | {"id":unsupported,"gpu_memory_gb":48,"price_per_gpu_hour":.20}
        low=node | {"id":"123e4567-e89b-12d3-a456-426614174222","network_download_mbps":99}
        feed={"count":4,"nodes":[node,foreign,wrong,low]}
        self.assertEqual(len(job.candidate_offers(feed)),2)
        with patch.object(job,"api",side_effect=[feed,self.quote(unsupported,.20,[{"id":NODE,"price_per_hour":.26},{"id":OTHER_NODE,"price_per_hour":.25}]),[]]) as api:
            selected=job.select_live_offer("fake","123",1,set(),"key")
            self.assertEqual(selected["id"],OTHER_NODE)
            self.assertEqual(selected["selected_price"],.25)
            posts=[c for c in api.call_args_list if c.args[1:2]==("POST",)]
            self.assertEqual(len(posts),1)
            self.assertTrue(all(c.args[2].get("dry_run") is True for c in posts))
            self.assertTrue(all("idem" not in c.kwargs for c in posts))
            self.assertTrue(all(c.args[2]["user_public_key"] == "fake" and c.args[2]["gpu_type"] == "RTX 4090" for c in posts))
            self.assertTrue(all(c.args[2]["max_price_per_gpu_hour"]==.30 for c in posts))
        with self.assertRaises(RuntimeError):
            job.dryrun_quotes(self.quote() | {"pod_id":NODE})
        with self.assertRaises(RuntimeError):
            job.dryrun_quotes(self.quote() | {"dry_run":False})
        self.assertEqual(job.dryrun_quotes(self.quote(price=.31)),{})
        self.assertEqual(job.dryrun_quotes(self.quote() | {"template_id": OTHER_NODE}),{NODE:.26})

    def test_native_minimal_payload_and_static_validation_classification(self):
        payload = job.dryrun_payload("fake", "123")
        self.assertEqual(payload, {"dry_run":True,"pod_name":"madrona-bench-123",
            "user_public_key":"fake","gpu_type":"RTX 4090","gpu_count":1,
            "min_vram_gb":24,"min_ram_gb":24,"min_disk_gb":80,
            "min_download_mbps":100,"max_price_per_gpu_hour":.30,"termination_hours":1,
            "enable_backups":False,"move_on_failed_start":False})
        self.assertNotIn("rent_as_spot",payload)
        data={"detail":[{"loc":["__root__"],"type":"value_error",
            "msg":"Value error, template_id or dockerfile_content secret-test",
            "input":"secret-test","ctx":{"error":"secret-test"}}]}
        result=job.safe_validation_fields(json.dumps(data).encode())
        self.assertEqual(result,[{"loc":["__root__"],"type":"value_error","reason":"template_or_dockerfile"}])
        self.assertNotIn("secret-test",json.dumps(result))

    def test_sanitized_error_metadata_and_definite_denial_allowlist(self):
        rid="123e4567-e89b-12d3-a456-426614174000"
        raw=json.dumps({"error":{"code":"node_unavailable","message":"secret", "request_id":rid}}).encode()
        code,req=job.safe_error_fields(raw)
        self.assertEqual((code,req),("node_unavailable",rid))
        err=job.LiumAPIError(409,"POST",code,req)
        self.assertTrue(err.definitely_rejected_rent())
        self.assertEqual(err.diagnostic(),{"http_status":409,"error_code":"node_unavailable","request_id":rid})
        self.assertEqual(job.safe_error_fields(b'{"error":{"code":"secret","request_id":"secret"}}'),(None,None))
        for contradictory in ({"success":True,"error":{"code":"node_unavailable"}},
                              {"pod_id":rid,"error":{"code":"node_unavailable"}},
                              {"error":{"code":"node_unavailable","success":True}},
                              {"error":{"code":"node_unavailable","pod_id":rid}}):
            code,_=job.safe_error_fields(json.dumps(contradictory).encode())
            self.assertIsNone(code)
            self.assertFalse(job.LiumAPIError(409,"POST",code).definitely_rejected_rent())
        self.assertFalse(job.LiumAPIError(409,"POST","idempotency_outcome_unknown").definitely_rejected_rent())
        self.assertFalse(job.LiumAPIError(500,"POST","node_unavailable").definitely_rejected_rent())
        self.assertFalse(job.LiumAPIError(409,"POST").definitely_rejected_rent())
        raw=json.dumps({"detail":[{"loc":["body","gpu_type"],"type":"literal_error","msg":"secret","input":"secret"},{"loc":["header","idempotency-key"],"type":"uuid_version"},{"loc":["body","private-token"],"type":"private-token"}]}).encode()
        self.assertEqual(job.safe_validation_fields(raw),[{"loc":["body","gpu_type"],"type":"literal_error"},{"loc":["header","idempotency-key"],"type":"uuid_version"},{"loc":["body","other"],"type":"other"}])
        self.assertNotIn("secret",json.dumps(job.LiumAPIError(422,"POST","validation_error",None,job.safe_validation_fields(raw)).diagnostic()))

    def test_quote_only_never_names_paid_rental_even_when_validation_fails(self):
        env={"CONFIRM":job.QUOTE_CONFIRM,"GITHUB_REPOSITORY":"ILayZ/lumine2-fnaf","GITHUB_REF":"refs/heads/main",
             "GITHUB_RUN_ATTEMPT":"1","GITHUB_RUN_ID":"123","LIUM_API_KEY":"fake"}
        template=dict(id=job.TEMPLATE,docker_image="daturaai/pytorch",docker_image_tag=job.TAG)
        feed={"count":1,"nodes":[self.node()]}
        def keygen(cmd,**kwargs): Path(cmd[-1]+".pub").write_text("ssh-ed25519 fake")
        for fail in (False, True):
            with self.subTest(fail=fail),tempfile.TemporaryDirectory() as d,patch.dict(os.environ,env,clear=True):
                first=job.LiumAPIError(422,"POST","validation_error",None,[{"loc":["body","gpu_type"],"type":"literal_error"}]) if fail else self.quote()
                replies=[[template],[],feed,first]+([] if fail else [[]])+[[],[],[]]
                with patch.object(job,"RESULTS",Path(d)),patch.object(job,"api",side_effect=replies) as api,patch.object(job.subprocess,"run",side_effect=keygen),patch.object(job.time,"sleep"),patch.object(job.signal,"signal"):
                    if fail:
                        with self.assertRaises(job.LiumAPIError):
                            job.quote_only()
                    else:
                        job.quote_only()
                    receipt=json.loads((Path(d)/"quote-only.json").read_text())
                    self.assertEqual(receipt["named_rent_requests"],0)
                    self.assertTrue(receipt["account_own_name_absent"])
                    self.assertFalse(receipt["paid_rental"])
                    posts=[c for c in api.call_args_list if c.args[1:2]==("POST",)]
                    self.assertEqual(len(posts),1)
                    self.assertTrue(all(c.args[0]=="/executors/rent-by-spec" and c.args[2]["dry_run"] is True and "idem" not in c.kwargs for c in posts))
                    if fail:
                        self.assertEqual(receipt["validation"],[{"loc":["body","gpu_type"],"type":"literal_error"}])
                    else:
                        self.assertEqual(receipt["state"],"quote_confirmed_no_pod")
                        self.assertEqual(receipt["node"],NODE)
                with patch.object(job,"api") as api:
                    with self.assertRaises(SystemExit):
                        job.main()
                    api.assert_not_called()

    def _lifecycle(self, rent_response, schedule_response=None):
        env = {"CONFIRM": job.CONFIRM, "GITHUB_REPOSITORY": "ILayZ/lumine2-fnaf",
               "GITHUB_REF": "refs/heads/main", "GITHUB_RUN_ATTEMPT": "1",
               "GITHUB_RUN_ID": "123", "LIUM_API_KEY": "fake"}
        template = dict(id=job.TEMPLATE, docker_image="daturaai/pytorch",
                        docker_image_tag=job.TAG)
        calls = [[template], [], {"count":1,"nodes":[self.node()]}, self.quote(), [], rent_response]
        if schedule_response is not None:
            pod = "123e4567-e89b-12d3-a456-426614174000"
            row = dict(id=pod, pod_name="madrona-bench-123", executor_id=NODE, gpu_count="1", status="STARTING")
            calls += [schedule_response, {}, [], {"pod_id": pod, "removed": True, "billed_seconds": 10, "total": .001}]
        else:
            calls += [[]] * 6
        def fake_keygen(cmd, **kwargs):
            Path(cmd[-1] + ".pub").write_text("ssh-ed25519 fake")
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, env, clear=True):
            with patch.object(job, "RESULTS", Path(d)), patch.object(job, "api", side_effect=calls) as api, patch.object(job.subprocess, "run", side_effect=fake_keygen), patch.object(job.time,"sleep"), patch.object(job.signal,"signal"):
                with self.assertRaises(RuntimeError):
                    job.main()
                return api.call_args_list, (Path(d) / "controller.json").read_text()

    def test_confirmed_rent_cleanup_if_schedule_fails(self):
        pod = "123e4567-e89b-12d3-a456-426614174000"
        calls, receipt = self._lifecycle({"success": True, "pod_id": pod},
                                         RuntimeError("schedule failed"))
        self.assertEqual(len(calls), 10)
        self.assertEqual(calls[-3].args[:2], (f"/pods/{pod}?expected_name=madrona-bench-123", "DELETE"))
        self.assertIn("verified_absent", receipt)
        self.assertIn("billed_seconds", receipt)

    def test_after_packaging_remote_failure_cleanup_uses_original_name(self):
        pod = "123e4567-e89b-12d3-a456-426614174000"
        name = "madrona-bench-123"
        row = dict(id=pod, pod_name=name, executor_id=OTHER_NODE, gpu_count="1",
                   status="RUNNING", rental_tier="spot", price=.25,
                   ssh_connect_cmd="ssh -p 40100 root@85.247.15.144",
                   removal_scheduled_at=dt.datetime.now(dt.timezone.utc).isoformat())
        env = {"CONFIRM": job.CONFIRM, "GITHUB_REPOSITORY": "ILayZ/lumine2-fnaf",
               "GITHUB_REF": "refs/heads/main", "GITHUB_RUN_ATTEMPT": "1",
               "GITHUB_RUN_ID": "123", "LIUM_API_KEY": "fake"}
        template = dict(id=job.TEMPLATE, docker_image="daturaai/pytorch",
                        docker_image_tag=job.TAG)
        foreign = self.node() | {"id":OTHER_NODE,"country_code":"AE","city":"Abu Dhabi","tier":"spot","price_per_gpu_hour":.25}
        replies = [[template], [], {"count":2,"nodes":[self.node(),foreign]}, self.quote(OTHER_NODE,.25), [],
                   {"success":True,"pod_id":pod}, {}, row, {}, [],
                   {"pod_id":pod,"removed":True}]
        def fake_run(cmd, **kwargs):
            if cmd[0] == "ssh-keygen":
                Path(cmd[-1] + ".pub").write_text("ssh-ed25519 fake")
            elif "mkdir -p" in cmd[-1]:
                with tarfile.open(fileobj=io.BytesIO(kwargs["input"]),mode="r:gz") as t:
                    self.assertEqual(t.getnames(), ["run.sh", "bench.py", "nvrtc_probe.py"])
            elif "tar -czf" in cmd[-1]:
                with tarfile.open(fileobj=kwargs["stdout"],mode="w:gz") as t:
                    item=tarfile.TarInfo("results/configure.log")
                    content=b"mock build failure"
                    item.size=len(content)
                    t.addfile(item,io.BytesIO(content))
            return type("Result", (), {"returncode": 0})()
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ,env,clear=True):
            with patch.object(job.subprocess,"Popen",FakeRun(1)), patch.object(job,"RESULTS",Path(d)), patch.object(job,"api",side_effect=replies) as api, patch.object(job.subprocess,"run",side_effect=fake_run), patch.object(job.time,"sleep"), patch.object(job.signal,"signal"):
                with self.assertRaisesRegex(RuntimeError,"benchmark incomplete"):
                    job.main()
                receipt=json.loads((Path(d)/"controller.json").read_text())
                self.assertEqual(receipt["pod_name"],name)
                self.assertEqual(receipt["node"],OTHER_NODE)
                self.assertEqual(receipt["quote_usd_per_hour"],.25)
                self.assertEqual(receipt["selected_model"],"RTX 4090")
                self.assertEqual(receipt["selected_gpu_memory_gb"],24)
                self.assertEqual(receipt["selected_country"],"AE")
                self.assertEqual(receipt["selected_city"],"Abu Dhabi")
                rents=[c for c in api.call_args_list if c.args[0].endswith("/rent")]
                self.assertEqual(len(rents),1)
                self.assertEqual(rents[0].args[0],f"/executors/{OTHER_NODE}/rent")
                self.assertFalse(rents[0].args[2]["rent_as_spot"])
                self.assertEqual(receipt["cleanup"],"verified_absent")
                self.assertEqual(receipt["remote_exit_code"],1)
                self.assertEqual(receipt["telemetry"]["status"],"complete")
                self.assertEqual((Path(d)/"configure.log").read_bytes(),b"mock build failure")
                deletes=[c for c in api.call_args_list if c.args[1:2]==("DELETE",)]
                self.assertEqual(len(deletes),1)
                self.assertEqual(deletes[0].args[0],f"/pods/{pod}?expected_name={name}")

    def test_cleanup_provider_name_guard_and_no_predelete_read(self):
        pod = "123e4567-e89b-12d3-a456-426614174000"
        name = "madrona-bench-123"
        with patch.object(job,"list_pods") as listing, patch.object(job,"api",side_effect=RuntimeError("Lium API HTTP 409 (DELETE)")) as api:
            self.assertEqual(job.delete_and_verify("fake",pod,name),"identity_mismatch_check_dashboard")
            listing.assert_not_called()
            self.assertEqual(api.call_args.args,(f"/pods/{pod}?expected_name={name}","DELETE"))
            self.assertEqual(job.delete_and_verify("fake",pod,"bench.py"),"identity_mismatch_check_dashboard")
            self.assertEqual(api.call_count,1)

    def test_cleanup_retries_same_identity_despite_transport_and_read_errors(self):
        pod = "123e4567-e89b-12d3-a456-426614174000"
        name = "madrona-bench-123"
        row = dict(id=pod, pod_name=name, executor_id="wrong", gpu_count="2")
        with patch.object(job,"list_pods",side_effect=[TimeoutError(),[row],[]]), patch.object(job,"api",side_effect=[TimeoutError(),{}]) as api, patch.object(job.time,"sleep"):
            self.assertEqual(job.delete_and_verify("fake",pod,name),"verified_absent")
            deletes=[c for c in api.call_args_list if c.args[1:2]==("DELETE",)]
            self.assertEqual(len(deletes),2)
            self.assertTrue(all(c.args[0]==f"/pods/{pod}?expected_name={name}" for c in deletes))

    def test_fallback_cleanup_uses_only_receipt_from_this_run(self):
        pod = "123e4567-e89b-12d3-a456-426614174000"
        name = "madrona-bench-123"
        env = {"CONFIRM": job.CONFIRM, "GITHUB_REPOSITORY": "ILayZ/lumine2-fnaf",
               "GITHUB_REF": "refs/heads/main", "GITHUB_RUN_ATTEMPT": "1",
               "GITHUB_RUN_ID": "123", "LIUM_API_KEY": "fake"}
        receipt=dict(node=NODE,template=job.TEMPLATE,template_tag=job.TAG,
                     pod_name=name,pod_id=pod,state="running",cleanup="ttl_only", quote_usd_per_hour=.26, selected_tier="spot")
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ,env,clear=True):
            path=Path(d)/"controller.json"
            with patch.object(job,"RESULTS",Path(d)), patch.object(job,"delete_and_verify",return_value="verified_absent") as delete, patch.object(job,"billing_record",return_value={"removed":True}), patch.object(job.signal,"signal"):
                path.write_text(json.dumps(receipt | {"pod_name":"madrona-bench-999"}))
                with self.assertRaises(SystemExit):
                    job.cleanup_only()
                delete.assert_not_called()
                path.write_text(json.dumps(receipt))
                job.cleanup_only()
                delete.assert_called_once_with("fake",pod,name)
                job.cleanup_only()
                self.assertEqual(delete.call_count,1)

    def test_ambiguous_rent_never_retried_or_deleted_by_name(self):
        calls, receipt = self._lifecycle(RuntimeError("lost response"))
        self.assertEqual(len(calls), 12)
        self.assertEqual(calls[5].args[:2], (f"/executors/{NODE}/rent", "POST"))
        self.assertTrue(all(c.args==("/pods",) for c in calls[6:]))
        self.assertIn("unknown_check_dashboard_do_not_retry", receipt)

    def test_definite_rejection_advances_once_to_fresh_node_then_success(self):
        pod="123e4567-e89b-12d3-a456-426614174000"
        env={"CONFIRM":job.CONFIRM,"GITHUB_REPOSITORY":"ILayZ/lumine2-fnaf","GITHUB_REF":"refs/heads/main",
             "GITHUB_RUN_ATTEMPT":"1","GITHUB_RUN_ID":"123","LIUM_API_KEY":"fake"}
        template=dict(id=job.TEMPLATE,docker_image="daturaai/pytorch",docker_image_tag=job.TAG)
        first=job.validate_offer({"count":1,"nodes":[self.node()]})
        second=job.validate_offer({"count":1,"nodes":[self.node() | {"id":OTHER_NODE}]})
        def keygen(cmd,**kwargs): Path(cmd[-1]+".pub").write_text("ssh-ed25519 fake")
        replies=[[template],[],job.LiumAPIError(409,"POST","node_unavailable"),[],
                 {"success":True,"pod_id":pod},RuntimeError("schedule failed"),{},[],{"pod_id":pod,"removed":True}]
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,env,clear=True):
            responses=iter(replies)
            def mock_api(*args,**kwargs):
                if args[0].endswith("/rent"):
                    key=kwargs["idem"]
                    self.assertEqual(uuid.UUID(key).version,4)
                    before=json.loads((Path(d)/"controller.json").read_text())
                    self.assertEqual(before["attempts"][-1]["idempotency_key"],key)
                    self.assertEqual(before["state"],"rent_requested")
                reply=next(responses)
                if isinstance(reply,Exception):
                    raise reply
                return reply
            with patch.object(job,"RESULTS",Path(d)),patch.object(job,"api",side_effect=mock_api) as api,patch.object(job,"select_live_offer",side_effect=[first,second]) as select,patch.object(job.subprocess,"run",side_effect=keygen),patch.object(job.time,"sleep"),patch.object(job.signal,"signal"):
                with self.assertRaisesRegex(RuntimeError,"schedule failed"):
                    job.main()
                r=json.loads((Path(d)/"controller.json").read_text())
                self.assertEqual(r["attempts"][0]["outcome"],"definitively_rejected_no_pod")
                self.assertEqual(r["attempts"][1]["outcome"],"rented")
                self.assertEqual(r["node"],OTHER_NODE)
                self.assertEqual(r["cleanup"],"verified_absent")
                rents=[c for c in api.call_args_list if c.args[0].endswith("/rent")]
                self.assertEqual([c.args[0] for c in rents],[f"/executors/{NODE}/rent",f"/executors/{OTHER_NODE}/rent"])
                self.assertNotEqual(rents[0].kwargs["idem"],rents[1].kwargs["idem"])
                self.assertEqual(select.call_count,2)

    def test_unknown_409_is_not_retried(self):
        calls, receipt=self._lifecycle(job.LiumAPIError(409,"POST","idempotency_outcome_unknown"))
        self.assertEqual(len([c for c in calls if c.args[0].endswith("/rent")]),1)
        self.assertIn("idempotency_outcome_unknown",receipt)
        self.assertIn("unknown_check_dashboard_do_not_retry",receipt)

    def test_rejection_with_own_pod_blocks_retry(self):
        env={"CONFIRM":job.CONFIRM,"GITHUB_REPOSITORY":"ILayZ/lumine2-fnaf","GITHUB_REF":"refs/heads/main",
             "GITHUB_RUN_ATTEMPT":"1","GITHUB_RUN_ID":"123","LIUM_API_KEY":"fake"}
        template=dict(id=job.TEMPLATE,docker_image="daturaai/pytorch",docker_image_tag=job.TAG)
        selected=job.validate_offer({"count":1,"nodes":[self.node()]})
        row=dict(id=OTHER_NODE,pod_name="madrona-bench-123",executor_id="wrong")
        def keygen(cmd,**kwargs): Path(cmd[-1]+".pub").write_text("ssh-ed25519 fake")
        replies=[[template],[],job.LiumAPIError(409,"POST","node_unavailable"),[row]] + [[row]]*6
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,env,clear=True):
            with patch.object(job,"RESULTS",Path(d)),patch.object(job,"api",side_effect=replies) as api,patch.object(job,"select_live_offer",return_value=selected) as select,patch.object(job.subprocess,"run",side_effect=keygen),patch.object(job.time,"sleep"),patch.object(job.signal,"signal"):
                with self.assertRaisesRegex(RuntimeError,"conflicts with account listing"):
                    job.main()
                self.assertEqual(select.call_count,1)
                self.assertEqual(len([c for c in api.call_args_list if c.args[0].endswith("/rent")]),1)

    def test_three_definitive_rejections_stop(self):
        env={"CONFIRM":job.CONFIRM,"GITHUB_REPOSITORY":"ILayZ/lumine2-fnaf","GITHUB_REF":"refs/heads/main",
             "GITHUB_RUN_ATTEMPT":"1","GITHUB_RUN_ID":"123","LIUM_API_KEY":"fake"}
        template=dict(id=job.TEMPLATE,docker_image="daturaai/pytorch",docker_image_tag=job.TAG)
        offers=[job.validate_offer({"count":1,"nodes":[self.node() | {"id":n}]}) for n in (NODE,OTHER_NODE,"123e4567-e89b-12d3-a456-426614174123")]
        def keygen(cmd,**kwargs): Path(cmd[-1]+".pub").write_text("ssh-ed25519 fake")
        replies=[[template],[]]+[v for _ in range(3) for v in (job.LiumAPIError(409,"POST","node_unavailable"),[])]
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,env,clear=True):
            with patch.object(job,"RESULTS",Path(d)),patch.object(job,"api",side_effect=replies) as api,patch.object(job,"select_live_offer",side_effect=offers) as select,patch.object(job.subprocess,"run",side_effect=keygen),patch.object(job.time,"sleep"),patch.object(job.signal,"signal"):
                with self.assertRaisesRegex(RuntimeError,"all bounded rent attempts"):
                    job.main()
                r=json.loads((Path(d)/"controller.json").read_text())
                self.assertEqual(r["state"],"rent_rejected")
                self.assertEqual(r["cleanup"],"verified_absent")
                self.assertEqual(select.call_count,3)
                self.assertEqual(len([c for c in api.call_args_list if c.args[0].endswith("/rent")]),3)
                self.assertTrue(all(x["outcome"]=="definitively_rejected_no_pod" for x in r["attempts"]))

    def _dry_run(self, outcome, list_error=False):
        """Run main() then --cleanup-only against a small stateful Lium account."""
        name = "madrona-bench-123"
        pods, calls, statuses = {}, [], []
        env = {"CONFIRM": job.CONFIRM, "GITHUB_REPOSITORY": "ILayZ/lumine2-fnaf",
               "GITHUB_REF": "refs/heads/main", "GITHUB_RUN_ATTEMPT": "1",
               "GITHUB_RUN_ID": "123", "LIUM_API_KEY": "fake"}
        template = dict(id=job.TEMPLATE, docker_image="daturaai/pytorch", docker_image_tag=job.TAG)

        def api(path, method="GET", body=None, key=None, idem=None):
            calls.append((method, path))
            if path == "/templates":
                return [template]
            if path == "/public/v1/nodes":
                return {"count": 1, "nodes": [self.node()]}
            if path == "/executors/rent-by-spec":
                self.assertIs(body["dry_run"], True)
                if outcome == "refused":
                    raise job.LiumAPIError(422, "POST", "validation_error")
                if outcome == "clean":
                    return self.quote()
                pod = "123e4567-e89b-12d3-a456-426614174000"
                pods[pod] = dict(id=pod, pod_name=name)
                if outcome == "lost":
                    raise TimeoutError()
                if outcome == "hidden":
                    return self.quote()
                if outcome == "no-match":
                    raise job.LiumAPIError(409, "POST", "no_executor_matches_spec")
                return {"success": True, "dry_run": False, "pod_id": pod}
            if path == "/pods":
                if list_error and ("POST", "/executors/rent-by-spec") in calls:
                    raise job.LiumAPIError(500, "GET")
                return list(pods.values())
            if method == "DELETE":
                pod, query = path.removeprefix("/pods/").split("?")
                self.assertEqual(query, "expected_name=" + name)
                pods.pop(pod)
                return {}
            self.fail("unexpected call " + path)

        def keygen(cmd, **kwargs):
            Path(cmd[-1] + ".pub").write_text("ssh-ed25519 fake")

        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, env, clear=True), \
                patch.object(job, "RESULTS", Path(d)), patch.object(job, "api", side_effect=api), \
                patch.object(job.subprocess, "run", side_effect=keygen), \
                patch.object(job.time, "sleep"), patch.object(job.signal, "signal"):
            with self.assertRaises((RuntimeError, TimeoutError)):
                job.main()
            receipt = json.loads((Path(d) / "controller.json").read_text())
            try:
                job.cleanup_only()
                statuses.append("ok")
            except SystemExit:
                statuses.append("failed")
        self.assertFalse(any(path.endswith("/rent") for _, path in calls))
        deletes = [c for c in calls if c[0] == "DELETE"]
        return pods, receipt, deletes, statuses[0]

    def test_dry_run_that_rented_is_deleted(self):
        for outcome in ("rented", "lost", "hidden", "no-match"):
            with self.subTest(outcome=outcome):
                pods, receipt, deletes, status = self._dry_run(outcome)
                self.assertEqual(pods, {})
                self.assertEqual(len(deletes), 1)
                self.assertEqual(receipt["cleanup"], "verified_absent")
                self.assertEqual(len(receipt["unexpected_dry_run_pods"]), 1)
                self.assertEqual(status, "ok")

    def test_refused_dry_run_deletes_nothing(self):
        _, receipt, deletes, status = self._dry_run("refused")
        self.assertEqual(deletes, [])
        self.assertEqual(receipt["cleanup"], "verified_absent")
        self.assertNotIn("unexpected_dry_run_pods", receipt)
        self.assertEqual(status, "ok")

    def test_dry_run_with_unreadable_account_never_rents_or_reports_clean(self):
        # _dry_run() also asserts that no named rent request was sent.
        for outcome in ("lost", "clean"):
            with self.subTest(outcome=outcome):
                _, receipt, _, status = self._dry_run(outcome, list_error=True)
                self.assertEqual(receipt["cleanup"], "unknown_check_dashboard_do_not_retry")
                self.assertEqual(status, "failed")

    def test_dry_run_cleanup_needs_a_final_successful_read(self):
        name = "madrona-bench-123"
        for reads, expected in (
                ([[], RuntimeError(), RuntimeError()], "unknown_check_dashboard_do_not_retry"),
                ([[], [], RuntimeError()], "unknown_check_dashboard_do_not_retry"),
                ([RuntimeError(), RuntimeError(), []], "verified_absent")):
            with self.subTest(expected=expected), patch.object(job, "list_pods", side_effect=reads), \
                    patch.object(job.time, "sleep"):
                self.assertEqual(job.cleanup_after_dry_run("fake", name, {}), expected)

    def test_dry_run_cleanup_does_not_mask_a_refused_name_guard(self):
        name = "madrona-bench-123"
        rows = [dict(id=NODE, pod_name=name), dict(id=OTHER_NODE, pod_name=name)]
        with tempfile.TemporaryDirectory() as d, patch.object(job, "RESULTS", Path(d)), \
                patch.object(job, "list_pods", return_value=rows), \
                patch.object(job, "delete_and_verify",
                             side_effect=["identity_mismatch_check_dashboard", "verified_absent"]) as delete:
            self.assertEqual(job.cleanup_after_dry_run("fake", name, {}), "identity_mismatch_check_dashboard")
            self.assertEqual(delete.call_count, 2)

    def test_cleanup_only_deletes_dry_run_pod_after_controller_was_killed(self):
        pod, name = "123e4567-e89b-12d3-a456-426614174000", "madrona-bench-123"
        env = {"CONFIRM": job.CONFIRM, "GITHUB_REPOSITORY": "ILayZ/lumine2-fnaf",
               "GITHUB_REF": "refs/heads/main", "GITHUB_RUN_ATTEMPT": "1",
               "GITHUB_RUN_ID": "123", "LIUM_API_KEY": "fake"}
        rows = [dict(id=pod, pod_name=name), dict(id=OTHER_NODE, pod_name="someone-else")]
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, env, clear=True), \
                patch.object(job, "RESULTS", Path(d)), patch.object(job.signal, "signal"), \
                patch.object(job, "list_pods", side_effect=[rows, [rows[1]], [rows[1]]]), \
                patch.object(job, "api", return_value={}) as api:
            path = Path(d) / "controller.json"
            path.write_text(json.dumps({"state": "dry_run_requested", "pod_name": name,
                                        "cleanup": "unknown_check_dashboard_do_not_retry"}))
            job.cleanup_only()
            api.assert_called_once_with(f"/pods/{pod}?expected_name={name}", "DELETE", key="fake")
            self.assertEqual(json.loads(path.read_text())["cleanup"], "verified_absent")

    def test_quote_only_unexpected_hidden_pod_is_deleted_and_fails(self):
        pod="123e4567-e89b-12d3-a456-426614174000"
        name="madrona-bench-123"
        env={"CONFIRM":job.QUOTE_CONFIRM,"GITHUB_REPOSITORY":"ILayZ/lumine2-fnaf","GITHUB_REF":"refs/heads/main",
             "GITHUB_RUN_ATTEMPT":"1","GITHUB_RUN_ID":"123","LIUM_API_KEY":"fake"}
        template=dict(id=job.TEMPLATE,docker_image="daturaai/pytorch",docker_image_tag=job.TAG)
        row=dict(id=pod,pod_name=name)
        def keygen(cmd,**kwargs): Path(cmd[-1]+".pub").write_text("ssh-ed25519 fake")
        replies=[[template],[],{"count":1,"nodes":[self.node()]},self.quote(),[row],[row],{},[],[]]
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,env,clear=True):
            with patch.object(job,"RESULTS",Path(d)),patch.object(job,"api",side_effect=replies) as api,patch.object(job.subprocess,"run",side_effect=keygen),patch.object(job.time,"sleep"),patch.object(job.signal,"signal"):
                with self.assertRaises(SystemExit):
                    job.quote_only()
                receipt=json.loads((Path(d)/"quote-only.json").read_text())
                self.assertEqual(receipt["state"],"unexpected_quote_pod_removed")
                self.assertEqual(receipt["cleanup"],"verified_absent")
                self.assertEqual(receipt["unexpected_dry_run_pods"],[pod])
                self.assertIsNone(receipt["paid_rental"])
                self.assertFalse(any(c.args[0].endswith("/rent") for c in api.call_args_list))
                self.assertEqual(len([c for c in api.call_args_list if c.args[1:2]==("DELETE",)]),1)
                with self.assertRaises(SystemExit):
                    job.cleanup_quote_only()

    def test_quote_unexpected_ids_survive_rename_and_omission_before_cleanup(self):
        pod="123e4567-e89b-12d3-a456-426614174000"
        name="madrona-bench-123"
        env={"CONFIRM":job.QUOTE_CONFIRM,"GITHUB_REPOSITORY":"ILayZ/lumine2-fnaf","GITHUB_REF":"refs/heads/main",
             "GITHUB_RUN_ATTEMPT":"1","GITHUB_RUN_ID":"123","LIUM_API_KEY":"fake"}
        template=dict(id=job.TEMPLATE,docker_image="daturaai/pytorch",docker_image_tag=job.TAG)
        feed={"count":1,"nodes":[self.node()]}
        owned=dict(id=pod,pod_name=name)
        renamed=dict(id=pod,pod_name="someone-else")
        def keygen(cmd,**kwargs): Path(cmd[-1]+".pub").write_text("ssh-ed25519 fake")
        scenarios=(
            ("response-renamed",self.quote() | {"pod_id":pod},[[renamed]],"identity_mismatch_check_dashboard",True),
            ("observed-renamed",self.quote(),[[owned],[renamed]],"identity_mismatch_check_dashboard",True),
            ("response-omitted",self.quote() | {"pod_id":pod},[[],{},[],[]],"verified_absent",True),
            ("malformed-id",self.quote() | {"pod_id":"malformed-sensitive-id"},[[],[],[]],"unknown_check_dashboard_do_not_retry",False),
            ("error-response",job.LiumAPIError(409,"POST",unexpected_response=True,unexpected_ids=[pod]),[[renamed]],"identity_mismatch_check_dashboard",True),
        )
        for label,response,tail,expected,canonical in scenarios:
            with self.subTest(label=label),tempfile.TemporaryDirectory() as d,patch.dict(os.environ,env,clear=True):
                replies=iter([[template],[],feed,response]+tail)
                observation=False
                def mock_api(*args,**kwargs):
                    nonlocal observation
                    reply=next(replies)
                    # On the cleanup read, inspect the receipt before the
                    # renamed/omitted response can overwrite the observation.
                    if args[0]=="/pods" and observation:
                        saved=json.loads((Path(d)/"quote-only.json").read_text())
                        if canonical:
                            self.assertEqual(saved["unexpected_dry_run_pods"],[pod])
                        else:
                            self.assertTrue(saved["unexpected_dry_run_response"])
                    if args[0]=="/executors/rent-by-spec" and label!="observed-renamed":
                        observation=True
                    elif args[0]=="/pods" and reply==[owned] and label=="observed-renamed":
                        observation=True
                    if isinstance(reply,Exception):
                        raise reply
                    return reply
                with patch.object(job,"RESULTS",Path(d)),patch.object(job,"api",side_effect=mock_api) as api,patch.object(job.subprocess,"run",side_effect=keygen),patch.object(job.time,"sleep"),patch.object(job.signal,"signal"):
                    with self.assertRaises(SystemExit):
                        job.quote_only()
                    receipt=json.loads((Path(d)/"quote-only.json").read_text())
                    self.assertEqual(receipt["cleanup"],expected)
                    self.assertIsNone(receipt["paid_rental"])
                    if canonical:
                        self.assertEqual(receipt["unexpected_dry_run_pods"],[pod])
                    else:
                        self.assertTrue(receipt["unexpected_dry_run_response"])
                        self.assertNotIn("malformed-sensitive-id",json.dumps(receipt))
                    self.assertFalse(any(c.args[0].endswith("/rent") for c in api.call_args_list))
                    deletes=[c.args[0] for c in api.call_args_list if c.args[1:2]==("DELETE",)]
                    self.assertEqual(deletes,[f"/pods/{pod}?expected_name={name}"] if label=="response-omitted" else [])

    def test_error_response_pod_identity_is_canonical_and_not_raw(self):
        pod="123e4567-e89b-12d3-a456-426614174000"
        self.assertEqual(job.response_pod_identity(json.dumps({"error":{"pod_id":pod.upper()}}).encode()),(True,[pod]))
        self.assertEqual(job.response_pod_identity(b'{"pod_id":"malformed-sensitive-id"}'),(True,[]))
        self.assertEqual(job.response_pod_identity(b'{"pod_id":null}'),(False,[]))

    def test_quote_cleanup_only_recovers_after_interrupted_controller(self):
        pod="123e4567-e89b-12d3-a456-426614174000"
        name="madrona-bench-123"
        env={"CONFIRM":job.QUOTE_CONFIRM,"GITHUB_REPOSITORY":"ILayZ/lumine2-fnaf","GITHUB_REF":"refs/heads/main",
             "GITHUB_RUN_ATTEMPT":"1","GITHUB_RUN_ID":"123","LIUM_API_KEY":"fake"}
        receipt={"pod_name":name,"named_rent_requests":0,"state":"dry_run_requested",
                 "cleanup":"unknown_check_dashboard_do_not_retry","quote_validated":False}
        row=dict(id=pod,pod_name=name)
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,env,clear=True):
            with patch.object(job,"RESULTS",Path(d)),patch.object(job,"list_pods",side_effect=[[row],[],[]]),patch.object(job,"api",return_value={}) as api,patch.object(job.time,"sleep"),patch.object(job.signal,"signal"):
                (Path(d)/"quote-only.json").write_text(json.dumps(receipt))
                with self.assertRaises(SystemExit):
                    job.cleanup_quote_only()
                api.assert_called_once_with(f"/pods/{pod}?expected_name={name}","DELETE",key="fake")
                after=json.loads((Path(d)/"quote-only.json").read_text())
                self.assertEqual(after["state"],"unexpected_quote_pod_removed")

    def test_dry_run_cleanup_tracks_renamed_known_uuid_and_sticky_refusal(self):
        name="madrona-bench-123"
        row=dict(id=NODE,pod_name=name)
        renamed=dict(id=NODE,pod_name="other")
        with tempfile.TemporaryDirectory() as d,patch.object(job,"RESULTS",Path(d)),patch.object(job,"list_pods",side_effect=[[row],[renamed]]),patch.object(job,"delete_and_verify",return_value="not_confirmed_check_dashboard") as delete:
            receipt={}
            result=job.cleanup_after_dry_run("fake",name,receipt)
            self.assertEqual(result,"identity_mismatch_check_dashboard")
            self.assertEqual(receipt["unexpected_dry_run_pods"],[NODE])
            receipt["cleanup"]=result
            self.assertEqual(job.cleanup_after_dry_run("fake",name,receipt),result)
            delete.assert_called_once()

    def test_known_uuid_is_deleted_even_if_listing_lags_or_fails(self):
        name, guarded = "madrona-bench-123", f"/pods/{NODE}?expected_name=madrona-bench-123"
        refused = job.LiumAPIError(409, "DELETE")
        cases = (
            ("lagging list", [[], [], []], [{}], "verified_absent"),
            ("failed list", [TimeoutError(), [], []], [{}], "verified_absent"),
            ("list never works", [TimeoutError()] * 9, [{}] * 3, "unknown_check_dashboard_do_not_retry"),
            # Empty listing without an accepted DELETE proves nothing.
            ("delete never accepted", [[]] * 9, [TimeoutError()] * 3, "unknown_check_dashboard_do_not_retry"),
            ("name guard refuses", [[]], [refused], "identity_mismatch_check_dashboard"))
        for label, lists, deletes, expected in cases:
            receipt = {"unexpected_dry_run_pods": [NODE]}
            with self.subTest(label), tempfile.TemporaryDirectory() as d, patch.object(job, "RESULTS", Path(d)), \
                    patch.object(job, "list_pods", side_effect=lists), patch.object(job.time, "sleep"), \
                    patch.object(job, "api", side_effect=deletes) as api:
                self.assertEqual(job.cleanup_after_dry_run("fake", name, receipt), expected)
                self.assertTrue(api.call_args_list)
                self.assertTrue(all(c.args == (guarded, "DELETE") for c in api.call_args_list))

    def test_lost_dry_run_response_never_claims_zero_cost(self):
        env = {"CONFIRM": job.QUOTE_CONFIRM, "GITHUB_REPOSITORY": "ILayZ/lumine2-fnaf",
               "GITHUB_REF": "refs/heads/main", "GITHUB_RUN_ATTEMPT": "1",
               "GITHUB_RUN_ID": "123", "LIUM_API_KEY": "fake"}
        template = dict(id=job.TEMPLATE, docker_image="daturaai/pytorch", docker_image_tag=job.TAG)
        def keygen(cmd, **kwargs):
            Path(cmd[-1] + ".pub").write_text("ssh-ed25519 fake")
        unknown = "unknown_check_dashboard_do_not_retry"
        for error, paid, cleanup in (
                (TimeoutError(), None, unknown), (job.LiumAPIError(502, "POST"), None, unknown),
                (job.LiumAPIError(408, "POST"), None, unknown), (job.LiumAPIError(403, "POST"), None, unknown),
                (job.LiumAPIError(422, "POST"), None, unknown),
                ({"success": True, "dry_run": False}, None, unknown), ([], None, unknown),
                (KeyboardInterrupt(), None, unknown),
                (job.LiumAPIError(409, "POST", "no_executor_matches_spec"), False, "verified_absent"),
                (job.LiumAPIError(422, "POST", "validation_error"), False, "verified_absent")):
            def api(path, method="GET", *args, **kwargs):
                if path == "/executors/rent-by-spec":
                    if isinstance(error, BaseException):
                        raise error
                    return error
                return {"/templates": [template], "/pods": [],
                        "/public/v1/nodes": {"count": 1, "nodes": [self.node()]}}[path]
            with self.subTest(error=error), tempfile.TemporaryDirectory() as d, \
                    patch.dict(os.environ, env, clear=True), patch.object(job, "RESULTS", Path(d)), \
                    patch.object(job, "api", side_effect=api), patch.object(job.time, "sleep"), \
                    patch.object(job.subprocess, "run", side_effect=keygen), patch.object(job.signal, "signal"):
                # An unconfirmed cleanup ends in SystemExit, a clean refusal in its own error.
                with self.assertRaises(SystemExit if paid is None else type(error)):
                    job.quote_only()
                receipt = json.loads((Path(d) / "quote-only.json").read_text())
                self.assertIs(receipt["paid_rental"], paid)
                self.assertEqual(receipt["cleanup"], cleanup)

    def test_controller_killed_during_dry_run_post_leaves_unknown(self):
        """Nothing after the POST runs; only the always() step sees the receipt."""
        class Killed(BaseException):
            pass
        template = dict(id=job.TEMPLATE, docker_image="daturaai/pytorch", docker_image_tag=job.TAG)
        def keygen(cmd, **kwargs):
            Path(cmd[-1] + ".pub").write_text("ssh-ed25519 fake")
        for confirm, run, cleanup, filename in (
                (job.QUOTE_CONFIRM, job.quote_only, job.cleanup_quote_only, "quote-only.json"),
                (job.CONFIRM, job.main, job.cleanup_only, "controller.json")):
            env = {"CONFIRM": confirm, "GITHUB_REPOSITORY": "ILayZ/lumine2-fnaf",
                   "GITHUB_REF": "refs/heads/main", "GITHUB_RUN_ATTEMPT": "1",
                   "GITHUB_RUN_ID": "123", "LIUM_API_KEY": "fake"}
            posts, on_disk = [], []
            with self.subTest(filename), tempfile.TemporaryDirectory() as d:
                path = Path(d) / filename
                def api(url, method="GET", *args, **kwargs):
                    if method == "POST":
                        posts.append(url)
                        on_disk.append(path.read_bytes())
                        raise Killed()
                    return {"/templates": [template], "/pods": [],
                            "/public/v1/nodes": {"count": 1, "nodes": [self.node()]}}[url]
                with patch.dict(os.environ, env, clear=True), patch.object(job, "RESULTS", Path(d)), \
                        patch.object(job, "api", side_effect=api), patch.object(job.time, "sleep"), \
                        patch.object(job.subprocess, "run", side_effect=keygen), patch.object(job.signal, "signal"):
                    with self.assertRaises((Killed, SystemExit)):
                        run()
                    path.write_bytes(on_disk[0])  # what SIGKILL would leave
                    self.assertIs(json.loads(on_disk[0])["dry_run_outcome_unknown"], True)
                    with self.assertRaises(SystemExit):
                        cleanup()
                receipt = json.loads(path.read_text())
                self.assertEqual(receipt["cleanup"], "unknown_check_dashboard_do_not_retry")
                self.assertIsNone(receipt.get("paid_rental"))
                self.assertEqual(posts, ["/executors/rent-by-spec"])

    def test_listed_pod_needs_an_accepted_delete(self):
        name = "madrona-bench-123"
        row = dict(id=NODE, pod_name=name)
        for deletes, expected in (([TimeoutError()] * 3, "unknown_check_dashboard_do_not_retry"),
                                  ([TimeoutError(), {}], "verified_absent")):
            # Listed once, then the listing lags although the first DELETE failed.
            with self.subTest(expected), tempfile.TemporaryDirectory() as d, patch.object(job, "RESULTS", Path(d)), \
                    patch.object(job, "list_pods", side_effect=[[row]] + [[]] * 9), patch.object(job.time, "sleep"), \
                    patch.object(job, "api", side_effect=deletes):
                self.assertEqual(job.cleanup_after_dry_run("fake", name, {}), expected)

    def test_two_pods_with_our_name_are_both_deleted(self):
        name = "madrona-bench-123"
        pods = {x: dict(id=x, pod_name=name) for x in (NODE, OTHER_NODE)}
        def api(path, method="GET", **kwargs):
            pods.pop(path.split("/")[2].split("?")[0], None)
            return {}
        with tempfile.TemporaryDirectory() as d, patch.object(job, "RESULTS", Path(d)), \
                patch.object(job, "list_pods", side_effect=lambda key: list(pods.values())), \
                patch.object(job.time, "sleep"), patch.object(job, "api", side_effect=api):
            self.assertEqual(job.cleanup_after_dry_run("fake", name, {}), "verified_absent")
        self.assertEqual(pods, {})

    def _paid_run(self, remote, copies, first_status=None):
        """main() on a stateful account; copies are archives, exit codes or errors."""
        pod, name = "123e4567-e89b-12d3-a456-426614174000", "madrona-bench-123"
        env = {"CONFIRM": job.CONFIRM, "GITHUB_REPOSITORY": "ILayZ/lumine2-fnaf",
               "GITHUB_REF": "refs/heads/main", "GITHUB_RUN_ATTEMPT": "1",
               "GITHUB_RUN_ID": "123", "LIUM_API_KEY": "fake"}
        template = dict(id=job.TEMPLATE, docker_image="daturaai/pytorch", docker_image_tag=job.TAG)
        row = dict(id=pod, pod_name=name, executor_id=NODE, gpu_count="1", status="RUNNING",
                   rental_tier="spot", price=.26, ssh_connect_cmd="ssh -p 40100 root@85.247.15.144",
                   removal_scheduled_at=dt.datetime.now(dt.timezone.utc).isoformat())
        pods, events, copies = {}, [], list(copies)
        status_reads = 0

        def api(path, method="GET", body=None, key=None, idem=None):
            nonlocal status_reads
            if path == "/templates":
                return [template]
            if path == "/public/v1/nodes":
                return {"count": 1, "nodes": [self.node()]}
            if path == "/executors/rent-by-spec":
                return self.quote()
            if path.endswith("/rent"):
                pods[pod] = row
                return {"success": True, "pod_id": pod}
            if path == "/pods":
                return list(pods.values())
            if method == "DELETE":
                events.append("delete")
                pods.clear()
                return {}
            if path.endswith("/record"):
                return {"pod_id": pod, "removed": True}
            if path.endswith("/schedule-removal"):
                return {}
            status_reads += 1
            return row | first_status if status_reads == 1 and first_status is not None else row

        def run(cmd, **kwargs):
            if cmd[0] == "ssh-keygen":
                Path(cmd[-1] + ".pub").write_text("ssh-ed25519 fake")
            code = 0
            if "tar -czf" in cmd[-1]:
                events.append(("copy", kwargs["timeout"]))
                step = copies.pop(0)
                if isinstance(step, BaseException):
                    raise step
                if isinstance(step, int):
                    code = step
                else:
                    kwargs["stdout"].write(step)
            return subprocess.CompletedProcess(cmd, code)

        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ, env, clear=True), \
                patch.object(job, "RESULTS", Path(d)), patch.object(job, "api", side_effect=api), \
                patch.object(job.subprocess, "run", side_effect=run), patch.object(job.subprocess, "Popen", remote), \
                patch.object(job.time, "sleep"), patch.object(job.signal, "signal"), \
                patch.object(job, "validate_matched_results"):
            error = None
            try:
                job.main()
            except BaseException as err:
                error = err
            files = {f.name: f.read_bytes() for f in Path(d).iterdir() if f.is_file()}
        self.assertEqual(pods, {})
        self.assertEqual(events[-1], "delete")
        return error, events, files, json.loads(files["controller.json"])

    def test_results_are_copied_during_the_run_and_before_deletion(self):
        old, new = (results_archive({"gpu-1.json": x}) for x in (b"old", b"new"))
        error, events, files, receipt = self._paid_run(FakeRun(TICK, 0), [old, new])
        self.assertIsNone(error)
        self.assertEqual(events, [("copy", 20), ("copy", 45), "delete"])
        self.assertEqual(files["gpu-1.json"], b"new")
        self.assertEqual((receipt["telemetry"]["status"], receipt["telemetry"]["snapshots"]), ("complete", 2))

    def test_lost_connection_keeps_earlier_copy_and_still_deletes(self):
        old = results_archive({"gpu-1.json": b"old"})
        lost = subprocess.TimeoutExpired("ssh", 45)
        error, events, files, receipt = self._paid_run(FakeRun(TICK, 255), [old, 255, lost])
        self.assertIsInstance(error, RuntimeError)
        self.assertEqual(events, [("copy", 20), ("copy", 45), ("copy", 45), "delete"])
        self.assertEqual(files["gpu-1.json"], b"old")
        self.assertEqual((receipt["telemetry"]["status"], receipt["telemetry"]["failed_copies"]), ("partial", 2))

    def test_success_without_a_final_copy_is_not_reported_finished(self):
        error, _, _, receipt = self._paid_run(FakeRun(0), [255, 255])
        self.assertIsInstance(error, RuntimeError)
        self.assertEqual(receipt["telemetry"]["status"], "unavailable")
        self.assertEqual(receipt["cleanup"], "verified_absent")

    def test_cancel_makes_one_short_copy_then_deletes(self):
        last = results_archive({"configure.log": b"half"})
        for copy, status in ((last, "partial"), (subprocess.TimeoutExpired("ssh", 5), "unavailable")):
            with self.subTest(status=status):
                remote = FakeRun(KeyboardInterrupt(), 0)
                error, events, files, receipt = self._paid_run(remote, [copy])
                self.assertIsInstance(error, KeyboardInterrupt)
                self.assertTrue(remote.killed)
                # GitHub allows about 10 s in total after a cancel.
                self.assertEqual(events, [("copy", 5), "delete"])
                self.assertEqual(receipt["telemetry"]["status"], status)
                self.assertEqual("configure.log" in files, status == "partial")

    def test_snapshot_never_replaces_controller_files_or_good_results(self):
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)
            (dest / "controller.json").write_text("receipt")
            (dest / "gpu-1.json").write_text("good")
            for name in sorted(job.OWN_FILES):
                with self.subTest(name), self.assertRaises(ValueError):
                    job.replace_results(results_archive({"gpu-1.json": b"bad", name: b"fake"}), dest)
            with self.assertRaises((EOFError, OSError, tarfile.TarError)):
                job.replace_results(results_archive({"gpu-1.json": os.urandom(4000)})[:2000], dest)
            self.assertEqual({f.name: f.read_text() for f in dest.iterdir()},
                             {"controller.json": "receipt", "gpu-1.json": "good"})

    def test_run_remote_with_real_processes(self):
        class Copies:
            count = 0
            def copy(self, timeout):
                self.count += 1
        with tempfile.TemporaryFile() as log, patch.object(job, "SNAPSHOT_SECONDS", .05):
            copies = Copies()
            self.assertEqual(job.run_remote(["sh", "-c", "sleep .3; exit 7"], log, 10, copies), 7)
            self.assertGreater(copies.count, 0)
            started = time.monotonic()
            self.assertEqual(job.run_remote(["sleep", "30"], log, .2, copies), 124)
            self.assertLess(time.monotonic() - started, 5)

    def test_paid_entrypoint_waits_for_billed_count_and_rejects_wrong_node(self):
        archive=results_archive({"gpu-1.json": b"data"})
        error, events, files, receipt=self._paid_run(FakeRun(0), [archive],
                                                      first_status={"status":"PENDING","gpu_count":""})
        self.assertIsNone(error)
        self.assertEqual(receipt["identity_check"]["result"],"identity_confirmed")
        self.assertEqual(events,[("copy",45),"delete"])
        error, events, files, receipt=self._paid_run(FakeRun(0), [],
                                                      first_status={"executor_id":OTHER_NODE})
        self.assertIsInstance(error,RuntimeError)
        self.assertEqual(receipt["identity_check"]["result"],"executor_uuid_mismatch_or_missing")
        self.assertEqual(receipt["identity_check"]["observed_executor_id"],OTHER_NODE)
        self.assertEqual(events,["delete"])

    def test_actual_pod_schema_identity_and_receipt(self):
        pod="123e4567-e89b-12d3-a456-426614174000"
        name="madrona-bench-123"
        row={"id":pod.upper(),"executor_id":NODE.upper(),"executor":{"id":NODE,"gpu_count":"8"},
             "gpu_count":" 01 ","rental_tier":"SPOT","pod_name":name,"status":"RUNNING"}
        cases=(
            (row,"identity_confirmed",True),
            (row | {"executor_id":None},"identity_confirmed",True),
            (row | {"executor":{"id":OTHER_NODE}},"executor_uuid_invalid_or_conflicting",False),
            (row | {"executor_id":"private invalid"},"executor_uuid_invalid_or_conflicting",False),
            (row | {"executor_id":OTHER_NODE,"executor":{"id":OTHER_NODE}},"executor_uuid_mismatch_or_missing",False),
            (row | {"id":OTHER_NODE},"pod_uuid_mismatch",False),
            (row | {"pod_name":"private name"},"pod_name_mismatch",False),
            (row | {"rental_tier":"secure"},"rental_tier_mismatch",False),
            (row | {"gpu_count":"", "status":"PENDING"},"gpu_count_pending",None),
            (row | {"gpu_count":"", "status":"RUNNING"},"gpu_count_mismatch_or_invalid",False),
            (row | {"gpu_count":"2", "status":"PENDING"},"gpu_count_mismatch_or_invalid",False),
            (row | {"gpu_count":True},"gpu_count_mismatch_or_invalid",False),
            (row | {"gpu_count":1.0},"gpu_count_mismatch_or_invalid",False),
        )
        for status,reason,ok in cases:
            with self.subTest(reason=reason),tempfile.TemporaryDirectory() as d,patch.object(job,"RESULTS",Path(d)):
                receipt={}
                if ok is False:
                    with self.assertRaisesRegex(RuntimeError,reason):
                        job.validate_rented_identity(status,pod,NODE,name,"spot",receipt)
                else:
                    self.assertEqual(job.validate_rented_identity(status,pod,NODE,name,"spot",receipt),bool(ok))
                saved=json.loads((Path(d)/"controller.json").read_text())["identity_check"]
                self.assertEqual(saved["result"],reason)
                self.assertNotIn("private",json.dumps(saved))
        self.assertTrue(job.exactly_one_gpu("01"))
        self.assertFalse(job.exactly_one_gpu("1.0"))
        with patch.object(job,"api",return_value={"pod_id":pod,"removed":True,"executor_id":NODE.upper(),
                                                 "gpu_count":1,"pod_name":name}):
            record=job.billing_record("fake",pod)
            self.assertEqual((record["executor_id"],record["gpu_count"],record["pod_name"]),(NODE,1,name))

    def test_nvrtc_probe_reads_actual_cmake_definitions(self):
        args=["c++",'-DMADRONA_NVRTC_OPTIONS="-I/a b", "-std=c++20", ',
              '-DGPU_HIDESEEK_COMPILE_FLAGS=',"source.cpp"]
        entry={"file":"/repo/src/mgr.cpp","command":shlex.join(args)}
        self.assertEqual(nvrtc_probe.macro_values([entry],"/src/mgr.cpp","MADRONA_NVRTC_OPTIONS"),["-I/a b","-std=c++20"])
        self.assertEqual(nvrtc_probe.macro_values([entry],"/src/mgr.cpp","GPU_HIDESEEK_COMPILE_FLAGS",True),[])
        with self.assertRaises(RuntimeError):
            nvrtc_probe.macro_values([entry],"/src/mgr.cpp","MISSING")
        self.assertEqual(nvrtc_probe.FAST,["-G"])
        self.assertIn("-dlto",nvrtc_probe.LTO)
        self.assertFalse(job.cuda_supported("12.6"))
        self.assertFalse(job.cuda_supported("12.7"))
        self.assertTrue(job.cuda_supported("12.8"))

    def test_lium_utc_variants(self):
        expected = dt.datetime(2026, 12, 30, 14, 24, 47, tzinfo=dt.timezone.utc)
        self.assertEqual(job.utc("2026-12-30T14:24:47"), expected)
        self.assertEqual(job.utc("2026-12-30T14:24:47Z"), expected)
        self.assertEqual(job.utc("2026-12-30T15:24:47+01:00"), expected)
        with self.assertRaises(ValueError):
            job.utc("invalid")

    def test_recover_transient_transport_failure(self):
        now=dt.datetime.now(dt.timezone.utc)
        pod="123e4567-e89b-12d3-a456-426614174000"
        row=dict(id=pod,pod_name="madrona-bench-123",gpu_count="1",executor_id=NODE,created_at=now.replace(tzinfo=None).isoformat())
        with patch.object(job,"list_pods",side_effect=[TimeoutError(), [row]]), patch.object(job.time,"sleep"):
            self.assertEqual(job.recover_pod("fake","madrona-bench-123",now,NODE),pod)

    def test_documented_pod_fields(self):
        for v in ("1", 1):
            self.assertTrue(job.exactly_one_gpu(v))
        for v in (True, "2", 2, 1.0, None):
            self.assertFalse(job.exactly_one_gpu(v))
        now = dt.datetime.now(dt.timezone.utc)
        self.assertIsNone(job.check_price({"status":"STARTING","price":None},now))
        self.assertEqual(job.check_price({"status":"RUNNING","price":.26},now),.26)
        self.assertEqual(job.check_price({"status":"RUNNING","price":.30},now),.30)
        for obj in ({"status":"RUNNING","price":None},{"price":.31},
                    {"price":.26,"pending_price":.35,"price_change_effective_at":now.isoformat()}):
            with self.assertRaises(RuntimeError):
                job.check_price(obj,now)

    def test_reconcile_only_exact_new_pod(self):
        now=dt.datetime.now(dt.timezone.utc)
        pod="123e4567-e89b-12d3-a456-426614174000"
        row=dict(id=pod,pod_name="madrona-bench-123",gpu_count="1",executor_id=NODE,created_at=now.isoformat())
        self.assertEqual(job.match_new_pod([row],"madrona-bench-123",now,NODE),pod)
        self.assertEqual(job.match_new_pod([row | {"template":{"id":OTHER_NODE,"source_template_id":job.TEMPLATE}}],"madrona-bench-123",now,NODE),pod)
        self.assertIsNone(job.match_new_pod([row],"unrelated",now,NODE))
        for rows in ([row,row],[row|{"executor_id":"wrong"}],[row|{"created_at":(now-dt.timedelta(days=1)).isoformat()}],[row|{"gpu_count":"2"}]):
            with self.assertRaises(RuntimeError):
                job.match_new_pod(rows,"madrona-bench-123",now,NODE)

    def test_report_rejects_bad_rate_and_missing_backend(self):
        r=dict(backend="gpu",worlds=1,steps_per_repeat=10,repeats=1,agents_per_world=2,
               warmup_steps=20,seed=17,world_seed=5,auto_reset=True,render=False,
               upstream=bench.UPSTREAM,engine=bench.ENGINE,seconds=[2.0],
               world_steps_per_s=[5.0],median_world_steps_per_s=5.0,gpu_name="NVIDIA RTX 4090")
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"gpu-smoke.json"
            f.write_text(json.dumps(r))
            job.validate_report(f,"gpu",1,10,1)
            for changed in ({"backend":"cpu"},{"world_steps_per_s":[6]},{"gpu_name":"RTX 3090"}):
                f.write_text(json.dumps(r|changed))
                with self.assertRaises(RuntimeError):
                    job.validate_report(f,"gpu",1,10,1)
            f.write_text(json.dumps(r))
            with self.assertRaises(FileNotFoundError):
                job.validate_matched_results(Path(d))

    def test_archive(self):
        def make(name, symlink=False):
            b = io.BytesIO()
            with tarfile.open(fileobj=b, mode="w:gz") as t:
                info = tarfile.TarInfo(name)
                if symlink:
                    info.type = tarfile.SYMTYPE
                    info.linkname = "/etc/passwd"
                    t.addfile(info)
                else:
                    info.size = 2
                    t.addfile(info, io.BytesIO(b"{}"))
            return b.getvalue()
        with tempfile.TemporaryDirectory() as d:
            dest = Path(d)
            job.safe_extract(make("results/gpu-1.json"), dest)
            self.assertEqual((dest / "gpu-1.json").read_bytes(), b"{}")
            for bad, sym in (("results/../escape", False), ("/root/file", False),
                             ("results/link", True), ("results/gpu-1.json", False)):
                with self.subTest(bad=bad), self.assertRaises(ValueError):
                    job.safe_extract(make(bad, sym), dest)

    def test_rate(self):
        self.assertEqual(bench.rate(64, 400, 2), 12800)
        for invalid in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                bench.rate(64, 400, invalid)


if __name__ == "__main__":
    unittest.main()
