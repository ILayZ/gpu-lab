import datetime as dt
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import bench
import lium_job as job

NODE = 'b76fbf9d-d729-4b0f-8e51-6f09b33414d6'
OTHER_NODE = '60f40ce2-0dcf-4438-9788-6f65cedc3178'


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
        self.assertEqual(job.validate_offer({"count":1,"nodes":[node,foreign]})["id"],OTHER_NODE)
        for k, v in (("id", "invalid"), ("price_per_gpu_hour", .31), ("available_now", False),
                     ("gpu_memory_gb", 48), ("min_rentable_gpu_count", 2),
                     ("disk_free_gb", 79), ("ram_gb",23), ("cuda_driver","12.5"), ("tier","unknown"),
                     ("gpu_model","RTX 4090 48GB"), ("available_gpu_count",0), ("price_per_gpu_hour",float("nan"))):
            with self.subTest(k=k), self.assertRaises(RuntimeError):
                job.validate_offer({"count":1,"nodes":[node | {k:v}]})

    def test_secure_regular_and_spot_price_selection(self):
        node=self.node()
        secure=node | {"id":OTHER_NODE,"tier":"secure","price_per_gpu_hour":.30,"spot_price_per_gpu_hour":.21,"spot_available_gpu_count":1}
        selected=job.validate_offer({"count":2,"nodes":[node,secure]})
        self.assertEqual((selected["id"],selected["selected_price"],selected["rent_as_spot"],selected["selected_tier"]),(OTHER_NODE,.21,True,"spot"))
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
        self.assertTrue(p["rent_as_spot"])

    def test_unconfirmed_main_no_api(self):
        with patch.dict(os.environ, {"CONFIRM": "", "GITHUB_REF": "refs/heads/main"}, clear=True):
            with patch.object(job, "api") as api, self.assertRaises(SystemExit):
                job.main()
            api.assert_not_called()

    def _lifecycle(self, rent_response, schedule_response=None):
        env = {"CONFIRM": job.CONFIRM, "GITHUB_REPOSITORY": "ILayZ/lumine2-fnaf",
               "GITHUB_REF": "refs/heads/main", "GITHUB_RUN_ATTEMPT": "1",
               "GITHUB_RUN_ID": "123", "LIUM_API_KEY": "fake"}
        template = dict(id=job.TEMPLATE, docker_image="daturaai/pytorch",
                        docker_image_tag=job.TAG)
        calls = [{"count":1,"nodes":[self.node()]}, [template], [], rent_response]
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
        self.assertEqual(len(calls), 8)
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
        foreign = self.node() | {"id":OTHER_NODE,"country_code":"AE","city":"Abu Dhabi","tier":"secure","price_per_gpu_hour":.40,"spot_price_per_gpu_hour":.25,"spot_available_gpu_count":1}
        replies = [{"count":2,"nodes":[self.node(),foreign]}, [template], [],
                   {"success":True,"pod_id":pod}, {}, row, {}, [],
                   {"pod_id":pod,"removed":True}]
        def fake_run(cmd, **kwargs):
            if cmd[0] == "ssh-keygen":
                Path(cmd[-1] + ".pub").write_text("ssh-ed25519 fake")
            elif "mkdir -p" in cmd[-1]:
                with tarfile.open(fileobj=io.BytesIO(kwargs["input"]),mode="r:gz") as t:
                    self.assertEqual(t.getnames(), ["run.sh", "bench.py"])
            elif "tar -czf" in cmd[-1]:
                with tarfile.open(fileobj=kwargs["stdout"],mode="w:gz") as t:
                    item=tarfile.TarInfo("results/configure.log")
                    content=b"mock build failure"
                    item.size=len(content)
                    t.addfile(item,io.BytesIO(content))
            return type("Result", (), {"returncode": 1 if "run.sh gpu" in cmd[-1] else 0})()
        with tempfile.TemporaryDirectory() as d, patch.dict(os.environ,env,clear=True):
            with patch.object(job,"RESULTS",Path(d)), patch.object(job,"api",side_effect=replies) as api, patch.object(job.subprocess,"run",side_effect=fake_run), patch.object(job.time,"sleep"), patch.object(job.signal,"signal"):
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
                self.assertTrue(rents[0].args[2]["rent_as_spot"])
                self.assertEqual(receipt["cleanup"],"verified_absent")
                self.assertEqual(receipt["remote_exit_code"],1)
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
        self.assertEqual(len(calls), 10)
        self.assertEqual(calls[3].args[:2], (f"/executors/{NODE}/rent", "POST"))
        self.assertTrue(all(c.args==("/pods",) for c in calls[4:]))
        self.assertIn("unknown_check_dashboard_do_not_retry", receipt)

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
