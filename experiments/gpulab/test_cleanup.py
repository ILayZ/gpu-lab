import datetime as dt
import io
import tarfile
import unittest
from unittest.mock import Mock
from experiments.gpulab.cleanup import *

NOW = dt.datetime(2026, 12, 30, 18, 0, tzinfo=dt.timezone.utc)
KEY = b"synthetic-only-" * 3
UUID = "11111111-2222-4333-8444-555555555555"
NODE = "55555555-4444-4333-8222-111111111111"

def row(age=52, **changes):
    return {"id":UUID, "executor_id":NODE, "pod_name":lease_name(123, KEY),
            "created_at":(NOW-dt.timedelta(minutes=age)).isoformat(), **changes}

def run(**changes):
    return {"id":123,"repository":{"full_name":REPO},"head_repository":{"full_name":REPO},
            "path":RUN_PATH,"head_branch":"main","event":"workflow_dispatch","run_attempt":1,
            "actor":{"login":"ILayZ"},"triggering_actor":{"login":"ILayZ"},
            "status":"completed","head_sha":"a"*40,
            "run_started_at":(NOW-dt.timedelta(minutes=65)).isoformat(),
            "updated_at":(NOW-dt.timedelta(minutes=1)).isoformat(), **changes}

class Tests(unittest.TestCase):
    def setUp(self):
        self.p = Mock()
        self.p.list.side_effect = [[row()], []]
        self.p.get.return_value = row()
        self.p.delete.return_value = True
        self.p.billing.return_value = {"pod_id":UUID,"removed":True,"total":.03,"billed_seconds":360}
        self.lookup = Mock(return_value=run())
        self.prior = Mock(return_value={"cpu-1.json":b"old"})
        self.capture = Mock(return_value=({"gpu-1.json":b"new"},True,True))
        self.events = []
        self.saved = {}
        def preserve(receipt, files):
            self.events.append("preserve")
            self.saved.update(files)
            return durable_ack(receipt, files)
        self.preserve = Mock(side_effect=preserve)
        self.p.delete.side_effect = lambda *a, **k: self.events.append("delete") or True
        self.finalize = Mock(side_effect=lambda x: self.events.append("finalize"))

    def invoke(self):
        return sweep(self.p,self.lookup,KEY,self.prior,self.capture,self.preserve,self.finalize,
                     now=lambda:NOW,clock=lambda:0)

    def test_stranded_no_receipt(self):
        r, = self.invoke()
        self.assertEqual(self.events,["preserve","delete","finalize"])
        self.assertEqual(r["cleanup"],"verified_absent")
        receipt_bytes, _ = self.preserve.call_args.args
        self.assertEqual(json.loads(receipt_bytes)["schema"], 1)
        self.assertEqual(json.loads(receipt_bytes)["cleanup"], "preservation_pending")
        self.assertEqual(r["telemetry"]["status"],"complete")
        self.assertEqual(r["telemetry"]["manifest"],manifest(self.saved))
        self.assertEqual(r["billing"]["total"],.03)
        self.p.delete.assert_called_once_with(UUID,expected_name=row()["pod_name"])

    def test_unreachable_partial(self):
        self.capture.side_effect = TimeoutError
        r, = self.invoke()
        self.assertEqual(r["telemetry"]["status"],"partial")
        self.assertEqual(r["telemetry"]["attempts"],2)
        self.assertEqual(r["telemetry"]["manifest"],manifest({"cpu-1.json":b"old"}))
        self.assertEqual(self.events,["preserve","delete","finalize"])

    def test_no_key_or_prior_unavailable(self):
        self.prior.side_effect = FileNotFoundError
        self.capture.side_effect = PermissionError
        r, = self.invoke()
        self.assertEqual(r["telemetry"]["status"],"unavailable")
        self.assertEqual(r["telemetry"]["manifest"],{})
        self.assertEqual(self.events,["preserve","delete","finalize"])

    def test_foreign_names_untouched(self):
        for name in ["mine", "madrona-bench-123", "gpulab-123", "gpulab-123-"+"0"*32]:
            self.p.list.side_effect = [[row(pod_name=name)]]
            self.assertEqual(self.invoke(),[])
        self.p.delete.assert_not_called()
        self.lookup.assert_not_called()

    def test_active_or_untrusted_run(self):
        for changes in [{"status":"in_progress"},{"head_branch":"other"},{"path":"other.yml"},{"actor":{"login":"other"}},{"run_attempt":2},{"event":"pull_request"},{"head_repository":{"full_name":"other/repo"}},{"repository":{"full_name":"ILayZ/lumine2-fnaf"}},{"head_repository":{"full_name":"ILayZ/lumine2-fnaf"}}]:
            self.p.list.side_effect = [[row()]]
            self.lookup.return_value = run(**changes)
            self.assertEqual(self.invoke(),[])
        self.p.delete.assert_not_called()

    def test_young_and_duplicate(self):
        for rows in [[row(age=10)],[row(),row(id="99999999-2222-4333-8444-555555555555")]]:
            self.p.list.side_effect = [rows]
            self.assertEqual(self.invoke(),[])
        self.p.delete.assert_not_called()

    def test_renamed_after_capture(self):
        self.p.get.side_effect = [row(),row(pod_name="someone else")]
        r, = self.invoke()
        self.assertEqual(r["cleanup"],"identity_mismatch")
        self.p.delete.assert_not_called()

    def test_manifest_mismatch(self):
        self.preserve.side_effect = None
        self.preserve.return_value = {}
        r, = self.invoke()
        self.assertEqual(r["cleanup"],"preservation_unconfirmed_ttl_only")
        self.p.delete.assert_not_called()

    def test_inconsistent_capture_preserves_prior(self):
        self.capture.return_value = ({"cpu-1.json":b"truncated"},False,True)
        r, = self.invoke()
        self.assertEqual(r["telemetry"]["status"],"partial")
        self.assertEqual(self.saved,{"cpu-1.json":b"old"})
        self.assertIn("capture_inconsistent",r["telemetry"]["reasons"])

    def test_missing_receipt_ack_even_empty_files(self):
        self.prior.side_effect = FileNotFoundError
        self.capture.side_effect = PermissionError
        self.preserve.side_effect = None
        self.preserve.return_value = {"files":{}}
        r, = self.invoke()
        self.assertEqual(r["cleanup"],"preservation_unconfirmed_ttl_only")
        self.p.delete.assert_not_called()

    def test_wrong_receipt_digest(self):
        self.preserve.side_effect = lambda receipt, files: {"files":manifest(files),"receipt":{"bytes":len(receipt),"sha256":"0"*64}}
        r, = self.invoke()
        self.assertEqual(r["cleanup"],"preservation_unconfirmed_ttl_only")
        self.p.delete.assert_not_called()

    def test_expired_after_hard_ttl(self):
        old = row(age=61)
        self.p.list.side_effect = [[old], []]
        self.p.get.return_value = old
        r, = self.invoke()
        self.assertEqual(r["telemetry"]["status"],"partial")
        self.capture.assert_not_called()
        self.assertEqual(self.events,["preserve","delete","finalize"])

    def test_delete_not_acknowledged(self):
        self.p.delete.side_effect = None
        self.p.delete.return_value = False
        r, = self.invoke()
        self.assertEqual(r["cleanup"],"delete_unconfirmed")

    def test_delete_acknowledged_but_present(self):
        self.p.list.side_effect = [[row()],[row()]]
        r, = self.invoke()
        self.assertEqual(r["cleanup"],"delete_unconfirmed")

    def test_artifact_names_and_archive(self):
        for name in [".env","key","game.mp4","private.csv","controller.json","../gpu-1.json"]:
            with self.assertRaises(ValueError):
                checked_files({name:b"x"})
        for name in ["results/gpu-1.json","results/../.env"]:
            buf = io.BytesIO()
            with tarfile.open(fileobj=buf,mode="w:gz") as t:
                f = tarfile.TarInfo(name)
                f.size=1
                t.addfile(f,io.BytesIO(b"x"))
            if name == "results/gpu-1.json":
                self.assertEqual(decode_archive(buf.getvalue()),{"gpu-1.json":b"x"})
            else:
                with self.assertRaises(ValueError):
                    decode_archive(buf.getvalue())

if __name__ == "__main__":
    unittest.main()
