import copy
import unittest
import json
from unittest.mock import patch, mock_open
from cold_gate import evaluate, main

SHA = "a" * 64
SCOPE = "example-node/example-image"

def artifact(name, kind, size, source="cold"):
    a = dict(id=name, kind=kind, bytes=size, source=source, sha256=SHA)
    if source != "cold":
        a["proof"] = dict(verified=True, sha256=SHA, bytes=size, scope=SCOPE,
                          source=source, receipt="test-fixture", prebilling_confirmed=True)
    return a

def manifest(*artifacts, target=900, rate=1000):
    return dict(inventory_complete=True, inventory_lock_sha256=SHA, cold_fallback_disabled=True,
                scope=SCOPE, target_seconds=target, artifacts=list(artifacts),
                not_applicable=["image", "dependency"],
                measured_mbps={s: dict(mbps=rate, receipt="test-fixture", scope=SCOPE)
                               for s in ["cold","volume","local","provider_free"]})

class Tests(unittest.TestCase):
    def test_cli_pass_and_fail(self):
        data = json.dumps(manifest(artifact("model","weight",100)))
        for payload, expected in [(data,0), ("{}",2), ('{"scope":"a","scope":"b"}',2)]:
            with patch("sys.argv", ["cold_gate", "fixture.json"]), patch("builtins.open", mock_open(read_data=payload)), patch("builtins.print") as output:
                self.assertEqual(main(), expected)
                self.assertEqual(json.loads(output.call_args.args[0])["allow_paid_pod"], expected == 0)

    def test_exact_bytes_boundary(self):
        m = manifest(artifact("model", "weight", 2_000_000_000))
        self.assertTrue(evaluate(m)["allow_paid_pod"])
        m["artifacts"][0]["bytes"] += 1
        self.assertFalse(evaluate(m)["allow_paid_pod"])

    def test_exact_time_boundary(self):
        # 900 MB / (100 Mbps * 60%) = 120s
        m = manifest(artifact("model","weight",900_000_000),rate=100)
        self.assertTrue(evaluate(m)["allow_paid_pod"])
        m["artifacts"][0]["bytes"] += 1
        self.assertIn("cold_time_exceeds_120s_cache_required",evaluate(m)["reasons"])

    def test_fraction_of_target(self):
        m = manifest(artifact("model","weight",750_000_000),rate=100,target=400)
        self.assertIn("cold_time_exceeds_20pct_cache_required",evaluate(m)["reasons"])

    def test_sum_weights_dependencies_image(self):
        m = manifest(artifact("model","weight",1_000_000_000),
            artifact("wheel","dependency",600_000_000),artifact("image","image",500_000_000))
        m["not_applicable"] = []
        self.assertIn("cold_bytes_exceeds_2GB_cache_required",evaluate(m)["reasons"])

    def test_qwen_32_9_gb(self):
        m = manifest(artifact("Qwen weights","weight",32_897_838_496),rate=1000)
        self.assertFalse(evaluate(m)["allow_paid_pod"])

    def test_birefnet_unknown_dependencies(self):
        m = manifest(artifact("BiRefNet weights","weight",1_205_393_517),
            artifact("ORT wheel","dependency",276_971_796))
        m["not_applicable"] = ["image"]
        m["inventory_complete"] = False
        self.assertFalse(evaluate(m)["allow_paid_pod"])

    def test_verified_volume_has_paid_staging(self):
        m = manifest(artifact("model","weight",32_897_838_496,"volume"), rate=1000)
        r = evaluate(m)
        self.assertTrue(r["allow_paid_pod"])
        self.assertEqual(r["seconds_by_source"]["volume"],439)
        self.assertEqual(r["paid_transfer_seconds"],439)
        m["target_seconds"] = 400
        self.assertFalse(evaluate(m)["allow_paid_pod"])

    def test_unverified_cache_blocks(self):
        m = manifest(artifact("model","weight",32_897_838_496,"volume"))
        m["artifacts"][0]["proof"]["bytes"] = 1
        self.assertFalse(evaluate(m)["allow_paid_pod"])

    def test_provider_free_image_separate(self):
        m = manifest(artifact("model","weight",100),artifact("image","image",4_000_000_000,"provider_free"))
        m["not_applicable"] = ["dependency"]
        r = evaluate(m)
        self.assertTrue(r["allow_paid_pod"])
        self.assertGreater(r["seconds_by_source"]["provider_free"],0)
        self.assertEqual(r["paid_transfer_seconds"],1)
        m["artifacts"][1]["proof"]["prebilling_confirmed"] = False
        self.assertFalse(evaluate(m)["allow_paid_pod"])

    def test_unknowns_fail_closed(self):
        base = manifest(artifact("model","weight",100))
        for key in ["inventory_complete","inventory_lock_sha256","cold_fallback_disabled","target_seconds","scope","measured_mbps","artifacts","not_applicable"]:
            m = copy.deepcopy(base)
            del m[key]
            self.assertFalse(evaluate(m)["allow_paid_pod"], key)
        for key in ["bytes","sha256","source","kind"]:
            m = copy.deepcopy(base)
            del m["artifacts"][0][key]
            self.assertFalse(evaluate(m)["allow_paid_pod"],key)

    def test_duplicate_and_invalid_values(self):
        m = manifest(artifact("model","weight",100),artifact("model","weight",300))
        self.assertFalse(evaluate(m)["allow_paid_pod"])
        for bad in [True, -1, 0, "100", []]:
            m = manifest(artifact("model","weight",bad))
            self.assertFalse(evaluate(m)["allow_paid_pod"])

if __name__ == "__main__":
    unittest.main()
