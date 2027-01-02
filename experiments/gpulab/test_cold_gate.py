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
                reserve_seconds={"load": 30, "inference": 20, "cleanup": 10},
                provider_free_deadline_seconds=180,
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

    def test_image_start_rule(self):
        row = dict(name="exp, owner 2027-01-01", scope=SCOPE, image_cached=False, paid_transfer_bytes=6_491_891_139,
                   estimated_seconds=60, limit_seconds=120, slow_node=False, boot_limit_seconds=480)
        def report(change=None, load=500, absent=("dependency",)):
            m = manifest(artifact("model","weight",100), target=3600)
            m["not_applicable"] = list(absent)
            m["reserve_seconds"]["load"] = load
            if change is not None: m["image_start_rule"] = {**row, **change}
            return evaluate(m)
        ok = report({})
        self.assertTrue(ok["allow_paid_pod"])
        self.assertEqual(ok["image_start_rule"]["paid_transfer_bytes"], 6_491_891_139)
        self.assertIn("inventory_categories_unaccounted", report()["reasons"])
        for limit in (180, 240): self.assertTrue(report({"limit_seconds":limit,"estimated_seconds":limit})["allow_paid_pod"])
        for change in ({"name":""},{"scope":"other"},{"image_cached":True},{"image_cached":None},{"slow_node":None},{"slow_node":True},
                       {"paid_transfer_bytes":0},{"estimated_seconds":121},{"estimated_seconds":None},{"estimated_seconds":float("nan")},
                       {"limit_seconds":241},{"limit_seconds":0},{"limit_seconds":180,"estimated_seconds":181},{"limit_seconds":180.0},{"boot_limit_seconds":100},{"boot_limit_seconds":None}):
            with self.subTest(change=change):
                self.assertIn("invalid_image_start_rule", report(change)["reasons"])
        self.assertIn("invalid_image_start_rule", report({}, load=479)["reasons"])
        self.assertIn("invalid_image_start_rule", report({}, absent=("dependency","image"))["reasons"])
        m = manifest(artifact("model","weight",100)); m["image_start_rule"] = "yes"
        self.assertIn("invalid_image_start_rule", evaluate(m)["reasons"])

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

    def test_volume_first_bounded_trial(self):
        m = manifest(artifact("model","weight",32_897_838_496,"volume"))
        del m["measured_mbps"]["volume"]
        self.assertFalse(evaluate(m)["allow_paid_pod"])
        m["volume_trial"] = dict(mode="first_measurement",hard_cap_seconds=600,cleanup_on_timeout=True)
        r = evaluate(m)
        self.assertTrue(r["allow_paid_pod"])
        self.assertIsNone(r["paid_transfer_seconds"])
        self.assertEqual(r["paid_transfer_budget_seconds"],600)
        self.assertEqual(r["reserve_seconds"],60)
        m["volume_trial"]["hard_cap_seconds"] = 841
        self.assertFalse(evaluate(m)["allow_paid_pod"])
        m["volume_trial"]["hard_cap_seconds"] = 600
        m["volume_trial"]["cleanup_on_timeout"] = False
        self.assertFalse(evaluate(m)["allow_paid_pod"])
        m["volume_trial"]["cleanup_on_timeout"] = True
        m["artifacts"][0]["proof"]["verified"] = False
        self.assertFalse(evaluate(m)["allow_paid_pod"])

    def test_volume_trial_never_bypasses_cold_gate(self):
        m = manifest(artifact("model","weight",32_897_838_496,"volume"),
                     artifact("wheel","dependency",200))
        m["not_applicable"] = ["image"]
        del m["measured_mbps"]["volume"]
        del m["measured_mbps"]["cold"]
        m["volume_trial"] = dict(mode="first_measurement",hard_cap_seconds=600,cleanup_on_timeout=True)
        self.assertIn("cold:measured_throughput_unknown",evaluate(m)["reasons"])
        m["measured_mbps"]["cold"] = dict(mbps=1000,receipt="test-fixture",scope=SCOPE)
        m["measured_mbps"]["volume"] = dict(mbps=1000,receipt="wrong",scope="other")
        self.assertIn("volume:invalid_throughput_evidence",evaluate(m)["reasons"])

    def test_volume_measured_nearly_consumes_target(self):
        m = manifest(artifact("model","weight",32_897_838_496,"volume"),rate=500)
        self.assertIn("paid_transfer_plus_reserve_exceeds_target",evaluate(m)["reasons"])
        del m["reserve_seconds"]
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

    def test_free_boot_unknown_rate_requires_deadline_and_proof(self):
        m = manifest(artifact("model","weight",100),artifact("image","image",4_000_000_000,"provider_free"))
        m["not_applicable"] = ["dependency"]
        del m["measured_mbps"]["provider_free"]
        r = evaluate(m)
        self.assertTrue(r["allow_paid_pod"])
        self.assertIsNone(r["seconds_by_source"]["provider_free"])
        self.assertEqual(r["paid_transfer_budget_seconds"],1)
        del m["provider_free_deadline_seconds"]
        self.assertFalse(evaluate(m)["allow_paid_pod"])
        m["provider_free_deadline_seconds"] = 180
        m["artifacts"][1]["proof"]["prebilling_confirmed"] = False
        self.assertFalse(evaluate(m)["allow_paid_pod"])

    def test_unknowns_fail_closed(self):
        base = manifest(artifact("model","weight",100))
        for key in ["inventory_complete","inventory_lock_sha256","cold_fallback_disabled","target_seconds","reserve_seconds","scope","measured_mbps","artifacts","not_applicable"]:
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
