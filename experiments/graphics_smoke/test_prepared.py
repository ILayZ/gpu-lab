import json
import stat
from types import SimpleNamespace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from prepared import FILES, abi, checked_copy, digest, execute
from test_smoke import make_ppm, vk_receipt


class PreparedTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.bundle = self.root/"bundle"
        self.bundle.mkdir()
        self.dest = self.root/"copy"
        self.dest.mkdir()
        entries = {}
        for name in FILES:
            data = name.encode()
            (self.bundle/name).write_bytes(data)
            entries[name] = {"bytes": len(data), "sha256": digest(data)}
        self.manifest = {"schema": 1, "abi": abi(), "files": entries}
        self.pin = self.write_manifest()

    def tearDown(self):
        self.temp.cleanup()

    def write_manifest(self):
        data = json.dumps(self.manifest).encode()
        (self.bundle/"manifest.json").write_bytes(data)
        return digest(data)

    def test_exact_pinned_copy(self):
        self.assertEqual(checked_copy(self.bundle, self.pin, self.dest),
                         sum(len(name) for name in FILES))
        for name in FILES:
            self.assertEqual((self.dest/name).read_bytes(), name.encode())

    def test_manifest_digest_mismatch(self):
        with self.assertRaisesRegex(ValueError, "manifest digest mismatch"):
            checked_copy(self.bundle, "a"*64, self.dest)

    def test_bundle_file_digest_mismatch(self):
        (self.bundle/"vk_probe").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "bundle digest mismatch"):
            checked_copy(self.bundle, self.pin, self.dest)

    def test_manifest_abi_mismatch(self):
        self.manifest["abi"]["release"] = "999"
        with self.assertRaisesRegex(ValueError, "incompatible"):
            checked_copy(self.bundle, self.write_manifest(), self.dest)

    def test_manifest_extra_file_rejected(self):
        self.manifest["files"]["../../secret"] = {}
        with self.assertRaisesRegex(ValueError, "unexpected file list"):
            checked_copy(self.bundle, self.write_manifest(), self.dest)

    def test_symlink_and_oversize_rejected(self):
        path = self.bundle/"vk_probe"
        path.unlink()
        path.symlink_to(self.bundle/"triangle.vert.spv")
        with self.assertRaisesRegex(ValueError, "regular file"):
            checked_copy(self.bundle, self.pin, self.dest)
        path.unlink()
        path.write_bytes(b"x"*(2*1024*1024+1))
        with self.assertRaisesRegex(ValueError, "regular file"):
            checked_copy(self.bundle, self.pin, self.dest)

    def test_software_receipt_never_claims_hardware(self):
        out = self.root/"output"
        def fake_step(command, cwd, env, receipt, stage, **kw):
            self.assertEqual(stage, "native_vulkan")
            self.assertNotIn("DISPLAY", env)
            receipt["events"] = vk_receipt("software_ci")
            make_ppm(cwd/"vulkan.ppm")
        with patch("prepared.run_step", side_effect=fake_step):
            self.assertEqual(execute(self.bundle, self.pin, out, software=True), 0)
        report = json.loads((out/"report.json").read_text())
        self.assertEqual(report["status"], "complete")
        self.assertFalse(report["hardware_verified"])
        self.assertEqual(report["prepared_manifest_sha256"], self.pin)

    def test_mismatch_blocks_before_native(self):
        out = self.root/"output"
        with patch("prepared.run_step") as step:
            self.assertEqual(execute(self.bundle, "a"*64, out, software=True), 2)
            step.assert_not_called()
        report = json.loads((out/"report.json").read_text())
        self.assertEqual(report["status"], "blocked")

    def fake_hardware(self, out, *, expected="12"*16, devices=1, control=True):
        """Only /dev enumeration is simulated; real receipt and pixel validators run."""
        orig_stat, orig_glob = Path.stat, Path.glob

        def fake_stat(path, *args, **kwargs):
            if path == Path("/dev/nvidiactl"):
                if not control:
                    raise FileNotFoundError(path)
                return SimpleNamespace(st_mode=stat.S_IFCHR)
            if path.parent == Path("/dev") and path.name in {
                f"nvidia{i}" for i in range(devices)
            }:
                return SimpleNamespace(st_mode=stat.S_IFCHR)
            return orig_stat(path, *args, **kwargs)

        def fake_glob(path, pattern):
            if path == Path("/dev") and pattern == "nvidia*":
                return iter(Path(f"/dev/nvidia{i}") for i in range(devices))
            return orig_glob(path, pattern)

        def fake_step(command, cwd, env, receipt, stage, **kw):
            self.assertEqual(stage, "native_vulkan")
            self.assertNotIn("DISPLAY", env)
            receipt["events"] = vk_receipt("hardware")
            make_ppm(cwd/"vulkan.ppm")

        with patch.object(Path, "stat", new=fake_stat), \
             patch.object(Path, "glob", new=fake_glob), \
             patch("prepared.run_step", side_effect=fake_step) as step:
            code = execute(self.bundle, self.pin, out, gpu_uuid=expected)
        return code, json.loads((out/"report.json").read_text()), step.call_count

    def test_hardware_matches_independent_uuid(self):
        code, report, calls = self.fake_hardware(self.root/"matched")
        self.assertEqual((code, calls), (0, 1))
        self.assertTrue(report["hardware_verified"])
        self.assertEqual(report["vulkan"]["device_uuid"], "12"*16)

    def test_hardware_refuses_wrong_controller_uuid(self):
        code, report, calls = self.fake_hardware(self.root/"wrong", expected="34"*16)
        self.assertEqual((code, calls), (2, 1))
        self.assertFalse(report["hardware_verified"])
        self.assertIn("differs from controller", report["vulkan"]["error"])

    def test_hardware_refuses_missing_or_ambiguous_device_before_native(self):
        for devices, control in ((0, True), (2, True), (1, False)):
            with self.subTest(devices=devices, control=control):
                code, report, calls = self.fake_hardware(
                    self.root/f"device-{devices}-{control}", devices=devices, control=control
                )
                self.assertEqual((code, calls), (2, 0))
                self.assertEqual(report["status"], "blocked")
                self.assertFalse(report["hardware_verified"])
                self.assertIn("exactly one NVIDIA GPU", report["vulkan"]["error"])

    def test_software_ci_cannot_claim_controller_uuid(self):
        with patch("prepared.run_step") as step:
            with self.assertRaisesRegex(ValueError, "CPU diagnostic cannot claim"):
                execute(self.bundle, self.pin, self.root/"invalid",
                        software=True, gpu_uuid="12"*16)
            step.assert_not_called()

    def test_hardware_without_expected_uuid_refused(self):
        with self.assertRaisesRegex(ValueError, "expected Vulkan GPU UUID"):
            execute(self.bundle, self.pin, self.root/"output")


if __name__ == "__main__":
    unittest.main()
