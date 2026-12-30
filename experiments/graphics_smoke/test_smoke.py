import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from run import PPM_HEADER, SIZE, SAMPLES, validate_native, clean_env


def make_ppm(path, green=False):
    data = bytearray(SIZE * SIZE * 3)
    p = (SIZE//2*SIZE + SIZE//2)*3
    data[p:p+3] = bytes((40,220,70) if green else (220,50,40))
    path.write_bytes(PPM_HEADER + data)


def receipt(mode="hardware"):
    if mode == "hardware":
        fields = dict(vulkan_device="NVIDIA GeForce RTX 4090", gl_vendor="NVIDIA Corporation",
                      gl_renderer="NVIDIA GeForce RTX 4090/PCIe/SSE2",
                      vulkan_vendor_id=0x10DE, vulkan_device_type=2)
    else:
        fields = dict(vulkan_device="llvmpipe", gl_vendor="Mesa/X.org",
                      gl_renderer="llvmpipe", vulkan_vendor_id=0x10005, vulkan_device_type=4)
    return dict(fields, mode=mode, hardware_verified=mode=="hardware",
                gl_direct=True, gl_version="test", vulkan_graphics_queue_submitted=True,
                input_to_capture_ms=[1.0]*SAMPLES)


class SmokeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.out = Path(self.tmp.name)
        make_ppm(self.out/"before.ppm")
        make_ppm(self.out/"after.ppm", True)

    def tearDown(self):
        self.tmp.cleanup()

    def test_receipt_hardware_identity(self):
        self.assertTrue(validate_native(receipt(), "hardware", self.out)["hardware_verified"])

    def test_software_explicit_and_never_hardware(self):
        doc = receipt("software_ci")
        self.assertFalse(validate_native(doc, "software_ci", self.out)["hardware_verified"])
        with self.assertRaises(ValueError):
            validate_native(doc, "hardware", self.out)

    def test_fake_cpu_hardware_claim_rejected(self):
        doc = receipt("hardware")
        doc["gl_renderer"] = "llvmpipe"
        with self.assertRaises(ValueError):
            validate_native(doc, "hardware", self.out)

    def test_wrong_device_rejected(self):
        doc = receipt()
        doc["gl_renderer"] = "NVIDIA GeForce RTX 3090"
        with self.assertRaises(ValueError):
            validate_native(doc, "hardware", self.out)

    def test_indirect_context_rejected(self):
        doc = receipt()
        doc["gl_direct"] = False
        with self.assertRaises(ValueError):
            validate_native(doc, "hardware", self.out)

    def test_no_graphics_queue_rejected(self):
        doc = receipt()
        doc["vulkan_graphics_queue_submitted"] = False
        with self.assertRaises(ValueError):
            validate_native(doc, "hardware", self.out)

    def test_nonfinite_latency_rejected(self):
        for v in (float("nan"), float("inf"), -1, True):
            with self.subTest(v=v):
                doc = receipt()
                doc["input_to_capture_ms"][0] = v
                with self.assertRaises(ValueError):
                    validate_native(doc, "hardware", self.out)

    def test_changed_capture_required(self):
        make_ppm(self.out/"after.ppm")
        with self.assertRaises(ValueError):
            validate_native(receipt(), "hardware", self.out)

    def test_capture_symlink_rejected(self):
        (self.out/"after.ppm").rename(self.out/"alternate.ppm")
        (self.out/"after.ppm").symlink_to(self.out/"alternate.ppm")
        with self.assertRaises(ValueError):
            validate_native(receipt(), "hardware", self.out)

    def test_env_drops_credentials_and_renderer_overrides(self):
        self.assertEqual(clean_env({"LIUM_API_KEY":"secret", "PATH":"/bin",
                                    "VK_DRIVER_FILES":"fake", "DISPLAY":":99",
                                    "LIBGL_ALWAYS_SOFTWARE":"1"}),
                         {"PATH":"/bin", "DISPLAY":":99"})

    def test_cli_fails_closed_without_local_display(self):
        env = os.environ.copy()
        env.pop("DISPLAY", None)
        out = self.out / "failure"
        proc = subprocess.run([sys.executable, str(Path(__file__).with_name("run.py")),
                               "--out", str(out), "--isolated-display"], env=env,
                              capture_output=True, timeout=10)
        self.assertEqual(proc.returncode, 2)
        report = json.loads((out/"report.json").read_text())
        self.assertEqual(report["stage"], "display_preflight")
        self.assertFalse(report["hardware_verified"])

    def test_cli_rejects_remote_display(self):
        env = dict(os.environ, DISPLAY="localhost:10.0")
        out = self.out / "remote"
        proc = subprocess.run([sys.executable, str(Path(__file__).with_name("run.py")),
                               "--out", str(out), "--isolated-display"], env=env,
                              capture_output=True, timeout=10)
        self.assertEqual(proc.returncode, 2)
        self.assertEqual(json.loads((out/"report.json").read_text())["stage"], "display_preflight")


if __name__ == "__main__":
    unittest.main()
