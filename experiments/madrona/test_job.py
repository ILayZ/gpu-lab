import io
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch

import bench
import lium_job as job


class SafetyTests(unittest.TestCase):
    def node(self):
        return dict(id=job.NODE, country_code="FR", city="Saint-Martin-le-Vinoux",
                    gpu_model="RTX 4090", gpu_memory_gb=24, tier="spot",
                    available_now=True, available_gpu_count=1, min_rentable_gpu_count=1,
                    price_per_gpu_hour=.26, disk_free_gb=246, ram_gb=31, cuda_driver="13.2")

    def test_exact_offer(self):
        self.assertEqual(job.validate_offer([self.node()])["id"], job.NODE)
        for k, v in (("id", "other"), ("country_code", "ES"), ("city", "Paris"),
                     ("price_per_gpu_hour", .27), ("available_now", False),
                     ("gpu_memory_gb", 48), ("min_rentable_gpu_count", 2),
                     ("disk_free_gb", 10), ("tier", "secure")):
            with self.subTest(k=k), self.assertRaises(RuntimeError):
                job.validate_offer([self.node() | {k: v}])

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
        p = job.provision_payload("ssh-ed25519 example", "123")
        self.assertEqual(p["gpu_count"], 1)
        self.assertEqual(p["termination_hours"], 1)
        self.assertFalse(p["move_on_failed_start"])
        self.assertFalse(p["enable_backups"])
        self.assertFalse(p["enable_jupyter"])
        self.assertFalse(p["reserved"])
        self.assertEqual(p["expected_price_per_gpu_hour"], .26)

    def test_unconfirmed_main_no_api(self):
        with patch.dict(os.environ, {"CONFIRM": "", "GITHUB_REF": "refs/heads/main"}, clear=True):
            with patch.object(job, "api") as api, self.assertRaises(SystemExit):
                job.main()
            api.assert_not_called()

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
