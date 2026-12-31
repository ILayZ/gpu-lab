from __future__ import annotations

import copy
from datetime import datetime, timezone, timedelta
import json
from pathlib import Path
import tempfile
import unittest

import preflight as p

PROFILE="madrona-escape-room-cuda-sm89-v1"
NOW=datetime(2026,12,30,19,45,tzinfo=timezone.utc)
NODE="23fefd69-66ff-4d79-9515-1b13adbb7ad4"
POD="301bda98-a393-4f4f-898d-424a1773130c"
GPU="GPU-a3fd728c-11ad-4b79-9515-1b13adbb7ad4"
MATRIX=p.load_json(Path(__file__).with_name("matrix.json"))
ROW=MATRIX["profiles"][PROFILE]
REL=ROW["release"]

def common(kind):
    return {"kind":kind,"profile":PROFILE,"mock":True,"observed_at":NOW.isoformat()}

def build():
    ev=common("ci_build")
    ev.update(code_sha=REL["code_sha"],image_digest=REL["image_digest"],
              source_pins=copy.deepcopy(REL["source_pins"]),runtime=copy.deepcopy(REL["runtime"]),
              kernel_arch="sm_89",fast_flags=["-G"],lto_flags=REL["runtime"]["lto_flags"],nvrtc_tus=21)
    ev["artifacts"]={}
    for name,text in {
        "nvrtc-witness.log":"NVRTC version (12, 8)\natomic_witness.cu: PTX 191 bytes\natomic_witness.cu: LTOIR 22 bytes\natomic witness: linked cubin 100 bytes",
        "nvrtc-sources.log":"NVRTC compiled 21 real TUs in both passes; 3 init symbols, 2 user entry symbol occurrences; GPU execution not tested",
        "cuda-build.ok":"CUDA 12.8 NVRTC witness, real source TUs and extension compile/link passed; GPU execution not tested",
    }.items():
        ev["artifacts"][name]={"text":text,"sha256":p.sha256(text)}
    return ev

def quote():
    ev=common("provider_quote")
    ev.update(provider="lium",node_id=NODE,quote_id="dry-run-synthetic-test",requested_image_digest=REL["image_digest"],
              available=True,available_gpu_count=1,min_rentable_gpu_count=1,requested_gpu_count=1,
              expires_at=(NOW+timedelta(seconds=30)).isoformat(),tier="secure",ttl_seconds=3600,
              whole_pod_rate_usd="0.20",total_usd="0.20",
              advertised=dict(vendor="NVIDIA",model="RTX 4090",architecture="x86_64",sm="sm_89",
                              container_kind="linux_container",os_id="ubuntu",os_version="24.04",
                              gpu_memory_mib=24564,host_ram_total_mib=55000,free_disk_bytes=100000000000,
                              vcpus=8,download_mbps=150,upload_mbps=100,driver="620.70.06",driver_cuda_max="13.2",
                              capabilities=["cuda","nvml"]))
    return ev

def actual():
    ev=common("runtime_evidence")
    ev.update(code_sha=REL["code_sha"],image_digest=REL["image_digest"],source_pins=copy.deepcopy(REL["source_pins"]),
              provider="lium",node_id=NODE,pod_id=POD,run_id="fixture-run-1")
    ev["deployment_attestation"]=dict(source="provider_deployment_readback",node_id=NODE,pod_id=POD,run_id="fixture-run-1",
                                       actual_image_digest=REL["image_digest"],container_kind="linux_container")
    raw=dict(source="local_read_only_commands",observed_at=NOW.isoformat(),architecture="x86_64",os_id="ubuntu",
             os_version="24.04",ram_total_mib=55000,ram_available_mib=44000,free_disk_bytes=100000000000,vcpus=8,
             char_devices=["/dev/nvidia0","/dev/nvidiactl","/dev/nvidia-uvm"],capabilities=["cuda","nvml"],
             nvidia_smi_query=f"NVIDIA GeForce RTX 4090, {GPU}, 620.70.06, 24564, 23000, 8.9",
             nvidia_smi="NVIDIA-SMI      Driver Version: 620.70.06      CUDA Version: 13.2",
             nvcc_output="Cuda compilation tools, release 12.8, V12.8.93",
             dpkg_query="\n".join(f"{k}={v}" for k,v in REL["runtime"]["packages"].items()),
             runtime=copy.deepcopy(REL["runtime"]))
    ev["local_observation"]=raw
    ev["functional"]=dict(source="madrona_gpu_smoke",pod_id=POD,gpu_uuid=GPU,run_id="fixture-run-1",observed_at=NOW.isoformat())
    sample={"backend":"gpu","worlds":1,"steps_per_repeat":10,"repeats":1,"agents_per_world":2,
            "upstream":REL["source_pins"]["application"],"engine":REL["source_pins"]["engine"],
            "torch_version":"2.11.0+cu128","torch_cuda_version":"12.8","gpu_name":"NVIDIA GeForce RTX 4090",
            "render":False,"median_world_steps_per_s":1000,
            "gpu_memory_free_total_bytes_after_run":[23000000000,24564*1024*1024]}
    text=json.dumps(sample)
    ev["artifacts"]={"gpu-smoke.json":{"text":text,"sha256":p.sha256(text)}}
    return ev

def check(stage,ev,profile=PROFILE,matrix=MATRIX):
    return p.evaluate(matrix,profile,stage,ev,now=NOW)

class GateTests(unittest.TestCase):
    def assert_reject(self,stage,ev,problem=None):
        out=check(stage,ev)
        self.assertFalse(out["checks_match"],out)
        self.assertFalse(out["live_execution_authorized"])
        self.assertFalse(out["hardware_verified"])
        if problem:
            self.assertIn(problem,out["missing"]+out["mismatch"])

    def test_matrix_and_historical_digest_gap(self):
        self.assertIsNone(p.manifest_error(MATRIX))
        self.assertIsNone(ROW["historical_evidence"]["actual_image_digest"])
        self.assertEqual(ROW["historical_evidence"]["gpu_driver"],"620.70.06")

    def test_matching_mocks_never_promote(self):
        for stage,fixture in (("build",build),("quote",quote),("actual",actual)):
            with self.subTest(stage=stage):
                r=check(stage,fixture())
                self.assertTrue(r["checks_match"],r)
                self.assertEqual(r["compatibility_status"],"unknown")
                self.assertFalse(r["hardware_verified"] or r["ready_to_quote"] or r["live_execution_authorized"])

    def test_unknown_profile_reject(self):
        for profile in ("qwen4-llamacpp-v1","aloma-rtx4090-v1","graphics-smoke-v1","lumine2-interactive-v1","typo"):
            self.assertFalse(check("quote",quote(),profile)["checks_match"])

    def test_cuda_126_exact_madrona_failure(self):
        b=build()
        b["runtime"].update(cuda_toolkit="12.6",nvcc="12.6.85",nvrtc_api="12.6")
        self.assert_reject("build",b,"runtime.workload_toolkit_not_blocked")

    def test_no_global_cuda126_ban(self):
        rel=copy.deepcopy(REL)
        rel["runtime"]["blocked_toolkit_prefixes"]=[]
        rel["runtime"]["cuda_toolkit"]="12.6"
        c=p.Checks()
        p.runtime_check(c,rel,rel["runtime"])
        self.assertFalse(c.missing or c.mismatch)

    def test_missing_toolkit_not_driver_cuda_version(self):
        a=actual()
        del a["local_observation"]["runtime"]["cuda_toolkit"]
        self.assert_reject("actual",a,"runtime.cuda_toolkit")

    def test_wrong_nvcc_raw(self):
        a=actual()
        a["local_observation"]["nvcc_output"]="release 12.6, V12.6.85"
        self.assert_reject("actual",a,"actual.nvcc_raw")

    def test_wrong_pkg_version_and_library_api(self):
        a=actual()
        a["local_observation"]["dpkg_query"]=a["local_observation"]["dpkg_query"].replace("cuda-cccl-12-8=12.8.90-1","cuda-cccl-12-8=12.6.77-1")
        a["local_observation"]["runtime"]["nvrtc_api"]="12.6"
        self.assert_reject("actual",a,"actual.dpkg.cuda-cccl-12-8")
        self.assert_reject("actual",a,"runtime.nvrtc_api")

    def test_driver_cuda_128_not_blanket_13_requirement(self):
        a=actual()
        a["local_observation"]["nvidia_smi"]="Driver Version: 570.124.06 CUDA Version: 12.8"
        a["local_observation"]["nvidia_smi_query"]=a["local_observation"]["nvidia_smi_query"].replace("620.70.06","570.124.06")
        self.assertTrue(check("actual",a)["checks_match"])

    def test_missing_driver_floor_and_max(self):
        for driver,capacity in (("560.35.05","13.2"),("620.70.06","12.6")):
            a=actual()
            a["local_observation"]["nvidia_smi_query"]=a["local_observation"]["nvidia_smi_query"].replace("620.70.06",driver)
            a["local_observation"]["nvidia_smi"]="CUDA Version: "+capacity
            self.assert_reject("actual",a)

    def test_actual_resource_mins(self):
        for field,val in (("ram_available_mib",19999),("ram_total_mib",23999),("free_disk_bytes",79_999_999_999),("vcpus",3),("architecture","aarch64")):
            with self.subTest(field=field):
                a=actual();a["local_observation"][field]=val
                self.assert_reject("actual",a,"actual."+field)

    def test_actual_gpu_wrong_count_and_sm(self):
        for raw in (f"NVIDIA GeForce RTX 3090, {GPU}, 620.70.06, 24564, 22000, 8.6",
                    f"NVIDIA GeForce RTX 4090, {GPU}, 620.70.06, 24564, 22000, 8.6",
                    f"NVIDIA GeForce RTX 4090, {GPU}, 620.70.06, 6000, 5000, 8.9",
                    f"NVIDIA GeForce RTX 4090, {GPU}, 620.70.06, 24564, 5000, 8.9"):
            a=actual();a["local_observation"]["nvidia_smi_query"]=raw
            self.assert_reject("actual",a)
        a=actual();a["local_observation"]["nvidia_smi_query"]+="\n"+a["local_observation"]["nvidia_smi_query"]
        self.assert_reject("actual",a,"nvidia_smi_query")

    def test_actual_device_capabilities_missing(self):
        a=actual();a["local_observation"]["char_devices"]=["/dev/nvidiactl"]
        self.assert_reject("actual",a,"actual.char_devices")
        a=actual();a["local_observation"]["capabilities"]=["nvml"]
        self.assert_reject("actual",a,"actual.capabilities")

    def test_actual_digest_not_requested_image(self):
        a=actual();del a["deployment_attestation"]["actual_image_digest"]
        self.assert_reject("actual",a,"deployment_attestation.actual_image_digest")
        a=actual();a["deployment_attestation"]["actual_image_digest"]="sha256:"+"f"*64
        self.assert_reject("actual",a,"deployment_attestation.actual_image_digest")

    def test_wrong_bound_pod_or_run(self):
        a=actual();a["deployment_attestation"]["pod_id"]=NODE
        self.assert_reject("actual",a,"deployment_attestation.pod_id")
        a=actual();a["functional"]["run_id"]="old"
        self.assert_reject("actual",a,"functional.run_id")

    def test_cpu_smoke_fallback_rejected_even_with_matching_hash(self):
        a=actual();old=a["artifacts"]["gpu-smoke.json"]["text"]
        text=old.replace('"backend": "gpu"','"backend": "cpu"')
        a["artifacts"]["gpu-smoke.json"]={"text":text,"sha256":p.sha256(text)}
        self.assert_reject("actual",a,"functional.report.backend")

    def test_duplicate_functional_receipt_keys_rejected(self):
        a=actual()
        original=a["artifacts"]["gpu-smoke.json"]["text"]
        text=original[:-1]+', "backend":"gpu"}'
        a["artifacts"]["gpu-smoke.json"]={"text":text,"sha256":p.sha256(text)}
        self.assert_reject("actual",a)

    def test_tampered_artifacts_rejected(self):
        a=actual();a["artifacts"]["gpu-smoke.json"]["text"]+=" "
        self.assert_reject("actual",a,"artifact.gpu-smoke.json.sha256")
        b=build();b["artifacts"]["nvrtc-witness.log"]["sha256"]="0"*64
        self.assert_reject("build",b,"artifact.nvrtc-witness.log.sha256")

    def test_original_debug_flags_and_witness_required(self):
        b=build();b["fast_flags"]=[]
        self.assert_reject("build",b,"fast_flags")
        b=build();b["nvrtc_tus"]=1
        self.assert_reject("build",b,"nvrtc_tus")
        b=build();del b["artifacts"]["nvrtc-sources.log"]
        self.assert_reject("build",b,"artifact.nvrtc-sources.log.text")

    def test_quote_not_runtime_evidence(self):
        self.assert_reject("actual",quote(),"evidence.kind")
        q=quote();q["mock"]=False
        self.assertEqual(check("quote",q)["compatibility_status"],"unknown")

    def test_quote_invalid_resources_ttl_price_availability(self):
        for field,val in (("available",False),("requested_gpu_count",2),("min_rentable_gpu_count",2),("available_gpu_count",0),("ttl_seconds",3601),("whole_pod_rate_usd","0.31"),("whole_pod_rate_usd",0.2),("total_usd","0.01")):
            with self.subTest(field=field):
                q=quote();q[field]=val
                self.assert_reject("quote",q,"availability" if field=="available" else field)
        q=quote();del q["advertised"]["sm"]
        self.assert_reject("quote",q,"advertised.sm")
        q=quote();q["advertised"]["free_disk_bytes"]=1
        self.assert_reject("quote",q,"advertised.free_disk_bytes")

    def test_quote_stale_or_future(self):
        q=quote();q["observed_at"]=(NOW-timedelta(seconds=301)).isoformat()
        self.assert_reject("quote",q,"observed_at")
        q=quote();q["observed_at"]=(NOW+timedelta(seconds=1)).isoformat()
        self.assert_reject("quote",q,"observed_at")
        q=quote();q["expires_at"]=NOW.isoformat()
        self.assert_reject("quote",q,"expires_at")

    def test_unknown_or_malformed_values_are_closed(self):
        for field,val in (("gpu_memory_mib",True),("vcpus","12"),("driver","unknown"),("driver_cuda_max",13.2)):
            q=quote();q["advertised"][field]=val
            self.assert_reject("quote",q,"advertised."+field)
        self.assert_reject("quote",None)

    def test_reviewed_without_lock_rejected(self):
        m=copy.deepcopy(MATRIX);m["profiles"][PROFILE]["state"]="reviewed"
        self.assertIsNotNone(p.manifest_error(m))

    def test_mutable_image_rejected(self):
        m=copy.deepcopy(MATRIX);m["profiles"][PROFILE]["release"]["image"]="daturaai/pytorch:latest"
        self.assertEqual(p.manifest_error(m),"unpinned code/image")

    def test_source_pins_changed(self):
        b=build();b["source_pins"]["engine"]="a"*40
        self.assert_reject("build",b,"release.source_pins.engine")

    def test_legacy_actual_nonmock_stays_unknown(self):
        a=actual();a["mock"]=False
        r=check("actual",a)
        self.assertTrue(r["checks_match"],r)
        self.assertFalse(r["hardware_verified"])
        self.assertEqual(r["compatibility_status"],"unknown")

    def test_json_duplicate_and_nonfinite_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            path=Path(t)/"evidence.json"
            for data in ('{"mock":true,"mock":false}','{"x":NaN}'):
                path.write_text(data)
                with self.assertRaises(ValueError):
                    p.load_json(path)


if __name__=="__main__":
    unittest.main()
