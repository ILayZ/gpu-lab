import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import subprocess

from run import PPM_HEADER,SIZE,SAMPLES,validate_vulkan,validate_window,clean_env,events_from,main,run_step

def make_ppm(path,green=False):
    data=bytearray(SIZE*SIZE*3)
    p=(SIZE//2*SIZE+SIZE//2)*3
    data[p:p+3]=bytes((40,220,70) if green else (220,50,40))
    path.write_bytes(PPM_HEADER+data)

def vk_receipt(mode="hardware"):
    hw=mode=="hardware"
    name="NVIDIA GeForce RTX 4090" if hw else "llvmpipe"
    vendor,type_id=(0x10DE,2) if hw else (0x10005,4)
    uuid="12"*16
    return [{"event":"instance"},{"event":"enumeration","matched":1,"missing_uuid":0,
            "devices":[{"name":name,"vendor_id":vendor,"device_type":type_id,"device_uuid":uuid,"eligible":True}]},
            {"event":"device","vulkan_device":name,
             "vulkan_vendor_id":vendor,"vulkan_device_type":type_id,"device_uuid":uuid,
             "driver_version_raw":1,"api_version_raw":1},
            {"event":"queue","family":0,"flags":1},{"event":"resources","width":64,"height":64},
            {"event":"pipeline"},{"event":"draw_submitted","vertices":3,"fence_complete":True},
            {"event":"pixels_verified"}]

def window_receipt(hw=True):
    return [{"event":"display"},
            {"event":"renderer","gl_vendor":"NVIDIA Corporation" if hw else "Mesa/X.org",
             "gl_renderer":"NVIDIA GeForce RTX 4090/PCIe/SSE2" if hw else "llvmpipe",
             "gl_version":"test","gl_direct":True,"gl_hardware_verified":hw,"gl_software":not hw},
            {"event":"baseline_capture"},{"event":"capture_verified","input_to_capture_ms":[1.0]*SAMPLES}]

class SmokeTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory()
        self.out=Path(self.tmp.name)
        make_ppm(self.out/"vulkan.ppm")
        make_ppm(self.out/"before.ppm")
        make_ppm(self.out/"after.ppm",True)
    def tearDown(self):
        self.tmp.cleanup()
    def test_headless_hardware_identity(self):
        self.assertTrue(validate_vulkan(vk_receipt(),"hardware",self.out)["hardware_verified"])
    def test_software_explicit_and_never_hardware(self):
        doc=vk_receipt("software_ci")
        self.assertFalse(validate_vulkan(doc,"software_ci",self.out)["hardware_verified"])
        with self.assertRaises(ValueError): validate_vulkan(doc,"hardware",self.out)
    def test_fake_cpu_hardware_claim_rejected(self):
        doc=vk_receipt();doc[2]["vulkan_device"]="llvmpipe"
        with self.assertRaises(ValueError): validate_vulkan(doc,"hardware",self.out)
    def test_wrong_device_type_rejected(self):
        doc=vk_receipt();doc[2]["vulkan_device_type"]=4
        with self.assertRaises(ValueError): validate_vulkan(doc,"hardware",self.out)
    def test_ambiguous_device_rejected(self):
        doc=vk_receipt();doc[1]["matched"]=2
        with self.assertRaises(ValueError): validate_vulkan(doc,"hardware",self.out)
    def test_duplicate_icd_rows_same_uuid_are_one_device(self):
        for mode in ("hardware","software_ci"):
            doc=vk_receipt(mode)
            doc[1]["devices"].append(dict(doc[1]["devices"][0]))
            self.assertTrue(validate_vulkan(doc,mode,self.out)["vulkan_triangle_verified"])
    def test_distinct_uuids_rejected_even_if_report_claims_one(self):
        doc=vk_receipt()
        doc[1]["devices"].append(dict(doc[1]["devices"][0],device_uuid="34"*16))
        with self.assertRaises(ValueError): validate_vulkan(doc,"hardware",self.out)
    def test_missing_and_zero_eligible_uuid_fail_closed(self):
        for uuid in (None,"0"*32,"not-a-uuid"):
            doc=vk_receipt()
            doc[1]["devices"].append(dict(doc[1]["devices"][0],device_uuid=uuid))
            with self.assertRaises(ValueError): validate_vulkan(doc,"hardware",self.out)
    def test_selected_uuid_must_match_enumeration(self):
        doc=vk_receipt()
        doc[2]["device_uuid"]="34"*16
        with self.assertRaises(ValueError): validate_vulkan(doc,"hardware",self.out)
    def test_nonmatching_cpu_stays_in_inventory_without_affecting_unique_match(self):
        doc=vk_receipt()
        doc[1]["devices"].append(dict(name="llvmpipe",vendor_id=0x10005,device_type=4,device_uuid=None,eligible=False))
        self.assertTrue(validate_vulkan(doc,"hardware",self.out)["hardware_verified"])
    def test_forged_ineligible_distinct_gpu_rejected(self):
        doc=vk_receipt()
        doc[1]["devices"].append(dict(doc[1]["devices"][0],device_uuid="34"*16,eligible=False))
        with self.assertRaises(ValueError): validate_vulkan(doc,"hardware",self.out)
    def test_no_graphics_queue_rejected(self):
        doc=vk_receipt();doc[3]["flags"]=2
        with self.assertRaises(ValueError): validate_vulkan(doc,"hardware",self.out)
    def test_empty_submit_rejected(self):
        doc=vk_receipt();doc[6]["vertices"]=0
        with self.assertRaises(ValueError): validate_vulkan(doc,"hardware",self.out)
    def test_unfinished_draw_rejected(self):
        doc=vk_receipt();doc[6]["fence_complete"]=False
        with self.assertRaises(ValueError): validate_vulkan(doc,"hardware",self.out)
    def test_wrong_pixels_and_missing_image_rejected(self):
        make_ppm(self.out/"vulkan.ppm",True)
        with self.assertRaises(ValueError): validate_vulkan(vk_receipt(),"hardware",self.out)
        (self.out/"vulkan.ppm").unlink()
        with self.assertRaises(OSError): validate_vulkan(vk_receipt(),"hardware",self.out)
    def test_window_matching_hardware_optional(self):
        self.assertTrue(validate_window(window_receipt(),"hardware","NVIDIA GeForce RTX 4090",self.out)["window_hardware_verified"])
    def test_hardware_vulkan_software_window_is_not_hw_window(self):
        self.assertFalse(validate_window(window_receipt(False),"hardware","NVIDIA GeForce RTX 4090",self.out)["window_hardware_verified"])
    def test_wrong_window_device_rejected(self):
        with self.assertRaises(ValueError): validate_window(window_receipt(),"hardware","NVIDIA GeForce RTX 3090",self.out)
    def test_indirect_context_rejected(self):
        doc=window_receipt();doc[1]["gl_direct"]=False
        with self.assertRaises(ValueError): validate_window(doc,"hardware","NVIDIA GeForce RTX 4090",self.out)
    def test_nonfinite_latency_rejected(self):
        for v in (float("nan"),float("inf"),-1,True):
            doc=window_receipt();doc[-1]["input_to_capture_ms"][0]=v
            with self.assertRaises(ValueError): validate_window(doc,"hardware","NVIDIA GeForce RTX 4090",self.out)
    def test_changed_capture_required(self):
        make_ppm(self.out/"after.ppm")
        with self.assertRaises(ValueError): validate_window(window_receipt(),"hardware","NVIDIA GeForce RTX 4090",self.out)
    def test_capture_symlink_rejected(self):
        (self.out/"after.ppm").rename(self.out/"alternate.ppm")
        (self.out/"after.ppm").symlink_to(self.out/"alternate.ppm")
        with self.assertRaises(ValueError): validate_window(window_receipt(),"hardware","NVIDIA GeForce RTX 4090",self.out)
    def test_env_drops_credentials_and_renderer_overrides(self):
        self.assertEqual(clean_env({"LIUM_API_KEY":"secret","PATH":"/bin","VK_DRIVER_FILES":"fake",
                                   "DISPLAY":":99","LIBGL_ALWAYS_SOFTWARE":"1"}),{"PATH":"/bin","DISPLAY":":99"})
    def test_partial_events_survive_timeout(self):
        data=b'{"event":"instance"}\n{"event":"device"'
        receipt={}
        with patch("run.subprocess.run",side_effect=subprocess.TimeoutExpired("probe",30,output=data)):
            with self.assertRaises(subprocess.TimeoutExpired):
                run_step([],self.out,{},receipt,"native_vulkan",native=True)
        self.assertEqual(receipt["events"],[{"event":"instance"}])
    def test_native_error_keeps_events(self):
        receipt={}
        with patch("run.subprocess.run",return_value=subprocess.CompletedProcess([],2,b'{"event":"queue"}\n',b"failed")):
            with self.assertRaises(RuntimeError):run_step([],self.out,{},receipt,"native_vulkan",native=True)
        self.assertEqual(receipt["events"],[{"event":"queue"}])
    def test_optional_x11_failure_keeps_vulkan_result(self):
        out=self.out/"partial"
        def step(cmd,cwd,env,receipt,stage,**kw):
            if stage=="native_vulkan":
                self.assertNotIn("DISPLAY",env)
                receipt["events"]=vk_receipt("software_ci")
                make_ppm(cwd/"vulkan.ppm")
        with patch("run.run_step",side_effect=step),patch.dict(os.environ,{"DISPLAY":"localhost:10.0"}):
            self.assertEqual(main(["--software-ci","--isolated-display","--out",str(out)]),2)
        report=json.loads((out/"report.json").read_text())
        self.assertEqual(report["status"],"partial")
        self.assertEqual(report["vulkan"]["status"],"complete")
        self.assertEqual(report["window"]["stage"],"display_preflight")
        self.assertTrue(report["vulkan"]["vulkan_triangle_verified"])
        self.assertFalse(report["hardware_verified"])

if __name__=="__main__":
    unittest.main()
