import unittest, hashlib, json, tempfile, sys, types
from pathlib import Path
from unittest.mock import patch, Mock
import synthetic_bench as bench
import numpy as np
from synthetic_bench import make_case, metrics, norm
class TestSynthetic(unittest.TestCase):
    def test_hashes(self):
        expected=[
            "9f4efc4c1b6cbee967c25f082de9369e9f6c0e6f6fcbe2bfcd087bb079e2d8a4",
            "93d56888640c937b972bb2182f0472c48ebb0edc8a8e5efec039a2851f3f1040",
            "b5c487d46b4ac0af4e4b7495a9bdccebc3b3fc46dca1a62b8f1c568d168dbe3e",
            "94b62a8017865163ddb265c7d2c51cc10dc3e5a465b3c795ba7946a2c0b29f23",
            "217ad77badd5afc811117f50080dfd11b06f45c8d47badc4d34d243ff1ad86ea",
            "01901c186081d55a8d1041d9d86ea8153345f6a78fff7ec1c609a9a7ad319e9e"]
        for i,e in enumerate(expected):
            a,b=make_case(i);self.assertEqual(hashlib.sha256(a.tobytes()+b.tobytes()).hexdigest(),e)
    def test_perfect(self):
        _,g=make_case(0);self.assertEqual(metrics(g.astype(np.float32),g),{"iou":1.,"mae":0.,"boundary_f1_2px":1.})
    def test_empty(self):
        _,g=make_case(0);m=metrics(np.zeros(g.shape,np.float32),g);self.assertEqual(m["iou"],0.);self.assertEqual(m["boundary_f1_2px"],0.)
    def test_reject_invalid(self):
        g=np.ones((5,5),bool)
        for a in [np.ones((2,2)),np.full((5,5),np.nan),np.full((5,5),1.1)]:
            with self.assertRaises(ValueError):metrics(a,g)
    def test_preprocessing(self):
        a,_=make_case(0)
        for k in ["v2-lite","v1","isnet"]:
            x=norm(a,k);self.assertEqual(x.shape,(1,3,1024,1024));self.assertEqual(x.dtype,np.float32)
    def test_failed_placement_preserves_timing_receipt(self):
        engine={"cpu_heavy_ops":["MatMul"]}
        def finish():raise RuntimeError("CPU heavy fallback")
        with tempfile.TemporaryDirectory() as t, patch.object(bench,"load",return_value=(lambda a:np.zeros((1024,1024),np.float32),engine,finish)):
            p=Path(t)/"failed.json"
            with self.assertRaisesRegex(RuntimeError,"CPU heavy fallback"):bench.run("v2-lite","cuda",1,1,1,1,p)
            r=json.loads(p.read_text())
            self.assertEqual(r["status"],"failed");self.assertEqual(r["failure"]["stage"],"placement_validation")
            self.assertEqual(len(r["rows"]),1);self.assertEqual(r["engine"]["cpu_heavy_ops"],["MatMul"])
            self.assertGreater(r["p50_s"],0)
    def test_ort_profile_is_separate_from_timing(self):
        sessions=[]
        with tempfile.TemporaryDirectory() as t:
            profile=Path(t)/"profile.json"
            profile.write_text(json.dumps([{"cat":"Node","name":"conv_kernel_time","args":{"provider":"CUDAExecutionProvider","op_name":"Conv"}}]))
            class Session:
                def __init__(self,path,sess_options,providers):
                    self.profile=sess_options.enable_profiling;self.calls=0;sessions.append(self)
                def disable_fallback(self):pass
                def get_providers(self):return ["CUDAExecutionProvider","CPUExecutionProvider"]
                def get_inputs(self):return [types.SimpleNamespace(name="input")]
                def run(self,*args):self.calls+=1;return [np.zeros((1,1,1024,1024),np.float32)]
                def end_profiling(self):return str(profile)
            ort=types.SimpleNamespace(SessionOptions=types.SimpleNamespace,InferenceSession=Session,
                __version__="1.26.0",get_available_providers=lambda:["CUDAExecutionProvider"],preload_dlls=Mock())
            torch=types.SimpleNamespace(cuda=types.SimpleNamespace(is_available=lambda:True))
            with patch.dict(sys.modules,{"onnxruntime":ort,"torch":torch}),patch.object(bench,"sha",return_value=bench.WEIGHTS["v2-lite"][1]):
                p=Path(t)/"ok.json";bench.run("v2-lite","cuda",1,1,2,2,p)
            r=json.loads(p.read_text())
            self.assertEqual([(x.profile,x.calls) for x in sessions],[(False,4),(True,1)])
            self.assertFalse(r["engine"]["timing_profiling_enabled"]);self.assertEqual(r["engine"]["profile_forwards"],1)
            self.assertEqual(r["status"],"passed");self.assertFalse(profile.exists())
    def test_load_failure_receipt(self):
        with tempfile.TemporaryDirectory() as t, patch.object(bench,"load",side_effect=RuntimeError("bad weight")):
            p=Path(t)/"failed.json"
            with self.assertRaisesRegex(RuntimeError,"bad weight"):bench.run("v1","cuda",1,1,1,1,p)
            r=json.loads(p.read_text())
            self.assertEqual(r["failure"]["stage"],"load");self.assertEqual(r["rows"],[])
if __name__=="__main__":unittest.main()
