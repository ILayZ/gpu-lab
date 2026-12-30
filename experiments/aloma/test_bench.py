import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from experiments.aloma.bench import *
from experiments.gpulab.model import Experiment

class Geometry(unittest.TestCase):
    def test_jacobian_finite_difference(self):
        pair=list(pairs())[1]
        a=np.array([[60.,80.],[120.,110.]])
        J=jacobian(pair.H,a);base,_=project(pair.H,a)
        eps=1e-4
        fd=np.stack([(project(pair.H,a+eps*np.eye(2)[k])[0]-base)/eps for k in range(2)],axis=-1)
        np.testing.assert_allclose(J,fd,rtol=1e-5,atol=1e-6)

    def test_perfect_affine_and_empty(self):
        pair=list(pairs())[0]
        a=np.array([[65.,80.],[120.,110.]])
        b,_=project(pair.H,a);A=jacobian(pair.H,a)
        report=metrics(pair,(a,b,A),512)
        self.assertEqual(report["mAA_discrete"],1.)
        self.assertEqual(report["affine_count"],2)
        np.testing.assert_allclose(report["affine_frob_x100"],0,atol=1e-10)
        np.testing.assert_allclose(report["affine_rotation_deg"],0,atol=1e-10)
        empty=metrics(pair,(np.empty((0,2)),np.empty((0,2)),None),512)
        self.assertEqual(empty["mAA_discrete"],0.)
        self.assertIsNone(empty["visible_transfer_p50_px"])

    def test_occluded_or_outside_not_inlier(self):
        pair=list(pairs())[3]
        b=np.array([[110.,80.],[300.,300.]])
        a,_=project(np.linalg.inv(pair.H),b)
        err,visible=point_errors(pair,a,b)
        self.assertFalse(visible.any())
        self.assertTrue(np.isinf(err).all())

    def test_predicted_occlusion_boundary(self):
        pair=list(pairs())[3]
        # True target just outside the occluder, prediction just inside.
        b=np.array([[77.,80.]])
        a,_=project(np.linalg.inv(pair.H),b)
        err,visible=point_errors(pair,a,np.array([[78.,80.]]))
        self.assertFalse(visible[0])
        self.assertTrue(np.isinf(err[0]))
        # Same closed pixel-center bounds for source, GT and prediction.
        identity=list(pairs())[2]
        err,visible=point_errors(identity,np.array([[223.,100.]]),np.array([[223.1,100.]]))
        self.assertFalse(visible[0])

    def test_common_valid_anchors(self):
        pair=list(pairs())[0]
        a=np.array([[65.,80.],[120.,110.]])
        b,_=project(pair.H,a);A=jacobian(pair.H,a)
        broken=A.copy();broken[1]=0
        i,j=common_indices(pair,(a,b,A),(a,b,broken))
        self.assertEqual(i.tolist(),[0]);self.assertEqual(j.tolist(),[0])

    def test_deterministic_images_and_sift(self):
        a,b=list(pairs()),list(pairs())
        self.assertEqual(len(a),4)
        for x,y in zip(a,b):
            np.testing.assert_array_equal(x.a,y.a);np.testing.assert_array_equal(x.b,y.b)
            np.testing.assert_array_equal(x.H,y.H)
        sift=Sift(512)
        match=sift.match(sift.extract(a[0].a),sift.extract(a[0].b))
        self.assertGreater(metrics(a[0],match,512)["inliers_3px"],0)

    def test_manifest(self):
        exp=Experiment.load(Path(__file__).parents[1]/"gpulab/manifests/aloma.json")
        self.assertEqual(exp.name,"aloma-diagnostic")
        self.assertLessEqual(exp.maximum,300000)
        for f in exp.files:self.assertTrue((Path(__file__).parent/f).is_file())

    def test_weights_digest(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"w";p.write_bytes(b"synthetic")
            with self.assertRaises(RuntimeError):verified_hash(p,"0"*64)

def fixture_report():
    """Invented receipt for controller integration, not measured evidence."""
    from experiments.aloma.validate import PAIRS,PINS
    case={"matches":1,"visible_matches":1,"inliers_3px":1,"affine_count":0,
          "coverage":1/512,"inlier_coverage":1/512,"mAA_discrete":1.,"accuracy_thresholds":[1.]*4,
          "visible_transfer_p50_px":0.,"visible_transfer_p95_px":0.,
          "affine_frob_x100":[],"affine_rotation_deg":[]}
    methods={}
    for kind in ("sift","loma","aloma"):
        ac=0 if kind=="loma" else 1
        row={**case,"affine_count":ac,"affine_frob_x100":[0.]*ac,"affine_rotation_deg":[0.]*ac}
        methods[kind]={"pairs":[{**row,"pair":p} for p in sorted(PAIRS)],
            "mAA_discrete_macro":1.,"coverage_macro":1/512,"inlier_coverage_macro":1/512,
            "affine_count":4*ac,"median_affine_frob_x100":0. if ac else None,"median_rotation_deg":0. if ac else None,
            "end_to_end_ms":{"p50":10.,"p95":12.,"n":12},"matching_only_ms":{"p50":1.,"p95":2.,"n":12},
            "peak_cuda_allocated_bytes":100 if kind!="sift" else None,
            "peak_cuda_reserved_bytes":200 if kind!="sift" else None}
    return {"schema":1,"scope":"synthetic-planar-diagnostic-not-paper-reproduction",
            "device":"cuda","size":224,"keypoints":512,"pairs":4,"repeats":3,
            "thresholds_canonical_px":[1.,3.,5.,10.],
            "upstream_sha":"ecc947d44ddc9d50387e887bbedc743d65ffac00",
            "checkpoint_sha256":PINS,"seed":20261230,"cpu_threads":4,"quality_repeat":0,
            "torch":"2.11.0+cu128","torchvision":"0.26.0+cu128","peak_process_rss_kib":1000,
            "gpu":"NVIDIA GeForce RTX 4090","methods":methods,
            "common_affine":[{"pair":p,"common_anchors":1,"aloma":{"n":1,"frob_x100":[0.],"rotation_deg":[0.]},
                             "sift":{"n":1,"frob_x100":[0.],"rotation_deg":[0.]}} for p in sorted(PAIRS)]}


class Integration(unittest.TestCase):
    def test_report_and_bad_fixture(self):
        from experiments.aloma.validate import validate
        r=fixture_report()
        self.assertTrue(validate(json.dumps(r),"cuda"))
        r["methods"]["aloma"]["end_to_end_ms"]["n"]=1
        with self.assertRaises(AssertionError):validate(json.dumps(r),"cuda")

    def test_contradictory_finite_report(self):
        from experiments.aloma.validate import validate
        r=fixture_report()
        r["methods"]["aloma"]["mAA_discrete_macro"]=.4
        with self.assertRaises(AssertionError):validate(json.dumps(r),"cuda")
        r=fixture_report()
        r["methods"]["aloma"]["pairs"][0]["inliers_3px"]=0
        with self.assertRaises(AssertionError):validate(json.dumps(r),"cuda")
        r=fixture_report()
        r["methods"]["aloma"]["median_affine_frob_x100"]=.5
        with self.assertRaises(AssertionError):validate(json.dumps(r),"cuda")

    def test_second_workload_through_common_controller(self):
        from experiments.gpulab.model import Ledger
        from experiments.gpulab.lium import Lium
        from experiments.gpulab.controller import execute
        from experiments.gpulab.cleanup import durable_ack
        from experiments.gpulab.test_controller import Fake,KEY,NOW
        from experiments.aloma.validate import validate_reports
        exp=Experiment.load(Path(__file__).parents[1]/"gpulab/manifests/aloma.json")
        with tempfile.TemporaryDirectory() as d:
            ledger=Ledger(Path(d)/"mock.sqlite")
            try:
                fake=Fake(exp,ledger)
                provider=Lium(fake,lambda *a:True)
                for run,bad in ((1,False),(2,True)):
                    fake.run_id=run
                    r=fixture_report()
                    if bad:r["device"]="cpu"
                    raw=json.dumps(r).encode()
                    def workload(endpoint,manifest,deadline,snapshot):
                        self.assertEqual(manifest.name,"aloma-diagnostic")
                        return 0,{"aloma-report.json":raw},True,True
                    def persist(receipt,files):
                        fake.events.append("preserve")
                        return durable_ack(receipt,files)
                    out=execute(exp,ledger=ledger,provider=provider,run=run,
                                sha="a"*40,ownership_key=KEY,pubkey="synthetic",owner_approved=True,
                                workload=workload,capture=lambda *a:({},False,False),
                                preserve=persist,validate_reports=validate_reports,now=lambda:NOW,sleep=lambda _:None)
                    self.assertEqual(out["state"],"closed")
                    self.assertEqual(out["workload_success"],not bad)
                self.assertEqual(fake.events,["preserve","delete","preserve","delete"])
            finally:ledger.db.close()

if __name__=="__main__":
    unittest.main()
