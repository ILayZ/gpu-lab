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

if __name__=="__main__":
    unittest.main()
