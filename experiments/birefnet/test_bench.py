import unittest, hashlib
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
if __name__=="__main__":unittest.main()
