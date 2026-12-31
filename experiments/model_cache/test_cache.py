import datetime as dt,hashlib,io,json,tempfile,time,unittest
from pathlib import Path
from cache import Object,manifest,stage_local,copy_verified,verified_upload,upload_plan,read_plan
D=b"abcdefghijk"
def obj(data=D):
    return Object("example/model","a"*40,"file.gguf",len(data),hashlib.sha256(data).hexdigest())
def response(o,part=4):
    return {"path":o.path,"part_size_bytes":part,"part_urls":[f"https://storage.example/part{i}" for i in range((o.size+part-1)//part)],"complete_url":"https://storage.example/complete" if o.size>part else None,"expires_at":(dt.datetime.now(dt.timezone.utc)+dt.timedelta(hours=1)).isoformat()}
def end():return time.monotonic()+10
class CacheTest(unittest.TestCase):
    def test_multipart(self):
        o=obj();calls=[];done=[]
        r=verified_upload(o,io.BytesIO(D),response(o),put=lambda u,b:(calls.append(b) or '"'+("0"*32)+'"'),complete=lambda u,x:done.append(x),deadline=end())
        self.assertEqual(b"".join(calls),D);self.assertEqual(len(done),1);self.assertIn(b"<PartNumber>3</PartNumber>",done[0]);self.assertEqual(r["sha256"],o.digest)
    def test_single_invalid_does_not_send(self):
        called=[]
        with self.assertRaises(ValueError):verified_upload(obj(),io.BytesIO(b"x"*len(D)),response(obj(),64),put=lambda u,b:called.append(b),complete=lambda u,x:None,deadline=end())
        self.assertFalse(called)
    def test_bad_multipart_never_completes(self):
        for d in (D[:-1],D+b"Z",b"x"*len(D)):
            done=[]
            with self.assertRaises(ValueError):verified_upload(obj(),io.BytesIO(d),response(obj()),put=lambda u,b:'"'+("0"*32)+'"',complete=lambda u,x:done.append(x),deadline=end())
            self.assertFalse(done)
    def test_invalid_provider_plan(self):
        for change in ({"path":"other"},{"part_size_bytes":0},{"part_urls":["http://bad"]},{"complete_url":None},{"part_urls":["https://x/1"]*3},{"expires_at":"2000-01-01T00:00:00Z"}):
            with self.assertRaises(ValueError):upload_plan(obj(),response(obj())|change)
    def test_local_copy_and_hash(self):
        o=obj()
        with tempfile.TemporaryDirectory() as src,tempfile.TemporaryDirectory() as dst:
            p=Path(src)/o.path;p.parent.mkdir(parents=True);p.write_bytes(D)
            result=copy_verified(o,src,dst,end())
            self.assertEqual((Path(dst)/o.name).read_bytes(),D);self.assertEqual(result["bytes"],len(D))
    def test_local_wrong_hash_and_missing(self):
        with tempfile.TemporaryDirectory() as src,tempfile.TemporaryDirectory() as dst:
            o=obj();p=Path(src)/o.path;p.parent.mkdir(parents=True)
            with self.assertRaises(ValueError):copy_verified(o,src,dst,end())
            p.write_bytes(b"x"*len(D))
            with self.assertRaises(ValueError):copy_verified(o,src,dst,end())
            self.assertEqual(list(Path(dst).iterdir()),[])
    def test_committed_manifest(self):
        o=obj();pins={"model_repo":o.repo,"model_revision":o.revision,"weights":{o.name:[o.size,o.digest]}}
        with tempfile.TemporaryDirectory() as src,tempfile.TemporaryDirectory() as dst:
            p=Path(src)/o.path;p.parent.mkdir(parents=True);p.write_bytes(D)
            with self.assertRaises(ValueError):stage_local(pins,src,dst,end())
            m=Path(src)/f"models/{o.repo}/{o.revision}/manifest.json";m.write_text(json.dumps(manifest([o])))
            self.assertEqual(len(stage_local(pins,src,dst,end())),1)
    def test_traversal_and_budget(self):
        with self.assertRaises(ValueError):Object("example/model","a"*40,"../file.gguf",1,"b"*64)
        with self.assertRaises(ValueError):read_plan({"model_repo":"x/y","model_revision":"a"*40,"weights":{"a.gguf":[33_000_000_001,"b"*64]}})
if __name__=="__main__":unittest.main()
