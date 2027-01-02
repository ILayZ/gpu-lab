import datetime as dt,hashlib,io,json,os,tempfile,threading,time,unittest
from unittest.mock import patch
import cache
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
    def parallel(self,data,change=lambda p:None,streams=4,deadline=None,progress=None):
        o=obj(data)
        with tempfile.TemporaryDirectory() as src,tempfile.TemporaryDirectory() as dst,patch.multiple(cache,BLOCK=1000,CHUNK=64):
            p=Path(src)/o.path;p.parent.mkdir(parents=True);p.write_bytes(data);change(p)
            progress={"bytes":0,"blocks":[]} if progress is None else progress
            try:row=cache.copy_parallel(o,src,dst,deadline or end(),streams,progress)
            except Exception:
                self.assertEqual(list(Path(dst).iterdir()),[]);raise
            self.assertEqual([x.name for x in Path(dst).iterdir()],[o.name]);self.assertEqual((Path(dst)/o.name).read_bytes(),data)
            self.assertEqual((row["bytes"],row["sha256"],progress["bytes"]),(len(data),o.digest,len(data)));return progress
    def test_parallel_copy_is_exact(self):
        for size in (1,999,1000,1001,7777):
            for streams in (1,4,8):
                with self.subTest(size=size,streams=streams):
                    blocks=self.parallel(os.urandom(size),streams=streams)["blocks"]
                    self.assertEqual(sorted(b["block"] for b in blocks),list(range((size+999)//1000)))
    def test_parallel_copy_refuses_damage(self):
        data=os.urandom(5000)
        def flip(p):b=bytearray(data);b[4321]^=1;p.write_bytes(b)
        for change in (flip,lambda p:p.write_bytes(data[:-1]),lambda p:p.write_bytes(data+b"x"),lambda p:p.unlink()):
            with self.assertRaises(ValueError):self.parallel(data,change)
        for streams in (0,9,True,"4"):
            with self.subTest(streams=streams),self.assertRaisesRegex(ValueError,"stream count"):self.parallel(data,streams=streams)
    def test_parallel_copy_runs_blocks_at_once_and_in_any_order(self):
        data=os.urandom(4000);real=os.pread;barrier=threading.Barrier(4,timeout=5);seen=set()
        def pread(fd,n,at):
            if at%1000==0:
                barrier.wait()  # all four blocks must be open at the same time
                time.sleep((3000-at)/20000);seen.add(threading.get_ident())
            return real(fd,n,at)
        with patch.object(cache.os,"pread",pread):progress=self.parallel(data)
        self.assertEqual(len(seen),4);self.assertEqual(progress["blocks"][0]["block"],3)
    def test_parallel_copy_hung_or_failing_read(self):
        data=os.urandom(4000);real=os.pread;free=threading.Event();self.addCleanup(free.set)
        def hung(fd,n,at):
            if at==2000:free.wait(20)
            return real(fd,n,at)
        start=time.monotonic()
        with patch.object(cache.os,"pread",hung),self.assertRaisesRegex(ValueError,"deadline"):self.parallel(data,deadline=time.monotonic()+.3)
        self.assertLess(time.monotonic()-start,5)
        def failing(fd,n,at):
            if at==2000:raise OSError("mount gone")
            return real(fd,n,at)
        with patch.object(cache.os,"pread",failing),self.assertRaisesRegex(OSError,"mount gone"):self.parallel(data)
    def test_parallel_copy_writes_nothing_after_it_gave_up(self):
        data=os.urandom(4000);real=os.pread,os.pwrite;free=threading.Event();back=threading.Event();late=[];self.addCleanup(free.set)
        def pread(fd,n,at):
            if at!=2000:return real[0](fd,n,at)
            b=real[0](fd,n,at);free.wait(20);back.set();return b
        def pwrite(fd,b,at):
            if at>=2000 and at<3000:late.append(at)
            return real[1](fd,b,at)
        with patch.object(cache.os,"pread",pread),patch.object(cache.os,"pwrite",pwrite):
            with self.assertRaisesRegex(ValueError,"deadline"):self.parallel(data,deadline=time.monotonic()+.3)
            free.set();self.assertTrue(back.wait(5));time.sleep(.1)
        self.assertEqual(late,[])
        with patch.object(cache.os,"pwrite",lambda *a:0),self.assertRaisesRegex(ValueError,"no progress"):self.parallel(data)
    def test_traversal_and_budget(self):
        with self.assertRaises(ValueError):Object("example/model","a"*40,"../file.gguf",1,"b"*64)
        with self.assertRaises(ValueError):read_plan({"model_repo":"x/y","model_revision":"a"*40,"weights":{"a.gguf":[33_000_000_001,"b"*64]}})
if __name__=="__main__":unittest.main()
