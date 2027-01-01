import contextlib, hashlib, io, json, os, sys, tempfile, unittest, unittest.mock, urllib.error
from pathlib import Path
from unittest.mock import patch
import cache, fill, stage_lium as s
from test_stage_lium import READ, UP, VID, record

BLOBS={"a.gguf":b"a"*10,"b.gguf":bytes(range(256))*12000}  # the second is longer than two edges
PINS={"model_repo":"example/model","model_revision":"a"*40,"weights":{n:[len(b),hashlib.sha256(b).hexdigest()] for n,b in BLOBS.items()}}
ROWS=cache.read_plan(PINS)

class Flaky(io.BytesIO):
    """Gives `limit` bytes, then the connection breaks."""
    def __init__(self,b,limit):super().__init__(b);self.left=limit
    def read(self,n=-1):
        if self.left<=0:raise ConnectionResetError
        b=super().read(min(n,self.left));self.left-=len(b);return b

class FillTests(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory();self.addCleanup(d.cleanup);self.root=Path(d.name);self.events=[]
        x=patch.object(fill.time,"sleep");x.start();self.addCleanup(x.stop)
    def run_fill(self,opener=lambda o,start:io.BytesIO(BLOBS[o.name][start:]),left=3600):
        if not (self.root/"models").exists() and not (self.root/"fill-probe").exists():fill.write_marker(self.root)
        return fill.fill(cache,PINS,self.root,fill.time.monotonic()+left,lambda stage,**f:self.events.append((stage,f)),opener)
    def manifest(self):return self.root/f"models/example/model/{'a'*40}/manifest.json"
    def test_filled_volume_is_what_the_qwen4_pod_reads(self):
        r=self.run_fill();out=self.root/"local";out.mkdir()
        self.assertEqual([x["name"] for x in cache.stage_local(PINS,self.root,out,fill.time.monotonic()+60)],["a.gguf","b.gguf"])
        self.assertEqual(r["manifest_sha256"],hashlib.sha256(self.manifest().read_bytes()).hexdigest())
        (self.root/"fill-report.json").write_text(json.dumps(r));self.assertEqual(fill.validate(self.root,cache,PINS),r)
    def test_broken_connections_resume_where_they_stopped(self):
        starts=[]
        def opener(o,start):
            starts.append((o.name,start))
            return Flaky(BLOBS[o.name][start:],1_000_000) if o.name=="b.gguf" else io.BytesIO(BLOBS[o.name][start:])
        self.run_fill(opener);self.assertEqual([x for n,x in starts if n=="b.gguf"],[0,1_000_000,2_000_000,3_000_000])
    def test_any_failure_leaves_no_manifest(self):
        def status(code):
            def opener(o,start):raise urllib.error.HTTPError("u",code,"",{},None)
            return opener
        down=lambda o,start:(_ for _ in ()).throw(urllib.error.URLError("x"))
        for name,args,text in [("wrong bytes",{"opener":lambda o,start:io.BytesIO(b"z"*o.size)},"pinned SHA-256"),("refused",{"opener":status(404)},"HTTP 404"),("server errors",{"opener":status(503)},"keeps failing"),("no network",{"opener":down},"keeps failing"),("late",{"left":1},"time is over")]:
            with self.subTest(name=name),self.assertRaisesRegex(fill.Stop,text):self.run_fill(**args)
            self.assertFalse(self.manifest().exists());__import__("shutil").rmtree(self.root/"models")
        (self.root/"models").mkdir()
        with self.assertRaisesRegex(fill.Stop,"not new"):self.run_fill()
    def test_nothing_is_downloaded_without_the_marker_of_phase_1(self):
        opener=unittest.mock.Mock()
        def run():return fill.fill(cache,PINS,self.root,fill.time.monotonic()+3600,lambda *a,**k:None,opener)
        with self.assertRaisesRegex(fill.Stop,"phase 1 is missing"):run()
        for name,patcher,text in [("other bytes",patch.object(Path,"read_bytes",return_value=b"x"),"differs"),("cannot delete",patch.object(Path,"unlink",side_effect=OSError),"stays"),("still listed",patch.object(fill.os,"listdir",return_value=["fill-probe"]),"still on the volume")]:
            __import__("shutil").rmtree(self.root/"fill-probe",ignore_errors=True);fill.write_marker(self.root)
            with self.subTest(name=name),patcher,self.assertRaisesRegex(fill.Stop,text):run()
        opener.assert_not_called()
    def test_marker_needs_a_new_volume_that_stores_it(self):
        with patch.object(fill.os,"fsync",side_effect=OSError),self.assertRaisesRegex(fill.Stop,"small write to the volume failed: OSError"):fill.write_marker(self.root)
        with self.assertRaisesRegex(fill.Stop,"not new"):fill.write_marker(self.root)
        __import__("shutil").rmtree(self.root/"fill-probe")
        with patch.object(Path,"read_bytes",return_value=b"x"),self.assertRaisesRegex(fill.Stop,"differs"):fill.write_marker(self.root)
        self.assertEqual(len(fill.MARK),512)
    def test_marker_mode_never_downloads(self):
        out=self.root/"out";vol=self.root/"vol";vol.mkdir()
        with patch.object(fill,"RESULTS",out),patch.object(fill,"VOLUME",vol),patch.object(fill.os.path,"ismount",return_value=True),patch.object(fill.urllib.request,"urlopen") as op,contextlib.redirect_stdout(io.StringIO()):self.assertEqual(fill.main("marker",60),0)
        op.assert_not_called();self.assertEqual((vol/fill.MARKER).read_bytes(),fill.MARK);self.assertEqual(json.loads((out/"fill-report.json").read_text()),{"state":"marker_written"})
    def test_slow_pod_stops_after_the_warm_up(self):
        now=[0.0]
        with patch.object(fill.time,"monotonic",side_effect=lambda:now[0]):
            p=fill.Progress(33_000_000_000,3000,lambda *a,**k:self.events.append(k))
            with self.assertRaisesRegex(fill.Stop,"too slow"):
                for _ in range(20):now[0]+=10;p.add(50_000_000)  # 5 MB/s
            self.assertLessEqual(now[0],110)
            p=fill.Progress(33_000_000_000,now[0]+3000,lambda *a,**k:None)
            for _ in range(20):now[0]+=10;p.add(200_000_000)  # 20 MB/s is enough
    def test_only_the_exact_range_from_hugging_face_is_read(self):
        class R(io.BytesIO):
            status=206;headers={"Content-Range":f"bytes 4-9/10"}
            def geturl(self):return "https://cdn.hf.co/x"
        for name,change in [("ok",{}),("whole file",{"status":200}),("other range",{"headers":{"Content-Range":"bytes 0-9/10"}}),("other host",{"geturl":lambda:"https://hf.co.evil.example/x"}),("plain http",{"geturl":lambda:"http://hf.co/x"})]:
            r=R(b"aaaaaa")
            for k,v in change.items():setattr(r,k,v)
            with self.subTest(name=name),patch.object(fill.urllib.request,"urlopen",return_value=r) as op:
                if name=="ok":fill.open_range(ROWS[0],4);self.assertEqual(op.call_args.args[0].get_header("Range"),"bytes=4-9")
                else:
                    with self.assertRaisesRegex(fill.Stop,"wrong download range"):fill.open_range(ROWS[0],4)
    def test_missing_mount_fails_before_any_download(self):
        with patch.object(fill,"RESULTS",self.root),patch.object(fill,"VOLUME",self.root),patch.object(fill.urllib.request,"urlopen") as op,contextlib.redirect_stdout(io.StringIO()):self.assertEqual(fill.main("fill",600),1)
        op.assert_not_called();self.assertEqual(json.loads((self.root/"fill-report.json").read_text()),{"state":"failed","error":"volume is not mounted"})

class SealTests(unittest.TestCase):
    """create_for_pod(), a pod's report, then seal()."""
    def setUp(self):
        d=tempfile.TemporaryDirectory();self.addCleanup(d.cleanup);self.dir=Path(d.name);(self.dir/"results").mkdir();(self.dir/"pins.json").write_text(json.dumps(PINS))
        plan=cache.manifest(ROWS);body=json.dumps(plan,sort_keys=True,separators=(",",":")).encode();self.row=record();self.pods=[];self.files=None
        for name,value in (("RECEIPT",self.dir/"r.json"),("FILLED",self.dir/"results"),("PINS",self.dir/"pins.json"),("scoped_pins",lambda:(ROWS,plan)),("verify_tariff",lambda:.000014),("api",self.api)):
            x=patch.object(s,name,value);x.start();self.addCleanup(x.stop)
        x=patch.object(s.time,"sleep");x.start();self.addCleanup(x.stop)
        self.report={"state":"filled","objects":[{"path":o.path,"bytes":o.size,"sha256":o.digest,"seconds":1.0} for o in ROWS],"manifest_path":f"models/example/model/{'a'*40}/manifest.json","manifest_sha256":hashlib.sha256(body).hexdigest(),"total_bytes":plan["total_bytes"]+len(body)}
        self.sizes={o.path:o.size for o in ROWS}|{self.report["manifest_path"]:len(body)};self.pod={"workload":"cachefill","pod_name":"cache-fill-123","state":"finished","cleanup":"verified_absent"};self.made=False
    def api(self,key,path,method="GET",body=None,until=None):
        if path=="/volumes" and method=="POST":self.made=True;return self.row
        if path=="/volumes":return [self.row] if self.made and self.row else []
        if path=="/pods":return self.pods
        if "/files?" in path:
            self.assertIs(key,READ)
            if self.files==(404,):raise s.HTTPFailure(404,"volume API GET /volumes/{id}/files","volume_not_found")
            return {"files":[{"name":n,"size":b} for n,b in self.files.items()]}
        raise AssertionError((method,path))
    def sealed(self):
        (self.dir/"results/controller.json").write_text(json.dumps(self.pod));(self.dir/"results/fill-report.json").write_text(json.dumps(self.report));return s.seal(READ,"123")
    def test_ready_needs_the_exact_listing(self):
        self.files=self.sizes;made=s.create_for_pod(UP,READ,"123");self.assertEqual((made["state"],made["fill"],made["max_total_usd"]),("uploading","pod",.28))
        r=self.sealed();self.assertEqual((r["state"],r["filled_by"],r["total_bytes"]),("ready","pod",self.report["total_bytes"]));self.assertEqual(json.loads((self.dir/"r.json").read_text()),r)
    def test_anything_else_is_a_failed_receipt(self):
        def late(k,v):return lambda:setattr(self,k,v)
        cases=[("pod not removed",lambda:self.pod.update(cleanup="unknown")),("pod failed",lambda:self.pod.update(state="partial_or_failure")),("other run",lambda:self.pod.update(pod_name="cache-fill-9")),("other bytes",lambda:self.report["objects"][0].update(sha256="0"*64)),("fewer files",lambda:self.report["objects"].pop()),("failed fill",lambda:self.report.update(state="failed")),
               ("volume gone",late("row",None)),("still attached",late("pods",[{"id":"p","volume":{"id":VID}}])),("listing answers 404",late("files",(404,))),("one file not listed",lambda:self.files.popitem()),("listed with another size",lambda:setattr(self,"files",{n:1 for n in self.sizes}))]
        for name,change in cases:
            with self.subTest(name=name):
                self.doCleanups();self.setUp();self.files=dict(self.sizes);s.create_for_pod(UP,READ,"123");change()
                with self.assertRaises((ValueError,RuntimeError)):self.sealed()
                rec=json.loads((self.dir/"r.json").read_text());self.assertEqual((rec["state"],rec["failed_in"],rec["volume_id"]),("failed","uploading",VID))
    def test_context_binds_the_sentence_to_the_gpu(self):
        say="fill Qwen4 cache RTX 3060 secure 1h max $0.20 volume 7d max $0.08 total max $0.28"
        env={"GITHUB_REPOSITORY":"ILayZ/gpu-lab","GITHUB_REF":"refs/heads/main","GITHUB_WORKFLOW_REF":"ILayZ/gpu-lab/.github/workflows/model-cache-stage.yml@refs/heads/main","GITHUB_EVENT_NAME":"workflow_dispatch","GITHUB_ACTOR":"ILayZ","GITHUB_TRIGGERING_ACTOR":"ILayZ","GITHUB_RUN_ATTEMPT":"1","GITHUB_RUN_ID":"123","FILL_GPU":"RTX 3060","FILL_TIER":"secure","CONFIRM":say}
        up={"LIUM_API_KEY":"a","LIUM_CACHE_ACCOUNT_READ_KEY":"b"};read={"LIUM_CACHE_ACCOUNT_READ_KEY":"b"};down={"LIUM_CACHE_MANAGE_KEY":"c","LIUM_CACHE_ACCOUNT_READ_KEY":"b"}
        for action,keys in (("create",up),("seal",read),("cleanup-failed",down)):
            with patch.dict(os.environ,env|keys,clear=True):self.assertEqual(s.checked_context(action)[-1],"123")
            for wrong in ({"FILL_GPU":"RTX 4090"},{"FILL_TIER":"spot"},{"CONFIRM":s.CONFIRM_STAGE}):
                with patch.dict(os.environ,env|keys|wrong,clear=True),self.assertRaises(ValueError):s.checked_context(action)
        with patch.dict(os.environ,env|up,clear=True),self.assertRaises(ValueError):s.checked_context("stage")
if __name__=="__main__":unittest.main()
