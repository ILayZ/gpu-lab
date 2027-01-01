import contextlib, datetime as dt, hashlib, io, json, os, tempfile, unittest, time, urllib.error, urllib.parse
from cache import Object,manifest
from pathlib import Path
from unittest.mock import patch
import stage_lium as s
VID="12345678-1234-4234-8234-123456789abc"
def record(run="123",created=None):
    created=created or s.now().isoformat()
    return {"id":VID,"name":s.VOLUME_NAME,"description":f"GPU Lab Qwen4 cache pilot run {run} expires after 7 days","created_at":created,"pod":None}
UP,READ,MANAGE=(s.Key(r,r+"-secret") for r in ("upload","read","manage"))
def proof(**changes):
    """The receipt of a finished staging run, as purge downloads it."""
    created=(s.now()-dt.timedelta(days=8)).isoformat()
    return {"state":"ready","source_run":"123","name":s.VOLUME_NAME,"description":record()["description"],"requested_at":created,"created_at":created,"volume_id":VID}|changes
class StageTests(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory();self.addCleanup(d.cleanup);self.dir=Path(d.name)
        for name,file in (("RECEIPT","r.json"),("CLEANUP_RECEIPT","c.json")):
            x=patch.object(s,name,self.dir/file);x.start();self.addCleanup(x.stop)
    def save(self,rec):(self.dir/"r.json").write_text(json.dumps(rec))
    def cleaned(self):return json.loads((self.dir/"c.json").read_text())
    def env(self):
        return {"GITHUB_REPOSITORY":"ILayZ/gpu-lab","GITHUB_REF":"refs/heads/main","GITHUB_WORKFLOW_REF":"ILayZ/gpu-lab/.github/workflows/model-cache-stage.yml@refs/heads/main","GITHUB_EVENT_NAME":"workflow_dispatch","GITHUB_ACTOR":"ILayZ","GITHUB_TRIGGERING_ACTOR":"ILayZ","GITHUB_RUN_ATTEMPT":"1","GITHUB_RUN_ID":"123","CONFIRM":s.CONFIRM_STAGE,"LIUM_CACHE_UPLOAD_READ_MANAGE_KEY":"a","LIUM_CACHE_ACCOUNT_READ_KEY":"b"}
    def test_owner_gate(self):
        env=self.env()
        with patch.dict(os.environ,env,clear=True):
            up,read,run=s.checked_context("stage")
            self.assertEqual((up.role,up.secret,read.role,read.secret,run),("upload","a","read","b","123"));self.assertNotIn("a",repr(up).replace("upload",""))
        for k,bad in (("GITHUB_REF","refs/heads/dev"),("GITHUB_RUN_ATTEMPT","2"),("CONFIRM","wrong"),("GITHUB_ACTOR","not-owner"),("LIUM_CACHE_ACCOUNT_READ_KEY",""),("LIUM_CACHE_ACCOUNT_READ_KEY","a"),("LIUM_CACHE_UPLOAD_READ_MANAGE_KEY",""),("LIUM_API_KEY","c"),("LIUM_CACHE_MANAGE_KEY","c")):
            with patch.dict(os.environ,env|{k:bad},clear=True),self.assertRaises(ValueError):s.checked_context("stage")
    def test_probe_and_stage_need_their_own_sentence(self):
        for say,allowed in ((s.CONFIRM_STAGE,"stage"),(s.CONFIRM_PROBE,"probe")):
            with patch.dict(os.environ,self.env()|{"CONFIRM":say},clear=True):
                # Deletion has its own key and refuses the one for uploads.
                with self.assertRaises(ValueError):s.checked_context("cleanup-failed")
                with patch.dict(os.environ,{"LIUM_CACHE_UPLOAD_READ_MANAGE_KEY":"","LIUM_CACHE_MANAGE_KEY":"c"}):self.assertEqual([k.role for k in s.checked_context("cleanup-failed")[:2]],["read","manage"])
                for action in ("stage","probe"):
                    if action==allowed:s.checked_context(action)
                    else:
                        with self.assertRaises(ValueError):s.checked_context(action)
        self.assertIn(f"{len(s.PROBE)} bytes",s.CONFIRM_PROBE)
    def test_find_owned_no_prefix_only(self):
        row=record();rec={"description":row["description"],"requested_at":row["created_at"],"volume_id":VID}
        with patch.object(s,"listing",return_value=[row]):self.assertEqual(s.find_owned("key",rec),row)
        for changed in ({"description":"someone else's data"},{"id":"00000000-0000-4000-8000-000000000001"},{"created_at":"2000-01-01T00:00:00Z"}):
            with patch.object(s,"listing",return_value=[row|changed]),self.assertRaises(ValueError):s.find_owned("key",rec)
    def purge(self,rec,rows,pods=()):
        """purge() against fake listings; returns the DELETE calls that were made."""
        self.save(rec);deleted=[]
        def api(key,path,method="GET",body=None,until=None):
            if path=="/pods":self.assertIs(key,READ);return pods if pods is None else list(pods)
            self.assertIs(key,MANAGE);deleted.append((method,path))
        with patch.object(s,"listing",side_effect=rows),patch.object(s,"api",side_effect=api),patch.object(s.time,"sleep"),contextlib.redirect_stderr(io.StringIO()):
            try:s.purge(READ,MANAGE,VID,"123")
            except (ValueError,RuntimeError):pass
        return deleted,self.cleaned()
    def test_purge_deletes_once_only_the_expired_volume_of_the_receipt(self):
        good=proof();row=record(created=good["created_at"]);delete=[("DELETE",f"/volumes/{VID}")]
        deleted,c=self.purge(good,[[row],[row],[],[]]);self.assertEqual((deleted,c["cleanup"]),(delete,"verified_absent"))
        deleted,c=self.purge(good,[[],[],[]]);self.assertEqual((deleted,c["cleanup"]),([],"absent_after_repeated_listings"))
        young=(s.now()-dt.timedelta(days=6)).isoformat()
        for name,rec,volume,pods in [("too early",proof(requested_at=young,created_at=young),record(created=young),()),("failed run",proof(state="failed"),row,()),("other run",proof(source_run="124"),row,()),
                                ("other volume",proof(volume_id=VID[:-1]+"d"),row,()),("other creation time",proof(created_at=s.now().isoformat()),row,()),("other description",good,row|{"description":"mine"},()),
                                ("attached",good,row|{"pod":{"id":"p"}},()),("attached elsewhere",good,row,[{"id":"p","volume":{"id":VID}}]),("unknown pod",good,row,[{"id":"p"}]),("no pod list",good,row,None)]:
            with self.subTest(name=name):
                deleted,c=self.purge(rec,[[volume]]*9,pods);self.assertEqual((deleted,c["cleanup"]),([],"unconfirmed"));self.assertIn("cleanup_error",c)
        (self.dir/"r.json").unlink()
        with patch.object(s,"api") as api,contextlib.redirect_stderr(io.StringIO()),self.assertRaisesRegex(s.ManualDeletion,"no ready staging receipt"):s.purge(READ,MANAGE,VID,"123")
        api.assert_not_called()
    def test_each_credential_can_only_do_its_job(self):
        v=f"/volumes/{VID}"
        requests=[(UP,"/volumes","POST"),(READ,v+"/files?prefix=a/","GET"),(UP,v+"/uploads","POST"),(READ,"/volumes","GET"),(READ,"/pods","GET"),(MANAGE,v,"DELETE")]
        others=[("/executors/a/rent","POST"),("/pods/"+VID,"DELETE"),("/pods","POST"),("/pods","DELETE"),("/pods?x=1","GET"),("/volumes","DELETE"),("/volumes/abc","DELETE"),("/volumes/../../pods","GET"),("/volumes/{id}","DELETE"),(v,"PATCH"),("/keys","GET"),("https://x/volumes","GET")]
        for key in (UP,READ,MANAGE):
            for path,method in {(p,m) for _,p,m in requests}|set(others):
                with self.subTest(role=key.role,request=method+" "+path),patch.object(s,"api_once",return_value=[]) as once:
                    if (key,path,method) in requests:s.api(key,path,method);once.assert_called_once()
                    else:
                        with self.assertRaises(ValueError):s.api(key,path,method)
                        once.assert_not_called()
        with self.assertRaises(ValueError):s.api("plain string","/volumes")
    def test_workflow_gives_each_job_only_its_secrets(self):
        text=(Path(s.__file__).parents[2]/".github/workflows/model-cache-stage.yml").read_text();jobs={}
        for line in text[text.index("\njobs:"):].splitlines():
            if line[:2]=="  " and line[2:3].isalpha():name=line.strip(" :");jobs[name]=""
            elif jobs:jobs[name]+=line+"\n"
        uses={n:sorted({x for x in s.SECRETS if "secrets."+x+" " in body}) for n,body in jobs.items()}
        self.assertEqual(uses,{"free-transport-tests":[],"stage":["LIUM_CACHE_ACCOUNT_READ_KEY","LIUM_CACHE_UPLOAD_READ_MANAGE_KEY"],"fill-quote":["LIUM_API_KEY"],"fill":["LIUM_API_KEY","LIUM_CACHE_ACCOUNT_READ_KEY"],"cleanup":["LIUM_CACHE_ACCOUNT_READ_KEY","LIUM_CACHE_MANAGE_KEY"],"purge":["LIUM_CACHE_ACCOUNT_READ_KEY","LIUM_CACHE_MANAGE_KEY"]})
        for n in ("stage","cleanup","purge"):self.assertIn("environment: lium-cache-management\n",jobs[n])
        self.assertIn("always() && (needs.stage.result != 'skipped' && (needs.stage.result != 'success' || inputs.action == 'probe') && ",jobs["cleanup"])
        for sentence in (s.CONFIRM_STAGE,s.CONFIRM_PROBE):self.assertIn(f"inputs.confirmation == '{sentence}'",jobs["stage"])
        gates=lambda n:next(l for l in jobs[n].splitlines() if l.startswith("    if: "))[8:]
        self.assertIn("github.ref == 'refs/heads/main' && github.actor == github.repository_owner",gates("stage"));self.assertIn(gates("stage")+" || needs.fill.result != 'success' && needs.fill.result != 'skipped' && "+gates("fill")+")",gates("cleanup"))
        for n in ("fill","fill-quote"):self.assertIn("github.ref == 'refs/heads/main' && github.actor == github.repository_owner",gates(n));self.assertIn("environment: lium-lumine2\n",jobs[n])
        # A free quote comes before the volume, and the key that deletes stays out.
        self.assertLess(jobs["fill"].index("--quote-only"),jobs["fill"].index("stage_lium.py create"));self.assertNotIn("secrets.LIUM_API_KEY",jobs["stage"]+jobs["cleanup"]+jobs["purge"])
        self.assertEqual(text.count("concurrency:"),1);self.assertIn("'madrona-grenoble-rental'",text[:text.index("\njobs:")])
    def test_s3_error_body_rejected(self):
        with patch.object(s,"signed_request",return_value=(None,b"<Error><Code>Bad</Code></Error>")),self.assertRaises(ValueError):s.complete("https://x",b"x")
        with patch.object(s,"signed_request",return_value=(None,b"<CompleteMultipartUploadResult/>")):s.complete("https://x",b"x")
    def test_preexisting_no_create(self):
        with patch.object(s,"scoped_pins",return_value=([],{})),patch.object(s,"verify_tariff",return_value=.000014),patch.object(s,"listing",return_value=[record()]),patch.object(s,"api") as api,self.assertRaises(ValueError):s.stage(UP,READ,"123")
        api.assert_not_called()
    def test_unusable_read_key_stops_before_creation(self):
        def api(key,path,method="GET",body=None,until=None):
            if path=="/volumes" and method=="GET":return []
            if path=="/pods":raise s.HTTPFailure(403,"volume API GET /pods")
            raise AssertionError("creation attempted")
        with patch.object(s,"scoped_pins",return_value=([],{})),patch.object(s,"verify_tariff",return_value=.000014),patch.object(s,"api",side_effect=api),self.assertRaises(s.HTTPFailure):s.stage(UP,READ,"123")
        self.assertEqual(json.loads((self.dir/"r.json").read_text())["state"],"checking")
    def test_mock_full_stage_manifest_last(self):
        blob=b"test-public-weight"
        obj=Object("example/model","a"*40,"a.gguf",len(blob),hashlib.sha256(blob).hexdigest())
        m=manifest([obj]);row=record();uploaded=[];api_calls=[]
        def fake_api(key,path,method="GET",body=None,until=None):
            api_calls.append((method,path))
            if path=="/volumes" and method=="POST":return row
            if path=="/pods" and method=="GET":return []
            if "/files?" in path and method=="GET":return {"files":[]}
            if path.endswith("/uploads"):
                return {"path":body["path"],"part_size_bytes":body["size_bytes"],"part_urls":["https://storage.example/item"],"complete_url":None,"expires_at":(s.now()+dt.timedelta(hours=1)).isoformat()}
            raise AssertionError("unexpected provider request")
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"r.json"
            with patch.object(s,"RECEIPT",p),patch.object(s,"scoped_pins",return_value=([obj],m)),patch.object(s,"verify_tariff",return_value=.000014),patch.object(s,"listing",return_value=[]),patch.object(s,"find_owned",return_value=row),patch.object(s,"api",side_effect=fake_api),patch.object(s,"wait_listed"),patch.object(s,"check_file"),patch.object(s,"RangeReader",return_value=io.BytesIO(blob)),patch.object(s,"put",side_effect=lambda u,b:uploaded.append(b) or '"'+("0"*32)+'"'):
                r=s.stage(UP,READ,"123")
            self.assertEqual(r["state"],"ready");self.assertEqual(uploaded[:2],[s.PROBE,blob]);self.assertEqual(json.loads(uploaded[-1]),m)
            self.assertEqual(sum(p=="/volumes" and k=="POST" for k,p in api_calls),1)
            self.assertEqual(json.loads(p.read_text())["volume_id"],VID)
    def refused(self,message,rows):
        """cleanup_failed() must stop before any DELETE and record why."""
        with patch.object(s,"listing",side_effect=rows),patch.object(s,"api",return_value=[]) as api,patch.object(s.time,"sleep"),contextlib.redirect_stderr(io.StringIO()) as err,self.assertRaises((s.ManualDeletion,ValueError)):s.cleanup_failed(READ,MANAGE,"123")
        self.assertNotIn("DELETE",str(api.call_args_list));c=self.cleaned();self.assertEqual(c["cleanup"],"unconfirmed");self.assertIn(message,c["cleanup_error"]);self.assertIn("owner must check",err.getvalue())
    def test_lost_receipt_never_means_nothing_was_created(self):
        # Cancelled stage or lost job output: empty listing first, the volume appears later.
        self.refused("no staging receipt arrived",[[],[record()]])
        for rec,message in [(proof(source_run="9"),"something else"),([],"something else"),(proof(state="requesting",volume_id=None),"no volume ID")]:
            self.save(rec);self.refused(message,[[record()]]*9)
        (self.dir/"r.json").write_text("{");self.refused("unreadable",[[record()]]*9)
        # Killed right after the POST: the receipt on disk already says "requesting".
        self.save({k:v for k,v in proof(state="requesting").items() if k not in ("volume_id","created_at")});self.refused("no volume ID",[[]]*9)
    def test_only_a_receipt_from_before_the_request_proves_no_creation(self):
        self.save({"name":s.VOLUME_NAME,"description":record()["description"],"source_run":"123","state":"checking","requested_at":None,"volume_id":None,"created_at":None})
        with patch.object(s,"listing") as listing:self.assertEqual(s.cleanup_failed(READ,MANAGE,"123")["cleanup"],"nothing_created")
        listing.assert_not_called()
    def test_deletion_needs_the_exact_creation_time(self):
        good=proof(state="failed");row=record(created=good["created_at"]);other=(s.parse_time(good["created_at"])+dt.timedelta(seconds=1)).isoformat()
        for bad in (None,"","yesterday",5):
            with self.subTest(bad=bad):self.save(good|{"created_at":bad});self.refused("no valid creation time",[[row]]*9)
        self.save({k:v for k,v in good.items() if k!="created_at"});self.refused("no valid creation time",[[row]]*9)
        self.save(good|{"created_at":other});self.refused("creation time differs",[[row]]*9)
    def test_creation_time_is_saved_before_later_checks_can_fail(self):
        # The pod listing fails right after creation; the receipt can still authorize the exact cleanup.
        pods=iter([[]]);created=[]
        def api(key,path,method="GET",body=None,until=None):
            if path=="/volumes" and method=="POST":created.append(record());return created[0]
            if path=="/volumes":return list(created)
            if path=="/pods":return next(pods,None)
            raise AssertionError(path)
        with patch.object(s,"scoped_pins",return_value=([],{})),patch.object(s,"verify_tariff",return_value=.000014),patch.object(s,"api",side_effect=api),self.assertRaises(ValueError):s.stage(UP,READ,"123")
        rec=json.loads((self.dir/"r.json").read_text());self.assertEqual((rec["state"],rec["volume_id"],rec["created_at"]),("failed",VID,created[0]["created_at"]))
    def test_retry_identical_put_and_no_retry_other_status(self):
        plan={"expires_at":(s.now()+dt.timedelta(hours=1)).isoformat()};deadline=time.monotonic()+60
        with patch.object(s,"put",side_effect=[s.HTTPFailure(503,"part"),s.TransientTransport("reset"),"etag"]) as put,patch.object(s.time,"sleep"):
            self.assertEqual(s.bounded_put(plan,deadline,"https://x",b"same"),"etag")
            self.assertEqual(put.call_count,3)
            self.assertTrue(all(c.args==("https://x",b"same") for c in put.call_args_list))
        with patch.object(s,"put",side_effect=s.HTTPFailure(403,"part")) as put,patch.object(s.time,"sleep"),self.assertRaises(s.HTTPFailure):
            s.bounded_put(plan,deadline,"https://x",b"same")
        self.assertEqual(put.call_count,1)
        with patch.object(s,"put") as put,self.assertRaises(ValueError):
            s.bounded_put({"expires_at":(s.now()-dt.timedelta(seconds=1)).isoformat()},deadline,"https://x",b"same")
        put.assert_not_called()
    def test_range_retries_same_position(self):
        blob=b"test-public-weight";obj=Object("example/model","a"*40,"a.gguf",len(blob),hashlib.sha256(blob).hexdigest())
        reader=s.RangeReader(obj,len(blob),time.monotonic()+60)
        def good():reader.buf=blob;reader.offset=0
        with patch.object(reader,"_fetch_once",side_effect=[s.HTTPFailure(429,"range"),s.TransientTransport("reset"),None]) as attempt,patch.object(s.time,"sleep"):
            # Have the final attempt fill the buffer like a successful HTTP range.
            def implementation():
                if attempt.call_count==1:raise s.HTTPFailure(429,"range")
                if attempt.call_count==2:raise s.TransientTransport("reset")
                good()
            attempt.side_effect=implementation
            self.assertEqual(reader.read(len(blob)),blob)
            self.assertEqual(attempt.call_count,3)
    def test_creation_unconfirmed_not_absent(self):
        self.save(proof(state="failed"))
        with patch.object(s,"listing",return_value=[]) as listing,patch.object(s.time,"sleep"),contextlib.redirect_stderr(io.StringIO()),self.assertRaisesRegex(s.ManualDeletion,"unconfirmed"):
            s.cleanup_failed(READ,MANAGE,"123")
        self.assertEqual(listing.call_count,6);self.assertEqual(self.cleaned()["cleanup"],"unconfirmed")
    def test_poll_delayed_created_volume(self):
        row=record();rec={"description":row["description"],"requested_at":row["created_at"],"volume_id":VID}
        with patch.object(s,"listing",side_effect=[[],[],[row]]) as listing,patch.object(s.time,"sleep"):
            self.assertEqual(s.poll_owned(READ,rec),row);self.assertEqual(listing.call_count,3)
    def test_tariff_before_creation(self):
        with patch.object(s,"scoped_pins",return_value=([],{})),patch.object(s,"verify_tariff",side_effect=ValueError("tariff")),patch.object(s,"api") as api, self.assertRaises(ValueError):
            s.stage(UP,READ,"123")
        api.assert_not_called()
        for rate in (.000014,.00005,None):
            import contextlib
            raw=io.BytesIO(json.dumps({"volume_gb_hour_price_usd":rate}).encode())
            with patch.object(s.API_OPENER,"open",return_value=contextlib.closing(raw)):
                if rate==.000014:self.assertEqual(s.verify_tariff(),rate)
                else:
                    with self.assertRaises(ValueError):s.verify_tariff()
    def test_api_get_retries_but_mutation_never_retries(self):
        for key,path in ((READ,"/volumes"),(READ,f"/volumes/{VID}/files?prefix=x/"),(READ,"/pods")):
            with patch.object(s,"api_once",side_effect=[s.HTTPFailure(502,"GET"),s.TransientTransport("reset"),[]]) as once,patch.object(s.time,"sleep"):
                self.assertEqual(s.api(key,path),[]);self.assertEqual(once.call_count,3)
        for key,path,method in [(UP,"/volumes","POST"),(MANAGE,f"/volumes/{VID}","DELETE"),(UP,f"/volumes/{VID}/uploads","POST")]:
            with patch.object(s,"api_once",side_effect=s.HTTPFailure(502,"mutation")) as once,patch.object(s.time,"sleep"),self.assertRaises(s.HTTPFailure):
                s.api(key,path,method)
            self.assertEqual(once.call_count,1)
        with patch.object(s.API_OPENER,"open",side_effect=urllib.error.URLError("reset")) as op,patch.object(s.time,"sleep"),self.assertRaises(s.TransientTransport):
            s.api(READ,"/volumes")
        self.assertEqual(op.call_count,3)
    def http(self,replies):
        """Answers by method and path at the HTTP level; a tuple is an error."""
        calls=[];self.keys=[]
        def open_(req,timeout):
            path=req.full_url[len(s.BASE):];calls.append((req.method,path.split("?")[0].replace(VID,"ID")));self.keys.append((req.get_header("X-api-key"),)+calls[-1])
            reply=replies(req.method,path)
            if isinstance(reply,tuple):raise urllib.error.HTTPError(req.full_url,reply[0],"",{},io.BytesIO(reply[1]))
            r=io.BytesIO(json.dumps(reply).encode());r.status=200;return r
        return calls,open_
    def run_stage(self,files=None,delete=None,volumes=None,error=s.HTTPFailure,uploads=None,put=None,fails=True,pods=lambda state:[],weights=True):
        """stage() then cleanup_failed() against a fake Lium with a fake clock.

        Like the real one, it answers 404 for a folder without files. files
        replaces the listing answers, uploads and put the answers to the first
        upload request and the presigned PUT.
        """
        # Every weight lives in its own folder, as in the real pins.
        blobs=[b"x"*10,b"y"*20];objs=[Object("example/model","a"*40,f"{n}.gguf",len(b),hashlib.sha256(b).hexdigest()) for n,b in zip("ab",blobs)];source=dict(zip((o.path for o in objs),blobs))
        state={"rows":[],"t":0.0,"stored":{}};self.assertNotEqual(objs[0].path.rsplit("/",1)[0],objs[1].path.rsplit("/",1)[0])
        def replies(method,path):
            if path=="/volumes" and method=="GET":
                if volumes:volumes(state)
                return state["rows"]
            if path=="/volumes":state["rows"]=[record()];return state["rows"][0]
            if path=="/pods":return pods(state)
            if "/files?" in path:
                if files:return files(state["t"],state) if files.__code__.co_argcount>1 else files(state["t"])
                prefix=urllib.parse.parse_qs(path.split("?")[1])["prefix"][0]
                rows=[{"name":n,"size":len(b)} for n,b in state["stored"].items() if n.rsplit("/",1)[0]+"/"==prefix]
                folders=sorted({prefix+n[len(prefix):].split("/")[0]+"/" for n in state["stored"] if n.startswith(prefix) and "/" in n[len(prefix):]})
                return {"files":rows,"folders":folders,"next_cursor":None} if rows or folders else (404,b'{"detail":"SECRET folder does not exist"}')
            if method=="DELETE":
                if delete:return delete
                state["rows"]=[];return {}
            raise AssertionError(path)
        calls,open_=self.http(replies)
        def provider(req,timeout):
            if req.full_url.startswith("https://storage.example/"):
                calls.append(("PUT",req.full_url.split("storage.example/")[1].replace(s.REV,"REV")));self.assertIsNone(req.get_header("X-api-key"))
                if put:
                    if isinstance(put,Exception):raise put
                    r=io.BytesIO(put);r.status=200;r.headers={};return r
                state["stored"][req.full_url.split("storage.example/")[1]]=req.data;r=io.BytesIO(b"");r.status=200;r.headers={"ETag":'"'+"0"*32+'"'};return r
            if req.full_url.endswith("/uploads"):
                body=json.loads(req.data);calls.append(("POST","/volumes/ID/uploads"));self.keys.append((req.get_header("X-api-key"),"POST","/volumes/ID/uploads"))
                if isinstance(uploads,tuple):raise urllib.error.HTTPError(req.full_url,uploads[0],"",{},io.BytesIO(uploads[1]))
                r=io.BytesIO(json.dumps({"path":body["path"],"part_size_bytes":512,"part_urls":["https://storage.example/"+body["path"]],"complete_url":None,"expires_at":(s.now()+dt.timedelta(hours=1)).isoformat()}|(uploads or {})).encode());r.status=200;return r
            return open_(req,timeout)
        def sleep(n):state["t"]+=n
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stderr(io.StringIO()) as err,contextlib.redirect_stdout(io.StringIO()):
            p=Path(d)/"r.json"
            with patch.object(s,"RECEIPT",p),patch.object(s,"scoped_pins",return_value=(objs,manifest(objs))),patch.object(s,"verify_tariff",return_value=.000014),patch.object(s.API_OPENER,"open",side_effect=provider),patch.object(s,"RangeReader",side_effect=lambda o,*a:io.BytesIO(source[o.path])),patch.object(s.time,"sleep",side_effect=sleep),patch.object(s.time,"monotonic",side_effect=lambda:state["t"]):
                if not weights:
                    s.stage(UP,READ,"123",weights=False);self.stored=state["stored"];probed=json.loads(p.read_text());s.cleanup_failed(READ,MANAGE,"123");return probed,calls,self.cleaned()
                if not fails:s.stage(UP,READ,"123");self.stored=state["stored"];return json.loads(p.read_text()),calls,""
                with self.assertRaises(error):s.stage(UP,READ,"123")
                try:s.cleanup_failed(READ,MANAGE,"123")
                except (s.HTTPFailure,s.ManualDeletion,ValueError):pass
            text=json.dumps(json.loads(p.read_text())|self.cleaned());self.assertNotIn("SECRET",text+err.getvalue());return json.loads(text),calls,err.getvalue()
    def probe_only(self,calls):
        """Whatever failed, no weight was requested or sent."""
        self.assertLessEqual(calls.count(("POST","/volumes/ID/uploads")),1);self.assertTrue(all(p.endswith("/upload-probe.txt") for m,p in calls if m=="PUT"))
    def test_whole_stage_when_folders_answer_404_until_their_first_file(self):
        rec,calls,_=self.run_stage(fails=False)
        self.assertEqual((rec["state"],rec["probe"]["step"],len(rec["objects"])),("ready","listed",2))
        names=list(self.stored);self.assertTrue(names[0].endswith("/upload-probe.txt"));self.assertTrue(names[-1].endswith("/manifest.json"));self.assertEqual(len(names),4)
        # Nothing asks for files before the first upload.
        wire=[c for c in calls if c[1]=="/volumes/ID/files" or c[0]=="PUT" or c[1].endswith("/uploads")]
        self.assertEqual(wire[0],("POST","/volumes/ID/uploads"));self.assertEqual(wire[1][0],"PUT");self.assertEqual(wire[2],("GET","/volumes/ID/files"))
        # Files are listed with the account-wide read key, uploads go with the other.
        self.assertEqual({k for k,m,p in self.keys if p=="/volumes/ID/files"},{"read-secret"});self.assertEqual({k for k,m,p in self.keys if m=="POST"},{"upload-secret"});self.assertNotIn("DELETE",{m for _,m,_ in self.keys})
        # The probe is neither in the manifest nor in the size the consumer compares.
        self.assertNotIn("probe",self.stored[names[-1]].decode());self.assertEqual(rec["total_bytes"],s.TOTAL+len(self.stored[names[-1]]));self.assertEqual(rec["stored_bytes"],rec["total_bytes"]+len(s.PROBE));self.assertLessEqual(rec["stored_bytes"],rec["max_bytes"])
    def test_probe_run_writes_60_bytes_and_its_volume_is_deleted_once(self):
        rec,calls,cleaned=self.run_stage(weights=False)
        self.assertEqual((rec["state"],rec["stored_bytes"],rec["max_bytes"],rec["max_cost_usd"],rec["objects"]),("probed",60,60,.01,[]));self.assertEqual(list(self.stored.values()),[s.PROBE])
        self.assertEqual([c for c in calls if c[0]!="GET"],[("POST","/volumes"),("POST","/volumes/ID/uploads"),("PUT",next(iter(self.stored)).replace(s.REV,"REV")),("DELETE","/volumes/ID")]);self.assertEqual(cleaned["cleanup"],"verified_absent")
        # No consumer and no purge takes it for a finished cache.
        self.save(rec)
        with patch.object(s,"api") as api,contextlib.redirect_stderr(io.StringIO()),self.assertRaisesRegex(s.ManualDeletion,"no ready staging receipt"):s.purge(READ,MANAGE,VID,"123")
        api.assert_not_called()
    def test_failed_probe_upload_stops_before_the_weights(self):
        for name,args,error in [("refused",{"uploads":(404,b'{"detail":"Volume not found"}')},"volume API POST /volumes/{id}/uploads: HTTP 404 (volume_not_found)"),("no balance",{"uploads":(402,b'{"detail":"SECRET"}')},"HTTP 402"),
                                ("wrong path",{"uploads":{"path":"other"}},"ValueError"),("two parts",{"uploads":{"part_urls":["https://a.example/1","https://a.example/2"]}},"ValueError"),("no expiry",{"uploads":{"expires_at":None}},"ValueError"),
                                ("error inside 200",{"put":b"<Error><Code>SECRET</Code></Error>"},"ValueError"),("PUT refused",{"put":urllib.error.HTTPError("u",403,"",{},io.BytesIO(b"SECRET"))},"signed object request: HTTP 403")]:
            with self.subTest(name=name):
                rec,calls,_=self.run_stage(error=(ValueError,s.HTTPFailure),**args)
                self.assertIn(error,rec["error"]);self.assertEqual((rec["failed_in"],rec["probe"]["step"],rec["cleanup"]),("uploading","upload","verified_absent"));self.assertNotIn(("GET","/volumes/ID/files"),calls);self.probe_only(calls)
    def test_probe_may_be_listed_later(self):
        late=lambda t,state:{"files":[{"name":n,"size":len(b)} for n,b in state["stored"].items()],"folders":[]} if t>=10 else {"files":[],"folders":[]} if t>=5 else (404,b'{"detail":"Volume not found"}')
        rec,calls,_=self.run_stage(late,error=(ValueError,s.HTTPFailure,AssertionError),fails=False)
        self.assertEqual((rec["ready_polls"],rec["ready_wait_s"],rec["state"]),(5,12.0,"ready"));self.assertEqual(calls.count(("POST","/volumes")),1)
    def test_empty_folder_entry_is_not_a_file(self):
        def files(t,state):
            n=[*state["stored"]];folder=n[0].rsplit("/",1)[0]+"/"
            return {"files":[{"name":folder,"size":0}]+[{"name":x,"size":len(b)} for x,b in state["stored"].items()],"folders":[]}
        rec,calls,_=self.run_stage(files,weights=False);self.assertEqual((rec["state"],rec["folder_entries"]),("probed",1))
        # The folder alone is "not yet", never a success.
        rec,calls,_=self.run_stage(lambda t,state:{"files":files(t,state)["files"][:1],"folders":[]},error=s.UploadStopped);self.assertIn("probe not listed in time",rec["error"]);self.probe_only(calls)
    def test_probe_not_listed_means_no_weights(self):
        root=f"models/{s.MODEL}/{s.REV}/upload-probe.txt";size=len(s.PROBE);ok={"files":[{"name":root,"size":size}],"folders":[]}
        for reply,polls,error in [((404,b'{"detail":"Volume not found"}'),20,"404 (volume_not_found)"),((404,b"<html>SECRET</html>"),20,"404 (unclassified, not JSON)"),((404,b'{"detail":"Not Found"}'),1,"404 (route_missing)"),((403,b'{"detail":"SECRET key name"}'),1,"403 (unclassified, fields: detail, words: key)"),
                                  ({"files":[],"folders":[]},20,"probe not listed in time"),({"files":[{"name":root,"size":size+1}],"folders":[]},1,"another size"),({"files":[{"name":root,"size":size},{"name":"SECRET","size":1}],"folders":[]},1,"2 files listed instead of the probe: the file (60 bytes), something else (1 bytes)"),({"files":[{"name":root,"size":size},{"name":root.rsplit("/",1)[0]+"/","size":1}],"folders":[]},1,"its folder (1 bytes)"),({"files":[{"name":root,"size":size}]*2,"folders":[]},1,"the file (60 bytes), the file (60 bytes)"),
                                  ({"files":[{"name":root,"size":size},{"name":root.rsplit("/",1)[0]+"/SECRET/","size":0}],"folders":[]},1,"another file in its folder (0 bytes)"),({"files":[{"name":root,"size":size},{"name":"SECRET/","size":0}],"folders":[]},1,"something else (0 bytes)"),({"files":[{"name":"upload-probe.txt","size":size}],"folders":[]},1,"1 files listed instead of the probe: its short name (60 bytes)"),
                                  ({"files":[{"name":root,"size":size}],"next_cursor":"more"},1,"ValueError"),({"items":[]},1,"ValueError"),
                                  (ok|{"folders":["SECRET/"]},1,"1 folders in a new volume"),(ok|{"folders":None},1,"without a folder list"),(ok|{"folders":{}},1,"without a folder list"),({"files":ok["files"]},1,"without a folder list"),
                                  (ok|{"files":[{"name":root,"size":str(size)}]},1,"another size"),(ok|{"files":[{"name":root,"size":float(size)}]},1,"another size"),(ok|{"files":[{"name":root}]},1,"another size")]:
            with self.subTest(error=error):
                rec,calls,_=self.run_stage(lambda t:reply,error=(s.HTTPFailure,s.UploadStopped,ValueError))
                self.assertIn(error,rec["error"]);self.assertEqual((rec["ready_polls"],rec["probe"]["step"],rec["cleanup"]),(polls,"listing","verified_absent"));self.probe_only(calls)
    def test_volume_changed_during_the_probe_means_no_weights(self):
        later=(s.now()+dt.timedelta(seconds=30)).isoformat()
        for name,change,error in [("recreated",{"created_at":later},"volume changed during the probe"),("other description",{"description":"mine"},"ValueError"),("attached",{"pod":{"id":"p"}},"ValueError"),("gone",None,"volume changed during the probe")]:
            with self.subTest(name=name):
                def files(t,state):
                    state["rows"]=[] if change is None else [state["rows"][0]|change]
                    return {"files":[{"name":n,"size":len(b)} for n,b in state["stored"].items()],"folders":[]}
                rec,calls,_=self.run_stage(files,error=(s.UploadStopped,ValueError))
                self.assertIn(error,rec["error"]);self.assertEqual((rec["probe"]["step"],rec["cleanup"]),("listed","unconfirmed"));self.probe_only(calls);self.assertEqual(calls.count(("DELETE","/volumes/ID")),0)
    def test_pod_attached_elsewhere_during_the_probe_means_no_weights(self):
        pods=lambda state:[{"id":"p","volume":{"id":VID}}] if state["stored"] else []
        rec,calls,_=self.run_stage(pods=pods,error=ValueError)
        self.assertEqual((rec["probe"]["step"],rec["cleanup"]),("listed","unconfirmed"));self.probe_only(calls)
    def test_size_cap_is_checked_before_creation(self):
        with patch.object(s,"PROBE",b"x"*65536),patch.object(s,"scoped_pins",return_value=([],{})),patch.object(s,"api") as api,self.assertRaises(ValueError):s.stage(UP,READ,"123")
        api.assert_not_called();self.assertEqual(json.loads((self.dir/"r.json").read_text())["state"],"checking")
    def test_unknown_answer_is_described_only_with_our_words(self):
        known=lambda b:s.known_detail(io.BytesIO(b))
        self.assertEqual(known(b'{"error":{"code":"no_such_folder","message":"Prefix SECRET does not exist: https://x/key?sig=1 f36bcad1-17c2"}}'),"unclassified, fields: error, words: prefix does not exist key no such folder")
        self.assertEqual(known(b'{"SECRET":1}'),"unclassified, fields: none known, words: none known");self.assertEqual(known(b'[]'),"unclassified, not an object");self.assertEqual(known(b'{"detail":[{"msg":"SECRET"}]}'),"unclassified, fields: detail, words: none known")
        self.assertLess(len(known(json.dumps({"detail":"not found "*500}).encode())),200)
    def test_refused_deletion_names_the_request_and_asks_the_owner(self):
        rec,calls,err=self.run_stage(lambda t:(403,b"{}"),delete=(403,b"SECRET"))
        self.assertEqual((rec["cleanup"],rec["cleanup_error"]),("unconfirmed","volume API DELETE /volumes/{id}: HTTP 403 (unclassified, not JSON)"))
        self.assertEqual(calls.count(("DELETE","/volumes/ID")),1);self.assertIn("owner must check",err)
        # An unknown outcome is settled by the listing, never by a second DELETE.
        rec,calls,_=self.run_stage(lambda t:(403,b"{}"),delete=(502,b""))
        self.assertEqual((rec["cleanup"],calls.count(("DELETE","/volumes/ID"))),("unconfirmed",1));self.assertIn("still listed",rec["cleanup_error"])
        self.assertEqual({k for k,m,_ in self.keys if m=="DELETE"},{"manage-secret"});self.assertEqual({k for k,m,p in self.keys if p=="/pods" or (m,p)==("GET","/volumes")},{"read-secret"})
    def test_one_deadline_covers_requests_listings_and_success(self):
        def late(t,state):state["t"]+=61;return {"files":[{"name":n,"size":len(b)} for n,b in state["stored"].items()],"folders":[]}
        rec,calls,_=self.run_stage(late,error=ValueError)
        self.probe_only(calls);self.assertEqual((rec["error"],rec["ready_polls"]),("ValueError",1))
        # A 404, then a volume listing that eats the rest of the minute.
        def slow(state):
            if state.get("asked"):state["t"]+=58
        def missing(t,state):state["asked"]=True;return (404,b'{"detail":"Volume not found"}')
        rec,calls,_=self.run_stage(missing,volumes=slow,error=(s.HTTPFailure,ValueError))
        self.probe_only(calls);self.assertLessEqual(rec["ready_polls"],2)
        # Server errors: the inner retries stop at the same deadline.
        def broken(t,state):state["t"]+=25;return (502,b"")
        rec,calls,_=self.run_stage(broken,error=(s.HTTPFailure,ValueError))
        self.probe_only(calls);self.assertLessEqual(rec["ready_wait_s"],80)
    def test_read_timeout_never_exceeds_the_remaining_time(self):
        seen=[]
        def once(key,path,method,body,timeout=30):seen.append(timeout);return []
        with patch.object(s,"api_once",side_effect=once),patch.object(s.time,"monotonic",return_value=100.0):
            s.api(READ,"/volumes",until=104.0);s.api(READ,"/volumes");s.api(UP,"/volumes","POST",{})
            with self.assertRaises(ValueError):s.api(READ,"/volumes",until=99.0)
            with self.assertRaises(ValueError):s.api(UP,"/volumes","POST",{},until=200.0)
        self.assertEqual(seen,[4.0,15,30])
if __name__=="__main__":unittest.main()
