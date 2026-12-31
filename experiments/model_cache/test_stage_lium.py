import contextlib, datetime as dt, hashlib, io, json, os, tempfile, unittest, time, urllib.error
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
        return {"GITHUB_REPOSITORY":"ILayZ/gpu-lab","GITHUB_REF":"refs/heads/main","GITHUB_WORKFLOW_REF":"ILayZ/gpu-lab/.github/workflows/model-cache-stage.yml@refs/heads/main","GITHUB_EVENT_NAME":"workflow_dispatch","GITHUB_ACTOR":"ILayZ","GITHUB_TRIGGERING_ACTOR":"ILayZ","GITHUB_RUN_ATTEMPT":"1","GITHUB_RUN_ID":"123","CONFIRM":s.CONFIRM_STAGE,"LIUM_API_KEY":"a","LIUM_CACHE_ACCOUNT_READ_KEY":"b"}
    def test_owner_gate(self):
        env=self.env()
        with patch.dict(os.environ,env,clear=True):
            up,read,run=s.checked_context("stage")
            self.assertEqual((up.role,up.secret,read.role,read.secret,run),("upload","a","read","b","123"));self.assertNotIn("a",repr(up).replace("upload",""))
        for k,bad in (("GITHUB_REF","refs/heads/dev"),("GITHUB_RUN_ATTEMPT","2"),("CONFIRM","wrong"),("GITHUB_ACTOR","not-owner"),("LIUM_CACHE_ACCOUNT_READ_KEY",""),("LIUM_CACHE_ACCOUNT_READ_KEY","a"),("LIUM_API_KEY",""),("LIUM_CACHE_MANAGE_KEY","c")):
            with patch.dict(os.environ,env|{k:bad},clear=True),self.assertRaises(ValueError):s.checked_context("stage")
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
        requests=[(UP,"/volumes","POST"),(UP,v+"/files?prefix=a/","GET"),(UP,v+"/uploads","POST"),(READ,"/volumes","GET"),(READ,"/pods","GET"),(MANAGE,v,"DELETE")]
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
        uses={n:sorted({x for x in s.SECRETS.values() if "secrets."+x+" " in body}) for n,body in jobs.items()}
        self.assertEqual(uses,{"free-transport-tests":[],"stage":["LIUM_API_KEY","LIUM_CACHE_ACCOUNT_READ_KEY"],"cleanup":["LIUM_CACHE_ACCOUNT_READ_KEY","LIUM_CACHE_MANAGE_KEY"],"purge":["LIUM_CACHE_ACCOUNT_READ_KEY","LIUM_CACHE_MANAGE_KEY"]})
        for n in ("cleanup","purge"):self.assertIn("environment: lium-cache-management\n",jobs[n])
        self.assertIn("environment: lium-lumine2\n",jobs["stage"]);self.assertIn("needs.stage.result != 'success' && needs.stage.result != 'skipped'",jobs["cleanup"])
        gates=lambda n:next(l for l in jobs[n].splitlines() if l.startswith("    if: "))[8:]
        self.assertIn("github.ref == 'refs/heads/main' && github.actor == github.repository_owner",gates("stage"));self.assertTrue(gates("cleanup").endswith(" && "+gates("stage")))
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
            with patch.object(s,"RECEIPT",p),patch.object(s,"scoped_pins",return_value=([obj],m)),patch.object(s,"verify_tariff",return_value=.000014),patch.object(s,"listing",return_value=[]),patch.object(s,"find_owned",return_value=row),patch.object(s,"api",side_effect=fake_api),patch.object(s,"check_file"),patch.object(s,"RangeReader",return_value=io.BytesIO(blob)),patch.object(s,"put",side_effect=lambda u,b:uploaded.append(b) or '"'+("0"*32)+'"'):
                r=s.stage(UP,READ,"123")
            self.assertEqual(r["state"],"ready");self.assertEqual(uploaded[0],blob);self.assertEqual(json.loads(uploaded[-1]),m)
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
        for key,path in ((READ,"/volumes"),(UP,f"/volumes/{VID}/files?prefix=x/"),(READ,"/pods")):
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
    def run_stage(self,files,delete=None,volumes=None,error=s.HTTPFailure):
        """stage() then cleanup_failed() with a fake clock; files answers GET .../files."""
        blob=b"x"*10;obj=Object("example/model","a"*40,"a.gguf",10,hashlib.sha256(blob).hexdigest());state={"rows":[],"t":0.0}
        def replies(method,path):
            if path=="/volumes" and method=="GET":
                if volumes:volumes(state)
                return state["rows"]
            if path=="/volumes":state["rows"]=[record()];return state["rows"][0]
            if path=="/pods":return []
            if "/files?" in path:return files(state["t"],state) if files.__code__.co_argcount>1 else files(state["t"])
            if method=="DELETE":
                if delete:return delete
                state["rows"]=[];return {}
            return (503,b"SECRET upload text")
        calls,open_=self.http(replies)
        def sleep(n):state["t"]+=n
        with tempfile.TemporaryDirectory() as d,contextlib.redirect_stderr(io.StringIO()) as err:
            p=Path(d)/"r.json"
            with patch.object(s,"RECEIPT",p),patch.object(s,"scoped_pins",return_value=([obj],manifest([obj]))),patch.object(s,"verify_tariff",return_value=.000014),patch.object(s.API_OPENER,"open",side_effect=open_),patch.object(s.time,"sleep",side_effect=sleep),patch.object(s.time,"monotonic",side_effect=lambda:state["t"]):
                with self.assertRaises(error):s.stage(UP,READ,"123")
                try:s.cleanup_failed(READ,MANAGE,"123")
                except (s.HTTPFailure,s.ManualDeletion):pass
            text=json.dumps(json.loads(p.read_text())|self.cleaned());self.assertNotIn("SECRET",text+err.getvalue());return json.loads(text),calls,err.getvalue()
    def test_new_volume_may_answer_404_until_ready(self):
        # Ready after ten seconds: exactly one upload request follows.
        rec,calls,_=self.run_stage(lambda t:{"files":[]} if t>=10 else (404,b'{"detail":"Volume not found"}'))
        self.assertEqual((rec["failed_in"],rec["error"]),("uploading","volume API POST /volumes/{id}/uploads: HTTP 503 (unclassified)"))
        self.assertEqual((rec["ready_polls"],rec["ready_wait_s"]),(5,12.0));self.assertEqual(calls.count(("POST","/volumes/ID/uploads")),1);self.assertEqual(calls.count(("POST","/volumes")),1)
        self.assertEqual(rec["cleanup"],"verified_absent")
    def test_permanent_404_missing_route_and_403_never_upload(self):
        for reply,polls,error in [((404,b'{"detail":"Volume not found"}'),20,"404 (volume_not_found)"),((404,b"<html>SECRET</html>"),20,"404 (unclassified)"),((404,b'{"detail":"Not Found"}'),1,"404 (route_missing)"),((403,b'{"detail":"SECRET key name"}'),1,"403 (unclassified)")]:
            with self.subTest(error=error):
                rec,calls,_=self.run_stage(lambda t:reply)
                self.assertEqual(rec["error"],"volume API GET /volumes/{id}/files: HTTP "+error);self.assertEqual(rec["ready_polls"],polls)
                self.assertNotIn(("POST","/volumes/ID/uploads"),calls);self.assertEqual(rec["cleanup"],"verified_absent")
    def test_refused_deletion_names_the_request_and_asks_the_owner(self):
        rec,calls,err=self.run_stage(lambda t:(403,b"{}"),delete=(403,b"SECRET"))
        self.assertEqual((rec["cleanup"],rec["cleanup_error"]),("unconfirmed","volume API DELETE /volumes/{id}: HTTP 403 (unclassified)"))
        self.assertEqual(calls.count(("DELETE","/volumes/ID")),1);self.assertIn("owner must check",err)
        # An unknown outcome is settled by the listing, never by a second DELETE.
        rec,calls,_=self.run_stage(lambda t:(403,b"{}"),delete=(502,b""))
        self.assertEqual((rec["cleanup"],calls.count(("DELETE","/volumes/ID"))),("unconfirmed",1));self.assertIn("still listed",rec["cleanup_error"])
        self.assertEqual({k for k,m,_ in self.keys if m=="DELETE"},{"manage-secret"});self.assertEqual({k for k,m,p in self.keys if p=="/pods" or (m,p)==("GET","/volumes")},{"read-secret"})
    def test_one_deadline_covers_requests_listings_and_success(self):
        upload=("POST","/volumes/ID/uploads")
        def late(t,state):state["t"]+=61;return {"files":[]}
        rec,calls,_=self.run_stage(late,error=ValueError)
        self.assertNotIn(upload,calls);self.assertEqual((rec["error"],rec["ready_polls"]),("ValueError",1))
        # A 404, then a volume listing that eats the rest of the minute.
        def slow(state):
            if state.get("asked"):state["t"]+=58
        def missing(t,state):state["asked"]=True;return (404,b'{"detail":"Volume not found"}')
        rec,calls,_=self.run_stage(missing,volumes=slow,error=(s.HTTPFailure,ValueError))
        self.assertNotIn(upload,calls);self.assertLessEqual(rec["ready_polls"],2)
        # Server errors: the inner retries stop at the same deadline.
        def broken(t,state):state["t"]+=25;return (502,b"")
        rec,calls,_=self.run_stage(broken,error=(s.HTTPFailure,ValueError))
        self.assertNotIn(upload,calls);self.assertLessEqual(rec["ready_wait_s"],80)
    def test_read_timeout_never_exceeds_the_remaining_time(self):
        seen=[]
        def once(key,path,method,body,timeout=30):seen.append(timeout);return []
        with patch.object(s,"api_once",side_effect=once),patch.object(s.time,"monotonic",return_value=100.0):
            s.api(READ,"/volumes",until=104.0);s.api(READ,"/volumes");s.api(UP,"/volumes","POST",{})
            with self.assertRaises(ValueError):s.api(READ,"/volumes",until=99.0)
            with self.assertRaises(ValueError):s.api(UP,"/volumes","POST",{},until=200.0)
        self.assertEqual(seen,[4.0,15,30])
if __name__=="__main__":unittest.main()
