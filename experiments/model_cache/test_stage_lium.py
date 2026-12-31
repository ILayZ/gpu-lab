import contextlib, datetime as dt, hashlib, io, json, os, tempfile, unittest, time, urllib.error
from cache import Object,manifest
from pathlib import Path
from unittest.mock import patch
import stage_lium as s
VID="12345678-1234-4234-8234-123456789abc"
def record(run="123",created=None):
    created=created or s.now().isoformat()
    return {"id":VID,"name":s.VOLUME_NAME,"description":f"GPU Lab Qwen4 cache pilot run {run} expires after 7 days","created_at":created,"pod":None}
class StageTests(unittest.TestCase):
    def env(self):
        return {"GITHUB_REPOSITORY":"ILayZ/gpu-lab","GITHUB_REF":"refs/heads/main","GITHUB_WORKFLOW_REF":"ILayZ/gpu-lab/.github/workflows/model-cache-stage.yml@refs/heads/main","GITHUB_EVENT_NAME":"workflow_dispatch","GITHUB_ACTOR":"ILayZ","GITHUB_TRIGGERING_ACTOR":"ILayZ","GITHUB_RUN_ATTEMPT":"1","GITHUB_RUN_ID":"123","CONFIRM":s.CONFIRM_STAGE,"LIUM_API_KEY":"fake"}
    def test_owner_gate(self):
        env=self.env()
        with patch.dict(os.environ,env,clear=True):self.assertEqual(s.checked_context("stage"),("fake","123"))
        for k,bad in (("GITHUB_REF","refs/heads/dev"),("GITHUB_RUN_ATTEMPT","2"),("CONFIRM","wrong"),("GITHUB_ACTOR","not-owner")):
            with patch.dict(os.environ,env|{k:bad},clear=True),self.assertRaises(ValueError):s.checked_context("stage")
    def test_find_owned_no_prefix_only(self):
        row=record();rec={"description":row["description"],"requested_at":row["created_at"],"volume_id":VID}
        with patch.object(s,"listing",return_value=[row]):self.assertEqual(s.find_owned("key",rec),row)
        for changed in ({"description":"someone else's data"},{"id":"00000000-0000-4000-8000-000000000001"},{"created_at":"2000-01-01T00:00:00Z"}):
            with patch.object(s,"listing",return_value=[row|changed]),self.assertRaises(ValueError):s.find_owned("key",rec)
    def test_purge_before_expiry_no_delete(self):
        row=record()
        with patch.object(s,"listing",return_value=[row]),patch.object(s,"api") as api,self.assertRaises(ValueError):s.purge("fake",VID,"123")
        api.assert_not_called()
    @patch.object(s,"ACCOUNT_WIDE_PROOF",True)
    def test_expired_exact_delete(self):
        created=(s.now()-dt.timedelta(days=7,seconds=1)).isoformat();row=record(created=created)
        with patch.object(s,"listing",side_effect=[[row],[row],[],[]]),patch.object(s,"api",return_value=[]) as api,patch.object(s.time,"sleep"):
            r=s.purge("fake",VID,"123");self.assertEqual(r["cleanup"],"verified_absent")
        self.assertEqual([c.args for c in api.call_args_list],[("fake","/pods"),("fake",f"/volumes/{VID}","DELETE")])
    @patch.object(s,"ACCOUNT_WIDE_PROOF",True)
    def test_attached_volume_not_deleted(self):
        row=record(created=(s.now()-dt.timedelta(days=8)).isoformat())|{"pod":{"id":"something"}}
        with patch.object(s,"listing",return_value=[row]),patch.object(s,"api") as api,self.assertRaises(ValueError):s.purge("fake",VID,"123")
        api.assert_not_called()
    def test_provider_scope_never_rents(self):
        for path,method in [("/executors/a/rent","POST"),("/volumes","DELETE"),("/volumes/abc","DELETE"),("/volumes/../../pods","GET")]:
            with self.assertRaises(ValueError):s.api("fake",path,method)
    def test_s3_error_body_rejected(self):
        with patch.object(s,"signed_request",return_value=(None,b"<Error><Code>Bad</Code></Error>")),self.assertRaises(ValueError):s.complete("https://x",b"x")
        with patch.object(s,"signed_request",return_value=(None,b"<CompleteMultipartUploadResult/>")):s.complete("https://x",b"x")
    def test_preexisting_no_create(self):
        with patch.object(s,"scoped_pins",return_value=([],{})),patch.object(s,"verify_tariff",return_value=.000014),patch.object(s,"listing",return_value=[record()]),patch.object(s,"api") as api,self.assertRaises(ValueError):s.stage("fake","123")
        api.assert_not_called()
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
                r=s.stage("fake","123")
            self.assertEqual(r["state"],"ready");self.assertEqual(uploaded[0],blob);self.assertEqual(json.loads(uploaded[-1]),m)
            self.assertEqual(sum(p=="/volumes" and k=="POST" for k,p in api_calls),1)
            self.assertEqual(json.loads(p.read_text())["volume_id"],VID)
    def test_cleanup_failed_only_owned(self):
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"r.json";row=record();r={"state":"failed","source_run":"123","name":s.VOLUME_NAME,"description":row["description"],"requested_at":row["created_at"]}
            p.write_text(json.dumps(r))
            with patch.object(s,"RECEIPT",p),patch.object(s,"delete_owned",return_value="verified_absent") as dele:s.cleanup_failed("fake","123")
            self.assertEqual(json.loads(p.read_text())["cleanup"],"verified_absent")
            dele.assert_called_once()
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
        with tempfile.TemporaryDirectory() as t:
            p=Path(t)/"r.json";r={"state":"failed","source_run":"123","name":s.VOLUME_NAME,"description":record()["description"],"requested_at":s.now().isoformat(),"volume_id":VID}
            p.write_text(json.dumps(r))
            with patch.object(s,"RECEIPT",p),patch.object(s,"listing",return_value=[]) as listing,patch.object(s.time,"sleep"),self.assertRaisesRegex(ValueError,"unconfirmed"):
                s.cleanup_failed("fake","123")
            self.assertEqual(listing.call_count,6)
            self.assertEqual(json.loads(p.read_text())["cleanup"],"unconfirmed")
    def test_poll_delayed_created_volume(self):
        row=record();rec={"description":row["description"],"requested_at":row["created_at"],"volume_id":VID}
        with patch.object(s,"listing",side_effect=[[],[],[row]]) as listing,patch.object(s.time,"sleep"):
            self.assertEqual(s.poll_owned("fake",rec),row);self.assertEqual(listing.call_count,3)
    def test_tariff_before_creation(self):
        with patch.object(s,"scoped_pins",return_value=([],{})),patch.object(s,"verify_tariff",side_effect=ValueError("tariff")),patch.object(s,"api") as api, self.assertRaises(ValueError):
            s.stage("fake","123")
        api.assert_not_called()
        for rate in (.000014,.00005,None):
            import contextlib
            raw=io.BytesIO(json.dumps({"volume_gb_hour_price_usd":rate}).encode())
            with patch.object(s.API_OPENER,"open",return_value=contextlib.closing(raw)):
                if rate==.000014:self.assertEqual(s.verify_tariff(),rate)
                else:
                    with self.assertRaises(ValueError):s.verify_tariff()
    def test_api_get_retries_but_mutation_never_retries(self):
        for path in ("/volumes",f"/volumes/{VID}/files?prefix=x/","/pods"):
            with patch.object(s,"api_once",side_effect=[s.HTTPFailure(502,"GET"),s.TransientTransport("reset"),[]]) as once,patch.object(s.time,"sleep"):
                self.assertEqual(s.api("fake",path),[]);self.assertEqual(once.call_count,3)
        for path,method in [("/volumes","POST"),(f"/volumes/{VID}","DELETE"),(f"/volumes/{VID}/uploads","POST")]:
            with patch.object(s,"api_once",side_effect=s.HTTPFailure(502,"mutation")) as once,patch.object(s.time,"sleep"),self.assertRaises(s.HTTPFailure):
                s.api("fake",path,method)
            self.assertEqual(once.call_count,1)
        with patch.object(s.API_OPENER,"open",side_effect=urllib.error.URLError("reset")) as op,patch.object(s.time,"sleep"),self.assertRaises(s.TransientTransport):
            s.api("fake","/volumes")
        self.assertEqual(op.call_count,3)
    @patch.object(s,"ACCOUNT_WIDE_PROOF",True)
    def test_multi_attachment_cross_check(self):
        row=record(created=(s.now()-dt.timedelta(days=8)).isoformat())
        for pods in ([{"id":"other","volume":{"id":VID}}],[{"id":"unknown"}],None):
            with patch.object(s,"listing",return_value=[row]),patch.object(s,"api",return_value=pods) as api,self.assertRaises(ValueError):
                s.purge("fake",VID,"123")
            api.assert_called_once_with("fake","/pods")
        with patch.object(s,"api_once") as once,self.assertRaises(ValueError):s.api("fake","/pods","DELETE")
        once.assert_not_called()
    def http(self,replies):
        """Answers by method and path at the HTTP level; an int is an error status."""
        calls=[]
        def open_(req,timeout):
            path=req.full_url[len(s.BASE):];calls.append((req.method,path.split("?")[0].replace(VID,"ID")))
            reply=replies(req.method,path)
            if isinstance(reply,tuple):raise urllib.error.HTTPError(req.full_url,reply[0],"",{},io.BytesIO(reply[1]))
            r=io.BytesIO(json.dumps(reply).encode());r.status=200;return r
        return calls,open_
    def run_stage(self,files,delete=None,volumes=None,proof=True,error=s.HTTPFailure):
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
            with patch.object(s,"RECEIPT",p),patch.object(s,"scoped_pins",return_value=([obj],manifest([obj]))),patch.object(s,"verify_tariff",return_value=.000014),patch.object(s,"ACCOUNT_WIDE_PROOF",proof),patch.object(s.API_OPENER,"open",side_effect=open_),patch.object(s.time,"sleep",side_effect=sleep),patch.object(s.time,"monotonic",side_effect=lambda:state["t"]):
                with self.assertRaises(error):s.stage("fake","123")
                try:s.cleanup_failed("fake","123")
                except (s.HTTPFailure,s.ManualDeletion):pass
            text=p.read_text();self.assertNotIn("SECRET",text+err.getvalue());return json.loads(text),calls,err.getvalue()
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
        self.assertEqual(calls.count(("DELETE","/volumes/ID")),1);self.assertIn("owner must delete it",err)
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
            s.api("fake","/volumes",until=104.0);s.api("fake","/volumes");s.api("fake","/volumes","POST",{})
            with self.assertRaises(ValueError):s.api("fake","/volumes",until=99.0)
            with self.assertRaises(ValueError):s.api("fake","/volumes","POST",{},until=200.0)
        self.assertEqual(seen,[4.0,15,30])
    def test_no_automatic_deletion_without_account_wide_proof(self):
        self.assertFalse(s.ACCOUNT_WIDE_PROOF)
        rec,calls,err=self.run_stage(lambda t:(403,b"{}"),proof=False)
        self.assertNotIn(("DELETE","/volumes/ID"),calls);self.assertEqual(rec["cleanup"],"unconfirmed");self.assertIn("owner deletes",rec["cleanup_error"]);self.assertIn("owner must delete it",err)
        row=record(created=(s.now()-dt.timedelta(days=8)).isoformat())
        with patch.object(s,"listing",return_value=[row]),patch.object(s,"api") as api,self.assertRaises(s.ManualDeletion):s.purge("fake",VID,"123")
        api.assert_not_called()
        with patch.object(s,"listing",return_value=[]),patch.object(s.time,"sleep"):self.assertEqual(s.purge("fake",VID,"123")["cleanup"],"absent_after_repeated_listings")
if __name__=="__main__":unittest.main()
