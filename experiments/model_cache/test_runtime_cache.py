import copy, hashlib, io, json, os, tempfile, time, unittest
from pathlib import Path
from unittest.mock import patch, Mock
import cache, runtime_cache as rc, stage_runtime as rt, stage_lium as s

PINS=json.loads((Path(__file__).parent.parent/"qwen4/pins.json").read_text())
RUN="1234567890"
def proof():
    plan=cache.manifest(cache.read_plan(PINS))
    return {"name":rc.VOLUME_NAME,"description":rc.DESCRIPTION,"source_run":rc.SOURCE_RUN,"state":"ready",
            "volume_id":rc.VOLUME_ID,"requested_at":rc.REQUESTED_AT,"created_at":rc.CREATED_AT,
            "expires_at":rc.EXPIRES_AT,"manifest_path":rc.WEIGHT_MANIFEST,"manifest_sha256":rc.WEIGHT_SHA,
            "total_bytes":rc.WEIGHT_TOTAL,"stored_bytes":rc.WEIGHT_STORED,
            "max_cost_usd":0.08,"new_volume_gb_hour_price_usd":float(rc.RATE),
            "objects":[{k:o[k] for k in ("path","bytes","sha256")} for o in plan["objects"]]}
def ctx():
    return {"GITHUB_REPOSITORY":"ILayZ/gpu-lab","GITHUB_REF":"refs/heads/main",
            "GITHUB_WORKFLOW_REF":"ILayZ/gpu-lab/.github/workflows/qwen4-runtime-cache.yml@refs/heads/main",
            "GITHUB_EVENT_NAME":"workflow_dispatch","GITHUB_ACTOR":"ILayZ","GITHUB_ACTOR_ID":"23453629",
            "GITHUB_TRIGGERING_ACTOR":"ILayZ","GITHUB_RUN_ATTEMPT":"1","VOLUME_ID":rc.VOLUME_ID,
            "SOURCE_RUN":rc.SOURCE_RUN,"CONFIRM":rc.CONFIRM_APPEND,"GITHUB_RUN_ID":RUN}

class Contract(unittest.TestCase):
    def test_exact_cost_and_receipt(self):
        rc.verify_weight_receipt(proof(),PINS,cache,rc.SOURCE_RUN,rc.VOLUME_ID)
        self.assertEqual(len(rc.expected_weight_files(PINS,cache)),5)
        n,c=rc.aggregate(PINS);self.assertEqual(n,rc.WEIGHT_STORED+244927963+len(rc.manifest_bytes(PINS)))
        self.assertLess(float(c),.08)
        self.assertEqual(rc.runtime_object(PINS).digest,rc.ASSET_SHA)
        r=rc.receipt_fields(PINS,RUN)|{"state":"ready"}
        rc.verify_runtime_receipt(r,PINS,RUN,rc.SOURCE_RUN,rc.VOLUME_ID)
    def test_bad_receipts_paths_size_pin_cost(self):
        for key,value in {"volume_id":"wrong","source_run":"1","state":"failed","created_at":"2027-01-02","expires_at":"2027-01-09",
                          "manifest_path":"../../something","manifest_sha256":"a"*64,"stored_bytes":0,"max_cost_usd":.09}.items():
            with self.subTest(key=key),self.assertRaises(ValueError):
                rc.verify_weight_receipt(proof()|{key:value},PINS,cache,rc.SOURCE_RUN,rc.VOLUME_ID)
        p=proof();p["objects"][0]["bytes"]+=1
        with self.assertRaises(ValueError):rc.verify_weight_receipt(p,PINS,cache,rc.SOURCE_RUN,rc.VOLUME_ID)
        for key,value in {"runtime_run":"1","manifest_path":"../../a","manifest_sha256":"f"*64,"state":"failed",
                          "total_stored_bytes":0,"expires_at":"2027-01-09","weight_manifest_sha256":"a"*64}.items():
            with self.subTest(key=key),self.assertRaises(ValueError):
                rc.verify_runtime_receipt(rc.receipt_fields(PINS,RUN)|{"state":"ready",key:value},PINS,RUN,rc.SOURCE_RUN,rc.VOLUME_ID)
        p=copy.deepcopy(PINS);p["binaries"][rc.ASSET_NAME]="f"*64
        with self.assertRaises(ValueError):rc.runtime_object(p)
    def test_context_and_release_redirect_scope(self):
        self.assertEqual(rt.approved_context(ctx()),RUN)
        for k in ctx():
            with self.subTest(k=k),self.assertRaises(ValueError):
                rt.approved_context(ctx()|{k:"../BAD"})
        for url in (rc.URL+"?x=1","https://github.com/other/asset","http://release-assets.githubusercontent.com/a",
                    "https://release-assets.githubusercontent.com.evil/a","https://u@release-assets.githubusercontent.com/a"):
            self.assertFalse(rt.release_url(url))
        self.assertTrue(rt.release_url(rc.URL))
        self.assertTrue(rt.release_url("https://release-assets.githubusercontent.com/obj?id=opaque"))
    def test_complete_inventory_and_no_unknown_prefix(self):
        wanted=rc.expected_weight_files(PINS,cache)
        def page(read,prefix,_deadline):
            direct=[{"name":p,"size":n} for p,n in wanted.items() if p.rsplit("/",1)[0]+"/"==prefix]
            children=sorted({prefix+p[len(prefix):].split("/")[0]+"/" for p in wanted if p.startswith(prefix) and "/" in p[len(prefix):]})
            return {"files":direct+([{"name":prefix,"size":0}] if prefix else []),"folders":children}
        with patch.object(rt,"list_page",side_effect=page):
            rt.verify_inventory("read",wanted)
        def relative(read,prefix,deadline):
            p=page(read,prefix,deadline)
            p["folders"]=[name[len(prefix):].removesuffix("/") for name in p["folders"]]
            return p
        with patch.object(rt,"list_page",side_effect=relative):
            rt.verify_inventory("read",wanted)
        def malformed(read,prefix,deadline):
            p=page(read,prefix,deadline)
            if not prefix:p["folders"].append("foreign/")
            return p
        with patch.object(rt,"list_page",side_effect=malformed),self.assertRaises(ValueError):
            rt.verify_inventory("read",wanted)
        def ancestor_alias(read,prefix,deadline):
            p=page(read,prefix,deadline)
            if prefix=="models/":p["folders"].append("models")
            return p
        with patch.object(rt,"list_page",side_effect=ancestor_alias),self.assertRaises(ValueError):
            rt.verify_inventory("read",wanted)
        def missing_folder(read,prefix,deadline):
            p=page(read,prefix,deadline)
            if not prefix:p["folders"]=[]
            return p
        with patch.object(rt,"list_page",side_effect=missing_folder),self.assertRaises(rt.InventoryPending):
            rt.verify_inventory("read",wanted)
        def unknown(read,prefix,deadline):
            x=page(read,prefix,deadline)
            if prefix==rc.WEIGHT_ROOT:x["folders"].append(rc.WEIGHT_ROOT+"runtime/")
            return x
        with patch.object(rt,"list_page",side_effect=unknown),self.assertRaises(ValueError):
            rt.verify_inventory("read",wanted)
        def wrong_size(read,prefix,deadline):
            x=page(read,prefix,deadline)
            for entry in x["files"]:
                if entry["name"]==rc.WEIGHT_MANIFEST:entry["size"]+=1
            return x
        with patch.object(rt,"list_page",side_effect=wrong_size),self.assertRaises(ValueError):
            rt.verify_inventory("read",wanted)
    def test_preflight_separate_context_and_no_write(self):
        env=ctx()|{"GITHUB_WORKFLOW_REF":"ILayZ/gpu-lab/.github/workflows/qwen4-runtime-cache-preflight.yml@refs/heads/main",
                   "CONFIRM":rc.CONFIRM_PREFLIGHT}
        self.assertEqual(rt.approved_context(env,"preflight"),RUN)
        with self.assertRaises(ValueError):rt.approved_context(env)
        with self.assertRaises(ValueError):rt.approved_context(ctx(),"preflight")
        read=s.Key("read","test-read")
        with patch.object(rt,"identity") as ident,patch.object(s,"verify_tariff",return_value=float(rc.RATE)),patch.object(rt,"verify_inventory") as inv,patch.object(rt,"upload_object") as write,patch.object(s,"delete_owned") as delete:
            self.assertEqual(rt.preflight(read,PINS,proof(),time.monotonic()+120),rc.expected_weight_files(PINS,cache))
            self.assertEqual(ident.call_count,2);inv.assert_called_once();write.assert_not_called();delete.assert_not_called()
            for bad in (s.Key("upload","masked"),s.Key("manage","masked")):
                with self.assertRaises(ValueError):rt.preflight(bad,PINS,proof(),time.monotonic()+120)
            with self.assertRaises(ValueError):rt.preflight(read,PINS,proof()|{"requested_at":"wrong"},time.monotonic()+120)
            write.assert_not_called();delete.assert_not_called()
    def test_safe_diagnostics(self):
        for exc in (RuntimeError("https://secret.invalid"),ValueError("private path"),s.HTTPFailure(404,"GET secret","arbitrary-secret")):
            result=rt.safe_error(exc)
            self.assertNotIn("secret",result);self.assertNotIn("private",result)
        self.assertEqual(rt.safe_error(s.HTTPFailure(404,"GET secret","volume_not_found")),"HTTPFailure: HTTP 404 (volume_not_found)")
        self.assertEqual(rt.safe_error(rc.ValidationFailure("receipt identity mismatch")),"receipt identity mismatch")
        with patch.object(rt,"list_page",return_value={"files":[{"name":"secret.invalid","size":1}],"folders":[{"name":"secretfolder"}]}):
            with self.assertRaises(ValueError) as err:rt.verify_inventory(s.Key("read","masked"),rc.expected_weight_files(PINS,cache))
        result=rt.safe_error(err.exception)
        self.assertIn("invalid inventory folder",result);self.assertIn("files=1 folders=1",result);self.assertNotIn("secret",result)
    def test_listing_schema_and_deadline(self):
        deadline=time.monotonic()+1
        for bad in ({"files":[],"folders":[],"next_cursor":"more"},{"files":[],"folders":{}}, {"files":[],"folders":[],"next_cursor":False}):
            with patch.object(s,"api",return_value=bad),self.assertRaises(ValueError):
                rt.list_page("reader","",deadline)
        with patch.object(s,"api",return_value={"files":[],"folders":[],"next_cursor":None}) as api:
            rt.list_page("reader","",deadline)
            api.assert_called_once_with("reader",f"/volumes/{rc.VOLUME_ID}/files?prefix=&limit=1000",until=deadline)
        with patch.object(rt,"list_page") as page,self.assertRaises(ValueError):
            rt.verify_inventory("reader",rc.expected_weight_files(PINS,cache),time.monotonic()-1)
        page.assert_not_called()
    def test_append_order_failure_never_deletes_or_retries(self):
        up=Mock();read=s.Key("read","test-read")
        original=proof()
        for fail in (None,"identity","inventory","asset","manifest"):
            with self.subTest(fail=fail),tempfile.TemporaryDirectory() as d:
                path=Path(d)/"receipt.json"
                calls=[]
                def identity(*_):
                    calls.append("identity")
                    if fail=="identity":raise ValueError("detachment")
                def inv(*_):
                    calls.append("inventory")
                    if fail=="inventory":raise ValueError("existing runtime")
                def upload(_key,obj,_f,_deadline):
                    calls.append("asset" if obj.path==rc.ASSET_PATH else "manifest")
                    if fail==calls[-1]:raise RuntimeError("ambiguous URL https://secret.invalid")
                archive=Path(d)/"archive";archive.write_bytes(b"fixture")
                with patch.object(rt,"RECEIPT",path),patch.object(rt,"check_file"),patch.object(rt,"identity",side_effect=identity),patch.object(s,"verify_tariff",return_value=float(rc.RATE)),patch.object(rt,"verify_inventory",side_effect=inv),patch.object(rt,"upload_object",side_effect=upload),patch.object(s,"api") as api,patch.object(s,"delete_owned") as delete:
                    if fail:
                        with self.assertRaises((ValueError,RuntimeError)):rt.append(up,read,RUN,archive,PINS,original)
                        self.assertEqual(json.loads(path.read_text())["state"],"failed")
                        self.assertNotIn("secret.invalid",path.read_text())
                    else:
                        result=rt.append(up,read,RUN,archive,PINS,original)
                        self.assertEqual(result["state"],"ready")
                        self.assertLess(calls.index("asset"),calls.index("manifest"))
                    with self.assertRaises(ValueError):rt.append(up,read,RUN,archive,PINS,original)
                    api.assert_not_called();delete.assert_not_called()
                self.assertLessEqual(calls.count("asset"),1)
                self.assertLessEqual(calls.count("manifest"),1)
                if fail in ("identity","inventory"):self.assertNotIn("asset",calls)
                if fail=="asset":self.assertNotIn("manifest",calls)
                self.assertEqual(original,proof())
    def test_single_post_and_no_retry_on_ambiguous_upload(self):
        obj=rc.runtime_object(PINS); up=s.Key("upload","masked")
        with patch.object(s,"api",side_effect=RuntimeError("ambiguous")) as api,patch.object(s,"put") as put:
            with self.assertRaises(RuntimeError):rt.upload_object(up,obj,io.BytesIO(b""),time.monotonic()+1)
            api.assert_called_once_with(up,f"/volumes/{rc.VOLUME_ID}/uploads","POST",{"path":rc.ASSET_PATH,"size_bytes":rc.ASSET_BYTES})
            put.assert_not_called()
    def test_mount_marker_required_and_hash_copy(self):
        data=b"small synthetic archive"; digest=hashlib.sha256(data).hexdigest()
        obj=rc.RuntimeObject(size=len(data),digest=digest)
        with tempfile.TemporaryDirectory() as d, tempfile.TemporaryDirectory() as e:
            root,dest=Path(d),Path(e); marker=root/rc.MANIFEST_PATH;marker.parent.mkdir(parents=True)
            asset=root/rc.ASSET_PATH;asset.write_bytes(data)
            with patch.object(rc,"runtime_object",return_value=obj):
                with self.assertRaises(ValueError):rc.copy_from_mount(PINS,cache,root,dest,time.monotonic()+10)
                marker.write_bytes(rc.manifest_bytes(PINS));asset.write_bytes(b"x"*len(data))
                with self.assertRaises(ValueError):rc.copy_from_mount(PINS,cache,root,dest,time.monotonic()+10)
                self.assertFalse((dest/obj.name).exists())
                asset.write_bytes(data)
                result=rc.copy_from_mount(PINS,cache,root,dest,time.monotonic()+10)
                self.assertEqual(result["sha256"],digest)
                self.assertEqual((dest/obj.name).read_bytes(),data)
                with self.assertRaises(ValueError):rc.copy_from_mount(PINS,cache,root,dest,time.monotonic()+10)
if __name__=="__main__":unittest.main()
