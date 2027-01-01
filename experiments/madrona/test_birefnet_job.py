import os, unittest, tempfile, json, importlib.util, shutil, subprocess
from pathlib import Path
from unittest.mock import patch
import lium_job as job
import test_job

class BiRefNetSelection(unittest.TestCase):
    def setUp(self):
        names=("IMAGE_EXCEPTION","WORKLOAD","POD_PREFIX","PACKAGE_FILES","RUN_MODE","HERE","RESULTS","REMOTE","CONFIRM","QUOTE_CONFIRM","MAX_RENT_ATTEMPTS","MAX_PRICE","MIN_RAM","MIN_ALLOC_RAM","MIN_DISK","MIN_DOWN","TARGET_MINUTES","TARGET_TIER","TARGET_GPU")
        restore=patch.multiple(job,**{n:getattr(job,n) for n in names})
        restore.start();self.addCleanup(restore.stop)
        with patch.dict(os.environ,{"BIREFNET_GPU":"RTX 3060","BIREFNET_TIER":"secure"},clear=True):job.configure_birefnet()
        self.node=test_job.SafetyTests().node()|{"gpu_model":"RTX 3060","gpu_memory_gb":12,"gpu_count":1,"tier":"secure","price_per_gpu_hour":.15,"ram_gb":32,"disk_free_gb":40,"network_download_mbps":200}
    def test_exact_envelope(self):
        self.assertEqual(list(job.rejections(self.node)),[])
        self.assertEqual(job.MAX_RENT_ATTEMPTS,1);self.assertEqual(job.TARGET_MINUTES,15)
        self.assertEqual(job.MAX_PRICE,.30)
        p=job.dryrun_payload("pub","123");self.assertIs(p["dry_run"],True);self.assertEqual(p["gpu_type"],"RTX 3060")
        self.assertEqual(p["min_vram_gb"],12);self.assertEqual(p["termination_hours"],1)
        self.assertEqual(p["min_ram_gb"],16);self.assertFalse(p["enable_backups"])
        offer=job.candidate_offers({"count":1,"nodes":[self.node]})[0]
        self.assertEqual(job.provision_payload("pub","123",offer)["termination_hours"],1)
    def test_reject_incomplete_allocation(self):
        for changed in ({"gpu_memory_gb":8},{"gpu_model":"RTX 4090"},{"gpu_count":2},{"gpu_count":None},{"ram_gb":19},{"disk_free_gb":24},{"price_per_gpu_hour":.31},{"tier":"spot"},{"cuda_driver":"12.6"},{"network_download_mbps":199}):
            self.assertTrue(list(job.rejections(self.node|changed)),changed)
    def test_billable_large_image_gate(self):
        offer=self.node|{"gpu_driver":"615.71.09"}
        default=[{"docker_image":"daturaai/pytorch","docker_image_tag":job.TAG,"pre_pull":False}]
        nondefault=[{"docker_image":"daturaai/pytorch","docker_image_tag":"cuda13","pre_pull":False}]
        good={"is_cached_template":True,"docker_image_size":6491891139,"estimated_seconds":20,"is_slow_machine":False}
        for defaults,expected in [(default,True),(nondefault,False)]:
            with patch.object(job,"api",side_effect=[defaults,good]) as api:
                receipt={};job.verify_cached_image(offer,"fake",receipt)
                self.assertEqual(api.call_count,2)
                self.assertEqual(receipt["image_preflight"]["mode"],"provider_reports_cached_template")
                self.assertIs(receipt["image_preflight"]["matches_default"],expected)
                self.assertNotIn("billable_image_pull_bytes",receipt["image_preflight"])
            for change in ({"is_cached_template":False,"estimated_seconds":121},{"is_cached_template":None},{"estimated_seconds":None},{"docker_image_size":None},{"is_slow_machine":True},{"estimated_seconds":121}):
                with patch.object(job,"api",side_effect=[defaults,good|change]),self.assertRaisesRegex(RuntimeError,"not verified cached"):
                    job.verify_cached_image(offer,"fake",{})
    def test_runner_continues_after_model_failure(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t);shutil.copy(job.HERE/"run.sh",d/"run.sh")
            (d/"preflight-cuda.sh").write_text("#!/bin/sh\nexit 0\n")
            fake=d/"python";fake.write_text("""#!/bin/sh
[ "$1" != -u ] || shift
if [ "$1" = synthetic_bench.py ]; then
  echo "$3" >> calls
  [ "$3" != v2-lite ] || exit 17
fi
exit 0
""")
            fake.chmod(0o755)
            smi=d/"nvidia-smi";smi.write_text("#!/bin/sh\necho sample\n");smi.chmod(0o755)
            result=subprocess.run(["bash",str(d/"run.sh"),"cuda","RTX 3060"],env=os.environ|{"PATH":str(d)+":"+os.environ["PATH"]},capture_output=True,timeout=10)
            self.assertNotEqual(result.returncode,0)
            self.assertEqual((d/"calls").read_text().splitlines(),["v2-lite","v1","isnet"])
            self.assertIn(b"model=v2-lite exit=17",result.stdout)
    def test_native_alternative_is_not_allocation_proof(self):
        a,b=("00000000-0000-4000-8000-000000000001","00000000-0000-4000-8000-000000000002")
        feed={"count":2,"nodes":[self.node|{"id":a},self.node|{"id":b,"tier":"spot"}]}
        reply={"success":True,"dry_run":True,"pod_id":None,"selected_executor":{"id":b},"price_per_hour":.15,
               "alternatives_considered":[{"id":a,"price_per_hour":.15}]}
        with patch.object(job,"TARGET_TIER","spot"),patch.object(job,"api",side_effect=[{"count":2,"nodes":[self.node|{"id":a,"tier":"spot"},self.node|{"id":b,"tier":"secure"}]},reply,[]]), self.assertRaisesRegex(RuntimeError,"no provider-confirmed exact GPU"):
            job.select_live_offer("pub","123",1,set(),"key")
    def test_secure_exact_quote_rejects_bad_allocation_and_cost(self):
        node="00000000-0000-4000-8000-000000000001"
        feed={"count":1,"nodes":[self.node|{"id":node,"gpu_driver":"615.71.09"}]}
        q={"executor_id":node,"gpu_count":1,"hours":1,"price_per_hour":.15,"total_usd":.15,"lines":[{"item":"compute","unit":"hour","rate_usd":.15,"quantity":1,"amount_usd":.15}],"allocation":{"share":1.0,"ram_gb":24,"local_volume_gb":40,"storage_gb":40}}
        good={"is_cached_template":True,"docker_image_size":6491891139,"estimated_seconds":20,"is_slow_machine":False}
        default=[{"docker_image":"daturaai/pytorch","docker_image_tag":job.TAG,"pre_pull":False}]
        with patch.object(job,"api",side_effect=[feed,q,default,good,[]]) as api:
            receipt={};offer=job.select_live_offer("pub","123",1,set(),"key",receipt)
            self.assertEqual(offer["id"],node);self.assertEqual(receipt["exact_node_quote"]["total_usd"],.15)
            self.assertIn(f"/executors/{node}/quote?",api.call_args_list[1].args[0])
            self.assertTrue(all(len(x.args)==1 for x in api.call_args_list))
        for changed in ({"executor_id":"00000000-0000-4000-8000-000000000002"},{"gpu_count":2},{"hours":.25},{"total_usd":.31},{"price_per_hour":.31},{"lines":[]},{"allocation":None},{"allocation":q["allocation"]|{"ram_gb":15}},{"allocation":q["allocation"]|{"storage_gb":None}}):
            with patch.object(job,"api",side_effect=[feed,q|changed]) as api,self.assertRaisesRegex(RuntimeError,"no exact secure GPU quote"):
                job.select_live_offer("pub","123",1,set(),"key",{})
            self.assertEqual(api.call_count,2)
        with patch.object(job,"api",side_effect=[feed,q,default,good|{"is_cached_template":False,"estimated_seconds":121}]),self.assertRaisesRegex(RuntimeError,"no exact secure GPU quote"):
            job.select_live_offer("pub","123",1,set(),"key",{})
    def test_exception_must_be_named_in_this_launch(self):
        self.assertFalse(job.IMAGE_EXCEPTION);plain=(job.CONFIRM,job.QUOTE_CONFIRM)
        for value in ("","cached only"):
            with patch.dict(os.environ,{"IMAGE_START":value}):job.allow_image_exception()
            self.assertFalse(job.IMAGE_EXCEPTION);self.assertEqual((job.CONFIRM,job.QUOTE_CONFIRM),plain)
        with patch.dict(os.environ,{"IMAGE_START":"yes"}),self.assertRaisesRegex(SystemExit,"no rent"):job.allow_image_exception()
        with patch.dict(os.environ,{"IMAGE_START":"owner exception 120s"}),patch.object(job,"TARGET_TIER","spot"),self.assertRaisesRegex(SystemExit,"no rent"):job.allow_image_exception()
        text=(Path(job.__file__).resolve().parents[2]/".github/workflows/birefnet-gpu.yml").read_text()
        self.assertIn("default: 'cached only'",text);self.assertEqual(text.count("IMAGE_START: ${{ inputs.image_start }}"),2)
        self.assertEqual(text.count("inputs.image_start == 'owner exception 120s' && ' image exception 120s' || ''"),2)
    def test_image_exception_and_allocation_diagnostics(self):
        node="00000000-0000-4000-8000-000000000001"
        feed={"count":1,"nodes":[self.node|{"id":node,"gpu_driver":"615.71.09"}]}
        full={"share":1.0,"ram_gb":24,"local_volume_gb":40,"storage_gb":40}
        q={"executor_id":node,"gpu_count":1,"hours":1,"price_per_hour":.15,"total_usd":.15,"lines":[{"item":"compute","unit":"hour","rate_usd":.15,"quantity":1,"amount_usd":.15}],"allocation":full}
        default=[{"docker_image":"daturaai/pytorch","docker_image_tag":job.TAG,"pre_pull":False}]
        missing={"is_cached_template":False,"docker_image_size":6491891139,"estimated_seconds":60,"is_slow_machine":False}
        # Strict by default, accepted only when this launch names the exception.
        with patch.object(job,"api",side_effect=[feed,q,default,missing]),self.assertRaisesRegex(RuntimeError,"no exact secure GPU quote"):
            job.select_live_offer("pub","123",1,set(),"key",{})
        with patch.dict(os.environ,{"BIREFNET_GPU":"RTX 3060","BIREFNET_TIER":"secure","IMAGE_START":"owner exception 120s"},clear=True):job.allow_image_exception()
        self.assertTrue(job.CONFIRM.endswith("max $0.30 image exception 120s"))
        receipt={}
        with patch.object(job,"api",side_effect=[feed,q,default,missing,[]]):offer=job.select_live_offer("pub","123",1,set(),"key",receipt)
        row=receipt["image_preflight"]["exception"]
        self.assertEqual(offer["id"],node);self.assertIn("BiRefNet",row["name"]);self.assertIs(row["image_cached"],False)
        self.assertEqual((row["paid_transfer_bytes"],row["estimated_seconds"],row["boot_limit_seconds"],row["max_start_usd"]),(6491891139,60,300,.0125))
        gate=receipt["cold_gate"];self.assertTrue(gate["allow_paid_pod"]);self.assertEqual(gate["image_start_exception"]["image_cached"],False)
        self.assertEqual((gate["bytes_by_source"]["cold"],gate["reserve_seconds"]),(job.BIREFNET_COLD_BYTES,720))
        self.assertLessEqual(gate["paid_transfer_budget_seconds"]+720,900)
        # The same evidence is worth nothing when strict, for another node or when old.
        self.assertIsNotNone(job.image_evidence(offer,receipt));self.assertIsNone(job.image_evidence(offer|{"id":"00000000-0000-4000-8000-000000000002"},receipt))
        old=(job.dt.datetime.now(job.dt.timezone.utc)-job.dt.timedelta(seconds=job.IMAGE_EVIDENCE_S+5)).isoformat()
        for bad in (receipt["image_preflight"]|{"checked_utc":old},None):
            with self.assertRaisesRegex(RuntimeError,"cold transfer gate refused"):job.cold_gate(offer,{"image_preflight":bad})
        with patch.object(job,"IMAGE_EXCEPTION",False),self.assertRaisesRegex(RuntimeError,"cold transfer gate refused"):job.cold_gate(offer,receipt)
        for change in ({"estimated_seconds":121},{"estimated_seconds":None},{"is_slow_machine":True},{"is_slow_machine":None},{"docker_image_size":1},{"is_cached_template":None}):
            with patch.object(job,"api",side_effect=[feed,q,default,missing|change]),self.assertRaisesRegex(RuntimeError,"no exact secure GPU quote"):
                job.select_live_offer("pub","123",1,set(),"key",{})
        for change,failed in (({"ram_gb":15},["ram_gb"]),({"storage_gb":None},["storage_gb"]),({"share":.5},["share"]),({"local_volume_gb":"PRIVATE"},["local_volume_gb"])):
            receipt={}
            with patch.object(job,"api",side_effect=[feed,q|{"allocation":full|change}]),self.assertRaisesRegex(RuntimeError,"no exact secure GPU quote"):
                job.select_live_offer("pub","123",1,set(),"key",receipt)
            row=receipt["exact_node_quote_candidates"][0]
            self.assertEqual(row["allocation"]["failed"],failed);self.assertEqual(row["allocation"]["needed"]["ram_gb"],16);self.assertNotIn("PRIVATE",json.dumps(receipt))
    def test_paid_entry_asks_again_right_before_the_rent_request(self):
        node="00000000-0000-4000-8000-000000000001"
        estimate={"is_cached_template":False,"docker_image_size":6491891139,"estimated_seconds":60,"is_slow_machine":False}
        quote={"executor_id":node,"gpu_count":1,"hours":1,"price_per_hour":.15,"total_usd":.15,"lines":[{"item":"compute","unit":"hour","rate_usd":.15,"quantity":1,"amount_usd":.15}],"allocation":{"share":1.0,"ram_gb":24,"local_volume_gb":40,"storage_gb":40}}
        def run(*answers):
            asked=[];answers=iter(answers)
            def reply(path,*args,**kwargs):
                asked.append(path)
                if path=="/templates":return [{"id":job.TEMPLATE,"docker_image":"daturaai/pytorch","docker_image_tag":job.TAG}]
                if path=="/public/v1/nodes":return {"count":1,"nodes":[self.node|{"id":node,"gpu_driver":"615.71.09"}]}
                if path.startswith("/executors/default-docker-image"):return [{"docker_image":"other"}]
                if path.startswith("/executors/deployment-estimate"):return estimate|next(answers)
                if "/quote?" in path:return quote
                if path.endswith("/rent"):raise RuntimeError("stop at the paid request")
                return []
            keygen=lambda cmd,**kwargs:Path(cmd[-1]+".pub").write_text("ssh-ed25519 fake")
            with tempfile.TemporaryDirectory() as d,patch.object(job,"RESULTS",Path(d)),patch.object(job,"checked_context",return_value=("123","key")),patch.object(job,"IMAGE_EXCEPTION",True),\
                 patch.object(job,"api",side_effect=reply),patch.object(job.subprocess,"run",side_effect=keygen),patch.object(job.signal,"signal"),patch.object(job.time,"sleep"),patch("builtins.print"):
                with self.assertRaises(RuntimeError) as stop:job.main()
                return str(stop.exception),asked,json.loads((Path(d)/"controller.json").read_text())
        for change in ({"estimated_seconds":121},{"is_slow_machine":True}):
            error,asked,receipt=run({},change)
            self.assertIn("no rent",error);self.assertEqual(len([x for x in asked if "deployment-estimate" in x]),2);self.assertFalse([x for x in asked if x.endswith("/rent")]);self.assertEqual(receipt["attempts"],[])
        error,asked,receipt=run({},{})
        rent=[i for i,x in enumerate(asked) if x.endswith("/rent")];self.assertEqual(len(rent),1,error)
        self.assertTrue(asked[rent[0]-1].startswith("/executors/deployment-estimate"))
        self.assertTrue(receipt["cold_gate"]["allow_paid_pod"]);self.assertEqual(receipt["cold_gate"]["image_start_exception"]["paid_transfer_bytes"],6491891139)
    def test_direct_quote_redacted_failure_diagnostics(self):
        a,b="00000000-0000-4000-8000-000000000001","00000000-0000-4000-8000-000000000002"
        feed={"count":2,"nodes":[self.node|{"id":a,"gpu_driver":"615.71.09"},self.node|{"id":b,"gpu_driver":"615.71.09"}]}
        for status in (401,403):
            receipt={}
            with patch.object(job,"api",side_effect=[feed,job.LiumAPIError(status,"GET")]) as api,patch("builtins.print") as out,self.assertRaises(job.LiumAPIError):
                job.select_live_offer("pub","123",1,set(),"key",receipt)
            self.assertEqual(api.call_count,2);self.assertEqual(receipt["exact_node_quote_candidates"][0]["http_status"],status)
            self.assertTrue(any("Exact read-only node quote candidates" in str(x) for x in out.call_args_list))
        receipt={}
        with patch.object(job,"api",side_effect=[feed,job.LiumAPIError(404,"GET"),job.LiumAPIError(503,"GET")]) as api,patch("builtins.print") as out,self.assertRaisesRegex(RuntimeError,"no exact secure"):
            job.select_live_offer("pub","123",1,set(),"key",receipt)
        self.assertEqual([x["http_status"] for x in receipt["exact_node_quote_candidates"]],[404,503])
        self.assertEqual(api.call_count,3);self.assertTrue(any("Exact read-only node quote candidates" in str(x) for x in out.call_args_list))
        for err,expected in [(RuntimeError("remote PRIVATE_TEXT"),"RuntimeError"),(RuntimeError("compute line unverified"),"compute line unverified")]:
            receipt={}
            with patch.object(job,"api",side_effect=[feed,err,err]),patch("builtins.print") as out,self.assertRaisesRegex(RuntimeError,"no exact secure"):
                job.select_live_offer("pub","123",1,set(),"key",receipt)
            self.assertEqual(receipt["exact_node_quote_candidates"][0]["reason"],expected)
            self.assertNotIn("PRIVATE_TEXT",str(out.call_args_list))
    def test_validator_rejects_cpu_and_wrong_input(self):
        spec=importlib.util.spec_from_file_location("validator", job.HERE/"validate.py")
        v=importlib.util.module_from_spec(spec);spec.loader.exec_module(v)
        with tempfile.TemporaryDirectory() as t:
            d=Path(t)
            hw={"passed":True,"cuda_probe":True,"expected_gpu":"RTX 3060","actual_gpu":"NVIDIA GeForce RTX 3060","cuda":"12.8","torch":"2.11.0+cu128","compute_capability":[8,6],"actual_ram_bytes":32*1024**3,"available_ram_bytes":24*1024**3,"free_disk_bytes":40_000_000_000,"vram_mib":12288,"free_vram_mib":11800}
            (d/"resources.json").write_text(json.dumps(hw));(d/"gpu.csv").write_text("sample")
            rows=[{"case":i,"round":j,"iou":.9,"mae":.1,"boundary_f1_2px":.8,"e2e_s":.2} for i in range(6) for j in range(3)]
            for model,digest in v.PINS.items():
                engine={"engine":"ONNX Runtime 1.26.0","providers":["CUDAExecutionProvider"],"kernel_provider_counts":{"CUDAExecutionProvider":42},"timing_profiling_enabled":False,"profile_forwards":1,"cpu_heavy_ops":[]} if model=="v2-lite" else {"engine":"PyTorch 2.11.0+cu128","device":"cuda","gpu_name":"NVIDIA GeForce RTX 3060","peak_allocated_bytes":100000}
                r={"status":"passed","failure":None,"model":model,"device":"cuda","sha256":digest,"input_hashes":v.HASHES,"cases":6,"warmups":3,"rounds":3,"rows":rows,"engine":engine}
                (d/(model+".json")).write_text(json.dumps(r))
            v.validate(d,"RTX 3060")
            p=d/"v2-lite.json";r=json.loads(p.read_text());r["device"]="cpu";p.write_text(json.dumps(r))
            with self.assertRaises(ValueError):v.validate(d,"RTX 3060")
            r["device"]="cuda";r["input_hashes"]=[];p.write_text(json.dumps(r))
            with self.assertRaises(ValueError):v.validate(d,"RTX 3060")
            r["input_hashes"]=v.HASHES;r["status"]="failed";p.write_text(json.dumps(r))
            with self.assertRaises(ValueError):v.validate(d,"RTX 3060")
            r["status"]="passed";r["engine"]["cpu_heavy_ops"]=["MatMul"];p.write_text(json.dumps(r))
            with self.assertRaises(ValueError):v.validate(d,"RTX 3060")
    def test_protected_dispatch_scope(self):
        env={"CONFIRM":job.CONFIRM,"GITHUB_REPOSITORY":"ILayZ/gpu-lab","GITHUB_REF":"refs/heads/main","GITHUB_RUN_ATTEMPT":"1","GITHUB_RUN_ID":"321","GITHUB_WORKFLOW_REF":"ILayZ/gpu-lab/.github/workflows/birefnet-gpu.yml@refs/heads/main","GITHUB_EVENT_NAME":"workflow_dispatch","GITHUB_ACTOR":"ILayZ","GITHUB_TRIGGERING_ACTOR":"ILayZ","LIUM_API_KEY":"fake"}
        with patch.dict(os.environ,env,clear=True):self.assertEqual(job.checked_context(),("321","fake"))
        for k,bad in (("GITHUB_REF","refs/heads/dev"),("GITHUB_WORKFLOW_REF","ILayZ/gpu-lab/.github/workflows/qwen4-gpu.yml@refs/heads/main"),("GITHUB_RUN_ATTEMPT","2"),("CONFIRM","wrong")):
            with patch.dict(os.environ,env|{k:bad},clear=True),self.assertRaises(SystemExit):job.checked_context()

if __name__=="__main__":unittest.main()
