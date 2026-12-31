import datetime as dt
import io
import json
import os
from pathlib import Path
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import lium_job as job
import test_job


class QwenSelection(unittest.TestCase):
    def setUp(self):
        names=('WORKLOAD','POD_PREFIX','PACKAGE_FILES','RUN_MODE','HERE','RESULTS','REMOTE','CONFIRM','QUOTE_CONFIRM','MAX_RENT_ATTEMPTS','MAX_PRICE','MIN_RAM','MIN_ALLOC_RAM','MIN_DISK','MIN_DOWN','TARGET_MINUTES','TARGET_TIER')
        restore=patch.multiple(job,**{n:getattr(job,n) for n in names});restore.start();self.addCleanup(restore.stop)
        with patch.dict(os.environ,{'QWEN_TIER':'secure','QWEN_MINUTES':'30'},clear=True):job.configure_qwen()
        self.node=test_job.SafetyTests().node()|{'tier':'secure','price_per_gpu_hour':.30,'ram_gb':55,'disk_free_gb':100,'network_download_mbps':300}

    def test_price_tier_resources_and_quote(self):
        self.assertEqual(job.MAX_RENT_ATTEMPTS,1);self.assertEqual(job.TARGET_MINUTES,30)
        self.assertEqual(job.pod_name('123'),'qwen4-bench-123')
        self.assertTrue(all((job.HERE/p).is_file() for p in job.PACKAGE_FILES))
        def offers(node): return job.candidate_offers({'count':1,'nodes':[node]})
        offer=offers(self.node)[0]
        for field,value in [('tier','spot'),('price_per_gpu_hour',.301),('ram_gb',54.7),('disk_free_gb',99),('network_download_mbps',None),('network_download_mbps',299)]:
            self.assertEqual(offers(self.node|{field:value}),[])
        payload=job.dryrun_payload('pub','123');self.assertTrue(payload['dry_run']);self.assertEqual(payload['min_ram_gb'],54);self.assertEqual(job.MIN_RAM,55);self.assertEqual(job.MIN_ALLOC_RAM,54);self.assertEqual(payload['min_disk_gb'],100);self.assertEqual(payload['min_download_mbps'],300);self.assertEqual(payload['max_price_per_gpu_hour'],.30)
        paid=job.provision_payload('pub','123',offer);self.assertEqual(paid['expected_price_per_gpu_hour'],.29);self.assertEqual(paid['termination_hours'],1);self.assertFalse(paid['move_on_failed_start'])
        self.assertFalse(job.valid_price(.301))

    def test_context_isolated_and_wrong_name_guard(self):
        env={'CONFIRM':job.CONFIRM,'GITHUB_REPOSITORY':'ILayZ/gpu-lab','GITHUB_REF':'refs/heads/main','GITHUB_RUN_ATTEMPT':'1','GITHUB_RUN_ID':'123','GITHUB_WORKFLOW_REF':'ILayZ/gpu-lab/.github/workflows/qwen4-gpu.yml@refs/heads/main','GITHUB_EVENT_NAME':'workflow_dispatch','GITHUB_ACTOR':'ILayZ','GITHUB_TRIGGERING_ACTOR':'ILayZ','LIUM_API_KEY':'fake'}
        with patch.dict(os.environ,env,clear=True):self.assertEqual(job.checked_context()[0],'123')
        with patch.object(job,'api') as api:
            with patch.dict(os.environ,env|{'GITHUB_WORKFLOW_REF':'wrong'},clear=True),self.assertRaises(SystemExit):job.main()
            for wrong in ({'GITHUB_REPOSITORY':'ILayZ/lumine2-fnaf'}, {'GITHUB_WORKFLOW_REF':'ILayZ/lumine2-fnaf/.github/workflows/qwen4-gpu.yml@refs/heads/main'}):
                with patch.dict(os.environ,env|wrong,clear=True),self.assertRaises(SystemExit):job.main()
            self.assertEqual(job.delete_and_verify('fake','123e4567-e89b-12d3-a456-426614174000','aloma-bench-123'),'identity_mismatch_check_dashboard')
            api.assert_not_called()

    def test_forward_price_guard_before_boot_ready_and_full_ttl(self):
        now=dt.datetime.now(dt.timezone.utc); hard_end=now+dt.timedelta(hours=1)
        row={'status':'PENDING','price':None,'pending_price':.31,'price_change_effective_at':(now+dt.timedelta(minutes=40)).isoformat()}
        with self.assertRaisesRegex(RuntimeError,'price increase overlaps rental'):job.check_price(row,hard_end)
        with self.assertRaisesRegex(RuntimeError,'price increase overlaps rental'):job.check_price({'status':'PENDING','price':None,'intro_normal_price':.31,'intro_ends_at':now.isoformat()},hard_end)
        with self.assertRaisesRegex(RuntimeError,'invalid future billed hourly rate'):job.check_price(row|{'pending_price':float('nan')},hard_end)
        self.assertIsNone(job.check_price(row|{'price_change_effective_at':(hard_end+dt.timedelta(seconds=1)).isoformat()},hard_end))
        self.assertIsNone(job.check_price({'status':'PENDING','price':None,'pending_price':.30},hard_end))


    def test_tier_pending_is_narrow_and_never_runnable(self):
        pod="123e4567-e89b-12d3-a456-426614174000"; name=job.pod_name("123")
        row={"id":pod,"executor_id":test_job.NODE,"pod_name":name,"gpu_count":"1","status":"PENDING"}
        # Every unpopulated value waits only during known boot states.
        for value,field in [(None,"missing"),("","blank"),(" \t","blank")]:
            for state in job.BOOT_STATES:
                with self.subTest(value=value,state=state), tempfile.TemporaryDirectory() as d,patch.object(job,"RESULTS",Path(d)):
                    receipt={}
                    self.assertFalse(job.validate_rented_identity(row|{"rental_tier":value,"status":state},pod,test_job.NODE,name,"secure",receipt))
                    self.assertEqual(receipt["identity_check"]["result"],"rental_tier_pending")
                    self.assertEqual(receipt["identity_check"]["tier_field"],field)
                    self.assertTrue(receipt["identity_check"]["rental_tier_pending"])
        for value,field in [(None,"missing"),("","blank"),(" \t","blank"),("UNKNOWN_PRIVATE","invalid_string"),(" secure ","invalid_string"),(True,"invalid_type"),({},"invalid_type"),("spot","recognized")]:
            # Unknown or conflicting never waits; even missing/blank fails at RUNNING.
            states=("RUNNING",) if field in ("missing","blank") else ("PENDING","RUNNING")
            for state in states:
                with self.subTest(value=value,state=state),tempfile.TemporaryDirectory() as d,patch.object(job,"RESULTS",Path(d)):
                    receipt={}
                    with self.assertRaisesRegex(RuntimeError,"rental_tier_mismatch"):
                        job.validate_rented_identity(row|{"rental_tier":value,"status":state},pod,test_job.NODE,name,"secure",receipt)
                    self.assertEqual(receipt["identity_check"]["tier_field"],field)
                    self.assertNotIn("UNKNOWN_PRIVATE",json.dumps(receipt))
        with tempfile.TemporaryDirectory() as d,patch.object(job,"RESULTS",Path(d)):
            receipt={}
            self.assertFalse(job.validate_rented_identity(row,pod,test_job.NODE,name,"secure",receipt))
            with self.assertRaisesRegex(RuntimeError,"gpu_count_mismatch_or_invalid"):
                job.validate_rented_identity(row|{"gpu_count":"2"},pod,test_job.NODE,name,"secure",receipt)
            self.assertTrue(job.validate_rented_identity(row|{"status":"RUNNING","rental_tier":"SECURE"},pod,test_job.NODE,name,"secure",receipt))

    def test_paid_context_mock_full_lifecycle(self):
        pod="123e4567-e89b-12d3-a456-426614174000"
        name=job.pod_name("123")
        row=dict(id=pod,pod_name=name,executor_id=test_job.NODE,gpu_count="1",status="RUNNING",rental_tier="secure",price=.30,
                 ssh_connect_cmd="ssh -p 40100 root@85.247.15.144",removal_scheduled_at=dt.datetime.now(dt.timezone.utc).isoformat())
        template=dict(id=job.TEMPLATE,docker_image="daturaai/pytorch",docker_image_tag=job.TAG)
        quote=test_job.SafetyTests().quote();quote['price_per_hour']=.30
        pending=row|{"status":"PENDING","rental_tier":" ","price":None}
        replies=[[template],[],{"count":1,"nodes":[self.node]},quote,[],{"success":True,"pod_id":pod},pending,{},pending,row,{},[],{"pod_id":pod,"removed":True}]
        env={'CONFIRM':job.CONFIRM,'GITHUB_REPOSITORY':'ILayZ/gpu-lab','GITHUB_REF':'refs/heads/main','GITHUB_RUN_ATTEMPT':'1','GITHUB_RUN_ID':'123','GITHUB_WORKFLOW_REF':'ILayZ/gpu-lab/.github/workflows/qwen4-gpu.yml@refs/heads/main','GITHUB_EVENT_NAME':'workflow_dispatch','GITHUB_ACTOR':'ILayZ','GITHUB_TRIGGERING_ACTOR':'ILayZ','LIUM_API_KEY':'fake'}
        def fake_run(cmd,**kwargs):
            if cmd[0]=='ssh':
                evidence=json.loads((Path(d)/'controller.json').read_text())['identity_check']
                self.assertEqual((evidence['result'],evidence['observed_status'],evidence['observed_tier']),('identity_confirmed','RUNNING','secure'))
            if cmd[0]=='ssh-keygen':Path(cmd[-1]+'.pub').write_text('ssh-ed25519 fake')
            elif 'mkdir -p' in cmd[-1]:
                self.assertEqual(json.loads((Path(d)/'controller.json').read_text())['identity_check']['observed_tier'],'secure')
                with tarfile.open(fileobj=io.BytesIO(kwargs['input']),mode='r:gz') as t:self.assertEqual(t.getnames(),list(job.PACKAGE_FILES))
            elif 'tar -czf' in cmd[-1]:kwargs['stdout'].write(test_job.results_archive({'qwen-report.json':b'{}'}))
            return type('Result',(),{'returncode':0})()
        def fake_popen(cmd,**kwargs):
            self.assertRegex(cmd[-1],r'run.sh cuda [0-9]+$');return test_job.FakeRun(0)
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,env,clear=True):
            with patch.object(job,'RESULTS',Path(d)),patch.object(job,'api',side_effect=replies) as api,patch.object(job.subprocess,'run',side_effect=fake_run),patch.object(job.subprocess,'Popen',side_effect=fake_popen),patch.object(job,'validate_qwen_results') as validate,patch.object(job.signal,'signal'),patch.object(job.time,'sleep'):
                job.main();validate.assert_called_once_with(Path(d))
                receipt=json.loads((Path(d)/'controller.json').read_text());self.assertEqual(receipt['state'],'finished');self.assertEqual(receipt['cleanup'],'verified_absent');self.assertEqual(receipt['target_minutes'],30);self.assertEqual(receipt['price_cap_usd_per_hour'],.30);self.assertEqual(receipt['max_requested_hours'],1);self.assertLessEqual(receipt['price_cap_usd_per_hour']*receipt['max_requested_hours'],.30)
                rents=[c for c in api.call_args_list if c.args[0].endswith('/rent')];self.assertEqual(len(rents),1);self.assertEqual(rents[0].args[2]['expected_price_per_gpu_hour'],.29)
                schedule=[c for c in api.call_args_list if c.args[0].endswith('/schedule-removal')];self.assertEqual(len(schedule),1)
                self.assertAlmostEqual((job.utc(schedule[0].args[2]['removal_scheduled_at'])-job.utc(receipt['request_utc'])).total_seconds(),24*60)
                self.assertTrue(any(c.args[:2]==(f'/pods/{pod}?expected_name={name}','DELETE') for c in api.call_args_list))


    def test_pending_price_after_target_before_ttl_deletes_without_ssh(self):
        pod="123e4567-e89b-12d3-a456-426614174000"; name=job.pod_name("123"); now=dt.datetime.now(dt.timezone.utc)
        row=dict(id=pod,pod_name=name,executor_id=test_job.NODE,gpu_count="1",status="PENDING",rental_tier=" ",price=None,pending_price=.31,price_change_effective_at=(now+dt.timedelta(minutes=40)).isoformat(),removal_scheduled_at=now.isoformat())
        template=dict(id=job.TEMPLATE,docker_image="daturaai/pytorch",docker_image_tag=job.TAG)
        quote=test_job.SafetyTests().quote();quote['price_per_hour']=.30
        replies=[[template],[],{"count":1,"nodes":[self.node]},quote,[],{"success":True,"pod_id":pod},row,{},row,{},[],{"pod_id":pod,"removed":True}]
        env={'CONFIRM':job.CONFIRM,'GITHUB_REPOSITORY':'ILayZ/gpu-lab','GITHUB_REF':'refs/heads/main','GITHUB_RUN_ATTEMPT':'1','GITHUB_RUN_ID':'123','GITHUB_WORKFLOW_REF':'ILayZ/gpu-lab/.github/workflows/qwen4-gpu.yml@refs/heads/main','GITHUB_EVENT_NAME':'workflow_dispatch','GITHUB_ACTOR':'ILayZ','GITHUB_TRIGGERING_ACTOR':'ILayZ','LIUM_API_KEY':'fake'}
        def keygen(cmd,**kwargs):
            self.assertEqual(cmd[0],'ssh-keygen');Path(cmd[-1]+'.pub').write_text('ssh-ed25519 fake')
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,env,clear=True):
            with patch.object(job,'RESULTS',Path(d)),patch.object(job,'api',side_effect=replies) as api,patch.object(job.subprocess,'run',side_effect=keygen),patch.object(job.subprocess,'Popen') as popen,patch.object(job.signal,'signal'),patch.object(job.time,'sleep'):
                with self.assertRaisesRegex(RuntimeError,'price increase overlaps rental'):job.main()
                popen.assert_not_called();receipt=json.loads((Path(d)/'controller.json').read_text());self.assertEqual(receipt['cleanup'],'verified_absent')
                self.assertEqual(len([c for c in api.call_args_list if c.args[0].endswith('/rent')]),1)
                self.assertTrue(any(c.args[:2]==(f'/pods/{pod}?expected_name={name}','DELETE') for c in api.call_args_list))

    def test_empty_tier_boot_expiry_and_missing_running_abort_without_ssh(self):
        pod="123e4567-e89b-12d3-a456-426614174000"; name=job.pod_name("123"); now=dt.datetime.now(dt.timezone.utc)
        template=dict(id=job.TEMPLATE,docker_image="daturaai/pytorch",docker_image_tag=job.TAG)
        quote=test_job.SafetyTests().quote();quote['price_per_hour']=.30
        for state,value,price,error in [("PENDING"," ",.30,"boot failed or exceeded"),("RUNNING",None,.30,"rental_tier_mismatch"),("PENDING","unknown",.30,"rental_tier_mismatch"),("RUNNING","secure",None,"unexpected billed hourly rate")]:
            row=dict(id=pod,pod_name=name,executor_id=test_job.NODE,gpu_count="1",status=state,rental_tier=value,price=price,removal_scheduled_at=now.isoformat())
            replies=[[template],[],{"count":1,"nodes":[self.node]},quote,[],{"success":True,"pod_id":pod},row,{},row,{},[],{"pod_id":pod,"removed":True}]
            env={'CONFIRM':job.CONFIRM,'GITHUB_REPOSITORY':'ILayZ/gpu-lab','GITHUB_REF':'refs/heads/main','GITHUB_RUN_ATTEMPT':'1','GITHUB_RUN_ID':'123','GITHUB_WORKFLOW_REF':'ILayZ/gpu-lab/.github/workflows/qwen4-gpu.yml@refs/heads/main','GITHUB_EVENT_NAME':'workflow_dispatch','GITHUB_ACTOR':'ILayZ','GITHUB_TRIGGERING_ACTOR':'ILayZ','LIUM_API_KEY':'fake'}
            def keygen(cmd,**kwargs):
                self.assertEqual(cmd[0],'ssh-keygen');Path(cmd[-1]+'.pub').write_text('ssh-ed25519 fake')
            with self.subTest(state=state,value=value),tempfile.TemporaryDirectory() as d,patch.dict(os.environ,env,clear=True):
                with patch.object(job,'RESULTS',Path(d)),patch.object(job,'api',side_effect=replies) as api,patch.object(job.subprocess,'run',side_effect=keygen),patch.object(job.subprocess,'Popen') as popen,patch.object(job.signal,'signal'),patch.object(job.time,'sleep'),patch.object(job.time,'monotonic',side_effect=[0,1000]):
                    with self.assertRaisesRegex(RuntimeError,error):job.main()
                    popen.assert_not_called();receipt=json.loads((Path(d)/'controller.json').read_text());self.assertEqual(receipt['cleanup'],'verified_absent')
                    self.assertEqual(len([c for c in api.call_args_list if c.args[0].endswith('/rent')]),1)
                    self.assertTrue(any(c.args[:2]==(f'/pods/{pod}?expected_name={name}','DELETE') for c in api.call_args_list))


if __name__=='__main__':unittest.main()
