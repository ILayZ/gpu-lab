import datetime as dt, io, json, os, sys, tarfile, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
import lium_job as job
import test_job

VOLUME="123e4567-e89b-12d3-a456-426614174999"
NAMES=('WORKLOAD','POD_PREFIX','PACKAGE_FILES','RUN_MODE','HERE','RESULTS','REMOTE','CONFIRM','QUOTE_CONFIRM','MAX_RENT_ATTEMPTS','MAX_PRICE','MIN_RAM','MIN_ALLOC_RAM','MIN_DISK','MIN_DOWN','TARGET_MINUTES','TARGET_TIER','TARGET_GPU','VOLUME_ID','SOURCE_RUN')

class FillJob(unittest.TestCase):
    def setUp(self):
        keep=patch.multiple(job,**{n:getattr(job,n) for n in NAMES});keep.start();self.addCleanup(keep.stop)
        with patch.dict(os.environ,{'FILL_GPU':'RTX 3060','FILL_TIER':'secure'},clear=True):job.configure_cache_fill()
        reads=patch.dict(os.environ,{'LIUM_CACHE_ACCOUNT_READ_KEY':'account-read'});reads.start();self.addCleanup(reads.stop)
        self.real=job.HERE;d=tempfile.TemporaryDirectory();self.addCleanup(d.cleanup);self.dir=Path(d.name)
        self.made={'state':'uploading','fill':'pod','source_run':'123','volume_id':VOLUME,'name':'n','description':'d','created_at':'2027-01-01T00:00:00'}
        self.row={'id':VOLUME,'name':'n','description':'d','created_at':'2027-01-01T00:00:00','pod':None};self.save(self.made)
        self.node=test_job.SafetyTests().node()|{'gpu_model':'RTX 3060','gpu_memory_gb':12,'tier':'secure','price_per_gpu_hour':.08,'ram_gb':16,'disk_free_gb':60,'network_download_mbps':300,'network_upload_mbps':300,'gpu_count':1}
    def lium(self,rows,pods=()):
        return lambda path,**kw:rows if path=='/volumes' else list(pods)
    def save(self,made):(self.dir/'cache-receipt.json').write_text(json.dumps(made))
    def test_cheap_node_needs_speed_both_ways(self):
        self.assertEqual(list(job.rejections(self.node)),[])
        for change,reason in [({'gpu_model':'RTX 4090'},'model'),({'network_upload_mbps':299},'network'),({'network_upload_mbps':None},'network'),({'network_download_mbps':299},'network'),({'price_per_gpu_hour':.21},'price'),({'tier':'spot'},'tier'),({'disk_free_gb':59},'disk'),({'gpu_count':2},'disk_share')]:
            with self.subTest(change=change):self.assertIn(reason,list(job.rejections(self.node|change)))
    def test_volume_comes_only_from_this_runs_receipt(self):
        with patch.object(job,'HERE',self.dir),patch.dict(os.environ,{'GITHUB_RUN_ID':'123'}):
            job.use_created_volume();self.assertEqual(job.VOLUME_ID,VOLUME)
            with patch.object(job,'api',side_effect=self.lium([self.row])) as api:r={};job.verify_cache('k',r);self.assertEqual(r['cache']['state'],'new_volume');self.assertEqual({c.kwargs['key'] for c in api.call_args_list},{'account-read'})
            for pods in ([{'id':'p','pod_name':'other','volume':{'id':VOLUME}}],[{'id':'p','pod_name':'other'}],[{'id':'p','pod_name':'other','volume':{}}],[{'id':'p','pod_name':'other','volume':'x'}]):
                with patch.object(job,'api',side_effect=self.lium([self.row],pods)),self.assertRaisesRegex(RuntimeError,'no rent'):job.verify_cache('k',{})
            for rows in ([],[self.row|{'pod':{'id':'p'}}],[self.row|{'description':'x'}],[self.row|{'created_at':'x'}],{}):
                with patch.object(job,'api',side_effect=self.lium(rows)),self.assertRaisesRegex(RuntimeError,'no rent'):job.verify_cache('k',{})
            for change in ({'state':'ready'},{'state':'failed'},{'source_run':'9'},{'fill':None}):
                self.save(self.made|change)
                with patch.object(job,'api') as api,self.assertRaisesRegex(RuntimeError,'no rent'):job.verify_cache('k',{})
                api.assert_not_called()
            (self.dir/'cache-receipt.json').unlink()
            with self.assertRaises(SystemExit):job.use_created_volume()
    def test_mock_full_rental_mounts_the_volume_and_removes_the_pod(self):
        pod="123e4567-e89b-12d3-a456-426614174000";name=job.pod_name("123")
        row=dict(id=pod,pod_name=name,executor_id=test_job.NODE,gpu_count="1",status="RUNNING",rental_tier="secure",price=.08,volume={'id':VOLUME},ssh_connect_cmd="ssh -p 40100 root@85.247.15.144",removal_scheduled_at=dt.datetime.now(dt.timezone.utc).isoformat())
        template=dict(id=job.TEMPLATE,docker_image="daturaai/pytorch",docker_image_tag=job.TAG);quote=test_job.SafetyTests().quote();quote['price_per_hour']=.08
        replies=iter([[template],[],{"count":1,"nodes":[self.node]},quote,[],{"success":True,"pod_id":pod},row,{},row,{},[],{"pod_id":pod,"removed":True}]);calls=[]
        def api(path,method="GET",body=None,key=None,idem=None):
            calls.append((method,path,body))
            # The account-wide check has its own key; everything else is scripted.
            if key=='account-read':return {'/volumes':[self.row],'/pods':[]}[path]
            return next(replies)
        cache=job.load_module('model_cache',self.real/'cache.py');plan=cache.manifest(cache.read_plan(json.loads((self.real.parent/'qwen4/pins.json').read_text())))
        raw=json.dumps(plan,sort_keys=True,separators=(",",":")).encode();import hashlib
        report={"state":"filled","objects":plan["objects"],"manifest_path":f"models/{plan['model_repo']}/{plan['model_revision']}/manifest.json","manifest_sha256":hashlib.sha256(raw).hexdigest(),"total_bytes":plan["total_bytes"]+len(raw)}
        def fake_run(cmd,**kw):
            if cmd[0]=='ssh-keygen':Path(cmd[-1]+'.pub').write_text('ssh-ed25519 fake')
            elif 'mkdir -p' in cmd[-1]:
                with tarfile.open(fileobj=io.BytesIO(kw['input']),mode='r:gz') as t:self.assertEqual(t.getnames(),['run.sh','fill.py','cache.py','pins.json'])
            elif 'tar -czf' in cmd[-1]:kw['stdout'].write(test_job.results_archive({'fill-report.json':json.dumps(report).encode(),'events.jsonl':b'{}'}))
            return type('R',(),{'returncode':0})()
        def fake_popen(cmd,**kw):self.assertRegex(cmd[-1],r'/tmp/cache-fill/run.sh fill [0-9]+$');return test_job.FakeRun(0)
        env={'CONFIRM':job.CONFIRM,'GITHUB_REPOSITORY':'ILayZ/gpu-lab','GITHUB_REF':'refs/heads/main','GITHUB_RUN_ATTEMPT':'1','GITHUB_RUN_ID':'123','GITHUB_WORKFLOW_REF':'ILayZ/gpu-lab/.github/workflows/model-cache-stage.yml@refs/heads/main','GITHUB_EVENT_NAME':'workflow_dispatch','GITHUB_ACTOR':'ILayZ','GITHUB_TRIGGERING_ACTOR':'ILayZ','LIUM_API_KEY':'fake','LIUM_CACHE_ACCOUNT_READ_KEY':'account-read'}
        # The real scripts are packed from a folder that also holds the receipt.
        for f in ('run.sh','fill.py','cache.py'):(self.dir/f).write_bytes((self.real/f).read_bytes())
        (self.dir/'results').mkdir();home=self.dir
        pins=(self.real.parent/'qwen4/pins.json').read_bytes();(self.dir.parent/'qwen4').mkdir(exist_ok=True);pinned=self.dir.parent/'qwen4/pins.json';pinned.write_bytes(pins);self.addCleanup(pinned.unlink)
        with patch.dict(os.environ,env,clear=True),patch.object(job,'HERE',home),patch.object(job,'RESULTS',home/'results'),patch.object(job,'api',side_effect=api),patch.object(job.subprocess,'run',side_effect=fake_run),patch.object(job.subprocess,'Popen',side_effect=fake_popen),patch.object(job.signal,'signal'),patch.object(job.time,'sleep'):
            job.use_created_volume();job.main()
        r=json.loads((home/'results/controller.json').read_text());self.assertEqual((r['state'],r['cleanup'],r['workload'],r['price_cap_usd_per_hour'],r['target_gpu']),('finished','verified_absent','cachefill',.2,'RTX 3060'))
        rent=[b for m,p,b in calls if p.endswith('/rent')];self.assertEqual(len(rent),1);self.assertEqual(rent[0]['volume_id'],VOLUME);self.assertEqual(rent[0]['termination_hours'],1)
        dry=[b for m,p,b in calls if p.endswith('/rent-by-spec')];self.assertEqual((dry[0]['gpu_type'],dry[0]['min_vram_gb'],dry[0]['dry_run']),('RTX 3060',12,True))
if __name__=='__main__':unittest.main()
