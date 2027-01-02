import datetime as dt
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile
import uuid
import unittest
from unittest.mock import patch
import lium_job as job
import test_job


VOLUME='12345678-1234-4234-8234-123456789abc'


CREATED=dt.datetime.now(dt.timezone.utc)-dt.timedelta(hours=1)


def write_proof(folder,age=dt.timedelta(hours=1),**changes):
    """The receipt stage_lium.py leaves after a complete upload."""
    global CREATED
    CREATED=dt.datetime.now(dt.timezone.utc)-age
    plan=job.cache_manifest(); body=json.dumps(plan,sort_keys=True,separators=(',',':')).encode()
    proof={'state':'ready','source_run':'123','volume_id':VOLUME,'created_at':CREATED.isoformat(),'expires_at':(CREATED+dt.timedelta(days=7)).isoformat(),
           'manifest_path':f"models/{plan['model_repo']}/{plan['model_revision']}/manifest.json",'manifest_sha256':hashlib.sha256(body).hexdigest(),'total_bytes':plan['total_bytes']+len(body),
           'objects':[{'path':o['path'],'bytes':o['bytes'],'sha256':o['sha256'],'seconds':1.0} for o in plan['objects']]}|changes
    (folder/'cache').mkdir(exist_ok=True); (folder/'cache'/'cache-receipt.json').write_text(json.dumps(proof))


def staged(**changes):
    """Fake GET /volumes and /volumes/{id}/files of a complete staged cache."""
    plan=job.cache_manifest(); root=f"models/{plan['model_repo']}/{plan['model_revision']}/"
    files={o['path']:o['bytes'] for o in plan['objects']}|{root+'manifest.json':len(json.dumps(plan,sort_keys=True,separators=(',',':')))}|changes.pop('files',{})
    pods=changes.pop('pods',[]); created=CREATED
    def reply(path,**kwargs):
        if path=='/pods': return pods
        if path=='/volumes': return [{'id':VOLUME,'name':'cache','pod':None,'created_at':created.isoformat(),'description':'GPU Lab Qwen4 cache pilot run 123 expires after 7 days'}|changes]
        prefix=job.urllib.parse.parse_qs(path.split('?')[1])['prefix'][0]
        return {'files':[{'name':n,'size':s} for n,s in files.items() if s is not None and n.startswith(prefix) and '/' not in n[len(prefix):]]}
    return reply


def image(*without):
    """Fake free answers: nodes `without` the 6.49 GB image need ten minutes to start."""
    def reply(path,**kwargs):
        if path.startswith('/executors/default-docker-image?'): return [{'docker_image':'other'}]
        node=job.urllib.parse.parse_qs(path.split('?')[1])['executor_id'][0]
        return {'is_cached_template':node not in without,'docker_image_size':6491891139,'estimated_seconds':600 if node in without else 20,'is_slow_machine':False}
    return reply


def node_quote(price=.40,**changes):
    """Fake GET /executors/{id}/quote with a complete allocation."""
    def reply(path,**kwargs):
        return {'executor_id':path.split('/')[2],'gpu_count':1,'hours':1,'price_per_hour':price,'total_usd':price,
                'lines':[{'item':'compute','unit':'hour','rate_usd':price,'quantity':1,'amount_usd':price}],
                'allocation':{'share':1.0,'ram_gb':55,'local_volume_gb':100,'storage_gb':100}}|changes
    return reply


NODE_IMAGE={'mode':'provider_reports_cached_template','image_bytes':6491891139}
READY={'cache':{'state':'receipt_and_sizes_match','source_run':'123','bytes':32897838496}}


def with_cache(replies):
    """The scripted replies, with the free cache check answered separately."""
    rest=iter(replies); cache=staged(); state={'pods':False}
    def reply(path,*args,**kwargs):
        if path=='/volumes': state['pods']=True  # the next /pods belongs to the check
        elif path=='/pods' and state['pods']: state['pods']=False; return cache(path)
        if path.startswith('/volumes'): return cache(path)
        if path.startswith('/executors/de'): return image()(path)
        if '/quote?' in path: return node_quote()(path)
        return next(rest)
    return reply


class QwenSelection(unittest.TestCase):
    def setUp(self):
        names=('WORKLOAD','POD_PREFIX','PACKAGE_FILES','RUN_MODE','HERE','RESULTS','REMOTE','CONFIRM','QUOTE_CONFIRM','MAX_RENT_ATTEMPTS','MAX_PRICE','MIN_RAM','MIN_ALLOC_RAM','MIN_DISK','MIN_DOWN','TARGET_MINUTES','TARGET_TIER','MIN_VRAM','SETTINGS','VOLUME_ID','SOURCE_RUN','RUNTIME_SOURCE_RUN','SKIP_NODES')
        restore=patch.multiple(job,**{n:getattr(job,n) for n in names});restore.start();self.addCleanup(restore.stop)
        with patch.dict(os.environ,{'QWEN_TIER':'secure','QWEN_MINUTES':'60','QWEN_VOLUME':VOLUME,'QWEN_SOURCE_RUN':'123'},clear=True):job.configure_qwen()
        # A receipt outside the repository; everything else keeps the real folder.
        reads=patch.dict(os.environ,{'LIUM_CACHE_ACCOUNT_READ_KEY':'account-read'}); reads.start(); self.addCleanup(reads.stop)
        self.home=Path(tempfile.mkdtemp()); self.addCleanup(shutil.rmtree,self.home)
        real=job.staging_receipt
        def proof(plan):
            with patch.object(job,'HERE',self.home): return real(plan)
        reader=patch.object(job,'staging_receipt',proof); reader.start(); self.addCleanup(reader.stop)
        write_proof(self.home)
        self.node=test_job.SafetyTests().node()|{'tier':'secure','price_per_gpu_hour':.40,'ram_gb':55,'disk_free_gb':100,'network_download_mbps':300,'gpu_count':1,'gpu_driver':'595.58.03'}

    def test_the_free_quote_records_the_left_out_nodes(self):
        skipped=str(uuid.uuid4()); saved=[]
        with tempfile.TemporaryDirectory() as d,patch.object(job,'RESULTS',Path(d)),patch.object(job,'SKIP_NODES',{skipped}),patch.object(job,'checked_context',return_value=('1','k')),\
             patch.object(job,'save_receipt',side_effect=lambda receipt,path=None:saved.append(dict(receipt))),patch.object(job,'api',side_effect=RuntimeError('no network')):
            with self.assertRaises((RuntimeError,SystemExit)): job.quote_only()
        self.assertEqual(saved[0]['skipped_nodes'],[skipped])

    def test_named_nodes_are_left_out(self):
        other=self.node|{'id':str(uuid.uuid4())}; seen=[]
        def quote(nodes,*a): seen.append([n['id'] for n in nodes]); return nodes[0]
        with patch.object(job,'api',return_value={}),patch.object(job,'candidate_offers',return_value=[self.node,other]),patch.object(job,'secure_qwen_node_quote',quote),patch.object(job,'refuse_dry_run_pod'):
            job.select_live_offer('ssh',"1",1,set(),'k')
            with patch.object(job,'SKIP_NODES',{self.node['id']}):
                job.select_live_offer('ssh',"1",1,set(),'k')
                with self.assertRaisesRegex(RuntimeError,'no fresh eligible'): job.select_live_offer('ssh',"1",1,{other['id']},'k')
        self.assertEqual(seen,[[self.node['id'],other['id']],[other['id']]])
        good=self.node['id']
        for text,count in (('',0),(good,1),(f"{good}  {other['id']}",2)):
            with patch.dict(os.environ,{'QWEN_SKIP_NODES':text}): self.assertEqual(len(job.skipped_nodes()),count)
        for text in ('x',good[:8],good.upper()+'A',good+','+other['id'],' '.join(str(uuid.uuid4()) for _ in range(9))):
            with self.subTest(text=text),patch.dict(os.environ,{'QWEN_SKIP_NODES':text}),self.assertRaisesRegex(SystemExit,'no rent'): job.skipped_nodes()
        text=(Path(job.__file__).parents[2]/'.github/workflows/qwen4-gpu.yml').read_text()
        self.assertEqual(text.count('QWEN_SKIP_NODES: ${{ inputs.skip_nodes }}'),2)

    def test_proven_nodes_are_taken_first(self):
        cheap,dear=self.node|{'selected_price':.2,'selected_tier':'secure'},self.node|{'id':str(uuid.uuid4()),'selected_price':.3,'selected_tier':'secure'}
        order=lambda: [n['id'] for n in sorted([dear,cheap],key=job.offer_order)]
        self.assertEqual(order(),[cheap['id'],dear['id']])
        with patch.object(job,'PROVEN_NODES',{dear['id']}): self.assertEqual(order(),[dear['id'],cheap['id']])
        with patch.object(job,'PROVEN_NODES',{dear['id'],cheap['id']}): self.assertEqual(order(),[cheap['id'],dear['id']])  # among proven ones the price decides
        # Proven is no pass: a proven node above the price limit never becomes a candidate.
        row=self.node|{'id':str(uuid.uuid4()),'price_per_gpu_hour':job.MAX_PRICE+.01}
        with patch.object(job,'PROVEN_NODES',{row['id']}): self.assertTrue(list(job.rejections(row)))
        good=cheap['id']
        with patch.dict(os.environ,{'QWEN_PROVEN_NODES':good}):
            self.assertEqual(job.proven_nodes(),{good})
            with patch.object(job,'SKIP_NODES',{good}),self.assertRaisesRegex(SystemExit,'both proven and skipped'): job.proven_nodes()
        with patch.dict(os.environ,{'QWEN_PROVEN_NODES':'x'}),self.assertRaisesRegex(SystemExit,'no rent'): job.proven_nodes()
        self.assertEqual(job.PROVEN_NODES,frozenset())
        text=(Path(job.__file__).parents[2]/'.github/workflows/qwen4-gpu.yml').read_text(); self.assertEqual(text.count('QWEN_PROVEN_NODES: ${{ inputs.proven_nodes }}'),2)

    def test_price_tier_resources_and_quote(self):
        self.assertEqual(job.MAX_RENT_ATTEMPTS,1);self.assertEqual(job.TARGET_MINUTES,60)
        self.assertEqual(job.pod_name('123'),'qwen4-bench-123')
        self.assertTrue(all((job.HERE/p).is_file() for p in job.PACKAGE_FILES))
        def offers(node): return job.candidate_offers({'count':1,'nodes':[node]})
        offer=offers(self.node)[0]
        for field,value in [('tier','spot'),('price_per_gpu_hour',.401),('ram_gb',29.9),('disk_free_gb',39),('network_download_mbps',None),('network_download_mbps',299)]:
            self.assertEqual(offers(self.node|{field:value}),[])
        payload=job.dryrun_payload('pub','123');self.assertTrue(payload['dry_run']);self.assertEqual(payload['min_ram_gb'],30);self.assertEqual(job.MIN_RAM,30);self.assertEqual(job.MIN_ALLOC_RAM,30);self.assertEqual(payload['min_disk_gb'],40);self.assertEqual(payload['min_download_mbps'],300);self.assertEqual(payload['max_price_per_gpu_hour'],.40)
        paid=job.provision_payload('pub','123',offer);self.assertEqual(paid['expected_price_per_gpu_hour'],.39);self.assertEqual(paid['termination_hours'],1);self.assertFalse(paid['move_on_failed_start'])
        self.assertFalse(job.valid_price(.401))

    def test_cache_volume_is_required_and_requested(self):
        offer=job.candidate_offers({'count':1,'nodes':[self.node]})[0]
        self.assertEqual(job.dryrun_payload('pub','1')['volume_id'],VOLUME); self.assertEqual(job.provision_payload('pub','1',offer)['volume_id'],VOLUME)
        with patch.object(job,'VOLUME_ID',None):  # other jobs attach nothing
            self.assertNotIn('volume_id',job.dryrun_payload('pub','1')); self.assertNotIn('volume_id',job.provision_payload('pub','1',offer))
        for bad in (None,'','not-a-uuid',VOLUME.upper()):
            env={'QWEN_TIER':'secure','QWEN_MINUTES':'60','QWEN_SOURCE_RUN':'123'}|({} if bad is None else {'QWEN_VOLUME':bad})
            with self.subTest(bad=bad),patch.object(job,'WORKLOAD','madrona'),patch.dict(os.environ,env,clear=True),self.assertRaisesRegex(SystemExit,'never rents without its cache'): job.configure_qwen()
        for bad in (None,'','12a','-1'):
            env={'QWEN_TIER':'secure','QWEN_MINUTES':'60','QWEN_VOLUME':VOLUME}|({} if bad is None else {'QWEN_SOURCE_RUN':bad})
            with self.subTest(run=bad),patch.object(job,'WORKLOAD','madrona'),patch.dict(os.environ,env,clear=True),self.assertRaisesRegex(SystemExit,'never rents without its cache'): job.configure_qwen()
        text=(Path(job.__file__).parents[2]/'.github/workflows/qwen4-gpu.yml').read_text()
        for line in ('QWEN_VOLUME: ${{ inputs.volume_id }}','QWEN_SOURCE_RUN: ${{ inputs.source_run }}','--name model-cache-receipt --dir experiments/qwen4/cache','workflow_dispatch main $GITHUB_REPOSITORY completed success'):
            self.assertEqual(text.count(line),2,line)

    def test_failed_or_foreign_staging_receipt_stops_a_volume_with_the_right_files(self):
        def check(error):
            receipt={}
            with patch.object(job,'api',side_effect=staged()),self.assertRaisesRegex(RuntimeError,error+'.*no rent'): job.verify_cache('key',receipt)
            self.assertEqual(receipt['cache'],{'state':'not_verified'})
        objects=json.loads((self.home/'cache'/'cache-receipt.json').read_text())['objects']
        for change,error in [({'state':'failed'},'mismatch: state'),({'state':'uploading'},'mismatch: state'),({'source_run':'124'},'mismatch: source_run'),({'volume_id':VOLUME[:-1]+'d'},'mismatch: volume_id'),
                             ({'manifest_sha256':'0'*64},'mismatch: manifest_sha256'),({'total_bytes':1},'mismatch: total_bytes'),({'objects':objects[:2]},'mismatch: objects'),({'objects':None},'mismatch: objects'),
                             ({'objects':[objects[0]|{'sha256':'0'*64}]+objects[1:]},'mismatch: objects'),({'expires_at':(dt.datetime.now(dt.timezone.utc)+dt.timedelta(days=30)).isoformat()},'mismatch: dates')]:
            with self.subTest(change=change): write_proof(self.home,**change); check(error)
        (self.home/'cache'/'cache-receipt.json').write_text('[]'); check('mismatch: state')
        (self.home/'cache'/'cache-receipt.json').unlink(); check('missing or unreadable')

    def test_paid_entry_point_records_a_cache_refusal(self):
        write_proof(self.home,state='failed')
        with tempfile.TemporaryDirectory() as d,patch.object(job,'RESULTS',Path(d)),patch.object(job,'checked_context',return_value=('123','key')),patch.object(job,'validate_template'),\
             patch.object(job,'list_pods',return_value=[]),patch.object(job,'api',return_value=[]) as api,self.assertRaisesRegex(RuntimeError,'no rent'): job.main()
        self.assertEqual([c.args[0] for c in api.call_args_list],['/templates'])

    def test_incomplete_cache_stops_before_any_quote(self):
        plan=job.cache_manifest(); first=plan['objects'][0]['path']; manifest=f"models/{plan['model_repo']}/{plan['model_revision']}/manifest.json"
        receipt={}; pod={'id':'x','pod_name':'other'}
        with patch.object(job,'api',side_effect=staged(pods=[pod|{'volume':None},pod|{'volume':{'id':'00000000-0000-4000-8000-000000000000'}}])): job.verify_cache('key',receipt)
        self.assertEqual(receipt['cache']|{'manifest_sha256':None},{'state':'receipt_and_sizes_match','source_run':'123','attachment_scope':'account','manifest_sha256':None,'objects':3,'bytes':32897838496})
        for change,error in [({'files':{first:None}},'incomplete'),({'files':{first:1}},'incomplete'),({'files':{manifest:None}},'incomplete'),({'files':{manifest:900}},'incomplete'),
                             ({'pod':{'id':'x'}},'attached elsewhere'),({'id':'00000000-0000-4000-8000-000000000000'},'not found'),
                             ({'pods':[pod|{'volume':{'id':VOLUME}}]},'attached elsewhere'),({'pods':[pod]},'unknown pod attachment'),({'pods':[pod|{'volume':{}}]},'attached elsewhere'),
                             ({'description':'someone else'},'not a volume of the staging job')]:
            with self.subTest(change=change),patch.object(job,'api',side_effect=staged(**change)),self.assertRaisesRegex(RuntimeError,error+'.*no rent'): job.verify_cache('key',{})
        for age in (dt.timedelta(days=6,hours=23),dt.timedelta(days=-1)):
            write_proof(self.home,age=age)
            with self.subTest(age=age),patch.object(job,'api',side_effect=staged()),self.assertRaisesRegex(RuntimeError,'expires too soon.*no rent'): job.verify_cache('key',{})

    def test_cache_is_read_only_with_the_account_wide_key(self):
        with patch.object(job,'api',side_effect=staged()) as api: job.verify_cache('key',{})
        self.assertEqual({c.kwargs['key'] for c in api.call_args_list},{'account-read'})
        for value in ('','key'):
            with patch.dict(os.environ,{'LIUM_CACHE_ACCOUNT_READ_KEY':value}),patch.object(job,'api') as api,self.assertRaisesRegex(RuntimeError,'separate account-wide read key.*no rent'): job.verify_cache('key',{})
            api.assert_not_called()
        self.assertNotIn('LIUM_CACHE_ACCOUNT_READ_KEY',job.child_env())

    def test_wrong_volume_raises_and_missing_one_waits(self):
        self.assertTrue(job.volume_attached({'volume':{'id':VOLUME}})); self.assertFalse(job.volume_attached({'volume':None})); self.assertFalse(job.volume_attached({}))
        for wrong in ({'id':'00000000-0000-4000-8000-000000000000'},{},'x'):
            with self.assertRaisesRegex(RuntimeError,'wrong volume'): job.volume_attached({'volume':wrong})
        with patch.object(job,'VOLUME_ID',None): self.assertTrue(job.volume_attached({}))

    def test_cap_is_qwen_only_and_matches_the_workflow(self):
        # Fresh interpreter: Madrona defaults and ALoMa keep the old cap.
        code='import lium_job as j; assert j.MAX_PRICE == .30; j.configure_aloma(); assert j.MAX_PRICE == .30 and j.CONFIRM.endswith("max $0.30")'
        subprocess.run([sys.executable,'-B','-c',code],cwd=Path(job.__file__).parent,check=True)
        self.assertEqual(job.MAX_PRICE,.40)
        text=(Path(job.__file__).parents[2]/'.github/workflows/qwen4-gpu.yml').read_text()
        for phrase in (job.QUOTE_CONFIRM,job.CONFIRM):
            self.assertTrue(phrase.endswith('max $0.40 with default settings'))
            self.assertEqual(text.count("format('"+phrase.replace('secure 60m','{0} {1}m').replace('0.40','{2}').replace(' with default settings','{3} with {4}')+"', inputs.tier, inputs.minutes, inputs.max_price, inputs.runtime_source_run != '' && format(' runtime cache run {0}', inputs.runtime_source_run) || '', inputs.settings || 'default settings')"),1)
        self.assertNotRegex(text,r'\$0\.'); self.assertIn("default: '0.40'",text); self.assertEqual(text.count('JOB_MAX_PRICE: ${{ inputs.max_price }}'),2); self.assertEqual(text.count('JOB_SETTINGS: ${{ inputs.settings }}'),2)

    def test_pod_output_is_echoed_once_and_inert(self):
        with tempfile.TemporaryDirectory() as d,patch.object(job,'RESULTS',Path(d)),patch('builtins.print') as out:
            log=Path(d)/'remote.log'; t=job.Telemetry(['ssh'],{})
            t.show_output(); out.assert_not_called()
            log.write_text('{"event":"stage","stage":"install"}\n::set-env name=A::b\n##[error]x\rRuntime\n{"half":')
            t.show_output(); t.show_output()
            lines=[' '.join(c.args) for c in out.call_args_list]
            self.assertEqual(lines,['Pod: {"event": "stage", "stage": "install"}','Pod: "::set-env name=A::b"','Pod: "# #[error]x"','Pod: "Runtime"'])
            log.write_text('x\n'*5000); t.show_output()
            self.assertEqual(out.call_count,job.MAX_LOG_LINES)
            with patch.object(job,'WORKLOAD','aloma'): job.Telemetry(['ssh'],{}).show_output()
            self.assertEqual(out.call_count,job.MAX_LOG_LINES)
        receipt={}
        with patch('builtins.print',side_effect=OSError): job.mark(receipt,'rented')
        self.assertEqual(receipt['timeline'][0]['stage'],'rented')

    def test_catalogue_summary_counts_and_sole_blockers(self):
        ids=(f'00000000-0000-4000-8000-{i:012d}' for i in range(99))
        def node(**change): return self.node|{'id':next(ids)}|change
        nodes=[node(price_per_gpu_hour=.46),node(price_per_gpu_hour=.41),node(price_per_gpu_hour=None),
               node(tier='spot',price_per_gpu_hour=.22),node(network_download_mbps=221),
               node(available_now=False,disk_free_gb=10,price_per_gpu_hour=.10),
               node(id='PRIVATE'),node(gpu_model='RTX 3090')]
        got=job.catalogue_summary({'count':len(nodes),'nodes':nodes})
        self.assertEqual((got['matching_memory_nodes'],got['qualifying']),(8,1))
        self.assertEqual(got['rejected_by'],{'busy':1,'disk':1,'identity':1,'network':1,'price':3,'tier':1})
        # The node failing two conditions is not offered as an easy win.
        self.assertEqual(got['only_blocker'],{'identity':{'nodes':1,'cheapest_usd_per_hour':.40},
            'network':{'nodes':1,'cheapest_usd_per_hour':.40},'price':{'nodes':3,'cheapest_usd_per_hour':.41},
            'tier':{'nodes':1,'cheapest_usd_per_hour':.22}})
        self.assertEqual(got['limits'],{'tier':'secure','max_usd_per_hour':.40,'min_download_mbps':300,'min_disk_gb':40,'min_ram_gb':30,'min_vram_gb':24})
        self.assertEqual(got['models'],{'RTX 3090':{'nodes':1,'qualifying':1,'cheapest_single_usd_per_hour':.40},
            'RTX 4090':{'nodes':7,'qualifying':0,'cheapest_single_usd_per_hour':.22}})
        self.assertNotIn('PRIVATE',json.dumps(got))

    def configured(self,**env):
        base={'QWEN_TIER':'secure','QWEN_MINUTES':'60','QWEN_VOLUME':VOLUME,'QWEN_SOURCE_RUN':'123'}
        with patch.object(job,'WORKLOAD','madrona'),patch.object(job,'HERE',Path(job.__file__).parent),patch.object(job,'IMAGE_START_S',120),patch.dict(os.environ,base|env,clear=True):
            job.configure_qwen(); self.assertEqual(job.IMAGE_START_S,job.SETTINGS['max_image_start_s']); return job.MAX_PRICE,job.MIN_VRAM,job.MIN_RAM,job.MIN_ALLOC_RAM,job.MIN_DISK,job.MIN_DOWN,job.CONFIRM,job.SETTINGS

    def test_a_launch_chooses_settings_inside_the_limits(self):
        self.assertEqual(self.configured()[:6],(.40,24,30,30,40,300))
        self.assertEqual(self.configured(JOB_SETTINGS='max_image_start_s=180')[7]['max_image_start_s'],180)
        got=self.configured(JOB_MAX_PRICE='0.45',JOB_SETTINGS='min_vram_gb=32 min_ram_gb=64 min_disk_gb=100 min_download_mbps=500')
        self.assertEqual(got[:6],(.45,32,64,64,100,500)); self.assertEqual(got[6],'rent Qwen4 secure 60m target 1h max $0.45 with min_vram_gb=32 min_ram_gb=64 min_disk_gb=100 min_download_mbps=500')
        self.assertEqual(got[7],{'max_price':.45,'min_vram_gb':32,'min_ram_gb':64,'min_disk_gb':100,'min_download_mbps':500,'max_image_start_s':120,'min_volume_mb_s':45,'copy_streams':4,'task_set':'rules','price_limit':.50})
        for env in ({'JOB_MAX_PRICE':'0.51'},{'JOB_MAX_PRICE':'0.4'},{'JOB_SETTINGS':'min_vram_gb=20'},{'JOB_SETTINGS':'min_ram_gb=16'},{'JOB_SETTINGS':'hours=5'},{'JOB_SETTINGS':'task_set=other'},{'JOB_SETTINGS':'max_image_start_s=241'},{'JOB_SETTINGS':'max_image_start_s=59'},{'JOB_SETTINGS':'min_ram_gb=30  min_disk_gb=50'},{'JOB_SETTINGS':' min_ram_gb=30'},
                    {'JOB_MAX_PRICE':'0.40','JOB_SETTINGS':'max_price=0.50'},{'QWEN_TIER':'spot','JOB_SETTINGS':'min_vram_gb=32'}):
            with self.subTest(env=env),self.assertRaisesRegex(SystemExit,'no rent'): self.configured(**env)

    def test_an_approval_holds_for_its_settings_only(self):
        env={'GITHUB_REPOSITORY':'ILayZ/gpu-lab','GITHUB_REF':'refs/heads/main','GITHUB_RUN_ATTEMPT':'1','GITHUB_RUN_ID':'123','LIUM_API_KEY':'k','GITHUB_WORKFLOW_REF':'ILayZ/gpu-lab/.github/workflows/qwen4-gpu.yml@refs/heads/main','GITHUB_EVENT_NAME':'workflow_dispatch','GITHUB_ACTOR':'ILayZ','GITHUB_TRIGGERING_ACTOR':'ILayZ',
             'QWEN_TIER':'secure','QWEN_MINUTES':'60','QWEN_VOLUME':VOLUME,'QWEN_SOURCE_RUN':'123'}
        choices=['','min_download_mbps=100','min_vram_gb=32','min_ram_gb=64','min_disk_gb=100','max_image_start_s=180','min_volume_mb_s=10','copy_streams=1','task_set=gamepilot','task_set=review','task_set=bugs']; phrases={c:self.configured(JOB_SETTINGS=c)[6] for c in choices}
        self.assertEqual(len(set(phrases.values())),11)
        for asked in choices:
            for approved in choices:
                with patch.object(job,'WORKLOAD','madrona'),patch.object(job,'HERE',Path(job.__file__).parent),patch.dict(os.environ,env|{'JOB_SETTINGS':asked,'CONFIRM':phrases[approved]},clear=True),patch.object(job,'api') as api:
                    job.configure_qwen()
                    if asked==approved: self.assertEqual(job.checked_context(),('123','k')); continue
                    for entry in (job.main,job.quote_only):
                        with self.subTest(asked=asked,approved=approved),self.assertRaisesRegex(SystemExit,'explicit'): entry()
                    api.assert_not_called()

    def test_price_limit_comes_from_the_repository_variable(self):
        self.assertEqual(self.configured(JOB_PRICE_LIMIT='0.80',JOB_MAX_PRICE='0.80')[0],.80)
        self.assertEqual(self.configured(JOB_PRICE_LIMIT='1.00',JOB_MAX_PRICE='1.00')[6],'rent Qwen4 secure 60m target 1h max $1.00 with default settings')
        self.assertEqual(self.configured(JOB_PRICE_LIMIT='0.30')[0],.30); self.assertEqual(self.configured(JOB_PRICE_LIMIT='')[7]['price_limit'],.50)
        for limit,price in (('0.80','0.81'),('0.30','0.40'),('1.01','0.40'),('4.00','4.00'),('0,80','0.40'),('0.8','0.40'),('free','0.40'),('','0.51')):
            with self.subTest(limit=limit,price=price),self.assertRaisesRegex(SystemExit,'no rent'): self.configured(JOB_PRICE_LIMIT=limit,JOB_MAX_PRICE=price)
        text=(Path(job.__file__).parents[2]/'.github/workflows/qwen4-gpu.yml').read_text()
        self.assertEqual(text.count('JOB_PRICE_LIMIT: ${{ vars.QWEN4_PRICE_LIMIT }}'),2)

    def test_model_description_asks_for_no_less_than_the_pod_checks(self):
        need=json.loads((Path(job.__file__).parents[1]/'qwen4/hardware.json').read_text()); ask,pod=need['request'],need['pod']
        self.assertGreaterEqual(ask['min_vram_gb']['least']*1024,pod['vram_mib']); self.assertGreaterEqual(ask['min_ram_gb']['least'],pod['ram_gib'])
        self.assertGreaterEqual(ask['min_disk_gb']['least'],pod['free_disk_gb']); self.assertIn('hardware.json',job.PACKAGE_FILES)
        for row in ask.values(): self.assertTrue(row['least']<=row['default']<=row['most'])

    def test_settings_reach_selection(self):
        with patch.object(job,'MIN_VRAM',32):
            self.assertEqual(job.candidate_offers({'count':1,'nodes':[self.node]}),[])
            self.assertEqual(len(job.candidate_offers({'count':1,'nodes':[self.node|{'gpu_model':'RTX 5090','gpu_memory_gb':32}]})),1)

    def test_secure_picks_by_memory_not_by_model(self):
        def taken(**change):
            node=self.node|change; offers=job.candidate_offers({'count':1,'nodes':[node]})
            self.assertEqual(job.catalogue_summary({'count':1,'nodes':[node]})['qualifying'],len(offers)); return bool(offers)
        for model,gb in (('RTX 4090',24),('RTX 3090',24),('RTX 3090 Ti',24),('RTX A5000',24),('RTX A6000',48),('RTX 5090',32),('RTX 4500 Ada Generation',24),('RTX PRO 6000 Blackwell',96)):
            with self.subTest(model=model):
                self.assertTrue(taken(gpu_model=model,gpu_memory_gb=gb)); self.assertFalse(taken(gpu_model=model,gpu_memory_gb=20))
        for model in ('Tesla P40','Tesla M40','TITAN RTX','Quadro RTX 6000','RTX 2080 Ti','RX 7900 XTX','PRIVATE RTX 3090','RTX 3090 x','',None,7):
            with self.subTest(model=model): self.assertFalse(taken(gpu_model=model))
        with patch.object(job,'TARGET_TIER','spot'):
            self.assertTrue(taken(tier='spot')); self.assertFalse(taken(tier='spot',gpu_model='RTX 3090'))
            self.assertEqual(job.dryrun_payload('pub','1')['gpu_type'],'RTX 4090')

    def test_another_card_in_the_pod_is_refused(self):
        class Fake:
            select_tasks=validate_directory=validate_runtime_result=staticmethod(lambda *a:{})
        with tempfile.TemporaryDirectory() as d,patch.object(job,'load_module',return_value=Fake):
            for name,ok in (('NVIDIA GeForce RTX 3090',True),('NVIDIA GeForce RTX 3090 Ti',False),('NVIDIA GeForce RTX 4090',False)):
                (Path(d)/'resources.json').write_text(json.dumps({'gpu':name}))
                with self.subTest(name=name):
                    if ok: job.validate_qwen_results(Path(d),'RTX 3090')
                    else: self.assertRaisesRegex(RuntimeError,'another GPU',job.validate_qwen_results,Path(d),'RTX 3090')

    def test_the_controller_expects_the_set_it_launched(self):
        asked=[]
        class Fake:
            select_tasks=staticmethod(asked.append); validate_directory=validate_runtime_result=staticmethod(lambda *a:asked.append('checked'))
        with patch.object(job,'load_module',return_value=Fake),patch.object(job,'SETTINGS',{'task_set':'gamepilot'}),patch.object(job,'RUNTIME_SOURCE_RUN',None): job.validate_qwen_results(Path('.'))
        self.assertEqual(asked,['gamepilot','checked'])

    def test_full_gpu_name_for_the_image_question(self):
        for model,full in (('RTX 3090','NVIDIA GeForce RTX 3090'),('RTX A5000','NVIDIA RTX A5000'),('RTX 4500 Ada Generation','NVIDIA RTX 4500 Ada Generation'),('RTX PRO 6000 Blackwell','NVIDIA RTX PRO 6000 Blackwell')):
            with self.subTest(model=model),patch.object(job,'api',return_value=[]) as api:
                with self.assertRaisesRegex(RuntimeError,'default image unverified'): job.verify_cached_image(self.node|{'gpu_model':model},'key',{})
                self.assertIn(job.urllib.parse.urlencode({'gpu_model':full})+'&',api.call_args.args[0])

    def test_one_gpu_share_of_a_whole_node(self):
        def ids(**change):
            return [n['id'] for n in job.candidate_offers({'count':1,'nodes':[self.node|change]})]
        # Enough for the node, half of it for one GPU, as in run 52899912753.
        half={'gpu_count':2,'ram_gb':58,'disk_free_gb':78}
        self.assertEqual(list(job.rejections(self.node|half)),['disk_share','ram_share'])
        self.assertEqual(ids(**half),[])
        self.assertEqual(len(ids(gpu_count=2,ram_gb=60,disk_free_gb=80)),1)
        for unknown in (None,0,-1,True,'1',1.0):
            self.assertEqual(ids(gpu_count=unknown),[],unknown)
        with patch.object(job,'TARGET_TIER',None):  # other jobs keep their rules
            self.assertEqual(list(job.rejections(self.node|half)),[])

    def test_provider_quote_is_explained_without_identifiers(self):
        a,b,c,d=(f'00000000-0000-4000-8000-{i:012d}' for i in range(4))
        tmp=tempfile.TemporaryDirectory(); self.addCleanup(tmp.cleanup); path=Path(tmp.name)/'receipt.json'
        # Spot still goes through the provider's dry run.
        spot=patch.object(job,'TARGET_TIER','spot'); spot.start(); self.addCleanup(spot.stop)
        feed={'count':3,'nodes':[self.node|{'id':a,'tier':'spot'},self.node|{'id':b},self.node|{'id':c,'tier':'spot','gpu_count':3}]}
        def reply(node,*more):
            return {'success':True,'dry_run':True,'pod_id':None,'selected_executor':{'id':node},'price_per_hour':.3,
                    'alternatives_considered':[{'id':x,'price_per_hour':.3} for x in more]}
        with patch.object(job,'api',side_effect=[feed,reply(b,c,d),[]]),patch('builtins.print') as out,self.assertRaisesRegex(RuntimeError,'no provider-confirmed'):
            receipt={}; job.select_live_offer('pub','123',1,set(),'key',receipt,path)
        self.assertEqual(receipt['native_summary'],{'catalogue_matches':1,'provider_offers':3,'usable':0,
            'rejected_by':{'disk_share':1,'not_in_catalogue':1,'ram_share':1,'tier':1},'provider_choice':['tier']})
        text=' '.join(str(x) for call in out.call_args_list for x in call.args)
        self.assertIn('Provider quote summary:',text); self.assertNotIn('00000000-0000',text)
        with patch.object(job,'api',side_effect=with_cache([feed,reply(b,a),[]])),patch.object(job,'native_summary',side_effect=KeyError),patch('builtins.print'):
            self.assertEqual(job.select_live_offer('pub','123',1,set(),'key',dict(READY),path)['id'],a)

    def test_every_secure_node_is_asked_directly(self):
        ids=[f'00000000-0000-4000-8000-{i:012d}' for i in range(12)]
        def select(images=image(),quotes=node_quote(),nodes=6,speed={}):
            # Listed from the most expensive one; the cheapest is ids[0].
            feed={'count':nodes,'nodes':[self.node|{'id':x,'price_per_gpu_hour':.2+i/100,'network_download_mbps':speed.get(x,300)} for i,x in enumerate(ids[:nodes])][::-1]}
            def api(path,*args,**kwargs):
                self.assertFalse(args,'only free GET requests')
                return feed if path=='/public/v1/nodes' else quotes(path) if '/quote?' in path else [] if path=='/pods' else images(path)
            receipt=dict(READY)
            with patch.object(job,'api',side_effect=api) as calls,patch('builtins.print') as out:
                try: chosen=job.select_live_offer('pub','123',1,set(),'key',receipt)['id']
                except RuntimeError as err: chosen=str(err)
            return chosen,receipt,[c.args[0] for c in calls.call_args_list],' '.join(str(a) for c in out.call_args_list for a in c.args)
        priced=lambda path: node_quote(.2+ids.index(path.split('/')[2])/100)(path)
        chosen,receipt,calls,log=select(quotes=priced)
        self.assertEqual(chosen,ids[0]); self.assertEqual(sum('/quote?' in c for c in calls),6); self.assertTrue(receipt['cold_gate']['allow_paid_pod'])
        self.assertEqual((receipt['image_preflight']['node'],receipt['exact_node_quote']['total_usd']),(ids[0],.2))
        # Only the last one holds the image: three were not enough.
        chosen,receipt,_,log=select(image(*ids[:5]),priced); self.assertEqual(chosen,ids[5])
        asked=receipt['exact_node_quote_candidates']; self.assertEqual([x['status'] for x in asked],['rejected']*5+['usable'])
        self.assertEqual(asked[0],{'candidate':1,'status':'rejected','phase':'image_cache','reason':'6.49GB template not verified cached; no rent','image':{'cached':False,'estimated_s':600,'slow_node':False,'expected_size':True}})
        self.assertNotIn('00000000-0000',log)
        # Nobody holds it, a bounded number of questions, and no gate without an image.
        chosen,receipt,calls,_=select(image(*ids),priced,nodes=12); self.assertIn('no exact secure GPU quote',chosen); self.assertEqual(sum('/quote?' in c for c in calls),job.QWEN_NODES)
        self.assertNotIn('cold_gate',receipt); self.assertNotIn('image_preflight',receipt)
        # The gate refuses a slow cheapest node and the next one is taken.
        self.assertEqual(select(quotes=priced)[0],ids[0])
        with patch.object(job,'MIN_DOWN',10): chosen,receipt,_,_=select(quotes=priced,speed={ids[0]:20}); self.assertEqual((chosen,receipt['image_preflight']['node']),(ids[1],ids[1]))
        with patch.object(job,'TARGET_MINUTES',30): self.assertRegex(select(quotes=priced)[0],'^cold transfer gate refused: .*; no rent$')
        for change in ({'allocation':{'share':1.0,'ram_gb':29,'local_volume_gb':100,'storage_gb':100}},{'total_usd':.41},{'executor_id':VOLUME},{'lines':[]}):
            with self.subTest(change=change): self.assertIn('no exact secure GPU quote',select(quotes=node_quote(**change))[0])

    def test_slow_answers_stop_the_search_not_the_job(self):
        ids=[f'00000000-0000-4000-8000-{i:012d}' for i in range(8)]
        feed={'count':8,'nodes':[self.node|{'id':x,'price_per_gpu_hour':.2+i/100} for i,x in enumerate(ids)]}
        def select(seconds,images=image(),hang=None):
            clock=[1000.]; limits=[]
            def api(path,*args,**kwargs):
                self.assertFalse(args,'only free GET requests')
                if path=='/public/v1/nodes': return feed
                if path=='/pods': return []
                limits.append(kwargs['timeout']); clock[0]+=min(seconds,kwargs['timeout'])
                if seconds>kwargs['timeout'] or hang and hang in path: raise TimeoutError('PRIVATE')
                return node_quote(.2+ids.index(path.split('/')[2])/100)(path) if '/quote?' in path else images(path)
            with tempfile.TemporaryDirectory() as d,patch.object(job,'api',side_effect=api),patch.object(job.time,'monotonic',side_effect=lambda:clock[0]),patch('builtins.print') as out:
                receipt=dict(READY); path=Path(d)/'quote-only.json'
                try: chosen=job.select_live_offer('pub','123',1,set(),'key',receipt,path)['id']
                except RuntimeError as err: chosen=str(err)
                saved=json.loads(path.read_text())['exact_node_quote_candidates']
            self.assertLessEqual(clock[0]-1000,job.SEARCH_S); self.assertLessEqual(max(limits),job.CALL_S); self.assertGreater(min(limits),0)
            self.assertNotIn('PRIVATE',str(out.call_args_list)+str(receipt))
            return chosen,receipt,saved
        # Ten seconds each: three nodes fit, the cheapest wins, five were not asked.
        chosen,receipt,saved=select(10); self.assertEqual(chosen,ids[0])
        self.assertEqual([x['status'] for x in receipt['exact_node_quote_candidates']],['usable']*3+['not_asked']*5)
        self.assertEqual(saved,receipt['exact_node_quote_candidates'][:3])
        self.assertIs(receipt['exact_node_quote']['volume_checked'],False); self.assertTrue(receipt['cold_gate']['allow_paid_pod'])
        # The time ends in the middle of a node: that node is refused, not guessed.
        _,receipt,_=select(8); self.assertEqual([x['status'] for x in receipt['exact_node_quote_candidates']],['usable']*3+['rejected']+['not_asked']*4)
        # Every answer hangs, or no node holds the image: no offer and no gate.
        for kw in ({'hang':'/quote?'},{'hang':'deployment-estimate'},{'images':image(*ids)}):
            with self.subTest(kw=list(kw)): chosen,receipt,_=select(10,**kw); self.assertIn('no exact secure GPU quote',chosen); self.assertNotIn('cold_gate',receipt)

    def test_old_image_proof_is_asked_again_before_the_gate(self):
        offer=self.node|{'selected_price':.3}
        def stamp(age): return NODE_IMAGE|{'node':offer['id'],'template':job.TEMPLATE,'tag':job.TAG,'checked_utc':(job.dt.datetime.now(job.dt.timezone.utc)-job.dt.timedelta(seconds=age)).isoformat()}
        for age,calls in ((10,0),(job.IMAGE_EVIDENCE_S+5,2)):
            receipt=dict(READY,image_preflight=stamp(age))
            with patch.object(job,'api',side_effect=image()) as api,patch('builtins.print'): job.refresh_image(offer,'key',receipt)
            self.assertEqual(api.call_count,calls); self.assertIsNotNone(job.image_evidence(offer,receipt))
        # The image has gone meanwhile: the old proof is not kept.
        receipt=dict(READY,image_preflight=stamp(job.IMAGE_EVIDENCE_S+5))
        with patch.object(job,'api',side_effect=image(offer['id'])),patch('builtins.print'),self.assertRaisesRegex(RuntimeError,'not verified cached; no rent'): job.refresh_image(offer,'key',receipt)
        self.assertIsNone(job.image_evidence(offer,receipt))
        self.assertLess(job.SEARCH_S,job.IMAGE_EVIDENCE_S)

    def test_missing_image_passes_only_under_the_rule(self):
        offer=self.node|{'id':test_job.NODE,'selected_price':.3,'selected_tier':'secure'}
        def ask(allowed=True,**changes):
            def reply(path,**kwargs):
                row=image()(path)
                return row if isinstance(row,list) else row|{'is_cached_template':False,'estimated_seconds':60}|changes
            receipt=dict(READY)
            with patch.object(job,'IMAGE_RULE',job.IMAGE_RULE if allowed else {}),patch.object(job,'api',side_effect=reply),patch('builtins.print'): job.verify_cached_image(offer,'key',receipt); job.cold_gate(offer,receipt)
            return receipt
        receipt=ask(estimated_seconds=job.IMAGE_START_S); receipt=ask(); gate=receipt['cold_gate']; row=gate['image_start_rule']
        self.assertTrue(gate['allow_paid_pod']); self.assertGreaterEqual(gate['reserve_seconds'],job.QWEN_BOOT_MINUTES*60)
        self.assertLessEqual(gate['paid_transfer_budget_seconds']+gate['reserve_seconds'],3600)
        self.assertEqual({k:row[k] for k in ('image_cached','paid_transfer_bytes','estimated_seconds','limit_seconds','slow_node','boot_limit_seconds','max_start_usd')},{'image_cached':False,'paid_transfer_bytes':6491891139,'estimated_seconds':60,'limit_seconds':120,'slow_node':False,'boot_limit_seconds':480,'max_start_usd':.04})
        self.assertIn('Qwen4',row['name']); self.assertIn(test_job.NODE,row['scope'])
        refused='not verified cached; no rent'
        with self.assertRaisesRegex(RuntimeError,refused): ask(allowed=False)
        for bad in ({'estimated_seconds':job.IMAGE_START_S+1},{'estimated_seconds':None},{'is_slow_machine':True},{'is_slow_machine':None},{'docker_image_size':1},{'is_cached_template':None}):
            with self.subTest(bad=bad),self.assertRaisesRegex(RuntimeError,refused): ask(**bad)
        # The same evidence is worth nothing without the rule, for another node or another workload.
        with patch.object(job,'IMAGE_RULE',{}): self.assertIsNone(job.image_evidence(offer,receipt))
        self.assertIsNotNone(job.image_evidence(offer,receipt)); self.assertIsNone(job.image_evidence(offer|{'id':VOLUME},receipt))
        for field,value in (('WORKLOAD','cachefill'),('TARGET_TIER','spot')):
            with patch.object(job,field,value): self.assertIsNone(job.image_evidence(offer,receipt))
        with patch.object(job,'WORKLOAD','cachefill'),self.assertRaisesRegex(RuntimeError,refused): ask()

    def test_a_launch_may_wait_longer_for_the_image(self):
        offer=self.node|{'id':test_job.NODE,'selected_price':.3,'selected_tier':'secure'}
        def ask(limit,seconds):
            receipt=dict(READY); reply=lambda path,**k:(lambda row: row if isinstance(row,list) else row|{'is_cached_template':False,'estimated_seconds':seconds})(image()(path))
            with patch.object(job,'IMAGE_START_S',limit),patch.object(job,'api',side_effect=reply),patch('builtins.print'): job.verify_cached_image(offer,'key',receipt); job.cold_gate(offer,receipt)
            return receipt['cold_gate']
        gate=ask(180,176); row=gate['image_start_rule']  # the two nodes refused in run 53247965027
        self.assertEqual((gate['allow_paid_pod'],row['limit_seconds'],row['estimated_seconds'],row['boot_limit_seconds']),(True,180,176,480))
        for limit,seconds in ((120,176),(180,181)):
            with self.subTest(limit=limit,seconds=seconds),self.assertRaisesRegex(RuntimeError,'not verified cached; no rent'): ask(limit,seconds)
        with self.assertRaises(RuntimeError): ask(241,241)  # the gate has its own ceiling

    def test_image_rule_is_standing_and_secure_only(self):
        self.assertTrue(job.missing_image_allowed())
        for field,value in (('TARGET_TIER','spot'),('WORKLOAD','cachefill'),('WORKLOAD','madrona')):
            with patch.object(job,field,value): self.assertFalse(job.missing_image_allowed())
        text=(job.HERE.parents[1]/'.github/workflows/qwen4-gpu.yml').read_text()
        self.assertNotIn('image_start',text)

    def test_unknown_storage_is_accepted_only_with_a_large_local_volume(self):
        full={'share':1.0,'ram_gb':54.6,'local_volume_gb':161,'storage_gb':None}  # free quote 53170394050
        answer=job.allocation_answer(full,1); self.assertEqual((answer['failed'],answer['container_limit'],answer['offered']['storage_gb']),([],'not stated',None))
        missing={k:v for k,v in full.items() if k!='storage_gb'}
        for bad in (full|{'local_volume_gb':39},full|{'local_volume_gb':None},full|{'storage_gb':9},full|{'storage_gb':'PRIVATE'},full|{'storage_gb':float('nan')},missing):
            answer=job.allocation_answer(bad,1); self.assertIn('storage_gb',answer['failed']); self.assertNotIn('container_limit',answer)
        self.assertEqual(job.allocation_answer(full|{'ram_gb':29},1)['failed'],['ram_gb'])
        for field,value in (('WORKLOAD','birefnet'),('TARGET_TIER','spot')):
            with patch.object(job,field,value): self.assertEqual(job.allocation_answer(full,1)['failed'],['storage_gb'])
        self.assertEqual(job.REMOTE,'/root/qwen4-bench')
        node='00000000-0000-4000-8000-000000000001'; receipt=dict(READY); feed={'count':1,'nodes':[self.node|{'id':node}]}
        def reply(path,**kwargs):
            if path=='/public/v1/nodes': return feed
            return node_quote(allocation=full)(path) if '/quote?' in path else [] if path=='/pods' else image()(path)
        with patch.object(job,'api',side_effect=reply),patch('builtins.print'): self.assertEqual(job.select_live_offer('pub','123',1,set(),'key',receipt)['id'],node)
        quote=receipt['exact_node_quote']; self.assertEqual((quote['allocated_storage_gb'],quote['allocated_local_volume_gb'],quote['container_limit']),(None,161,'not stated')); self.assertIn('not measured',quote['data_on'])

    def test_refused_allocation_shows_the_offer_and_the_need(self):
        full={'share':1.0,'ram_gb':30,'local_volume_gb':40,'storage_gb':10}; need=full|{}
        self.assertEqual(job.allocation_answer(full,1),{'offered':full,'needed':need,'failed':[]})
        for change,failed in (({'ram_gb':29},['ram_gb']),({'local_volume_gb':39},['local_volume_gb']),({'local_volume_gb':None,'storage_gb':9},['local_volume_gb','storage_gb']),({'share':.5},['share']),({'share':'PRIVATE','note':'PRIVATE'},['share'])):
            answer=job.allocation_answer(full|change,1); self.assertEqual(answer['failed'],failed); self.assertNotIn('PRIVATE',str(answer))
        for bad in (None,[],'PRIVATE',{'ram_gb':float('nan')},{'ram_gb':10**400,'storage_gb':-1,'share':True}): self.assertEqual(len(job.allocation_answer(bad,1)['failed']),4)
        node='00000000-0000-4000-8000-000000000001'; receipt=dict(READY); feed={'count':1,'nodes':[self.node|{'id':node}]}
        with patch.object(job,'api',side_effect=lambda path,**k:feed if path=='/public/v1/nodes' else node_quote(allocation=full|{'ram_gb':29})(path)),patch('builtins.print'),self.assertRaisesRegex(RuntimeError,'no exact secure'): job.select_live_offer('pub','123',1,set(),'key',receipt)
        row=receipt['exact_node_quote_candidates'][0]; self.assertEqual((row['phase'],row['allocation']['failed'],row['allocation']['offered']['ram_gb']),('quote_allocation',['ram_gb'],29))

    def test_provider_answer_about_the_image_is_recorded_as_known_fields_only(self):
        self.assertEqual(job.image_answer({'is_cached_template':'PRIVATE','estimated_seconds':'PRIVATE','is_slow_machine':None,'docker_image_size':1,'note':'PRIVATE'}),{'cached':None,'estimated_s':None,'slow_node':None,'expected_size':False})
        for bad in (None,[],'PRIVATE',{'estimated_seconds':float('nan')}): self.assertEqual(set(job.image_answer(bad).values()),{None,False})

    def test_image_must_already_be_on_the_node(self):
        offers=[self.node|{'id':f'00000000-0000-4000-8000-{i:012d}','selected_price':.3+i/100,'selected_tier':'secure'} for i in range(4)]; ids=[o['id'] for o in offers]
        def pick(*without):
            with patch.object(job,'api',side_effect=image(*without)) as api,patch('builtins.print'):
                receipt=dict(READY)
                try: return job.qwen_ready_offer(offers,'key',receipt)['id'],receipt
                finally: self.asked=len(api.call_args_list)
        self.assertEqual(pick()[0],ids[0]); self.assertEqual(self.asked,2)
        # The next cheapest node may hold it; at most three are asked.
        chosen,receipt=pick(*ids[:2]); self.assertEqual(chosen,ids[2]); self.assertEqual(receipt['image_preflight']['mode'],'provider_reports_cached_template')
        with self.assertRaisesRegex(RuntimeError,'not verified cached; no rent'): pick(*ids[:3])
        self.assertEqual(self.asked,6)
        # A node the gate refuses does not end the search either.
        offers[0]['network_download_mbps']=20; self.assertEqual(pick()[0],ids[1]); offers[0]['network_download_mbps']=300
        receipt=pick()[1]; lock=job.cold_manifest(offers[0],receipt)['inventory_lock_sha256']
        self.assertNotEqual(lock,job.cold_manifest(offers[0],receipt|{'image_preflight':None})['inventory_lock_sha256'])
        refused=job.LiumAPIError.__new__(job.LiumAPIError); RuntimeError.__init__(refused,'x')
        with patch.object(job,'api',side_effect=refused) as api,self.assertRaises(job.LiumAPIError): job.qwen_ready_offer(offers,'key',dict(READY))
        self.assertEqual(api.call_count,1)

    def test_cold_gate_counts_every_limit_and_blocks_before_rent(self):
        offer=self.node|{'selected_price':.3,'selected_tier':'secure'}
        def gate(receipt=READY,image={},**change):
            receipt=dict(receipt)
            if image is not None: receipt['image_preflight']=NODE_IMAGE|{'node':offer['id'],'template':job.TEMPLATE,'tag':job.TAG,'checked_utc':dt.datetime.now(dt.timezone.utc).isoformat()}|image
            with patch('builtins.print'): job.cold_gate(offer|change,receipt)
            return receipt['cold_gate']
        report=gate()
        self.assertEqual(report['bytes_by_source'],{'cold':244927963,'volume':32897838496,'local':0,'provider_free':0})
        # 11 s download at 60% of 300 Mbps, and the whole copy limit: its speed is unknown.
        self.assertEqual((report['seconds_by_source']['cold'],report['seconds_by_source']['volume'],report['paid_transfer_budget_seconds']),(11,None,611))
        self.assertEqual(report['reserve_seconds'],8*60+60+180+600+600)
        for receipt in ({},{'cache':{'state':'not_verified'}},{'cache':READY['cache']|{'source_run':'124'}},{'cache':READY['cache']|{'bytes':1}}):
            with self.subTest(receipt=receipt),self.assertRaisesRegex(RuntimeError,'verified_source_evidence_missing.*no rent'): gate(receipt)
        ago=lambda s:(dt.datetime.now(dt.timezone.utc)-dt.timedelta(seconds=s)).isoformat()
        gate(image={'checked_utc':ago(170)})
        for image in (None,{'mode':'cache_not_verified'},{'mode':None},{'node':VOLUME},{'template':VOLUME},{'tag':'other'},{'image_bytes':1},{'checked_utc':ago(181)},{'checked_utc':ago(-60)},{'checked_utc':None},{'checked_utc':'x'}):
            with self.subTest(image=image),self.assertRaisesRegex(RuntimeError,'inventory_categories_unaccounted; no rent'): gate(image=image)
        with self.assertRaisesRegex(RuntimeError,'inventory_categories_unaccounted; no rent'): gate(id=VOLUME)  # the offer changed
        for speed in (None,0,.5,float('nan'),True,'300'):
            with self.subTest(speed=speed),self.assertRaisesRegex(RuntimeError,'cold:measured_throughput_unknown.*no rent'): gate(network_download_mbps=speed)
        with self.assertRaisesRegex(RuntimeError,'cold_time_exceeds_120s.*no rent'): gate(network_download_mbps=20)
        with patch.object(job,'TARGET_MINUTES',30),self.assertRaisesRegex(RuntimeError,'paid_transfer_plus_reserve_exceeds_target; no rent'): gate()

    def test_gate_limits_are_the_ones_the_pod_enforces(self):
        text=(job.HERE/'bench.py').read_text()
        for used in ('min(COPY_LIMIT_S,','min(RUNTIME_LIMIT_S,','min(load+LOAD_LIMIT_S,','>=LOAD_LIMIT_S+INFERENCE_MIN_S,'): self.assertEqual(text.count(used),1,used)
        self.assertEqual(Path(job.__file__).read_text().count('(TARGET_MINUTES-10-QWEN_BOOT_MINUTES) if WORKLOAD == "qwen4"'),1)
        self.assertIn("- 'experiments/gpulab/cold_gate.py'",(Path(job.__file__).parents[2]/'.github/workflows/qwen4-gpu.yml').read_text())

    def refused_rental(self,gate):
        template=dict(id=job.TEMPLATE,docker_image="daturaai/pytorch",docker_image_tag=job.TAG)
        real=job.load_module
        def keygen(cmd,**kwargs): Path(cmd[-1]+'.pub').write_text('ssh-ed25519 fake')
        with tempfile.TemporaryDirectory() as d,patch.object(job,'RESULTS',Path(d)),patch.object(job,'checked_context',return_value=('123','key')),patch.object(job,'load_module',side_effect=lambda n,p:gate if n=='cold_gate' else real(n,p)),\
             patch.object(job,'api',side_effect=with_cache([[template],[],{'count':1,'nodes':[self.node]},[],[],[]])) as api,patch.object(job.subprocess,'run',side_effect=keygen),patch.object(job.signal,'signal'),patch.object(job.time,'sleep'),patch('builtins.print'):
            with self.assertRaisesRegex(RuntimeError,'cold transfer gate refused: .*; no rent'): job.main()
            receipt=json.loads((Path(d)/'controller.json').read_text())
        self.assertFalse([c for c in api.call_args_list if c.args[0].endswith('/rent')])
        return receipt

    def test_refused_gate_sends_no_rent_request(self):
        refusal={'allow_paid_pod':False,'reasons':['too_slow']}
        gate=type('Gate',(),{'evaluate':staticmethod(lambda manifest:refusal)})
        self.assertEqual(self.refused_rental(gate)['cold_gate'],refusal)

    def test_gate_is_asked_again_just_before_the_rent_request(self):
        seen=[]; real=job.load_module('cold_gate',job.HERE.parent/'gpulab/cold_gate.py')
        def evaluate(manifest):  # the evidence ages between both checks
            seen.append(manifest)
            return real.evaluate(manifest|({'not_applicable':[]} if len(seen)==2 else {}))
        receipt=self.refused_rental(type('Gate',(),{'evaluate':staticmethod(evaluate)}))
        self.assertEqual(len(seen),2); self.assertEqual(receipt['cold_gate']['reasons'],['inventory_categories_unaccounted'])

    def test_missing_image_is_asked_again_right_before_the_rent_request(self):
        def run(*answers):
            asked=[]; answers=iter(answers)
            base=with_cache([[dict(id=job.TEMPLATE,docker_image='daturaai/pytorch',docker_image_tag=job.TAG)],[],{'count':1,'nodes':[self.node]}]+[[]]*9)
            def reply(path,*args,**kwargs):
                asked.append(path)
                if path.startswith('/executors/deployment-estimate'): return image()(path)|{'is_cached_template':False,'estimated_seconds':60}|next(answers)
                if path.endswith('/rent'): raise RuntimeError('stop at the paid request')
                return base(path,*args,**kwargs)
            def keygen(cmd,**kwargs): Path(cmd[-1]+'.pub').write_text('ssh-ed25519 fake')
            with tempfile.TemporaryDirectory() as d,patch.object(job,'RESULTS',Path(d)),patch.object(job,'checked_context',return_value=('123','key')),\
                 patch.object(job,'api',side_effect=reply),patch.object(job.subprocess,'run',side_effect=keygen),patch.object(job.signal,'signal'),patch.object(job.time,'sleep'),patch('builtins.print'):
                with self.assertRaises(RuntimeError) as stop: job.main()
                return str(stop.exception),asked,json.loads((Path(d)/'controller.json').read_text())
        rents=lambda asked:[i for i,x in enumerate(asked) if x.endswith('/rent')]
        for change in ({'estimated_seconds':121},{'is_slow_machine':True},{'estimated_seconds':None},{'is_cached_template':None}):
            with self.subTest(change=change):
                error,asked,receipt=run({},change); self.assertIn('not verified cached; no rent',error)
                self.assertEqual(len([x for x in asked if 'deployment-estimate' in x]),2); self.assertEqual((rents(asked),receipt['attempts']),([],[]))
        error,asked,receipt=run({},{}); rent=rents(asked); self.assertEqual(len(rent),1,error)
        self.assertIn('deployment-estimate',asked[rent[0]-1]); self.assertEqual(receipt['cold_gate']['image_start_rule']['paid_transfer_bytes'],6491891139)

    def test_summary_agrees_with_selection(self):
        variants=[{},{'available_gpu_count':0},{'available_now':False},{'available_gpu_count':0},{'min_rentable_gpu_count':2},
                  {'min_rentable_gpu_count':True},{'disk_free_gb':39},{'ram_gb':29},{'cuda_driver':'12.7'},{'network_upload_mbps':99},
                  {'network_download_mbps':299},{'tier':'spot'},{'tier':[]},{'price_per_gpu_hour':.401},{'price_per_gpu_hour':float('nan')},
                  {'gpu_count':2,'disk_free_gb':80},{'gpu_count':2,'ram_gb':60,'disk_free_gb':78}]
        for change in variants:
            feed={'count':1,'nodes':[self.node|change]}
            with self.subTest(change=change):
                got=job.catalogue_summary(feed)
                self.assertEqual(got['qualifying'],len(job.candidate_offers(feed)))
                self.assertEqual(sum(b['nodes'] for b in got['only_blocker'].values()),int(bool(change)))

    def quote(self,feed,**patches):
        env={'CONFIRM':job.QUOTE_CONFIRM,'GITHUB_REPOSITORY':'ILayZ/gpu-lab','GITHUB_REF':'refs/heads/main','GITHUB_RUN_ATTEMPT':'1','GITHUB_RUN_ID':'123','GITHUB_WORKFLOW_REF':'ILayZ/gpu-lab/.github/workflows/qwen4-gpu.yml@refs/heads/main','GITHUB_EVENT_NAME':'workflow_dispatch','GITHUB_ACTOR':'ILayZ','GITHUB_TRIGGERING_ACTOR':'ILayZ','LIUM_CACHE_ACCOUNT_READ_KEY':'account-read','LIUM_API_KEY':'fake'}
        template=dict(id=job.TEMPLATE,docker_image="daturaai/pytorch",docker_image_tag=job.TAG)
        def keygen(cmd,**kwargs): Path(cmd[-1]+'.pub').write_text('ssh-ed25519 fake')
        def fake_api(path,method="GET",body=None,key=None):
            self.assertEqual(method,'GET','no quote or rent request without a qualifying offer')
            if path.startswith('/volumes'): return staged()(path)
            return [template] if path=='/templates' else feed if path=='/public/v1/nodes' else []
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,env,clear=True),patch.multiple(job,RESULTS=Path(d),api=fake_api,**patches),\
                patch.object(job.subprocess,'run',side_effect=keygen),patch.object(job.signal,'signal'),patch.object(job.time,'sleep'),patch('builtins.print') as out:
            with self.assertRaisesRegex(RuntimeError,'no qualifying catalogue offer; no rent'):job.quote_only()
            return json.loads((Path(d)/'quote-only.json').read_text()),' '.join(str(a) for c in out.call_args_list for a in c.args)

    def test_empty_quote_explains_itself_and_stays_free(self):
        feed={'count':1,'nodes':[self.node|{'price_per_gpu_hour':.41}]}
        receipt,log=self.quote(feed)
        self.assertEqual(receipt['catalogue_summary']['only_blocker'],{'price':{'nodes':1,'cheapest_usd_per_hour':.41}})
        self.assertIn('Catalogue summary:',log)
        self.assertEqual((receipt['state'],receipt['paid_rental'],receipt['named_rent_requests']),('quote_failed_no_named_rent',False,0))
        def broken(feed): raise ValueError('PRIVATE')
        receipt,log=self.quote(feed,catalogue_summary=broken)
        self.assertNotIn('catalogue_summary',receipt)
        self.assertIn('Catalogue summary unavailable',log);self.assertNotIn('PRIVATE',log)
        self.assertEqual((receipt['state'],receipt['paid_rental']),('quote_failed_no_named_rent',False))

    def test_context_isolated_and_wrong_name_guard(self):
        env={'CONFIRM':job.CONFIRM,'GITHUB_REPOSITORY':'ILayZ/gpu-lab','GITHUB_REF':'refs/heads/main','GITHUB_RUN_ATTEMPT':'1','GITHUB_RUN_ID':'123','GITHUB_WORKFLOW_REF':'ILayZ/gpu-lab/.github/workflows/qwen4-gpu.yml@refs/heads/main','GITHUB_EVENT_NAME':'workflow_dispatch','GITHUB_ACTOR':'ILayZ','GITHUB_TRIGGERING_ACTOR':'ILayZ','LIUM_CACHE_ACCOUNT_READ_KEY':'account-read','LIUM_API_KEY':'fake'}
        with patch.dict(os.environ,env,clear=True):self.assertEqual(job.checked_context()[0],'123')
        with patch.object(job,'api') as api:
            with patch.dict(os.environ,env|{'GITHUB_WORKFLOW_REF':'wrong'},clear=True),self.assertRaises(SystemExit):job.main()
            for wrong in ({'GITHUB_REPOSITORY':'ILayZ/lumine2-fnaf'}, {'GITHUB_WORKFLOW_REF':'ILayZ/lumine2-fnaf/.github/workflows/qwen4-gpu.yml@refs/heads/main'}):
                with patch.dict(os.environ,env|wrong,clear=True),self.assertRaises(SystemExit):job.main()
            self.assertEqual(job.delete_and_verify('fake','123e4567-e89b-12d3-a456-426614174000','aloma-bench-123'),'identity_mismatch_check_dashboard')
            api.assert_not_called()

    def test_forward_price_guard_before_boot_ready_and_full_ttl(self):
        now=dt.datetime.now(dt.timezone.utc); hard_end=now+dt.timedelta(hours=1)
        row={'status':'PENDING','price':None,'pending_price':.41,'price_change_effective_at':(now+dt.timedelta(minutes=40)).isoformat()}
        with self.assertRaisesRegex(RuntimeError,'price increase overlaps rental'):job.check_price(row,hard_end)
        with self.assertRaisesRegex(RuntimeError,'price increase overlaps rental'):job.check_price({'status':'PENDING','price':None,'intro_normal_price':.41,'intro_ends_at':now.isoformat()},hard_end)
        with self.assertRaisesRegex(RuntimeError,'invalid future billed hourly rate'):job.check_price(row|{'pending_price':float('nan')},hard_end)
        self.assertIsNone(job.check_price(row|{'price_change_effective_at':(hard_end+dt.timedelta(seconds=1)).isoformat()},hard_end))
        self.assertIsNone(job.check_price({'status':'PENDING','price':None,'pending_price':.40},hard_end))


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
        row=dict(id=pod,pod_name=name,executor_id=test_job.NODE,gpu_count="1",status="RUNNING",rental_tier="secure",price=.40,volume={'id':VOLUME},
                 ssh_connect_cmd="ssh -p 40100 root@85.247.15.144",removal_scheduled_at=dt.datetime.now(dt.timezone.utc).isoformat())
        template=dict(id=job.TEMPLATE,docker_image="daturaai/pytorch",docker_image_tag=job.TAG)
        pending=row|{"status":"PENDING","rental_tier":" ","price":None}
        replies=[[template],[],{"count":1,"nodes":[self.node]},[],{"success":True,"pod_id":pod},pending,{},pending,row,{},[],{"pod_id":pod,"removed":True}]
        env={'CONFIRM':job.CONFIRM,'GITHUB_REPOSITORY':'ILayZ/gpu-lab','GITHUB_REF':'refs/heads/main','GITHUB_RUN_ATTEMPT':'1','GITHUB_RUN_ID':'123','GITHUB_WORKFLOW_REF':'ILayZ/gpu-lab/.github/workflows/qwen4-gpu.yml@refs/heads/main','GITHUB_EVENT_NAME':'workflow_dispatch','GITHUB_ACTOR':'ILayZ','GITHUB_TRIGGERING_ACTOR':'ILayZ','LIUM_CACHE_ACCOUNT_READ_KEY':'account-read','LIUM_API_KEY':'fake'}
        def fake_run(cmd,**kwargs):
            if cmd[0]=='ssh':
                evidence=json.loads((Path(d)/'controller.json').read_text())['identity_check']
                self.assertEqual((evidence['result'],evidence['observed_status'],evidence['observed_tier']),('identity_confirmed','RUNNING','secure'))
            if cmd[0]=='ssh-keygen':Path(cmd[-1]+'.pub').write_text('ssh-ed25519 fake')
            elif 'mkdir -p' in cmd[-1]:
                self.assertEqual(json.loads((Path(d)/'controller.json').read_text())['identity_check']['observed_tier'],'secure')
                with tarfile.open(fileobj=io.BytesIO(kwargs['input']),mode='r:gz') as t:self.assertEqual(t.getnames(),[Path(f).name for f in job.PACKAGE_FILES]+['launch.json']);self.assertEqual(json.load(t.extractfile('launch.json')),{'gpu_model':'RTX 4090','min_vram_gb':24,'min_ram_gb':30,'min_disk_gb':40,'min_volume_mb_s':45,'copy_streams':4,'task_set':'rules'})
            elif 'tar -czf' in cmd[-1]:kwargs['stdout'].write(test_job.results_archive({'qwen-report.json':b'{}'}))
            return type('Result',(),{'returncode':0})()
        def fake_popen(cmd,**kwargs):
            self.assertRegex(cmd[-1],r'run.sh cuda [0-9]+$');return test_job.FakeRun(0)
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,env,clear=True):
            with patch.object(job,'RESULTS',Path(d)),patch.object(job,'api',side_effect=with_cache(replies)) as api,patch.object(job.subprocess,'run',side_effect=fake_run),patch.object(job.subprocess,'Popen',side_effect=fake_popen),patch.object(job,'validate_qwen_results') as validate,patch.object(job.signal,'signal'),patch.object(job.time,'sleep'):
                job.main();validate.assert_called_once_with(Path(d),'RTX 4090')
                receipt=json.loads((Path(d)/'controller.json').read_text());self.assertEqual(receipt['state'],'finished');self.assertEqual(receipt['cleanup'],'verified_absent');self.assertEqual(receipt['target_minutes'],60);self.assertEqual(receipt['price_cap_usd_per_hour'],.40);self.assertEqual(receipt['max_requested_hours'],1);self.assertLessEqual(receipt['price_cap_usd_per_hour']*receipt['max_requested_hours'],.40)
                rents=[c for c in api.call_args_list if c.args[0].endswith('/rent')];self.assertEqual(len(rents),1);self.assertEqual(rents[0].args[2]['expected_price_per_gpu_hour'],.39)
                schedule=[c for c in api.call_args_list if c.args[0].endswith('/schedule-removal')];self.assertEqual(len(schedule),1)
                self.assertAlmostEqual((job.utc(schedule[0].args[2]['removal_scheduled_at'])-job.utc(receipt['request_utc'])).total_seconds(),54*60)
                self.assertTrue(any(c.args[:2]==(f'/pods/{pod}?expected_name={name}','DELETE') for c in api.call_args_list))


    def test_pending_price_after_target_before_ttl_deletes_without_ssh(self):
        pod="123e4567-e89b-12d3-a456-426614174000"; name=job.pod_name("123"); now=dt.datetime.now(dt.timezone.utc)
        row=dict(id=pod,pod_name=name,executor_id=test_job.NODE,gpu_count="1",status="PENDING",rental_tier=" ",price=None,pending_price=.41,price_change_effective_at=(now+dt.timedelta(minutes=40)).isoformat(),removal_scheduled_at=now.isoformat())
        template=dict(id=job.TEMPLATE,docker_image="daturaai/pytorch",docker_image_tag=job.TAG)
        replies=[[template],[],{"count":1,"nodes":[self.node]},[],{"success":True,"pod_id":pod},row,{},row,{},[],{"pod_id":pod,"removed":True}]
        env={'CONFIRM':job.CONFIRM,'GITHUB_REPOSITORY':'ILayZ/gpu-lab','GITHUB_REF':'refs/heads/main','GITHUB_RUN_ATTEMPT':'1','GITHUB_RUN_ID':'123','GITHUB_WORKFLOW_REF':'ILayZ/gpu-lab/.github/workflows/qwen4-gpu.yml@refs/heads/main','GITHUB_EVENT_NAME':'workflow_dispatch','GITHUB_ACTOR':'ILayZ','GITHUB_TRIGGERING_ACTOR':'ILayZ','LIUM_CACHE_ACCOUNT_READ_KEY':'account-read','LIUM_API_KEY':'fake'}
        def keygen(cmd,**kwargs):
            self.assertEqual(cmd[0],'ssh-keygen');Path(cmd[-1]+'.pub').write_text('ssh-ed25519 fake')
        with tempfile.TemporaryDirectory() as d,patch.dict(os.environ,env,clear=True):
            with patch.object(job,'RESULTS',Path(d)),patch.object(job,'api',side_effect=with_cache(replies)) as api,patch.object(job.subprocess,'run',side_effect=keygen),patch.object(job.subprocess,'Popen') as popen,patch.object(job.signal,'signal'),patch.object(job.time,'sleep'):
                with self.assertRaisesRegex(RuntimeError,'price increase overlaps rental'):job.main()
                popen.assert_not_called();receipt=json.loads((Path(d)/'controller.json').read_text());self.assertEqual(receipt['cleanup'],'verified_absent')
                self.assertEqual(len([c for c in api.call_args_list if c.args[0].endswith('/rent')]),1)
                self.assertTrue(any(c.args[:2]==(f'/pods/{pod}?expected_name={name}','DELETE') for c in api.call_args_list))

    def test_empty_tier_boot_expiry_and_missing_running_abort_without_ssh(self):
        pod="123e4567-e89b-12d3-a456-426614174000"; name=job.pod_name("123"); now=dt.datetime.now(dt.timezone.utc)
        template=dict(id=job.TEMPLATE,docker_image="daturaai/pytorch",docker_image_tag=job.TAG)
        for state,value,price,error in [("PENDING"," ",.40,"boot failed or exceeded"),("RUNNING",None,.40,"rental_tier_mismatch"),("PENDING","unknown",.40,"rental_tier_mismatch"),("RUNNING","secure",None,"unexpected billed hourly rate")]:
            row=dict(id=pod,pod_name=name,executor_id=test_job.NODE,gpu_count="1",status=state,rental_tier=value,price=price,removal_scheduled_at=now.isoformat())
            replies=[[template],[],{"count":1,"nodes":[self.node]},[],{"success":True,"pod_id":pod},row,{},row,{},[],{"pod_id":pod,"removed":True}]
            env={'CONFIRM':job.CONFIRM,'GITHUB_REPOSITORY':'ILayZ/gpu-lab','GITHUB_REF':'refs/heads/main','GITHUB_RUN_ATTEMPT':'1','GITHUB_RUN_ID':'123','GITHUB_WORKFLOW_REF':'ILayZ/gpu-lab/.github/workflows/qwen4-gpu.yml@refs/heads/main','GITHUB_EVENT_NAME':'workflow_dispatch','GITHUB_ACTOR':'ILayZ','GITHUB_TRIGGERING_ACTOR':'ILayZ','LIUM_CACHE_ACCOUNT_READ_KEY':'account-read','LIUM_API_KEY':'fake'}
            def keygen(cmd,**kwargs):
                self.assertEqual(cmd[0],'ssh-keygen');Path(cmd[-1]+'.pub').write_text('ssh-ed25519 fake')
            with self.subTest(state=state,value=value),tempfile.TemporaryDirectory() as d,patch.dict(os.environ,env,clear=True):
                # The clock stands still until the rent request, then it is just past the 8 minute boot limit.
                with patch.object(job,'RESULTS',Path(d)),patch.object(job,'api',side_effect=with_cache(replies)) as api,patch.object(job.subprocess,'run',side_effect=keygen),patch.object(job.subprocess,'Popen') as popen,patch.object(job.signal,'signal'),patch.object(job.time,'sleep'),patch.object(job.time,'monotonic',side_effect=lambda:481 if any(c.args[0].endswith('/rent') for c in api.call_args_list) else 0):
                    with self.assertRaisesRegex(RuntimeError,error):job.main()
                    popen.assert_not_called();receipt=json.loads((Path(d)/'controller.json').read_text());self.assertEqual(receipt['cleanup'],'verified_absent')
                    self.assertEqual(len([c for c in api.call_args_list if c.args[0].endswith('/rent')]),1)
                    self.assertTrue(any(c.args[:2]==(f'/pods/{pod}?expected_name={name}','DELETE') for c in api.call_args_list))


class RuntimePilot(unittest.TestCase):
    def setUp(self):
        names=('WORKLOAD','POD_PREFIX','PACKAGE_FILES','RUN_MODE','HERE','RESULTS','REMOTE','CONFIRM','QUOTE_CONFIRM','MAX_RENT_ATTEMPTS','MAX_PRICE','MIN_RAM','MIN_ALLOC_RAM','MIN_DISK','MIN_DOWN','TARGET_MINUTES','TARGET_TIER','MIN_VRAM','SETTINGS','VOLUME_ID','SOURCE_RUN','RUNTIME_SOURCE_RUN','SKIP_NODES')
        restore=patch.multiple(job,**{n:getattr(job,n) for n in names});restore.start();self.addCleanup(restore.stop)
        self.rc=job.load_module("rt_contract",job.HERE.parent/"model_cache/runtime_cache.py")
        self.cache=job.load_module("model_cache",job.HERE.parent/"model_cache/cache.py")
        self.pins=json.loads((job.HERE.parent/"qwen4/pins.json").read_text())
        self.run="53148463957"
    def env(self):
        return {"QWEN_TIER":"secure","QWEN_MINUTES":"60","QWEN_VOLUME":self.rc.VOLUME_ID,
                "QWEN_SOURCE_RUN":self.rc.SOURCE_RUN,"QWEN_RUNTIME_SOURCE_RUN":self.run}
    def weight(self):
        rc=self.rc; plan=self.cache.manifest(self.cache.read_plan(self.pins))
        return {"name":rc.VOLUME_NAME,"description":rc.DESCRIPTION,"source_run":rc.SOURCE_RUN,"state":"ready",
                "volume_id":rc.VOLUME_ID,"requested_at":rc.REQUESTED_AT,"created_at":rc.CREATED_AT,
                "expires_at":rc.EXPIRES_AT,"manifest_path":rc.WEIGHT_MANIFEST,"manifest_sha256":rc.WEIGHT_SHA,
                "total_bytes":rc.WEIGHT_TOTAL,"stored_bytes":rc.WEIGHT_STORED,
                "max_cost_usd":.08,"new_volume_gb_hour_price_usd":float(rc.RATE),
                "objects":[{k:o[k] for k in ("path","bytes","sha256")} for o in plan["objects"]]}
    def test_pilot_configuration_requires_runtime_run_and_binds_confirmation(self):
        for changes in ({"QWEN_RUNTIME_SOURCE_RUN":""},{"QWEN_RUNTIME_SOURCE_RUN":"../bad"},{"QWEN_RUNTIME_SOURCE_RUN":"1234567890"},
                        {"QWEN_SOURCE_RUN":"123"},{"QWEN_VOLUME":VOLUME}):
            with self.subTest(changes=changes),patch.dict(os.environ,self.env()|changes,clear=True),self.assertRaises(SystemExit):
                job.configure_qwen()
        with patch.dict(os.environ,self.env(),clear=True):job.configure_qwen()
        self.assertEqual(job.RUN_MODE,"cuda-cache")
        self.assertTrue(job.CONFIRM.endswith("runtime cache run "+self.run+" with default settings"))
        self.assertTrue(job.QUOTE_CONFIRM.endswith("runtime cache run "+self.run+" with default settings"))
        self.assertIn("../model_cache/runtime_cache.py",job.PACKAGE_FILES)
        self.assertTrue(all((job.HERE/p).is_file() for p in job.PACKAGE_FILES))
    def test_verified_runtime_receipt_and_exact_listing(self):
        with patch.dict(os.environ,self.env(),clear=True):job.configure_qwen()
        rc=self.rc;receipt=rc.receipt_fields(self.pins,self.run)|{"state":"ready"}
        files=[{"name":rc.RUNTIME_ROOT,"size":0},{"name":rc.ASSET_PATH,"size":rc.ASSET_BYTES},
               {"name":rc.MANIFEST_PATH,"size":len(rc.manifest_bytes(self.pins))}]
        page={"files":files,"folders":[],"next_cursor":None}
        weight=self.weight()
        def load(name,path):return rc if name=="runtime_cache" else self.cache
        with patch.object(job,"load_module",side_effect=load),patch.object(rc,"read_bounded_json",return_value=receipt):
            out={"cache":{}}
            with patch.object(job,"api",return_value=page) as api:job.verify_runtime_cache("account-read",out,weight)
            self.assertEqual(out["cache"]["runtime"]["sha256"],rc.ASSET_SHA)
            self.assertEqual(out["cache"]["runtime"]["source_run"],self.run)
            self.assertEqual(api.call_args.kwargs["key"],"account-read")
            for bad in (page|{"files":files[:2]},page|{"files":files+[files[-1]]},
                        page|{"folders":["foreign/"]},page|{"next_cursor":"more"},
                        page|{"files":[files[0],files[1]|{"size":rc.ASSET_BYTES-1},files[2]]}):
                with self.subTest(bad=bad),patch.object(job,"api",return_value=bad),self.assertRaises(RuntimeError):
                    job.verify_runtime_cache("account-read",{"cache":{}},weight)
        with patch.object(job,"load_module",side_effect=load),patch.object(rc,"read_bounded_json",return_value=receipt|{"state":"failed"}),patch.object(job,"api") as api,self.assertRaises(RuntimeError):
            job.verify_runtime_cache("account-read",{"cache":{}},weight)
        api.assert_not_called()


    def gate_fixture(self,offer):
        rc=self.rc
        return {"cache":{"state":"receipt_and_sizes_match","source_run":rc.SOURCE_RUN,"bytes":32_897_838_496,
                         "manifest_sha256":rc.WEIGHT_SHA,
                         "runtime":{"state":"receipt_and_sizes_match","source_run":self.run,"volume_id":rc.VOLUME_ID,
                                    "weight_source_run":rc.SOURCE_RUN,"weight_manifest_sha256":rc.WEIGHT_SHA,
                                    "bytes":rc.ASSET_BYTES,"sha256":rc.ASSET_SHA,
                                    "manifest_sha256":hashlib.sha256(rc.manifest_bytes(self.pins)).hexdigest(),
                                    "checked_utc":dt.datetime.now(dt.timezone.utc).isoformat()}},
                "image_preflight":NODE_IMAGE|{"node":offer["id"],"template":job.TEMPLATE,"tag":job.TAG,
                                              "checked_utc":dt.datetime.now(dt.timezone.utc).isoformat()}}
    def offer(self):
        return test_job.SafetyTests().node()|{"tier":"secure","selected_tier":"secure","selected_price":.40,
                                               "price_per_gpu_hour":.40,"ram_gb":55,"disk_free_gb":100,
                                               "network_download_mbps":300,"gpu_count":1,"gpu_driver":"595.58.03"}
    def test_runtime_volume_gate_exact_bytes_and_full_copy_reserve(self):
        with patch.dict(os.environ,self.env(),clear=True):job.configure_qwen()
        offer=self.offer();receipt=self.gate_fixture(offer)
        manifest=job.cold_manifest(offer,receipt)
        dep=[a for a in manifest["artifacts"] if a["kind"]=="dependency"]
        self.assertEqual(len(dep),1);self.assertEqual(dep[0]["source"],"volume")
        self.assertIs(dep[0]["proof"]["verified"],True)
        self.assertEqual(dep[0]["bytes"],self.rc.ASSET_BYTES)
        self.assertEqual(dep[0]["sha256"],self.rc.ASSET_SHA)
        self.assertEqual(manifest["volume_trial"]["hard_cap_seconds"],660)
        with patch("builtins.print"):job.cold_gate(offer|{"network_download_mbps":None},receipt)
        report=receipt["cold_gate"]
        self.assertEqual(report["bytes_by_source"],{"cold":0,"volume":32_897_838_496+244_927_963,"local":0,"provider_free":0})
        self.assertEqual(report["paid_transfer_budget_seconds"],660)
        self.assertEqual(report["reserve_seconds"],480+60+180+600+600)
        self.assertEqual(report["paid_transfer_budget_seconds"]+report["reserve_seconds"],2580)
        with patch.object(job,"TARGET_MINUTES",30),patch("builtins.print"),self.assertRaisesRegex(RuntimeError,"paid_transfer_plus_reserve_exceeds_target"):
            job.cold_gate(offer,receipt)
    def test_runtime_gate_rejects_moved_stale_or_missing_proof_no_cold_fallback(self):
        with patch.dict(os.environ,self.env(),clear=True):job.configure_qwen()
        offer=self.offer();ago=lambda t:(dt.datetime.now(dt.timezone.utc)-dt.timedelta(seconds=t)).isoformat()
        baseline=self.gate_fixture(offer)
        for changes in (None,{"source_run":"999"},{"volume_id":VOLUME},{"weight_source_run":"999"},
                        {"weight_manifest_sha256":"a"*64},{"bytes":1},{"sha256":"a"*64},
                        {"manifest_sha256":"a"*64},{"state":"failed"},{"checked_utc":ago(181)},
                        {"checked_utc":ago(-1)}):
            with self.subTest(changes=changes):
                receipt=self.gate_fixture(offer)
                if changes is None:del receipt["cache"]["runtime"]
                else:receipt["cache"]["runtime"].update(changes)
                manifest=job.cold_manifest(offer,receipt);dep=[a for a in manifest["artifacts"] if a["kind"]=="dependency"][0]
                self.assertEqual(dep["source"],"volume");self.assertIs(dep["proof"]["verified"],False)
                with patch("builtins.print"),self.assertRaisesRegex(RuntimeError,"verified_source_evidence_missing"):
                    job.cold_gate(offer,receipt)
        for change in (None,{"node":VOLUME},{"template":VOLUME},{"checked_utc":ago(181)}):
            receipt=self.gate_fixture(offer)
            if change is None:del receipt["image_preflight"]
            else:receipt["image_preflight"].update(change)
            with self.subTest(change=change),patch("builtins.print"),self.assertRaisesRegex(RuntimeError,"inventory_categories_unaccounted"):
                job.cold_gate(offer,receipt)
        with patch.object(job,"RUNTIME_SOURCE_RUN",None),patch("builtins.print"),self.assertRaisesRegex(RuntimeError,"verified_source_evidence_missing"):
            job.cold_gate(offer,baseline)
    def test_second_gate_refuses_runtime_disappeared_before_rent(self):
        with patch.dict(os.environ,self.env(),clear=True):job.configure_qwen()
        offer=self.offer();template=dict(id=job.TEMPLATE,docker_image="daturaai/pytorch",docker_image_tag=job.TAG)
        seen=[]
        def prove(key,receipt):
            seen.append(True);receipt["cache"]=self.gate_fixture(offer)["cache"]
            if len(seen)==2:del receipt["cache"]["runtime"]  # disappeared after quote
        def select(pubkey,run,attempt,excluded,key,receipt):
            receipt["image_preflight"]=self.gate_fixture(offer)["image_preflight"]
            job.cold_gate(offer,receipt)
            return offer
        def again(offer,key,receipt):receipt["image_preflight"]=self.gate_fixture(offer)["image_preflight"]
        def keygen(cmd,**kwargs):Path(cmd[-1]+'.pub').write_text('ssh-ed25519 fake')
        with tempfile.TemporaryDirectory() as d,patch.object(job,"RESULTS",Path(d)),patch.object(job,"checked_context",return_value=("123","key")),patch.object(job,"verify_cached_image",side_effect=again) as image,patch.object(job,"api",return_value=[template]) as api,patch.object(job,"list_pods",return_value=[]),patch.object(job,"verify_cache",side_effect=prove),patch.object(job,"select_live_offer",side_effect=select),patch.object(job,"cleanup_after_dry_run",return_value="verified_absent"),patch.object(job.subprocess,"run",side_effect=keygen),patch.object(job.signal,"signal"),patch("builtins.print"):
            with self.assertRaisesRegex(RuntimeError,"verified_source_evidence_missing.*no rent"):job.main()
            receipt=json.loads((Path(d)/"controller.json").read_text())
        self.assertEqual(len(seen),2);image.assert_called_once()
        self.assertEqual(receipt["cleanup"],"verified_absent")
        self.assertFalse(any(c.args[0].endswith("/rent") for c in api.call_args_list))

if __name__=='__main__':unittest.main()
