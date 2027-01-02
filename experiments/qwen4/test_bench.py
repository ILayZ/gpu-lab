import csv
import hashlib
import io
import json,sys
import os
from pathlib import Path
import signal
import subprocess
import struct
import tempfile
import threading
import time
import unittest
from unittest.mock import patch
import bench


class Response(io.BytesIO):
    pass


PLAIN={'thinking_seed':None,'thinking_closed':True,'thinking_stop':None,'thinking_tokens':0,'thinking_s':0.0}


def generated(text,stop='eos',tokens=9):
    return Response(b'data: '+json.dumps({'content':text,'stop':True,'stop_type':stop,'timings':{'prompt_n':9,'predicted_n':tokens,'predicted_per_second':40,'prompt_per_second':300}}).encode()+b'\n\n')


def row_of(task,mode,repeat,text):
    """A complete report row as the pod writes it."""
    thought={'thinking_seed':17+repeat,'thinking_closed':True,'thinking_stop':'word','thinking_tokens':900,'thinking_s':6.0} if mode=='think' else PLAIN
    return dict(id=task['id'],mode=mode,repeat=repeat,response=text,**bench.grade(task,text),ttft_s=.1,elapsed_s=1,prompt_tokens=100,cache_tokens=0,output_tokens=20,decode_tps=40,prompt_tps=300,
                stop_type='eos',token_limited=False,**thought,template=bench.template_evidence(task['prompt']+('<think>' if mode=='think' else ''),task))


def rendered(task,tail='<think></think>'): return Response(json.dumps({'prompt':task['prompt']+tail}).encode())


class ContractSmoke(unittest.TestCase):
    def test_model_goes_only_to_a_large_enough_local_volume(self):
        overlay='21 1 0:50 / / rw,relatime - overlay overlay rw,lowerdir=/x\n'
        volume='30 21 253:3 /pods/1 /root rw,relatime shared:5 - ext4 /dev/mapper/pod-1 rw\n'
        def check(table,work='/root/qwen4-bench/work',free=161*10**9):
            events=[]
            with patch.object(bench,'WORK',Path(work)),patch.object(bench.shutil,'disk_usage',return_value=type('Disk',(),{'free':free})()),\
                 patch.object(bench,'event',lambda name,**fields:events.append(fields)):
                try: return bench.local_volume(table),events[0]
                except RuntimeError as err: return str(err),events[0]
        free,seen=check(overlay+volume)
        self.assertEqual((free,seen),(161*10**9,{'mount':'/root','fstype':'ext4','looks_encrypted':True,'free_bytes':161*10**9}))
        self.assertFalse(check(overlay+volume.replace('/dev/mapper/pod-1','/dev/sda1'))[1]['looks_encrypted'])
        self.assertEqual(check(overlay+volume,free=36*10**9)[0],36*10**9)
        self.assertIn('less than 36 GB',check(overlay+volume,free=36*10**9-1)[0])
        wrong='not on the local volume'
        for table,work in ((overlay,'/root/qwen4-bench/work'),(overlay+volume,'/tmp/qwen4-bench/work'),(overlay+volume,'/rootless/work'),('','/root/work'),
                           (overlay+volume.replace('ext4','overlay'),'/root/work'),(overlay+volume+volume.replace(' /root ',' /root/qwen4-bench '),'/root/qwen4-bench/work')):
            with self.subTest(work=work): self.assertIn(wrong,check(table,work)[0])
        with tempfile.TemporaryDirectory() as d:  # a link leads out of the volume
            real=Path(d).resolve(); (real/'volume').mkdir(); (real/'elsewhere').mkdir(); (real/'volume'/'work').symlink_to(real/'elsewhere')
            with patch.object(bench,'LOCAL_VOLUME',str(real/'volume')):
                table=overlay+volume.replace(' /root ',f" {real/'volume'} ")
                self.assertIn(wrong,check(table,real/'volume'/'work')[0]); self.assertEqual(check(table,real/'volume')[0],161*10**9)

    def test_format_and_decision_are_graded_apart(self):
        task=bench.TASKS[2]; right=json.dumps(task['expected']); n=len(task['expected'])
        def got(text): return tuple(bench.grade(task,text)[k] for k in ('format_ok','answer_found','correct','pass'))
        self.assertEqual(got(f' {right}\n'),(True,True,n,True))
        self.assertEqual(got(f'```json\n{right}\n```\n**Reasoning:** [1]'),(False,True,n,False))
        self.assertEqual(got('[1,0,0,0,0,0]'),(False,False,0,False))
        self.assertEqual(got('[true] [false'),(False,False,0,False))
        self.assertEqual(got(''),(False,False,0,False))
        # The first array counts, a corrected later one does not.
        wrong=json.dumps([not x for x in task['expected']])
        self.assertEqual(got(f'{wrong} Correction: {right}'),(False,True,0,False))

    def test_the_only_paid_download_is_small_and_bounded(self):
        seconds=bench.RUNTIME_BYTES*8/(300e6*.6)  # selection floor, planning rate of cold_gate.py
        self.assertLess(seconds,bench.RUNTIME_LIMIT_S); self.assertLess(bench.RUNTIME_BYTES,2_000_000_000); self.assertLessEqual(bench.RUNTIME_LIMIT_S,120)
        with patch.object(bench,'fetch',side_effect=RuntimeError('stop')) as fetch,self.assertRaises(RuntimeError): bench.install_binary('cuda',9)
        self.assertEqual(fetch.call_args.args[3:],(9,bench.RUNTIME_BYTES)); self.assertEqual(len(fetch.call_args.args[2]),64)

    def test_runtime_cache_missing_never_falls_back_to_download(self):
        with tempfile.TemporaryDirectory() as d,patch.object(bench,'WORK',Path(d)),patch.object(bench,'copy_runtime',side_effect=ValueError("missing runtime")),patch.object(bench,'fetch') as fetch:
            with self.assertRaisesRegex(ValueError,"missing runtime"):
                bench.install_binary('cuda',9,runtime_cached=True)
            fetch.assert_not_called()

    def test_runtime_copy_receipt_and_no_cold_fetch(self):
        rc=bench.runtime_cache()
        row={'name':rc.ASSET_NAME,'sha256':rc.ASSET_SHA,'bytes':rc.ASSET_BYTES,'copy_hash_s':.5}
        with patch.object(bench,'runtime_cache',return_value=rc),patch.object(rc,'copy_from_mount',return_value=row) as copy,patch.object(bench,'event') as event,patch.object(bench,'fetch') as fetch:
            bench.copy_runtime(9)
            copy.assert_called_once()
            event.assert_called_once_with('runtime_cached',file=rc.ASSET_NAME,bytes=rc.ASSET_BYTES,sha256=rc.ASSET_SHA,copy_hash_s=.5,mb_s=489.9)
            fetch.assert_not_called()
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);good={'event':'runtime_cached','file':rc.ASSET_NAME,'bytes':rc.ASSET_BYTES,'sha256':rc.ASSET_SHA}
            path=root/'events.jsonl';path.write_text(json.dumps(good))
            bench.validate_runtime_result(root,{'runtime_source':'volume'})
            for bad in ([good|{'sha256':'bad'}],[good,good],[good,{'event':'fetched','file':rc.ASSET_NAME}]):
                path.write_text('\n'.join(json.dumps(x) for x in bad))
                with self.assertRaises(RuntimeError):bench.validate_runtime_result(root,{'runtime_source':'volume'})

    def test_schema_compliance_needs_allowed_labels(self):
        words,flags=bench.TASKS[0],bench.TASKS[2]
        def got(task,answer): return tuple(bench.grade(task,json.dumps(answer))[k] for k in ('format_ok','schema_ok','answer_found','correct','pass'))
        right=words['expected']; n=len(right)
        self.assertEqual(got(words,right),(True,True,True,n,True))
        # The right shape with a label outside the enum: one wrong item, not schema output.
        self.assertEqual(got(words,['outside enum']+right[1:]),(True,False,True,n-1,False))
        self.assertEqual(got(flags,[int(x) for x in flags['expected']]),(False,False,False,0,False))
        fenced=bench.grade(words,'```json\n'+json.dumps(right)+'\n```'); self.assertEqual((fenced['schema_ok'],fenced['correct']),(False,n))
        for task in bench.TASKS: self.assertLessEqual(set(task['expected']),set(task['labels']))
        rows=[dict(id=t['id'],mode=m,repeat=r,token_limited=False,**PLAIN,**bench.grade(t,json.dumps(['outside enum']*n if t is words else t['expected']))) for t,m,r in bench.plan()]
        for row in bench.summarize(rows)[:2]: self.assertEqual((row['format_ok'],row['schema_ok'],row['correct_items']),(2,0,0),row['mode'])

    def test_answers_of_the_first_paid_run(self):
        real=json.loads((bench.HERE/'run_52941643376.json').read_text())
        got={t['id']:bench.grade(t,real[t['id']]) for t in bench.TASKS if t['set']=='v1'}
        self.assertEqual({k:(v['correct'],v['total']) for k,v in got.items()},{'GP21_confirm':(2,4),'GP25_wait':(3,5),'VL_validation':(6,6),'GP35_pairs':(5,5)})
        self.assertFalse(any(v['format_ok'] or v['pass'] for v in got.values()))

    def test_schema_is_sent_only_in_schema_mode(self):
        for task in (bench.TASKS[0],bench.TASKS[2]):
            for mode in ('free','schema'):
                text=json.dumps(task['expected'])
                raw=b'data: '+json.dumps({'content':text,'stop':True,'stop_type':'eos','timings':{'prompt_n':9,'predicted_n':9,'predicted_per_second':40,'prompt_per_second':300}}).encode()+b'\n\n'
                with patch.object(bench,'call',side_effect=[Response(json.dumps({"prompt":task['prompt']+"\n<assistant>"}).encode()),Response(raw)]) as call:
                    self.assertTrue(bench.complete(task,mode,0)['pass'])
                sent=[c.args[1] for c in call.call_args_list]
                self.assertEqual('json_schema' in sent[1],mode=='schema')
                self.assertNotIn(json.dumps(task['expected']),json.dumps(sent))
        schema=bench.answer_schema(bench.TASKS[0])
        self.assertEqual((schema['minItems'],schema['maxItems'],schema['items']['enum']),(4,4,bench.TASKS[0]['labels']))
        self.assertEqual(bench.answer_schema(bench.TASKS[2])['items'],{'type':'boolean'})

    def think(self,*generations,tail='<think>'):
        task=next(t for t in bench.TASKS if t['set']=='v2')
        with tempfile.TemporaryDirectory() as d,patch.object(bench,'RESULTS',Path(d)),patch.object(bench,'call',side_effect=[rendered(task,tail),*generations]) as call:
            row=bench.complete(task,'think',0)
            return task,row,[c.args[1] for c in call.call_args_list],[json.loads(x) for x in (Path(d)/'thinking.jsonl').read_text().splitlines()]

    def test_reasoning_then_answer_under_the_schema(self):
        task=next(t for t in bench.TASKS if t['set']=='v2'); right=json.dumps(task['expected'])
        task,row,sent,saved=self.think(generated('view 2 differs',stop='word',tokens=700),generated(right))
        self.assertTrue(row['pass']); self.assertEqual((row['thinking_tokens'],row['thinking_closed'],row['output_tokens']),(700,True,9))
        self.assertEqual(sent[0]['chat_template_kwargs'],{'enable_thinking':True,'reasoning_effort':'high'})
        self.assertEqual((sent[1]['n_predict'],sent[1]['stop'],sent[1]['preserved_tokens'],sent[1]['temperature']),(12288,['</think>'],['</think>'],1.0))
        self.assertNotIn('json_schema',sent[1])  # a schema would forbid the reasoning itself
        self.assertEqual((sent[2]['n_predict'],sent[2]['json_schema']),(512,bench.answer_schema(task))); self.assertTrue(sent[2]['prompt'].endswith('<think>view 2 differs</think>'))
        self.assertEqual(saved,[{'id':task['id'],'seed':17,'closed':True,'stop_type':'word','text':'view 2 differs'}])
        _,row,sent,_=self.think(generated('',stop='word',tokens=1),generated(right)); self.assertTrue(row['pass']); self.assertTrue(sent[2]['prompt'].endswith('<think></think>'))

    def test_unfinished_reasoning_gets_no_answer(self):
        for stop,tokens in (('limit',bench.THINK_TOKENS),('eos',300)):
            task=next(t for t in bench.TASKS if t['set']=='v2')
            _,row,sent,saved=self.think(generated('so '+json.dumps(task['expected']),stop=stop,tokens=tokens))
            self.assertEqual((len(sent),row['response'],row['pass'],row['answer_found'],row['correct'],row['token_limited'],saved[0]['closed']),(2,'',False,False,0,stop=='limit',False))

    def test_reasoning_file_must_match_the_report(self):
        rows=[row_of(t,m,r,json.dumps(t['expected'])) for t,m,r in bench.plan()]; good=[{'id':r['id'],'seed':r['thinking_seed'],'closed':True,'stop_type':'word','text':'so'} for r in rows if r['mode']=='think']
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'thinking.jsonl'
            with self.assertRaisesRegex(RuntimeError,'missing'): bench.check_thoughts(path,rows)
            def check(saved): path.write_text(''.join(json.dumps(x)+'\n' for x in saved)); bench.check_thoughts(path,rows)
            check(good)
            for bad in (good[:-1],good+good[:1],good[::-1],[good[0]|{'closed':False}]+good[1:],[good[0]|{'seed':18}]+good[1:],[good[0]|{'stop_type':'limit'}]+good[1:],[good[0]|{'text':None}]+good[1:]):
                with self.assertRaisesRegex(RuntimeError,'does not match'): check(bad)
            check(good)
            with patch.object(bench,'MAX_THINK_FILE',9),self.assertRaisesRegex(RuntimeError,'too large'): bench.check_thoughts(path,rows)

    def test_each_pass_reasons_with_its_own_seed(self):
        bench.select_tasks('review'); self.addCleanup(bench.select_tasks,'rules'); task=bench.TASKS[0]; bodies=[]; rows=[]
        for repeat in range(3):
            with tempfile.TemporaryDirectory() as d,patch.object(bench,'RESULTS',Path(d)),patch.object(bench,'call',side_effect=[rendered(task,'<think>'),generated('so',stop='word',tokens=7),generated('[true]')]) as call:
                rows.append(bench.complete(task,'think',repeat)); bodies.append([c.args[1] for c in call.call_args_list[1:]])
        self.assertEqual([(r['repeat'],r['thinking_seed']) for r in rows],[(0,17),(1,18),(2,19)]); self.assertEqual([b[0]['seed'] for b in bodies],[17,18,19])
        self.assertEqual(len({json.dumps(b[0]|{'seed':0},sort_keys=True) for b in bodies}),1)  # nothing else differs
        self.assertEqual([(b[1]['seed'],b[1]['temperature']) for b in bodies],[(17,0)]*3)

    def test_template_must_obey_the_reasoning_switch(self):
        with self.assertRaisesRegex(RuntimeError,'ignored the reasoning switch'): self.think(tail='<think></think>')
        with patch.object(bench,'call',side_effect=[rendered(bench.TASKS[0],'<think>')]),self.assertRaisesRegex(RuntimeError,'ignored the reasoning switch'): bench.complete(bench.TASKS[0],'schema',0)

    def test_reasoning_fits_the_context_and_the_hour(self):
        steps=bench.plan(); self.assertEqual(len(steps),136); self.assertEqual({t['set'] for t,m,_ in steps if m=='think'},{'v2'}); self.assertTrue(all(m=='think' for _,m,_ in steps[-24:]))
        self.assertGreaterEqual(bench.CONTEXT,bench.THINK_TOKENS+bench.OUT_TOKENS+1024)
        def done(left,rate=145,ordinary=40):
            """Reasonings started at the real guard when every one of them hits its cap."""
            left-=ordinary; n=0
            while n<24 and bench.time_for('think',left): left-=bench.THINK_TOKENS/rate+1; n+=1
            return n
        self.assertEqual(done(2884-269),24)  # start as measured in run 53203653135
        slowest=2884-bench.RUNTIME_LIMIT_S-bench.COPY_LIMIT_S-bench.LOAD_LIMIT_S
        self.assertEqual((slowest,done(slowest)),(2044,20)); self.assertGreater(done(slowest,rate=100),0)  # partial, not failed
        self.assertLess(bench.THINK_TOKENS/145,bench.THINK_LIMIT_S)
        with patch.object(bench,'call',return_value=generated('x')),self.assertRaisesRegex(RuntimeError,'time limit'): bench.stream({},bench.MAX_STREAM,-1)

    def test_stream_entry_point(self):
        task=bench.TASKS[0]; text=json.dumps(task['expected'])
        rows=[{'content':text[:8],'stop':False},{'content':text[8:],'stop':False},{'stop':True,'stop_type':'eos','timings':{'prompt_n':100,'predicted_n':32,'predicted_per_second':40,'prompt_per_second':300}}]
        raw=b''.join(b'data: '+json.dumps(x).encode()+b'\n\n' for x in rows)
        with patch.object(bench,'call',side_effect=[Response(json.dumps({"prompt":task['prompt']+"\n<assistant>"}).encode()),Response(raw)]):
            row=bench.complete(task,'free',0)
        self.assertTrue(row['pass']); self.assertEqual(row['output_tokens'],32)

    def test_v2_budget_stop_evidence_and_metadata(self):
        task=bench.TASKS[0]; text=json.dumps(task['expected'])
        def invoke(stop):
            raw=b'data: '+json.dumps({'content':text,'stop':True,'stop_type':stop,'timings':{'prompt_n':100,'predicted_n':bench.OUT_TOKENS,'predicted_per_second':40,'prompt_per_second':300}}).encode()+b'\n\n'
            with patch.object(bench,'call',side_effect=[Response(json.dumps({'prompt':task['prompt']+'<think>\n</think>'}).encode()),Response(raw)]) as call:
                answer=bench.complete(task,'free',0)
            self.assertEqual(call.call_args_list[1].args[1]['n_predict'],512)
            return answer
        row=invoke('limit');self.assertTrue(row['pass']);self.assertTrue(row['token_limited'])
        self.assertEqual(row['template']['thinking_marker_state'],'closed')
        self.assertFalse(invoke('eos')['token_limited'])
        with self.assertRaises(RuntimeError):invoke('none')
        def u32(x):return struct.pack('<I',x)
        def u64(x):return struct.pack('<Q',x)
        def st(x):
            b=x.encode();return u64(len(b))+b
        template='{% if enable_thinking %}<think>{% else %}</think>{% endif %}'
        gguf=b'GGUF'+u32(3)+u64(0)+u64(2)+st('tokenizer.ggml.tokens')+u32(9)+u32(8)+u64(2)+st('one')+st('two')+st('tokenizer.chat_template')+u32(8)+st(template)
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'small.gguf';path.write_bytes(gguf)
            info=bench.gguf_template_info(path)
            self.assertTrue(info['enable_thinking_key'])
            self.assertEqual(info['sha256'],hashlib.sha256(template.encode()).hexdigest())
            path.write_bytes(gguf[:-1])
            with self.assertRaises(RuntimeError):bench.gguf_template_info(path)

    def test_gpu_offload_needs_weights_on_the_device(self):
        # Line shapes captured from real b13816 logs. The CPU-only build prints
        # the "offloaded" line too, so it alone must never count.
        layers='0.01 I load_tensors: offloaded 7/7 layers to GPU\n'
        cpu='0.01 I load_tensors:   CPU_Mapped model buffer size =     4.94 MiB\n'
        gpu='0.01 I load_tensors:        CUDA0 model buffer size =    12.56 MiB\n'
        self.assertEqual(bench.gpu_offload(layers+cpu+gpu),(7,12.56))
        self.assertEqual(bench.gpu_offload((layers+cpu+gpu).replace('CUDA0','Vulkan0'),'Vulkan0'),(7,12.56))
        for text in ('',layers,layers+cpu,gpu,layers+gpu.replace('12.56','0.00'),
                     layers.replace('7/7','0/7')+gpu,layers+gpu.replace('model buffer','KV buffer')):
            with self.subTest(text=text),self.assertRaisesRegex(RuntimeError,'offload not confirmed'):
                bench.gpu_offload(text)

    def test_server_logs_placement(self):
        args=bench.server_args('llama-server','m.gguf')
        self.assertEqual(args[args.index('--log-verbosity')+1],'4')

    def test_report_and_mutations(self):
        rows=[]
        for task,mode,repeat in bench.plan():
            text=json.dumps(task['expected'])
            rows.append(row_of(task,mode,repeat,text))
        r={'model_revision':bench.PINS['model_revision'],'llama_commit':bench.PINS['llama_commit'],'tasks_sha256':bench.sha(bench.HERE/'tasks.json'),'device':'cuda','context':16384,'speculation':'none','lazy_mode':'auto','weights_verified':True,'weights_source':'volume','benchmark_protocol':bench.BENCH_PROTOCOL,'thinking':{'planned':24,'done':24},'output_token_cap':bench.OUT_TOKENS,'thinking_token_cap':bench.THINK_TOKENS,'copy_s':120,'load_s':50,'copy_bytes_per_s':1e8,'offloaded_layers':10,'gpu_model_mib':20000.0,'rows':rows,'passed':len(rows),'summary':bench.summarize(rows)}
        bench.validate_report(json.dumps(r).encode())
        for field,value in [('device','cpu'),('offloaded_layers',0),('gpu_model_mib',0.0),('gpu_model_mib',None),('passed',7),('copy_s',0),('weights_source','huggingface'),('summary',[])]:
            with self.assertRaises(RuntimeError): bench.validate_report(json.dumps(r|{field:value}).encode())
        last=len(rows)-1; self.assertEqual(rows[last]['mode'],'think')
        def changed(i,**fields): return r|{'rows':[row|fields if n==i else row for n,row in enumerate(rows)]}
        for i,fields in ((0,{'thinking_tokens':5}),(last,{'thinking_tokens':0}),(last,{'thinking_tokens':bench.THINK_TOKENS+1}),(last,{'thinking_closed':False}),(last,{'thinking_seed':18}),(last,{'thinking_seed':None}),(0,{'thinking_seed':17}),(last,{'thinking_stop':'limit'}),
                         (last,{'template':rows[0]['template']}),(0,{'template':rows[last]['template']}),(last,{'mode':'schema'})):
            with self.subTest(i=i,fields=fields),self.assertRaises(RuntimeError): bench.validate_report(json.dumps(changed(i,**fields)).encode())
        # A reasoning cut at its cap is a measured failure, not a broken run.
        cut={k:v for k,v in rows[last].items() if k in ('id','mode','repeat','template','thinking_s','thinking_seed')}|{'response':'','stop_type':None,'token_limited':True,'thinking_closed':False,'thinking_stop':'limit','thinking_tokens':bench.THINK_TOKENS}|bench.grade(bench.TASKS[-1],'')
        short=rows[:-1]+[cut]; fixed=r|{'rows':short,'passed':len(rows)-1,'summary':bench.summarize(short)}
        bench.validate_report(json.dumps(fixed).encode()); last_rule=fixed['summary'][-1]; self.assertEqual((last_rule['mode'],last_rule['answers'],last_rule['thinking_unfinished'],last_rule['completed_answers'],last_rule['limit_answers']),('think',4,1,3,1))
        ended=bench.summarize(rows[:-1]+[cut|{'thinking_stop':'eos','token_limited':False,'thinking_tokens':300}])[-1]; self.assertEqual((ended['completed_answers'],ended['limit_answers'],ended['thinking_unfinished']),(3,0,1))
        part=rows[:112+5]; partial=r|{'rows':part,'passed':len(part),'summary':bench.summarize(part),'thinking':{'planned':24,'done':5}}
        bench.validate_report(json.dumps(partial).encode()); self.assertEqual([(s['planned'],s['answers']) for s in partial['summary'] if s['mode']=='think'],[(4,4),(4,1)]+[(4,0)]*4)
        for bad in (partial|{'thinking':{'planned':24,'done':24}},partial|{'rows':rows[:112],'thinking':{'planned':24,'done':0}},partial|{'rows':rows[:100]}):
            with self.assertRaisesRegex(RuntimeError,'incomplete benchmark'): bench.validate_report(json.dumps(bad).encode())
        with self.assertRaises(RuntimeError): bench.validate_report(json.dumps(fixed|{'rows':rows[:-1]+[cut|{'response':'[]'}]}).encode())
        r['rows'][0]['correct']=0
        with self.assertRaises(RuntimeError): bench.validate_report(json.dumps(r).encode())


class Telemetry(unittest.TestCase):
    def setUp(self):
        d=tempfile.TemporaryDirectory(); self.addCleanup(d.cleanup)
        p=patch.multiple(bench,RESULTS=Path(d.name)/'results',WORK=Path(d.name)/'work',STAGE='start',SERVER_PID=None)
        p.start(); self.addCleanup(p.stop)
        for target in ('builtins.print',):
            q=patch(target); q.start(); self.addCleanup(q.stop)

    def events(self): return [json.loads(x) for x in (bench.RESULTS/'events.jsonl').read_text().splitlines()]

    def test_unsupported_metric_keeps_the_rest_of_the_row(self):
        out=subprocess.CompletedProcess([],0,'97, 22100, [N/A], 61, 2700\n')
        with patch.object(bench.subprocess,'run',return_value=out):
            self.assertEqual(bench.gpu_metrics(),['97','22100','','61','2700'])
        bench.WORK.mkdir(parents=True)
        with patch.object(bench,'gpu_metrics',side_effect=OSError),patch.object(bench,'SERVER_PID',os.getpid()):
            row=dict(zip(bench.SAMPLE_COLUMNS,bench.sample(),strict=True))
        self.assertEqual(row['gpu_util_percent'],''); self.assertGreater(row['server_rss_bytes'],0); self.assertGreater(row['disk_free_bytes'],0)

    def test_event_fields_may_be_called_name(self):
        # The GPU event has a `name`; this collision ended paid run 52896321438.
        bench.RESULTS.mkdir(parents=True)
        bench.event('gpu',name='NVIDIA GeForce RTX 4090')
        self.assertEqual((self.events()[0]['event'],self.events()[0]['name']),('gpu','NVIDIA GeForce RTX 4090'))

    def test_failure_and_time_limit_leave_the_reason(self):
        def broken(): raise ValueError('disk gone')
        def killed(): os.kill(os.getpid(),signal.SIGTERM); time.sleep(5)
        for action,error,text in ((broken,ValueError,'disk gone'),(killed,RuntimeError,'terminated by the controller time limit')):
            with self.subTest(text=text),self.assertRaises(error):
                with patch.object(bench,'gpu_metrics',return_value=['90','20000','300','60','2700']),bench.recorded():
                    (bench.RESULTS/'server.log').write_text('last words')
                    bench.stage('copy'); time.sleep(.1); action()
            last=self.events()[-1]
            self.assertEqual((last['event'],last['stage'],last['message'],last['server_log_tail']),('failed','copy',text,'last words'))
            samples=self.events()[-2]['stages']['copy']
            self.assertEqual((samples['gpu_memory_mib'],samples['gpu_util_percent']),(20000,90))

    def test_gpu_fits_by_memory_and_generation(self):
        for name,total,free in (('GeForce RTX 4090',24564,24120),('GeForce RTX 3090',24576,24200),('RTX A5000',24564,24100),('RTX 4500 Ada Generation',24570,24000),('GeForce RTX 5090',32607,32000)):
            with self.subTest(name=name):
                self.assertTrue(bench.gpu_fits('NVIDIA '+name,total,free)); self.assertFalse(bench.gpu_fits('NVIDIA '+name,20475,20400)); self.assertFalse(bench.gpu_fits('NVIDIA '+name,total,22499))
        for name in ('Tesla P40','NVIDIA TITAN RTX','Quadro RTX 6000','NVIDIA GeForce RTX 2080 Ti','RTX 4090',''):
            with self.subTest(name=name): self.assertFalse(bench.gpu_fits(name,24576,24200))

    def complete_run(self,metrics,before=lambda:None):
        gb=1024**3
        hardware={'gpu':'NVIDIA GeForce RTX 4090','vram_mib':24564,'vram_free_mib':24100,'driver':'580.1','ram_bytes':58*gb,'available_bytes':55*gb,'disk_bytes':200*10**9,'cpus':16}
        def answer(task,mode,repeat):
            time.sleep(.002); text=json.dumps(task['expected'])
            if mode=='think':
                with (bench.RESULTS/'thinking.jsonl').open('a') as f: f.write(json.dumps({'id':task['id'],'seed':17+repeat,'closed':True,'stop_type':'word','text':'so'})+'\n')
            return row_of(task,mode,repeat,text)
        class Server:
            pid=os.getpid()
            def terminate(self): pass
            def wait(self,timeout=None): return 0
        def copied(limit,streams=1):
            time.sleep(.05); return 1.0,{n:{'bytes':v[0],'sha256':v[1],'seconds':.1} for n,v in bench.PINS['weights'].items()}
        with patch.multiple(bench,resources=lambda:before() or hardware,install_binary=lambda mode,s:('llama',{},bench.PINS['llama_commit']),copy_weights=copied,
                            wait_ready=lambda proc,end:time.sleep(.05),gpu_offload=lambda text:(40,20000.0),complete=answer,
                            gpu_metrics=metrics),\
                patch.object(bench.subprocess,'run',return_value=subprocess.CompletedProcess([],0,'CUDA0: NVIDIA GeForce RTX 4090','')),patch.object(bench.subprocess,'Popen',return_value=Server()):
            with bench.recorded(): bench.run(3000)

    def volume(self,root,data=b'weights'*1000,manifest=True):
        pins=bench.PINS|{'weights':{'a.gguf':[len(data),hashlib.sha256(data).hexdigest()]}}
        cache=bench.model_cache(); rows=cache.read_plan(pins); path=root/rows[0].path; path.parent.mkdir(parents=True); path.write_bytes(data)
        if manifest: (root/f'models/{rows[0].repo}/{rows[0].revision}/manifest.json').write_text(json.dumps(cache.manifest(rows)))
        return pins,path

    def test_weights_come_only_from_a_complete_volume(self):
        for case,error in (('good',None),('no manifest','manifest missing'),('damaged','hash/size mismatch'),('empty mount','manifest missing')):
            with self.subTest(case=case),tempfile.TemporaryDirectory() as d:
                root,work=Path(d)/'mnt',Path(d)/'work'; root.mkdir(); work.mkdir(); bench.RESULTS.mkdir(parents=True,exist_ok=True)
                pins,path=self.volume(root,manifest=case!='no manifest')
                if case=='damaged': path.write_bytes(b'W'+path.read_bytes()[1:])
                if case=='empty mount': root=Path(d)/'other'; root.mkdir()
                with patch.multiple(bench,PINS=pins,VOLUME=root,WORK=work),patch.object(bench.subprocess,'run',side_effect=AssertionError('no download fallback')):
                    if error is None:
                        seconds,files=bench.copy_weights(30)
                        self.assertEqual((files['a.gguf']['bytes'],files['a.gguf']['sha256']),tuple(pins['weights']['a.gguf'])); self.assertGreater(seconds,0)
                        self.assertEqual((work/'a.gguf').read_bytes(),path.read_bytes())
                    else:
                        with self.assertRaisesRegex(ValueError,error): bench.copy_weights(30)
                        self.assertEqual(list(work.iterdir()),[])

    def test_a_pod_other_than_the_chosen_one_stops_before_the_copy(self):
        launch={'gpu_model':'RTX 5090','min_vram_gb':32,'min_ram_gb':60,'min_disk_gb':80,'min_volume_mb_s':45,'copy_streams':4,'task_set':'rules'}
        pod={'gpu':'NVIDIA GeForce RTX 5090','vram_mib':32607,'vram_free_mib':32100,'driver':'x','ram_bytes':60*1024**3,'available_bytes':55*1024**3,'disk_bytes':80*10**9,'cpus':8}
        bench.RESULTS.mkdir(parents=True,exist_ok=True); bench.check_launch(pod,launch)
        small={'gpu_model':'RTX 4090','min_vram_gb':24,'min_ram_gb':30,'min_disk_gb':40,'min_volume_mb_s':45,'copy_streams':4,'task_set':'rules'}
        bench.check_launch(pod|{'gpu':'NVIDIA GeForce RTX 4090','vram_mib':24564,'vram_free_mib':24040,'ram_bytes':28*1024**3,'available_bytes':24*1024**3,'disk_bytes':36*10**9},small)
        cases=[({'gpu':'NVIDIA GeForce RTX 4090'},{},'another GPU'),({'gpu':'NVIDIA GeForce RTX 5090 D'},{},'another GPU'),({'vram_mib':24564},{},'vram_mib'),({'vram_free_mib':29999},{},'vram_free_mib'),
               ({'ram_bytes':55*1024**3},{},'ram_bytes'),({'available_bytes':47*1024**3},{},'available_bytes'),({'disk_bytes':71*10**9},{},'disk_bytes'),
               ({},{'min_vram_gb':8},'outside'),({},{'min_ram_gb':60.0},'outside'),({},{'extra':1},'incomplete'),({},{'min_volume_mb_s':9},'outside'),({},{'copy_streams':9},'outside'),({},{'copy_streams':True},'outside'),({},{'task_set':'v2'},'unknown'),({},{'task_set':['rules']},'unknown'),({},{'gpu_model':None},'another GPU')]
        for change,choice,error in cases:
            with self.subTest(change=change,choice=choice),patch.object(bench,'resources',return_value=pod|change),patch.object(bench,'install_binary',side_effect=AssertionError('too late')),patch.object(bench,'copy_weights',side_effect=AssertionError('too late')):
                with self.assertRaisesRegex(RuntimeError,error): bench.run(3000,launch=launch|choice)

    def test_the_paid_command_needs_a_launch_choice(self):
        for text,error in (('null','launch choice incomplete'),('[]','launch choice incomplete'),('{','JSONDecodeError'),(None,'FileNotFoundError')):
            with self.subTest(text=text),tempfile.TemporaryDirectory() as d:
                for name in ('bench.py','pins.json','tasks.json','hardware.json'): (Path(d)/name).write_bytes((bench.HERE/name).read_bytes())
                if text is not None: (Path(d)/'launch.json').write_text(text)
                done=subprocess.run([sys.executable,'-I','-B',str(Path(d)/'bench.py'),'--run','3000'],capture_output=True,text=True,timeout=30)
                events=[json.loads(x) for x in (Path(d)/'results/events.jsonl').read_text().splitlines()]
                self.assertNotEqual(done.returncode,0); self.assertIn(error,done.stderr); self.assertEqual(events[-1]['event'],'failed')
                self.assertFalse([e for e in events if e['event']=='stage']); self.assertEqual(list((Path(d)/'work').iterdir()),[])

    def test_stuck_volume_read_ends_at_the_limit(self):
        bench.RESULTS.mkdir(parents=True,exist_ok=True); bench.WORK.mkdir(parents=True,exist_ok=True); free=threading.Event(); self.addCleanup(free.set)
        class Stuck:
            def stage_local(*a): free.wait(30); return []
        start=time.monotonic()
        with patch.object(bench,'model_cache',return_value=Stuck),self.assertRaisesRegex(RuntimeError,'time limit'): bench.copy_weights(-14.5)
        self.assertLess(time.monotonic()-start,5)
        self.assertIn('copying',[e['event'] for e in self.events()])

    def test_slow_volume_is_seen_after_ninety_seconds(self):
        total=sum(v[0] for v in bench.PINS['weights'].values()); gb=10**9
        slow=((15,.011),(60,.011),(75.3,2.158),(90.3,2.158),(150.6,4.306),(300,7.6),(600,17.19)); fast=((15,.011),(30.2,2.158),(90.9,12.272),(182.7,25.781))
        self.assertEqual([bench.too_slow(b*gb,total,t,600) for t,b in slow],[False]*3+[True]*4)
        self.assertFalse(any(bench.too_slow(b*gb,total,t,600) for t,b in fast))
        for t in range(90,600,5):  # just fast enough, seen in steps of 2.15 GB
            self.assertFalse(bench.too_slow(int(total*t/600/2.15e9)*2.15e9,total,t,600),t)

    def test_a_launch_picks_its_task_set(self):
        self.addCleanup(bench.select_tasks,'rules')
        self.assertEqual(json.loads((bench.HERE/'hardware.json').read_text())['tasks']['task_set'],{'default':'rules','options':list(bench.TASK_FILES)})
        rules=bench.plan(); bench.select_tasks('gamepilot'); own=bench.plan()
        self.assertEqual(({t['set'] for t,_,_ in own},len(own),sum(mode=='think' for _,mode,_ in own)),({'gp'},100,20)); self.assertEqual(bench.TASK_FILE.name,'gp_tasks.json')
        bench.select_tasks('review'); steps=bench.plan(); thoughts=[(t['id'],n) for t,m,n in steps if m=='think']
        self.assertEqual((len(steps),len(thoughts),len(set(thoughts))),(168,72,72)); self.assertEqual([n for _,n in thoughts],[0]*24+[1]*24+[2]*24)  # whole passes first
        self.assertEqual([x['planned'] for x in bench.summarize([])],[48,48,72])
        bench.select_tasks('rules'); self.assertEqual(bench.plan(),rules); self.assertEqual(len(rules),136)
        with self.assertRaisesRegex(RuntimeError,'unknown'): bench.select_tasks('../tasks')

    def test_the_small_archive_tells_a_slow_volume(self):
        # Seconds for the same 245 MB: one fast machine, then three slow ones.
        seconds={3.81:True,8.603:False,8.228:False,8.765:False}
        rc=bench.runtime_cache(); default=bench.copy_settings()['min_volume_mb_s']
        for s,good in seconds.items():
            row={'name':rc.ASSET_NAME,'bytes':rc.ASSET_BYTES,'sha256':rc.ASSET_SHA,'copy_hash_s':s}
            for least,passes in ((default,good),(10,True),(0,True)):
                with self.subTest(s=s,least=least),patch.object(rc,'copy_from_mount',return_value=row),patch.object(bench,'runtime_cache',return_value=rc),patch.object(bench,'event') as event:
                    if passes: bench.copy_runtime(60,least)
                    else:
                        with self.assertRaisesRegex(RuntimeError,r'volume too slow: (28|30) MB/s on the first 245 MB, this launch needs 45'): bench.copy_runtime(60,least)
                    event.assert_called_once()  # the speed is recorded either way

    def test_a_slow_archive_stops_before_unpacking_and_weights(self):
        asked=[]
        def install(mode,seconds,runtime_cached=False,least_mb_s=0): asked.append(least_mb_s); raise RuntimeError('volume too slow: test')
        bench.RESULTS.mkdir(parents=True,exist_ok=True)
        with patch.object(bench,'resources',return_value={}),patch.object(bench,'install_binary',install),patch.object(bench,'copy_weights',side_effect=AssertionError('too late')),self.assertRaisesRegex(RuntimeError,'too slow'):
            bench.run(3000,runtime_cached=True)
        self.assertEqual(asked,[45])

    def test_weights_are_read_in_the_chosen_streams(self):
        with tempfile.TemporaryDirectory() as d:
            root,work=Path(d)/'mnt',Path(d)/'work'; root.mkdir(); work.mkdir(); bench.RESULTS.mkdir(parents=True,exist_ok=True)
            pins,path=self.volume(root); cache=bench.model_cache(); cache.BLOCK=1000
            with patch.multiple(bench,PINS=pins,VOLUME=root,WORK=work),patch.object(bench,'model_cache',return_value=cache): bench.copy_weights(30,strict=True,streams=3)
            self.assertEqual((work/'a.gguf').read_bytes(),path.read_bytes())
            blocks=[e for e in self.events() if e['event']=='block']; size=path.stat().st_size
            self.assertEqual((sorted(b['block'] for b in blocks),sum(b['bytes'] for b in blocks)),(list(range((size+999)//1000)),size))

    def stopped_at(self,written,total=32_897_838_496):
        """written(t): bytes after t seconds. When does the check, run every 15 s, end the copy?"""
        last,moved=0,0
        for t in range(15,601,15):
            copied=min(total,written(t))
            if copied>last: last,moved=copied,t
            if copied==total: return None
            if bench.too_slow(copied,total,t,600,t-moved): return t
        return 600

    def test_more_streams_never_pay_longer_for_a_slow_volume(self):
        block=2*1024**3; mb=10**6
        steady=lambda speed: lambda t: int(speed*mb*t)
        together=lambda speed,streams: lambda t: int(speed*mb*t/(block*streams))*block*streams  # all streams finish their blocks at once
        self.assertEqual(self.stopped_at(lambda t:0),90)
        self.assertEqual(self.stopped_at(steady(29)),90)
        for streams in (1,4,8):
            with self.subTest(streams=streams): self.assertEqual(self.stopped_at(together(29,streams)),90)
        # The measured fast machine: 134 and 114 MB/s, also with blocks out of order.
        for speed in (134,114):
            self.assertIsNone(self.stopped_at(steady(speed)))
            for streams in (1,4): self.assertIsNone(self.stopped_at(together(speed,streams)),(speed,streams))
        # A mount that hangs after a good start is given 90 s, not the average's grace.
        self.assertEqual(self.stopped_at(lambda t: 134*mb*min(t,150)),240)
        self.assertFalse(bench.too_slow(100,100,500,600,400))  # all bytes are here, the hash is still running

    def test_slow_copy_ends_the_run_early(self):
        bench.RESULTS.mkdir(parents=True,exist_ok=True);bench.WORK.mkdir(parents=True,exist_ok=True);free=threading.Event();self.addCleanup(free.set)
        class Stuck:
            def stage_local(*a):free.wait(30);return []
        start=time.monotonic()
        with patch.multiple(bench,model_cache=lambda:Stuck,SPEED_CHECK_S=0,COPY_STEP=0),patch.object(threading.Thread,'join',lambda s,t=None:time.sleep(.01)),self.assertRaisesRegex(RuntimeError,'volume too slow: 0.0 of 32.9 GB in .* nothing new for'):
            bench.copy_weights(600,strict=True)
        self.assertLess(time.monotonic()-start,5)

    def test_runtime_ready_weights_have_no_watchdog_grace(self):
        bench.RESULTS.mkdir(parents=True,exist_ok=True);bench.WORK.mkdir(parents=True,exist_ok=True)
        free=threading.Event();self.addCleanup(free.set)
        class Stuck:
            def stage_local(*a):free.wait(30);return []
        start=time.monotonic()
        with patch.object(bench,'model_cache',return_value=Stuck),self.assertRaisesRegex(RuntimeError,'time limit'):
            bench.copy_weights(.05,strict=True)
        self.assertLess(time.monotonic()-start,2)

    def test_slow_sampler_cannot_fail_a_complete_run(self):
        # One nvidia-smi call outlives several stages; WAKE coalesces them.
        # Events, not sleeps: the call starts before the first stage ends and
        # returns only after the copy stage is over, whatever the machine load.
        inside=threading.Event()
        def slow():
            if not inside.is_set():
                inside.set(); end=time.monotonic()+10
                while bench.STAGE not in ('load','inference') and time.monotonic()<end: time.sleep(.005)
            return ['90','20000','300','60','2700']
        self.complete_run(slow,before=lambda:self.assertTrue(inside.wait(10)))
        with (bench.RESULTS/'gpu.csv').open() as f: seen={r['stage'] for r in csv.DictReader(f)}
        self.assertNotIn('copy',seen)
        self.assertEqual(bench.validate_directory(bench.RESULTS)['passed'],len(bench.plan()))
        self.assertIn('copy',self.events()[-2]['unsampled_stages'])

    def test_reason_reaches_stdout_when_the_disk_is_full(self):
        with patch.object(bench.Path,'open',side_effect=OSError(28,'No space left')),patch('builtins.print') as out:
            bench.event('failed',message='why')
        self.assertIn('why',out.call_args_list[0].args[0])

    def test_hour_over_during_reasoning_leaves_a_valid_partial_report(self):
        asked=[]
        def time_for(mode,left): asked.append(mode); return asked.count('think')<=3
        with patch.object(bench,'time_for',time_for): self.complete_run(lambda:['90','20000','300','60','2700'])
        report=bench.validate_directory(bench.RESULTS); self.assertEqual((report['thinking'],len(report['rows'])),({'planned':24,'done':3},115))

    def test_hour_over_before_reasoning_fails(self):
        with patch.object(bench,'time_for',lambda mode,left:mode!='think'),self.assertRaisesRegex(RuntimeError,'deadline'): self.complete_run(lambda:['90','20000','300','60','2700'])

    def test_complete_run_satisfies_the_controller_validator(self):
        self.complete_run(lambda:['90','20000','300','60','2700'])
        self.assertEqual(bench.validate_directory(bench.RESULTS)['passed'],len(bench.plan()))
        events=self.events()
        self.assertEqual([e['stage'] for e in events if e['event']=='stage'],['hardware','install','copy','load','inference'])
        self.assertTrue(all(a['run_s']<=b['run_s'] for a,b in zip(events,events[1:])))
        self.assertEqual({e['elapsed_s'] for e in events if e['event']=='answer'},{1})
        with (bench.RESULTS/'gpu.csv').open() as f: self.assertIn('inference',{r['stage'] for r in csv.DictReader(f)})
        path=bench.RESULTS/'events.jsonl'; whole=path.read_text()
        path.write_text(whole.replace('"stage": "copy"','"stage": "other"'))
        with self.assertRaisesRegex(RuntimeError,'incomplete timeline'): bench.validate_directory(bench.RESULTS)
        path.write_text(whole); path.write_text('\n'.join(path.read_text().splitlines()[:-1])+'\n')
        with self.assertRaisesRegex(RuntimeError,'incomplete timeline'): bench.validate_directory(bench.RESULTS)


if __name__=='__main__': unittest.main()
