"""Bounded pinned Qwen4 contract smoke, no generated code executes, stdlib only."""
import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import threading
import time
import urllib.request

HERE=Path(__file__).resolve().parent
PINS=json.loads((HERE/'pins.json').read_text())
TASKS=json.loads((HERE/'tasks.json').read_text())
RESULTS=HERE/'results'
WORK=HERE/'work'
BASE='http://127.0.0.1:18080'
MAX_RESPONSE=65536


def require(flag, message):
    if not flag: raise RuntimeError(message)


def atomic_json(path, obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def sha(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()


def fetch(url, path, digest, seconds, size=None):
    if path.exists():
        require((size is None or path.stat().st_size==size) and sha(path)==digest,'existing file digest/size mismatch')
        return 0.0
    start=time.monotonic()
    tmp=path.with_suffix(path.suffix+'.part')
    subprocess.run(['curl','-fsSL','--connect-timeout','20','--max-time',str(max(1,int(seconds))), '--max-filesize',str(size if size is not None else 1024**3),'--output',str(tmp),url],check=True)
    require((size is None or tmp.stat().st_size==size) and sha(tmp)==digest,'download digest/size mismatch')
    tmp.replace(path)
    return time.monotonic()-start


def install_binary(mode, seconds=240):
    tag=PINS['llama_tag']
    name=f'llama-{tag}-bin-ubuntu-'+('cuda-12.8-x64.tar.gz' if mode=='cuda' else 'x64.tar.gz')
    WORK.mkdir(exist_ok=True)
    archive=WORK/name
    fetch(f'https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{name}',archive,PINS['binaries'][name],seconds)
    dest=WORK/mode
    dest.mkdir(exist_ok=True)
    with tarfile.open(archive,'r:gz') as t: t.extractall(dest,filter='data')
    bins=list(dest.rglob('llama-server'))
    require(len(bins)==1 and bins[0].is_file(),'unique pinned llama-server required')
    exe=bins[0]
    libs=sorted({str(p.parent) for p in dest.rglob('*.so*') if p.is_file()})
    env={**os.environ,'LD_LIBRARY_PATH':':'.join(libs+['/usr/local/cuda/lib64','/usr/local/cuda/targets/x86_64-linux/lib'])}
    version=subprocess.run([str(exe),'--version'],env=env,capture_output=True,text=True,check=True,timeout=30)
    text=version.stdout+version.stderr
    require(PINS['llama_commit'][:7] in text and PINS['llama_tag'][1:] in text,'llama binary version mismatch')
    helptext=subprocess.run([str(exe),'--help'],env=env,capture_output=True,text=True,check=True,timeout=30)
    for flag in ('--lazy-mode','--n-gpu-layers','--fit','--spec-type','--reasoning','--chat-template-kwargs'):
        require(flag in helptext.stdout+helptext.stderr,'unsupported CLI flag '+flag)
    return exe,env,text


def hf_url(name):
    return f"https://huggingface.co/{PINS['model_repo']}/resolve/{PINS['model_revision']}/{name}"


def probe_transfer():
    name=max(PINS['weights'],key=lambda n:PINS['weights'][n][0]); size=32*1024*1024
    p=WORK/'range.probe'; start=time.monotonic()
    cp=subprocess.run(['curl','-fsSL','--connect-timeout','15','--max-time','60','--max-filesize',str(size),'--range',f'0-{size-1}','--output',str(p),'--write-out','%{http_code}',hf_url(name)],capture_output=True,text=True,check=True)
    elapsed=time.monotonic()-start
    require(cp.stdout=='206' and p.stat().st_size==size,'HF range probe not honored')
    p.unlink()
    return size/elapsed


def resources():
    gpu=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,memory.free,driver_version','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=15).stdout.strip()
    rows=list(csv.reader(gpu.splitlines(),skipinitialspace=True))
    require(len(rows)==1 and len(rows[0])==4,'exactly one GPU expected')
    name,total,free,driver=rows[0]; total,free=int(total),int(free)
    require(name=='NVIDIA GeForce RTX 4090' and 24000<=total<=25000 and free>=22500,'unexpected GPU or insufficient free VRAM')
    meminfo={r.split(':')[0]:int(r.split()[1])*1024 for r in Path('/proc/meminfo').read_text().splitlines() if r.startswith(('MemTotal:','MemAvailable:'))}
    # Provider rows are decimal GB; kernel values are bytes. Respect cgroup cap.
    ram=meminfo['MemTotal']; avail=meminfo['MemAvailable']
    cg=Path('/sys/fs/cgroup/memory.max'); used=Path('/sys/fs/cgroup/memory.current')
    if cg.is_file():
        if cg.read_text().strip()!='max':
            limit=int(cg.read_text()); ram=min(ram,limit); avail=min(avail,limit-int(used.read_text()))
    else:
        cg=Path('/sys/fs/cgroup/memory/memory.limit_in_bytes');used=Path('/sys/fs/cgroup/memory/memory.usage_in_bytes')
        require(cg.is_file() and used.is_file(),'unverified cgroup RAM limit')
        limit=int(cg.read_text());ram=min(ram,limit);avail=min(avail,limit-int(used.read_text()))
    disk=shutil.disk_usage(WORK).free
    require(ram>=50*1024**3 and avail>=40*1024**3 and disk>=100*10**9,'pod resource preflight failed')
    return {'gpu':name,'vram_mib':total,'vram_free_mib':free,'driver':driver,'ram_bytes':ram,'available_bytes':avail,'disk_bytes':disk,'cpus':len(os.sched_getaffinity(0))}


def gpu_samples(stop):
    with (RESULTS/'gpu.csv').open('w',newline='') as f:
        f.write('unix_time,gpu_util_percent,gpu_memory_mib,gpu_power_w,host_mem_available_bytes,process_cpu_ticks\n')
        while not stop.is_set():
            try:
                sample=subprocess.run(['nvidia-smi','--query-gpu=utilization.gpu,memory.used,power.draw','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=4).stdout.strip()
                if re.fullmatch(r'[0-9]+, *[0-9]+, *[0-9.]+',sample):
                    mem=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
                    ticks=''
                    if SERVER_PID:
                        try: fields=Path(f'/proc/{SERVER_PID}/stat').read_text().rsplit(')',1)[1].split();ticks=int(fields[11])+int(fields[12])
                        except (OSError,ValueError,IndexError): pass
                    f.write(f'{time.time():.3f},{sample},{mem},{ticks}\n'); f.flush()
            except (OSError,subprocess.SubprocessError,ValueError,StopIteration): pass
            stop.wait(2)


SERVER_PID=None


def server_args(exe, model):
    # The default verbosity (3) hides the placement lines gpu_offload() needs.
    return [str(exe),'-m',str(model),'--host','127.0.0.1','--port','18080','--log-verbosity','4','--ctx-size','4096','--parallel','1','--n-gpu-layers','auto','--fit','on','--lazy-mode','auto','--spec-type','none','--reasoning','off','--chat-template-kwargs','{"enable_thinking":false,"reasoning_effort":"off"}']


def gpu_offload(text, device='CUDA0'):
    # "offloaded N/N layers to GPU" also appears in a build without any GPU,
    # so weights actually held by the device are required as well.
    layers=re.findall(r'offloaded\s+(\d+)(?:/\d+)?\s+layers\s+to GPU',text,re.I)
    sizes=re.findall(rf'\b{device}\w*\s+model buffer size\s*=\s*([0-9.]+) MiB',text)
    mib=sum(map(float,sizes))
    require(layers and int(layers[-1])>0 and mib>0,'llama GPU offload not confirmed')
    return int(layers[-1]),mib


def wait_ready(proc, end):
    while time.monotonic()<end:
        require(proc.poll() is None,'llama exited during load')
        try:
            with call('/health',timeout=2) as resp:
                if read_json(resp).get('status')=='ok': return
        except (OSError,ValueError): pass
        time.sleep(2)
    raise RuntimeError('llama model did not become ready')


def server_rehearsal():
    """Free CPU run of the real pinned server with a toy model; no quality claim."""
    exe,env,_=install_binary('cpu')
    tiny=PINS['rehearsal']; model=WORK/'rehearsal.gguf'
    fetch(tiny['url'],model,tiny['sha256'],120,tiny['bytes'])
    # The toy model was trained with 128 tokens; the real prompts need more.
    args=server_args(exe,model)+['--override-kv','llama.context_length=int:4096']
    path=WORK/'rehearsal.log'
    with path.open('wb') as log:
        proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,env=env)
        try:
            wait_ready(proc,time.monotonic()+90)
            rows=[complete(task,0) for task in TASKS]
        finally:
            proc.terminate()
            try: proc.wait(timeout=10)
            except subprocess.TimeoutExpired: proc.kill();proc.wait()
    text=path.read_text(errors='replace')
    require(re.search(r'offloaded\s+\d+/\d+\s+layers\s+to GPU',text) and re.search(r'CPU\w*\s+model buffer size\s*=',text),'placement lines missing from server log')
    try: gpu_offload(text)
    except RuntimeError: pass
    else: raise RuntimeError('CPU server was accepted as GPU')
    print(f'rehearsal: {len(rows)} streamed answers, placement logged, CPU rejected as GPU')


def call(path, body=None, timeout=30):
    req=urllib.request.Request(BASE+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    # No proxy for localhost inference.
    return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=timeout)


def read_json(resp):
    raw=resp.read(MAX_RESPONSE+1); require(len(raw)<=MAX_RESPONSE,'oversized response'); return json.loads(raw)


def score(task, text):
    try: actual=json.loads(text.strip())
    except (ValueError,AttributeError): return False,0
    expected=task['expected']
    if type(actual)!=list or len(actual)!=len(expected): return False,0
    n=sum(type(a) is type(b) and a==b for a,b in zip(actual,expected))
    return n==len(expected),n


def complete(task, repeat):
    with call('/apply-template',{'messages':[{'role':'user','content':task['prompt']}], 'chat_template_kwargs':{'enable_thinking':False,'reasoning_effort':'off'}}) as resp:
        prompt=read_json(resp)['prompt']; require(isinstance(prompt,str) and len(prompt)<=16000,'invalid prompt template')
    start=time.monotonic(); first=None; chunks=[]; terminal=None
    with call('/completion',{'prompt':prompt,'n_predict':128,'temperature':0,'seed':17,'cache_prompt':False,'stream':True,'timings_per_token':True},timeout=90) as resp:
        n=0
        for line in resp:
            n+=len(line); require(n<=MAX_RESPONSE,'oversized stream')
            if not line.startswith(b'data:'): continue
            payload=line[5:].strip()
            if payload==b'[DONE]': break
            row=json.loads(payload)
            if row.get('content'):
                if first is None: first=time.monotonic()-start
                chunks.append(row['content'])
            if row.get('stop') is True: terminal=row
    elapsed=time.monotonic()-start
    require(first is not None and terminal is not None and terminal.get('truncated') is not True,'incomplete completion stream')
    text=''.join(chunks); require(len(text)<=4000,'oversized output')
    t=terminal['timings']; passed,correct=score(task,text)
    return {'id':task['id'],'repeat':repeat,'response':text,'pass':passed,'correct':correct,'total':len(task['expected']),'ttft_s':first,'elapsed_s':elapsed,'prompt_tokens':t['prompt_n']+t.get('cache_n',0),'cache_tokens':t.get('cache_n',0),'output_tokens':t['predicted_n'],'decode_tps':t['predicted_per_second'],'prompt_tps':t['prompt_per_second']}


def validate_report(raw):
    require(len(raw)<=MAX_RESPONSE,'oversized report')
    r=json.loads(raw); required={'model_revision':PINS['model_revision'],'llama_commit':PINS['llama_commit'],'tasks_sha256':sha(HERE/'tasks.json'),'device':'cuda','context':4096,'speculation':'none','lazy_mode':'auto','weights_verified':True}
    require(all(r.get(k)==v for k,v in required.items()),'report identity mismatch')
    rows=r['rows']; require(len(rows)==2*len(TASKS),'incomplete benchmark')
    for i,row in enumerate(rows):
        task=TASKS[i%len(TASKS)]; require(row['id']==task['id'] and row['repeat']==i//len(TASKS),'row order mismatch')
        passed,num=score(task,row['response']); require(type(row['pass']) is bool and row['pass']==passed and type(row['correct']) is int and row['correct']==num and row['total']==len(task['expected']),'score mismatch')
        for k in ('ttft_s','elapsed_s','decode_tps','prompt_tps'):
            require(type(row[k]) in (int,float) and math.isfinite(row[k]) and row[k]>0,'invalid timing')
        require(type(row['cache_tokens']) is int and 0<=row['cache_tokens']<=row['prompt_tokens'],'invalid cache count')
        require(row['ttft_s']<=row['elapsed_s'] and type(row['output_tokens']) is int and 1<=row['output_tokens']<=128 and type(row['prompt_tokens']) is int and 0<row['prompt_tokens']<=4096,'invalid token/latency counts')
    require(type(r['passed']) is int and r['passed']==sum(row['pass'] for row in rows),'aggregate mismatch')
    for k in ('download_s','load_s','probe_bytes_per_s'):
        require(type(r[k]) in (int,float) and math.isfinite(r[k]) and r[k]>0,'invalid startup timing')
    require(type(r['gpu_model_mib']) is float and math.isfinite(r['gpu_model_mib']) and r['gpu_model_mib']>0,'no model weights on GPU')
    require(type(r['offloaded_layers']) is int and r['offloaded_layers']>0,'GPU offload unverified')
    return r


def validate_directory(dest):
    report=validate_report((dest/'qwen-report.json').read_bytes())
    transfer=json.loads((dest/'transfer.json').read_text())
    require(set(transfer['files'])==set(PINS['weights']),'incomplete weight receipt')
    for name,(size,digest) in PINS['weights'].items():
        item=transfer['files'][name]
        require(item['bytes']==size and item['sha256']==digest,'weight receipt mismatch')
    require(transfer['probe_bytes_per_s']==report['probe_bytes_per_s'],'transfer rate receipt mismatch')
    res=json.loads((dest/'resources.json').read_text())
    require(res['gpu']=='NVIDIA GeForce RTX 4090' and 24000<=res['vram_mib']<=25000 and res['vram_free_mib']>=22500 and res['ram_bytes']>=50*1024**3 and res['available_bytes']>=40*1024**3 and res['disk_bytes']>=100*10**9,'resource receipt mismatch')
    version=(dest/'versions.txt').read_text();require(PINS['llama_commit'][:7] in version and PINS['model_revision'] in version and sha(HERE/'pins.json') in version,'version receipt mismatch')
    with (dest/'gpu.csv').open() as f:
        require(len(f.readline())>0 and any(row.strip() for row in f),'missing GPU samples')
    return report


def run(seconds):
    global SERVER_PID
    require(120<=seconds<=3000,'invalid run bound')
    start=time.monotonic(); deadline=start+seconds
    RESULTS.mkdir(exist_ok=True); WORK.mkdir(exist_ok=True)
    hardware=resources(); atomic_json(RESULTS/'resources.json',hardware)
    exe,env,version=install_binary('cuda',min(240,deadline-time.monotonic()-120))
    (RESULTS/'versions.txt').write_text(version+'\n'+PINS['model_revision']+'\n'+sha(HERE/'pins.json')+'\n')
    devices=subprocess.run([str(exe),'--list-devices'],env=env,capture_output=True,text=True,check=True,timeout=20)
    require('CUDA0' in devices.stdout+devices.stderr and '4090' in devices.stdout+devices.stderr,'llama CUDA backend unavailable')
    rate=probe_transfer(); total=sum(v[0] for v in PINS['weights'].values())
    estimated=total/rate*1.35
    transfer={'probe_bytes_per_s':rate,'estimated_download_s_with_margin':estimated,'files':{}}
    atomic_json(RESULTS/'transfer.json',transfer)
    require(estimated+420<=deadline-time.monotonic(),'HF transfer too slow for remaining rental; no full download')
    dl=time.monotonic()
    for name,(size,digest) in PINS['weights'].items():
        elapsed=fetch(hf_url(name),WORK/name,digest,deadline-time.monotonic()-420,size)
        transfer['files'][name]={'bytes':size,'sha256':digest,'seconds':elapsed}; atomic_json(RESULTS/'transfer.json',transfer)
    download_s=time.monotonic()-dl
    require(deadline-time.monotonic()>=300,'not enough time for load and inference')
    args=server_args(exe,WORK/next(iter(PINS['weights'])))
    load=time.monotonic(); stop=threading.Event()
    thread=threading.Thread(target=gpu_samples,args=(stop,),daemon=True); thread.start()
    with (RESULTS/'server.log').open('wb') as log:
        proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,env=env); SERVER_PID=proc.pid
        try:
            wait_ready(proc,min(load+180,deadline-120))
            load_s=time.monotonic()-load
            layers,gpu_mib=gpu_offload((RESULTS/'server.log').read_text(errors='replace'))
            rows=[]
            for repeat in range(2):
                for task in TASKS:
                    require(deadline-time.monotonic()>100,'benchmark deadline reached')
                    rows.append(complete(task,repeat))
                    print(json.dumps(rows[-1]),flush=True)  # kept in remote.log if a later answer fails
            report={'model_revision':PINS['model_revision'],'llama_commit':PINS['llama_commit'],'tasks_sha256':sha(HERE/'tasks.json'),'device':'cuda','context':4096,'speculation':'none','lazy_mode':'auto','weights_verified':True,'download_s':download_s,'load_s':load_s,'probe_bytes_per_s':rate,'offloaded_layers':layers,'gpu_model_mib':gpu_mib,'rows':rows,'passed':sum(x['pass'] for x in rows)}
            validate_report(json.dumps(report).encode()); atomic_json(RESULTS/'qwen-report.json',report)
        finally:
            proc.terminate()
            try: proc.wait(timeout=10)
            except subprocess.TimeoutExpired: proc.kill();proc.wait()
            stop.set(); thread.join(timeout=6)


if __name__=='__main__':
    parser=argparse.ArgumentParser(); group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--run',type=int);group.add_argument('--cpu-preflight',action='store_true');group.add_argument('--cuda-runtime-preflight',action='store_true');group.add_argument('--server-rehearsal',action='store_true')
    args=parser.parse_args()
    if args.cpu_preflight:
        exe,env,version=install_binary('cpu'); print(version)
        cuda=f"llama-{PINS['llama_tag']}-bin-ubuntu-cuda-12.8-x64.tar.gz"
        fetch(f"https://github.com/ggml-org/llama.cpp/releases/download/{PINS['llama_tag']}/{cuda}",WORK/cuda,PINS['binaries'][cuda],240)
        with tarfile.open(WORK/cuda,'r:gz') as archive:
            require(any(Path(m.name).name=='llama-server' for m in archive.getmembers()),'missing CUDA server binary')
        first=next(iter(PINS['weights']));size,digest=PINS['weights'][first];fetch(hf_url(first),WORK/first,digest,120,size)
    elif args.server_rehearsal: server_rehearsal()
    elif args.cuda_runtime_preflight:
        exe,env,version=install_binary('cuda');print(version)
        backends=list((WORK/'cuda').rglob('libggml-cuda.so'))
        require(len(backends)==1,'missing unique CUDA backend')
        for path in (exe,backends[0]):
            links=subprocess.run(['ldd',str(path)],env=env,capture_output=True,text=True,check=True,timeout=30).stdout
            missing=re.findall(r'^\s*(\S+)\s*=>\s*not found',links,re.M)
            require(set(missing)<={'libcuda.so.1'},'unexpected missing CUDA template library')
            print(path.name+': '+('driver library not present (CPU runner)' if missing else 'all dependencies resolved'))
    else: run(args.run)
