"""Bounded pinned Qwen4 contract smoke, no generated code executes, stdlib only."""
import argparse
import contextlib
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import struct
import sys
import tarfile
import threading
import time
import urllib.request

HERE=Path(__file__).resolve().parent
PINS=json.loads((HERE/'pins.json').read_text())
TASK_FILES={'rules':'tasks.json','gamepilot':'gp_tasks.json','review':'gp_review.json','bugs':'gp_bugs.json'}  # a launch picks one: task_set
TASK_FILE=HERE/TASK_FILES['rules']
TASKS=json.loads(TASK_FILE.read_text())
RESULTS=HERE/'results'
WORK=HERE/'work'
LAUNCH_FLOORS={'min_vram_gb':{'vram_mib':'vram_mib','vram_free_mib':'free_vram_mib'},'min_ram_gb':{'ram_bytes':'ram','available_bytes':'free_ram'},'min_disk_gb':{'disk_bytes':'free_disk'}}
LOCAL_VOLUME='/root'  # where the template mounts the pod's local volume
# Run 52941643376: all 41 layers on the card, 2.8 GB server memory while answering,
# 33.4 GB written. The 12 GB n-gram table is read from disk; the rest is spare,
# so that the table can stay in the page cache.


def pod_needs():
    """What the pod itself must have, from the model's own description."""
    need=json.loads((HERE/'hardware.json').read_text())['pod']
    return {'vram_mib':need['vram_mib'],'free_vram_mib':need['free_vram_mib'],'ram':need['ram_gib']*1024**3,'free_ram':need['free_ram_gib']*1024**3,'free_disk':need['free_disk_gb']*10**9}


BASE='http://127.0.0.1:18080'
MAX_RESPONSE=65536
MAX_STREAM=512*1024
MAX_THINK_STREAM=32*1024**2  # every streamed token repeats its timings
MAX_OUTPUT_CHARS=16000
OUT_TOKENS=512
# Mode 'think': the reasoning has its own cap, the answer after it keeps OUT_TOKENS.
# All 24 tasks at the cap and the measured 145 tokens/s take 34 min. That fits
# after a normal start; after the slowest allowed one the last tasks may not get
# their turn, and the report then says how many were done.
THINK_TOKENS=12288
THINK_LIMIT_S=240  # one reasoning, wall clock
MAX_THINK_FILE=16*1024**2
THINK_END='</think>'
# The model card's sampling for thinking; it repeats itself at temperature 0.
THINK_SAMPLING={'temperature':1.0,'top_p':.95,'top_k':20,'min_p':0.0}
CONTEXT=16384
BENCH_PROTOCOL='qwen4-contract-v3-512-think12288'
CALL_LIMIT_S=90
MAX_REPORT=1024*1024
VOLUME=Path('/mnt')  # where Lium mounts the staged weights
SPEED_CHECK_S,COPY_STEP=90,2200*10**6
COPY_LIMIT_S=600  # first use measures the volume; a slow one must not eat the hour
MODES=('free','schema','think')
REPEATS=2
THINK_PASSES=3  # at most; passes() says how many a set gets
SEED=17  # pass n of the reasoning uses SEED+n: with one seed every pass would be the same sample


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
    downloaded=time.monotonic()-start; received=tmp.stat().st_size
    require((size is None or received==size) and sha(tmp)==digest,'download digest/size mismatch')
    tmp.replace(path)
    elapsed=time.monotonic()-start
    event('fetched',file=path.name,bytes=received,download_s=round(downloaded,3),verify_s=round(elapsed-downloaded,3),mbps=round(received*8/1e6/downloaded,1))
    return elapsed


# The only paid download. Exact size measured in run 52941643376 (6.5 s); at the
# 300 Mbps selection floor and 60% planning rate it needs 11 s.
RUNTIME_BYTES=244927963
RUNTIME_LIMIT_S=60
# Also counted by the controller before a rental.
LOAD_LIMIT_S=180
INFERENCE_MIN_S=600


def install_binary(mode, seconds=240, runtime_cached=False, least_mb_s=0):
    tag=PINS['llama_tag']
    name=f'llama-{tag}-bin-ubuntu-'+('cuda-12.8-x64.tar.gz' if mode=='cuda' else 'x64.tar.gz')
    WORK.mkdir(exist_ok=True)
    archive=WORK/name
    if runtime_cached:
        require(mode=='cuda','runtime cache is CUDA-only')
        copy_runtime(seconds,least_mb_s)
    else:
        fetch(f'https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{name}',archive,PINS['binaries'][name],seconds,RUNTIME_BYTES if mode=='cuda' else None)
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


def mount_of(path, table):
    """The mount that holds path, from the text of /proc/self/mountinfo; later lines cover earlier ones."""
    best=None
    for line in table.splitlines():
        left,sep,right=line.partition(' - '); left,right=left.split(),right.split()
        if not sep or len(left)<5 or len(right)<2: continue
        point=re.sub(r'\\([0-7]{3})',lambda m:chr(int(m[1],8)),left[4])
        if Path(path).is_relative_to(point) and (best is None or len(point)>=len(best['mount'])):
            best={'mount':point,'fstype':right[0],'source':right[1]}
    return best


def local_volume(table=None):
    """Free bytes for the model, measured on the pod's own local volume and nowhere else."""
    found=mount_of(WORK.resolve(),Path('/proc/self/mountinfo').read_text() if table is None else table) or {}
    free=shutil.disk_usage(WORK).free
    # The source may name a host path, so only what it says about encryption is kept.
    encrypted='crypt' in found.get('fstype','') or '/dev/mapper/' in found.get('source','')
    event('local_volume',mount=found.get('mount'),fstype=found.get('fstype'),looks_encrypted=encrypted,free_bytes=free)
    require(found.get('mount')==LOCAL_VOLUME and found['fstype']!='overlay','work directory is not on the local volume')
    least=pod_needs()['free_disk']
    require(free>=least,f'local volume has less than {least//10**9} GB free')
    return free


# Generations the controller rents (QWEN_GPU in lium_job.py), as nvidia-smi names them.
GPU_NAME=re.compile(r'NVIDIA (?:GeForce RTX [345]0[6-9]0(?: Ti)?(?: SUPER)?|RTX (?:A[0-9]{4}|PRO [0-9]{4}[A-Za-z0-9 -]{0,30}|[0-9]{4} Ada(?: Generation)?))')


def gpu_fits(name, total, free):
    need=pod_needs()
    return GPU_NAME.fullmatch(name) is not None and total>=need['vram_mib'] and need['free_vram_mib']<=free<=total


def select_tasks(name):
    """The task set of this launch. The report carries the hash of its file, so sets cannot be mixed up."""
    global TASK_FILE,TASKS
    require(name in TASK_FILES,'task_set: unknown')
    TASK_FILE=HERE/TASK_FILES[name]; data=json.loads(TASK_FILE.read_text())
    TASKS=data['tasks'] if isinstance(data,dict) else data


def copy_settings(launch=None):
    """How this launch reads the volume; without a choice, the defaults."""
    table=json.loads((HERE/'hardware.json').read_text())['copy']
    chosen={name:row['default'] if launch is None else launch[name] for name,row in table.items()}
    for name,value in chosen.items(): require(type(value) is int and table[name]['least']<=value<=table[name]['most'],f'{name}: outside the limits')
    return chosen


def read_launch():
    """The controller's launch.json; a paid run never goes on without it."""
    launch=json.loads((HERE/'launch.json').read_text())
    require(isinstance(launch,dict),'launch choice incomplete')
    return launch


def check_launch(hardware,launch):
    """Refuse a pod that is not what this launch chose, before the copy costs time.

    A catalogue GB is not what the pod measures, so hardware.json holds the
    pod's own minimum. A launch that asks for more raises it in proportion.
    """
    require(isinstance(launch,dict) and set(launch)=={'gpu_model','min_volume_mb_s','copy_streams','task_set',*LAUNCH_FLOORS},'launch choice incomplete')
    copy_settings(launch); require(launch['task_set'] in list(TASK_FILES),'task_set: unknown')
    require(isinstance(launch['gpu_model'],str) and re.fullmatch('NVIDIA (?:GeForce )?'+re.escape(launch['gpu_model']),hardware['gpu']),'the pod has another GPU than the one we rented')
    request=json.loads((HERE/'hardware.json').read_text())['request']; need=pod_needs()
    for name,fields in LAUNCH_FLOORS.items():
        asked,least=launch[name],request[name]['least']
        require(type(asked) is int and least<=asked<=request[name]['most'],f'{name}: outside the limits')
        for field,key in fields.items():
            require(hardware[field]>=need[key]*asked/least,f'the pod has less than this launch asked for: {field}, {name}={asked}')
    event('launch_checked',**launch)


def resources():
    gpu=subprocess.run(['nvidia-smi','--query-gpu=name,memory.total,memory.free,driver_version','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=15).stdout.strip()
    rows=list(csv.reader(gpu.splitlines(),skipinitialspace=True))
    require(len(rows)==1 and len(rows[0])==4,'exactly one GPU expected')
    name,total,free,driver=rows[0]; total,free=int(total),int(free)
    event('gpu',name=name,vram_mib=total,vram_free_mib=free,driver=driver)
    require(gpu_fits(name,total,free),'unexpected GPU or insufficient free VRAM')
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
    disk=local_volume()
    event('host',ram_bytes=ram,available_bytes=avail,disk_bytes=disk,cpus=len(os.sched_getaffinity(0)))
    require(ram>=pod_needs()['ram'] and avail>=pod_needs()['free_ram'],'pod resource preflight failed')
    return {'gpu':name,'vram_mib':total,'vram_free_mib':free,'driver':driver,'ram_bytes':ram,'available_bytes':avail,'disk_bytes':disk,'cpus':len(os.sched_getaffinity(0))}


GPU_FIELDS=('utilization.gpu','memory.used','power.draw','temperature.gpu','clocks.sm')
SAMPLE_COLUMNS=('unix_time','stage','gpu_util_percent','gpu_memory_mib','gpu_power_w','gpu_temp_c','gpu_clock_mhz','host_mem_available_bytes','disk_free_bytes','net_rx_bytes','server_rss_bytes','server_cpu_ticks')


def event(name, /, **fields):
    """Timeline entry: events.jsonl for the controller, stdout for remote.log."""
    row={'event':name,'unix_time':round(time.time(),3),'run_s':round(time.monotonic()-STARTED,3),**fields}
    line=json.dumps(row,allow_nan=False)
    print(line,flush=True)  # first: this copy survives a full pod disk
    try:
        with (RESULTS/'events.jsonl').open('a') as f: f.write(line+'\n')
    except OSError as err: print('events.jsonl:',type(err).__name__,flush=True)
    if name=='stage': ENTERED.append(fields['stage'])


def stage(name, /, **fields):
    global STAGE
    STAGE=name; WAKE.set()  # even a stage shorter than the interval gets a sample
    event('stage',stage=name,**fields)


def attempt(read):
    """A missing metric is an empty cell; it never hides the rest of the row."""
    try: return read()
    except (OSError,subprocess.SubprocessError,ValueError,IndexError,StopIteration): return ''


def gpu_metrics():
    out=subprocess.run(['nvidia-smi','--query-gpu='+','.join(GPU_FIELDS),'--format=csv,noheader,nounits'],capture_output=True,text=True,check=True,timeout=4).stdout
    cells=[x.strip() for x in out.strip().split(',')]
    if len(cells)!=len(GPU_FIELDS): raise ValueError('unexpected GPU row')
    return [x if re.fullmatch(r'[0-9]+(\.[0-9]+)?',x) else '' for x in cells]


def sample():
    def stat():
        return Path(f'/proc/{SERVER_PID}/stat').read_text().rsplit(')',1)[1].split()
    memory=lambda: int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))*1024
    received=lambda: sum(int(x.split(':',1)[1].split()[0]) for x in Path('/proc/net/dev').read_text().splitlines()[2:] if x.split(':')[0].strip()!='lo')
    process=(attempt(stat) if SERVER_PID else '') or None
    return [f'{time.time():.3f}',STAGE,*(attempt(gpu_metrics) or ['']*len(GPU_FIELDS)),attempt(memory),
            attempt(lambda: shutil.disk_usage(WORK).free),attempt(received),
            int(process[21])*os.sysconf('SC_PAGE_SIZE') if process else '',int(process[11])+int(process[12]) if process else '']


def record_samples(stop, interval=1):
    with (RESULTS/'gpu.csv').open('w',newline='') as f:
        out=csv.writer(f,lineterminator='\n'); out.writerow(SAMPLE_COLUMNS)
        while True:
            WAKE.clear(); out.writerow(sample()); f.flush()
            WAKE.wait(interval)
            if stop.is_set(): return


def sample_summary():
    """Per-stage peaks, so the log alone shows where time and memory went."""
    stages={}
    with (RESULTS/'gpu.csv').open() as f:
        for row in csv.DictReader(f): stages.setdefault(row['stage'],[]).append(row)
    def values(rows,key): return [float(r[key]) for r in rows if r[key]]
    result={}
    for name,rows in stages.items():
        s=result[name]={'samples':len(rows)}
        for key,pick in (('gpu_util_percent',lambda v:round(sum(v)/len(v),1)),('gpu_memory_mib',max),('gpu_power_w',max),('gpu_temp_c',max),('server_rss_bytes',max),('host_mem_available_bytes',min),('disk_free_bytes',min),('net_rx_bytes',lambda v:v[-1]-v[0])):
            found=values(rows,key)
            s[key]=pick(found) if found else None
    return result


def server_tail(limit=3000):
    path=RESULTS/'server.log'
    return path.read_text(errors='replace')[-limit:] if path.is_file() else ''


@contextlib.contextmanager
def recorded():
    """Sample from the first second; always leave a final event with the reason."""
    global STARTED
    STARTED=time.monotonic(); ENTERED.clear()
    RESULTS.mkdir(exist_ok=True); WORK.mkdir(exist_ok=True)
    stop=threading.Event(); thread=threading.Thread(target=record_samples,args=(stop,),daemon=True)
    def terminated(*_): raise RuntimeError('terminated by the controller time limit')
    previous=signal.signal(signal.SIGTERM,terminated)
    thread.start(); failure=None
    try: yield
    except BaseException as err:
        failure={'stage':STAGE,'error':type(err).__name__,'message':str(err)[:500],'server_log_tail':server_tail()}
        raise
    finally:
        signal.signal(signal.SIGTERM,previous)
        stop.set(); WAKE.set(); thread.join(timeout=8)
        try:
            summary=sample_summary()
            # A slow nvidia-smi can outlive a short stage: report it, do not fail.
            event('samples',stages=summary,unsampled_stages=[s for s in ENTERED if s not in summary])
        except (OSError,ValueError,KeyError) as err: event('samples_unavailable',error=type(err).__name__)
        event('failed',**failure) if failure else event('finished')


STARTED=time.monotonic()
STAGE='start'
ENTERED=[]
STAGES=['hardware','install','copy','load','inference']
WAKE=threading.Event()
SERVER_PID=None


def server_args(exe, model):
    # The default verbosity (3) hides the placement lines gpu_offload() needs.
    return [str(exe),'-m',str(model),'--host','127.0.0.1','--port','18080','--log-verbosity','4','--ctx-size',str(CONTEXT),'--parallel','1','--n-gpu-layers','auto','--fit','on','--lazy-mode','auto','--spec-type','none','--reasoning','off','--chat-template-kwargs','{"enable_thinking":false,"reasoning_effort":"off"}']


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


@contextlib.contextmanager
def toy_thinking():
    """The toy model never writes the marker: a full stop ends its reasoning instead."""
    global THINK_TOKENS,THINK_END
    saved=THINK_TOKENS,THINK_END; THINK_TOKENS,THINK_END=64,'.'
    try: yield
    finally: THINK_TOKENS,THINK_END=saved


def real_template(work):
    """Chat template of the pinned model, from the small first shard."""
    name=next(iter(PINS['weights'])); size,digest=PINS['weights'][name]; fetch(hf_url(name),work/name,digest,120,size)
    path=work/'template.jinja'; path.write_text(gguf_template(work/name)); return path


def server_rehearsal():
    """Free CPU run of the real pinned server with a toy model; no quality claim."""
    global SERVER_PID
    stage('install')
    exe,env,_=install_binary('cpu')
    tiny=PINS['rehearsal']; model=WORK/'rehearsal.gguf'
    fetch(tiny['url'],model,tiny['sha256'],120,tiny['bytes'])
    # The toy model was trained with 128 tokens; the real prompts need more.
    # It gets the real chat template, so switching the reasoning is rehearsed too.
    args=server_args(exe,model)+['--override-kv','llama.context_length=int:'+str(CONTEXT),'--chat-template-file',str(real_template(WORK))]
    path=RESULTS/'server.log'
    stage('load')
    with path.open('wb') as log:
        proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,env=env); SERVER_PID=proc.pid
        try:
            wait_ready(proc,time.monotonic()+90)
            stage('inference')
            with toy_thinking(): rows=[complete(*step) for step in plan() if step[2]==0]
            for row in rows: event('answer',**row)
        finally:
            proc.terminate()
            try: proc.wait(timeout=10)
            except subprocess.TimeoutExpired: proc.kill();proc.wait()
            SERVER_PID=None
    require(all(r['schema_ok'] for r in rows if r['mode']=='schema' or r['mode']=='think' and r['thinking_closed']),'structured output did not follow its schema')
    require(any(r['mode']=='think' and r['thinking_closed'] for r in rows),'no reasoning reached its end marker')
    text=path.read_text(errors='replace')
    require(re.search(r'offloaded\s+\d+/\d+\s+layers\s+to GPU',text) and re.search(r'CPU\w*\s+model buffer size\s*=',text),'placement lines missing from server log')
    try: gpu_offload(text)
    except RuntimeError: pass
    else: raise RuntimeError('CPU server was accepted as GPU')
    require(any(r['stage']=='inference' for r in csv.DictReader((RESULTS/'gpu.csv').open())),'no samples during inference')
    print(f'rehearsal: {len(rows)} streamed answers, placement logged, CPU rejected as GPU')


def call(path, body=None, timeout=30):
    req=urllib.request.Request(BASE+path,data=None if body is None else json.dumps(body).encode(),headers={'Content-Type':'application/json'})
    # No proxy for localhost inference.
    return urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req,timeout=timeout)


def read_json(resp):
    raw=resp.read(MAX_RESPONSE+1); require(len(raw)<=MAX_RESPONSE,'oversized response'); return json.loads(raw)


def answer_schema(task):
    """Structured output: the server cannot generate anything else."""
    items={'type':'boolean'} if task['labels']==[True,False] else {'enum':task['labels']}
    n=len(task['expected'])
    return {'type':'array','items':items,'minItems':n,'maxItems':n}


def is_answer(task, value):
    kind=type(task['expected'][0])
    return type(value) is list and len(value)==len(task['expected']) and all(type(x) is kind for x in value)


def grade(task, text):
    """Format and decision are separate questions.

    format_ok: the whole text is an array of the right length and type.
    schema_ok: it also uses only the allowed labels, as answer_schema() demands.
    The answer itself is the
    first such array anywhere in the text, never a later or better one.
    pass is the strict v1 criterion: both the format and every item are right.
    """
    text=text.strip(); found=None; decoder=json.JSONDecoder()
    try: whole=json.loads(text)
    except ValueError: whole=None
    format_ok=is_answer(task,whole); schema_ok=format_ok and all(x in task['labels'] for x in whole)
    for start in (m.start() for m in re.finditer(r'\[',text)):
        try: value,_=decoder.raw_decode(text,start)
        except ValueError: continue
        if is_answer(task,value): found=value; break
    # A bug can be named by any of its lines: accept lists them for a task with one item.
    right=task.get('accept') or task['expected'][:1]
    correct=0 if found is None else sum(a==b for a,b in zip(found,task['expected'])) if len(task['expected'])>1 else int(found[0] in right)
    return {'format_ok':format_ok,'schema_ok':schema_ok,'answer_found':found is not None,'correct':correct,'total':len(task['expected']),'pass':format_ok and correct==len(task['expected'])}


def passes(task, mode):
    """Reasoning is slow and sampled: one pass over a set, none over v1, three over the single reviews."""
    return REPEATS if mode!='think' else {'v1':0,'gp1':THINK_PASSES}.get(task['set'],1)


def plan():
    short=[(task,mode,repeat) for repeat in range(REPEATS) for mode in MODES for task in TASKS if mode!='think']
    # Pass by pass: a run that ends early still has whole passes.
    return short+[(task,'think',repeat) for repeat in range(THINK_PASSES) for task in TASKS if repeat<passes(task,'think')]


def time_for(mode, left):
    """The longest this step may take, plus the time to save the results."""
    return left>CALL_LIMIT_S+40+(THINK_LIMIT_S if mode=='think' else 0)


def summarize(rows):
    """Per rule and mode; guess_items is what always giving the most common label scores."""
    out=[]; rules={}
    for task in TASKS: rules.setdefault((task['set'],task['rule']),[]).append(task)
    for (group,rule),tasks in rules.items():
        wanted={task['id']:task['expected'] for task in tasks}; labels=[x for task in tasks for x in task['expected']]
        common=max(dict.fromkeys(labels),key=labels.count)
        for mode in MODES:
            mine=[r for r in rows if r['mode']==mode and r['id'] in wanted]
            if not passes(tasks[0],mode): continue
            out.append({'set':group,'rule':rule,'mode':mode,'planned':len(tasks)*passes(tasks[0],mode),'answers':len(mine),**{k:sum(r[k] for r in mine) for k in ('format_ok','schema_ok','answer_found','pass')},
                        'limit_answers':sum(r['token_limited'] for r in mine),'completed_answers':sum(r['thinking_closed'] and not r['token_limited'] for r in mine),
                        'correct_items':sum(r['correct'] for r in mine),'items':sum(r['total'] for r in mine),'guess_items':sum(wanted[r['id']].count(common) for r in mine),
                        'thinking_tokens':sum(r['thinking_tokens'] for r in mine),'thinking_unfinished':sum(not r['thinking_closed'] for r in mine)})
    return out


def gguf_template(path):
    """Read only the already verified small first shard, never load weights."""
    require(path.stat().st_size<=16*1024**2,'unexpected metadata shard size')
    sizes={0:1,1:1,2:2,3:2,4:4,5:4,6:4,7:1,10:8,11:8,12:8}
    with path.open('rb') as f:
        def read(n):
            require(0<=n<=16*1024**2,'GGUF metadata bound')
            raw=f.read(n);require(len(raw)==n,'truncated GGUF metadata');return raw
        def u32():return struct.unpack('<I',read(4))[0]
        def u64():return struct.unpack('<Q',read(8))[0]
        def string():return read(u64()).decode('utf-8')
        require(read(4)==b'GGUF' and u32()==3,'unexpected GGUF metadata format')
        u64();count=u64();require(count<=100000,'GGUF metadata count')
        for _ in range(count):
            key=string();kind=u32()
            if key=='tokenizer.chat_template':
                require(kind==8,'invalid chat template type')
                return string()
            if kind==8:read(u64())
            elif kind==9:
                elem=u32();length=u64();require(length<=1000000,'GGUF array count')
                if elem==8:
                    for _ in range(length):read(u64())
                else:
                    require(elem in sizes,'unsupported GGUF array type');read(length*sizes[elem])
            else:
                require(kind in sizes,'unsupported GGUF metadata type');read(sizes[kind])
        raise RuntimeError('pinned model chat template metadata not found')


def gguf_template_info(path):
    template=gguf_template(path)
    return {'sha256':hashlib.sha256(template.encode()).hexdigest(),
            'enable_thinking_key':'enable_thinking' in template,
            'reasoning_effort_key':'reasoning_effort' in template,
            'think_marker':'<think>' in template,'end_think_marker':'</think>' in template}


def template_evidence(prompt,task):
    # The pinned task text is expected to occur verbatim in the model prompt.
    # Record only the assistant suffix, not hidden reasoning; no claim that
    # marker absence proves the model will not generate reasoning tokens.
    require(task['prompt'] in prompt,'rendered template omitted exact task text')
    tail=prompt.rsplit(task['prompt'],1)[1]
    opens=tail.count('<think>');closes=tail.count('</think>')
    return {'sha256':hashlib.sha256(prompt.encode()).hexdigest(),
            'think_open':opens,'think_close':closes,
            'thinking_marker_state':'open' if opens>closes else 'closed' if closes else 'absent'}


def render(task, mode):
    kwargs={'enable_thinking':True,'reasoning_effort':'high'} if mode=='think' else {'enable_thinking':False,'reasoning_effort':'off'}
    with call('/apply-template',{'messages':[{'role':'user','content':task['prompt']}],'chat_template_kwargs':kwargs}) as resp:
        prompt=read_json(resp)['prompt']; require(isinstance(prompt,str) and len(prompt)<=16000,'invalid prompt template')
    evidence=template_evidence(prompt,task)
    # A prompt that ignores the switch would measure the wrong thing.
    require((evidence['thinking_marker_state']=='open')==(mode=='think'),'template ignored the reasoning switch')
    return prompt,evidence


def stream(body, max_bytes, seconds):
    """One generation: text, time to the first text, duration and the final record."""
    start=time.monotonic(); first=None; chunks=[]; terminal=None; n=0
    with call('/completion',{'seed':SEED,'cache_prompt':False,'stream':True,'timings_per_token':True}|body,timeout=CALL_LIMIT_S) as resp:
        for line in resp:
            n+=len(line); require(n<=max_bytes,'oversized stream')
            require(time.monotonic()-start<=seconds,'generation exceeded its time limit')
            if not line.startswith(b'data:'): continue
            payload=line[5:].strip()
            if payload==b'[DONE]': break
            row=json.loads(payload)
            if row.get('content'):
                if first is None: first=time.monotonic()-start
                chunks.append(row['content'])
            if row.get('stop') is True: terminal=row
    elapsed=time.monotonic()-start
    require(terminal is not None and terminal.get('truncated') is not True,'incomplete completion stream')
    require(terminal.get('stop_type') in ('eos','word','limit'),'unknown or missing stop reason')
    return ''.join(chunks),first,elapsed,terminal


def think(task, prompt, seed):
    """Reasoning up to its end marker; the marker itself is not part of the text."""
    # The marker is a control token. Unless it is listed here, the server drops
    # it from the text and the stop word never matches.
    body={'prompt':prompt,'seed':seed,'n_predict':THINK_TOKENS,**THINK_SAMPLING,'stop':[THINK_END],'preserved_tokens':[THINK_END]}
    text,_,elapsed,end=stream(body,MAX_THINK_STREAM,THINK_LIMIT_S)
    closed=end['stop_type']=='word'
    with (RESULTS/'thinking.jsonl').open('a') as f:
        f.write(json.dumps({'id':task['id'],'seed':seed,'closed':closed,'stop_type':end['stop_type'],'text':text})+'\n')
    return text,{'thinking_seed':seed,'thinking_closed':closed,'thinking_stop':end['stop_type'],'thinking_tokens':end['timings']['predicted_n'],'thinking_s':elapsed}


def complete(task, mode, repeat):
    """Mode think: reason freely, then give the answer under the same schema as mode schema."""
    prompt,evidence=render(task,mode); thought={'thinking_seed':None,'thinking_closed':True,'thinking_stop':None,'thinking_tokens':0,'thinking_s':0.0}
    if mode=='think':
        text,thought=think(task,prompt,SEED+repeat)
        if not thought['thinking_closed']:  # measured as no answer, never forced into one
            return {'id':task['id'],'mode':mode,'repeat':repeat,'response':'',**grade(task,''),'stop_type':None,'token_limited':thought['thinking_stop']=='limit','template':evidence,**thought}
        prompt+=text+THINK_END
    body={'prompt':prompt,'n_predict':OUT_TOKENS,'temperature':0}
    if mode!='free': body['json_schema']=answer_schema(task)
    text,first,elapsed,end=stream(body,MAX_STREAM,CALL_LIMIT_S)
    require(first is not None,'incomplete completion stream'); require(len(text)<=MAX_OUTPUT_CHARS,'oversized output')
    t=end['timings']
    return {'id':task['id'],'mode':mode,'repeat':repeat,'response':text,**grade(task,text),'stop_type':end['stop_type'],'token_limited':end['stop_type']=='limit','template':evidence,**thought,'ttft_s':first,'elapsed_s':elapsed,'prompt_tokens':t['prompt_n']+t.get('cache_n',0),'cache_tokens':t.get('cache_n',0),'output_tokens':t['predicted_n'],'decode_tps':t['predicted_per_second'],'prompt_tps':t['prompt_per_second']}


def check_thinking(row):
    """A row without reasoning says so; an unfinished reasoning has no answer."""
    tokens,seconds,stop=row.get('thinking_tokens'),row.get('thinking_s'),row.get('thinking_stop')
    require(type(tokens) is int and type(seconds) in (int,float) and math.isfinite(seconds) and type(row.get('thinking_closed')) is bool,'invalid reasoning evidence')
    require((row['template']['thinking_marker_state']=='open')==(row['mode']=='think'),'reasoning switch mismatch')
    require('thinking_seed' in row and row['thinking_seed']==(SEED+row['repeat'] if row['mode']=='think' else None),'reasoning seed mismatch')
    if row['mode']!='think': require((tokens,seconds,stop,row['thinking_closed'])==(0,0,None,True),'unexpected reasoning'); return
    require(stop in ('eos','word','limit') and row['thinking_closed']==(stop=='word') and 1<=tokens<=THINK_TOKENS and seconds>0,'invalid reasoning evidence')
    if stop=='limit': require(tokens==THINK_TOKENS,'limit token count mismatch')
    if stop!='word': require(row['response']=='' and row.get('stop_type') is None and row['token_limited']==(stop=='limit'),'answer after an unfinished reasoning')


def check_thoughts(path, rows):
    """The file with the reasoning texts belongs to exactly these rows."""
    require(path.is_file() and path.stat().st_size<=MAX_THINK_FILE,'reasoning file missing or too large')
    saved=[json.loads(x) for x in path.read_text().splitlines()]
    require(all(isinstance(t.get('text'),str) for t in saved) and [(t.get('id'),t.get('seed'),t.get('closed'),t.get('stop_type')) for t in saved]==
            [(r['id'],r['thinking_seed'],r['thinking_closed'],r['thinking_stop']) for r in rows if r['mode']=='think'],'reasoning file does not match the report')


def validate_report(raw):
    require(len(raw)<=MAX_REPORT,'oversized report')
    r=json.loads(raw); required={'model_revision':PINS['model_revision'],'llama_commit':PINS['llama_commit'],'tasks_sha256':sha(TASK_FILE),'device':'cuda','context':CONTEXT,'speculation':'none','lazy_mode':'auto','weights_verified':True,'weights_source':'volume','benchmark_protocol':BENCH_PROTOCOL,'output_token_cap':OUT_TOKENS,'thinking_token_cap':THINK_TOKENS}
    require(all(r.get(k)==v for k,v in required.items()),'report identity mismatch')
    rows=r['rows']; wanted=plan(); short=sum(mode!='think' for _,mode,_ in wanted)
    # Only the reasoning, which comes last, may run out of time, and the report must say so.
    require(short<len(rows)<=len(wanted) and r.get('thinking')=={'planned':len(wanted)-short,'done':len(rows)-short},'incomplete benchmark')
    for row,(task,mode,repeat) in zip(rows,wanted):
        require((row['id'],row['mode'],row['repeat'])==(task['id'],mode,repeat),'row order mismatch')
        got=grade(task,row['response']); require(all(type(row[k]) is type(v) and row[k]==v for k,v in got.items()),'score mismatch')
        te=row.get('template');require(isinstance(te,dict) and isinstance(te.get('sha256'),str) and re.fullmatch('[0-9a-f]{64}',te['sha256']) and
                 all(type(te.get(k)) is int and 0<=te[k]<=16000 for k in ('think_open','think_close')),'invalid template evidence')
        require(te.get('thinking_marker_state')==('open' if te['think_open']>te['think_close'] else 'closed' if te['think_close'] else 'absent'),'template marker mismatch')
        check_thinking(row)
        if not row['thinking_closed']: continue
        for k in ('ttft_s','elapsed_s','decode_tps','prompt_tps'):
            require(type(row[k]) in (int,float) and math.isfinite(row[k]) and row[k]>0,'invalid timing')
        require(type(row['cache_tokens']) is int and 0<=row['cache_tokens']<=row['prompt_tokens'],'invalid cache count')
        require(row['ttft_s']<=row['elapsed_s'] and type(row['output_tokens']) is int and 1<=row['output_tokens']<=OUT_TOKENS and type(row['prompt_tokens']) is int and 0<row['prompt_tokens']<=CONTEXT,'invalid token/latency counts')
        require(row.get('stop_type') in ('eos','word','limit') and type(row.get('token_limited')) is bool
                and row['token_limited']==(row['stop_type']=='limit'),'stop evidence mismatch')
        if row['token_limited']:require(row['output_tokens']==OUT_TOKENS,'limit token count mismatch')
    require(type(r['passed']) is int and r['passed']==sum(row['pass'] for row in rows) and r['summary']==summarize(rows),'aggregate mismatch')
    for k in ('copy_s','load_s','copy_bytes_per_s'):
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
    require(transfer['source']=='volume' and transfer['copy_bytes_per_s']==report['copy_bytes_per_s'],'transfer rate receipt mismatch')
    res=json.loads((dest/'resources.json').read_text())
    require(gpu_fits(res['gpu'],res['vram_mib'],res['vram_free_mib']) and res['ram_bytes']>=pod_needs()['ram'] and res['available_bytes']>=pod_needs()['free_ram'] and res['disk_bytes']>=pod_needs()['free_disk'],'resource receipt mismatch')
    version=(dest/'versions.txt').read_text();require(PINS['llama_commit'][:7] in version and PINS['model_revision'] in version and sha(HERE/'pins.json') in version,'version receipt mismatch')
    with (dest/'gpu.csv').open() as f:
        rows=list(csv.DictReader(f))
    require(any(r['gpu_memory_mib'] for r in rows),'missing GPU samples')
    check_thoughts(dest/'thinking.jsonl',report['rows'])
    events=[json.loads(x) for x in (dest/'events.jsonl').read_text().splitlines()]
    require([e['stage'] for e in events if e['event']=='stage']==STAGES and events[-1]['event']=='finished' and sum(e['event']=='answer' for e in events)==len(report['rows']),'incomplete timeline')
    return report


def model_cache():
    """Reviewed cache code: next to this file on the pod, one folder over here."""
    path=HERE/'cache.py'
    if not path.is_file(): path=HERE.parent/'model_cache/cache.py'
    spec=importlib.util.spec_from_file_location('model_cache',path); mod=importlib.util.module_from_spec(spec)
    sys.modules['model_cache']=mod; spec.loader.exec_module(mod)
    return mod


def runtime_cache():
    path=HERE/'runtime_cache.py'
    if not path.is_file():path=HERE.parent/'model_cache/runtime_cache.py'
    spec=importlib.util.spec_from_file_location('runtime_cache',path); mod=importlib.util.module_from_spec(spec)
    sys.modules['runtime_cache']=mod;spec.loader.exec_module(mod)
    return mod


def copy_runtime(limit,least_mb_s=0):
    """Bound even a hung volume read; never call the cold fetch path here.

    This small file is also the speed test of the volume: 3.8 s on the fast
    machine of run 53203653135, 8.2 to 8.8 s on the three slow ones after it.
    """
    require(limit>0,'no runtime copy budget')
    rc=runtime_cache(); cache=model_cache(); done=[]; failed=[]; start=time.monotonic()
    def work():
        try:done.append(rc.copy_from_mount(PINS,cache,VOLUME,WORK,start+limit))
        except BaseException as e:failed.append(e)
    thread=threading.Thread(target=work,daemon=True);thread.start()
    while thread.is_alive():
        thread.join(min(5,max(.1,start+limit-time.monotonic())))
        require(time.monotonic()<start+limit or not thread.is_alive(),'runtime copy deadline')
    if failed:raise failed[0]
    require(time.monotonic()<=start+limit and len(done)==1,'runtime copy did not produce proof within deadline')
    row=done[0];event('runtime_cached',file=row['name'],bytes=row['bytes'],sha256=row['sha256'],
                      copy_hash_s=round(row['copy_hash_s'],3),mb_s=round(volume_speed(row),1))
    require(volume_speed(row)>=least_mb_s,f'volume too slow: {volume_speed(row):.0f} MB/s on the first {row["bytes"]/1e6:.0f} MB, this launch needs {least_mb_s}')


def volume_speed(row):
    return row['bytes']/1e6/max(row['copy_hash_s'],1e-6)


def validate_runtime_result(dest,report):
    rc=runtime_cache()
    require(report.get('runtime_source')=='volume','runtime cache result not verified')
    events=[json.loads(line) for line in (dest/'events.jsonl').read_text().splitlines()]
    rows=[e for e in events if e['event']=='runtime_cached']
    require(len(rows)==1 and rows[0].get('file')==rc.ASSET_NAME and
            type(rows[0].get('bytes')) is int and rows[0]['bytes']==rc.ASSET_BYTES and
            rows[0].get('sha256')==rc.ASSET_SHA,'runtime cache transfer receipt mismatch')
    require(not any(e['event']=='fetched' and e.get('file')==rc.ASSET_NAME for e in events),
            'runtime cold fetch observed')


def too_slow(copied,total,elapsed,limit,still=0):
    """Whether the speed so far cannot finish the copy inside its limit.

    Run 53219733062 had 2.2 of 32.9 GB after 90 s and lost ten paid minutes;
    run 53203653135 had 12.3 GB by then. The mount may deliver in steps
    of about 2 GB, so one step is granted, however many streams read: more would
    only be a hope, and a hung volume would cost more with more streams.
    still: seconds without a single new byte, for a mount that hangs later on.
    """
    if elapsed<SPEED_CHECK_S or copied>=total: return False
    return still>=SPEED_CHECK_S or (copied+COPY_STEP)*limit<total*elapsed


def tell_blocks(progress,told):
    rows=progress['blocks'][told:]
    for row in rows: event('block',**row)
    return told+len(rows)


def copy_weights(limit,strict=False,streams=1):
    """Volume to local disk, hashed on the way. There is no download fallback.

    A read from a stuck mount may never return, so the copy runs in a daemon
    thread and this one keeps the time limit.
    """
    cache=model_cache(); done=[]; failed=[]; start=time.monotonic(); total=sum(v[0] for v in PINS['weights'].values())
    progress={'bytes':0,'blocks':[]}; told=0; last,moved=0,start
    # Historic mode retained its 15s hung-mount watchdog grace. Runtime-ready
    # mode has a strict combined transfer budget; do not extend its copy cap.
    if strict:require(limit>0,'no weight copy budget')
    watchdog=start+limit+(0 if strict else 15)
    def work():
        try: done.extend(cache.stage_local(PINS,VOLUME,WORK,start+limit,streams,progress))
        except BaseException as err: failed.append(err)
    thread=threading.Thread(target=work,daemon=True); thread.start()
    while thread.is_alive():
        thread.join(min(15,max(.001 if strict else .1,watchdog-time.monotonic())))
        told=tell_blocks(progress,told)
        if thread.is_alive():
            copied=progress['bytes']
            event('copying',bytes=copied,total_bytes=total,seconds=round(time.monotonic()-start,1))
            require(time.monotonic()<watchdog,'volume copy exceeded its time limit')
            now=time.monotonic(); spent=now-start
            if copied>last: last,moved=copied,now
            require(not too_slow(copied,total,spent,limit,now-moved),f'volume too slow: {copied/1e9:.1f} of {total/1e9:.1f} GB in {spent:.0f} s, nothing new for {now-moved:.0f} s')
    tell_blocks(progress,told)
    if failed: raise failed[0]
    elapsed=time.monotonic()-start
    if strict:require(elapsed<=limit,'volume copy exceeded its time limit')
    for row in done: event('copied',file=row['name'],bytes=row['bytes'],copy_hash_s=round(row['copy_hash_s'],3),mbps=round(row['bytes']*8/1e6/row['copy_hash_s'],1))
    return elapsed,{r['name']:{'bytes':r['bytes'],'sha256':r['sha256'],'seconds':r['copy_hash_s']} for r in done}


def run(seconds,runtime_cached=False,launch=None):
    global SERVER_PID
    require(120<=seconds<=3000,'invalid run bound')
    deadline=STARTED+seconds
    stage('hardware',limit_s=seconds)
    hardware=resources(); atomic_json(RESULTS/'resources.json',hardware)
    if launch is not None: check_launch(hardware,launch)
    reading=copy_settings(launch); select_tasks(launch['task_set'] if launch is not None else 'rules')
    stage('install')
    runtime_limit=min(RUNTIME_LIMIT_S,deadline-time.monotonic()-120)
    if runtime_cached:exe,env,version=install_binary('cuda',runtime_limit,runtime_cached=True,least_mb_s=reading['min_volume_mb_s'])
    else:exe,env,version=install_binary('cuda',runtime_limit)
    (RESULTS/'versions.txt').write_text(version+'\n'+PINS['model_revision']+'\n'+sha(HERE/'pins.json')+'\n')
    devices=subprocess.run([str(exe),'--list-devices'],env=env,capture_output=True,text=True,check=True,timeout=20)
    require('CUDA0' in devices.stdout+devices.stderr and hardware['gpu'].removeprefix('NVIDIA ') in devices.stdout+devices.stderr,'llama CUDA backend unavailable')
    stage('copy',mounted=os.path.ismount(VOLUME),streams=reading['copy_streams'])
    weights_limit=min(COPY_LIMIT_S,deadline-time.monotonic()-LOAD_LIMIT_S-INFERENCE_MIN_S)
    if runtime_cached:copy_s,files=copy_weights(weights_limit,strict=True,streams=reading['copy_streams'])
    else:copy_s,files=copy_weights(weights_limit,streams=reading['copy_streams'])
    rate=sum(f['bytes'] for f in files.values())/copy_s
    atomic_json(RESULTS/'transfer.json',{'source':'volume','copy_s':copy_s,'copy_bytes_per_s':rate,'streams':reading['copy_streams'],'files':files})
    require(deadline-time.monotonic()>=LOAD_LIMIT_S+INFERENCE_MIN_S,'not enough time for load and inference')
    args=server_args(exe,WORK/next(iter(PINS['weights'])))
    stage('load'); load=time.monotonic()
    with (RESULTS/'server.log').open('wb') as log:
        proc=subprocess.Popen(args,stdout=log,stderr=subprocess.STDOUT,env=env); SERVER_PID=proc.pid
        try:
            wait_ready(proc,min(load+LOAD_LIMIT_S,deadline-INFERENCE_MIN_S))
            load_s=time.monotonic()-load
            layers,gpu_mib=gpu_offload((RESULTS/'server.log').read_text(errors='replace'))
            stage('inference',load_s=round(load_s,3),offloaded_layers=layers,gpu_model_mib=gpu_mib)
            rows=[]
            for task,mode,repeat in plan():
                if not time_for(mode,deadline-time.monotonic()):
                    require(mode=='think' and rows[-1]['mode']=='think','benchmark deadline reached')
                    break
                rows.append(complete(task,mode,repeat))
                event('answer',**rows[-1])  # kept if a later answer fails
            thinking={'planned':sum(mode=='think' for _,mode,_ in plan()),'done':sum(r['mode']=='think' for r in rows)}
            event('thinking',**thinking)
            report={'model_revision':PINS['model_revision'],'llama_commit':PINS['llama_commit'],'tasks_sha256':sha(TASK_FILE),'device':'cuda','context':CONTEXT,'speculation':'none','lazy_mode':'auto','weights_verified':True,'weights_source':'volume','runtime_source':'volume' if runtime_cached else 'github','benchmark_protocol':BENCH_PROTOCOL,'output_token_cap':OUT_TOKENS,'thinking_token_cap':THINK_TOKENS,'copy_s':copy_s,'load_s':load_s,'copy_bytes_per_s':rate,'offloaded_layers':layers,'gpu_model_mib':gpu_mib,'thinking':thinking,'rows':rows,'passed':sum(x['pass'] for x in rows),'summary':summarize(rows)}
            for row in report['summary']: event('score',**row)
            validate_report(json.dumps(report).encode()); atomic_json(RESULTS/'qwen-report.json',report)
        finally:
            proc.terminate()
            try: proc.wait(timeout=10)
            except subprocess.TimeoutExpired: proc.kill();proc.wait()
            SERVER_PID=None


if __name__=='__main__':
    parser=argparse.ArgumentParser(); group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--run',type=int);group.add_argument('--cpu-preflight',action='store_true');group.add_argument('--cuda-runtime-preflight',action='store_true');group.add_argument('--server-rehearsal',action='store_true')
    parser.add_argument('--runtime-cache',action='store_true')
    args=parser.parse_args()
    require(not args.runtime_cache or args.run is not None,'runtime cache flag is only for a bounded run')
    if args.cpu_preflight:
        exe,env,version=install_binary('cpu'); print(version)
        cuda=f"llama-{PINS['llama_tag']}-bin-ubuntu-cuda-12.8-x64.tar.gz"
        fetch(f"https://github.com/ggml-org/llama.cpp/releases/download/{PINS['llama_tag']}/{cuda}",WORK/cuda,PINS['binaries'][cuda],240)
        with tarfile.open(WORK/cuda,'r:gz') as archive:
            require(any(Path(m.name).name=='llama-server' for m in archive.getmembers()),'missing CUDA server binary')
        first=next(iter(PINS['weights']));size,digest=PINS['weights'][first];fetch(hf_url(first),WORK/first,digest,120,size)
        print('Pinned GGUF template metadata: '+json.dumps(gguf_template_info(WORK/first),sort_keys=True))
    elif args.server_rehearsal:
        with recorded(): server_rehearsal()
    elif args.cuda_runtime_preflight:
        exe,env,version=install_binary('cuda');print(version)
        backends=list((WORK/'cuda').rglob('libggml-cuda.so'))
        require(len(backends)==1,'missing unique CUDA backend')
        for path in (exe,backends[0]):
            links=subprocess.run(['ldd',str(path)],env=env,capture_output=True,text=True,check=True,timeout=30).stdout
            missing=re.findall(r'^\s*(\S+)\s*=>\s*not found',links,re.M)
            require(set(missing)<={'libcuda.so.1'},'unexpected missing CUDA template library')
            print(path.name+': '+('driver library not present (CPU runner)' if missing else 'all dependencies resolved'))
    else:
        with recorded(): run(args.run,runtime_cached=args.runtime_cache,launch=read_launch())
