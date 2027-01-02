"""Free rehearsal of the exact paid entry point, bench.run(), without a GPU.

Everything is real (cache copy, checksums, llama-server, recorder, controller
validator) except what a CPU runner cannot have, listed in FAKES.
"""
import contextlib
import json
from pathlib import Path
import stat
import shutil
import tarfile
import subprocess
import sys
import tempfile
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parent))
import bench

GB=1024**3
SMI='''#!/bin/sh
case "$*" in
  *driver_version*) echo "NVIDIA GeForce RTX 4090, 24564, 24100, 580.95.05";;
  *) echo "97, 22100, [N/A], 61, 2700";;
esac
'''


def stage_volume(pins,root,url):
    """The layout the staging job leaves on the volume, with the toy model."""
    cache=bench.model_cache(); rows=cache.read_plan(pins)
    for o in rows:
        path=root/o.path; path.parent.mkdir(parents=True); subprocess.run(['curl','-fsSL','--max-time','120','--output',str(path),url],check=True)
    (root/f'models/{rows[0].repo}/{rows[0].revision}/manifest.json').write_text(json.dumps(cache.manifest(rows)))


@contextlib.contextmanager
def fakes(work):
    """Replace only the card, the size of the host and the size of the model."""
    tool=work/'bin'; tool.mkdir(); smi=tool/'nvidia-smi'; smi.write_text(SMI); smi.chmod(smi.stat().st_mode|stat.S_IXUSR)
    tiny=bench.PINS['rehearsal']; pins=bench.PINS|{'weights':{'rehearsal.gguf':[tiny['bytes'],tiny['sha256']]}}
    real_install,real_args,real_run,real_read=bench.install_binary,bench.server_args,subprocess.run,Path.read_text
    template=bench.real_template(bench.HERE/'work')
    volume=work/'volume'; stage_volume(pins,volume,tiny['url'])
    # Reuse the exact archive already fetched/verified by the CPU preflight.
    rc=bench.runtime_cache();source=bench.HERE/'work'/rc.ASSET_NAME
    bench.require(source.is_file() and source.stat().st_size==rc.ASSET_BYTES and bench.sha(source)==rc.ASSET_SHA,
                  'run --cpu-preflight first: exact runtime archive unavailable')
    target=volume/rc.ASSET_PATH;target.parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(source,target);(volume/rc.MANIFEST_PATH).write_bytes(rc.manifest_bytes(pins))
    def install(mode,seconds,runtime_cached=False,least_mb_s=0):
        bench.require(mode=='cuda' and runtime_cached,'rehearsal must use cached CUDA runtime path')
        bench.WORK.mkdir(exist_ok=True)
        bench.copy_runtime(seconds,least_mb_s)
        # Real archive extraction and presence check; CPU build serves the toy responses.
        dest=bench.WORK/'rehearsed-cuda';dest.mkdir()
        with tarfile.open(bench.WORK/rc.ASSET_NAME,'r:gz') as archive:archive.extractall(dest,filter='data')
        bench.require(len(list(dest.rglob('llama-server')))==1,'bad cached runtime archive')
        return real_install('cpu',seconds)
    def run(command,*args,**kwargs):
        if '--list-devices' in command: return subprocess.CompletedProcess(command,0,'CUDA0: NVIDIA GeForce RTX 4090','')
        return real_run(command,*args,**kwargs)
    def read(path,*args,**kwargs):
        name=str(path)
        if name=='/proc/meminfo': return f'MemTotal: {62*GB//1024} kB\nMemAvailable: {58*GB//1024} kB\n'
        if name=='/proc/self/mountinfo': return f'1 0 0:1 / {bench.LOCAL_VOLUME} rw - ext4 /dev/fake rw\n'
        if name=='/sys/fs/cgroup/memory.max': return str(60*GB)
        if name=='/sys/fs/cgroup/memory.current': return str(GB)
        return real_read(path,*args,**kwargs)
    real_file=Path.is_file
    with patch.dict(bench.os.environ,PATH=f"{tool}:{bench.os.environ['PATH']}"),\
         patch.object(bench,'PINS',pins),patch.object(bench,'VOLUME',volume),\
         patch.object(bench,'install_binary',install),\
         patch.object(bench,'server_args',lambda exe,model:real_args(exe,model)+['--override-kv','llama.context_length=int:'+str(bench.CONTEXT),'--chat-template-file',str(template)]),\
         patch.object(bench,'gpu_offload',lambda text:(1,1.0)),\
         patch.object(bench.subprocess,'run',run),\
         patch.object(bench.shutil,'disk_usage',lambda path:type('Disk',(),{'free':200*10**9})()),\
         patch.object(Path,'is_file',lambda path:str(path).startswith('/sys/fs/cgroup/memory.') or real_file(path)),\
         patch.object(Path,'read_text',read):
        yield


def main(task_set='rules'):
    with tempfile.TemporaryDirectory() as d:
        work=Path(d)
        with patch.multiple(bench,RESULTS=work/'results',WORK=work/'work',LOCAL_VOLUME=str(work.resolve())),bench.toy_thinking(),fakes(work):
            with bench.recorded(): bench.run(1200,runtime_cached=True,launch={'gpu_model':'RTX 4090','min_vram_gb':24,'min_ram_gb':30,'min_disk_gb':40,'min_volume_mb_s':10,'copy_streams':4,'task_set':task_set})
            report=bench.validate_directory(bench.RESULTS)
            bench.validate_runtime_result(bench.RESULTS,report)
            thoughts=[json.loads(x) for x in (bench.RESULTS/'thinking.jsonl').read_text().splitlines()]
            events=[json.loads(x) for x in (bench.RESULTS/'events.jsonl').read_text().splitlines()]
    bench.require(all(r['schema_ok'] for r in report['rows'] if r['mode']=='schema' or r['mode']=='think' and r['thinking_closed']),'structured output did not follow its schema')
    bench.require(any(t['closed'] for t in thoughts) and len(thoughts)==sum(r['mode']=='think' for r in report['rows']),'reasoning was not recorded')
    kinds={e['event'] for e in events}
    bench.require({'gpu','host','launch_checked','block','copied','runtime_cached','fetched','answer','samples','score','finished'}<=kinds,'missing events: '+str(kinds))
    print(f"rehearsal of run(), {task_set}: {len(report['rows'])} answers, {len(events)} events, controller validator accepted")


if __name__=='__main__': main(*bench.sys.argv[1:])
