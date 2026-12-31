"""Free rehearsal of the exact paid entry point, bench.run(), without a GPU.

Everything is real (downloads, checksums, HF probe, llama-server, recorder,
controller validator) except what a CPU runner cannot have, listed in FAKES.
"""
import contextlib
import json
from pathlib import Path
import stat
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


@contextlib.contextmanager
def fakes(work):
    """Replace only the card, the size of the host and the size of the model."""
    tool=work/'bin'; tool.mkdir(); smi=tool/'nvidia-smi'; smi.write_text(SMI); smi.chmod(smi.stat().st_mode|stat.S_IXUSR)
    tiny=bench.PINS['rehearsal']; weights={'rehearsal.gguf':(tiny['bytes'],tiny['sha256'])}
    real_install,real_args,real_probe,real_run,real_read,real_url=bench.install_binary,bench.server_args,bench.probe_transfer,subprocess.run,Path.read_text,bench.hf_url
    pins=dict(bench.PINS)
    def probe():
        with patch.object(bench,'PINS',pins),patch.object(bench,'hf_url',real_url): return real_probe()
    def run(command,*args,**kwargs):
        if '--list-devices' in command: return subprocess.CompletedProcess(command,0,'CUDA0: NVIDIA GeForce RTX 4090','')
        return real_run(command,*args,**kwargs)
    def read(path,*args,**kwargs):
        name=str(path)
        if name=='/proc/meminfo': return f'MemTotal: {62*GB//1024} kB\nMemAvailable: {58*GB//1024} kB\n'
        if name=='/sys/fs/cgroup/memory.max': return str(60*GB)
        if name=='/sys/fs/cgroup/memory.current': return str(GB)
        return real_read(path,*args,**kwargs)
    real_file=Path.is_file
    with patch.dict(bench.os.environ,PATH=f"{tool}:{bench.os.environ['PATH']}"),\
         patch.object(bench,'PINS',pins|{'weights':weights}),\
         patch.object(bench,'hf_url',lambda name:tiny['url']),\
         patch.object(bench,'probe_transfer',probe),\
         patch.object(bench,'install_binary',lambda mode,seconds:real_install('cpu',seconds)),\
         patch.object(bench,'server_args',lambda exe,model:real_args(exe,model)+['--override-kv','llama.context_length=int:4096']),\
         patch.object(bench,'gpu_offload',lambda text:(1,1.0)),\
         patch.object(bench.subprocess,'run',run),\
         patch.object(bench.shutil,'disk_usage',lambda path:type('Disk',(),{'free':200*10**9})()),\
         patch.object(Path,'is_file',lambda path:str(path).startswith('/sys/fs/cgroup/memory.') or real_file(path)),\
         patch.object(Path,'read_text',read):
        yield


def main():
    with tempfile.TemporaryDirectory() as d:
        work=Path(d)
        with patch.multiple(bench,RESULTS=work/'results',WORK=work/'work'),fakes(work):
            with bench.recorded(): bench.run(900)
            report=bench.validate_directory(bench.RESULTS)
            events=[json.loads(x) for x in (bench.RESULTS/'events.jsonl').read_text().splitlines()]
    bench.require(all(r['format_ok'] for r in report['rows'] if r['mode']=='schema'),'structured output did not follow its schema')
    kinds={e['event'] for e in events}
    bench.require({'gpu','host','probe','fetched','answer','samples','score','finished'}<=kinds,'missing events: '+str(kinds))
    print(f"rehearsal of run(): {len(report['rows'])} answers, {len(events)} events, controller validator accepted")


if __name__=='__main__': main()
