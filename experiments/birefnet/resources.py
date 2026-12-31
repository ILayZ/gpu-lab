"""Fail closed on actual allocated resources before any weight transfer."""
import csv, json, pathlib, shutil, subprocess, sys
GIB=1024**3
def normalized(name):
    for p in ("NVIDIA GeForce ", "NVIDIA "):
        if name.startswith(p):return name[len(p):]
    return name
def main(expected,out):
    import torch
    info={"expected_gpu":expected,"passed":False}
    try:
        rows=list(csv.reader(subprocess.check_output(["nvidia-smi","--query-gpu=name,memory.total,memory.free,driver_version","--format=csv,noheader,nounits"],text=True,timeout=10).splitlines()))
        if len(rows)!=1 or len(rows[0])!=4:raise ValueError("exactly one GPU required")
        name,mem,free,driver=(x.strip() for x in rows[0])
        info.update(actual_gpu=name,vram_mib=int(mem),free_vram_mib=int(free),driver=driver,torch=torch.__version__,cuda=torch.version.cuda)
        if normalized(name)!=expected or int(mem)<11776 or int(free)<10752:raise ValueError("GPU name/VRAM mismatch")
        if torch.__version__!="2.11.0+cu128" or torch.version.cuda!="12.8" or not torch.cuda.is_available() or torch.cuda.device_count()!=1:raise ValueError("CUDA runtime/device mismatch")
        cap=torch.cuda.get_device_capability(0);info["compute_capability"]=list(cap)
        if cap not in {(8,0),(8,6),(8,9)}:raise ValueError("unsupported SM")
        values={}
        for ln in pathlib.Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith(("MemTotal:","MemAvailable:")):
                k,rest=ln.split(":",1);values[k]=int(rest.split()[0])*1024
        ram,available=values["MemTotal"],values["MemAvailable"]
        cg=pathlib.Path("/sys/fs/cgroup/memory.max")
        used=pathlib.Path("/sys/fs/cgroup/memory.current")
        if not cg.is_file():
            cg=pathlib.Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
            used=pathlib.Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")
        if not cg.is_file() or not used.is_file():raise ValueError("unverified cgroup RAM limit")
        limit=cg.read_text().strip()
        if limit!="max":
            cap_bytes,used_bytes=int(limit),int(used.read_text().strip())
            if not 0<=used_bytes<=cap_bytes:raise ValueError("invalid cgroup memory usage")
            ram=min(ram,cap_bytes);available=min(available,cap_bytes-used_bytes)
        info["actual_ram_bytes"]=ram
        info["available_ram_bytes"]=min(available,ram)
        info["free_disk_bytes"]=shutil.disk_usage(pathlib.Path.cwd()).free
        if info["actual_ram_bytes"]<16*GIB or info["available_ram_bytes"]<12*GIB or info["free_disk_bytes"]<20_000_000_000:raise ValueError("allocated RAM/disk below gate")
        # Actual GPU operation not just driver/version.
        a=torch.ones(1024,device="cuda");assert float(a.sum().cpu())==1024
        info["cuda_probe"]=True;info["passed"]=True
    finally:
        pathlib.Path(out).write_text(json.dumps(info,indent=2))
if __name__=="__main__":main(sys.argv[1],sys.argv[2])
