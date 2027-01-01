"""Runs on a rented pod: copy pinned public weights from Hugging Face to /mnt.

No credential and no GPU work. Every file is hashed while it is written, the
manifest goes last, so an unfinished volume is never taken for a ready one.

`marker` writes a small file, then the runner checks that Lium lists it. Only
then it starts `fill`, which needs that file, removes it and downloads.
"""
import hashlib, http.client, importlib.util, json, os, sys, time, urllib.error, urllib.request
from pathlib import Path
from urllib.parse import urlsplit

HERE=Path(__file__).resolve().parent
RESULTS=HERE/"results"
VOLUME=Path("/mnt")
EDGE=1024*1024          # re-read from both ends of every file after closing it
REPORT_S=15
WARMUP_S=90             # then a transfer that cannot finish in time stops early
MARKER="fill-probe/marker.txt"
MARK=b"GPU Lab cache fill marker\n".ljust(512,b".")
RESERVE_S=60            # manifest, last checks and the copy of the results
TRANSPORT=(urllib.error.URLError,TimeoutError,ConnectionError,http.client.HTTPException)

class Stop(RuntimeError):
    """Our own fixed texts: safe to publish."""

def need(ok,text):
    if not ok:raise Stop(text)

def load_cache():
    spec=importlib.util.spec_from_file_location("model_cache",HERE/"cache.py");mod=importlib.util.module_from_spec(spec)
    sys.modules["model_cache"]=mod;spec.loader.exec_module(mod);return mod

class Events:
    def __init__(self,path):self.path=path;self.t=time.monotonic()
    def __call__(self,stage,**fields):
        row=json.dumps({"stage":stage,"elapsed_s":round(time.monotonic()-self.t,1),**fields})
        with self.path.open("a") as f:f.write(row+"\n")
        print(row,flush=True)

def hf_url(url):
    host=urlsplit(url).hostname or ""
    return urlsplit(url).scheme=="https" and any(host==d or host.endswith("."+d) for d in ("huggingface.co","hf.co"))

def open_range(obj,start):
    """The pinned file from `start` to its end; anything but that exact range fails."""
    req=urllib.request.Request(obj.url,headers={"Range":f"bytes={start}-{obj.size-1}","Accept-Encoding":"identity","User-Agent":"model-cache-fill"})
    r=urllib.request.urlopen(req,timeout=60)
    if not (hf_url(r.geturl()) and r.status==206 and r.headers.get("Content-Range")==f"bytes {start}-{obj.size-1}/{obj.size}"):
        r.close();raise Stop("wrong download range")
    return r

class Progress:
    """Speed of the whole fill; stops a pod that cannot finish in time."""
    def __init__(self,total,deadline,event):
        self.total,self.deadline,self.event=total,deadline,event;self.done=0;self.started=self.shown=time.monotonic()
    def add(self,n):
        self.done+=n;now=time.monotonic()
        need(now<self.deadline,"time is over")
        if now-self.shown<REPORT_S:return
        self.shown=now;rate=self.done/(now-self.started);left=(self.total-self.done)/rate if rate else float("inf")
        self.event("copying",gb=round(self.done/1e9,2),mb_s=round(rate/1e6,1),left_s=round(min(left,1e6)))
        need(now-self.started<WARMUP_S or now+left<self.deadline,"too slow to finish in time")

def copy(obj,dst,progress,opener=open_range):
    """One file, resumed after a broken connection, hashed once from its first byte."""
    dst.parent.mkdir(parents=True,exist_ok=True)
    h=hashlib.sha256();done=0;failures=0;head=b"";tail=b"";t=time.monotonic()
    with os.fdopen(os.open(dst,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o644),"wb") as out:
        while done<obj.size:
            before=done
            try:
                with opener(obj,done) as src:
                    while done<obj.size:
                        b=src.read(min(4*1024*1024,obj.size-done))
                        if not b:raise ConnectionError("short read")
                        h.update(b);out.write(b);done+=len(b);progress.add(len(b))
                        if len(head)<EDGE:head=(head+b)[:EDGE]
                        tail=(tail+b)[-EDGE:]
            except urllib.error.HTTPError as e:
                if e.code!=429 and e.code<500:raise Stop(f"download refused: HTTP {e.code}") from None
                failures+=1
            except TRANSPORT:failures=1 if done>before else failures+1
            if done<obj.size:
                need(failures<5,"download keeps failing");need(time.monotonic()<progress.deadline,"time is over");time.sleep(2*failures)
        need(h.hexdigest()==obj.digest,"weights differ from the pinned SHA-256")
        out.flush();os.fsync(out.fileno())
    need(dst.stat().st_size==obj.size,"file size on the volume differs")
    with dst.open("rb") as f:
        need(f.read(EDGE)==head,"file start on the volume differs")
        f.seek(max(0,obj.size-EDGE));need(f.read()==tail,"file end on the volume differs")
    return {"path":obj.path,"bytes":obj.size,"sha256":obj.digest,"seconds":round(time.monotonic()-t,1)}

def write_marker(root):
    """Phase 1, before any download: 512 known bytes that the runner must see listed."""
    path=root/MARKER
    need(not (root/"models").exists() and not path.parent.exists(),"volume is not new")
    try:
        path.parent.mkdir()
        with os.fdopen(os.open(path,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o644),"wb") as f:f.write(MARK);f.flush();os.fsync(f.fileno())
        same=path.read_bytes()==MARK
    except OSError as e:raise Stop(f"small write to the volume failed: {type(e).__name__}") from None
    need(same,"small file on the volume differs")

def remove_marker(root):
    """Phase 2 starts only from the marker of phase 1 and leaves nothing of it."""
    path=root/MARKER
    try:
        need(path.read_bytes()==MARK,"small file on the volume differs")
        path.unlink();path.parent.rmdir()
    except OSError as e:raise Stop(f"small file of phase 1 is missing or stays: {type(e).__name__}") from None
    need(not path.exists() and path.parent.name not in os.listdir(root),"small file is still on the volume")

def fill(cache,pins,root,deadline,event,opener=open_range):
    rows=cache.read_plan(pins);plan=cache.manifest(rows)
    base=root/"models"
    need(not base.exists() and not base.is_symlink(),"volume is not new")
    remove_marker(root);event("marker_removed")
    progress=Progress(plan["total_bytes"],deadline-RESERVE_S,event);objects=[]
    for o in rows:
        event("file",name=o.name,bytes=o.size)
        objects.append(copy(o,cache.contained(root,o.path),progress,opener));event("file_ready",**{k:objects[-1][k] for k in ("bytes","seconds")})
    path=f"models/{rows[0].repo}/{rows[0].revision}/manifest.json"
    body=json.dumps(plan,sort_keys=True,separators=(",",":")).encode();dst=cache.contained(root,path)
    with dst.open("xb") as f:f.write(body);f.flush();os.fsync(f.fileno())
    need(dst.read_bytes()==body,"manifest on the volume differs");os.sync()
    return {"schema":1,"state":"filled","objects":objects,"manifest_path":path,"manifest_sha256":hashlib.sha256(body).hexdigest(),
            "total_bytes":plan["total_bytes"]+len(body)}

def validate(directory,cache,pins):
    """On the runner: the report must name exactly the pinned files."""
    r=json.loads((Path(directory)/"fill-report.json").read_text());plan=cache.manifest(cache.read_plan(pins))
    body=json.dumps(plan,sort_keys=True,separators=(",",":")).encode();keys=("path","bytes","sha256")
    good=(isinstance(r,dict) and r.get("state")=="filled" and isinstance(r.get("objects"),list) and all(isinstance(o,dict) for o in r["objects"])
          and [[o.get(k) for k in keys] for o in r["objects"]]==[[o[k] for k in keys] for o in plan["objects"]]
          and r.get("manifest_sha256")==hashlib.sha256(body).hexdigest() and r.get("total_bytes")==plan["total_bytes"]+len(body)
          and r.get("manifest_path")==f"models/{plan['model_repo']}/{plan['model_revision']}/manifest.json")
    if not good:raise RuntimeError("fill report differs from the pinned weights")
    return r

def main(mode,limit):
    deadline=time.monotonic()+limit;RESULTS.mkdir(exist_ok=True);event=Events(RESULTS/"events.jsonl");report={"state":"failed"}
    try:
        event("start",mode=mode,limit_s=limit)
        # Without the mount the files would land on the pod's own disk and vanish.
        need(os.path.ismount(VOLUME),"volume is not mounted")
        event("volume",filesystem=next((l.split()[2] for l in Path("/proc/mounts").read_text().splitlines() if l.split()[1]==str(VOLUME)),"unknown"))
        if mode=="marker":
            write_marker(VOLUME);event("marker_written",bytes=len(MARK));report={"state":"marker_written"};return 0
        report=fill(load_cache(),json.loads((HERE/"pins.json").read_text()),VOLUME,deadline,event)
        event("filled",bytes=report["total_bytes"]);return 0
    except Exception as e:
        report["error"]=str(e) if isinstance(e,Stop) else type(e).__name__;event("failed",error=report["error"]);return 1
    finally:(RESULTS/"fill-report.json").write_text(json.dumps(report,indent=2))

if __name__=="__main__":sys.exit(main(sys.argv[1],int(sys.argv[2])))
