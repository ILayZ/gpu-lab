"""Model-cache plan and verified byte pipeline. No provider actions by default.

Only public, pinned files may be staged. Network/control-plane actions are
injected by a future, independently reviewed and separately approved adapter.
"""
from __future__ import annotations
from dataclasses import dataclass
import argparse, datetime as dt, hashlib, json, math, os, re, tempfile, threading, time
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit
from xml.etree import ElementTree as ET

CHUNK=4*1024*1024
BLOCK=2*1024**3  # Lium's mount delivered run 53219733062 in steps of exactly this size
MAX_PART=512*1024*1024
MAX_OBJECT=1<<40
MAX_PILOT_BYTES=33_000_000_000

def require(ok, msg):
    if not ok: raise ValueError(msg)

def slug(s):
    return isinstance(s,str) and bool(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}",s)) and s not in (".","..")

@dataclass(frozen=True)
class Object:
    repo: str
    revision: str
    name: str
    size: int
    digest: str
    def __post_init__(self):
        require(isinstance(self.repo,str) and len(self.repo.split("/"))==2 and all(map(slug,self.repo.split("/"))),"invalid repo")
        require(isinstance(self.revision,str) and bool(re.fullmatch("[a-f0-9]{40}",self.revision)),"revision must be pinned")
        require(slug(self.name) and self.name.endswith(".gguf"),"invalid pinned filename")
        require(type(self.size) is int and 0<self.size<=MAX_OBJECT,"invalid size")
        require(isinstance(self.digest,str) and bool(re.fullmatch("[a-f0-9]{64}",self.digest)),"invalid sha256")
    @property
    def path(self):
        return f"models/{self.repo}/{self.revision}/{self.digest}/{self.name}"
    @property
    def url(self):
        return f"https://huggingface.co/{self.repo}/resolve/{self.revision}/{self.name}"

def read_plan(pins):
    require(isinstance(pins,dict) and isinstance(pins.get("weights"),dict) and pins["weights"],"missing weights")
    rows=[]
    for name,p in sorted(pins["weights"].items()):
        require(isinstance(p,list) and len(p)==2,"invalid pin")
        rows.append(Object(pins.get("model_repo"),pins.get("model_revision"),name,p[0],p[1]))
    require(sum(o.size for o in rows)<=MAX_PILOT_BYTES,"pilot byte budget exceeded")
    require(len({o.path for o in rows})==len(rows),"duplicate object")
    return rows

def folder_entry(entry, path):
    """Object storage may list a folder of `path` as an empty object "folder/"."""
    return (isinstance(entry, dict) and isinstance(entry.get("name"), str) and entry["name"].endswith("/")
            and path.startswith(entry["name"]) and type(entry.get("size")) is int and entry["size"] == 0)


def describe_entries(entries, path):
    """What an unexpected listing holds, in our words: names stay out of public logs."""
    def one(e):
        name, size = (e.get("name"), e.get("size")) if isinstance(e, dict) else (None, None)
        kind = ("no name" if not isinstance(name, str) else "the file" if name == path else "its folder" if name.endswith("/") and path.startswith(name)
                else "its folder without slash" if path.startswith(name + "/") else "the file with a longer path" if name.endswith("/" + path)
                else "its short name" if name == path.rsplit("/", 1)[1] else "another file in its folder" if name.startswith(path.rsplit("/", 1)[0] + "/") else "something else")
        return f"{kind} ({size} bytes)" if type(size) is int else f"{kind} (no size)"
    return ", ".join(one(e) for e in entries[:5]) + (f" and {len(entries) - 5} more" if len(entries) > 5 else "")


def manifest(rows):
    require(rows and all(o.repo==rows[0].repo and o.revision==rows[0].revision for o in rows),"mixed model revision")
    return {"schema":1,"model_repo":rows[0].repo,"model_revision":rows[0].revision,
            "total_bytes":sum(o.size for o in rows),"objects":[{"path":o.path,"name":o.name,"bytes":o.size,"sha256":o.digest} for o in rows]}

def https_url(s):
    if not isinstance(s,str) or len(s)>16000:return False
    p=urlsplit(s)
    try: port=p.port
    except ValueError:return False
    return p.scheme=="https" and bool(p.hostname) and p.username is None and p.password is None and port in (None,443) and not p.fragment

def upload_plan(obj, response):
    """Validate the documented VolumeUploadResponse without claiming a transfer."""
    require(isinstance(response,dict) and response.get("path")==obj.path,"response path mismatch")
    part=response.get("part_size_bytes");urls=response.get("part_urls")
    require(type(part) is int and 0<part and min(part,obj.size)<=MAX_PART,"unsupported part size")
    expiry=response.get("expires_at")
    require(isinstance(expiry,str),"missing URL expiry")
    try: expires=dt.datetime.fromisoformat(expiry.replace("Z","+00:00"))
    except ValueError:raise ValueError("invalid URL expiry") from None
    require(expires.tzinfo is not None and expires>dt.datetime.now(dt.timezone.utc),"expired upload URLs")
    require(isinstance(urls,list) and len(urls)==math.ceil(obj.size/part) and all(https_url(u) for u in urls) and len(set(urls))==len(urls),"invalid part URLs/count")
    complete=response.get("complete_url")
    require((complete is None if len(urls)==1 else https_url(complete)),"invalid complete URL")
    require(complete not in urls,"URL collision")
    return part,urls,complete

def read_exact(src,n):
    out=bytearray()
    while len(out)<n:
        b=src.read(min(CHUNK,n-len(out)))
        require(isinstance(b,bytes) and b,"truncated source")
        require(len(b)<=n-len(out),"oversized read")
        out.extend(b)
    return bytes(out)

def verified_upload(obj, src, response, *, put, complete, deadline):
    """Call injected PUT/complete functions only, retaining no signed URLs.

    For multipart, uploaded uncommitted parts become visible only after
    verified full length/digest and completion. For single PUT validate before
    sending anything. No network retries or provider creation implied.
    """
    part,urls,finish=upload_plan(obj,response)
    expires=dt.datetime.fromisoformat(response["expires_at"].replace("Z","+00:00"))
    def guard():
        require(time.monotonic()<deadline,"upload deadline")
        require(dt.datetime.now(dt.timezone.utc)<expires,"expired upload URLs")
    h=hashlib.sha256(); remaining=obj.size; etags=[]
    for i,url in enumerate(urls):
        guard()
        n=min(part,remaining); b=read_exact(src,n);h.update(b);remaining-=n
        last=i==len(urls)-1
        if last:
            require(remaining==0 and src.read(1)==b"" and h.hexdigest()==obj.digest,"source size/hash mismatch")
        guard()
        etag=put(url,b)
        if finish:
            require(isinstance(etag,str) and bool(re.fullmatch(r'"[0-9A-Fa-f]{32}(?:-[0-9]+)?"',etag)),"missing/invalid ETag")
            etags.append(etag)
    if finish:
        guard()
        xml=ET.Element("CompleteMultipartUpload")
        for i,tag in enumerate(etags,1):
            el=ET.SubElement(xml,"Part");ET.SubElement(el,"PartNumber").text=str(i);ET.SubElement(el,"ETag").text=tag
        complete(finish,ET.tostring(xml,encoding="utf-8"))
    return {"path":obj.path,"bytes":obj.size,"sha256":obj.digest}

def contained(root:Path, rel:str):
    """No traversal or symlinked mount paths. Mount root is operator-selected."""
    p=PurePosixPath(rel)
    require(not p.is_absolute() and ".." not in p.parts,"unsafe path")
    base=root.resolve(strict=True); out=base
    for component in p.parts:
        out=out/component
        require(not out.is_symlink(),"symlink refused")
    return out

def copy_verified(obj, root, dest, deadline):
    """Copy cached bytes to local disk once while hashing; no HF fallback."""
    src=contained(Path(root),obj.path); dst=contained(Path(dest),obj.name)
    require(src.is_file() and src.stat().st_size==obj.size,"cache missing or size mismatch")
    require(not dst.exists(),"destination exists; refuse overwrite")
    tmp_fd,tmp_path=tempfile.mkstemp(prefix="."+dst.name+".",suffix=".partial",dir=dst.parent)
    partial=Path(tmp_path)
    h=hashlib.sha256();n=0;t=time.monotonic()
    try:
        # Exclusive temp file and no-follow source; hard link publishes without overwriting.
        with os.fdopen(tmp_fd,"wb") as w, os.fdopen(os.open(src,os.O_RDONLY|os.O_NOFOLLOW),"rb") as f:
            while True:
                require(time.monotonic()<deadline,"materialization deadline")
                b=f.read(CHUNK)
                if not b:break
                n+=len(b);require(n<=obj.size,"cache oversized")
                h.update(b);w.write(b)
            require(n==obj.size and h.hexdigest()==obj.digest,"cache hash/size mismatch")
        os.link(partial,dst) # atomic no-replace publication on local filesystem
    finally:
        partial.unlink(missing_ok=True)
    return {"name":obj.name,"bytes":n,"sha256":obj.digest,"copy_hash_s":time.monotonic()-t}

def copy_parallel(obj, root, dest, deadline, streams, progress):
    """copy_verified() for one large file, several blocks at a time.

    Blocks arrive in any order, so the hash follows behind and reads the local
    copy in file order: it covers the bytes that were written, too. Workers are
    daemon threads with their own descriptors, because a read from a hung mount
    never returns and must not keep the process or write anywhere else.
    """
    src=contained(Path(root),obj.path); dst=contained(Path(dest),obj.name)
    require(type(streams) is int and 1<=streams<=8,"invalid stream count")
    require(src.is_file() and src.stat().st_size==obj.size,"cache missing or size mismatch")
    require(not dst.exists(),"destination exists; refuse overwrite")
    tmp_fd,tmp_path=tempfile.mkstemp(prefix="."+dst.name+".",suffix=".partial",dir=dst.parent)
    partial=Path(tmp_path); os.close(tmp_fd)
    t=time.monotonic(); starts=list(range(0,obj.size,BLOCK)); ready=[threading.Event() for _ in starts]
    todo=iter(enumerate(starts)); lock=threading.Lock(); failed=[]
    def fetch(r,w,index,at):
        begin=time.monotonic(); first=None; end=min(at+BLOCK,obj.size); start=at
        while at<end:
            require(not failed,"another block failed"); require(time.monotonic()<deadline,"materialization deadline")
            b=os.pread(r,min(CHUNK,end-at),at); require(b,"cache file is shorter than its pin")
            # The read may have hung for minutes: write only if the copy is still wanted.
            require(not failed,"another block failed"); require(time.monotonic()<deadline,"materialization deadline")
            if first is None:first=time.monotonic()-begin
            view=memoryview(b)
            while view:
                n=os.pwrite(w,view,at); require(n>0,"local write made no progress"); view=view[n:]; at+=n
                with lock:progress["bytes"]+=n
        with lock:progress["blocks"].append({"file":obj.name,"block":index,"bytes":end-start,"first_byte_s":round(first,3),"seconds":round(time.monotonic()-begin,3)})
        ready[index].set()
    def work():
        r=w=None
        try:
            r=os.open(src,os.O_RDONLY|os.O_NOFOLLOW); w=os.open(partial,os.O_WRONLY|os.O_NOFOLLOW)
            require(os.fstat(r).st_size==obj.size,"cache missing or size mismatch")
            while True:
                with lock:job=next(todo,None)
                if job is None:return
                fetch(r,w,*job)
        except BaseException as err:failed.append(err)
        finally:
            for fd in (r,w):
                if fd is not None:os.close(fd)
    h=hashlib.sha256();n=0
    try:
        # Unbuffered: a read-ahead would take bytes of a block that is not there yet.
        with partial.open("rb",buffering=0) as local:
            for _ in range(min(streams,len(starts))):threading.Thread(target=work,daemon=True).start()
            for index,at in enumerate(starts):
                while not ready[index].wait(.05):
                    if failed:raise failed[0]
                    require(time.monotonic()<deadline,"materialization deadline")
                end=min(at+BLOCK,obj.size)
                while n<end:
                    require(time.monotonic()<deadline,"materialization deadline")
                    b=local.read(min(CHUNK,end-n));require(b,"local copy is short");n+=len(b);h.update(b)
            require(n==obj.size==partial.stat().st_size and h.hexdigest()==obj.digest,"cache hash/size mismatch")
        os.link(partial,dst) # atomic no-replace publication on local filesystem
    except BaseException as err:
        failed.append(err)  # tells the other workers to stop
        raise
    finally:
        partial.unlink(missing_ok=True)
    return {"name":obj.name,"bytes":n,"sha256":obj.digest,"copy_hash_s":time.monotonic()-t}

def unique_pairs(items):
    d={}
    for key,value in items:
        require(key not in d,"duplicate manifest key")
        d[key]=value
    return d

def stage_local(pins,root,dest,deadline,streams=1,progress=None):
    rows=read_plan(pins); expected=manifest(rows)
    mpath=contained(Path(root),f"models/{rows[0].repo}/{rows[0].revision}/manifest.json")
    require(mpath.is_file() and mpath.stat().st_size<=65536,"committed manifest missing")
    require(json.loads(mpath.read_text(),object_pairs_hook=unique_pairs)==expected,"manifest differs from pins")
    progress={"bytes":0,"blocks":[]} if progress is None else progress
    return [copy_parallel(o,root,dest,deadline,streams,progress) for o in rows]

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--pins",required=True)
    args=p.parse_args()
    print(json.dumps(manifest(read_plan(json.loads(Path(args.pins).read_text()))),indent=2))
