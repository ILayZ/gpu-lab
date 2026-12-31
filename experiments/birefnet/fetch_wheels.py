"""Install exactly the wheels observed in the free pinned CUDA-image run.
No dependency resolution or unbounded package download on a GPU.
"""
import json, hashlib, pathlib, re, sys, time, urllib.request, urllib.parse
ROOT=pathlib.Path(__file__).resolve().parent
EXPECTED_BYTES=360031261
def preflight():
    entries=json.loads((ROOT/"wheels.json").read_text())
    if not isinstance(entries,list) or len(entries)!=21:raise ValueError("wheel manifest count")
    names=set()
    for x in entries:
        name=x["filename"];u=urllib.parse.urlsplit(x["url"])
        if not re.fullmatch(r"[A-Za-z0-9_.-]+\.whl",name) or name in names or u.scheme!="https" or u.hostname!="files.pythonhosted.org" or not u.path.endswith("/"+name) or u.username or u.password or u.fragment or u.query:raise ValueError("wheel identity")
        if type(x["bytes"]) is not int or x["bytes"]<=0 or not re.fullmatch(r"[a-f0-9]{64}",x["sha256"]):raise ValueError("wheel metadata")
        names.add(name)
    if sum(x["bytes"] for x in entries)!=EXPECTED_BYTES:raise ValueError("wheel byte budget")
    return entries
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*a,**kw):return None
def download(dest):
    entries=preflight();opener=urllib.request.build_opener(NoRedirect());dest=pathlib.Path(dest)
    for x in entries:
        out=dest/x["filename"];tmp=out.with_suffix(".partial");n=0;h=hashlib.sha256();start=time.monotonic()
        try:
            with opener.open(x["url"],timeout=30) as r,tmp.open("xb") as f:
                while b:=r.read(1024*1024):
                    n+=len(b)
                    if n>x["bytes"] or time.monotonic()-start>120:raise ValueError("wheel download bound")
                    h.update(b);f.write(b)
            if n!=x["bytes"] or h.hexdigest()!=x["sha256"]:raise ValueError("wheel mismatch")
            tmp.replace(out);print(out.name,n,flush=True)
        finally:tmp.unlink(missing_ok=True)
if __name__=="__main__":
    if len(sys.argv)!=2:raise SystemExit("wheel download destination required")
    download(sys.argv[1])
