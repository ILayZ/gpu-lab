"""One CPU-only runtime append to a previously sealed cache. No create/delete/rent."""
from __future__ import annotations
import argparse, contextlib, datetime as dt, hashlib, json, os, re, sys, time
from pathlib import Path
import urllib.parse, urllib.request
from dataclasses import dataclass
import cache, runtime_cache as rc, stage_lium as s

PINS=Path(__file__).parent.parent/"qwen4"/"pins.json"
RECEIPT=Path(__file__).parent/"runtime-cache-receipt.json"
WEIGHT_RECEIPT=Path(__file__).parent/"cache-receipt.json"
UPLOAD_LIMIT=12*60
DOWNLOAD_LIMIT=8*60

def require(ok,msg):rc.require(ok,msg)

def safe_error(e):
    if type(e) is rc.ValidationFailure or type(e) is InventoryPending:
        return str(e)[:512]
    if type(e) is s.HTTPFailure:
        status=e.status if type(e.status) is int and 100<=e.status<=599 else "unknown"
        reason=e.reason if isinstance(e.reason,str) and e.reason in ("route_missing","volume_not_found") else "unclassified"
        return f"HTTPFailure: HTTP {status} ({reason})"
    return type(e).__name__[:80]

def inventory_error(reason,page,reference):
    entries=[]
    for item in page["files"][:5]:
        if isinstance(item,dict):
            size=item.get("size")
            entries.append({"name":item.get("name"),"size":size if type(size) is int and 0<=size<=rc.WEIGHT_STORED+rc.ASSET_BYTES+65536 else None})
        else:entries.append(None)
    entries += [{"name":item if isinstance(item,str) else None,"size":None} for item in page["folders"][:5]]
    return rc.ValidationFailure(reason + "; files=" + str(len(page["files"])) +
               " folders=" + str(len(page["folders"])) + "; " +
               cache.describe_entries(entries,reference)[:300])


def approved_context(environ,action="append"):
    workflow="qwen4-runtime-cache-preflight.yml" if action=="preflight" else "qwen4-runtime-cache.yml"
    confirmation=rc.CONFIRM_PREFLIGHT if action=="preflight" else rc.CONFIRM_APPEND
    require(environ.get("GITHUB_REPOSITORY")=="ILayZ/gpu-lab" and
            environ.get("GITHUB_REF")=="refs/heads/main" and
            environ.get("GITHUB_WORKFLOW_REF")==f"ILayZ/gpu-lab/.github/workflows/{workflow}@refs/heads/main" and
            environ.get("GITHUB_EVENT_NAME")=="workflow_dispatch" and
            environ.get("GITHUB_ACTOR")=="ILayZ" and environ.get("GITHUB_ACTOR_ID")=="23453629" and
            environ.get("GITHUB_TRIGGERING_ACTOR")=="ILayZ" and environ.get("GITHUB_RUN_ATTEMPT")=="1",
            "protected first owner dispatch only")
    require(environ.get("VOLUME_ID")==rc.VOLUME_ID and environ.get("SOURCE_RUN")==rc.SOURCE_RUN and
            environ.get("CONFIRM")==confirmation,"exact pilot confirmation required")
    run=environ.get("GITHUB_RUN_ID","")
    require(re.fullmatch(r"[1-9][0-9]{0,19}",run) is not None,"invalid runtime run")
    return run

def check_file(path,obj,deadline):
    require(path.is_file() and not path.is_symlink() and path.stat().st_size==obj.size,"asset size/path mismatch")
    with path.open("rb") as f:
        h=hashlib.sha256(); n=0
        while True:
            require(time.monotonic()<deadline,"hash deadline")
            b=f.read(cache.CHUNK)
            if not b:break
            n+=len(b);require(n<=obj.size,"asset oversized");h.update(b)
    require(n==obj.size and h.hexdigest()==obj.digest,"asset digest/size mismatch")

def release_url(url):
    if not cache.https_url(url):return False
    p=urllib.parse.urlsplit(url)
    return (p.hostname=="github.com" and url==rc.URL or
            p.hostname in {"release-assets.githubusercontent.com","objects.githubusercontent.com"})

class ReleaseRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        require(release_url(newurl),"unapproved runtime asset redirect")
        return super().redirect_request(req,fp,code,msg,headers,newurl)

def download(archive,pins):
    obj=rc.runtime_object(pins); deadline=time.monotonic()+DOWNLOAD_LIMIT
    require(not archive.exists() and not archive.is_symlink(),"no overwrite of local archive")
    partial=archive.with_suffix(archive.suffix+".part")
    require(not partial.exists() and not partial.is_symlink(),"no overwrite of local partial")
    opener=urllib.request.build_opener(ReleaseRedirect())
    try:
        request=urllib.request.Request(rc.URL,headers={"Accept-Encoding":"identity","User-Agent":"gpu-lab-runtime-cache"})
        with opener.open(request,timeout=60) as r,partial.open("xb") as f:
            length=r.headers.get("Content-Length")
            require(release_url(r.geturl()) and r.status==200 and
                    r.headers.get("Content-Encoding","identity")=="identity" and
                    (length is None or length==str(obj.size)),"unverified release response")
            n=0;h=hashlib.sha256()
            while True:
                require(time.monotonic()<deadline,"release download deadline")
                b=r.read(cache.CHUNK)
                if not b:break
                n+=len(b);require(n<=obj.size,"asset oversized");h.update(b);f.write(b)
            require(n==obj.size and h.hexdigest()==obj.digest,"asset digest/size mismatch")
        os.link(partial,archive)
    finally:
        partial.unlink(missing_ok=True)

class InventoryPending(RuntimeError):pass

def list_page(read,prefix,deadline):
    query=urllib.parse.urlencode({"prefix":prefix,"limit":1000})
    d=s.api(read,f"/volumes/{rc.VOLUME_ID}/files?"+query,until=deadline)
    require(isinstance(d,dict) and isinstance(d.get("files"),list) and isinstance(d.get("folders"),list)
            and (d.get("next_cursor") is None or d.get("next_cursor")==""),"incomplete runtime inventory")
    return d

def permitted_directory(name,wanted):
    return isinstance(name,str) and name.endswith("/") and any(p.startswith(name) for p in wanted)

def normalize_folder(raw,prefix,wanted):
    require(isinstance(raw,str) and raw and not raw.startswith("/") and "//" not in raw,
            "invalid inventory folder")
    base=raw.removesuffix("/")
    require(base and all(p not in ("",".","..") for p in base.split("/")),"invalid inventory folder")
    candidates={base+"/"}
    # Full relative paths are official. Accept an immediate child basename
    # (with or without slash) only if it resolves unambiguously to our tree.
    if "/" not in base:candidates.add(prefix+base+"/")
    # folders is a one-level list, unlike optional zero-byte entries in files.
    # Never normalize an unknown same-named child into a known ancestor.
    matches={p for p in candidates if permitted_directory(p,wanted) and p.startswith(prefix)
             and p!=prefix and "/" not in p[len(prefix):].removesuffix("/")}
    require(len(matches)==1,"unknown or ambiguous inventory folder")
    return matches.pop()

def verify_inventory(read,wanted,deadline=None):
    """Prove all known object sizes and no additional billable file/folder.

    Query only prefixes that already contain expected objects (including root);
    do not mistake a 404 for absence of a proposed runtime path.
    Accept only empty markers for directories of known expected objects.
    """
    deadline=time.monotonic()+60 if deadline is None else deadline
    prefixes={""}
    for path in wanted:
        pieces=path.split("/")
        prefixes.update("/".join(pieces[:i])+"/" for i in range(1,len(pieces)))
    seen=set()
    for prefix in sorted(prefixes):
        require(time.monotonic()<deadline,"inventory deadline")
        page=list_page(read,prefix,deadline); names=set(); folders=set(); observed_children=set()
        def observe(name):
            relative=name[len(prefix):] if name.startswith(prefix) else ""
            if "/" in relative:observed_children.add(prefix+relative.split("/",1)[0]+"/")
        for raw in page["folders"]:
            try:folder=normalize_folder(raw,prefix,wanted)
            except rc.ValidationFailure as e:raise inventory_error(str(e),page,rc.WEIGHT_MANIFEST) from None
            if folder in folders:raise inventory_error("duplicate inventory folder",page,rc.WEIGHT_MANIFEST)
            folders.add(folder);observe(folder)
        for obj in page["files"]:
            if not (isinstance(obj,dict) and isinstance(obj.get("name"),str) and
                    type(obj.get("size")) is int and obj["size"]>=0):
                raise inventory_error("invalid inventory entry",page,rc.WEIGHT_MANIFEST)
            name=obj["name"]
            if name in names:raise inventory_error("duplicate inventory file",page,rc.WEIGHT_MANIFEST)
            names.add(name)
            if permitted_directory(name,wanted) and obj["size"]==0 and (name.startswith(prefix) or prefix.startswith(name)):
                observe(name);continue
            if not (name.startswith(prefix) and name in wanted and obj["size"]==wanted[name]):
                raise inventory_error("unexpected object or wrong size",page,rc.WEIGHT_MANIFEST)
            seen.add(name);observe(name)
        children={prefix+p[len(prefix):].split("/",1)[0]+"/" for p in wanted
                  if p.startswith(prefix) and "/" in p[len(prefix):]}
        if not children<=observed_children:raise InventoryPending("expected directory absent")
        # Expected immediate leaf files must be present in their own directory.
        direct={p for p in wanted if p.rsplit("/",1)[0]+"/"==prefix}
        if not direct<=names:raise InventoryPending("expected object missing from its own directory")
    if seen!=set(wanted):raise InventoryPending("incomplete runtime inventory")

def wait_inventory(read,wanted,deadline):
    # Read-only eventual-consistency wait; never repeat an upload.
    until=min(deadline,time.monotonic()+60)
    while True:
        require(time.monotonic()<until,"runtime listing deadline")
        try:verify_inventory(read,wanted,until);return
        except InventoryPending:pass
        except s.HTTPFailure as e:
            if e.status!=404 or e.reason=="route_missing":raise
        require(time.monotonic()+3<until,"runtime listing deadline")
        time.sleep(3)

def identity(read,weight,deadline):
    require(time.monotonic()<deadline,"identity deadline")
    row=s.find_owned(read,weight,deadline)
    require(row is not None and row["id"]==rc.VOLUME_ID and row["created_at"]==rc.CREATED_AT,
            "volume identity mismatch")
    s.require_detached(read,row)
    require(time.monotonic()<deadline,"identity deadline")
    require(s.now()+dt.timedelta(seconds=UPLOAD_LIMIT)<s.parse_time(rc.EXPIRES_AT),"pilot expiry too close")
    return row

def upload_object(upload,obj,src,deadline):
    """Exactly one POST, each presigned PUT/complete exactly once, no retry."""
    require(isinstance(upload,s.Key) and upload.role=="upload","wrong upload credential role")
    require(obj.path in (rc.ASSET_PATH,rc.MANIFEST_PATH),"runtime path not pinned")
    require(time.monotonic()<deadline,"upload deadline before request")
    plan=s.api(upload,f"/volumes/{rc.VOLUME_ID}/uploads","POST",{"path":obj.path,"size_bytes":obj.size})
    return cache.verified_upload(obj,src,plan,put=lambda url,data:s.put(url,data),
                                 complete=lambda url,data:s.complete(url,data),deadline=deadline)

@dataclass(frozen=True)
class Marker:
    path: str
    size: int
    digest: str

def preflight(read,pins,weight,deadline):
    require(isinstance(read,s.Key) and read.role=="read","wrong inventory credential role")
    rc.verify_weight_receipt(weight,pins,cache,rc.SOURCE_RUN,rc.VOLUME_ID)
    rc.aggregate(pins)
    identity(read,weight,deadline)
    require(s.verify_tariff()==float(rc.RATE),"tariff changed")
    wanted=rc.expected_weight_files(pins,cache)
    verify_inventory(read,wanted,deadline)
    identity(read,weight,deadline)
    return wanted

def append(upload,read,run,archive,pins,weight):
    import io
    # Nothing from untrusted receipt controls URL, path, source, volume or expiry.
    require(not RECEIPT.exists(),"runtime append receipt already exists; no retry")
    rec=rc.receipt_fields(pins,run)|{"state":"checking"}
    try:
        s.write_receipt(rec,RECEIPT)
        rc.verify_weight_receipt(weight,pins,cache,rc.SOURCE_RUN,rc.VOLUME_ID)
        rc.aggregate(pins)
        obj=rc.runtime_object(pins); marker=rc.manifest_bytes(pins)
        deadline=time.monotonic()+UPLOAD_LIMIT
        check_file(archive,obj,deadline) # before any provider mutation
        wanted=preflight(read,pins,weight,deadline) # same full check; runtime directory must be absent
        # Receipt written before the first potentially ambiguous POST.
        rec["state"]="asset_upload";s.write_receipt(rec,RECEIPT)
        with archive.open("rb") as f:upload_object(upload,obj,f,deadline)
        wanted[rc.ASSET_PATH]=obj.size;wait_inventory(read,wanted,deadline)
        identity(read,weight,deadline)
        rec["state"]="manifest_upload";s.write_receipt(rec,RECEIPT)
        upload_object(upload,Marker(rc.MANIFEST_PATH,len(marker),hashlib.sha256(marker).hexdigest()),
                      io.BytesIO(marker),deadline)
        wanted[rc.MANIFEST_PATH]=len(marker)
        wait_inventory(read,wanted,deadline);identity(read,weight,deadline)
        rec["state"]="ready";s.write_receipt(rec,RECEIPT)
        return rec
    except BaseException as e:
        rec["failed_in"]=rec["state"];rec["state"]="failed";rec["error"]=safe_error(e)
        # Never purge an existing volume after an append failure. Its original
        # sealed weights and expiry are preserved even if an incomplete runtime
        # object or marker may have been written.
        s.write_receipt(rec,RECEIPT)
        raise

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=("download","append","preflight"))
    parser.add_argument("--archive",type=Path)
    args=parser.parse_args()
    run=approved_context(os.environ,args.action);pins=json.loads(PINS.read_text(),object_pairs_hook=cache.unique_pairs)
    if args.action=="preflight":
        require(args.archive is None,"archive forbidden in read-only preflight")
        require(not any(os.environ.get(k) for k in (s.RENTAL_KEY,s.MANAGE_KEY,s.UPLOAD_KEY)),"unexpected credential")
        read=s.Key("read",os.environ.get(s.READ_KEY))
        weight=rc.read_bounded_json(WEIGHT_RECEIPT,cache)
        wanted=preflight(read,pins,weight,time.monotonic()+120)
        print(f"Runtime preflight passed: {len(wanted)} exact existing files, detached, unchanged expiry/tariff; no writes")
        return
    require(args.archive is not None,"archive required")
    # No provider keys are permitted during public download.
    if args.action=="download":
        require(not any(os.environ.get(k) for k in s.SECRETS),"provider key in public download")
        download(args.archive,pins)
        print(f"Verified public pinned runtime: {rc.ASSET_BYTES} bytes")
        return
    require(not any(os.environ.get(k) for k in (s.RENTAL_KEY,s.MANAGE_KEY)),"unexpected credential")
    upload=s.Key("upload",os.environ.get(s.UPLOAD_KEY));read=s.Key("read",os.environ.get(s.READ_KEY))
    require(upload.secret!=read.secret,"credentials must be separate")
    weight=rc.read_bounded_json(WEIGHT_RECEIPT,cache)
    rec=append(upload,read,run,args.archive,pins,weight)
    print(f"Runtime cache ready: {rec['total_stored_bytes']} total bytes, expires {rc.EXPIRES_AT}")
if __name__=="__main__":
    try:main()
    except Exception as e:
        print("Runtime cache refused:",safe_error(e),"preserve the existing volume; inspect the bounded receipt",file=sys.stderr)
        sys.exit(1)
