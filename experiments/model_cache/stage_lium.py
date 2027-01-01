"""Qwen4 cache volume: create, fill, check, delete. Never rents a pod itself."""
from __future__ import annotations
import argparse, contextlib, datetime as dt, hashlib, http.client, importlib.util, json, os, re, sys, time, urllib.error, urllib.parse, urllib.request, uuid
from decimal import Decimal
from pathlib import Path
from xml.etree import ElementTree as ET
import cache
from cache import read_plan, manifest, verified_upload, upload_plan, require, CHUNK, https_url
BASE="https://lium.io/api"
VOLUME_NAME="gpulab-qwen4-cache-20261231"
MODEL="ggml-org/Qwen4-35B-A3B-GGUF"
REV="3491e7cd686ae33d406931faf76db98fc6cb9c06"
TOTAL=32_897_838_496
CONFIRM_STAGE="stage Qwen4 cache 7d max $0.08 no GPU"
CONFIRM_PROBE="probe Lium volume upload 60 bytes max $0.01 then delete"
RECEIPT=Path(__file__).parent/"cache-receipt.json"
CLEANUP_RECEIPT=Path(__file__).parent/"cache-cleanup.json"
FILLED=Path(__file__).parent/"results"  # what the fill controller saved
PINS=Path(__file__).parent.parent/"qwen4"/"pins.json"
def now():return dt.datetime.now(dt.timezone.utc)
def parse_time(v):
    require(isinstance(v,str),"missing provider time")
    t=dt.datetime.fromisoformat(v.replace("Z","+00:00"))
    return t.replace(tzinfo=dt.timezone.utc) if t.tzinfo is None else t.astimezone(dt.timezone.utc)
def valid_time(v):
    try:parse_time(v)
    except ValueError:return False
    return True
def canonical_uuid(v):
    require(isinstance(v,str),"bad volume UUID")
    x=str(uuid.UUID(v));require(x==v,"noncanonical UUID");return x
class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*a,**kw):return None
def hf_url(url):
    if not https_url(url):return False
    h=urllib.parse.urlsplit(url).hostname
    return h=="huggingface.co" or h.endswith(".hf.co") or h=="hf.co" or h.endswith(".xethub.hf.co")
class HFRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,req,fp,code,msg,headers,newurl):
        require(hf_url(newurl),"unapproved HF redirect")
        return super().redirect_request(req,fp,code,msg,headers,newurl)
API_OPENER=urllib.request.build_opener(NoRedirect())
HF_OPENER=urllib.request.build_opener(HFRedirect())
class HTTPFailure(RuntimeError):
    def __init__(self,status,stage,reason=None):
        super().__init__(f"{stage}: HTTP {status}"+(f" ({reason})" if reason else ""));self.status=status;self.reason=reason
class TransientTransport(RuntimeError):pass
# Exact public texts only; any other provider text is never recorded.
KNOWN_DETAILS={"Not Found":"route_missing","Volume not found":"volume_not_found"}
# An unknown answer is described only with words from these two lists, so
# nothing the server wrote about us or the volume can reach a public log.
FIELDS=("detail","error","message","msg","code","status","title","type")
WORDS=frozenset("not found no such does exist missing empty invalid unknown unsupported disabled available ready pending provisioned initialized volume storage bucket prefix folder directory path file files object key backend region pod mount mounted attached yet route endpoint feature".split())
def known_detail(e):
    """Tell a missing route from a missing volume without echoing the body."""
    try:body=json.loads(e.read(65536))
    except Exception:return "unclassified, not JSON"
    if not isinstance(body,dict):return "unclassified, not an object"
    detail=body.get("detail")
    if isinstance(detail,str) and detail in KNOWN_DETAILS:return KNOWN_DETAILS[detail]
    texts=[body[f] for f in FIELDS if f in body]
    texts+=[x[f] for x in texts if isinstance(x,dict) for f in FIELDS if f in x]
    words=[w for x in texts if isinstance(x,str) for w in re.findall("[a-z]+",x[:300].lower()) if w in WORDS][:12]
    return f"unclassified, fields: {' '.join(f for f in FIELDS if f in body) or 'none known'}, words: {' '.join(words) or 'none known'}"
def endpoint(method,path):
    """The request without its query and volume ID, safe for a public log."""
    return f"{method} "+re.sub(r"/[0-9a-f-]{36}(?=/|$)","/{id}",path.split("?",1)[0])

def retry_transient(do,guard):
    """Retry only identical range GET/part PUT, never control-plane mutations."""
    for i in range(3):
        guard()
        try:return do()
        except (HTTPFailure,TransientTransport) as e:
            if isinstance(e,HTTPFailure) and e.status!=429 and not 500<=e.status<=599:raise
            if i==2:raise
            time.sleep(i+1)

def verify_tariff():
    # Public provider config; send neither the account key nor any user data.
    with API_OPENER.open(BASE+"/v1/shared-config",timeout=15) as r:
        data=r.read(1024*1024+1)
    require(len(data)<=1024*1024,"shared config oversized")
    rate=json.loads(data).get("volume_gb_hour_price_usd")
    require(type(rate) in (float,int) and Decimal(str(rate))==Decimal("0.000014"),"new-volume tariff not verified")
    require((Decimal(TOTAL+65536)/Decimal(10**9))*Decimal(str(rate))*168<=Decimal("0.08"),"storage cap")
    return rate

class Key:
    """One Lium credential with its single job. The secret never shows in repr."""
    def __init__(self,role,secret):
        require(role in ROLES and isinstance(secret,str) and bool(secret),"protected key missing")
        self.role=role;self.secret=secret
    def __repr__(self):return f"Key({self.role})"
# Every request this program may send, by role. No rent, no pod change, no
# payment, no keys. Listing files needs Read and account-wide pod visibility,
# an upload needs Rent or Manage on top of both.
ROLES={"upload":{"POST /volumes","POST /volumes/{id}/uploads"},
       "read":{"GET /volumes","GET /pods","GET /volumes/{id}/files"},
       "manage":{"DELETE /volumes/{id}"}}

def api(key,path,method="GET",body=None,until=None):
    """until: shared monotonic deadline of the caller, for reads only."""
    require(isinstance(key,Key),"credential role required")
    request=endpoint(method,path)
    require("{" not in path and request in ROLES[key.role],"request not allowed for this credential")
    require("?" not in path or request=="GET /volumes/{id}/files","unexpected query")
    if method=="GET":
        deadline=time.monotonic()+50 if until is None else min(until,time.monotonic()+50)
        return retry_transient(lambda:api_once(key,path,method,body,min(15,max(.1,deadline-time.monotonic()))),lambda:require(time.monotonic()<deadline,"read deadline"))
    require(until is None,"deadline is for reads only")
    return api_once(key,path,method,body)

def api_once(key,path,method,body,timeout=30):
    req=urllib.request.Request(BASE+path,method=method,headers={"X-API-Key":key.secret,"Content-Type":"application/json"},data=json.dumps(body).encode() if body is not None else None)
    try:
        with API_OPENER.open(req,timeout=timeout) as resp:
            raw=resp.read(2*1024*1024+1)
            require(len(raw)<=2*1024*1024,"API response oversized")
            return json.loads(raw) if raw else None
    except urllib.error.HTTPError as e:raise HTTPFailure(e.code,"volume API "+endpoint(method,path),known_detail(e)) from None
    except (urllib.error.URLError,TimeoutError,ConnectionError,http.client.IncompleteRead):
        if method=="GET":raise TransientTransport("volume API read transport error") from None
        raise RuntimeError("volume API mutation outcome unconfirmed") from None

def signed_request(url,data,method):
    require(https_url(url),"unsafe presign")
    headers={"Content-Length":str(len(data))}
    headers["Content-Type"]="application/xml" if method=="POST" else "application/octet-stream"
    try:
        with API_OPENER.open(urllib.request.Request(url,data=data,method=method,headers=headers),timeout=120) as r:
            require(200<=r.status<300,"object write refused")
            return r.headers.get("ETag"),r.read(65537)
    except urllib.error.HTTPError as e:raise HTTPFailure(e.code,"signed object request") from None
    except (urllib.error.URLError,TimeoutError,ConnectionError,http.client.IncompleteRead):raise TransientTransport("signed object transport error") from None
def put(url,b):
    etag,raw=signed_request(url,b,"PUT")
    require(len(raw)<=65536 and b"<Error" not in raw,"unexpected PUT body")
    return etag
def complete(url,body):
    _,raw=signed_request(url,body,"POST")
    require(len(raw)<=65536,"oversized completion response")
    try:tag=ET.fromstring(raw).tag.rsplit("}",1)[-1]
    except ET.ParseError:raise ValueError("unverified multipart completion") from None
    require(tag=="CompleteMultipartUploadResult","multipart completion refused")

class RangeReader:
    """One bounded HF range per upload part; no full shard on local disk."""
    def __init__(self,obj,part,deadline,plan=None):
        self.obj,self.part,self.deadline=obj,part,deadline
        self.plan=plan
        self.pos=0;self.offset=0;self.buf=b""
    def guard(self):
        require(time.monotonic()<self.deadline,"CPU upload deadline")
        if self.plan is not None:presign_guard(self.plan,self.deadline)
    def _fetch(self):retry_transient(self._fetch_once,self.guard)
    def _fetch_once(self):
        self.guard()
        start=self.pos;end=min(self.obj.size,start+self.part)-1
        require(end>=start and hf_url(self.obj.url),"invalid source range")
        q=urllib.request.Request(self.obj.url,headers={"Range":f"bytes={start}-{end}","Accept-Encoding":"identity"})
        out=bytearray()
        try:
            with HF_OPENER.open(q,timeout=90) as r:
                require(hf_url(r.geturl()) and r.status==206 and r.headers.get("Content-Range")==f"bytes {start}-{end}/{self.obj.size}","wrong HF range")
                require(r.headers.get("Content-Encoding","identity")=="identity","encoded range")
                while len(out)<end-start+1:
                    require(time.monotonic()<self.deadline,"CPU upload deadline")
                    b=r.read(min(CHUNK,end-start+1-len(out)))
                    if not b:raise TransientTransport("truncated range")
                    out.extend(b)
                require(r.read(1)==b"","oversized range")
        except urllib.error.HTTPError as e:raise HTTPFailure(e.code,"HF range") from None
        except (urllib.error.URLError,TimeoutError,ConnectionError,http.client.IncompleteRead):raise TransientTransport("HF range transport error") from None
        self.buf=bytes(out);self.offset=0
    def read(self,n):
        if self.pos==self.obj.size:return b""
        if self.offset==len(self.buf):self._fetch()
        amount=min(n,len(self.buf)-self.offset)
        b=self.buf[self.offset:self.offset+amount];self.offset+=amount;self.pos+=amount
        return b

def listing(key,vid,until=None):
    rows=api(key,"/volumes",until=until)
    require(isinstance(rows,list) and all(isinstance(x,dict) and isinstance(x.get("name"),str) and isinstance(x.get("id"),str) for x in rows),"invalid volume listing")
    return rows if vid is None else [x for x in rows if x["id"]==vid]
def write_receipt(data,path=None):
    path=RECEIPT if path is None else path
    t=path.with_suffix(".tmp");t.write_text(json.dumps(data,indent=2));t.replace(path)
def find_owned(key,rec,until=None):
    rows=[x for x in listing(key,None,until) if x["name"]==VOLUME_NAME]
    require(len(rows)<=1,"duplicate volume name; inspect account")
    if not rows:return None
    row=rows[0];vid=canonical_uuid(row["id"])
    require(row.get("description")==rec["description"],"volume description identity mismatch")
    if rec.get("volume_id") is not None:require(rec["volume_id"]==vid,"volume UUID mismatch")
    created=parse_time(row["created_at"])
    require(abs((created-parse_time(rec["requested_at"])).total_seconds())<=300,"volume creation time mismatch")
    return row
def poll_owned(key,rec):
    for i in range(6):
        row=find_owned(key,rec)
        if row is not None:return row
        if i<5:time.sleep(2)
    return None

def presign_guard(plan,deadline):
    require(time.monotonic()<deadline,"upload deadline")
    require(parse_time(plan["expires_at"])>now(),"expired upload URLs")

def bounded_put(plan,deadline,url,data):
    return retry_transient(lambda:put(url,data),lambda:presign_guard(plan,deadline))

def require_detached(key,row):
    require("pod" in row and row["pod"] is None,"volume attachment not verified absent")
    # Provider supports simultaneous mounts; the singular volume.pod field
    # is insufficient on its own. Account-visible complete pod list required.
    vid=canonical_uuid(row["id"])
    pods=api(key,"/pods")
    require(isinstance(pods,list),"account-wide pod attachment listing missing")
    for pod in pods:
        require(isinstance(pod,dict) and isinstance(pod.get("id"),str) and "volume" in pod,"incomplete pod attachment evidence")
        vol=pod["volume"]
        require(vol is None or isinstance(vol,dict) and isinstance(vol.get("id"),str),"invalid pod volume")
        if vol is not None:require(canonical_uuid(vol["id"])!=vid,"volume attached to another pod")

READY_S=60
class UploadStopped(RuntimeError):
    """Only our own fixed texts and counts, safe for a public log."""
PROBE=b"GPU Lab cache probe: the first small upload, no model data.\n"
def upload_small(key,vid,path,body,deadline):
    """One upload request and one presigned PUT, for files that fit one part."""
    plan=api(key,f"/volumes/{vid}/uploads","POST",{"path":path,"size_bytes":len(body)})
    require(isinstance(plan,dict) and plan.get("path")==path and plan.get("complete_url") is None and isinstance(plan.get("part_urls"),list) and len(plan["part_urls"])==1 and parse_time(plan.get("expires_at"))>now(),"invalid small file presign")
    bounded_put(plan,deadline,plan["part_urls"][0],body)

def wait_listed(read,rec,path,size):
    """Read-only wait until the uploaded probe is listed with its exact size.

    Runs 52963457725 and 53035080283 asked an empty new volume for its files
    first and got only 404, so no upload was ever tried. Now the listing is
    asked after the first upload. Only here a 404 or an empty list means "not
    yet", and only while the volume stays in the account listing. A missing
    route or a wrong size fails at once. One deadline covers everything.
    """
    started=time.monotonic();until=started+READY_S;rec["ready_polls"]=0
    while True:
        rec["ready_polls"]+=1
        try:
            d=api(read,f"/volumes/{rec['volume_id']}/files?"+urllib.parse.urlencode({"prefix":path.rsplit("/",1)[0]+"/","limit":1000}),until=until)
            require(isinstance(d,dict) and isinstance(d.get("files"),list) and not d.get("next_cursor"),"incomplete listing")
            require(time.monotonic()<until,"probe listed too late, no weights uploaded")
            # Both lists are required by the provider schema. Every weight has its
            # own folder, so a folder here would mean a path we could overwrite.
            if not isinstance(d.get("folders"),list):raise UploadStopped("listing without a folder list, no weights uploaded")
            if d["folders"]:raise UploadStopped(f"{len(d['folders'])} folders in a new volume, no weights uploaded")
            # Probe run 53123237118 got two entries for one upload. Only an empty
            # entry for the folder itself is accepted, anything else is described.
            rec["folder_entries"]=sum(cache.folder_entry(o,path) for o in d["files"])
            files=[o for o in d["files"] if not cache.folder_entry(o,path)]
            names=[o.get("name") if isinstance(o,dict) else None for o in files]
            if names==[path]:
                if type(files[0].get("size")) is not int or files[0]["size"]!=size:raise UploadStopped("probe listed with another size, no weights uploaded")
                return
            # The volume is new and only ours: any other file is not "not yet".
            if names:raise UploadStopped(f"{len(names)} files listed instead of the probe: {cache.describe_entries(files,path)}; no weights uploaded")
            if time.monotonic()+3>=until:raise UploadStopped("probe not listed in time, no weights uploaded")
        except HTTPFailure as e:
            if e.status!=404 or e.reason=="route_missing" or time.monotonic()+3>=until:raise
        finally:rec["ready_wait_s"]=round(time.monotonic()-started,1);write_receipt(rec)
        require(find_owned(read,rec,until) is not None,"created volume left the listing")
        time.sleep(3)

def check_file(key,vid,path,size,absent=False):
    prefix=path.rsplit("/",1)[0]+"/"
    for attempt in range(1 if absent else 3):
        d=api(key,f"/volumes/{vid}/files?"+urllib.parse.urlencode({"prefix":prefix,"limit":1000}))
        require(isinstance(d,dict) and isinstance(d.get("files"),list) and not d.get("next_cursor"),"incomplete listing")
        matches=[o for o in d["files"] if isinstance(o,dict) and o.get("name")==path]
        if (not matches if absent else len(matches)==1 and type(matches[0].get("size")) is int and matches[0]["size"]==size):return
        if not absent and attempt<2:time.sleep(2)
    raise ValueError("unexpected object size/presence")
class ManualDeletion(RuntimeError):
    """Only our own fixed texts, safe for a public log."""

def delete_owned(read,manage,rec,expired=False):
    """One DELETE of the volume the receipt names, after an account-wide check."""
    if not rec.get("volume_id"):raise ManualDeletion("receipt has no volume ID, nothing deleted")
    canonical_uuid(rec["volume_id"])
    if not valid_time(rec.get("created_at")):raise ManualDeletion("receipt has no valid creation time, nothing deleted")
    row=poll_owned(read,rec)
    if row is None:return "unconfirmed"
    if row["created_at"]!=rec["created_at"]:raise ManualDeletion("creation time differs from the receipt, nothing deleted")
    if expired:require(now()>=parse_time(row["created_at"])+dt.timedelta(days=7),"not expired")
    require_detached(read,row)
    vid=canonical_uuid(row["id"])
    try:api(manage,f"/volumes/{vid}","DELETE")
    except HTTPFailure as e:
        if e.status<500:raise
        # Outcome unknown: never a second DELETE, the listing decides.
    except RuntimeError:pass
    consecutive=0
    for _ in range(6):
        consecutive=consecutive+1 if not listing(read,vid) else 0
        if consecutive>=2:return "verified_absent"
        time.sleep(2)
    raise ManualDeletion("volume is still listed after one DELETE")

def scoped_pins():
    pins=json.loads(PINS.read_text());rows=read_plan(pins);m=manifest(rows)
    require(m["model_repo"]==MODEL and m["model_revision"]==REV and m["total_bytes"]==TOTAL,"only exact approved Qwen4 weights")
    return rows,m

@contextlib.contextmanager
def recording(rec):
    """Whatever goes wrong, the receipt says where; cleanup then needs only it."""
    try:yield
    except BaseException as e:
        rec["failed_in"]=rec["state"];rec["state"]="failed";rec["error"]=safe_error(e);write_receipt(rec);raise

def new_volume(upload,read,run,extra=None,weights=True):
    """Create one empty volume; returns its receipt, the objects and the manifest."""
    # "checking" is the proof that no create request was sent: it changes to
    # "requesting" on disk before the POST.
    write_receipt({"name":VOLUME_NAME,"description":description(run),"source_run":run,"state":"checking"})
    rows,m=scoped_pins()
    # Everything that will be stored is known, and capped, before creation.
    body=json.dumps(m,sort_keys=True,separators=(",",":")).encode()
    require(len(body)+len(PROBE)<=65536,"manifest and probe over the size cap")
    rate=verify_tariff()
    require(not any(x["name"]==VOLUME_NAME for x in listing(read,None)),"cache name already exists, no creation")
    require(isinstance(api(read,"/pods"),list),"account-wide pod listing unavailable, no creation")
    rec={"name":VOLUME_NAME,"description":description(run),
         "requested_at":now().isoformat(),"source_run":run,"max_bytes":TOTAL+65536 if weights else len(PROBE),"max_cost_usd":.08 if weights else .01,"new_volume_gb_hour_price_usd":rate,"tariff_basis":"new volume per official docs and public shared-config; response has no backend field","state":"requesting"}|(extra or {})
    write_receipt(rec)
    # One create POST only. The separate cleanup job removes an incomplete upload.
    with recording(rec):
        result=api(upload,"/volumes","POST",{"name":VOLUME_NAME,"description":rec["description"]})
        require(isinstance(result,dict) and result.get("name")==VOLUME_NAME and result.get("description")==rec["description"],"invalid create receipt")
        rec["volume_id"]=canonical_uuid(result["id"])
        if valid_time(result.get("created_at")):rec["created_at"]=result["created_at"]
        write_receipt(rec);row=poll_owned(read,rec);require(row is not None,"created volume not listed")
        rec["created_at"]=row["created_at"];write_receipt(rec)
        require_detached(read,row);require(verify_tariff()==rate,"tariff changed before upload");rec["expires_at"]=(parse_time(row["created_at"])+dt.timedelta(days=7)).isoformat();rec["state"]="uploading";rec["objects"]=[];write_receipt(rec)
    return rec,rows,body

def stage(upload,read,run,weights=True):
    """Create one volume and fill it; weights=False stops after the probe file."""
    rec,rows,body=new_volume(upload,read,run,weights=weights)
    with recording(rec):
        deadline=time.monotonic()+45*60;vid=rec["volume_id"]
        # A few bytes first, next to the weights: 33 GB start only after the
        # whole path works. It stays on the volume, outside the manifest.
        probe=f"models/{MODEL}/{REV}/upload-probe.txt";rec["probe"]={"path":probe,"bytes":len(PROBE),"step":"upload"};write_receipt(rec)
        upload_small(upload,vid,probe,PROBE,deadline);rec["probe"]["step"]="listing";write_receipt(rec)
        wait_listed(read,rec,probe,len(PROBE));rec["probe"]["step"]="listed";write_receipt(rec)
        # The wait can take a minute: same volume and still nobody else's?
        row=find_owned(read,rec)
        if row is None or row["created_at"]!=rec["created_at"]:raise UploadStopped("volume changed during the probe, no weights uploaded")
        require_detached(read,row)
        if not weights:
            # Never "ready": no consumer takes it, and the cleanup job deletes it.
            rec["stored_bytes"]=len(PROBE);rec["state"]="probed";write_receipt(rec);return rec
        for o in rows:
            require(time.monotonic()<deadline,"upload deadline")
            # No "absent" question here: every weight has its own folder, and an
            # unknown folder may answer 404. The probe listing showed no other
            # file and no folder, and each path is uploaded once.
            plan=api(upload,f"/volumes/{vid}/uploads","POST",{"path":o.path,"size_bytes":o.size})
            part,_,_=upload_plan(o,plan)
            t=time.monotonic();receipt=verified_upload(o,RangeReader(o,part,deadline,plan),plan,put=lambda url,data:bounded_put(plan,deadline,url,data),complete=lambda url,data:(presign_guard(plan,deadline),complete(url,data)),deadline=deadline)
            receipt["seconds"]=time.monotonic()-t;check_file(read,vid,o.path,o.size);rec["objects"].append(receipt);write_receipt(rec)
            print(f"Verified {o.name}: {o.size} bytes",flush=True)
        path=f"models/{MODEL}/{REV}/manifest.json"
        require(time.monotonic()<deadline,"upload deadline")
        check_file(read,vid,path,len(body),absent=True)
        upload_small(upload,vid,path,body,deadline);check_file(read,vid,path,len(body))
        rec["manifest_path"]=path;rec["manifest_sha256"]=hashlib.sha256(body).hexdigest();rec["total_bytes"]=TOTAL+len(body);rec["stored_bytes"]=TOTAL+len(body)+len(PROBE);rec["state"]="ready";write_receipt(rec)
        return rec

def create_for_pod(upload,read,run):
    """An empty volume that a rented pod will fill instead of the upload API."""
    return new_volume(upload,read,run,{"fill":"pod","max_total_usd":.28})[0]

def seal(read,run):
    """After the fill pod is gone: turn its verified report into a ready receipt."""
    rec=load_receipt(run);require(rec is not None and rec.get("state")=="uploading" and rec.get("fill")=="pod","no volume of this fill")
    with recording(rec):
        try:pod=json.loads((FILLED/"controller.json").read_text())
        except (OSError,ValueError):raise UploadStopped("no controller receipt of the fill pod") from None
        if not (isinstance(pod,dict) and pod.get("workload")=="cachefill" and pod.get("pod_name")==f"cache-fill-{run}" and pod.get("state")=="finished" and pod.get("cleanup")=="verified_absent"):raise UploadStopped("fill pod not finished or not removed")
        spec=importlib.util.spec_from_file_location("cache_fill",Path(__file__).parent/"fill.py");fill=importlib.util.module_from_spec(spec);spec.loader.exec_module(fill)
        report=fill.validate(FILLED,cache,json.loads(PINS.read_text()))
        row=poll_owned(read,rec)
        if row is None or row["created_at"]!=rec["created_at"]:raise UploadStopped("volume changed during the fill")
        require_detached(read,row)
        # The pod wrote and hashed the bytes, Lium's listing is the independent
        # witness. Without it, a 404 included, the volume never becomes ready.
        for path,size in ({o["path"]:o["bytes"] for o in report["objects"]}|{report["manifest_path"]:report["total_bytes"]-sum(o["bytes"] for o in report["objects"])}).items():check_file(read,rec["volume_id"],path,size)
        require(report["total_bytes"]<=rec["max_bytes"],"more bytes than the cap")
        rec|={"filled_by":"pod","objects":report["objects"],"manifest_path":report["manifest_path"],"manifest_sha256":report["manifest_sha256"],"total_bytes":report["total_bytes"],"stored_bytes":report["total_bytes"],"state":"ready"}
        write_receipt(rec)
    return rec

def safe_error(e):
    # These are built from our own words; other messages stay private.
    return str(e) if isinstance(e,(HTTPFailure,ManualDeletion,UploadStopped)) else type(e).__name__

def description(run):return f"GPU Lab Qwen4 cache pilot run {run} expires after 7 days"
def load_receipt(run):
    if not RECEIPT.is_file():return None
    try:rec=json.loads(RECEIPT.read_text())
    except ValueError:raise ManualDeletion("staging receipt unreadable, nothing deleted") from None
    if not (isinstance(rec,dict) and rec.get("source_run")==run and rec.get("name")==VOLUME_NAME and rec.get("description")==description(run)):raise ManualDeletion("staging receipt belongs to something else, nothing deleted")
    return rec

def recorded(result,work):
    """Leave a cleanup receipt whatever happens, and say who must act."""
    try:
        result["cleanup"]=work()
        if result["cleanup"]=="unconfirmed":raise ManualDeletion("volume not listed, creation or deletion unconfirmed")
    except BaseException as e:
        result["cleanup"]="unconfirmed";result["cleanup_error"]=safe_error(e)
        print(f"Volume {VOLUME_NAME} may still exist and cost money: the owner must check the Lium dashboard",file=sys.stderr)
        raise
    finally:write_receipt(result,CLEANUP_RECEIPT)
    return result

def cleanup_failed(read,manage,run):
    def work():
        rec=load_receipt(run)
        # A lost receipt or an empty listing cannot rule out a created volume.
        if rec is None:raise ManualDeletion("no staging receipt arrived, a volume may exist")
        if rec.get("state")=="checking":return "nothing_created"
        # A probe volume always goes. Even a "ready" volume of a failed run goes: consumers accept only a
        # successful run, so it would cost money and never be used.
        result["volume_id"]=rec.get("volume_id")
        return delete_owned(read,manage,rec)
    result={"source_run":run}
    return recorded(result,work)

def purge(read,manage,vid,source_run):
    """Delete the expired volume of a successful staging run, by its receipt."""
    require(re.fullmatch(r"[0-9]+",source_run) is not None,"invalid source run")
    def work():
        rec=load_receipt(source_run)
        if rec is None or rec.get("state")!="ready" or rec.get("volume_id")!=vid:raise ManualDeletion("no ready staging receipt for this volume, nothing deleted")
        for i in range(3):
            if listing(read,vid):break
            if i<2:time.sleep(2)
        else:return "absent_after_repeated_listings"
        return delete_owned(read,manage,rec,expired=True)
    return recorded({"source_run":source_run,"volume_id":vid},work)

# Which secrets each action gets. Any other Lium secret in the environment is
# refused, so a wrong workflow cannot quietly widen a job. Upload has
# its own key with Read and Manage: Lium support confirmed on 2027-01-01 that a
# file request needs Read and account-wide pod visibility, which explains the
# 404 of four runs. Deletion keeps the Manage key without Read. The fill
# creates its volume with the rental key it has anyway, so that the job with a
# rented pod never holds the key that can delete.
RENTAL_KEY="LIUM_API_KEY";READ_KEY="LIUM_CACHE_ACCOUNT_READ_KEY";MANAGE_KEY="LIUM_CACHE_MANAGE_KEY"
UPLOAD_KEY="LIUM_CACHE_UPLOAD_READ_MANAGE_KEY"
SECRETS=(RENTAL_KEY,READ_KEY,MANAGE_KEY,UPLOAD_KEY)
NEEDS={"stage":(("upload",UPLOAD_KEY),("read",READ_KEY)),"probe":(("upload",UPLOAD_KEY),("read",READ_KEY)),
       "create":(("upload",RENTAL_KEY),("read",READ_KEY)),"seal":(("read",READ_KEY),),
       "cleanup-failed":(("read",READ_KEY),("manage",MANAGE_KEY)),"purge":(("read",READ_KEY),("manage",MANAGE_KEY))}
def checked_context(action,vid=None,source_run=None):
    env=os.environ
    require(env.get("GITHUB_REPOSITORY")=="ILayZ/gpu-lab" and env.get("GITHUB_REF")=="refs/heads/main" and env.get("GITHUB_WORKFLOW_REF")=="ILayZ/gpu-lab/.github/workflows/model-cache-stage.yml@refs/heads/main","protected main workflow only")
    require(env.get("GITHUB_EVENT_NAME")=="workflow_dispatch" and env.get("GITHUB_ACTOR")=="ILayZ" and env.get("GITHUB_TRIGGERING_ACTOR")=="ILayZ" and env.get("GITHUB_RUN_ATTEMPT")=="1","first owner dispatch only")
    filling=f"fill Qwen4 cache {env.get('FILL_GPU')} {env.get('FILL_TIER')} 1h max $0.20 volume 7d max $0.08 total max $0.28"
    expected={"stage":(CONFIRM_STAGE,),"probe":(CONFIRM_PROBE,),"create":(filling,),"seal":(filling,),
              "cleanup-failed":(filling,) if env.get("FILL_GPU") else (CONFIRM_STAGE,CONFIRM_PROBE)}.get(action,(f"delete Qwen4 cache {vid} source run {source_run}",))
    require(env.get("CONFIRM") in expected,"explicit confirmation required")
    run=env.get("GITHUB_RUN_ID","");require(re.fullmatch(r"[0-9]+",run) is not None,"invalid run")
    require(not any(env.get(name) for name in set(SECRETS)-{name for _,name in NEEDS[action]}),"unexpected credential for this action")
    keys=[Key(role,env.get(name)) for role,name in NEEDS[action]]
    require(len({k.secret for k in keys})==len(keys),"credentials must be separate")
    return *keys,run
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=tuple(NEEDS));p.add_argument("--volume-id");p.add_argument("--source-run");a=p.parse_args()
    try:
        vid=canonical_uuid(a.volume_id) if a.action=="purge" else None
        *keys,run=checked_context(a.action,vid,a.source_run)
        if a.action=="create":print(f"Empty volume created: {create_for_pod(*keys,run)['volume_id']}")
        elif a.action in ("stage","seal"):r=(stage if a.action=="stage" else seal)(*keys,run);print(f"Cache ready: {r['volume_id']}, {r['total_bytes']} bytes, expires {r['expires_at']}")
        elif a.action=="probe":r=stage(*keys,run,weights=False);print(f"Probe of {r['stored_bytes']} bytes uploaded and listed; the cleanup job deletes the volume")
        elif a.action=="cleanup-failed":print(cleanup_failed(*keys,run)["cleanup"])
        else:print(purge(*keys,vid,a.source_run)["cleanup"])
    except Exception as e:
        # Never print presigned URLs/keys or remote error body.
        print("Cache job failed:",type(e).__name__,str(e) if isinstance(e,(HTTPFailure,ManualDeletion,UploadStopped)) else "check bounded receipt",file=sys.stderr)
        sys.exit(1)
