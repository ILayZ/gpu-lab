"""Lium adapter for Phase C rehearsal; transport explicitly injected.

No credentials loaded, no CLI or workflow calls. Uses vetted Madrona API
response helpers and preserves one named rent semantics.
"""
from datetime import timedelta
from decimal import Decimal
import re
import uuid
from experiments.madrona.lium_job import (
    canonical_uuid, observed_executor, exactly_one_gpu, parse_ssh, utc,
    LiumAPIError, finite_number,
)
from experiments.gpulab.model import Offer, micros, USD


class Rejected(RuntimeError):
    """Known rejection with authoritative absence (safe to release reserve)."""


class Ambiguous(RuntimeError):
    def __init__(self, pod=None):
        self.pod = canonical_uuid(pod)
        super().__init__("provider outcome unknown")


def cuda_at_least(value, floor):
    if not isinstance(value,str) or not re.fullmatch(r"\d+\.\d+",value):
        return False
    return tuple(map(int,value.split(".")))>=tuple(map(int,floor.split(".")))


def valid_listing(rows):
    if not isinstance(rows,list) or not all(isinstance(r,dict) and canonical_uuid(r.get("id")) and isinstance(r.get("pod_name"),str) for r in rows):
        raise Ambiguous()
    return rows


class Lium:
    """Transport(path, method, body, idem) performs a bounded request.

    Future protected adapter must be authenticated, no redirects and no
    secret/error-body logging, equivalent to existing Madrona api().
    """
    def __init__(self,transport,verify_image):
        self.transport=transport
        self.verify_image=verify_image

    def request(self,path,method="GET",body=None,idem=None):
        return self.transport(path,method,body,idem)

    def list(self):
        return valid_listing(self.request("/pods"))

    def get(self,pod):
        if not canonical_uuid(pod):
            raise ValueError("invalid pod")
        return self.request(f"/pods/{pod}")

    def own_rows(self,name):
        return [r for r in self.list() if r["pod_name"]==name]

    def quote(self, exp, name, pubkey):
        templates=self.request("/templates")
        if not isinstance(templates,list):
            raise Rejected("template response invalid")
        selected=[x for x in templates if isinstance(x,dict) and x.get("id")==exp.template_id]
        if len(selected)!=1 or selected[0].get("docker_image")!=exp.image or selected[0].get("docker_image_tag")!=exp.tag:
            raise Rejected("template mismatch")
        if self.verify_image(exp.image,exp.tag,exp.digest) is not True:
            raise Rejected("image digest not independently verified")
        if self.own_rows(name):
            raise Ambiguous()
        feed=self.request("/public/v1/nodes")
        if not isinstance(feed,dict) or not isinstance(feed.get("nodes"),list) or feed.get("count")!=len(feed["nodes"]):
            raise Rejected("inventory invalid")
        candidates={}
        seen=set()
        for row in feed["nodes"]:
            if not isinstance(row,dict):
                raise Rejected("inventory invalid")
            node=canonical_uuid(row.get("id"))
            if not node:
                continue
            if node in seen:
                raise Rejected("duplicate inventory node")
            seen.add(node)
            tier=row.get("tier")
            if (tier not in ("secure","spot") or row.get("gpu_model")!=exp.gpu or row.get("gpu_memory_gb")!=exp.vram_gb or row.get("available_now") is not True or
                type(row.get("min_rentable_gpu_count")) is not int or row["min_rentable_gpu_count"]!=1 or
                not all(finite_number(row.get(k)) and row[k]>=v for k,v in (("available_gpu_count",1),("disk_free_gb",exp.disk_gb),("ram_gb",exp.ram_gb))) or
                not cuda_at_least(row.get("cuda_driver"),exp.cuda_min) or
                any(finite_number(row.get(k)) and row[k]<100 for k in ("network_download_mbps","network_upload_mbps"))):
                continue
            try:
                price=micros(row.get("price_per_gpu_hour"))
            except (ValueError,TypeError,ArithmeticError):
                continue
            if 10_000<=price<=exp.max_hourly_micros:
                candidates[node]=row
        if not candidates:
            raise Rejected("no eligible catalogue offer")
        # This native endpoint MUST remain dry_run true; no paid retry.
        payload={"dry_run":True,"pod_name":name,"user_public_key":pubkey,
                 "gpu_type":exp.gpu,"gpu_count":1,"min_vram_gb":exp.vram_gb,
                 "min_ram_gb":exp.ram_gb,"min_disk_gb":exp.disk_gb,
                 "min_download_mbps":100,"max_price_per_gpu_hour":float(Decimal(exp.max_hourly_micros)/USD),
                 "termination_hours":1,"enable_backups":False,"move_on_failed_start":False}
        try:
            response=self.request("/executors/rent-by-spec","POST",payload)
        except LiumAPIError as e:
            if e.unexpected_response:
                raise Ambiguous(e.unexpected_ids[0] if e.unexpected_ids else None) from None
            if (e.status,e.code) in {(409,"no_executor_matches_spec"),(422,"validation_error")} and not self.own_rows(name):
                raise Rejected("provider refused quote") from None
            raise Ambiguous() from None
        if not isinstance(response,dict) or response.get("success") is not True or response.get("dry_run") is not True or response.get("pod_id") is not None:
            raise Ambiguous(response.get("pod_id") if isinstance(response,dict) else None)
        remaining=self.own_rows(name)
        if remaining:
            raise Ambiguous(remaining[0]["id"] if len(remaining)==1 else None)
        selected=response.get("selected_executor"); alternatives=response.get("alternatives_considered")
        if not isinstance(selected,dict) or not isinstance(alternatives,list):
            raise Ambiguous()
        quotes={}
        for row in [{"id":selected.get("id"),"price_per_hour":response.get("price_per_hour")},*alternatives]:
            if not isinstance(row,dict) or not canonical_uuid(row.get("id")):
                raise Ambiguous()
            try:
                price=micros(row.get("price_per_hour"))
            except (ValueError,TypeError,ArithmeticError):
                raise Ambiguous() from None
            node=canonical_uuid(row["id"])
            if node in quotes and quotes[node]!=price:
                raise Ambiguous()
            quotes[node]=price
        offers=[]
        for node,row in candidates.items():
            price=quotes.get(node)
            if price is not None and 10_000<=price<=exp.max_hourly_micros:
                offers.append(Offer(node,row["tier"],price,exp.gpu,exp.vram_gb,int(row["ram_gb"]),int(row["disk_free_gb"]),row["cuda_driver"]))
        if not offers:
            raise Rejected("no provider-confirmed exact offer")
        return min(offers,key=lambda x:(x.hourly_micros,x.tier!="secure",-x.disk_gb,x.node))

    def rent(self,exp,offer,name,pubkey,request_id):
        # Server allows up to +$0.01; expected rate clamps at cap - $0.01.
        if not canonical_uuid(offer.node) or not 10_000<=offer.hourly_micros<=exp.max_hourly_micros or not canonical_uuid(request_id):
            raise ValueError("invalid named rental")
        expected=min(offer.hourly_micros,exp.max_hourly_micros-10_000)
        payload={"pod_name":name,"user_public_key":pubkey,"template_id":exp.template_id,
                 "gpu_count":1,"termination_hours":1,"enable_jupyter":False,"enable_backups":False,
                 "initial_port_count":0,"move_on_failed_start":False,"rent_as_spot":False,
                 "skip_add_agent_ssh_key":True,"expected_price_per_gpu_hour":float(Decimal(expected)/USD),"reserved":False}
        try:
            response=self.request(f"/executors/{offer.node}/rent","POST",payload,request_id)
        except LiumAPIError as e:
            if e.definitely_rejected_rent() and not self.own_rows(name):
                raise Rejected("named rent definitively rejected") from None
            raise Ambiguous() from None
        if not isinstance(response,dict) or response.get("success") is not True or not canonical_uuid(response.get("pod_id")):
            raise Ambiguous(response.get("pod_id") if isinstance(response,dict) else None)
        return canonical_uuid(response["pod_id"])

    def schedule(self,pod,end):
        self.request(f"/pods/{pod}/schedule-removal","POST",{"removal_scheduled_at":end.isoformat()})

    def ready(self,exp,offer,pod,name,end):
        """One bounded status check; caller owns boot polling/time limit."""
        row=self.get(pod)
        if not isinstance(row,dict):
            raise Ambiguous()
        top,nested,invalid=observed_executor(row)
        if canonical_uuid(row.get("id"))!=pod or invalid or (top or nested)!=offer.node or row.get("pod_name")!=name:
            raise Ambiguous()
        template=row.get("template")
        if template is not None and (not isinstance(template,dict) or (template.get("source_template_id") or template.get("id")) != exp.template_id):
            raise Ambiguous()
        if row.get("rental_tier") not in (None,"",offer.tier):
            raise Ambiguous()
        deadline=row.get("removal_scheduled_at")
        if not deadline or utc(deadline)>end+timedelta(seconds=5):
            raise Ambiguous()
        boot=row.get("status") in {"PENDING","STARTING","PROVISIONING","CREATING","DEPLOYING"}
        # Price limits apply during boot as well as RUNNING. Only a
        # genuinely missing current boot price is permitted.
        current=row.get("price")
        if not (boot and current is None):
            if type(current) not in (int,float) or not 0<micros(current)<=exp.max_hourly_micros:
                raise Ambiguous()
        for value,when in (("pending_price","price_change_effective_at"),("intro_normal_price","intro_ends_at")):
            rate=row.get(value)
            if rate is not None:
                if type(rate) not in (int,float) or (micros(rate)>exp.max_hourly_micros and (not row.get(when) or utc(row[when])<=end)):
                    raise Ambiguous()
        if boot:
            count=row.get("gpu_count")
            if count not in (None,"") and not exactly_one_gpu(count):
                raise Ambiguous()
            return None
        if row.get("status")!="RUNNING" or not exactly_one_gpu(row.get("gpu_count")):
            raise Ambiguous()
        return parse_ssh(row["ssh_connect_cmd"])

    def delete(self,pod,expected_name):
        from experiments.gpulab.cleanup import NAME
        import urllib.parse
        if not canonical_uuid(pod) or not NAME.fullmatch(expected_name):
            raise ValueError("invalid cleanup identity")
        # Provider atomic expected_name guard; transport HTTP faults raise.
        response=self.request(f"/pods/{pod}?expected_name={urllib.parse.quote(expected_name,safe='')}","DELETE")
        return isinstance(response,dict) and response.get("success",True) is True

    def billing(self,pod):
        record=self.request(f"/pods/{pod}/record")
        if not isinstance(record,dict) or canonical_uuid(record.get("pod_id"))!=pod or record.get("removed") is not True:
            return None
        return record
