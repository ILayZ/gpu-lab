"""Manifest and durable UTC budget/lease model. No live entrypoint."""
from dataclasses import dataclass, asdict
from datetime import datetime, timedelta, timezone
from decimal import Decimal, ROUND_CEILING
import hashlib
import json
from pathlib import Path
import re
import sqlite3

USD = 1_000_000
DAILY_CAP = USD
ACTIVE = {"planned", "requested", "active", "closing", "unknown"}
STATES = {
    "planned":{"requested","rejected"},
    "requested":{"requested","active","unknown","rejected"},
    "active":{"active","closing","unknown"},
    "closing":{"closing","closed","unknown"},
    "unknown":{"closing","unknown"},
    "closed":set(), "rejected":set(),
}


def micros(value):
    """Round up, not down; reject nonfinite/negative and bool."""
    if type(value) not in (int,float,str,Decimal):
        raise ValueError("invalid dollar amount")
    d = Decimal(str(value))
    if not d.is_finite() or d < 0:
        raise ValueError("invalid dollar amount")
    return int((d*USD).to_integral_value(rounding=ROUND_CEILING))


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def utc_time(value):
    if not isinstance(value, datetime) or value.tzinfo is None:
        raise ValueError("aware UTC time required")
    return value.astimezone(timezone.utc)


@dataclass(frozen=True)
class Experiment:
    name: str
    template_id: str
    image: str
    tag: str
    digest: str
    gpu: str
    vram_gb: int
    ram_gb: int
    disk_gb: int
    cuda_min: str
    max_hourly_micros: int
    minutes: int
    entrypoint: str
    args: tuple
    files: tuple
    reports: tuple

    @classmethod
    def load(cls, path):
        data=json.loads(Path(path).read_text())
        for field in ("args","files","reports"):
            data[field]=tuple(data[field])
        obj=cls(**data)
        obj.validate()
        return obj

    def validate(self):
        from experiments.madrona.lium_job import canonical_uuid
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,40}",self.name) or not canonical_uuid(self.template_id):
            raise ValueError("experiment identity")
        if not re.fullmatch(r"[a-z0-9.-]+/[a-z0-9.-]+",self.image) or not re.fullmatch(r"[A-Za-z0-9_.-]+",self.tag) or not re.fullmatch(r"sha256:[a-f0-9]{64}",self.digest):
            raise ValueError("image pin")
        if not re.fullmatch(r"[A-Za-z0-9 -]{1,40}",self.gpu) or not re.fullmatch(r"\d+\.\d+",self.cuda_min):
            raise ValueError("GPU requirements")
        if not all(type(v) is int and v>0 for v in (self.vram_gb,self.ram_gb,self.disk_gb,self.max_hourly_micros,self.minutes)) or self.minutes>60 or self.max_hourly_micros>DAILY_CAP:
            raise ValueError("budget/resources")
        allowed=lambda p: isinstance(p,str) and re.fullmatch(r"[a-zA-Z0-9_.-]+", p) and p not in (".","..")
        if not allowed(self.entrypoint) or self.entrypoint not in self.files or not self.reports or not all(allowed(p) for p in (*self.files,*self.reports,*self.args)):
            raise ValueError("unsafe manifest paths")
        if len(set(self.files))!=len(self.files) or len(set(self.reports))!=len(self.reports):
            raise ValueError("duplicate manifest paths")

    @property
    def maximum(self):
        return self.max_hourly_micros  # Lium hard TTL is a full hour even for shorter experiments

    @property
    def sha(self):
        return hashlib.sha256(canonical(asdict(self))).hexdigest()


@dataclass(frozen=True)
class Offer:
    node: str
    tier: str
    hourly_micros: int
    gpu: str
    vram_gb: int
    ram_gb: int
    disk_gb: int
    cuda: str


class Ledger:
    """SQLite rehearsal: transactions serialize reserve and state changes.

    Production must use a shared durable transactional store and one
    protected writer, not a fresh database per runner. Unknown/active
    allocations remain reserved across UTC day boundaries until proven closed.
    """
    def __init__(self,path):
        self.db=sqlite3.connect(path,timeout=5,isolation_level=None)
        self.db.execute("""CREATE TABLE IF NOT EXISTS leases(
            run INTEGER PRIMARY KEY, opened TEXT NOT NULL, ended TEXT,
            state TEXT NOT NULL, maximum INTEGER NOT NULL, charged INTEGER,
            receipt BLOB NOT NULL)""")

    def get(self,run):
        row=self.db.execute("SELECT receipt FROM leases WHERE run=?",(run,)).fetchone()
        return json.loads(row[0]) if row else None

    def _used(self,now):
        day=utc_time(now).date().isoformat()
        # Entire final spend is conservatively counted on every UTC day
        # spanned by the lease; unresolved leases reserve full cap each day.
        return sum((charged if charged is not None else maximum) for opened,ended,maximum,charged,state in
            self.db.execute("SELECT opened,ended,maximum,charged,state FROM leases")
            if opened[:10]<=day and (ended is None or ended[:10]>=day) and state!="rejected")

    def used(self,now):
        return self._used(now)

    def reserve(self,run,now,exp,sha,name,authorization):
        exp.validate()
        now=utc_time(now)
        if authorization is not True:
            raise PermissionError("specific owner approval required")
        if type(run) is not int or run<=0 or not re.fullmatch(r"[a-f0-9]{40}",sha):
            raise ValueError("invalid run provenance")
        receipt={"schema":1,"run":run,"experiment":exp.name,"manifest_sha256":exp.sha,
                 "head_sha":sha,"name":name,"maximum_micros":exp.maximum,
                 "opened":now.isoformat(),"state":"planned"}
        self.db.execute("BEGIN IMMEDIATE")
        try:
            if self._used(now)+exp.maximum>DAILY_CAP:
                raise RuntimeError("UTC daily GPU Lab cap exceeded")
            self.db.execute("INSERT INTO leases VALUES(?,?,?,?,?,?,?)",
                (run,now.isoformat(),None,"planned",exp.maximum,None,canonical(receipt)))
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        return receipt

    def update(self,run,state,*,now=None,charged=None,**fields):
        self.db.execute("BEGIN IMMEDIATE")
        try:
            receipt=self.get(run)
            if not receipt or state not in STATES[receipt["state"]]:
                raise RuntimeError("invalid lease transition")
            if set(fields)&{"schema","run","experiment","manifest_sha256","head_sha","name","maximum_micros","opened","state","charged_micros","ended"}:
                raise ValueError("immutable receipt field")
            receipt.update(fields,state=state)
            ended=None
            if state in ("closed","rejected"):
                ended=utc_time(now).isoformat()
                if ended<receipt["opened"]:
                    raise ValueError("closure before open")
                if state=="rejected":
                    if charged!=0:
                        raise ValueError("rejected must have proven zero charge")
                elif type(charged) is not int or charged<0:
                    raise ValueError("closed requires final authoritative charge")
                receipt.update(ended=ended,charged_micros=charged)
            elif charged is not None:
                raise ValueError("charge only final")
            self.db.execute("UPDATE leases SET ended=?,state=?,charged=?,receipt=? WHERE run=?",
                (ended,state,charged,canonical(receipt),run))
            self.db.execute("COMMIT")
        except BaseException:
            self.db.execute("ROLLBACK")
            raise
        return receipt
