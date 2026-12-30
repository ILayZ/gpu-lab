"""Strict ALoMa diagnostic receipt validator, stdlib-only."""
import json
import math
import statistics
from pathlib import Path
import sys

PAIRS={"affine-0","viewpoint-0","illumination-0","occlusion-0"}
PINS={"loma_B.pt":"3a38824391e22b33bb3e10377c7736243fd8a2fbf1561446e7e133e497c35758",
      "affine_loma_B.pth":"ebdc34a2eaeb9514d254b25e491724411d9afb1fb9f5a22e2e2bac7cef97a2c2"}


def finite(v,lower=0,upper=math.inf):
    return type(v) in (int,float) and math.isfinite(v) and lower<=v<=upper


def count(v,upper=512):
    return type(v) is int and 0<=v<=upper


def validate(data,device):
    if not __debug__:raise RuntimeError("validation requires normal Python mode")
    r=json.loads(data)
    expected={"schema":1,"scope":"synthetic-planar-diagnostic-not-paper-reproduction",
              "device":device,"size":224,"keypoints":512,"pairs":4,"repeats":3,
              "thresholds_canonical_px":[1.,3.,5.,10.],"upstream_sha":"ecc947d44ddc9d50387e887bbedc743d65ffac00",
              "checkpoint_sha256":PINS,"seed":20261230,"cpu_threads":4,"quality_repeat":0}
    assert device in ("cpu","cuda")
    assert all(r.get(k)==v for k,v in expected.items()),"report provenance/config"
    suffix="+cu128" if device=="cuda" else "+cpu"
    assert r.get("torch")=="2.11.0"+suffix and r.get("torchvision")=="0.26.0"+suffix
    assert finite(r.get("peak_process_rss_kib"),1)
    if device=="cuda":assert r.get("gpu")=="NVIDIA GeForce RTX 4090"
    assert set(r["methods"])=={"sift","loma","aloma"}
    for kind,m in r["methods"].items():
        rows=m["pairs"]
        assert len(rows)==4 and {x["pair"] for x in rows}==PAIRS
        assert finite(m["mAA_discrete_macro"],0,1) and finite(m["coverage_macro"],0,1) and finite(m["inlier_coverage_macro"],0,1)
        for label in ("end_to_end_ms","matching_only_ms"):
            v=m[label]
            assert v["n"]==12 and finite(v["p50"],1e-9) and finite(v["p95"],v["p50"])
        for v in ("peak_cuda_allocated_bytes","peak_cuda_reserved_bytes"):
            if device=="cuda" and kind!="sift":assert finite(m[v],1)
            else:assert m[v] is None
        total=0
        frobs=[]; rotations=[]
        for row in rows:
            n,visible,inn,ac=(row[k] for k in ("matches","visible_matches","inliers_3px","affine_count"))
            assert all(count(x) for x in (n,visible,inn,ac)) and n>=visible>=inn>=ac
            assert finite(row["mAA_discrete"],0,1) and abs(row["coverage"]-n/512)<1e-9 and abs(row["inlier_coverage"]-inn/512)<1e-9
            a=row["accuracy_thresholds"]
            assert len(a)==4 and all(finite(x,0,1) for x in a) and a==sorted(a)
            assert abs(sum(a)/4-row["mAA_discrete"])<1e-9
            assert abs(a[1]-(inn/n if n else 0))<1e-9
            if visible:
                assert finite(row["visible_transfer_p50_px"]) and finite(row["visible_transfer_p95_px"],row["visible_transfer_p50_px"])
            else:assert row["visible_transfer_p50_px"] is None and row["visible_transfer_p95_px"] is None
            assert len(row["affine_frob_x100"])==ac and all(finite(x) for x in row["affine_frob_x100"])
            assert len(row["affine_rotation_deg"])==ac and all(finite(x,0,180) for x in row["affine_rotation_deg"])
            if kind=="loma":assert ac==0
            frobs.extend(row["affine_frob_x100"]);rotations.extend(row["affine_rotation_deg"])
            total+=ac
        for aggregate,field in (("mAA_discrete_macro","mAA_discrete"),("coverage_macro","coverage"),("inlier_coverage_macro","inlier_coverage")):
            assert abs(m[aggregate]-statistics.mean(x[field] for x in rows))<1e-9
        assert m["affine_count"]==total
        if kind=="aloma":assert total>0
        if total:
            assert finite(m["median_affine_frob_x100"]) and finite(m["median_rotation_deg"],0,180)
            assert abs(m["median_affine_frob_x100"]-statistics.median(frobs))<1e-8
            assert abs(m["median_rotation_deg"]-statistics.median(rotations))<1e-8
        else:assert m["median_affine_frob_x100"] is None and m["median_rotation_deg"] is None
        if kind in ("aloma","loma"):assert sum(x["matches"] for x in rows)>0
    common=r["common_affine"]
    assert len(common)==4 and {x["pair"] for x in common}==PAIRS
    for row in common:
        n=row["common_anchors"]
        assert count(n)
        for kind in ("aloma","sift"):
            block=row[kind]
            native=next(x for x in r["methods"][kind]["pairs"] if x["pair"]==row["pair"])
            assert n<=native["affine_count"]
            assert block["n"]==n and len(block["frob_x100"])==n and len(block["rotation_deg"])==n
            assert all(finite(x) for x in block["frob_x100"]) and all(finite(x,0,180) for x in block["rotation_deg"])
    assert sum(x["common_anchors"] for x in common)>0
    return True


def validate_reports(exp,files):
    return exp.name=="aloma-diagnostic" and validate(files["aloma-report.json"],"cuda")


if __name__=="__main__":
    if len(sys.argv)!=3:raise SystemExit("usage: validate.py cpu|cuda report")
    validate(Path(sys.argv[2]).read_bytes(),sys.argv[1])
