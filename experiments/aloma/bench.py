"""Deterministic synthetic planar diagnostic for pretrained ALoMa vs LoMa/SIFT.

No training data, game footage, or real-world identity data. This is not
the paper's HPatches/pose benchmark. Geometry uses OpenCV pixel centers.
"""
from dataclasses import dataclass, replace
from pathlib import Path
import argparse
import gc
import hashlib
import json
import math
import platform
import resource
import time
from unittest.mock import patch

import cv2
import numpy as np

HERE=Path(__file__).parent
THRESHOLDS=(1.,3.,5.,10.)  # canonical 480 long-edge pixels
MODEL_KEYS={"loma":"loma_B.pt","aloma":"affine_loma_B.pth"}


@dataclass
class Pair:
    name:str
    a:np.ndarray
    b:np.ndarray
    H:np.ndarray
    visible:np.ndarray


def pairs(size=224,count=4):
    """One deterministic distinct textured scene per pair. Four categories,
    repeated with new seeds in the 12-pair full run."""
    for k in range(count):
        rng=np.random.default_rng(20261230+k)
        base=rng.integers(30,200,(size,size,3),dtype=np.uint8)
        base=cv2.GaussianBlur(base,(7,7),1.2)
        for i in range(90):
            x,y=rng.integers(5,size-5,2)
            col=tuple(map(int,rng.integers(0,256,3)))
            rad=int(rng.integers(2,12))
            if i%2:cv2.circle(base,(int(x),int(y)),rad,col,-1)
            else:cv2.rectangle(base,(int(x),int(y)),(min(size-1,int(x)+rad*2),min(size-1,int(y)+rad)),col,-1)
        for i in range(12):
            x,y=rng.integers(8,size-16,2)
            cv2.putText(base,str(i+k*12),(int(x),int(y)),cv2.FONT_HERSHEY_SIMPLEX,.45,(244,244,244),1,cv2.LINE_AA)
        kind=k%4
        if kind==0:
            H=np.vstack((cv2.getRotationMatrix2D((size/2,size/2),12+3*(k//4),.90),[0,0,1])).astype(float)
            H[:2,2]+=[6,-4]
            name="affine"
        elif kind==1:
            src=np.float32([[0,0],[size-1,0],[size-1,size-1],[0,size-1]])
            dst=src+np.float32([[.12*size,.07*size],[-.09*size,.02*size],[-.02*size,-.11*size],[.04*size,-.04*size]])
            H=cv2.getPerspectiveTransform(src,dst);name="viewpoint"
        elif kind==2:
            H=np.eye(3);name="illumination"
        else:
            H=np.array([[1,.09,-.04*size],[-.07,1,.05*size],[0,0,1]],float);name="occlusion"
        b=cv2.warpPerspective(base,H,(size,size),flags=cv2.INTER_LINEAR)
        visible=cv2.warpPerspective(np.ones((size,size),np.uint8),H,(size,size),flags=cv2.INTER_NEAREST)>0
        if kind==2:
            b=np.clip((b.astype(float)/255)**1.65*225+12,0,255).astype(np.uint8)
        if kind==3:
            x0,x1=int(.35*size),int(.70*size)
            y0,y1=int(.25*size),int(.67*size)
            b[y0:y1,x0:x1]=[40,50,60];visible[y0:y1,x0:x1]=False
        yield Pair(f"{name}-{k//4}",base,b,H,visible)


def project(H,p):
    p=np.asarray(p,dtype=float).reshape(-1,2)
    q=np.c_[p,np.ones(len(p))]@H.T
    valid=np.isfinite(q).all(1)&(np.abs(q[:,2])>1e-12)
    out=np.full((len(p),2),np.nan)
    out[valid]=q[valid,:2]/q[valid,2,None]
    return out,valid


def jacobian(H,p):
    z,ok=project(H,p)
    p=np.asarray(p,dtype=float).reshape(-1,2)
    den=p@H[2,:2]+H[2,2]
    J=np.full((len(p),2,2),np.nan)
    J[ok]=(H[:2,:2]-z[ok,:,None]*H[2,None,:2])/den[ok,None,None]
    return J


def point_errors(pair,a,b):
    gt,ok=project(pair.H,a)
    h,w=pair.visible.shape
    valid=ok&np.isfinite(b).all(1)
    # OpenCV integer pixel-center domain is [0,w-1] x [0,h-1].
    for points in (a,gt,b):
        valid&=(points[:,0]>=0)&(points[:,0]<=w-1)&(points[:,1]>=0)&(points[:,1]<=h-1)
    vis=np.zeros(len(a),bool)
    idx=np.flatnonzero(valid)
    if len(idx):
        xy=np.rint(gt[idx]).astype(int)
        predicted=np.rint(b[idx]).astype(int)
        vis[idx]=pair.visible[xy[:,1],xy[:,0]]&pair.visible[predicted[:,1],predicted[:,0]]
    valid&=vis
    e=np.full(len(a),np.inf)
    e[valid]=np.linalg.norm(gt[valid]-b[valid],axis=1)*480/max(h,w)
    return e,valid


def affine_errors(pair,a,b,A,indices):
    if A is None:return [],[]
    J=jacobian(pair.H,a[indices])
    pred=A[indices]
    finite=np.isfinite(J).all((1,2))&np.isfinite(pred).all((1,2))
    good=finite.copy()
    good[finite]&=(np.linalg.det(J[finite])>1e-9)&(np.linalg.det(pred[finite])>1e-9)
    J,pred=J[good],pred[good]
    if not len(J):return [],[]
    err=np.linalg.norm(pred-J,axis=(1,2))*100
    residual=pred@np.linalg.inv(J)
    # Closest proper planar rotation (polar rotation for positive det).
    theta=np.abs(np.degrees(np.arctan2(residual[:,1,0]-residual[:,0,1],
                                       residual[:,0,0]+residual[:,1,1])))
    return err.tolist(),theta.tolist()


def common_indices(pair,left,right):
    """Mutual nearest source anchors AND destination within 3 canonical px,
    both already GT inliers. One-to-one, never compare unrelated matches."""
    la,lb,_=left;ra,rb,_=right
    le,_=point_errors(pair,la,lb);re,_=point_errors(pair,ra,rb)
    i=np.flatnonzero(le<=3);j=np.flatnonzero(re<=3)
    if not len(i) or not len(j):return i[:0],j[:0]
    scale=480/max(pair.visible.shape)
    d=np.linalg.norm(la[i,None]-ra[j][None],axis=2)*scale
    nearest=d.argmin(1);back=d.argmin(0)
    match=(back[nearest]==np.arange(len(i)))&(d[np.arange(len(i)),nearest]<=3)
    match&=(np.linalg.norm(lb[i]-rb[j[nearest]],axis=1)*scale<=3)
    ii,jj=i[match],j[nearest[match]]
    # Require both predicted affines valid; no asymmetric attrition.
    if left[2] is None or right[2] is None:return ii[:0],jj[:0]
    valid=np.ones(len(ii),bool)
    for anchors,mat,idx in ((la,left[2],ii),(ra,right[2],jj)):
        J=jacobian(pair.H,anchors[idx]);pred=mat[idx]
        good=np.isfinite(J).all((1,2))&np.isfinite(pred).all((1,2))
        good[good]&=(np.linalg.det(J[good])>1e-9)&(np.linalg.det(pred[good])>1e-9)
        valid&=good
    return ii[valid],jj[valid]


def pct(values,q):
    return float(np.percentile(values,q)) if len(values) else None


def metrics(pair,match,cap):
    a,b,A=match
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=2 or (A is not None and A.shape!=(len(a),2,2)):
        raise ValueError("unexpected match shape")
    e,valid=point_errors(pair,a,b)
    inliers=np.flatnonzero(e<=3)
    f,r=affine_errors(pair,a,b,A,inliers)
    accuracy=[float(np.mean(e<=t)) if len(e) else 0. for t in THRESHOLDS]
    return {"matches":len(e),"visible_matches":int(valid.sum()),"inliers_3px":len(inliers),
            "coverage":len(e)/cap,"inlier_coverage":len(inliers)/cap,
            "mAA_discrete":float(np.mean(accuracy)),"accuracy_thresholds":accuracy,
            "visible_transfer_p50_px":pct(e[valid],50),"visible_transfer_p95_px":pct(e[valid],95),
            "affine_count":len(f),"affine_frob_x100":f,"affine_rotation_deg":r}


class Sift:
    def __init__(self,cap):
        self.model=cv2.SIFT_create(nfeatures=cap)
        self.cap=cap

    def extract(self,img):
        kp,d=self.model.detectAndCompute(cv2.cvtColor(img,cv2.COLOR_RGB2GRAY),None)
        # SIFT nfeatures can include tied responses; enforce exact cap.
        return (kp[:self.cap],d[:self.cap]) if d is not None else ([],None)

    def match(self,aa,bb):
        ka,da=aa;kb,db=bb
        if da is None or db is None or min(len(da),len(db))<2:
            return np.empty((0,2)),np.empty((0,2)),np.empty((0,2,2))
        matcher=cv2.BFMatcher(cv2.NORM_L2)
        def ratio(d1,d2):
            return {m.queryIdx:m.trainIdx for m,n in matcher.knnMatch(d1,d2,k=2) if m.distance<.8*n.distance}
        ab=ratio(da,db);ba=ratio(db,da)
        a=[];b=[];A=[]
        for i,j in sorted(ab.items()):
            if ba.get(j)!=i:continue
            u,v=ka[i],kb[j]
            a.append(u.pt);b.append(v.pt)
            t=np.radians(v.angle-u.angle);c,s=np.cos(t),np.sin(t)
            A.append((v.size/u.size)*np.array([[c,-s],[s,c]]))
        return np.asarray(a).reshape(-1,2),np.asarray(b).reshape(-1,2),np.asarray(A).reshape(-1,2,2)


def verified_hash(path,expected):
    with open(path,"rb") as f:actual=hashlib.file_digest(f,"sha256").hexdigest()
    if actual!=expected:raise RuntimeError("checkpoint digest mismatch")


class Learned:
    def __init__(self,kind,cap,weights,device):
        import torch
        from loma import LoMa,LoMaB,AffineLoMaB
        self.torch=torch;self.device=torch.device(device);self.affine=kind=="aloma";self.cap=cap
        pins=json.loads((HERE/"weights.json").read_text())
        name=MODEL_KEYS[kind];path=Path(weights)/name
        verified_hash(path,pins[name]["sha256"])
        state=torch.load(path,map_location="cpu",weights_only=True)
        if not isinstance(state,dict) or not all(isinstance(k,str) and isinstance(v,torch.Tensor) for k,v in state.items()):
            raise RuntimeError("unexpected pretrained checkpoint format")
        # Full published checkpoints include frozen DaD and DINO weights.
        # Supply exact sub-dicts to upstream constructors, refusing any
        # implicit network download. The complete strict load below proves
        # nothing is uninitialized or silently dropped.
        prefixes={
            "https://github.com/Parskatt/dad/releases/download/v0.1.0/dad.pth":"_detector.",
            "https://dl.fbaipublicfiles.com/dinov2/dinov2_vitl14/dinov2_vitl14_pretrain.pth":"_descriptor.encoder.frozen_dinov2.dinov2_vitl14.",
        }
        def pinned(url,*args,**kwargs):
            if url not in prefixes:raise RuntimeError("unexpected auxiliary model download")
            prefix=prefixes[url]
            sub={k[len(prefix):]:v for k,v in state.items() if k.startswith(prefix)}
            if not sub:raise RuntimeError("published checkpoint lacks auxiliary tensor state")
            return sub
        cfg=replace(AffineLoMaB() if self.affine else LoMaB(),weights_url=None,num_keypoints=cap,compile=False)
        with patch.object(torch.hub,"load_state_dict_from_url",side_effect=pinned):
            self.model=LoMa(cfg)
        self.model.load_state_dict(state,strict=True)
        self.model.eval()
        del state
        gc.collect()
        if next(self.model.parameters()).device.type!=device:
            raise RuntimeError("upstream selected wrong device")

    def sync(self):
        if self.device.type=="cuda":self.torch.cuda.synchronize()

    def extract(self,img):
        tensor=self.torch.from_numpy(np.ascontiguousarray(img)).permute(2,0,1)[None].float().div_(255).to(self.device)
        return self.model.detect_and_describe(tensor,self.cap)

    def match(self,aa,bb):
        from loma.loma import filter_matches,to_pixel_coords
        t=self.torch
        with t.inference_mode():
            ka,da,ha,wa=aa;kb,db,hb,wb=bb
            out=self.model(ka,kb,da,db)
            m0,_,_,_=filter_matches(out["scores"],self.model.cfg.filter_threshold)
            valid=m0[0]>-1;i=t.where(valid)[0];j=m0[0][valid]
            # Upstream normalized coordinates are edge based; OpenCV
            # homographies use integer pixel centers. Shift both by 0.5.
            a=to_pixel_coords(ka[0][i],ha,wa).cpu().numpy()-.5
            b=to_pixel_coords(kb[0][j],hb,wb).cpu().numpy()-.5
            A=None
            if self.affine:
                A=out["affine_B"][0][j].float()@t.linalg.inv(out["affine_A"][0][i].float())
                sa=t.tensor([wa,ha],device=A.device)/2
                sb=t.tensor([wb,hb],device=A.device)/2
                A=(A*(sb[:,None]/sa[None,:])).cpu().numpy()
            return a,b,A


def timed(fn,sync):
    sync();start=time.perf_counter();out=fn();sync()
    return out,1000*(time.perf_counter()-start)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--device",choices=("cpu","cuda"),required=True)
    p.add_argument("--weights",required=True)
    p.add_argument("--output",required=True)
    p.add_argument("--pairs",type=int,choices=(4,12),default=4)
    p.add_argument("--size",type=int,choices=(224,448),default=224)
    p.add_argument("--repeats",type=int,choices=(1,3),default=1)
    p.add_argument("--keypoints",type=int,choices=(256,512,1024),default=512)
    args=p.parse_args()
    import torch, torchvision
    torch.manual_seed(20261230);torch.set_num_threads(4);torch.set_num_interop_threads(1)
    cv2.setNumThreads(4);cv2.setRNGSeed(20261230)
    if (args.device=="cuda")!=torch.cuda.is_available():
        raise RuntimeError("explicit requested device unavailable/mismatched")
    dataset=list(pairs(args.size,args.pairs))
    result={"schema":1,"scope":"synthetic-planar-diagnostic-not-paper-reproduction",
            "device":args.device,"platform":platform.platform(),"torch":torch.__version__,
            "torchvision":torchvision.__version__,"upstream_sha":"ecc947d44ddc9d50387e887bbedc743d65ffac00",
            "checkpoint_sha256":{k:v["sha256"] for k,v in json.loads((HERE/"weights.json").read_text()).items()},
            "seed":20261230,"cpu_threads":4,"quality_repeat":0,
            "opencv":cv2.__version__,"numpy":np.__version__,"size":args.size,
            "keypoints":args.keypoints,"pairs":args.pairs,"repeats":args.repeats,
            "thresholds_canonical_px":THRESHOLDS,"methods":{},"common_affine":[]}
    all_matches={}
    for kind in ("sift","loma","aloma"):
        model=Sift(args.keypoints) if kind=="sift" else Learned(kind,args.keypoints,args.weights,args.device)
        sync=getattr(model,"sync",lambda:None)
        # Warmup excluded from latency. All models warmed on same pair.
        first=dataset[0];model.match(model.extract(first.a),model.extract(first.b));sync()
        if args.device=="cuda" and kind!="sift":torch.cuda.reset_peak_memory_stats()
        rows=[];all_matches[kind]={};end_times=[];match_times=[]
        for pair in dataset:
            for rep in range(args.repeats):
                def end_to_end():
                    aa=model.extract(pair.a);bb=model.extract(pair.b)
                    return aa,bb,model.match(aa,bb)
                (aa,bb,m),elapsed=timed(end_to_end,sync)
                _,matching=timed(lambda:model.match(aa,bb),sync)
                end_times.append(elapsed);match_times.append(matching)
                if rep==0:
                    all_matches[kind][pair.name]=m
                    rows.append({"pair":pair.name,**metrics(pair,m,args.keypoints)})
            print(kind,pair.name,rows[-1]["matches"],flush=True)
        f=[x for r in rows for x in r["affine_frob_x100"]]
        rot=[x for r in rows for x in r["affine_rotation_deg"]]
        result["methods"][kind]={"pairs":rows,"mAA_discrete_macro":float(np.mean([r["mAA_discrete"] for r in rows])),
            "coverage_macro":float(np.mean([r["coverage"] for r in rows])),
            "inlier_coverage_macro":float(np.mean([r["inlier_coverage"] for r in rows])),
            "median_affine_frob_x100":pct(f,50),"median_rotation_deg":pct(rot,50),
            "affine_count":len(f),"end_to_end_ms":{"p50":pct(end_times,50),"p95":pct(end_times,95),"n":len(end_times)},
            "matching_only_ms":{"p50":pct(match_times,50),"p95":pct(match_times,95),"n":len(match_times)},
            "peak_cuda_allocated_bytes":torch.cuda.max_memory_allocated() if args.device=="cuda" and kind!="sift" else None,
            "peak_cuda_reserved_bytes":torch.cuda.max_memory_reserved() if args.device=="cuda" and kind!="sift" else None}
        del sync,model,aa,bb,m
        gc.collect()
        if args.device=="cuda":torch.cuda.empty_cache()
    for pair in dataset:
        left=all_matches["aloma"][pair.name];right=all_matches["sift"][pair.name]
        i,j=common_indices(pair,left,right)
        f1,r1=affine_errors(pair,*left,i);f2,r2=affine_errors(pair,*right,j)
        # Valid common anchors require both affine estimates well-defined.
        result["common_affine"].append({"pair":pair.name,"common_anchors":len(i),
            "aloma":{"n":len(f1),"frob_x100":f1,"rotation_deg":r1},
            "sift":{"n":len(f2),"frob_x100":f2,"rotation_deg":r2}})
    if not all(any(r["matches"]>0 for r in result["methods"][k]["pairs"]) for k in ("loma","aloma")):
        raise RuntimeError("no pretrained matches on diagnostic")
    result["peak_process_rss_kib"]=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if args.device=="cuda":result["gpu"]=torch.cuda.get_device_name()
    Path(args.output).write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")

if __name__=="__main__":
    main()
