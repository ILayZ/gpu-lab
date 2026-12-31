"""Original 1024px synthetic data. No DIS5K images or game assets."""
import argparse, hashlib, json, math, os, resource, sys, time, tempfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, distance_transform_edt
from fetch import ITEMS, check
ROOT=Path(__file__).resolve().parent
S=1024
WEIGHTS={"v2-lite":("v2-lite.onnx","76ab71c2558d9cc77f53b63724edcd2bf7a42da8eeda48abc41b3332d42e8a52"),
         "v1":("v1.safetensors","6641691e0484f458e1f72ec15ecf2856c07de1bd9500a05895ba57f9b9da7bee"),
         "isnet":("isnet.pth","ea0889743a78391b48d6b7c40b4def963ee329cb10934c75aa32481dc5af9c61")}
def sha(p):
    with open(p,"rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def make_case(i):
    rng=np.random.default_rng(20261231+i)
    mask=Image.new("L",(S,S));d=ImageDraw.Draw(mask)
    if i==0:
        d.ellipse((250,170,760,840),fill=255);d.ellipse((350,260,660,730),fill=0);d.line((100,450,900,450),fill=255,width=14)
    elif i==1:
        points=[(512+int((330 if j%2==0 else 250)*math.cos(j*math.pi/20)),512+int((330 if j%2==0 else 250)*math.sin(j*math.pi/20))) for j in range(40)]
        d.polygon(points,fill=255);d.ellipse((375,375,649,649),fill=0)
    elif i==2:
        d.ellipse((442,340,582,700),fill=255)
        for j in range(6):
            y=370+j*55
            for sign in (-1,1):
                d.line([(512,y),(512+sign*170,y-50),(512+sign*335,y+60)],fill=255,width=8+j*2)
    elif i==3:
        d.rounded_rectangle((230,260,794,755),radius=70,fill=255)
        for x in range(330,760,100):
            for y in range(350,740,100):d.ellipse((x-30,y-30,x+30,y+30),fill=0)
    elif i==4:
        d.ellipse((260,260,764,764),fill=255)
        for j in range(13):
            a=2*math.pi*j/13; d.line((512,512,512+int(380*math.cos(a)),512+int(380*math.sin(a))),fill=255,width=5)
    elif i==5:
        d.polygon([(200,750),(380,220),(490,400),(650,160),(825,750)],fill=255)
        for x in range(300,790,70):d.line((x,580,x+35,780),fill=0,width=12)
    gt=np.asarray(mask)>0
    if i==0:
        bg=np.broadcast_to(np.array([34,72,110],np.uint8),(S,S,3))
        fg=np.broadcast_to(np.array([205,178,38],np.uint8),(S,S,3))
    else:
        yy,xx=np.mgrid[:S,:S]
        pattern=(np.sin(xx/23)+np.cos(yy/33))*6
        bgcol=np.array([50,83,115]) if i%2 else np.array([82,108,123])
        fgcol=np.array([200,159,55]) if i%2 else np.array([151,160,103])
        bg=np.clip(bgcol+pattern[:,:,None]+rng.normal(0,5,(S,S,1)),0,255).astype(np.uint8)
        fg=np.clip(fgcol-pattern[:,:,None]+rng.normal(0,3,(S,S,1)),0,255).astype(np.uint8)
    rgb=np.where(gt[:,:,None],fg,bg)
    return rgb,gt
def metrics(prob,gt):
    if prob.shape!=gt.shape or not np.isfinite(prob).all() or prob.min() < 0 or prob.max()>1:raise ValueError("invalid probability")
    pred=prob>=.5
    union=np.logical_or(pred,gt).sum()
    iou=float(np.logical_and(pred,gt).sum()/union) if union else 1.
    pb=pred & ~binary_erosion(pred);gb=gt & ~binary_erosion(gt)
    if not pb.any() or not gb.any():
        bf=1. if not pb.any() and not gb.any() else 0.
    else:
        precision=float((distance_transform_edt(~gb)[pb]<=2).mean());recall=float((distance_transform_edt(~pb)[gb]<=2).mean())
        bf=2*precision*recall/(precision+recall) if precision+recall else 0.
    return {"iou":iou,"mae":float(np.abs(prob-gt).mean()),"boundary_f1_2px":bf}
def norm(rgb,model):
    a=rgb.astype(np.float32)/255
    if model=="isnet": a-=np.float32(.5)
    else:a=(a-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
    return np.ascontiguousarray(a.transpose(2,0,1)[None])
def sigmoid(a):return 1/(1+np.exp(-np.clip(a,-80,80)))
def load(model,device,threads):
    for rel,_,size,digest in ITEMS:
        if (model=="v1" and rel.startswith("BiRefNet-DIS5K/")) or (model=="isnet" and rel.startswith("dis-source/")):
            if not check(ROOT/rel,size,digest):raise ValueError("unverified upstream source: "+rel)
    path=ROOT/"weights"/WEIGHTS[model][0]
    if sha(path)!=WEIGHTS[model][1]:raise ValueError("checkpoint hash mismatch")
    if model=="v2-lite":
        import onnxruntime as ort
        if device=="cuda":
            import torch
            if not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
            if "CUDAExecutionProvider" not in ort.get_available_providers():raise RuntimeError("CUDA EP unavailable")
            ort.preload_dlls(cuda=True,cudnn=True,msvc=False)
            providers=[("CUDAExecutionProvider",{"use_tf32":"0"}),"CPUExecutionProvider"]
        else:providers=["CPUExecutionProvider"]
        def make_session(profile=False):
            so=ort.SessionOptions();so.intra_op_num_threads=threads;so.inter_op_num_threads=1
            so.enable_profiling=profile
            if profile:so.profile_file_prefix=str(ROOT/"ort-profile")
            sess=ort.InferenceSession(str(path),sess_options=so,providers=providers)
            sess.disable_fallback()
            if sess.get_providers()[0]!=("CUDAExecutionProvider" if device=="cuda" else "CPUExecutionProvider"):raise RuntimeError("backend mismatch")
            return sess
        session=make_session()
        def predict(a):return sigmoid(session.run(None,{session.get_inputs()[0].name:a})[0][0,0])
        details={"engine":"ONNX Runtime "+ort.__version__,"providers":session.get_providers(),"timing_profiling_enabled":False}
        def finish():
            nonlocal session
            if device!="cuda":return
            # Release the timed session before creating the diagnostic session.
            # Only one untimed forward is profiled, never a latency sample.
            session=None
            session=make_session(profile=True)
            profile_path=None
            try:
                try:predict(norm(make_case(0)[0],model))
                finally:profile_path=Path(session.end_profiling())
                events=json.loads(profile_path.read_text())
                counts={}
                cpu_heavy=[]
                for e in events:
                    if e.get("cat")!="Node" or not e.get("name","").endswith("_kernel_time"):continue
                    a=e.get("args",{});provider=a.get("provider");op=a.get("op_name")
                    if provider not in ("CUDAExecutionProvider","CPUExecutionProvider"):raise ValueError("unrecognized node placement")
                    counts[provider]=counts.get(provider,0)+1
                    if provider=="CPUExecutionProvider" and op in {"Conv","FusedConv","ConvTranspose","MatMul","Gemm","Attention","MultiHeadAttention","FusedMatMul","MatMulInteger","QLinearConv"}:cpu_heavy.append(op)
                details.update(kernel_provider_counts=counts,cpu_heavy_ops=sorted(set(cpu_heavy)),profile_forwards=1)
                if counts.get("CUDAExecutionProvider",0)<1 or cpu_heavy:raise RuntimeError("no CUDA kernels or CPU heavy kernel fallback")
            finally:
                session=None
                if profile_path is not None:profile_path.unlink(missing_ok=True)
        return predict,details,finish
    import torch
    torch.set_num_threads(threads)
    if device=="cuda":
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
    if device=="cuda" and not torch.cuda.is_available():raise RuntimeError("CUDA unavailable")
    if model=="v1":
        from safetensors.torch import load_file
        sys.path.insert(0,str(ROOT))
        # Package import preserves the upstream relative import.
        from importlib import import_module
        module=import_module("BiRefNet-DIS5K.birefnet")
        network=module.BiRefNet(config=module.BiRefNetConfig(bb_pretrained=False))
        network.load_state_dict(load_file(str(path)),strict=True)
    else:
        sys.path.insert(0,str(ROOT/"dis-source"/"IS-Net"))
        from models.isnet import ISNetDIS
        network=ISNetDIS()
        network.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
    network.to(device).eval()
    def predict(a):
        with torch.inference_mode():
            inp=torch.from_numpy(a).to(device)
            if model=="v1": p=network(inp)[-1].sigmoid()
            else:
                p=network(inp)[0][0]
                mn,mx=p.amin(),p.amax()
                if float(mx-mn)>0:p=(p-mn)/(mx-mn) # upstream ISNet inference
            if p.shape[-2:]!=(S,S):p=torch.nn.functional.interpolate(p,(S,S),mode="bilinear",align_corners=False)
            return p[0,0].float().cpu().numpy()
    details={"engine":"PyTorch "+torch.__version__,"device":device}
    def finish():
        if device=="cuda":
            details.update(gpu_name=torch.cuda.get_device_name(0),peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved())
            if details["peak_allocated_bytes"]<=0:raise RuntimeError("no GPU allocation")
    return predict,details,finish
def run(model,device,cases,threads,warmups,rounds,out):
    start=time.monotonic();engine={};rows=[];hashes=[];load_sec=None;failure=None;stage="load"
    try:
        predict,engine,finish=load(model,device,threads);load_sec=time.monotonic()-start
        stage="inputs"
        inputs=[make_case(i) for i in range(cases)]
        hashes=[hashlib.sha256(rgb.tobytes()+gt.tobytes()).hexdigest() for rgb,gt in inputs]
        stage="warmup"
        for _ in range(warmups):predict(norm(inputs[0][0],model))
        stage="timed_inference"
        for r in range(rounds):
            for i,(rgb,gt) in enumerate(inputs):
                t=time.perf_counter();prob=predict(norm(rgb,model));elapsed=time.perf_counter()-t
                row={"case":i,"round":r,"e2e_s":elapsed,**metrics(prob,gt)}
                print(json.dumps(row),flush=True);rows.append(row)
        stage="placement_validation"
        finish()
    except Exception as exc:
        failure={"stage":stage,"type":type(exc).__name__,"reason":str(exc)[:1000]}
    report={"scope":"original synthetic diagnostic; not DIS5K or paper reproduction","model":model,"engine":engine,"device":device,"threads":threads,"load_s":load_sec,"peak_rss_mib":resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,"sha256":WEIGHTS[model][1],"warmups":warmups,"rounds":rounds,"cases":cases,"rows":rows,"input_hashes":hashes,"status":"failed" if failure else "passed","failure":failure}
    if rows:
        report["means"]={k:float(np.mean([x[k] for x in rows])) for k in ("iou","mae","boundary_f1_2px")}
        report["p50_s"],report["p95_s"]=map(float,np.percentile([x["e2e_s"] for x in rows],[50,95]))
    target=Path(out);tmp=target.with_suffix(target.suffix+".tmp")
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False));os.replace(tmp,target)
    if failure:raise RuntimeError(f"{model} {failure['stage']}: {failure['reason']}")
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--model",choices=WEIGHTS,required=True);p.add_argument("--device",choices=["cpu","cuda"],default="cpu");p.add_argument("--cases",type=int,choices=range(1,7),default=6);p.add_argument("--threads",type=int,default=4);p.add_argument("--warmups",type=int,default=1);p.add_argument("--rounds",type=int,default=1);p.add_argument("--out",required=True);a=p.parse_args()
    run(a.model,a.device,a.cases,a.threads,a.warmups,a.rounds,a.out)
