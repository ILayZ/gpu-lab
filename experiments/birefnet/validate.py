"""Stdlib-only trust boundary for completed GPU receipts copied from pod."""
import json, math, pathlib, sys
HASHES=[
"9f4efc4c1b6cbee967c25f082de9369e9f6c0e6f6fcbe2bfcd087bb079e2d8a4",
"93d56888640c937b972bb2182f0472c48ebb0edc8a8e5efec039a2851f3f1040",
"b5c487d46b4ac0af4e4b7495a9bdccebc3b3fc46dca1a62b8f1c568d168dbe3e",
"94b62a8017865163ddb265c7d2c51cc10dc3e5a465b3c795ba7946a2c0b29f23",
"217ad77badd5afc811117f50080dfd11b06f45c8d47badc4d34d243ff1ad86ea",
"01901c186081d55a8d1041d9d86ea8153345f6a78fff7ec1c609a9a7ad319e9e"]
PINS={"v2-lite":"76ab71c2558d9cc77f53b63724edcd2bf7a42da8eeda48abc41b3332d42e8a52","v1":"6641691e0484f458e1f72ec15ecf2856c07de1bd9500a05895ba57f9b9da7bee","isnet":"ea0889743a78391b48d6b7c40b4def963ee329cb10934c75aa32481dc5af9c61"}
def require(ok,why):
    if not ok:raise ValueError(why)
def finite(x,lo,hi):return type(x) in (int,float) and math.isfinite(x) and lo<=x<=hi
def normalized(name):
    for p in ("NVIDIA GeForce ","NVIDIA "):
        if name.startswith(p):return name[len(p):]
    return name
def validate(dest,gpu):
    d=pathlib.Path(dest)
    hw=json.loads((d/"resources.json").read_text())
    require(hw.get("passed") is True and hw.get("cuda_probe") is True and hw.get("expected_gpu")==gpu and normalized(hw.get("actual_gpu",""))==gpu and hw.get("cuda")=="12.8" and hw.get("torch")=="2.11.0+cu128" and hw.get("compute_capability") in ([8,0],[8,6],[8,9]),"resource proof missing")
    for field,lo in [("actual_ram_bytes",16*1024**3),("available_ram_bytes",12*1024**3),("free_disk_bytes",20_000_000_000),("vram_mib",11776),("free_vram_mib",10752)]:
        require(finite(hw.get(field),lo,10**18),"resource lower bound")
    for model,digest in PINS.items():
        r=json.loads((d/(model+".json")).read_text())
        require(r.get("status")=="passed" and r.get("failure") is None and r.get("model")==model and r.get("device")=="cuda" and r.get("sha256")==digest and r.get("input_hashes")==HASHES and r.get("cases")==6 and r.get("warmups")==3 and r.get("rounds")==3,"wrong run")
        eng=r.get("engine",{})
        if model=="v2-lite":
            require(eng.get("engine")=="ONNX Runtime 1.26.0" and eng.get("providers",[])[0:1]==["CUDAExecutionProvider"] and eng.get("timing_profiling_enabled") is False and eng.get("profile_forwards")==1 and eng.get("cpu_heavy_ops")==[] and finite(eng.get("kernel_provider_counts",{}).get("CUDAExecutionProvider"),1,10**9),"ORT GPU proof missing")
        else:
            require(eng.get("engine")=="PyTorch 2.11.0+cu128" and eng.get("device")=="cuda" and normalized(eng.get("gpu_name",""))==gpu and finite(eng.get("peak_allocated_bytes"),1,10**12),"torch GPU proof missing")
        rows=r.get("rows",[])
        require(len(rows)==18 and {(x["case"],x["round"]) for x in rows}=={(i,j) for i in range(6) for j in range(3)},"incomplete rows")
        for x in rows:
            require(all(finite(x.get(k),0,1) for k in ("iou","mae","boundary_f1_2px")) and finite(x.get("e2e_s"),1e-8,600),"bad row")
    require((d/"gpu.csv").stat().st_size>0,"telemetry missing")
if __name__=="__main__":validate(sys.argv[1],sys.argv[2])
