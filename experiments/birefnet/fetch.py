"""Fetch the original public checkpoints and reviewed revision code, never DIS5K."""
from pathlib import Path
import hashlib, urllib.request, os, time
ROOT=Path(__file__).resolve().parent
HF="https://huggingface.co/"
DIS="https://raw.githubusercontent.com/xuebinqin/DIS/b6764e20381f6f42a70f83fa3324181529ed1403/IS-Net/models/"
V1=HF+"ZhengPeng7/BiRefNet-DIS5K/resolve/8ad61886ca97aef8c878c30c48b55997dc9e891a/"
V2=HF+"ZhengPeng7/BiRefNet-V2_lite-DIS5K/resolve/d7cd1a5619e74af544957590039dcc3268f68eab/"
ITEMS=[
("weights/v2-lite.onnx",V2+"onnx/model.onnx",143916968,"76ab71c2558d9cc77f53b63724edcd2bf7a42da8eeda48abc41b3332d42e8a52"),
("weights/v1.safetensors",V1+"model.safetensors",884878856,"6641691e0484f458e1f72ec15ecf2856c07de1bd9500a05895ba57f9b9da7bee"),
("weights/isnet.pth","https://drive.usercontent.google.com/download?id=1klUkUnQFAxPdFu9XE3Vhnn-e72CVz6oM&export=download&confirm=t",176597693,"ea0889743a78391b48d6b7c40b4def963ee329cb10934c75aa32481dc5af9c61"),
("BiRefNet-DIS5K/birefnet.py",V1+"birefnet.py",92134,"2a45b4e0ece72d7c4212bca1a988e7d7e52bfe9f98ec59c58b8809c8a8b7a831"),
("BiRefNet-DIS5K/BiRefNet_config.py",V1+"BiRefNet_config.py",298,"e7b8c2a74f6cea6a59553d517f71d47f2c1d90e670a13416af17c25fe2f3dc52"),
("dis-source/IS-Net/models/isnet.py",DIS+"isnet.py",17840,"83505426387792a3cb9357254a5e21547cd074710d120485960aa8cc9d0b39bb"),
("dis-source/IS-Net/models/__init__.py",DIS+"__init__.py",50,"5b48e61bf553169a22cbf9f1bcc17bbee6449b18be731c01cf23edcc9092d890")]
def check(path,size,digest):
    if not path.is_file() or path.stat().st_size!=size:return False
    with path.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()==digest
def fetch(item):
    rel,url,size,digest=item
    p=ROOT/rel
    if check(p,size,digest):return
    p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+".partial");start=time.monotonic();n=0;h=hashlib.sha256()
    try:
        with urllib.request.urlopen(url,timeout=30) as src,tmp.open("wb") as dst:
            while chunk:=src.read(1024*1024):
                n+=len(chunk)
                if n>size or time.monotonic()-start>240:raise ValueError("download byte/time cap")
                h.update(chunk);dst.write(chunk)
        if n!=size or h.hexdigest()!=digest:raise ValueError("download identity mismatch: "+rel)
        os.replace(tmp,p)
    finally:
        tmp.unlink(missing_ok=True)
def verify_all():
    for rel,_,size,digest in ITEMS:
        if not check(ROOT/rel,size,digest):raise ValueError("unverified input: "+rel)
if __name__=="__main__":
    for item in ITEMS:fetch(item);print(item[0],flush=True)
    verify_all()
