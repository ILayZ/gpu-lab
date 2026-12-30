#!/usr/bin/env bash
set -euo pipefail
umask 077
HERE="$(cd "$(dirname "$0")" && pwd)"
MODE="$1"
[[ "$MODE" == cpu || "$MODE" == cuda ]] || { echo "usage: run.sh cpu|cuda"; exit 2; }
ROOT="$HERE/work"
RESULTS="$HERE/results"
mkdir -p "$ROOT/weights" "$RESULTS"
export PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1
if [[ "$MODE" == cpu ]]; then
  export CUDA_VISIBLE_DEVICES=""
  python -m pip install --no-cache-dir torch==2.11.0+cpu torchvision==0.26.0+cpu --index-url https://download.pytorch.org/whl/cpu > "$RESULTS/install.log" 2>&1
else
  python -c 'import torch; assert torch.__version__=="2.11.0+cu128" and torch.cuda.is_available()' 
  python -c 'import torchvision; assert torchvision.__version__=="0.26.0+cu128"' 
fi
python -m pip install --no-cache-dir -r "$HERE/requirements.txt" >> "$RESULTS/install.log" 2>&1
SHA=ecc947d44ddc9d50387e887bbedc743d65ffac00
if [[ ! -d "$ROOT/LoMa/.git" ]]; then
  git init -q "$ROOT/LoMa"
  git -C "$ROOT/LoMa" remote add origin https://github.com/davnords/LoMa.git
  git -C "$ROOT/LoMa" fetch --quiet --depth=1 origin "$SHA"
  git -C "$ROOT/LoMa" checkout -q --detach FETCH_HEAD
fi
[[ "$(git -C "$ROOT/LoMa" rev-parse HEAD)" == "$SHA" ]]
[[ -z "$(git -C "$ROOT/LoMa" status --porcelain --untracked-files=no)" ]]
printf "%s\n" "$SHA" > "$RESULTS/versions.txt"
python - "$HERE/weights.json" "$ROOT/weights" <<'PY' >> "$RESULTS/install.log" 2>&1
import hashlib,json, pathlib,subprocess,sys
pins=json.loads(pathlib.Path(sys.argv[1]).read_text())
out=pathlib.Path(sys.argv[2])
for name,meta in pins.items():
    p=out/name
    if not p.exists():
        tmp=p.with_suffix(p.suffix+".tmp")
        subprocess.run(["curl","-fsSL","--connect-timeout","30","--max-time","300","--retry","1","--output",str(tmp),meta["url"]],check=True)
        with tmp.open("rb") as f:actual=hashlib.file_digest(f,"sha256").hexdigest()
        if actual!=meta["sha256"]:raise RuntimeError("checkpoint SHA256 mismatch")
        tmp.replace(p)
    with p.open("rb") as f:actual=hashlib.file_digest(f,"sha256").hexdigest()
    if actual!=meta["sha256"]:raise RuntimeError("checkpoint SHA256 mismatch")
    print(name,actual,p.stat().st_size)
PY
# Source imports directly from exact checkout; no mutable pip package or
# unpinned auxiliary weight network calls.
export PYTHONPATH="$ROOT/LoMa/src"
python -c 'import torch, torchvision, cv2, numpy, PIL, loma; print(torch.__version__, torchvision.__version__, cv2.__version__, numpy.__version__, PIL.__version__, loma.__file__)' >> "$RESULTS/versions.txt"
if [[ "$MODE" == cuda ]]; then
  nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > "$RESULTS/gpu.csv"
fi
# Identical CPU/GPU diagnostic inputs and precision; 4 pairs x 3 repeats.
# No live deployment by this script: it runs only on the already selected host.
timeout 1200 python "$HERE/bench.py" --device "$MODE" --weights "$ROOT/weights" --output "$RESULTS/aloma-report.json" --pairs 4 --size 224 --repeats 3 --keypoints 512 > "$RESULTS/aloma-report.log" 2>&1
python "$HERE/validate.py" "$MODE" "$RESULTS/aloma-report.json"
