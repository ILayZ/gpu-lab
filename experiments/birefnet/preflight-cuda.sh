#!/usr/bin/env bash
# Run only inside the reviewed CUDA12.8 image, actual GPU proof is separate.
set -euo pipefail
cd "$(dirname "$0")"
[[ $# -eq 0 || ( $# -eq 1 && "$1" == "--prepare-only" ) ]] || exit 2
python - <<'PY'
import torch,torchvision
assert torch.__version__=="2.11.0+cu128",torch.__version__
assert torchvision.__version__=="0.26.0+cu128",torchvision.__version__
assert torch.version.cuda=="12.8",torch.version.cuda
PY
grep -v '^onnxruntime==' requirements-cpu.txt >/tmp/birefnet-common-requirements.txt
python -m pip install --no-cache-dir -r /tmp/birefnet-common-requirements.txt
wheel_dir=$(mktemp -d)
trap 'rm -rf "$wheel_dir"' EXIT
python -m pip download --only-binary=:all: --no-deps "onnxruntime-gpu==1.26.0" -d "$wheel_dir"
wheel="$wheel_dir/onnxruntime_gpu-1.26.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl"
printf '%s  %s\n' 3c01119ed4d9449d60367fa8ccffcd02bd3fe736754284e4b198d131f54edad6 "$wheel" | sha256sum -c -
python -m pip uninstall -y onnxruntime onnxruntime-gpu
python -m pip install --no-cache-dir "$wheel"
python - <<'PY'
import ctypes, pathlib
import torch, onnxruntime as ort
assert ort.__version__=="1.26.0"
assert "CUDAExecutionProvider" in ort.get_available_providers()
ort.preload_dlls(cuda=True,cudnn=True,msvc=False)
lib=pathlib.Path(ort.__file__).parent/"capi"
ctypes.CDLL(str(lib/"libonnxruntime_providers_shared.so"),mode=ctypes.RTLD_GLOBAL)
ctypes.CDLL(str(lib/"libonnxruntime_providers_cuda.so"))
print("CUDA12.8 torch and CUDA EP shared library load verified, no GPU execution")
PY
python -m unittest -v test_bench
python fetch.py
if [[ "${1:-}" == "--prepare-only" ]]; then exit 0; fi
for model in v2-lite v1 isnet; do
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python -u synthetic_bench.py --model "$model" --device cpu --cases 1 --warmups 0 --out "cuda-image-cpu-$model.json"
done
