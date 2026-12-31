#!/usr/bin/env bash
# Run only inside the reviewed CUDA12.8 image, actual GPU proof is separate.
set -euo pipefail
cd "$(dirname "$0")"
[[ $# -eq 0 || ( $# -eq 1 && "$1" == "--prepare-only" ) ]] || exit 2
python - <<'PY'
import torch,torchvision,importlib.metadata as md
assert md.version("requests")=="2.34.2" and md.version("PyYAML")=="6.0.3"
assert torch.__version__=="2.11.0+cu128",torch.__version__
assert torchvision.__version__=="0.26.0+cu128",torchvision.__version__
assert torch.version.cuda=="12.8",torch.version.cuda
PY
wheel_dir=$(mktemp -d)
trap 'rm -rf "$wheel_dir"' EXIT
python fetch_wheels.py "$wheel_dir"
python -m pip uninstall -y onnxruntime onnxruntime-gpu
# All necessary wheels are exact, verified and local. No resolver/network.
python -m pip install --no-deps --no-index "$wheel_dir"/*.whl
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
