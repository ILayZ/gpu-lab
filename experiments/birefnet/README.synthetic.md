# BiRefNet-V2-lite vs BiRefNet v1 and IS-Net — #44

Original synthetic diagnostic with six fixed RGB masks (1024x1024; hole,
gear, limbs, perforated slab, spokes, and cutouts). All three real original
checkpoints are used: no authored DIS5K photos, no game frames / external
training or new provider calls. No claim about real-image generalization or
independent paper reproduction. Paper: https://arxiv.org/abs/2611.11272.
DIS5K terms PDF requires registration/signature; no acceptance or download
of dataset images is authorized here. The original academic IS-Net weight
is linked under the wrong label in upstream README: author Drive ID
1klUkUnQFAxPdFu9XE3Vhnn-e72CVz6oM actually returns isnet.pth (176597693
bytes). The other ID returns isnet-general-use.pth, not used. ISNet SHA is
our local computed pin, not a publisher checksum; HF two model hashes
matched publisher LFS SHA. Only model code files needed for inference are
retrieved from pinned upstream revisions, verified before importing.
ISNet load uses strictly weights_only=True with strict model state checks.

From this directory in a fresh Python 3.12 environment:

    python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0+cpu torchvision==0.26.0+cpu
    python -m pip install -r requirements-cpu.txt
    python -m unittest -v test_bench
    python fetch.py
    for m in v2-lite v1 isnet; do
      HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 python synthetic_bench.py --model "$m" --out "$m.json"
    done

Run each model separately, same deterministic input IDs; check all input
hashes, same 1024 resolution and four CPU threads. V2-lite uses official
FP32 ONNX graph with ONNXRuntime, v1 and ISNet use original PyTorch.
V1/V2 use ImageNet normalization; ISNet original RGB /255 minus .5 and
per-image minmax on its sigmoid output. This is a practical
end-to-end comparison of these implementations, not a same-runtime
comparison of architecture latency. IoU, MAE and boundary-F1 with
2px Euclidean tolerance are fixed synthetic diagnostics. p50/p95
include input preprocessing, forward and output transfer, not metric
calculation; one warmup + six timed images. CPU smoke is not GPU proof.

The explicit CUDA backend in synthetic_bench is not yet a paid GPU
workflow. CUDA EP must be real and reject CPU fallback; runtime, driver,
device, VRAM and full resident disk/RAM must be verified before spending.
Use common reviewed CUDA 12.8 image when compatible; ONNXRuntime >=1.27
PyPI GPU defaults to CUDA 13, so don't blindly install matching CPU
version in CUDA 12.8. See https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.
Current generic GPU Lab controller is mock-only; legacy live jobs are
workload-specific, reserves full hour. Don't call ALoMa/Qwen/Madrona jobs
with this workload or claim a hard 15-minute bill before provider supports
a hard deadline. Proposed price <= $0.30/h, 15 minutes max ($0.075) must
be enforceable before launch; no paid entrypoint in this PR. No merges or
rentals authorized by this branch.

Candidate CUDA image preflight: exact earlier ALoMa CUDA12.8 image
daturaai/pytorch@sha256:a9df49132bd7bc9b39a4df4a77c3f33f02deac626927f3ffd7a92de186523e3a.
ORT 1.26.0 CPU successfully ran case 0 (IoU 0.996862, identical to
1.32.0 thresholded), GPU package exact cp312 Linux wheel SHA from PyPI
3c01119ed4d9449d60367fa8ccffcd02bd3fe736754284e4b198d131f54edad6.
CUDA-image job installs and verifies the exact wheel and CUDA provider
shared libraries, then actual CPU one-case rehearsals of all 3 models in
that image. No GPU proof is claimed, no rental workflow present.
