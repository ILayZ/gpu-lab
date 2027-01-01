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

The explicit CUDA backend was first rehearsed without paid GPU
execution. CUDA EP must be real and reject runtime fallback; runtime, driver,
device, VRAM and full resident disk/RAM must be verified before spending.
Use common reviewed CUDA 12.8 image when compatible; ONNXRuntime >=1.27
PyPI GPU defaults to CUDA 13, so don't blindly install matching CPU
version in CUDA 12.8. See https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.
Current generic GPU Lab controller is mock-only; legacy live jobs are
workload-specific, reserves full hour. Don't call ALoMa/Qwen/Madrona jobs
with this workload or claim a hard 15-minute bill before provider supports
a hard deadline. Proposed price <= $0.30/h, 15 minutes max ($0.075) must
be reviewed before launch; the subsequently added candidate live entrypoint
is documented below. No merges or rentals authorized by this branch alone.

Candidate CUDA image preflight: exact earlier ALoMa CUDA12.8 image
daturaai/pytorch@sha256:a9df49132bd7bc9b39a4df4a77c3f33f02deac626927f3ffd7a92de186523e3a.
ORT 1.26.0 CPU successfully ran case 0 (IoU 0.996862, identical to
1.32.0 thresholded), GPU package exact cp312 Linux wheel SHA from PyPI
3c01119ed4d9449d60367fa8ccffcd02bd3fe736754284e4b198d131f54edad6.
CUDA-image job installs and verifies the exact wheel and CUDA provider
shared libraries, then actual CPU one-case rehearsals of all 3 models in
that image. No physical GPU proof is claimed; the candidate protected rental workflow below is not approved to run.

## Candidate live adapter: owner-approved ONE run, 15-minute target
The existing hardened Lium controller is reused with new explicit SKU/tier,
single named rent, 12 GB advertised VRAM, ~16 GiB actual RAM and 20 GB
free disk, >=200 Mbps download, CUDA12.8 compatible Ampere/Ada only.
Public whole-node RAM/free disk checked per GPU and the native quote must
confirm the **selected** executor (not unvalidated alternatives). The
operator first chooses the cheapest suitable advertised model/tier globally
and obtains a free native quote on reviewed main; no geography restriction.
Paid job re-resolves quote, binds exact node, no repeat paid attempt.
At rent-time provider TTL minimum 1h; cap $0.30/h with cent tolerance
guard; schedule removal at 14 min from POST, workload deadline 12 min
and boot <=5 min, unconditional cleanup and separate always cleanup.
Estimated target spend <=$0.075, technical one-hour reserve $0.30;
actual invoice remains authoritative. No backup/volume/migration/ports.
The exact protected main workflow requires owner dispatch, first attempt,
explicit GPU SKU/tier and confirmation. Owner's budget is per task, not
blanket authorization. Free quote and account/daily spend check before paid
dispatch; never assume shared daily $1 is permission. No auto-rent.
Actual resources (GPU name / VRAM, count / CUDA device probe, cgroup RAM,
disk) checked before download, pinned image and wheels verified again,
3 warmups/3 repetitions over same 6 images each. ORT on CUDA permits
planned CPU shape/index ops but disables run-time fallback. Timings use
an unprofiled session; release it, then use a separate one-forward profiling
session to verify placement, reject CPU heavy compute and missing CUDA kernels;
Torch captures actual GPU allocations. All three models are attempted even
if one fails; failed/partial diagnostic receipts are retained and rejected
by the validator. Reports and GPU samples (including power and temperature) validated
and snapshotted under existing controller. Exact CUDA image/actual physical
run remain separate: CI cannot prove the device path.

## Owner cold-transfer gate (31 Dec 11:18 CET)
Latest actual free CUDA image logs listed 21 wheel files; PyPI metadata
for exact filenames verified sizes+SHA: total 360031261 bytes. Frozen source
files and three weights 1205503839 bytes, combined 1565535100 bytes
(~1.566GB). Locked URL/hash/size wheel download + local no-deps/no-index
installation removes unbounded package resolution on a paid GPU. Confirm
base template exact pinned CUDA image and preinstalled dependencies. The
controller verifies both manifests before provider API, caps above at 2GB,
uses 60% of measured catalog download throughput, rejects unknown or >120s
or >20% target runtime. 200Mbps minimum yields ~104.4s conservative
transfer; cheapest RTX3060 model selected only after exact free quote.
If the provider template cache is not verified, even if it is the standard
Fast Deploy image, do not rent under this cold limit. Volume
stage still takes real time.

Public default-image lookup for Braham RTX3060 driver 615.71.09
used full NVIDIA GeForce RTX 3060 SKU; provider returned default CUDA13.0.2
PyTorch2.12 image (9.13GB), not our validated CUDA12.8 6.491GB template.
The native quote and paid entrypoint demand authenticated deployment-estimate
for every image before any named rent (default metadata alone, including
pre_pull=False, is not proof). It must give the exact template size, a
non-slow machine and an estimate <=120s; otherwise fail closed without rent.
Without a cached image that is a refusal too, unless the launch names the
exception the owner gave for one rental on 2027-01-01: `image_start: owner exception 120s` and a confirmation ending in
` image exception 120s`. Quote 53151385888 had refused a node with 60s. The
paid pull is then recorded and bounded by the 5 minute boot limit. Every
secure launch asks again right before the rent request and passes gate #49:
1.57 GB at 60% of the catalogue speed, 300s boot, 240s work and 180s cleanup
have to fit into 900s. The 240s are our plan, not a measurement.
Provider cached indication is not a permanent guarantee; physical boot
deadline still enforced. If no qualifying node, validate the actual
default CUDA13 image separately instead of relaxing owner threshold.

## Secure exact-node quote (candidate follow-up)
The native dry run 52955024931 selected a node below 200 Mbps even though
min_download_mbps=200 was requested, while one catalogue node qualified.
For Secure BiRefNet only, use the documented authenticated read-only
GET /executors/{id}/quote?hours=1&gpu_count=1&template_id=... for up to
three qualifying nodes, check exact identity/count/one-hour compute lines
and total, pod RAM and both disk allocations, then exact image start
preflight and fresh named rental with existing price/TTL/cleanup guards.
Quote is not a reservation or guarantee of availability. Fail closed on
missing proof, no fallback to slower nodes or tiers. Spot uses old native
path. No actual provider call or new paid run authorized by this PR.
