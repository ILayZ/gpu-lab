#!/usr/bin/env bash
# Run only in a disposable environment. No credentials/model/game data.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
mkdir -p results
MODE="${1:-gpu}"
case "$MODE" in gpu|cpu-smoke|cuda-build) ;; *) exit 2;; esac
if [[ "$MODE" == cuda-build ]]; then export CUDA_VISIBLE_DEVICES=""; else export CUDA_VISIBLE_DEVICES=0; fi
export PIP_DISABLE_PIP_VERSION_CHECK=1
export DEBIAN_FRONTEND=noninteractive
stage() { printf '%s,%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$1" >> "$HERE/results/stages.csv"; }
stage start
if [[ "$MODE" == gpu ]]; then
    # GPU load over time; the controller copies results/ while this runs.
    nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,temperature.gpu,power.draw,power.limit,clocks.sm,clocks.mem,pstate \
        --format=csv -l 5 > results/gpu-telemetry.csv 2> results/gpu-telemetry.err &
    SMI_PID=$!
    trap 'stage end; kill "$SMI_PID" 2>/dev/null || true; wait "$SMI_PID" 2>/dev/null || true' EXIT
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > results/gpu.csv
    nvcc --version > results/nvcc.txt
    python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==1 and "RTX 4090" in torch.cuda.get_device_name(0)'
fi
# Lium uses a root disposable container; CI may use sudo.
if [[ "$(id -u)" == 0 ]]; then SUDO=(); else SUDO=(sudo); fi
"${SUDO[@]}" apt-get update -qq
"${SUDO[@]}" apt-get install -y --no-install-recommends git build-essential ninja-build python3-dev libvulkan-dev > results/apt.log 2>&1
# The Lium devel tag contains nvcc but not all linker development libraries.
# CUDA 12.6 NVRTC debug compilation failed in run 52796707348 (upstream #39).
# Pin the supported 12.8.1 toolkit and all compiler/linker/header components.
if [[ "$MODE" != cpu-smoke ]]; then
    CUDA_ROOT=/usr/local/cuda-12.8
    CUDA_LIB="$CUDA_ROOT/targets/x86_64-linux/lib"
    "${SUDO[@]}" apt-get install -y --no-install-recommends \
        cuda-nvcc-12-8=12.8.93-1 libnvjitlink-12-8=12.8.93-1 libnvjitlink-dev-12-8=12.8.93-1 \
        cuda-nvrtc-12-8=12.8.93-1 cuda-nvrtc-dev-12-8=12.8.93-1 \
        cuda-driver-dev-12-8=12.8.90-1 cuda-cudart-dev-12-8=12.8.90-1 cuda-cccl-12-8=12.8.90-1 \
        > results/apt-cuda.log 2>&1
    export CUDA_HOME="$CUDA_ROOT"
    export PATH="$CUDA_ROOT/bin:$PATH"
    export LD_LIBRARY_PATH="$CUDA_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    "$CUDA_ROOT/bin/nvcc" --version > results/nvcc.txt
    grep -q 'V12\.8\.93' results/nvcc.txt
    python -c 'import torch; assert torch.version.cuda == "12.8", torch.version.cuda'
    test -f "$CUDA_LIB/libnvJitLink.so"
    test -f "$CUDA_LIB/libnvrtc.so"
    test -f "$CUDA_ROOT/include/nvJitLink.h"
    dpkg-query -W 'cuda-nvcc-12-8' 'libnvjitlink*12-8' 'cuda-nvrtc*12-8' 'cuda-driver-dev-12-8' 'cuda-cudart-dev-12-8' 'cuda-cccl-12-8' > results/cuda-packages.txt
    stage nvrtc-witness
    timeout 60 python nvrtc_probe.py --cuda-root "$CUDA_ROOT" > results/nvrtc-witness.log 2>&1
fi
python -m pip install cmake==3.31.6 tomli==2.2.1 pyproject-metadata==0.9.1 packaging==24.2 scikit-build-core==0.11.6 > results/cmake-install.log 2>&1
PIN=21f674951c68888045c824b5b981e158975f9e90
ENGINE=b46e6ab782cfd06956c35cb2ae42351a3fb5f38c
git init -q upstream
git -C upstream remote add origin https://github.com/shacklettbp/madrona_escape_room.git
git -C upstream fetch --depth 1 origin "$PIN" > results/clone.log 2>&1
git -C upstream checkout --detach "$PIN" >> results/clone.log 2>&1
git -C upstream submodule update --init --recursive --depth 1 --jobs 4 >> results/clone.log 2>&1
[[ "$(git -C upstream rev-parse HEAD)" == "$PIN" ]]
[[ "$(git -C upstream/external/madrona rev-parse HEAD)" == "$ENGINE" ]]
git -C upstream submodule status --recursive > results/submodules.txt
if grep -qE '^[-+U]' results/submodules.txt; then exit 1; fi
if [[ "$MODE" == cpu-smoke ]]; then
    CUDA_FLAGS=(-DMADRONA_DISABLE_CUDA=ON)
else
    CUDA_FLAGS=(-DMADRONA_REQUIRE_CUDA=ON "-DCUDAToolkit_ROOT=$CUDA_ROOT" "-DCUDA_NVJITLINK_LIBRARY=$CUDA_LIB/libnvJitLink.so")
fi
stage configure
cmake -S upstream -B upstream/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DMADRONA_REQUIRE_PYTHON=ON -DCMAKE_EXPORT_COMPILE_COMMANDS=ON "-DPython_EXECUTABLE=$(command -v python)" "${CUDA_FLAGS[@]}" > results/configure.log 2>&1
# Restrict parallelism to avoid OOM on the 31 GB node.
if [[ "$MODE" != cpu-smoke ]]; then
    stage nvrtc-source-compile
    timeout 240 python nvrtc_probe.py --cuda-root "$CUDA_ROOT" --commands upstream/build/compile_commands.json > results/nvrtc-sources.log 2>&1
fi
stage build
cmake --build upstream/build --target madrona_escape_room --parallel 4 > results/build.log 2>&1
# Upstream's pinned editable backend only redirects Python imports to the
# already-built CMake extension; it does not rebuild or choose a CUDA mode.
python -m pip install --no-build-isolation --no-deps -e upstream > results/install.log 2>&1
if [[ "$MODE" != cpu-smoke ]]; then
    EXT="upstream/build/madrona_escape_room$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
    test -f "$EXT"
    readelf -d "$EXT" > results/cuda-link.txt
    grep -q 'libnvJitLink.so.12' results/cuda-link.txt
    grep -q 'libnvrtc.so.12' results/cuda-link.txt
    ldd "$EXT" > results/cuda-ldd.txt
    # The driver is deliberately absent on the free runner. Never load a
    # driver stub or claim that compiling on CPU validates GPU execution.
    if [[ "$MODE" == cuda-build ]]; then
        if grep 'not found' results/cuda-ldd.txt | grep -vE '^[[:space:]]*libcuda\.so\.1[[:space:]]*=> not found$'; then exit 1; fi
        printf 'CUDA 12.8 NVRTC witness, real source TUs and extension compile/link passed; GPU execution not tested\n' > results/cuda-build.ok
        exit 0
    fi
    if grep -q 'not found' results/cuda-ldd.txt; then exit 1; fi
fi
python -c 'import madrona_escape_room, torch; print(torch.__version__)' > results/versions.txt
if [[ "$MODE" == cpu-smoke ]]; then
    timeout 90 python bench.py --backend cpu --worlds 2 --steps 10 --repeats 1 --output results/cpu-2.json
    exit 0
fi
# Independent processes release simulator GPU memory after each size.
# CPU and GPU share seed/action schedule and matched sizes.
# Mandatory CUDA smoke, never fall back to CPU. Reuse kernels only within this exact build.
export MADRONA_MWGPU_KERNEL_CACHE="$HERE/mw-kernel-cache"
export MADRONA_BVH_KERNEL_CACHE="$HERE/bvh-kernel-cache"
stage gpu-smoke
timeout 300 python bench.py --backend gpu --worlds 1 --steps 10 --repeats 1 --output results/gpu-smoke.json > results/gpu-smoke.log 2>&1
stage cpu-bench
for n in 1 64 256; do
    timeout 120 python bench.py --backend cpu --worlds "$n" --output "results/cpu-$n.json" > "results/cpu-$n.log" 2>&1 || { echo "CPU $n failed" >> results/failures.txt; }
done
stage gpu-bench
for n in 1 64 256 1024 4096 8192; do
    if ! timeout 120 python bench.py --backend gpu --worlds "$n" --output "results/gpu-$n.json" > "results/gpu-$n.log" 2>&1; then
        echo "GPU $n failed; stop increasing batch" >> results/failures.txt
        break
    fi
done
stage render
# Optional renderer. Fixed 64x64 from this pinned binding; no claim about full-res.
if [[ -f results/gpu-256.json ]]; then
    export MADRONA_MWGPU_KERNEL_CACHE="$HERE/render-mw-kernel-cache"
    export MADRONA_BVH_KERNEL_CACHE="$HERE/render-bvh-kernel-cache"
    for n in 64 256 1024; do
        if ! timeout 240 python bench.py --backend gpu --render --worlds "$n" --output "results/render-$n.json" > "results/render-$n.log" 2>&1; then
            echo "Render $n failed; stop increasing batch" >> results/failures.txt
            break
        fi
    done
fi
for n in 1 64 256; do
    test -f "results/cpu-$n.json" && test -f "results/gpu-$n.json" || exit 1
done
test -f results/gpu-smoke.json
