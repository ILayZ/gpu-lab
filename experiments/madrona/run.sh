#!/usr/bin/env bash
# Run only in a disposable environment. No credentials/model/game data.
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
mkdir -p results
MODE="${1:-gpu}"
case "$MODE" in gpu|cpu-smoke) ;; *) exit 2;; esac
export CUDA_VISIBLE_DEVICES=0
export PIP_DISABLE_PIP_VERSION_CHECK=1
export DEBIAN_FRONTEND=noninteractive
if [[ "$MODE" == gpu ]]; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv > results/gpu.csv
    nvcc --version > results/nvcc.txt
    python -c 'import torch; assert torch.cuda.is_available() and torch.cuda.device_count()==1 and "RTX 4090" in torch.cuda.get_device_name(0)'
fi
# Lium uses a root disposable container; CI may use sudo.
if [[ "$(id -u)" == 0 ]]; then SUDO=(); else SUDO=(sudo); fi
"${SUDO[@]}" apt-get update -qq
"${SUDO[@]}" apt-get install -y --no-install-recommends git build-essential ninja-build python3-dev libvulkan-dev > results/apt.log 2>&1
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
if [[ "$MODE" == gpu ]]; then CUDA_FLAGS=(-DMADRONA_REQUIRE_CUDA=ON); else CUDA_FLAGS=(-DMADRONA_DISABLE_CUDA=ON); fi
cmake -S upstream -B upstream/build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DMADRONA_REQUIRE_PYTHON=ON "-DPython_EXECUTABLE=$(command -v python)" "${CUDA_FLAGS[@]}" > results/configure.log 2>&1
# Restrict parallelism to avoid OOM on the 31 GB node.
cmake --build upstream/build --target madrona_escape_room --parallel 4 > results/build.log 2>&1
python -m pip install --no-build-isolation --no-deps -e upstream > results/install.log 2>&1
python -c 'import madrona_escape_room, torch; print(torch.__version__)' > results/versions.txt
if [[ "$MODE" == cpu-smoke ]]; then
    timeout 90 python bench.py --backend cpu --worlds 2 --steps 10 --repeats 1 --output results/cpu-2.json
    exit 0
fi
# Independent processes release simulator GPU memory after each size.
# CPU and GPU share seed/action schedule and matched sizes.
for n in 1 64 256; do
    timeout 120 python bench.py --backend cpu --worlds "$n" --output "results/cpu-$n.json" > "results/cpu-$n.log" 2>&1 || { echo "CPU $n failed" >> results/failures.txt; }
done
# Mandatory CUDA smoke, never fall back to CPU. Reuse kernels only within this exact build.
export MADRONA_MWGPU_KERNEL_CACHE="$HERE/mw-kernel-cache"
export MADRONA_BVH_KERNEL_CACHE="$HERE/bvh-kernel-cache"
timeout 300 python bench.py --backend gpu --worlds 1 --steps 10 --repeats 1 --output results/gpu-smoke.json > results/gpu-smoke.log 2>&1
for n in 1 64 256 1024 4096 8192; do
    if ! timeout 120 python bench.py --backend gpu --worlds "$n" --output "results/gpu-$n.json" > "results/gpu-$n.log" 2>&1; then
        echo "GPU $n failed; stop increasing batch" >> results/failures.txt
        break
    fi
done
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
