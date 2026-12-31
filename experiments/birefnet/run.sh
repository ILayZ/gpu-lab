#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
[[ $# -eq 2 && "$1" == cuda ]] || exit 2
GPU="$2"
mkdir -p results
export PIP_DISABLE_PIP_VERSION_CHECK=1 PYTHONUNBUFFERED=1
python resources.py "$GPU" results/resources.json
nvidia-smi --query-gpu=timestamp,name,driver_version,memory.total,memory.used,utilization.gpu,power.draw,temperature.gpu --format=csv,noheader,nounits -l 1 >results/gpu.csv &
MON=$!
trap 'kill "$MON" 2>/dev/null || true; wait "$MON" 2>/dev/null || true' EXIT
bash preflight-cuda.sh --prepare-only >results/install.log 2>&1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
failed=0
for model in v2-lite v1 isnet; do
    if python -u synthetic_bench.py --model "$model" --device cuda --cases 6 --warmups 3 --rounds 3 --out "results/$model.json"; then
        printf "model=%s exit=0\n" "$model"
    else
        rc=$?; printf "model=%s exit=%s\n" "$model" "$rc"; failed=1
    fi
done
if ! python validate.py results "$GPU"; then failed=1; fi
exit "$failed"
