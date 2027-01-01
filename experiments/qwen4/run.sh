#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
[[ $# == 2 && ( "$1" == cuda || "$1" == cuda-cache ) && "$2" =~ ^[0-9]+$ ]]
if [[ "$1" == cuda-cache ]]; then
  exec python3 -I bench.py --run "$2" --runtime-cache
fi
exec python3 -I bench.py --run "$2"
