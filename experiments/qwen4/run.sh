#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
[[ "$1" == cuda && "$2" =~ ^[0-9]+$ ]]
exec python3 -I bench.py --run "$2"
