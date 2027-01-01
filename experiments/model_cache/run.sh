#!/usr/bin/env bash
set -euo pipefail
umask 022
cd "$(dirname "$0")"
[[ ( "$1" == marker || "$1" == fill ) && "$2" =~ ^[0-9]+$ ]]
exec python3 -I fill.py "$1" "$2"
