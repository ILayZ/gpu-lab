#!/usr/bin/env bash
# Free check of the small image, no GPU: check.sh IMAGE
set -euo pipefail
image=$1; here=$(cd "$(dirname "$0")/.." && pwd); tmp=$(mktemp -d); pod=small-image-check-$$
trap 'docker rm -f "$pod" >/dev/null 2>&1 || true; rm -rf "$tmp"' EXIT

echo "== what the provider looks for"
[[ $(docker image inspect "$image" --format '{{index .Config.Labels "lium.volume_encryption.enable"}}') == 1 ]]
# What a node has to pull: the compressed layers.
docker save "$image" -o "$tmp/image.tar"
python3 -I - "$tmp/image.tar" <<'PY'
import gzip, json, sys, tarfile
LIMIT = 1_000_000_000
with tarfile.open(sys.argv[1]) as t:
    total = 0
    for name in json.load(t.extractfile("manifest.json"))[0]["Layers"]:
        size, raw = t.getmember(name).size, t.extractfile(name)
        packed = raw.read(2) == b"\x1f\x8b"; raw.seek(0)
        if not packed:
            class Count:
                n = 0
                def write(self, b): self.n += len(b); return len(b)
                def flush(self): pass
            out = Count()
            with gzip.GzipFile(fileobj=out, mode="wb", compresslevel=1) as z:
                while block := raw.read(1 << 22): z.write(block)
            size = out.n
        total += size
print(f"compressed {total/1e9:.2f} GB")
sys.exit(total > LIMIT)
PY
rm "$tmp/image.tar"

echo "== pod start and SSH login"
ssh-keygen -q -t ed25519 -N '' -f "$tmp/key"
docker run -d --name "$pod" --device /dev/fuse --cap-add SYS_ADMIN --security-opt apparmor=unconfined -p 127.0.0.1::22 "$image" >/dev/null
docker exec -i "$pod" bash -c 'umask 077; mkdir -p /root/.ssh; cat >/root/.ssh/authorized_keys' <"$tmp/key.pub"
port=$(docker port "$pod" 22/tcp | head -1); port=${port##*:}
pod_ssh() { ssh -F none -i "$tmp/key" -p "$port" -o BatchMode=yes -o ConnectTimeout=3 -o StrictHostKeyChecking=no -o UserKnownHostsFile="$tmp/known" -o LogLevel=ERROR root@127.0.0.1 "$@"; }
for _ in $(seq 20); do pod_ssh true 2>/dev/null && break; sleep 1; done
pod_ssh 'python3 -c "import sys,tarfile; assert sys.version_info>=(3,12)"; command -v curl timeout sha256sum tar >/dev/null; echo login ok'

echo "== encrypted volume, as gocryptfs mounts it"
pod_ssh 'set -e; mkdir -p /tmp/cipher /root/volume; echo pass >/tmp/pw; gocryptfs -q -init -passfile /tmp/pw /tmp/cipher
  gocryptfs -q -passfile /tmp/pw /tmp/cipher /root/volume; grep -q " /root/volume .* fuse.gocryptfs " /proc/self/mountinfo
  echo data >/root/volume/f; [ "$(cat /root/volume/f)" = data ]; fusermount3 -u /root/volume; echo mount ok'

echo "== pinned CUDA llama.cpp: version, flags, libraries"
# The archive is fetched outside, so the container needs no network here.
(cd "$here" && python3 -I -B - "$tmp" <<'PY'
import sys; from pathlib import Path
sys.path.insert(0, "."); import bench
tag = bench.PINS["llama_tag"]; name = f"llama-{tag}-bin-ubuntu-cuda-12.8-x64.tar.gz"
bench.fetch(f"https://github.com/ggml-org/llama.cpp/releases/download/{tag}/{name}", Path(sys.argv[1]) / name, bench.PINS["binaries"][name], 240, bench.RUNTIME_BYTES)
PY
)
docker exec "$pod" mkdir -p /root/check/work
docker cp -q "$tmp"/llama-*.tar.gz "$pod":/root/check/work/
for f in bench.py pins.json tasks.json; do docker cp -q "$here/$f" "$pod":/root/check/; done
pod_ssh 'cd /root/check && python3 -I bench.py --cuda-runtime-preflight'
