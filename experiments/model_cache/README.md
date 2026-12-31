# GPU Lab model cache, first free phase (#47)

Qwen4's verified cold run spent 1021.46s transferring and checking the
32,897,838,496 bytes of GGUF, versus ~10s answering. At $0.31/h,
this accounts for roughly $0.088 of $0.0937. Goal: no HF download while
a GPU is billed for repeat workloads.

Model manifest and a bounded byte pipeline only; **no live provider
calls or volume creation**, no rental configuration changes. The callback
transport is deliberately injected and tested with mocks. Use:

    python3 -m unittest -v test_cache
    python3 cache.py --pins ../qwen4/pins.json

Lium official new Volume uses object storage at /mnt, not an actual
local SSD. Upload without a pod using the documented multipart API.
[Docs](https://docs.lium.io/pod-users/volumes).
The public OpenAPI VolumeUploadResponse was checked 31 Dec 2026:
path, part_size_bytes, part_urls, complete_url (null for single), expires_at.
The provider transport must verify HTTP status and S3 multipart completion
body (HTTP 200 can contain an Error), and must not log signed URLs. Credentials
never leave the CPU side. Only exact documented public pinned sources, source
length and SHA are trusted; publish the manifest after all uploads are
verified and object listings match. Never overwrite an existing cache object
silently; an interrupted multipart is not completed, single part verified
before PUT. Limit staged bytes to 33GB; no secrets or private/gated models.

A pod must attach the approved volume during rent; copy /mnt → local
disk once while hashing, atomic publication without overwriting,
manifest exactly matches local pins. No cold Hugging Face fallback.
Never stream mutable/random-access GGUF directly from /mnt. The runner must
also impose an outer timeout to interrupt blocked object reads. Measure actual
throughput, not assume a faster network. Missing/corrupt cache means no
inference and normal cleanup. Integration with reviewed controller remains
separate. No GPU run authorization in this PR.

New volume storage at published $0.000014/GB-hour, reads/writes free:
32.9GB ≈ $0.33/month, $0.0774/7 days. Old AWS volumes may cost more and
charge egress. Before creation verify correct tariff and account eligibility,
obtain separate owner approval for cost and duration, schedule exact deletion
unless explicitly extended. No automatic top-up, new credentials or storage
retention. CPU upload can run in a protected GitHub workflow without a GPU
with pinned weights, fixed seven-day expiry receipt and no local disk
requirement for the 28GB largest shard. A/B warm GPU staging target <=5min,
compare to actual prior cold receipt and bill; actual bandwidth unknown.
