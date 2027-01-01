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

## Candidate CPU-only live staging adapter (owner approved seven-day pilot)

Owner 31 Dec 11:17 CET explicitly approved ONE new Qwen4 cache volume
for seven days, $0.08 storage cap, no GPU. Still requires exact independent
review + owner-approved merge. The main-only protected `model-cache-stage.yml`
uses the existing Lium environment, first owner dispatch, no new key, never
a pod or payment endpoint. No paid operation on pull_request. Exact public
model revision 3491e7cd686ae33d406931faf76db98fc6cb9c06 was checked on HF metadata
(public, ungated, Apache-2.0) and all three source ranges returned exact 206.
CPU runner requests HF ranges per provider part and PUTs signed URLs without
passing a key (explicit application/octet-stream); retries only identical GET
range or PUT part on transport failure/429/5xx, at most three attempts, with
expiry/deadline checked before each part/attempt. No retry of complete or
create. Validates S3 completion and listings, commits the manifest last. Maximum object size 32,897,838,496 bytes plus a bounded
manifest ≤65KB. Current documented new volume price $0.000014/GB-hour:
≤$0.0774/7 days. The public provider API GET /v1/shared-config returns
volume_gb_hour_price_usd=0.000014 (verified 31 Dec); code requires this exact
rate and the bound before create and again before upload. The OpenAPI
VolumeResponse contains no backend/tariff field; official docs distinguish
new volumes vs legacy AWS. Create only fresh named volume, never reuse old
volume; verify current account eligibility and published terms before dispatch;
never top up automatically. Streaming part memory
bounded to 512MiB (+ bounded copies) and 45-minute preparation deadline.
Control-plane GET listings (including exact file verification) retry transient
transport/429/5xx at most three times; POST and DELETE never retry. No retry
of creation, no second pilot; on failed/ambiguous upload the always
cleanup reconciles exact unique name+description+UUID+creation time, deletes
only unattached owned volume, and confirms absence twice after deletion.
Provider allows simultaneous mounts, so do not trust singular volume.pod
null alone: check the complete account-visible GET /pods list for exact
volume ID, fail closed on unknown records. The rent key sees only its
own pods, so this check always uses the separate read key. All staging, consumer rentals and
purge must use the same serialized group; do not attach manually during
cleanup.
After creation `wait_ready` polls only GET /volumes/{id}/files, every 3 seconds
for at most 60, until it answers 200. That one deadline covers every request,
retry, listing and pause; a 200 after it does not start an upload. Only there a 404 means "not yet", and only
while the volume stays in our listing; a missing route, 403 or a 404 anywhere
else fails at once. Uploads start once, after that 200. The receipt records
`failed_in`, `error` and `cleanup_error` as method, path without ID, status and
one of `route_missing`, `volume_not_found`, `unclassified`; provider text is
never copied.

**Three keys, three roles.** `ROLES` in `stage_lium.py` lists every
request the program can send:

| Role | Secret | Requests | Where |
|---|---|---|---|
| upload | `LIUM_CACHE_UPLOAD_READ_MANAGE_KEY` (Read and Manage, whole account) | create a volume, start an upload | job `stage` |
| read | `LIUM_CACHE_ACCOUNT_READ_KEY` (Read, whole account) | list volumes, their files and pods | all three jobs |
| manage | `LIUM_CACHE_MANAGE_KEY` (Manage) | DELETE one volume | jobs `cleanup`, `purge` |

Lium's Manage scope can also change or delete other pods of the account, so both
keys with it exist only in the protected environment `lium-cache-management`. In
job `stage` the code can only create a volume and start uploads, in `cleanup` and
`purge` only send `DELETE /volumes/{id}`. A job that finds a Lium secret it does
not need, the rental key included, stops. The code cannot check that the read key
really sees the whole account; that was checked once in the dashboard.

`cleanup` runs after every `probe` and after a failed or cancelled `stage`. It gets the receipt without
keys and deletes at most once, and only the volume whose ID, name, description,
run and exact creation time match and that no pod of the account uses. Only a
receipt still in state `checking`, written before the create request, proves that
nothing was created; a lost receipt or an empty listing does not. An independent
check of the dashboard stays necessary for every real run. `purge` does the
same after seven days with the receipt of a successful run. Every other case
records `unconfirmed` with the reason in `cache-cleanup.json` and asks the owner
to look in the dashboard. Run 53035080283 used both keys: the failed volume was
deleted and the owner's dashboard showed nothing left.

**Why four runs got 404.** Lium support, 2027-01-01: file requests need the Read
scope and account-wide pod visibility, an upload also Rent or Manage. The rental
key has Read but sees only its own pods (runs 52963457725, 53035080283 and
53107491973); the Manage key sees the whole account but has no Read (53113852692).
A new volume needs no pod and no waiting, and new volumes have no charge per GB
transferred. Probe run
53123237118 with the new key uploaded the 60 bytes and got a listing. It stopped
because the listing had two entries instead of one; the volume was deleted. The
second entry was not recorded. An empty entry for the file's own folder, usual in
object storage, is now accepted; any other one still stops the run and is
described by its relation to our path and its size, without its name.

**Probe run.** Action `probe` with the sentence `probe Lium volume upload 60
bytes max $0.01 then delete` does only the first part of `stage`: one new volume,
one 60 byte file, its exact size in the listing. It reads no weights, its receipt
ends as `probed`, which no consumer accepts, and `cleanup` deletes the volume
after success as well as after failure. It tests the same keys and requests the
real run uses, creation included.

**A few bytes first.** The first two failed runs asked an empty new volume for its files
and got only 404, so no upload was ever tried. Now `stage` uploads
`upload-probe.txt` next to the weights and waits up to 60 seconds until the
listing shows exactly that file and no folder. Then the volume's identity and
account-wide detachment are checked again. Any failure stops before the 33 GB.
The probe stays on the volume, outside the manifest. In the receipt
`total_bytes` is weights plus manifest, the number the Qwen4 job compares;
`stored_bytes` adds the probe and is what Lium bills. Weights are not
checked for absence first, because each has its own folder and an unknown folder
may answer 404; the listing after each upload still must show the exact size.
That this order works at Lium is not proven. Unknown answers are described only
with field names and words from fixed lists.


## Filling the volume from a rented pod

Four runs could not use Lium's file API for a listed volume: 404 "Volume not
found" (last one 53113852692). The cause was the keys, so
this is only the fallback if the upload still fails. Action `fill` uses a pod
with the volume at `/mnt`:

1. A free quote. Without a usable pod nothing is created.
2. `stage_lium.py create` makes the empty volume, with the rental key.
3. `lium_job.py --cache-fill` rents one cheap pod with this volume and no other,
   with the same quote, identity, price, time limit and removal checks as every
   other rental here. Right before the quote and the rent request it reads with
   the account-wide Read key that the volume is this run's and that no pod of the
   account uses it. The pod gets no credential.
4. **Two phases on the same pod.** `run.sh marker` requires a real mount and a
   new volume, writes and re-reads 512 known bytes. The controller then waits up
   to 90 seconds until Lium's file listing, read with the Read key on the runner,
   shows exactly that file and size. A 404, another size or any other answer ends
   the rental before a byte of the weights is requested.
5. `run.sh fill` needs that file, removes it, checks that it is gone and only then
   downloads the three pinned files. It hashes every byte while writing, re-reads both ends and
   writes the manifest last. After 90 seconds it stops if the measured speed
   cannot finish in time.
6. The pod is removed. `stage_lium.py seal` compares its report with the pins,
   checks that no pod of the account uses the volume and requires Lium's file
   listing with the exact sizes. Any other answer, a 404 included, never becomes
   `ready`.
7. Any failure leaves `failed`, and the separate `cleanup` job deletes the volume.

| Action | Confirmation |
|---|---|
| `fill-quote` (free, creates nothing) | `quote only Qwen4 cache fill RTX 3060 secure 1h max $0.20` |
| `fill` | `fill Qwen4 cache RTX 3060 secure 1h max $0.20 volume 7d max $0.08 total max $0.28` |

Worst case $0.28: $0.20 rental and $0.08 storage. Limits: price at most $0.20/hour, one rental, provider end after one hour,
removal scheduled at 54 minutes, at least 300 Mbps advertised in both directions, the 6.5 GB image reported as
already on the node (checked before the rent request), 8 minutes to start.
Not proven before a real run: that the mount keeps a 28 GB file, its speed,
that closing a file means the bytes are stored, and that the file listing works
after a pod has written. If it does not, the rental ends within minutes. Lium's volume page (31 December) says reads and writes
are free for volumes created since 30 December; no bill confirms it yet. Owner approval is needed each time.

## Notes for every live run

Poll delayed create listing six times; absence after ambiguous create is
UNCONFIRMED and fails cleanup, not a proof of no volume. Artifact is a redacted
volume UUID/name/source run/deadline receipt, no signed URLs/keys. If failed
with possible volume, resolve account state, do not repeat.

The storage lease has no documented provider TTL. Before dispatch arrange a
durable external check: monitor exact new volume, upon success schedule exact
purge at created_at+7 days (retry verified same-ID cleanup up to budget buffer,
alert early on any blocker). The purge workflow requires exact receipt UUID
and source run, verifies ownership, expiry and unattached status; no broad
cleanup, no prefix-only deletion and no deletion if attached. Do not retain
beyond expiry unless explicitly extended. Final storage costs may settle later.
Do not start if no verified cleanup capability. Actual transfer speed and
provider transfer wire semantics still unverified until real CPU upload; no GPU
test authorized by this approval. Cache-only pod materialization and pre-rent
uncached artifact/time threshold manifest remain separate integration work.


## Runtime-only append to the existing Qwen4 pilot (CPU)

The successful weight staging run **53128873066** (artifact **18397149576**)
created volume `591960e6-9279-4943-be4f-b36b2b3b7d9a`, expiry
`2027-01-08T10:59:25.216069+00:00`. Its sealed weight manifest and 32,897,839,722
stored bytes (including 60-byte probe) remain unchanged. The owner asked to
cache the runtime as well under the same aggregate $0.08 seven-day cap.

The free, separately protected `qwen4-runtime-cache-preflight.yml` workflow runs first on the exact main commit. Its confirmation is:

    preflight Qwen4 runtime 591960e6-9279-4943-be4f-b36b2b3b7d9a source run 53128873066 read only no GPU

It receives only the existing Read key, downloads the exact original receipt, checks complete inventory, detachment, expiry and tariff, and performs no upload, mutation, creation, or deletion. Its successful read step on the same main SHA is required before append. A skipped preflight job does not count. Read-only preflight does not consume any append attempt; the append repeats these exact checks immediately before the first POST. Failures report fixed validation text, bounded inventory shape without object names, or sanitized HTTP status/reason; arbitrary exceptions expose only type. An append dispatch is still one-shot, even if it ended before upload.

The separate `qwen4-runtime-cache.yml` workflow accepts only this exact source
and volume and a single main-only manual dispatch. The explicit sentence is:

    append Qwen4 runtime 591960e6-9279-4943-be4f-b36b2b3b7d9a source run 53128873066 within $0.08 7d no GPU

It checks the immutable original GitHub Actions run and artifact ID and refuses
a second workflow dispatch (including prior failed/ambiguous attempts). Existing
read/upload role keys are available only in the append step, in the same protected
environment and rental concurrency group. The public 244,927,963-byte llama.cpp
b13816 CUDA12.8 archive is downloaded to the CPU runner and hashed before any
provider upload. Only the exact public GitHub release URL and approved GitHub
asset HTTPS redirect hosts are accepted.

Before a write, verify the original weight receipt against pins, exact account
listing/identity/detachment, complete known inventory excluding any runtime
folder, unchanged tariff and expiry. The [official listing docs](https://docs.lium.io/pod-users/volumes)
state names are relative to /mnt, one folder level per response, and an empty
prefix lists top level. All known ancestor prefixes must enumerate each
expected direct folder/file; a folder basename is accepted only if it resolves
unambiguously to an expected directory, zero-byte markers only for known
ancestors. Unexpected data or pagination blocks the run. The archive is stored at a separate
content-addressed runtime path beneath the existing model revision; its canonical
runtime manifest is uploaded only after the archive is uploaded and independently
listed with the exact size. The original weights manifest is never rewritten.
The aggregate upper bound is 33,142,768,398 bytes, **$0.077951791272096** at the
published tariff for seven days (conservative: runtime is added after creation).
No new volume, no rental, no paid inference, no added keys, no create/delete and
no expiry extension. Each presign/PUT/completion and manifest write is attempted
once. Read-only listing may wait for eventual consistency. A failed/ambiguous
append is recorded without deleting the original volume or resubmitting a write;
inspect the exact volume independently. The same original expiry cleanup applies.

A separate runtime receipt and the mounted canonical marker must prove the
runtime archive before a runtime-cache-ready consumer can start. The consumer
copies and hashes the mounted archive, and cannot fall back to a GitHub download.
This PR does not yet activate a paid consumer; the controller/runner integration
and cold-transfer gate are reviewed separately. Free mock/CPU tests only until
an exact independent review and protected-main owner dispatch.
