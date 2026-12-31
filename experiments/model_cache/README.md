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
volume ID, fail closed on unknown records. The CI key sees only its own
pods, so with that key this is not an account-wide proof. All staging, consumer rentals and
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

**No automatic deletion for now.** `ACCOUNT_WIDE_PROOF` is off: the CI key sees
only its own pods and lacks the Manage scope, so cleanup and purge stop before
DELETE, record `unconfirmed` and ask the owner to delete the volume in the
dashboard. Running purge afterwards confirms that the volume is gone. Older
text here about automatic removal applies only once a reviewed change adds a
verified account-visible read credential.

 Why run 52963457725 got its 404 is not known yet: this wait tests
one explanation. Its 403 is explained: deleting a volume needs a key with the
Manage scope, which the CI key does not have, so after a failure the owner must
delete the volume in the dashboard until a separate decision about keys.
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
