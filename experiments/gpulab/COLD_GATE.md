# Pre-rental transfer gate (proposal)

Owner decision, 2026-12-31: «если оно превышает некий порог, то нам нужно подготовить кэш заранее и не запускать под без этого». Related #47, #29, #27.

**No paid pod on an incomplete inventory, unknown throughput or excessive uncached download.** Defaults: 2,000,000,000 bytes OR 120 seconds OR 20% of target run time (strict greater-than). Forecast serialized transfer at 60% of measured throughput, not the advertised link speed. Explicitly classify *all* weights, wheels/system dependencies, and image layers, avoiding double counting. Include decompression/initialization separately in the overall runtime budget; these are not download time. A staged-volume read/copy and local NVMe read are separately forecast as paid time. Only documented provider pre-billing default image boot may be excluded from paid transfer, not from end-to-end startup. Cache miss/hash failure: fail and clean up, no silent HF fallback, no package downloads.

## Integration contract

This PR supplies a standalone stdlib decision function and CLI; it is **not yet wired to actual paid workflows**. Until adapters are wired and reviewed, enforce this policy manually before every paid rental. Never infer that a passing verdict authorizes cost, a rental, or any separate review requirement.

A trusted preflight adapter must construct the manifest from the exact versioned environment and model lock, exact provider/node/image scope, and fresh verified cache receipts and transfer measurements. The gate validates schema/evidence consistency but does not itself fetch or authenticate the external receipts or verify the actual contents. Do not accept user/model-generated receipts as proof. Resolve package lock and image layer sizes before payment; managed default-image free boot requires provider-specific confirmation. Local cached dependencies must be verified; if pre-installed in a verified free-boot image, account for the image bytes and document those dependencies inside its inventory lock rather than double-counting bytes. Reject stale or wrong-node evidence upstream. Recheck hashes and sizes at staging/execution; use offline mode for model/package loaders; no download fallback. A cache receipt is not a reservation. The live adapter must enforce gate pass immediately before the paid create operation and separately budget boot, transfer, validation, initialization, inference and deletion.

Manifest fields: scope, target_seconds, inventory_complete, inventory_lock_sha256 (digest of the reviewed complete inventory lock), cold_fallback_disabled, not_applicable (explicit categories with no artifacts), measured_mbps (map source to {mbps, scope, receipt}), artifacts (unique id, kind weight/dependency/image, exact bytes, pinned sha256, source cold/volume/local/provider_free). Non-cold sources additionally require proof {verified:true, sha256, bytes, scope, source, receipt}; provider_free also needs prebilling_confirmed:true and kind=image. Scope identifies the exact provider/node/image. Rates must be measured for that scope and source; no unknown rate default. All receipt identifiers in fixtures are fictitious.

CLI: `python experiments/gpulab/cold_gate.py manifest.json` emits JSON and exits 0 on passing, 2 on blocked. Unit tests: `python -m unittest discover -s experiments/gpulab -p test_cold_gate.py`.

## Current experiments

* **Qwen4:** three pinned shards in experiments/qwen4/pins.json total 32,897,838,496 bytes (32.90 GB, before dependencies). Cold is over byte threshold regardless of bandwidth. Prior real GPU run 52941643376 spent ~1021s on transfer+SHA; cache must be pre-staged and verified, then measured volume→NVMe time and model load budget must fit target. The cache's existence alone does not establish a fast path.
* **BiRefNet:** current #46 pins three weights totaling 1,205,393,517 bytes plus known GPU ORT wheel 276,971,796 bytes, subtotal 1,482,365,313 bytes. Other dependency/image bytes and measured download throughput unknown, so gate blocks, even though the subtotal is under 2GB. At target 900s the cold threshold is 120s; must account for complete environment, measure transfer and pre-stage if either threshold triggers. No estimated unknown bytes masquerading as zero.

No credentials, volume creation, rental or paid job in this PR. Independent review needed before adapter wiring and merge.
