# GPU Lab phase B: telemetry-preserving cleanup rehearsal

Issue #14. Phase A succeeded physically on RTX 4090 (run 52802390603);
no further rental is authorized by this change.

Run locally or via the manual `GPU Lab cleanup rehearsal` workflow:

    python3 -m unittest -v experiments.gpulab.test_cleanup

All calls are mocked. No provider, GitHub API, secret or SSH calls are made.
No schedule is activated; no live cleanup endpoint or credentials are
introduced by phase B. Existing Madrona and Lumine2 jobs are unchanged.

## Guard and failure contract

- Future leases must use `gpulab-<run_id>-<HMAC marker>`. A prefix, public
  run number or provider name alone is not evidence of ownership. A
  separate protected 32-byte+ random ownership key (not the SSH key or
  provider token) is required when phase C integrates. The marker is
  bound to this repository and run number. A signed durable lease
  receipt with equivalent provenance could replace the marker, but a
  crashed runner might not have uploaded the receipt; this scheme permits
  recovery from provider listing plus verified trusted workflow metadata.
  Phase B creates no key and cannot recover existing unrelated pods. A visible
  valid marker could be copied by another allocator sharing the account;
  C must ensure allocation of this namespace is restricted to the trusted
  producer and require matching signed UUID/node lease receipt where available.
  The marker is not a defense against a malicious copied-name allocation.
- Require the exact owning workflow path, first owner-dispatch attempt,
  main branch/ref and same repository/head repository, completed run,
  immutable SHA, exact creation timestamp inside its run window, 50-minute
  age and canonical pod/node identities. Duplicate/conflicting identities
  fail closed. Final GET must still match; atomic provider expected_name
  guard is mandatory. Prefix-only, madrona-bench and other pods excluded.
- Reuse the existing hardened tar reader. Collect allowlisted files only,
  never private frames/recordings, environment dumps, keys or arbitrary
  paths. A future adapter must bind the remote location to the verified
  experiment, ensure trusted non-secret content and enforce SSH timeouts.
  Existing periodic controller snapshots are input to recovery, not
  duplicated here.
- Before deletion, merge prior snapshots with bounded final capture
  (up to two 45s attempts, within 90s total and before hard TTL minus 30s).
  If TTL elapsed, do not delay deletion with capture. Keep earlier data
  when capture fails or is inconsistent (never overwrite valid previous bytes), classify complete only on consistent final archive
  after producer ended; partial when any data saved; unavailable otherwise.
  Missing cleanup SSH key is an explicit capture failure, not success.
- Persist versioned canonical receipt bytes plus files, with exact byte counts and SHA-256 for both receipt and file manifest to independently verified
  durable storage BEFORE deletion. Storage failure/mismatch means no
  DELETE, explicit check-dashboard receipt and provider TTL fallback.
  Phase C must implement storage ack (not upload after deletion), verify
  the deletion guard supported by provider, and keep an independent TTL
  watchdog. All adapter network requests must be bounded. Never report
  absence unless DELETE acknowledged and authoritative valid list omits
  both exact UUID and name. Billing is optional, never estimated as zero.
- Mock tests exercise orphan without receipt, prior/final persistence
  ordering, unreachable and missing SSH key, foreign/active/duplicate/
  renamed pods, expired hard TTL, unsafe archive and preservation or
  deletion failures.

## Phase C gate

Wire a protected independent ownership marker key, verify provider accepts
a separate cleanup SSH key, supply trusted workflow run lookup, periodical
snapshot retrieval and durable manifest acknowledgement; verify scheduler
can obtain narrowly scoped credentials without human intervention. Make
scheduled/manual apply a separate owner-approved main-only job using
bounded Lium GET/list/delete/record (no rent capability in cleaner).
No key provisioning or live deletion until owner approval. Daily UTC
budget accounting belongs to C, not a permission to rent. This change
does not claim real scheduled cleanup or bill verification.
