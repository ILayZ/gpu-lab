# GPU Lab environment compatibility matrix and preflight

Agent: Dot | [#29](https://github.com/ILayZ/lumine2-fnaf/issues/29) |
[canonical experiment queue #27](https://github.com/ILayZ/lumine2-fnaf/issues/27).
Free, isolated requirements and evidence checker. **No rental, merge, GPU
session, provider authentication, deployment, secret, persistent storage,
controller activation or workload changes.** Existing standalone paid paths
are deliberately unchanged. This module cannot authorize spending.

## What is actually known

The historical Madrona row records the exact source/app/engine pins, exact
AMD64 CI OCI digest, CUDA 12.8 component apt pins, Python runtime/tooling
pins, SM89, unmodified `-G` discovery and LTO passes, prior independent
review and free compiler evidence ([#21](https://github.com/ILayZ/lumine2-fnaf/pull/21),
[CI](https://github.com/ILayZ/lumine2-fnaf/actions/runs/52799948082)).
The original CUDA 12.6.85 NVRTC/12.6.77 CCCL/runtime failed the atomic
debug-compilation witness; the 12.8.93/12.8.90 combination passed that witness,
the cubin link, 21 real TUs and extension link. Actual GPU success on
RTX4090/driver 620.70.06 was
[52802390603](https://github.com/ILayZ/lumine2-fnaf/actions/runs/52802390603)
with [artifact](https://github.com/ILayZ/lumine2-fnaf/actions/runs/52802390603/artifacts/18263750225)
digest recorded in the matrix. The old provider did **not** expose the
deployed OCI digest and not every dependency had a complete lock/hash.
So this is a historical reference, **not a new fully admitted compatibility
row**. No previous paid result is erased or generalized.

CUDA 12.6 is blocked only for this Madrona row. Do not remove `-G` to mask
the [actual upstream failure](https://github.com/shacklettbp/madrona/issues/39)
and [NVIDIA CCCL regression](https://github.com/NVIDIA/cccl/issues/2440).
The floor 570.124.06 is the Linux x86-64 corresponding driver in the
[CUDA 12.8 Update 1 release notes](https://docs.nvidia.com/cuda/archive/12.8.1/cuda-toolkit-release-notes/index.html);
we deliberately choose the conservative corresponding driver instead of
the lower CUDA minor-compatible floor (dynamic PTX/JIT). The historical
success was on 620.70.06, not all drivers >= the floor. No blanket CUDA 13
requirement. Driver-reported CUDA support is a separate field, not evidence
of installed toolkit. Actual compiler version/packages and CUDA libraries
must match the workload's pins.

Proposed future guardrails (not retrospective measurement): RTX4090
total >=24,000 MiB, >=10,240 MiB free VRAM (8,103 MiB historical peak plus
margin), host >=24,000 MiB total and >=20,000 MiB available under cgroups,
>=80,000,000 free disk bytes, >=4 vCPUs, >=100 Mbps bidirectional advertised,
one exact GPU, secure/spot, whole-pod rate <= $0.30/h, <=1h, <=$0.30.
An available-resource threshold is **not** proven by a total-resource
advertisement. Per-workload configuration must be reviewed when changing it.

Other rows (ALoMa, Qwen4, graphics, interactive Lumine2) are explicitly
unknown, with relevant prior evidence and missing requirements. Do not
copy this row's CUDA version, SM, prices or graphics requirements to those
workloads. Graphics requires a separate actual Vulkan/OpenGL/capture
proof ([#28](https://github.com/ILayZ/lumine2-fnaf/pull/28)); CPU software CI
is not NVIDIA evidence. Workload-specific validation must be added explicitly
and reviewed before promoting a new row.

## Gates and trust boundary

`matrix.json` is the canonical versioned requirements record;
`matrix.schema.json` describes its shape; runtime structural checks in
`preflight.py` require mandatory fields as well as comparison rules. Only
the Madrona validator is implemented now. The module checks exact facts
and hashes, not the authenticity of arbitrary JSON. An outer independently
reviewed trusted controller must authenticate provider/CI observations,
bind the workload and actual deployed image to run/pod identity and enforce
owner approval, quota/total cost, TTL, artifact retention and deletion.
The matrix does not activate that controller or bypass missing provider facts.

- **Build**: evidence kind `ci_build` contains exact code SHA, digest,
  source pins, runtime tuple, SM/flags, TU count, SHA-256-bound witness,
  source and compile/link logs. The previously completed real native/JIT
  builds above serve as historical evidence, not re-executed by this
  metadata-only PR. The tests use deliberately fictional witnesses. A
  reviewed profile would require a fully pinned dependency lock (hash),
  no unresolved conditions and independent exact CI/review. Build success
  is build evidence only, not device execution.
- **Quote**: evidence kind `provider_quote` contains normalized trusted
  read-only provider fields: observed timestamp, node UUID, quote ID,
  expiry, available/minimum/requested GPU count, tier, requested image
  digest, quoted whole-pod rate and total, TTL and explicit advertised
  hardware fields. Recheck within 5 minutes, no stale/future data,
  reject missing/invalid/over-cap values. Provider's requested image is
  not deployment proof; installed toolkit, live VRAM, host availability,
  device access and actual OCI digest are explicitly deferred to hardware.
  A matching quote never verifies any runtime or authorizes a rent.
- **Actual**: the standalone `collect` command reads only local NVIDIA
  driver/GPU identity/SM/VRAM, architecture/OS, cgroup-limited RAM/vCPU,
  disk free space, character devices, native package list, NVCC output,
  installed Python/PyTorch and NVRTC/nvJitLink API versions, with bounded
  fixed commands, no pipeline execution, provider API, credentials,
  kernel, download, install, privilege or host changes. It returns an
  observation (not a success receipt). Its checked CUDA capability means
  Torch CUDA availability only, not a kernel. The evaluator reparses the
  raw query, cross-checks driver header and raw packages/NVCC, requires
  exact deployment digest from a separately trusted **provider deployment
  readback**, the binding of exact run/pod/node/physical GPU and the actual
  one-world Madrona GPU smoke artifact. The smoke's SHA-256, backend,
  model, source pins, runtime, positive throughput and GPU memory must
  agree. A mock, CPU fallback, missing digest or quote cannot be
  promoted, even when supplied normalized values claim it. No actual
  runtime receipt is authenticated by this standalone module; status
  remains unknown pending a reviewed outer adapter. Read-only collector
  should be run on an already approved disposable pod only. Lack of
  driver/cgroup/device or output is explicit unknown/blocked, never
  workarounded.

Evaluation emits `checks_match`, missing/mismatch field identifiers,
`compatibility_status` (verified/unknown/blocked), unresolved issues,
and false `hardware_verified`, `ready_to_quote`,
`live_execution_authorized` while the common adapter is unactivated.
Even an admitted build would verify only evidence consistency. A
matching mock/quote/historical row, a collection or unknown returns exit
2. Only a structurally reviewed, matching non-mock build evidence
consistency check can return 0; independent review and approval remain
external. Do not use any output as spend permission.

## Free entry points

```sh
python3 experiments/compatibility/preflight.py validate-matrix
(cd experiments/compatibility && python3 -m unittest -v test_preflight)
python3 experiments/compatibility/preflight.py check madrona-escape-room-cuda-sm89-v1 quote quote.json
python3 experiments/compatibility/preflight.py collect madrona-escape-room-cuda-sm89-v1 --disk-path /tmp
```

The latter commands are read-only and intentionally fail closed. Example
mock records are precisely defined in `test_preflight.py` (timestamp fixed
for repeatable tests; real CLI always uses current UTC). Real evidence
requires non-mock, exact authenticated source/receipt binding after
independent controller review. Do not put credentials in any evidence.
The CI job exercises quote pass-consistency/exit2 and mismatch/exit2 with
synthetic records, source Git blob verification, the local CPU-only collector
with explicit unknown, and all negative cases without consuming paid GPU
time. No additional tools or cloud services are deployed.

Future integration requires a separate exact review of actual provider
deployment readback, authentic CI build receipt (including complete
dependency lock and immutable image), provider quote adapter, workload
preflight smoke and cleanup; missing facts cannot be remedied by bypassing
provider security. No integration into live control plane in this change.
