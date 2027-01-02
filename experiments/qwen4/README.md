# Qwen4 35B-A3B Q4_K_M — standalone GPU contract smoke

This experiment is a bounded **synthetic project-contract test**, not a coding-agent competition, FNAF live run or a real VeritasLab analysis. Set v1 is four original self-contained tasks derived from GP-21, GP-25, GP-35 and a paired validation rule; set v2 adds 24 tasks (see Tasks and scoring). Their exact prompts are sent, expected labels are not; model output is parsed as JSON arrays and compared against typed expected decisions, never executed. Two fixed sequential passes, 512 generated tokens per task (protocol `qwen4-contract-v3-512-think12288`, not directly identical to historical 128-token runs), temperature 0, seed 17, 16K context, no speculative MTP and lazy per-layer n-gram lookup. First pass includes cold request behavior, second is warm server behavior; KV cache reuse disabled (server cache count reported). Compare with team models later by feeding the identical task prompts and generation budgets; existing PR/CI counts are not comparative measurements.

## Tasks and scoring
Paid run [52941643376](https://github.com/ILayZ/gpu-lab/actions/runs/52941643376) scored 0 of 8 because the array was only asked for in words: every answer came in a code fence with an explanation. That result stands. Its four distinct answers are kept in `run_52941643376.json` as a scoring test. From now on format and decision are graded apart:

- **Mode `free`**: the prompt alone, as in v1. Shows whether the model follows the format.
- **Mode `schema`**: the same prompt plus `json_schema`, so the server can only generate an array of the right length and labels (structured output). Shows whether the decision is right.
- **Mode `think`** (v2 only, one pass, last): the model reasons first, effort `high`, up to 12288 tokens, then answers under the same schema as mode `schema` with its own 512 tokens. Compare it with `schema` on v2. Sampling for the reasoning is the [model card's](https://huggingface.co/Qwen/Qwen4-35B-A3B) (temperature 1.0, top_p 0.95, top_k 20), the answer stays at temperature 0; one sampled pass over 24 tasks shows a large difference only. A reasoning that does not reach `</think>` gets no answer and counts as wrong (`thinking_unfinished`). `</think>` is a control token, which the server leaves out of the text unless the request lists it in `preserved_tokens`; without that the stop word never matches. The text of every reasoning is kept in `thinking.jsonl`, which must match the report. If the hour runs out (possible after the slowest allowed start), the remaining reasoning tasks are not run: the report is valid but partial, `thinking` and `planned`/`answers` show how many were done, and the comparison with `schema` is then only valid on those tasks. The context is 16384 for all modes.
- `format_ok`: the whole text is an array of the right length and type. `schema_ok`: it also uses only the allowed labels, which is what the server must guarantee in mode `schema`. A `schema` answer that fails it is counted as a measured failure, never as success. `correct`: right items in the first valid array found anywhere in the text; a later corrected array does not count. `pass`: both, the strict v1 criterion.
- `summary` (also printed as `score` events) gives both per rule and mode. `guess_items` is what always answering the most common label would score; a result near it means nothing was understood.

`make_tasks.py` builds `tasks.json`: a rule is its text plus the same rule as a function, cases are drawn with a fixed seed, and labels come from the function. `test_tasks.py` checks every function on cases worked out by hand. v2 has six rules, four tasks each, six cases per task: `confirm`, `wait`, `cohort`, `paired` (the v1 rules with the ambiguous wording removed), `node` (GPU share of a rented computer) and `hold` (early turn). v1 prompts are unchanged; compare runs only within one set and mode. The second pass at temperature 0 checks repeatability, it is not independent evidence, so do not count its rows as extra samples. These are short synthetic rules, not a measure of general model quality.

### Tasks from Game Pilot

`gp_tasks.json` has 20 tasks (96 answers; 100 model requests with all modes and repeats) from the public repository `ILayZ/game-pilot`. A launch picks it with the setting `task_set=gamepilot`. First run: 53265501602, 89 of 96 answers with reasoning and 65 without; two reviews used up the reasoning limit and count as wrong.

| Kind | Tasks | What the model does | Where the answers come from |
|---|---|---|---|
| `gp_review` | 8 × 3 | says whether a code fragment meets a requirement | 12 real bug fixes, each shown before and after in different tasks; the project's own test was run on both versions. These are 12 pairs, not 24 independent fixes. All eight combinations of three answers occur once |
| `gp_decide` | 4 × 6 | works out what the bot's decision code returns | the code itself |
| `gp_journal` | 4 × 6 | works out how an attempt ended from its event journal | the project's journal reader |
| `gp_notes` | 4 × 6 | answers yes, no or unknown from the project's notes (Russian) | written by hand, each with its reason in `make_gp_tasks.py` |

The code, the fixes and the notes are real. The states and journals are drawn with a fixed seed in the project's format, because real journals stay on the owner's computer. Always giving the most common answer scores 50% in `gp_review`, 12% in `gp_decide`, 8% in `gp_journal` and 42% in `gp_notes`. Requirements are worded by hand, and comments are removed from the code because they describe the fixes.

`python make_gp_tasks.py PATH_TO_GAME_PILOT` rebuilds the file (needs numpy and OpenCV), `--check` compares. `test_gp_tasks.py` needs neither: it computes the code answers again from the prompts.

`gp_review.json` (`task_set=review`) asks for the same 24 fragments one at a time and reasons about each three times: 168 requests, 72 of them with reasoning. It shows whether the two unfinished reviews came from three fragments in one request, and how stable the answers are: the passes use the fixed seeds 17, 18 and 19, recorded in every row (`thinking_seed`) and checked by the controller. It is no clean cause and effect: each fragment now has the whole reasoning limit, before three shared it. The passes run one after another, so a run that ends early still has whole passes. Three passes over the same fragment are not three independent samples. `make_gp_review.py` builds the file from `gp_tasks.json`. First run: 53281812758, 24, 23 and 23 of 24 right in the three reasoned passes, 12 without reasoning.

### Finding bugs without being told

`gp_bugs.json` (`task_set=bugs`) has 24 tasks: 12 bugs that reviewers found in pull requests of this repository and of Game Pilot, each shown as it was reviewed and as it was fixed. The model gets the purpose of the code and numbered lines, and answers with the line of the bug or 0. It is never told what the complaint was, or whether there is one. 168 requests, 72 with reasoning, as in `review`.

- **What counts.** Any line in `accept` is right for a version with the bug, only 0 for the fixed one. Always answering 0 scores 12 of 24 (`guess_items`). Read the two halves apart: bugs found out of 12, and false alarms out of 12. A wrong line in a version with the bug means that it saw something, but not this. `origin` in the file says which task is which.
- **Checked by running.** `test_gp_bugs.py` takes the code out of the prompt and runs it: every bug shows itself before the fix and not after it. Lines left out (`...`) are replaced by stand-ins there. This proves the known bug, not that the fixed version has no other one. Read the reasoning of a false alarm before calling it wrong.
- **Limits.** The purpose is written by hand for this set, after the bug was known, so it says clearly how the surroundings behave. A real review has to find that out first. Fixed versions tend to be longer. Twelve bugs are few, and three passes over one task are not three samples.

`python make_gp_bugs.py PATH_TO_GPU_LAB PATH_TO_GAME_PILOT` builds the file, `--check` compares; the commits come from the pull requests. **No model has run on it yet.**

## Weights come from the cache volume only
The owner decided that Qwen4 is not rented without its cache: run 52941643376 spent 17 of 18 paid minutes downloading. `experiments/model_cache` puts the pinned files on a Lium volume from a CPU job. This experiment only reads them.

1. `volume_id` and `source_run` (the number of the staging run that filled the volume) are required workflow inputs for quote and rent. The workflow accepts only a successful run of `model-cache-stage.yml` on `main` and downloads its receipt.
2. Before any quote and again right before the rent request, `verify_cache()` checks for free that the receipt says `ready` and matches the pins (volume, run, manifest SHA-256, every file's size and SHA-256, dates), and that the volume belongs to that run, has at least two hours before its seven days end, is not attached to any pod of the account (`LIUM_CACHE_ACCOUNT_READ_KEY`, Read only, used for this check and never sent to the pod; Lium asks for account-wide visibility to list files), and holds the manifest and all three files at the exact expected sizes. A listing alone would also fit a failed upload. Content at the time of use is proven by step 4.
3. The volume is requested in the dry run and in the rental, and the pod must report exactly this volume before SSH starts. A missing value waits within the boot limit, a different one ends the rental.
4. On the pod, `stage_local()` compares the manifest with the pins, then copies `/mnt` to local disk and checks every SHA-256 in the same pass. A missing or damaged file ends the run. There is no Hugging Face fallback.
5. The copy may take at most 10 minutes (`COPY_LIMIT_S`), because the speed of the volume can only be measured by the first use. Progress is reported every 15 seconds, also when a read hangs. The 245 MB llama.cpp archive comes from the same volume first and doubles as a speed test: below `min_volume_mb_s` the pod is removed before unpacking. It took 3.8 s on the fast machine and 8.2 to 8.8 s on three slow ones. The weights are then read in `copy_streams` blocks at once; whether that is faster on a slow machine is not measured yet, and a launch with `min_volume_mb_s=10` can find out. From second 90 the copy also ends as soon as its speed so far cannot finish within the limit, or when no byte arrived for 90 s (`too_slow`), and the pod is removed. More streams get no extra time; with 8 streams a volume that delivers only whole blocks can be stopped although its average is good. Why this check exists: run 53219733062 paid for ten minutes at 29 MB/s. The next launch can leave that machine out with `skip_nodes`, and name machines that have copied the whole model before in `proven_nodes`. A proven machine is asked and taken before a cheaper unknown one, but only if it passes every check, the price limit included. Nobody may be in both lists, at most eight in each. The quote and the rental receipt list these machines. A `spot` dry run may still name one, because Lium picks it, but it is filtered out and never rented.

The llama.cpp archive (245 MB) is still downloaded: run 52941643376 spent 6.5 seconds on it, so storing it would save nothing noticeable. It is the only paid download: exact size and SHA-256 are pinned and it may take at most 60 seconds (`RUNTIME_LIMIT_S`). Goal for the copy with checksums is 5 minutes; compare it only with the 1021 seconds of the download stage of that run, because the task set has changed. The speed of the volume is not measured yet.

## Provenance
- [Official ggml-org model revision](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF/tree/3491e7cd686ae33d406931faf76db98fc6cb9c06), three Q4_K_M shards, 32,897,838,496 bytes. Exact LFS SHA-256 and sizes fixed. No vision adapter, MTP sidecar or unrelated weights. Public base model, no dataset/private code or user prompt uploads. See upstream model card/license.
- [llama.cpp b13816](https://github.com/ggml-org/llama.cpp/releases/tag/b13816), tag resolves to `2fead039fe2fd66454700420662ccb7132ef6f09`; [publisher attestation](https://github.com/ggml-org/llama.cpp/attestations/88941218) pins CPU and CUDA 12.8 prebuilt archive SHA-256. No costly runtime source compilation. `--help` and `--version` checked; exact CUDA runtime must report the checked card and positive GPU layer offload before full inference. `--fit on --lazy-mode auto` allows host/disk placement as actually supported; no throughput promise or claim of all tensors fitting VRAM. MTP optimization deliberately deferred until baseline measured.

## Manual authorization boundary
New `Qwen4 standalone contract smoke` workflow, PR checks without any provider key. Free native quote on `main` only, explicit owner and first attempt; shared concurrency with Madrona/ALoMa. Select `tier=secure` (default) or `spot` only with separate explicit owner approval, `minutes=60` (default); `30` no longer passes the transfer gate. Examples of exact confirmation strings:

- `quote only Qwen4 secure 60m target max $0.40 with default settings`
- `rent Qwen4 secure 60m target 1h max $0.40 with default settings`
- `quote only Qwen4 spot 60m target max $0.40 with default settings`
- `rent Qwen4 spot 60m target 1h max $0.40 with default settings`

**Settings of one launch.** No code change is needed to choose them. `max_price` is its own field and the price in the confirmation sentence; the others go into `settings`, for example `min_vram_gb=32 min_download_mbps=500`. A value outside the limits stops the job before any request. The chosen values are in the receipt.

| Setting | Default | Allowed |
|---|---|---|
| `max_price`, USD per hour | 0.40 | 0.05 to 0.50, or to the variable below |
| `min_vram_gb`, `secure` only | 24 | 24 to 96 |
| `min_ram_gb` | 30 | 30 to 256 |
| `min_disk_gb` | 40 | 40 to 500 |
| `min_download_mbps` | 300 | 100 to 5000 |
| `max_image_start_s`, longest start Lium may estimate; only `secure` may lack the image | 120 | 60 to 240 |
| `min_volume_mb_s`, speed of the first small file from the volume | 45 | 10 to 200 |
| `copy_streams`, 2 GiB blocks read at once | 4 | 1 to 8 |
| `task_set`, which questions the model gets | rules | rules, gamepilot, review, bugs |

- **Price limit.** The owner sets the repository variable `QWEN4_PRICE_LIMIT` (GitHub: Settings, Secrets and variables, Actions, Variables), for example `0.70`. Empty means 0.50. Anything above 1.00 or not written like `0.70` stops the launch. The ceiling of 1.00 is in `lium_job.py` and moves only by pull request.
- **Hardware.** The limits and the pod's own minimum are in `hardware.json`, next to the model's files, because they depend on the model. They move only by pull request.

- **Confirmation.** The sentence ends with the exact `settings` text, for example `… with min_ram_gb=64`, or with `default settings`. Another choice needs another sentence, checked by the workflow and by the controller before any request.
- **On the pod.** `launch.json` carries the rented card and the chosen minimums. `check_launch()` stops a pod that does not match before anything is downloaded or copied. A launch that asks for more raises the pod's own minimum in proportion.

Always fixed: one GPU, one hour at most, one rental per launch, the pod's own checks and removal.

The free quote prints a `Catalogue summary:` line, also saved in `quote-only.json`. `models` lists the cards with 24 GB or more; `rejected_by` counts these nodes under every condition they fail. `only_blocker` counts nodes that fail exactly one condition, with their cheapest listed price: `price` there is the cheapest node that fits everything except the cap. It describes the public catalogue only, authorizes nothing and changes no limit.

**One GPU gets a share.** Lium's catalogue gives `ram_gb` and `disk_gb` for the whole node, and a partial rental gets a proportional share ([docs](https://docs.lium.io/developers/public-nodes-feed)). Selection therefore divides `ram_gb` and `disk_free_gb` by `gpu_count`; for free disk that is our conservative assumption. A node without a valid `gpu_count` is refused (`ram_share`, `disk_share`). Paid run 52899912753 rented a node that passed on whole-node figures and got 27 GiB RAM and 86 GB disk. The `Provider quote summary:` line shows how many nodes Lium offered, how many were usable and why the others were not, without node IDs.

Fresh public + native quote: one card with at least 24GB, GeForce 30 series / RTX A or newer (`secure`; `spot` still takes only an RTX 4090, whose dry run needs one model name). The model used 20.7GB in run 53203653135, on an RTX 4090; no other card has been tried. Times on different cards are not comparable. ≥30GB catalogue CPU RAM and ≥30GiB provider-native allocated RAM, >=40GB free disk, >=300Mbps download, driver CUDA >=12.8, selected actual rental tier, <=$0.40/hour even with provider tolerance (Qwen4 only. Raised from $0.30 to $0.35 after free quote 52892396364, and to $0.40 on 2027-01-02: in four of five free quotes that night nothing qualified and price alone blocked a node, cheapest $0.40). On 2026-12-30, the documented free named GET `/executors/{uuid}/quote?gpu_count=1&hours=1&volume_gb=0&backup_gb=0&template_id=…` returned actual pod RAM 54.5–54.7GiB for six listed 63GB single-GPU hosts (two Argentine nodes, four Ukrainian nodes), despite all having one-hour price $0.30. OpenAPI `JobQuoteAllocation.ram_gb` explicitly means GiB inside the pod after the host reserve. The first floors (54GiB RAM, 100GB disk) were guesses, lowered on 2027-01-01 after measurement. In paid run 52941643376 all 41 layers were on the card, the server held 2.8GB of RAM while answering (21.3GB at the peak of loading, mapped file pages included) and 33.4GB was written to disk. The model's n-gram table is read from disk and [not kept in RAM](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF); spare RAM only caches it, so a small node may answer more slowly on the first pass. Runs on nodes with different RAM are not directly comparable in speed. An authenticated native dry-run remains mandatory. Exact template-local-volume allocations were 124–357GB. Actual pod also verifies one physical card of those generations, the one we rented, with >=22.5GiB free VRAM, >=28GiB RAM/24GiB available (including cgroup cap), >=36GB free disk. **Provider TTL is 1h even in 30-minute-target mode**; schedule removal at 24/54 minutes from POST, controller deadlines 20/50 minutes, exact guarded removal on success or failure. Absolute GPU exposure cap $0.40 (no backups, migration, extra ports or retries; the cache volume is billed separately). No paid launch until accepted exact-head CI, separate owner authorization, free native quote/account check (zero charge), shared daily cap ($1, at least $0.40 available after existing spend/reservations) and external watchdog bound to `qwen4-bench-<runID>`/UUID. Qwen4 tests never activate Phase C. No permanent service created.

No automatic continuation or second rental. Results: per-shard copy seconds+SHA, hardware resource and GPU/CPU/memory samples, pinned binary version, load latency, per-request TTFT/total/decode/prompt rates and token counts, decision score, log and local SHA manifest. Failed transfer/inference preserves partial telemetry before exact removal; upload follows removal on the runner, so not an independently durable pre-DELETE receipt. Actual GPU inference unavailable until separately authorized; free CPU preflight checks pinned release CLI and one small metadata shard only.

**Before a rental.** For `secure`, up to ten catalogue nodes are asked one by one for an exact price and allocation, cheapest first, as for BiRefNet; `spot` still uses the provider's dry run. Free quote 53135032824 showed why: the dry run offered two usable nodes of six, neither confirmed the image, and the answer was not recorded. The exact quote does not mention the volume, so only the rent request shows whether a node accepts it (`volume_checked: false` in the receipt). All questions together get 90 s; then the nodes found so far are used and the rest are recorded as `not_asked`. Two free checks follow, also in `quote only`:

1. The 6.49 GB image is on the node, or the provider estimates a start of at most 120 s (setting `max_image_start_s`) on a node it does not call slow (`verify_cached_image`; its estimate, no guarantee). This is the owner's standing rule since 2027-01-02, for `secure` only; `spot` still needs the image on the node. Without the image the gate reports the 6.49 GB paid transfer and keeps the whole 8 minutes in the reserve. `storage_gb: null` is accepted for a secure node whose `local_volume_gb` is at least 40; a stated `storage_gb` must be at least 10, because almost nothing is written there: `storage_gb` is the limit of the container's own filesystem and null when the node cannot impose one, `local_volume_gb` is the volume at `/root` ([OpenAPI](https://lium.io/api/openapi.json), `JobQuoteAllocation`; free quote 53170394050). Everything is therefore kept in `/root`. Before the first copy the pod requires that the work directory is on a separate mount at `/root`, not on the container overlay, with at least 36 GB free, and records both (`local_volume` event). Lium encrypts that volume by default and [reports](https://docs.lium.io/pod-users/encrypted-volumes) about 210 MB/s for writes, so the copy may take about 160 seconds of its 600; we have not measured it. A refused allocation is recorded with the offered and needed RAM, disk and share. A refusal is recorded with its known fields (`cached`, `estimated_s`, `slow_node`), without node IDs. The boot limit is therefore 8 minutes, not 15.
2. `experiments/gpulab/cold_gate.py` adds up everything the paid hour has to move. The volume has not been measured, so its full copy limit counts:

| Stage | Seconds |
|---|---|
| Boot limit | 480 |
| llama.cpp archive: 11 s forecast at 300 Mbps, 60 s limit also reserved | 71 |
| Copy from the volume, limit | 600 |
| Model load, limit | 180 |
| Inference, minimum | 600 |
| Removal | 600 |
| **Total of 3600** | **2231** |

The gate accepts the image only on the provider's answer for exactly this node, template, tag and size, at most 180 seconds old, and runs again right before the rent request. The download forecast uses the provider's catalogue estimate for the node, not our own measurement. The verdict is kept in the receipt as `cold_gate`; a refusal means no rent request. Not proven by a live run yet.

**GPU check.** The pinned server prints `offloaded N/N layers to GPU` only at `--log-verbosity 4`, and a build without any GPU prints it too. `gpu_offload()` therefore also requires a non-zero `CUDA0 … model buffer size`. The free CI step `bench.py --server-rehearsal` starts the real pinned CPU server with the same arguments and a 19 MB toy model, streams every prompt in both modes, requires every schema answer to have the right format, and confirms that a CPU server is rejected as GPU. It says nothing about Qwen4 quality or speed, and run 52941643376 showed the CUDA0 line on a physical card. The workflow defaults to the 60-minute target.

**Telemetry.** `events.jsonl` is the pod timeline: every stage, the copy from the volume and its speed per file, all answers, per-stage peaks and a final `finished` or `failed` with the reason and the end of the server log, also after the time limit. `gpu.csv` samples GPU, memory, disk, network and the server process every second from the start; an unsupported metric is an empty cell. A stage missed by a slow `nvidia-smi` is listed in `unsampled_stages` and does not fail a complete run; stage order is checked from the events. The controller keeps its own `timeline` in `controller.json`. Both timelines are echoed into the job log as `Pod:` and `Stage:` lines, bounded and escaped. Copies are made every 45 seconds and once more before removal. `--server-rehearsal` exercises the same recorder for free.

**Full rehearsal.** `rehearse.py` runs the exact paid entry point `run()` and then the controller validator, with a real copy from a staged folder and a real server. Only the card, host size, CUDA build, GPU placement check and model size are faked. It exists because paid run 52896321438 stopped after three seconds on a `TypeError` that no earlier free check could reach: they all replaced or skipped `resources()`.


## Runtime-ready pilot (separate reviewed append)

For the original ready volume `591960e6-9279-4943-be4f-b36b2b3b7d9a` from
weight stage `53128873066`, the runtime cache adapter requires the exact
successful CPU append run from `.github/workflows/qwen4-runtime-cache.yml`.
The original expiry is January 8, 10:59:25.216069 UTC; never extend it.
The workflow now accepts an additional `runtime_source_run` input. The
confirmation strings for this configuration are:

    quote only Qwen4 secure 60m target max $0.40 runtime cache run RUN with default settings
    rent Qwen4 secure 60m target 1h max $0.40 runtime cache run RUN with default settings

These are examples, not authorization. Replace tier/minutes/RUN only with the
owner-approved exact values. New runtime-mode requests retain the original
source_run/volume binding and the existing separate quote/rental permissions.
For this pilot there is no legacy cold-runtime downgrade: missing, failed,
foreign, or mismatched runtime append receipt or incomplete object listing
blocks the quote/rental before provider rent. Other historical volumes keep
the previously reviewed explicit behavior; a runtime receipt for them is refused.

The controller verifies the separate successful runtime artifact, exact
archive and marker names/sizes in the account Read listing, original weight
receipt, immutable expiry, and same detached volume. The remote bounded
runner validates the mounted canonical marker and copies the runtime archive
to local disk with exact byte count and SHA-256 before extraction. It never
falls back to downloading the binary. Successful runtime-mode output must
contain a single checked `runtime_cached` event (and no cold runtime fetch) and
`runtime_source=volume` in the report. The CUDA image itself is separate and
must already be present on the exact selected node (fresh scoped #61 cache
report). Runtime-mode cold gate accounts 245 MB as verified volume data, not a
cold download; the bounded first measurement reserve is the full 600s weight copy
+ 60s runtime copy (660s) plus 480s boot, 60s extraction/install, 180s load,
600s inference and 600s cleanup, total 2580s. Unknown, changed or stale runtime
proof never becomes a cold dependency. The gate runs at offer selection and again
immediately before rent, after freshly checking both receipts/listings; old or
wrong-node image evidence also fails. This contract does not authorize a run.

The actual current runtime append succeeded on run 53148463957, artifact 18405442468, protected main f4f50e849f88875c4d3d88b0c215363680ec60ac. The exact runtime run, source weight run, volume UUID and sealed receipt are mandatory for this pilot. Storage remains 33,142,768,398 bytes through the original 7-day expiry; no fallback to cold runtime download and no new volume. The quote and rent controller rechecks matching fresh evidence and cold-gate budget before any paid request.

## Benchmark protocol v2-512

This version uses the unchanged 28 task prompts, expected labels, strict `grade()`, two repeats and free/schema modes (112 requests), but increases the generation ceiling from 128 to 512 tokens. Do not compare the two as an identical protocol. Historical run 52941643376 stored four unique task answers in `run_52941643376.json`; all begin with fenced arrays followed by explanatory prose, truncated mid-explanation. Strict v1 0/8 does not establish hidden reasoning exhaustion: free-format compliance and partial semantic accuracy must be reported separately. Schema generation is evaluated independently; the grader does not strip explanation, rewrite, or repair responses. Each v2 row records explicit terminal stop type `eos`, `word` or `limit` (as documented for pinned llama.cpp b13816), token-limited flag, exact cap and rendered prompt SHA/assistant-suffix thinking markers. Preserve raw strict grader score, plus explicit limit/completed counts; no token-limited row presented as completed. Context truncation, missing terminal or unknown stop are failures preserving earlier events. No generated code or tools.

CPU preflight inspects the exact already downloaded/verified 10.9 MB GGUF shard's chat template metadata and prints SHA and presence of known reasoning switches; this does not prove actual model compliance. Pinned server CPU toy rehearsal exercises `/apply-template` and stop_type handling. At real model inference, record actual template marker state; ordinary explanatory prose may appear even with reasoning disabled. No additional model weights downloaded for metadata. 600s inference reserve (112 × 512 worst 57,344 output tokens, roughly 400s at historical 142–145 tok/s before prompt overhead); actual throughput may be lower, so hard per-request 90s and job watchdog remain. Full one-hour gate totals 2580s with exact cache ready; 30-minute mode still refuses. No new GPU authorization.
