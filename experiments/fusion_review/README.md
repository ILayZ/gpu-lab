# Fusion intern review-only milestone (#39)

This first milestone does **read-only public PR review**, not autonomous coding. It replaces manual local/browser forwarding with a protected GitHub Actions runner. Coding tasks with isolated writeable checkouts, hidden tests and kernel/network isolation remain a separate milestone; this runner deliberately disallows all model tools.

## Free validation

PR workflow invokes Python unit tests, installs the exact OpenCode 2.7.0 Linux x64 CLI tarball by pinned SHA-512 (same reviewed pin as VeritasLab DeepSeek), and runs the same CLI entrypoint against an in-process synthetic SSE upstream for all three models. Mock mode never creates an OpenRouter client or reads an actual provider key. No protected environment or live provider credential is referenced by the free job.

## Paid dispatch (not authorized by this PR)

Only GPU Lab main, explicit workflow_dispatch, allowlisted public `target_repo` (`ILayZ/gpu-lab`, `ILayZ/game-pilot`, or `ILayZ/QBT`), exact known PR number and both 40-character base/head SHA values, ILayZ actor/trigger and first run attempt. The protected existing fusion-pilot environment gates the paid job. Its secret is OPENROUTER_FUSION_API_KEY. Because the team shares the ILayZ GitHub identity, workflow identity **does not authenticate the human owner**; do not dispatch without separate owner authorization for this exact task, head and cost. Never infer authorization from a PR comment. No reruns of paid attempts.

Confirmation text: `review OWNER/REPO PR NUMBER base BASE head HEAD with 3 interns max $0.05`. For backward compatibility the old `review PR NUMBER base BASE head HEAD with 3 interns max $0.05` is accepted only when the target is exactly `ILayZ/gpu-lab` (the dispatch default). Python checks this case-sensitively before any API reads.

For GPU Lab and Game Pilot the prep step requests only allowlisted open public PR metadata and complete GitHub text patches. Both base and head must belong to the exact selected repository (canonical name and stable numeric ID) and base ref must be `main`; QBT differs as documented below; recheck exact identity/base/head and file count after fetching patches. GPU Lab uses its existing read token, while Game Pilot uses anonymous public GitHub REST reads, with no cross-repository key, installation or permission changes. A public-read denial/rate limit fails closed; no authenticated retry for Game Pilot. Fail on fork/private/moved/binary/truncated/unsupported data or more than 12,288 UTF-8 prompt bytes. Game Pilot allows explicit root source files and source/docs/tests/workflow paths; raw JSON/TXT, recordings, telemetry, data/results and media paths are excluded. If any file is outside the allowlist, the entire PR is refused rather than silently dropping files. The prompt includes the target repository by name. The exact same frozen public input is passed to the three independent interns; no PR code is checked out or executed. The source branch being reviewed does not supply the workflow or runner code. If main changes after review, the artifact is evidence for its recorded head only.

Models (exact OpenRouter slugs, no model fallback):
- deepseek/deepseek-v4.1-flash-1214
- qwen/qwen4-35b-a3b
- z-ai/glm-5.3-flash

The three independent CLI processes run concurrently in fresh temporary work/home directories, plan mode, one step, denied permissions, no repo checkout and no GitHub token. The provider secret is used only by trusted parent code; CLI receives a random local placeholder in its own environment. This is not a same-UID process isolation boundary: Linux /proc may retain an initial environment, even after os.environ.pop, and same-UID code could inspect it. Tools are denied and the binary is pinned; stronger kernel/UID isolation is required for subsequent coding tasks. Its HTTP guard forwards at most one authenticated, matching text completion per model and rebuilds the upstream body from the frozen prompt; CLI/system metadata, tools, alternate routing, plugins and model-generated commands cannot be forwarded. Each model gets its own request and output bound, rather than first-come allocation. Only allowlisted fixed URL paths can be used upstream; redirects denied.

ZDR true; data_collection deny; no fallback; require_parameters true. The provider price ceilings now differ by model. The same per-model price filters are enforced on the upstream request and in the local guard, and the same rates determine each individual receipt bound and the aggregate key preflight. Rates in USD per million tokens:

| model | prompt maximum | completion maximum | example strict-ZDR standard endpoint rate (prompt / completion) |
|---|---:|---:|---|
| DeepSeek V4.1 Flash 1214 | 0.11 | 0.25 | Doubleword FP8: 0.07 / 0.12 |
| Qwen4 35B A3B | 0.06 | 0.25 | Io Net FP8: 0.06 / 0.10 |
| GLM 5.3 Flash | 0.10 | 0.35 | Wafer US: 0.042 / 0.184 |

Examples checked on 2027-01-02 CET in OpenRouter's [public ZDR endpoints API](https://openrouter.ai/api/v1/endpoints/zdr); each had safety_retention=false, reasoning/max_tokens support and at least 20,480 max completion tokens. These are selection ceilings with headroom, not a promise of availability or actual billing. The request fee ceiling remains $0 and no automatic price increase occurs; no eligible affordable ZDR endpoint fails safely. For a 12,288-byte prompt plus 1,024 token framing margin, 20,480 output tokens (including reasoning), the aggregate maximum engineering estimate is $0.02100224. For the approved 11,093-byte QBT #476 prompt the reserve is $0.02067959 (DeepSeek $0.00645287, Qwen $0.00584702, GLM $0.00837970); preflight records the individual reserves as well as the sum. Require non-resetting key limit at most $0.05, BYOK included and remaining balance at least that aggregate estimate; no fresh $0.05 balance is required. Existing service key cap is unchanged. Token accounting, provider pricing and any unreported usage are external controls; estimate is not an exact dollar stop and no new budget is granted. Missing/over-bound usage, malformed or partial stream, attempted tool use, non-stop finish or timeout is a failed review; no retry on ambiguous or already charged request. Answer text already received is preserved as review.partial.txt (bounded, redacted, untrusted, never reasoning) with status partial, never complete; absent answer text remains failed. Numeric HTTP status and fixed typed failure codes distinguish reasoning-only length, answer length, timeout, transport and missing/invalid usage without retaining error bodies. Each local proxy accepts at most one forwarded request even if CLI retries.

The first live GP #93 run 53138811837 consumed all 8192 output tokens on reasoning for DeepSeek/Qwen and GLM timed out after 100 s. For concise reviews request `reasoning.effort=none` for DeepSeek and Qwen, and `low` for GLM Flash (do not assume disabled is supported). OpenRouter's [reasoning reference](https://openrouter.ai/docs/guides/best-practices/reasoning-tokens) and [Qwen model page](https://openrouter.ai/qwen/qwen4-35b-a3b?view=api), [DeepSeek exact-model vendor pricing](https://api-docs.deepseek.com/quick_start/pricing/) and [thinking mode](https://api-docs.deepseek.com/guides/thinking_mode/), [Z.ai model guide](https://docs.z.ai/devpack/latest-model) document those modes. Explicitly require parameters and fail if no affordable ZDR endpoint supports the mode. Effort is not a guaranteed numeric token cap; GLM or any imperfect endpoint can still exhaust total output, and a reasoning-only response remains failed. DeepSeek/Qwen stream wall deadlines 300 s, GLM 360 s, matching CLI watchdog +25 s and whole paid step 8 min / job 12 min. Socket shutdown at absolute streaming deadline interrupts trickle reads; deadline-triggered TLS OSError is classified as timeout, while earlier transport errors remain transport. A real local TLS regression tests both chunked and non-chunked keep-alive/partial lines. Finite nonnegative above-bound provider cost is retained as `reported_invalid_cost_usd` evidence only, not valid usage; the outer CLI watchdog bounds local work even if connection headers stall. Timed-out provider generation may still be billed; never retry. Output ceiling increased from 8192 to 20,480 without raising total key cap; current per-model price ceilings are lower than the original common ceiling; aim for at least 4096 final-answer tokens (and at most 16,384 reasoning tokens), but none of these exact model endpoints documents a hard reasoning-token allocation, so it is only a target.


Output only as an Actions artifact (7 days) with separate review.txt (or review.partial.txt for failed/incomplete answer text) and receipt.json per model, prompt SHA256 and numeric usage/timing, not an automatic PR comment. The artifacts contain untrusted model prose; do not execute or merge based on those strings. Dot/Claude should independently verify findings, then post a human-readable summary. CLI raw logs and real credentials are not published. No rentals, repository write token, secrets changes, publication or source edits by model.

**Previously demonstrated:** protected dispatch and three paid ZDR requests worked, but the first exact GP #93 attempt produced no complete review. New reasoning policy and timing are not yet live verified. Free tests and mock CLI must pass and Claude must review this PR before any owner-approved merge. This is a staged review-only first milestone, not completion of #39's coding runner.

## Team request contract

Any agent can post a signed task request on #39 or the target open PR: `Agent: NAME | State: request Fusion review | Next: Dot` followed by allowlisted repository, PR number, exact base SHA, head SHA, task/question, review-only scope, and estimated maximum. Dot verifies the diff and asks owner for task-specific approval. The full prepared public prompt must fit 12 KiB (12,288 UTF-8 bytes), including framing; oversized prompts are refused, never silently truncated. For QBT use explicit reviewed patch excerpts as documented below; other repos require smaller PRs. After approval, an authorized dispatcher can run (from a GitHub-authenticated authorized client):

```bash
# Set these to the exact approved values; do not run as an unapproved example.
gh workflow run fusion-review.yml --repo ILayZ/gpu-lab --ref main \
  -f target_repo="$TARGET_REPO" -f pr_number="$PR" -f base_sha="$BASE" -f head_sha="$HEAD_SHA" \
  -f confirmation="review $TARGET_REPO PR $PR base $BASE head $HEAD_SHA with 3 interns max \$0.05"
```

A signed GitHub request is coordination, not spend authorization; the shared GitHub login is not an identity boundary. Do not schedule recurring paid runs, trigger from comments, or infer approval for a different PR/head. Return artifact link, target repository and PR, exact head, each model's result/latency/usage, failure state and independently confirmed findings in the task thread.

Later coding acceptance criteria: independent fixed base/spec, three isolated writable scratch checkouts with read-only hidden tests and immutable fixtures; allowlisted edits/test commands and kernel-level network isolation from test subprocesses; OpenRouter credential retained by trusted proxy, per-agent reserved budgets with no starvation and hard expiry; immutable toolchain/image pin; free mock and real local execution of hidden tests; output patches, hashes, scores and cost receipts only; no auto-push, merge, or PR approval. Independent Claude review before activation and explicit owner approval for each paid run.

### QBT focused review

QBT is public (stable ID 1467130510); only exact open or merged PRs targeting
`develop` are eligible. Only selected public Python patches are eligible; no private account access,
JSON fixtures or GitHub token are provided. The anonymous API supplies complete
file patches. Selected source files must pass path, completeness, identity and
heuristic credential/trade-literal checks. These checks are not a guarantee of
privacy: the responsible human dispatcher must inspect the exact selected text
before dispatch and refuse any personal transaction, account data or credentials. Because large QBT PRs exceed the 12 KiB bound,
a dispatcher must specify explicit inclusive 1-based PATCH line intervals
`FILE@FIRST-LAST` (up to four distinct allowlisted Python files, comma-separated).
Every selected range appears in the prompt with its starting hunk header, and
the prompt explicitly labels the review PARTIAL and identifies the left-side
numbers as patch-line numbers, not source-file line numbers. Omitted lines/files are not
reviewed. No truncation or expansion of the selected scope is automatic.
The exact scope is part of the confirmation:

`review ILayZ/QBT PR NUMBER base BASE head HEAD scope FILE@FIRST-LAST with 3 interns max $0.05`

For each run, verify the current head/base, selected public text, remaining key
budget, and specific owner approval. Do not review live account records or
publish model output until independently checked. The existing per-key cap,
ZDR, model bounds and no-tools policy are unchanged. Existing GPU Lab and
Game Pilot runs still require complete patches and do not accept a scope.
