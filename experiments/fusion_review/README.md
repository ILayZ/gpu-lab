# Fusion intern review-only milestone (#39)

This first milestone does **read-only public PR review**, not autonomous coding. It replaces manual local/browser forwarding with a protected GitHub Actions runner. Coding tasks with isolated writeable checkouts, hidden tests and kernel/network isolation remain a separate milestone; this runner deliberately disallows all model tools.

## Free validation

PR workflow invokes Python unit tests, installs the exact OpenCode 2.7.0 Linux x64 CLI tarball by pinned SHA-512 (same reviewed pin as VeritasLab DeepSeek), and runs the same CLI entrypoint against an in-process synthetic SSE upstream for all three models. Mock mode never creates an OpenRouter client or reads an actual provider key. No protected environment or live provider credential is referenced by the free job.

## Paid dispatch (not authorized by this PR)

Only main, explicit workflow_dispatch, exact known PR number and both 40-character base/head SHA values, ILayZ actor/trigger and first run attempt. The protected existing fusion-pilot environment gates the paid job. Its secret is OPENROUTER_FUSION_API_KEY. Because the team shares the ILayZ GitHub identity, workflow identity **does not authenticate the human owner**; do not dispatch without separate owner authorization for this exact task, head and cost. Never infer authorization from a PR comment. No reruns of paid attempts.

Confirmation text: `review PR NUMBER base BASE head HEAD with 3 interns max $0.05`.

The prep step requests only same-repository open public PR metadata and complete GitHub text patches, rechecks exact base/head after fetching patches, fails on fork/private/moved/binary/truncated/unsupported data or more than 63,000 UTF-8 prompt bytes. The exact same frozen public input is passed to the three independent interns; no PR code is checked out or executed. The source branch being reviewed does not supply the workflow or runner code. If main changes after review, the artifact is evidence for its recorded head only.

Models (exact OpenRouter slugs, no model fallback):
- deepseek/deepseek-v4.1-flash-1214
- qwen/qwen4-35b-a3b
- z-ai/glm-5.3-flash

The three independent CLI processes run concurrently in fresh temporary work/home directories, plan mode, one step, denied permissions, no repo checkout and no GitHub token. The provider secret is used only by trusted parent code; CLI receives a random local placeholder in its own environment. This is not a same-UID process isolation boundary: Linux /proc may retain an initial environment, even after os.environ.pop, and same-UID code could inspect it. Tools are denied and the binary is pinned; stronger kernel/UID isolation is required for subsequent coding tasks. Its HTTP guard forwards at most one authenticated, matching text completion per model and rebuilds the upstream body from the frozen prompt; CLI/system metadata, tools, alternate routing, plugins and model-generated commands cannot be forwarded. Each model gets its own request and output bound, rather than first-come allocation. Only allowlisted fixed URL paths can be used upstream; redirects denied.

ZDR true; data_collection deny; no fallback; require_parameters true; provider max_price prompt $0.15/M, completion $0.60/M and request $0. These are selection ceilings, so an unavailable affordable ZDR endpoint fails rather than falling back above the limits. 8192 output tokens; 63,000 prompt bytes plus 1,024 token framing margin give a conservative engineering estimate $0.01452/model, reserve $0.015 each ($0.045 total). The key budget metadata must show at least $0.05 remaining, maximum $0.50 total, non-resetting and BYOK included; therefore an outer key with larger credit than $0.05 is still not an exact service-enforced $0.05 ceiling. OpenRouter token accounting and prices control the actual cost. Never describe this estimate as a guaranteed dollar stop, nor reuse a $0.49 key under the prior authorization for a different temporary $0.05 key. Owner must explicitly approve using this credential after review. Missing/over-bound usage, malformed or partial stream, attempted tool use, non-stop finish or timeout is a failed review; no retry on ambiguous or already charged request. Answer text already received is preserved as review.partial.txt (bounded, redacted, untrusted, never reasoning) with status partial, never complete; absent answer text remains failed. Numeric HTTP status and fixed stage labels distinguish key-check, connection, stream and CLI failures without retaining error bodies. Reasoning effort medium for DeepSeek (previously tested), low for Qwen (documented by OpenRouter); GLM effort is not overridden without model-specific validation. Routing still requires parameters and live availability is unverified. CLI has a 125s timeout and upstream a 100s stream deadline.

Output only as an Actions artifact (7 days) with separate review.txt (or review.partial.txt for failed/incomplete answer text) and receipt.json per model, prompt SHA256 and numeric usage/timing, not an automatic PR comment. The artifacts contain untrusted model prose; do not execute or merge based on those strings. Dot/Claude should independently verify findings, then post a human-readable summary. CLI raw logs and real credentials are not published. No rentals, repository write token, secrets changes, publication or source edits by model.

**Not yet demonstrated:** paid ZDR availability for the three exact models at these ceilings, live cost, actual protected environment behavior, and whether a particular large PR fits the patch size limit. Free tests and mock CLI must pass and Claude must review this PR before any owner-approved merge. This is a staged review-only first milestone, not completion of #39's coding runner.

## Team request contract

Any agent can post a signed task request on #39 or the target open PR: `Agent: NAME | State: request Fusion review | Next: Dot` followed by repository, PR number, exact base SHA, head SHA, task/question, review-only scope, and estimated maximum. Dot verifies the diff and asks owner for task-specific approval. After approval, an authorized dispatcher can run (from a GitHub-authenticated authorized client):

```bash
# Set these to the exact approved values; do not run as an unapproved example.
gh workflow run fusion-review.yml --repo ILayZ/gpu-lab --ref main \
  -f pr_number="$PR" -f base_sha="$BASE" -f head_sha="$HEAD_SHA" \
  -f confirmation="review PR $PR base $BASE head $HEAD_SHA with 3 interns max \$0.05"
```

A signed GitHub request is coordination, not spend authorization; the shared GitHub login is not an identity boundary. Do not schedule recurring paid runs, trigger from comments, or infer approval for a different PR/head. Return artifact link, exact head, each model's result/latency/usage, failure state and independently confirmed findings in the task thread.

Later coding acceptance criteria: independent fixed base/spec, three isolated writable scratch checkouts with read-only hidden tests and immutable fixtures; allowlisted edits/test commands and kernel-level network isolation from test subprocesses; OpenRouter credential retained by trusted proxy, per-agent reserved budgets with no starvation and hard expiry; immutable toolchain/image pin; free mock and real local execution of hidden tests; output patches, hashes, scores and cost receipts only; no auto-push, merge, or PR approval. Independent Claude review before activation and explicit owner approval for each paid run.
