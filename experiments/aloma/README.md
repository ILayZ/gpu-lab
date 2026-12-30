# ALoMa synthetic planar diagnostic (first GPU Lab paper experiment)

Paper: [ALoMa: Affine Correspondences Beyond Patches, arXiv:2611.18170v2](https://arxiv.org/abs/2611.18170v2), revised 18 Dec 2026. Source commit [ecc947d44ddc9d50387e887bbedc743d65ffac00](https://github.com/davnords/LoMa/tree/ecc947d44ddc9d50387e887bbedc743d65ffac00). Source code MIT, except the matcher inherits Apache-2.0 from LightGlue; the public author-provided evaluation checkpoints are separate from code licensing. No separate checkpoint license was found on the storage release. Use only internal research/evaluation as intended by the author's public instructions; no redistribution or commercial use or assertion that training sources are unrestricted. [Official LoMa weights](https://github.com/davnords/storage/releases/expanded_assets/loma), [ALoMa weights](https://github.com/davnords/storage/releases/expanded_assets/affcorresps) contain exact SHA256 for the two downloaded files. The full model's tensor state supplies its auxiliary detector and DINOv2 constructor weights, avoiding unrelated downloads. Verify SHA before weights-only loading; require strict full tensor loading. Do not copy model weights into GitHub/artifacts.

**Paper reference, not measured here:** Table 12 HPatches pixel-frame ALoMa-B median Frobenius x100 1.5, residual rotation 0.25 degrees. The paper retains positive GT affine and point matches within 3 canonical 480px pixels; H200 matcher-only throughput reported 51.1 pairs/sec. Their SIFT+HardNet+S3Esti is not our OpenCV SIFT baseline. Their relative-pose/solver and training results are out of scope. [Paper tables 1, 11, 12](https://arxiv.org/html/2611.18170v2).

**Our experiment** uses original deterministic RGB textures (no third-party dataset, no game images) with analytic affine, projective viewpoint, illumination, and occlusion transforms. Full HPatches sequence ZIP is publicly advertised for research with original-source citations but individual underlying photo permissions and a separate dataset license were not established; no download or use. Synthetic diagnostic cannot confirm the paper's HPatches or downstream performance. No tuning on evaluation results.

- 4 fixed pairs x 3 repeats, 224x224, 512 maximum detected keypoints, batch of one pair, 4 CPU threads. GPU and CPU same configuration and mixed precision, torch 2.11.0 / torchvision 0.26.0 (CPU or cu128 build). Lower input resolution than paper and upstream path defaults; this is a cheap feasibility check.
- LoMa-B / ALoMa-B use pinned original matcher+detector+descriptor; OpenCV SIFT uses capped keypoints and mutual 0.8 ratio matches. SIFT affine is only similarity (scale/angle), LoMa-B has no affine prediction (N/A). Learned output coordinates shifted from image-edge convention to OpenCV pixel centers; known homographies are pixel-center based.
- Report pair-macro mean of matching success fractions at 1/3/5/10 canonical pixels (explicit discrete mAA, not paper's benchmark). All predicted matches counted: out-of-bounds, occluded or nonfinite predictions are failures (both GT and predicted destination visibility are checked); zero matches have zero accuracy. Coverage and inlier coverage use requested keypoint cap, transfer p50/p95 are visible-match conditional with counts. Frobenius x100 and residual closest proper rotation use analytic Jacobian and positive determinants on GT point-inliers ≤3 canonical pixels; report native inlier counts and a separate common-support ALoMa/SIFT comparison with mutual nearest source+destination anchors ≤3px and both valid affines. These are local approximate anchors, not identical detectors.
- Quality metrics use first repeat only, while latency uses all three. Timing: warmup excluded, synchronized GPU end-to-end from in-memory image through transfer, detection, description, matching and CPU output, and cached feature matching-only separately. No image disk loading/download or model construction in timing. Each method p50/p95 over 12 calls, peak allocated/reserved GPU bytes and process RSS. SIFT on CPU even in CUDA run. Four pairs too small for broad statistical conclusions.

## Run

Free CPU preflight through PR CI: `bash experiments/aloma/run.sh cpu`. This installs pinned CPU torch, exact inference dependencies and downloads the two author checkpoints into local work directory, verifies hashes, clones pinned upstream source, performs real inference and uploads aggregate report/logs only. 
GPU command on already authorized, pinned CUDA 12.8 image: `bash experiments/aloma/run.sh cuda`. The GPU Lab manifest is `experiments/gpulab/manifests/aloma.json`, with the same verified template image digest, RTX 4090, ≤$0.30/hour, max 1-hour provider TTL and 80GB disk. The common controller is not deployed; production gates in GPU Lab README still apply, no live workflow or credentials configured here.

Estimate only: 1.4GB checkpoint transfer (~1–3 minutes on fast provider network), image pull/install/setup (~2–5min), inference tens of seconds, so typical total 5–10min at $0.30/h ≈ $0.025–0.05; hard max $0.30 one rental and daily $1 cap. Confirm exact quote, free CPU results and separate expense authorization before any paid run.

**No new paid work is done by this PR.**

### Standalone GPU route (separate review/owner approval required)

This manual route uses the already GPU-proven hardened Madrona controller
with one explicit, isolated ALoMa mode (not the unactivated C controller).
Same protected environment, shared concurrency lock with Madrona, distinct
`aloma-bench-<run_id>` name and path, owner/main/first-attempt exact workflow
check. Run free quote-only first; inspect provider account/zero-charge and
free exact CPU/CUDA-template CI. Only after owner approves one actual rent,
dispatch the separate exact ALoMa rent confirmation. One named paid POST
maximum even on documented definitive rejection; no retry or migration.
Fresh public inventory+native dry-run, exact template, one 24GB 4090, capped
rate including tolerance, scheduled 54min/absolute 1h provider TTL. Existing
external watchdog must bind exact run/UUID/name and verify dashboard removal
and final billing; seed/check daily $1 cap before dispatch.

Controller captures bounded allowlisted log/report files periodically,
then final retrieval before guarded DELETE; rejects unstable archive rather
than overwrite prior valid snapshot; records local byte counts/SHA-256 of
collected files in receipt. On failed/unreachable capture, preserves previous
valid snapshot and explicit partial/unavailable status, then removes only
its exact UUID and expected_name. Runner artifact uploads after deletion,
as in proven standalone Madrona. **This is not C's independently durable
pre-DELETE storage acknowledgement.** If the runner dies before upload,
last local snapshot may be lost; provider TTL and external watchdog still
apply. No claim that Phase C live cleanup or budget ledger deployment is
complete. No automatic schedule, new key or paid dispatch is in this PR.
