# Refactoring handoff · 2026-12-19

**Resume in CrowdGPT at Phase 4B step 4.** The next change is to extract
the background upload lifecycle. Blocking network requests are already
extracted. Server Phase 4 submission validation is still open.

## Check the workspace first

The repositories are siblings under `/workspace`. Each has its own Git
history on `code_seperate` (spelling intentional). Both working trees were
clean before this documentation update. These are the revisions immediately
before the handoff, so newer documentation commits are expected.

| Repository | Last code change | Last checkpoint | Previous checkpoint |
| --- | --- | --- | --- |
| CrowdGPT | `9887156` | `9887156` | `3a5092e` |
| CrowdGPT-Server | `4881ea6` | `16a1791` (plan only) | `39cb570` (plan only) |

At inspection, each local branch was one commit ahead of its local
`origin/code_seperate` reference. These references were not refreshed.
Check local history before switching workspaces. The last main merges were
`8f7bce8` (client main `dfea3e2`) and `16c6eed` (server main `987f508`).

```bash
cd /workspace
for repo in CrowdGPT CrowdGPT-Server; do
    git -C "$repo" status --short --branch
    git -C "$repo" log -6 --oneline --decorate
done
git -C CrowdGPT merge-base --is-ancestor 9887156 HEAD
git -C CrowdGPT-Server merge-base --is-ancestor 16a1791 HEAD
```

If either ancestry check fails, inspect the branches and available commits
before editing. Preserve unrelated changes. The [client plan](REFACTOR_PLAN.md)
and `CrowdGPT-Server/docs/REFACTOR_PLAN.md` contain the phase history.

## Completed work

| Phase | Commit | Ownership and behavior |
| --- | --- | --- |
| Server 3A–3E | `4881ea6` through 3E | `coordinator/runtime.py` assembles state owners for delta pins, online queue, tasks, pools, weights and uploads. HTTP handlers and payload processing remain in `server.py`. |
| Client 4A | `eaf88bd` | [Transport inventory](TRANSPORT.md) and request, file and lifecycle regression tests. |
| Client 4B.1 | `385021b` | [retry.py](../crowdgpt_client/transport/retry.py) handles GET failover and JSON POST retries. |
| Client 4B.2 | `3a5092e` | [download.py](../crowdgpt_client/transport/download.py) and [cache.py](../crowdgpt_client/transport/cache.py) handle weight streams, resume, cache and prefetch. Cleanup skips partials held by another thread or process. |
| Client 4B.3 | `9887156` | [upload.py](../crowdgpt_client/transport/upload.py) sends direct and chunked deltas, finalizes and polls. Once a direct upload switches to chunks, a polling timeout cannot restart the direct POST. |

At this checkpoint `server.py` has 10,391 lines. The client bundle has
15,381 lines, including 9,642 outside generated regions (down from 10,110
at 4A). Existing updaters need the embedded code. Edit modules under
`crowdgpt_client/`, register new ones in [the builder](../tools/build_client.py),
add their marker pairs to `client.py`, then run `python tools/build_client.py`
and commit both source and bundle. Leave the separate Metal block alone.

## First change to make

1. Read [upload state and ownership](TRANSPORT.md#upload-state-in-clientpy).
   In `client.py`, trace `_upload_active`, `_wait_for_upload`, `_bg_emit`,
   `_submit_delta_background`, `_join_upload` and `_upload_delta_file`.
   Search tests for direct patches of the five upload globals before moving them.
2. Establish the focused test baseline below. Cover concurrent handoff and
   thread start failure before changing ownership. Currently a single round
   producer waits outside `_upload_lock`. The lock only protects publication
   and startup. Preserve the repeated-task guard in `run_single_round_wrapper`.
3. Move the worker lifecycle behind a single owner. Keep heartbeat polling
   live during slot waits. A refusal before `hb.commit()` discards only the
   waiting file. A pause or later refusal leaves a committed upload running.
   The worker must release the file after its last reader, finish timing,
   clear the task ID and forward rejection details without retaining tensors.
4. Recheck desktop close, web and CLI shutdown, and between-round updates.
   Record behavior changes separately. The idle manual update currently waits
   up to 600 seconds. A second interrupt can force exit. See the
   [shutdown inventory](TRANSPORT.md#pause-shutdown-and-update) for limits.

## Verification

Use the [clean snapshot instructions](REFACTOR_PLAN.md#reproduce-a-clean-test-snapshot)
with both repositories adjacent. In this workspace Python 3.12 is available
at `/venv/main/bin/python`. The last runs used a temporary HOME, two OpenMP
threads, hidden CUDA devices and offline Hugging Face mode. Importing the
server can create keys and a database. Keep live data out of test copies.

Run in the disposable client copy with Bash.

```bash
python tools/build_client.py --check
python -m pytest -o addopts=-s -q tests/test_{client_build,transport_upload,transport_contract,coordinator_rejected,upload_lifecycle,upload_slow_link,close_drain_rejected_upload,update_after_upload}.py
python -m pytest -o addopts=-s -q tests
```

- Client 4B.3 passed the build check, 140 focused tests and 1,480 full CPU
  tests with 44 skipped, one expected failure and two PyTorch warnings.
  The focused tests are included in the full total.
- Server 3E passed 644 CPU tests with one skip for the optional `pack_flat`
  helper. Only server documentation changed during client 4A and 4B so far.
- Live training, platform-specific GPU and Windows behavior, release signing
  and rollout remain unverified. The signed v4.33 manifest covers main's
  bundle. Signature verification of the refactored bundle is expected to
  fail until a release is signed. Keep release artifacts intact during extraction.
