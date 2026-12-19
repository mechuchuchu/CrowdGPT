# Refactoring handoff · 2026-12-19

**Resume in CrowdGPT-Server at Phase 6.** Client Phase 5 is complete.
Start with matching and rescue policy before moving pool lifecycle code.

## Check the workspace first

Both repositories use `code_seperate` (spelling intentional). The table lists
the main merges immediately before client Phase 4B step 4.

| Repository | Merge | Main | Release |
| --- | --- | --- | --- |
| CrowdGPT | `1b81163` | `a69b7cb` | 4.35 |
| CrowdGPT-Server | `cf4256e` | `b9e8e54` | 3.3 |

The server's new per-sender direct upload limit lives in
`coordinator/config.py`. The client already switches to chunks on HTTP 429.

```bash
cd /workspace
for repo in CrowdGPT CrowdGPT-Server; do
    git -C "$repo" status --short --branch
    git -C "$repo" log -6 --oneline --decorate
done
git -C CrowdGPT merge-base --is-ancestor 4279684 HEAD
git -C CrowdGPT-Server merge-base --is-ancestor 0c88073 HEAD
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
| Client 4B.4 | `b67b42c` | [UploadSlot](../crowdgpt_client/transport/lifecycle.py) serializes handoffs and owns worker startup, timing and shutdown. |
| Manual update | `7bdc3b3` | A busy client defers installation after the 600-second wait. See [shutdown limits](TRANSPORT.md#pause-shutdown-and-update). |
| Server 4 | `6aabe6c`, `bd53221`, `290c826` | Session operations, bounded header reads, staged files and final state checks. See the server submission path in `docs/CODE_STRUCTURE.md` and the Phase 4 recovery notes in the server plan. |
| Client 5A–5E | `d391dc6` through `4279684` | [Training modules](REFACTOR_PLAN.md#phase-5--model-dataset-and-training-components) cover sampling, transformer execution, optimizers, checkpoints and placement. |

Existing updaters need the embedded code. Edit modules under
`crowdgpt_client/`, register new ones in [the builder](../tools/build_client.py),
add their marker pairs to `client.py`, then run `python tools/build_client.py`
and commit both source and bundle. Leave the separate Metal block alone.

## First change to make

1. Read the server plan under Phase 6. Trace `_matchmake`,
   `_rescue_seat_fits` and `_take_rescue_seat` in `server.py`. Keep
   `pool_policy.py` responsible for overflow and check the lock order in
   the server plan before moving any mutations.
2. Freeze decisions with fixed clocks, pool membership and hardware reports.
   Include mixed precision, missing speed estimates and the existing solo
   fallback. Preserve the 3.2 per-precision scheduling rules.
3. Separate decision logic first. Keep activation, completion, queue
   draining, durable writes and delta pins with their current owners.

## Verification

Use the [clean snapshot instructions](REFACTOR_PLAN.md#reproduce-a-clean-test-snapshot)
with both repositories adjacent. In this workspace Python 3.12 is available
at `/venv/main/bin/python`. The CPU suites used a temporary HOME, two OpenMP
threads, hidden CUDA devices and offline Hugging Face mode. Importing the
server can create keys and a database. Keep live data out of test copies.

Run in the disposable client copy with Bash.

```bash
python tools/build_client.py --check
python -m pytest -o addopts=-s -q tests/test_{client_build,training_placement,rocm_fp32_autocast,gpu_preflight,a1_a3_client,attention_select,chunk_pacing,cohort_sampling,client_contract,client_delta_layout,shard_dataset,embed_head_dtype,ng_throughput,model_layout,checkpoint_continuation,unit_checkpoint,checkpoint_optout,engram_optimizer,optim_offload,training_fixes,hardware_change_next_round,low_vram_mode,gpu_select}.py
python -m pytest -o addopts=-s -q tests/test_{upload_slot,client_build,transport_upload,transport_contract,coordinator_rejected,upload_lifecycle,upload_slow_link,close_drain_rejected_upload,update_after_upload,stop_after_current,update_while_idle}.py
python -m pytest -o addopts=-s -q tests
```

Run in the disposable server copy with the same environment.

```bash
python -m pytest -q tests/test_{pool_policy,pool_rescue,pool_stability_and_matchmaking,throughput_step_budget,xpu_pooling}.py
python -m pytest -q tests/test_{direct_submit_admission,upload_state,upload_to_aggregation,engram_q4_and_guardrails,trust_limits}.py
python -m pytest -q tests
```

- Client `4279684` passed the bundle check, 205 focused tests and the full
  CPU suite (1,511 passed, 44 skipped, one expected failure, 16 warnings).
  The Phase 5 plan records the small RTX 3060 comparison. The server Phase 6
  baseline at `0c88073` passed all 121 matching and rescue tests.
- Server `290c826` passed 69 focused tests and 686 full CPU tests
  (one skipped, seven warnings). The client bundle check and 24 dataset
  and layout baseline tests passed at `c587edc`. No client code changed.
- Client `7bdc3b3` passed the bundle check, 176 focused tests and 1,504 full CPU tests
  (44 skipped, one expected failure, 16 warnings). The server submission
  subset passed all 38 tests at `cf4256e` with four warnings.
- After the main sync the bundle check passed. The full CPU suites passed
  with 1,500 client tests (44 skipped, one expected failure, 16 warnings)
  and 677 server tests (one skipped, seven warnings).
- Live training, full-scale GPU and Windows behavior, release signing
  and rollout remain unverified. The signed v4.35 manifest covers main's
  bundle. Signature verification of the refactored bundle is expected to
  fail until a release is signed. Keep release artifacts intact during extraction.
