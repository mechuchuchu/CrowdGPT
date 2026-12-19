# CrowdGPT refactoring plan and recovery notes

## Resume here

Read the [agent handoff](HANDOFF.md) for the tested revisions, current
verification results and first steps for the next change.

**Phase 4 complete, 2026-12-19.** Client upload ownership is documented
in `CrowdGPT/docs/TRANSPORT.md`. The server submission path and lock order
are in `CrowdGPT-Server/docs/CODE_STRUCTURE.md`. The server checkpoints
are `6aabe6c` (sessions), `bd53221` (validation and commit) and `290c826`
(limit tests). Next is **Phase 5 in CrowdGPT**. Start with deterministic
dataset fixtures before extracting `StreamingShardDataset`.

The two Git repositories are independent. Both use the branch
`code_seperate` (spelling intentional). The table records the original phase checkpoints.

| Milestone | CrowdGPT | CrowdGPT-Server |
| --- | --- | --- |
| Starting revision | `5e30218` | `5a23e53` |
| Phase 1, codec extraction | `4d01ae2` | `0382cb1` |
| Phase 2, hardware and settings | `a5db4a3` | `f0b555b` |
| Phase 2 entry point | `client.py`, 10,076 lines | `server.py`, 10,579 lines |

Use [Code structure](CODE_STRUCTURE.md) for current ownership. The companion
repository has its own `docs/REFACTOR_PLAN.md` with the other half of this
plan. Future module paths below are proposals. Locate functions by symbol
because the line numbers will change.

### Main sync after Phase 2 (2026-12-19)

Merged client `dfea3e2` and server `987f508` into the respective
`code_seperate` branches. The pre-merge checkpoints are `b65d209` and
`d5be5f6`. No queue or lock ownership changed.

The v4.33 MLX Metal block matches main. It is generated separately
from the Phase 2 modules. The signed v4.33 manifest covers main's
`client.py`. The refactored bundle has a different hash, so
`python tools/sign_release.py verify` fails as expected. Sign the final
bundle before release. Windows, ROCm and Apple GPU runtime checks remain open.

The clean Python 3.12 CPU snapshot passed the build check and the full
suite below with 1,454 passes, 44 skips and one expected failure.

### Recover the working context

Run from the directory containing both repositories, originally `/workspace`.

```bash
for repo in CrowdGPT CrowdGPT-Server; do
    git -C "$repo" status --short --branch
    git -C "$repo" log -5 --oneline --decorate
    git -C "$repo" diff --stat
    git -C "$repo" diff --cached --stat
done
git -C CrowdGPT merge-base --is-ancestor c587edc HEAD
git -C CrowdGPT-Server merge-base --is-ancestor 290c826 HEAD
```

An ancestry check exits with zero on success. If a revision is absent or
history has diverged, inspect local branches, remotes and available backups.
Compare the actual files with the milestones before resuming. Preserve
uncommitted work and inspect newer commits before following this snapshot.
The Markdown records intent and evidence. Restoring source requires the
Git objects or a source backup as well.

### Plan across both repositories

| Phase | Scope | Status at handoff |
| --- | --- | --- |
| 0 | Establish baseline tests and wire comparisons | Initial checks done. Expand fixtures with each extraction. |
| 1 | Separate Q4, NGD1 and dense conversions. Preserve legacy delivery. | Committed |
| 2 | Separate device discovery, task interpretation and server settings | Committed |
| 3 | Give server state explicit owners and preserve synchronization | Complete through 3E |
| 4 | Separate task downloads, uploads, validation and commit | Complete through server submission validation |
| 5 | Isolate client model, dataset, device placement and optimizers | Planned |
| 6 | Extract pool matching, lifecycle, queue draining and aggregation | Planned |
| 7 | Reduce the training round and HTTP endpoints to orchestration | Planned |
| 8 | Finish front ends, startup, packaging and compatibility checks | Planned |

Keep the wire format, endpoint behavior, update signature scheme, persistence
schema, training math and deployment topology stable throughout the moves.
Record intentional changes to these contracts separately. Existing
`crowdgpt_ng/`, `client_legacy.py` and the server's durable `orchestrator/`
are outside the replacement scope.

### Reproduce a clean test snapshot

Use a Python environment containing the project dependencies and pytest.
The last local CPU runs used Python 3.12 at `/venv/main/bin/python`.
Check the interpreter before reuse. Client subprocess tests override `PYTHONPATH`, so dependencies
must be visible to a fresh interpreter. The client requires `-s` because it
rewraps standard output. The commands below use one pytest process.

```bash
set -euo pipefail
snapshot=$(mktemp -d)
for repo in CrowdGPT CrowdGPT-Server; do
    mkdir "$snapshot/$repo"
    git -C "$repo" archive HEAD | tar -x -C "$snapshot/$repo"
done
clean_env=(env -i PATH="$PATH" HOME="$snapshot" OMP_NUM_THREADS=2 CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1)
printf 'Snapshot directory %s\n' "$snapshot"
(cd "$snapshot/CrowdGPT" && "${clean_env[@]}" python tools/build_client.py --check && "${clean_env[@]}" python -m pytest -o addopts=-s -q tests)
(cd "$snapshot/CrowdGPT-Server" && "${clean_env[@]}" python -m pytest -q tests)
```

This tests **committed HEAD only**. For an uncommitted change, copy the
changed and newly added source and test files into a fresh snapshot and
mirror intentional deletions before running the tests. Never copy live
databases, secrets, checkpoints or uploads. Keep the repositories adjacent
for integration tests. Importing `server.py` can open a database and create
keys. Use clean environment variables pointing only to disposable storage.
Offline Hugging Face mode alone does not disable all networking.

### Handoff after each change

- Keep the change small enough to revert independently. Record the baseline,
  test commands, skipped coverage and any failure that still needs attention.
- Update `CODE_STRUCTURE.md` for actual ownership and this file for remaining
  work. Record generated files and manual checks. Run `git diff --check`.
- If a change regresses behavior, reproduce it against the preceding revision
  in a separate snapshot. Revert only the affected change when authorized.
  Preserve regression fixtures and unrelated user edits.
- A source rollback cannot repair live data. Never replay production deltas,
  replace a database or roll back weights as part of a code-only refactor.

Copy this block into the next handoff and fill it with verified facts.

```text
Date and phase
Repository / branch / last tested revision
Local changes still outside Git
Modules moved and remaining callers
State owner, locks and file lifetime affected
Commands and results, including skips and untested environments
First action on resume
Rollback revision and compatibility concerns
```

## Client checkpoint

Phase 1 extracted Engram row selection, Q4 encoding and NGD1 framing.
Phase 2 extracted the child hardware probe, device selection helpers and
task metadata parsing. The Phase 2 CPU suite passed 1,412 tests with 29 skips
and one expected failure. Real GPU training, Windows installation, release
signing and fleet rollout remain unverified.

The entry point grew from 10,052 to 10,057 to 10,076 lines. Most of the
file remains hand-written. Extracted modules are also embedded in the
distribution file for old updaters. Measure progress by independently
testable responsibilities and the amount of hand-written orchestration.

Phase 3E completed server state assembly and upload session ownership.
The client stayed unchanged during Phase 3. Check the server plan for
finalization, cleanup and replay tests before changing transport.

## Editing the source safely

| Change | Edit first | Compatibility check |
| --- | --- | --- |
| Row selection or Q4 | `crowdgpt_client/codecs/engram.py` | Compare bytes and row order with the server decoder. |
| NGD1 frames | `crowdgpt_client/codecs/ngd1.py` | Check block length, little-endian packing and the last partial block. |
| GPU selection or identity | `crowdgpt_client/hardware/devices.py` | Preserve device order, worker ID length and ROCm architecture rules. |
| Child discovery | `crowdgpt_client/hardware/probe.py` | Run in a fresh child. Keep environment setup before PyTorch import and the `@@HW@@` JSON prefix. |
| Task settings | `crowdgpt_client/task_meta.py` | Preserve the ten-field result, logs, fallback defaults and codec reset on legacy tasks. |
| Coordinator retry and failover | `crowdgpt_client/transport/retry.py` | Preserve request identity, rotation order and wait budgets across GET, init and finalize. |
| Weight streams and shared cache | `crowdgpt_client/transport/download.py` and `cache.py` | Check resumed ranges, shared file replacement, worker-specific partials, cache hits and hash failures. |
| Blocking delta uploads | `crowdgpt_client/transport/upload.py` | Compare direct headers, init metadata, chunk bodies, hashes, finalization and status requests. |
| Unmarked application code | `client.py` | Verify that regeneration leaves the edited region intact. |

1. Locate every caller and check for source-based tests before extracting a
   function. Preserve public names through small adapters where needed.
2. Give each new module explicit inputs for state and callbacks. Keep
   standalone imports above the marker `# Inline in client.py below this line.`
   and check the bundle has the same imports. An inline function resolves its
   globals in `client.py`. Check for name collisions, default arguments and
   initialization order. The child probe is embedded as a complete script.
3. Register the path in `MODULES` in `tools/build_client.py`. Insert exactly
   one matching pair of `# BEGIN GENERATED <path>` and `# END GENERATED <path>`
   markers in the entry point. Edit generated content in its source module.
4. Regenerate and review both files. Run the standalone module tests and
   tests loading the bundled client. Include both in the same change.

```bash
python tools/build_client.py
python tools/build_client.py --check
git diff --check
git diff -- client.py tools/build_client.py
python -m pytest -o addopts=-s tests/test_client_build.py tests/test_client_modules.py tests/test_rocm_arch.py tests/test_gpu_select.py
python -m pytest -o addopts=-s tests/test_target_lr.py tests/test_target_warmup.py tests/test_client_contract.py
```

The first command rewrites managed regions. Use only `--check` when
inspecting a checkout with unknown pending edits.

## Phase 4 — transport and file ownership

### 4A. Freeze task and upload behavior

Completed in [the transport inventory](TRANSPORT.md) and
[the transport tests](../tests/test_transport_contract.py). The inventory
also records limits on shutdown, manual updates and upload failover.

Trace `fetch_task_metadata`, `fetch_task`, `_wait_for_upload`,
`_submit_delta_background`, `_upload_delta_file`, `_await_async_finalize`
and `_join_upload`. Inventory every reader and writer of the upload lock,
thread, timing record, in-flight task ID and abort event. Record who closes
the heartbeat, owns the path, deletes partial downloads and removes a
finished delta. Include GUI shutdown and updates between rounds.

Write tests with a fake clock, controlled network responses and temporary
files. Cover server rotation, a repeated task while its upload is active,
a slow link, duplicate chunk responses, asynchronous finalization, timeout,
pause, hard shutdown and an update requested during upload.

### 4B. Move small responsibilities first

1. **Complete.** [Coordinator retry and failover](../crowdgpt_client/transport/retry.py)
   receives HTTP, sleep and stop callbacks from the bundled adapters.
   Standalone and bundled tests cover rotation, response handling, wait
   budgets, version headers and task identity.
2. **Complete.** [Downloads](../crowdgpt_client/transport/download.py) and
   [cache operations](../crowdgpt_client/transport/cache.py) preserve shared
   publication and worker-specific partials. Cleanup checks the same thread
   and process locks as writers. The round runner still owns heartbeat.
3. **Complete.** [Blocking uploads](../crowdgpt_client/transport/upload.py)
   handle direct and chunked submission, finalization and status polling.
   After switching to chunks, a polling failure cannot restart direct
   submission. The client adapter handles UI reporting and file cleanup.
4. **Complete.** [UploadSlot](../crowdgpt_client/transport/lifecycle.py)
   serializes handoffs, separates training stop from upload abort, filters
   background events and finishes timing. Thread startup failure releases
   the slot and discards the waiting file. Manual updates defer if the
   client is busy at the end of the wait.

**Exit condition:** the same completed task is uploaded at most once by
the local runner, shutdown and update paths drain correctly, rejected
submissions reach the UI and no new mandatory download is introduced.

```bash
python -m pytest -o addopts=-s tests/test_transport_retry.py tests/test_transport_contract.py tests/test_coordinator_rejected.py
python -m pytest -o addopts=-s tests/test_transport_download.py tests/test_weight_cache_status.py tests/test_ng_cache.py tests/test_gpu_select.py tests/test_client_contract.py
python -m pytest -o addopts=-s tests/test_client_failover.py tests/test_multi_gpu_and_download_lock.py tests/test_client_delta_layout.py
python -m pytest -o addopts=-s tests/test_upload_slot.py tests/test_update_while_idle.py tests/test_transport_upload.py tests/test_upload_lifecycle.py tests/test_upload_slow_link.py tests/test_close_drain_rejected_upload.py tests/test_update_after_upload.py
```

## Phase 5 — model, dataset and training components

- Extract `SotaGPT` and `StreamingShardDataset` independently. Compare state
  dict keys, parameter iteration order, shapes, dtypes, shard position and
  deterministic samples on a tiny fixed fixture. The server consumes flat
  parameters in a specific order.
- Move the optimizer implementations and checkpoint logic separately.
  Verify a resumed run matches an uninterrupted run for the same seed,
  optimizer mode, accumulation and learning rate schedule. Keep large tensor
  lifetimes explicit and compare peak CPU and accelerator memory.
- Isolate device placement and precision planning. Autocast selection must
  precede memory planning. Preserve CPU fallback, offload, multi-GPU splits
  and the ability to change hardware at a round boundary. Test real devices
  where available and report untested backends.

```bash
python -m pytest -o addopts=-s tests/test_unit_checkpoint.py tests/test_checkpoint_continuation.py tests/test_checkpoint_optout.py
python -m pytest -o addopts=-s tests/test_engram_optimizer.py tests/test_optim_offload.py tests/test_training_fixes.py tests/test_hardware_change_next_round.py
```

## Phases 6–8 — integration, runner and release

During server aggregation extraction, use the client writer to generate
small deterministic dense, sparse and Q4 submissions. Compare decompressed
headers, offsets and payload bytes before comparing accepted metadata and
the resulting weights. Include missing optional fields from older clients.
The Q4 fixture `[-7, 0, 7]` must encode to `00 3c 81 8f`. Prior one-off checks
compared 24 Q4 shapes and 100 metadata combinations. Promote useful cases
to permanent tests as their owners move.

Reduce `run_single_round_wrapper` in order of execution. Keep acquisition,
preparation, training, serialization and upload handoff visible in one place.
Keep cancellation and cleanup explicit on every exit. Move desktop, terminal
and browser adapters separately. Verify CLI flags and exit codes, event names,
stop reasons, window close and update timing.

The possible split between a development entry point and a fully generated
release artifact is still a proposal. Existing updaters replace only
`client.py`, `client.html` and `crowd_sparse.py` at update time. Preserve
the existing download path, hash normalization and installer icon lookup.
Before changing packaging, stage an old three-file installation in a temporary
directory. Serve new files with a local test double, verify hashes, apply
the update and restart offline without `crowdgpt_client/` on the import path.
Test interruption, invalid hashes and rollback. The earlier smoke test verified
the happy path through CPU discovery and metadata parsing. It did not sign
or publish a release.

```bash
python -m pytest -o addopts=-s tests/test_api_cli.py tests/test_stop_reason.py tests/test_web_ui.py
python -m pytest -o addopts=-s tests/test_update_ships_the_codec.py tests/test_update_after_upload.py tests/test_client_html_repair.py
```

Before rollout, exercise all four pairings of the previous and candidate
client and server. Record exact revisions and compare task assignment,
upload acceptance, delta application, cleanup and restart. Keep a known-good
pair available for rollback. Signing, publishing and deployment are separate
release actions.
