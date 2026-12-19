# Client transport and file ownership

Phase 4A records the behavior of `client.py` on `code_seperate`. The client
runs one round producer per process. A completed upload can overlap the next
round. The following observations describe existing limits too.

## Coordinator retries

Phase 4B step 1 moved the shared GET and JSON POST loops to
[retry.py](../crowdgpt_client/transport/retry.py). The bundled adapters read
the configured servers and supply HTTP, logging, sleep and stop callbacks.
The standalone module has no network or environment dependencies.

| Request | Response handling | Wait accounting |
| --- | --- | --- |
| Task, status or heartbeat GET | Return the first HTTP response. Rotate on exceptions. | Sleep one second after the first exception and two after each later exception, including the last. |
| Upload init POST | Wait on 409, 429, 500, 502, 503, 504 and 524 at the same URL. Rotate on exceptions. | HTTP delays and network backoff share a budget of requested waits. A delay for an HTTP response must fit. A network retry checks the amount already spent before sleeping. |
| Finalize POST | Wait on 429 and 503. Pass 409 back to the finalize loop. | The caller requests a single attempt for exceptions. The outer loop owns the pending deadline. |

HTTP delays use integer `Retry-After` values with a one-second minimum,
otherwise exponential waits from five to sixty seconds. Each event wait
is capped at an hour. Direct delta POSTs, individual chunks, async polls
and weight downloads retain their own retry rules in `client.py`.

## Getting a task and its weights

1. `run_single_round_wrapper` builds auth, device, version and Engram capability
   headers. After `wait_for_round` it starts a `HeartbeatManager`. The runner
   closes it in `finally`, even on a repeated task or failed download.
   `close` signals shutdown, allows a running check up to three seconds to
   finish and returns any recorded refusal. Later replies cannot change it.
2. `fetch_task_metadata` adds hardware headers and asks for BF16 with
   `skip_weights=true`. It accepts JSON or length-prefixed metadata. It
   observes stop-after-current while waiting. Both task GETs start at the
   configured primary on each call. `_get_with_failover` rotates on exceptions
   for up to four attempts by default. HTTP responses go back to the caller
   for classification. A successful fallback does not change the configured
   server for subsequent requests.
3. The runner parses metadata before downloading weights. If the ID matches
   an active upload it waits via `_wait_for_upload(se)` and returns. The next
   round asks again. Otherwise it assigns `hb.tid`. When enabled, Hugging Face
   weights can satisfy the request from cache. If unavailable, `fetch_task`
   streams inline data into a bytearray, returns a memoryview after the JSON
   header and lets the runner reparse metadata and set the ID. There is no
   second duplicate check at that point. A user stop mid-stream raises
   `KeyboardInterrupt`. A heartbeat cutoff returns an empty pair.
4. `_download_file_with_progress` holds a per-path thread lock and a shared
   file lock. It rechecks the destination, resumes the worker's partial file
   with Range on 206, rewrites on 200 and publishes with `os.replace`.
   Interruptions leave resumable bytes. It removes oversized or unsatisfiable
   fragments. `fetch_weights_from_hf` checks published hashes on new downloads,
   unlinks mismatches and cleans unused matching partials after loading.
   `prune_hf_cache` also removes stale partials and prunes old blobs.
   `prefetch_latest_hf_weights` waits for the upload when given a stop event
   and uses the same cache without requesting a task.

## Upload state in client.py

| Name | Writer or owner | Readers |
| --- | --- | --- |
| `_upload_lock` | Created once at import | Only `_submit_delta_background` acquires it to publish the ID and start the thread. The slot wait occurs before acquisition. Multiple concurrent producers would need separate coordination. |
| `_upload_thread` | The submitter replaces the handle on each handoff. A dead handle stays until then. | `_upload_active` checks liveness and `_join_upload` snapshots the handle. |
| `_upload_timing` | The worker sets the round recorder and clears it in `finally`. | `_upload_delta_file` takes a local reference and records duration, bytes, tokens and acceptance. The worker finishes the captured recorder. |
| `_inflight_task_id` | The submitter sets it before start. The worker clears a matching ID on exit. | The round runner checks for a repeated task. The worker checks its own ID before clearing. |
| `_UPLOAD_ABORT` | Created unset at import. No production caller sets or clears it. | The worker passes it as the upload stop event. Chunk, retry, finalize and status loops check it. A blocking direct POST runs to completion or network timeout. |

All indirect thread readers use `_upload_active` from `_wait_for_upload`,
the round runner, `prune_hf_cache`, `_check_updates_between_rounds`,
`_idle_update_start`, `Api.update_now`, `_hw_warmup` and `_close_after_upload`.

## Delta ownership and network outcomes

- The runner creates a temporary delta in the worker state directory and
  deletes it on write failure. `_submit_delta_background` waits for a free
  slot while heartbeat polling continues. A stop or refusal during that wait
  discards the waiting file only. With a free slot the wait succeeds even
  when training has stopped. A failed `hb.commit()` discards the new file.
  A later refusal can end training while the committed upload continues.
- The daemon receives a path, size, metadata and callbacks. The model and
  optimizer stay with the runner. `_bg_emit` filters overlay and status events
  and forwards logs and task results. `_upload_delta_file` unlinks the file
  in `finally`. The worker also attempts cleanup on an escaping exception.
  Cache pruning skips stale deltas during an active upload.
- Small files use direct POST with gzip encoding except for NGD1. Selected
  HTTP failures or exhausted direct retries lead to chunked submission.
  Init adds byte count, chunk geometry and checksum. Each chunk retry reuses
  the index, bytes and digest. Init can rotate on exceptions, but subsequent
  chunk, finalize and status URLs use the original server argument. Keep
  this limitation visible when moving failover decisions.
- Finalize requests async processing. A 202 starts `_await_async_finalize`
  with upload and task IDs. It retries exceptions and pending results every
  five seconds within the transient budget. A persistent 202 raises a
  runtime error. An unanswered finalize followed by 404 instead raises
  `UploadUnconfirmed` and prevents direct resubmission. The UI receives
  `submitted` for success including `already_submitted`, `not_counted` for
  other duplicates or unconfirmed finalize, and `lost` for ordinary errors.

## Pause, shutdown and update

- TUI pause sets the training halt event. The running worker has its own
  event. `_join_upload` ignores training stop and joins in half-second steps.
  Headless normal completion, coordinator rejection and terminal cohort
  abort drain indefinitely unless stopped, when the cap is 15 seconds.
  Early auth and architecture errors can return without that join.
  Web shutdown uses a 15-second cap. A second interrupt calls `os._exit(130)`
  and can leave a partial upload and local file.
- Desktop close during upload stops training, waits without a deadline on
  a helper thread and then destroys the window. A second close bypasses
  the wait.
- GUI and headless round boundaries defer a ready restart until the worker
  exits. A stop cancels the waiting update. Without a stop callback the
  check defers while busy. Idle notices and startup checks skip uploads.
  `Api.update_now` during training approves the next boundary. Its separate
  idle path waits at most 600 one-second iterations, then can install even
  if still busy. This limit needs review before declaring Phase 4 complete.

## Regression coverage

Run the [Phase 4 checks](REFACTOR_PLAN.md#4a-freeze-task-and-upload-behavior).
`test_transport_contract.py` scripts HTTP and time, blocks real worker threads
on events and intercepts hard exit. `test_upload_slow_link.py` adds a throttled
loopback connection. The coordinator refusal, window close and update suites
exercise further terminal outcomes.
