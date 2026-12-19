# Client code structure

See the [refactoring plan and recovery notes](REFACTOR_PLAN.md) for the next phase and verification steps.

The desktop, terminal and web front ends share one round runner. The release
entry point is `client.py`. This guide distinguishes the files to edit from
the files an existing installation receives.

## Where to make a change

| Concern | Source | Boundary |
| --- | --- | --- |
| CLI, desktop and terminal | `client.py` | `parse_args`, `Api`, `run_gui`, `TerminalDashboard` and `_run_headless` manage user interaction. |
| Browser UI | `crowd_web.py`, `client.html` | Web routes and the page used by the client. |
| Hardware probe | [probe.py](../crowdgpt_client/hardware/probe.py) | Discover backends, GPU properties and optional optimizer support in a child process. |
| Device selection | [devices.py](../crowdgpt_client/hardware/devices.py) | Parse GPU lists, derive per-device worker IDs and check ROCm architecture support. |
| Task settings | [task_meta.py](../crowdgpt_client/task_meta.py) | Validate cohort learning rate and warmup, interpret cross-check fields and update the caller’s codec preferences. |
| Shard dataset | [dataset.py](../crowdgpt_client/dataset.py) | Discover chunk names, read ranges, prefetch and sample cohort windows by step. The bundle supplies live hardware headers for a new task. |
| Transformer | [model.py](../crowdgpt_client/model.py) | Register parameters and rotary buffers, embed tokens, run resident and streamed blocks and load flat weights. The client supplies block and Engram factories and the server parameter filter. |
| Optimizers | [optimizers.py](../crowdgpt_client/optimizers.py) | Group parameters, offload AdamW and update sparse Engram moments. The client supplies rates, optimizer mode and the low-memory row budget. |
| Task checkpoints | [checkpoint.py](../crowdgpt_client/checkpoint.py) | Save and restore model state, optimizer layout and training counters. The client chooses the worker directory and interval. |
| Precision and placement | [placement.py](../crowdgpt_client/hardware/placement.py) | Resolve native and cohort precision and budget the resident layers, head and loss chunk. |
| Training | `client.py` | `run_single_round_wrapper` coordinates task download, model setup, training, delta creation and handoff. |
| Engram rows | [engram.py](../crowdgpt_client/codecs/engram.py) | Select rows by update mass and pack Q4 values. |
| Sign compression | [ngd1.py](../crowdgpt_client/codecs/ngd1.py) | Encode 1,024-value blocks and build individual compressed NGD1 frames. |
| Sparse base updates | `crowd_sparse.py` | Encode sparse base coordinates separately from the Engram tail. |
| Coordinator retry and failover | [retry.py](../crowdgpt_client/transport/retry.py) | GET and JSON POST helpers use the URLs, HTTP calls and wait callbacks supplied by the client. |
| Weight downloads | [download.py](../crowdgpt_client/transport/download.py) | Read inline weights, resume streamed files and guard partials across threads and processes. |
| Weight cache | [cache.py](../crowdgpt_client/transport/cache.py) | Resolve Hugging Face files, validate URLs and hashes, prefetch missing files and prune old revisions. |
| Delta submission | [upload.py](../crowdgpt_client/transport/upload.py) | Send direct or chunked uploads and poll for completion. The caller handles the response and removes the file. |
| Background upload | [lifecycle.py](../crowdgpt_client/transport/lifecycle.py) | Serialize handoffs, filter UI events, finish timing and drain the worker. |
| Round and UI integration | `client.py` | Own heartbeat, interpret responses, remove consumed files and apply [shutdown and update policy](TRANSPORT.md#pause-shutdown-and-update). |
| Installation and release | `installer.py`, `tools/sign_release.py` | Install the application and sign release hashes. |

## Startup and task flow

1. The parent checks the probe cache and runs the bundled probe with
   `python -c` when necessary. The child applies the requested environment
   before importing PyTorch. It emits a JSON result prefixed by `@@HW@@`.
   The parent owns timeouts, retries, cache writes and UI notifications.
2. The device helpers accept explicit inputs. The client owns device binding
   and persists the user's selection.
3. The round runner calls `_parse_task_meta`. This adapter passes the sequence
   length and the shared codec preferences to `parse_task_meta`. Its ten return
   fields remain in the original order. A task can request a codec even when
   cohort training is disabled. A later legacy task clears those preferences.

4. The runner resolves the cohort precision before planning activation
   memory. `SotaGPT` supplies the live dimensions, placement and factories to
   `SotaGPTCore`. Keep module registration order stable, including the tied
   vocabulary weights. The server does not consume local Engram or adapter
   parameters in the flat base vector.
5. The runner builds optimizers for the selected mode before restoring the
   checkpoint. `UnitCheckpointStore` checks the optimizer layout before
   applying state. Resumed cohort sampling uses the saved micro-step.

## Source and distribution

Existing updaters replace `client.py`, `client.html` and `crowd_sparse.py`.
They cannot be relied on to install a new package before starting the updated
client. The development package therefore contains importable modules.
The build copies their function bodies and constants into marked regions of
`client.py`. The MLX Metal shader block has a separate generator,
`tools/gen_mlx_metal.py`, which reads an MLX checkout. The client build
leaves that block intact. The remaining code is maintained by hand.

1. Edit the module under `crowdgpt_client/`. Keep standalone imports
   above the inline marker. The bundle uses the imports already in `client.py`.
   The probe is a standalone script. The build embeds its entire source as
   `_HW_PROBE_SRC`, including its imports and main guard.
2. Run `python tools/build_client.py` at the repository root. Review and commit
   both the module and the updated regions. Regeneration replaces manual edits
   inside those regions.
3. Run `python tools/build_client.py --check` before signing. CI runs this
   check without importing the training stack. The check verifies source
   consistency and syntax. Runtime tests exercise the two execution paths.

The package must remain importable without starting the UI or contacting a
coordinator. Keep task policy, file ownership, logging and cancellation in
the caller. A codec must never import `client`.

## Wire checks

For a row of width D, Q4 writes one little-endian FP16 scale per group of
128 columns followed by two signed values per byte. The even column occupies
the low nibble. Each value is offset by eight. An unused high nibble encodes
zero. The row `[-7, 0, 7]` produces `00 3c 81 8f` in both repositories.

Run these tests with NumPy and PyTorch installed to exercise numeric paths.

```sh
python -m pytest -o addopts=-s tests/test_client_modules.py tests/test_rocm_arch.py tests/test_target_lr.py tests/test_target_warmup.py
python -m pytest -o addopts=-s tests/test_client_build.py tests/test_engram_q4_codec.py tests/test_ng_engram_mass.py tests/test_ng_codec.py
python -m pytest -o addopts=-s tests/test_client_contract.py tests/test_client_delta_layout.py tests/test_upload_lifecycle.py tests/test_update_ships_the_codec.py
```

## Remaining boundaries

The round runner still owns backend selection, optimizer policy and cancellation.
Keep checkpoint tensors and uploaded files alive until their consumers finish.
