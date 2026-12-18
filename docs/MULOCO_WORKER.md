# MuLoCo worker for Linux CUDA

This proposal branch includes the worker and a draft HTTP v1 contract for the
coordinator. Run it from this checkout on Linux with a CUDA-capable PyTorch
installation. The smoke run used PyTorch 2.14.1+cu132 and TorchAO 0.18.0 on an
RTX 3060.

```sh
python -m pip install -r requirements-worker.txt
python -m crowdgpt_worker --server https://your-coordinator.example --device 0
```

Set `CROWDGPT_TOKEN` in the worker environment when the coordinator uses bearer
authentication. Loopback URLs can use HTTP for local testing. `--once` handles a
single attempt, a pending submission, or an empty claim. `--state` selects the
root directory for cached artifacts and results awaiting a receipt.

## Worker components

| Module | Responsibility |
| --- | --- |
| `contracts.py` | Task and result types, coordinator and training interfaces |
| `http_v1.py` | HTTP routes, capabilities, assignment parsing, uploads, and receipts |
| `worker.py` | Claims, heartbeats, SHA-256 verification, artifact cache, and pending result recovery |
| `training.py` | Pinned checkpoint and data range, local optimizer steps, and endpoint-minus-parent delta |
| `nvfp4.py` | Mixed update serialization and independent FP32 decoding |

Producer and verifier use the same training entry point. A verifier receives a
pinned task and recomputes its own delta. The coordinator can use the decoder to
compare submitted packets. Model and gradient computation can run with any
adapter that supplies the worker's task and artifact contract.

A completed packet and its metadata are stored before upload. After an upload
failure or restart, the worker sends the same packet and metadata before claiming
new work. Downloads preserve partial artifacts and request the remaining bytes
with HTTP Range. When the coordinator responds with a full object the worker
restarts the file and verifies it against the original SHA-256 pin.
Use `--multipart-upload` with a compatible coordinator to continue interrupted
uploads from the parts already saved by object storage. The default PUT path
sends the whole packet. Work interrupted during training is recovered by
coordinator reassignment after the lease expires.
One process per worker state directory is enforced with a Linux file lock.

## Draft HTTP v1 contract

| Request under `/worker/v1` | Request and response |
| --- | --- |
| `POST /claims` | Worker capabilities JSON. Returns an assignment as JSON or `204` when idle. The coordinator should return the worker's outstanding attempt if a claim response was lost. |
| `GET /objects/{sha256}` | Raw artifact bytes, scoped to the worker's authorization. |
| `POST /attempts/{attempt_id}/heartbeat` | JSON with `completed_steps`. Returns `204` or a JSON acknowledgment. |
| `PUT /attempts/{attempt_id}/result` | Raw packet and compact JSON in `X-CrowdGPT-Result`. Returns a JSON receipt containing `run_id`, `task_id`, `attempt_id`, and `packet_sha256`. |

The result header carries the receipt fields plus `parent_commit`,
`parent_sha256`, `steps`, and `valid_tokens`. Once the coordinator has persisted
a result, an identical PUT should return its original receipt even if the lease
has subsequently ended. For an attempt retired before acceptance, return `410`
on attempt endpoints. A different result for an existing submission should
return `409`. The worker retries network failures, `408`, `425`, `429`, and
`5xx` responses and keeps saved packets on other submission errors.

Assignments carry `profile`, `codec`, `run_id`, `task_id`, `attempt_id`, `role`,
`parent_commit`, `parent`, `tokens`, `model`, and `training`. IDs use letters,
digits, hyphens, and underscores. Each artifact specifies `sha256` and `size` in
bytes. The worker checks cached and downloaded bytes against both values.

- `model` carries `layout_sha256`, `width`, `layers`, `heads`, `vocab_size`, and
  `sequence_length`.
- `training` carries `token_offset`, `seed`, `precision`, `steps`, `microbatch_size`,
  `accumulation`, `muon_lr`, `adamw_lr`, `schedule_step`, `schedule_steps`,
  `warmup_steps`, and `valid_tokens`.

Additive response fields are accepted. Unsupported task profiles and codecs
are rejected explicitly. Keep draft HTTP details in the adapter when the
coordinator integration changes.

### Resumable transfer

The optional `Range: bytes={offset}-` request on the object endpoint expects
`206` with a matching `Content-Range`, or `200` with the complete object. Serve
artifact bytes with identity HTTP encoding, including artifacts already
compressed on disk.

With `--multipart-upload`, use these endpoints under
`/worker/v1/attempts/{attempt_id}`.

| Request | Response |
| --- | --- |
| `POST /result/upload` | Accepts the same fields as `X-CrowdGPT-Result` plus `size`. Returns `upload_id`, `part_size` in bytes, and `parts` containing each already-stored `part` number and `etag`. After acceptance, returns `{"receipt": {...}}`. |
| `POST /result/upload/{upload_id}/parts/{part}` | Accepts an empty JSON object and returns the part-scoped signed PUT `url`. The storage endpoint returns the part `ETag`. |
| `POST /result/upload/{upload_id}/complete` | Accepts the ordered `parts` array. Returns the same receipt as the whole-packet PUT. |

The coordinator owns the durable upload record and resumes the same session
for the same attempt and packet hash. Before finalizing it assembles the object,
verifies the packet length and SHA-256, checks the attempt lease, and persists a
receipt for retry. The worker obtains fresh signed part URLs as needed and sends
coordinator credentials only to the coordinator.

### Proposed zstd and Xet transport

Use zstd plus Xet as an optional artifact backend for the pilot. Start with
independent 1 MiB zstd level-1 frames and Xet's automatic compression policy,
the settings measured in Research. The coordinator continues to own task
leases, packet acceptance, and receipts. The checkpoint and result identities
refer to the original bytes. Before decoding an update, the coordinator
reconstructs and decompresses the artifact and verifies the original packet
size and SHA-256. The worker applies the same check after retrieving a parent
checkpoint or token file.

Compare this backend against zstd over HTTP Range and multipart on the same
workers and network. The measured zstd/Xet comparison used a local CAS. The
pilot worker currently implements the HTTP transport paths described above.

## Training and packet profiles

`pilot-gpt-muon-adamw-v1` uses the research pilot's GPT layout. The checkpoint is
FP32 safetensors. The layout hash covers the compact JSON list of
`[parameter_name, shape]` pairs in declared order, as produced by
`training.parameter_layout`. Token artifacts contain little-endian 32-bit
signed integers. A sample reads `sequence_length + 1` tokens and advances by
`sequence_length`. The task consumes exactly
`steps × accumulation × microbatch_size × sequence_length` target tokens. Each
attempt starts with fresh optimizer state. The learning-rate schedule uses
`schedule_step` as the zero-based start offset and applies warmup and cosine
decay to the pinned optimizer-specific peak rates.

`fp32` disables autocast and uses full-precision FP32 matrix multiplication
for FP32 inputs. `bf16` enables BF16 autocast. Both keep FP32 model parameters
and use the math SDPA backend. PyTorch Muon internally uses BF16 for its
Newton–Schulz iterations in both profiles. The server receives the GPU model,
compute capability, and software versions in the claim for replay matching.

`nvfp4-mixed-1d-v1` groups the endpoint-minus-parent deltas by tensor rank.
Within each group, tensors follow the declared parameter order. The packet starts
with the 2D group in the research NVFP4 format: little-endian uint32 matrix element
count, FP32 global scale, packed E2M1 values, and one E4M3 scale per 16 padded
elements. The trailing 1D group contains raw little-endian BF16 for `bf16` tasks
and raw little-endian FP32 for `fp32` tasks. Use the pinned layout and precision to
decode the packet into FP32 in the original parameter order. Error feedback and
sparsity are disabled.

Run the adapter and worker contract tests with
`python -m unittest discover -s tests -v`.
