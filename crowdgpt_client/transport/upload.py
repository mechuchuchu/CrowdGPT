"""Blocking delta submission. The caller owns the worker, file and UI outcome."""

import hashlib
import io
import os

# Inline in client.py below this line.
class UploadUnconfirmed(Exception):
    """The coordinator may have counted the upload. Do not send it again."""


def _sha256_file(path, piece=8 * 1024 * 1024):
    digest = hashlib.sha256()
    with open(path, "rb") as source:
        for block in iter(lambda: source.read(piece), b""):
            digest.update(block)
    return digest.hexdigest()


def submit_delta(srv, headers, path, size, meta, emit, stop, *, direct_limit, post, sleep, chunked):
    """Return the coordinator response without removing the completed file."""
    if size <= direct_limit:
        for attempt in range(3):
            try:
                response = _post_direct_delta(srv, headers, path, meta, post)
            except UploadUnconfirmed:
                raise
            except Exception as exc:
                if attempt == 2:
                    emit("log", f"Direct submit failed: {exc}; trying chunked upload")
                    break
                sleep(2 ** attempt)
                continue
            if response.status_code not in (413, 429, 500, 502, 503, 504, 524):
                return response
            break
    # A chunked finalize may still be running after polling times out.
    # Never feed a failure from this session back into the direct retry loop.
    return chunked(srv, headers, path, meta, emit, stop)


def _post_direct_delta(srv, headers, path, meta, post):
    request_headers = {"Content-Type": "application/octet-stream", **headers}
    if meta.get("deltaCodec", "off") != "ngd1":
        request_headers["Content-Encoding"] = "gzip"
    # File-like bodies keep a slow but progressing connection alive.
    with open(path, "rb") as source:
        body = io.BytesIO(source.read())
    return post(f"{srv}/fl/submit", headers=request_headers, data=body, timeout=600)


def submit_chunked(srv, headers, path, meta, emit, stop, *, chunk_size, submit_once):
    """Restart with smaller chunks on a size rejection, down to 8 MiB."""
    minimum = 8 * 1024 * 1024
    while True:
        try:
            return submit_once(srv, headers, path, meta, emit, stop, chunk_size)
        except UploadUnconfirmed:
            raise
        except Exception as exc:
            if chunk_size <= minimum or ("CHUNK_TOO_LARGE" not in str(exc) and "413" not in str(exc)):
                raise
            chunk_size = max(minimum, chunk_size // 2)
            emit("log", f"Chunk too large. Reducing to {chunk_size / (1024 * 1024):.0f} MB and retrying.")


def _post_delta_chunk(url, headers, part, progress, emit, stop, *, post, clock, budget_s):
    request_headers = {**headers, "Content-Type": "application/octet-stream",
                       "X-Chunk-Sha256": hashlib.sha256(part).hexdigest()}
    deadline = clock.monotonic() + budget_s
    attempt = 0
    while True:
        try:
            # A failed POST may have consumed the stream. Rewind by creating a fresh one.
            response = post(url, data=io.BytesIO(part), headers=request_headers, timeout=300)
            if response.status_code == 413:
                raise RuntimeError("CHUNK_TOO_LARGE")
            response.raise_for_status()
            return
        except Exception as exc:
            if "CHUNK_TOO_LARGE" in str(exc):
                raise
            refused = getattr(exc, "response", None)
            if refused is not None and refused.status_code == 429:
                try:
                    delay = max(1, int(refused.headers.get("Retry-After", "60")))
                except (TypeError, ValueError):
                    delay = 60
                emit("log", f"⏳ Server rate-limited chunk {progress}; waiting {delay}s")
                clock.sleep(min(delay, 3600))
                continue
            attempt += 1
            if stop.is_set() or clock.monotonic() >= deadline:
                raise
            emit("log", f"Chunk {progress} retry {attempt}: {exc}")
            clock.sleep(min(30, 2 ** attempt))


def submit_chunks_once(srv, headers, path, meta, emit, stop, chunk_size, *,
                       post_json, post, clock, budget_s, finalize):
    """Initialize a session, send its indexed chunks and request finalization."""
    total = os.path.getsize(path)
    chunks = max(1, (total + chunk_size - 1) // chunk_size)
    payload = {**meta, "totalBytes": total, "chunkSize": chunk_size,
               "chunks": chunks, "checksum": _sha256_file(path)}
    mib = 1024 * 1024
    emit("log", f"Initializing chunked upload: {chunks} chunks, {total / mib:.1f} MB total")
    response = post_json(f"{srv}/fl/submit/init", payload, headers, emit, stop,
                         timeout=60, retries=4, srv=srv, budget_s=budget_s)
    if response.status_code == 413:
        raise RuntimeError("CHUNK_TOO_LARGE")
    if not 200 <= response.status_code < 300:
        return response
    upload_id = response.json().get("uploadId")
    if not upload_id:
        raise RuntimeError("Server did not return uploadId")
    for index in range(chunks):
        if stop.is_set():
            raise KeyboardInterrupt("Stop requested")
        start = index * chunk_size
        end = min(total, start + chunk_size)
        with open(path, "rb") as source:
            source.seek(start)
            part = source.read(end - start)
        progress = f"{index + 1}/{chunks}"
        url = f"{srv}/fl/submit/chunk?uploadId={upload_id}&index={index}"
        _post_delta_chunk(url, headers, part, progress, emit, stop, post=post, clock=clock, budget_s=budget_s)
        del part
        emit("overlay_progress", {"done": end, "total": total})
        emit("log", f"  ✓ chunk {progress} ({end / mib:.1f}/{total / mib:.1f} MB)")
    emit("log", "Finalizing chunked upload...")
    return finalize(srv, headers, upload_id, emit, stop, task_id=meta.get("taskId"))


def finalize_upload(srv, headers, upload_id, emit, stop, *, task_id, clock, post_json,
                    poll_status, pending_s, poll_s):
    """A conflict after an unanswered POST may mean the first attempt is still running."""
    url = f"{srv}/fl/submit/finalize"
    payload = {"uploadId": upload_id, "async": True}
    if task_id is not None:
        payload["taskId"] = task_id
    unanswered = 0
    deadline = None
    told = False
    while True:
        try:
            response = post_json(url, payload, headers, emit, stop, timeout=900, retries=1, srv=srv,
                                 quiet=(404, 409) if unanswered else ())
        except Exception as exc:
            unanswered += 1
            if deadline is None:
                deadline = clock() + pending_s
            if clock() >= deadline:
                raise UploadUnconfirmed(f"no answer to finalize for {pending_s // 60} min (last: {exc})")
            emit("log", f"Finalize retry {unanswered}: {exc}")
            if stop.wait(min(poll_s, 2 ** unanswered)):
                raise KeyboardInterrupt("Stop requested")
            continue
        if response.status_code == 202:
            return poll_status(srv, headers, upload_id, task_id, emit, stop)
        if unanswered and response.status_code == 409:
            if clock() >= deadline:
                raise UploadUnconfirmed(f"the server was still finalizing it after {pending_s // 60} min")
            if not told:
                emit("log", "⏳ The server is still finalizing this upload from the attempt that timed out; "
                            f"checking every {poll_s}s for up to {pending_s // 60} min")
                told = True
            if stop.wait(poll_s):
                raise KeyboardInterrupt("Stop requested")
            continue
        if unanswered and response.status_code == 404:
            raise UploadUnconfirmed("the coordinator no longer knows this upload: the attempt that timed out "
                                    "most likely finished it, unless the server restarted in between")
        return response


def poll_upload_status(srv, headers, upload_id, task_id, emit, stop, *, get, clock, budget_s):
    """Poll only the coordinator that received the chunks, including on retries."""
    deadline = clock() + budget_s
    told = False
    while True:
        if stop.is_set():
            raise KeyboardInterrupt("Stop requested")
        try:
            response = get(f"{srv}/fl/submit/status", headers=headers,
                           params={"uploadId": upload_id, "taskId": task_id}, timeout=30)
        except Exception as exc:
            if clock() >= deadline:
                raise
            emit("log", f"Finalize poll retry: {exc}")
        else:
            if response.status_code != 202:
                return response
            if clock() >= deadline:
                raise RuntimeError(f"Async finalize still running after {budget_s}s")
            if not told:
                emit("log", "⏳ Server is finishing the upload in the background; waiting for its result...")
                told = True
        if stop.wait(5):
            raise KeyboardInterrupt("Stop requested")
