"""Resumable weight transfers, partial-file ownership and inline task streams."""

import json
import os
import re
import struct
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

try:
    import msvcrt
except ImportError:
    msvcrt = None

# Inline in client.py below this line.
@contextmanager
def _cross_process_lock(lock_path, stop_evt=None, poll_s=0.2, *, blocking=True):
    """Serialize workers on a stable sidecar. Cleanup can skip a busy file."""
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    acquired = False
    windows = sys.platform == "win32" and msvcrt is not None
    try:
        if windows:
            if os.fstat(fd).st_size == 0:
                try:
                    os.write(fd, b"0")
                except OSError:
                    pass
        else:
            try:
                import fcntl
            except ImportError:
                # Preserve the thread-only fallback on unsupported platforms.
                yield True
                return
        while True:
            if stop_evt is not None and stop_evt.is_set():
                raise KeyboardInterrupt("Stop requested")
            try:
                if windows:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                acquired = True
                break
            except OSError as exc:
                if not windows and not isinstance(exc, BlockingIOError):
                    raise
                if not blocking:
                    break
                if stop_evt is None:
                    time.sleep(poll_s)
                elif stop_evt.wait(poll_s):
                    raise KeyboardInterrupt("Stop requested")
        yield acquired
    finally:
        if acquired:
            try:
                if windows:
                    os.lseek(fd, 0, os.SEEK_SET)
                    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        try:
            os.close(fd)
        except OSError:
            pass


def _download_lock(dest, locks, guard):
    with guard:
        return locks.setdefault(dest, threading.Lock())


def cleanup_weight_parts(root, locks, guard, *, suffix=None, older_than=None, on_remove=None):
    """Sweep one worker's leftovers or all stale fragments, skipping live writers."""
    for part in root.rglob("*" + (suffix or ".part")):
        try:
            worker = re.search(r"\.gpu-[0-9a-f]{8}\.part$", part.name)
            if suffix == ".part" and worker:
                continue
            if older_than is not None and part.stat().st_mtime >= older_than:
                continue
            tail = suffix or (worker.group() if worker else ".part")
            dest = part.with_name(part.name[:-len(tail)])
            lock = _download_lock(dest, locks, guard)
            if not lock.acquire(blocking=False):
                continue
            try:
                with _cross_process_lock(dest.with_name(dest.name + ".lock"), blocking=False) as idle:
                    if not idle:
                        continue
                    if older_than is not None and part.stat().st_mtime >= older_than:
                        continue
                    part.unlink()
                    if on_remove:
                        on_remove(f"[cache] removed stale {part.name}")
            finally:
                lock.release()
        except (OSError, ValueError):
            continue


def download_weight_file(url, dest, emit, stop_evt, *, expected_size, label, locks, guard,
                         suffix, get, timeout, clock=time):
    """Recheck the destination under both locks before opening a worker partial."""
    dest = Path(dest)
    expected = int(expected_size) if expected_size is not None else None
    with _download_lock(dest, locks, guard):
        with _cross_process_lock(dest.with_name(dest.name + ".lock"), stop_evt):
            if dest.exists():
                size = dest.stat().st_size
                if size == expected or (expected is None and size > 10_000_000):
                    return dest
                dest.unlink()
            tmp = dest.with_suffix(dest.suffix + suffix)
            for attempt in range(3):
                if stop_evt is not None and stop_evt.is_set():
                    raise KeyboardInterrupt("Stop requested")
                done = tmp.stat().st_size if tmp.exists() else 0
                if expected is not None and done > expected:
                    tmp.unlink()
                    done = 0
                try:
                    if done != expected:
                        _stream_weight_file(url, tmp, done, expected, label, emit, stop_evt, get, timeout, clock)
                    os.replace(tmp, dest)
                    return dest
                except Exception as exc:
                    if attempt == 2:
                        raise RuntimeError(f"Failed to download {label}: {exc}") from exc
                    emit("log", f"Download retry {attempt + 1} for {label}: {exc}")
                    clock.sleep(5 * (attempt + 1))


def _stream_weight_file(url, tmp, done, expected, label, emit, stop_evt, get, timeout, clock):
    headers = {"Range": f"bytes={done}-"} if done else {}
    response = get(url, headers=headers, stream=True, timeout=timeout, allow_redirects=True)
    try:
        if response.status_code == 416:
            tmp.unlink(missing_ok=True)
        if response.status_code not in (200, 206):
            response.raise_for_status()
        if response.status_code != 206:
            done = 0  # The server ignored Range. Replace the partial.
        remaining = int(response.headers.get("content-length", 0) or 0)
        total = expected if expected is not None else done + remaining
        last_emit = 0.0
        with open(tmp, "ab" if done else "wb") as out:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if stop_evt is not None and stop_evt.is_set():
                    raise KeyboardInterrupt("Stop requested")
                if not chunk:
                    continue
                out.write(chunk)
                done += len(chunk)
                now = clock.time()
                if now - last_emit > 0.25:
                    emit("overlay_progress", {"done": done, "total": total})
                    last_emit = now
        if expected is not None and done != expected:
            raise RuntimeError(f"Size mismatch for {label}: got {done}, expected {expected}")
    finally:
        if hasattr(response, "close"):
            response.close()


def read_inline_task(response, expected_bytes, emit, stopped, round_ended, clock):
    """Return a metadata/view pair, an empty pair on cutoff, or None to retry."""
    try:
        length = int(response.headers.get("content-length", 0) or 0)
        total = length if length > 0 else expected_bytes
        # One buffer for the entire ~1.9 GiB payload. Avoid a second weight copy.
        buf = bytearray()
        last = 0.0
        for chunk in response.iter_content(chunk_size=512 * 1024):
            if not chunk:
                continue
            if stopped():
                raise KeyboardInterrupt("Stop requested")
            if round_ended():
                emit("log", "Round ended while downloading weights; asking for the next task.")
                return None, None
            buf.extend(chunk)
            now = clock.time()
            if now - last > 0.25:
                emit("overlay_progress", {"done": len(buf), "total": total})
                last = now
    finally:
        response.close()
    emit("overlay_progress", {"done": len(buf), "total": total})
    emit("overlay_hide", {})
    emit("status", "preparing")
    if len(buf) < 4:
        emit("log", f"/fl/task returned only {len(buf)} bytes; retrying")
        clock.sleep(5)
        return None
    end = 4 + struct.unpack_from("<I", buf)[0]
    if end > len(buf):
        emit("log", "Truncated header; retrying")
        clock.sleep(5)
        return None
    metadata = json.loads(buf[4:end].decode())
    weights = memoryview(buf)[end:]
    emit("log", f"/fl/task inline: metadata OK, weights={len(weights):,} bytes")
    if len(weights) < expected_bytes:
        emit("log", f"⚠️ inline truncated at {len(weights):,}; retrying")
        clock.sleep(10)
        return None
    return metadata, weights
