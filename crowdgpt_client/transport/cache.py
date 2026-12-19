"""Content-addressed Hugging Face weight lookup, preparation and retention."""

import os
import re
import shutil

# Inline in client.py below this line.
def prune_weight_cache(root, revisions, cap_bytes, report):
    """Keep the latest blobs per role, then remove oldest blobs above the cap."""
    if not root.is_dir():
        return
    for path in root.iterdir():
        if path.is_dir() and path.name != "blobs":
            size = 0
            for item in path.rglob("*"):
                try:
                    if item.is_file():
                        size += item.stat().st_size
                except OSError:
                    pass
            shutil.rmtree(path, ignore_errors=True)
            report(f"[cache] removed legacy revision folder {path.name} ({size/1024**2:.0f} MB)")
    blobs = root / "blobs"
    groups = {}
    for path in blobs.glob("*.safetensors"):
        try:
            stat = path.stat()
        except OSError:
            continue
        role = path.name.split("__", 1)[0]
        groups.setdefault(role, []).append((stat.st_mtime, path, stat.st_size))

    for role, files in groups.items():
        files.sort(key=lambda item: item[0], reverse=True)
        for _, path, size in files[revisions:]:
            try:
                path.unlink()
                report(f"[cache] pruned old {role} weights ({size/1024**2:.0f} MB)")
            except OSError:
                pass

    # Recheck the shared directory after per-role pruning, including failed removals.
    retained = []
    for path in blobs.glob("*.safetensors"):
        try:
            stat = path.stat()
            retained.append((stat.st_mtime, path, stat.st_size))
        except OSError:
            continue
    total = sum(size for _, _, size in retained)
    retained.sort(key=lambda item: item[0])
    for _, victim, size in retained[:-1]:
        if total <= cap_bytes:
            break
        try:
            victim.unlink()
            total -= size
            report(f"[cache] pruned {victim.name} for size cap ({size/1024**2:.0f} MB)")
        except OSError:
            pass
    try:
        root.rmdir()
    except OSError:
        pass


def hf_head_identity(url, head):
    """Read the LFS content ID and size before following the CDN redirect."""
    try:
        response = head(url, allow_redirects=False, timeout=15)
        headers = response.headers
        cid = headers.get("X-Linked-Etag") or headers.get("ETag") or ""
        cid = re.sub(r"[^0-9A-Za-z]", "", cid.replace("W/", ""))[:64] or None
        size = headers.get("X-Linked-Size") or (headers.get("Content-Length") if response.status_code == 200 else None)
        return cid, (int(size) if size and str(size).isdigit() else None)
    except Exception:
        return None, None


def weight_blob_path(root, role, cid, size, revision):
    blobs = root / "hf_weights" / "blobs"
    blobs.mkdir(parents=True, exist_ok=True)
    key = cid or ("rev-" + re.sub(r"[^0-9A-Za-z]", "", str(revision or "main"))[:40])
    return blobs / f"{role}__{key}__{int(size or 0)}.safetensors"


def _require_hf_url(url, label):
    """Validate all coordinator-supplied URLs before making any requests."""
    from urllib.parse import urlsplit
    try:
        u = urlsplit(str(url))
        ok = u.scheme == "https" and u.hostname == "huggingface.co" and u.port in (None, 443) and not u.username
    except ValueError:
        ok = False
    if not ok:
        raise RuntimeError(f"{label}: weight URL is not on https://huggingface.co, refused: {str(url)[:120]}")
    return url


def _weight_sources(repo, revision, files, engram):
    sources = []
    for role in (("model", "engram") if engram else ("model",)):
        info = files.get(role) or {}
        label = f"{role}_bf16.safetensors"
        url = info.get("url") or f"https://huggingface.co/{repo}/resolve/{revision}/{label}"
        sources.append((role, label, _require_hf_url(url, label), info))
    return sources


def prepare_weight_files(md, se, emit, *, repo, engram, identity, head, blob_path, download, sha256):
    """Resolve both files before announcing downloads. Return paths for tensor loading."""
    config = md.get("weights") or {}
    if config.get("source") != "huggingface":
        raise RuntimeError("Task metadata does not advertise Hugging Face weights.")
    revision = config.get("revision") or "main"
    paths = {}
    hits = []
    missing = []
    for role, label, url, info in _weight_sources(repo, revision, config.get("files") or {}, engram):
        cid, hsize = identity(url)
        size = info.get("size") or hsize
        if not size:
            try:
                response = head(url, allow_redirects=True, timeout=30)
                size = int(response.headers.get("content-length", 0) or 0) or None
            except Exception:
                pass
        path = blob_path(role, cid, size, revision)
        paths[role] = path
        if path.exists():
            actual = path.stat().st_size
            cached = actual == int(size) if size is not None else actual > 10_000_000
            if cached:
                hits.append((label, cid))
                continue
        missing.append((label, url, path, size, (info.get("sha256") or "").lower()))
    if missing:
        emit("status", "downloading")
        emit("overlay_show", {"title_key": "dl_weights", "indeterminate": False})
        emit("log", f"Downloading {', '.join(job[0] for job in missing)} from Hugging Face...")
        for label, url, path, size, want in missing:
            download(url, path, emit, se, expected_size=size, label=label)
            if want:
                got = sha256(path)
                if got != want:
                    try:
                        path.unlink()
                    except OSError:
                        pass
                    raise RuntimeError(f"{label} SHA-256 mismatch: expected {want}, got {got}")
    emit("log", f"Weight cache: {len(hits)}/{len(paths)} hit ({100 * len(hits) // len(paths)}%)")
    for label, cid in hits:
        version = (cid or "rev " + str(revision))[:10]
        emit("log", f"♻️ {label} unchanged on Hugging Face ({version}…): using cached copy, no download")
    for path in paths.values():
        try:
            os.utime(path, None)
        except OSError:
            pass
    emit("overlay_hide", {})
    emit("status", "preparing")
    return paths


def prefetch_weight_files(se, emit, *, repo, engram, get, identity, blob_path, download):
    """Warm the latest revision without reserving a coordinator task."""
    response = get(f"https://huggingface.co/api/models/{repo}", timeout=15)
    if not response.ok:
        return
    revision = response.json().get("sha")
    if not revision:
        return
    for role, label, url, _ in _weight_sources(repo, revision, {}, engram):
        if se is not None and se.is_set():
            return
        cid, size = identity(url)
        path = blob_path(role, cid, size, revision)
        if path.exists() and (size is None or path.stat().st_size == int(size)):
            continue
        download(url, path, emit, se, expected_size=size, label=label)
