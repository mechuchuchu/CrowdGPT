"""Translation between the draft HTTP v1 contract and worker task objects."""

import http.client
import json
import math
import re
from dataclasses import asdict
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from .contracts import Artifact, CODEC, CoordinatorError, LeaseEnded, PROFILE, Result, Task, Unavailable


_DIGEST = r"[a-f0-9]{64}"
_ID = r"[A-Za-z0-9_-]{1,128}"
_MAX_JSON = 2 * 1024 * 1024


def _object(value):
    if not isinstance(value, dict):
        raise ValueError("expected a JSON object")
    return value


def _string(data, key, pattern):
    value = data[key]
    if not isinstance(value, str) or not re.fullmatch(pattern, value):
        raise ValueError(f"invalid {key}")
    return value


def _int(data, key, minimum=1, maximum=2**63 - 1):
    value = data[key]
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"invalid {key}")
    return value


def _rate(data, key):
    value = data[key]
    if type(value) not in (float, int) or not 0 < value <= 1 or not math.isfinite(value):
        raise ValueError(f"invalid {key}")
    return float(value)


def _artifact(value):
    data = _object(value)
    return Artifact(_string(data, "sha256", _DIGEST), _int(data, "size"))


def _task(data):
    _string(data, "profile", re.escape(PROFILE))
    _string(data, "codec", re.escape(CODEC))
    model = _object(data["model"])
    training = _object(data["training"])
    task = Task(
        run_id=_string(data, "run_id", _ID),
        attempt_id=_string(data, "attempt_id", _ID),
        task_id=_string(data, "task_id", _ID),
        role=_string(data, "role", "producer|verifier"),
        parent_commit=_string(data, "parent_commit", _ID),
        parent=_artifact(data["parent"]),
        tokens=_artifact(data["tokens"]),
        layout_sha256=_string(model, "layout_sha256", _DIGEST),
        width=_int(model, "width"),
        layers=_int(model, "layers"),
        heads=_int(model, "heads"),
        vocab_size=_int(model, "vocab_size"),
        sequence_length=_int(model, "sequence_length"),
        token_offset=_int(training, "token_offset", 0),
        seed=_int(training, "seed", 0),
        precision=_string(training, "precision", "fp32|bf16"),
        steps=_int(training, "steps"),
        microbatch_size=_int(training, "microbatch_size"),
        accumulation=_int(training, "accumulation"),
        muon_lr=_rate(training, "muon_lr"),
        adamw_lr=_rate(training, "adamw_lr"),
        schedule_step=_int(training, "schedule_step", 0),
        schedule_steps=_int(training, "schedule_steps"),
        warmup_steps=_int(training, "warmup_steps", 0),
    )
    if task.width % task.heads or task.schedule_step + task.steps > task.schedule_steps:
        raise ValueError("inconsistent model dimensions or LR schedule")
    if task.tokens.size % 4 or (task.token_offset + task.valid_tokens + 1) * 4 > task.tokens.size:
        raise ValueError("task range exceeds the token artifact")
    if _int(training, "valid_tokens") != task.valid_tokens:
        raise ValueError("task valid token count does not match its batch geometry")
    return task


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class _Part:
    def __init__(self, source, size):
        self.source = source
        self.remaining = size

    def read(self, size):
        data = self.source.read(min(size, self.remaining))
        self.remaining -= len(data)
        return data


class HttpCoordinator:
    def __init__(self, base_url: str, token: str, timeout: float, *, multipart=False):
        parsed = urlsplit(base_url)
        local = parsed.hostname in ("localhost", "127.0.0.1", "::1")
        if (parsed.scheme != "https" and not (parsed.scheme == "http" and local)
                or not parsed.hostname or parsed.username is not None
                or parsed.query or parsed.fragment):
            raise ValueError("server must be an HTTPS URL or a loopback HTTP URL")
        self.base = base_url.rstrip("/") + "/worker/v1"
        self.headers = {"Authorization": f"Bearer {token}"} if token else {}
        self.timeout = timeout
        self.opener = build_opener(_NoRedirect())
        self.multipart = multipart
        self.allow_local_http = local and parsed.scheme == "http"

    def _open(self, method, endpoint, body=None, headers=None, *, lease=False):
        request = Request(self.base + endpoint, data=body, method=method,
                          headers={**self.headers, **(headers or {})})
        return self._request(request, f"{method} {endpoint}", lease=lease)

    def _request(self, request, label, *, lease=False):
        try:
            return self.opener.open(request, timeout=self.timeout)
        except HTTPError as exc:
            exc.close()
            if exc.code == 410 and lease:
                raise LeaseEnded("attempt retired by coordinator") from exc
            if exc.code in (408, 425, 429) or exc.code >= 500:
                raise Unavailable(f"{label}: HTTP {exc.code}") from exc
            raise CoordinatorError(f"{label}: HTTP {exc.code}") from exc
        except (URLError, OSError, http.client.HTTPException) as exc:
            raise Unavailable(f"{label}: connection failed ({type(exc).__name__})") from exc

    def _json(self, method, endpoint, document, *, lease=False):
        payload = json.dumps(document, allow_nan=False).encode()
        with self._open(method, endpoint, payload, {"Content-Type": "application/json"},
                        lease=lease) as response:
            return self._read_json(response)

    @staticmethod
    def _read_json(response):
        if response.status == 204:
            return None
        try:
            data = response.read(_MAX_JSON + 1)
        except (OSError, http.client.HTTPException) as exc:
            raise Unavailable(f"could not read coordinator response: {exc}") from exc
        if len(data) > _MAX_JSON:
            raise CoordinatorError("coordinator JSON exceeds size limit")
        try:
            return _object(json.loads(data))
        except (ValueError, UnicodeError) as exc:
            raise CoordinatorError(f"invalid coordinator JSON: {exc}") from exc

    def claim(self, capabilities):
        data = self._json("POST", "/claims", dict(capabilities))
        if data is None:
            return None
        try:
            return _task(data)
        except (KeyError, ValueError) as exc:
            raise CoordinatorError(f"incompatible v1 task: {exc}") from exc

    def heartbeat(self, attempt_id, completed_steps):
        self._json("POST", f"/attempts/{attempt_id}/heartbeat",
                   {"completed_steps": completed_steps}, lease=True)

    def fetch(self, artifact, destination: Path):
        offset = destination.stat().st_size if destination.exists() else 0
        # A final read can fail after all artifact bytes are on disk. Let the worker verify SHA-256.
        if offset == artifact.size:
            return
        headers = {"Accept-Encoding": "identity"}
        if offset:
            headers["Range"] = f"bytes={offset}-"
        with self._open("GET", f"/objects/{artifact.sha256}", headers=headers) as response:
            if response.headers.get("Content-Encoding", "identity") != "identity":
                raise CoordinatorError("artifact response must use identity encoding")
            if response.status == 206:
                expected = f"bytes {offset}-{artifact.size - 1}/{artifact.size}"
                if response.headers.get("Content-Range") != expected:
                    raise CoordinatorError("artifact Content-Range does not match the requested bytes")
            elif response.status == 200:
                offset = 0  # The server ignored Range. Restart the file without appending.
            else:
                raise CoordinatorError(f"unexpected artifact response HTTP {response.status}")
            remaining = artifact.size - offset
            with destination.open("ab" if offset else "wb") as output:
                while remaining:
                    try:
                        block = response.read1(min(1024 * 1024, remaining))
                    except (OSError, http.client.HTTPException) as exc:
                        raise Unavailable(f"artifact download interrupted: {exc}") from exc
                    if not block:
                        raise Unavailable("artifact download truncated")
                    output.write(block)
                    remaining -= len(block)
                try:
                    extra = response.read(1)
                except (OSError, http.client.HTTPException) as exc:
                    raise Unavailable(f"artifact download interrupted: {exc}") from exc
                if extra:
                    destination.unlink()
                    raise CoordinatorError("artifact exceeds its pinned size")

    def submit(self, result: Result, packet: Path):
        metadata = asdict(result)
        if self.multipart:
            receipt = self._submit_multipart(result, packet, metadata)
        else:
            receipt = self._submit_whole(result, packet, metadata)
        if receipt is None or any(receipt.get(key) != metadata[key]
                                  for key in ("run_id", "task_id", "attempt_id", "packet_sha256")):
            raise CoordinatorError("submission receipt does not identify the uploaded result")

    def _submit_whole(self, result, packet, metadata):
        with packet.open("rb") as body:
            with self._open(
                "PUT", f"/attempts/{result.attempt_id}/result", body,
                {"Content-Type": "application/octet-stream",
                 "Content-Length": str(packet.stat().st_size),
                 "X-CrowdGPT-Result": json.dumps(metadata, separators=(",", ":"))},
                lease=True,
            ) as response:
                return self._read_json(response)

    def _submit_multipart(self, result, packet, metadata):
        endpoint = f"/attempts/{result.attempt_id}/result/upload"
        size = packet.stat().st_size
        upload = self._json("POST", endpoint, {**metadata, "size": size}, lease=True)
        try:
            upload = _object(upload)
            if "receipt" in upload:
                return _object(upload["receipt"])
            upload_id = _string(upload, "upload_id", _ID)
            part_size = _int(upload, "part_size")
            part_count = (size + part_size - 1) // part_size
            uploaded = upload["parts"]
            if not 0 < part_count <= 10_000 or not isinstance(uploaded, list):
                raise ValueError("invalid multipart layout")
            parts = {}
            for record in uploaded:
                number = _int(_object(record), "part", maximum=part_count)
                if number in parts:
                    raise ValueError("duplicate uploaded part")
                parts[number] = _string(record, "etag", r"[\x21-\x7e]{1,256}")
        except (KeyError, ValueError) as exc:
            raise CoordinatorError(f"invalid multipart upload response: {exc}") from exc

        base = f"{endpoint}/{upload_id}"
        with packet.open("rb") as source:
            for number in range(1, part_count + 1):
                if number in parts:
                    continue
                offset = (number - 1) * part_size
                source.seek(offset)
                size_to_send = min(part_size, size - offset)
                signed = self._json("POST", f"{base}/parts/{number}", {}, lease=True)
                if not signed or not isinstance(signed.get("url"), str):
                    raise CoordinatorError("coordinator did not provide a part upload URL")
                parts[number] = self._send_part(signed["url"], _Part(source, size_to_send), size_to_send)

        return self._json("POST", f"{base}/complete",
                          {"parts": [{"part": n, "etag": parts[n]} for n in sorted(parts)]}, lease=True)

    def _send_part(self, url, body, size):
        parsed = urlsplit(url)
        local = self.allow_local_http and parsed.hostname in ("localhost", "127.0.0.1", "::1")
        if (parsed.scheme != "https" and not (parsed.scheme == "http" and local)
                or not parsed.hostname or parsed.username is not None or parsed.fragment):
            raise CoordinatorError("part upload URL must use HTTPS")
        # Signed object URLs are scoped to this part. Keep coordinator credentials on its own origin.
        request = Request(url, data=body, method="PUT", headers={"Content-Length": str(size)})
        try:
            with self._request(request, "multipart part upload") as response:
                etag = response.headers.get("ETag", "")
        except CoordinatorError as exc:
            if isinstance(exc.__cause__, HTTPError) and exc.__cause__.code == 403:
                # The next iteration obtains fresh signed URLs and queries which parts were saved.
                raise Unavailable("signed part request rejected (HTTP 403)") from exc
            raise
        if not re.fullmatch(r"[\x21-\x7e]{1,256}", etag):
            raise CoordinatorError("object storage did not return a valid part ETag")
        return etag
