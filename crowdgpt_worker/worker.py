"""Task lifecycle, content cache, and a durable single-result outbox."""

import hashlib
import json
import logging
import os
import shutil
import tempfile
import threading
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from .contracts import Artifact, Coordinator, CoordinatorError, LeaseEnded, Result, TrainingEngine, Unavailable


log = logging.getLogger(__name__)


def _sync_directory(path: Path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class Heartbeat:
    def __init__(self, coordinator, attempt_id, steps, interval):
        self.coordinator = coordinator
        self.attempt_id = attempt_id
        self.steps = steps
        self.interval = interval
        self.error = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        while not self.stop.wait(self.interval):
            try:
                self.coordinator.heartbeat(self.attempt_id, self.steps)
            except Unavailable as exc:
                log.warning("Heartbeat for %s: %s", self.attempt_id, exc)
            except CoordinatorError as exc:
                self.error = exc
                self.stop.set()
                return

    def check(self):
        if self.error is not None:
            raise self.error

    def report(self, steps):
        self.check()
        self.steps = steps

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()


class Worker:
    def __init__(self, coordinator: Coordinator, engine_factory: Callable[[], TrainingEngine],
                 state: Path, heartbeat_interval: float, retry_interval: float):
        self.coordinator = coordinator
        self.engine_factory = engine_factory
        self.engine = None
        self.state = state
        self.heartbeat_interval = heartbeat_interval
        self.retry_interval = retry_interval
        self.cache = state / "objects"
        self.pending = state / "pending"
        self.cache.mkdir(parents=True, exist_ok=True, mode=0o700)
        for abandoned in state.glob(".pending-*"):
            shutil.rmtree(abandoned)

    @staticmethod
    def _matches(path: Path, artifact: Artifact) -> bool:
        if not path.is_file() or path.stat().st_size != artifact.size:
            return False
        with path.open("rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest() == artifact.sha256

    def _get(self, artifact: Artifact, heartbeat: Heartbeat) -> Path:
        target = self.cache / artifact.sha256
        if self._matches(target, artifact):
            return target
        temporary = self.cache / f".download-{artifact.sha256}"
        if self._matches(temporary, artifact):
            temporary.replace(target)
            return target
        if temporary.exists() and temporary.stat().st_size >= artifact.size:
            temporary.unlink()
        while True:
            heartbeat.check()
            try:
                self.coordinator.fetch(artifact, temporary)
            except Unavailable as exc:
                log.warning("%s. Retrying artifact download in %g seconds", exc, self.retry_interval)
                heartbeat.stop.wait(self.retry_interval)
            else:
                break
        if not self._matches(temporary, artifact):
            temporary.unlink(missing_ok=True)
            raise CoordinatorError("artifact does not match its pinned SHA-256 and size")
        temporary.replace(target)
        return target

    def _save(self, result: Result, packet: bytes):
        with tempfile.TemporaryDirectory(dir=self.state, prefix=".pending-") as name:
            directory = Path(name)
            files = {"packet": packet, "result.json": json.dumps(asdict(result)).encode()}
            for filename, data in files.items():
                with (directory / filename).open("wb") as output:
                    output.write(data)
                    output.flush()
                    os.fsync(output.fileno())
            _sync_directory(directory)
            directory.rename(self.pending)
            _sync_directory(self.state)

    def _submit(self, result):
        try:
            self.coordinator.submit(result, self.pending / "packet")
        except LeaseEnded:
            log.info("Coordinator retired attempt %s", result.attempt_id)
        else:
            log.info("Accepted receipt for %s (%s)", result.attempt_id, result.packet_sha256)
        # Remove the directory atomically so interruption cannot expose a partial outbox.
        retired = self.state / ".pending-retired"
        self.pending.rename(retired)
        _sync_directory(self.state)
        shutil.rmtree(retired)

    def run_one(self) -> bool:
        if self.pending.exists():
            result = Result(**json.loads((self.pending / "result.json").read_text()))
            with Heartbeat(self.coordinator, result.attempt_id, result.steps, self.heartbeat_interval):
                self._submit(result)
            return True

        if self.engine is None:
            self.engine = self.engine_factory()
        task = self.coordinator.claim(self.engine.capabilities())
        if task is None:
            return False
        log.info("Claimed %s attempt %s for %s", task.role, task.attempt_id, task.task_id)
        try:
            heartbeat = Heartbeat(self.coordinator, task.attempt_id, 0, self.heartbeat_interval)
            with heartbeat:
                parent = self._get(task.parent, heartbeat)
                heartbeat.check()
                tokens = self._get(task.tokens, heartbeat)
                heartbeat.check()
                packet = self.engine.train(task, parent, tokens, heartbeat.report)
                heartbeat.check()
                result = Result(
                    run_id=task.run_id, task_id=task.task_id, attempt_id=task.attempt_id,
                    parent_commit=task.parent_commit, parent_sha256=task.parent.sha256,
                    packet_sha256=hashlib.sha256(packet).hexdigest(), steps=task.steps,
                    valid_tokens=task.valid_tokens,
                )
                self._save(result, packet)
                self._submit(result)
        except LeaseEnded:
            log.info("Stopped retired attempt %s", task.attempt_id)
        return True
