"""Coordinator-independent task and result types."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


PROFILE = "pilot-gpt-muon-adamw-v1"
CODEC = "nvfp4-mixed-1d-v1"


@dataclass(frozen=True)
class Artifact:
    sha256: str
    size: int


@dataclass(frozen=True)
class Task:
    run_id: str
    attempt_id: str
    task_id: str
    role: str
    parent_commit: str
    parent: Artifact
    tokens: Artifact
    layout_sha256: str
    width: int
    layers: int
    heads: int
    vocab_size: int
    sequence_length: int
    token_offset: int
    seed: int
    precision: str
    steps: int
    microbatch_size: int
    accumulation: int
    muon_lr: float
    adamw_lr: float
    schedule_step: int
    schedule_steps: int
    warmup_steps: int

    @property
    def valid_tokens(self) -> int:
        return self.steps * self.accumulation * self.microbatch_size * self.sequence_length


@dataclass(frozen=True)
class Result:
    run_id: str
    task_id: str
    attempt_id: str
    parent_commit: str
    parent_sha256: str
    packet_sha256: str
    steps: int
    valid_tokens: int


class CoordinatorError(Exception):
    """An operation could not be completed."""


class Unavailable(CoordinatorError):
    """A coordinator operation can be retried."""


class LeaseEnded(CoordinatorError):
    """The coordinator explicitly retired an attempt."""


class Coordinator(Protocol):
    def claim(self, capabilities: Mapping[str, object]) -> Task | None: ...
    def fetch(self, artifact: Artifact, destination: Path) -> None: ...
    def heartbeat(self, attempt_id: str, completed_steps: int) -> None: ...
    def submit(self, result: Result, packet: Path) -> None: ...


class TrainingEngine(Protocol):
    def capabilities(self) -> Mapping[str, object]: ...
    def train(
        self, task: Task, parent: Path, tokens: Path, report: Callable[[int], None]
    ) -> bytes: ...
