"""Run the CrowdGPT CUDA worker from a Linux terminal."""

import argparse
import fcntl
import hashlib
import logging
import math
import os
import time
from pathlib import Path

from .contracts import CoordinatorError, Unavailable
from .http_v1 import HttpCoordinator
from .worker import Worker


def _positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive number")
    return number


def _engine(device):
    from .training import CudaTrainingEngine

    return CudaTrainingEngine(device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", required=True, help="coordinator base URL")
    parser.add_argument("--device", type=int, default=0, help="visible CUDA device index")
    parser.add_argument("--state", type=Path, default=Path.home() / ".cache" / "crowdgpt-worker")
    parser.add_argument("--timeout", type=_positive, default=30.0, help="HTTP socket timeout in seconds")
    parser.add_argument("--heartbeat", type=_positive, default=5.0, help="heartbeat interval in seconds")
    parser.add_argument("--poll", type=_positive, default=5.0, help="idle and retry interval in seconds")
    parser.add_argument("--multipart-upload", action="store_true", help="use coordinator-signed part URLs")
    parser.add_argument("--once", action="store_true", help="handle at most one attempt or pending result")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        coordinator = HttpCoordinator(args.server, os.environ.get("CROWDGPT_TOKEN", ""), args.timeout,
                                      multipart=args.multipart_upload)
        namespace = hashlib.sha256(coordinator.base.encode()).hexdigest()[:24]
        state = args.state / namespace / str(args.device)
        state.mkdir(parents=True, exist_ok=True, mode=0o700)
        with (state / "worker.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError(f"another worker is using {state}") from exc

            worker = Worker(coordinator, lambda: _engine(args.device), state, args.heartbeat, args.poll)
            while True:
                try:
                    worked = worker.run_one()
                except Unavailable as exc:
                    if args.once:
                        raise
                    logging.warning("%s. Retrying in %g seconds", exc, args.poll)
                    worked = False
                if args.once:
                    return 0
                if not worked:
                    time.sleep(args.poll)
    except (CoordinatorError, ImportError, OSError, RuntimeError, ValueError) as exc:
        logging.error("%s", exc)
        return 1
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
