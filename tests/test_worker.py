import hashlib
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from crowdgpt_worker.contracts import CODEC, PROFILE, CoordinatorError, Unavailable
from crowdgpt_worker.http_v1 import HttpCoordinator
from crowdgpt_worker.worker import Worker


def artifact(data):
    return {"sha256": hashlib.sha256(data).hexdigest(), "size": len(data)}


class WorkerTest(unittest.TestCase):
    def setUp(self):
        self.parent = b"checkpoint"
        self.tokens = b"\0" * 20
        self.downloads = []
        self.uploads = []
        self.receipt = None
        self.claims = 0
        self.heartbeats = []
        self.trained = 0
        self.task = {
            "profile": PROFILE, "codec": CODEC, "attempt_id": "attempt-1", "task_id": "task-1",
            "run_id": "run-1", "parent_commit": "commit-1",
            "role": "verifier", "parent": artifact(self.parent), "tokens": artifact(self.tokens),
            "model": {"layout_sha256": "0" * 64, "width": 8, "heads": 2, "layers": 1,
                      "vocab_size": 16, "sequence_length": 2},
            "training": {"token_offset": 0, "seed": 0, "precision": "fp32", "steps": 2,
                         "microbatch_size": 1, "accumulation": 1, "muon_lr": 0.02,
                         "adamw_lr": 0.001, "schedule_step": 0, "schedule_steps": 2,
                         "warmup_steps": 1, "valid_tokens": 4},
            "future_metadata": {"coordinator_release": 2},
        }
        case = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def respond(self, status, body=b""):
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/worker/v1/claims":
                    case.claims += 1
                    self.respond(200, json.dumps(case.task).encode())
                elif self.path == "/worker/v1/attempts/attempt-1/heartbeat":
                    case.heartbeats.append(payload["completed_steps"])
                    self.respond(204)
                else:
                    self.respond(404)

            def do_GET(self):
                case.downloads.append(self.path)
                for data in (case.parent, case.tokens):
                    if self.path == "/worker/v1/objects/" + artifact(data)["sha256"]:
                        self.respond(200, data)
                        return
                self.respond(404)

            def do_PUT(self):
                metadata = json.loads(self.headers["X-CrowdGPT-Result"])
                body = self.rfile.read(int(self.headers["Content-Length"]))
                case.uploads.append((self.path, metadata, body))
                if case.receipt is None:
                    case.receipt = metadata
                    # The coordinator persisted the result. Simulate losing the receipt.
                    self.respond(503)
                else:
                    self.respond(200, json.dumps(case.receipt).encode())

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.coordinator = HttpCoordinator(f"http://127.0.0.1:{server.server_port}", "", 2)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.state = Path(directory.name)

    def test_replays_pending_packet_after_restart_without_training(self):
        case = self

        class Engine:
            def capabilities(self):
                return {"profiles": [PROFILE]}

            def train(self, task, parent, tokens, report):
                case.trained += 1
                case.assertEqual(task.role, "verifier")
                case.assertEqual(parent.read_bytes(), case.parent)
                case.assertEqual(tokens.read_bytes(), case.tokens)
                report(task.steps)
                return b"computed mixed delta bytes"

        worker = Worker(self.coordinator, Engine, self.state, 1, 0.01)
        with self.assertRaises(Unavailable):
            worker.run_one()
        self.assertTrue((self.state / "pending" / "packet").is_file())

        def unexpected_training():
            self.fail("pending upload should be recoverable without initializing CUDA")

        restarted = Worker(self.coordinator, unexpected_training, self.state, 1, 0.01)
        self.assertTrue(restarted.run_one())
        self.assertFalse((self.state / "pending").exists())
        self.assertEqual(self.claims, 1)
        self.assertEqual(self.trained, 1)
        self.assertEqual(len(self.downloads), 2)
        self.assertEqual(len(self.uploads), 2)
        self.assertEqual(self.uploads[0], self.uploads[1])
        path, metadata, body = self.uploads[0]
        self.assertEqual(path, "/worker/v1/attempts/attempt-1/result")
        self.assertEqual(metadata["packet_sha256"], artifact(body)["sha256"])
        self.assertEqual(metadata["valid_tokens"], 4)

    def test_rejects_unknown_profile_and_mismatched_token_count(self):
        self.task["profile"] = "different-training-profile"
        with self.assertRaisesRegex(CoordinatorError, "invalid profile"):
            self.coordinator.claim({})
        self.task["profile"] = PROFILE
        self.task["training"]["valid_tokens"] = 3
        with self.assertRaisesRegex(CoordinatorError, "valid token count"):
            self.coordinator.claim({})


if __name__ == "__main__":
    unittest.main()
