import hashlib
import json
import random
import socket
import tempfile
import threading
import unittest
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from crowdgpt_worker.contracts import Artifact, CoordinatorError, Result, Unavailable
from crowdgpt_worker.http_v1 import HttpCoordinator


class TransferTest(unittest.TestCase):
    def setUp(self):
        rng = random.Random(17)
        self.data = b"".join(zlib.compress(rng.randbytes(1024 * 1024), level=1) for _ in range(4))
        self.part_size = 1024 * 1024
        self.split = self.part_size * 2
        self.ranges = []
        self.downloaded = 0
        self.ignore_range = False
        self.wrong_range = False
        self.uploaded = {}
        self.written = []
        self.metadata = None
        self.receipt = None
        case = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def reply(self, status, body=b"", **headers):
                self.send_response(status)
                self.send_header("Content-Length", str(len(body)))
                for name, value in headers.items():
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(body)

            def drop(self):
                self.close_connection = True
                self.connection.shutdown(socket.SHUT_WR)

            def do_GET(self):
                header = self.headers.get("Range")
                case.ranges.append(header)
                total = len(case.data)
                if len(case.ranges) == 1:
                    self.send_response(200)
                    self.send_header("Content-Length", str(total))
                    self.end_headers()
                    self.wfile.write(case.data[:case.split])
                    case.downloaded += case.split
                    self.drop()
                elif case.ignore_range:
                    self.reply(200, case.data)
                    case.downloaded += total
                else:
                    offset = int(header.removeprefix("bytes=").rstrip("-"))
                    start = offset + 1 if case.wrong_range else offset
                    body = b"" if case.wrong_range else case.data[offset:]
                    self.reply(206, body, **{"Content-Range": f"bytes {start}-{total - 1}/{total}"})
                    case.downloaded += len(body)

            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path.endswith("/result/upload"):
                    if not case.metadata:
                        case.metadata = data
                    if case.receipt:
                        reply = {"receipt": case.receipt}
                    else:
                        reply = {"upload_id": "upload-1", "part_size": case.part_size,
                                 "parts": [{"part": n, "etag": etag}
                                           for n, (_, etag) in sorted(case.uploaded.items())]}
                elif self.path.endswith("/complete"):
                    assembled = b"".join(case.uploaded[part["part"]][0] for part in data["parts"])
                    if hashlib.sha256(assembled).hexdigest() != case.metadata["packet_sha256"]:
                        self.reply(409)
                        return
                    case.receipt = case.metadata
                    self.drop()
                    return
                else:
                    number = int(self.path.rsplit("/", 1)[1])
                    reply = {"url": f"{case.base}/recording-storage/{number}?signature=fake"}
                self.reply(200, json.dumps(reply).encode())

            def do_PUT(self):
                number = int(self.path.split("?", 1)[0].rsplit("/", 1)[1])
                body = self.rfile.read(int(self.headers["Content-Length"]))
                case.written.append((number, len(body), self.headers.get("Authorization")))
                etag = '"' + hashlib.sha256(body).hexdigest() + '"'
                case.uploaded[number] = (body, etag)
                if number == 2:
                    self.drop()
                else:
                    self.reply(200, ETag=etag)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.base = f"http://127.0.0.1:{server.server_port}"
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.file = Path(directory.name) / "payload"
        self.sha = hashlib.sha256(self.data).hexdigest()

    def coordinator(self):
        return HttpCoordinator(self.base, "coordinator-only", 2, multipart=True)

    def test_range_resume_uses_only_remaining_compressed_bytes(self):
        artifact = Artifact(self.sha, len(self.data))
        with self.assertRaises(Unavailable):
            self.coordinator().fetch(artifact, self.file)
        self.assertEqual(self.file.stat().st_size, self.split)
        self.coordinator().fetch(artifact, self.file)
        self.assertEqual(self.ranges, [None, f"bytes={self.split}-"])
        self.assertEqual(self.downloaded, len(self.data))
        self.assertEqual(hashlib.sha256(self.file.read_bytes()).hexdigest(), self.sha)

    def test_range_ignored_restarts_file_and_wrong_range_fails(self):
        artifact = Artifact(self.sha, len(self.data))
        with self.assertRaises(Unavailable):
            self.coordinator().fetch(artifact, self.file)
        self.wrong_range = True
        with self.assertRaisesRegex(CoordinatorError, "Content-Range"):
            self.coordinator().fetch(artifact, self.file)
        self.assertEqual(self.file.stat().st_size, self.split)
        self.ignore_range = True
        self.coordinator().fetch(artifact, self.file)
        self.assertEqual(hashlib.sha256(self.file.read_bytes()).hexdigest(), self.sha)

    def test_multipart_skips_saved_parts_and_recovers_lost_receipt(self):
        self.file.write_bytes(self.data)
        result = Result("run-1", "task-1", "attempt-1", "commit-1", "0" * 64, self.sha, 4, 4096)
        with self.assertRaises(Unavailable):
            self.coordinator().submit(result, self.file)
        self.assertEqual(sorted(self.uploaded), [1, 2])
        with self.assertRaises(Unavailable):
            self.coordinator().submit(result, self.file)
        self.coordinator().submit(result, self.file)
        self.assertEqual([number for number, _, _ in self.written], [1, 2, 3, 4, 5])
        self.assertEqual(sum(size for _, size, _ in self.written), len(self.data))
        self.assertTrue(all(auth is None for _, _, auth in self.written))
        self.assertEqual(self.receipt["packet_sha256"], self.sha)


if __name__ == "__main__":
    unittest.main()
