"""Blocking delta transport exercised without the client, a live server or real sleeps."""

import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call

from crowdgpt_client.transport import upload


SERVER = "https://primary.invalid"
HEADERS = {"Authorization": "Bearer test", "X-Client-Version": "v"}
META = {"taskId": "t", "tokensProcessed": 12}


class UploadTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "delta.gz"
        self.path.write_bytes(b"abcde")
        self.emit = Mock()
        self.stop = Mock(is_set=lambda: False)
        self.stop.wait.return_value = False
        self.clock = Mock(monotonic=lambda: 0)

    def submit(self, post, chunked, **meta):
        return upload.submit_delta(
            SERVER, HEADERS, self.path, 5, {**META, **meta}, self.emit, self.stop,
            direct_limit=5, post=post, sleep=self.clock.sleep, chunked=chunked,
        )

    def test_direct_preserves_headers_encoding_and_caller_file(self):
        for codec in ("off", "ngd1"):
            with self.subTest(codec=codec):
                refused = Mock(status_code=422)
                post, chunked = Mock(return_value=refused), Mock()
                self.assertIs(self.submit(post, chunked, deltaCodec=codec), refused)
                post.assert_called_once()
                self.assertEqual(post.call_args.args, (SERVER + "/fl/submit",))
                kwargs = post.call_args.kwargs
                expected = {**HEADERS, "Content-Type": "application/octet-stream"}
                if codec != "ngd1":
                    expected["Content-Encoding"] = "gzip"
                self.assertEqual(kwargs["headers"], expected)
                self.assertEqual(kwargs["timeout"], 600)
                self.assertEqual(kwargs["data"].read(), self.path.read_bytes())
                chunked.assert_not_called()

    def test_three_direct_failures_switch_once_with_same_task(self):
        post = Mock(side_effect=TimeoutError())
        chunked = Mock(side_effect=upload.UploadUnconfirmed("pending"))
        with self.assertRaises(upload.UploadUnconfirmed):
            self.submit(post, chunked)
        self.assertEqual(post.call_count, 3)
        self.assertEqual(self.clock.sleep.call_args_list, [call(1), call(2)])
        chunked.assert_called_once_with(SERVER, HEADERS, self.path, META, self.emit, self.stop)
        self.assertTrue(self.path.exists())

    def test_size_reduction_stops_at_eight_mib(self):
        once = Mock(side_effect=RuntimeError("CHUNK_TOO_LARGE"))
        mib = 1024 * 1024
        with self.assertRaisesRegex(RuntimeError, "CHUNK_TOO_LARGE"):
            upload.submit_chunked(SERVER, HEADERS, self.path, META, self.emit, self.stop,
                                  chunk_size=32 * mib, submit_once=once)
        self.assertEqual([c.args[-1] for c in once.call_args_list], [32 * mib, 16 * mib, 8 * mib])

    def test_rate_limited_chunk_replays_full_body_then_finalizes_once(self):
        init = Mock()
        init.json.return_value = {"uploadId": "u"}
        init.status_code = 200
        post_json = Mock(return_value=init)
        recorded = []

        def post(url, *, data, headers, timeout):
            recorded.append((url, data.read(), headers, timeout))
            response = Mock(status_code=200)
            if len(recorded) == 1:
                response.status_code = 429
                response.headers = {"Retry-After": "7"}
                error = RuntimeError("rate limited")
                error.response = response
                response.raise_for_status.side_effect = error
            return response

        refused = Mock(status_code=422)
        finalize = Mock(return_value=refused)
        result = upload.submit_chunks_once(
            SERVER, HEADERS, self.path, META, self.emit, self.stop, 3, post_json=post_json,
            post=post, clock=self.clock, budget_s=30, finalize=finalize,
        )
        self.assertIs(result, refused)
        payload = {**META, "totalBytes": 5, "chunks": 2, "chunkSize": 3,
                   "checksum": hashlib.sha256(b"abcde").hexdigest()}
        post_json.assert_called_once_with(SERVER + "/fl/submit/init", payload, HEADERS, self.emit,
                                          self.stop, timeout=60, retries=4, srv=SERVER, budget_s=30)
        self.assertEqual(recorded, [
            (SERVER + f"/fl/submit/chunk?uploadId=u&index={i}", body,
             {**HEADERS, "Content-Type": "application/octet-stream",
              "X-Chunk-Sha256": hashlib.sha256(body).hexdigest()}, 300)
            for i, body in [(0, b"abc"), (0, b"abc"), (1, b"de")]
        ])
        self.clock.sleep.assert_called_once_with(7)
        finalize.assert_called_once_with(SERVER, HEADERS, "u", self.emit, self.stop, task_id="t")
        self.assertTrue(self.path.exists())

    def test_async_refusal_is_returned_unchanged(self):
        refused = Mock(status_code=422)
        get = Mock(side_effect=[Mock(status_code=202), refused])
        result = upload.poll_upload_status(SERVER, HEADERS, "u", "t", self.emit, self.stop,
                                           get=get, clock=self.clock.monotonic, budget_s=15)
        self.assertIs(result, refused)
        self.stop.wait.assert_called_once_with(5)
        self.assertEqual(get.call_args_list, [call(SERVER + "/fl/submit/status", headers=HEADERS,
                                                   params={"uploadId": "u", "taskId": "t"}, timeout=30)] * 2)
