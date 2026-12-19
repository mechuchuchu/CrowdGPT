"""Phase 4A transport traces using the stubbed client, local files and scripted HTTP."""
import hashlib
import json
import os
import shutil
import struct
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

try:
    from test_coordinator_rejected import _load_client, _response
except ImportError:
    from tests.test_coordinator_rejected import _load_client, _response


# Existing GUI tests may leave polling threads on the shared stubbed client.
# Give the scripted clock and HTTP responses their own module globals.
client, _tmp = _load_client()
unittest.addModuleCleanup(shutil.rmtree, _tmp, ignore_errors=True)

PRIMARY = "https://primary.invalid"
BACKUP = "https://backup.invalid"
HEADERS = {"X-Client-Version": client.CLIENT_VERSION, "Authorization": "Bearer test"}
META = {"taskId": "round-7", "tokensProcessed": 12}


class Clock:
    def __init__(self):
        self.now = 0
        self.delays = []

    def monotonic(self):
        return self.now

    time = monotonic

    def sleep(self, seconds):
        self.delays.append(seconds)
        self.now += seconds

    wait = sleep

    def is_set(self):
        return False


class TransportContract(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "delta-test.gz"
        self.clock = Clock()
        self.http = mock.Mock(spec=["get", "post"])
        self.emit = mock.Mock()
        self.timing = mock.Mock()
        patches = [
            mock.patch.dict(os.environ, CROWDGPT_ORCHESTRATORS=BACKUP),
            mock.patch.multiple(client, requests=self.http, time=self.clock,
                                _upload_thread=None, _upload_timing=None, _inflight_task_id=None,
                                _UPLOAD_ABORT=threading.Event(), _SERVER_CODEC={}, _DOWNLOAD_LOCKS={}),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def test_metadata_and_inline_stream_rotate_independently(self):
        raw = json.dumps(META).encode()
        inline = _response(200)
        inline.iter_content.return_value = [struct.pack("<I", len(raw)), raw, b"abcd"]
        self.http.get.side_effect = [
            TimeoutError(), _response(200, META, {"content-type": "application/json"}),
            ConnectionError(), inline,
        ]
        with mock.patch.object(client, "_hardware_headers", return_value={"X-Test": "hw"}), \
             mock.patch.object(client, "EXPECTED_WEIGHT_BYTES", 4):
            md = client.fetch_task_metadata(PRIMARY, HEADERS, self.clock, self.emit)
            task, weights = client.fetch_task(PRIMARY, HEADERS, "bf16", self.clock, self.emit)
        self.assertEqual((md, task, bytes(weights)), (META, META, b"abcd"))
        inline.close.assert_called_once()
        calls = self.http.get.call_args_list
        path = "/fl/task?format=bf16"
        self.assertEqual([c.args[0] for c in calls],
                         [host + path + suffix for suffix in ("&skip_weights=true", "")
                          for host in (PRIMARY, BACKUP)])
        self.assertEqual([c.kwargs["stream"] for c in calls], [False, False, True, True])
        for call in calls:
            self.assertEqual(call.kwargs["headers"], {**HEADERS, "X-Test": "hw"})
        self.assertEqual(self.clock.delays, [1, 1])

    def test_interrupted_download_resumes_then_reuses_published_file(self):
        stop = threading.Event()
        dest = self.path.with_name("weights.bin")
        part = dest.with_suffix(dest.suffix + client._PART_SUFFIX)

        def interrupted():
            yield b"ab"
            stop.set()
            yield b"discard"

        first, resume = _response(200), _response(206)
        first.iter_content.return_value = interrupted()
        resume.iter_content.return_value = [b"cd"]
        self.http.get.side_effect = [first, resume]

        def download():
            return client._download_file_with_progress(PRIMARY, dest, self.emit, stop, expected_size=4)

        with self.assertRaises(KeyboardInterrupt):
            download()
        self.assertFalse(dest.exists())
        self.assertEqual(part.read_bytes(), b"ab")
        stop.clear()
        self.assertEqual(download().read_bytes(), b"abcd")
        self.assertFalse(part.exists())
        self.assertEqual(download(), dest)
        self.assertEqual([c.kwargs["headers"] for c in self.http.get.call_args_list],
                         [{}, {"Range": "bytes=2-"}])

    def test_lost_chunk_reply_then_duplicate_and_async_replay(self):
        self.path.write_bytes(b"abcde")
        self.http.post.side_effect = [
            _response(200, {"uploadId": "u"}), TimeoutError(), _response(200, {"duplicate": True}),
            _response(200), _response(202),
        ]
        self.http.get.side_effect = [TimeoutError(), _response(202),
                                     _response(200, {"duplicate": True, "reason": "already_submitted"})]
        with mock.patch.multiple(client, MAX_DIRECT_UPLOAD_BYTES=0, UPLOAD_CHUNK_BYTES=3):
            self.assertTrue(client._upload_delta_file(PRIMARY, HEADERS, self.path, 5, META,
                                                       self.emit, self.clock))
        self.assertFalse(self.path.exists())
        root = PRIMARY + "/fl/submit/"
        init, first, retry, last, finalize = self.http.post.call_args_list
        self.assertEqual(init.args, (root + "init",))
        self.assertEqual(init.kwargs["json"], {**META, "totalBytes": 5, "chunkSize": 3, "chunks": 2,
                                               "checksum": hashlib.sha256(b"abcde").hexdigest()})
        for call, index, data in [(first, 0, b"abc"), (retry, 0, b"abc"), (last, 1, b"de")]:
            self.assertEqual(call.args, (root + f"chunk?uploadId=u&index={index}",))
            self.assertEqual(call.kwargs["data"].getvalue(), data)
            self.assertEqual(call.kwargs["headers"], {**HEADERS, "Content-Type": "application/octet-stream",
                                                     "X-Chunk-Sha256": hashlib.sha256(data).hexdigest()})
        identity = {"taskId": META["taskId"], "uploadId": "u"}
        self.assertEqual(finalize.args, (root + "finalize",))
        self.assertEqual(finalize.kwargs["json"], {**identity, "async": True})
        self.assertEqual(self.http.get.call_args_list,
                         [mock.call(root + "status", headers=HEADERS, params=identity, timeout=30)] * 3)
        self.assertEqual(self.clock.delays, [2, 5, 5])
        self.emit.assert_any_call("task_end", {"taskId": META["taskId"], "result": "submitted", "detail": ""})

    def test_direct_fallback_does_not_submit_again_after_async_poll_timeout(self):
        self.path.write_bytes(b"abc")
        self.http.post.side_effect = [
            _response(413), _response(200, {"uploadId": "u"}), _response(200), _response(202),
            _response(200),  # Would accept an unintended second direct submission.
        ]
        self.http.get.return_value = _response(202)
        with mock.patch.multiple(client, MAX_DIRECT_UPLOAD_BYTES=3, SUBMIT_TRANSIENT_BUDGET_S=5):
            ok = client._upload_delta_file(PRIMARY, HEADERS, self.path, 3, META, self.emit, self.clock)
        root = PRIMARY + "/fl/submit"
        self.assertEqual([c.args[0] for c in self.http.post.call_args_list], [
            root, root + "/init", root + "/chunk?uploadId=u&index=0", root + "/finalize",
        ])
        self.assertFalse(ok)
        self.assertFalse(self.path.exists())
        self.assertEqual(self.clock.delays, [5])
        self.emit.assert_any_call("task_end", {"taskId": META["taskId"], "result": "lost",
                                              "detail": "Async finalize still running after 5s"})

    def test_async_deadline_stops_polling(self):
        self.http.get.return_value = _response(202)
        with mock.patch.object(client, "SUBMIT_TRANSIENT_BUDGET_S", 10):
            with self.assertRaisesRegex(RuntimeError, "still running after 10s"):
                client._await_async_finalize(PRIMARY, HEADERS, "u", META["taskId"], self.emit, self.clock)
        self.assertEqual(self.clock.delays, [5, 5])
        self.assertEqual(self.http.get.call_count, 3)
        self.http.post.assert_not_called()

    def start_blocked_upload(self, stop):
        entered = threading.Event()
        release = threading.Event()
        self.path.write_bytes(b"abc")

        def post(*args, **kwargs):
            entered.set()
            if not release.wait(5):
                raise TimeoutError("test never released POST")
            return _response(200)

        self.http.post.side_effect = post
        with mock.patch.object(client, "MAX_DIRECT_UPLOAD_BYTES", 3):
            self.assertTrue(client._submit_delta_background(PRIMARY, HEADERS, self.path, 3, META,
                                                            self.emit, stop, timing=self.timing))
            self.addCleanup(client._upload_thread.join, 6)
            self.addCleanup(release.set)
            self.assertTrue(entered.wait(3))
        self.assertIs(client._upload_timing, self.timing)
        self.assertEqual(client._inflight_task_id, META["taskId"])
        return release

    def test_reissued_task_waits_without_downloading_or_resubmitting(self):
        stop = threading.Event()
        release = self.start_blocked_upload(stop)
        heartbeat = mock.Mock(rejected=None)
        heartbeat.close.return_value = None
        heartbeat.should_stop.return_value = False

        def finish_previous(seconds):
            self.assertEqual(seconds, 0.5)
            self.assertTrue(self.path.exists())
            heartbeat.close.assert_not_called()
            release.set()
            client._upload_thread.join(3)
            self.assertFalse(client._upload_active())

        self.clock.sleep = finish_previous
        self.http.get.return_value = _response(200, META, {"content-type": "application/json"})
        with mock.patch.multiple(client, wait_for_round=mock.Mock(return_value={"current_round": 7}),
                                 HeartbeatManager=mock.Mock(return_value=heartbeat),
                                 _hardware_headers=lambda: {}, prune_hf_cache=mock.Mock(),
                                 _trim_heap=mock.Mock(), _clear_accel_cache=mock.Mock(),
                                 fetch_task=mock.DEFAULT, fetch_weights_from_hf=mock.DEFAULT,
                                 _submit_delta_background=mock.DEFAULT) as guards:
            client.run_single_round_wrapper(PRIMARY, "test", stop, self.emit)
        for guard in guards.values():
            guard.assert_not_called()
        heartbeat.start.assert_called_once()
        heartbeat.close.assert_called_once()
        self.http.get.assert_called_once()
        self.http.post.assert_called_once()
        self.timing.finish.assert_called_once_with(ok=True, error=None)
        self.assertIsNone(client._inflight_task_id)
        self.assertIsNone(client._upload_timing)
        self.assertFalse(self.path.exists())

    def test_pause_and_quit_leave_post_alive_until_second_signal_forces_exit(self):
        control = client.HeadlessRunControl()
        release = self.start_blocked_upload(control.halt_event)
        control.toggle()
        self.assertTrue(control.pause_event.is_set())
        self.assertFalse(client._wait_for_upload(control.halt_event))
        with mock.patch.object(client, "signal") as signals, mock.patch.object(client, "os") as system:
            handler = client._install_stop_signal_handlers(control.quit_event)
            handler(signals.SIGINT, None)
            self.assertTrue(control.quit_event.is_set())
            system._exit.assert_not_called()
            handler(signals.SIGINT, None)
            system._exit.assert_called_once_with(130)
        self.assertFalse(client._UPLOAD_ABORT.is_set())
        self.assertTrue(self.path.exists())
        self.assertTrue(client._upload_active())
        release.set()
        client._join_upload(control.quit_event)
        self.assertFalse(self.path.exists())
        self.timing.finish.assert_called_once_with(ok=True, error=None)

    def test_update_installs_only_after_file_and_timing_are_released(self):
        stop = threading.Event()
        release = self.start_blocked_upload(stop)
        order = []

        def sleep(seconds):
            if seconds == 0.5:
                order.append("wait")
                release.set()
                client._upload_thread.join(3)

        def install():
            order.append(("install", self.path.exists(), self.timing.finish.call_count))
            return True

        self.clock.sleep = sleep
        with mock.patch.multiple(client, _update_mode=lambda: "auto", _newer_release=lambda: ("next",),
                                 check_for_update=install, _restart_self=mock.DEFAULT) as patched:
            client._check_updates_between_rounds(self.emit, stop.is_set, resume=lambda: False)
        self.assertEqual(order, ["wait", ("install", False, 1)])
        patched["_restart_self"].assert_called_once_with(resume_training=False)
