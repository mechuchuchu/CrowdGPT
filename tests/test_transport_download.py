"""Standalone downloads with a real competing process and scripted streams."""

import multiprocessing
import os
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import Mock, call

from crowdgpt_client.transport import cache, download


def transfer(dest, get, *, stop=None, suffix=".part", clock=None):
    return download.download_weight_file(
        "https://example.invalid/model", dest, lambda *_: None, stop,
        expected_size=4, label="model", locks={}, guard=threading.Lock(),
        suffix=suffix, get=get, timeout=(15, 120), clock=clock or Mock(time=lambda: 1),
    )


def stream(status, chunks):
    response = Mock(status_code=status, headers={})
    response.iter_content.return_value = chunks
    if status == 416:
        response.raise_for_status.side_effect = OSError("unsatisfiable range")
    return response


def write_in_child(dest, ready, release):
    def chunks():
        yield b"ab"
        ready.set()
        if not release.wait(15):
            raise TimeoutError("parent did not release the writer")
        yield b"cd"

    transfer(dest, Mock(return_value=stream(200, chunks())))


class WeightFiles(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root / "model.safetensors"
        self.part = self.dest.with_suffix(".safetensors.part")

    def test_other_process_partial_survives_cleanup_and_completed_file_is_reused(self):
        ctx = multiprocessing.get_context("spawn")
        ready, release = ctx.Event(), ctx.Event()
        child = ctx.Process(target=write_in_child, args=(self.dest, ready, release))
        child.start()
        try:
            self.assertTrue(ready.wait(10))
            self.assertFalse(self.dest.exists())
            os.utime(self.part, (1, 1))
            download.cleanup_weight_parts(self.root, {}, threading.Lock(), older_than=2)
            download.cleanup_weight_parts(self.root, {}, threading.Lock(), suffix=".part")
            self.assertTrue(self.part.exists())

            # Release the writer only when the reader reaches OS lock contention.
            stop = threading.Event()
            wait = stop.wait

            def release_writer(seconds):
                release.set()
                return wait(seconds)

            stop.wait = Mock(side_effect=release_writer)
            get = Mock(side_effect=AssertionError("unexpected second GET"))
            path = transfer(self.dest, get, stop=stop, suffix=".gpu-01234567.part")
            self.assertTrue(stop.wait.called)
            self.assertEqual(path.read_bytes(), b"abcd")
            self.assertFalse(self.part.exists())
            get.assert_not_called()
        finally:
            release.set()
            child.join(5)
            if child.is_alive():
                child.terminate()
                child.join(5)
        self.assertEqual(child.exitcode, 0)

    def test_ignored_range_overwrites_instead_of_appending(self):
        self.part.write_bytes(b"xy")
        reply = stream(200, [b"abcd"])
        get = Mock(return_value=reply)
        self.assertEqual(transfer(self.dest, get).read_bytes(), b"abcd")
        self.assertEqual(get.call_args.kwargs["headers"], {"Range": "bytes=2-"})
        reply.close.assert_called_once()

    def test_rejected_range_discards_partial_before_retry(self):
        self.part.write_bytes(b"xy")
        first = stream(416, [])
        get = Mock(side_effect=[first, stream(200, [b"abcd"])])
        clock = Mock(time=lambda: 1)
        self.assertEqual(transfer(self.dest, get, clock=clock).read_bytes(), b"abcd")
        self.assertEqual([c.kwargs["headers"] for c in get.call_args_list], [{"Range": "bytes=2-"}, {}])
        clock.sleep.assert_called_once_with(5)
        first.close.assert_called_once()

    def test_short_responses_do_not_publish_and_retry_with_range(self):
        replies = [stream(200, [b"a"]), stream(206, [b"b"]), stream(206, [b"c"])]
        clock = Mock(time=lambda: 1)
        with self.assertRaisesRegex(RuntimeError, "got 3, expected 4"):
            transfer(self.dest, Mock(side_effect=replies), clock=clock)
        self.assertFalse(self.dest.exists())
        self.assertEqual(self.part.read_bytes(), b"abc")
        self.assertEqual(clock.sleep.call_args_list, [call(5), call(10)])
        for reply in replies:
            reply.close.assert_called_once()

    def test_completed_fragment_publishes_without_http(self):
        self.part.write_bytes(b"abcd")
        get = Mock()
        self.assertEqual(transfer(self.dest, get).read_bytes(), b"abcd")
        get.assert_not_called()
        self.assertFalse(self.part.exists())

    def test_inline_failure_closes_stream(self):
        reply = stream(200, [])
        reply.iter_content.side_effect = TimeoutError()
        with self.assertRaises(TimeoutError):
            download.read_inline_task(reply, 4, Mock(), lambda: False, lambda: False, Mock())
        reply.close.assert_called_once()

    def test_retention_prunes_by_role_then_by_size(self):
        root = self.root / "hf_weights"
        (root / "legacy").mkdir(parents=True)
        for stamp, role in enumerate(("model", "engram", "model"), 1):
            path = cache.weight_blob_path(self.root, role, str(stamp), 4, "rev")
            path.write_bytes(b"abcd")
            os.utime(path, (stamp, stamp))
        cache.prune_weight_cache(root, revisions=1, cap_bytes=4, report=Mock())
        self.assertFalse((root / "legacy").exists())
        self.assertEqual(list(root.rglob("*.safetensors")), [path])

    def test_prefetch_skips_cached_model_and_downloads_only_missing_engram(self):
        def blob_path(*args):
            return cache.weight_blob_path(self.root, *args)

        blob_path("model", "id", 4, "old").write_bytes(b"abcd")
        api = Mock(ok=True)
        api.json.return_value = {"sha": "new"}
        fetch = Mock()
        cache.prefetch_weight_files(None, Mock(), repo="org/model", engram=True,
                                    get=Mock(return_value=api), identity=lambda _: ("id", 4),
                                    blob_path=blob_path, download=fetch)
        fetch.assert_called_once()
        self.assertEqual(fetch.call_args.args[0], "https://huggingface.co/org/model/resolve/new/engram_bf16.safetensors")
        self.assertEqual(fetch.call_args.args[1], blob_path("engram", "id", 4, "new"))
