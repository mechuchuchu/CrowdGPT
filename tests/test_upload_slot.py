"""Exercise competing producers and failed starts without a client or network."""
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from crowdgpt_client.transport.lifecycle import UploadSlot


class UploadSlotTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.slot = UploadSlot()
        self.addCleanup(self.slot.join, 5)

    def submit(self, name, upload, **kwargs):
        path = self.root / name
        path.write_bytes(b"delta")
        return self.slot.submit(upload, path, name, kwargs.pop("emit", mock.Mock()),
                                threading.Event(), **kwargs)

    def test_competing_producers_commit_only_when_the_slot_is_free(self):
        gate = threading.Barrier(2)
        wait = self.slot.wait

        def simultaneous_wait(*args, **kwargs):
            # Both producers must observe the idle slot before either can commit.
            idle = wait(*args, **kwargs)
            if not committed:
                gate.wait(3)
            return idle

        self.slot.wait = simultaneous_wait
        waiting = threading.Event()
        release = threading.Event()
        entered = threading.Event()
        committed = []
        uploaded = []

        def produce(name):
            hb = mock.Mock(rejected=None)
            hb.commit.side_effect = lambda: committed.append(name) or True

            def upload(emit, abort):
                uploaded.append(name)
                entered.set()
                release.wait(5)
                (self.root / name).unlink()
                return True

            self.submit(name, upload, hb=hb, emit=lambda *args: waiting.set())

        producers = [threading.Thread(target=produce, args=(name,)) for name in ("a", "b")]
        for thread in producers:
            thread.start()
        try:
            self.assertTrue(entered.wait(3))
            self.assertTrue(waiting.wait(3))
            self.assertEqual(len(committed), 1)
            self.assertEqual(uploaded, committed)
            self.assertTrue(self.slot.uploading(committed[0]))
        finally:
            release.set()
            for thread in producers:
                thread.join(5)
        self.slot.join(5)
        self.assertCountEqual(uploaded, ["a", "b"])
        self.assertEqual(uploaded, committed)
        self.assertFalse(self.slot.active())
        self.assertEqual(list(self.root.iterdir()), [])

    def test_failed_start_releases_file_and_slot_for_retry(self):
        timing = mock.Mock()
        def retry(emit, abort):
            (self.root / "b").unlink()
            return True

        upload = mock.Mock(side_effect=retry)
        with mock.patch.object(threading.Thread, "start", side_effect=RuntimeError("no threads")):
            self.assertFalse(self.submit("a", upload, timing=timing))
        upload.assert_not_called()
        timing.finish.assert_called_once_with(ok=False, error="upload_not_started")
        self.assertFalse((self.root / "a").exists())
        self.assertIsNone(self.slot.task_id)
        self.assertIsNone(self.slot.thread)
        self.assertTrue(self.submit("b", upload))
        self.slot.join(5)
        upload.assert_called_once()
        self.assertFalse((self.root / "b").exists())


    def test_callback_failure_releases_file_and_clears_timing(self):
        timing = mock.Mock()
        emit = mock.Mock()
        upload = mock.Mock(side_effect=RuntimeError("broken reader"))
        self.assertTrue(self.submit("a", upload, timing=timing, emit=emit))
        self.slot.join(5)
        emit.assert_called_once_with("log", "Upload failed: broken reader")
        timing.finish.assert_called_once_with(ok=False, error="upload_failed")
        self.assertIsNone(self.slot.timing)
        self.assertIsNone(self.slot.task_id)
        self.assertFalse((self.root / "a").exists())
