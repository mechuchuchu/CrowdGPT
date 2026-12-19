"""One background upload per client, independent of the training stop event."""
import os
import threading
import time

# Inline in client.py below this line.
class UploadSlot:
    def __init__(self):
        self._lock = threading.Lock()
        self.thread = None
        self.task_id = None
        self.timing = None
        self.abort = threading.Event()

    def active(self):
        with self._lock:
            return self.thread is not None and self.thread.is_alive()

    def uploading(self, task_id):
        with self._lock:
            return self.task_id == task_id and self.thread is not None and self.thread.is_alive()

    def wait(self, stop, emit=None, poll=0.5, hb=None):
        announced = False
        while self.active():
            if stop is not None and stop.is_set():
                return False
            if hb is not None and hb.rejected is not None:
                return False
            if emit is not None and not announced:
                emit("log", "⏳ Previous upload still in progress; this round's delta will upload right after it.")
                emit("status", "waiting")
                announced = True
            time.sleep(poll)
        return True

    @staticmethod
    def _discard(path):
        try:
            os.unlink(path)
        except OSError:
            pass

    def submit(self, upload, path, task_id, emit, stop, hb=None, timing=None):
        """The blocking callback consumes and removes the file after handoff."""
        failure = None
        while self.wait(stop, emit, hb=hb):
            with self._lock:
                # A competing producer may have taken the slot after wait().
                if self.thread is not None and self.thread.is_alive():
                    continue
                if hb is not None and not hb.commit():
                    break
                self.task_id = task_id
                try:
                    self.thread = threading.Thread(
                        target=self._run, args=(upload, path, emit, timing),
                        daemon=True, name="crowdgpt-upload")
                    self.thread.start()
                except Exception as exc:
                    self.thread = self.task_id = None
                    failure = f"Upload failed to start: {exc}"
                    break
                return True

        self._discard(path)
        if timing is not None:
            timing.finish(ok=False, error="upload_not_started")
        if failure is None:
            failure = ("Coordinator refused this client; delta discarded, no upload."
                       if hb is not None and hb.rejected is not None
                       else "Stopped while waiting to upload; delta discarded.")
        emit("log", failure)
        return False

    def _run(self, upload, path, emit, timing):
        def background_emit(event, *args, **kwargs):
            if event not in ("overlay_show", "overlay_progress", "overlay_hide", "status"):
                return emit(event, *args, **kwargs)

        ok = False
        self.timing = timing
        try:
            ok = upload(background_emit, self.abort)
        except BaseException as exc:
            self._discard(path)
            try:
                emit("log", f"Upload failed: {exc}")
            except Exception:
                pass
        finally:
            with self._lock:
                self.timing = self.task_id = None
            if timing is not None:
                timing.finish(ok=ok, error=None if ok else "upload_failed")

    def join(self, timeout=None):
        """Drain the published worker even when training has stopped."""
        with self._lock:
            thread = self.thread
        if thread is None:
            return
        end = None if timeout is None else time.monotonic() + timeout
        while thread.is_alive():
            remaining = 0.5 if end is None else min(0.5, end - time.monotonic())
            if remaining <= 0:
                return
            thread.join(remaining)
