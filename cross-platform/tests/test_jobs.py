"""Job management: queue, cooperative cancel with process-tree kill and cleanup, stages, SSE."""
from __future__ import annotations

import os as _os
import tempfile as _tempfile
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

WORKER_PATH = Path(__file__).parents[1] / "local_worker.py"
SPEC = importlib.util.spec_from_file_location("local_worker_jobs", WORKER_PATH)
assert SPEC and SPEC.loader
local_worker = importlib.util.module_from_spec(SPEC)
# Never touch the real per-computer ML environment from a test.
_os.environ.setdefault("RECO_ML_ENV", str(Path(_tempfile.mkdtemp(prefix="reco-ml-env-")) / "ml-env"))
SPEC.loader.exec_module(local_worker)
import worker_base  # noqa: E402 - found through the path local_worker was loaded from

# Stands in for ml_worker.py: writes a partial export, starts a grandchild, reports a stage and
# progress, then works "forever" - or fails at once when FAIL is in the arguments.
FAKE_ML_WORKER = """
import os, subprocess, sys, time
from pathlib import Path
args = sys.argv[1:]
if "keep-best" in args:
    project = Path(args[args.index("--project") + 1])
    (project / "keep-best.args").write_text(" ".join(args))
    print('{"kept": "Fake Nano", "model": "nano", "epochs": 3}', flush=True)
    sys.exit(0)
if "FAIL" in args:
    print("something broke", flush=True)
    sys.exit(3)
project = Path(args[args.index("--project") + 1])
out = project / "exports" / "onnx"
out.mkdir(parents=True, exist_ok=True)
(out / "reco-partial.onnx").write_bytes(b"half")
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
(project / "grandchild.pid").write_text(str(child.pid))
print("RECO_STAGE 2 3 Schritt zwei", flush=True)
print("RECO_PROGRESS 1 4", flush=True)
time.sleep(120)
"""


def wait_until(condition, timeout: float = 10.0) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if condition():
            return True
        time.sleep(0.05)
    return False


def pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # A killed child of a dead parent may linger as a zombie until reaped by init.
    try:
        state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout.strip()
        return bool(state) and not state.startswith("Z")
    except OSError:
        return True


class JobTestCase(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name) / "project"
        self.root.mkdir()
        local_worker.atomic_json(self.root / "project.json", {"sport": "basketball", "frames": []})
        local_worker.JOBS.__init__()
        local_worker.CANCEL_REQUESTED.clear()
        local_worker.STATE.update(project_root=self.root, project={"sport": "basketball", "frames": []}, busy=False, error=None,
                                  operation="idle", language="en", log=[], stage=None, detail=None, progress=0.0)
        venv_python = local_worker.venv_python_path(self.root / ".runtime" / "venv")
        venv_python.parent.mkdir(parents=True, exist_ok=True)
        venv_python.symlink_to(sys.executable)
        self.fake_worker = Path(self.temporary.name) / "fake_ml_worker.py"
        self.fake_worker.write_text(FAKE_ML_WORKER, encoding="utf-8")
        self.patch = mock.patch.object(local_worker, "find_ml_worker", lambda: self.fake_worker)
        self.patch.start()

    def tearDown(self):
        local_worker.CANCEL_REQUESTED.set()
        local_worker.terminate_active_processes()
        wait_until(lambda: not local_worker.JOBS.has_pending(), 10)
        local_worker.CANCEL_REQUESTED.clear()  # shared by every loaded copy of the worker
        self.patch.stop()
        local_worker.STATE.update(language="de", busy=False, operation="idle", stage=None)
        self.temporary.cleanup()

    def finished(self, job_id: str) -> dict | None:
        return next((job for job in local_worker.JOBS.snapshot()["recent"] if job["id"] == job_id), None)


class QueueTests(JobTestCase):
    def test_jobs_run_one_after_another_and_queued_jobs_can_be_cancelled(self):
        gate = threading.Event()
        order: list[str] = []

        def first():
            order.append("first")
            gate.wait(5)
            local_worker.STATE.update(operation="ready", busy=False)

        def second():
            order.append("second")
            local_worker.STATE.update(operation="ready", busy=False)

        job1 = local_worker.JOBS.submit("first", first)
        job2 = local_worker.JOBS.submit("second", second)
        job3 = local_worker.JOBS.submit("third", second)
        snapshot = local_worker.JOBS.snapshot()
        self.assertEqual(snapshot["current"]["id"], job1["id"])
        self.assertEqual([job["status"] for job in snapshot["queue"]], ["queued", "queued"])

        cancelled = local_worker.JOBS.cancel(job3["id"])
        self.assertEqual(cancelled["status"], "cancelled")
        gate.set()
        self.assertTrue(wait_until(lambda: not local_worker.JOBS.has_pending()))
        self.assertEqual(order, ["first", "second"])
        self.assertEqual(self.finished(job2["id"])["status"], "done")

    def test_a_failing_job_reports_its_error(self):
        job = local_worker.JOBS.submit("export-onnx", local_worker.ml_action, "export-onnx", {"language": "en", "model": "FAIL"})
        self.assertTrue(wait_until(lambda: self.finished(job["id"]) is not None))
        finished = self.finished(job["id"])
        self.assertEqual(finished["status"], "failed")
        self.assertIn("exited with code 3", finished["error"])


class LogTests(unittest.TestCase):
    def test_the_copied_log_is_complete_and_without_personal_paths(self):
        state = local_worker.STATE
        before = (state.log, state.project_root, state.error)
        try:
            project = Path.home() / "Videos" / "Some Club"
            state.log, state.project_root, state.error = [], project / ".reco-training", f"cannot read {project}/a.mp4"
            for number in range(400):
                state.append_log(f"line {number}")
            state.append_log(f"{Path.home()}/lib/python/x.py {local_worker.BASE_DIR}/ml_worker.py")
            state.append_log("\x1b[1;36m0.68\x1b[0m mAP")
            text = local_worker.log_text()
        finally:
            state.log, state.project_root, state.error = before
        self.assertIn("line 0\n", text)  # the status only shows the last 80 lines
        self.assertIn("line 399\n", text)
        self.assertIn("Error: cannot read <project>/a.mp4", text)
        self.assertIn("~/lib/python/x.py <app>/ml_worker.py", text)
        self.assertNotIn(str(Path.home()), text)
        self.assertNotIn("Some Club", text)
        self.assertIn("\n0.68 mAP\n", text)


class CancelTests(JobTestCase):
    def start_export(self) -> dict:
        exports = self.root / "exports" / "onnx"
        exports.mkdir(parents=True)
        older = exports / "older-export.onnx"
        older.write_bytes(b"complete")
        old_time = time.time() - 3600
        os.utime(older, (old_time, old_time))
        job = local_worker.JOBS.submit("export-onnx", local_worker.ml_action, "export-onnx", {"language": "en"})
        self.assertTrue(wait_until(lambda: (self.root / "grandchild.pid").is_file() and local_worker.STATE.stage is not None))
        return job

    def test_cancel_stops_the_process_tree_and_removes_partial_output(self):
        job = self.start_export()
        grandchild = int((self.root / "grandchild.pid").read_text())
        running = local_worker.JOBS.snapshot()["current"]
        self.assertEqual(running["stage"], {"index": 2, "count": 3, "label": "Schritt zwei"})
        self.assertTrue(running["cancellable"])

        started = time.time()
        self.assertEqual(local_worker.JOBS.cancel(job["id"])["status"], "cancelling")
        self.assertTrue(wait_until(lambda: self.finished(job["id"]) is not None, 10))
        self.assertLess(time.time() - started, 8)
        self.assertEqual(self.finished(job["id"])["status"], "cancelled")
        self.assertFalse((self.root / "exports" / "onnx" / "reco-partial.onnx").exists())
        self.assertTrue((self.root / "exports" / "onnx" / "older-export.onnx").exists())
        self.assertTrue(wait_until(lambda: not pid_alive(grandchild), 5), "grandchild survived the cancel")
        self.assertIn("half-written files were removed", local_worker.STATE.message)

    @unittest.skipIf(os.name == "nt", "taskkill /T /F already ends the whole tree on Windows")
    def test_a_child_that_outlives_its_parent_is_stopped_too(self):
        """A batch ends at once on SIGTERM, but the training it started can hang while shutting down."""
        child = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); print('ready', flush=True); time.sleep(120)"
        parent = f"import subprocess, sys, time; c = subprocess.Popen([sys.executable, '-c', {child!r}], stdout=subprocess.PIPE); c.stdout.readline(); print(c.pid, flush=True); time.sleep(120)"
        process = worker_base.popen_tracked([sys.executable, "-c", parent], stdout=subprocess.PIPE, text=True)
        self.addCleanup(process.stdout.close)
        self.addCleanup(worker_base.untrack, process)
        hanging = int(process.stdout.readline())
        self.assertTrue(pid_alive(hanging))
        worker_base.terminate_process_tree(process, grace=0.5)
        self.assertTrue(wait_until(lambda: not pid_alive(hanging), 5), "the hanging child survived")

    def test_cancelled_training_keeps_its_checkpoint_and_says_so(self):
        job = local_worker.JOBS.submit("train", local_worker.ml_action, "train", {"language": "en", "epochs": 1})
        self.assertTrue(wait_until(lambda: (self.root / "grandchild.pid").is_file()))
        local_worker.JOBS.cancel(job["id"])
        self.assertTrue(wait_until(lambda: self.finished(job["id"]) is not None, 10))
        self.assertEqual(self.finished(job["id"])["status"], "cancelled")
        self.assertIn("last saved checkpoint is kept", self.finished(job["id"])["message"])

    def test_cancelled_training_can_keep_its_best_model(self):
        job = local_worker.JOBS.submit("train", local_worker.ml_action, "train", {"language": "en", "epochs": 1, "model": "small"})
        self.assertTrue(wait_until(lambda: (self.root / "grandchild.pid").is_file()))
        local_worker.cancel_training({"keep": True})
        self.assertTrue(wait_until(lambda: self.finished(job["id"]) is not None, 15))
        self.assertEqual(self.finished(job["id"])["status"], "cancelled")
        self.assertIn("best model so far is in the library: Fake Nano", self.finished(job["id"])["message"])
        arguments = (self.root / "keep-best.args").read_text()
        self.assertIn("--model small", arguments)
        self.assertIn("--since", arguments)
        self.assertFalse(local_worker.TRAINING_KEEP_BEST.is_set())

    def test_keep_is_the_default_and_no_keeps_nothing(self):
        job = local_worker.JOBS.submit("train", local_worker.ml_action, "train", {"language": "en", "epochs": 1})
        self.assertTrue(wait_until(lambda: (self.root / "grandchild.pid").is_file()))
        local_worker.cancel_training({"keep": False})
        self.assertTrue(wait_until(lambda: self.finished(job["id"]) is not None, 10))
        self.assertIn("last saved checkpoint is kept", self.finished(job["id"])["message"])
        self.assertFalse((self.root / "keep-best.args").exists())
        local_worker.TRAINING_KEEP_BEST.clear()
        with mock.patch.object(local_worker.JOBS, "cancel", lambda job_id=None: {"id": job_id}), \
             mock.patch.object(local_worker.JOBS, "snapshot", lambda: {"current": {"id": "x", "type": "train-batch"}}):
            local_worker.cancel_training({})
        self.assertTrue(local_worker.TRAINING_KEEP_BEST.is_set())
        local_worker.TRAINING_KEEP_BEST.clear()

    def test_training_cancel_without_a_training_is_refused(self):
        with self.assertRaises(RuntimeError):
            local_worker.cancel_training({"keep": True})

    def test_a_cancelled_batch_keeps_the_model_that_was_training(self):
        report = {"finishedAt": None, "models": [{"model": "nano", "status": "done"}, {"model": "small", "status": "failed"}, {"model": "medium", "status": "running"}, {"model": "yolo-nano", "status": "waiting"}]}
        local_worker.atomic_json(self.root / "batch-training" / "latest.json", report)
        for name, age in (("nano", 0), ("small", 10), ("medium", 600)):
            folder = self.root / "runs" / name
            folder.mkdir(parents=True)
            (folder / "checkpoint_best_ema.pth").write_bytes(b"x")
            os.utime(folder / "checkpoint_best_ema.pth", (time.time() - age, time.time() - age))
        # small was stopped a moment ago (and marked failed); medium only started, its checkpoint is old.
        self.assertEqual(local_worker.stopped_training_model(self.root, "train-batch", "nano", time.time() - 300), "small")
        self.assertEqual(local_worker.stopped_training_model(self.root, "train", "large", 0), "large")

    def test_cancel_endpoint_without_running_job_is_refused(self):
        with self.assertRaises(RuntimeError):
            local_worker.JOBS.cancel("0123456789ab")


class EventStreamTests(JobTestCase):
    def test_events_stream_sends_the_job_list(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), local_worker.Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            port = server.server_address[1]
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/events", timeout=5) as response:
                self.assertEqual(response.headers["Content-Type"], "text/event-stream; charset=utf-8")
                self.assertEqual(response.readline().decode().strip(), "event: jobs")
                data = json.loads(response.readline().decode().removeprefix("data: "))
                self.assertEqual(set(data), {"current", "queue", "recent"})
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()
