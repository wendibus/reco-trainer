"""The shared state of the local worker and the live updates built on it."""

from __future__ import annotations

import sys
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import local_worker  # noqa: E402
import worker_state  # noqa: E402


class LiveUpdateTests(unittest.TestCase):
    def test_modules_share_one_state(self):
        self.assertIs(local_worker.STATE, worker_state.STATE)

    def test_wait_returns_the_same_count_when_nothing_changes(self):
        seen = worker_state.wait_for_change(-1, timeout=0)
        self.assertEqual(worker_state.wait_for_change(seen, timeout=0.01), seen)

    def test_event_stream_reports_a_later_change(self):
        server = ThreadingHTTPServer(("127.0.0.1", 0), local_worker.Handler)
        server.daemon_threads = True
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/api/events", timeout=5) as stream:
            self.assertEqual(stream.readline(), b"event: jobs\n")
            stream.readline(), stream.readline()
            worker_state.STATE.update(progress=worker_state.STATE.progress)
            self.assertEqual(stream.readline(), b"event: jobs\n")


if __name__ == "__main__":
    unittest.main()
