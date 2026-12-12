"""The local worker's shared state: the open project, the running operation, and who to wake on a change.

Standard library only, and only data: what /api/status shows is put together in local_worker
(status_snapshot). Must never import local_worker, which runs as a script (__main__).
"""

from __future__ import annotations

import threading
from pathlib import Path


# Every change to STATE or the job list wakes up /api/events (server-sent events).
CHANGED = threading.Condition()
_CHANGE_COUNTER = 0


def notify_change() -> None:
    global _CHANGE_COUNTER
    with CHANGED:
        _CHANGE_COUNTER += 1
        CHANGED.notify_all()


def wait_for_change(seen: int, timeout: float) -> int:
    """Wait until something changed since `seen` (or the timeout) and return the current count.
    Read it only here: an imported _CHANGE_COUNTER would keep its value from the import."""
    with CHANGED:
        if _CHANGE_COUNTER == seen:
            CHANGED.wait(timeout=timeout)
        return _CHANGE_COUNTER


LOG_LINES = 20000  # a night of training; the status shows only the end, /api/log all of it


class LocalState:
    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.selected_folder: Path | None = None
        self.folder_empty = False
        self.project_root: Path | None = None
        self.project: dict | None = None
        self.operation = "idle"
        self.progress = 0.0
        # Empty, not a hardcoded-German default: STATE exists before any
        # request (and its "language" field) has ever been seen, so there is
        # no language to render this in yet. page.tsx's existing
        # `worker?.message || t.localReady` fallback already shows a properly
        # localized placeholder for an empty message.
        self.message = ""
        self.log: list[str] = []
        self.busy = False
        self.error: str | None = None
        self.simulation: dict | None = None
        # Second simulation for the side-by-side model comparison (slot "b").
        self.simulation_b: dict | None = None
        # Source video per simulation slot, kept out of the status so "same video
        # as A" can re-run without another file dialog.
        self.simulation_videos: dict[str, Path] = {}
        # The section (start and length in seconds, every n-th image) of that video per slot, so "same video as A" takes the same one.
        self.simulation_sections: dict[str, tuple[float, float, int]] = {}
        # Extraction progress for the progress dialog: video n of m, frames done/target, start time.
        self.detail: dict | None = None
        # Multi-step jobs: {"index": 2, "count": 5, "label": "..."} ("Step 2/5: ...").
        self.stage: dict | None = None
        # Summary of the last finished job (for example a dataset export), shown in its dialog.
        self.result: dict | None = None
        # AMD/Intel graphics: the last fallback to the CPU reported by ml_worker (RECO_GPU_FALLBACK)
        # and the summary of the last diagnosis report (see gpu_diagnosis.py).
        self.gpu_problem: dict | None = None
        self.gpu_diagnosis: dict | None = None
        self.gpu_auto_diagnosed = False
        self.gpu_diagnosing = False
        # Updated from the "language" field of every request body (see
        # do_POST()) - every status/error message this file itself generates
        # (as opposed to ml_worker.py subprocess output, which already gets an
        # explicit --language argument per call) reads this via localized()
        # rather than being threaded through as an explicit parameter.
        self.language = "de"

    def update(self, **values) -> None:
        with self.lock:
            for key, value in values.items():
                setattr(self, key, value)
        notify_change()

    def append_log(self, line: str) -> None:
        with self.lock:
            clean = line.rstrip()
            if clean:
                self.log.append(clean)
                del self.log[:-LOG_LINES]


STATE = LocalState()


def localized(german: str, english: str, spanish: str | None = None, french: str | None = None) -> str:
    """Pick the right translation for STATE's current language (see
    LocalState.language, set from each request's "language" field in
    do_POST()). Mirrors ml_worker.py's localized() helper, which every
    subprocess action already uses via its own --language argument - this is
    the equivalent for status/error text generated directly in this file
    rather than by a ml_worker.py subprocess.
    """
    language = STATE.language
    if language == "en":
        return english
    if language == "es":
        return spanish or english
    if language == "fr":
        return french or english
    return german
