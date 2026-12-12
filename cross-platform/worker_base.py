"""Shared foundation of the local worker: files, cancelling, child processes, Python environments.

Standard library only. This module knows nothing about STATE or the HTTP server and must never import
local_worker: that file runs as a script (__main__), so importing it would load a second copy with its
own STATE. local_worker re-exports these names.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import vlm  # standard library only: app_data_dir


# --- Files and time --------------------------------------------------------------------------------

def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def safe_name(value: str) -> str:
    return "".join(character if character.isalnum() or character in " ._-" else "_" for character in value).strip() or "video"


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def backup_project(root: Path, reason: str) -> Path | None:
    """Keep small, local JSON snapshots before a project-changing operation."""
    source = root / "project.json"
    if not source.is_file():
        return None
    backups = root / "backups"
    backups.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
    target = backups / f"project-{stamp}-{safe_name(reason)}.json"
    shutil.copy2(source, target)
    for old in sorted(backups.glob("project-*.json"), reverse=True)[30:]:
        old.unlink(missing_ok=True)
    return target


# --- Cancel and child processes --------------------------------------------------------------------

# Cooperative cancel for the running job: /api/cancel (or /api/jobs/<id>/cancel) sets this
# event and stops every tracked subprocess with its whole process tree (ml_worker.py with
# its data loaders, pip, ffmpeg, the frame extractor). Each job then tidies up after itself.
CANCEL_REQUESTED = threading.Event()


class OperationCancelled(Exception):
    pass


def raise_if_cancelled() -> None:
    if CANCEL_REQUESTED.is_set():
        raise OperationCancelled()


ACTIVE_PROCESSES: set[subprocess.Popen] = set()
_PROCESS_LOCK = threading.Lock()


def popen_tracked(command: list[str], **kwargs) -> subprocess.Popen:
    """Popen in its own process group/session so a cancel can stop the whole tree."""
    if os.name == "nt":
        kwargs["creationflags"] = kwargs.get("creationflags", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    else:
        kwargs["start_new_session"] = True
    process = subprocess.Popen(command, **kwargs)
    with _PROCESS_LOCK:
        ACTIVE_PROCESSES.add(process)
    return process


def untrack(process: subprocess.Popen) -> None:
    with _PROCESS_LOCK:
        ACTIVE_PROCESSES.discard(process)


def terminate_process_tree(process: subprocess.Popen, grace: float = 5.0) -> None:
    if process.poll() is not None:
        return
    deadline = time.monotonic() + grace
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(process.pid)], capture_output=True, check=False)
        else:
            os.killpg(process.pid, signal.SIGTERM)
    except (ProcessLookupError, PermissionError, OSError):
        pass
    try:
        process.wait(timeout=grace)
    except subprocess.TimeoutExpired:
        try:
            if os.name == "nt":
                process.kill()
            else:
                os.killpg(process.pid, signal.SIGKILL)
        except (ProcessLookupError, PermissionError, OSError):
            pass
        process.wait()
    if os.name != "nt":
        kill_left_over_group(process.pid, deadline)


def kill_left_over_group(group: int, deadline: float) -> None:
    """The first process is gone, but one it started may hang while shutting down (a training that a
    batch started, for example) and keep its memory. It gets the rest of the grace period."""
    try:
        while time.monotonic() < deadline:
            os.killpg(group, 0)  # raises when nobody is left (macOS: PermissionError when only zombies are)
            time.sleep(0.05)
        os.killpg(group, signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError):
        pass


def terminate_active_processes() -> None:
    with _PROCESS_LOCK:
        processes = list(ACTIVE_PROCESSES)
    for process in processes:
        terminate_process_tree(process)


def run_extraction_command(command: list[str], on_tick: Callable[[], None] | None = None) -> tuple[int, str]:
    """Run ffmpeg or the Apple extractor; stop it as soon as a cancel is requested."""
    process = popen_tracked(command, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace")
    try:
        while True:
            try:
                _, stderr = process.communicate(timeout=0.4)
                if CANCEL_REQUESTED.is_set():
                    raise OperationCancelled()
                return process.returncode, stderr or ""
            except subprocess.TimeoutExpired:
                if CANCEL_REQUESTED.is_set():
                    terminate_process_tree(process, grace=3.0)
                    if process.stderr:
                        process.stderr.close()
                    raise OperationCancelled() from None
                if on_tick:
                    on_tick()
    finally:
        untrack(process)


# --- Python environments ---------------------------------------------------------------------------

# The concrete path class of this system, fixed at import (tests fake os.name for Windows).
SYSTEM_PATH = type(Path(__file__))


def shared_ml_env_dir() -> Path | None:
    """The ML environment is set up once per computer, not once per project. None inside
    Docker: there it stays in the project's .runtime folder on the mounted volume."""
    configured = os.environ.get("RECO_ML_ENV")
    if configured:
        return SYSTEM_PATH(configured).expanduser()
    base = vlm.app_data_dir()
    return base / "ml-env" if base is not None else None


def remembered_ml_venv(shared: Path) -> Path | None:
    try:
        value = json.loads((shared / "remembered.json").read_text(encoding="utf-8")).get("venv")
    except (OSError, ValueError, AttributeError):
        return None
    return SYSTEM_PATH(value) if isinstance(value, str) and value else None


def remember_ml_venv(shared: Path, venv: Path) -> None:
    if remembered_ml_venv(shared) == venv:
        return
    try:
        shared.mkdir(parents=True, exist_ok=True)
        atomic_json(shared / "remembered.json", {"venv": str(venv)})
    except OSError:
        pass  # Remembering is a convenience: the project's own environment still works.


def ml_venv(root: Path | None) -> Path:
    """Which ML environment to use: the computer's shared one, else one set up in this project
    before 0.26 (remembered for other projects), else the last remembered one. Without any of
    them this is where "Set up ML" creates the shared one."""
    shared = shared_ml_env_dir()
    own = root / ".runtime" / "venv" if root is not None else None
    if shared is None:
        return own if own is not None else Path(".runtime") / "venv"
    shared_venv = shared / "venv"
    if venv_python_path(shared_venv).is_file():
        return shared_venv
    if own is not None and venv_python_path(own).is_file():
        remember_ml_venv(shared, own)
        return own
    remembered = remembered_ml_venv(shared)
    if remembered is not None and venv_python_path(remembered).is_file():
        return remembered
    return shared_venv


def venv_python_path(venv: Path) -> Path:
    """Where `python -m venv <venv>` puts its interpreter - venv/bin/python3 on
    macOS/Linux, venv/Scripts/python.exe on Windows. Hardcoding the POSIX layout
    here previously made every local ML action after venv creation fail on
    Windows with "[WinError 2] The system cannot find the file specified",
    since that path never exists there.
    """
    if os.name == "nt":
        return venv / "Scripts" / "python.exe"
    return venv / "bin" / "python3"


MIN_PYTHON = (3, 10)
# Validated versions first, then newer/older supported ones.
PYTHON_PREFERENCE = (12, 11, 13, 10)


def python_version_of(executable: Path) -> tuple[int, int] | None:
    """Return (major, minor) of the given interpreter, or None if it cannot be run."""
    try:
        result = subprocess.run(
            [str(executable), "-c", "import sys; print(sys.version_info[0], sys.version_info[1])"],
            capture_output=True, text=True, timeout=20,
        )
        major, minor = result.stdout.split()[:2]
        return int(major), int(minor)
    except Exception:
        return None


def python_candidates() -> list[Path]:
    paths: list[Path] = []
    for minor in PYTHON_PREFERENCE:
        found = shutil.which(f"python3.{minor}")
        if found:
            paths.append(Path(found))
        paths += [Path(f"/opt/homebrew/bin/python3.{minor}"), Path(f"/usr/local/bin/python3.{minor}")]
    paths.append(Path(sys.executable))
    for name in ("python3", "python"):
        found = shutil.which(name)
        if found:
            paths.append(Path(found))
    seen: set[str] = set()
    unique: list[Path] = []
    for path in paths:
        if str(path) not in seen:
            seen.add(str(path))
            unique.append(path)
    return unique
