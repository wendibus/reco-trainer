"""Running the helper programs: ml_worker.py, pip and the labelers, with their output going into STATE.

Standard library only. Must never import local_worker, which runs as a script (__main__).
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path

from graphics_card import gpu_environment
from worker_base import (
    CANCEL_REQUESTED,
    MIN_PYTHON,
    OperationCancelled,
    popen_tracked,
    python_candidates,
    python_version_of,
    untrack,
)
from worker_state import STATE, localized


BASE_DIR = Path(__file__).resolve().parent

# Told when ml_worker falls back from the graphics card to the CPU. gpu_jobs.connect sets it: its
# diagnosis report runs through run_logged itself, so this module cannot import it.
gpu_fallback_handler: Callable[[str], None] | None = None


def app_version() -> str:
    """Version of this worker: payload.json (Mac payload), version.json (Windows/Linux packages)
    or package.json (Docker, source checkout)."""
    for name in ("payload.json", "version.json", "package.json"):
        try:
            return str(json.loads((BASE_DIR / name).read_text(encoding="utf-8"))["version"])
        except (OSError, ValueError, KeyError):
            continue
    return "unknown"


def find_ml_worker() -> Path:
    candidates = [
        BASE_DIR / "ml_worker.py",
        BASE_DIR.parent / "reco-trainer-mac" / "Sources" / "RecoTrainerMac" / "Resources" / "ml_worker.py",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    raise RuntimeError(localized("Der lokale RF-DETR-Worker wurde nicht gefunden.", "The local RF-DETR worker was not found.", "No se encontró el proceso local de RF-DETR.", "Le processus RF-DETR local est introuvable."))


def system_python() -> Path:
    """First installed Python >= 3.10 (3.12/3.11 preferred) - rfdetr>=1.9 cannot be installed with older ones."""
    for candidate in python_candidates():
        if candidate.is_file() and os.access(candidate, os.X_OK):
            version = python_version_of(candidate)
            if version is not None and version >= MIN_PYTHON:
                return candidate
    raise RuntimeError(localized(
        "Es wurde kein Python 3.10 oder neuer gefunden (empfohlen: 3.12). Bitte installieren (z. B. python.org oder „brew install python@3.12“) und „ML einrichten“ erneut starten.",
        "No Python 3.10 or newer was found (recommended: 3.12). Please install it (e.g. python.org or `brew install python@3.12`) and run \u201cSet up ML\u201d again.",
        "No se encontró Python 3.10 o posterior (recomendado: 3.12). Instálalo (p. ej. python.org o «brew install python@3.12») y vuelve a ejecutar «Configurar ML».",
        "Aucun Python 3.10 ou plus récent n’a été trouvé (recommandé : 3.12). Installez-le (p. ex. python.org ou « brew install python@3.12 ») puis relancez « Configurer ML ».",
    ))


def cancelled_message(action: str) -> str:
    if action == "hub-share":
        return localized(
            "Hochladen abgebrochen. Release und Branch wurden aus deinem Fork entfernt.",
            "Upload cancelled. The release and the branch were removed from your fork.",
            "Subida cancelada. La versión y la rama se eliminaron de tu fork.",
            "Téléversement annulé. La version et la branche ont été retirées de votre fork.",
        )
    if action == "train-batch":
        return localized(
            "Batch-Training abgebrochen. Fertige Modelle und ihre Ergebnisse bleiben erhalten.",
            "Batch training cancelled. Finished models and their results are kept.",
            "Entrenamiento por lotes cancelado. Los modelos terminados y sus resultados se conservan.",
            "Entraînement par lots annulé. Les modèles terminés et leurs résultats sont conservés.",
        )
    if action == "train":
        return localized(
            "Training abgebrochen. Der zuletzt gespeicherte Checkpoint bleibt erhalten; „Lokal trainieren“ setzt dort fort.",
            "Training cancelled. The last saved checkpoint is kept; “Train locally” continues from there.",
            "Entrenamiento cancelado. Se conserva el último checkpoint guardado; «Entrenar localmente» continúa desde ahí.",
            "Entraînement annulé. Le dernier checkpoint enregistré est conservé ; « Entraîner localement » reprend à partir de là.",
        )
    if action == "setup":
        return localized(
            "Einrichtung abgebrochen. „ML einrichten“ erneut starten, um sie abzuschließen.",
            "Setup cancelled. Start “Set up ML” again to complete it.",
            "Configuración cancelada. Vuelve a iniciar «Configurar ML» para completarla.",
            "Configuration annulée. Relancez « Configurer le ML » pour la terminer.",
        )
    return localized(
        "Abgebrochen. Das Projekt ist unverändert; halbfertige Dateien wurden entfernt.",
        "Cancelled. The project is unchanged; half-written files were removed.",
        "Cancelado. El proyecto no ha cambiado; se eliminaron los archivos a medio escribir.",
        "Annulé. Le projet est inchangé ; les fichiers incomplets ont été supprimés.",
    )


class WorkerUserError(RuntimeError):
    """ml_worker stopped with a message for the user (exit code 3), not a crash."""


# The last such message, so record_job_failure does not treat it as a graphics card failure.
LAST_USER_ERROR: dict[str, str | None] = {"message": None}
# "ValueError: ...", "onnxruntime.capi...Fail: ...", "OSError: [WinError 126] ..."
EXCEPTION_LINE = re.compile(r"^[A-Za-z_][\w.]*(?:Error|Exception|Fail|Failure)\b:?")
PROGRESS_LINE = re.compile(r"^RECO_PROGRESS (\d+) (\d+)\s*$")
# Multi-step ml_worker commands announce "RECO_STAGE <index> <count> <label>".
STAGE_LINE = re.compile(r"^RECO_STAGE (\d+) (\d+) (.*)$")


def run_logged(command: list[str], extra_env: dict[str, str] | None = None) -> dict | None:
    # Without an explicit UTF-8 encoding on both ends, a subprocess whose stdout
    # is piped (not a real terminal) falls back to the OS's locale-preferred
    # encoding to decide how to write text - on Windows that's typically a
    # legacy codepage like cp1252, not UTF-8. Training output that includes any
    # non-ASCII character (e.g. RF-DETR's rich-rendered metrics tables use
    # box-drawing characters) then crashes the child with a raw
    # UnicodeEncodeError instead of completing. PYTHONIOENCODING fixes the
    # child's own writes; encoding="utf-8" here fixes how this parent process
    # decodes what it reads back.
    process = popen_tracked(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
        bufsize=1, env={**os.environ, **gpu_environment(), "PYTHONUNBUFFERED": "1", "PYTORCH_ENABLE_MPS_FALLBACK": "1", "PYTHONIOENCODING": "utf-8", **(extra_env or {})},
    )
    assert process.stdout is not None
    last_json: dict | None = None
    error_line: str | None = None
    user_error: str | None = None
    try:
        for line in process.stdout:
            if EXCEPTION_LINE.match(line.strip()):
                error_line = line.strip()[:400]
            if line.startswith("{"):
                # A command's result (for example a dataset export summary) - not log text.
                try:
                    last_json = json.loads(line)
                    continue
                except ValueError:
                    pass
            if line.startswith("RECO_USER_ERROR "):
                user_error = line.removeprefix("RECO_USER_ERROR ").strip()
                STATE.append_log(user_error)
                continue
            if line.startswith("RECO_GPU_FALLBACK "):
                if gpu_fallback_handler is not None:
                    gpu_fallback_handler(line.removeprefix("RECO_GPU_FALLBACK ").strip())
                continue
            stage = STAGE_LINE.match(line.strip())
            if stage:
                STATE.update(stage={"index": int(stage.group(1)), "count": int(stage.group(2)), "label": stage.group(3).strip()}, progress=0.0)
                continue
            progress = PROGRESS_LINE.match(line.strip())
            if progress:
                if int(progress.group(2)) > 0:
                    STATE.update(progress=min(0.99, int(progress.group(1)) / int(progress.group(2))))
                continue
            STATE.append_log(line)
            clean = line.strip()
            match = re.search(r"(?:^|\s)(\d+)\s*/\s*(\d+)(?:\s|$)", clean)
            # Library warnings, indented continuation lines and timestamped library logs stay in
            # the log but do not replace the status line shown in the progress window.
            noise = (
                not clean or line[:1].isspace() or "warn" in clean.lower() or "site-packages" in clean
                or clean.startswith(("[20", "Traceback", "W1", "I1")) or clean[0] in "│┃└┌├┏┡┗┣━─╭╰═║╘╞╔╚"
            )
            values = {} if noise else {"message": clean}
            if match and int(match.group(2)) > 0 and not noise:
                values["progress"] = min(0.99, int(match.group(1)) / int(match.group(2)))
            if values:
                STATE.update(**values)
        code = process.wait()
    finally:
        untrack(process)
        if hasattr(process.stdout, "close"):
            process.stdout.close()
    if CANCEL_REQUESTED.is_set():
        raise OperationCancelled()
    if code == 3 and user_error:
        LAST_USER_ERROR["message"] = user_error
        raise WorkerUserError(user_error)
    if code != 0:
        # The bare exit code tells a remote tester nothing; name the last exception the
        # worker printed so the error dialog already points at the cause.
        cause = f" ({error_line})" if error_line else ""
        raise RuntimeError(localized(f"Lokaler ML-Worker wurde mit Code {code} beendet.{cause}", f"The local ML worker exited with code {code}.{cause}", f"El proceso local de ML terminó con el código {code}.{cause}", f"Le processus ML local s’est terminé avec le code {code}.{cause}"))
    return last_json


def run_json(command: list[str], on_progress: Callable[[int, int], None] | None = None) -> dict:
    """Like run_logged, but for single-JSON actions (ml_worker.py subcommands
    that print exactly one JSON blob and nothing else instead of a progress
    stream) - captures stdout and parses it instead of logging it line by
    line. Same UTF-8 fix as run_logged (see its comment) applies here too.

    Such actions may report progress as "RECO_PROGRESS <done> <total>" lines on
    stderr (stdout stays reserved for the result); those go to on_progress and
    are kept out of any error message.
    """
    process = popen_tracked(
        command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
        env={**os.environ, "PYTHONUNBUFFERED": "1", "PYTORCH_ENABLE_MPS_FALLBACK": "1", "PYTHONIOENCODING": "utf-8"},
    )
    stderr_lines: list[str] = []

    def read_stderr() -> None:
        assert process.stderr is not None
        for line in process.stderr:
            match = PROGRESS_LINE.match(line)
            if match:
                if on_progress:
                    on_progress(int(match.group(1)), int(match.group(2)))
            else:
                stderr_lines.append(line)

    reader = threading.Thread(target=read_stderr, daemon=True)
    reader.start()
    assert process.stdout is not None
    try:
        stdout = process.stdout.read()
        returncode = process.wait()
        reader.join()
    finally:
        untrack(process)
        if hasattr(process.stdout, "close"):
            process.stdout.close()
    if CANCEL_REQUESTED.is_set():
        raise OperationCancelled()
    user_error = next((line.removeprefix("RECO_USER_ERROR ").strip() for line in stdout.splitlines() if line.startswith("RECO_USER_ERROR ")), None)
    if returncode == 3 and user_error:
        LAST_USER_ERROR["message"] = user_error
        raise WorkerUserError(user_error)
    if returncode != 0:
        raise RuntimeError("".join(stderr_lines).strip() or stdout.strip() or localized(f"Lokaler ML-Worker wurde mit Code {returncode} beendet.", f"The local ML worker exited with code {returncode}.", f"El proceso local de ML terminó con el código {returncode}.", f"Le processus ML local s’est terminé avec le code {returncode}."))
    # RF-DETR/PyTorch can print their own notices to stdout while loading the
    # model, ahead of the worker's final JSON print - only that last non-empty
    # line is the result (same rule as decodeLastJSONLine in the Mac app).
    last_line = next((line for line in reversed(stdout.splitlines()) if line.strip()), "")
    return json.loads(last_line)
