"""Jobs around an AMD or Intel graphics card on Windows: install DirectML, set up AMD training with
ROCm, test the card, and write a diagnosis report when it fails.

Standard library only. Which card there is and what the user chose is in graphics_card. Must never
import local_worker, which runs as a script (__main__); local_worker calls connect() instead.
"""

from __future__ import annotations

import json
import os
import subprocess
import time
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import amd_training
import vlm
import worker_run
import yolo_training
from graphics_card import (
    _ACCELERATOR_CACHE,
    _TIER_CACHE,
    amd_choice,
    amd_offer,
    hardware_summary,
    rocm_folder,
    rocm_status,
    ROCM_TRAINING_ENV,
)
from worker_base import ml_venv, OperationCancelled, venv_python_path
from worker_run import app_version, cancelled_message, find_ml_worker, LAST_USER_ERROR, run_logged, system_python
from worker_state import STATE, localized


# Set by connect(): the job list and the ML setup live in local_worker.
submit_job: Callable | None = None
set_up_ml: Callable[[dict], None] | None = None


def connect(submit: Callable, setup: Callable[[dict], None]) -> None:
    """Called once by local_worker: how to queue a job, and how to run "Set up ML"."""
    global submit_job, set_up_ml
    submit_job, set_up_ml = submit, setup
    worker_run.gpu_fallback_handler = record_gpu_problem


def install_directml_runtime(venv_python: Path) -> None:
    """Swap onnxruntime for onnxruntime-directml (same module name, so only one may be installed).

    --force-reinstall: after an earlier setup both packages can share the files, and uninstalling
    one removes them for the other. Failure is not fatal - detection then simply stays on the CPU."""
    STATE.update(message=localized(
        "Richte ONNX Runtime mit DirectML ein (AMD- oder Intel-Grafikkarte) …",
        "Setting up ONNX Runtime with DirectML (AMD or Intel graphics) …",
        "Configurando ONNX Runtime con DirectML (gráfica AMD o Intel) …",
        "Configuration d’ONNX Runtime avec DirectML (carte graphique AMD ou Intel) …",
    ))
    try:
        run_logged([str(venv_python), "-m", "pip", "uninstall", "-y", "onnxruntime"])
        run_logged([str(venv_python), "-m", "pip", "install", "--force-reinstall", "--no-deps", "onnxruntime-directml"])
    except RuntimeError as error:
        STATE.append_log(localized(
            f"DirectML ließ sich nicht einrichten, die Erkennung läuft auf der CPU: {error}",
            f"DirectML could not be set up, detection runs on the CPU: {error}",
            f"No se pudo configurar DirectML, la detección se ejecuta en la CPU: {error}",
            f"DirectML n’a pas pu être configuré, la détection s’exécute sur le CPU : {error}",
        ))
        run_logged([str(venv_python), "-m", "pip", "install", "--force-reinstall", "--no-deps", "onnxruntime"])


def install_cuda_runtime(venv_python: Path) -> None:
    """With an NVIDIA card: swap onnxruntime for onnxruntime-gpu (same module name). Plain onnxruntime
    only has the CPU, so imported ONNX models labeled on the processor (a tester saw it on an RTX 5070 Ti).
    Same steps as install_directml_runtime; failure is not fatal."""
    STATE.update(message=localized(
        "Richte ONNX Runtime für die NVIDIA-Karte ein …",
        "Setting up ONNX Runtime for the NVIDIA card …",
        "Configurando ONNX Runtime para la tarjeta NVIDIA …",
        "Configuration d’ONNX Runtime pour la carte NVIDIA …",
    ))
    try:
        run_logged([str(venv_python), "-m", "pip", "uninstall", "-y", "onnxruntime"])
        run_logged([str(venv_python), "-m", "pip", "install", "--force-reinstall", "--no-deps", "onnxruntime-gpu"])
    except RuntimeError as error:
        STATE.append_log(localized(
            f"ONNX Runtime für NVIDIA ließ sich nicht einrichten, importierte Modelle laufen auf der CPU: {error}",
            f"ONNX Runtime for NVIDIA could not be set up, imported models run on the CPU: {error}",
            f"No se pudo configurar ONNX Runtime para NVIDIA, los modelos importados se ejecutan en la CPU: {error}",
            f"ONNX Runtime pour NVIDIA n’a pas pu être configuré, les modèles importés s’exécutent sur le CPU : {error}",
        ))
        run_logged([str(venv_python), "-m", "pip", "install", "--force-reinstall", "--no-deps", "onnxruntime"])


ONNXRUNTIME_DISTRIBUTIONS = ("onnxruntime", "onnxruntime-directml", "onnxruntime-gpu")


def onnxruntime_distributions(venv_python: Path) -> list[str] | None:
    probe = (
        "import importlib.metadata as m, json\n"
        "found = []\n"
        f"for name in {list(ONNXRUNTIME_DISTRIBUTIONS)!r}:\n"
        "    try:\n"
        "        m.version(name); found.append(name)\n"
        "    except m.PackageNotFoundError:\n"
        "        pass\n"
        "print(json.dumps(found))"
    )
    try:
        result = subprocess.run([str(venv_python), "-c", probe], capture_output=True, text=True, timeout=30, check=False)
        return json.loads(result.stdout.strip().splitlines()[-1]) if result.returncode == 0 and result.stdout.strip() else None
    except (OSError, subprocess.TimeoutExpired, ValueError, IndexError):
        return None


# --- AMD training with ROCm: setup (see amd_training.py) ---


def ensure_yolo_rocm(python: Path) -> bool:
    """YOLO in the AMD environment as well. False (and YOLO stays on the CPU) when that fails."""
    def check(code: str) -> bool:
        try:
            return subprocess.run([str(python), "-c", code], capture_output=True, timeout=300, env={**os.environ, **ROCM_TRAINING_ENV}).returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False

    if check(amd_training.YOLO_CHECK):
        return True
    STATE.update(message=localized(
        "Installiere YOLO auch für das Training auf der AMD-Karte …", "Installing YOLO for training on the AMD card as well …",
        "Instalando YOLO también para entrenar en la tarjeta AMD …", "Installation de YOLO aussi pour l’entraînement sur la carte AMD …",
    ))
    folder = rocm_folder()
    try:
        if folder is None:
            raise RuntimeError("no AMD training folder")
        constraints = folder / "constraints.txt"
        constraints.write_text(amd_training.CONSTRAINTS, encoding="utf-8")
        has_cv2 = check("import cv2")
        for command in amd_training.yolo_install_steps(python, yolo_training.ULTRALYTICS_VERSION, constraints, has_cv2):
            run_logged(command)
    except Exception as error:  # noqa: BLE001 - the batch still runs, with YOLO on the CPU
        STATE.append_log(str(error))
    if check(amd_training.YOLO_CHECK):
        return True
    STATE.append_log(localized(
        "YOLO ließ sich für die AMD-Karte nicht einrichten. YOLO trainiert deshalb auf der CPU, RF-DETR weiter auf der Karte.",
        "YOLO could not be set up for the AMD card, so YOLO trains on the CPU; RF-DETR still trains on the card.",
        "No se pudo configurar YOLO para la tarjeta AMD, así que YOLO se entrena en la CPU; RF-DETR sigue en la tarjeta.",
        "YOLO n’a pas pu être configuré pour la carte AMD : YOLO s’entraîne donc sur le CPU, RF-DETR toujours sur la carte.",
    ))
    return False


def rocm_setup_action(payload: dict) -> None:
    """Python 3.12 venv with AMD's ROCm PyTorch and RF-DETR, then a check on the card."""
    STATE.update(operation="rocm-setup", busy=True, error=None, log=[], progress=0.0, message=localized(
        "Richte AMD-Training ein …", "Setting up AMD training …", "Configurando el entrenamiento AMD …", "Configuration de l’entraînement AMD …"))
    try:
        folder = rocm_folder()
        if folder is None or rocm_status() is None:
            raise RuntimeError(localized(
                "Auf diesem Rechner wurde keine AMD-Karte gefunden, die mit ROCm trainieren kann (Radeon RX 7000/9000, Windows).",
                "No AMD card that can train with ROCm was found on this computer (Radeon RX 7000/9000, Windows).",
                "No se encontró en este equipo ninguna tarjeta AMD que pueda entrenar con ROCm (Radeon RX 7000/9000, Windows).",
                "Aucune carte AMD capable d’entraîner avec ROCm n’a été trouvée sur cet ordinateur (Radeon RX 7000/9000, Windows).",
            ))
        main_python = venv_python_path(ml_venv(STATE.project_root))
        if not main_python.is_file():
            raise RuntimeError(localized("Zuerst „ML einrichten“ anklicken.", "Click “Set up ML” first.", "Primero pulsa «Configurar ML».", "Cliquez d’abord sur « Configurer le ML »."))
        python = amd_training.find_python312()
        if not python:
            raise RuntimeError(localized(
                "AMD-Training braucht Python 3.12 (AMD liefert PyTorch für Windows nur dafür). Bitte von python.org „Python 3.12“ (Windows 64-bit) installieren, „py launcher“ angehakt lassen, dann erneut einrichten. Andere Python-Versionen bleiben unverändert.",
                "AMD training needs Python 3.12 (AMD ships PyTorch for Windows for that version only). Please install “Python 3.12” (Windows 64-bit) from python.org, keep “py launcher” ticked, then set up again. Other Python versions stay as they are.",
                "El entrenamiento AMD necesita Python 3.12 (AMD solo ofrece PyTorch para Windows en esa versión). Instala «Python 3.12» (Windows 64 bits) desde python.org, deja marcado «py launcher» y vuelve a configurar. Las demás versiones de Python no cambian.",
                "L’entraînement AMD nécessite Python 3.12 (AMD ne fournit PyTorch pour Windows que pour cette version). Installez « Python 3.12 » (Windows 64 bits) depuis python.org, laissez « py launcher » coché, puis relancez la configuration. Les autres versions de Python restent inchangées.",
            ))
        rfdetr_version = subprocess.run(
            [str(main_python), "-c", "import importlib.metadata as m; print(m.version('rfdetr'))"],
            capture_output=True, text=True, timeout=60, check=False,
        ).stdout.strip()
        if not amd_training.venv_python(folder).is_file():
            folder.mkdir(parents=True, exist_ok=True)
            run_logged([python, "-m", "venv", str(folder / "venv")])
        constraints = folder / "constraints.txt"
        constraints.write_text(amd_training.CONSTRAINTS, encoding="utf-8")
        steps = amd_training.install_steps(amd_training.venv_python(folder), rfdetr_version, constraints)
        for number, (name, command) in enumerate(steps):
            STATE.update(progress=number / (len(steps) + 1), message=localized(
                f"AMD-Training: installiere {name} (insgesamt etwa 4 GB) …", f"AMD training: installing {name} (about 4 GB in total) …",
                f"Entrenamiento AMD: instalando {name} (unos 4 GB en total) …", f"Entraînement AMD : installation de {name} (environ 4 Go au total) …",
            ))
            run_logged(command)
        STATE.update(progress=len(steps) / (len(steps) + 1), message=localized(
            "AMD-Training: prüfe die Karte …", "AMD training: checking the card …", "Entrenamiento AMD: comprobando la tarjeta …", "Entraînement AMD : vérification de la carte …"))
        check = subprocess.run([str(amd_training.venv_python(folder)), "-c", amd_training.VERIFY_SCRIPT], capture_output=True, text=True,
                               encoding="utf-8", errors="replace", timeout=600, check=False, env={**os.environ, **ROCM_TRAINING_ENV, "PYTHONIOENCODING": "utf-8"})
        try:
            result = json.loads(check.stdout.strip().splitlines()[-1])
        except (ValueError, IndexError):
            result = {"available": False, "error": (check.stderr or check.stdout)[-1500:]}
        state = {"verified": result, "enabled": True, "rfdetr": rfdetr_version or amd_training.FALLBACK_RFDETR,
                 "installedAt": datetime.now(timezone.utc).isoformat()}
        amd_training.write_state(folder, state)
        STATE.append_log(json.dumps(result, ensure_ascii=False))
        if not amd_training.verified(result):
            raise RuntimeError(localized(
                "AMD-Training ist installiert, aber die Karte hat die Prüfung nicht bestanden. Training läuft weiter auf der CPU. Details stehen im Protokoll.",
                "AMD training is installed, but the card failed the check. Training stays on the CPU. Details are in the log.",
                "El entrenamiento AMD está instalado, pero la tarjeta no superó la comprobación. El entrenamiento sigue en la CPU. Los detalles están en el registro.",
                "L’entraînement AMD est installé, mais la carte n’a pas réussi la vérification. L’entraînement reste sur le CPU. Les détails sont dans le journal.",
            ))
        _ACCELERATOR_CACHE.clear()
        device = result.get("device") or ""
        STATE.update(operation="ready", busy=False, progress=1.0, message=localized(
            f"AMD-Training eingerichtet: „Lokal trainieren“ nutzt jetzt {device}.", f"AMD training is set up: “Train locally” now uses {device}.",
            f"Entrenamiento AMD configurado: «Entrenar localmente» usa ahora {device}.", f"Entraînement AMD configuré : « Entraîner localement » utilise maintenant {device}.",
        ))
    except OperationCancelled:
        message = cancelled_message("rocm-setup")
        STATE.append_log(message)
        STATE.update(operation="cancelled", busy=False, progress=0.0, error=None, message=message)
    except Exception as error:  # noqa: BLE001
        STATE.append_log(str(error))
        STATE.update(operation="error", busy=False, error=str(error), message=localized(
            "AMD-Training konnte nicht eingerichtet werden.", "AMD training could not be set up.",
            "No se pudo configurar el entrenamiento AMD.", "L’entraînement AMD n’a pas pu être configuré."))


# --- Test and diagnosis report ---


def gpu_status() -> dict:
    problem = STATE.gpu_problem
    return {
        "offer": amd_offer(),
        "problem": {key: problem[key] for key in ("id", "reason", "operation", "at")} if problem else None,
        "diagnosis": STATE.gpu_diagnosis,
    }


GPU_JOB_KINDS = {"gpu-test", "gpu-diagnose"}


def record_job_failure(kind: str, error: str | None) -> None:
    """A job crashed outright (for example "exited with code 1") while the user had chosen to try
    the AMD/Intel graphics card. A hard crash never reaches the RECO_GPU_FALLBACK signal, so the
    diagnosis report is started from here instead."""
    if kind in GPU_JOB_KINDS or STATE.gpu_diagnosing or amd_choice() != "yes":
        return
    if kind in {"train", "train-batch", "rocm-setup"} and (rocm_status() or {}).get("enabled"):
        return  # ROCm training, not DirectML: the DirectML report would test the wrong thing
    if LAST_USER_ERROR["message"] and error and LAST_USER_ERROR["message"] in error:
        return  # a message for the user (for example "no flagged images"), not a crash
    record_gpu_problem(json.dumps({"reason": error or kind, "traceback": ""}), crashed=kind)


def record_gpu_problem(raw: str, crashed: str | None = None) -> None:
    """ml_worker fell back from the graphics card to the CPU. The first time per session (after a
    "yes"), a diagnosis report is queued right behind the running job."""
    try:
        data = json.loads(raw)
    except ValueError:
        data = {"reason": raw}
    if STATE.gpu_diagnosing:
        return  # the diagnosis reports its own failures
    with STATE.lock:
        problem = {
            "id": uuid.uuid4().hex[:12], "reason": str(data.get("reason") or "")[:500], "traceback": str(data.get("traceback") or ""),
            "operation": crashed or STATE.operation, "at": time.time(), "log": list(STATE.log[-150:]),
        }
        STATE.gpu_problem = problem
        start = amd_choice() == "yes" and not STATE.gpu_auto_diagnosed
        if start:
            STATE.gpu_auto_diagnosed = True
    if crashed:
        STATE.append_log(localized(
            "Der Job ist mit eingeschalteter Grafikkarte abgebrochen; ein Diagnosebericht wird erstellt.",
            "The job failed with the graphics card switched on; a diagnosis report is being created.",
            "La tarea falló con la gráfica activada; se está creando un informe de diagnóstico.",
            "La tâche a échoué avec la carte graphique activée ; un rapport de diagnostic est en cours.",
        ) if start else "")
    else:
        STATE.append_log(localized(
            f"Grafikkarte ausgefallen, weiter auf der CPU: {problem['reason']}",
            f"Graphics card failed, continuing on the CPU: {problem['reason']}",
            f"La gráfica falló, se continúa en la CPU: {problem['reason']}",
            f"La carte graphique a échoué, poursuite sur le CPU : {problem['reason']}",
        ))
    if start:
        submit_job("gpu-diagnose", gpu_diagnose_action, {"trigger": "problem"}, cancellable=True)


def diagnostics_dir() -> Path:
    import tempfile
    base = vlm.app_data_dir()
    if base is None:
        base = (STATE.project_root / ".runtime") if STATE.project_root is not None else Path(tempfile.gettempdir()) / "reco-trainer"
    folder = base / "diagnostics"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def run_gpu_diagnosis(trigger: str, extra: dict | None = None) -> dict:
    """Runs ml_worker gpu-diagnose (in the ML environment when there is one, so ONNX Runtime and
    RF-DETR can be tested) and keeps the summary for the status. A crash of the diagnosis itself
    (a graphics driver can take the process down) still produces a report from the log."""
    root = STATE.project_root
    venv_python = venv_python_path(ml_venv(root))
    executable = venv_python if venv_python.is_file() else system_python()
    folder = diagnostics_dir()
    with STATE.lock:
        problem = dict(STATE.gpu_problem) if STATE.gpu_problem else None
        log = list(STATE.log[-150:])
    context = {
        "trigger": trigger, "log": log, "choice": amd_choice(), "offer": amd_offer(),
        "accelerator": hardware_summary().get("accelerator"), "mlEnvironment": str(venv_python), "mlEnvironmentExists": venv_python.is_file(),
        **(extra or {}),
    }
    if problem:
        context["problem"] = {key: problem.get(key) for key in ("reason", "operation", "at", "traceback")}
        context["problemLog"] = problem.get("log") or []
    context_file = folder / f"context-{uuid.uuid4().hex[:8]}.json"
    context_file.write_text(json.dumps(context, ensure_ascii=False, default=str), encoding="utf-8")
    STATE.update(message=localized("Prüfe die Grafikkarte …", "Checking the graphics card …", "Comprobando la gráfica …", "Vérification de la carte graphique …"))
    command = [str(executable), str(find_ml_worker()), "gpu-diagnose", "--out", str(folder), "--context", str(context_file), "--app-version", app_version(), "--language", STATE.language]
    if root is not None:
        command += ["--project", str(root)]
    STATE.gpu_diagnosing = True
    try:
        summary = run_logged(command)
        if not summary:
            raise RuntimeError("the diagnosis returned no result")
    except OperationCancelled:
        raise
    except Exception as error:  # noqa: BLE001 - the report is most needed exactly when this fails
        identifier = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        path = folder / f"gpu-diagnosis-{identifier}.txt"
        with STATE.lock:
            lines = list(STATE.log[-250:])
        path.write_text("\n".join([
            "Reco Trainer - GPU diagnosis (AMD/Intel: DirectML + Vulkan)",
            f"The diagnosis process itself failed: {error}",
            "The last 'GPU diagnosis: ...' line below names the check that was running.", "",
            "== Context ==", json.dumps({key: value for key, value in context.items() if key not in {"log", "problemLog"}}, indent=2, ensure_ascii=False, default=str), "",
            "== Diagnosis log ==", *lines, "", "== Log before the diagnosis ==", *[str(line) for line in context.get("problemLog") or log],
        ]) + "\n", encoding="utf-8")
        summary = {"id": identifier, "ok": False, "reportPath": str(path), "trigger": trigger, "steps": [
            {"key": "process", "title": "Diagnosis process", "status": "failed", "summary": "", "error": str(error)},
        ]}
    finally:
        STATE.gpu_diagnosing = False
        context_file.unlink(missing_ok=True)
    STATE.update(gpu_diagnosis=summary)
    return summary


def gpu_test_action(payload: dict) -> None:
    """After "yes, try the AMD card": set up ML if needed (installs onnxruntime-directml), make sure
    exactly onnxruntime-directml is installed, then run the diagnosis. Its result opens the report
    popup in the app."""
    STATE.update(operation="gpu-test", busy=True, error=None, log=[], progress=0.0, message=localized(
        "Teste die Grafikkarte …", "Testing the graphics card …", "Probando la gráfica …", "Test de la carte graphique …"))
    try:
        root = STATE.project_root
        venv_python = venv_python_path(ml_venv(root))
        if root is not None and (root / "project.json").is_file() and not venv_python.is_file():
            set_up_ml(payload)  # wants_directml() is true now that the answer is "yes"
            venv_python = venv_python_path(ml_venv(root))
            STATE.update(operation="gpu-test", busy=True, error=None)
        elif venv_python.is_file() and os.name == "nt" and onnxruntime_distributions(venv_python) != ["onnxruntime-directml"]:
            install_directml_runtime(venv_python)
        setup_log = list(STATE.log[-250:])
        summary = run_gpu_diagnosis(str(payload.get("trigger") or "test"), {"setupLog": setup_log})
    except OperationCancelled:
        raise
    except Exception as error:  # noqa: BLE001
        STATE.append_log(str(error))
        summary = run_gpu_diagnosis("test", {"setupLog": list(STATE.log[-250:]), "setupError": str(error)})
    _ACCELERATOR_CACHE.clear()
    _TIER_CACHE.clear()
    STATE.update(operation="ready", busy=False, progress=1.0, message=localized(
        "Grafikkarte getestet: funktioniert." if summary.get("ok") else "Grafikkarte getestet: Probleme gefunden, Bericht ist bereit.",
        "Graphics card tested: it works." if summary.get("ok") else "Graphics card tested: problems found, the report is ready.",
        "Gráfica probada: funciona." if summary.get("ok") else "Gráfica probada: se encontraron problemas, el informe está listo.",
        "Carte graphique testée : elle fonctionne." if summary.get("ok") else "Carte graphique testée : problèmes détectés, le rapport est prêt.",
    ))


def gpu_diagnose_action(payload: dict) -> None:
    STATE.update(operation="gpu-diagnose", busy=True, error=None, progress=0.0)
    run_gpu_diagnosis(str(payload.get("trigger") or "manual"))
    STATE.update(operation="ready", busy=False, progress=1.0, message=localized(
        "Diagnosebericht der Grafikkarte ist bereit.", "The graphics card report is ready.",
        "El informe de la gráfica está listo.", "Le rapport de la carte graphique est prêt."))


def gpu_report_text() -> dict:
    """The text of the last report - only that file, never a path from the request."""
    summary = STATE.gpu_diagnosis or {}
    path = Path(str(summary.get("reportPath") or ""))
    if not summary or path.parent.resolve() != diagnostics_dir().resolve() or not path.is_file():
        raise RuntimeError(localized("Kein Diagnosebericht vorhanden.", "No diagnosis report available.", "No hay ningún informe de diagnóstico.", "Aucun rapport de diagnostic disponible."))
    return {"id": summary.get("id"), "path": str(path), "text": path.read_text(encoding="utf-8", errors="replace")}
