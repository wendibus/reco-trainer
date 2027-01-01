#!/usr/bin/env python3
"""Loopback-only bridge between the Reco web UI and the local Mac ML worker.

The service binds exclusively to 127.0.0.1. It has no upload endpoint and no
outbound networking code. A folder can only be selected through the native
macOS folder dialog (or RECO_TEST_FOLDER during automated tests).
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import math
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from collections.abc import Callable
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

import amd_training  # standard library only: RF-DETR training on AMD cards with ROCm (Windows)
import dataset_split  # standard library only: which images train, validate and test
import field_geometry  # standard library only: field outline per video
import model_hub  # standard library only at module level
import teachers  # standard library only at module level: hardware tiers
import vlm  # standard library only: the app-managed VLM (llama-server + Qwen3.5)
import yolo_training  # standard library only at import; installs Ultralytics on request
from gpu_jobs import (  # standard library only: AMD setup, card test, diagnosis report
    connect as connect_gpu_jobs,
    ensure_yolo_rocm,
    gpu_diagnose_action,
    gpu_report_text,
    gpu_status,
    gpu_test_action,
    install_cuda_runtime,
    install_directml_runtime,
    record_job_failure,
    rocm_setup_action,
)
from graphics_card import (  # standard library only: which card, AMD choice, ROCm state
    _ACCELERATOR_CACHE,
    detect_nvidia_gpu_name,
    detected_tier,
    hardware_summary,
    remember_rocm_problem,
    rocm_folder,
    rocm_status,
    rocm_training_env,
    rocm_training_executable,
    save_amd_choice,
    set_rocm_enabled,
    wants_directml,
)
from clear_view import (  # standard library only: the field without players, finding its outline
    clear_view_for_frame,
    detect_field_for_frame,
)
from share_export import share_answer, share_info, share_picture, share_prepare_job  # standard library only
from hard_cases import (  # standard library only: pictures the model has trouble with
    add_hard_case_video,
    adopt_hard_cases_job,
    answer_hard_case,
    find_hard_cases_job,
    hard_cases_info,
    image_path as hard_case_image,
)
from reco_watch import (  # standard library only: ball tracking by the rules of the Reco app
    keep_choice,
    picture_path as reco_view_picture,
    preview as reco_view_preview,
    reco_view_info,
    reco_view_job,
)
from ml_labeling import (  # standard library only: labeling with SAM 3, the own model and Qwen
    ML_LABELING,
    ml_labeling_extractors,
    ml_labeling_info,
    ml_labeling_job,
    ML_LABELING_MAX_VIDEOS,
    add_videos_job,
    check_same_video,
    find_video_source,
    more_images_job,
    same_recording,
    video_key,
    ml_labeling_preview,
    sam3_license_accepted,
)
from project_store import (  # standard library only: project.json, classes, model library
    DEFAULT_FRAMES_PER_VIDEO,
    load_project,
    model_library_snapshot,
    new_project_folder,
    project_key,
    project_root_for,
    projects_home,
    recent_folders,
    recent_projects,
    remember_project,
    remove_video,
    restore_video,
    SPORT_CATEGORIES,
    start_empty_project,
    tier_argument,
    trained_classes,
)
from torch_setup import (  # standard library only: checks and repairs PyTorch
    ensure_cuda_torch,
    ensure_torch_importable,
)
from video_files import (  # standard library only: finding videos, extracting images
    discover_videos,
    extract_frames_for_video,
    media_info,
    native_frame_extractor,
    VIDEO_EXTENSIONS,
)
from worker_base import (  # standard library only: files, processes, environments
    atomic_json,
    backup_project,
    CANCEL_REQUESTED,
    MIN_PYTHON,
    ml_venv,
    OperationCancelled,
    python_version_of,
    raise_if_cancelled,
    shared_ml_env_dir,
    terminate_active_processes,
    utc_now,
    venv_python_path,
)
from worker_run import (  # standard library only: running ml_worker, pip and the labelers
    app_version,
    cancelled_message,
    find_ml_worker,
    LAST_USER_ERROR,
    run_json,
    run_logged,
    system_python,
    WorkerUserError,
)
from worker_state import STATE, LocalState, localized, notify_change, wait_for_change  # noqa: F401 - LocalState for the tests


HOST = os.environ.get("RECO_BIND_HOST", "127.0.0.1")
DEFAULT_PORT = 8766
BASE_DIR = Path(__file__).resolve().parent
# The interface is served by this worker itself (same origin, see serve_static);
# 8765 stays allowed for the Vite dev server (npm run dev).
ALLOWED_ORIGINS = {"http://localhost:8765", "http://127.0.0.1:8765"}
UI_DIR = Path(os.environ.get("RECO_UI_DIR") or (BASE_DIR / "ui")).resolve()
MODEL_REGISTRY = Path(os.environ.get("RECO_MODEL_REGISTRY") or (BASE_DIR / "model_registry.json"))
STATIC_TYPES = {
    ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8", ".mjs": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8", ".json": "application/json; charset=utf-8", ".svg": "image/svg+xml",
    ".png": "image/png", ".jpg": "image/jpeg", ".ico": "image/x-icon", ".woff2": "font/woff2", ".mp4": "video/mp4",
    ".txt": "text/plain; charset=utf-8", ".map": "application/json",
}
configured_origin = os.environ.get("RECO_ALLOWED_ORIGIN")
if configured_origin and re.fullmatch(r"http://(?:localhost|127\.0\.0\.1):\d{2,5}", configured_origin):
    ALLOWED_ORIGINS.add(configured_origin)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}  # same as ml_worker.IMPORT_IMAGE_SUFFIXES
MIN_FRAMES_PER_VIDEO = 4
MAX_FRAMES_PER_VIDEO = 5000
def log_text() -> str:
    """The whole log of this session with what is needed to understand it, ready to paste into a
    message: the home folder (and with it the user name) and the project folder are replaced."""
    with STATE.lock:
        lines, root, error = list(STATE.log), STATE.project_root, STATE.error
    header = [f"Reco Trainer {app_version()}", f"{platform.system()} {platform.release()} {platform.machine()} · Python {platform.python_version()}",
              time.strftime("%Y-%m-%d %H:%M:%S")]
    site = sorted(ml_venv(root).glob("lib/python*/site-packages")) + [ml_venv(root) / "Lib" / "site-packages"]
    wanted = ("rfdetr", "torch", "ultralytics", "transformers")
    versions = [info.name.removesuffix(".dist-info") for folder in site if folder.is_dir() for info in sorted(folder.glob("*.dist-info")) if info.name.split("-")[0].lower() in wanted]
    if versions:
        header.append("ML: " + ", ".join(versions))
    if error:
        header.append(f"Error: {error}")
    text = re.sub(r"\x1b\[[0-9;]*m", "", "\n".join([*header, "", *lines]) + "\n")  # without colour codes
    places = [(root.parent if root else None, "<project>"), (BASE_DIR, "<app>"), (Path.home(), "~")]
    for place, name in places:
        if place is not None and len(str(place)) > 3:
            for spelling in {str(place), place.as_posix(), str(place).replace("\\", "\\\\")}:
                text = text.replace(spelling, name)
    return text


def model_registry_snapshot(root: Path | None) -> list[dict]:
    """Registry models with their license (shown in the UI) and whether they are downloaded."""
    try:
        models = json.loads(MODEL_REGISTRY.read_text(encoding="utf-8"))["models"]
    except (OSError, ValueError, KeyError):
        return []
    result = []
    for entry in models:
        installed = None
        if entry.get("file") and root is not None:
            installed = (root / ".runtime" / "models" / Path(entry["file"]).name).is_file()
        elif entry.get("huggingFace") and root is not None:
            installed = (root / ".runtime" / "models" / "hf" / str(entry["id"]) / ".reco-complete").is_file()
        elif entry.get("shared") and not entry.get("installInto"):
            shared = vlm.shared_models_dir()
            folder = (shared if shared is not None else (root / ".runtime" / "models" if root else None))
            installed = bool(folder and (folder / str(entry["id"]) / f".reco-complete-{entry['id']}").is_file())
        result.append({key: entry.get(key) for key in ("id", "name", "purpose", "license", "licenseUrl", "source", "bytes", "managedBy")} | {"installed": installed})
    return result


def project_snapshot() -> dict:
    """Status of the open project and the running operation, without the job list."""
    with STATE.lock:
        frames = (STATE.project or {}).get("frames", [])
        training_frames = [frame for frame in frames if frame.get("reviewStatus") != "candidate" and not frame.get("heldOut")]
        candidates = [frame for frame in frames if frame.get("reviewStatus") == "candidate"]
        annotations = [annotation for frame in training_frames for annotation in frame.get("annotations", [])]
        classes = sorted({str(annotation.get("category")) for annotation in annotations})
        return {
            "connected": True,
            "platform": platform.system(),
            "selectedFolder": str(STATE.selected_folder) if STATE.selected_folder else None,
            "folderName": STATE.selected_folder.name if STATE.selected_folder else None,
            "folderEmpty": STATE.folder_empty,
            "projectRoot": str(STATE.project_root) if STATE.project_root else None,
            "operation": STATE.operation,
            "progress": STATE.progress,
            "message": STATE.message,
            "busy": STATE.busy,
            "error": STATE.error,
            "sport": (STATE.project or {}).get("sport"),
            "framesPerVideo": (STATE.project or {}).get("framesPerVideo", DEFAULT_FRAMES_PER_VIDEO),
            # per video since 0.29; "fieldGeometry" only for a project without videos yet
            "fieldGeometries": field_geometry.geometries(STATE.project),
            "fieldGeometry": (STATE.project or {}).get("fieldGeometry"),
            "stats": {
                "frameCount": len(training_frames),
                "candidateCount": len(candidates),
                "annotatedFrames": sum(bool(frame.get("annotations")) for frame in training_frames),
                "unconfirmedEmpty": sum(1 for frame in training_frames if not frame.get("annotations") and frame.get("reviewStatus") != "reviewed" and not frame.get("emptyConfirmed")),
                "annotationCount": len(annotations),
                "automaticCount": sum(annotation.get("source") == "auto" for annotation in annotations),
                "classes": classes,
            },
            "hardware": hardware_summary(),
            "gpu": gpu_status(),
            "rocm": rocm_status(),
            "lastTraining": (STATE.project or {}).get("lastTraining"),
            "trainingHistory": (STATE.project or {}).get("trainingHistory", []),
            "modelLibrary": model_library_snapshot(STATE.project_root),
            "modelRegistry": model_registry_snapshot(STATE.project_root),
            "hardwareTier": {"detected": detected_tier(), "plans": teachers.TIER_PLANS},
            "mlReady": bool(STATE.project_root and venv_python_path(ml_venv(STATE.project_root)).is_file()),
            "benchmark": benchmark_snapshot(STATE.project_root),
            "frames": frames,
            "videoRoles": (STATE.project or {}).get("videoRoles") or {},
            # The split the next training uses, so the image list can show each image's role.
            "splits": dataset_split.preview(frames, STATE.language, (STATE.project.get("lastTraining") or {}).get("completedAt"), STATE.project.get("videoRoles")) if STATE.project and ((STATE.project.get("augmentation") or {}).get("mode") not in {"mixed", "real-only"}) else None,
            "log": "\n".join(STATE.log[-80:]),
            # only for the project it was made in: its images live in that project's folder
            "simulation": STATE.simulation if (STATE.simulation or {}).get("root", str(STATE.project_root)) == str(STATE.project_root) else None,
            "simulationB": STATE.simulation_b if (STATE.simulation_b or {}).get("root", str(STATE.project_root)) == str(STATE.project_root) else None,
            "detail": STATE.detail,
            "stage": STATE.stage,
        }


def status_snapshot() -> dict:
    """What /api/status answers: the project status plus the jobs."""
    data = project_snapshot()
    jobs = JOBS.snapshot()
    data["jobs"] = jobs
    data["hubUploadReady"] = bool(model_hub.HUB_CLIENT_ID)
    current = jobs["current"]
    data["cancellable"] = bool(current and current["cancellable"] and current["status"] == "running")
    return data


def output_snapshot(directories: list[Path]) -> dict[Path, float]:
    """mtimes of the top-level entries of a job's output folders, taken when it starts."""
    entries: dict[Path, float] = {}
    for directory in directories:
        if directory.is_dir():
            for entry in directory.iterdir():
                try:
                    entries[entry] = entry.stat().st_mtime
                except OSError:
                    pass
    return entries


def remove_job_outputs(directories: list[Path], before: dict[Path, float]) -> None:
    """After a cancel: delete what the job created or rewrote, so no half-written export remains."""
    for directory in directories:
        if not directory.is_dir():
            continue
        for entry in directory.iterdir():
            try:
                previous = before.get(entry)
                if previous is not None and entry.stat().st_mtime <= previous:
                    continue
                if entry.is_dir() and not entry.is_symlink():
                    shutil.rmtree(entry, ignore_errors=True)
                else:
                    entry.unlink(missing_ok=True)
            except OSError:
                pass


class JobManager:
    """One job runs at a time; further jobs wait in a queue (two GPU jobs would only
    push each other out of memory). Each job is a function that reports through STATE
    (progress, message, detail, stage) and ends by setting STATE.operation to
    "ready", "error" or "cancelled" - the job's final status is derived from that."""

    def __init__(self) -> None:
        self.lock = threading.RLock()
        self.current: dict | None = None
        self.queue: list[tuple[dict, Callable, tuple, dict]] = []
        self.finished: list[dict] = []

    def submit(self, kind: str, target: Callable, *args, cancellable: bool = True, **kwargs) -> dict:
        job = {
            "id": uuid.uuid4().hex[:12], "type": kind, "status": "queued", "cancellable": cancellable,
            "createdAt": time.time(), "startedAt": None, "finishedAt": None, "error": None, "result": None,
        }
        with self.lock:
            self.queue.append((job, target, args, kwargs))
        notify_change()
        self._start_next()
        return dict(job)

    def _start_next(self) -> None:
        with self.lock:
            if self.current is not None or not self.queue:
                return
            job, target, args, kwargs = self.queue.pop(0)
            job.update(status="running", startedAt=time.time())
            self.current = job
        STATE.append_log(f"=== {time.strftime('%H:%M:%S')} {job['type']} ===")
        CANCEL_REQUESTED.clear()
        LAST_USER_ERROR["message"] = None
        STATE.update(busy=True, error=None, stage=None, detail=None, progress=0.0, result=None)
        threading.Thread(target=self._run, args=(job, target, args, kwargs), daemon=True).start()

    def _run(self, job: dict, target: Callable, args: tuple, kwargs: dict) -> None:
        try:
            target(*args, **kwargs)
        except OperationCancelled:
            STATE.update(operation="cancelled", busy=False)
        except Exception as error:  # a job function should handle its own errors; this is the safety net
            STATE.append_log(str(error))
            STATE.update(operation="error", busy=False, error=str(error))
        finally:
            with STATE.lock:
                operation, error, message, result = STATE.operation, STATE.error, STATE.message, getattr(STATE, "result", None)
            status = "cancelled" if operation == "cancelled" else "failed" if operation == "error" else "done"
            with self.lock:
                job.update(status=status, finishedAt=time.time(), error=error if status == "failed" else None, message=message, result=result)
                self.current = None
                self.finished.insert(0, job)
                del self.finished[10:]
            STATE.append_log(f"=== {time.strftime('%H:%M:%S')} {job['type']}: {status} ===")
            CANCEL_REQUESTED.clear()
            STATE.update(busy=False, stage=None, detail=None)
            if status == "failed":
                record_job_failure(str(job.get("type") or ""), error)
            self._start_next()

    def has_pending(self) -> bool:
        with self.lock:
            return self.current is not None or bool(self.queue)

    def cancel(self, job_id: str | None = None) -> dict:
        with self.lock:
            for index, (queued, *_rest) in enumerate(self.queue):
                if queued["id"] == job_id:
                    del self.queue[index]
                    queued.update(status="cancelled", finishedAt=time.time())
                    self.finished.insert(0, queued)
                    notify_change()
                    return dict(queued)
            current = self.current
            if current is None or (job_id is not None and current["id"] != job_id):
                raise RuntimeError(localized("Dieser Vorgang läuft nicht mehr.", "This operation is no longer running.", "Esta operación ya no está en curso.", "Cette opération n’est plus en cours."))
            if not current["cancellable"]:
                raise RuntimeError(localized("Dieser Vorgang lässt sich nicht abbrechen.", "This operation cannot be cancelled.", "Esta operación no se puede cancelar.", "Cette opération ne peut pas être annulée."))
            current["status"] = "cancelling"
        CANCEL_REQUESTED.set()
        STATE.update(message=localized("Wird abgebrochen …", "Cancelling …", "Cancelando …", "Annulation …"))
        threading.Thread(target=terminate_active_processes, daemon=True).start()
        return dict(current)

    def snapshot(self) -> dict:
        with self.lock:
            current = dict(self.current) if self.current else None
            queue = [dict(job) for job, *_rest in self.queue]
            recent = [dict(job) for job in self.finished[:5]]
        if current:
            with STATE.lock:
                progress = float(STATE.progress or 0.0)
                current.update(message=STATE.message, detail=STATE.detail, stage=STATE.stage, operation=STATE.operation)
            # 0 means "no measurable progress yet" (pip, model loading): the dialog shows an indeterminate bar.
            current["progress"] = progress if progress > 0 else None
            elapsed = time.time() - (current["startedAt"] or time.time())
            current["elapsedSeconds"] = elapsed
            current["etaSeconds"] = elapsed * (1 - progress) / progress if 0.03 < progress < 1 else None
        return {"current": current, "queue": queue, "recent": recent}


JOBS = JobManager()
# Finish in a moment; not worth a Cancel button.
QUICK_ACTIONS = {"activate-model", "rename-model", "delete-model"}


def benchmark_snapshot(root: Path | None) -> dict:
    if root is None:
        return {"groundTruth": None, "latest": None}
    benchmark_root = root / "benchmarks"
    ground_truth = None
    latest = None
    try:
        document = json.loads((benchmark_root / "ground-truth.json").read_text(encoding="utf-8"))
        ground_truth = {
            "createdAt": document.get("createdAt"),
            "datasetID": document.get("datasetID"),
            "sport": document.get("sport"),
            "frameCount": len(document.get("frames", [])),
            "annotationCount": sum(len(frame.get("annotations", [])) for frame in document.get("frames", [])),
            "classes": sorted({annotation.get("category") for frame in document.get("frames", []) for annotation in frame.get("annotations", []) if annotation.get("category")}),
        }
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        pass
    try:
        latest = json.loads((benchmark_root / "latest.json").read_text(encoding="utf-8"))
        if isinstance(latest, dict):
            latest["matchesGroundTruth"] = bool(ground_truth and latest.get("datasetID") == ground_truth.get("datasetID"))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        latest = None
    return {"groundTruth": ground_truth, "latest": latest}


def freeze_ground_truth() -> dict:
    root = STATE.project_root
    project = STATE.project
    if root is None or project is None:
        raise RuntimeError(localized("Kein lokales Projekt geöffnet.", "No local project is open.", "No hay ningún proyecto local abierto.", "Aucun projet local n’est ouvert."))
    frames = [frame for frame in project.get("frames", []) if frame.get("reviewStatus") != "candidate" and frame.get("heldOut")]
    if not frames:
        raise RuntimeError(localized(
            "Das Projekt enthält keine unabhängigen Testbilder. Zuerst unter „Unabhängiger Modelltest“ einen Videoordner prüfen, der nicht zum Training verwendet wurde.",
            "The project contains no independent test images yet. First review a video folder that was never used for training under “Independent model test”.",
            "El proyecto todavía no tiene imágenes de prueba independientes. Primero revisa una carpeta de vídeos nunca usada para entrenar en “Prueba de modelo independiente”.",
            "Le projet ne contient pas encore d’images de test indépendantes. Vérifiez d’abord un dossier vidéo jamais utilisé pour l’entraînement sous « Test de modèle indépendant ».",
        ))
    pending = sum(annotation.get("source") == "auto" for frame in frames for annotation in frame.get("annotations", []))
    if pending:
        raise RuntimeError(localized(
            "Vor dem Modelltest alle automatischen Vorschläge übernehmen, korrigieren oder verwerfen.",
            "Accept, correct, or reject every automatic suggestion before the model test.",
            "Antes de la prueba del modelo, acepta, corrige o rechaza cada sugerencia automática.",
            "Avant le test du modèle, acceptez, corrigez ou rejetez chaque suggestion automatique.",
        ))
    allowed = set(SPORT_CATEGORIES.get(project.get("sport"), []))
    reference_frames = []
    for frame in frames:
        annotations = []
        for annotation in frame.get("annotations", []):
            category = str(annotation.get("category", ""))
            if category not in allowed:
                continue
            annotations.append({
                "category": category,
                "x": max(0.0, float(annotation.get("x", 0))),
                "y": max(0.0, float(annotation.get("y", 0))),
                "width": max(1.0, float(annotation.get("width", 1))),
                "height": max(1.0, float(annotation.get("height", 1))),
            })
        reference_frames.append({
            "id": str(frame.get("id")),
            "relativePath": str(frame.get("relativePath")),
            "width": int(frame.get("width", 0)),
            "height": int(frame.get("height", 0)),
            "annotations": annotations,
        })
    annotation_count = sum(len(frame["annotations"]) for frame in reference_frames)
    if annotation_count == 0:
        raise RuntimeError(localized(
            "Mindestens eine richtige Box muss vor dem Modelltest festgelegt sein.", "At least one correct box must be set before the model test.",
            "Debe haber al menos un cuadro correcto antes de la prueba del modelo.", "Au moins une boîte correcte doit être définie avant le test du modèle.",
        ))
    canonical = json.dumps({"sport": project.get("sport"), "frames": reference_frames}, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    reference = {
        "schemaVersion": 1,
        "createdAt": utc_now(),
        "sport": project.get("sport"),
        "datasetID": hashlib.sha256(canonical.encode("utf-8")).hexdigest(),
        "frames": reference_frames,
        "reviewStatement": "Every frame was explicitly frozen as ground truth; frames without boxes are intentional negatives.",
    }
    atomic_json(root / "benchmarks" / "ground-truth.json", reference)
    STATE.update(message=localized(
        f"Referenz mit {len(reference_frames)} Bildern und {annotation_count} Boxen festgelegt.", f"Reference frozen with {len(reference_frames)} images and {annotation_count} boxes.",
        f"Referencia fijada con {len(reference_frames)} imágenes y {annotation_count} cuadros.", f"Référence figée avec {len(reference_frames)} images et {annotation_count} boîtes.",
    ))
    return benchmark_snapshot(root)


WINDOWS_FOLDER_PICKER_SCRIPT = r"""# Modern Windows folder picker (IFileOpenDialog, FOS_PICKFOLDERS): address bar, search, quick access, file list.
# Title comes from $env:RECO_DIALOG_TITLE. Prints the chosen folder, prints nothing when cancelled.
Add-Type -AssemblyName System.Windows.Forms
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class RecoFolderPicker {
  [ComImport, Guid("DC1C5A9C-E88A-4DDE-A5A1-60F82A20AEF7")] class FileOpenDialogRcw {}
  [ComImport, Guid("43826d1e-e718-42ee-bc55-a1e261c37bfe"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
  interface IShellItem {
    void BindToHandler(IntPtr pbc, ref Guid bhid, ref Guid riid, out IntPtr ppv);
    void GetParent(out IShellItem parent);
    void GetDisplayName(uint sigdn, [MarshalAs(UnmanagedType.LPWStr)] out string name);
    void GetAttributes(uint mask, out uint attrs);
    void Compare(IShellItem other, uint hint, out int order);
  }
  [ComImport, Guid("42f85136-db7e-439c-85f1-e4075d135fc8"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
  interface IFileDialog {
    [PreserveSig] int Show(IntPtr parent);
    void SetFileTypes(uint count, IntPtr types);
    void SetFileTypeIndex(uint index);
    void GetFileTypeIndex(out uint index);
    void Advise(IntPtr events, out uint cookie);
    void Unadvise(uint cookie);
    void SetOptions(uint options);
    void GetOptions(out uint options);
    void SetDefaultFolder(IShellItem item);
    void SetFolder(IShellItem item);
    void GetFolder(out IShellItem item);
    void GetCurrentSelection(out IShellItem item);
    void SetFileName([MarshalAs(UnmanagedType.LPWStr)] string name);
    void GetFileName([MarshalAs(UnmanagedType.LPWStr)] out string name);
    void SetTitle([MarshalAs(UnmanagedType.LPWStr)] string title);
    void SetOkButtonLabel([MarshalAs(UnmanagedType.LPWStr)] string text);
    void SetFileNameLabel([MarshalAs(UnmanagedType.LPWStr)] string text);
    void GetResult(out IShellItem item);
    void AddPlace(IShellItem item, int placement);
    void SetDefaultExtension([MarshalAs(UnmanagedType.LPWStr)] string ext);
    void Close(int hr);
    void SetClientGuid(ref Guid guid);
    void ClearClientData();
    void SetFilter(IntPtr filter);
  }
  public static string Pick(IntPtr owner, string title) {
    IFileDialog dialog = (IFileDialog)new FileOpenDialogRcw();
    uint options; dialog.GetOptions(out options);
    dialog.SetOptions(options | 0x20 | 0x40);   // FOS_PICKFOLDERS | FOS_FORCEFILESYSTEM
    if (!string.IsNullOrEmpty(title)) dialog.SetTitle(title);
    if (dialog.Show(owner) != 0) return null;    // cancelled
    IShellItem item; dialog.GetResult(out item);
    string path; item.GetDisplayName(0x80058000, out path);   // SIGDN_FILESYSPATH
    return path;
  }
}
'@
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class RecoFront {
  [DllImport("user32.dll")] public static extern void keybd_event(byte vk, byte scan, uint flags, UIntPtr extra);
  [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr hwnd);
  [DllImport("user32.dll", CharSet = CharSet.Unicode)] public static extern IntPtr FindWindow(string cls, string title);
  [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
  public static void Raise(IntPtr hwnd) {
    keybd_event(0x12, 0, 0, UIntPtr.Zero); keybd_event(0x12, 0, 2, UIntPtr.Zero);   // a tap on Alt lets this process take the foreground
    SetForegroundWindow(hwnd);
  }
}
'@
# A tap on Alt first: without it Windows often leaves the new dialog behind the browser.
[RecoFront]::Raise([IntPtr]::Zero)
# While the dialog is open, check a few times that it really is in front and raise it if not.
$title = $env:RECO_DIALOG_TITLE
$ticks = 0
$timer = New-Object System.Windows.Forms.Timer
$timer.Interval = 200
$timer.Add_Tick({
  $script:ticks++
  $h = [RecoFront]::FindWindow($null, $title)
  if ($h -ne [IntPtr]::Zero -and [RecoFront]::GetForegroundWindow() -ne $h) { [RecoFront]::Raise($h) }
  if ($script:ticks -ge 15) { $timer.Stop() }
})
$timer.Start()
$path = [RecoFolderPicker]::Pick([IntPtr]::Zero, $title)
$timer.Stop()
if ($path) { [Console]::OutputEncoding = [System.Text.Encoding]::UTF8; $path }"""


def choose_video_folder(*, expansion: bool = False, labels: bool = False, ml_labeling: bool = False, project_place: bool = False) -> Path:
    """Native folder picker. labels=True picks a folder of images with YOLO-txt
    or COCO labels for "Import labels" instead of a video folder."""
    if project_place:
        configured_folder = os.environ.get("RECO_PROJECT_PLACE")
    elif labels:
        configured_folder = os.environ.get("RECO_LABEL_FOLDER")
    elif expansion:
        configured_folder = os.environ.get("RECO_EXPANSION_FOLDER") or os.environ.get("RECO_TEST_EXPANSION_FOLDER")
    elif ml_labeling:
        configured_folder = os.environ.get("RECO_ML_LABELING_FOLDER")
    else:
        configured_folder = os.environ.get("RECO_VIDEO_FOLDER") or os.environ.get("RECO_TEST_FOLDER")
    dialog_title = "Select the folder with the video for ML labeling" if ml_labeling else "Select folder with images and YOLO or COCO labels" if labels else "Select folder with new sports videos" if expansion else "Select working folder"
    prompt = localized(
        "Ordner mit Bildern und YOLO- oder COCO-Labels auswählen",
        "Select a folder with images and YOLO or COCO labels",
        "Selecciona una carpeta con imágenes y etiquetas YOLO o COCO",
        "Sélectionnez un dossier avec des images et des annotations YOLO ou COCO",
    ) if labels else localized(
        "Ordner mit dem Video für das ML-Labeling auswählen",
        "Select the folder with the video for ML labeling",
        "Selecciona la carpeta con el vídeo para el etiquetado ML",
        "Sélectionnez le dossier contenant la vidéo pour l’annotation ML",
    ) if ml_labeling else localized(
        "Ordner mit neuen, noch nicht verwendeten Sportvideos auswählen" if expansion else "Arbeitsordner mit Videos, Bildern oder Datensätzen auswählen",
        "Select a folder with new, not yet used sports videos" if expansion else "Select a working folder with videos, images or datasets",
        "Selecciona una carpeta con vídeos deportivos nuevos aún no usados" if expansion else "Selecciona una carpeta con vídeos deportivos",
        "Sélectionnez un dossier contenant de nouvelles vidéos sportives pas encore utilisées" if expansion else "Sélectionnez un dossier contenant des vidéos sportives",
    )
    if project_place:
        dialog_title = "Select where the new project is stored"
        prompt = localized("Auswählen, wo das neue Projekt gespeichert wird", "Select where the new project is stored", "Selecciona dónde guardar el proyecto nuevo", "Sélectionnez l’emplacement du nouveau projet")
    if configured_folder:
        selected = Path(configured_folder).expanduser().resolve()
    elif sys.platform == "darwin":
        script = f'POSIX path of (choose folder with prompt "{prompt}")'
        result = subprocess.run(["/usr/bin/osascript", "-e", script], capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(localized("Ordnerauswahl wurde abgebrochen.", "Folder selection was cancelled.", "Se canceló la selección de carpeta.", "La sélection du dossier a été annulée."))
        selected = Path(result.stdout.strip()).resolve()
    elif sys.platform == "win32":
        powershell = shutil.which("powershell") or shutil.which("pwsh")
        if not powershell:
            raise RuntimeError(localized("PowerShell wurde für die native Ordnerauswahl nicht gefunden.", "PowerShell was not found for the native folder picker.", "No se encontró PowerShell para el selector de carpetas nativo.", "PowerShell est introuvable pour le sélecteur de dossier natif."))
        # Modern folder dialog (address bar, search, quick access). It is started with a tap on Alt and a timer
        # that raises it, so it does not open behind the browser. The title goes in through the environment.
        encoded = base64.b64encode(WINDOWS_FOLDER_PICKER_SCRIPT.encode("utf-16-le")).decode("ascii")
        result = subprocess.run(
            [powershell, "-NoProfile", "-EncodedCommand", encoded],  # no execution policy needed: it only covers script files
            capture_output=True, text=True, encoding="utf-8", errors="replace", check=False,
            env={**os.environ, "RECO_DIALOG_TITLE": dialog_title},
        )
        if result.returncode != 0 or not result.stdout.strip():
            raise RuntimeError(localized("Ordnerauswahl wurde abgebrochen.", "Folder selection was cancelled.", "Se canceló la selección de carpeta.", "La sélection du dossier a été annulée."))
        selected = Path(result.stdout.strip()).resolve()
    else:
        dialog = shutil.which("zenity")
        command = [dialog, "--file-selection", "--directory", f"--title={dialog_title}"] if dialog else None
        if command is None and shutil.which("kdialog"):
            command = [shutil.which("kdialog"), "--getexistingdirectory", str(Path.home())]
        if command is None:
            raise RuntimeError(localized("Für die Ordnerauswahl bitte Zenity oder KDialog installieren oder RECO_VIDEO_FOLDER setzen.", "Please install Zenity or KDialog for folder selection, or set RECO_VIDEO_FOLDER.", "Instala Zenity o KDialog para seleccionar carpetas, o configura RECO_VIDEO_FOLDER.", "Veuillez installer Zenity ou KDialog pour la sélection de dossier, ou définir RECO_VIDEO_FOLDER."))
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0 or not result.stdout.strip():
            raise RuntimeError(localized("Ordnerauswahl wurde abgebrochen.", "Folder selection was cancelled.", "Se canceló la selección de carpeta.", "La sélection du dossier a été annulée."))
        selected = Path(result.stdout.strip()).resolve()
    if not selected.is_dir():
        raise RuntimeError(localized("Der ausgewählte Ordner ist nicht verfügbar.", "The selected folder is not available.", "La carpeta seleccionada no está disponible.", "Le dossier sélectionné n’est pas disponible."))
    return selected


def select_video_files(several: bool = True) -> list[Path]:
    """Native file picker for videos, wherever they are."""
    configured = os.environ.get("RECO_VIDEO_FILES")
    prompt = localized("Videos auswählen", "Select videos", "Selecciona vídeos", "Sélectionnez des vidéos") if several else localized("Video auswählen", "Select the video", "Selecciona el vídeo", "Sélectionnez la vidéo")
    cancelled = localized("Videoauswahl wurde abgebrochen.", "Video selection was cancelled.", "Se canceló la selección del vídeo.", "La sélection de la vidéo a été annulée.")
    names = sorted(extension.lstrip(".") for extension in VIDEO_EXTENSIONS)
    if configured:
        chosen = configured.split(os.pathsep)
    else:
        if sys.platform == "darwin":
            types = ", ".join(f'"{name}"' for name in names)
            choose = f'choose file with prompt "{prompt}" of type {{{types}}}'
            # One path per line: a name may contain commas, which AppleScript uses between list items.
            script = (
                f'set chosen to {choose} with multiple selections allowed\nset paths to ""\n'
                'repeat with item_ in chosen\nset paths to paths & POSIX path of item_ & linefeed\nend repeat\nreturn paths'
            ) if several else f'POSIX path of ({choose})'
            command = ["/usr/bin/osascript", "-e", script]
        elif sys.platform == "win32":
            powershell = shutil.which("powershell") or shutil.which("pwsh")
            if not powershell:
                raise RuntimeError(localized("PowerShell wurde für die Videoauswahl nicht gefunden.", "PowerShell was not found for video selection.", "No se encontró PowerShell para seleccionar el vídeo.", "PowerShell est introuvable pour la sélection de la vidéo."))
            pattern = ";".join(f"*.{name}" for name in names)
            command = [powershell, "-NoProfile", "-Command", (
                "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; Add-Type -AssemblyName System.Windows.Forms; "
                "$dialog = New-Object System.Windows.Forms.OpenFileDialog; "
                f"$dialog.Multiselect = ${'true' if several else 'false'}; $dialog.Filter = 'Videos ({pattern})|{pattern}'; "
                "if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { $dialog.FileNames }"
            )]
        elif shutil.which("zenity"):
            command = ["zenity", "--file-selection", f"--title={prompt}", "--file-filter=Videos | " + " ".join(f"*.{name} *.{name.upper()}" for name in names), *(["--multiple", "--separator=\n"] if several else [])]
        elif shutil.which("kdialog"):
            command = ["kdialog", "--getopenfilename", str(Path.home()), " ".join(f"*.{name} *.{name.upper()}" for name in names), *(["--multiple", "--separate-output"] if several else [])]
        else:
            raise RuntimeError(localized("Für die Videoauswahl bitte Zenity oder KDialog installieren.", "Please install Zenity or KDialog to select videos.", "Instala Zenity o KDialog para seleccionar vídeos.", "Veuillez installer Zenity ou KDialog pour sélectionner des vidéos."))
        result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        if result.returncode != 0 or not result.stdout.strip():
            raise RuntimeError(cancelled)
        chosen = result.stdout.splitlines()
    files = [Path(line.strip()).resolve() for line in chosen if line.strip()]
    videos = list(dict.fromkeys(path for path in files if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS))
    if not videos:
        raise RuntimeError(localized("Bitte Videos auswählen (.mp4, .mov, .m4v).", "Please select videos (.mp4, .mov, .m4v).", "Selecciona vídeos (.mp4, .mov, .m4v).", "Sélectionnez des vidéos (.mp4, .mov, .m4v)."))
    return videos if several else videos[:1]


def new_working_videos() -> dict:
    """How many videos lie in the working folder that the project does not have yet."""
    folder, project = STATE.selected_folder, STATE.project
    if folder is None or not folder.is_dir():
        return {"count": 0}
    known = {str(frame.get("videoID")) for frame in (project or {}).get("frames") or []}
    names = {str(frame.get("videoName") or "") for frame in (project or {}).get("frames") or []} - {""}
    return {"count": sum(1 for video in discover_videos(folder) if video_key(video) not in known and not any(same_recording(name, video.name) for name in names))}


def start_more_images(payload: dict) -> dict:
    """More images from a video of the project. The video may have moved since: then say so, and
    with locate=True let the user point at it."""
    project, root = STATE.project, STATE.project_root
    if project is None or root is None:
        raise RuntimeError(localized("Zuerst ein Trainingsprojekt öffnen.", "Open a training project first.", "Primero abre un proyecto de entrenamiento.", "Ouvrez d’abord un projet d’entraînement."))
    video_id = str(payload.get("videoID") or "")
    if payload.get("locate"):
        video = select_video_files(several=False)[0]
        check_same_video(project, video_id, video, root)
    else:
        video = find_video_source(project, video_id, STATE.selected_folder)
        if video is None:
            return {"needsFile": True}
    return {"job": JOBS.submit("more-images", more_images_job, {"videoID": video_id, "count": payload.get("count"), "part": payload.get("part"), "video": str(video)})}


def select_folder() -> Path:
    return open_folder(choose_video_folder())


def open_recent_project(payload: dict) -> dict:
    """A project from the menu by its id, or the last one that is still there."""
    folders = [folder for folder in recent_folders() if folder.is_dir()]
    if not payload.get("last"):
        folders = [folder for folder in folders if project_key(folder) == str(payload.get("id") or "")]
        if not folders:
            raise RuntimeError(localized("Dieses Projekt ist gerade nicht erreichbar. Ist die Festplatte angeschlossen?", "This project cannot be reached right now. Is the drive connected?", "No se puede acceder a este proyecto ahora. ¿Está conectado el disco?", "Ce projet est inaccessible pour le moment. Le disque est-il branché ?"))
    if not folders:
        return {"opened": False}
    open_folder(folders[0])
    remember_project(folders[0])
    return {"opened": True, "status": status_snapshot()}


def new_project(payload: dict) -> dict:
    sport = str(payload.get("sport") or "")
    if sport not in SPORT_CATEGORIES:
        raise RuntimeError(localized("Unbekannte Sportart.", "Unknown sport.", "Deporte desconocido.", "Sport inconnu."))
    folder = new_project_folder(choose_video_folder(project_place=True) if payload.get("otherPlace") else projects_home(), str(payload.get("name") or ""))
    open_folder(folder)
    start_empty_project(folder, STATE.project_root, sport)
    remember_project(folder)
    return {"opened": True, "status": status_snapshot()}


def open_folder(selected: Path) -> Path:
    root = project_root_for(selected)
    project = load_project(root)
    STATE.update(
        selected_folder=selected,
        folder_empty=folder_is_empty(selected),
        project_root=root,
        project=project,
        operation="selected",
        progress=0.0,
        message=(
            localized(
                f"Vorhandenes Projekt mit {len(project.get('frames', []))} Frames geöffnet.",
                f"Existing project with {len(project.get('frames', []))} frames opened.",
                f"Proyecto existente abierto con {len(project.get('frames', []))} fotogramas.",
                f"Projet existant ouvert avec {len(project.get('frames', []))} images.",
            ) if project else
            localized(
                "Arbeitsordner gewählt. Er kann jetzt lokal vorbereitet werden.",
                "Working folder selected. It can now be prepared locally.",
                "Carpeta de trabajo seleccionada. Ya puedes prepararla localmente.",
                "Dossier de travail sélectionné. Il peut maintenant être préparé localement.",
            )
        ),
        error=None,
    )
    return selected


# What the user picked for the import that is being asked about. The path stays here and never
# comes from the browser.
IMPORT_SOURCE: dict[str, Path] = {}


def choose_import(payload: dict) -> dict:
    """Let the user pick a foreign model or dataset and tell which classes it has."""
    if STATE.project_root is None:
        raise RuntimeError(localized("Zuerst einen Arbeitsordner auswählen.", "Select a working folder first.", "Primero selecciona una carpeta de trabajo.", "Sélectionnez d’abord un dossier de travail."))
    if JOBS.has_pending():
        raise RuntimeError(localized("Bitte warten, bis die laufenden Vorgänge beendet sind.", "Please wait until the running operations have finished.", "Espera a que terminen las operaciones en curso.", "Veuillez attendre la fin des opérations en cours."))
    kind = "onnx" if payload.get("kind") == "onnx" else "dataset"
    sport = str((load_project(STATE.project_root) or {}).get("sport") or payload.get("sport") or "")
    if sport not in SPORT_CATEGORIES:
        raise RuntimeError(localized("Unbekannte Sportart.", "Unknown sport.", "Deporte desconocido.", "Sport inconnu."))
    IMPORT_SOURCE.clear()
    source = select_model_package(".onnx") if kind == "onnx" else choose_video_folder(labels=True)
    info = run_json([system_python(), str(find_ml_worker()), "import-classes", "--source", str(source), "--sport", sport, "--language", STATE.language])
    IMPORT_SOURCE[kind] = source
    return {"kind": kind, "fileName": source.name, **info}


def take_import_source(kind: str) -> Path:
    source = IMPORT_SOURCE.pop(kind, None)
    if source is None:
        raise RuntimeError(localized("Bitte die Datei noch einmal auswählen.", "Please choose the file again.", "Vuelve a elegir el archivo.", "Veuillez choisir à nouveau le fichier."))
    return source


def select_model_package(suffix: str = ".recomodel") -> Path:
    """Native file picker for a .recomodel package, or with suffix=".onnx" for a
    YOLO ONNX export that "Import ONNX model" wraps into a package."""
    onnx = suffix == ".onnx"
    configured = os.environ.get("RECO_ONNX_MODEL") if onnx else (os.environ.get("RECO_MODEL_PACKAGE") or os.environ.get("RECO_TEST_MODEL_PACKAGE"))
    if configured:
        selected = Path(configured).expanduser().resolve()
    elif sys.platform == "darwin":
        prompt = localized("ONNX-Modell auswählen", "Select ONNX model", "Selecciona un modelo ONNX", "Sélectionnez un modèle ONNX") if onnx else localized("Reco-Modellpaket auswählen", "Select Reco model package", "Selecciona un paquete de modelo de Reco", "Sélectionnez un paquet de modèle Reco")
        script = f'POSIX path of (choose file with prompt "{prompt}")'
        result = subprocess.run(["/usr/bin/osascript", "-e", script], capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(localized("Modellauswahl wurde abgebrochen.", "Model selection was cancelled.", "Se canceló la selección del modelo.", "La sélection du modèle a été annulée."))
        selected = Path(result.stdout.strip()).resolve()
    elif sys.platform == "win32":
        powershell = shutil.which("powershell") or shutil.which("pwsh")
        if not powershell:
            raise RuntimeError(localized("PowerShell wurde für die Modellauswahl nicht gefunden.", "PowerShell was not found for model selection.", "No se encontró PowerShell para seleccionar el modelo.", "PowerShell est introuvable pour la sélection du modèle."))
        script = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$dialog = New-Object System.Windows.Forms.OpenFileDialog; "
            + ("$dialog.Filter = 'ONNX model (*.onnx)|*.onnx'; " if onnx else "$dialog.Filter = 'Reco model package (*.recomodel)|*.recomodel'; ")
            + "if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { $dialog.FileName }"
        )
        result = subprocess.run([powershell, "-NoProfile", "-Command", script], capture_output=True, text=True, check=False)
        if result.returncode != 0 or not result.stdout.strip():
            raise RuntimeError(localized("Modellauswahl wurde abgebrochen.", "Model selection was cancelled.", "Se canceló la selección del modelo.", "La sélection du modèle a été annulée."))
        selected = Path(result.stdout.strip()).resolve()
    else:
        dialog = shutil.which("zenity")
        command = [dialog, "--file-selection", "--title=Select ONNX model" if onnx else "--title=Select Reco model package", f"--file-filter={'ONNX models' if onnx else 'Reco models'} | *{suffix}"] if dialog else None
        if command is None and shutil.which("kdialog"):
            command = [shutil.which("kdialog"), "--getopenfilename", str(Path.home()), f"*{suffix}"]
        if command is None:
            inboxes = []
            if STATE.selected_folder:
                inboxes.extend(STATE.selected_folder.glob(f"*{suffix}"))
            if STATE.project_root:
                inboxes.extend((STATE.project_root / "inbox").glob(f"*{suffix}"))
            candidates = sorted({path.resolve() for path in inboxes if path.is_file()})
            if len(candidates) == 1:
                return candidates[0]
            raise RuntimeError(localized(
                "Für die Modellauswahl bitte genau ein .recomodel-Paket in den Arbeitsordner oder .reco-training/inbox legen, Zenity/KDialog installieren oder RECO_MODEL_PACKAGE setzen.",
                "For model selection, place exactly one .recomodel package in the working folder or .reco-training/inbox, install Zenity/KDialog, or set RECO_MODEL_PACKAGE.",
                "Para seleccionar el modelo, coloca exactamente un paquete .recomodel en la carpeta de trabajo o en .reco-training/inbox, instala Zenity/KDialog, o configura RECO_MODEL_PACKAGE.",
                "Pour la sélection du modèle, placez exactement un paquet .recomodel dans le dossier de travail ou .reco-training/inbox, installez Zenity/KDialog, ou définissez RECO_MODEL_PACKAGE.",
            ))
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0 or not result.stdout.strip():
            raise RuntimeError(localized("Modellauswahl wurde abgebrochen.", "Model selection was cancelled.", "Se canceló la selección del modelo.", "La sélection du modèle a été annulée."))
        selected = Path(result.stdout.strip()).resolve()
    if not selected.is_file() or selected.suffix.lower() != suffix:
        raise RuntimeError(localized(f"Bitte eine vorhandene {suffix}-Datei auswählen.", f"Please select an existing {suffix} file.", f"Selecciona un archivo {suffix} existente.", f"Veuillez sélectionner un fichier {suffix} existant."))
    return selected


def select_calibration_file() -> Path:
    """Native file picker for the JSON file Reco writes when it calibrates a match."""
    configured = os.environ.get("RECO_CALIBRATION_FILE")
    prompt = localized("Kalibrierung von Reco auswählen", "Select Reco's calibration", "Selecciona la calibración de Reco", "Sélectionnez le calibrage de Reco")
    if configured:
        return Path(configured).expanduser().resolve()
    if sys.platform == "darwin":
        command = ["/usr/bin/osascript", "-e", f'POSIX path of (choose file with prompt "{prompt}" of type {{"json"}})']
    elif sys.platform == "win32":
        command = [shutil.which("powershell") or shutil.which("pwsh") or "powershell", "-NoProfile", "-Command", (
            "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; Add-Type -AssemblyName System.Windows.Forms; "
            "$dialog = New-Object System.Windows.Forms.OpenFileDialog; $dialog.Filter = 'Reco (*.json)|*.json'; "
            "if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { $dialog.FileName }"
        )]
    elif shutil.which("zenity"):
        command = ["zenity", "--file-selection", f"--title={prompt}", "--file-filter=Reco | *.json"]
    elif shutil.which("kdialog"):
        command = ["kdialog", "--getopenfilename", str(Path.home()), "*.json"]
    else:
        raise RuntimeError(localized("Für die Dateiauswahl bitte Zenity oder KDialog installieren.", "Please install Zenity or KDialog to select files.", "Instala Zenity o KDialog para seleccionar archivos.", "Veuillez installer Zenity ou KDialog pour sélectionner des fichiers."))
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
    if result.returncode != 0 or not result.stdout.strip():
        raise RuntimeError(localized("Dateiauswahl wurde abgebrochen.", "File selection was cancelled.", "Se canceló la selección del archivo.", "La sélection du fichier a été annulée."))
    return Path(result.stdout.strip()).resolve()


def select_video_file() -> Path:
    configured = os.environ.get("RECO_SIMULATION_VIDEO") or os.environ.get("RECO_TEST_SIMULATION_VIDEO")
    if configured:
        selected = Path(configured).expanduser().resolve()
    elif sys.platform == "darwin":
        prompt = localized(
            "Video für die Balltracking-Simulation auswählen", "Select a video for the ball-tracking simulation",
            "Selecciona un vídeo para la simulación de seguimiento del balón", "Sélectionnez une vidéo pour la simulation de suivi du ballon",
        )
        script = f'POSIX path of (choose file with prompt "{prompt}")'
        result = subprocess.run(["/usr/bin/osascript", "-e", script], capture_output=True, text=True, check=False)
        if result.returncode != 0:
            raise RuntimeError(localized("Videoauswahl wurde abgebrochen.", "Video selection was cancelled.", "Se canceló la selección del vídeo.", "La sélection de la vidéo a été annulée."))
        selected = Path(result.stdout.strip()).resolve()
    elif sys.platform == "win32":
        powershell = shutil.which("powershell") or shutil.which("pwsh")
        if not powershell:
            raise RuntimeError(localized("PowerShell wurde für die Videoauswahl nicht gefunden.", "PowerShell was not found for video selection.", "No se encontró PowerShell para seleccionar el vídeo.", "PowerShell est introuvable pour la sélection de la vidéo."))
        script = (
            "Add-Type -AssemblyName System.Windows.Forms; "
            "$dialog = New-Object System.Windows.Forms.OpenFileDialog; "
            "$dialog.Filter = 'Videos (*.mp4;*.mov;*.m4v)|*.mp4;*.mov;*.m4v'; "
            "if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { $dialog.FileName }"
        )
        result = subprocess.run([powershell, "-NoProfile", "-Command", script], capture_output=True, text=True, check=False)
        if result.returncode != 0 or not result.stdout.strip():
            raise RuntimeError(localized("Videoauswahl wurde abgebrochen.", "Video selection was cancelled.", "Se canceló la selección del vídeo.", "La sélection de la vidéo a été annulée."))
        selected = Path(result.stdout.strip()).resolve()
    else:
        dialog = shutil.which("zenity")
        command = [dialog, "--file-selection", "--title=Select a short clip for the ball-tracking simulation", "--file-filter=Videos | *.mp4 *.mov *.m4v"] if dialog else None
        if command is None and shutil.which("kdialog"):
            command = [shutil.which("kdialog"), "--getopenfilename", str(Path.home()), "*.mp4 *.mov *.m4v"]
        if command is None:
            raise RuntimeError(localized("Für die Videoauswahl bitte Zenity/KDialog installieren oder RECO_SIMULATION_VIDEO setzen.", "Please install Zenity/KDialog for video selection, or set RECO_SIMULATION_VIDEO.", "Instala Zenity/KDialog para seleccionar el vídeo, o configura RECO_SIMULATION_VIDEO.", "Veuillez installer Zenity/KDialog pour la sélection de la vidéo, ou définir RECO_SIMULATION_VIDEO."))
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        if result.returncode != 0 or not result.stdout.strip():
            raise RuntimeError(localized("Videoauswahl wurde abgebrochen.", "Video selection was cancelled.", "Se canceló la selección del vídeo.", "La sélection de la vidéo a été annulée."))
        selected = Path(result.stdout.strip()).resolve()
    if not selected.is_file() or selected.suffix.lower() not in VIDEO_EXTENSIONS:
        raise RuntimeError(localized("Bitte eine vorhandene Videodatei auswählen.", "Please select an existing video file.", "Selecciona un archivo de vídeo existente.", "Veuillez sélectionner un fichier vidéo existant."))
    return selected


def folder_has_images(folder: Path) -> bool:
    return any(
        path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        and not any(part.startswith(".") or part == "Reco Training" for part in path.relative_to(folder).parts)
        for path in folder.rglob("*")
    )


def folder_is_empty(folder: Path) -> bool:
    return not discover_videos(folder) and not folder_has_images(folder)


def empty_folder_message() -> str:
    return localized(
        "Der Arbeitsordner ist noch leer. Lege Videos, Bilder oder Datensätze hinein und wähle dann „Arbeitsordner vorbereiten“.",
        "The working folder is still empty. Add videos, images or datasets to it, then choose “Prepare working folder”.",
        "La carpeta de trabajo aún está vacía. Añade vídeos, imágenes o conjuntos de datos y elige «Preparar carpeta de trabajo».",
        "Le dossier de travail est encore vide. Ajoutez-y des vidéos, des images ou des jeux de données, puis choisissez « Préparer le dossier de travail ».",
    )


def import_folder_images(folder: Path, root: Path) -> dict:
    """Images in the working folder become frames; labels lying next to them (a YOLO or
    COCO dataset) come along. Runs after project.json is written, so a cancel leaves a valid project."""
    def report(done: int, total: int) -> None:
        STATE.update(progress=min(done / max(total, 1), 0.99))

    STATE.update(operation="extracting", progress=0.0, detail=None, message=localized("Übernehme Bilder aus dem Arbeitsordner …", "Adding images from the working folder …", "Añadiendo imágenes de la carpeta de trabajo …", "Ajout des images du dossier de travail …"))
    # Standard library only - the system Python is enough, no ML environment needed.
    return run_json([
        system_python(), str(find_ml_worker()), "import-labels", "--project", str(root), "--source", str(folder),
        "--format", "auto", "--include-unlabelled", "--language", STATE.language,
    ], on_progress=report)


def working_folder_images_message(summary: dict) -> str:
    images, unlabelled = int(summary.get("imported", 0)), int(summary.get("unlabelled", 0))
    labelled, boxes = images - unlabelled, int(summary.get("annotations", 0))
    parts = [localized(
        f"{images} Bilder übernommen: {labelled} mit Labels ({boxes} Boxen), {unlabelled} zum Beschriften.",
        f"{images} images added: {labelled} with labels ({boxes} boxes), {unlabelled} to label.",
        f"{images} imágenes añadidas: {labelled} con etiquetas ({boxes} cuadros), {unlabelled} por etiquetar.",
        f"{images} images ajoutées : {labelled} avec annotations ({boxes} boîtes), {unlabelled} à annoter.",
    )]
    skipped = summary.get("skippedClasses") or {}
    if skipped:
        classes = ", ".join(f"{name} ({count})" for name, count in sorted(skipped.items()))
        parts.append(localized(f"Nicht übernommene Klassen: {classes}.", f"Classes not imported: {classes}.", f"Clases no importadas: {classes}.", f"Classes non importées : {classes}."))
    return " ".join(parts)


def frames_per_video(value: object) -> int:
    try:
        count = int(value)
    except (TypeError, ValueError):
        count = DEFAULT_FRAMES_PER_VIDEO
    return min(MAX_FRAMES_PER_VIDEO, max(MIN_FRAMES_PER_VIDEO, count))


def remove_extracted_frames(frames_dir: Path, prefixes: list[str]) -> None:
    for prefix in prefixes:
        for path in frames_dir.glob(f"{prefix}-*.jpg"):
            path.unlink(missing_ok=True)


def link_or_copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, target)
    except OSError:
        shutil.copy2(source, target)


def worth_keeping(frame: dict) -> bool:
    """Somebody worked on this image, or it has a job of its own (independent test, review queue)."""
    return bool(frame.get("annotations") or frame.get("emptyConfirmed") or frame.get("heldOut") or frame.get("reviewStatus"))


def carry_over_frames(root: Path, existing_project: dict | None, frames_dir: Path, sport: str, rebuilt_video_ids: set[str], taken_ids: set[str] | None = None) -> list[dict]:
    """Keep every earlier frame that this run does not extract again: imported images, frames
    added with "Extend dataset" or the independent test, and frames of videos that are no longer
    in the working folder. Of a video extracted again (another number of images) the images
    somebody worked on stay, next to the new ones. Once extracted, the images and their boxes no longer need the video
    (a tester moved the videos to an external drive and lost a few hundred labelled images)."""
    frames_root = (root / "frames").resolve()
    kept: list[dict] = []
    for frame in (existing_project or {}).get("frames", []):
        if str(frame.get("id")) in (taken_ids or set()):
            continue
        if str(frame.get("videoID", "")) in rebuilt_video_ids and not worth_keeping(frame):
            continue
        source = (root / str(frame.get("relativePath", ""))).resolve()
        if frames_root not in source.parents or not source.is_file():
            continue
        link_or_copy(source, frames_dir / source.relative_to(frames_root))
        kept.append({
            **frame,
            "annotations": [item for item in frame.get("annotations", []) if item.get("category") in SPORT_CATEGORIES[sport]],
        })
    return kept


def reusable_video_frames(root: Path, existing_project: dict | None, video_id: str, count_per_video: int) -> list[dict] | None:
    """The frames of a video prepared before with the same number of images, if all are still on
    disk - so refreshing extracts only new videos and keeps everything else as it is."""
    if not existing_project or int(existing_project.get("framesPerVideo") or 0) != count_per_video:
        return None
    frames = [frame for frame in existing_project.get("frames", []) if str(frame.get("videoID")) == video_id and not frame.get("heldOut") and frame.get("reviewStatus") != "candidate"]
    if not frames or not all((root / str(frame.get("relativePath", ""))).is_file() for frame in frames):
        return None
    return frames


def extract_project(sport: str, requested_frames_per_video: int = DEFAULT_FRAMES_PER_VIDEO) -> None:
    try:
        folder = STATE.selected_folder
        root = STATE.project_root
        if folder is None or root is None:
            raise RuntimeError(localized("Zuerst einen Arbeitsordner auswählen.", "Select a working folder first.", "Primero selecciona una carpeta de trabajo.", "Sélectionnez d’abord un dossier de travail."))
        if sport not in SPORT_CATEGORIES:
            raise RuntimeError(localized("Unbekannte Sportart.", "Unknown sport.", "Deporte desconocido.", "Sport inconnu."))
        count_per_video = frames_per_video(requested_frames_per_video)
        existing_project = load_project(root)
        existing_annotations = {
            str(frame.get("id")): [
                annotation for annotation in frame.get("annotations", [])
                if annotation.get("category") in SPORT_CATEGORIES[sport]
            ]
            for frame in (existing_project or {}).get("frames", [])
        }
        backup_project(root, "vorbereitung")
        ffmpeg = shutil.which("ffmpeg")
        apple_extractor = native_frame_extractor(root) if not ffmpeg or not shutil.which("ffprobe") else None
        STATE.update(operation="scanning", busy=True, progress=0.01, detail=None, message=localized("Suche lokale Videos …", "Searching for local videos …", "Buscando vídeos locales …", "Recherche de vidéos locales …"), error=None, log=[])
        videos = discover_videos(folder)
        has_images = folder_has_images(folder)
        if not videos and not has_images:
            STATE.update(folder_empty=True)
            raise RuntimeError(empty_folder_message())
        if not videos:
            # Only images: frames of videos that were prepared earlier stay, nothing is rebuilt.
            now = utc_now()
            project = {
                **(existing_project or {"schemaVersion": 2, "name": folder.name, "sourceFolder": str(folder), "createdAt": now, "framesPerVideo": count_per_video, "frames": []}),
                "sport": sport, "updatedAt": now,
            }
            project["frames"] = [
                {**frame, "annotations": [item for item in frame.get("annotations", []) if item.get("category") in SPORT_CATEGORIES[sport]]}
                for frame in project["frames"]
            ]
            for directory in ("frames", "dataset", "runs", "exports"):
                (root / directory).mkdir(parents=True, exist_ok=True)
            atomic_json(root / "project.json", project)
            summary = import_folder_images(folder, root)
            STATE.update(project=load_project(root), operation="ready", busy=False, progress=1.0, detail=None, message=working_folder_images_message(summary))
            return
        # Reading each video's metadata (ffprobe) is a separate subprocess call
        # per file, done before any extraction starts - with many files (e.g.
        # a GoPro game split into a dozen+ chapter files), this alone can take
        # a while with no visible movement otherwise, looking like a hang.
        infos = []
        started = time.time()
        for index, video in enumerate(videos, start=1):
            raise_if_cancelled()
            STATE.update(
                message=localized(f"Prüfe Video {index}/{len(videos)}: {video.name}", f"Checking video {index}/{len(videos)}: {video.name}", f"Comprobando vídeo {index}/{len(videos)}: {video.name}", f"Vérification de la vidéo {index}/{len(videos)} : {video.name}"),
                detail={"phase": "probe", "videoIndex": index, "videoCount": len(videos), "videoName": video.name, "framesDone": 0, "framesTarget": len(videos) * count_per_video, "startedAt": started},
            )
            infos.append((video, *media_info(video, apple_extractor)))
        total_duration = max(sum(item[1] for item in infos), 1.0)
        temporary_frames = root / f"frames.next-{uuid.uuid4().hex[:8]}"
        temporary_frames.mkdir(parents=True, exist_ok=False)
        frames: list[dict] = []
        completed = 0.0
        frames_target = len(infos) * count_per_video
        rebuilt_video_ids: set[str] = set()
        reused_videos = 0
        try:
            for video_index, (video, duration, width, height) in enumerate(infos, start=1):
                raise_if_cancelled()
                target = count_per_video
                video_id = hashlib.sha256(str(video).encode("utf-8")).hexdigest()[:12]
                done_before = len(frames)
                reused = reusable_video_frames(root, existing_project, video_id, count_per_video)
                if reused is not None:
                    frames_root = (root / "frames").resolve()
                    for frame in reused:
                        source = (root / str(frame["relativePath"])).resolve()
                        link_or_copy(source, temporary_frames / source.relative_to(frames_root))
                        frames.append({**frame, "videoName": video.name, "annotations": existing_annotations.get(str(frame.get("id")), [])})
                    rebuilt_video_ids.add(video_id)
                    reused_videos += 1
                    completed += duration
                    STATE.update(progress=min(completed / total_duration, 0.98))
                    continue
                STATE.update(
                    operation="extracting",
                    message=localized(f"Extrahiere Trainingsbilder: {video.name}", f"Extracting training images: {video.name}", f"Extrayendo imágenes de entrenamiento: {video.name}", f"Extraction des images d’entraînement : {video.name}"),
                    detail={"phase": "extract", "videoIndex": video_index, "videoCount": len(infos), "videoName": video.name, "framesDone": done_before, "framesTarget": frames_target, "startedAt": started},
                )

                def report(written: int, video=video, video_index=video_index, duration=duration, done_before=done_before) -> None:
                    share = min(written / max(count_per_video, 1), 1.0)
                    STATE.update(
                        progress=min((completed + duration * share) / total_duration, 0.98),
                        detail={"phase": "extract", "videoIndex": video_index, "videoCount": len(infos), "videoName": video.name, "framesDone": done_before + written, "framesTarget": frames_target, "startedAt": started},
                    )

                # Images this project already has of the video: the ones worked on stay (carry_over_frames),
                # under their own names. Boxes belong to a moment, never to the n-th image.
                earlier = [frame for frame in (existing_project or {}).get("frames", []) if str(frame.get("videoID")) == video_id]
                on_disk = [frame for frame in earlier if worth_keeping(frame) and (root / str(frame.get("relativePath", ""))).is_file()]
                lost = [frame for frame in earlier if frame.get("annotations") and frame not in on_disk]
                extraction = f"{video_id}-{uuid.uuid4().hex[:6]}" if earlier else video_id
                generated, rate, output_width, output_height = extract_frames_for_video(
                    video, duration, width, height, target, temporary_frames, extraction,
                    ffmpeg, apple_extractor,
                    localized("Frame-Extraktion fehlgeschlagen", "Frame extraction failed", "La extracción de fotogramas falló", "L’extraction des images a échoué"),
                    on_frames=report,
                )
                rebuilt_video_ids.add(video_id)
                for index, image_path in enumerate(generated, start=1):
                    timestamp = min((index - 1) / rate, duration)
                    if any(abs(float(frame.get("timestamp") or 0) - timestamp) < 0.4 / rate for frame in on_disk if not frame.get("heldOut")):
                        image_path.unlink(missing_ok=True)  # this moment is already there, with boxes
                        continue
                    restored = next((frame for frame in lost if abs(float(frame.get("timestamp") or 0) - timestamp) < 0.05), {})
                    frame_id = str(restored.get("id") or uuid.uuid5(uuid.NAMESPACE_URL, f"{extraction}:{index}"))
                    frames.append({
                        "id": frame_id,
                        "relativePath": f"frames/{image_path.name}",
                        "videoID": video_id,
                        "videoName": video.name,
                        "timestamp": timestamp,
                        "width": output_width,
                        "height": output_height,
                        "annotations": existing_annotations.get(frame_id, []),
                    })
                completed += duration
                STATE.update(progress=min(completed / total_duration, 0.98))
            carried = carry_over_frames(root, existing_project, temporary_frames, sport, rebuilt_video_ids, {str(frame["id"]) for frame in frames})
            missing_videos = {str(frame.get("videoID")) for frame in carried if str(frame.get("videoID")) not in rebuilt_video_ids and not str(frame.get("videoID", "")).startswith("import-") and not frame.get("heldOut") and not str(frame.get("relativePath", "")).startswith("frames/al-")}
            frames.extend(carried)
            order = {video_id: position for position, video_id in enumerate(dict.fromkeys(str(frame.get("videoID")) for frame in frames))}
            frames.sort(key=lambda frame: (order[str(frame.get("videoID"))], float(frame.get("timestamp") or 0)))
            root.mkdir(parents=True, exist_ok=True)
            frames_dir = root / "frames"
            previous = root / "frames.previous"
            if previous.exists(): shutil.rmtree(previous)
            if frames_dir.exists(): frames_dir.replace(previous)
            temporary_frames.replace(frames_dir)
            if previous.exists(): shutil.rmtree(previous)
            for directory in ("dataset", "runs", "exports"):
                (root / directory).mkdir(parents=True, exist_ok=True)
            now = utc_now()
            # Everything else the project knows (field outlines, video roles, trainings) stays.
            project = {
                **(existing_project or {}),
                "schemaVersion": 2,
                "name": folder.name,
                "sport": sport,
                "sourceFolder": str(folder),
                "createdAt": (existing_project or {}).get("createdAt", now),
                "updatedAt": now,
                "framesPerVideo": count_per_video,
                "videoSources": {**(existing_project or {}).get("videoSources", {}), **{video_key(info[0]): str(info[0]) for info in infos}},
                "frames": frames,
            }
            atomic_json(root / "project.json", project)
            created = localized(
                f"{len(frames)} echte Frames lokal erstellt.", f"{len(frames)} real frames created locally.",
                f"{len(frames)} fotogramas reales creados localmente.", f"{len(frames)} images réelles créées localement.",
            )
            if reused_videos:
                created += " " + localized(
                    f"{reused_videos} bereits vorbereitete Videos übernommen, nicht neu extrahiert.", f"{reused_videos} videos prepared earlier were kept, not extracted again.",
                    f"{reused_videos} vídeos ya preparados se conservaron sin volver a extraerlos.", f"{reused_videos} vidéos déjà préparées ont été conservées sans nouvelle extraction.",
                )
            if missing_videos:
                created += " " + localized(
                    f"Bilder und Markierungen von {len(missing_videos)} Videos, die nicht mehr im Ordner liegen, bleiben erhalten.",
                    f"Images and boxes of {len(missing_videos)} videos that are no longer in the folder were kept.",
                    f"Se conservaron las imágenes y marcas de {len(missing_videos)} vídeos que ya no están en la carpeta.",
                    f"Les images et annotations de {len(missing_videos)} vidéos qui ne sont plus dans le dossier ont été conservées.",
                )
            if has_images:
                summary = import_folder_images(folder, root)
                project = load_project(root)
                created += " " + working_folder_images_message(summary)
            STATE.update(project=project, operation="ready", busy=False, progress=1.0, detail=None, message=created)
        except BaseException:
            if temporary_frames.exists(): shutil.rmtree(temporary_frames)
            raise
    except OperationCancelled:
        STATE.update(operation="cancelled", busy=False, progress=0.0, detail=None, error=None, message=localized(
            "Vorbereitung abgebrochen. Die bisherigen Frames und Markierungen sind unverändert.",
            "Preparation cancelled. The previous frames and annotations are unchanged.",
            "Preparación cancelada. Los fotogramas y marcas anteriores no han cambiado.",
            "Préparation annulée. Les images et annotations précédentes sont inchangées.",
        ))
    except Exception as error:
        STATE.update(operation="error", busy=False, detail=None, error=str(error), message=localized("Lokale Vorbereitung fehlgeschlagen.", "Local preparation failed.", "La preparación local falló.", "La préparation locale a échoué."))
        STATE.append_log(str(error))


def expand_dataset(folder: Path, payload: dict, held_out: bool = False) -> None:
    """Extract a review inbox from separate videos, then pre-label only that inbox.

    held_out marks the new frames so build_dataset() (training) and
    freeze_ground_truth() (benchmarking) treat them as an independent test
    set: never trainable on, and the only source a benchmark ground truth
    may be frozen from. When held_out, every one of the sport's categories
    is pre-labeled for review (not just the caller's single/selected
    category), since an independent validation set needs correct boxes
    across all categories to produce a meaningful per-category comparison.
    """
    try:
        root = STATE.project_root
        project = STATE.project
        if root is None or project is None:
            raise RuntimeError(localized("Zuerst ein bestehendes Trainingsprojekt öffnen.", "Open an existing training project first.", "Primero abre un proyecto de entrenamiento existente.", "Ouvrez d’abord un projet d’entraînement existant."))
        if STATE.selected_folder and folder.resolve() == STATE.selected_folder.resolve():
            raise RuntimeError(localized("Für die Erweiterung bitte einen anderen Videoordner wählen.", "Please choose a different video folder for the expansion.", "Elige una carpeta de vídeos distinta para la ampliación.", "Veuillez choisir un autre dossier vidéo pour l’extension."))
        sam_votes = bool(payload.get("samVotes"))
        if sam_votes and not sam3_license_accepted():  # said now, not after a long extraction
            raise RuntimeError(localized(
                "Damit SAM 3 mit abstimmt, zuerst unter „Bilder markieren …“ der SAM License von Meta zustimmen.",
                "For SAM 3 to vote too, first accept Meta’s SAM License under “Label images …”.",
                "Para que SAM 3 también vote, acepta primero la SAM License de Meta en «Etiquetar imágenes …».",
                "Pour que SAM 3 vote aussi, acceptez d’abord la SAM License de Meta dans « Annoter des images … ».",
            ))
        count_per_video = min(500, frames_per_video(payload.get("framesPerVideo", 100)))
        backup_project(root, "active-learning")
        ffmpeg = shutil.which("ffmpeg")
        apple_extractor = native_frame_extractor(root) if not ffmpeg or not shutil.which("ffprobe") else None
        # busy must be true before this point, not only once extraction itself
        # starts below - otherwise the UI doesn't show anything is happening
        # while videos are being discovered/probed, which for many files (a
        # GoPro game split into a dozen+ chapter files) can itself take a
        # visible moment.
        STATE.update(stage={"index": 1, "count": 4 if sam_votes else 2, "label": localized("Bilder extrahieren", "Extract images", "Extraer imágenes", "Extraire les images")})
        STATE.update(operation="active-learning-scan", busy=True, progress=0.01, detail=None, error=None, log=[], message=localized("Suche lokale Videos …", "Searching for local videos …", "Buscando vídeos locales …", "Recherche de vidéos locales …"))
        videos = discover_videos(folder)
        if not videos:
            raise RuntimeError(localized("Im gewählten Erweiterungsordner wurden keine Videos gefunden.", "No videos were found in the selected expansion folder.", "No se encontraron vídeos en la carpeta de ampliación seleccionada.", "Aucune vidéo n’a été trouvée dans le dossier d’extension sélectionné."))
        infos = []
        started = time.time()
        for index, video in enumerate(videos, start=1):
            raise_if_cancelled()
            STATE.update(
                message=localized(f"Prüfe Video {index}/{len(videos)}: {video.name}", f"Checking video {index}/{len(videos)}: {video.name}", f"Comprobando vídeo {index}/{len(videos)}: {video.name}", f"Vérification de la vidéo {index}/{len(videos)} : {video.name}"),
                detail={"phase": "probe", "videoIndex": index, "videoCount": len(videos), "videoName": video.name, "framesDone": 0, "framesTarget": len(videos) * count_per_video, "startedAt": started},
            )
            infos.append((video, *media_info(video, apple_extractor)))
        total_duration = max(sum(item[1] for item in infos), 1.0)
        frames_dir = root / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        new_frames: list[dict] = []
        known_video_ids = {str(frame.get("videoID")) for frame in project.get("frames", [])}
        completed = 0.0
        STATE.update(operation="active-learning-extract", busy=True, progress=0.01, error=None, log=[], message=localized("Extrahiere lokale Prüfkandidaten …", "Extracting local review candidates …", "Extrayendo candidatos de revisión locales …", "Extraction des candidats de révision locaux …"))
        frames_target = len(infos) * count_per_video
        run_prefixes: list[str] = []
        for video_index, (video, duration, width, height) in enumerate(infos, start=1):
            if CANCEL_REQUESTED.is_set():
                remove_extracted_frames(frames_dir, run_prefixes)
                raise OperationCancelled()
            target = count_per_video
            video_id = hashlib.sha256(str(video).encode("utf-8")).hexdigest()[:12]
            if video_id in known_video_ids:
                completed += duration
                STATE.update(progress=min(completed / total_duration * 0.45, 0.45), message=localized(f"Bereits verwendetes Video übersprungen: {video.name}", f"Already-used video skipped: {video.name}", f"Vídeo ya usado omitido: {video.name}", f"Vidéo déjà utilisée ignorée : {video.name}"))
                continue
            prefix = f"al-{video_id}"
            run_prefixes.append(prefix)
            done_before = len(new_frames)

            def report(written: int, video=video, video_index=video_index, duration=duration, done_before=done_before) -> None:
                share = min(written / max(count_per_video, 1), 1.0)
                STATE.update(
                    progress=min((completed + duration * share) / total_duration * 0.45, 0.45),
                    detail={"phase": "extract", "videoIndex": video_index, "videoCount": len(infos), "videoName": video.name, "framesDone": done_before + written, "framesTarget": frames_target, "startedAt": started},
                )

            try:
                generated, rate, output_width, output_height = extract_frames_for_video(
                    video, duration, width, height, target, frames_dir, prefix,
                    ffmpeg, apple_extractor,
                    localized("Kandidaten-Extraktion fehlgeschlagen", "Candidate extraction failed", "La extracción de candidatos falló", "L’extraction des candidats a échoué"),
                    on_frames=report,
                )
            except OperationCancelled:
                # Frames of this run go straight into frames/; nothing is in project.json yet.
                remove_extracted_frames(frames_dir, run_prefixes)
                raise
            for index, image_path in enumerate(generated, start=1):
                new_frame = {
                    "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"active-learning:{video_id}:{index}")),
                    "relativePath": f"frames/{image_path.name}", "videoID": video_id,
                    "videoName": video.name, "timestamp": min((index - 1) / rate, duration),
                    "width": output_width, "height": output_height, "annotations": [],
                    "reviewStatus": "candidate",
                }
                if held_out:
                    new_frame["heldOut"] = True
                new_frames.append(new_frame)
            completed += duration
            STATE.update(progress=min(completed / total_duration * 0.45, 0.45), message=localized(f"Neue Videos werden geprüft: {video.name}", f"Checking new videos: {video.name}", f"Comprobando vídeos nuevos: {video.name}", f"Vérification des nouvelles vidéos : {video.name}"))

        if not new_frames:
            raise RuntimeError(localized("Alle gewählten Videos wurden bereits verwendet. Bitte neue Videos auswählen.", "All selected videos were already used. Please choose new videos.", "Todos los vídeos seleccionados ya se usaron. Elige vídeos nuevos.", "Toutes les vidéos sélectionnées ont déjà été utilisées. Veuillez choisir de nouvelles vidéos."))
        project["frames"] = [*project.get("frames", []), *new_frames]
        project["updatedAt"] = utc_now()
        atomic_json(root / "project.json", project)
        STATE.update(project=project, busy=False, progress=0.5, detail=None, message=localized(
            f"{len(new_frames)} Kandidaten extrahiert. Lokale Erkennung startet …", f"{len(new_frames)} candidates extracted. Local detection starting …",
            f"{len(new_frames)} candidatos extraídos. Iniciando la detección local …", f"{len(new_frames)} candidats extraits. Démarrage de la détection locale …",
        ))
        categories = payload.get("categories") or [payload.get("category", "ball")]
        if held_out:
            # Only the classes the model was trained on: boxes for the others would be guesses of a
            # model that never learned them, and the independent test compares per class.
            sport_classes = list(SPORT_CATEGORIES.get(project.get("sport"), []))
            known = trained_classes(root, project)
            categories = [name for name in sport_classes if name in known] or sport_classes
        # The model alone searches with a low threshold: a wrong box is deleted faster than a missing
        # one is drawn. When SAM 3 votes too, every weak box would be a dispute: usual thresholds then.
        thresholds = {} if sam_votes else {name: payload.get("threshold", 0.12) for name in categories}
        ml_labeling_job({
            **payload, "source": "project", "scope": "candidates", "categories": categories,
            "methods": ["sam3", "model"] if sam_votes else ["model"], "thresholds": thresholds,
        }, stages_before=1)
    except OperationCancelled:
        STATE.update(operation="cancelled", busy=False, progress=0.0, detail=None, error=None, message=localized(
            "Abgebrochen. Es wurden keine neuen Bilder übernommen.",
            "Cancelled. No new images were added.",
            "Cancelado. No se añadieron imágenes nuevas.",
            "Annulé. Aucune nouvelle image n’a été ajoutée.",
        ))
    except Exception as error:
        STATE.append_log(str(error))
        STATE.update(operation="error", busy=False, detail=None, error=str(error), message=localized("Datensatzerweiterung fehlgeschlagen.", "Dataset expansion failed.", "La ampliación del conjunto de datos falló.", "L’extension du jeu de données a échoué."))


# --- ML labeling: the folder dialog (everything else is in ml_labeling.py) -----------------------

def ml_labeling_select(payload: dict) -> dict:
    """Folder dialog, then the videos in it (name, length, size) for the dialog.

    Works without a prepared project: when no project is open yet, the chosen folder becomes the
    working folder and an empty project is created in it (as "Prepare" does for a folder of
    images), so ML labeling can be the very first step."""
    root = STATE.project_root
    project = STATE.project
    pick = payload.get("pick") if payload.get("pick") in {"files", "folder", "working"} else None
    if pick and root is not None and project is None and STATE.selected_folder is not None:
        # Adding to a new project: the working folder is already chosen, the videos can be anywhere.
        sport = str(payload.get("sport") or "")
        start_empty_project(STATE.selected_folder, root, sport if sport in SPORT_CATEGORIES else "basketball")
        project = STATE.project
    files: list[Path] | None = None
    if pick == "files" and project is not None:
        files = select_video_files()
        folder = files[0].parent
    elif pick == "working" and STATE.selected_folder is not None:
        folder = STATE.selected_folder
    elif root is None or project is None:
        sport = str(payload.get("sport") or "basketball")
        folder = STATE.selected_folder if STATE.selected_folder and STATE.selected_folder.is_dir() else choose_video_folder(ml_labeling=True)
        root = project_root_for(folder)
        project = load_project(root)
        if project is None:
            start_empty_project(folder, root, sport if sport in SPORT_CATEGORIES else "basketball")
            project = STATE.project
        STATE.update(selected_folder=folder, folder_empty=False, project_root=root, project=project, operation="selected", error=None, message=localized(
            f"Arbeitsordner {folder.name} ist bereit für das ML-Labeling.", f"Working folder {folder.name} is ready for ML labeling.",
            f"La carpeta de trabajo {folder.name} está lista para el etiquetado ML.", f"Le dossier de travail {folder.name} est prêt pour l’annotation ML.",
        ))
    else:
        folder = choose_video_folder(ml_labeling=True)
    videos = files if files is not None else discover_videos(folder)
    if pick:  # what is already there comes last, so a full list never hides something new
        known = {str(frame.get("videoID")) for frame in project.get("frames") or []}
        videos = sorted(videos, key=lambda video: video_key(video) in known)
    if pick and payload.get("append"):  # files from another folder join those already shown, in their places
        shown = [info[0] for info in ML_LABELING["videos"] if info[0].is_file()]
        videos = shown + [video for video in videos if video not in shown]
    videos = videos[:ML_LABELING_MAX_VIDEOS]
    if not videos:
        raise RuntimeError(localized("In diesem Ordner liegt kein Video (.mp4, .mov, .m4v).", "There is no video (.mp4, .mov, .m4v) in this folder.", "No hay ningún vídeo (.mp4, .mov, .m4v) en esta carpeta.", "Ce dossier ne contient aucune vidéo (.mp4, .mov, .m4v)."))
    _ffmpeg, apple_extractor = ml_labeling_extractors(root)
    infos = []
    for video in videos:
        duration, width, height = media_info(video, apple_extractor)
        infos.append((video, duration, width, height))
    shutil.rmtree(root / ".runtime" / "ml-labeling", ignore_errors=True)
    ML_LABELING.update(folder=folder, videos=infos)
    return ml_labeling_info()


SIMULATION_SLOTS = {"a": "simulation", "b": "simulation-b"}


# The simulation looks at a video at 12 images per second, or at every n-th of them (n = 1..12).
# A long video is not thinned out unevenly: the user picks a section (start and length, either in
# seconds or as a share of the video) and how dense it is, because the tracking states of the
# player and the scene search (teachers.tracking_scenes) need neighbouring images that are close
# in time. The length is free. Only a safety limit stops a run that would hold absurdly many
# images (the app sends every image of a simulation with each status); the disk check
# (check_simulation_space) refuses a run that does not fit on the disk.
SIMULATION_FPS = 12.0
SIMULATION_DEFAULT_LENGTH = 25.0
SIMULATION_SAFETY_IMAGES = 20000
SIMULATION_MAX_EVERY = 12


def _section_request(payload: dict) -> tuple[float, float, float, int]:
    """(start, length in seconds, share of the video or 0, every n-th) as asked for."""
    try:
        start = max(0.0, float(payload.get("start") or 0.0))
        length = max(1.0, float(payload.get("length") or SIMULATION_DEFAULT_LENGTH))
        fraction = float(payload.get("lengthFraction") or 0.0)
        every = min(SIMULATION_MAX_EVERY, max(1, int(payload.get("every") or 1)))
    except (TypeError, ValueError):
        return 0.0, SIMULATION_DEFAULT_LENGTH, 0.0, 1
    return start, length, (fraction if 0.0 < fraction <= 1.0 else 0.0), every


def requested_section(payload: dict, same: tuple[float, float, int] | None = None) -> dict:
    """What the user asked for, before a short video cuts it down. The player compares it with the
    settings on screen to see whether a new run is needed."""
    if same is not None:
        return {"start": same[0], "length": same[1], "fraction": 0.0, "every": same[2]}
    start, length, fraction, every = _section_request(payload)
    return {"start": start, "length": length, "fraction": fraction, "every": every}


def simulation_section(payload: dict, duration: float, same: tuple[float, float, int] | None = None) -> tuple[float, float, int, int]:
    """(start, length, every, image count) of the part of a video the simulation extracts: the
    images are 1/(12/every) seconds apart. `same` is the section of slot A, used as it is so
    that both sides show identical images."""
    if same is not None:
        start, length, every = same
    else:
        start, length, fraction, every = _section_request(payload)
        if fraction:
            length = max(1.0, fraction * duration)
    if start >= duration:
        raise RuntimeError(localized(
            f"Der Start ({start:g} s) liegt hinter dem Ende des Videos ({duration:.1f} s).",
            f"The start ({start:g} s) is after the end of the video ({duration:.1f} s).",
            f"El inicio ({start:g} s) está después del final del vídeo ({duration:.1f} s).",
            f"Le début ({start:g} s) est après la fin de la vidéo ({duration:.1f} s).",
        ))
    length = min(length, duration - start)
    count = max(1, round(length * SIMULATION_FPS / every))
    if count > SIMULATION_SAFETY_IMAGES:
        sparser = next((n for n in (1, 2, 3, 4, 6, 12) if n >= every and round(length * SIMULATION_FPS / n) <= SIMULATION_SAFETY_IMAGES), None)
        shorter = int(SIMULATION_SAFETY_IMAGES * every / SIMULATION_FPS)
        advice = localized(
            f"Wähle jedes {sparser}. Bild oder einen kürzeren Abschnitt (höchstens etwa {shorter} s).", f"Choose one image in {sparser} or a shorter section (at most about {shorter} s).",
            f"Elige una imagen de cada {sparser} o un tramo más corto (como máximo unos {shorter} s).", f"Choisissez une image sur {sparser} ou un passage plus court (au plus {shorter} s environ).",
        ) if sparser is not None and sparser > every else localized(
            f"Wähle einen kürzeren Abschnitt (höchstens etwa {shorter} s).", f"Choose a shorter section (at most about {shorter} s).",
            f"Elige un tramo más corto (como máximo unos {shorter} s).", f"Choisissez un passage plus court (au plus {shorter} s environ).",
        )
        raise RuntimeError(localized(
            f"Das wären {count} Bilder; mehr als {SIMULATION_SAFETY_IMAGES} schafft eine Simulation nicht. ", f"That would be {count} images; a simulation cannot hold more than {SIMULATION_SAFETY_IMAGES}. ",
            f"Serían {count} imágenes; una simulación no admite más de {SIMULATION_SAFETY_IMAGES}. ", f"Cela ferait {count} images ; une simulation n’en accepte pas plus de {SIMULATION_SAFETY_IMAGES}. ",
        ) + advice)
    return start, length, every, count


# A Full HD image takes about 450 KB as a JPEG (measured: 2,160 images = 973 MB).
SIMULATION_BYTES_PER_PIXEL = 0.22


def check_simulation_space(folder: Path, width: int, height: int, count: int, length: float, every: int) -> None:
    """Refuse a run whose images do not fit on the disk, and say what would: fewer images
    (every n-th) or a shorter section. The slot's old images are already gone when this runs."""
    per_image = max(width, 1) * max(height, 1) * SIMULATION_BYTES_PER_PIXEL
    needed = per_image * count * 1.1
    try:
        free = shutil.disk_usage(folder).free
    except OSError:
        return
    if needed <= free:
        return
    fits = int(free * 0.9 / per_image)
    sparser = next((n for n in (1, 2, 3, 4, 6, 12) if n >= every and round(length * SIMULATION_FPS / n) <= fits), None)
    shorter = int(fits / (SIMULATION_FPS / every))
    gb = lambda value: f"{value / 1024 ** 3:.1f}"
    if sparser is not None and sparser > every:
        advice = localized(f"Wähle jedes {sparser}. Bild oder einen kürzeren Abschnitt.", f"Choose one image in {sparser} or a shorter section.", f"Elige una imagen de cada {sparser} o un tramo más corto.", f"Choisissez une image sur {sparser} ou un passage plus court.")
    else:
        advice = localized(f"Wähle einen kürzeren Abschnitt (höchstens etwa {shorter} s).", f"Choose a shorter section (at most about {shorter} s).", f"Elige un tramo más corto (como máximo unos {shorter} s).", f"Choisissez un passage plus court (au plus {shorter} s environ).")
    raise RuntimeError(localized(
        f"Zu wenig freier Speicher für die Simulation: {gb(needed)} GB nötig, {gb(free)} GB frei. ",
        f"Not enough free space for the simulation: {gb(needed)} GB needed, {gb(free)} GB free. ",
        f"No hay espacio libre suficiente para la simulación: hacen falta {gb(needed)} GB, hay {gb(free)} GB libres. ",
        f"Pas assez d’espace libre pour la simulation : {gb(needed)} Go nécessaires, {gb(free)} Go libres. ",
    ) + advice)


def simulation_slot(payload: dict) -> str:
    return "b" if str(payload.get("slot", "a")).lower() == "b" else "a"


def simulation_frames_dir(root: Path, slot: str) -> Path:
    return root / ".runtime" / SIMULATION_SLOTS.get(slot, "simulation")


def simulation_video(payload: dict) -> Path:
    """The clip for a simulation run: the one slot A used when slot B asks for the
    same video (so two models can be compared on identical frames), otherwise a
    file dialog."""
    if payload.get("again"):
        video = STATE.simulation_videos.get(simulation_slot(payload))
        if video is None or not video.is_file():
            raise RuntimeError(localized(
                "Das Video dieser Simulation ist nicht mehr vorhanden. Bitte „Video auswählen“ anklicken.", "The video of this simulation is no longer there. Click “Select video”.",
                "El vídeo de esta simulación ya no está. Haz clic en «Seleccionar vídeo».", "La vidéo de cette simulation n’est plus là. Cliquez sur « Sélectionner une vidéo ».",
            ))
        return video
    if payload.get("videoID"):
        video = find_video_source(STATE.project or {}, str(payload["videoID"]), STATE.selected_folder)
        if video is None:
            raise RuntimeError(localized(
                "Das Video liegt nicht mehr am alten Platz. Bitte „Andere Datei“ wählen.", "The video is no longer where it was. Please choose “Another file”.",
                "El vídeo ya no está donde estaba. Elige «Otro archivo».", "La vidéo n’est plus à sa place. Choisissez « Autre fichier ».",
            ))
        return video
    if simulation_slot(payload) == "b" and payload.get("sameVideo"):
        video = STATE.simulation_videos.get("a")
        if video is None or not video.is_file():
            raise RuntimeError(localized(
                "Zuerst links (A) ein Video simulieren.", "Simulate a video on the left (A) first.",
                "Primero simula un vídeo a la izquierda (A).", "Simulez d’abord une vidéo à gauche (A).",
            ))
        return video
    return select_video_file()


# What a cancelled simulation does with the frames it has already analysed. /api/simulation-cancel
# sets it before it cancels the job; a plain cancel leaves it clear and the frames are deleted.
SIMULATION_KEEP_PARTIAL = threading.Event()

# What a cancelled training does with its best model so far. /api/training-cancel sets it before
# it cancels the job (the dialog's default); a plain cancel leaves it clear and nothing is filed.
TRAINING_KEEP_BEST = threading.Event()


def read_partial_detections(path: Path) -> tuple[str | None, list[dict]]:
    """The frames a cancelled detection run finished (ml_worker --partial): the model's name
    and one {"file", "ball"} per frame. A last line cut off by the cancel is ignored."""
    model: str | None = None
    frames: list[dict] = []
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError:
        return model, frames
    for line in lines:
        try:
            item = json.loads(line)
        except ValueError:
            break
        if isinstance(item, dict) and "file" in item:
            frames.append(item)
        elif isinstance(item, dict) and item.get("model"):
            model = str(item["model"])
    return model, frames


def simulate_ball_tracking(video: Path, payload: dict) -> None:
    """Extract a short clip at near-native frame rate into a scratch directory
    (never added to project.json - this is a read-only diagnostic, not data
    collection) and run the active model's ball detection over every frame.

    Unlike expand_dataset()/extract_project(), this reuses the same scratch
    directory every time (root/.runtime/simulation) rather than one per run,
    since only one simulation is ever shown at a time and there is no reason
    to accumulate throwaway extractions.

    The run has three steps (extract, load the model, detect) and reports them as
    such. A cancel either keeps the frames analysed so far as a shorter simulation
    (SIMULATION_KEEP_PARTIAL) or removes everything; it never leaves a simulation
    behind whose images are gone.
    """
    slot = simulation_slot(payload)
    frames_dir: Path | None = None
    partial_path: Path | None = None
    rate: float | None = None
    duration = 0.0
    start = 0.0
    length = 0.0
    every = 1
    requested: dict = {}
    output_width = output_height = 0
    model = str(payload.get("model", "nano"))
    package = str(payload.get("package") or "").strip()
    threshold = 0.25

    def stage(index: int, label: str) -> dict:
        return {"index": index, "count": 3, "label": label}

    def result_for(detected: list[dict], model_label: str | None, total: int | None = None) -> dict:
        frames = [
            {
                "file": item["file"],
                "timestamp": min(start + index / (rate or SIMULATION_FPS), duration),
                "width": output_width,
                "height": output_height,
                "ball": item.get("ball"),
            }
            for index, item in enumerate(detected)
        ]
        scenes, scenes_total = teachers.tracking_scenes_with_total(frames)
        return {
            "id": str(time.time_ns()), "fps": rate, "frames": frames, "slot": slot,
            "start": start, "length": length, "every": every,
            "request": requested, "videoDuration": duration,
            "video": video.name, "model": model_label or model, "package": package or None,
            "threshold": threshold, "root": str(STATE.project_root),
            "scenes": scenes, "scenesTotal": scenes_total,
            **({"partial": {"done": len(frames), "total": total}} if total is not None else {}),
        }

    def publish(result: dict | None, **status) -> None:
        STATE.update(**({"simulation_b": result} if slot == "b" else {"simulation": result}), **status)

    try:
        SIMULATION_KEEP_PARTIAL.clear()
        root = STATE.project_root
        project = STATE.project
        if root is None or project is None:
            raise RuntimeError(localized("Zuerst ein bestehendes Trainingsprojekt öffnen.", "Open an existing training project first.", "Primero abre un proyecto de entrenamiento existente.", "Ouvrez d’abord un projet d’entraînement existant."))
        language = payload.get("language", "de")
        if language not in {"de", "en", "es", "fr"}:
            language = "de"
        threshold = min(0.95, max(0.01, float(payload.get("threshold", 0.25))))
        if package and (Path(package).name != package or package in {".", ".."}):
            raise RuntimeError(localized("Ungültige Modell-ID.", "Invalid model ID.", "ID de modelo no válido.", "ID de modèle invalide."))
        venv_python = venv_python_path(ml_venv(root))
        if not venv_python.is_file():
            raise RuntimeError(localized("ML-Umgebung fehlt. Zuerst „ML einrichten“ anklicken.", "The ML environment is missing. Click “Set up ML” first.", "Falta el entorno de ML. Primero haz clic en “Configurar ML”.", "L’environnement ML est manquant. Cliquez d’abord sur « Configurer le ML »."))

        extract_label = localized("Bilder extrahieren", "Extract images", "Extraer imágenes", "Extraire les images")
        # This slot's old images are replaced now, so its old simulation must not be shown any more.
        publish(None, operation="simulation-extract", busy=True, progress=0.01, error=None, log=[], stage=stage(1, extract_label), message=f"{extract_label} …")
        ffmpeg = shutil.which("ffmpeg")
        apple_extractor = native_frame_extractor(root) if not ffmpeg or not shutil.which("ffprobe") else None
        duration, width, height = media_info(video, apple_extractor)
        same = STATE.simulation_sections.get("a") if slot == "b" and payload.get("sameVideo") else None
        start, length, every, target_count = simulation_section(payload, duration, same)
        requested = requested_section(payload, same)
        frames_dir = simulation_frames_dir(root, slot)
        if frames_dir.exists():
            shutil.rmtree(frames_dir)
        frames_dir.mkdir(parents=True, exist_ok=True)
        check_simulation_space(frames_dir, width, height, target_count, length, every)
        # Neither extractor reports progress, but both write frames as they go.
        extraction_done = threading.Event()

        def watch_extraction() -> None:
            while not extraction_done.wait(0.4):
                written = min(target_count, sum(1 for _ in frames_dir.glob("sim-*.jpg")))
                STATE.update(progress=0.01 + 0.29 * written / target_count, message=f"{extract_label} … {written}/{target_count}")

        threading.Thread(target=watch_extraction, daemon=True).start()
        try:
            generated, rate, output_width, output_height = extract_frames_for_video(
                video, duration, width, height, target_count, frames_dir, "sim",
                ffmpeg, apple_extractor,
                localized("Extraktion für die Simulation fehlgeschlagen", "Extraction for the simulation failed", "La extracción para la simulación falló", "L’extraction pour la simulation a échoué"),
                section=(start, length, SIMULATION_FPS / every),
            )
        finally:
            extraction_done.set()
        if not generated:
            raise RuntimeError(localized("Es konnten keine Bilder aus dem Video extrahiert werden.", "No images could be extracted from the video.", "No se pudieron extraer imágenes del vídeo.", "Aucune image n’a pu être extraite de la vidéo."))

        load_label = localized("Modell laden", "Load the model", "Cargar el modelo", "Charger le modèle")
        detect_label = localized("Ball suchen", "Find the ball", "Buscar el balón", "Chercher le ballon")
        STATE.update(operation="simulation-detect", progress=0.3, stage=stage(2, load_label), message=f"{load_label} …")
        worker = find_ml_worker()
        partial_path = frames_dir / "detections.jsonl"
        def detection_progress(done: int, total: int) -> None:
            STATE.update(progress=0.35 + 0.65 * done / max(total, 1), stage=stage(3, detect_label), message=f"{detect_label} … {done}/{total}")

        detections = run_json([
            str(venv_python), str(worker), "simulate-ball-tracking",
            "--project", str(root), "--frames-dir", str(frames_dir),
            "--model", model, "--threshold", str(threshold), "--language", language,
            "--partial", str(partial_path),
            *(["--package", package] if package else []),
        ], on_progress=detection_progress)
        partial_path.unlink(missing_ok=True)
        result = result_for(detections.get("frames", []), detections.get("model"))
        STATE.simulation_videos[slot] = video
        STATE.simulation_sections[slot] = (start, length, every)
        count, scenes = len(result["frames"]), len(result["scenes"])
        publish(result, operation="ready", busy=False, progress=1.0, message=localized(
            f"{count} Bilder simuliert, {scenes} auffällige Szenen gefunden.", f"{count} images simulated, {scenes} notable scenes found.",
            f"{count} imágenes simuladas, {scenes} escenas llamativas encontradas.", f"{count} images simulées, {scenes} scènes notables trouvées.",
        ))
    except OperationCancelled:
        model_label, detected = read_partial_detections(partial_path) if partial_path else (None, [])
        total = sum(1 for _ in frames_dir.glob("sim-*.jpg")) if frames_dir and frames_dir.is_dir() else 0
        if SIMULATION_KEEP_PARTIAL.is_set() and detected and rate and frames_dir:
            kept = {str(item["file"]) for item in detected}
            for path in frames_dir.glob("sim-*.jpg"):
                if path.name not in kept:
                    path.unlink(missing_ok=True)
            partial_path.unlink(missing_ok=True)  # type: ignore[union-attr]
            STATE.simulation_videos[slot] = video
            STATE.simulation_sections[slot] = (start, length, every)
            publish(result_for(detected, model_label, total), operation="cancelled", busy=False, progress=0.0, error=None, message=localized(
                f"Simulation abgebrochen. {len(detected)} von {total} Bildern sind ausgewertet und bleiben erhalten.",
                f"Simulation cancelled. {len(detected)} of {total} images are analysed and kept.",
                f"Simulación cancelada. {len(detected)} de {total} imágenes están analizadas y se conservan.",
                f"Simulation annulée. {len(detected)} images sur {total} sont analysées et conservées.",
            ))
        else:
            wanted = SIMULATION_KEEP_PARTIAL.is_set()
            if frames_dir is not None:
                shutil.rmtree(frames_dir, ignore_errors=True)
            STATE.simulation_videos.pop(slot, None)
            STATE.simulation_sections.pop(slot, None)
            publish(None, operation="cancelled", busy=False, progress=0.0, error=None, message=localized(
                "Simulation abgebrochen. Es war noch kein Bild ausgewertet, es gibt nichts zu behalten.",
                "Simulation cancelled. No image had been analysed yet, so there is nothing to keep.",
                "Simulación cancelada. Aún no se había analizado ninguna imagen; no hay nada que conservar.",
                "Simulation annulée. Aucune image n’était encore analysée, il n’y a rien à conserver.",
            ) if wanted else localized(
                "Simulation abgebrochen. Die Bilder dieses Laufs wurden gelöscht.", "Simulation cancelled. The images of this run were deleted.",
                "Simulación cancelada. Se han eliminado las imágenes de esta ejecución.", "Simulation annulée. Les images de cette exécution ont été supprimées.",
            ))
    except Exception as error:
        if frames_dir is not None:
            shutil.rmtree(frames_dir, ignore_errors=True)
        STATE.simulation_videos.pop(slot, None)
        STATE.simulation_sections.pop(slot, None)
        STATE.append_log(str(error))
        publish(None, operation="error", busy=False, error=str(error), message=localized("Balltracking-Simulation fehlgeschlagen.", "Ball-tracking simulation failed.", "La simulación de seguimiento del balón falló.", "La simulation de suivi du ballon a échoué."))
    finally:
        SIMULATION_KEEP_PARTIAL.clear()


def cancel_simulation(payload: dict) -> dict:
    """Cancel the running simulation; `keep` decides what happens to the frames analysed so far."""
    current = JOBS.snapshot()["current"]
    if not current or current.get("type") != "simulate-ball-tracking":
        raise RuntimeError(localized("Es läuft keine Simulation.", "No simulation is running.", "No hay ninguna simulación en curso.", "Aucune simulation n’est en cours."))
    if payload.get("keep"):
        SIMULATION_KEEP_PARTIAL.set()
    else:
        SIMULATION_KEEP_PARTIAL.clear()
    return JOBS.cancel(str(current["id"]))


def rfdetr_resolution_args(payload: dict) -> list[str]:
    """--resolution for a larger RF-DETR input size; only the sizes the dialog offers are passed on."""
    try:
        resolution = int(payload.get("resolution") or 0)
    except (TypeError, ValueError):
        return []
    return ["--resolution", str(resolution)] if resolution in (640, 768, 896) else []


def cancel_training(payload: dict) -> dict:
    """Cancel the running training; `keep` files the best model of the run so far (default yes)."""
    current = JOBS.snapshot()["current"]
    if not current or current.get("type") not in {"train", "train-batch"}:
        raise RuntimeError(localized("Es läuft kein Training.", "No training is running.", "No hay ningún entrenamiento en curso.", "Aucun entraînement n’est en cours."))
    if payload.get("keep", True):
        TRAINING_KEEP_BEST.set()
    else:
        TRAINING_KEEP_BEST.clear()
    return JOBS.cancel(str(current["id"]))


def stopped_training_model(root: Path, action: str, model: str, since: float) -> str | None:
    """The model a cancelled training was working on: for a batch the step that ran (or that the
    batch marked failed a moment before it was stopped) and saved a best checkpoint in this run."""
    if action == "train":
        return model
    try:
        report = json.loads((root / "batch-training" / "latest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    newest: tuple[float, str] | None = None
    for item in report.get("models", []):
        name = str(item.get("model") or "")
        if item.get("status") not in {"running", "failed"} or not name:
            continue
        times = [path.stat().st_mtime for path in (root / "runs" / name).glob("checkpoint_best_*.pth")] + [0.0]
        if newest is None or max(times) > newest[0]:
            newest = (max(times), name)
    return newest[1] if newest else None


def keep_best_after_cancel(root: Path, action: str, model: str, since: float, executable: Path, worker: Path, language: str, env: dict | None = None) -> str:
    """Runs `ml_worker keep-best` after a cancelled training and returns the message for the user."""
    name = stopped_training_model(root, action, model, since)
    if name is None:
        return localized("Training abgebrochen. Es gab noch kein Modell, das sich übernehmen ließ.", "Training cancelled. There was no model to keep yet.", "Entrenamiento cancelado. Aún no había ningún modelo que conservar.", "Entraînement annulé. Il n’y avait encore aucun modèle à conserver.")
    CANCEL_REQUESTED.clear()
    STATE.update(operation="train", busy=True, progress=0.0, error=None, message=localized("Bestes Modell wird übernommen …", "Keeping the best model …", "Conservando el mejor modelo …", "Conservation du meilleur modèle …"))
    try:
        command = [str(executable), str(worker), "keep-best", "--project", str(root), "--model", name, "--since", f"{since:.0f}", "--language", language]
        result = run_logged(command, env) if env else run_logged(command)
    except WorkerUserError as error:
        return localized("Training abgebrochen. ", "Training cancelled. ", "Entrenamiento cancelado. ", "Entraînement annulé. ") + str(error)
    kept = (result or {}).get("kept")
    return localized(
        f"Training abgebrochen. Das bisher beste Modell ist im Archiv: {kept}.",
        f"Training cancelled. The best model so far is in the library: {kept}.",
        f"Entrenamiento cancelado. El mejor modelo hasta ahora está en la biblioteca: {kept}.",
        f"Entraînement annulé. Le meilleur modèle jusqu’ici est dans la bibliothèque : {kept}.",
    )


def extra_ball_boxes(existing: list[dict], found: list[dict]) -> list[dict]:
    """The balls from a second full-frame look (ml_worker find-extra-balls) that are new: not
    the box the image already carries (or one that mostly covers it) and not twice the same.
    Boxes are {"x", "y", "width", "height", "confidence"} (top left corner and size)."""
    def overlap(a: dict, b: dict) -> float:
        left, top = max(a["x"], b["x"]), max(a["y"], b["y"])
        right, bottom = min(a["x"] + a["width"], b["x"] + b["width"]), min(a["y"] + a["height"], b["y"] + b["height"])
        inside = max(right - left, 0.0) * max(bottom - top, 0.0)
        smaller = min(a["width"] * a["height"], b["width"] * b["height"])
        return inside / smaller if smaller > 0 else 0.0

    kept: list[dict] = []
    for box in sorted(found, key=lambda item: -float(item.get("confidence") or 0.0)):
        if all(overlap(box, other) < 0.3 for other in [*existing, *kept]):
            kept.append(box)
    return kept


def simulation_gaps_to_candidates(payload: dict) -> None:
    """Turn scenes of the last tracking simulation (teachers.tracking_scenes) into review
    candidates. payload["scenes"] lists the scene ids the user chose; without it all gaps
    are taken. A few frames of every chosen scene are copied into the project as candidates:
    - gap: looked at again in a window around the expected position, with a suggested ball
      box where that second look found one, empty otherwise;
    - jump, weak: with the box the detector reported, for the user to confirm or remove;
    - lost: empty.

    This is the only way simulation frames reach the project, and only on request. A video
    that already supplies independent test images is refused: its frames must neither be
    trained on nor change the test."""
    scratch: Path | None = None
    try:
        root = STATE.project_root
        project = STATE.project
        if root is None or project is None:
            raise RuntimeError(localized("Zuerst ein bestehendes Trainingsprojekt öffnen.", "Open an existing training project first.", "Primero abre un proyecto de entrenamiento existente.", "Ouvrez d’abord un projet d’entraînement existant."))
        language = payload.get("language", "de")
        if language not in {"de", "en", "es", "fr"}:
            language = "de"
        slot = simulation_slot(payload)
        simulation = STATE.simulation_b if slot == "b" else STATE.simulation
        video = STATE.simulation_videos.get(slot)
        frames_dir = simulation_frames_dir(root, slot)
        if not simulation or video is None or not frames_dir.is_dir():
            raise RuntimeError(localized("Zuerst ein Video simulieren.", "Simulate a video first.", "Primero simula un vídeo.", "Simulez d’abord une vidéo."))
        video_id = hashlib.sha256(str(video).encode("utf-8")).hexdigest()[:12]
        if any(str(frame.get("videoID")) == video_id and frame.get("heldOut") for frame in project.get("frames", [])):
            raise RuntimeError(localized(
                "Dieses Video liefert bereits unabhängige Testbilder. Seine Bilder dürfen nicht ins Training.",
                "This video already supplies independent test images. Its images must not be trained on.",
                "Este vídeo ya aporta imágenes de prueba independientes. Sus imágenes no deben entrenarse.",
                "Cette vidéo fournit déjà des images de test indépendantes. Ses images ne doivent pas être entraînées.",
            ))
        sim_frames = simulation.get("frames", [])
        scenes = simulation.get("scenes")
        if scenes is None:
            scenes = teachers.tracking_scenes_with_total(sim_frames)[0]
        chosen = payload.get("scenes")
        if chosen is None:
            scenes = [scene for scene in scenes if scene["kind"] == "gap"]
        else:
            wanted = {str(item) for item in chosen} if isinstance(chosen, list) else set()
            scenes = [scene for scene in scenes if scene["id"] in wanted]
        picks = []
        taken: set[int] = set()
        for scene in scenes:
            for pick in scene["picks"]:
                if pick["index"] not in taken and len(picks) < 60:
                    taken.add(pick["index"])
                    picks.append({**pick, "kind": scene["kind"]})
        known_ids = {str(frame.get("id")) for frame in project.get("frames", [])}

        def frame_id(pick: dict) -> str:
            return str(uuid.uuid5(uuid.NAMESPACE_URL, f"ball-gap:{video_id}:{round(float(sim_frames[pick['index']]['timestamp']) * 1000)}"))

        picks = [pick for pick in picks if frame_id(pick) not in known_ids and (frames_dir / Path(pick["file"]).name).is_file()]
        if not picks:
            STATE.update(operation="ready", busy=False, progress=1.0, message=localized(
                "Keine neuen Lücken gefunden, in denen der Ball zwischen zwei Erkennungen fehlt.",
                "No new gaps found where the ball is missing between two detections.",
                "No se encontraron huecos nuevos en los que falte el balón entre dos detecciones.",
                "Aucune nouvelle lacune où le ballon manque entre deux détections.",
            ) if chosen is None else localized(
                "Die gewählten Szenen enthalten keine neuen Bilder; sie sind schon im Projekt.",
                "The chosen scenes contain no new images; they are already in the project.",
                "Las escenas elegidas no contienen imágenes nuevas; ya están en el proyecto.",
                "Les scènes choisies ne contiennent aucune nouvelle image ; elles sont déjà dans le projet.",
            ))
            return
        searches = [pick for pick in picks if pick["kind"] == "gap"]
        venv_python = venv_python_path(ml_venv(root))
        if searches and not venv_python.is_file():
            raise RuntimeError(localized("ML-Umgebung fehlt. Zuerst „ML einrichten“ anklicken.", "The ML environment is missing. Click “Set up ML” first.", "Falta el entorno de ML. Primero haz clic en “Configurar ML”.", "L’environnement ML est manquant. Cliquez d’abord sur « Configurer le ML »."))

        STATE.update(operation="simulation-gaps", busy=True, progress=0.02, error=None, log=[], message=localized(
            f"Suche den Ball in {len(searches)} Lücken-Bildern …", f"Looking for the ball in {len(searches)} gap images …",
            f"Buscando el balón en {len(searches)} imágenes con huecos …", f"Recherche du ballon dans {len(searches)} images de lacunes …",
        ))
        scratch = root / ".runtime" / f"ball-gaps-{slot}.json"
        atomic_json(scratch, [{key: pick[key] for key in ("file", "x", "y", "radius")} for pick in searches])  # type: ignore[arg-type]
        package = str(simulation.get("package") or "").strip()
        found = {"frames": []} if not searches else run_json([
            str(venv_python), str(find_ml_worker()), "recover-ball-gaps",
            "--project", str(root), "--frames-dir", str(frames_dir), "--requests", str(scratch),
            "--model", str(payload.get("model", "nano")), "--language", language,
            *(["--package", package] if package else []),
        ], on_progress=lambda done, total: STATE.update(progress=0.02 + 0.9 * done / max(total, 1)))
        balls = {str(item.get("file")): item.get("ball") for item in found.get("frames", [])}

        # A frame that becomes a training image should show every ball, not only the one the
        # simulation followed: look at each whole frame again for further balls (edge, floor).
        STATE.update(progress=0.5, message=localized(
            f"Prüfe {len(picks)} Bilder auf weitere Bälle …", f"Checking {len(picks)} images for further balls …",
            f"Comprobando {len(picks)} imágenes en busca de más balones …", f"Recherche d’autres ballons dans {len(picks)} images …",
        ))
        extras: dict[str, list[dict]] = {}
        try:
            scratch_all = root / ".runtime" / f"ball-extra-{slot}.json"
            atomic_json(scratch_all, [{"file": pick["file"]} for pick in picks])
            more = run_json([
                str(venv_python), str(find_ml_worker()), "find-extra-balls",
                "--project", str(root), "--frames-dir", str(frames_dir), "--requests", str(scratch_all),
                "--model", str(payload.get("model", "nano")), "--language", language,
                *(["--package", package] if package else []),
            ], on_progress=lambda done, total: STATE.update(progress=0.5 + 0.42 * done / max(total, 1)))
            extras = {str(item.get("file")): item.get("balls") or [] for item in more.get("frames", [])}
        except OperationCancelled:
            raise
        except Exception as error:  # the candidates are still useful without the extra boxes
            STATE.append_log(f"find-extra-balls: {error}")

        backup_project(root, "ball-gaps")
        target_dir = root / "frames"
        target_dir.mkdir(parents=True, exist_ok=True)
        ball_category = "puck" if project.get("sport") == "hockey" else "ball"
        new_frames: list[dict] = []
        recovered = 0
        further = 0
        for pick in picks:
            source = sim_frames[pick["index"]]
            name = Path(pick["file"]).name
            timestamp = float(source.get("timestamp") or 0.0)
            target = target_dir / f"gap-{video_id}-{round(timestamp * 1000):08d}.jpg"
            shutil.copyfile(frames_dir / name, target)
            annotations = []
            ball = balls.get(name)
            reported = pick.get("ball") if pick["kind"] in {"jump", "weak"} else None
            if reported and reported.get("width") and reported.get("height"):
                # the detector's own box (centre and size), for the user to confirm or remove
                ball = {
                    "x": float(reported["x"]) - float(reported["width"]) / 2, "y": float(reported["y"]) - float(reported["height"]) / 2,
                    "width": float(reported["width"]), "height": float(reported["height"]), "confidence": float(reported.get("confidence") or 0.0),
                }
            elif ball:
                recovered += 1
            if ball:
                annotations.append({
                    "id": str(uuid.uuid4()), "category": ball_category,
                    "x": max(float(ball["x"]), 0.0), "y": max(float(ball["y"]), 0.0),
                    "width": max(float(ball["width"]), 1.0), "height": max(float(ball["height"]), 1.0),
                    "confidence": float(ball["confidence"]), "source": "auto",
                })
            for extra in extra_ball_boxes([{key: float(item[key]) for key in ("x", "y", "width", "height")} for item in annotations], extras.get(name, [])):
                annotations.append({
                    "id": str(uuid.uuid4()), "category": ball_category,
                    "x": max(float(extra["x"]), 0.0), "y": max(float(extra["y"]), 0.0),
                    "width": max(float(extra["width"]), 1.0), "height": max(float(extra["height"]), 1.0),
                    "confidence": float(extra["confidence"]), "source": "auto",
                })
                further += 1
            new_frames.append({
                "id": frame_id(pick), "relativePath": f"frames/{target.name}", "videoID": video_id,
                "videoName": video.name, "timestamp": timestamp,
                "width": source.get("width"), "height": source.get("height"),
                "annotations": annotations, "reviewStatus": "candidate", "origin": f"ball-{pick['kind']}",
            })
        project["frames"] = [*project.get("frames", []), *new_frames]
        project["updatedAt"] = utc_now()
        atomic_json(root / "project.json", project)
        if chosen is not None:
            STATE.update(project=project, operation="ready", busy=False, progress=1.0, message=localized(
                f"{len(new_frames)} Bilder aus {len(scenes)} Szenen als Prüfkandidaten übernommen ({len(searches)} aus Lücken, in {recovered} davon wurde der Ball im Ausschnitt gefunden). Sie stehen jetzt in der Bilderliste zur Prüfung." + (f" Dazu {further} weitere Bälle vorgemerkt." if further else ""),
                f"{len(new_frames)} images from {len(scenes)} scenes added as review candidates ({len(searches)} from gaps; the ball was found in the close-up in {recovered} of them). They are now in the image list for review." + (f" {further} further balls were marked as suggestions." if further else ""),
                f"{len(new_frames)} imágenes de {len(scenes)} escenas añadidas como candidatas ({len(searches)} de huecos; el balón se encontró en el recorte en {recovered} de ellas). Ya están en la lista de imágenes para revisarlas." + (f" Se propusieron {further} balones más." if further else ""),
                f"{len(new_frames)} images de {len(scenes)} scènes ajoutées comme candidates ({len(searches)} issues de lacunes ; le ballon a été trouvé dans le recadrage pour {recovered} d’entre elles). Elles sont maintenant dans la liste d’images à vérifier." + (f" {further} autres ballons ont été proposés." if further else ""),
            ))
            return
        STATE.update(project=project, operation="ready", busy=False, progress=1.0, message=localized(
            f"{len(new_frames)} Lücken-Bilder als Prüfkandidaten übernommen, in {recovered} davon wurde der Ball im Ausschnitt gefunden." + (f" Dazu {further} weitere Bälle vorgemerkt." if further else ""),
            f"{len(new_frames)} gap images added as review candidates; the ball was found in the close-up in {recovered} of them." + (f" {further} further balls were marked as suggestions." if further else ""),
            f"{len(new_frames)} imágenes con huecos añadidas como candidatas; el balón se encontró en el recorte en {recovered} de ellas." + (f" Se propusieron {further} balones más." if further else ""),
            f"{len(new_frames)} images de lacunes ajoutées comme candidates ; le ballon a été trouvé dans le recadrage pour {recovered} d’entre elles." + (f" {further} autres ballons ont été proposés." if further else ""),
        ))
    except OperationCancelled:
        STATE.update(operation="cancelled", busy=False, progress=0.0, error=None, message=localized("Abgebrochen. Es wurden keine neuen Bilder übernommen.", "Cancelled. No new images were added.", "Cancelado. No se añadieron imágenes nuevas.", "Annulé. Aucune nouvelle image n’a été ajoutée."))
    except Exception as error:
        STATE.append_log(str(error))
        STATE.update(operation="error", busy=False, error=str(error), message=localized("Lücken konnten nicht übernommen werden.", "The gaps could not be added.", "No se pudieron añadir los huecos.", "Les lacunes n’ont pas pu être ajoutées."))
    finally:
        if scratch is not None:
            scratch.unlink(missing_ok=True)


def ml_setup_target(root: Path, venv: Path) -> Path:
    """"Set up ML" repairs the environment in use. One remembered from another project is
    only reused while it works; a too old one is replaced by the shared one and never
    deleted from the other project."""
    shared = shared_ml_env_dir()
    own = root / ".runtime" / "venv"
    if shared is None or venv in {shared / "venv", own}:
        return venv
    existing = python_version_of(venv_python_path(venv))
    return venv if existing is not None and existing >= MIN_PYTHON else shared / "venv"


def yolo_installed(venv_python: Path) -> bool:
    try:
        return subprocess.run([str(venv_python), "-c", "import importlib.util,sys; sys.exit(0 if importlib.util.find_spec('ultralytics') else 1)"], capture_output=True, timeout=60).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def ensure_yolo(venv_python: Path, license_accepted: bool) -> None:
    """Install Ultralytics into the ML environment, but only after the user accepted AGPL-3.0."""
    if yolo_installed(venv_python):
        return
    if not license_accepted:
        raise RuntimeError(localized(
            "Für YOLO zuerst der AGPL-3.0-Lizenz von Ultralytics zustimmen.",
            "Accept the Ultralytics AGPL-3.0 license first to use YOLO.",
            "Acepta primero la licencia AGPL-3.0 de Ultralytics para usar YOLO.",
            "Acceptez d’abord la licence AGPL-3.0 d’Ultralytics pour utiliser YOLO.",
        ))
    STATE.update(message=localized(
        f"Installiere YOLO (Ultralytics {yolo_training.ULTRALYTICS_VERSION}, AGPL-3.0) …",
        f"Installing YOLO (Ultralytics {yolo_training.ULTRALYTICS_VERSION}, AGPL-3.0) …",
        f"Instalando YOLO (Ultralytics {yolo_training.ULTRALYTICS_VERSION}, AGPL-3.0) …",
        f"Installation de YOLO (Ultralytics {yolo_training.ULTRALYTICS_VERSION}, AGPL-3.0) …",
    ))
    for arguments in yolo_training.INSTALL_ARGS:
        run_logged([str(venv_python), "-m", "pip", "install", *arguments])


def label_import_message(summary: dict, candidates: bool) -> str:
    """One status line for the final JSON of `ml_worker.py import-labels`."""
    images = int(summary.get("imported", 0)) + int(summary.get("matched", 0))
    boxes = int(summary.get("annotations", 0))
    duplicates = int(summary.get("duplicates", 0))
    label_format = str(summary.get("format", "")).upper()
    parts = [localized(
        f"Labels importiert ({label_format}): {images} Bilder, {boxes} Boxen.",
        f"Labels imported ({label_format}): {images} images, {boxes} boxes.",
        f"Etiquetas importadas ({label_format}): {images} imágenes, {boxes} cuadros.",
        f"Annotations importées ({label_format}) : {images} images, {boxes} boîtes.",
    )]
    roles = summary.get("roles") or {}
    if roles:
        parts.append(localized(
            f"Rollen aus dem Reco-Trainer-Datensatz übernommen: {roles.get('train', 0)} Training, {roles.get('valid', 0)} Validierung, {roles.get('test', 0)} Test.",
            f"Roles kept from the Reco Trainer dataset: {roles.get('train', 0)} training, {roles.get('valid', 0)} validation, {roles.get('test', 0)} test.",
            f"Roles conservados del conjunto de Reco Trainer: {roles.get('train', 0)} entrenamiento, {roles.get('valid', 0)} validación, {roles.get('test', 0)} prueba.",
            f"Rôles conservés du jeu Reco Trainer : {roles.get('train', 0)} entraînement, {roles.get('valid', 0)} validation, {roles.get('test', 0)} test.",
        ))
    if candidates and images:
        parts.append(localized("Als Vorschläge in der Prüfwarteschlange.", "Added as suggestions to the review queue.", "Añadidas como sugerencias a la cola de revisión.", "Ajoutées comme suggestions à la file de vérification."))
    if duplicates:
        parts.append(localized(f"{duplicates} bereits vorhanden, übersprungen.", f"{duplicates} already present, skipped.", f"{duplicates} ya presentes, omitidas.", f"{duplicates} déjà présentes, ignorées."))
    skipped = summary.get("skippedClasses") or {}
    if skipped:
        classes = ", ".join(f"{name} ({count})" for name, count in sorted(skipped.items()))
        parts.append(localized(f"Nicht übernommene Klassen: {classes}.", f"Classes not imported: {classes}.", f"Clases no importadas: {classes}.", f"Classes non importées : {classes}."))
    return " ".join(parts)


def augment_paths(root: Path) -> dict | None:
    """The source the Augmentation Studio works on and its work folder inside the project."""
    try:
        current = json.loads((root / "augment" / "current.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return current if current.get("source") and current.get("work") else None


def augment_read_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def augment_select_source(root: Path, language: str) -> dict:
    venv_python = venv_python_path(ml_venv(root))
    if not venv_python.is_file():
        raise RuntimeError(localized("Für das Augmentation Studio zuerst „ML einrichten“ anklicken.", "For the Augmentation Studio, click “Set up ML” first.", "Para Augmentation Studio, pulsa primero «Configurar ML».", "Pour Augmentation Studio, cliquez d’abord sur « Configurer le ML »."))
    source = choose_video_folder(labels=True).resolve()
    scan = run_json([str(venv_python), str(find_ml_worker()), "augment-scan", "--source", str(source), "--language", language])
    work = root / "augment" / hashlib.sha256(str(source).encode("utf-8")).hexdigest()[:12]
    work.mkdir(parents=True, exist_ok=True)
    atomic_json(root / "augment" / "current.json", {"source": str(source), "work": str(work)})
    config = augment_read_json(work / "config.json") or {}
    config.setdefault("roles", scan["roles"])
    atomic_json(work / "config.json", config)
    return scan


def augment_state(root: Path) -> dict:
    """Everything the studio page shows. Instances only with what the gallery needs."""
    studio = augment_paths(root)
    project = load_project(root) or {}
    state: dict = {"source": None, "training": project.get("augmentation")}
    # What the studio needs before "Select source folder" can open a dialog (shown next to the button).
    if not venv_python_path(ml_venv(root)).is_file():
        state["needs"] = "ml"
    if studio is None:
        return state
    work = Path(studio["work"])
    analysis = augment_read_json(work / "analysis.json")
    if analysis:
        analysis["instances"] = [
            {key: item.get(key) for key in ("id", "session", "role", "team", "uncertain", "complete", "image")}
            for item in analysis["instances"] if item["role"] in {"player", "referee"}
        ]
        for session in analysis["sessions"]:
            plate = session["plate"]["files"]
            session["plateFile"] = plate.get("*") or next(iter(plate.values()), None)
            session.pop("plate", None)
            session.pop("sizeMap", None)
            session.pop("tiltMap", None)
    output = work / "output"
    previews = sorted(path.name for path in (output / "preview").glob("*.jpg")) if (output / "preview").is_dir() else []
    done = 0
    if (output / "manifest.jsonl").is_file():
        with (output / "manifest.jsonl").open(encoding="utf-8") as lines:
            done = sum(1 for _ in lines)
    state.update(source=studio["source"], config=augment_read_json(work / "config.json") or {}, analysis=analysis, report=augment_read_json(output / "report.json"), previews=previews, generated=done)
    return state


def augment_file(root: Path, kind: str, name: str) -> Path | None:
    studio = augment_paths(root)
    folder = {"thumb": "cache/thumbs", "plate": "cache/plates", "preview": "output/preview"}.get(kind)
    if studio is None or folder is None or not name:
        return None
    base = (Path(studio["work"]) / folder).resolve()
    target = (base / name).resolve()
    return target if base in target.parents and target.is_file() else None


AUGMENT_CONFIG_KEYS = {
    "variations", "cropShare", "zoom", "outputSize", "seed", "roles", "limits", "jerseyVariation", "yolo", "anonymize",
    "minVisible", "cropMinVisible", "sessionOverrides", "sessionLinks", "teamOverrides", "polygons", "splitOverrides",
}


def augment_save_config(root: Path, changes: dict) -> None:
    studio = augment_paths(root)
    if studio is None:
        raise RuntimeError(localized("Zuerst einen Quellordner wählen.", "Select a source folder first.", "Primero selecciona una carpeta de origen.", "Sélectionnez d’abord un dossier source."))
    path = Path(studio["work"]) / "config.json"
    config = augment_read_json(path) or {}
    config.update({key: value for key, value in changes.items() if key in AUGMENT_CONFIG_KEYS})
    atomic_json(path, config)


def augment_set_training(root: Path, payload: dict) -> None:
    studio = augment_paths(root)
    project = load_project(root)
    if project is None or studio is None:
        raise RuntimeError(localized("Zuerst einen Quellordner wählen.", "Select a source folder first.", "Primero selecciona una carpeta de origen.", "Sélectionnez d’abord un dossier source."))
    mode = payload.get("mode")
    if mode in {"mixed", "real-only"}:
        project["augmentation"] = {"mode": mode, "work": studio["work"], "realWeight": max(1, min(20, int(payload.get("realWeight", 3))))}
    else:
        project.pop("augmentation", None)
    atomic_json(root / "project.json", project)
    STATE.update(project=project)


def job_output_dirs(root: Path, action: str) -> list[Path]:
    """Folders a job writes into; after a cancel, entries it created or rewrote there are removed.
    Training is left out on purpose: its checkpoints are what a later run resumes from."""
    return {
        "export-coreml": [root / "exports" / "coreml"],
        "export-onnx": [root / "exports" / "onnx"],
        "export-reco": [root / "exports" / "reco"],
        "package-model": [root / "exports" / "share"],
        "combine-models": [root / "exports" / "share", root / "models" / "library"],
        "benchmark": [root / "benchmarks" / "runs"],
        "import-labels": [root / "frames" / "imported"],
        "import-model": [root / "models" / "library"],
        "import-onnx": [root / "models" / "library", root / "inbox"],
        "export-dataset": [root / "exports" / "datasets"],
        "download-models": [root / ".runtime" / "models"],
    }.get(action, [])


def export_result_for_ui(root: Path, summary: dict) -> dict:
    """What the export's result window needs; paths are shown, frames held back can be opened."""
    return {
        "kind": "dataset-export", "name": summary.get("name"), "folder": summary.get("folder"), "zip": summary.get("zip"),
        "images": summary.get("images"), "annotations": summary.get("annotations"), "anonymized": summary.get("anonymized"),
        "leftOut": summary.get("leftOut") or 0,
        "models": summary.get("models") or [],
    }


def consistency_message(summary: dict) -> str:
    flagged = len(summary.get("review") or [])
    return localized(
        f"Konsistenzprüfung fertig: {flagged} von {summary.get('checked')} Bildern zur Prüfung markiert.",
        f"Consistency check finished: {flagged} of {summary.get('checked')} images flagged for review.",
        f"Comprobación de coherencia terminada: {flagged} de {summary.get('checked')} imágenes marcadas para revisar.",
        f"Contrôle de cohérence terminé : {flagged} images sur {summary.get('checked')} signalées pour vérification.",
    )


def export_message(summary: dict) -> str:
    held = summary.get("leftOut") or 0
    return localized(
        f"Datensatz exportiert: {summary.get('images')} Bilder, {summary.get('annotations')} Boxen." + (f" {held} Bilder sind nicht dabei." if held else ""),
        f"Dataset exported: {summary.get('images')} images, {summary.get('annotations')} boxes." + (f" {held} images were left out." if held else ""),
        f"Conjunto exportado: {summary.get('images')} imágenes, {summary.get('annotations')} cuadros." + (f" {held} imágenes se quedaron fuera." if held else ""),
        f"Jeu de données exporté : {summary.get('images')} images, {summary.get('annotations')} boîtes." + (f" {held} images ont été laissées de côté." if held else ""),
    )


def pin_new_images_as_test(root: Path, percent: object) -> int:
    """Before a training: set the chosen share of the new images (reviewed since the last training)
    aside as test. They keep that role in every later training. Returns how many were set aside."""
    try:
        percent = int(percent or 0)
    except (TypeError, ValueError):
        return 0
    project = STATE.project
    if percent <= 0 or project is None:
        return 0
    count = dataset_split.pin_new_images_as_test(project.get("frames", []), percent, (project.get("lastTraining") or {}).get("completedAt"))
    if count:
        backup_project(root, "neue-testbilder")
        project["updatedAt"] = utc_now()
        atomic_json(root / "project.json", project)
        STATE.update(project=project)
    return count


def ml_action(action: str, payload: dict) -> None:
    output_dirs: list[Path] = []
    before: dict[Path, float] = {}
    rocm_used = False
    started = time.time()
    executable = worker = None
    language = "de"
    model = "nano"
    try:
        root = STATE.project_root
        if root is None or not (root / "project.json").is_file():
            raise RuntimeError(localized("Zuerst Videos lokal vorbereiten.", "Prepare videos locally first.", "Primero prepara los vídeos localmente.", "Préparez d’abord les vidéos localement."))
        output_dirs = job_output_dirs(root, action)
        before = output_snapshot(output_dirs)
        language = payload.get("language", "de")
        if language not in {"de", "en", "es", "fr"}:
            language = "de"
        if action in {"train", "train-batch"}:
            pin_new_images_as_test(root, payload.get("newTestPercent"))
        model = payload.get("model", "nano")
        if yolo_training.is_variant(model):
            # "model" is the RF-DETR size; an active YOLO model is found through models/active.json.
            model = "nano"
        STATE.update(operation=action, busy=True, progress=0.0, error=None, log=[], message=localized("Lokaler ML-Vorgang startet …", "Local ML operation starting …", "Iniciando la operación local de ML …", "Démarrage de l’opération ML locale …"))
        venv = ml_venv(root)
        venv_python = venv_python_path(venv)
        if action == "setup":
            venv = ml_setup_target(root, venv)
            venv_python = venv_python_path(venv)
            # A venv built earlier with a too-old Python (e.g. macOS's 3.9) can never
            # install rfdetr>=1.9 ("No matching distribution found"): rebuild it.
            if venv_python.is_file():
                existing = python_version_of(venv_python)
                if existing is not None and existing < MIN_PYTHON:
                    STATE.append_log(localized(
                        "Die vorhandene ML-Umgebung nutzt ein zu altes Python und wird neu erstellt.\n",
                        "The existing ML environment uses a Python that is too old and will be recreated.\n",
                        "El entorno ML existente usa un Python demasiado antiguo y se volverá a crear.\n",
                        "L’environnement ML existant utilise un Python trop ancien et va être recréé.\n",
                    ))
                    shutil.rmtree(venv, ignore_errors=True)
            if not venv_python.is_file():
                venv.parent.mkdir(parents=True, exist_ok=True)
                run_logged([str(system_python()), "-m", "venv", str(venv)])
            # Plain `pip install torch` gives a CPU-only wheel on Windows -
            # PyPI only hosts CUDA-enabled torch builds for Linux, Windows
            # needs the dedicated index (pytorch.org/get-started/locally).
            # detect_device()/training already handled CUDA correctly *if*
            # torch itself had it; this is what makes sure it actually does.
            # Guarded by payload["useCuda"] (UI checkbox, default on) so a
            # user who hits trouble with the CUDA install (blocked network,
            # unsupported driver, ...) can opt back into the plain install
            # that always works, just slower.
            use_cuda = bool(payload.get("useCuda", True))
            # cu128, like the SAM 3 environment: cu121 cannot use RTX 50 (Blackwell) cards and
            # stops at torch 2.5. ensure_cuda_torch() below still falls back to cu126 for older cards.
            cuda_index_url = "https://download.pytorch.org/whl/cu128"
            gpu_name = detect_nvidia_gpu_name() if (os.name == "nt" and use_cuda) else None
            if gpu_name:
                STATE.update(message=localized(
                    f"NVIDIA-GPU erkannt ({gpu_name}) - installiere PyTorch mit CUDA-Unterstützung …", f"NVIDIA GPU detected ({gpu_name}) - installing PyTorch with CUDA support …",
                    f"GPU NVIDIA detectada ({gpu_name}) - instalando PyTorch con soporte CUDA …", f"GPU NVIDIA détectée ({gpu_name}) - installation de PyTorch avec support CUDA …",
                ))
                try:
                    run_logged([str(venv_python), "-m", "pip", "install", "--upgrade", "pip"])
                    run_logged([str(venv_python), "-m", "pip", "install", "torch", "--index-url", cuda_index_url])
                except RuntimeError as error:
                    # Not fatal - fall through to the normal install below,
                    # which still produces a working (CPU) setup.
                    STATE.append_log(localized(f"CUDA-PyTorch-Installation fehlgeschlagen, verwende CPU-Version: {error}", f"CUDA PyTorch install failed, using the CPU version instead: {error}", f"Falló la instalación de PyTorch con CUDA, usando la versión de CPU: {error}", f"Échec de l’installation de PyTorch CUDA, utilisation de la version CPU : {error}"))
                    STATE.update(message=localized("CUDA-Installation fehlgeschlagen, richte CPU-Version ein …", "CUDA install failed, setting up the CPU version …", "La instalación de CUDA falló, configurando la versión de CPU …", "L’installation CUDA a échoué, configuration de la version CPU …"))
            run_logged([
                str(venv_python), "-m", "pip", "install", "--upgrade", "pip",
                "rfdetr[train,onnx,coreml]>=1.9.0", "onnxruntime",
                *(["--extra-index-url", cuda_index_url] if gpu_name else []),
            ])
            if wants_directml(gpu_name):
                install_directml_runtime(venv_python)
            if gpu_name:
                ensure_cuda_torch(venv_python)  # an NVIDIA card was found and CUDA asked for
                install_cuda_runtime(venv_python)
            ensure_torch_importable(venv_python)
            # The accelerator label (see non_apple_accelerator()) is cached
            # per venv path - a re-run of setup (e.g. retrying with CUDA
            # switched off, or after fixing a failed CUDA install) just
            # reinstalled the same venv's torch, so any previously cached
            # label for it is now stale.
            _ACCELERATOR_CACHE.pop(str(venv_python), None)
            _ACCELERATOR_CACHE.pop("pre-setup", None)
        else:
            worker = find_ml_worker()
            executable = venv_python
            if action == "import-model":
                package_file = Path(str(payload.get("file", ""))).resolve()
                if not package_file.is_file() or package_file.suffix.lower() != ".recomodel":
                    raise RuntimeError(localized("Das ausgewählte Modellpaket ist nicht verfügbar.", "The selected model package is not available.", "El paquete de modelo seleccionado no está disponible.", "Le paquet de modèle sélectionné n’est pas disponible."))
                # Prefer the venv (not required, unlike train/benchmark
                # below) so validate_model_package_file()'s torch.load(weights_only=True)
                # code-safety scan can actually run when a venv exists; it degrades
                # to checksum-only validation via the system Python otherwise.
                executable = venv_python if venv_python.is_file() else system_python()
                args = ["install-package", "--project", str(root), "--file", str(package_file), "--language", language]
            elif action == "import-onnx":
                onnx_file = Path(str(payload.get("file", ""))).resolve()
                if not onnx_file.is_file() or onnx_file.suffix.lower() != ".onnx":
                    raise RuntimeError(localized("Die ausgewählte ONNX-Datei ist nicht verfügbar.", "The selected ONNX file is not available.", "El archivo ONNX seleccionado no está disponible.", "Le fichier ONNX sélectionné n’est pas disponible."))
                try:
                    input_size = int(payload.get("inputSize") or 640)
                except (TypeError, ValueError):
                    input_size = 640
                # Packaging and installing an ONNX model needs no ML libraries.
                executable = system_python()
                args = [
                    "install-onnx", "--project", str(root), "--file", str(onnx_file),
                    "--name", str(payload.get("name", "")), "--class-names", str(payload.get("classNames", "")),
                    "--input-size", str(input_size), "--license", str(payload.get("license", "")), "--language", language,
                ]
            elif action in {"augment-analyze", "augment-generate"}:
                if not venv_python.is_file():
                    raise RuntimeError(localized("Für das Augmentation Studio zuerst „ML einrichten“ anklicken.", "For the Augmentation Studio, click “Set up ML” first.", "Para Augmentation Studio, pulsa primero «Configurar ML».", "Pour Augmentation Studio, cliquez d’abord sur « Configurer le ML »."))
                studio = augment_paths(root)
                if studio is None:
                    raise RuntimeError(localized("Zuerst einen Quellordner wählen.", "Select a source folder first.", "Primero selecciona una carpeta de origen.", "Sélectionnez d’abord un dossier source."))
                args = [action, "--project", str(root), "--source", studio["source"], "--work", studio["work"], "--language", language]
            elif action == "export-dataset":
                anonymized = bool(payload.get("anonymize"))
                if anonymized and not venv_python.is_file():
                    raise RuntimeError(localized("Für einen anonymisierten Export zuerst „ML einrichten“ anklicken.", "For an anonymized export, click “Set up ML” first.", "Para una exportación anonimizada, primero haz clic en «Configurar ML».", "Pour un export anonymisé, cliquez d’abord sur « Configurer le ML »."))
                # A plain export only copies files and needs no ML libraries.
                executable = venv_python if venv_python.is_file() else system_python()
                formats = [item for item in payload.get("formats") or ["yolo", "coco"] if item in {"yolo", "coco"}] or ["yolo", "coco"]
                args = ["export-dataset", "--project", str(root), "--formats", ",".join(formats), "--app-version", app_version(), "--language", language]
                if anonymized:
                    args.append("--draft")
                if payload.get("zip", True):
                    args.append("--zip")
            elif action == "download-models":
                ids = [str(item) for item in payload.get("ids") or [] if re.fullmatch(r"[a-z0-9-]{1,60}", str(item))]
                if not ids:
                    raise RuntimeError(localized("Keine Modelle ausgewählt.", "No models selected.", "No se seleccionó ningún modelo.", "Aucun modèle sélectionné."))
                # Plain downloads need only the standard library; Hugging Face models need
                # huggingface_hub from the ML environment.
                registry = {entry["id"]: entry for entry in model_registry_snapshot(None)}
                needs_hub = any(registry.get(item, {}).get("source", "").startswith("https://huggingface.co/") for item in ids)
                executable = venv_python if needs_hub and venv_python.is_file() else system_python()
                args = ["download-models", "--project", str(root), "--ids", ",".join(ids), "--language", language]
            elif action == "import-labels":
                source = Path(str(payload.get("source", ""))).resolve()
                if not source.is_dir():
                    raise RuntimeError(localized("Der ausgewählte Ordner ist nicht verfügbar.", "The selected folder is not available.", "La carpeta seleccionada no está disponible.", "Le dossier sélectionné n’est pas disponible."))
                # Standard library only - the system Python is enough, no ML environment needed.
                executable = system_python()
                args = ["import-labels", "--project", str(root), "--source", str(source), "--format", "auto", "--language", language]
                if isinstance(payload.get("classChoice"), dict):
                    args += ["--class-choice", json.dumps(payload["classChoice"], ensure_ascii=False)]
                if payload.get("candidates"):
                    args.append("--candidates")
                if payload.get("includeUnlabelled"):
                    args.append("--include-unlabelled")
            elif action == "hub-install":
                executable = venv_python if venv_python.is_file() else system_python()
                if str(payload.get("size", "")).startswith("yolo-"):
                    # A YOLO26 model is AGPL-3.0 and is rebuilt with Ultralytics: agree first, install if needed.
                    if payload.get("yoloLicenseAccepted") is not True:
                        raise RuntimeError(localized("Für ein YOLO-Modell zuerst der AGPL-3.0-Lizenz zustimmen.", "Agree to the AGPL-3.0 license first to use a YOLO model.", "Acepta primero la licencia AGPL-3.0 para usar un modelo YOLO.", "Acceptez d’abord la licence AGPL-3.0 pour utiliser un modèle YOLO."))
                    ensure_yolo(venv_python, True)
                args = ["hub-install", "--project", str(root), "--size", str(payload.get("size", "")), "--id", str(payload.get("id", "")), "--language", language]
            elif action == "hub-share":
                executable = venv_python if venv_python.is_file() else system_python()
                args = ["hub-share", "--project", str(root), "--package", str(payload.get("packageID", "")), "--name", str(payload.get("name", "")), "--description", str(payload.get("description", "")), "--version", str(payload.get("version", "1.0.0")), "--camera", str(payload.get("camera", "")), "--venue", str(payload.get("venue", "")), "--games", str(int(payload.get("games", 0))), "--trainer-version", str(payload.get("trainerVersion", "")), "--language", language]
                if payload.get("rightsConfirmed") is True:
                    args.append("--rights-confirmed")
                if payload.get("yoloLicenseAccepted") is True:
                    ensure_yolo(venv_python, True)
            elif action == "package-model":
                executable = venv_python if venv_python.is_file() else system_python()
                args = ["package", "--project", str(root), "--model", model, "--name", str(payload.get("name", "")), "--language", language]
            elif action == "combine-models":
                executable = venv_python if venv_python.is_file() else system_python()
                members = payload.get("members") or []
                if not isinstance(members, list) or not members:
                    raise RuntimeError(localized("Mindestens zwei Modelle für ein kombiniertes Modell auswählen.", "Select at least two models for a combined model.", "Selecciona al menos dos modelos para un modelo combinado.", "Sélectionnez au moins deux modèles pour un modèle combiné."))
                member_args = []
                for member in members:
                    package_id = str((member or {}).get("packageID", ""))
                    categories = (member or {}).get("categories") or []
                    if not package_id or not isinstance(categories, list) or not categories:
                        raise RuntimeError(localized("Ungültige Kategorie-Zuordnung für ein kombiniertes Modell.", "Invalid category assignment for a combined model.", "Asignación de categorías no válida para un modelo combinado.", "Attribution de catégories non valide pour un modèle combiné."))
                    member_args.extend(["--member", f"{package_id}:{','.join(str(category) for category in categories)}"])
                args = ["combine-models", "--project", str(root), *member_args, "--name", str(payload.get("name", "")), "--language", language]
            elif action in {"activate-model", "rename-model", "delete-model"}:
                executable = system_python()
                package_id = str(payload.get("packageID", ""))
                args = [action, "--project", str(root), "--package-id", package_id, "--language", language]
                if action == "rename-model":
                    args.extend(["--name", str(payload.get("name", ""))])
            elif not venv_python.is_file():
                raise RuntimeError(localized("ML-Umgebung fehlt. Zuerst „ML einrichten“ anklicken.", "The ML environment is missing. Click “Set up ML” first.", "Falta el entorno de ML. Primero haz clic en “Configurar ML”.", "L’environnement ML est manquant. Cliquez d’abord sur « Configurer le ML »."))
            elif action == "benchmark":
                threshold = min(0.95, max(0.01, float(payload.get("threshold", 0.05))))
                args = ["benchmark", "--project", str(root), "--threshold", str(threshold), "--language", language]
            elif action == "train":
                backup_project(root, "training")
                args = ["train", "--project", str(root), "--model", model, "--epochs", str(int(payload.get("epochs", 20))), "--language", language]
                args += rfdetr_resolution_args(payload)
                executable, rocm_used = rocm_training_executable(executable)
                if payload.get("freshStart"):
                    args.append("--fresh-start")
                fraction = payload.get("anonymizeFraction")
                if isinstance(fraction, (int, float)) and 0 < fraction <= 0.5:
                    args += ["--anonymize-fraction", f"{float(fraction):.2f}"]
            elif action == "train-batch":
                models = [item for item in payload.get("models") or [] if item in {"nano", "small", "medium", "large"} or yolo_training.is_variant(item)]
                if not models:
                    raise RuntimeError(localized("Mindestens ein Modell auswählen.", "Select at least one model.", "Selecciona al menos un modelo.", "Sélectionnez au moins un modèle."))
                rocm_python = None
                if any(yolo_training.is_variant(item) for item in models):
                    ensure_yolo(venv_python, bool(payload.get("yoloLicenseAccepted")))
                    rocm_python = amd_training.training_python(rocm_folder()) if rocm_status() else None
                    if rocm_python is not None and ensure_yolo_rocm(rocm_python):
                        # YOLO is in the AMD environment too: the whole batch trains on the card.
                        rocm_python = None
                        executable, rocm_used = rocm_training_executable(executable)
                    elif all(yolo_training.is_variant(item) for item in models):
                        rocm_python = None
                    # Otherwise the batch runs in the normal environment and starts just the
                    # RF-DETR models with the AMD environment's Python.
                else:
                    executable, rocm_used = rocm_training_executable(executable)
                backup_project(root, "training")
                args = ["train-batch", "--project", str(root), "--models", ",".join(models), "--epochs", str(max(1, min(500, int(payload.get("epochs", 100))))), "--patience", str(max(3, min(50, int(payload.get("patience", 10))))), "--language", language]
                if rocm_python is not None:
                    args += ["--rfdetr-python", str(rocm_python)]
                if payload.get("autoEpochs"):
                    args.append("--auto-epochs")
                if payload.get("freshStart"):
                    args.append("--fresh-start")
                if payload.get("sweep"):
                    args.append("--sweep")
                args += rfdetr_resolution_args(payload)
                if any(yolo_training.is_variant(item) for item in models):
                    image_size = int(payload.get("imageSize") or 640)
                    args += ["--image-size", str(image_size if image_size in yolo_training.IMAGE_SIZES else 640)]
                fraction = payload.get("anonymizeFraction")
                if isinstance(fraction, (int, float)) and 0 < fraction <= 0.5:
                    args += ["--anonymize-fraction", f"{float(fraction):.2f}"]
            elif action == "export-coreml":
                args = ["export", "--project", str(root), "--model", model, "--format", "coreml", "--language", language]
            elif action == "export-onnx":
                args = ["export", "--project", str(root), "--model", model, "--format", "onnx", "--language", language]
            elif action == "export-reco":
                classes = [str(item) for item in (payload.get("classes") or ["ball"]) if str(item).strip()]
                args = ["export-reco", "--project", str(root), "--package", str(payload.get("packageID", "")), "--classes", ",".join(classes) or "ball", "--language", language]
            elif action == "consistency-check":
                iou = min(0.9, max(0.1, float(payload.get("iou", 0.5))))
                sample = min(0.5, max(0.0, float(payload.get("sample", 0.05))))
                args = ["consistency-check", "--project", str(root), "--iou", f"{iou:.2f}", "--sample", f"{sample:.2f}", "--tier", tier_argument(payload), "--language", language]
                if payload.get("vlm"):
                    args += ["--vlm", "--vlm-model", "qwen3.5-9b-vlm" if payload.get("vlmModel") == "qwen3.5-9b-vlm" else "qwen3.5-4b-vlm"]
            elif action == "consistency-suggest":
                backup_project(root, "konsistenz-vorschlaege")
                args = ["consistency-suggest", "--project", str(root), "--tier", tier_argument(payload), "--language", language]
            elif action == "refine-boxes":
                backup_project(root, "boxen")
                args = ["refine-boxes", "--project", str(root), "--language", language, "--tier", tier_argument(payload)]
                if payload.get("refineMethod") in {"sam2", "opencv"}:
                    args += ["--method", str(payload["refineMethod"])]
            else:
                raise RuntimeError(localized("Unbekannter ML-Vorgang.", "Unknown ML operation.", "Operación de ML desconocida.", "Opération ML inconnue."))
            if action == "import-labels":
                summary = run_json([str(executable), str(worker), *args], on_progress=lambda done, total: STATE.update(progress=min(done / max(total, 1), 0.99)))
                message = working_folder_images_message(summary) if summary.get("unlabelled") else label_import_message(summary, bool(payload.get("candidates")))
                STATE.append_log(message)
                STATE.update(project=load_project(root), folder_empty=False, operation="ready", busy=False, progress=1.0, message=message)
                return
            command = [str(executable), str(worker), *args]
            result = run_logged(command, rocm_training_env()) if rocm_used else run_logged(command)
            if rocm_used:
                remember_rocm_problem(None)
            if action == "train-batch" and result and result.get("done", 0) < result.get("total", 0):
                failed = result["total"] - result["done"]
                STATE.update(project=load_project(root), operation="ready", busy=False, progress=1.0, message=localized(
                    f"Training beendet: {failed} von {result['total']} Modellen nicht fertig geworden. Der Grund steht im Bericht und im Protokoll.",
                    f"Training finished: {failed} of {result['total']} models did not finish. The report and the log name the reason.",
                    f"Entrenamiento terminado: {failed} de {result['total']} modelos no terminaron. El motivo está en el informe y en el registro.",
                    f"Entraînement terminé : {failed} modèles sur {result['total']} n’ont pas abouti. La raison figure dans le rapport et le journal.",
                ))
                return
            if action == "consistency-suggest" and result:
                STATE.update(project=load_project(root), operation="ready", busy=False, progress=1.0, message=localized(
                    f"Vorschläge für {result.get('suggestions')} von {result.get('checked')} markierten Bildern berechnet.",
                    f"Suggestions computed for {result.get('suggestions')} of {result.get('checked')} flagged images.",
                    f"Sugerencias calculadas para {result.get('suggestions')} de {result.get('checked')} imágenes marcadas.",
                    f"Suggestions calculées pour {result.get('suggestions')} images signalées sur {result.get('checked')}.",
                ))
                return
            if action == "consistency-check" and result:
                STATE.update(result={"kind": "consistency", **result}, project=load_project(root), operation="ready", busy=False, progress=1.0, message=consistency_message(result))
                return
            if action == "export-dataset" and result:
                STATE.update(result=export_result_for_ui(root, result), message=export_message(result))
                STATE.update(project=load_project(root), operation="ready", busy=False, progress=1.0)
                return
        project = load_project(root)
        STATE.update(project=project, operation="ready", busy=False, progress=1.0, message=localized("Lokaler Vorgang abgeschlossen.", "Local operation completed.", "Operación local completada.", "Opération locale terminée."))
    except OperationCancelled:
        remove_job_outputs(output_dirs, before)
        message = cancelled_message(action)
        root = STATE.project_root
        if action in {"train", "train-batch"} and TRAINING_KEEP_BEST.is_set() and root and executable and worker:
            try:
                message = keep_best_after_cancel(root, action, str(payload.get("model") or model), started, Path(executable), Path(worker), language, rocm_training_env() if rocm_used else None)
            except OperationCancelled:
                message = cancelled_message(action)
            except Exception as error:  # the training stays cancelled; say why nothing was kept
                message = localized("Training abgebrochen. Das beste Modell ließ sich nicht übernehmen: ", "Training cancelled. The best model could not be kept: ", "Entrenamiento cancelado. No se pudo conservar el mejor modelo: ", "Entraînement annulé. Le meilleur modèle n’a pas pu être conservé : ") + str(error)
        TRAINING_KEEP_BEST.clear()
        STATE.append_log(message)
        STATE.update(project=load_project(root) if root else STATE.project, operation="cancelled", busy=False, progress=0.0, error=None, message=message)
    except Exception as error:
        STATE.append_log(str(error))
        if rocm_used and not (LAST_USER_ERROR["message"] and LAST_USER_ERROR["message"] in str(error)):
            remember_rocm_problem(str(error))
            error = RuntimeError(f"{error}\n\n" + localized(
                "Das Training auf der AMD-Karte ist abgebrochen. Zum Trainieren auf der CPU „Auf der AMD-Karte trainieren“ ausschalten und erneut starten.",
                "Training on the AMD card stopped. To train on the CPU, switch off “Train on the AMD card” and start again.",
                "El entrenamiento en la tarjeta AMD se detuvo. Para entrenar en la CPU, desactiva «Entrenar en la tarjeta AMD» y vuelve a empezar.",
                "L’entraînement sur la carte AMD s’est arrêté. Pour entraîner sur le CPU, désactivez « Entraîner sur la carte AMD » et relancez.",
            ))
        STATE.update(operation="error", busy=False, error=str(error), message=localized("Lokaler ML-Vorgang fehlgeschlagen.", "Local ML operation failed.", "La operación local de ML falló.", "L’opération ML locale a échoué."))


MAX_FIELD_POINTS = 32


def outline_self_intersects(points: list[list[float]]) -> bool:
    """True when two non-neighbouring edges of the closed outline cross (points clicked
    out of order); such an outline has no clear inside."""
    def orientation(a, b, c) -> float:
        return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])

    count = len(points)
    edges = [(points[index], points[(index + 1) % count]) for index in range(count)]
    for first in range(count):
        for second in range(first + 1, count):
            if second == first + 1 or (first == 0 and second == count - 1):
                continue  # neighbours share a point
            (a, b), (c, d) = edges[first], edges[second]
            d1, d2 = orientation(c, d, a), orientation(c, d, b)
            d3, d4 = orientation(a, b, c), orientation(a, b, d)
            if d1 * d2 < 0 and d3 * d4 < 0:
                return True
    return False


def save_field_geometry(payload: dict) -> None:
    """Store the marked field outline in project.json, in the shape
    mark_existing_frames hands to the labeling run: at least four fractional (0..1) image
    points joined by straight lines. No real sizes are needed.

    payload["video"] names the video (camera position) the outline belongs to;
    payload["applyToAll"] stores it for every video of the project. Without a video
    (an older client) it applies to all videos, as the single outline used to."""
    root = STATE.project_root
    project = STATE.project
    if root is None or project is None:
        raise RuntimeError(localized("Kein lokales Projekt geöffnet.", "No local project is open.", "No hay ningún proyecto local abierto.", "Aucun projet local n’est ouvert."))
    if payload.get("remove"):
        remove_field_geometry(root, project, payload)
        return
    invalid = localized("Ungültige Spielfeld-Angaben.", "Invalid field boundaries.", "Límites del campo no válidos.", "Limites du terrain non valides.")
    try:
        corners = [[float(point[0]), float(point[1])] for point in payload.get("corners") or []]
    except (TypeError, ValueError, IndexError):
        raise RuntimeError(invalid) from None
    finite = all(math.isfinite(value) for point in corners for value in point)
    if not 4 <= len(corners) <= MAX_FIELD_POINTS or not finite or any(not 0.0 <= value <= 1.0 for point in corners for value in point):
        raise RuntimeError(invalid)
    if outline_self_intersects(corners):
        raise RuntimeError(localized(
            "Die Kanten des Spielfelds kreuzen sich. Bitte die Punkte der Reihe nach am Rand entlang setzen.",
            "The field's edges cross each other. Please place the points in order along the edge.",
            "Los bordes del campo se cruzan. Coloca los puntos en orden a lo largo del borde.",
            "Les bords du terrain se croisent. Placez les points dans l’ordre le long du bord.",
        ))
    backup_project(root, "spielfeld")
    videos = field_geometry.project_videos(project)
    video = payload.get("video")
    if not videos:
        project["fieldGeometry"] = {"corners": corners}  # no video yet: the default for the first ones
    elif payload.get("applyToAll") or video is None:
        field_geometry.set_geometry(project, videos, {"corners": corners})
    else:
        if str(video) not in videos:
            raise RuntimeError(localized("Unbekanntes Video.", "Unknown video.", "Vídeo desconocido.", "Vidéo inconnue."))
        field_geometry.set_geometry(project, [str(video)], {"corners": corners})
    project["updatedAt"] = utc_now()
    atomic_json(root / "project.json", project)
    STATE.update(project=project, message=localized("Spielfeld lokal gespeichert.", "Field boundaries saved locally.", "Límites del campo guardados localmente.", "Limites du terrain enregistrées localement."))


def remove_field_geometry(root: Path, project: dict, payload: dict) -> None:
    """Delete the field outline of one video, or of all with applyToAll (backup first)."""
    videos = field_geometry.project_videos(project)
    video = payload.get("video")
    if videos and not payload.get("applyToAll") and video is not None and str(video) not in videos:
        raise RuntimeError(localized("Unbekanntes Video.", "Unknown video.", "Vídeo desconocido.", "Vidéo inconnue."))
    backup_project(root, "spielfeld-entfernt")
    field_geometry.clear_geometry(project, None if not videos or payload.get("applyToAll") or video is None else [str(video)])
    project["updatedAt"] = utc_now()
    atomic_json(root / "project.json", project)
    STATE.update(project=project, message=localized("Spielfeldgrenze entfernt.", "Field boundary removed.", "Límite del campo eliminado.", "Limite du terrain supprimée."))


def reveal_training_folder(export_name: str | None = None) -> None:
    """Open the project's visible training folder in the system file manager
    (the web counterpart of the Mac app's "Show training folder"), or one dataset export."""
    root = STATE.project_root
    if root is None:
        raise RuntimeError(localized("Zuerst einen Arbeitsordner auswählen.", "Select a working folder first.", "Primero selecciona una carpeta de trabajo.", "Sélectionnez d’abord un dossier de travail."))
    if Path("/.dockerenv").exists():
        raise RuntimeError(localized(
            "Im Docker-Container kann kein Ordner geöffnet werden. Der Ordner „Reco Training“ liegt im eingebundenen Arbeitsordner.",
            "A folder cannot be opened from inside the Docker container. The “Reco Training” folder is inside the mounted working folder.",
            "No se puede abrir una carpeta desde el contenedor de Docker. La carpeta «Reco Training» está dentro de la carpeta de trabajo montada.",
            "Impossible d’ouvrir un dossier depuis le conteneur Docker. Le dossier « Reco Training » se trouve dans le dossier de travail monté.",
        ))
    visible = root.parent / "Reco Training"
    target = visible if visible.exists() else root
    if export_name is not None:
        exports = (root / "exports" / "datasets").resolve()
        target = (exports / export_name).resolve()
        if exports not in target.parents or not target.is_dir():
            raise RuntimeError(localized("Der Export wurde nicht gefunden.", "The export was not found.", "No se encontró la exportación.", "L’export est introuvable."))
    target.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        os.startfile(str(target))  # type: ignore[attr-defined]
        return
    opener = "open" if sys.platform == "darwin" else shutil.which("xdg-open")
    if not opener:
        raise RuntimeError(localized(
            "Kein Dateimanager gefunden (xdg-open fehlt).", "No file manager found (xdg-open is missing).",
            "No se encontró un gestor de archivos (falta xdg-open).", "Aucun gestionnaire de fichiers trouvé (xdg-open manquant).",
        ))
    subprocess.Popen([opener, str(target)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def clean_annotations(project: dict, annotations: list) -> list[dict]:
    allowed = set(SPORT_CATEGORIES.get(project.get("sport"), []))
    clean = []
    for annotation in annotations:
        if not isinstance(annotation, dict):
            continue
        category = str(annotation.get("category", ""))
        if category not in allowed:
            continue
        clean.append({
            "id": str(annotation.get("id") or uuid.uuid4()), "category": category,
            "x": max(0.0, float(annotation.get("x", 0))), "y": max(0.0, float(annotation.get("y", 0))),
            "width": max(1.0, float(annotation.get("width", 1))), "height": max(1.0, float(annotation.get("height", 1))),
            "confidence": annotation.get("confidence"), "source": str(annotation.get("source", "manual")),
        })
    return clean


CONSISTENCY_DECISIONS = {"accept", "reject", "edited"}


def review_consistency_frame(payload: dict) -> None:
    """One decision in the step-by-step review of consistency-check flags: "accept" stores
    the suggested boxes the UI sends, "edited" keeps the boxes as corrected by hand, "reject"
    keeps the boxes unchanged. In every case the frame's flags and suggestion are cleared and
    the decision is recorded, so the frame leaves the review list. Deleting an image goes
    through /api/remove-frame."""
    root = STATE.project_root
    project = STATE.project
    if root is None or project is None:
        raise RuntimeError(localized("Kein lokales Projekt geöffnet.", "No local project is open.", "No hay ningún proyecto local abierto.", "Aucun projet local n’est ouvert."))
    if STATE.busy:
        raise RuntimeError(localized(
            "Bitte warten, bis der laufende Vorgang fertig ist.", "Please wait until the running operation has finished.",
            "Espera a que termine la operación en curso.", "Veuillez attendre la fin de l’opération en cours.",
        ))
    decision = str(payload.get("decision", ""))
    if decision not in CONSISTENCY_DECISIONS:
        raise RuntimeError(localized("Unbekannte Entscheidung.", "Unknown decision.", "Decisión desconocida.", "Décision inconnue."))
    frame_id = str(payload.get("frameId", ""))
    frame = next((item for item in project.get("frames", []) if item.get("id") == frame_id), None)
    if frame is None:
        raise RuntimeError(localized("Frame wurde nicht gefunden.", "Frame was not found.", "No se encontró el fotograma.", "L’image est introuvable."))
    annotations = payload.get("annotations")
    changed = decision == "accept" and isinstance(annotations, list)
    if changed:
        backup_project(root, "konsistenz")
        frame["annotations"] = clean_annotations(project, annotations)
    flags = frame.pop("reviewFlags", None) or []
    frame.pop("consistencySuggestion", None)
    frame["consistencyReview"] = {"decision": decision, "flags": flags, "at": utc_now()}
    project["updatedAt"] = utc_now()
    atomic_json(root / "project.json", project)
    remaining = sum(1 for item in project.get("frames", []) if item.get("reviewFlags"))
    STATE.update(project=project, message=localized(
        f"Entscheidung gespeichert. Noch {remaining} Bilder zu prüfen.", f"Decision saved. {remaining} images left to review.",
        f"Decisión guardada. Quedan {remaining} imágenes por revisar.", f"Décision enregistrée. Encore {remaining} images à vérifier.",
    ))


def save_annotations(payload: dict) -> None:
    root = STATE.project_root
    project = STATE.project
    if root is None or project is None:
        raise RuntimeError(localized("Kein lokales Projekt geöffnet.", "No local project is open.", "No hay ningún proyecto local abierto.", "Aucun projet local n’est ouvert."))
    frame_id = str(payload.get("frameId", ""))
    annotations = payload.get("annotations")
    if not isinstance(annotations, list):
        raise RuntimeError(localized("Ungültige Markierungen.", "Invalid annotations.", "Anotaciones no válidas.", "Annotations non valides."))
    frame = next((item for item in project.get("frames", []) if item.get("id") == frame_id), None)
    if frame is None:
        raise RuntimeError(localized("Frame wurde nicht gefunden.", "Frame was not found.", "No se encontró el fotograma.", "L’image est introuvable."))
    backup_project(root, "markierung")
    clean = clean_annotations(project, annotations)
    frame["annotations"] = clean
    # "Image is empty": a frame without boxes only trains when this was said (see ml_worker.trains_on).
    if clean or payload.get("emptyConfirmed") is False:
        frame.pop("emptyConfirmed", None)
    elif payload.get("emptyConfirmed") is True:
        frame["emptyConfirmed"] = True
    project["updatedAt"] = utc_now()
    atomic_json(root / "project.json", project)
    STATE.update(project=project, message=localized(
        f"{len(clean)} Markierungen lokal gespeichert.", f"{len(clean)} annotations saved locally.",
        f"{len(clean)} anotaciones guardadas localmente.", f"{len(clean)} annotations enregistrées localement.",
    ))


def remove_training_frame(payload: dict) -> None:
    """Remove one derived training image without ever touching a source video."""
    root = STATE.project_root
    project = STATE.project
    if root is None or project is None:
        raise RuntimeError(localized("Kein lokales Projekt geöffnet.", "No local project is open.", "No hay ningún proyecto local abierto.", "Aucun projet local n’est ouvert."))
    frame_id = str(payload.get("frameId", ""))
    frames = project.get("frames", [])
    index = next((number for number, item in enumerate(frames) if str(item.get("id")) == frame_id), None)
    if index is None:
        raise RuntimeError(localized("Frame wurde nicht gefunden.", "Frame was not found.", "No se encontró el fotograma.", "L’image est introuvable."))
    frame = frames[index]
    is_candidate = frame.get("reviewStatus") == "candidate"
    target = (root / str(frame.get("relativePath", ""))).resolve()
    frames_root = (root / "frames").resolve()
    if frames_root not in target.parents:
        raise RuntimeError(localized("Ungültiger Frame-Pfad.", "Invalid frame path.", "Ruta de fotograma no válida.", "Chemin d’image non valide."))

    backup_project(root, "bild-entfernt")
    target.unlink(missing_ok=True)
    for split in ("train", "valid", "test"):
        (root / "dataset" / split / target.name).unlink(missing_ok=True)
    frames.pop(index)
    project["updatedAt"] = utc_now()
    atomic_json(root / "project.json", project)

    # A frozen benchmark no longer represents the current image set.
    benchmark_invalidated = False
    if not is_candidate:
        for name in ("ground-truth.json", "latest.json"):
            benchmark_file = root / "benchmarks" / name
            if benchmark_file.is_file():
                benchmark_file.unlink()
                benchmark_invalidated = True
    message = localized(
        "Trainingsbild lokal entfernt. Das Quellvideo bleibt unverändert.", "Training image removed locally. The source video remains unchanged.",
        "Imagen de entrenamiento eliminada localmente. El vídeo de origen no cambia.", "Image d’entraînement supprimée localement. La vidéo source reste inchangée.",
    )
    if benchmark_invalidated:
        message += " " + localized(
            "Die Benchmark-Referenz muss neu festgelegt werden.", "The benchmark reference must be frozen again.",
            "Hay que volver a fijar la referencia de comparación.", "La référence de comparaison doit être refigée.",
        )
    STATE.update(project=project, message=message)


def remove_unlabelled_frames(payload: dict) -> None:
    """Remove the training images the UI lists as "not in training because nobody labelled them":
    no boxes, not confirmed as empty, not a review candidate, not the independent test. The UI
    sends the ids; every one is checked again here, anything that does not fit is kept. Only
    derived images are deleted, never a source video."""
    root = STATE.project_root
    project = STATE.project
    if root is None or project is None:
        raise RuntimeError(localized("Kein lokales Projekt geöffnet.", "No local project is open.", "No hay ningún proyecto local abierto.", "Aucun projet local n’est ouvert."))
    ids = payload.get("frameIds")
    if not isinstance(ids, list):
        raise RuntimeError(localized("Ungültige Bildliste.", "Invalid image list.", "Lista de imágenes no válida.", "Liste d’images non valide."))
    wanted = {str(item) for item in ids}
    frames = project.get("frames", [])
    frames_root = (root / "frames").resolve()
    doomed = []
    for frame in frames:
        if str(frame.get("id")) not in wanted:
            continue
        if frame.get("annotations") or frame.get("emptyConfirmed") or frame.get("reviewStatus") == "candidate" or frame.get("heldOut"):
            continue
        target = (root / str(frame.get("relativePath", ""))).resolve()
        if frames_root not in target.parents:
            continue
        doomed.append((frame, target))
    if doomed:
        backup_project(root, "bilder-entfernt")
        for frame, target in doomed:
            target.unlink(missing_ok=True)
            for split in ("train", "valid", "test"):
                (root / "dataset" / split / target.name).unlink(missing_ok=True)
        gone = {id(frame) for frame, _ in doomed}
        project["frames"] = [frame for frame in frames if id(frame) not in gone]
        project["updatedAt"] = utc_now()
        atomic_json(root / "project.json", project)
        for name in ("ground-truth.json", "latest.json"):
            (root / "benchmarks" / name).unlink(missing_ok=True)
    count = len(doomed)
    STATE.update(project=project, message=localized(
        f"{count} Bilder ohne Markierung lokal entfernt. Die Quellvideos bleiben unverändert.", f"{count} unlabelled images removed locally. The source videos remain unchanged.",
        f"{count} imágenes sin marcar eliminadas localmente. Los vídeos de origen no cambian.", f"{count} images sans annotation supprimées localement. Les vidéos sources restent inchangées.",
    ))


def set_video_role(payload: dict) -> None:
    """Choose which role a whole video has in the next training: train, valid, test, or "auto" to
    let the app decide again. Stored in project.json as videoRoles {videoID: role}."""
    root = STATE.project_root
    project = STATE.project
    if root is None or project is None:
        raise RuntimeError(localized("Kein lokales Projekt geöffnet.", "No local project is open.", "No hay ningún proyecto local abierto.", "Aucun projet local n’est ouvert."))
    video_id = str(payload.get("videoID", ""))
    role = str(payload.get("role", ""))
    if role not in {*dataset_split.ROLES, "auto"}:
        raise RuntimeError(localized("Unbekannte Rolle.", "Unknown role.", "Rol desconocido.", "Rôle inconnu."))
    known = {str(frame.get("videoID")) for frame in project.get("frames", []) if not dataset_split.is_imported_frame(frame) and not frame.get("heldOut")}
    if video_id not in known:
        raise RuntimeError(localized("Dieses Video gehört nicht zum Training.", "This video is not part of the training.", "Este vídeo no forma parte del entrenamiento.", "Cette vidéo ne fait pas partie de l’entraînement."))
    roles = dict(project.get("videoRoles") or {})
    if role == "auto":
        roles.pop(video_id, None)
    else:
        roles[video_id] = role
    backup_project(root, "video-rolle")
    if roles:
        project["videoRoles"] = roles
    else:
        project.pop("videoRoles", None)
    project["updatedAt"] = utc_now()
    atomic_json(root / "project.json", project)
    STATE.update(project=project)


def review_candidate(payload: dict) -> None:
    root = STATE.project_root
    project = STATE.project
    if root is None or project is None:
        raise RuntimeError(localized("Kein lokales Projekt geöffnet.", "No local project is open.", "No hay ningún proyecto local abierto.", "Aucun projet local n’est ouvert."))
    frame_id = str(payload.get("frameId", ""))
    decision = str(payload.get("decision", ""))
    frame = next((item for item in project.get("frames", []) if str(item.get("id")) == frame_id), None)
    if frame is None or frame.get("reviewStatus") != "candidate":
        raise RuntimeError(localized("Prüfkandidat wurde nicht gefunden.", "Review candidate was not found.", "No se encontró el candidato de revisión.", "Le candidat de révision est introuvable."))
    target = str(payload.get("category") or "ball")
    if decision == "ball":
        matching = [item for item in frame.get("annotations", []) if item.get("category") == target]
        if not matching:
            raise RuntimeError(localized("Zuerst eine passende Ball-Box einzeichnen oder korrigieren.", "Draw or correct a matching ball box first.", "Primero dibuja o corrige un cuadro de balón adecuado.", "Dessinez ou corrigez d’abord une boîte de ballon adaptée."))
        for annotation in matching:
            annotation["source"] = "manual"
    elif decision == "no-ball":
        frame["annotations"] = [item for item in frame.get("annotations", []) if item.get("category") != target]
    elif decision == "confirm":
        # Held-out/independent-validation frames can carry several categories'
        # boxes, already corrected directly in the box editor - unlike "ball"/
        # "no-ball", this just accepts whatever is there instead of filtering
        # by a single target category.
        for annotation in frame.get("annotations", []):
            annotation["source"] = "manual"
    else:
        raise RuntimeError(localized("Unbekannte Prüfentscheidung.", "Unknown review decision.", "Decisión de revisión desconocida.", "Décision de révision inconnue."))
    backup_project(root, "kandidat-geprueft")
    frame["reviewStatus"] = "reviewed"
    frame["reviewedAt"] = utc_now()  # "new image" until the next training has seen it (dataset_split.is_new_image)
    project["updatedAt"] = utc_now()
    atomic_json(root / "project.json", project)
    STATE.update(project=project, message=localized(
        "Geprüftes Bild wurde in den Trainingssatz übernommen.", "Reviewed image was added to the training set.",
        "La imagen revisada se añadió al conjunto de entrenamiento.", "L’image vérifiée a été ajoutée au jeu d’entraînement.",
    ))


def adopt_candidate_frames(payload: dict) -> None:
    """Put review candidates that already carry boxes into training in one step (one backup, one write).
    The UI sends the ids; each is checked again: only ordinary candidates with boxes qualify, the
    independent test (heldOut) and candidates without boxes are left alone. The boxes count as confirmed."""
    root = STATE.project_root
    project = STATE.project
    if root is None or project is None:
        raise RuntimeError(localized("Kein lokales Projekt geöffnet.", "No local project is open.", "No hay ningún proyecto local abierto.", "Aucun projet local n’est ouvert."))
    ids = payload.get("frameIds")
    if not isinstance(ids, list):
        raise RuntimeError(localized("Ungültige Bildliste.", "Invalid image list.", "Lista de imágenes no válida.", "Liste d’images non valide."))
    wanted = {str(item) for item in ids}
    adopted = [frame for frame in project.get("frames", []) if str(frame.get("id")) in wanted and frame.get("reviewStatus") == "candidate" and not frame.get("heldOut") and frame.get("annotations")]
    if adopted:
        backup_project(root, "kandidaten-uebernommen")
        now = utc_now()
        for frame in adopted:
            for annotation in frame.get("annotations", []):
                annotation["source"] = "manual"
            frame["reviewStatus"] = "reviewed"
            frame["reviewedAt"] = now  # "new image" until the next training has seen it (dataset_split.is_new_image)
        project["updatedAt"] = now
        atomic_json(root / "project.json", project)
    count = len(adopted)
    STATE.update(project=project, message=localized(
        f"{count} Bilder mit Boxen wurden in den Trainingssatz übernommen.", f"{count} images with boxes were added to the training set.",
        f"{count} imágenes con cuadros se añadieron al conjunto de entrenamiento.", f"{count} images avec boîtes ont été ajoutées au jeu d’entraînement.",
    ))


connect_gpu_jobs(JOBS.submit, lambda payload: ml_action("setup", payload))


class Handler(BaseHTTPRequestHandler):
    def handle(self) -> None:
        # A browser closing a keep-alive connection is normal, not an error worth a traceback.
        try:
            super().handle()
        except ConnectionError:  # reset, aborted (WinError 10053 on Windows) or broken pipe
            pass

    server_version = "RecoLocalWorker/0.1"

    def log_message(self, format: str, *args) -> None:
        return

    def allowed_origin(self) -> str | None:
        origin = self.headers.get("Origin")
        return origin if origin in ALLOWED_ORIGINS else None

    def add_cors(self) -> None:
        origin = self.allowed_origin()
        if origin:
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Vary", "Origin")
            self.send_header("Access-Control-Allow-Headers", "Content-Type")
            self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")

    def json_response(self, value: dict, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.add_cors()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        if length > 1024 * 1024:
            raise RuntimeError(localized("Anfrage ist zu groß.", "The request is too large.", "La solicitud es demasiado grande.", "La requête est trop volumineuse."))
        return json.loads(self.rfile.read(length) or b"{}")

    def do_OPTIONS(self) -> None:
        if not self.allowed_origin():
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        self.send_response(HTTPStatus.NO_CONTENT)
        self.add_cors()
        self.end_headers()

    def do_GET(self) -> None:
        route = urlparse(self.path)
        if route.path == "/api/status":
            self.json_response(status_snapshot())
            return
        if route.path == "/api/gpu-report":
            try:
                self.json_response(gpu_report_text())
            except RuntimeError as error:
                self.json_response({"error": str(error)}, HTTPStatus.NOT_FOUND)
            return
        if route.path == "/api/jobs":
            self.json_response(JOBS.snapshot())
            return
        if route.path == "/api/events":
            self.stream_events()
            return
        if route.path == "/api/frame":
            root = STATE.project_root
            project = STATE.project or {}
            frame_id = (parse_qs(route.query).get("id") or [""])[0]
            frame = next((item for item in project.get("frames", []) if item.get("id") == frame_id), None)
            if root is None or frame is None:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            target = (root / frame["relativePath"]).resolve()
            frames_root = (root / "frames").resolve()
            if frames_root not in target.parents or not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            data = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.add_cors()
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if route.path == "/api/clear-view":
            try:
                data = clear_view_for_frame((parse_qs(route.query).get("id") or [""])[0]).read_bytes()
            except Exception as error:  # too few images, a damaged file, no numpy: the editor keeps the original
                self.json_response({"error": str(error)}, HTTPStatus.CONFLICT)
                return
            self.send_response(HTTPStatus.OK)
            self.add_cors()
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if route.path == "/api/hub/models":
            # Only ever on request: the hub is the one place where the app goes online by itself.
            root = STATE.project_root
            document = load_project(root) if root else None
            if document is None:
                self.json_response({"models": []})
                return
            query = parse_qs(route.query)
            sport = str(document.get("sport", ""))
            classes = sorted({annotation.get("category") for frame in document.get("frames", []) for annotation in frame.get("annotations", []) if annotation.get("category")})
            index = model_hub.fetch_index(root / "hub" / "index.json")
            self.json_response({
                "models": model_hub.filter_models(index, sport, classes, query.get("version", ["0"])[0]),
                "offline": bool(index.get("offline")), "notYetPublished": bool(index.get("notYetPublished")), "sport": sport,
                "comparison": document.get("hubComparison"),
            })
            return
        if route.path == "/api/log":
            self.json_response({"text": log_text()})
            return
        if route.path == "/api/batch-report":
            root = STATE.project_root
            path = root / "batch-training" / "latest.json" if root else None
            self.json_response(json.loads(path.read_text(encoding="utf-8")) if path and path.is_file() else {})
            return
        if route.path == "/api/augment/state":
            root = STATE.project_root
            self.json_response(augment_state(root) if root and (root / "project.json").is_file() else {"source": None, "needs": "project"})
            return
        if route.path == "/api/augment/file":
            root = STATE.project_root
            query = parse_qs(route.query)
            target = augment_file(root, (query.get("kind") or [""])[0], (query.get("name") or [""])[0]) if root else None
            if target is None:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            data = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.add_cors()
            self.send_header("Content-Type", "image/png" if target.suffix == ".png" else "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if route.path == "/api/ml-labeling/preview":
            query = parse_qs(route.query)
            try:
                target = ml_labeling_preview((query.get("video") or ["0"])[0], (query.get("at") or ["0.5"])[0])
            except Exception as error:
                self.json_response({"error": str(error)}, HTTPStatus.NOT_FOUND)
                return
            data = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.add_cors()
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if route.path in {"/api/hard-cases/image", "/api/reco-view/image", "/api/reco-view/preview", "/api/share/image"}:
            root = STATE.project_root
            query = {key: values[0] for key, values in parse_qs(route.query).items()}
            try:
                if route.path == "/api/reco-view/preview":
                    target = reco_view_preview(query.get("camera", ""), query.get("at", "0"), query.get("offset", "0")) if root else None
                elif route.path == "/api/share/image":
                    target = share_picture(root, query.get("id", "")) if root else None
                else:
                    find = hard_case_image if route.path == "/api/hard-cases/image" else reco_view_picture
                    target = find(root, query.get("file", "")) if root else None
            except (RuntimeError, OSError, ValueError):
                target = None
            if target is None:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            data = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.add_cors()
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "private, max-age=3600")  # a new search has new names
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if route.path == "/api/simulation-frame":
            root = STATE.project_root
            file_name = (parse_qs(route.query).get("file") or [""])[0]
            if root is None or not file_name:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            slot = "b" if (parse_qs(route.query).get("slot") or ["a"])[0] == "b" else "a"
            frames_dir = simulation_frames_dir(root, slot).resolve()
            target = (frames_dir / file_name).resolve()
            if frames_dir not in target.parents or not target.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            data = target.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.add_cors()
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Cache-Control", "private, max-age=3600")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        self.serve_static(route.path)

    def stream_events(self) -> None:
        """Server-sent events: the job list (current job with progress, queue, recent results)
        whenever it changes, at most ~4 times a second, plus a keep-alive comment. The full
        /api/status stays the fallback and the source for project data."""
        self.send_response(HTTPStatus.OK)
        self.add_cors()
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        seen = -1
        last_sent = 0.0
        try:
            while True:
                counter = wait_for_change(seen, timeout=15)
                if counter == seen:
                    self.wfile.write(b": keep-alive\n\n")
                else:
                    pause = 0.25 - (time.time() - last_sent)
                    if pause > 0:
                        time.sleep(pause)
                    seen = counter
                    last_sent = time.time()
                    payload = json.dumps(JOBS.snapshot(), ensure_ascii=False)
                    self.wfile.write(f"event: jobs\ndata: {payload}\n\n".encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            return

    def serve_static(self, request_path: str) -> None:
        """Serve the built interface (ui/) so end users need neither Node.js nor npm.

        Unknown paths without a file extension fall back to index.html; anything
        that resolves outside ui/ is refused. Range requests are supported because
        browsers need them to play and seek the walkthrough videos.
        """
        if request_path.startswith("/api/"):
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if not (UI_DIR / "index.html").is_file():
            body = (
                "Reco Trainer: Die Oberfläche (Ordner ui/) fehlt. / The interface (ui/ folder) is missing. "
                "Run `npm install && npm run build` or download a release package."
            ).encode("utf-8")
            self.send_response(HTTPStatus.NOT_FOUND)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        relative = unquote(request_path).lstrip("/")
        target = (UI_DIR / relative).resolve() if relative else UI_DIR / "index.html"
        if target.is_dir():
            target = target / "index.html"
        inside = UI_DIR == target or UI_DIR in target.parents
        if not inside:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if not target.is_file():
            if Path(relative).suffix:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            target = UI_DIR / "index.html"
        size = target.stat().st_size
        start, end, status = 0, size - 1, HTTPStatus.OK
        range_header = self.headers.get("Range", "")
        if match := re.fullmatch(r"bytes=(\d*)-(\d*)", range_header.strip()):
            first, last = match.groups()
            if first == "" and last == "":
                match = None
            elif first == "":
                start, end = max(0, size - int(last)), size - 1
            else:
                start, end = int(first), min(int(last) if last else size - 1, size - 1)
            if match is not None:
                if start > end or start >= size:
                    self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                    self.send_header("Content-Range", f"bytes */{size}")
                    self.end_headers()
                    return
                status = HTTPStatus.PARTIAL_CONTENT
        length = end - start + 1
        self.send_response(status)
        self.send_header("Content-Type", STATIC_TYPES.get(target.suffix.lower(), "application/octet-stream"))
        self.send_header("Content-Length", str(length))
        self.send_header("Accept-Ranges", "bytes")
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        immutable = "assets" in target.relative_to(UI_DIR).parts[:1]
        self.send_header("Cache-Control", "public, max-age=31536000, immutable" if immutable else "no-cache")
        self.end_headers()
        with target.open("rb") as handle:
            handle.seek(start)
            remaining = length
            while remaining > 0:
                chunk = handle.read(min(65536, remaining))
                if not chunk:
                    break
                try:
                    self.wfile.write(chunk)
                except ConnectionError:
                    return
                remaining -= len(chunk)

    def do_POST(self) -> None:
        if not self.allowed_origin():
            self.json_response({"error": localized(
                "Nur die lokale Reco-Oberfläche darf diesen Worker aufrufen.",
                "Only the local Reco interface is allowed to call this worker.",
                "Solo la interfaz local de Reco puede llamar a este proceso.",
                "Seule l’interface Reco locale est autorisée à appeler ce processus.",
            )}, HTTPStatus.FORBIDDEN)
            return
        try:
            payload = self.read_json()
            if language := payload.get("language"):
                if language in {"de", "en", "es", "fr"}:
                    STATE.language = language
            if self.path == "/api/select-folder":
                if JOBS.has_pending():
                    raise RuntimeError(localized("Bitte warten, bis die laufenden Vorgänge beendet sind.", "Please wait until the running operations have finished.", "Espera a que terminen las operaciones en curso.", "Veuillez attendre la fin des opérations en cours."))
                folder = select_folder()
                remember_project(folder)
                self.json_response({"ok": True, "folder": str(folder), "status": status_snapshot()})
            elif self.path == "/api/projects":
                if STATE.selected_folder is not None and STATE.project is not None and STATE.selected_folder not in recent_folders():
                    remember_project(STATE.selected_folder)  # opened another way, for example before this list existed
                self.json_response({"ok": True, "projects": recent_projects(STATE.selected_folder), "home": str(projects_home())})
            elif self.path in {"/api/open-project", "/api/new-project"}:
                if JOBS.has_pending():
                    raise RuntimeError(localized("Bitte warten, bis die laufenden Vorgänge beendet sind.", "Please wait until the running operations have finished.", "Espera a que terminen las operaciones en curso.", "Veuillez attendre la fin des opérations en cours."))
                self.json_response({"ok": True, **(open_recent_project(payload) if self.path == "/api/open-project" else new_project(payload))})
            elif self.path == "/api/cancel":
                job = JOBS.cancel(payload.get("jobId") or None)
                self.json_response({"ok": True, "job": job})
            elif self.path == "/api/training-cancel":
                job = cancel_training(payload)
                self.json_response({"ok": True, "job": job})
            elif self.path == "/api/simulation-cancel":
                job = cancel_simulation(payload)
                self.json_response({"ok": True, "job": job})
            elif match := re.fullmatch(r"/api/jobs/([0-9a-f]{12})/cancel", self.path):
                job = JOBS.cancel(match.group(1))
                self.json_response({"ok": True, "job": job})
            elif self.path in {"/api/augment/select-source", "/api/augment/config", "/api/augment/training"}:
                root = STATE.project_root
                if root is None or not (root / "project.json").is_file():
                    raise RuntimeError(localized("Zuerst den Arbeitsordner vorbereiten.", "Prepare the working folder first.", "Primero prepara la carpeta de trabajo.", "Préparez d’abord le dossier de travail."))
                if self.path == "/api/augment/select-source":
                    augment_select_source(root, STATE.language)
                elif self.path == "/api/augment/config":
                    augment_save_config(root, payload.get("config") or {})
                else:
                    augment_set_training(root, payload)
                self.json_response({"ok": True, "augment": augment_state(root)})
            elif self.path in {"/api/augment/analyze", "/api/augment/generate"}:
                action = "augment-" + self.path.rsplit("/", 1)[1]
                job = JOBS.submit(action, ml_action, action, payload)
                self.json_response({"ok": True, "job": job})
            elif self.path == "/api/prepare":
                count = frames_per_video(payload.get("framesPerVideo"))
                if STATE.selected_folder:
                    # Files may have been added since selecting; an empty folder is a hint, not a failed job.
                    STATE.update(folder_empty=folder_is_empty(STATE.selected_folder))
                    if STATE.folder_empty:
                        self.json_response({"ok": True, "job": None, "status": status_snapshot()})
                        return
                job = JOBS.submit("prepare", extract_project, payload.get("sport", "basketball"), count)
                self.json_response({"ok": True, "job": job})
            elif self.path == "/api/active-learning":
                folder = choose_video_folder(expansion=True)
                job = JOBS.submit("active-learning", expand_dataset, folder, payload)
                self.json_response({"ok": True, "folder": str(folder), "job": job})
            elif self.path == "/api/independent-validation":
                folder = choose_video_folder(expansion=True)
                job = JOBS.submit("independent-validation", expand_dataset, folder, payload, held_out=True)
                self.json_response({"ok": True, "folder": str(folder), "job": job})
            elif self.path == "/api/ml-labeling/info":
                ML_LABELING.update(folder=None, videos=[])  # the dialog opens on the project's images
                self.json_response({"ok": True, **ml_labeling_info()})
            elif self.path == "/api/ml-labeling/select":
                if JOBS.has_pending():
                    raise RuntimeError(localized("Bitte warten, bis die laufenden Vorgänge beendet sind.", "Please wait until the running operations have finished.", "Espera a que terminen las operaciones en curso.", "Veuillez attendre la fin des opérations en cours."))
                self.json_response({"ok": True, **ml_labeling_select(payload)})
            elif self.path == "/api/working-videos":
                self.json_response({"ok": True, **new_working_videos()})
            elif self.path == "/api/more-images":
                self.json_response({"ok": True, **start_more_images(payload)})
            elif self.path == "/api/add-videos/start":
                job = JOBS.submit("add-videos", add_videos_job, payload)
                self.json_response({"ok": True, "job": job})
            elif self.path == "/api/ml-labeling/start":
                job = JOBS.submit("ml-labeling", ml_labeling_job, payload)
                self.json_response({"ok": True, "job": job})
            elif self.path == "/api/reco-view":
                self.json_response({"ok": True, **reco_view_info()})
            elif self.path == "/api/reco-view/pick":
                part = str(payload.get("part") or "")
                keep_choice(part, select_calibration_file() if part == "calibration" else select_video_files(several=False)[0])
                self.json_response({"ok": True, **reco_view_info()})
            elif self.path == "/api/reco-view/start":
                self.json_response({"ok": True, "job": JOBS.submit("reco-view", reco_view_job, payload)})
            elif self.path == "/api/simulate-ball-tracking":
                video = simulation_video(payload)
                job = JOBS.submit("simulate-ball-tracking", simulate_ball_tracking, video, payload)
                self.json_response({"ok": True, "video": str(video), "job": job})
            elif self.path == "/api/share":
                self.json_response({"ok": True, **share_info()})
            elif self.path == "/api/share/prepare":
                self.json_response({"ok": True, "job": JOBS.submit("share-prepare", share_prepare_job, payload)})
            elif self.path == "/api/share/answer":
                share_answer(payload)
                self.json_response({"ok": True})
            elif self.path == "/api/hard-cases":
                self.json_response({"ok": True, **hard_cases_info()})
            elif self.path == "/api/hard-cases/video":
                self.json_response({"ok": True, **add_hard_case_video(str(payload.get("videoID") or ""), select_video_files(several=False)[0])})
            elif self.path == "/api/hard-cases/find":
                self.json_response({"ok": True, "job": JOBS.submit("hard-cases", find_hard_cases_job, payload)})
            elif self.path == "/api/hard-cases/answer":
                answer_hard_case(payload)
                self.json_response({"ok": True})
            elif self.path == "/api/hard-cases/adopt":
                self.json_response({"ok": True, "job": JOBS.submit("adopt-hard-cases", adopt_hard_cases_job, payload)})
            elif self.path == "/api/simulation-gaps":
                job = JOBS.submit("simulation-gaps", simulation_gaps_to_candidates, payload)
                self.json_response({"ok": True, "job": job})
            elif self.path == "/api/consistency-review":
                review_consistency_frame(payload)
                self.json_response({"ok": True, "status": status_snapshot()})
            elif self.path == "/api/annotations":
                save_annotations(payload)
                self.json_response({"ok": True, "status": status_snapshot()})
            elif self.path == "/api/field-detect":
                self.json_response({"ok": True, **detect_field_for_frame(payload)})
            elif self.path == "/api/field-geometry":
                save_field_geometry(payload)
                self.json_response({"ok": True, "status": status_snapshot()})
            elif self.path == "/api/reveal-training-folder":
                reveal_training_folder(str(payload["exportName"]) if payload.get("exportName") else None)
                self.json_response({"ok": True})
            elif self.path == "/api/remove-frame":
                if STATE.busy:
                    raise RuntimeError(localized("Ein lokaler Vorgang läuft bereits.", "A local operation is already running.", "Ya hay una operación local en curso.", "Une opération locale est déjà en cours."))
                remove_training_frame(payload)
                self.json_response({"ok": True, "status": status_snapshot()})
            elif self.path in {"/api/remove-video", "/api/restore-video"}:
                if STATE.busy or JOBS.has_pending():
                    raise RuntimeError(localized("Ein lokaler Vorgang läuft bereits.", "A local operation is already running.", "Ya hay una operación local en curso.", "Une opération locale est déjà en cours."))
                remove_video(payload) if self.path == "/api/remove-video" else restore_video()
                self.json_response({"ok": True, "status": status_snapshot()})
            elif self.path == "/api/remove-unlabelled-frames":
                if STATE.busy:
                    raise RuntimeError(localized("Ein lokaler Vorgang läuft bereits.", "A local operation is already running.", "Ya hay una operación local en curso.", "Une opération locale est déjà en cours."))
                remove_unlabelled_frames(payload)
                self.json_response({"ok": True, "status": status_snapshot()})
            elif self.path == "/api/adopt-candidates":
                if STATE.busy:
                    raise RuntimeError(localized("Ein lokaler Vorgang läuft bereits.", "A local operation is already running.", "Ya hay una operación local en curso.", "Une opération locale est déjà en cours."))
                adopt_candidate_frames(payload)
                self.json_response({"ok": True, "status": status_snapshot()})
            elif self.path == "/api/video-role":
                if STATE.busy:
                    raise RuntimeError(localized("Ein lokaler Vorgang läuft bereits.", "A local operation is already running.", "Ya hay una operación local en curso.", "Une opération locale est déjà en cours."))
                set_video_role(payload)
                self.json_response({"ok": True, "status": status_snapshot()})
            elif self.path == "/api/review-candidate":
                if STATE.busy:
                    raise RuntimeError(localized("Ein lokaler Vorgang läuft bereits.", "A local operation is already running.", "Ya hay una operación local en curso.", "Une opération locale est déjà en cours."))
                review_candidate(payload)
                self.json_response({"ok": True, "status": status_snapshot()})
            elif self.path == "/api/benchmark-ground-truth":
                if STATE.busy:
                    raise RuntimeError(localized("Ein lokaler Vorgang läuft bereits.", "A local operation is already running.", "Ya hay una operación local en curso.", "Une opération locale est déjà en cours."))
                self.json_response({"ok": True, "benchmark": freeze_ground_truth()})
            elif self.path == "/api/import-model":
                package_file = select_model_package()
                job = JOBS.submit("import-model", ml_action, "import-model", {**payload, "file": str(package_file)})
                self.json_response({"ok": True, "fileName": package_file.name, "job": job})
            elif self.path == "/api/import-classes":
                self.json_response({"ok": True, **choose_import(payload)})
            elif self.path == "/api/import-onnx":
                if not str(payload.get("classNames", "")).strip():
                    raise RuntimeError(localized("Bitte die Klassen des Modells angeben.", "Please enter the model's classes.", "Indica las clases del modelo.", "Veuillez indiquer les classes du modèle."))
                onnx_file = take_import_source("onnx") if payload.get("chosen") else select_model_package(".onnx")
                job = JOBS.submit("import-onnx", ml_action, "import-onnx", {**payload, "file": str(onnx_file)})
                self.json_response({"ok": True, "fileName": onnx_file.name, "job": job})
            elif self.path == "/api/import-labels":
                if STATE.selected_folder is None or STATE.project_root is None:
                    raise RuntimeError(localized("Zuerst einen Arbeitsordner auswählen.", "Select a working folder first.", "Primero selecciona una carpeta de trabajo.", "Sélectionnez d’abord un dossier de travail."))
                label_folder = take_import_source("dataset") if payload.get("chosen") else choose_video_folder(labels=True)
                # A dataset can be the first thing in a working folder: the project starts with it.
                if not (STATE.project_root / "project.json").is_file():
                    start_empty_project(STATE.selected_folder, STATE.project_root, str(payload.get("sport", "")))
                job = JOBS.submit("import-labels", ml_action, "import-labels", {**payload, "source": str(label_folder)})
                self.json_response({"ok": True, "folder": str(label_folder), "job": job})
            elif self.path == "/api/gpu-choice":
                choice = str(payload.get("choice", ""))
                save_amd_choice(choice)
                job = JOBS.submit("gpu-test", gpu_test_action, payload) if choice == "yes" else None
                self.json_response({"ok": True, "job": job, "status": status_snapshot()})
            elif self.path == "/api/rocm-setup":
                job = JOBS.submit("rocm-setup", rocm_setup_action, payload)
                self.json_response({"ok": True, "job": job})
            elif self.path == "/api/rocm-enabled":
                set_rocm_enabled(bool(payload.get("enabled")))
                self.json_response({"ok": True, "status": status_snapshot()})
            elif self.path == "/api/gpu-diagnose":
                job = JOBS.submit("gpu-diagnose", gpu_diagnose_action, {"trigger": "manual"})
                self.json_response({"ok": True, "job": job})
            elif self.path in {"/api/setup", "/api/train", "/api/train-batch", "/api/hub-install", "/api/hub-share", "/api/export-coreml", "/api/export-onnx", "/api/export-reco", "/api/refine-boxes", "/api/package-model", "/api/combine-models", "/api/benchmark", "/api/activate-model", "/api/rename-model", "/api/delete-model", "/api/download-models", "/api/export-dataset", "/api/consistency-check", "/api/consistency-suggest"}:
                action = self.path.removeprefix("/api/")
                job = JOBS.submit(action, ml_action, action, payload, cancellable=action not in QUICK_ACTIONS)
                self.json_response({"ok": True, "job": job})
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
        except Exception as error:
            self.json_response({"error": str(error)}, HTTPStatus.BAD_REQUEST)


def python_version_warning() -> str | None:
    """Flag a Python older than 3.10 without touching platform launcher scripts.

    Video browsing/upload works on any Python 3, and "Set up ML" picks a suitable
    Python (>= 3.10, 3.12/3.11 preferred) on its own - it only fails when none is
    installed at all.
    """
    if sys.version_info[:2] >= MIN_PYTHON:
        return None
    try:
        system_python()
        return None
    except RuntimeError:
        pass
    return (
        f"Python {sys.version_info[0]}.{sys.version_info[1]} erkannt und kein Python 3.10 oder neuer gefunden "
        "(empfohlen: 3.12). Video-Vorschau und -Upload funktionieren, aber „ML einrichten“ benötigt Python 3.10+."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Reco Trainer loopback worker")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args()
    if HOST not in {"127.0.0.1", "localhost", "0.0.0.0"}:
        raise SystemExit("RECO_BIND_HOST muss 127.0.0.1, localhost oder 0.0.0.0 sein.")
    # Terminal-only (not STATE.message): at process start no request has
    # happened yet, so STATE.language is still its "de" default - showing
    # this hardcoded-German text as the initial UI status regardless of the
    # user's actual language would be exactly the kind of hardwired-language
    # bug fixed elsewhere in this file (see localized()). system_python()
    # already raises a properly localized error later if the version
    # actually turns out to matter for "Set up ML".
    warning = python_version_warning()
    if warning:
        print(f"WARNUNG: {warning}", flush=True)
    # The interface is served from this very port, so its own origin must be allowed.
    ALLOWED_ORIGINS.update({f"http://localhost:{args.port}", f"http://127.0.0.1:{args.port}"})
    server = ThreadingHTTPServer((HOST, args.port), Handler)
    server.daemon_threads = True

    def shut_down(_signum, _frame) -> None:
        # Jobs run in their own process groups; stop them too, or a training run would
        # outlive the app (the launcher only signals this worker's own group).
        CANCEL_REQUESTED.set()
        terminate_active_processes()
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, shut_down)
    print(f"Reco Local Worker: http://{HOST}:{args.port}", flush=True)
    print(f"Reco Trainer interface: http://localhost:{args.port}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
