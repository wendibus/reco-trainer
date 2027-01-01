#!/usr/bin/env python3
"""Local-only ML worker for Reco Trainer.

The worker deliberately has no upload command. It reads and writes only below the
project directory selected by the user.
"""

from __future__ import annotations

import argparse
import atexit
import csv
import hashlib
import importlib.metadata
import importlib.util
import inspect
import json
import math
import os
import platform
import queue
import re
import shutil
import signal
import ssl
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from collections import defaultdict
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import dataset_split  # standard library only: which images train, validate and test
from dataset_split import is_imported_frame, split_frames, stable_bucket, trains_on
import yolo_training  # standard library only at import; Ultralytics is optional (AGPL-3.0)
import reco_export  # standard library only at import; torch/onnx only inside the export
import reco_view  # follows the ball by the rules of the Reco app; heavy packages only inside

# Sibling modules (teachers.py, anonymize.py) must import however this file is loaded -
# as a script, from the payload, or by tests from another folder.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))


MODEL_CLASSES = {
    "nano": "RFDETRNano",
    "small": "RFDETRSmall",
    "medium": "RFDETRMedium",
    "large": "RFDETRLarge",
}
AUTO_EPOCH_LIMIT = 500
BATCH_MIN_FREE_BYTES = 5_000_000_000
SWEEP_THRESHOLDS = [round(0.05 * step, 2) for step in range(1, 19)]
# The confidence check prints a line per image; this long without one, it counts as stuck.
SWEEP_IDLE_LIMIT = 600.0


def emit(message: str) -> None:
    print(message, flush=True)


def localized(
    language: str,
    german: str,
    english: str,
    spanish: str | None = None,
    french: str | None = None,
) -> str:
    if language == "de":
        return german
    if language == "es":
        return spanish or english
    if language == "fr":
        return french or english
    return english


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    temporary.replace(path)


def project_file(project_root: Path) -> Path:
    return project_root / "project.json"


def require_project(project_root: Path, language: str = "de") -> dict[str, Any]:
    path = project_file(project_root)
    if not path.is_file():
        raise SystemExit(localized(language, f"Projektdatei fehlt: {path}", f"Project file is missing: {path}"))
    return load_json(path)


def import_model_class(size: str, language: str = "de"):
    try:
        import rfdetr
    except ImportError as error:
        raise SystemExit(localized(
            language,
            "RF-DETR ist nicht installiert. In der App zuerst „ML einrichten“ wählen.",
            "RF-DETR is not installed. Select “Set up ML” in the app first.",
        )) from error
    except OSError as error:
        # E.g. WinError 127 on torch's c10_cuda.dll: PyTorch is installed but cannot load
        # (NVIDIA driver too old, Visual C++ runtime missing). "Set up ML" detects this and
        # switches to the CPU build of PyTorch.
        raise SystemExit(localized(
            language,
            f"PyTorch lässt sich nicht laden: {error}\nBitte in der App erneut „ML einrichten“ wählen; das stellt bei Bedarf auf die CPU-Version um. "
            "Alternativ den NVIDIA-Treiber und das „Microsoft Visual C++ Redistributable (x64)“ aktualisieren.",
            f"PyTorch cannot be loaded: {error}\nPlease select “Set up ML” in the app again; it switches to the CPU build if needed. "
            "Alternatively update the NVIDIA driver and the “Microsoft Visual C++ Redistributable (x64)”.",
        )) from error
    try:
        return getattr(rfdetr, {**MODEL_CLASSES, **BASE_DETECTOR_CLASSES}[size])
    except AttributeError as error:
        raise SystemExit(localized(
            language,
            f"Die installierte RF-DETR-Version unterstützt {size!r} nicht.",
            f"The installed RF-DETR version does not support {size!r}.",
        )) from error


def detect_device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def total_memory_bytes() -> int:
    """Return physical memory without reading project or media files."""
    try:
        return int(os.sysconf("SC_PHYS_PAGES")) * int(os.sysconf("SC_PAGE_SIZE"))
    except (AttributeError, OSError, TypeError, ValueError):
        pass
    if os.name == "nt":  # no sysconf on Windows: the hardware line showed "? GB"
        import gpu_diagnosis  # standard library only

        return gpu_diagnosis.windows_memory_bytes()
    return 0


def training_profile(
    model_size: str,
    device: str,
    memory_bytes: int | None = None,
    cpu_count: int | None = None,
) -> dict[str, Any]:
    """Choose one fast, stable training job instead of competing GPU jobs.

    The MPS memory breakpoints (12/20/36/72 GB) correspond to common Apple
    unified-memory tiers (8/16 GB, 18/24 GB, 32/48 GB, 64/96+ GB machines);
    batch sizes were chosen empirically to stay well under each tier's actual
    usable memory rather than from a formula, since RF-DETR's real memory use
    also depends on image resolution and model size in ways not worth modeling
    exactly here. Gradient checkpointing trades compute for memory on tiers
    where it doesn't fit otherwise.
    """
    memory_bytes = total_memory_bytes() if memory_bytes is None else memory_bytes
    cpu_count = (os.cpu_count() or 1) if cpu_count is None else max(cpu_count, 1)
    memory_gb = max(1, round(memory_bytes / (1024**3))) if memory_bytes else 16
    # Medium and Large need clearly more memory than Small; a crash at night costs more than a slower run.
    larger = model_size in {"medium", "large"}

    if device == "mps":
        if memory_gb <= 12:
            batch_size = 1
        elif memory_gb <= 20:
            batch_size = 2 if model_size == "nano" else 1
        elif memory_gb <= 36:
            batch_size = 4 if model_size == "nano" else 2
        elif memory_gb <= 72:
            batch_size = 8 if model_size == "nano" else 4
        else:
            batch_size = 16 if model_size == "nano" else 8
        if larger:
            batch_size = max(1, batch_size // 2)
        num_workers = min(8, max(2, cpu_count // 2))
        gradient_checkpointing = (
            memory_gb <= 12 or (model_size == "small" and memory_gb < 32) or (larger and memory_gb < 64)
        )
    elif device == "cuda":
        batch_size = 4 if model_size == "nano" else 1 if larger else 2
        num_workers = min(8, max(2, cpu_count // 2))
        gradient_checkpointing = model_size != "nano"
    else:
        batch_size = 1
        num_workers = min(4, max(1, cpu_count // 2))
        gradient_checkpointing = model_size != "nano"

    return {
        "batch_size": batch_size,
        "grad_accum_steps": max(1, math.ceil(16 / batch_size)),
        "num_workers": num_workers,
        "persistent_workers": num_workers > 0,
        "prefetch_factor": 3 if num_workers > 0 else None,
        "pin_memory": device == "cuda",
        "gradient_checkpointing": gradient_checkpointing,
        "memory_gb": memory_gb,
        "cpu_count": cpu_count,
    }


class EpochProgressWatcher:
    """Reports "epoch n of m" while RF-DETR trains, read from the metrics.csv its CSV logger
    writes into the run folder (its own progress bar uses carriage returns, which a piped
    log never sees). Only a file written after training started counts."""

    def __init__(self, metrics_file: Path, target_epochs: int, language: str, open_ended_patience: int | None = None) -> None:
        import threading
        self.open_ended_patience = open_ended_patience
        self.metrics_file = metrics_file
        self.target = max(int(target_epochs), 1)
        self.language = language
        self.started = time.time()
        self.stopped = threading.Event()
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.reported = -1

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.stopped.set()
        self.thread.join(timeout=2)

    def latest_epoch(self) -> int | None:
        try:
            if self.metrics_file.stat().st_mtime < self.started:
                return None
            with self.metrics_file.open(encoding="utf-8", errors="replace") as handle:
                rows = csv.reader(handle)
                header = next(rows, [])
                if "epoch" not in header:
                    return None
                column = header.index("epoch")
                epochs = [int(float(row[column])) for row in rows if len(row) > column and row[column]]
            return max(epochs) if epochs else None
        except (OSError, ValueError):
            return None

    def run(self) -> None:
        while not self.stopped.wait(3.0):
            epoch = self.latest_epoch()
            if epoch is None or epoch == self.reported:
                continue
            self.reported = epoch
            if self.open_ended_patience is not None:
                # No fixed end: the bar only says how far this run has come, never "almost done".
                done = epoch + 1
                emit(localized(self.language, f"Epoche {done} (automatisch)", f"Epoch {done} (automatic)", f"Época {done} (automático)", f"Époque {done} (automatique)"))
                print(f"RECO_PROGRESS {done} {done + self.open_ended_patience}", file=sys.stderr, flush=True)
                continue
            current = min(epoch + 1, self.target)
            emit(localized(self.language, f"Epoche {current} von {self.target}", f"Epoch {current} of {self.target}", f"Época {current} de {self.target}", f"Époque {current} sur {self.target}"))
            print(f"RECO_PROGRESS {min(epoch, self.target)} {self.target}", file=sys.stderr, flush=True)


# Training without these would do something else than asked for.
ESSENTIAL_TRAIN_OPTIONS = {"dataset_dir", "output_dir", "epochs", "batch_size", "device", "resume", "lr", "num_classes"}


def call_with_supported_kwargs(function, kwargs: dict[str, Any]) -> tuple[Any, list[str]]:
    """Use RF-DETR's optional switches while staying compatible with older and newer installs."""
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return function(**kwargs), []
    if any(parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in signature.parameters.values()):
        try:
            return function(**kwargs), []
        except ValueError as error:
            # RF-DETR takes **kwargs but checks the names before it starts: a release that dropped a
            # switch (1.13: eval_ema_only, now the default) must not stop the training.
            match = re.search(r"Unknown parameter\(s\): ((?:'\w+'(?:, )?)+)", str(error))
            unknown = set(re.findall(r"'(\w+)'", match.group(1))) & set(kwargs) if match else set()
            if not unknown or unknown & ESSENTIAL_TRAIN_OPTIONS:
                raise
        return function(**{key: value for key, value in kwargs.items() if key not in unknown}), sorted(unknown)
    supported = {key: value for key, value in kwargs.items() if key in signature.parameters}
    ignored = sorted(set(kwargs) - set(supported))
    return function(**supported), ignored


def numeric_metrics(value: Any) -> dict[str, float]:
    """Flatten numeric evaluation output without depending on one RF-DETR release."""
    output: dict[str, float] = {}
    if not isinstance(value, dict):
        return output
    for key, item in value.items():
        try:
            if hasattr(item, "item"):
                item = item.item()
            number = float(item)
        except (TypeError, ValueError, AttributeError):
            continue
        if math.isfinite(number):
            output[str(key)] = number
    return output


def explicitly_supported_kwargs(function, candidates: dict[str, Any]) -> dict[str, Any]:
    """Return optional arguments named by the public callable signature.

    Some RF-DETR releases expose ``**kwargs`` but forward them to an older inner
    exporter. Treating arbitrary keywords as supported therefore is not safe for
    export. Required, long-standing arguments are supplied separately.
    """
    try:
        parameters = inspect.signature(function).parameters
    except (TypeError, ValueError):
        return {}
    return {key: value for key, value in candidates.items() if key in parameters}


def doctor(_: argparse.Namespace) -> None:
    torch_installed = importlib.util.find_spec("torch") is not None
    rfdetr_installed = importlib.util.find_spec("rfdetr") is not None
    mps_available = False
    cuda_available = False
    gpu_name: str | None = None
    if torch_installed:
        import torch

        mps_available = bool(torch.backends.mps.is_available())
        # Previously only checked MPS, so Windows/Linux always reported
        # "cpu" here regardless of an available NVIDIA GPU - detect_device()
        # (the function actually used to pick the training/inference device)
        # already checked CUDA correctly; this diagnostic just hadn't caught
        # up with it, leaving Windows users with no way to see their GPU was
        # (or wasn't) actually usable.
        try:
            cuda_available = bool(torch.cuda.is_available())
            if cuda_available:
                gpu_name = torch.cuda.get_device_name(0)
        except (RuntimeError, AssertionError):
            cuda_available = False
    device = "mps" if mps_available else "cuda" if cuda_available else "cpu"
    profile = training_profile("nano", device)
    payload = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "torchInstalled": torch_installed,
        "rfdetrInstalled": rfdetr_installed,
        "mpsAvailable": mps_available,
        "cudaAvailable": cuda_available,
        "gpuName": gpu_name,
        "recommendedDevice": device,
        "cpuCores": profile["cpu_count"],
        "memoryGB": profile["memory_gb"],
        "trainingBatchSize": profile["batch_size"],
        "dataWorkers": profile["num_workers"],
    }
    print(json.dumps(payload, ensure_ascii=False))


def preferred_run_checkpoint(run_dir: Path) -> Path | None:
    """Pick the single best checkpoint out of one RF-DETR run directory.

    RF-DETR names its best/last checkpoints consistently; only fall back to the
    newest file by mtime if none of those conventional names exist (e.g. a run
    that used a custom callback or an older RF-DETR release).
    """
    if not run_dir.is_dir():
        return None
    for name in ("checkpoint_best_total.pth", "checkpoint_best_ema.pth", "checkpoint.pth", "last.ckpt"):
        candidate = run_dir / name
        if candidate.is_file():
            return candidate
    candidates = [*run_dir.rglob("*.pth"), *run_dir.rglob("*.ckpt")]
    return max(candidates, key=lambda item: item.stat().st_mtime) if candidates else None


def newest_checkpoint(project_root: Path, size: str) -> Path | None:
    """Return the checkpoint that labeling/benchmark/train should treat as current.

    The activated library revision (see activate_library_model) wins whenever it
    matches the requested model size; otherwise fall back to whatever the local
    ``runs/<size>`` directory holds, which is the mutable in-progress training run.
    """
    active_file = project_root / "models" / "active.json"
    library_root = (project_root / "models" / "library").resolve()
    if active_file.is_file():
        try:
            active = load_json(active_file)
            active_path = (project_root / str(active.get("weights", ""))).resolve()
            if (
                active.get("modelSize") == size
                and library_root in active_path.parents
                and active_path.is_file()
                and active_path.suffix in {".pth", ".ckpt"}
            ):
                return active_path
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    return preferred_run_checkpoint(project_root / "runs" / size)


def training_start_checkpoint(project_root: Path, size: str) -> Path | None:
    """Where a new training of `size` continues from. Usually the active model, but a run of
    this size that saved a best checkpoint after the model was activated (a cancelled training
    whose state was not kept, for example) is newer work and is not thrown away."""
    chosen = newest_checkpoint(project_root, size)
    run_checkpoint = preferred_run_checkpoint(project_root / "runs" / size)
    if chosen is None or run_checkpoint is None or chosen == run_checkpoint:
        return chosen or run_checkpoint
    for name in ("checkpoint_best_ema.pth", "checkpoint_best_total.pth"):
        candidate = project_root / "runs" / size / name
        if candidate.is_file() and candidate.stat().st_mtime > run_checkpoint.stat().st_mtime:
            run_checkpoint = candidate
    if run_checkpoint.suffix != ".pth":
        return chosen
    activated = chosen.stat().st_mtime
    try:
        stamp = load_json(project_root / "models" / "active.json").get("activatedAt")
        activated = max(activated, datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).timestamp())
    except (OSError, TypeError, ValueError, AttributeError, json.JSONDecodeError):
        pass
    return run_checkpoint if run_checkpoint.stat().st_mtime > activated else chosen


def active_model_classes(project_root: Path, size: str) -> set[str] | None:
    """Classes the currently activated library model for this size was actually trained on.

    None means "unknown" rather than "supports nothing" - either there is no activated
    library model for this size (e.g. only a raw, not-yet-packaged runs/<size> checkpoint
    exists), or its manifest could not be read. Callers should fall back to their own
    default assumption in that case instead of treating every category as unsupported.
    """
    try:
        active = load_json(project_root / "models" / "active.json")
        if active.get("modelSize") != size and active.get("format") != ONNX_FORMAT:
            return None
        library_root = (project_root / "models" / "library").resolve()
        manifest_path = (library_root / str(active["packageID"]) / "manifest.json").resolve()
        if library_root not in manifest_path.parents or not manifest_path.is_file():
            return None
        manifest = load_json(manifest_path)
        return {str(item) for item in manifest.get("classes", [])}
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None


def active_model_manifest(project_root: Path, size: str) -> dict[str, Any] | None:
    """The full manifest of the currently activated library model for this size,
    or None if there is no such activation (see active_model_classes, which
    returns just the classes - labeling_detectors()/benchmark() need the full manifest
    to detect an "ensemble" combined model, which isn't backed by a single
    weights file the way a normal package is).
    """
    try:
        active = load_json(project_root / "models" / "active.json")
        if active.get("modelSize") != size and active.get("format") != ONNX_FORMAT:
            return None
        library_root = (project_root / "models" / "library").resolve()
        manifest_path = (library_root / str(active["packageID"]) / "manifest.json").resolve()
        if library_root not in manifest_path.parents or not manifest_path.is_file():
            return None
        return load_json(manifest_path)
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None


def ensemble_member_model(package_dir: Path, member: dict[str, Any], language: str = "de"):
    """Load one ensemble member's own checkpoint.

    A combined/ensemble package's manifest.json's weightsFile is relative to
    that combined package's own library directory, not the original source
    model's - combine_models() copies every member's weights into the new
    package at build time (see combine_models), so a combined package is
    self-contained like any other .recomodel.
    """
    model_class = import_model_class(str(member["modelSize"]), language)
    weight_path = (package_dir / str(member["weightsFile"])).resolve()
    if package_dir.resolve() not in weight_path.parents or not weight_path.is_file():
        raise SystemExit(localized(
            language,
            f"Gewichtsdatei für kombiniertes Modell fehlt: {member.get('packageID')}",
            f"Weights file for combined model is missing: {member.get('packageID')}",
        ))
    # Unconditional, regardless of whether this exact file was already scanned
    # at install time (it may not have been, if torch wasn't set up yet back
    # then, or the file reached the library some other way) - this is the
    # actual gate that stands between an untrusted weights file and RF-DETR's
    # own unsafe (non-weights_only) torch.load() below. torch is guaranteed
    # importable here already (model_class itself required it), so this never
    # silently degrades at this call site the way it can at install time.
    verify_weights_pickle_safety(weight_path, language, str(member.get("packageID") or weight_path.name))
    return accelerated_model(model_class(pretrain_weights=str(weight_path), device=detect_device(), **resolution_kwargs(None, member)), weight_path, str(member["modelSize"]), language)


ONNX_FORMAT = "onnx-yolo"


def is_onnx_manifest(manifest: dict[str, Any] | None) -> bool:
    return isinstance(manifest, dict) and manifest.get("format") == ONNX_FORMAT


class OnnxDetections:
    """Minimal stand-in for the detections object RF-DETR returns (xyxy,
    confidence, class_id, data["class_name"]), so every pass that consumes
    model.predict() works unchanged with an imported ONNX detector."""

    def __init__(self, xyxy: Any, confidence: Any, class_id: Any, class_name: list[str]) -> None:
        self.xyxy = xyxy
        self.confidence = confidence
        self.class_id = class_id
        self.data = {"class_name": class_name}


# In classNames of an ONNX package: a class of the model this project does not use.
IGNORED_CLASS = "-"


# Graphics cards an imported ONNX detector may use, best first. TensorRT is left out: it builds an
# engine for minutes before the first picture. DirectML is only installed after the user said yes.
DETECTOR_GPU_PROVIDERS = ("CUDAExecutionProvider", "DmlExecutionProvider")


def detector_providers(onnxruntime: Any, language: str) -> list[str]:
    """GPU provider (if any) plus the CPU. onnxruntime-gpu needs the CUDA and cuDNN libraries that
    came with PyTorch: importing torch loads them (a tester measured it that way on Windows), and
    without torch onnxruntime's own preload_dlls() (1.21 and later) looks for them."""
    available = onnxruntime.get_available_providers()
    gpu = [name for name in DETECTOR_GPU_PROVIDERS if name in available]
    if "CUDAExecutionProvider" in gpu:
        try:
            import torch  # noqa: F401
        except Exception:  # noqa: BLE001 - no torch: let onnxruntime search
            try:
                onnxruntime.preload_dlls()
            except Exception:  # noqa: BLE001 - older onnxruntime; the session then says what is missing
                pass
    elif detect_device() == "cuda":
        warn_detector_on_cpu(language, "onnxruntime-gpu")
    return [*gpu, "CPUExecutionProvider"]


def warn_detector_on_cpu(language: str, wanted: str) -> None:
    """A tester only noticed through slowness that an NVIDIA card sat idle. Say it in the log."""
    print(localized(
        language,
        f"Achtung: Das importierte Modell läuft auf dem Prozessor, obwohl eine Grafikkarte da ist ({wanted} fehlt oder lädt nicht). Wähle „ML einrichten“ erneut, dann wird es deutlich schneller.",
        f"Note: the imported model runs on the processor although there is a graphics card ({wanted} is missing or does not load). Select “Set up ML” again to make it much faster.",
        f"Atención: el modelo importado se ejecuta en el procesador aunque hay una tarjeta gráfica ({wanted} falta o no carga). Vuelve a elegir «Configurar ML» para que sea mucho más rápido.",
        f"Attention : le modèle importé s’exécute sur le processeur alors qu’il y a une carte graphique ({wanted} manque ou ne se charge pas). Choisis à nouveau « Configurer le ML » pour qu’il soit bien plus rapide.",
    ), file=sys.stderr, flush=True)


class OnnxYoloModel:
    """Inference-only detector for an exported Ultralytics-style YOLO ONNX model with
    NMS built into the graph (output 1 x N x 6: x1, y1, x2, y2, confidence, class id).

    Used for imported packages with manifest format "onnx-yolo". It can pre-label and be
    benchmarked, but it cannot be trained or fine-tuned (no RF-DETR checkpoint).
    """

    def __init__(self, weights_path: Path, class_names: list[str], input_size: int, language: str = "de") -> None:
        try:
            import numpy
            import onnxruntime
        except ImportError as error:
            raise SystemExit(localized(
                language,
                "onnxruntime ist nicht installiert. In der App zuerst „ML einrichten“ wählen.",
                "onnxruntime is not installed. Select “Set up ML” in the app first.",
            )) from error
        self.np = numpy
        providers = detector_providers(onnxruntime, language)
        self.session = onnxruntime.InferenceSession(str(weights_path), providers=providers)
        if self.session.get_providers()[0] == "CPUExecutionProvider" and providers[0] != "CPUExecutionProvider":
            warn_detector_on_cpu(language, providers[0])
        self.class_names = class_names
        self.input_name = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape
        fixed = [value for value in shape[2:4] if isinstance(value, int) and value > 0]
        self.input_size = fixed[0] if len(fixed) == 2 and fixed[0] == fixed[1] else int(input_size)
        output_shape = self.session.get_outputs()[0].shape
        if len(output_shape) != 3 or output_shape[-1] != 6:
            raise SystemExit(localized(
                language,
                "Das ONNX-Modell muss mit eingebautem NMS exportiert sein (Ausgabe 1 × N × 6).",
                "The ONNX model must be exported with NMS built in (output 1 × N × 6).",
            ))

    def _letterbox(self, path: str) -> tuple[Any, float, int, int, int, int]:
        from PIL import Image

        np = self.np
        size = self.input_size
        with Image.open(path) as source:
            image = source.convert("RGB")
        width, height = image.size
        scale = min(size / width, size / height)
        new_width, new_height = max(1, round(width * scale)), max(1, round(height * scale))
        resized = image.resize((new_width, new_height), Image.BILINEAR)
        canvas = Image.new("RGB", (size, size), (114, 114, 114))
        left = int(round((size - new_width) / 2 - 0.1))
        top = int(round((size - new_height) / 2 - 0.1))
        canvas.paste(resized, (left, top))
        array = np.asarray(canvas, dtype=np.float32).transpose(2, 0, 1)[None] / 255.0
        return np.ascontiguousarray(array), scale, left, top, width, height

    def predict(self, paths: list[str], threshold: float = 0.25) -> list[OnnxDetections]:
        np = self.np
        results: list[OnnxDetections] = []
        for path in paths:
            tensor, scale, left, top, width, height = self._letterbox(path)
            output = self.session.run(None, {self.input_name: tensor})[0][0]
            rows = output[output[:, 4] >= threshold]
            boxes = rows[:, :4].astype(np.float64).copy()
            boxes[:, [0, 2]] = np.clip((boxes[:, [0, 2]] - left) / scale, 0, width)
            boxes[:, [1, 3]] = np.clip((boxes[:, [1, 3]] - top) / scale, 0, height)
            class_ids = rows[:, 5].astype(int)
            names = [self.class_names[value] if 0 <= value < len(self.class_names) else "" for value in class_ids]
            if IGNORED_CLASS in names:
                keep = np.array([name != IGNORED_CLASS for name in names])
                rows, boxes, class_ids = rows[keep], boxes[keep], class_ids[keep]
                names = [name for name in names if name != IGNORED_CLASS]
            results.append(OnnxDetections(boxes, rows[:, 4].astype(np.float64), class_ids, names))
        return results


# ONNX Runtime providers that put RF-DETR on a GPU PyTorch cannot use: DirectML runs on any
# DirectX 12 GPU under Windows (AMD, Intel, also NVIDIA without CUDA). PyPI's onnxruntime-directml
# was at 1.24.4 in November 2026; PyTorch itself only offers CUDA, ROCm (Linux) and Intel XPU.
ONNX_GPU_PROVIDERS = ("DmlExecutionProvider",)


def onnx_inference_providers() -> list[str] | None:
    """Providers for running RF-DETR through ONNX Runtime, or None to keep PyTorch.

    Automatic only where PyTorch is left with the CPU but ONNX Runtime has a GPU provider (an AMD
    or Intel GPU on Windows). RECO_ONNX_INFERENCE=off never uses it, =on always does (also on the
    CPU provider - that is how the path is checked against PyTorch on any computer)."""
    choice = os.environ.get("RECO_ONNX_INFERENCE", "auto").strip().lower()
    if choice in {"0", "off", "no", "false"}:
        return None
    forced = choice in {"1", "on", "yes", "true"}
    if not forced and detect_device() != "cpu":
        return None
    try:
        import onnxruntime
        available = onnxruntime.get_available_providers()
    except Exception:  # noqa: BLE001 - a broken onnxruntime simply means "keep PyTorch"
        return None
    gpu = [name for name in ONNX_GPU_PROVIDERS if name in available]
    if not gpu and not forced:
        return None
    return [*gpu, "CPUExecutionProvider"]


def rfdetr_class_names(model: Any) -> dict[int, str]:
    """Class id -> name exactly as RFDETR.predict() maps them: COCO base models use the sparse COCO
    category ids (1-90), fine-tuned models a 0-based index into class_names."""
    names = list(getattr(model, "class_names", []) or [])
    slots = getattr(getattr(model.model, "args", None), "num_classes", len(names))
    try:
        from rfdetr.assets.coco_classes import COCO_CLASS_NAMES, COCO_CLASSES
    except ImportError:
        COCO_CLASS_NAMES, COCO_CLASSES = [], {}
    if slots > len(names) and names == list(COCO_CLASS_NAMES):
        return {coco_id: names[index] for index, coco_id in enumerate(COCO_CLASSES) if index < len(names)}
    return dict(enumerate(names))


def decode_rfdetr_outputs(np: Any, boxes_cwh: Any, logits: Any, width: int, height: int, threshold: float, num_select: int) -> tuple[Any, Any, Any]:
    """One image's raw RF-DETR outputs -> (xyxy pixels, scores, class ids), mirroring RF-DETR's
    PostProcess: per-class sigmoid, global top-k over query/class pairs (stable order), boxes
    clamped to the image, then the predict() filter score > threshold."""
    scores_all = 1.0 / (1.0 + np.exp(-np.clip(logits.astype(np.float32), -88, 88)))
    classes = scores_all.shape[1]
    flat = scores_all.reshape(-1)
    order = np.argsort(-flat, kind="stable")[: min(int(num_select), flat.shape[0])]
    scores = flat[order]
    queries, labels = order // classes, order % classes
    cx, cy, w, h = boxes_cwh[queries].astype(np.float32).T
    scale = np.array([width, height, width, height], dtype=np.float32)
    xyxy = np.clip(np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1) * scale, 0.0, scale)
    keep = scores > threshold
    return xyxy[keep], scores[keep], labels[keep]


class OnnxRfdetrModel:
    """An RF-DETR model run through ONNX Runtime - same predict() as RF-DETR, so every pass that
    detects (pre-labelling, consistency check, benchmark, simulation) works unchanged.

    Preprocessing stays in PyTorch (CPU) so it is identical to RFDETR.predict(); only the network
    runs on the ONNX provider. If the provider fails on an image, the PyTorch model takes over.
    Everything else (training, export, attributes) is passed through to the PyTorch model."""

    def __init__(self, torch_model: Any, onnx_path: Path, providers: list[str]) -> None:
        import numpy
        import onnxruntime
        self.torch_model = torch_model
        self.np = numpy
        self.onnx_path = onnx_path
        self.session = onnxruntime.InferenceSession(str(onnx_path), providers=providers)
        self.providers = self.session.get_providers()
        model_input = self.session.get_inputs()[0]
        self.input_name = model_input.name
        self.height, self.width = int(model_input.shape[2]), int(model_input.shape[3])
        names = [output.name for output in self.session.get_outputs()]
        self.boxes_index = next((index for index, name in enumerate(names) if "dets" in name), 0)
        self.logits_index = next((index for index, name in enumerate(names) if "labels" in name), 1)
        self.means, self.stds = list(torch_model.means), list(torch_model.stds)
        self.num_select = int(getattr(getattr(torch_model.model, "postprocess", None), "num_select", 300) or 300)
        self.class_map = rfdetr_class_names(torch_model)
        self.fallback_reason: str | None = None

    def __getattr__(self, name: str) -> Any:
        torch_model = self.__dict__.get("torch_model")
        if torch_model is None:
            raise AttributeError(name)
        return getattr(torch_model, name)

    def _tensor(self, image: Any) -> tuple[Any, int, int]:
        import torchvision.transforms.functional as F
        from PIL import Image
        if isinstance(image, (str, Path)):
            with Image.open(image) as source:
                image = source.convert("RGB")
        tensor = F.to_tensor(image)
        height, width = int(tensor.shape[1]), int(tensor.shape[2])
        tensor = F.resize(tensor, [self.height, self.width], antialias=False)
        tensor = F.normalize(tensor, self.means, self.stds)
        return self.np.ascontiguousarray(tensor.unsqueeze(0).numpy()), width, height

    def predict(self, images: Any, threshold: float = 0.5, **kwargs: Any) -> Any:
        if self.fallback_reason is not None or kwargs:
            return self.torch_model.predict(images, threshold=threshold, **kwargs)
        single = not isinstance(images, (list, tuple))
        np = self.np
        results: list[OnnxDetections] = []
        try:
            for image in ([images] if single else images):
                tensor, width, height = self._tensor(image)
                outputs = self.session.run(None, {self.input_name: tensor})
                xyxy, scores, labels = decode_rfdetr_outputs(
                    np, outputs[self.boxes_index][0], outputs[self.logits_index][0], width, height, threshold, self.num_select,
                )
                names = [self.class_map.get(int(label), "") for label in labels]
                results.append(OnnxDetections(xyxy.astype(np.float64), scores.astype(np.float64), labels.astype(int), names))
        except Exception as error:  # noqa: BLE001 - a provider that cannot run the graph falls back to PyTorch
            self.fallback_reason = str(error).strip().splitlines()[0][:200] if str(error).strip() else type(error).__name__
            emit(f"ONNX Runtime ({self.providers[0]}) failed, continuing with PyTorch on the CPU: {self.fallback_reason}")
            gpu_fallback(f"ONNX Runtime ({self.providers[0]}) failed while detecting: {self.fallback_reason}", error)
            return self.torch_model.predict(images, threshold=threshold)
        return results[0] if single else results


def gpu_fallback(reason: str, error: BaseException | None = None) -> None:
    """Tell local_worker.py that the AMD/Intel graphics card failed and the job went on without it
    (one JSON line after the RECO_GPU_FALLBACK tag); the app then offers a diagnosis report."""
    import traceback
    detail = "".join(traceback.format_exception(type(error), error, error.__traceback__))[-4000:] if error is not None else ""
    print("RECO_GPU_FALLBACK " + json.dumps({"reason": reason[:500], "traceback": detail}), flush=True)


def onnx_cache_dir() -> Path:
    import tempfile
    import vlm
    shared = vlm.shared_models_dir()
    folder = (shared / "rfdetr-onnx") if shared is not None else Path(tempfile.gettempdir()) / "reco-rfdetr-onnx"
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def accelerated_model(model: Any, weights: Path | None, size: str, language: str = "de") -> Any:
    """The RF-DETR model, or the same model run through ONNX Runtime when that reaches a GPU
    PyTorch cannot (see onnx_inference_providers). The ONNX file is exported once per set of
    weights and RF-DETR version and kept with the shared models. Any failure keeps PyTorch."""
    providers = onnx_inference_providers()
    if providers is None or not hasattr(model, "export") or getattr(model, "model", None) is None:
        return model
    try:
        import tempfile
        import rfdetr
        source = sha256_file(weights)[:20] if weights is not None else f"base-{size}"
        version = re.sub(r"[^0-9A-Za-z.]+", "-", str(getattr(rfdetr, "__version__", "0")))
        target = onnx_cache_dir() / f"rfdetr-{source}-{version}.onnx"
        if not target.is_file():
            emit(localized(
                language,
                "Bereite das Modell einmalig für die Grafikkarte vor (ONNX-Export) …",
                "Preparing the model for the graphics card once (ONNX export) …",
            ))
            with tempfile.TemporaryDirectory(dir=target.parent) as folder:
                exported = Path(model.export(output_dir=folder, format="onnx", verbose=False))
                if exported.is_dir():
                    exported = next(iter(sorted(exported.rglob("*.onnx"))))
                os.replace(exported, target)
        wrapped = OnnxRfdetrModel(model, target, providers)
        card = ""
        if wrapped.providers[0] == "DmlExecutionProvider":
            import teachers
            graphics = teachers.directml_graphics()
            card = f", {graphics['name']}, {graphics['vramGB']:g} GB" if graphics else ""
        emit(localized(
            language,
            f"Erkennung läuft über ONNX Runtime ({wrapped.providers[0]}{card}).",
            f"Detection runs through ONNX Runtime ({wrapped.providers[0]}{card}).",
        ))
        return wrapped
    except Exception as error:  # noqa: BLE001 - PyTorch on the CPU always works
        reason = str(error).strip().splitlines()[0][:200] if str(error).strip() else type(error).__name__
        emit(localized(
            language,
            f"Grafikkarte über ONNX Runtime nicht nutzbar ({reason}) - Erkennung läuft mit PyTorch auf der CPU.",
            f"Graphics card not usable through ONNX Runtime ({reason}) - detection runs with PyTorch on the CPU.",
        ))
        if providers[0] in ONNX_GPU_PROVIDERS:
            gpu_fallback(f"ONNX Runtime ({providers[0]}) could not prepare the model: {reason}", error)
        return model


def load_onnx_package_model(package_dir: Path, manifest: dict[str, Any], language: str = "de") -> OnnxYoloModel:
    weight_name = Path(str(manifest.get("weights", {}).get("file", ""))).name
    weight_path = (package_dir / "weights" / weight_name).resolve()
    if package_dir.resolve() not in weight_path.parents or not weight_path.is_file() or weight_path.suffix != ".onnx":
        raise SystemExit(localized(language, "ONNX-Gewichtsdatei fehlt.", "The ONNX weights file is missing."))
    class_names = [str(item) for item in manifest.get("classNames", [])]
    return OnnxYoloModel(weight_path, class_names, int(manifest.get("inputSize") or 640), language)


def active_library_manifest(project_root: Path) -> tuple[Path, dict[str, Any]] | None:
    """(package directory, manifest) of the activated library model, whatever its size."""
    try:
        active = load_json(project_root / "models" / "active.json")
        library_root = (project_root / "models" / "library").resolve()
        manifest_path = (library_root / str(active["packageID"]) / "manifest.json").resolve()
        if library_root not in manifest_path.parents or not manifest_path.is_file():
            return None
        return manifest_path.parent, load_json(manifest_path)
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None


BASE_DETECTOR_CLASSES = {"nano": "RFDETRNano", "small": "RFDETRSmall", "medium": "RFDETRMedium", "large": "RFDETRLarge"}


def hardware_tier(override: str | None = None) -> str:
    """strong / medium / weak (see teachers.choose_tier); an explicit choice from the app wins."""
    import teachers
    if override in teachers.TIERS:
        return str(override)
    device = detect_device()
    vram_gb = None
    if device == "cuda":
        try:
            import torch
            vram_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
        except Exception:
            vram_gb = None
    elif device == "cpu" and "DmlExecutionProvider" in (onnx_inference_providers() or []):
        graphics = teachers.directml_graphics()
        if graphics is not None:
            device, vram_gb = "directml", graphics["vramGB"]
    return teachers.choose_tier(device, vram_gb, total_memory_bytes() / 1024**3)


# RF-DETR's own input size per model; a model trained larger keeps its size in the library manifest
# ("resolution") and in its run folder, and every load passes it on. Without it RF-DETR would quietly
# shrink the position embeddings back to the default and look at the picture at the smaller size.
DEFAULT_RESOLUTIONS = {"nano": 384, "small": 512, "medium": 576, "large": 704}
# Larger choices for small balls: multiples of 64 (RF-DETR needs 32, its multi-scale steps 64), at most
# 896, where one epoch of Small already takes about three times as long as at 512.
RESOLUTION_CHOICES = (640, 768, 896)
RESOLUTION_FILE = "reco-resolution.json"


def training_resolution(size: str, requested: int | None) -> int:
    """The size a model trains at: the chosen one, never smaller than the model's own."""
    default = DEFAULT_RESOLUTIONS.get(size, 0)
    return max(default, int(requested)) if requested and int(requested) in RESOLUTION_CHOICES else default


def stored_resolution(weights: Path | None, manifest: dict[str, Any] | None = None) -> int | None:
    """The input size a checkpoint was trained at, when it is not the model's default one."""
    candidates: list[Any] = [(manifest or {}).get("resolution")]
    if weights is not None:
        for path in (weights.parent.parent / "manifest.json", weights.parent / RESOLUTION_FILE):
            try:
                candidates.append(load_json(path).get("resolution") if path.is_file() else None)
            except (OSError, ValueError, TypeError, AttributeError, json.JSONDecodeError):
                continue
    for value in candidates:
        try:
            if value and int(value) > 0 and int(value) % 32 == 0:
                return int(value)
        except (TypeError, ValueError):
            continue
    return None


def resolution_kwargs(weights: Path | None, manifest: dict[str, Any] | None = None) -> dict[str, int]:
    resolution = stored_resolution(weights, manifest)
    return {"resolution": resolution} if resolution else {}


def base_detector(size: str, language: str = "de"):
    """Apache-2.0 RF-DETR COCO model of any size N/S/M/L (XL/2XL are PML and not used)."""
    model_class = import_model_class(size, language)
    emit(localized(language, f"Lade Apache-2.0-Basismodell RF-DETR {size} (Teacher) …", f"Loading Apache-2.0 RF-DETR {size} base model (teacher) …"))
    return accelerated_model(model_class(device=detect_device()), None, size, language)


def teacher_size(choice: str | None, tier: str) -> str:
    import teachers
    if choice in BASE_DETECTOR_CLASSES:
        return str(choice)
    return teachers.TEACHER_SIZES[teachers.tier_plan(tier)["teacher"]]


def model_instance(project_root: Path, size: str, trained: bool, language: str = "de"):
    if trained:
        found = active_library_manifest(project_root)
        if found is not None and is_onnx_manifest(found[1]):
            emit(localized(
                language,
                f"Lade importiertes ONNX-Modell: {found[1].get('displayName') or found[1].get('packageID')}",
                f"Loading imported ONNX model: {found[1].get('displayName') or found[1].get('packageID')}",
            ))
            return load_onnx_package_model(found[0], found[1], language)
    if not trained:
        return base_detector(size, language)
    model_class = import_model_class(size, language)
    checkpoint = newest_checkpoint(project_root, size) if trained else None
    kwargs: dict[str, Any] = {"device": detect_device()}
    if checkpoint:
        verify_weights_pickle_safety(checkpoint, language, checkpoint.name)
        kwargs["pretrain_weights"] = str(checkpoint)
        kwargs.update(resolution_kwargs(checkpoint))
        emit(localized(language, f"Lade trainiertes Modell: {checkpoint.name}", f"Loading trained model: {checkpoint.name}"))
    else:
        emit(localized(
            language,
            f"Lade Apache-2.0-Basismodell RF-DETR {size} …",
            f"Loading Apache-2.0 RF-DETR {size} base model …",
        ))
    return accelerated_model(model_class(**kwargs), checkpoint, size, language)


def detection_category_map(target_categories: list[str]) -> dict[str, str]:
    """Merge the base-model COCO alias map for every selected target category.

    ball/puck and player never co-occur in the same sport's category list
    (see sport_categories), so "sports ball"/"person" can only ever resolve
    to one project category per project in practice.
    """
    mapping = {category: category for category in target_categories}
    for category in target_categories:
        if category in {"ball", "puck"}:
            mapping["sports ball"] = category
        elif category == "player":
            mapping["person"] = "player"
    return mapping


def box_iou(first: list[float], second: list[float]) -> float:
    """Intersection over union for two [x1, y1, x2, y2] boxes."""
    left = max(first[0], second[0])
    top = max(first[1], second[1])
    right = min(first[2], second[2])
    bottom = min(first[3], second[3])
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    first_area = max(0.0, first[2] - first[0]) * max(0.0, first[3] - first[1])
    second_area = max(0.0, second[2] - second[0]) * max(0.0, second[3] - second[1])
    union = first_area + second_area - intersection
    return intersection / union if union > 0 else 0.0


def average_precision(recalls: list[float], precisions: list[float]) -> float:
    """All-points interpolated AP used for the transparent local benchmark."""
    padded_recalls = [0.0, *recalls, 1.0]
    padded_precisions = [0.0, *precisions, 0.0]
    for index in range(len(padded_precisions) - 2, -1, -1):
        padded_precisions[index] = max(padded_precisions[index], padded_precisions[index + 1])
    return sum(
        (padded_recalls[index] - padded_recalls[index - 1]) * padded_precisions[index]
        for index in range(1, len(padded_recalls))
        if padded_recalls[index] != padded_recalls[index - 1]
    )


# Ball heights in pixels of the source picture where the comparison splits its count, as a tester did.
SMALL_OBJECT_SIZES = (12, 16, 24)
SMALL_OBJECT_LEVELS = (0.35, 0.5, 0.7)


def small_object_check(
    ground_truth_frames: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    classes: list[str],
    lowest: float,
) -> dict[str, Any]:
    """Found, false and found by size for the ball or puck, at a few confidence levels.

    A box of a few pixels that is off by two pixels fails the IoU 0.5 of evaluate_predictions, although
    it found the ball. Here a find counts when its centre lies within one ball size of the label's
    centre (each label found at most once, most confident first)."""
    report: dict[str, Any] = {}
    levels = sorted({max(lowest, level) for level in SMALL_OBJECT_LEVELS})
    for category in [name for name in classes if name in {"ball", "puck"}]:
        truth = [
            (str(frame.get("id")), float(item.get("x", 0)) + float(item.get("width", 0)) / 2, float(item.get("y", 0)) + float(item.get("height", 0)) / 2,
             max(float(item.get("width", 0)), float(item.get("height", 0)), 1.0), float(item.get("height", 0)))
            for frame in ground_truth_frames for item in frame.get("annotations", []) if item.get("category") == category
        ]
        if not truth:
            continue

        def size_bin(height: float) -> int:
            return sum(height >= edge for edge in SMALL_OBJECT_SIZES)

        totals = [0] * (len(SMALL_OBJECT_SIZES) + 1)
        for *_rest, height in truth:
            totals[size_bin(height)] += 1
        rows = []
        mine = sorted((item for item in predictions if item.get("category") == category), key=lambda item: -float(item.get("confidence", 0)))
        for level in levels:
            used: set[int] = set()
            found_by_size = [0] * len(totals)
            false = 0
            for item in mine:
                if float(item.get("confidence", 0)) < level:
                    break
                x1, y1, x2, y2 = (float(value) for value in item.get("box", [0, 0, 0, 0]))
                cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
                hit = min(
                    (index for index, (frame_id, tx, ty, size, _height) in enumerate(truth)
                     if index not in used and frame_id == str(item.get("frameID")) and math.hypot(cx - tx, cy - ty) <= size),
                    key=lambda index: math.hypot(cx - truth[index][1], cy - truth[index][2]), default=None,
                )
                if hit is None:
                    false += 1
                else:
                    used.add(hit)
                    found_by_size[size_bin(truth[hit][4])] += 1
            rows.append({"threshold": round(level, 2), "found": sum(found_by_size), "falsePositives": false, "foundBySize": found_by_size})
        report[category] = {"groundTruth": len(truth), "sizeEdges": list(SMALL_OBJECT_SIZES), "groundTruthBySize": totals, "levels": rows}
    return report


def evaluate_predictions(
    ground_truth_frames: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    classes: list[str],
    iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Evaluate class-aware detections without uploading images or using COCO tooling."""
    per_class: dict[str, Any] = {}
    total_tp = total_fp = total_fn = 0
    aps: list[float] = []
    matched_ious: list[float] = []
    for category in classes:
        truth_by_frame: dict[str, list[list[float]]] = defaultdict(list)
        for frame in ground_truth_frames:
            for annotation in frame.get("annotations", []):
                if annotation.get("category") != category:
                    continue
                x = float(annotation.get("x", 0))
                y = float(annotation.get("y", 0))
                width = max(0.0, float(annotation.get("width", 0)))
                height = max(0.0, float(annotation.get("height", 0)))
                truth_by_frame[str(frame.get("id"))].append([x, y, x + width, y + height])
        candidates = sorted(
            (item for item in predictions if item.get("category") == category),
            key=lambda item: float(item.get("confidence", 0)),
            reverse=True,
        )
        used: dict[str, set[int]] = defaultdict(set)
        cumulative_tp = cumulative_fp = 0
        recalls: list[float] = []
        precisions: list[float] = []
        class_ious: list[float] = []
        truth_count = sum(len(items) for items in truth_by_frame.values())
        for prediction in candidates:
            frame_id = str(prediction.get("frameID"))
            box = [float(value) for value in prediction.get("box", [0, 0, 0, 0])]
            best_index = -1
            best_iou = 0.0
            for index, truth in enumerate(truth_by_frame.get(frame_id, [])):
                if index in used[frame_id]:
                    continue
                overlap = box_iou(box, truth)
                if overlap > best_iou:
                    best_index, best_iou = index, overlap
            if best_index >= 0 and best_iou >= iou_threshold:
                used[frame_id].add(best_index)
                cumulative_tp += 1
                class_ious.append(best_iou)
            else:
                cumulative_fp += 1
            recalls.append(cumulative_tp / truth_count if truth_count else 0.0)
            precisions.append(cumulative_tp / max(cumulative_tp + cumulative_fp, 1))
        false_negatives = max(0, truth_count - cumulative_tp)
        precision = cumulative_tp / max(cumulative_tp + cumulative_fp, 1)
        recall = cumulative_tp / truth_count if truth_count else (1.0 if not candidates else 0.0)
        f1 = 2 * precision * recall / max(precision + recall, 1e-12)
        ap50 = average_precision(recalls, precisions) if truth_count else 0.0
        if truth_count:
            aps.append(ap50)
        total_tp += cumulative_tp
        total_fp += cumulative_fp
        total_fn += false_negatives
        matched_ious.extend(class_ious)
        per_class[category] = {
            "groundTruth": truth_count,
            "predictions": len(candidates),
            "truePositives": cumulative_tp,
            "falsePositives": cumulative_fp,
            "falseNegatives": false_negatives,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "ap50": ap50,
            "meanIoU": sum(class_ious) / len(class_ious) if class_ious else 0.0,
        }
    precision = total_tp / max(total_tp + total_fp, 1)
    recall = total_tp / max(total_tp + total_fn, 1)
    f1 = 2 * precision * recall / max(precision + recall, 1e-12)
    map50 = sum(aps) / len(aps) if aps else 0.0
    return {
        "iouThreshold": iou_threshold,
        "truePositives": total_tp,
        "falsePositives": total_fp,
        "falseNegatives": total_fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mAP50": map50,
        "meanIoU": sum(matched_ious) / len(matched_ious) if matched_ious else 0.0,
        "qualityScore": 100.0 * (0.7 * map50 + 0.3 * f1),
        "perClass": per_class,
    }


def benchmark_detection_category(detected_name: str, class_id: int | None, sport: str, package_classes: set[str]) -> str | None:
    categories = sport_categories(sport)
    normalized = detected_name.strip().lower()
    if normalized in package_classes:
        return normalized
    if normalized == "sports ball":
        target = "puck" if sport == "hockey" else "ball"
        return target if target in package_classes else None
    if normalized == "person":
        return "player" if "player" in package_classes else None
    if class_id is not None and 0 <= class_id < len(categories):
        indexed = categories[class_id]
        if indexed in package_classes:
            return indexed
    return None


def normalize_detection_batch(predictions: Any, expected_count: int) -> list[Any]:
    """Normalize RF-DETR single/list/nested-list prediction return shapes."""
    if expected_count < 1:
        return []
    if hasattr(predictions, "xyxy"):
        items = [predictions]
    elif isinstance(predictions, (list, tuple)):
        items = list(predictions)
    else:
        raise RuntimeError(f"RF-DETR returned an unsupported prediction type: {type(predictions).__name__}")

    if (
        len(items) == 1
        and expected_count > 1
        and isinstance(items[0], (list, tuple))
        and not hasattr(items[0], "xyxy")
    ):
        items = list(items[0])

    normalized: list[Any] = []
    for index, item in enumerate(items):
        while isinstance(item, (list, tuple)) and len(item) == 1 and not hasattr(item, "xyxy"):
            item = item[0]
        if not hasattr(item, "xyxy"):
            raise RuntimeError(
                f"RF-DETR prediction {index + 1} has no detection boxes "
                f"(type: {type(item).__name__})."
            )
        normalized.append(item)

    if len(normalized) != expected_count:
        raise RuntimeError(
            f"RF-DETR returned {len(normalized)} prediction results for "
            f"{expected_count} input images."
        )
    return normalized


def camera_views(path: Path, folder: Path, number: int) -> list[tuple[Path, tuple[int, int, int, int] | None, tuple[int, int]]]:
    """(file, part of the image or None for all of it, image size) for everything Reco would see of an image."""
    size = image_size(path)
    pieces = reco_export.camera_pieces(*size) if size else []
    if len(pieces) < 2:
        return [(path, None, size or (0, 0))]
    from PIL import Image
    views = []
    with Image.open(path) as opened:
        image = opened.convert("RGB")
    for left, right in pieces:
        target = folder / f"{number}-{left}.jpg"
        image.crop((left, 0, right, size[1])).save(target, quality=95)
        views.append((target, (left, 0, right, size[1]), size))
    return views


def run_benchmark_pass(
    model: Any,
    frames: list[dict[str, Any]],
    package_classes: set[str],
    sport: str,
    threshold: float,
    batch_size: int,
    project_root: Path,
    progress_label: str,
    language: str,
    frames_root: Path | None = None,
) -> tuple[list[dict[str, Any]], float]:
    """Run one model over every benchmark frame, returning (predictions,
    inference_seconds). Shared by benchmark()'s single-model candidates and
    each member of a combined/ensemble candidate, which calls this once per
    member restricted to that member's own category subset (package_classes),
    so evaluate_predictions() sees one merged prediction list either way.

    Every image is looked at whole, as the Reco camera app looks at a camera picture. Only a panorama,
    which Reco never sees, is taken in parts shaped like camera pictures (reco_export.camera_pieces).
    """
    predictions: list[dict[str, Any]] = []
    import sam3_labeler

    inference_seconds = 0.0
    frames_root = (frames_root or project_root / "frames").resolve()
    for start in range(0, len(frames), batch_size):
        batch = frames[start : start + batch_size]
        paths: list[str] = []
        for frame in batch:
            candidate_path = (project_root / str(frame.get("relativePath", ""))).resolve()
            if frames_root not in candidate_path.parents or not candidate_path.is_file():
                raise RuntimeError(f"Benchmark frame is missing: {frame.get('id')}")
            paths.append(str(candidate_path))
        with tempfile.TemporaryDirectory(prefix="reco-benchmark-") as temporary:
            views = [(frame, *view) for number, (frame, path) in enumerate(zip(batch, paths)) for view in camera_views(Path(path), Path(temporary), number)]
            detected: list[Any] = []
            inference_started = time.perf_counter()
            for at in range(0, len(views), batch_size):
                part = [str(view[1]) for view in views[at : at + batch_size]]
                detected += normalize_detection_batch(model.predict(part, threshold=threshold), len(part))
            inference_seconds += time.perf_counter() - inference_started
        per_frame: dict[str, dict[str, list[tuple[tuple[float, ...], float]]]] = {}
        for (frame, _path, window, size), detections in zip(views, detected):
            detection_data = (getattr(detections, "data", {}) or {})
            names = detection_data.get("class_name")
            for index, box in enumerate(detections.xyxy):
                class_id = int(detections.class_id[index]) if getattr(detections, "class_id", None) is not None else None
                detected_name = str(names[index]) if names is not None else ""
                category = benchmark_detection_category(detected_name, class_id, sport, package_classes)
                if not category:
                    continue
                corners, confidence = [float(value) for value in box], float(detections.confidence[index])
                if window is None:
                    predictions.append({"frameID": str(frame.get("id")), "category": category, "confidence": confidence, "box": corners})
                    continue
                corners = [corners[0] + window[0], corners[1], corners[2] + window[0], corners[3]]
                if not sam3_labeler.touches_inner_edge(tuple(corners), window, *size):
                    per_frame.setdefault(str(frame.get("id")), {}).setdefault(category, []).append((tuple(corners), confidence))
        for frame_id, found in per_frame.items():
            predictions += [{"frameID": frame_id, "category": category, "confidence": confidence, "box": list(box)} for box, confidence, category in sam3_labeler.merge_detections(found)]
        emit(localized(language, f"{progress_label}: {min(start + batch_size, len(frames))}/{len(frames)}", f"{progress_label}: {min(start + batch_size, len(frames))}/{len(frames)}"))
    return predictions, inference_seconds


def benchmark(args: argparse.Namespace) -> None:
    project_root = Path(args.project).resolve()
    document = require_project(project_root, args.language)
    ground_truth_path = project_root / "benchmarks" / "ground-truth.json"
    if not ground_truth_path.is_file():
        raise SystemExit(localized(args.language, "Zuerst die geprüften Antworten als Referenz festlegen.", "Freeze the reviewed answers as ground truth first.", "Primero fija las respuestas revisadas como referencia.", "Définissez d’abord les réponses vérifiées comme référence."))
    ground_truth = load_json(ground_truth_path)
    if ground_truth.get("sport") != document.get("sport"):
        raise SystemExit(localized(args.language, "Die Referenz gehört zu einer anderen Sportart.", "The ground truth belongs to a different sport."))
    frames = ground_truth.get("frames", [])
    classes = sorted({annotation.get("category") for frame in frames for annotation in frame.get("annotations", []) if annotation.get("category")})
    if not frames or not classes:
        raise SystemExit(localized(args.language, "Die Referenz enthält keine auswertbaren Markierungen.", "The ground truth contains no evaluable annotations."))
    library_root = (project_root / "models" / "library").resolve()
    candidates: list[tuple[Path, dict[str, Any], Path | None]] = []
    for manifest_path in sorted(library_root.glob("*/manifest.json")) if library_root.is_dir() else []:
        try:
            manifest = load_json(manifest_path)
            if manifest.get("sport") != document.get("sport"):
                continue
            ensemble = manifest.get("ensemble")
            if ensemble:
                members = ensemble.get("members") or []
                member_paths = [(manifest_path.parent / str(member.get("weightsFile", ""))).resolve() for member in members]
                if members and all(member.get("modelSize") in MODEL_CLASSES for member in members) and all(library_root in path.parents and path.is_file() for path in member_paths):
                    candidates.append((manifest_path.parent, manifest, None))
                continue
            weight_path = (manifest_path.parent / "weights" / Path(str(manifest.get("weights", {}).get("file", ""))).name).resolve()
            # RF-DETR checkpoints and ONNX detectors (a YOLO trained here, an imported model) are compared alike.
            known = manifest.get("modelSize") in MODEL_CLASSES or (is_onnx_manifest(manifest) and weight_path.suffix == ".onnx")
            if known and library_root in weight_path.parents and weight_path.is_file():
                candidates.append((manifest_path.parent, manifest, weight_path))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
    if not candidates:
        raise SystemExit(localized(args.language, "Keine kompatiblen Modelle in der lokalen Bibliothek gefunden. Zuerst .recomodel-Pakete importieren.", "No compatible models were found in the local library. Import .recomodel packages first."))
    run_id = f"benchmark-{datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')}"
    run_dir = project_root / "benchmarks" / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    device = detect_device()
    results: list[dict[str, Any]] = []
    threshold = min(0.95, max(0.01, float(args.threshold)))
    for model_index, (package_dir, manifest, weight_path) in enumerate(candidates, start=1):
        package_id = str(manifest.get("packageID") or (weight_path.parent.parent.name if weight_path else package_dir.name))
        emit(localized(args.language, f"Modelltest {model_index}/{len(candidates)}: {package_id}", f"Model test {model_index}/{len(candidates)}: {package_id}"))
        started = time.perf_counter()
        predictions: list[dict[str, Any]] = []
        loaded_models: list[Any] = []
        try:
            package_classes = {str(item) for item in manifest.get("classes", [])}
            inference_seconds = 0.0
            ensemble = manifest.get("ensemble")
            if ensemble:
                # A combined/"baked" model: run each member only for the
                # categories it was assigned, and merge every member's
                # predictions into one list before evaluate_predictions() -
                # which needs no changes, since it just sees predictions.
                for member in ensemble.get("members", []):
                    member_classes = {str(category) for category in member.get("categories", [])}
                    member_model = ensemble_member_model(package_dir, member, args.language)
                    loaded_models.append(member_model)
                    member_profile = training_profile(str(member["modelSize"]), device)
                    member_batch_size = member_profile["batch_size"] if device != "cpu" else 1
                    member_predictions, member_seconds = run_benchmark_pass(
                        member_model, frames, member_classes, str(document["sport"]), threshold, member_batch_size,
                        project_root, package_id, args.language,
                    )
                    predictions.extend(member_predictions)
                    inference_seconds += member_seconds
            elif is_onnx_manifest(manifest):
                model = load_onnx_package_model(package_dir, manifest, args.language)
                loaded_models.append(model)
                predictions, inference_seconds = run_benchmark_pass(
                    model, frames, package_classes, str(document["sport"]), threshold, 1,
                    project_root, package_id, args.language,
                )
            else:
                model_class = import_model_class(str(manifest["modelSize"]), args.language)
                verify_weights_pickle_safety(weight_path, args.language, package_id)
                model = accelerated_model(model_class(pretrain_weights=str(weight_path), device=device, **resolution_kwargs(weight_path, manifest)), weight_path, str(manifest["modelSize"]), args.language)
                loaded_models.append(model)
                profile = training_profile(str(manifest["modelSize"]), device)
                batch_size = profile["batch_size"] if device != "cpu" else 1
                predictions, inference_seconds = run_benchmark_pass(
                    model, frames, package_classes, str(document["sport"]), threshold, batch_size,
                    project_root, package_id, args.language,
                )
            metrics = evaluate_predictions(frames, predictions, classes)
            result = {"packageID": package_id, "modelSize": manifest.get("modelSize"), "classes": sorted(package_classes), "status": "completed", "metrics": metrics, "smallObjects": small_object_check(frames, predictions, classes, threshold), "predictionCount": len(predictions), "totalSeconds": time.perf_counter() - started, "meanLatencyMs": 1000.0 * inference_seconds / max(len(frames), 1)}
            atomic_json(run_dir / f"{package_id}.predictions.json", {"schemaVersion": 1, "packageID": package_id, "datasetID": ground_truth.get("datasetID"), "threshold": threshold, "predictions": predictions})
        except Exception as error:
            result = {"packageID": package_id, "modelSize": manifest.get("modelSize"), "classes": sorted(str(item) for item in manifest.get("classes", [])), "status": "failed", "error": str(error), "totalSeconds": time.perf_counter() - started}
        results.append(result)
        try:
            del loaded_models
            import gc
            gc.collect()
            if device == "mps":
                import torch
                torch.mps.empty_cache()
            elif device == "cuda":
                import torch
                torch.cuda.empty_cache()
        except (NameError, ImportError, AttributeError):
            pass
    successful = [item for item in results if item.get("status") == "completed"]
    successful.sort(key=lambda item: (-float(item["metrics"].get("qualityScore", 0)), -float(item["metrics"].get("mAP50", 0)), float(item.get("meanLatencyMs", math.inf)), str(item.get("packageID"))))
    ranks = {item["packageID"]: index for index, item in enumerate(successful, start=1)}
    for item in results:
        item["rank"] = ranks.get(item.get("packageID"))
    results.sort(key=lambda item: (item.get("rank") is None, item.get("rank") or math.inf, str(item.get("packageID"))))
    report = {"schemaVersion": 1, "runID": run_id, "createdAt": datetime.now(timezone.utc).isoformat(), "sport": document.get("sport"), "datasetID": ground_truth.get("datasetID"), "groundTruthCreatedAt": ground_truth.get("createdAt"), "frameCount": len(frames), "annotationCount": sum(len(frame.get("annotations", [])) for frame in frames), "classes": classes, "modelCount": len(candidates), "successfulModelCount": len(successful), "threshold": threshold, "device": device, "rankingMethod": "70% mAP@0.50 + 30% F1; mean latency is the tie-breaker", "results": results, "privacy": "Images and predictions remained local. This report contains no image data or source video paths."}
    atomic_json(run_dir / "report.json", report)
    atomic_json(project_root / "benchmarks" / "latest.json", report)
    emit(localized(args.language, "Modellvergleich abgeschlossen.", "Model comparison completed.", "Comparación de modelos finalizada.", "Comparaison des modèles terminée."))


def simulate_ball_tracking(args: argparse.Namespace) -> None:
    """Run the active model's ball/puck detection over an already-extracted
    sequence of frame images, for the ball-tracking simulation player.

    Deliberately does not do extraction itself (that's platform-specific glue
    - FrameExtractor.swift on Mac, extract_frames_for_video() in
    local_worker.py on the web) and does not touch project.json - the caller
    extracts a short clip into its own scratch directory first and passes it
    here via --frames-dir, which does not need to be inside the project.

    Prints exactly one JSON blob (the single-JSON action contract
    MLWorker.swift already uses for installModelPackage/activateModel, not
    the streaming-progress contract labeling/train use) so a UI can resolve
    tracking/coasting/lost client-side from the raw per-frame detections
    without another subprocess round trip per adjustment.

    Coordinates are raw pixel positions, not normalized fractions: the caller
    already knows each extracted frame's width/height from its own
    extraction step, so there is no need to read image dimensions here.
    """
    project_root = Path(args.project).resolve()
    document = require_project(project_root, args.language)
    frames_dir = Path(args.frames_dir).resolve()
    if not frames_dir.is_dir():
        raise SystemExit(localized(args.language, "Bildordner für die Simulation wurde nicht gefunden.", "Simulation image folder was not found."))
    image_paths = sorted(path for path in frames_dir.iterdir() if path.suffix.lower() in {".jpg", ".jpeg"})
    if not image_paths:
        raise SystemExit(localized(args.language, "Keine Bilder im Simulationsordner gefunden.", "No images found in the simulation folder."))

    sport = str(document["sport"])
    ball_category = "puck" if sport == "hockey" else "ball"
    category_map = detection_category_map([ball_category])
    device = detect_device()

    model, model_size, package_classes, model_label = simulation_ball_model(args, project_root, ball_category)

    profile = training_profile(model_size, device)
    batch_size = profile["batch_size"] if device != "cpu" else 1
    threshold = min(0.95, max(0.01, float(args.threshold)))
    results: list[dict[str, Any]] = []
    # The model is loaded: "0 of N" tells the caller that detection starts now.
    print(f"RECO_PROGRESS 0 {len(image_paths)}", file=sys.stderr, flush=True)
    # Every finished frame is also appended to --partial, one JSON object per line, so a
    # cancelled run can keep what it has (the single JSON blob below never appears then).
    partial_path = Path(args.partial) if getattr(args, "partial", None) else None
    partial = partial_path.open("w", encoding="utf-8") if partial_path else None
    try:
        if partial:
            partial.write(json.dumps({"model": model_label}, ensure_ascii=False) + "\n")
            partial.flush()
        for start in range(0, len(image_paths), batch_size):
            batch = image_paths[start : start + batch_size]
            detected_batch = normalize_detection_batch(model.predict([str(path) for path in batch], threshold=threshold), len(batch))
            for path, detections in zip(batch, detected_batch):
                box = best_ball_box(detections, category_map, ball_category, package_classes, sport)
                # x/y is the centre; width/height let a caller turn the detection back into a box.
                best = {
                    "x": (box["x1"] + box["x2"]) / 2, "y": (box["y1"] + box["y2"]) / 2, "confidence": box["confidence"],
                    "width": box["x2"] - box["x1"], "height": box["y2"] - box["y1"],
                } if box else None
                results.append({"file": path.name, "ball": best})
                if partial:
                    partial.write(json.dumps(results[-1], ensure_ascii=False) + "\n")
            if partial:
                partial.flush()
            # stderr, not stdout: stdout must stay exactly one JSON blob (see docstring).
            print(f"RECO_PROGRESS {len(results)} {len(image_paths)}", file=sys.stderr, flush=True)
    finally:
        if partial:
            partial.close()

    print(json.dumps({"frames": results, "model": model_label}, ensure_ascii=False))


def simulation_ball_model(args: argparse.Namespace, project_root: Path, ball_category: str) -> tuple[Any, str, set[str] | None, str]:
    """The model a tracking simulation runs: a chosen library package, the ball member of
    the active combined model, or the active model. Returns (model, size used for the batch
    profile, the package's classes or None, display name)."""
    # model_instance()/ensemble_member_model() call emit() internally (e.g.
    # "Loading trained model: ...") - fine for every other action, which
    # streams progress, but the simulation actions' contract is exactly one JSON
    # blob and nothing else on stdout. Suppress emit() while the model loads,
    # restoring it before returning so a caught SystemExit's localized() text
    # still displays normally.
    global emit
    original_emit = emit
    emit = lambda _message: None
    package_id = str(getattr(args, "package", "") or "").strip()
    package_classes: set[str] | None = None
    try:
        active_manifest = None if package_id else active_model_manifest(project_root, args.model)
        ensemble = (active_manifest or {}).get("ensemble") if active_manifest else None
        model_label = str((active_manifest or {}).get("displayName") or (active_manifest or {}).get("packageID") or f"RF-DETR {args.model}")
        if package_id:
            model, model_size, package_classes, model_label = simulation_package_model(project_root, package_id, ball_category, args.language)
        elif ensemble:
            package_dir = (project_root / "models" / "library" / str(active_manifest["packageID"])).resolve()
            member = next((item for item in ensemble.get("members", []) if ball_category in set(item.get("categories", []))), None)
            if member is None:
                raise SystemExit(localized(
                    args.language,
                    f"Kein Modell im aktiven kombinierten Modell kennt „{ball_category}“.",
                    f"No model in the active combined model knows “{ball_category}”.",
                ))
            model = ensemble_member_model(package_dir, member, args.language)
            model_size = str(member["modelSize"])
        else:
            model = model_instance(project_root, args.model, trained=True, language=args.language)
            model_size = args.model
    finally:
        emit = original_emit
    return model, model_size, package_classes, model_label


def best_ball_box(detections: Any, category_map: dict[str, str], ball_category: str, package_classes: set[str] | None, sport: str) -> dict[str, float] | None:
    """The most confident ball/puck detection of one image as {"x1", "y1", "x2", "y2", "confidence"}."""
    detection_data = (getattr(detections, "data", {}) or {})
    names = detection_data.get("class_name")
    best: dict[str, float] | None = None
    for index, box in enumerate(detections.xyxy):
        class_id = int(detections.class_id[index]) if getattr(detections, "class_id", None) is not None else None
        detected_name = str(names[index]) if names is not None else "sports ball" if class_id == 32 else ""
        if category_map.get(detected_name) != ball_category:
            if package_classes is None or benchmark_detection_category(detected_name, class_id, sport, package_classes) != ball_category:
                continue
        confidence = float(detections.confidence[index])
        if best is not None and confidence <= best["confidence"]:
            continue
        x1, y1, x2, y2 = [float(value) for value in box]
        best = {"x1": x1, "y1": y1, "x2": x2, "y2": y2, "confidence": confidence}
    return best


def all_ball_boxes(detections: Any, category_map: dict[str, str], ball_category: str, package_classes: set[str] | None, sport: str) -> list[dict[str, float]]:
    """Every ball/puck detection of one image, most confident first, as {"x1", "y1", "x2", "y2", "confidence"}."""
    detection_data = (getattr(detections, "data", {}) or {})
    names = detection_data.get("class_name")
    boxes: list[dict[str, float]] = []
    for index, box in enumerate(detections.xyxy):
        class_id = int(detections.class_id[index]) if getattr(detections, "class_id", None) is not None else None
        detected_name = str(names[index]) if names is not None else "sports ball" if class_id == 32 else ""
        if category_map.get(detected_name) != ball_category:
            if package_classes is None or benchmark_detection_category(detected_name, class_id, sport, package_classes) != ball_category:
                continue
        x1, y1, x2, y2 = [float(value) for value in box]
        boxes.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "confidence": float(detections.confidence[index])})
    return sorted(boxes, key=lambda item: -item["confidence"])


def find_extra_balls(args: argparse.Namespace) -> None:
    """Look at whole frames again for balls the tracking simulation did not follow: it keeps one
    ball per image, but a second ball may lie at the edge or on the floor, and a frame that
    becomes a training image should show every ball. --requests is a JSON file
    [{"file"}, ...]. Prints one JSON blob {"frames": [{"file", "balls": [{"x", "y", "width",
    "height", "confidence"}, ...]}], "model"} with boxes (top left corner and size) in
    full-frame pixels. Nothing is written to the project - the caller decides what is kept."""
    project_root = Path(args.project).resolve()
    document = require_project(project_root, args.language)
    frames_dir = Path(args.frames_dir).resolve()
    requests = load_json(Path(args.requests))
    if not isinstance(requests, list) or not requests:
        raise SystemExit(localized(args.language, "Keine Bilder zum Prüfen übergeben.", "No images were passed to check."))
    sport = str(document["sport"])
    ball_category = "puck" if sport == "hockey" else "ball"
    category_map = detection_category_map([ball_category])
    model, _model_size, package_classes, model_label = simulation_ball_model(args, project_root, ball_category)
    threshold = min(0.95, max(0.01, float(args.threshold)))
    results: list[dict[str, Any]] = []
    for request in requests:
        name = Path(str(request.get("file", ""))).name
        source = (frames_dir / name).resolve()
        balls: list[dict[str, float]] = []
        if frames_dir in source.parents and source.is_file():
            detections = normalize_detection_batch(model.predict([str(source)], threshold=threshold), 1)[0]
            balls = [
                {"x": box["x1"], "y": box["y1"], "width": max(box["x2"] - box["x1"], 1.0), "height": max(box["y2"] - box["y1"], 1.0), "confidence": box["confidence"]}
                for box in all_ball_boxes(detections, category_map, ball_category, package_classes, sport)
            ]
        results.append({"file": name, "balls": balls})
        print(f"RECO_PROGRESS {len(results)} {len(requests)}", file=sys.stderr, flush=True)
    print(json.dumps({"frames": results, "model": model_label}, ensure_ascii=False))


def find_balls_closely(args: argparse.Namespace) -> None:
    """The most likely ball of every image of a folder, for the search for tricky pictures
    (hard_cases.py) and for watching the ball tracking on wide videos. The detector shrinks every image to a few hundred pixels, and on a wide one the
    ball is gone then, so wide images are also looked at in the same tiles as labeling uses.

    Prints one JSON blob {"frames": [{"file", "ball": {"x", "y" (centre), "width", "height",
    "confidence"} | null}], "model"}. Weak finds are included; the caller decides what counts.
    --partial works as in simulate_ball_tracking."""
    from PIL import Image
    import sam3_labeler

    project_root = Path(args.project).resolve()
    document = require_project(project_root, args.language)
    paths = sorted(path for path in Path(args.frames_dir).resolve().iterdir() if path.suffix.lower() == ".jpg")
    sport = str(document["sport"])
    ball_category = "puck" if sport == "hockey" else "ball"
    category_map = detection_category_map([ball_category])
    model, model_size, package_classes, model_label = simulation_ball_model(args, project_root, ball_category)
    device = detect_device()
    batch_size = training_profile(model_size, device)["batch_size"] if device != "cpu" else 1
    results: list[dict[str, Any]] = []
    print(f"RECO_PROGRESS 0 {len(paths)}", file=sys.stderr, flush=True)
    partial_path = Path(args.partial) if args.partial else None
    if partial_path:
        partial_path.write_text(json.dumps({"model": model_label}, ensure_ascii=False) + "\n", encoding="utf-8")
    with tempfile.TemporaryDirectory(prefix="reco-balls-") as scratch:
        for path in paths:
            with Image.open(path) as source:
                image = source.convert("RGB")
            width, height = image.size
            windows = [None, *(sam3_labeler.tiles(width, height) if max(width, height) > sam3_labeler.TILE_ABOVE else [])]
            files = [path]
            for number, window in enumerate(windows[1:]):
                files.append(Path(scratch) / f"{number}.jpg")
                image.crop(window).save(files[-1], quality=95)
            best: dict[str, float] | None = None
            for start in range(0, len(files), batch_size):
                batch = files[start:start + batch_size]
                for window, detections in zip(windows[start:], normalize_detection_batch(model.predict([str(item) for item in batch], threshold=args.threshold), len(batch))):
                    left, top = window[:2] if window else (0, 0)
                    for box in all_ball_boxes(detections, category_map, ball_category, package_classes, sport):
                        corners = (box["x1"] + left, box["y1"] + top, box["x2"] + left, box["y2"] + top)
                        if (best is None or box["confidence"] > best["confidence"]) and not (window and sam3_labeler.touches_inner_edge(corners, window, width, height)):
                            best = {"x": (corners[0] + corners[2]) / 2, "y": (corners[1] + corners[3]) / 2, "width": corners[2] - corners[0], "height": corners[3] - corners[1], "confidence": box["confidence"]}
            results.append({"file": path.name, "ball": best})
            if partial_path:
                with partial_path.open("a", encoding="utf-8") as partial:
                    partial.write(json.dumps(results[-1], ensure_ascii=False) + "\n")
            print(f"RECO_PROGRESS {len(results)} {len(paths)}", file=sys.stderr, flush=True)
    print(json.dumps({"frames": results, "model": model_label}, ensure_ascii=False))


def gap_search_window(x: float, y: float, radius: float, width: int, height: int, minimum: int = 384) -> tuple[int, int, int, int]:
    """Square window (left, top, right, bottom) around a predicted ball position, at least
    `minimum` pixels wide so the model still sees some surroundings, moved back inside the
    image at its edges."""
    side = int(min(max(2 * radius, minimum), width, height))
    left = int(min(max(x - side / 2, 0), width - side))
    top = int(min(max(y - side / 2, 0), height - side))
    return left, top, left + side, top + side


def recover_ball_gaps(args: argparse.Namespace) -> None:
    """Second look at simulation frames in which the ball was missed between two detections
    (teachers.ball_gaps picks them): cut a window around the expected position out of the
    frame and run the same model on that window alone. The detector scales every image down
    to its input size, so a ball of a few pixels is several times larger in the window than
    it was in the full frame.

    --requests is a JSON file [{"file", "x", "y", "radius"}, ...]. Prints exactly one JSON
    blob (the contract simulate_ball_tracking uses): {"frames": [{"file", "ball": {"x", "y",
    "width", "height", "confidence"} | null}], "model"} with boxes in full-frame pixels.
    Nothing is written to the project - the caller decides what becomes a review candidate."""
    project_root = Path(args.project).resolve()
    document = require_project(project_root, args.language)
    frames_dir = Path(args.frames_dir).resolve()
    requests = load_json(Path(args.requests))
    if not isinstance(requests, list) or not requests:
        raise SystemExit(localized(args.language, "Keine Lücken zum Nachsuchen übergeben.", "No gaps were passed for the second look."))

    sport = str(document["sport"])
    ball_category = "puck" if sport == "hockey" else "ball"
    category_map = detection_category_map([ball_category])
    model, _model_size, package_classes, model_label = simulation_ball_model(args, project_root, ball_category)
    threshold = min(0.95, max(0.01, float(args.threshold)))
    from PIL import Image

    results: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="reco-gaps-") as scratch:
        for number, request in enumerate(requests, start=1):
            name = Path(str(request.get("file", ""))).name
            source = (frames_dir / name).resolve()
            ball = None
            if frames_dir in source.parents and source.is_file():
                with Image.open(source) as image:
                    window = gap_search_window(float(request["x"]), float(request["y"]), float(request.get("radius") or 0.0), image.width, image.height)
                    crop_path = Path(scratch) / f"{number:04d}.png"
                    image.convert("RGB").crop(window).save(crop_path)
                detections = normalize_detection_batch(model.predict([str(crop_path)], threshold=threshold), 1)[0]
                crop_path.unlink(missing_ok=True)
                box = best_ball_box(detections, category_map, ball_category, package_classes, sport)
                if box:
                    ball = {
                        "x": window[0] + box["x1"], "y": window[1] + box["y1"],
                        "width": max(box["x2"] - box["x1"], 1.0), "height": max(box["y2"] - box["y1"], 1.0),
                        "confidence": box["confidence"],
                    }
            results.append({"file": name, "ball": ball})
            # stderr, not stdout: stdout must stay exactly one JSON blob (see docstring).
            print(f"RECO_PROGRESS {len(results)} {len(requests)}", file=sys.stderr, flush=True)

    print(json.dumps({"frames": results, "model": model_label}, ensure_ascii=False))


def simulation_package_model(project_root: Path, package_id: str, ball_category: str, language: str) -> tuple[Any, str, set[str], str]:
    """Load one library package (RF-DETR, imported ONNX YOLO or a combined model's
    ball member) for the tracking simulation, so two simulations can compare two
    models without changing which model is active. Returns (model, size used for the
    batch profile, the package's classes, display name)."""
    library_root = (project_root / "models" / "library").resolve()
    package_dir = (library_root / package_id).resolve()
    manifest_path = package_dir / "manifest.json"
    if library_root not in package_dir.parents or not manifest_path.is_file():
        raise SystemExit(localized(language, f"Modell nicht in der Bibliothek gefunden: {package_id}", f"Model not found in the library: {package_id}"))
    manifest = load_json(manifest_path)
    label = str(manifest.get("displayName") or manifest.get("packageID") or package_id)
    classes = {str(item) for item in manifest.get("classes", [])}
    if ball_category not in classes:
        raise SystemExit(localized(language, f"„{label}“ erkennt keine Klasse „{ball_category}“.", f"“{label}” does not detect the class “{ball_category}”."))
    ensemble = manifest.get("ensemble")
    if ensemble:
        member = next((item for item in ensemble.get("members", []) if ball_category in set(item.get("categories", []))), None)
        if member is None:
            raise SystemExit(localized(language, f"Kein Modell in „{label}“ kennt „{ball_category}“.", f"No model in “{label}” knows “{ball_category}”."))
        return ensemble_member_model(package_dir, member, language), str(member["modelSize"]), classes, label
    if is_onnx_manifest(manifest):
        return load_onnx_package_model(package_dir, manifest, language), "nano", classes, label
    size = str(manifest.get("modelSize") or "")
    if size not in MODEL_CLASSES:
        raise SystemExit(localized(language, f"Unbekannte Modellgröße in „{label}“.", f"Unknown model size in “{label}”."))
    weight_path = (package_dir / "weights" / Path(str(manifest.get("weights", {}).get("file", ""))).name).resolve()
    if package_dir not in weight_path.parents or not weight_path.is_file():
        raise SystemExit(localized(language, f"Gewichtsdatei fehlt: {label}", f"Weights file is missing: {label}"))
    model_class = import_model_class(size, language)
    verify_weights_pickle_safety(weight_path, language, package_id)
    return accelerated_model(model_class(pretrain_weights=str(weight_path), device=detect_device(), **resolution_kwargs(weight_path, manifest)), weight_path, size, language), size, classes, label


def box_iou_xywh(first: tuple[float, float, float, float], second: tuple[float, float, float, float]) -> float:
    """Intersection over union for x/y/width/height boxes."""
    ax, ay, aw, ah = first
    bx, by, bw, bh = second
    left, top = max(ax, bx), max(ay, by)
    right, bottom = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    intersection = max(0.0, right - left) * max(0.0, bottom - top)
    union = max(0.0, aw * ah) + max(0.0, bw * bh) - intersection
    return intersection / union if union > 0 else 0.0


# Typical referee attire per supported sport, used only as a best-effort hint (see
# referee_clothing_checker) - actual colors vary by league/level and this is not a
# substitute for a custom-trained model. "solid": one flat color, top and bottom
# alike. "solid_two_tone": a distinct top color and bottom color (basketball's
# grey shirt / black pants is very consistent). "stripes_black_white": the
# classic "zebra" officiating shirt used across several sports.
REFEREE_CLOTHING_PROFILES: dict[str, dict[str, Any]] = {
    "football": {"style": "solid", "colors": ["black"]},
    "futsal": {"style": "solid", "colors": ["black"]},
    "basketball": {"style": "solid_two_tone", "top": "grey", "bottom": "black"},
    "handball": {"style": "solid", "colors": ["black"]},
    "hockey": {"style": "stripes_black_white"},
    "rugby": {"style": "solid", "colors": ["black", "yellow", "orange", "red"]},
    "american_football": {"style": "stripes_black_white"},
    "lacrosse": {"style": "stripes_black_white"},
}


def _clothing_color_fraction(hsv_region: Any, color: str) -> float:
    """Fraction of pixels in an HSV image region within a named clothing-color band."""
    if hsv_region.size == 0:
        return 0.0
    hue, saturation, value = hsv_region[..., 0], hsv_region[..., 1], hsv_region[..., 2]
    if color == "black":
        mask = value < 70
    elif color == "white":
        mask = (saturation < 40) & (value > 190)
    elif color == "grey":
        mask = (saturation < 45) & (value >= 70) & (value <= 190)
    elif color == "yellow":
        mask = (hue >= 20) & (hue <= 34) & (saturation > 90) & (value > 90)
    elif color == "orange":
        mask = (hue >= 8) & (hue < 20) & (saturation > 90) & (value > 90)
    elif color == "red":
        mask = ((hue < 8) | (hue > 172)) & (saturation > 90) & (value > 90)
    else:
        return 0.0
    return float(mask.mean())


def referee_clothing_checker(
    sport: str,
) -> Callable[[Any, tuple[float, float, float, float]], bool] | None:
    """Best-effort clothing heuristic: does a detected person's crop match this
    sport's typical referee uniform (see REFEREE_CLOTHING_PROFILES)?

    This is a hint, not a verdict - a matching box still carries source="auto"
    and needs the same manual review as any other automatic suggestion, since
    team colors, lighting, and camera quality can all produce a false match.
    Returns None when OpenCV isn't installed or the sport has no documented
    profile - callers should then skip the heuristic entirely.
    """
    profile = REFEREE_CLOTHING_PROFILES.get(sport)
    if profile is None:
        return None
    try:
        import cv2
    except ImportError:
        return None

    style = profile.get("style")
    solid_threshold = 0.45
    stripe_threshold = 0.20

    def matches(image: Any, box: tuple[float, float, float, float]) -> bool:
        x1, y1, x2, y2 = box
        height, width = image.shape[:2]
        left, top = max(0, int(x1)), max(0, int(y1))
        right, bottom = min(width, int(x2)), min(height, int(y2))
        if right - left < 6 or bottom - top < 10:
            return False
        crop = image[top:bottom, left:right]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        # A crude standing-person proxy (no pose estimation): the top ~55% of the
        # box is torso/arms, the rest legs - close enough to tell a grey shirt
        # from black pants, or check the torso for zebra stripes.
        split = int(hsv.shape[0] * 0.55)
        torso, legs = hsv[:split], hsv[split:]

        if style == "stripes_black_white":
            black = _clothing_color_fraction(torso, "black")
            white = _clothing_color_fraction(torso, "white")
            return black >= stripe_threshold and white >= stripe_threshold and (black + white) >= 0.5
        if style == "solid_two_tone":
            return (
                _clothing_color_fraction(torso, profile["top"]) >= solid_threshold
                and _clothing_color_fraction(legs, profile["bottom"]) >= solid_threshold
            )
        if style == "solid":
            colors = profile.get("colors", [])
            return (
                any(_clothing_color_fraction(torso, color) >= solid_threshold for color in colors)
                and any(_clothing_color_fraction(legs, color) >= solid_threshold for color in colors)
            )
        return False

    return matches


CATEGORY_ASPECT_BOUNDS: dict[str, tuple[float, float]] = {
    # (min width/height, max width/height). ball/puck are the original,
    # empirically-tuned values. The rest are a first documented estimate,
    # not validated against real footage: player/referee/goalkeeper assume a
    # roughly upright person (generous on the wide side for crouching/arms-out
    # poses); hoop is a compact, slightly-wide structure; goal is wide
    # (mouth width dominates); goalpost is tall and narrow (the uprights).
    # These are the first thing to retune if refinement looks wrong for a class.
    "ball": (0.32, 3.1),
    "puck": (0.14, 4.8),
    "player": (0.20, 1.3),
    "referee": (0.20, 1.3),
    "goalkeeper": (0.20, 1.3),
    "hoop": (0.5, 2.5),
    "goal": (1.5, 6.0),
    "goalpost": (0.05, 0.6),
}


def plausible_refined_box(
    original: tuple[float, float, float, float],
    candidate: tuple[float, float, float, float],
    category: str,
) -> bool:
    """Reject aggressive OpenCV changes before they can become suggestions.

    grabCut can return a contour that has drifted onto a nearby object,
    shadow, or advertising board instead of the annotated one - a real risk
    for person-shaped categories in particular, since two overlapping
    players can merge into a single foreground blob. These thresholds are a
    cheap plausibility filter, not a learned model: a refined box must stay
    close in size (0.20x-2.20x area), overlap the original detection
    meaningfully (IoU >= 0.15), stay centered near it (shift <= ~half the
    original box diagonal), and keep a plausible aspect ratio for its
    category (see CATEGORY_ASPECT_BOUNDS) - this is what should catch a
    blob that merged two overlapping players, since it would come out much
    wider than a single person. Area-ratio and center-shift stay the same
    across every category; only the aspect-ratio range is category-specific.
    """
    ox, oy, ow, oh = original
    cx, cy, cw, ch = candidate
    if min(ow, oh, cw, ch) < 3.0:
        return False
    area_ratio = (cw * ch) / max(ow * oh, 1.0)
    if not 0.20 <= area_ratio <= 2.20 or box_iou_xywh(original, candidate) < 0.15:
        return False
    original_center = (ox + ow / 2.0, oy + oh / 2.0)
    candidate_center = (cx + cw / 2.0, cy + ch / 2.0)
    center_shift = math.hypot(candidate_center[0] - original_center[0], candidate_center[1] - original_center[1])
    if center_shift > math.hypot(ow, oh) * 0.48:
        return False
    aspect = cw / max(ch, 1.0)
    low, high = CATEGORY_ASPECT_BOUNDS.get(category, CATEGORY_ASPECT_BOUNDS["ball"])
    return low <= aspect <= high


def opencv_refined_box(image: Any, annotation: dict[str, Any], cv2: Any, np: Any) -> tuple[tuple[float, float, float, float], float] | None:
    """Propose a tighter foreground box inside a detector-provided region."""
    image_height, image_width = image.shape[:2]
    original = (
        float(annotation.get("x", 0)), float(annotation.get("y", 0)),
        float(annotation.get("width", 0)), float(annotation.get("height", 0)),
    )
    x, y, width, height = original
    if min(width, height) < 5 or image_width < 2 or image_height < 2:
        return None
    margin = max(4, int(round(max(width, height) * 0.65)))
    left, top = max(0, int(math.floor(x)) - margin), max(0, int(math.floor(y)) - margin)
    right = min(image_width, int(math.ceil(x + width)) + margin)
    bottom = min(image_height, int(math.ceil(y + height)) + margin)
    roi = image[top:bottom, left:right]
    if roi.size == 0 or roi.shape[0] < 6 or roi.shape[1] < 6:
        return None
    rectangle = (
        max(1, int(round(x - left))), max(1, int(round(y - top))),
        min(roi.shape[1] - 2, max(3, int(round(width)))),
        min(roi.shape[0] - 2, max(3, int(round(height)))),
    )
    if rectangle[0] + rectangle[2] >= roi.shape[1]:
        rectangle = (rectangle[0], rectangle[1], roi.shape[1] - rectangle[0] - 1, rectangle[3])
    if rectangle[1] + rectangle[3] >= roi.shape[0]:
        rectangle = (rectangle[0], rectangle[1], rectangle[2], roi.shape[0] - rectangle[1] - 1)
    if rectangle[2] < 3 or rectangle[3] < 3:
        return None
    mask = np.zeros(roi.shape[:2], np.uint8)
    background = np.zeros((1, 65), np.float64)
    foreground = np.zeros((1, 65), np.float64)
    try:
        cv2.grabCut(roi, mask, rectangle, background, foreground, 3, cv2.GC_INIT_WITH_RECT)
    except cv2.error:
        return None
    foreground_mask = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD), 255, 0).astype("uint8")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    foreground_mask = cv2.morphologyEx(foreground_mask, cv2.MORPH_OPEN, kernel)
    foreground_mask = cv2.morphologyEx(foreground_mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(foreground_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best: tuple[tuple[float, float, float, float], float] | None = None
    original_area = max(width * height, 1.0)
    original_center = (x + width / 2.0, y + height / 2.0)
    for contour in contours:
        rx, ry, rw, rh = cv2.boundingRect(contour)
        padding = max(1.0, round(max(rw, rh) * 0.08))
        candidate = (
            max(0.0, left + rx - padding), max(0.0, top + ry - padding),
            min(float(image_width), left + rx + rw + padding) - max(0.0, left + rx - padding),
            min(float(image_height), top + ry + rh + padding) - max(0.0, top + ry - padding),
        )
        if not plausible_refined_box(original, candidate, str(annotation.get("category", "ball"))):
            continue
        candidate_area = max(candidate[2] * candidate[3], 1.0)
        fill = min(1.0, float(cv2.contourArea(contour)) / max(rw * rh, 1))
        center = (candidate[0] + candidate[2] / 2.0, candidate[1] + candidate[3] / 2.0)
        center_score = max(0.0, 1.0 - math.hypot(center[0] - original_center[0], center[1] - original_center[1]) / max(math.hypot(width, height), 1.0))
        area_score = max(0.0, 1.0 - abs(math.log(candidate_area / original_area)) / math.log(5.0))
        # Staying centered on the original detection matters most (a grabCut contour
        # that drifts to a neighboring object is the main failure mode this guards
        # against); overlap, fill, and area agreement matter less but still count.
        score = 0.40 * center_score + 0.30 * box_iou_xywh(original, candidate) + 0.15 * fill + 0.15 * area_score
        if score >= 0.46 and (best is None or score > best[1]):
            best = (candidate, score)
    return best


SAM_MIN_IOU = 0.75


def sam2_refiner(project_root: Path, method: str, tier: str | None, language: str):
    """SAM 2 only when explicitly chosen (method "sam2"); "auto" and "opencv" keep OpenCV.
    A first comparison against existing labels showed no measurable gain from SAM 2 (its masks
    drop arms and legs of moving players), so it stays opt-in until a hand-checked set proves
    otherwise. The model size follows the hardware tier (small on a weak tier)."""
    import teachers
    if method != "sam2":
        return None, None
    model_id = teachers.tier_plan(tier or hardware_tier())["refiner"] or ("sam2.1-hiera-small" if method == "sam2" else None)
    if model_id is None:
        return None, None
    try:
        model_dir = download_registry_model(project_root, model_id, language)
        return teachers.Sam2Refiner(model_dir, detect_device()), model_id
    except Exception as error:
        if method == "sam2":
            raise
        emit(localized(language, f"SAM 2 nicht verfügbar ({error}); verfeinere mit OpenCV.", f"SAM 2 not available ({error}); refining with OpenCV."))
        return None, None


def refinable_annotations(frame: dict[str, Any]) -> list[dict[str, Any]]:
    """Boxes eligible for a one-time OpenCV tightening pass.

    Applies to both automatic and manually-drawn boxes of a category
    plausible_refined_box knows how to judge (see CATEGORY_ASPECT_BOUNDS) - by
    explicit user request, since manual boxes were previously always left
    untouched on principle. Each refined box keeps its original coordinates
    under "opencvRefinement" and its own plausibility checks (area ratio, IoU,
    center shift, aspect ratio) still apply regardless of source, so this
    can't silently drift a box onto the wrong object. Already-refined boxes
    are skipped so a repeated run doesn't keep nudging the same box.
    """
    return [
        item for item in frame.get("annotations", [])
        if item.get("category") in CATEGORY_ASPECT_BOUNDS
        and not item.get("opencvRefinement") and not item.get("refinement")
    ]


def refine_boxes(args: argparse.Namespace) -> None:
    """Refine boxes of a refinable category (automatic and manual); see refinable_annotations()."""
    try:
        import cv2
        import numpy as np
    except ImportError as error:
        raise SystemExit(localized(
            args.language,
            "OpenCV fehlt. Bitte zuerst „ML einrichten“ ausführen.",
            "OpenCV is missing. Run “Set up ML” first.",
            "Falta OpenCV. Ejecuta primero «Configurar ML».",
            "OpenCV manque. Lancez d’abord « Configurer le ML ».",
        )) from error
    project_root = Path(args.project).resolve()
    document = require_project(project_root, args.language)
    refiner, refiner_id = sam2_refiner(project_root, getattr(args, "method", "auto"), getattr(args, "tier", None), args.language)
    checked = refined = unchanged = unreadable = 0
    work = [frame for frame in document.get("frames", []) if refinable_annotations(frame)]
    for done, frame in enumerate(work, start=1):
        print(f"RECO_PROGRESS {done} {len(work)}", file=sys.stderr, flush=True)
        eligible = refinable_annotations(frame)
        image = cv2.imread(str(project_root / frame["relativePath"]), cv2.IMREAD_COLOR)
        if image is None:
            unreadable += 1
            continue
        if refiner is not None:
            from PIL import Image
            proposals = refiner.refine(Image.fromarray(image[:, :, ::-1]), [(float(a["x"]), float(a["y"]), float(a["width"]), float(a["height"])) for a in eligible])
            for annotation, candidate in zip(eligible, proposals):
                checked += 1
                original = {key: float(annotation.get(key, 0)) for key in ("x", "y", "width", "height")}
                box = (original["x"], original["y"], original["width"], original["height"])
                # SAM 2 masks tend to drop arms and legs of moving players; only small, confident
                # corrections are taken over (IoU >= 0.75 with the box it started from).
                if candidate is None or not plausible_refined_box(box, candidate, str(annotation.get("category", "ball"))) or box_iou_xywh(box, candidate) < SAM_MIN_IOU:
                    unchanged += 1
                    continue
                annotation.update({"x": candidate[0], "y": candidate[1], "width": candidate[2], "height": candidate[3]})
                annotation["refinement"] = {"method": refiner_id, "original": original}
                refined += 1
            continue
        for annotation in eligible:
            checked += 1
            original = {key: float(annotation.get(key, 0)) for key in ("x", "y", "width", "height")}
            result = opencv_refined_box(image, annotation, cv2, np)
            if result is None:
                unchanged += 1
                continue
            candidate, score = result
            annotation.update({"x": candidate[0], "y": candidate[1], "width": candidate[2], "height": candidate[3]})
            annotation["opencvRefinement"] = {"method": "grabcut-contour-v1", "score": round(score, 4), "original": original}
            refined += 1
    document["updatedAt"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    atomic_json(project_file(project_root), document)
    if refiner is not None:
        emit(localized(
            args.language,
            f"SAM-2-Verfeinerung abgeschlossen: {refined} von {checked} Boxen plausibel angepasst, {unchanged} sicherheitshalber unverändert, {unreadable} Bilder nicht lesbar. Die ursprünglichen Koordinaten bleiben gespeichert.",
            f"SAM 2 refinement finished: plausibly adjusted {refined} of {checked} boxes, kept {unchanged} unchanged for safety, {unreadable} images unreadable. The original coordinates remain stored.",
            f"Refinado con SAM 2 terminado: {refined} de {checked} cuadros ajustados; {unchanged} sin cambios por seguridad y {unreadable} imágenes ilegibles. Las coordenadas originales se conservan.",
            f"Affinage SAM 2 terminé : {refined} boîtes ajustées sur {checked} ; {unchanged} conservées par sécurité et {unreadable} images illisibles. Les coordonnées d’origine restent enregistrées.",
        ))
        return
    emit(localized(
        args.language,
        f"OpenCV-Prüfung abgeschlossen: {refined} von {checked} Boxen (automatisch und manuell) plausibel verfeinert; {unchanged} sicherheitshalber unverändert, {unreadable} Bilder nicht lesbar. Die ursprünglichen Koordinaten jeder verfeinerten Box bleiben gespeichert.",
        f"OpenCV review completed: plausibly refined {refined} of {checked} boxes (automatic and manual); kept {unchanged} unchanged for safety, {unreadable} images unreadable. Each refined box's original coordinates remain stored.",
        f"Revisión OpenCV finalizada: {refined} de {checked} cuadros (automáticos y manuales) se refinaron; {unchanged} quedaron sin cambios por seguridad y {unreadable} imágenes no se pudieron leer. Las coordenadas originales de cada cuadro refinado permanecen guardadas.",
        f"Vérification OpenCV terminée : {refined} boîtes (automatiques et manuelles) affinées sur {checked} ; {unchanged} conservées par sécurité et {unreadable} images illisibles. Les coordonnées d’origine de chaque boîte affinée restent enregistrées.",
    ))


def predict_boxes(
    model: Any,
    project_root: Path,
    frames: list[dict[str, Any]],
    target_categories: list[str],
    category_map: dict[str, str],
    threshold: float,
    batch_size: int,
) -> dict[str, list[dict[str, Any]]]:
    """Run model over frames' images, returning each frame's raw detected boxes
    for target_categories (category/x/y/width/height/confidence, keyed by frame
    id) without writing anything to the frame itself. Used by the consistency check, which
    compares a second detector's boxes with the stored ones.
    """
    wanted = set(target_categories)
    boxes_by_frame: dict[str, list[dict[str, Any]]] = {}
    for start in range(0, len(frames), batch_size):
        batch = frames[start : start + batch_size]
        paths = [str(project_root / frame["relativePath"]) for frame in batch]
        detections_batch = normalize_detection_batch(model.predict(paths, threshold=threshold), len(batch))
        for frame, detections in zip(batch, detections_batch):
            names = detections.data.get("class_name") if hasattr(detections, "data") else None
            found: list[dict[str, Any]] = []
            for index, box in enumerate(detections.xyxy):
                if names is not None:
                    detected_name = str(names[index])
                else:
                    class_id = int(detections.class_id[index])
                    detected_name = "person" if class_id == 0 else "sports ball" if class_id == 32 else ""
                category = category_map.get(detected_name)
                if not category or category not in wanted:
                    continue
                x1, y1, x2, y2 = [float(value) for value in box]
                found.append({
                    "category": category,
                    "x": max(x1, 0.0),
                    "y": max(y1, 0.0),
                    "width": max(x2 - x1, 1.0),
                    "height": max(y2 - y1, 1.0),
                    "confidence": float(detections.confidence[index]),
                })
            boxes_by_frame[frame["id"]] = found
    return boxes_by_frame


def compute_disagreement(
    primary_boxes: list[dict[str, Any]],
    secondary_boxes: list[dict[str, Any]],
    iou_threshold: float = 0.3,
) -> float:
    """Fraction of boxes (across both sets) that have no matching counterpart in
    the other set, greedily matched per category by best IoU. 0.0 means full
    agreement (or both sets empty); 1.0 means total disagreement.
    """
    total = len(primary_boxes) + len(secondary_boxes)
    if total == 0:
        return 0.0
    matched_secondary: set[int] = set()
    unmatched_primary = 0
    for primary in primary_boxes:
        primary_box = [primary["x"], primary["y"], primary["x"] + primary["width"], primary["y"] + primary["height"]]
        best_index = -1
        best_iou = 0.0
        for index, secondary in enumerate(secondary_boxes):
            if index in matched_secondary or secondary["category"] != primary["category"]:
                continue
            secondary_box = [secondary["x"], secondary["y"], secondary["x"] + secondary["width"], secondary["y"] + secondary["height"]]
            overlap = box_iou(primary_box, secondary_box)
            if overlap > best_iou:
                best_index, best_iou = index, overlap
        if best_index >= 0 and best_iou >= iou_threshold:
            matched_secondary.add(best_index)
        else:
            unmatched_primary += 1
    unmatched_secondary = len(secondary_boxes) - len(matched_secondary)
    return (unmatched_primary + unmatched_secondary) / total


def flag_temporal_outliers(
    frames: list[dict[str, Any]],
    max_gap_seconds: float = 5.0,
    deviation_fraction: float = 0.15,
) -> None:
    """Flag candidate frames whose single-instance category box (e.g. the ball)
    sits far from where linear interpolation between its temporal neighbors in
    the same video would put it - reusing the neighbor-interpolation idea
    behind BallTrackingResolver.swift's trajectory reasoning, adapted for
    sparse/unevenly-sampled training frames rather than a dense video. Mutates
    frames in place, appending "temporal-outlier" to reviewFlags. A frame with
    zero or multiple boxes of a category is skipped for that category
    (ambiguous which instance to track) - mirrors how the ball-tracking
    simulation already reduces to one detection per frame.
    """
    by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for frame in frames:
        if "videoID" not in frame or "timestamp" not in frame:
            continue
        by_video[frame["videoID"]].append(frame)
    for video_frames in by_video.values():
        ordered = sorted(video_frames, key=lambda frame: frame["timestamp"])
        categories = {
            annotation.get("category")
            for frame in ordered
            for annotation in frame.get("annotations", [])
            if annotation.get("category")
        }
        for category in categories:
            points: list[tuple[int, float, float, float]] = []
            for index, frame in enumerate(ordered):
                boxes = [item for item in frame.get("annotations", []) if item.get("category") == category]
                if len(boxes) != 1:
                    continue
                box = boxes[0]
                points.append((index, float(frame["timestamp"]), box["x"] + box["width"] / 2, box["y"] + box["height"] / 2))
            for point_index in range(1, len(points) - 1):
                frame_index, timestamp, cx, cy = points[point_index]
                frame = ordered[frame_index]
                if frame.get("reviewStatus") != "candidate":
                    continue
                _, prev_time, prev_x, prev_y = points[point_index - 1]
                _, next_time, next_x, next_y = points[point_index + 1]
                span = next_time - prev_time
                if span <= 0 or span > max_gap_seconds:
                    continue
                weight = (timestamp - prev_time) / span
                expected_x = prev_x + weight * (next_x - prev_x)
                expected_y = prev_y + weight * (next_y - prev_y)
                distance = math.hypot(cx - expected_x, cy - expected_y)
                diagonal = math.hypot(float(frame.get("width", 0)), float(frame.get("height", 0)))
                if diagonal > 0 and distance / diagonal > deviation_fraction:
                    flags = frame.setdefault("reviewFlags", [])
                    if "temporal-outlier" not in flags:
                        flags.append("temporal-outlier")


# --- Consistency check: two detectors, time, and the app-managed VLM -----------------------------

PERSON_GROUP = {"player", "goalkeeper", "referee"}
CONSISTENCY_FLAGS = ("detector-disagreement", "players-vanished", "temporal-outlier")


def comparable(boxes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """A generic detector only knows "person" and "ball": compare on that level, otherwise
    every referee would count as a disagreement."""
    result = []
    for box in boxes:
        category = box.get("category")
        group = "person" if category in PERSON_GROUP else "ball" if category in {"ball", "puck"} else None
        if group:
            result.append({**box, "category": group})
    return result


def detector_additions(ours: list[dict[str, Any]], theirs: list[dict[str, Any]], iou_threshold: float) -> list[dict[str, Any]]:
    """Second-detector boxes that match none of the frame's own boxes of the same group
    (person/ball): the concrete "add this box" part of a consistency suggestion."""
    own = comparable(ours)
    additions = []
    for box in theirs:
        group = comparable([box])
        if not group:
            continue
        candidate = group[0]
        geometry = (float(box["x"]), float(box["y"]), float(box["width"]), float(box["height"]))
        best = max((box_iou_xywh(geometry, (float(item["x"]), float(item["y"]), float(item["width"]), float(item["height"]))) for item in own if item["category"] == candidate["category"]), default=0.0)
        if best < iou_threshold:
            additions.append({
                "category": str(box["category"]), "x": round(float(box["x"]), 1), "y": round(float(box["y"]), 1),
                "width": round(float(box["width"]), 1), "height": round(float(box["height"]), 1),
                "confidence": round(float(box.get("confidence") or 0.0), 3),
            })
    return additions


def store_consistency_suggestions(frames: list[dict[str, Any]], second: dict[str, list[dict[str, Any]]], iou_threshold: float, source: str) -> int:
    """Remember, for each flagged frame, which boxes the second detector would add, so the
    step-by-step review can offer them for acceptance. Returns how many frames got one."""
    count = 0
    for frame in frames:
        frame.pop("consistencySuggestion", None)
        if not frame.get("reviewFlags") or frame["id"] not in second:
            continue
        additions = detector_additions(frame.get("annotations", []), second[frame["id"]], iou_threshold)
        if additions:
            frame["consistencySuggestion"] = {"add": additions, "source": source}
            count += 1
    return count


def flag_vanished_players(frames: list[dict[str, Any]], max_gap_seconds: float = 1.0) -> int:
    """Within one video, at least two and at least half of the people disappear between two
    frames at most a second apart - usually missing boxes, not people leaving."""
    by_video: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for frame in frames:
        by_video[str(frame.get("videoID"))].append(frame)
    flagged = 0
    for items in by_video.values():
        items.sort(key=lambda frame: float(frame.get("timestamp") or 0.0))
        for previous, current in zip(items, items[1:]):
            if float(current.get("timestamp") or 0.0) - float(previous.get("timestamp") or 0.0) > max_gap_seconds:
                continue
            before = sum(1 for box in previous.get("annotations", []) if box.get("category") in PERSON_GROUP)
            after = sum(1 for box in current.get("annotations", []) if box.get("category") in PERSON_GROUP)
            if before - after >= 2 and after <= before / 2:
                flags = current.setdefault("reviewFlags", [])
                if "players-vanished" not in flags:
                    flags.append("players-vanished")
                    flagged += 1
    return flagged


def prepare_vlm(project_root: Path, model_id: str, language: str):
    """Download (once per computer) the llama-server build for this platform and the VLM;
    returns what vlm.LlamaServer needs plus the model's coordinate format."""
    import vlm
    nvidia = bool(shutil.which("nvidia-smi")) or detect_device() == "cuda"
    try:
        runtime = vlm.runtime_ids(nvidia=nvidia)
    except RuntimeError as error:
        raise SystemExit(str(error)) from error
    for runtime_id in runtime:
        download_registry_model(project_root, runtime_id, language)
    binary = vlm.find_server_binary(registry_model_path(project_root, runtime[0], language))
    if binary is None:
        raise SystemExit(localized(language, "Der VLM-Server wurde im Download nicht gefunden.", "The VLM server was not found in the download."))
    entry = registry_model(model_id, language)
    folder = download_registry_model(project_root, model_id, language)
    return binary, folder / entry["model"], folder / entry["mmproj"], entry.get("coordinates", "relative-1000")


def report_vlm_fallback(server: Any) -> None:
    """The Vulkan build restarts on the CPU by itself when the graphics card fails; say so."""
    if getattr(server, "on_cpu", False) and getattr(server, "gpu_error", None):
        emit(f"VLM: the graphics card (Vulkan) failed, the VLM runs on the CPU: {str(server.gpu_error)[:300]}")
        gpu_fallback(f"VLM on Vulkan failed, restarted on the CPU: {server.gpu_error}")


def gpu_diagnose(args: argparse.Namespace) -> None:
    """AMD/Intel graphics report (see gpu_diagnosis.py); the summary is the last JSON line."""
    import gpu_diagnosis
    context: dict[str, Any] = {}
    if args.context:
        try:
            context = json.loads(Path(args.context).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            context = {}
    project_root = Path(args.project).resolve() if args.project else None
    summary = gpu_diagnosis.run_diagnosis(sys.modules[__name__], Path(args.out), project_root, context, args.app_version)
    print(json.dumps(summary), flush=True)


def consistency_check(args: argparse.Namespace) -> None:
    import random
    import vlm
    project_root = Path(args.project).resolve()
    document = require_project(project_root, args.language)
    frames = [frame for frame in document.get("frames", []) if not frame.get("heldOut") and frame.get("annotations")]
    if not frames:
        raise SystemExit(localized(args.language, "Keine markierten Bilder zum Prüfen.", "No labelled images to check."))
    for frame in frames:  # a new check replaces the previous one's results
        frame["reviewFlags"] = [flag for flag in frame.get("reviewFlags", []) if flag not in CONSISTENCY_FLAGS + ("vlm-issue",)]
    steps = ["detector", "time"] + (["vlm"] if args.vlm else [])
    step = lambda key, label: stage(steps.index(key) + 1, len(steps), label)  # noqa: E731

    step("detector", localized(args.language, "Zweiter Detektor", "Second detector"))
    tier = hardware_tier(getattr(args, "tier", None))
    size = teacher_size(getattr(args, "teacher", None), tier)
    detector = model_instance(project_root, size, trained=False, language=args.language)
    category_map = detection_category_map(["player", "ball"])
    device = detect_device()
    batch = training_profile("nano", device)["batch_size"] if device != "cpu" else 1
    second = predict_boxes(detector, project_root, frames, ["player", "ball"], category_map, args.threshold, batch)
    del detector
    detector_source = f"RF-DETR {size}"
    disagreement = 0
    for frame in frames:
        theirs = comparable(second.get(frame["id"], []))
        ours = comparable(frame.get("annotations", []))
        if (ours or theirs) and compute_disagreement(ours, theirs, iou_threshold=args.iou) >= 0.3:
            frame["reviewFlags"].append("detector-disagreement")
            disagreement += 1

    step("time", localized(args.language, "Zeitlicher Verlauf", "Timeline"))
    vanished = flag_vanished_players(frames)
    flag_temporal_outliers(frames)

    vlm_checked = vlm_issues = vlm_resolved = 0
    if args.vlm:
        step("vlm", localized(args.language, "VLM-Prüfung", "VLM check"))
        flagged = [frame for frame in frames if frame.get("reviewFlags")]
        rest = [frame for frame in frames if not frame.get("reviewFlags")]
        sample = random.Random(42).sample(rest, min(len(rest), round(len(rest) * args.sample))) if rest and args.sample > 0 else []
        targets = flagged + sample
        binary, model, mmproj, coordinates = prepare_vlm(project_root, args.vlm_model, args.language)
        emit(localized(args.language, f"Starte den lokalen VLM-Server ({args.vlm_model}) …", f"Starting the local VLM server ({args.vlm_model}) …"))
        with vlm.LlamaServer(binary, model, mmproj) as server:
            report_vlm_fallback(server)
            for index, frame in enumerate(targets, start=1):
                print(f"RECO_PROGRESS {index} {len(targets)}", file=sys.stderr, flush=True)
                image = project_root / frame["relativePath"]
                boxes = [box for box in frame.get("annotations", []) if box.get("category")]
                try:
                    answer = vlm.parse_json_answer(vlm.ask_image(server.url, image, vlm.frame_check_prompt(boxes, int(frame.get("width") or 0), int(frame.get("height") or 0))))
                except (OSError, ValueError, KeyError) as error:
                    emit(localized(args.language, f"VLM-Antwort für ein Bild unbrauchbar: {error}", f"Unusable VLM answer for one image: {error}"))
                    continue
                vlm_checked += 1
                missing, duplicates = vlm.as_count(answer.get("missing")), vlm.as_count(answer.get("duplicates"))
                frame["vlmCheck"] = {"model": args.vlm_model, "missing": missing, "duplicates": duplicates, "comment": str(answer.get("comment", ""))[:200]}
                if missing or duplicates:
                    frame["reviewFlags"].append("vlm-issue")
                    frame["hardExample"] = True
                    vlm_issues += 1
                elif frame.get("reviewFlags"):
                    # The VLM sees nothing wrong: the detector/time warning is resolved.
                    frame["reviewFlags"] = [flag for flag in frame["reviewFlags"] if flag not in CONSISTENCY_FLAGS]
                    vlm_resolved += 1

    store_consistency_suggestions(frames, second, args.iou, detector_source)
    for frame in frames:
        if not frame.get("reviewFlags"):
            frame.pop("reviewFlags", None)
    document["updatedAt"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    atomic_json(project_file(project_root), document)
    review = [frame["id"] for frame in frames if frame.get("reviewFlags")]
    summary = {
        "checked": len(frames), "detectorDisagreement": disagreement, "playersVanished": vanished,
        "vlmChecked": vlm_checked, "vlmIssues": vlm_issues, "vlmResolved": vlm_resolved,
        "hardExamples": sum(1 for frame in frames if frame.get("hardExample")), "review": review,
    }
    emit(localized(
        args.language,
        f"Konsistenzprüfung: {len(frames)} Bilder, {disagreement} mit abweichendem zweiten Detektor, {vanished} mit plötzlich fehlenden Spielern"
        + (f"; VLM: {vlm_checked} geprüft, {vlm_issues} beanstandet, {vlm_resolved} entwarnt" if args.vlm else "") + f". {len(review)} Bilder zur Prüfung markiert.",
        f"Consistency check: {len(frames)} images, {disagreement} where the second detector disagrees, {vanished} with players suddenly missing"
        + (f"; VLM: {vlm_checked} checked, {vlm_issues} with issues, {vlm_resolved} cleared" if args.vlm else "") + f". {len(review)} images flagged for review.",
    ))
    print(json.dumps(summary, ensure_ascii=False))


def labeling_detectors(project_root: Path, size: str, base_size: str, categories: list[str], language: str) -> list[tuple[Callable[[], Any], list[str], set[str]]]:
    """Which detectors can find the chosen classes: [(load the model, its classes, generic ones)].

    The project's own model answers for every class it was trained on (a combined model through its
    members). People and the ball it does not know come from the RF-DETR base model, which only
    knows "person" in general. Classes nobody knows are missing: there the detector abstains."""
    detectors: list[tuple[Callable[[], Any], list[str], set[str]]] = []
    covered: set[str] = set()
    active = active_library_manifest(project_root)
    if newest_checkpoint(project_root, size) is not None or active is not None:
        manifest = active_model_manifest(project_root, size)
        known = active_model_classes(project_root, size)
        own = [category for category in categories if known is None or category in known]
        members = ((manifest or {}).get("ensemble") or {}).get("members") or []
        if members:
            package = (project_root / "models" / "library" / str(manifest["packageID"])).resolve()
            for member in members:
                wanted = [category for category in own if category in set(member.get("categories", []))]
                if wanted:
                    detectors.append((lambda member=member: ensemble_member_model(package, member, language), wanted, set()))
                    covered.update(wanted)
        elif own:
            detectors.append((lambda: model_instance(project_root, size, trained=True, language=language), own, set()))
            covered.update(own)
    missing = [category for category in categories if category in {"ball", "puck", "player"} and category not in covered]
    if missing:
        detectors.append((lambda: model_instance(project_root, base_size, trained=False, language=language), missing, {"player"} & set(missing)))
    return detectors


def finish_labeling(document: dict[str, Any], language: str) -> None:
    """Last step of a labeling run: a ball missing between two close images is filled in, and a ball
    far off its path is flagged."""
    import teachers
    interpolated = teachers.interpolate_ball(document.get("frames", []))
    if interpolated:
        emit(localized(language, f"{interpolated} Ball-Positionen zwischen nahen Bildern interpoliert (zur Prüfung markiert).", f"{interpolated} ball positions interpolated between nearby frames (marked for review)."))
    flag_temporal_outliers(document.get("frames", []))


def referees_by_clothing(path: Path, boxes: list[dict[str, Any]], matches: Callable[[Any, tuple[float, float, float, float]], bool], limit: int) -> int:
    """Players in typical referee clothing become referees (see REFEREE_CLOTHING_PROFILES); returns
    how many. More matches than there can be referees mean a team in those colours: then none."""
    import numpy as np
    from PIL import Image

    players = [box for box in boxes if box["category"] == "player"]
    if not players:
        return 0
    with Image.open(path) as opened:
        image = np.asarray(opened.convert("RGB"))[:, :, ::-1].copy()  # OpenCV order: BGR
    found = [box for box in players if matches(image, (box["x"], box["y"], box["x"] + box["width"], box["y"] + box["height"]))]
    if len(found) > limit:
        return 0
    for box in found:
        box["category"] = "referee"
    return len(found)


def detector_tile(model: Any) -> int:
    """Tile size for labeling with this model: DETECTOR_TILE, but never smaller than the picture the
    model looks at. A smaller tile is only blown up: an imported YOLO at 1920 pixels saw 672 tiles at
    almost three times their size and found 87 false balls on a tester's 200 pictures, 15 in its own
    1920 tiles (79 and 71 of 94 balls found)."""
    import sam3_labeler

    size = getattr(model, "input_size", None)
    if size is None:
        size = getattr(getattr(model, "model", None), "resolution", None)  # RF-DETR
    try:
        size = int(size)
    except (TypeError, ValueError):
        size = 0
    return max(sam3_labeler.DETECTOR_TILE, size)


def detector_provider(model: Any) -> str:
    """Where a labeling detector runs, for the summary at the end of a run: the ONNX Runtime provider
    of an imported model, otherwise PyTorch and its device."""
    session = getattr(model, "session", None)
    if session is not None:
        try:
            return str(session.get_providers()[0])
        except Exception:
            pass
    inner = getattr(model, "model", None)
    device = getattr(inner, "device", None) or getattr(model, "device", None)
    return f"PyTorch ({device})" if device is not None else "PyTorch"


def detect_in_tiles(model: Any, image: Any, names_to_category: dict[str, str], thresholds: dict[str, float], folder: Path, whole: Path | None = None) -> list[tuple[tuple[float, float, float, float], float, str]]:
    """Detections of the classes in `thresholds` as [(corners, score, class)]. The detector shrinks every image
    to a few hundred pixels: on a wide one a ball is gone then, so it also looks at tiles. whole: a file that
    already holds the image."""
    import sam3_labeler

    width, height = image.size
    seen: dict[str, list[tuple[tuple[float, float, float, float], float]]] = {}
    tiles = sam3_labeler.tiles(width, height, detector_tile(model)) if max(width, height) > sam3_labeler.TILE_ABOVE else []
    if tiles == [(0, 0, width, height)]:
        tiles = []  # the model looks at the whole picture at full size anyway
    for window in [None, *tiles]:
        left, top = window[:2] if window else (0, 0)
        path = whole
        if window or path is None:
            path = folder / "region.jpg"
            (image.crop(window) if window else image).save(path, quality=95)
        detections = normalize_detection_batch(model.predict([str(path)], threshold=min(thresholds.values())), 1)[0]
        names = detections.data.get("class_name") if hasattr(detections, "data") else None
        for position, corners in enumerate(detections.xyxy):
            if names is not None:
                name = str(names[position])
            else:
                name = {0: "person", 32: "sports ball"}.get(int(detections.class_id[position]), "")
            category, score = names_to_category.get(name), float(detections.confidence[position])
            if category not in thresholds or score < thresholds[category]:
                continue
            x1, y1, x2, y2 = (float(value) for value in corners)
            box = (x1 + left, y1 + top, x2 + left, y2 + top)
            if not window or not sam3_labeler.touches_inner_edge(box, window, width, height):
                seen.setdefault(category, []).append((box, score))
    return sam3_labeler.merge_detections(seen)


def ml_label_detect(args: argparse.Namespace) -> None:
    """The project's own detector as a labeling method of a run: alone, or as the second vote next to
    SAM 3 (see label_vote.py). Boxes both find are settled; the others are marked as disputed."""
    import label_vote
    import sam3_labeler

    project_root = Path(args.project).resolve()
    document = require_project(project_root, args.language)
    categories = [item for item in args.categories.split(",") if item]
    given = json.loads(args.thresholds) if args.thresholds else {}
    thresholds = {category: min(0.95, max(0.05, float(given.get(category, 0.35)))) for category in categories}
    frames = [frame for frame in document.get("frames", []) if (frame.get("mlLabeling") or {}).get("run") == args.run and not frame["mlLabeling"].get("detector")]
    detectors = labeling_detectors(project_root, args.model, teacher_size(args.teacher, hardware_tier(args.tier)), categories, args.language)
    known = {category for _load, wanted, _generic in detectors for category in wanted}
    generic = {category for _load, _wanted, general in detectors for category in general}
    # A model that never learned referees can still tell them from players by their clothes.
    sport = str(document.get("sport") or "")
    clothing = referee_clothing_checker(sport) if "referee" in categories and "referee" not in known and "player" in known else None
    referee_limit = sam3_labeler.SQUAD_LIMITS.get(sport, {}).get("referee", 2)
    if clothing is not None:
        emit(localized(
            args.language,
            "Das Modell kennt „Schiedsrichter“ nicht: Spieler in typischer Schiedsrichter-Kleidung werden als Schiedsrichter vorgeschlagen.",
            "The model does not know “referee”: players in typical referee clothing are suggested as referees.",
        ))
    silent = [category for category in categories if category not in known and not (category == "referee" and clothing is not None)]
    if silent:
        emit(localized(
            args.language,
            f"Das Modell kennt {', '.join(silent)} nicht und enthält sich dort.",
            f"The model does not know {', '.join(silent)} and abstains there.",
        ))
    if not detectors and any(not frame["mlLabeling"].get("done") for frame in frames):
        raise SystemExit(localized(
            args.language,
            "Das Modell kennt keine der gewählten Klassen. Bitte SAM 3 dazunehmen oder zuerst ein Modell mit diesen Klassen trainieren.",
            "The model knows none of the chosen classes. Add SAM 3, or train a model with these classes first.",
        ))

    found: dict[str, list[tuple[tuple[float, float, float, float], float, str]]] = {frame["id"]: [] for frame in frames}
    steps = len(detectors) * len(frames)
    summary: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="reco-detect-") as temporary:
        for number, (load, wanted, _general) in enumerate(detectors):
            model = load()
            names_to_category = detection_category_map(wanted)
            started = time.time()
            for index, frame in enumerate(frames, start=1):
                region = sam3_labeler.Region(project_root, frame)
                found[frame["id"]] += detect_in_tiles(model, region.image, names_to_category, {name: thresholds[name] for name in wanted}, Path(temporary), region.path if region.whole else None)
                print(f"RECO_PROGRESS {number * len(frames) + index} {steps}", flush=True)
            if frames:
                # One line per detector with what matters to compare runs: classes, tile size, provider, time.
                facts = {"classes": wanted, "tile": detector_tile(model), "provider": detector_provider(model),
                         "secondsPerImage": round((time.time() - started) / len(frames), 2)}
                summary.append(facts)
                emit(localized(
                    args.language,
                    f"Modell ({', '.join(wanted)}): {facts['provider']}, Kacheln {facts['tile']} px, {facts['secondsPerImage']:.2f} s/Bild.",
                    f"Model ({', '.join(wanted)}): {facts['provider']}, tiles {facts['tile']} px, {facts['secondsPerImage']:.2f} s/image.",
                ))
            del model

    boxes = disputed = 0
    for index, frame in enumerate(frames, start=1):
        info = frame["mlLabeling"]
        after_sam = bool(info.get("done"))
        sam_boxes = [box for box in frame.get("annotations", []) if box.get("labelRun") == args.run]
        region = sam3_labeler.Region(project_root, frame)
        model_boxes = region.finish(frame, found[frame["id"]], confirmed=sam_boxes)
        if clothing is not None and not any(box.get("category") == "referee" and box.get("labelRun") != args.run for box in frame.get("annotations", [])):
            referees_by_clothing(region.path, model_boxes, clothing, int((info.get("limits") or {}).get("referee") or referee_limit))
        if after_sam:
            others = [box for box in frame.get("annotations", []) if box.get("labelRun") != args.run]
            required = {category for category in categories if label_vote.group(category) == "ball"} if getattr(args, "ball_needs_model", False) else set()
            run_boxes = label_vote.vote(sam_boxes, model_boxes, known, generic, required)
            info["voted"] = bool(detectors)
        else:
            others, run_boxes = frame.get("annotations", []), model_boxes
        run_boxes = label_vote.one_box_per_person(run_boxes)
        if args.final:
            run_boxes, _cut, over = sam3_labeler.apply_vote_limits(run_boxes, info.get("limits") or {})
            if over:
                label_vote.set_flag(frame, "over-limit", True)
        open_questions = sum(1 for box in run_boxes if box.get("disputed"))
        label_vote.set_flag(frame, label_vote.FLAG, bool(open_questions))
        frame["annotations"] = [*others, *run_boxes]
        info["done"] = info["detector"] = True
        boxes += len(run_boxes)
        disputed += open_questions
        if index % 5 == 0 or index == len(frames):
            # Cropping rewrites the image: keep project.json close behind it.
            if args.final and index == len(frames) and {"ball", "puck"} & set(categories):
                finish_labeling(document, args.language)
            document["updatedAt"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            atomic_json(project_file(project_root), document)
    emit(localized(
        args.language,
        f"{len(frames)} Bilder, {boxes} Boxen, davon {disputed} strittig.",
        f"{len(frames)} images, {boxes} boxes, {disputed} of them disputed.",
    ))
    print(json.dumps({"images": len(frames), "boxes": boxes, "disputed": disputed, "detectors": summary}), flush=True)


def ml_label_verify(args: argparse.Namespace) -> None:
    """Second check of an ML-labeling run (sam3_labeler.py) with the app-managed VLM: every box
    of the run is shown to the VLM as a crop with a red rectangle - after a vote of two methods
    only the disputed ones, where it has the deciding vote (label_vote.py). People get their role
    (player/goalkeeper/referee) confirmed or corrected, spectators and coaches are removed, a
    "ball" that is none is removed. Changed images are flagged for review."""
    import tempfile
    import label_vote
    import vlm
    from PIL import Image, ImageDraw
    import sam3_labeler

    project_root = Path(args.project).resolve()
    document = require_project(project_root, args.language)
    sport = str(document.get("sport") or "basketball")
    roles = sport_categories(sport)
    chosen = [item for item in str(getattr(args, "categories", "") or "").split(",") if item]
    if chosen:
        # Only the classes chosen for this run: with just "player", Qwen must not turn players into
        # referees or goalkeepers (it still removes spectators, coaches and non-people).
        roles = [role for role in roles if role in chosen]
    frames = [frame for frame in document.get("frames", []) if (frame.get("mlLabeling") or {}).get("run") == args.run and frame["mlLabeling"].get("done") and not frame["mlLabeling"].get("vlm")]

    def of_this_run(frame: dict[str, Any], box: dict[str, Any]) -> bool:
        """Boxes that were in the project before are never put to the vote."""
        return box.get("source") == "auto" and box.get("labelRun", None if frame["mlLabeling"].get("existing") else args.run) == args.run

    jobs = [(frame, box) for frame in frames for box in frame.get("annotations", []) if of_this_run(frame, box) and (box.get("disputed") or not frame["mlLabeling"].get("voted")) and (box.get("category") in sam3_labeler.PERSON_CATEGORIES or box.get("category") in sam3_labeler.SMALL_CATEGORIES)]
    if not jobs and not any(frame["mlLabeling"].get("voted") for frame in frames):
        emit(localized(args.language, "Zweitprüfung: keine Boxen zu prüfen.", "Second check: no boxes to check."))
        print(json.dumps({"checked": 0, "removed": 0, "relabelled": 0}), flush=True)
        return
    checked = removed = relabelled = 0
    touched: dict[str, dict[str, int]] = {}
    decisions: dict[str, str | None] = {}
    if jobs:  # after a vote without disputes the VLM is not even started
        size_gb = registry_model(args.vlm_model, args.language).get("bytes", 0) / 1e9
        emit(localized(
            args.language,
            f"Prüfe den VLM-Server und {args.vlm_model} – beim ersten Mal werden etwa {size_gb:.0f} GB geladen …",
            f"Checking the VLM server and {args.vlm_model} – the first time about {size_gb:.0f} GB are downloaded …",
        ))
        binary, model, mmproj, _coordinates = prepare_vlm(project_root, args.vlm_model, args.language)
        emit(localized(args.language, f"Starte den lokalen VLM-Server ({args.vlm_model}) …", f"Starting the local VLM server ({args.vlm_model}) …"))
        entry = registry_model(args.vlm_model, args.language)
        server_options = {"extra_args": list(entry.get("serverArgs") or []), "start_timeout": float(entry.get("startTimeout") or 300)}
        if getattr(args, "offload_experts", False):
            # Graphics card too small for the whole mixture-of-experts model: the experts stay in system
            # memory (only ~3B parameters are active per token), attention runs on the card.
            server_options["extra_args"] += ["--cpu-moe"]
            server_options["start_timeout"] = max(server_options["start_timeout"], 1800.0)
        with tempfile.TemporaryDirectory(prefix="reco-verify-") as temporary, vlm.LlamaServer(binary, model, mmproj, **server_options) as server:
            report_vlm_fallback(server)
            crop_path = Path(temporary) / "crop.jpg"
            images: dict[str, Any] = {}
            for index, (frame, box) in enumerate(jobs, start=1):
                print(f"RECO_PROGRESS {index} {len(jobs)}", flush=True)
                if frame["id"] not in images:
                    images.clear()
                    with Image.open(project_root / frame["relativePath"]) as opened:
                        images[frame["id"]] = opened.convert("RGB")
                image = images[frame["id"]]
                x1, y1, x2, y2 = sam3_labeler.verify_crop_box(box, image.width, image.height)
                crop = image.crop((x1, y1, x2, y2))
                scale = max(1.0, 336 / max(1, min(crop.size)))
                if scale > 1:
                    crop = crop.resize((round(crop.width * scale), round(crop.height * scale)))
                ImageDraw.Draw(crop).rectangle(
                    [(box["x"] - x1) * scale, (box["y"] - y1) * scale, (box["x"] + box["width"] - x1) * scale, (box["y"] + box["height"] - y1) * scale],
                    outline=(255, 0, 0), width=max(2, round(2 * scale)),
                )
                crop.save(crop_path, quality=92)
                try:
                    answer = vlm.parse_json_answer(vlm.ask_image(server.url, crop_path, sam3_labeler.verify_prompt(box["category"], sport, roles), max_tokens=60))
                except (OSError, ValueError, KeyError) as error:
                    emit(localized(args.language, f"VLM-Antwort unbrauchbar, Box bleibt: {error}", f"Unusable VLM answer, box kept: {error}"))
                    continue
                checked += 1
                if box.get("disputed") and not sam3_labeler.usable_answer(box["category"], answer):
                    continue  # no vote: the box stays disputed
                decisions[box["id"]] = sam3_labeler.verify_decision(box["category"], answer, roles)
                if index % 10 == 0 or index == len(jobs):
                    emit(localized(args.language, f"Zweitprüfung: {index}/{len(jobs)} Boxen", f"Second check: {index}/{len(jobs)} boxes"))
    for frame in frames:
        kept = []
        stats = touched.setdefault(frame["id"], {"checked": 0, "removed": 0, "relabelled": 0})
        for box in frame.get("annotations", []):
            if box.get("id") not in decisions:
                kept.append(box)
                continue
            stats["checked"] += 1
            decision = decisions[box["id"]]
            if box.get("disputed"):
                before = box["category"]
                settled = label_vote.settle(box, decision)
                if settled is None:
                    stats["removed"] += 1
                    continue
                box = settled
                decision, box["category"] = box["category"], before
            elif decision is None:
                stats["removed"] += 1
                continue
            if decision != box["category"]:
                box["previousCategory"] = box["category"]
                box["category"] = decision
                stats["relabelled"] += 1
            kept.append(box)
        limits = frame["mlLabeling"].get("limits") or {}
        if limits:
            # More referees/goalkeepers than can be on the field: the VLM mistook players for them.
            # The least confident relabels go back to what SAM 3 said before anything is removed.
            for category, limit in limits.items():
                inside = [box for box in kept if box.get("category") == category]
                surplus = len(inside) - limit
                if surplus <= 0:
                    continue
                relabelled_here = sorted((box for box in inside if box.get("previousCategory")), key=lambda box: float(box.get("confidence") or 0))
                for box in relabelled_here[:surplus]:
                    box["category"] = box.pop("previousCategory")
                    stats["relabelled"] -= 1
            run_boxes = [box for box in kept if of_this_run(frame, box)]
            other_boxes = [box for box in kept if not of_this_run(frame, box)]
            run_boxes, cut, over = sam3_labeler.apply_vote_limits(run_boxes, limits)
            kept = [*other_boxes, *run_boxes]
            stats["removed"] += cut
            if over:
                frame["reviewFlags"] = [*[flag for flag in frame.get("reviewFlags", []) if flag != "over-limit"], "over-limit"]
        for box in kept:
            box.pop("previousCategory", None)
        frame["annotations"] = kept
        frame["mlLabeling"]["vlm"] = {"model": args.vlm_model, **stats}
        if frame["mlLabeling"].get("voted"):
            # Settled by majority: only what is still open needs a closer look.
            label_vote.set_flag(frame, label_vote.FLAG, any(box.get("disputed") for box in kept))
        elif stats["removed"] or stats["relabelled"]:
            label_vote.set_flag(frame, "vlm-issue", True)
        removed += stats["removed"]
        relabelled += stats["relabelled"]
    if {"ball", "puck"} & set(roles):
        finish_labeling(document, args.language)
    document["updatedAt"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    atomic_json(project_file(project_root), document)
    emit(localized(
        args.language,
        f"Zweitprüfung ({args.vlm_model}): {checked} Boxen geprüft, {removed} entfernt, {relabelled} umbenannt.",
        f"Second check ({args.vlm_model}): {checked} boxes checked, {removed} removed, {relabelled} relabelled.",
    ))
    print(json.dumps({"checked": checked, "removed": removed, "relabelled": relabelled}), flush=True)


def consistency_suggest(args: argparse.Namespace) -> None:
    """Run only the second detector over the frames a consistency check already flagged and
    store its suggestions, without changing any flag - for results of a check that ran
    before suggestions were stored, or after labels were edited."""
    project_root = Path(args.project).resolve()
    document = require_project(project_root, args.language)
    # The same frames the app lists for review (page.tsx flaggedFrames): flagged and not a
    # candidate, held-out test frames included. The second detector is an untrained COCO model,
    # so suggestions for test frames do not leak anything into training.
    frames = [frame for frame in document.get("frames", []) if frame.get("reviewFlags") and frame.get("reviewStatus") != "candidate"]
    if not frames:
        raise SystemExit(localized(args.language, "Keine markierten Bilder. Zuerst „Konsistenz prüfen“ ausführen.", "No flagged images. Run “Check consistency” first."))
    tier = hardware_tier(getattr(args, "tier", None))
    size = teacher_size(getattr(args, "teacher", None), tier)
    emit(localized(args.language, f"Zweiter Detektor schaut {len(frames)} markierte Bilder an …", f"The second detector looks at {len(frames)} flagged images …"))
    detector = model_instance(project_root, size, trained=False, language=args.language)
    device = detect_device()
    batch = training_profile("nano", device)["batch_size"] if device != "cpu" else 1
    second = predict_boxes(detector, project_root, frames, ["player", "ball"], detection_category_map(["player", "ball"]), args.threshold, batch)
    del detector
    # The labels may have changed while the detector ran; only write suggestions into
    # the current document, never an older copy of it.
    current = require_project(project_root, args.language)
    by_id = {frame.get("id"): frame for frame in current.get("frames", [])}
    targets = [by_id[frame["id"]] for frame in frames if frame["id"] in by_id and by_id[frame["id"]].get("reviewFlags")]
    count = store_consistency_suggestions(targets, second, args.iou, f"RF-DETR {size}")
    current["updatedAt"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    atomic_json(project_file(project_root), current)
    summary = {"checked": len(targets), "suggestions": count}
    emit(localized(args.language, f"Vorschläge für {count} von {len(targets)} markierten Bildern gespeichert.", f"Suggestions stored for {count} of {len(targets)} flagged images."))
    print(json.dumps(summary, ensure_ascii=False))


def unconfirmed_empty(frames: list[dict[str, Any]]) -> int:
    return sum(1 for frame in frames if frame.get("reviewStatus") != "candidate" and not trains_on(frame))


def write_anonymized_copy(anonymizer, source: Path, destination: Path, frame: dict[str, Any]) -> bool:
    """Write an anonymized copy as a new file. The dataset normally hard-links the frames, so
    writing into the existing link would change the original frame - unlink first."""
    import cv2
    image = cv2.imread(str(source))
    if image is None:
        return False
    sx = image.shape[1] / max(float(frame.get("width") or image.shape[1]), 1.0)
    sy = image.shape[0] / max(float(frame.get("height") or image.shape[0]), 1.0)
    scaled = [{**a, "x": a["x"] * sx, "y": a["y"] * sy, "width": a["width"] * sx, "height": a["height"] * sy} for a in frame.get("annotations", [])]
    result, _ = anonymizer.anonymize(image, scaled)
    ok, encoded = cv2.imencode(".jpg", result, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    if not ok:
        return False
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.unlink(missing_ok=True)
    destination.write_bytes(encoded.tobytes())
    return True


def link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        destination.unlink()
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def training_anonymizer(project_root: Path, fraction: float, language: str):
    """Anonymizer for "anonymization augmentation": None when off or when the face model is not
    available (then training simply runs without it)."""
    if fraction <= 0:
        return None
    try:
        import anonymize as anonymize_module
        face_model = download_registry_model(project_root, "yunet-face", language)
        return anonymize_module.Anonymizer(face_model)
    except (ImportError, OSError, SystemExit) as error:
        emit(localized(language, f"Hinweis: Anonymisierte Trainingsbilder übersprungen ({error}).", f"Note: anonymized training images skipped ({error})."))
        return None


def anonymize_for_training(frame: dict[str, Any], fraction: float) -> bool:
    """Stable choice: the same frames are anonymized in every run with the same share."""
    bucket = int(hashlib.sha1(f"anon:{frame.get('id')}".encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return bucket < fraction


def build_augmented_dataset(project_root: Path, document: dict[str, Any], augmentation: dict[str, Any], categories: list[str] | None, language: str) -> Path:
    """Training data from the Augmentation Studio: real validation and test images by session,
    synthetic images only in training. "real-only" trains the same real split alone, which is
    the fair comparison run for the benchmark."""
    import augment_studio
    work = Path(str(augmentation.get("work", "")))
    if not (work / "output" / "split.json").is_file():
        raise SystemExit(localized(language, "Der erzeugte Datensatz wurde nicht gefunden. Im Augmentation Studio neu erzeugen oder dort abschalten.", "The generated dataset was not found. Generate it again in the Augmentation Studio or switch it off there.", "No se encontró el conjunto generado. Vuelve a generarlo en Augmentation Studio o desactívalo allí.", "Le jeu de données généré est introuvable. Générez-le à nouveau dans Augmentation Studio ou désactivez-le."))
    allowed = sport_categories(str(document.get("sport", "")))
    dataset_root = project_root / "dataset"
    counts = augment_studio.build_training_dataset(
        work, dataset_root, int(augmentation.get("realWeight", 3)), augmentation["mode"] == "mixed", categories,
        lambda name: normalized_label_class(name, allowed),
    )
    emit(localized(
        language,
        f"Augmentation Studio: Training {counts['train']}, Validierung {counts['valid']}, Test {counts['test']} Bilder (Validierung und Test nur echt).",
        f"Augmentation Studio: training {counts['train']}, validation {counts['valid']}, test {counts['test']} images (validation and test real only).",
    ))
    return dataset_root


def build_dataset(
    project_root: Path,
    language: str = "de",
    categories: list[str] | None = None,
    anonymize_fraction: float = 0.0,
) -> Path:
    """Builds the local COCO-format train/valid/test dataset.

    categories, when given, restricts the dataset to that subset of already-
    annotated categories (e.g. train only "ball" and "referee", leaving "player"
    out of this run entirely) - both the dataset's category list and every box
    of an excluded category are dropped, not just hidden. None (the default)
    keeps the existing behavior: every category that has at least one annotation.
    """
    document = require_project(project_root, language)
    augmentation = document.get("augmentation") or {}
    if augmentation.get("mode") in {"mixed", "real-only"}:
        return build_augmented_dataset(project_root, document, augmentation, categories, language)
    candidates_frames = [frame for frame in document.get("frames", []) if not frame.get("heldOut")]
    frames = [frame for frame in candidates_frames if trains_on(frame)]
    if skipped := unconfirmed_empty(candidates_frames):
        emit(localized(
            language,
            f"Hinweis: {skipped} Bilder ohne Markierungen ausgelassen. Wenn sie wirklich leer sind, im Editor „Bild ist leer“ anklicken.",
            f"Note: {skipped} images without annotations were left out. If they really are empty, click “Image is empty” in the editor.",
            f"Nota: se omitieron {skipped} imágenes sin anotaciones. Si de verdad están vacías, pulsa «La imagen está vacía» en el editor.",
            f"Remarque : {skipped} images sans annotations ont été ignorées. Si elles sont vraiment vides, cliquez sur « L’image est vide » dans l’éditeur.",
        ))
    if not frames:
        raise SystemExit(localized(language, "Keine Trainingsframes vorhanden.", "No training frames are available."))
    category_names = {
        annotation["category"]
        for frame in frames
        for annotation in frame.get("annotations", [])
    }
    if not category_names:
        raise SystemExit(localized(
            language,
            "Noch keine Objekte markiert. Zuerst automatisch oder manuell markieren.",
            "No objects have been annotated yet. Add automatic or manual annotations first.",
        ))
    if categories is not None:
        category_names &= set(categories)
        if not category_names:
            raise SystemExit(localized(
                language,
                "Keine der ausgewählten Klassen ist im Projekt markiert.",
                "None of the selected classes are annotated in this project.",
            ))

    ordered_categories = [
        name for name in sport_categories(document["sport"]) if name in category_names
    ]
    category_id = {name: index + 1 for index, name in enumerate(ordered_categories)}
    anonymize_fraction = min(max(anonymize_fraction, 0.0), 0.5)
    anonymizer = training_anonymizer(project_root, anonymize_fraction, language)
    anonymized_count = 0
    splits, warning = split_frames(frames, language, document.get("videoRoles"))
    if warning:
        emit(localized(language, f"Hinweis: {warning}", f"Note: {warning}"))

    dataset_root = project_root / "dataset"
    for split_name, split_frames_list in splits.items():
        split_dir = dataset_root / split_name
        split_dir.mkdir(parents=True, exist_ok=True)
        # Rebuild each derived split cleanly so removed training images cannot
        # remain as stale hard links or copies.
        for stale in split_dir.iterdir():
            if stale.is_file():
                stale.unlink()
        images = []
        annotations = []
        annotation_number = 1

        for image_number, frame in enumerate(split_frames_list, start=1):
            source = project_root / frame["relativePath"]
            file_name = source.name
            if split_name == "train" and frame.get("hardExample") and source.is_file():
                # Hard examples (the VLM found a problem there) go into training twice.
                hard_name = f"hard-{file_name}"
                link_or_copy(source, split_dir / hard_name)
                hard_number = len(split_frames_list) + image_number
                images.append({"id": hard_number, "file_name": hard_name, "width": frame["width"], "height": frame["height"]})
                for box in frame.get("annotations", []):
                    if box["category"] in category_id:
                        width, height = max(float(box["width"]), 1.0), max(float(box["height"]), 1.0)
                        annotations.append({"id": annotation_number, "image_id": hard_number, "category_id": category_id[box["category"]], "bbox": [float(box["x"]), float(box["y"]), width, height], "area": width * height, "iscrowd": 0})
                        annotation_number += 1
            if anonymizer is not None and split_name == "train" and anonymize_for_training(frame, anonymize_fraction) and write_anonymized_copy(anonymizer, source, split_dir / file_name, frame):
                anonymized_count += 1
            else:
                link_or_copy(source, split_dir / file_name)
            images.append(
                {
                    "id": image_number,
                    "file_name": file_name,
                    "width": frame["width"],
                    "height": frame["height"],
                }
            )
            for box in frame.get("annotations", []):
                if box["category"] not in category_id:
                    continue
                width = max(float(box["width"]), 1.0)
                height = max(float(box["height"]), 1.0)
                annotations.append(
                    {
                        "id": annotation_number,
                        "image_id": image_number,
                        "category_id": category_id[box["category"]],
                        "bbox": [float(box["x"]), float(box["y"]), width, height],
                        "area": width * height,
                        "iscrowd": 0,
                    }
                )
                annotation_number += 1

        coco = {
            "info": {
                "description": f"Local Reco Trainer dataset: {document['sport']}",
                "version": "1",
                "date_created": datetime.now(timezone.utc).isoformat(),
            },
            "licenses": [],
            "images": images,
            "annotations": annotations,
            "categories": [
                {"id": identifier, "name": name, "supercategory": "sport"}
                for name, identifier in category_id.items()
            ],
        }
        atomic_json(split_dir / "_annotations.coco.json", coco)
        if split_name == "train" and anonymizer is not None:
            emit(localized(
                language,
                f"{anonymized_count} Trainingsbilder anonymisiert (Köpfe weichgezeichnet), damit das Modell auch solche Bilder kennt.",
                f"{anonymized_count} training images anonymized (heads blurred) so the model also knows such images.",
            ))
        emit(localized(
            language,
            f"{split_name}: {len(images)} Bilder, {len(annotations)} Markierungen",
            f"{split_name}: {len(images)} images, {len(annotations)} annotations",
        ))
    return dataset_root


# --- Dataset export (YOLO / COCO), optionally anonymized ----------------------------------------

YOLO_SPLITS = {"train": "train", "valid": "val", "test": "test"}  # Reco split -> Ultralytics folder

def export_frame_name(frame: dict[str, Any], suffix: str) -> str:
    """Neutral file name: no video name, no path, stable for the same frame."""
    return "frame-" + hashlib.sha1(str(frame.get("id")).encode("utf-8")).hexdigest()[:12] + suffix


def exportable_frames(document: dict[str, Any]) -> list[dict[str, Any]]:
    return [frame for frame in document.get("frames", []) if trains_on(frame) and not frame.get("heldOut")]


SHARE_MODELS = ("yunet-face", "ppocr-text-detector", "lama-inpainting", "rf-detr-medium", "rf-detr-keypoint")


def share_version(swap: dict[str, bool], players: bool = False) -> Any:
    """What a cleaned picture depends on besides itself: another version or another setting makes it out of date."""
    import privacy_clean
    import scene_swap

    scene = swap["hall"] or swap["court"]
    return [privacy_clean.VERSION, scene_swap.VERSION, swap["hall"], swap["court"], scene_swap.PLAYERS_VERSION if players else False] if scene or players else privacy_clean.VERSION


def removable_ball(ball, annotations):
    """Never inpaint a labelled object. Include the margin used in Cleaner.without."""
    import privacy_clean
    x, y, w, h = ball
    edge = max(6.0, h * 0.12) + 1
    region = (x - edge, y - edge, w + 2 * edge, h + 2 * edge)
    return not any(privacy_clean.overlap(region, tuple(float(a[k]) for k in ("x", "y", "width", "height")))[0]
                   for a in annotations)


def head_conflicts(invented, heads):
    """Only repaint where pose landmarks corroborate a head, never infer one from a hand or shirt."""
    import privacy_clean
    targets = []
    for x, y, across, down in heads:
        region = (x - across, y - down, 2 * across, 2 * down)
        for ball in invented:
            if privacy_clean.overlap(region, ball)[1] > 0.3:
                bx, by, w, h = ball
                targets.append((bx + w / 2, by + h / 2, max(across, w * 0.6), max(down, h * 0.6)))
                break
    return targets


def share_profile(frame, draft):
    """Local reviewed exceptions for this frame and this fixed camera."""
    profile = draft.get("profile") or {}
    video = str(frame.get("videoID") or "")
    ignore = profile.get("backgroundPlayers", {}).get(str(frame["id"]), [])
    officials = profile.get("backgroundOfficials", {}).get(str(frame["id"]), [])
    ignore = [*ignore, *(a["id"] for a in frame.get("annotations", []) if a.get("category") == "referee" and a.get("id") in officials)]
    hoops = profile.get("practiceHoops", {}).get(video, {}) if draft.get("swap", {}).get("hall") else {}
    return ignore, hoops


def share_frame(frame, draft):
    ignore, _ = share_profile(frame, draft)
    corrections = share_corrections(frame, draft)
    if not ignore and not corrections:
        return frame
    kept = [a for a in frame.get("annotations", [])
            if not (a.get("category") in ("player", "referee") and a.get("id") in ignore)]
    existing = {a.get("id") for a in kept}
    return {**frame, "annotations": kept + [a for a in corrections.get("players", [])
            if a.get("category") == "player" and a.get("id") not in existing]}


def share_corrections(frame, draft):
    """Reviewed additions in source coordinates, scoped to this frame and resolution."""
    entry = (draft.get("profile") or {}).get("corrections", {}).get(str(frame["id"]), {})
    return entry if entry.get("size") == [frame.get("width"), frame.get("height")] else {}


def background_cleanup(frame, draft, width, height):
    """Residual regions on this frame only, including heads outside the kept person boxes."""
    ignore, _ = share_profile(frame, draft)
    sx, sy = width / max(frame.get("width") or width, 1), height / max(frame.get("height") or height, 1)
    rects = []
    for a in frame.get("annotations", []):
        if a.get("category") in ("player", "referee") and a.get("id") in ignore:
            x, y, w, h = [a[k] for k in ("x", "y", "width", "height")]
            rects.append([max(0, int(x*sx)-12), max(0, int(y*sy)-16),
                          min(width, int((x+w)*sx)+12), min(height, int((y+h)*sy)+10)])
    extra = (draft.get("profile") or {}).get("residuals", {}).get(str(frame["id"]), {})
    if extra.get("size") == [width, height]:
        rects.extend(extra.get("rects", []))
    return {"size": [width, height], "rects": rects}


def comfy_adapter():
    """Only trust a user-installed adapter, never a path from a dataset."""
    from worker_base import shared_ml_env_dir
    shared = shared_ml_env_dir()
    if not shared or not (shared / "reco-comfy.txt").is_file():
        return None
    folder = Path((shared / "reco-comfy.txt").read_text().strip())
    if not folder.is_absolute() or not (folder / "reco_comfy.py").is_file():
        raise RuntimeError("Reco ComfyUI adapter unavailable")
    return folder


def start_comfy(folder):
    sys.path.insert(0, str(folder))
    import reco_comfy
    return reco_comfy.Session()


def fitting_heads(swapper: Any, cleaner: Any, image: Any, heads: list[tuple[float, float, float, float]], people: list[tuple[float, float, float, float]],
                  balls: list[tuple[float, float, float, float]], seed: int) -> tuple[Any, list[tuple[float, float, float, float]]]:
    """Paint every near head anew and measure it again with the body pose: one clearly larger than the real head is
    painted once more with another seed. If it stays too large (or no head is found), its person is pointed out."""
    import scene_swap

    def nearest(found: list[Any], head: tuple[float, float, float, float]) -> Any:
        """The head found closest to where the real one was, if it is near enough to be the same."""
        close = [other for other in found if math.hypot(other[0] - head[0], other[1] - head[1]) < 1.5 * head[3]]
        return min(close, key=lambda other: math.hypot(other[0] - head[0], other[1] - head[1]), default=None)

    def measure(painted: Any, head: tuple[float, float, float, float]) -> Any:
        side = painted.shape[0]
        return nearest(cleaner.find_bodies(painted, [(0.0, 0.0, float(side), float(side))])[0], head)

    result, doubtful = image, []
    for number, head in enumerate(heads):
        person = next((box for box in people if box[0] <= head[0] <= box[0] + box[2] and box[1] <= head[1] <= box[1] + box[3]), None)
        best = None
        for attempt in range(2):
            tried = swapper.heads(result, [head], balls, seed + 97 * number + 7919 * attempt, measure)
            new = nearest(cleaner.find_bodies(tried, [person])[0], head) if person else None
            growth = max(new[2] / max(head[2], 1.0), new[3] / max(head[3], 1.0)) if new else math.inf
            if best is None or growth < best[0]:
                best = (growth, tried)
            if growth <= scene_swap.HEAD_GROWTH:
                break
        result = best[1]
        if best[0] > scene_swap.HEAD_GROWTH and person:
            doubtful.append(person)
    return result, doubtful


def share_key(project_root: Path, frame: dict[str, Any], draft: dict[str, Any]) -> str:
    import share_export

    swap = share_export.swap_of(draft)
    version = share_version(swap, swap["players"] and str(frame.get("videoID") or "") in share_export.adults_of(draft))
    if draft.get("rosterEngine") == "comfy-v2" and swap["players"] and str(frame.get("videoID") or "") in share_export.adults_of(draft):
        version = [version, "comfy-v2"]
    ignore, hoops = share_profile(frame, draft)
    if ignore or hoops:
        version = [version, sorted(ignore), json.dumps(hoops, sort_keys=True), sorted(a["id"] for a in frame.get("annotations", []) if a.get("id") in ignore)]
    residuals = (draft.get("profile") or {}).get("residuals", {}).get(str(frame["id"]), {})
    if ignore or residuals:
        version = [version, "residuals-2", json.dumps(residuals, sort_keys=True)]
    changes = share_corrections(frame, draft)
    if changes:
        version = [version, json.dumps(changes, sort_keys=True)]
    return share_export.picture_key(project_root, frame, version)


def empty_halls(cleaner: Any, project_root: Path, project: dict[str, Any], frames: list[dict[str, Any]], folder: Path) -> dict[str, Path]:
    """The hall without people for every video that has enough pictures from a camera that stands still."""
    import cv2
    import field_detect

    halls: dict[str, Path] = {}
    for video in dict.fromkeys(str(frame.get("videoID") or "") for frame in frames):
        own = [frame for frame in frames if str(frame.get("videoID") or "") == video]
        size = max({(frame.get("width"), frame.get("height")) for frame in own}, key=[(frame.get("width"), frame.get("height")) for frame in own].count)
        own = [frame for frame in own if (frame.get("width"), frame.get("height")) == size and not (frame.get("mlLabeling") or {}).get("crop") and (project_root / str(frame["relativePath"])).is_file()]
        if video.startswith("import-") or len(own) < 5 or not all(size):
            continue
        count, (width, height) = min(25, len(own)), size
        moments = [{"path": str(project_root / str(frame["relativePath"])), "boxes": [
            [a["x"] / width, a["y"] / height, (a["x"] + a["width"]) / width, (a["y"] + a["height"]) / height] for a in frame.get("annotations", []) if a.get("category") not in {"hoop", "goal", "goalpost"}]}
            for frame in (own[int((index + 0.5) * len(own) / count)] for index in range(count))]
        target = folder / f"empty-{hashlib.sha256(json.dumps([video, moments]).encode()).hexdigest()[:16]}.png"
        if not target.is_file():
            if not field_detect.clear_view(moments, target):
                continue
            cv2.imwrite(str(target), cleaner.clean(cv2.imread(str(target)), [])[0])
        halls[video] = target
    return halls


def share_clean(args: argparse.Namespace) -> None:
    """Clean every checked picture for sharing. Finished ones are kept, also after a cancel."""
    import cv2
    import numpy as np
    import field_geometry
    import privacy_clean
    import scene_swap
    import share_export

    project_root = Path(args.project).resolve()
    project = require_project(project_root, args.language)
    sport = str(project.get("sport") or "")
    frames = [frame for frame in exportable_frames(project) if (project_root / str(frame.get("relativePath"))).is_file()]
    if not frames:
        raise SystemExit(localized(args.language, "Keine geprüften Bilder zum Exportieren.", "No reviewed images to export."))
    pictures = share_export.folder_of(project_root) / "pictures"
    halls = share_export.folder_of(project_root) / "halls"
    pictures.mkdir(parents=True, exist_ok=True)
    draft = share_export.load_draft(project_root)
    indoor = sport in scene_swap.INDOOR
    swap = {"hall": args.hall and indoor, "court": args.court and indoor, "players": bool(args.players)}
    adults = [str(video) for video in json.loads(args.adults)] if args.players else []
    if swap != share_export.swap_of(draft):  # what was covered by hand belongs to the other hall
        draft = {**draft, "videoAreas": {}, "items": [{**item, "areas": []} for item in draft["items"]]}
    adapter = comfy_adapter() if sport == "basketball" and adults and all(swap.values()) else None
    draft.update(swap=swap, adults=adults, rosterEngine="comfy-v2" if adapter else "local")
    scene = swap["hall"] or swap["court"]
    before = {item["id"]: item for item in draft["items"]}
    names = {str(frame["id"]): share_key(project_root, frame, draft) for frame in frames}
    keep = lambda item: (item.get("quality") or {}).get("passed", True) and names.get(item["id"]) == item["key"] and (pictures / item["file"]).is_file()  # noqa: E731
    items = {key: item for key, item in before.items() if keep(item)}
    for frame in frames:
        cached = items.get(str(frame["id"]))
        if cached is not None and "labels" not in cached:
            fw, fh = frame.get("width") or cached["width"], frame.get("height") or cached["height"]
            cached["labels"] = [[a["category"], a["x"]/fw, a["y"]/fh, a["width"]/fw, a["height"]/fh]
                                for a in share_frame(frame, draft).get("annotations", []) if a.get("category") in sport_categories(sport)]
    todo = [frame for frame in frames if str(frame["id"]) not in items]
    if adapter:
        # Complete non-adult scenes first and release Diffusers before loading ComfyUI.
        todo.sort(key=lambda f: str(f.get("videoID")) in adults)
    if scene or adults:
        if any(not adapter or str(f.get("videoID")) not in adults for f in todo) and not args.flux_python:
            raise SystemExit("FLUX is missing")
        halls.mkdir(parents=True, exist_ok=True)

    def picture_of(frame: dict[str, Any]) -> tuple[Any, list[dict[str, Any]]]:
        image = cv2.imread(str(project_root / str(frame["relativePath"])))
        if image is None:
            return None, []
        frame = share_frame(frame, draft)
        sx, sy = image.shape[1] / max(float(frame.get("width") or image.shape[1]), 1.0), image.shape[0] / max(float(frame.get("height") or image.shape[0]), 1.0)
        return image, [{**a, "x": a["x"] * sx, "y": a["y"] * sy, "width": a["width"] * sx, "height": a["height"] * sy} for a in frame.get("annotations", [])]

    cleaner = swapper = flux = comfy = None
    empty: dict[str, Path] = {}
    prompts: dict[tuple[str, int], str] = {}
    referees = lambda boxes: min(3, sum(a.get("category") == "referee" for a in boxes))  # noqa: E731
    used: set[str] = set()
    looks = [scene_swap.hall_prompt(sport, look, swap["hall"], swap["court"]) for look in range(len(scene_swap.LOOKS))] if scene else []
    try:
        if todo:
            print(f"RECO_PROGRESS 0 {len(todo)}", file=sys.stderr, flush=True)
            try:
                cleaner = privacy_clean.load(project_root, download_registry_model, args.language, detect_device())
                if (scene or adults) and any(not adapter or str(f.get("videoID")) not in adults for f in todo):
                    if scene:
                        empty = empty_halls(cleaner, project_root, project, frames, halls)
                    for video in {str(frame.get("videoID") or "") for frame in todo} & (set() if adapter else set(adults)):
                        colours = [colour for frame in todo if str(frame.get("videoID") or "") == video for colour in scene_swap.shirt_colours(*picture_of(frame))]
                        prompts.update({(video, count): scene_swap.player_prompt(sport, scene_swap.team_names(colours), count) for count in range(4)})
                    flux = scene_swap.Flux(args.flux_python, args.flux_folder, [*looks, *dict.fromkeys(prompts.values()), *(scene_swap.HEAD_PROMPTS if prompts else [])])
                    swapper = scene_swap.load(detect_device(), flux, halls)
            except (ImportError, AttributeError) as error:
                raise SystemExit(localized(args.language, "Dafür muss die ML-Umgebung erneuert werden. Bitte einmal „ML einrichten“ wählen.", "The ML environment has to be renewed for this. Please choose “Set up ML” once.")) from error
        for done, frame in enumerate(todo):
            print(f"RECO_PROGRESS {done} {len(todo)}", file=sys.stderr, flush=True)
            image, scaled = picture_of(frame)
            if image is None:
                continue
            height, width = image.shape[:2]
            identity, video = str(frame["id"]), str(frame.get("videoID") or "")
            seed, replaced = int(names[identity][:8], 16), video in adults
            direct = bool(adapter and replaced)
            result, report = cleaner.clean(image, scaled, bodies=not direct)
            look = [(x * width, y * height, w * width, h * height) for x, y, w, h in report["look"]]
            if replaced:  # what was found in the faces and shirts of people who are going to be replaced
                look = [area for area in look if not any(privacy_clean.overlap(area, tuple(float(a[key]) for key in ("x", "y", "width", "height")))[1] > 0.5 for a in scaled if a.get("category") in scene_swap.PEOPLE)]
            if direct:
                if comfy is None:
                    if flux is not None:
                        flux.close()
                        flux = swapper = None
                    comfy = start_comfy(adapter)
                current = {**frame, "annotations": scaled, "width": width, "height": height}
                ignore, _ = share_profile(frame, draft)
                sx, sy = width / (frame.get("width") or width), height / (frame.get("height") or height)
                excluded = [{**a, "x":a["x"]*sx, "y":a["y"]*sy, "width":a["width"]*sx, "height":a["height"]*sy}
                            for a in frame["annotations"] if a.get("id") in ignore and a.get("category") in scene_swap.PEOPLE]
                # Preserve the source lighting and faces for the joint edit, but remove
                # jersey lettering and explicitly excluded people before either pass.
                cleanup = background_cleanup(frame, draft, width, height)
                # A reviewed silhouette can lie inside an athlete's rectangular box.
                # Remove it on the source only, before asking the model for any edits.
                mask = scene_swap.practice_mask(result.shape, cleanup, scaled)
                for outline in share_corrections(frame, draft).get("background", []):
                    points = np.rint(np.asarray(outline) * [sx, sy]).astype(np.int32)
                    cv2.fillPoly(mask, [points], 255)
                if mask.any():
                    result = cv2.inpaint(result, mask, 3, cv2.INPAINT_TELEA)
                    cleaner.fill(result, mask)
                result = comfy.render(project_root, current, excluded, result)
                bodies = np.ones((height, width), dtype=np.float32)
            elif scene:
                if video in empty:  # a few halls per video, shared by its pictures
                    own = sum(str(other.get("videoID") or "") == video for other in frames)
                    plain, number = cv2.imread(str(empty[video])), seed % min(6, max(1, -(-own // 6)))
                    hall_seed = int(hashlib.sha256(f"{empty[video].stem}{number}".encode()).hexdigest()[:8], 16)
                    name = f"{empty[video].stem[6:]}-{number}-{scene_swap.VERSION}{int(swap['hall'])}{int(swap['court'])}.png"
                    used.update((name, empty[video].name))
                else:  # the camera moves, or there are too few pictures: every one gets its own
                    plain, hall_seed, name = cleaner.without(result, [a for a in scaled if a.get("category") in scene_swap.PEOPLE + ("ball", "puck")]), seed, ""
                path = halls / name
                if name and path.is_file():
                    hall = cv2.imread(str(path))
                else:
                    hall = swapper.hall(plain, looks[(hall_seed if not name else int(empty[video].stem[6:14], 16) + number) % len(looks)], hall_seed)
                    if name:
                        cv2.imwrite(str(path), hall)
                field = field_geometry.geometry_for(project, field_geometry.video_key(frame)) or {}
                outlines = [] if swap["hall"] and swap["court"] else scene_swap.find_floor(empty.get(video) or project_root / str(frame["relativePath"])) + ([field["corners"]] if len(field.get("corners") or []) > 2 else [])
                result, still = swapper.stage(image, result, plain, hall, scaled, outlines, swap)
                part = lambda x, y, w, h: still[int(max(0, y)):int(y + h) + 1, int(max(0, x)):int(x + w) + 1]  # noqa: E731
                look = [area for area in look if part(*area).size and float(part(*area).mean()) > 0.2]
            if replaced and not direct:
                bodies = swapper.cutout(image, scaled, goals=False)
                own = [tuple(float(a[key]) for key in ("x", "y", "width", "height")) for a in scaled if a.get("category") == "ball"]
                around = [tuple(float(a[key]) for key in ("x", "y", "width", "height")) for a in scaled if a.get("category") in scene_swap.PEOPLE]
                cleanup = background_cleanup(frame, draft, width, height)
                staged, best = result, None
                for attempt in range(2):  # prefer label alignment over appearance
                    tried = swapper.players(staged, scaled, prompts[video, referees(scaled)], seed + attempt)
                    extra = [] if sport == "hockey" else [ball for ball in cleaner.find_balls(tried, around)
                            if all(privacy_clean.overlap(ball, other)[1] < 0.3 for other in own) and not removable_ball(ball, scaled)]
                    rank = (len(extra) + len(scene_swap.unmatched_people(around, cleaner.find_people(tried))),
                            len(scene_swap.wrong_shirts(tried, scaled)))
                    if best is None or rank < best:
                        result, best = tried, rank
                    if not any(rank):
                        break
                # FLUX keeps near faces almost as they were: paint their heads from scratch, at their own size.
                heads, headless = scene_swap.large_heads(around, cleaner.find_bodies(image, around)[0], height)
                result, oversized = fitting_heads(swapper, cleaner, result, heads, around, own, seed)
                look = [*look, *headless, *oversized]
                for attempt in range(2 if sport != "hockey" else 0):  # FLUX likes to give players a ball: one without a box would teach a detector nonsense
                    invented = [ball for ball in cleaner.find_balls(result, around) if all(privacy_clean.overlap(ball, other)[1] < 0.3 for other in own)]
                    look = list(dict.fromkeys([*look, *invented]))
                    removable = [ball for ball in invented if removable_ball(ball, scaled)]
                    if removable:
                        result = cleaner.without(result, [dict(zip(("x", "y", "width", "height"), ball)) for ball in removable])
                    if not removable:
                        break
                # Removing hallucinated balls must not damage
                # the labelled ball. Only restore the interior, not the box corners.
                for x, y, w, h in own:
                    keep_ball = np.zeros((height, width), np.uint8)
                    cv2.ellipse(keep_ball, (round(x+w/2), round(y+h/2)), (max(1, int(w/2)), max(1, int(h/2))), 0, 0, 360, 255, -1)
                    result[keep_ball > 0] = image[keep_ball > 0]
            if replaced and not direct and cleanup["rects"]:
                residue = scene_swap.practice_mask(result.shape, cleanup, scaled)
                if residue.any():
                    # Clear all masked pixels before the neural fill, including its feathered border.
                    result = cv2.inpaint(result, residue, 3, cv2.INPAINT_TELEA)
                    cleaner.fill(result, residue)
            _, practice = share_profile(frame, draft)
            if practice and sport == "basketball":
                mask = scene_swap.practice_mask(result.shape, practice, scaled)
                if mask.any():
                    cleaner.fill(result, mask)
            if scene or replaced:
                look = [*look, *scene_swap.doubts(image, result, scaled, cleaner.find_people(result), bodies if replaced else None, swap["hall"])]
            look = [*look, *scene_swap.odd_balls(scaled, height)]
            file = names[identity] + ".jpg"
            ok, encoded = cv2.imencode(".jpg", result, [int(cv2.IMWRITE_JPEG_QUALITY), 97, cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])
            if not ok:
                continue
            (pictures / file).write_bytes(encoded.tobytes())
            items[identity] = {"id": identity, "video": video, "key": names[identity], "file": file, "width": width, "height": height, "replaced": replaced,
                               "labels": [[a["category"], a["x"]/width, a["y"]/height, a["width"]/width, a["height"]/height] for a in scaled if a.get("category") in sport_categories(sport)],
                               "look": [[round(x / width, 4), round(y / height, 4), round(w / width, 4), round(h / height, 4)] for x, y, w, h in look],
                               "answer": None, "areas": (before.get(identity) or {}).get("areas") or []}
            if direct:
                quality = comfy.check(project_root, current, pictures / file)
                items[identity]["quality"] = quality
                if not quality["passed"]:
                    items[identity]["answer"] = "out"
            if done % 10 == 9 or scene or replaced:
                share_export.save_draft(project_root, {**draft, "items": list(items.values())})
    except RuntimeError as error:
        raise SystemExit(localized(args.language, f"FLUX konnte die Bilder nicht bearbeiten: {error}", f"FLUX could not edit the images: {error}")) from error
    finally:
        if comfy is not None:
            comfy.close()
        if flux is not None:
            flux.close()
    if todo and scene:
        for path in halls.glob("*.png"):
            if path.name not in used:
                path.unlink(missing_ok=True)
    order = {str(frame["id"]): index for index, frame in enumerate(frames)}
    draft["items"] = sorted(items.values(), key=lambda item: order[item["id"]])
    share_export.save_draft(project_root, draft)
    wanted = {item["file"] for item in draft["items"]}
    for path in pictures.glob("*.jpg"):
        if path.name not in wanted:
            path.unlink(missing_ok=True)
    print(json.dumps({"images": len(draft["items"]), "new": len(todo), "look": sum(bool(item["look"]) for item in draft["items"])}))


def export_dataset(args: argparse.Namespace) -> None:
    project_root = Path(args.project).resolve()
    document = require_project(project_root, args.language)
    sport = str(document.get("sport", ""))
    formats = [item for item in str(args.formats).split(",") if item in {"yolo", "coco"}] or ["yolo", "coco"]
    frames = exportable_frames(document)
    if not frames:
        raise SystemExit(localized(args.language, "Keine geprüften Bilder zum Exportieren.", "No reviewed images to export."))
    anonymized = bool(args.draft)
    approved: dict[str, dict[str, Any]] = {}
    left_out = 0
    if anonymized:
        import cv2  # noqa: F401  (needs the ML environment)
        import privacy_clean
        import share_export
        draft = share_export.load_draft(project_root)
        pictures = share_export.folder_of(project_root) / "pictures"
        by_id = {str(frame["id"]): frame for frame in frames}
        # Only what a person called good, and only while picture and boxes are still the ones they saw.
        approved = {item["id"]: item for item in draft["items"] if item.get("answer") == "good" and (item.get("quality") or {}).get("passed", True) and item["id"] in by_id and (pictures / item["file"]).is_file()
                    and item["key"] == share_key(project_root, by_id[item["id"]], draft)}
        left_out = len(frames) - len(approved)
        frames = [share_frame(frame, draft) for frame in frames if str(frame["id"]) in approved]
        for frame in frames:
            if not share_export.valid_geometry(frame):
                raise SystemExit(localized(args.language,
                    f"Bild {frame['id']}: Doppelte oder ungültige Box. Bitte vor dem Export korrigieren.",
                    f"Frame {frame['id']}: duplicate or invalid box. Please correct before export."))
        if not frames:
            raise SystemExit(localized(args.language, "Noch kein Bild ist zum Weitergeben freigegeben.", "No image has been approved for sharing yet."))
    present = {annotation["category"] for frame in frames for annotation in frame.get("annotations", [])}
    categories = [name for name in sport_categories(sport) if name in present]
    if not categories:
        raise SystemExit(localized(args.language, "Noch keine Objekte markiert.", "No objects have been annotated yet."))
    class_index = {name: index for index, name in enumerate(categories)}
    splits, warning = split_frames(frames, args.language, document.get("videoRoles"))
    if warning:
        emit(localized(args.language, f"Hinweis: {warning}", f"Note: {warning}"))

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    name = f"reco-{sport}-dataset-{stamp}" + ("-anonymized" if anonymized else "")
    out_root = project_root / "exports" / "datasets"
    final = out_root / name
    partial = out_root / f"{name}.partial"
    zip_path = out_root / f"{name}.zip"
    zip_partial = out_root / f"{name}.zip.part"
    steps = ["write"] + (["zip"] if args.zip else [])
    step = lambda key, label: stage(steps.index(key) + 1, len(steps), label)  # noqa: E731

    swap = share_export.swap_of(draft) if anonymized else {}
    replaced = [part for part in ("hall", "court") if swap.get(part)] + (["players"] if any(item.get("replaced") for item in approved.values()) else [])
    used_models = [registry_model(key) for key in SHARE_MODELS + (("rf-detr-seg-medium", "flux-2-klein-4b") if replaced else ())] if anonymized else []
    try:
        partial.mkdir(parents=True, exist_ok=False)
        step("write", localized(args.language, "Bilder und Labels schreiben", "Write images and labels"))
        total = sum(len(items) for items in splits.values())
        done = 0
        counts: dict[str, dict[str, int]] = {}
        coco: dict[str, dict[str, Any]] = {}
        for split, items in splits.items():
            items = sorted(items, key=lambda frame: export_frame_name(frame, "")) if anonymized else items  # not in the order of the match
            yolo_split = YOLO_SPLITS[split]
            counts[split] = {"images": 0, "annotations": 0}
            coco[split] = {"images": [], "annotations": []}
            for frame in items:
                done += 1
                print(f"RECO_PROGRESS {done} {total}", file=sys.stderr, flush=True)
                source = project_root / str(frame["relativePath"])
                if not source.is_file():
                    continue
                boxes = [a for a in frame.get("annotations", []) if a.get("category") in class_index]
                frame_width, frame_height = float(frame.get("width") or 0), float(frame.get("height") or 0)
                suffix = ".jpg" if anonymized else source.suffix.lower()
                file_name = export_frame_name(frame, suffix)
                image_bytes: bytes | None = None
                image_width, image_height = frame_width, frame_height
                if anonymized:
                    item = approved[str(frame["id"])]
                    image = cv2.imread(str(pictures / item["file"]))
                    if image is None:
                        continue
                    image_height, image_width = image.shape[:2]
                    areas = share_export.areas_for(draft, item)
                    if areas:
                        privacy_clean.hide(image, areas)
                        fw, fh = max(frame_width, 1.0), max(frame_height, 1.0)
                        boxes = [a for a in boxes if not share_export.covered((a["x"] / fw, a["y"] / fh, a["width"] / fw, a["height"] / fh), areas)]
                        ok, encoded = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), 97])
                        if not ok:
                            continue
                        image_bytes = encoded.tobytes()
                    else:
                        image_bytes = (pictures / item["file"]).read_bytes()
                image_width = image_width or frame_width
                image_height = image_height or frame_height
                targets = []
                if "yolo" in formats:
                    targets.append(partial / ("yolo" if len(formats) > 1 else "") / "images" / yolo_split / file_name)
                if "coco" in formats:
                    targets.append(partial / ("coco" if len(formats) > 1 else "") / split / file_name)
                for target in targets:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if image_bytes is not None:
                        target.write_bytes(image_bytes)
                    else:
                        shutil.copyfile(source, target)
                if "yolo" in formats:
                    lines = []
                    for a in boxes:
                        cx = (a["x"] + a["width"] / 2) / max(frame_width, 1.0)
                        cy = (a["y"] + a["height"] / 2) / max(frame_height, 1.0)
                        lines.append(f"{class_index[a['category']]} {cx:.6f} {cy:.6f} {a['width'] / max(frame_width, 1.0):.6f} {a['height'] / max(frame_height, 1.0):.6f}")
                    label = partial / ("yolo" if len(formats) > 1 else "") / "labels" / yolo_split / (Path(file_name).stem + ".txt")
                    label.parent.mkdir(parents=True, exist_ok=True)
                    label.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                image_id = counts[split]["images"] + 1
                coco[split]["images"].append({"id": image_id, "file_name": file_name, "width": int(image_width), "height": int(image_height)})
                sx, sy = image_width / max(frame_width, 1.0), image_height / max(frame_height, 1.0)
                for a in boxes:
                    w, h = a["width"] * sx, a["height"] * sy
                    coco[split]["annotations"].append({
                        "id": len(coco[split]["annotations"]) + 1, "image_id": image_id, "category_id": class_index[a["category"]] + 1,
                        "bbox": [round(a["x"] * sx, 2), round(a["y"] * sy, 2), round(w, 2), round(h, 2)], "area": round(w * h, 2), "iscrowd": 0,
                    })
                counts[split]["images"] += 1
                counts[split]["annotations"] += len(boxes)

        version = args.app_version or "unknown"
        if "yolo" in formats:
            base = partial / ("yolo" if len(formats) > 1 else "")
            base.mkdir(parents=True, exist_ok=True)
            names = "\n".join(f"  {index}: {name}" for index, name in enumerate(categories))
            (base / "data.yaml").write_text(f"path: .\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n{names}\n", encoding="utf-8")
        if "coco" in formats:
            base = partial / ("coco" if len(formats) > 1 else "")
            for split in splits:
                (base / split).mkdir(parents=True, exist_ok=True)
                atomic_json(base / split / "_annotations.coco.json", {
                    "info": {"description": f"Reco Trainer dataset: {sport}", "version": version, "date_created": datetime.now(timezone.utc).isoformat()},
                    "licenses": [], "images": coco[split]["images"], "annotations": coco[split]["annotations"],
                    "categories": [{"id": index + 1, "name": name, "supercategory": "sport"} for index, name in enumerate(categories)],
                })
        metadata = {
            "generator": "Reco Trainer", "version": version, "createdAt": datetime.now(timezone.utc).isoformat(),
            "sport": sport, "classes": categories, "formats": formats, "splits": counts,
            "splitMethod": "per video (frames of one video never share a split)",
            "anonymization": {
                "enabled": anonymized,
                "method": "heads, shirts and writing smoothed; people without a label removed and filled in" + ("; replaced by generated ones: " + ", ".join(replaced) if replaced else "") if anonymized else None,
                "replaced": replaced,
                "checkedByAPerson": anonymized,
                "note": "Labels are unchanged. Every image was looked at by a person before the export." if anonymized else None,
            },
            "models": [{key: entry.get(key) for key in ("id", "name", "license", "licenseUrl", "source")} for entry in used_models],
            "privacy": "Contains only the exported images and their labels; no video names, source paths or project data.",
        }
        atomic_json(partial / "metadata.json", metadata)
        (partial / "README.txt").write_text(
            f"Reco Trainer dataset ({sport}), version {version}\n"
            f"Classes: {', '.join(categories)}\n"
            + ("YOLO (Ultralytics): yolo/data.yaml, images/<split>, labels/<split>\n" if "yolo" in formats else "")
            + ("COCO (Roboflow / RF-DETR): coco/<train|valid|test>/_annotations.coco.json\n" if "coco" in formats else "")
            + ("Heads, shirts and writing are smoothed and people without a label are removed; every image was checked by a person.\n"
               + (f"Generated with FLUX.2 klein, not real: {', '.join(replaced)}.\n" + ("The invented players were painted over real ones: a likeness cannot be ruled out.\n" if "players" in replaced else "")
                  + "Do not train with these images alone: a model that had seen nothing else took sports bags for the ball in real videos. Add real images.\n" if replaced else "") +
               "Method and models (with licenses): metadata.json\n"
               "Tip: choose the confidence threshold of your model with some unchanged images of your own. Set on these cleaned images it comes out far too low.\n" if anonymized else ""),
            encoding="utf-8",
        )
        partial.replace(final)

        if args.zip:
            step("zip", localized(args.language, "ZIP-Datei schreiben", "Write ZIP file"))
            files = sorted(path for path in final.rglob("*") if path.is_file())
            with zipfile.ZipFile(zip_partial, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
                for index, path in enumerate(files, start=1):
                    archive.write(path, f"{name}/{path.relative_to(final).as_posix()}")
                    print(f"RECO_PROGRESS {index} {len(files)}", file=sys.stderr, flush=True)
            zip_partial.replace(zip_path)
        summary = {
            "folder": str(final), "zip": str(zip_path) if args.zip else None, "name": name,
            "images": sum(item["images"] for item in counts.values()), "annotations": sum(item["annotations"] for item in counts.values()),
            "splits": counts, "anonymized": anonymized, "leftOut": left_out,
            "models": metadata["models"],
        }
        emit(localized(
            args.language,
            f"Datensatz exportiert: {summary['images']} Bilder, {summary['annotations']} Boxen" + (f", {left_out} Bilder nicht dabei." if left_out else "."),
            f"Dataset exported: {summary['images']} images, {summary['annotations']} boxes" + (f", {left_out} images left out." if left_out else "."),
        ))
        print(json.dumps(summary, ensure_ascii=False))
    finally:
        if partial.exists():
            shutil.rmtree(partial, ignore_errors=True)
        zip_partial.unlink(missing_ok=True)


def sport_categories(sport: str) -> list[str]:
    if sport == "basketball":
        return ["ball", "player", "referee", "hoop"]
    if sport == "hockey":
        return ["puck", "player", "goalkeeper", "referee", "goal"]
    if sport in {"rugby", "american_football"}:
        return ["ball", "player", "referee", "goalpost"]
    return ["ball", "player", "goalkeeper", "referee", "goal"]


def package_description(sport: str, model_size: str, classes: list[str]) -> str:
    """Return the canonical English-only description stored in exchange packages."""
    sport_name = {
        "football": "football",
        "futsal": "futsal",
        "basketball": "basketball",
        "handball": "handball",
        "hockey": "hockey",
        "rugby": "rugby",
        "lacrosse": "lacrosse",
        "american_football": "American football",
    }.get(sport, sport.replace("_", " "))
    objects = ", ".join(classes) if classes else "sport objects"
    return (
        f"Locally fine-tuned RF-DETR {model_size.capitalize()} model for {sport_name} "
        f"{objects} detection. Contains model weights and aggregate training metadata only; "
        "no videos or frames."
    )


def validation_score(metrics: dict[str, Any] | None) -> float | None:
    """Return the strict-box validation score used to compare local runs."""
    if not isinstance(metrics, dict):
        return None
    for key, value in metrics.items():
        normalized = str(key).lower().replace("val/", "").replace("val_", "").replace("test/", "").replace("test_", "")
        if normalized in {"map_50_95", "map50_95", "ap/ball", "ap_ball"}:
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
    return None


def manifest_validation_score(manifest: dict[str, Any] | None) -> float | None:
    if not isinstance(manifest, dict):
        return None
    direct = validation_score(manifest.get("validationMetrics"))
    if direct is not None:
        return direct
    summary = manifest.get("trainingSummary")
    return validation_score(summary.get("validationMetrics")) if isinstance(summary, dict) else None


def manifest_test_score(manifest: dict[str, Any] | None) -> float | None:
    if not isinstance(manifest, dict):
        return None
    direct = validation_score(manifest.get("testMetrics"))
    if direct is not None:
        return direct
    summary = manifest.get("trainingSummary")
    return validation_score(summary.get("testMetrics")) if isinstance(summary, dict) else None


def manifest_comparison_score(manifest: dict[str, Any] | None) -> float | None:
    test_score = manifest_test_score(manifest)
    return test_score if test_score is not None else manifest_validation_score(manifest)


def latest_test_metrics(run_dir: Path) -> dict[str, float]:
    metrics_path = run_dir / "metrics.csv"
    if not metrics_path.is_file():
        return {}
    latest: dict[str, float] = {}
    try:
        with metrics_path.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                if not row.get("test/mAP_50_95"):
                    continue
                parsed: dict[str, float] = {}
                for key, value in row.items():
                    if key.startswith("test/") and value not in {None, ""}:
                        try:
                            parsed[key] = float(value)
                        except (TypeError, ValueError):
                            pass
                if parsed:
                    latest = parsed
    except (OSError, csv.Error):
        return {}
    return latest


def library_manifests(project_root: Path) -> list[tuple[Path, dict[str, Any]]]:
    library_root = project_root / "models" / "library"
    records: list[tuple[Path, dict[str, Any]]] = []
    for manifest_path in sorted(library_root.glob("*/manifest.json")) if library_root.is_dir() else []:
        try:
            manifest = load_json(manifest_path)
            if isinstance(manifest, dict) and manifest.get("packageID"):
                records.append((manifest_path, manifest))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
    return records


def activate_library_model(project_root: Path, manifest_path: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    ensemble = manifest.get("ensemble")
    weights_field = ""
    if ensemble:
        # A combined model has no single checkpoint - labeling_detectors()/benchmark()
        # look up its members via active_model_manifest() instead of this
        # weights path, which stays blank (newest_checkpoint() already treats
        # a blank/invalid weights path as "no single checkpoint", the same
        # safe fallback as an activation with no weights at all).
        for member in ensemble.get("members", []):
            member_path = manifest_path.parent / str(member.get("weightsFile", ""))
            if not member.get("weightsFile") or not member_path.is_file():
                raise ValueError("Combined model weights are missing")
    else:
        weight_name = Path(str(manifest.get("weights", {}).get("file", ""))).name
        weight_path = manifest_path.parent / "weights" / weight_name
        if not weight_name or not weight_path.is_file():
            raise ValueError("Model weights are missing")
        weights_field = str(weight_path.relative_to(project_root))
    active = {
        "packageID": str(manifest["packageID"]),
        "displayName": manifest.get("displayName") or manifest["packageID"],
        "modelSize": manifest.get("modelSize"),
        "sport": manifest.get("sport"),
        "description": manifest.get("description"),
        "format": manifest.get("format"),
        "weights": weights_field,
        "activatedAt": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(project_root / "models" / "active.json", active)
    return active


def archive_local_checkpoint(
    project_root: Path,
    document: dict[str, Any],
    model_size: str,
    checkpoint: Path,
    training_summary: dict[str, Any] | None,
    source: str,
) -> tuple[Path, dict[str, Any], bool]:
    """Copy one immutable local model revision into the model library."""
    digest = sha256_file(checkpoint)
    for manifest_path, manifest in library_manifests(project_root):
        if manifest.get("weights", {}).get("sha256") == digest:
            return manifest_path, manifest, False

    now = datetime.now(timezone.utc)
    package_id = f"reco-{document['sport']}-{model_size}-{now.strftime('%Y%m%d-%H%M%S-%f')}"
    sport_title = str(document["sport"]).replace("_", " ").title()
    display_name = f"{sport_title} · {model_size.capitalize()} · {now.strftime('%Y-%m-%d %H:%M UTC')}"
    classes = sorted({
        str(annotation.get("category"))
        for frame in document.get("frames", [])
        if frame.get("reviewStatus") != "candidate"
        for annotation in frame.get("annotations", [])
        if annotation.get("category")
    })
    metrics = (training_summary or {}).get("validationMetrics", {})
    test_metrics = (training_summary or {}).get("testMetrics", {})
    manifest = {
        "schemaVersion": 1,
        "packageID": package_id,
        "displayName": display_name,
        "createdAt": now.isoformat(),
        "sport": document["sport"],
        "modelSize": model_size,
        "classes": classes,
        "description": package_description(document["sport"], model_size, classes),
        "source": source,
        "trainingSummary": training_summary,
        "validationMetrics": metrics,
        "testMetrics": test_metrics,
        "statistics": {
            "frameCount": len([frame for frame in document.get("frames", []) if frame.get("reviewStatus") != "candidate"]),
            "annotationCount": sum(len(frame.get("annotations", [])) for frame in document.get("frames", []) if frame.get("reviewStatus") != "candidate"),
        },
        "weights": {"file": f"weights/{checkpoint.name}", "sha256": digest},
        **({"resolution": resolution} if (resolution := (training_summary or {}).get("resolution") or stored_resolution(checkpoint)) else {}),
        "privacy": "This library entry contains model weights and aggregate metadata only; no videos or frames.",
    }
    final = project_root / "models" / "library" / package_id
    staging = project_root / "models" / f".archive-{uuid.uuid4().hex}"
    try:
        (staging / "weights").mkdir(parents=True, exist_ok=False)
        shutil.copy2(checkpoint, staging / "weights" / checkpoint.name)
        atomic_json(staging / "manifest.json", manifest)
        final.parent.mkdir(parents=True, exist_ok=True)
        staging.replace(final)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return final / "manifest.json", manifest, True


def interrupted_run_checkpoint(
    project_root: Path, size: str, document: dict[str, Any]
) -> Path | None:
    """Return a full Lightning checkpoint only when the previous run did not finish.

    A completed Reco Trainer run writes ``lastTraining.completedAt`` after RF-DETR
    has produced its checkpoints and completed evaluation. A newer ``last.ckpt``
    therefore belongs to an interrupted run and can safely restore optimizer,
    scheduler, EMA, and callback state.
    """
    checkpoint = project_root / "runs" / size / "last.ckpt"
    if not checkpoint.is_file():
        return None
    completed_at = (document.get("lastTraining") or {}).get("completedAt")
    if not completed_at:
        return checkpoint
    try:
        completed = datetime.fromisoformat(str(completed_at).replace("Z", "+00:00"))
        if completed.tzinfo is None:
            completed = completed.replace(tzinfo=timezone.utc)
        return checkpoint if checkpoint.stat().st_mtime > completed.timestamp() + 1.0 else None
    except (OSError, TypeError, ValueError):
        return None


def checkpoint_completed_epochs(checkpoint: Path) -> int | None:
    """Read the zero-based Lightning epoch without allowing arbitrary pickle code."""
    try:
        import torch

        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        epoch = int(payload.get("epoch", -1))
        return epoch + 1 if epoch >= 0 else None
    except (ImportError, OSError, RuntimeError, TypeError, ValueError, AttributeError):
        return None


def checkpoint_class_count(checkpoint: Path) -> int | None:
    """Read how many classes a full Lightning checkpoint's detection head was built for.

    Guards against Lightning's strict trainer.fit(ckpt_path=...) resume hard-crashing
    with a size-mismatch RuntimeError when the project's class set changed since an
    interrupted run last saved last.ckpt (e.g. a class was added via auto-labeling
    after training started). Returns None if this can't be determined, in which case
    the caller should still allow the resume rather than block a previously working path.
    """
    try:
        import torch

        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        weight = payload["state_dict"]["model.class_embed.weight"]
        # RF-DETR builds its head for num_classes + 1 outputs (one for "no object").
        return int(weight.shape[0]) - 1
    except (ImportError, OSError, RuntimeError, KeyError, TypeError, ValueError, AttributeError):
        return None


def dataset_class_count(dataset_root: Path, split: str) -> int | None:
    try:
        document = load_json(dataset_root / split / "_annotations.coco.json")
        return len(document.get("categories", []))
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return None


def evaluate_trained_model(
    model: Any,
    model_class: Any,
    best_checkpoint: Path | None,
    device: str,
    dataset_root: Path,
    language: str = "de",
) -> dict[str, float]:
    """Validation metrics of the checkpoint that will actually be archived.

    After model.train() the in-memory model holds the weights of the LAST epoch, but the
    archived (and compared) checkpoint is the BEST one. Evaluating the in-memory model
    would store a quality score for different, usually worse, weights - so load the best
    checkpoint into a fresh model and evaluate that. If it cannot be loaded, fall back to
    the in-memory model and say so.
    """
    evaluated = model
    if best_checkpoint is not None:
        try:
            evaluated = model_class(pretrain_weights=str(best_checkpoint), device=device, **resolution_kwargs(best_checkpoint))
        except Exception as error:
            evaluated = model
            emit(localized(
                language,
                f"Hinweis: Der beste Checkpoint konnte für die Bewertung nicht geladen werden ({error}); bewertet wird der letzte Trainingsstand.",
                f"Note: the best checkpoint could not be loaded for evaluation ({error}); the final training state is evaluated instead.",
            ))
    if not hasattr(evaluated, "evaluate"):
        return {}
    try:
        emit(localized(language, "Bewerte das Modell auf dem Validierungssatz …", "Evaluating the model on the validation split …"))
        return numeric_metrics(evaluated.evaluate(dataset_dir=str(dataset_root), split="val"))
    except Exception as error:
        emit(localized(
            language,
            f"Hinweis: Die Qualitätsbewertung war mit dieser RF-DETR-Version nicht verfügbar: {error}",
            f"Note: quality evaluation was unavailable with this RF-DETR version: {error}",
        ))
        return {}


def validate_resume_checkpoint(
    resume_checkpoint: Path | None, dataset_root: Path, language: str = "de"
) -> Path | None:
    """Reject a full-resume checkpoint whose class count no longer matches the project.

    A strict Lightning resume (trainer.fit(ckpt_path=...)) hard-crashes with a
    RuntimeError if the checkpoint's detection head doesn't match the current class
    count - e.g. a class was added via auto-labeling after the run was interrupted.
    Returning None here makes train() fall back to a normal (non-strict) fine-tuning
    cycle instead of letting the whole run abort on a size mismatch. If either class
    count can't be determined, the checkpoint is allowed through unchanged rather than
    blocking an otherwise-working resume.
    """
    if resume_checkpoint is None:
        return None
    current_classes = dataset_class_count(dataset_root, "train")
    checkpoint_classes = checkpoint_class_count(resume_checkpoint)
    if checkpoint_classes is None or current_classes is None or checkpoint_classes == current_classes:
        return resume_checkpoint
    emit(localized(
        language,
        f"Der abgebrochene Trainingslauf wurde für {checkpoint_classes} Klassen begonnen, das Projekt hat jetzt {current_classes}. "
        "Vollständige Fortsetzung übersprungen; es wird stattdessen ein neuer Feinabstimmungslauf gestartet.",
        f"The interrupted run was started with {checkpoint_classes} classes, the project now has {current_classes}. "
        "Skipping the full resume; starting a new fine-tuning cycle instead.",
        f"El entrenamiento interrumpido se inició con {checkpoint_classes} clases; el proyecto ahora tiene {current_classes}. "
        "Se omite la reanudación completa; se inicia un nuevo ciclo de ajuste fino.",
        f"L’entraînement interrompu avait commencé avec {checkpoint_classes} classes ; le projet en compte désormais {current_classes}. "
        "Reprise complète ignorée ; un nouveau cycle d’ajustement fin démarre à la place.",
    ))
    return None


def archive_run_logs(run_dir: Path) -> Path | None:
    """Preserve small text logs before RF-DETR refreshes its mutable run folder."""
    names = ("metrics.csv", "training_config.json")
    existing = [run_dir / name for name in names if (run_dir / name).is_file()]
    if not existing:
        return None
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    destination = run_dir / "history" / f"{stamp}-{uuid.uuid4().hex[:6]}"
    destination.mkdir(parents=True, exist_ok=False)
    for source in existing:
        shutil.copy2(source, destination / source.name)
    return destination


def dataset_annotation_count(dataset_root: Path, split: str) -> int:
    try:
        document = load_json(dataset_root / split / "_annotations.coco.json")
        return len(document.get("annotations", []))
    except (OSError, TypeError, ValueError, json.JSONDecodeError):
        return 0


def add_training_tiles(dataset_root: Path, args: argparse.Namespace) -> bool:
    """Wide pictures also train in parts (training_tiles.py). True when there were any."""
    if getattr(args, "no_tiles", False):
        return False
    import training_tiles
    added = training_tiles.add_tiles(dataset_root)
    if not added.get("train"):
        return False
    emit(localized(
        args.language,
        f"Breite Bilder trainieren zusätzlich in Ausschnitten, damit kleine Bälle groß genug sind: {added['train']} Ausschnitte.",
        f"Wide images also train in parts, so that small balls are large enough: {added['train']} parts.",
        f"Las imágenes anchas también se entrenan por partes para que los balones pequeños tengan tamaño suficiente: {added['train']} partes.",
        f"Les images larges s’entraînent aussi par parties pour que les petits ballons soient assez grands : {added['train']} parties.",
    ))
    return True


def train(args: argparse.Namespace) -> None:
    project_root = Path(args.project).resolve()
    document = require_project(project_root, args.language)
    keep_awake()
    if yolo_training.is_variant(args.model):
        train_yolo(args, project_root, document)
        return
    auto_epochs = bool(getattr(args, "auto_epochs", False))
    if auto_epochs:
        args.epochs = AUTO_EPOCH_LIMIT
    training_categories = list(dict.fromkeys(args.category)) if getattr(args, "category", None) else None
    stage(1, 3, localized(args.language, "Datensatz vorbereiten", "Prepare dataset", "Preparar el conjunto de datos", "Préparer le jeu de données"))
    dataset_root = build_dataset(project_root, args.language, categories=training_categories, anonymize_fraction=float(getattr(args, "anonymize_fraction", 0.0) or 0.0))
    tiled = add_training_tiles(dataset_root, args)
    if training_categories is not None:
        emit(localized(
            args.language,
            f"Training beschränkt auf: {', '.join(training_categories)}.",
            f"Training restricted to: {', '.join(training_categories)}.",
            f"Entrenamiento restringido a: {', '.join(training_categories)}.",
            f"Entraînement limité à : {', '.join(training_categories)}.",
        ))
    model_class = import_model_class(args.model, args.language)
    device = detect_device()
    profile = training_profile(args.model, device)
    resolution = training_resolution(args.model, getattr(args, "resolution", None))
    default_resolution = DEFAULT_RESOLUTIONS.get(args.model, resolution)
    if resolution > default_resolution:
        # Memory grows with the picture's area: fewer pictures per step, the same 16 per update.
        batch_size = max(1, round(profile["batch_size"] * (default_resolution / resolution) ** 2))
        profile = {**profile, "batch_size": batch_size, "grad_accum_steps": max(1, math.ceil(16 / batch_size))}
    output_dir = project_root / "runs" / args.model
    output_dir.mkdir(parents=True, exist_ok=True)
    # fresh_start means "guaranteed clean slate": ignore both an interrupted run's
    # own last.ckpt and any completed continuation checkpoint, always starting
    # from the Apache-2.0 base model. continuation_checkpoint itself is still
    # computed below (unaffected) since the legacy-checkpoint archiving safety
    # net just below needs to know whether one exists on disk regardless of
    # whether this run actually starts from it - only use_continuation_checkpoint
    # (and resume_checkpoint) reflect the fresh_start override.
    fresh_start = bool(getattr(args, "fresh_start", False))
    continuation_checkpoint = training_start_checkpoint(project_root, args.model)
    # Only a run folder without any library model is the old single-checkpoint layout to archive.
    legacy_checkpoint = newest_checkpoint(project_root, args.model)
    resume_checkpoint = None if fresh_start else validate_resume_checkpoint(
        interrupted_run_checkpoint(project_root, args.model, document), dataset_root, args.language
    )
    if resume_checkpoint is not None and (stored_resolution(resume_checkpoint) or default_resolution) != resolution:
        emit(localized(
            args.language,
            "Der abgebrochene Lauf hatte eine andere Bildgröße; das Training beginnt neu.",
            "The interrupted run used another image size; training starts anew.",
            "La ejecución interrumpida usaba otro tamaño de imagen; el entrenamiento empieza de nuevo.",
            "L’entraînement interrompu utilisait une autre taille d’image ; l’entraînement recommence.",
        ))
        resume_checkpoint = None
    resume_completed_epochs = checkpoint_completed_epochs(resume_checkpoint) if resume_checkpoint else None
    use_continuation_checkpoint = None if fresh_start else continuation_checkpoint
    archived_logs = archive_run_logs(output_dir)

    if archived_logs is not None:
        emit(localized(
            args.language,
            f"Vorherige Messprotokolle gesichert: {archived_logs}",
            f"Previous metric logs preserved: {archived_logs}",
            f"Registros de métricas anteriores conservados: {archived_logs}",
            f"Journaux de mesures précédents conservés : {archived_logs}",
        ))

    validation_annotations = dataset_annotation_count(dataset_root, "valid")
    test_annotations = dataset_annotation_count(dataset_root, "test")
    if validation_annotations < 100 or (test_annotations and test_annotations < 100):
        emit(localized(
            args.language,
            f"Hinweis: Die Qualitätswerte sind noch vorläufig (Validierung: "
            f"{validation_annotations}, Test: {test_annotations} Markierungen). "
            "Für belastbare Modellvergleiche werden je Split mindestens 100, besser 300 Markierungen empfohlen.",
            f"Note: quality metrics are still preliminary (validation: "
            f"{validation_annotations}, test: {test_annotations} annotations). "
            "At least 100, preferably 300 annotations per split are recommended for reliable model comparisons.",
            f"Nota: las métricas de calidad aún son preliminares (validación: "
            f"{validation_annotations}, prueba: {test_annotations} anotaciones). "
            "Para comparar modelos de forma fiable se recomiendan al menos 100, preferiblemente 300 anotaciones por conjunto.",
            f"Remarque : les mesures de qualité sont encore provisoires (validation : "
            f"{validation_annotations}, test : {test_annotations} annotations). "
            "Pour comparer les modèles de manière fiable, au moins 100, idéalement 300 annotations par jeu sont recommandées.",
        ))

    # Older Reco Trainer versions kept only one mutable run checkpoint. Preserve
    # it before RF-DETR writes the next run into the same directory.
    if legacy_checkpoint is not None and legacy_checkpoint == continuation_checkpoint and (project_root / "runs") in continuation_checkpoint.parents:
        legacy_summary = dict(document.get("lastTraining") or {})
        if not legacy_summary.get("testMetrics"):
            legacy_summary["testMetrics"] = latest_test_metrics(output_dir)
        parent_manifest_path, parent_manifest, parent_created = archive_local_checkpoint(
            project_root,
            document,
            args.model,
            continuation_checkpoint,
            legacy_summary,
            "legacy-local-training",
        )
        active_path = project_root / "models" / "active.json"
        if parent_created or not active_path.is_file():
            activate_library_model(project_root, parent_manifest_path, parent_manifest)
        emit(localized(
            args.language,
            f"Vorherigen Modellstand sicher archiviert: {parent_manifest.get('displayName', parent_manifest['packageID'])}",
            f"Previous model revision safely archived: {parent_manifest.get('displayName', parent_manifest['packageID'])}",
        ))

    emit(localized(
        args.language,
        f"Training startet auf {device.upper()} mit RF-DETR {args.model}. ",
        f"Training starts on {device.upper()} with RF-DETR {args.model}. ",
    ))
    emit(localized(
        args.language,
        f"Leistungsprofil: {profile['memory_gb']} GB gemeinsamer Speicher, "
        f"Batch {profile['batch_size']}, {profile['num_workers']} parallele Datenlader, "
        f"Gradienten-Akkumulation {profile['grad_accum_steps']}×.",
        f"Performance profile: {profile['memory_gb']} GB unified memory, "
        f"batch {profile['batch_size']}, {profile['num_workers']} parallel data loaders, "
        f"gradient accumulation {profile['grad_accum_steps']}×.",
    ))
    if device == "mps":
        emit(localized(
            args.language,
            "Apple-GPU-Kerne werden über Metal/MPS genutzt. Die Neural Engine wird beim "
            "Core-ML-Modell für die spätere Erkennung genutzt, nicht für dieses PyTorch-Training.",
            "Apple GPU cores are used through Metal/MPS. The Neural Engine is used by the "
            "Core ML model for later detection, not by this PyTorch training run.",
        ))
    model_kwargs: dict[str, Any] = {
        "device": device,
        "gradient_checkpointing": profile["gradient_checkpointing"],
    }
    if resolution != default_resolution:
        model_kwargs["resolution"] = resolution
        emit(localized(
            args.language,
            f"Bildgröße {resolution} px statt {default_resolution} px: kleine Bälle bleiben größer, jede Epoche dauert länger.",
            f"Image size {resolution} px instead of {default_resolution} px: small balls stay larger, every epoch takes longer.",
            f"Tamaño de imagen {resolution} px en lugar de {default_resolution} px: los balones pequeños quedan más grandes, cada época tarda más.",
            f"Taille d’image {resolution} px au lieu de {default_resolution} px : les petits ballons restent plus grands, chaque époque dure plus longtemps.",
        ))
    # Every later load of this run's checkpoints reads the size from here (and from the library manifest).
    atomic_json(output_dir / RESOLUTION_FILE, {"resolution": resolution})
    if resume_checkpoint is not None:
        emit(localized(
            args.language,
            f"Abgebrochenen Trainingslauf vollständig fortsetzen: {resume_checkpoint.name}"
            + (f" (nach {resume_completed_epochs} Epochen)" if resume_completed_epochs is not None else ""),
            f"Fully resuming interrupted training run: {resume_checkpoint.name}"
            + (f" (after {resume_completed_epochs} epochs)" if resume_completed_epochs is not None else ""),
            f"Reanudando por completo el entrenamiento interrumpido: {resume_checkpoint.name}"
            + (f" (después de {resume_completed_epochs} épocas)" if resume_completed_epochs is not None else ""),
            f"Reprise complète de l’entraînement interrompu : {resume_checkpoint.name}"
            + (f" (après {resume_completed_epochs} époques)" if resume_completed_epochs is not None else ""),
        ))
    elif fresh_start:
        emit(localized(
            args.language,
            "Von Grund auf neu trainieren angefordert: Training startet mit dem Apache-2.0-Basismodell, ohne einen vorhandenen Checkpoint fortzusetzen.",
            "Training from scratch requested: training starts from the Apache-2.0 base model, without continuing from any existing checkpoint.",
            "Se solicitó entrenar desde cero: el entrenamiento comienza con el modelo base Apache-2.0, sin continuar desde ningún checkpoint existente.",
            "Entraînement à partir de zéro demandé : l’entraînement démarre avec le modèle de base Apache-2.0, sans reprendre un checkpoint existant.",
        ))
    elif use_continuation_checkpoint is not None:
        model_kwargs["pretrain_weights"] = str(use_continuation_checkpoint)
        emit(localized(
            args.language,
            f"Neuer Feinabstimmungslauf mit dem besten Modell: {use_continuation_checkpoint.name}",
            f"Starting a new fine-tuning cycle from the best model: {use_continuation_checkpoint.name}",
            f"Iniciando un nuevo ajuste fino desde el mejor modelo: {use_continuation_checkpoint.name}",
            f"Nouveau cycle d’ajustement à partir du meilleur modèle : {use_continuation_checkpoint.name}",
        ))
    else:
        emit(localized(
            args.language,
            "Noch kein kompatibler Checkpoint vorhanden; Training startet mit dem Basismodell.",
            "No compatible checkpoint exists yet; training starts from the base model.",
        ))
    # Without an explicit num_classes, RF-DETR infers the detection head's size from
    # whichever checkpoint pretrain_weights points to (falling back to 90 COCO classes
    # for the base model) rather than from the dataset it's about to train on. If that
    # checkpoint was saved with fewer classes than the project now has - the same class
    # of problem validate_resume_checkpoint() guards against for a full resume, but here
    # for the weights-only continuation path - training would silently run with too few
    # classes and crash later when a training batch has a target class index that
    # doesn't fit, deep inside loss matching rather than at a clear startup check.
    current_class_count = dataset_class_count(dataset_root, "train")
    if current_class_count is not None:
        model_kwargs["num_classes"] = current_class_count
    model, ignored_model_kwargs = call_with_supported_kwargs(model_class, model_kwargs)
    if ignored_model_kwargs:
        emit(localized(
            args.language,
            f"Die installierte RF-DETR-Version kennt diese Modell-Optionen noch nicht: {', '.join(ignored_model_kwargs)}.",
            f"The installed RF-DETR version does not yet support these model options: {', '.join(ignored_model_kwargs)}.",
        ))
    hub_parent = active_hub_parent(project_root, args.model) if use_continuation_checkpoint is not None else None
    hub_before = hub_score_on_own_images(project_root, args.model, use_continuation_checkpoint, args.language) if hub_parent else None
    target_epochs = max(args.epochs, (resume_completed_epochs or 0) + 1) if resume_checkpoint else args.epochs
    patience = int(args.patience) if getattr(args, "patience", None) else max(8, min(20, math.ceil(args.epochs * 0.5)))
    train_kwargs = {
        "dataset_dir": str(dataset_root),
        "output_dir": str(output_dir),
        "epochs": target_epochs,
        "batch_size": profile["batch_size"],
        "grad_accum_steps": profile["grad_accum_steps"],
        "device": device,
        "num_workers": profile["num_workers"],
        "persistent_workers": profile["persistent_workers"],
        "prefetch_factor": profile["prefetch_factor"],
        "pin_memory": profile["pin_memory"],
        "early_stopping": True,
        "early_stopping_patience": patience,
        "early_stopping_min_delta": 0.001,
        "eval_ema_only": True,
        "tensorboard": False,
        "seed": 42,
        "run_test": bool(list((dataset_root / "test").glob("*.jpg"))),
        "notes": {
            "sport": document["sport"],
            "privacy": "trained locally; source media not uploaded",
            "reco_trainer_schema": document.get("schemaVersion", 1),
            "performance_profile": profile,
        },
    }
    if resume_checkpoint is not None:
        train_kwargs["resume"] = str(resume_checkpoint)
    else:
        # Short local cycles benefit from cosine decay. For repeated fine-tuning,
        # use half the base learning rate to retain previously learned examples.
        train_kwargs.update({
            "lr_scheduler": "cosine",
            "lr_scheduler_kwargs": {"min_factor": 0.1},
            "warmup_epochs": 0.5,
        })
        if use_continuation_checkpoint is not None:
            train_kwargs.update({"lr": 0.00005, "lr_encoder": 0.000075})
    if auto_epochs:
        # Cosine decay is tied to the epoch count: with a high limit the learning rate would barely
        # drop before the run stops. Halving it when the score stalls needs no planned end.
        train_kwargs.update({
            "lr_scheduler": "torch.optim.lr_scheduler.ReduceLROnPlateau",
            "lr_scheduler_kwargs": {"mode": "max", "factor": 0.5, "patience": max(2, patience // 3), "min_lr": 1e-6},
            "lr_scheduler_interval": "epoch",
            "lr_scheduler_monitor": "val/ema_mAP_50_95",
        })
    stage(2, 3, localized(args.language, "Trainieren", "Train", "Entrenar", "Entraîner"))
    watcher = EpochProgressWatcher(output_dir / "metrics.csv", target_epochs, args.language, patience if auto_epochs else None)
    watcher.start()
    try:
        _, ignored = call_with_supported_kwargs(model.train, train_kwargs)
    finally:
        watcher.stop()
    last_epoch = watcher.latest_epoch()
    if ignored:
        emit(localized(
            args.language,
            f"Die installierte RF-DETR-Version kennt diese optionalen Einstellungen nicht: "
            f"{', '.join(ignored)}.",
            f"The installed RF-DETR version does not support these optional settings: "
            f"{', '.join(ignored)}.",
        ))
    stage(3, 3, localized(args.language, "Bestes Modell bewerten", "Evaluate the best model", "Evaluar el mejor modelo", "Évaluer le meilleur modèle"))
    validation_metrics = evaluate_trained_model(
        model, model_class, preferred_run_checkpoint(output_dir), device, dataset_root, args.language
    )

    refreshed = require_project(project_root, args.language)
    refreshed_frames = [frame for frame in refreshed.get("frames", []) if trains_on(frame)]
    refreshed_splits, _ = split_frames(refreshed_frames, args.language, refreshed.get("videoRoles"))
    all_annotations = [
        annotation
        for frame in refreshed_frames
        for annotation in frame.get("annotations", [])
    ]
    trained_checkpoint = preferred_run_checkpoint(output_dir)
    test_metrics = latest_test_metrics(output_dir)
    training_result = {
        "completedAt": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "device": device,
        "epochsRequested": args.epochs,
        "epochsCompleted": last_epoch + 1 if last_epoch is not None else None,
        "autoEpochs": auto_epochs,
        "tiled": tiled,
        "frameCount": len(refreshed_frames),
        "annotatedFrames": sum(bool(frame.get("annotations")) for frame in refreshed_frames),
        "annotationCount": len(all_annotations),
        "classes": sorted({annotation.get("category") for annotation in all_annotations}),
        "splits": {name: len(items) for name, items in refreshed_splits.items()},
        "independentTest": len({frame.get("videoID") for frame in refreshed_frames if not is_imported_frame(frame)}) >= 3,
        "checkpoint": trained_checkpoint.name if trained_checkpoint else None,
        "continuedFrom": (
            resume_checkpoint.name if resume_checkpoint else
            use_continuation_checkpoint.name if use_continuation_checkpoint else None
        ),
        "resumeMode": "full" if resume_checkpoint else "weights" if use_continuation_checkpoint else "base",
        "resolution": resolution,
        "performanceProfile": profile,
        "validationMetrics": validation_metrics,
        "testMetrics": test_metrics,
    }
    refreshed["lastTraining"] = training_result
    refreshed["trainingHistory"] = [*refreshed.get("trainingHistory", []), training_result][-12:]
    refreshed["updatedAt"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    atomic_json(project_file(project_root), refreshed)

    if trained_checkpoint is not None:
        manifest_path, manifest, _ = archive_local_checkpoint(
            project_root, refreshed, args.model, trained_checkpoint, training_result, "local-training"
        )
        if hub_parent:
            manifest["parent"] = hub_parent[1]["hub"]["lineage"]
            atomic_json(manifest_path, manifest)
        promote_if_better(project_root, manifest_path, manifest, args.language)
    if hub_parent and trained_checkpoint is not None:
        compare_with_hub_parent(project_root, args.model, hub_parent, hub_before, trained_checkpoint, args.language)
    emit(localized(
        args.language,
        f"Training abgeschlossen. Modell liegt in {output_dir}",
        f"Training completed. The model is stored in {output_dir}",
    ))


def trained_in_tiles(manifest: dict[str, Any] | None) -> bool:
    return bool(((manifest or {}).get("trainingSummary") or {}).get("tiled"))


def scores_on_own_images(project_root: Path, manifests: list[dict[str, Any]], language: str) -> list[float] | None:
    """mAP50 of several library models on the same images of this project, looking at them as the Reco
    camera app does: no tiles, because Reco has none. The model that is best there is the one to use.
    Only the validation and test images: no model of this project trained on them. None when it cannot be measured."""
    try:
        document = require_project(project_root, language)
        splits, _ = split_frames([frame for frame in document.get("frames", []) if trains_on(frame)], language, document.get("videoRoles"))
        frames = [frame for name in ("valid", "test") for frame in splits.get(name, []) if frame.get("annotations")]
        classes = sorted({str(item) for item in manifests[0].get("classes", [])} & {str(box["category"]) for frame in frames for box in frame["annotations"]})
        if not classes or any(manifest.get("ensemble") for manifest in manifests):
            return None
        scores = []
        for number, manifest in enumerate(manifests, start=1):
            model = simulation_package_model(project_root, str(manifest["packageID"]), classes[0], language)[0]
            label = localized(language, f"Modelle fair vergleichen ({number}/{len(manifests)})", f"Comparing the models fairly ({number}/{len(manifests)})",
                              f"Comparando los modelos ({number}/{len(manifests)})", f"Comparaison équitable des modèles ({number}/{len(manifests)})")
            predictions, _ = run_benchmark_pass(model, frames, set(classes), str(document["sport"]), 0.02, 1, project_root, label, language, project_root)
            scores.append(float(evaluate_predictions(frames, predictions, classes)["mAP50"]))
            del model
        return scores
    except (Exception, SystemExit) as error:  # noqa: BLE001 - the training is done; only the comparison is missing
        emit(localized(language, f"Der Vergleich der Modelle auf eigenen Bildern ist fehlgeschlagen: {error}", f"Comparing the models on your own images failed: {error}"))
        return None


def promote_if_better(project_root: Path, manifest_path: Path, manifest: dict[str, Any], language: str) -> None:
    """Activate a freshly trained library model when it beats the active one on the same classes."""
    active_path = project_root / "models" / "active.json"
    current_manifest: dict[str, Any] | None = None
    if active_path.is_file():
        try:
            active_id = str(load_json(active_path).get("packageID", ""))
            current_manifest = next(
                (item for _, item in library_manifests(project_root) if item.get("packageID") == active_id),
                None,
            )
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            current_manifest = None
    new_score = manifest_comparison_score(manifest)
    current_score = manifest_comparison_score(current_manifest)
    # Aggregate quality scores average over a model's own classes, so a ball-only
    # model and a ball+player+referee model are not comparable - never let the
    # score alone swap between them; per-class comparison (Modellvergleich) decides.
    comparable = current_manifest is None or (
        {str(item) for item in manifest.get("classes", [])}
        == {str(item) for item in current_manifest.get("classes", [])}
    )
    if comparable and current_manifest is not None and trained_in_tiles(manifest) != trained_in_tiles(current_manifest):
        # With parts of wide images the stored scores come from other test pictures: measure both anew.
        measured = scores_on_own_images(project_root, [manifest, current_manifest], language)
        new_score, current_score = measured if measured else (None, None)
    promote = current_manifest is None or (
        comparable and new_score is not None and (current_score is None or new_score > current_score)
    )
    if promote:
        activate_library_model(project_root, manifest_path, manifest)
        emit(localized(
            language,
            f"Neuer bester Modellstand aktiviert: {manifest['displayName']}",
            f"New best model revision activated: {manifest['displayName']}",
        ))
    elif not comparable:
        current_classes = ", ".join(sorted(str(item) for item in (current_manifest or {}).get("classes", [])))
        new_classes = ", ".join(sorted(str(item) for item in manifest.get("classes", [])))
        emit(localized(
            language,
            f"Modellstand archiviert, aber nicht automatisch aktiviert: Das aktive Modell kennt andere Klassen ({current_classes}) als das neue ({new_classes}); die Qualitätswerte sind nicht vergleichbar. Im Modellvergleich pro Kategorie prüfen und ggf. ein kombiniertes Modell erstellen.",
            f"Model revision archived but not automatically activated: the active model knows different classes ({current_classes}) than the new one ({new_classes}), so their quality scores are not comparable. Compare per category in the model comparison and, if useful, create a combined model.",
            f"Revisión del modelo archivada pero no activada automáticamente: el modelo activo conoce otras clases ({current_classes}) que el nuevo ({new_classes}), por lo que sus puntuaciones no son comparables. Compáralos por categoría en la comparación de modelos y, si conviene, crea un modelo combinado.",
            f"Révision du modèle archivée mais non activée automatiquement : le modèle actif connaît d’autres classes ({current_classes}) que le nouveau ({new_classes}), leurs scores ne sont donc pas comparables. Comparez par catégorie dans la comparaison de modèles et créez au besoin un modèle combiné.",
        ))
    else:
        emit(localized(
            language,
            f"Modellstand archiviert, aber nicht aktiviert (Qualität {new_score or 0:.4f}; bisher {current_score or 0:.4f}).",
            f"Model revision archived but not activated (quality {new_score or 0:.4f}; current {current_score or 0:.4f}).",
        ))


def yolo_unavailable_message(language: str) -> str:
    return localized(
        language,
        "YOLO (Ultralytics) ist nicht installiert. Im Trainingsdialog YOLO wählen und der AGPL-3.0-Lizenz zustimmen; die App installiert es dann.",
        "YOLO (Ultralytics) is not installed. Choose YOLO in the training dialog and accept the AGPL-3.0 license; the app then installs it.",
        "YOLO (Ultralytics) no está instalado. Elige YOLO en el diálogo de entrenamiento y acepta la licencia AGPL-3.0; la app lo instalará.",
        "YOLO (Ultralytics) n’est pas installé. Choisissez YOLO dans la boîte d’entraînement et acceptez la licence AGPL-3.0 ; l’app l’installera.",
    )


def yolo_base_weights(variant: str, language: str) -> Path:
    """COCO-pretrained YOLO26 weights, downloaded once per computer and checked by SHA-256."""
    entry = yolo_training.VARIANTS[variant]
    target = yolo_training.weights_folder() / entry["file"]
    if target.is_file() and sha256_file(target) == entry["sha256"]:
        return target
    emit(localized(language, f"Lade Basismodell {entry['title']} (AGPL-3.0) …", f"Downloading base model {entry['title']} (AGPL-3.0) …", f"Descargando el modelo base {entry['title']} (AGPL-3.0) …", f"Téléchargement du modèle de base {entry['title']} (AGPL-3.0) …"))
    fetch_verified(entry, entry["url"], entry["sha256"], int(entry["bytes"]), target, language)
    return target


def yolo_library_parent(project_root: Path, variant: str) -> tuple[Path, dict[str, Any]] | None:
    """The YOLO model of this size to continue from: the active one if it is that size, else the newest."""
    candidates = [
        (path, manifest) for path, manifest in library_manifests(project_root)
        if manifest.get("yoloVariant") == variant and (path.parent / str(manifest.get("trainWeights", ""))).is_file()
    ]
    if not candidates:
        return None
    found = active_library_manifest(project_root)
    if found is not None:
        for path, manifest in candidates:
            if manifest.get("packageID") == found[1].get("packageID"):
                return path, manifest
    return max(candidates, key=lambda item: str(item[1].get("createdAt", "")))


def train_yolo(args: argparse.Namespace, project_root: Path, document: dict[str, Any]) -> None:
    variant = str(args.model)
    entry = yolo_training.VARIANTS[variant]
    if not yolo_training.installed():
        raise SystemExit(yolo_unavailable_message(args.language))
    yolo_training.configure_environment(Path(sys.prefix).parent / "ultralytics-settings")
    auto_epochs = bool(getattr(args, "auto_epochs", False))
    epochs = AUTO_EPOCH_LIMIT if auto_epochs else max(1, int(args.epochs))
    patience = int(args.patience) if getattr(args, "patience", None) else (10 if auto_epochs else max(8, min(20, math.ceil(epochs * 0.5))))
    image_size = int(getattr(args, "image_size", 640) or 640)
    if image_size not in yolo_training.IMAGE_SIZES:
        image_size = 640
    training_categories = list(dict.fromkeys(args.category)) if getattr(args, "category", None) else None
    stage(1, 3, localized(args.language, "Datensatz vorbereiten", "Prepare dataset", "Preparar el conjunto de datos", "Préparer le jeu de données"))
    dataset_root = build_dataset(project_root, args.language, categories=training_categories, anonymize_fraction=float(getattr(args, "anonymize_fraction", 0.0) or 0.0))
    tiled = add_training_tiles(dataset_root, args)
    try:
        data_yaml, class_names = yolo_training.coco_to_yolo(dataset_root, dataset_root.parent / "dataset-yolo")
    except ValueError as error:
        raise SystemExit(localized(args.language, "Für YOLO braucht es Trainings- und Validierungsbilder.", "YOLO needs training and validation images.", "YOLO necesita imágenes de entrenamiento y de validación.", "YOLO a besoin d’images d’entraînement et de validation.")) from error
    device = detect_device()
    parent = None if getattr(args, "fresh_start", False) else yolo_library_parent(project_root, variant)
    if parent is not None:
        start_weights = parent[0].parent / str(parent[1]["trainWeights"])
        emit(localized(args.language, f"Neuer Feinabstimmungslauf mit {parent[1].get('displayName')}", f"Starting a new fine-tuning cycle from {parent[1].get('displayName')}", f"Nuevo ajuste fino desde {parent[1].get('displayName')}", f"Nouveau cycle d’ajustement à partir de {parent[1].get('displayName')}"))
    else:
        start_weights = yolo_base_weights(variant, args.language)
    emit(localized(
        args.language,
        f"Training startet auf {device.upper()} mit {entry['title']} (Ultralytics, AGPL-3.0), Bildgröße {image_size} px.",
        f"Training starts on {device.upper()} with {entry['title']} (Ultralytics, AGPL-3.0), image size {image_size} px.",
        f"El entrenamiento comienza en {device.upper()} con {entry['title']} (Ultralytics, AGPL-3.0), tamaño de imagen {image_size} px.",
        f"L’entraînement démarre sur {device.upper()} avec {entry['title']} (Ultralytics, AGPL-3.0), taille d’image {image_size} px.",
    ))
    stage(2, 3, localized(args.language, "Trainieren", "Train", "Entrenar", "Entraîner"))

    def on_epoch(done: int, total: int, metrics: dict[str, float]) -> None:
        score = metrics.get("val/mAP_50")
        suffix = f" · mAP50 {score:.3f}" if score is not None else ""
        if auto_epochs:
            emit(localized(args.language, f"Epoche {done} (automatisch){suffix}", f"Epoch {done} (automatic){suffix}", f"Época {done} (automático){suffix}", f"Époque {done} (automatique){suffix}"))
            print(f"RECO_PROGRESS {done} {done + patience}", file=sys.stderr, flush=True)
        else:
            emit(localized(args.language, f"Epoche {done} von {total}{suffix}", f"Epoch {done} of {total}{suffix}", f"Época {done} de {total}{suffix}", f"Époque {done} sur {total}{suffix}"))
            print(f"RECO_PROGRESS {done} {total}", file=sys.stderr, flush=True)

    run_dir = project_root / "runs" / variant
    def notice(kind: str) -> None:
        if kind == "miopen":
            emit(localized(
                args.language,
                "Die AMD-Karte konnte einen Rechenschritt (MIOpen, BatchNorm) nicht übersetzen. YOLO startet neu ohne MIOpen; das ist langsamer.",
                "The AMD card could not compile a step (MIOpen, BatchNorm). YOLO starts over without MIOpen; that is slower.",
                "La tarjeta AMD no pudo compilar un paso (MIOpen, BatchNorm). YOLO empieza de nuevo sin MIOpen; es más lento.",
                "La carte AMD n’a pas pu compiler une étape (MIOpen, BatchNorm). YOLO repart sans MIOpen ; c’est plus lent.",
            ))

    result = yolo_training.train(variant, start_weights, data_yaml, run_dir, device, epochs, patience, image_size, parent is not None, on_epoch, notice)
    stage(3, 3, localized(args.language, "Modell exportieren und einordnen", "Export and file the model", "Exportar y archivar el modelo", "Exporter et classer le modèle"))
    atomic_json(run_dir / "reco-yolo.json", {"classNames": class_names, "inputSize": image_size, "onnx": str(Path(result["onnx"]).relative_to(run_dir))})

    refreshed = require_project(project_root, args.language)
    frames = [frame for frame in refreshed.get("frames", []) if trains_on(frame)]
    splits, _ = split_frames(frames, args.language, refreshed.get("videoRoles"))
    annotations = [annotation for frame in frames for annotation in frame.get("annotations", [])]
    training_result = {
        "completedAt": datetime.now(timezone.utc).isoformat(), "model": variant, "family": "yolo", "device": device,
        "epochsRequested": epochs, "epochsCompleted": result["epochsCompleted"], "autoEpochs": auto_epochs, "tiled": tiled,
        "frameCount": len(frames), "annotatedFrames": sum(bool(frame.get("annotations")) for frame in frames),
        "annotationCount": len(annotations), "classes": sorted({str(item.get("category")) for item in annotations}),
        "splits": {name: len(items) for name, items in splits.items()},
        "independentTest": len({frame.get("videoID") for frame in frames if not is_imported_frame(frame)}) >= 3,
        "checkpoint": "best.pt", "continuedFrom": parent[1].get("packageID") if parent else None,
        "resumeMode": "weights" if parent else "base", "imageSize": image_size,
        "validationMetrics": result["validationMetrics"], "testMetrics": result["testMetrics"],
    }
    refreshed["lastTraining"] = training_result
    refreshed["trainingHistory"] = [*refreshed.get("trainingHistory", []), training_result][-12:]
    refreshed["updatedAt"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    atomic_json(project_file(project_root), refreshed)

    now = datetime.now(timezone.utc)
    sport = str(refreshed["sport"])
    package_id = f"reco-{sport}-{variant}-{now.strftime('%Y%m%d-%H%M%S-%f')}"
    onnx_name = f"weights/{package_id}.onnx"
    manifest = {
        "schemaVersion": 1, "packageID": package_id,
        "displayName": f"{sport.replace('_', ' ').title()} · {entry['title']} · {now.strftime('%Y-%m-%d %H:%M UTC')}",
        "createdAt": now.isoformat(), "sport": sport, "modelSize": variant, "yoloVariant": variant,
        "classes": sorted(set(class_names)), "classNames": class_names, "format": ONNX_FORMAT, "inputSize": image_size,
        "source": "local-training",
        "description": f"Locally trained {entry['title']} detector for {sport} ({', '.join(class_names)}), ONNX with NMS built in, input {image_size} px."[:500],
        "framework": {"name": yolo_training.FRAMEWORK, "version": yolo_training.ULTRALYTICS_VERSION},
        "license": yolo_training.LICENSE, "licenseUrl": yolo_training.LICENSE_URL,
        "trainingSummary": training_result, "validationMetrics": result["validationMetrics"], "testMetrics": result["testMetrics"],
        "statistics": {"frameCount": len(frames), "annotationCount": len(annotations)},
        "weights": {"file": onnx_name, "sha256": sha256_file(Path(result["onnx"]))},
        "trainWeights": "weights/best.pt",
        "privacy": "This library entry contains model weights and aggregate metadata only; no videos or frames.",
    }
    if parent is not None and parent[1].get("source") == "hub" and (parent[1].get("hub") or {}).get("lineage"):
        manifest["parent"] = parent[1]["hub"]["lineage"]  # a model that continues from a hub model names it
    final = project_root / "models" / "library" / package_id
    staging = project_root / "models" / f".archive-{uuid.uuid4().hex}"
    try:
        (staging / "weights").mkdir(parents=True, exist_ok=False)
        shutil.copy2(result["onnx"], staging / onnx_name)
        shutil.copy2(result["best"], staging / "weights" / "best.pt")
        atomic_json(staging / "manifest.json", manifest)
        final.parent.mkdir(parents=True, exist_ok=True)
        staging.replace(final)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    promote_if_better(project_root, final / "manifest.json", manifest, args.language)
    emit(localized(
        args.language,
        f"Training abgeschlossen: {manifest['displayName']}. Das Modell steht unter AGPL-3.0.",
        f"Training completed: {manifest['displayName']}. The model is licensed under AGPL-3.0.",
        f"Entrenamiento completado: {manifest['displayName']}. El modelo está bajo AGPL-3.0.",
        f"Entraînement terminé : {manifest['displayName']}. Le modèle est sous licence AGPL-3.0.",
    ))


def active_hub_parent(project_root: Path, size: str) -> tuple[Path, dict[str, Any]] | None:
    """(manifest path, manifest) when training is about to continue from a downloaded hub model."""
    found = active_library_manifest(project_root)
    if found is None:
        return None
    package_dir, manifest = found
    if manifest.get("source") != "hub" or manifest.get("modelSize") != size:
        return None
    return package_dir / "manifest.json", manifest


def hub_score_on_own_images(project_root: Path, size: str, checkpoint: Path, language: str) -> dict[str, Any] | None:
    """mAP50 of a checkpoint on this project's validation images. Never ends a training run:
    without a measurement there is just no before and after."""
    try:
        document = require_project(project_root, language)
        valid, frames_root = sweep_validation_frames(project_root, document, language)
        if not valid:
            return None
        classes = sorted({annotation["category"] for frame in valid for annotation in frame["annotations"]})
        model = import_model_class(size, language)(pretrain_weights=str(checkpoint), device=detect_device(), **resolution_kwargs(checkpoint))
        label = localized(language, "Auf eigenen Bildern messen", "Measure on your own images", "Medir en tus imágenes", "Mesurer sur vos images")
        predictions, _ = run_benchmark_pass(model, valid, set(classes), str(document["sport"]), SWEEP_THRESHOLDS[0], 1, project_root, label, language, frames_root)
        del model
        return {"mAP50": evaluate_predictions(valid, predictions, classes)["mAP50"], "validationImages": len(valid), "annotations": sum(len(frame["annotations"]) for frame in valid)}
    except Exception as error:  # noqa: BLE001 - see above
        emit(localized(language, f"Messung auf eigenen Bildern fehlgeschlagen: {error}", f"Measuring on your own images failed: {error}"))
        return None


def compare_with_hub_parent(project_root: Path, size: str, parent: tuple[Path, dict[str, Any]], before: dict[str, Any] | None, checkpoint: Path, language: str) -> None:
    """Before and after on the same images. If the fine-tune made things worse, the hub model stays active."""
    after = hub_score_on_own_images(project_root, size, checkpoint, language)
    if not before or not after:
        return
    worse = after["mAP50"] < before["mAP50"]
    if worse:
        activate_library_model(project_root, parent[0], parent[1])
    document = require_project(project_root, language)
    document["hubComparison"] = {"parent": parent[1]["hub"]["lineage"], "before": before["mAP50"], "after": after["mAP50"], "validationImages": after["validationImages"], "annotations": after["annotations"], "keptParent": worse}
    atomic_json(project_file(project_root), document)
    emit(localized(
        language,
        f"Auf deinen {after['validationImages']} Validierungsbildern: vorher {before['mAP50']:.1%}, nachher {after['mAP50']:.1%}." + (" Das Hub-Modell bleibt aktiv." if worse else ""),
        f"On your {after['validationImages']} validation images: before {before['mAP50']:.1%}, after {after['mAP50']:.1%}." + (" The hub model stays active." if worse else ""),
        f"En tus {after['validationImages']} imágenes de validación: antes {before['mAP50']:.1%}, después {after['mAP50']:.1%}." + (" El modelo del hub sigue activo." if worse else ""),
        f"Sur vos {after['validationImages']} images de validation : avant {before['mAP50']:.1%}, après {after['mAP50']:.1%}." + (" Le modèle du hub reste actif." if worse else ""),
    ))


def hub_synthetic_images(document: dict[str, Any]) -> int:
    augmentation = document.get("augmentation") or {}
    if augmentation.get("mode") != "mixed":
        return 0
    try:
        return int(load_json(Path(str(augmentation["work"])) / "output" / "report.json")["images"])
    except (OSError, ValueError, KeyError, TypeError):
        return 0


def hub_install(args: argparse.Namespace) -> None:
    import model_hub
    project_root = Path(args.project).resolve()
    document = require_project(project_root, args.language)
    try:
        stage(1, 3, localized(args.language, "Modell suchen", "Find the model", "Buscar el modelo", "Rechercher le modèle"))
        index = model_hub.fetch_index(project_root / "hub" / "index.json")
        model = model_hub.find_model(index, str(document["sport"]), args.size, args.id)
        entry = model_hub.weights_entry(model)
        yolo = model.get("architecture") == model_hub.YOLO_ARCHITECTURE
        if yolo:
            if not yolo_training.installed():
                raise model_hub.HubError(yolo_unavailable_message(args.language))
            if model.get("size") not in model_hub.YOLO_SIZES or int(model.get("input_resolution") or 0) not in model_hub.YOLO_IMAGE_SIZES or model.get("license") != model_hub.YOLO_LICENSE:
                raise model_hub.HubError("invalid model entry")
        package_id = f"hub-{model['sport']}-{model['size']}-{model['id']}-{model['version']}".replace("_", "-")
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,120}", package_id) or set(model.get("classes") or []) - set(sport_categories(str(document["sport"]))):
            raise model_hub.HubError("invalid model entry")
        final = project_root / "models" / "library" / package_id
        if not final.exists():
            stage(2, 3, localized(args.language, "Herunterladen und prüfen", "Download and check", "Descargar y comprobar", "Télécharger et vérifier"))
            staging = project_root / "models" / f".hub-{uuid.uuid4().hex}"
            (staging / "weights").mkdir(parents=True)
            try:
                weights = staging / "model.safetensors"
                model_hub.download(entry["url"], weights, entry["sha256"], lambda share: print(f"RECO_PROGRESS {int(share * 100)} 100", file=sys.stderr, flush=True))
                found = model_hub.inspect_weights(weights)
                if found["size"] != model["size"] or found["classCount"] != len(model["classes"]):
                    raise model_hub.HubError("the weights do not match the description of the model")
                if yolo:
                    # Rebuilt here from the weights, which must fit a YOLO26 model of this size exactly.
                    from ultralytics import YOLO
                    yolo_training.configure_environment(Path(sys.prefix).parent / "ultralytics-settings")
                    image_size = int(model["input_resolution"])
                    checkpoint = staging / "weights" / "best.pt"
                    model_hub.rebuild_yolo_checkpoint(weights, list(model["classes"]), model["size"], checkpoint)
                    exported = yolo_training.export_onnx(YOLO(str(checkpoint)), image_size)
                    onnx_name = f"weights/{package_id}.onnx"
                    shutil.move(str(exported), str(staging / onnx_name))
                    weights.unlink()
                    atomic_json(staging / "manifest.json", model_hub.yolo_library_manifest(model, onnx_name, sha256_file(staging / onnx_name), "weights/best.pt", image_size))
                else:
                    checkpoint = staging / "weights" / "checkpoint_hub.pth"
                    model_hub.rebuild_checkpoint(weights, list(model["classes"]), checkpoint)
                    weights.unlink()
                    atomic_json(staging / "manifest.json", model_hub.library_manifest(model, "weights/checkpoint_hub.pth", sha256_file(checkpoint)))
                final.parent.mkdir(parents=True, exist_ok=True)
                staging.replace(final)
            finally:
                shutil.rmtree(staging, ignore_errors=True)
    except model_hub.HubError as error:
        raise SystemExit(localized(args.language, f"Model Hub: {error}", f"Model Hub: {error}")) from error
    stage(3, 3, localized(args.language, "Modell aktivieren", "Activate the model", "Activar el modelo", "Activer le modèle"))
    activate_library_model(project_root, final / "manifest.json", load_json(final / "manifest.json"))
    emit(localized(
        args.language,
        f"{model['name']} {model['version']} ist aktiv. Die Werte im Hub sind Angaben des Autors; beim nächsten Training misst der Trainer vorher und nachher auf deinen eigenen Validierungsbildern.",
        f"{model['name']} {model['version']} is active. The scores in the hub are the author's own; at the next training the trainer measures before and after on your own validation images.",
        f"{model['name']} {model['version']} está activo. Los valores del hub son del autor; en el próximo entrenamiento se mide antes y después en tus propias imágenes de validación.",
        f"{model['name']} {model['version']} est actif. Les scores du hub sont ceux de l’auteur ; au prochain entraînement, l’avant et l’après sont mesurés sur vos propres images de validation.",
    ))


def hub_share(args: argparse.Namespace) -> None:
    import model_hub
    import webbrowser
    project_root = Path(args.project).resolve()
    document = require_project(project_root, args.language)
    # Cancelling sends SIGTERM: it has to run the clean-up in the fork like any other failure.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    manifest_path = (project_root / "models" / "library" / safe_package_id(args.package) / "manifest.json")
    manifest = load_json(manifest_path)
    size = str(manifest.get("modelSize"))
    labels = {
        "fork": localized(args.language, "Fork anlegen", "Create the fork", "Crear el fork", "Créer le fork"),
        "upload": localized(args.language, "Gewichte hochladen", "Upload the weights", "Subir los pesos", "Téléverser les poids"),
        "pull-request": localized(args.language, "Pull Request öffnen", "Open the pull request", "Abrir el pull request", "Ouvrir la pull request"),
    }
    try:
        if not args.rights_confirmed:
            raise model_hub.HubError("the rights confirmation is missing")
        # A YOLO26 model trained here (its PyTorch weights are in the package) travels like RF-DETR.
        yolo = is_onnx_manifest(manifest) and manifest.get("source") == "local-training" and size in model_hub.YOLO_SIZES and bool(manifest.get("trainWeights"))
        if manifest.get("source") == "hub" or manifest.get("ensemble") or (is_onnx_manifest(manifest) and not yolo) or size not in (model_hub.YOLO_SIZES if yolo else model_hub.HUB_SIZES):
            raise model_hub.HubError("only models you trained yourself, Nano, Small or Medium, can be shared")
        if not yolo and (stored_resolution(None, manifest) or model_hub.HUB_SIZES[size]) != model_hub.HUB_SIZES[size]:
            raise model_hub.HubError("models trained at another image size than the standard one cannot be shared yet")
        if yolo and not yolo_training.installed():
            raise model_hub.HubError(yolo_unavailable_message(args.language))
        model_hub.check_public_text(f"{args.name} {args.description} {args.camera}")
        with tempfile.TemporaryDirectory(dir=project_root) as folder:
            stage(1, 5, localized(args.language, "Gewichte bereinigen", "Clean the weights", "Limpiar los pesos", "Nettoyer les poids"))
            name_slug = model_hub.slug(args.name)
            weights = Path(folder) / f"{document['sport']}-{size}-{name_slug}.safetensors"
            if yolo:
                yolo_training.configure_environment(Path(sys.prefix).parent / "ultralytics-settings")
                checkpoint = (manifest_path.parent / str(manifest["trainWeights"])).resolve()
                if manifest_path.parent.resolve() not in checkpoint.parents or not checkpoint.is_file():
                    raise model_hub.HubError("the PyTorch weights of this model are missing")
                classes = model_hub.sanitize_yolo_checkpoint(checkpoint, weights)
            else:
                checkpoint = manifest_path.parent / str(manifest["weights"]["file"])
                verify_weights_pickle_safety(checkpoint, args.language, checkpoint.name)
                classes = model_hub.sanitize_checkpoint(checkpoint, weights)
            found = model_hub.inspect_weights(weights)
            if found["size"] != size or found["classCount"] != len(classes):
                raise model_hub.HubError("the weights do not match the library entry")
            stage(2, 5, localized(args.language, "Bei GitHub anmelden", "Sign in to GitHub", "Iniciar sesión en GitHub", "Se connecter à GitHub"))

            def show_code(code: str, url: str) -> None:
                stage(2, 5, localized(args.language, f"Code {code} auf {url} bestätigen", f"Confirm the code {code} at {url}", f"Confirma el código {code} en {url}", f"Confirmez le code {code} sur {url}"))
                webbrowser.open(url)

            github = model_hub.GitHub(model_hub.device_login(show_code))
            author = github.call("GET", "/user")["login"]
            summary = manifest.get("trainingSummary") or {}
            metrics = manifest.get("validationMetrics") or {}
            model = model_hub.build_model_json(
                name=args.name, description=args.description, version=args.version, sport=str(document["sport"]), size=size, classes=classes,
                parent=manifest.get("parent"), author=author, trainer_version=args.trainer_version, sha256=sha256_file(weights), size_bytes=weights.stat().st_size, source_url="",
                **({"architecture": model_hub.YOLO_ARCHITECTURE, "image_size": int(manifest.get("inputSize") or 640), "framework_version": str((manifest.get("framework") or {}).get("version") or yolo_training.ULTRALYTICS_VERSION)} if yolo else {}),
                training={"images": int(summary.get("frameCount") or manifest.get("statistics", {}).get("frameCount") or 0), "games": args.games, "synthetic_images": hub_synthetic_images(document), "camera": args.camera, "venue": args.venue, "epochs": summary.get("epochsCompleted") or summary.get("epochs")},
                self_reported={"mAP50": metrics.get("val/mAP_50"), "mAP50_95": metrics.get("val/mAP_50_95"), "validation_images": (summary.get("splits") or {}).get("valid")},
            )
            step = {"fork": 3, "upload": 4, "pull-request": 5}
            url = model_hub.share(github, weights, model, lambda name: stage(step[name], 5, labels[name]))
    except model_hub.HubError as error:
        raise SystemExit(localized(args.language, f"Model Hub: {error}", f"Model Hub: {error}")) from error
    atomic_json(project_root / "hub" / "last-share.json", {"url": url, "name": args.name, "version": args.version, "at": datetime.now(timezone.utc).isoformat()})
    emit(localized(args.language, f"Pull Request geöffnet: {url}", f"Pull request opened: {url}", f"Pull request abierto: {url}", f"Pull request ouverte : {url}"))


def keep_awake() -> None:
    """A computer that falls asleep ends a night of training. Holds until this process ends."""
    try:
        if sys.platform == "darwin":
            subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
        elif sys.platform == "win32":
            import ctypes
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        elif shutil.which("systemd-inhibit"):
            holder = subprocess.Popen(["systemd-inhibit", "--what=sleep", "--who=Reco Trainer", "--why=Training", "sleep", "604800"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            atexit.register(holder.terminate)
    except (OSError, AttributeError):
        pass  # Training also works without it, the computer just may go to sleep.


def sweep_thresholds(frames: list[dict[str, Any]], predictions: list[dict[str, Any]], classes: list[str]) -> dict[str, Any]:
    """Which confidence is best: the F1 of every threshold, overall and per class, on the same predictions.

    The threshold decides nothing during training, so this needs no further training run."""
    rows = []
    for threshold in SWEEP_THRESHOLDS:
        kept = [item for item in predictions if float(item.get("confidence", 0.0)) >= threshold]
        result = evaluate_predictions(frames, kept, classes)
        rows.append({"threshold": threshold, "f1": result["f1"], "precision": result["precision"], "recall": result["recall"],
                     "perClass": {name: result["perClass"][name] for name in classes}})
    best = max(rows, key=lambda row: (row["f1"], row["threshold"]))
    per_class = {}
    for name in classes:
        top = max(rows, key=lambda row: (row["perClass"][name]["f1"], row["threshold"]))
        entry = top["perClass"][name]
        per_class[name] = {"threshold": top["threshold"], "f1": entry["f1"], "precision": entry["precision"], "recall": entry["recall"], "groundTruth": entry["groundTruth"]}
    return {
        "bestThreshold": best["threshold"], "f1": best["f1"], "precision": best["precision"], "recall": best["recall"],
        "perClass": per_class, "curve": [{key: row[key] for key in ("threshold", "f1", "precision", "recall")} for row in rows],
    }


def sweep_validation_frames(project_root: Path, document: dict[str, Any], language: str) -> tuple[list[dict[str, Any]], Path | None]:
    """The validation images the model did not train on. With the Augmentation Studio these are
    the studio's split in dataset/valid: the project's own split can hold its training images."""
    if (document.get("augmentation") or {}).get("mode") not in {"mixed", "real-only"}:
        frames = [frame for frame in document.get("frames", []) if trains_on(frame)]
        splits, _ = split_frames(frames, language, document.get("videoRoles"))
        return [frame for frame in splits.get("valid", []) if frame.get("annotations")], None
    folder = project_root / "dataset" / "valid"
    dataset = load_json(folder / "_annotations.coco.json")
    names = {category["id"]: category["name"] for category in dataset["categories"]}
    frames = {image["id"]: {"id": str(image["id"]), "relativePath": f"dataset/valid/{image['file_name']}", "annotations": []} for image in dataset["images"]}
    for annotation in dataset["annotations"]:
        x, y, width, height = annotation["bbox"]
        frames[annotation["image_id"]]["annotations"].append({"category": names[annotation["category_id"]], "x": x, "y": y, "width": width, "height": height})
    return [frame for frame in frames.values() if frame["annotations"]], folder


def confidence_sweep(args: argparse.Namespace) -> None:
    project_root = Path(args.project).resolve()
    document = require_project(project_root, args.language)
    valid, frames_root = sweep_validation_frames(project_root, document, args.language)
    if yolo_training.is_variant(args.model):
        info_path = project_root / "runs" / args.model / "reco-yolo.json"
        info = load_json(info_path) if info_path.is_file() else {}
        onnx_path = project_root / "runs" / args.model / str(info.get("onnx", ""))
        if not valid or not info or not onnx_path.is_file():
            raise SystemExit(localized(args.language, "Keine Validierungsbilder oder kein Modell für den Vergleich.", "No validation images or no model to compare.", "No hay imágenes de validación ni modelo para comparar.", "Pas d’images de validation ni de modèle à comparer."))
        model = OnnxYoloModel(onnx_path, [str(item) for item in info["classNames"]], int(info.get("inputSize") or 640), args.language)
    checkpoint = None if yolo_training.is_variant(args.model) else preferred_run_checkpoint(project_root / "runs" / args.model)
    if not yolo_training.is_variant(args.model) and (not valid or checkpoint is None):
        raise SystemExit(localized(args.language, "Keine Validierungsbilder oder kein Modell für den Vergleich.", "No validation images or no model to compare.", "No hay imágenes de validación ni modelo para comparar.", "Pas d’images de validation ni de modèle à comparer."))
    classes = sorted({annotation["category"] for frame in valid for annotation in frame["annotations"]})
    if checkpoint is not None:
        verify_weights_pickle_safety(checkpoint, args.language, checkpoint.name)
        model = import_model_class(args.model, args.language)(pretrain_weights=str(checkpoint), device=detect_device(), **resolution_kwargs(checkpoint))
    label = localized(args.language, "Confidence prüfen", "Check confidence", "Comprobar la confianza", "Vérifier la confiance")
    predictions, seconds = run_benchmark_pass(model, valid, set(classes), str(document["sport"]), SWEEP_THRESHOLDS[0], 1, project_root, label, args.language, frames_root)
    swept = sweep_thresholds(valid, predictions, classes)
    # A visible line before the result, so the log shows that the check got this far.
    emit(localized(args.language, f"Beste Confidence: {swept['bestThreshold']:.2f} (F1 {swept['f1']:.3f})", f"Best confidence: {swept['bestThreshold']:.2f} (F1 {swept['f1']:.3f})",
                   f"Mejor confianza: {swept['bestThreshold']:.2f} (F1 {swept['f1']:.3f})", f"Meilleure confiance : {swept['bestThreshold']:.2f} (F1 {swept['f1']:.3f})"))
    print(json.dumps({
        "mAP50": evaluate_predictions(valid, predictions, classes)["mAP50"], "validationImages": len(valid),
        "imagesPerSecond": len(valid) / max(seconds, 1e-6), **swept,
    }, ensure_ascii=False), flush=True)


def recommended_model(results: list[dict[str, Any]]) -> str | None:
    """The best score on validation data; a smaller model wins when it is within one point of it,
    since it runs faster and the difference is within what a validation set can tell apart."""
    scored = [item for item in results if item.get("status") == "done" and item.get("mAP50") is not None]
    if not scored:
        return None
    best = max(item["mAP50"] for item in scored)
    close = [item for item in scored if item["mAP50"] >= best - 0.01]
    order = [*MODEL_CLASSES, *yolo_training.VARIANTS]
    return min(close, key=lambda item: order.index(item["model"]) if item["model"] in order else len(order))["model"]


def stop_process_tree(process: subprocess.Popen) -> None:
    """End a step and anything it started (on Windows a child can keep the output pipe open)."""
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True, timeout=60)
        else:
            process.kill()
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        pass


def run_batch_step(command: list[str], prefix: str, index: int, count: int, env: dict[str, str] | None = None,
                   idle_limit: float | None = None, result_grace: float = 60.0, language: str = "en") -> tuple[int, str | None, list[str]]:
    """One model in its own process, so running out of memory ends this step and not the night.

    The output is read on a thread, so the batch never waits on the pipe alone: a step that has
    printed its result but does not end, or one whose process ended while something it started
    still holds the pipe, no longer stops the whole batch. idle_limit ends a step that prints
    nothing for that many seconds (only for the confidence check, which is optional)."""
    # stderr comes along: the last line of a crash is what the report has to show.
    process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace", bufsize=1, env={**os.environ, **(env or {}), "PYTHONUNBUFFERED": "1"})
    lines: queue.Queue[str | None] = queue.Queue()

    def pump() -> None:
        try:
            for raw in process.stdout:
                lines.put(raw)
        except (OSError, ValueError):
            pass
        lines.put(None)

    threading.Thread(target=pump, daemon=True).start()
    last_json, tail = None, []
    last_output = time.monotonic()
    exited_at = result_at = None
    while True:
        try:
            line = lines.get(timeout=1.0)
        except queue.Empty:
            now = time.monotonic()
            if process.poll() is not None:
                exited_at = exited_at or now
                if now - exited_at > 10:
                    break  # the process is gone; something it started still holds the pipe
            elif last_json is not None and now - (result_at or now) > result_grace:
                emit(localized_step_stopped(prefix, language, finished=True))
                stop_process_tree(process)
                return 0, last_json, tail
            elif idle_limit is not None and now - last_output > idle_limit:
                emit(localized_step_stopped(prefix, language))
                stop_process_tree(process)
                return 124, None, [*tail, f"no output for {int(idle_limit)} s"]
            continue
        if line is None:
            break
        last_output = time.monotonic()
        line = line.rstrip("\n")
        match = re.match(r"^RECO_STAGE \d+ \d+ (.*)$", line)
        if match:
            stage(index, count, f"{prefix}: {match.group(1)}")
        elif line.startswith("{") and line.endswith("}"):
            last_json = line
            result_at = time.monotonic()
        elif line.startswith("RECO_PROGRESS "):
            print(line, file=sys.stderr, flush=True)
        else:
            emit(line)
            if line.strip():
                tail = [*tail, line][-40:]
    try:
        return process.wait(timeout=30), last_json, tail
    except subprocess.TimeoutExpired:
        stop_process_tree(process)
        return (0 if last_json is not None else 124), last_json, tail


def failure_cause(tail: list[str], code: int) -> str:
    """The line of a crash that names the cause. The last line is often only a link or a note, and
    pydantic puts the reason below "1 validation error for ..."."""
    for index in range(len(tail) - 1, -1, -1):
        if re.match(r"[A-Za-z_][\w.]*(?:Error|Exception|Failure)\b", tail[index]):
            detail = [tail[index].strip()]
            if "validation error" in tail[index]:
                detail += [line.strip() for line in tail[index + 1:] if "errors.pydantic.dev" not in line][:2]
            return " ".join(detail)[:400]
    return tail[-1].strip()[:400] if tail else f"exit code {code}"


def localized_step_stopped(prefix: str, language: str, finished: bool = False) -> str:
    """`finished`: the step had already printed its result, so stopping it loses nothing."""
    if finished:
        return prefix + ": " + localized(language, "Ergebnis gesichert. Der Schritt hat sich danach nicht von selbst beendet und wurde beendet; das ist kein Fehler.",
                                         "result saved. The step did not end by itself afterwards and was stopped; this is not an error.",
                                         "resultado guardado. El paso no terminó por sí solo después y se detuvo; no es un error.",
                                         "résultat enregistré. L’étape ne s’est pas terminée d’elle-même ensuite et a été arrêtée ; ce n’est pas une erreur.")
    return prefix + ": " + localized(language, "Der Schritt endete nicht von selbst und wurde beendet.", "the step did not end by itself and was stopped.",
                                     "el paso no terminó por sí solo y se detuvo.", "l’étape ne s’est pas terminée d’elle-même et a été arrêtée.")


# Same as local_worker.ROCM_TRAINING_ENV: the ROCm environment has no ONNX inference on the card.
ROCM_STEP_ENV = {"RECO_ONNX_INFERENCE": "off", "PYTHONUTF8": "1", "ROCM_SDK_TARGET_FAMILY": "custom"}


def train_batch(args: argparse.Namespace) -> None:
    project_root = Path(args.project).resolve()
    require_project(project_root, args.language)
    keep_awake()
    order = [*MODEL_CLASSES, *yolo_training.VARIANTS]
    wanted = [item for item in str(args.models).split(",") if item in order]
    # Smallest first: if the night ends early, the quick models are finished.
    models = sorted(dict.fromkeys(wanted), key=order.index)
    if not models:
        raise SystemExit(localized(args.language, "Kein Modell ausgewählt.", "No model selected.", "Ningún modelo seleccionado.", "Aucun modèle sélectionné."))
    report_path = project_root / "batch-training" / "latest.json"
    results: list[dict[str, Any]] = [{"model": name, "status": "waiting"} for name in models]
    report = {"startedAt": datetime.now(timezone.utc).isoformat(), "finishedAt": None, "autoEpochs": bool(args.auto_epochs), "patience": args.patience, "epochs": args.epochs, "freshStart": bool(args.fresh_start), "models": results, "recommended": None}
    atomic_json(report_path, report)
    worker = str(Path(__file__).resolve())
    for number, entry in enumerate(results, start=1):
        name = entry["model"]
        title = yolo_training.VARIANTS[name]["title"] if yolo_training.is_variant(name) else name.capitalize()
        if shutil.disk_usage(project_root).free < BATCH_MIN_FREE_BYTES:
            entry.update(status="skipped", error=localized(args.language, "Zu wenig Speicherplatz (unter 5 GB frei).", "Not enough disk space (under 5 GB free).", "Espacio insuficiente (menos de 5 GB libres).", "Espace disque insuffisant (moins de 5 Go libres)."))
            atomic_json(report_path, report)
            continue
        started = time.time()
        entry["status"] = "running"
        atomic_json(report_path, report)
        # Shown right away, so a step that hangs before its first message is still visible.
        stage(number, len(results), f"{title}: " + localized(args.language, "wird gestartet …", "starting …", "iniciando …", "démarrage …"))
        print("RECO_PROGRESS 0 1", file=sys.stderr, flush=True)
        # A batch with YOLO runs in the normal environment; RF-DETR can still train on the AMD card.
        rocm = bool(getattr(args, "rfdetr_python", None)) and not yolo_training.is_variant(name)
        command = [args.rfdetr_python if rocm else sys.executable, worker, "train", "--project", str(project_root), "--model", name, "--language", args.language]
        command += ["--auto-epochs", "--patience", str(args.patience)] if args.auto_epochs else ["--epochs", str(args.epochs)]
        if args.fresh_start:
            command.append("--fresh-start")
        if args.anonymize_fraction:
            command += ["--anonymize-fraction", f"{float(args.anonymize_fraction):.2f}"]
        if yolo_training.is_variant(name):
            command += ["--image-size", str(int(getattr(args, "image_size", 640) or 640))]
        elif getattr(args, "resolution", 0):
            command += ["--resolution", str(int(args.resolution))]
        if rocm:
            emit(localized(args.language, f"{title}: Training auf der AMD-Karte (ROCm).", f"{title}: training on the AMD card (ROCm).", f"{title}: entrenamiento en la tarjeta AMD (ROCm).", f"{title} : entraînement sur la carte AMD (ROCm)."))
        code, _, tail = run_batch_step(command, title, number, len(results), ROCM_STEP_ENV if rocm else None, language=args.language)
        entry["minutes"] = round((time.time() - started) / 60.0, 1)
        if code != 0:
            entry.update(status="failed", error=failure_cause(tail, code))
            emit(localized(args.language, f"{title} fehlgeschlagen, weiter mit dem nächsten Modell.", f"{title} failed, continuing with the next model.", f"{title} falló, se continúa con el siguiente modelo.", f"{title} a échoué, passage au modèle suivant."))
            atomic_json(report_path, report)
            continue
        training = load_json(project_file(project_root)).get("lastTraining") or {}
        validation = training.get("validationMetrics") or {}
        # Without a sweep the training's own evaluation still allows a comparison.
        entry.update(status="done", epochs=training.get("epochsCompleted"), device=training.get("device"), testMetrics=training.get("testMetrics") or {}, splits=training.get("splits"), mAP50=validation.get("val/mAP_50"))
        if args.sweep:
            # Optional: if it hangs (seen on an AMD card on Windows), the batch moves on.
            code, line, tail = run_batch_step([sys.executable, worker, "confidence-sweep", "--project", str(project_root), "--model", name, "--language", args.language], title, number, len(results), idle_limit=SWEEP_IDLE_LIMIT, language=args.language)
            if code == 0 and line:
                entry.update(json.loads(line))
            else:
                entry["sweepError"] = failure_cause(tail, code)
        report["recommended"] = recommended_model(results)
        atomic_json(report_path, report)
    report["finishedAt"] = datetime.now(timezone.utc).isoformat()
    report["recommended"] = recommended_model(results)
    atomic_json(report_path, report)
    if not any(item["status"] == "done" for item in results):
        raise SystemExit(localized(args.language, "Kein Modell des Batch-Trainings wurde fertig: ", "No model of the batch training finished: ", "Ningún modelo del entrenamiento por lotes terminó: ", "Aucun modèle de l’entraînement par lots n’a abouti : ") + str(results[0].get("error", "")))
    print(json.dumps({"recommended": report["recommended"], "done": sum(item["status"] == "done" for item in results), "total": len(results)}), flush=True)


def kept_run_checkpoint(run_dir: Path, since: float) -> Path | None:
    """The best checkpoint a run wrote after `since`. RF-DETR does not always refresh both
    files: an old checkpoint_best_total.pth from an earlier run can sit next to a new
    checkpoint_best_ema.pth, so each name is judged by its own time."""
    for name in ("checkpoint_best_total.pth", "checkpoint_best_ema.pth"):
        candidate = run_dir / name
        if candidate.is_file() and candidate.stat().st_mtime >= since:
            return candidate
    return None


def keep_best(args: argparse.Namespace) -> None:
    """After a cancelled training: file the best checkpoint of the run so far, as a finished
    training would (evaluate on validation and test, lastTraining, model library, activate when
    better). Only a checkpoint written by this run (newer than --since) is taken."""
    project_root = Path(args.project).resolve()
    document = require_project(project_root, args.language)
    name = str(args.model)
    title = yolo_training.VARIANTS[name]["title"] if yolo_training.is_variant(name) else name.capitalize()
    if yolo_training.is_variant(name):
        raise SystemExit(localized(
            args.language,
            f"{title}: Bei YOLO-Modellen lässt sich der Zwischenstand eines abgebrochenen Trainings noch nicht übernehmen.",
            f"{title}: for YOLO models the state of a cancelled training cannot be kept yet.",
            f"{title}: en los modelos YOLO aún no se puede conservar el estado de un entrenamiento cancelado.",
            f"{title} : pour les modèles YOLO, l’état d’un entraînement annulé ne peut pas encore être conservé.",
        ))
    run_dir = project_root / "runs" / name
    checkpoint = kept_run_checkpoint(run_dir, float(args.since or 0))
    if checkpoint is None:
        raise SystemExit(localized(
            args.language,
            f"{title}: Dieses Training hat noch kein bestes Modell gespeichert (das geschieht nach der ersten Epoche). Es gibt nichts zu übernehmen.",
            f"{title}: this training has not saved a best model yet (that happens after the first epoch). There is nothing to keep.",
            f"{title}: este entrenamiento aún no ha guardado un mejor modelo (eso ocurre tras la primera época). No hay nada que conservar.",
            f"{title} : cet entraînement n’a pas encore enregistré de meilleur modèle (cela se fait après la première époque). Il n’y a rien à conserver.",
        ))
    dataset_root = project_root / "dataset"
    if not (dataset_root / "valid" / "_annotations.coco.json").is_file():
        raise SystemExit(localized(args.language, "Der Trainingsdatensatz fehlt; das Modell kann nicht bewertet werden.", "The training dataset is missing; the model cannot be evaluated.", "Falta el conjunto de entrenamiento; el modelo no se puede evaluar.", "Le jeu d’entraînement manque ; le modèle ne peut pas être évalué."))
    stage(1, 2, localized(args.language, f"{title}: bestes Modell bewerten", f"{title}: evaluate the best model", f"{title}: evaluar el mejor modelo", f"{title} : évaluer le meilleur modèle"))
    model_class = import_model_class(name, args.language)
    device = detect_device()
    try:
        model = model_class(pretrain_weights=str(checkpoint), device=device, **resolution_kwargs(checkpoint))
    except Exception as error:
        raise SystemExit(localized(
            args.language,
            f"{title}: Der beste Checkpoint ließ sich nicht laden ({error}). Vermutlich wurde er beim Abbruch gerade geschrieben.",
            f"{title}: the best checkpoint could not be loaded ({error}). It was probably being written at the moment of the cancel.",
            f"{title}: no se pudo cargar el mejor checkpoint ({error}). Probablemente se estaba escribiendo al cancelar.",
            f"{title} : le meilleur checkpoint n’a pas pu être chargé ({error}). Il était probablement en cours d’écriture lors de l’annulation.",
        )) from error
    emit(localized(args.language, "Bewerte das Modell auf dem Validierungssatz …", "Evaluating the model on the validation split …", "Evaluando el modelo en el conjunto de validación …", "Évaluation du modèle sur le jeu de validation …"))
    validation_metrics = numeric_metrics(model.evaluate(dataset_dir=str(dataset_root), split="val"))
    test_metrics: dict[str, float] = {}
    if list((dataset_root / "test").glob("*.jpg")):
        emit(localized(args.language, "Bewerte das Modell auf dem Testsatz …", "Evaluating the model on the test split …", "Evaluando el modelo en el conjunto de prueba …", "Évaluation du modèle sur le jeu de test …"))
        raw = numeric_metrics(model.evaluate(dataset_dir=str(dataset_root), split="test"))
        test_metrics = {"test/" + key.split("/", 1)[-1]: value for key, value in raw.items()}

    stage(2, 2, localized(args.language, f"{title}: ins Archiv übernehmen", f"{title}: add to the library", f"{title}: añadir a la biblioteca", f"{title} : ajouter à la bibliothèque"))
    epochs_done = None
    try:
        with (run_dir / "metrics.csv").open(newline="", encoding="utf-8") as handle:
            epochs = [int(float(row["epoch"])) for row in csv.DictReader(handle) if row.get("val/ema_mAP_50_95") or row.get("val/mAP_50_95")]
        epochs_done = max(epochs) + 1 if epochs else None
    except (OSError, ValueError, KeyError, csv.Error):
        pass
    import training_tiles
    frames = [frame for frame in document.get("frames", []) if trains_on(frame)]
    splits, _ = split_frames(frames, args.language, document.get("videoRoles"))
    annotations = [annotation for frame in frames for annotation in frame.get("annotations", [])]
    result = {
        "completedAt": datetime.now(timezone.utc).isoformat(),
        "model": name,
        "device": device,
        "epochsRequested": None,
        "epochsCompleted": epochs_done,
        "autoEpochs": None,
        "cancelled": True,
        "tiled": any((dataset_root / "train").glob(f"{training_tiles.PREFIX}*.jpg")),
        "frameCount": len(frames),
        "annotatedFrames": sum(bool(frame.get("annotations")) for frame in frames),
        "annotationCount": len(annotations),
        "classes": sorted({annotation.get("category") for annotation in annotations}),
        "splits": {key: len(items) for key, items in splits.items()},
        "independentTest": len({frame.get("videoID") for frame in frames if not is_imported_frame(frame)}) >= 3,
        "checkpoint": checkpoint.name,
        "continuedFrom": None,
        "resumeMode": None,
        "resolution": stored_resolution(checkpoint) or DEFAULT_RESOLUTIONS.get(name),
        "performanceProfile": training_profile(name, device),
        "validationMetrics": validation_metrics,
        "testMetrics": test_metrics,
    }
    document = require_project(project_root, args.language)
    document["lastTraining"] = result
    document["trainingHistory"] = [*document.get("trainingHistory", []), result][-12:]
    document["updatedAt"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    atomic_json(project_file(project_root), document)
    manifest_path, manifest, _ = archive_local_checkpoint(project_root, document, name, checkpoint, result, "local-training")
    promote_if_better(project_root, manifest_path, manifest, args.language)

    # A cancelled batch: this model counts as done, the ones that never started as skipped.
    report_path = project_root / "batch-training" / "latest.json"
    if report_path.is_file():
        try:
            report = load_json(report_path)
            # The batch can mark the stopped step as failed a moment before it is stopped itself.
            if report.get("finishedAt") is None and any(item.get("model") == name and item.get("status") in {"running", "failed"} for item in report.get("models", [])):
                for item in report["models"]:
                    if item.get("model") == name and item.get("status") in {"running", "failed"}:
                        item.update(status="done", epochs=epochs_done, device=device, testMetrics=test_metrics, splits=result["splits"], mAP50=validation_metrics.get("val/mAP_50", validation_metrics.get("mAP_50")), cancelled=True)
                    elif item.get("status") in {"waiting", "running"}:
                        item.update(status="skipped", error=localized(args.language, "Batch-Training abgebrochen.", "Batch training cancelled.", "Entrenamiento por lotes cancelado.", "Entraînement par lots annulé."))
                report["finishedAt"] = datetime.now(timezone.utc).isoformat()
                report["recommended"] = recommended_model(report["models"])
                atomic_json(report_path, report)
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    emit(localized(
        args.language,
        f"Bester Stand von {title} übernommen: {manifest['displayName']}" + (f" (nach {epochs_done} Epochen)." if epochs_done else "."),
        f"Best state of {title} kept: {manifest['displayName']}" + (f" (after {epochs_done} epochs)." if epochs_done else "."),
        f"Mejor estado de {title} conservado: {manifest['displayName']}" + (f" (tras {epochs_done} épocas)." if epochs_done else "."),
        f"Meilleur état de {title} conservé : {manifest['displayName']}" + (f" (après {epochs_done} époques)." if epochs_done else "."),
    ))
    print(json.dumps({"kept": manifest["displayName"], "model": name, "epochs": epochs_done}), flush=True)


def combine_models(args: argparse.Namespace) -> None:
    """Build a combined ("baked") model from already-installed library models,
    each contributing only the categories it was assigned - e.g. one model's
    referee detection plus another's ball detection, as one deliverable.

    This is an ensemble at inference time (labeling_detectors()/benchmark() run each
    member for its own categories and merge predictions), not real weight
    merging - RF-DETR's joint classification head makes true weight merging
    infeasible. Installs directly into this project's model library, like any
    other model, since every source model is already local: there's no reason
    to force a package/export + re-import round trip for the common case of
    "use the better combination right here". Exporting a combined model as a
    shareable .recomodel isn't built yet (package_model() still only knows
    how to package a single fresh checkpoint) - install_model_package() and
    validate_model_package_file() already accept a multi-weights ensemble
    manifest so that export can be added later without another schema change.
    """
    project_root = Path(args.project).resolve()
    document = require_project(project_root, args.language)
    sport = str(document["sport"])
    assignments: list[tuple[str, list[str]]] = []
    for raw in args.member:
        package_id, _, category_list = str(raw).partition(":")
        categories = [category.strip() for category in category_list.split(",") if category.strip()]
        if not package_id or not categories:
            raise SystemExit(localized(args.language, f"Ungültige Modellzuordnung: {raw}", f"Invalid model assignment: {raw}"))
        assignments.append((package_id, categories))
    if len(assignments) < 2:
        raise SystemExit(localized(
            args.language,
            "Mindestens zwei Modelle mit je mindestens einer Kategorie werden für ein kombiniertes Modell benötigt.",
            "A combined model needs at least two models, each with at least one category.",
        ))
    seen_categories: set[str] = set()
    for _, categories in assignments:
        duplicate = seen_categories.intersection(categories)
        if duplicate:
            raise SystemExit(localized(
                args.language,
                f"Kategorie(n) mehrfach zugeordnet: {', '.join(sorted(duplicate))}",
                f"Categories assigned more than once: {', '.join(sorted(duplicate))}",
            ))
        seen_categories.update(categories)

    manifests_by_id = {str(manifest.get("packageID")): (path, manifest) for path, manifest in library_manifests(project_root)}
    members: list[dict[str, Any]] = []
    model_sizes: set[str] = set()
    for package_id, categories in assignments:
        found = manifests_by_id.get(package_id)
        if found is None:
            raise SystemExit(localized(args.language, f"Modell nicht in der Bibliothek gefunden: {package_id}", f"Model not found in the library: {package_id}"))
        source_path, source_manifest = found
        if source_manifest.get("ensemble"):
            raise SystemExit(localized(args.language, "Ein kombiniertes Modell kann nicht selbst wieder kombiniert werden.", "A combined model cannot itself be combined again."))
        if is_onnx_manifest(source_manifest):
            raise SystemExit(localized(args.language, f"Importierte ONNX-Modelle können nicht kombiniert werden: {package_id}", f"Imported ONNX models cannot be combined: {package_id}"))
        if source_manifest.get("sport") != sport:
            raise SystemExit(localized(args.language, f"Modell {package_id} gehört zu einer anderen Sportart.", f"Model {package_id} belongs to a different sport."))
        unsupported = set(categories) - {str(item) for item in source_manifest.get("classes", [])}
        if unsupported:
            raise SystemExit(localized(
                args.language,
                f"Modell {package_id} kennt folgende Kategorien nicht: {', '.join(sorted(unsupported))}",
                f"Model {package_id} does not know these categories: {', '.join(sorted(unsupported))}",
            ))
        model_size = str(source_manifest.get("modelSize"))
        model_sizes.add(model_size)
        weight_name = Path(str(source_manifest.get("weights", {}).get("file", ""))).name
        weight_path = source_path.parent / "weights" / weight_name
        if not weight_name or not weight_path.is_file():
            raise SystemExit(localized(args.language, f"Gewichtsdatei für {package_id} fehlt.", f"Weights file for {package_id} is missing."))
        members.append({
            "packageID": package_id,
            "modelSize": model_size,
            "categories": sorted(categories),
            "sourceWeightPath": weight_path,
            "resolution": stored_resolution(weight_path, source_manifest),
        })
    if len(model_sizes) > 1:
        raise SystemExit(localized(
            args.language,
            f"Alle Modelle müssen dieselbe Modellgröße verwenden (gefunden: {', '.join(sorted(model_sizes))}).",
            f"All models must use the same model size (found: {', '.join(sorted(model_sizes))}).",
        ))
    combined_model_size = next(iter(model_sizes))

    created = datetime.now(timezone.utc)
    package_name = str(getattr(args, "name", "") or "").strip()
    if len(package_name) > 80:
        raise SystemExit(localized(
            args.language,
            "Der Paketname darf höchstens 80 Zeichen lang sein.",
            "The package name must not exceed 80 characters.",
        ))
    if not package_name:
        package_name = f"{sport.replace('_', ' ').title()} · {combined_model_size.capitalize()} · {localized(args.language, 'Kombiniert', 'Combined')}"
    package_id = f"reco-ensemble-{sport}-{combined_model_size}-{created.strftime('%Y%m%d-%H%M%S')}"
    combined_classes = sorted({category for _, categories in assignments for category in categories})

    library_root = project_root / "models" / "library"
    final = library_root / package_id
    staging = project_root / "models" / f".combine-{uuid.uuid4().hex}"
    try:
        (staging / "weights").mkdir(parents=True, exist_ok=False)
        manifest_members = []
        for member in members:
            destination_name = f"{package_file_slug(member['packageID'])}{member['sourceWeightPath'].suffix}"
            destination = staging / "weights" / destination_name
            shutil.copyfile(member["sourceWeightPath"], destination)
            verify_weights_pickle_safety(destination, args.language, member["packageID"])
            manifest_members.append({
                "packageID": member["packageID"],
                "modelSize": member["modelSize"],
                "categories": member["categories"],
                "weightsFile": f"weights/{destination_name}",
                "sha256": sha256_file(destination),
                **({"resolution": member["resolution"]} if member["resolution"] else {}),
            })
        manifest = {
            "schemaVersion": 2,
            "packageID": package_id,
            "displayName": package_name,
            "createdAt": created.isoformat(),
            "sport": sport,
            "modelSize": combined_model_size,
            "classes": combined_classes,
            "description": localized(
                args.language,
                f"Kombiniertes Modell aus {len(members)} Modellen, je eigene Kategorien: " + ", ".join(f"{m['packageID']} ({', '.join(m['categories'])})" for m in members),
                f"Combined model from {len(members)} models, each contributing its own categories: " + ", ".join(f"{m['packageID']} ({', '.join(m['categories'])})" for m in members),
            ),
            "ensemble": {"members": manifest_members},
            "privacy": "This package contains model weights and aggregate metadata only. It contains no videos, frames, source paths, or video file names.",
            "license": "Apache-2.0 RF-DETR base; the publisher must confirm rights to redistribute fine-tuned weights.",
        }
        atomic_json(staging / "manifest.json", manifest)
        library_root.mkdir(parents=True, exist_ok=True)
        staging.replace(final)
    finally:
        if staging.exists():
            shutil.rmtree(staging)

    active = activate_library_model(project_root, final / "manifest.json", manifest)
    emit(localized(
        args.language,
        f"Kombiniertes Modell erstellt und aktiviert: {package_name}",
        f"Combined model created and activated: {package_name}",
    ))
    print(json.dumps({"installed": True, "active": active, "manifest": manifest}, ensure_ascii=False))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


# --- Model registry: every model Reco Trainer downloads, with source, license and checksum ---

REGISTRY_PATH = Path(os.environ.get("RECO_MODEL_REGISTRY") or Path(__file__).resolve().with_name("model_registry.json"))


def load_registry() -> dict[str, Any]:
    return json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))


def registry_model(model_id: str, language: str = "de") -> dict[str, Any]:
    for entry in load_registry()["models"]:
        if entry["id"] == model_id:
            return entry
    raise SystemExit(localized(language, f"Unbekanntes Modell: {model_id}", f"Unknown model: {model_id}"))


def registry_model_path(project_root: Path, model_id: str, language: str = "de") -> Path:
    entry = registry_model(model_id, language)
    if entry.get("installInto"):
        return registry_model_path(project_root, str(entry["installInto"]), language)
    if entry.get("shared"):
        import vlm
        shared = vlm.shared_models_dir()
        return (shared if shared is not None else project_root / ".runtime" / "models") / model_id
    if entry.get("huggingFace"):
        return project_root / ".runtime" / "models" / "hf" / model_id
    if not entry.get("file"):
        raise SystemExit(localized(language, f"{model_id} wird nicht einzeln heruntergeladen.", f"{model_id} is not downloaded on its own."))
    return project_root / ".runtime" / "models" / Path(entry["file"]).name


def download_registry_model(project_root: Path, model_id: str, language: str = "de") -> Path:
    """Download one registry model into .runtime/models/ and check its SHA-256.

    The file is written as <name>.part and only renamed once the checksum matches, so a
    cancel (SIGTERM -> SystemExit) or a broken download never leaves a usable-looking file.
    """
    entry = registry_model(model_id, language)
    target = registry_model_path(project_root, model_id, language)
    if entry.get("huggingFace"):
        return download_hugging_face_model(entry, target, language)
    if entry.get("files"):
        return download_model_files(entry, target, language)
    if entry.get("archive"):
        return download_archive(entry, target, language)
    if target.is_file() and sha256_file(target) == entry["sha256"]:
        return target
    fetch_verified(entry, entry["url"], entry["sha256"], int(entry.get("bytes") or 0), target, language)
    return target


def tls_contexts() -> list[ssl.SSLContext]:
    """Verified TLS contexts, tried in order. Python's own store misses roots that antivirus or proxies re-sign with."""
    contexts: list[ssl.SSLContext] = [ssl.create_default_context()]
    if sys.platform == "win32":
        try:
            windows = ssl.create_default_context()
            for store in ("ROOT", "CA"):
                for cert, encoding, _trust in ssl.enum_certificates(store):
                    if encoding == "x509_asn":
                        try:
                            windows.load_verify_locations(cadata=ssl.DER_cert_to_PEM_cert(cert))
                        except ssl.SSLError:
                            continue
            contexts.append(windows)
        except Exception:
            pass
    try:
        import certifi  # type: ignore[import-not-found]
        contexts.append(ssl.create_default_context(cafile=certifi.where()))
    except Exception:
        pass
    return contexts


def open_verified_url(request: urllib.request.Request, timeout: int = 60):
    """urlopen that keeps certificate checks on, but retries with the system and certifi stores."""
    failure: Exception | None = None
    for context in tls_contexts():
        try:
            return urllib.request.urlopen(request, timeout=timeout, context=context)
        except urllib.error.URLError as error:
            if not isinstance(error.reason, ssl.SSLCertVerificationError):
                raise
            failure = error
    assert failure is not None
    raise failure


def fetch_verified(entry: dict[str, Any], url: str, sha256: str, size: int, target: Path, language: str, progress_base: int = 0, progress_total: int = 0) -> None:
    """Download url to target via <target>.part and keep it only when the SHA-256 matches."""
    if not str(url).startswith("https://"):
        raise SystemExit(localized(language, f"Für {entry['id']} ist keine sichere Download-Adresse hinterlegt.", f"No secure download address is registered for {entry['id']}."))
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    digest = hashlib.sha256()
    try:
        request = urllib.request.Request(url, headers={"User-Agent": "RecoTrainer"})
        with open_verified_url(request) as response, partial.open("wb") as sink:
            total = progress_total or int(response.headers.get("Content-Length") or size or 0)
            done = progress_base
            while chunk := response.read(1024 * 1024):
                sink.write(chunk)
                digest.update(chunk)
                done += len(chunk)
                if total:
                    print(f"RECO_PROGRESS {min(done, total)} {total}", file=sys.stderr, flush=True)
        if digest.hexdigest() != sha256:
            raise SystemExit(localized(
                language,
                f"Die Prüfsumme von {entry['name']} stimmt nicht. Die Datei wurde verworfen.",
                f"The checksum of {entry['name']} does not match. The file was discarded.",
            ))
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def completion_marker(folder: Path, model_id: str) -> Path:
    return folder / f".reco-complete-{model_id}"


def download_model_files(entry: dict[str, Any], target: Path, language: str) -> Path:
    """Several files (a GGUF model and its vision projector) into one folder, each checked."""
    marker = completion_marker(target, entry["id"])
    if marker.is_file():
        return target
    total = sum(int(item["bytes"]) for item in entry["files"])
    done = 0
    for item in entry["files"]:
        destination = target / item["name"]
        if not (destination.is_file() and destination.stat().st_size == int(item["bytes"]) and sha256_file(destination) == item["sha256"]):
            fetch_verified(entry, item["url"], item["sha256"], int(item["bytes"]), destination, language, done, total)
        done += int(item["bytes"])
    marker.write_text(json.dumps({"id": entry["id"], "files": [item["sha256"] for item in entry["files"]]}) + "\n", encoding="utf-8")
    return target


def safe_extract(archive_path: Path, kind: str, destination: Path) -> None:
    """Unpack a runtime archive; entries that would land outside the folder, links and devices are refused."""
    import tarfile
    destination.mkdir(parents=True, exist_ok=True)
    root = destination.resolve()
    if kind == "zip":
        with zipfile.ZipFile(archive_path) as archive:
            for info in archive.infolist():
                target = (destination / info.filename).resolve()
                if root != target and root not in target.parents:
                    raise SystemExit(f"unsafe path in archive: {info.filename}")
                if (info.external_attr >> 16) and stat.S_ISLNK(info.external_attr >> 16):
                    raise SystemExit(f"link in archive: {info.filename}")
            archive.extractall(destination)
        return
    with tarfile.open(archive_path, "r:gz") as archive:
        members = []
        for member in archive.getmembers():
            target = (destination / member.name).resolve()
            if root != target and root not in target.parents:
                raise SystemExit(f"unsafe path in archive: {member.name}")
            if member.issym() or member.islnk():
                link = (target.parent / member.linkname).resolve()
                if root not in link.parents:
                    raise SystemExit(f"link leaving the archive: {member.name}")
            elif not (member.isfile() or member.isdir()):
                raise SystemExit(f"unsupported entry in archive: {member.name}")
            members.append(member)
        try:
            archive.extractall(destination, members=members, filter="data")
        except TypeError:  # Python without extraction filters; the checks above already ran
            archive.extractall(destination, members=members)


def download_archive(entry: dict[str, Any], target: Path, language: str) -> Path:
    """A runtime archive (llama-server build or its CUDA runtime), checked, unpacked into target."""
    marker = completion_marker(target, entry["id"])
    if marker.is_file():
        try:
            installed = marker.read_text(encoding="utf-8").strip()
        except OSError:
            installed = ""
        if installed == entry["sha256"]:
            return target
        # An older build (the registry moved on to a newer llama.cpp): replace it. A runtime that
        # is unpacked into another build's folder (installInto) is only unpacked again on top.
        marker.unlink(missing_ok=True)
        if not entry.get("installInto"):
            shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True, exist_ok=True)
    archive_path = target / f".{entry['id']}.{entry['archive']}"
    try:
        fetch_verified(entry, entry["url"], entry["sha256"], int(entry.get("bytes") or 0), archive_path, language)
        safe_extract(archive_path, entry["archive"], target)
        if os.name != "nt":
            for path in target.rglob("llama-*"):
                if path.is_file():
                    path.chmod(path.stat().st_mode | 0o111)
        marker.write_text(entry["sha256"] + "\n", encoding="utf-8")
    finally:
        archive_path.unlink(missing_ok=True)
    return target


def download_hugging_face_model(entry: dict[str, Any], target: Path, language: str) -> Path:
    """Download a Hugging Face model pinned to one commit (the registry's revision) into
    .runtime/models/hf/<id>/. huggingface_hub checks every file it fetches; the folder is
    built as <id>.partial and only renamed once complete, so a cancel leaves nothing usable-looking."""
    spec = entry["huggingFace"]
    marker = target / ".reco-complete"
    if marker.is_file() and marker.read_text(encoding="utf-8").strip() == spec["revision"]:
        return target
    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise SystemExit(localized(language, "Für dieses Modell zuerst „ML einrichten“ ausführen.", "Run “Set up ML” first for this model.")) from error
    import threading
    partial = target.with_name(target.name + ".partial")
    finished = threading.Event()
    expected = int(entry.get("bytes") or 0)

    def report_progress() -> None:
        while not finished.wait(1.0):
            if expected and partial.is_dir():
                done = sum(path.stat().st_size for path in partial.rglob("*") if path.is_file())
                print(f"RECO_PROGRESS {min(done, expected)} {expected}", file=sys.stderr, flush=True)

    watcher = threading.Thread(target=report_progress, daemon=True)
    watcher.start()
    try:
        if partial.exists():
            shutil.rmtree(partial)
        snapshot_download(spec["repo"], revision=spec["revision"], local_dir=str(partial), allow_patterns=spec.get("files"))
        (partial / ".reco-complete").write_text(spec["revision"] + "\n", encoding="utf-8")
        if target.exists():
            shutil.rmtree(target)
        partial.replace(target)
        return target
    finally:
        finished.set()
        if partial.exists():
            shutil.rmtree(partial, ignore_errors=True)


def download_models(args: argparse.Namespace) -> None:
    ids = [item for item in str(args.ids).split(",") if item]
    paths = {}
    for index, model_id in enumerate(ids, start=1):
        entry = registry_model(model_id, args.language)
        stage(index, len(ids), f"{entry['name']} ({entry['license']})")
        paths[model_id] = str(download_registry_model(Path(args.project).resolve(), model_id, args.language))
        emit(localized(args.language, f"{entry['name']} geladen und geprüft.", f"{entry['name']} downloaded and verified."))
    print(json.dumps({"downloaded": paths}, ensure_ascii=False))


def verify_weights_pickle_safety(weights_path: Path, language: str, label: str) -> None:
    """Reject a weights file whose pickle stream references anything beyond
    plain tensors and basic containers - the actual protection against a
    maliciously crafted .pth/.ckpt executing arbitrary code on load, which a
    checksum alone cannot catch (a bad actor controls both the file and its
    own checksum, so a matching checksum only proves the file wasn't corrupted
    in transit, not that it's safe).

    torch.load(..., weights_only=True) enforces PyTorch's own allowlist of
    safe global references during unpickling and raises for anything outside
    it (custom classes with a __reduce__/__setstate__ payload, arbitrary
    callables, etc.) - this is the standard, PyTorch-maintained mitigation for
    untrusted checkpoints, not a bespoke scanner.

    Silently skipped (checksum verification alone still applies) when torch
    is not importable in the current interpreter - this can run from a system
    Python that has no ML packages installed yet (e.g. importing a model
    package before "Set up ML" has ever run). Callers should prefer the
    project's ML venv when one exists so this actually executes; see
    ml_action()'s venv-preferring dispatch for install-package/package/
    combine-models.
    """
    try:
        import torch
    except ImportError:
        emit(localized(
            language,
            f"Hinweis: Code-Sicherheitsprüfung für {label} übersprungen (ML-Umgebung noch nicht eingerichtet). Die Prüfsumme wurde trotzdem verifiziert.",
            f"Note: code-safety check skipped for {label} (ML environment not set up yet). The checksum was still verified.",
            f"Nota: la comprobación de seguridad del código para {label} se omitió (el entorno de ML aún no está configurado). La suma de verificación sí se comprobó.",
            f"Remarque : la vérification de sécurité du code pour {label} a été ignorée (l’environnement ML n’est pas encore configuré). La somme de contrôle a tout de même été vérifiée.",
        ))
        return
    try:
        torch.load(str(weights_path), map_location="cpu", weights_only=True)
    except Exception as error:
        raise SystemExit(localized(
            language,
            f"Gewichtsdatei enthält nicht zulässigen Code und wurde abgelehnt: {label}",
            f"Weights file contains disallowed code and was rejected: {label}",
            f"El archivo de pesos contiene código no permitido y fue rechazado: {label}",
            f"Le fichier de poids contient du code non autorisé et a été rejeté : {label}",
        )) from error


def verify_zip_weight_entry(archive: "zipfile.ZipFile", weight_name: str, expected_digest: str, language: str, label: str) -> None:
    """Checksum-verify one weight entry from an opened .recomodel zip AND scan
    its pickle content for anything beyond safe tensor data (see
    verify_weights_pickle_safety), in a single read pass. Used by
    validate_model_package_file() for both plain and ensemble packages.
    """
    checksum = hashlib.sha256()
    scratch_fd, scratch_name = tempfile.mkstemp(prefix="reco-weights-scan-")
    scratch_path = Path(scratch_name)
    try:
        with os.fdopen(scratch_fd, "wb") as scratch, archive.open(weight_name) as weights:
            for chunk in iter(lambda: weights.read(1024 * 1024), b""):
                checksum.update(chunk)
                scratch.write(chunk)
        if checksum.hexdigest() != expected_digest:
            message_label = f": {label}" if label else "."
            raise SystemExit(localized(
                language,
                f"Prüfsumme stimmt nicht{message_label}",
                f"Checksum does not match{message_label}",
                f"La suma de verificación no coincide{message_label}",
                f"La somme de contrôle ne correspond pas{message_label}",
            ))
        if not weight_name.lower().endswith(".onnx"):
            verify_weights_pickle_safety(scratch_path, language, label or weight_name)
    finally:
        scratch_path.unlink(missing_ok=True)


def package_file_slug(name: str) -> str:
    """Create a portable file-name component without exposing local paths."""
    slug = re.sub(r"[^A-Za-z0-9._-]+", "-", name.strip()).strip("-._")
    return slug[:60] or "reco-model"


def write_clean_checkpoint(checkpoint: Path, output: Path) -> None:
    import torch
    import model_hub
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model_hub.write_minimal_checkpoint(payload["model"], list(payload["args"]["class_names"]), output)


def package_model(args: argparse.Namespace) -> None:
    """Create a shareable weights package that contains no media or file names."""
    project_root = Path(args.project).resolve()
    document = require_project(project_root, args.language)
    checkpoint = newest_checkpoint(project_root, args.model)
    if checkpoint is None:
        raise SystemExit(localized(
            args.language,
            "Kein trainiertes Modell gefunden. Zuerst lokal trainieren.",
            "No trained model was found. Train locally first.",
        ))
    verify_weights_pickle_safety(checkpoint, args.language, checkpoint.name)
    reviewed_frames = [frame for frame in document.get("frames", []) if frame.get("reviewStatus") != "candidate"]
    annotations = [annotation for frame in reviewed_frames for annotation in frame.get("annotations", [])]
    created = datetime.now(timezone.utc)
    package_name = str(getattr(args, "name", "") or "").strip()
    if len(package_name) > 80:
        raise SystemExit(localized(
            args.language,
            "Der Paketname darf höchstens 80 Zeichen lang sein.",
            "The package name must not exceed 80 characters.",
            "El nombre del paquete no puede superar los 80 caracteres.",
            "Le nom du paquet ne doit pas dépasser 80 caractères.",
        ))
    if not package_name:
        package_name = f"{str(document['sport']).replace('_', ' ').title()} · {args.model.capitalize()}"
    package_id = f"reco-{document['sport']}-{args.model}-{created.strftime('%Y%m%d-%H%M%S')}"
    output_dir = project_root / "exports" / "share"
    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / f"{package_file_slug(package_name)}-{created.strftime('%Y%m%d-%H%M%S')}.recomodel"
    try:
        rfdetr_version = importlib.metadata.version("rfdetr")
    except importlib.metadata.PackageNotFoundError:
        rfdetr_version = "unknown"
    package_classes = sorted({annotation.get("category") for annotation in annotations})
    manifest = {
        "schemaVersion": 1,
        "packageID": package_id,
        "displayName": package_name,
        "createdAt": created.isoformat(),
        "sport": document["sport"],
        "modelSize": args.model,
        "classes": package_classes,
        "description": package_description(document["sport"], args.model, package_classes),
        "trainingSummary": document.get("lastTraining"),
        "statistics": {
            "frameCount": len(reviewed_frames),
            "annotatedFrameCount": sum(bool(frame.get("annotations")) for frame in reviewed_frames),
            "annotationCount": len(annotations),
        },
        "framework": {"name": "RF-DETR", "version": rfdetr_version},
        "weights": {"file": f"weights/{checkpoint.name}", "sha256": sha256_file(checkpoint)},
        "privacy": "This package contains model weights and aggregate metadata only. It contains no videos, frames, source paths, or video file names.",
        "license": "Apache-2.0 RF-DETR base; the publisher must confirm rights to redistribute fine-tuned weights.",
    }
    # The weights only: a checkpoint's training arguments hold local paths with the user name.
    with tempfile.TemporaryDirectory() as folder:
        cleaned = Path(folder) / checkpoint.name
        write_clean_checkpoint(checkpoint, cleaned)
        manifest["weights"]["sha256"] = sha256_file(cleaned)
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
            archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
            archive.write(cleaned, f"weights/{checkpoint.name}")
    emit(localized(
        args.language,
        f"Datenschutzsicheres Austauschpaket erstellt: {output}",
        f"Privacy-safe exchange package created: {output}",
    ))


def install_onnx_model(args: argparse.Namespace) -> None:
    """Wrap an exported YOLO ONNX detector (NMS built in) in a .recomodel package
    for the project's sport and install it like "Import model" does.

    Same manifest as tools/make_onnx_package.py. Class names are given in model
    class-id order; common external names are mapped (person -> player), "-" stands
    for a class the project does not use. The package is kept in the project's inbox/ so it can be shared later.
    """
    project_root = Path(args.project).resolve()
    document = require_project(project_root, args.language)
    sport = str(document.get("sport", ""))
    onnx_file = Path(args.file).expanduser().resolve()
    if not onnx_file.is_file() or onnx_file.suffix.lower() != ".onnx":
        raise SystemExit(localized(args.language, "Die ONNX-Datei wurde nicht gefunden.", "The ONNX file was not found.", "No se encontró el archivo ONNX.", "Le fichier ONNX est introuvable."))
    name = package_file_slug(args.name or onnx_file.stem)
    allowed = sport_categories(sport)
    raw_names = [item.strip() for item in str(args.class_names).split(",") if item.strip()]
    class_names = [IGNORED_CLASS if item == IGNORED_CLASS else normalized_label_class(item, allowed) for item in raw_names]
    unsupported = [raw for raw, mapped in zip(raw_names, class_names) if mapped is None]
    if unsupported or not set(class_names) - {IGNORED_CLASS}:
        raise SystemExit(localized(
            args.language,
            f"Klassen in der Reihenfolge der Klassen-IDs angeben, erlaubt: {', '.join(allowed)}" + (f" (nicht erkannt: {', '.join(unsupported)})" if unsupported else ""),
            f"Give the classes in class-id order, allowed: {', '.join(allowed)}" + (f" (not recognised: {', '.join(unsupported)})" if unsupported else ""),
            f"Indica las clases en el orden de sus ID, permitidas: {', '.join(allowed)}" + (f" (no reconocidas: {', '.join(unsupported)})" if unsupported else ""),
            f"Indiquez les classes dans l’ordre des ID, autorisées : {', '.join(allowed)}" + (f" (non reconnues : {', '.join(unsupported)})" if unsupported else ""),
        ))
    if not 64 <= int(args.input_size) <= 4096:
        raise SystemExit(localized(args.language, "Die Eingabegröße muss zwischen 64 und 4096 liegen.", "The input size must be between 64 and 4096.", "El tamaño de entrada debe estar entre 64 y 4096.", "La taille d’entrée doit être comprise entre 64 et 4096."))
    resolved = [str(item) for item in class_names]
    used = sorted(set(resolved) - {IGNORED_CLASS})
    weight_name = f"weights/{name}.onnx"
    manifest = {
        "schemaVersion": 1,
        "packageID": name,
        "displayName": str(args.name).strip()[:120] or name,
        "createdAt": datetime.now(timezone.utc).isoformat(),
        "sport": sport,
        "modelSize": "small",
        "classes": used,
        "classNames": resolved,
        "format": ONNX_FORMAT,
        "inputSize": int(args.input_size),
        "source": "external",
        "description": (
            f"Imported {sport} object detector (ONNX, input {int(args.input_size)} px) for "
            f"{', '.join(used)}. Pre-labeling and benchmarking only; it cannot be fine-tuned."
        )[:500],
        "framework": {"name": "ONNX (YOLO, NMS built in)"},
        "weights": {"file": weight_name, "sha256": sha256_file(onnx_file)},
        "privacy": "This package contains model weights and aggregate metadata only. It contains no videos, frames, source paths, or video file names.",
        "license": str(args.license).strip()[:300] or "Unknown - the publisher must confirm the license of the imported weights.",
    }
    inbox = project_root / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    package = inbox / f"{name}.recomodel"
    with zipfile.ZipFile(package, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.writestr("manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
        archive.write(onnx_file, weight_name)
    emit(localized(
        args.language,
        f"ONNX-Modellpaket erstellt: inbox/{package.name} (Klassen: {', '.join(used)})",
        f"ONNX model package created: inbox/{package.name} (classes: {', '.join(used)})",
    ))
    install_model_package(argparse.Namespace(project=str(project_root), file=str(package), language=args.language))


def verify_model_package(args: argparse.Namespace) -> None:
    package = Path(args.file).expanduser().resolve()
    manifest = validate_model_package_file(package, args.language)
    print(json.dumps({"valid": True, "manifest": manifest}, ensure_ascii=False))


def validate_model_package_file(package: Path, language: str = "de") -> dict[str, Any]:
    if not package.is_file():
        raise SystemExit(localized(language, "Modellpaket wurde nicht gefunden.", "Model package was not found.", "No se encontró el paquete del modelo.", "Le paquet du modèle est introuvable."))
    if package.stat().st_size > 4 * 1024**3:
        raise SystemExit(localized(language, "Modellpaket ist zu groß.", "Model package is too large.", "El paquete del modelo es demasiado grande.", "Le paquet du modèle est trop volumineux."))
    with zipfile.ZipFile(package) as archive:
        names = archive.namelist()
        if "manifest.json" not in names:
            raise SystemExit(localized(language, "manifest.json fehlt.", "manifest.json is missing."))
        manifest_info = archive.getinfo("manifest.json")
        if manifest_info.file_size > 1024 * 1024:
            raise SystemExit(localized(language, "Manifest ist zu groß.", "Manifest is too large."))
        manifest = json.loads(archive.read("manifest.json"))
        schema_version = manifest.get("schemaVersion")
        if schema_version not in (1, 2):
            raise SystemExit(localized(language, "Unbekannte Paketversion.", "Unsupported package version."))
        description = manifest.get("description")
        if description is not None and (not isinstance(description, str) or not description.strip() or len(description) > 500 or any(ord(character) < 32 and character not in "\t\n\r" for character in description)):
            raise SystemExit(localized(language, "Ungültige Paketbeschreibung.", "Invalid package description."))
        onnx_package = is_onnx_manifest(manifest)
        if onnx_package:
            class_names = manifest.get("classNames")
            input_size = manifest.get("inputSize")
            if (
                schema_version != 1
                or manifest.get("ensemble")
                or not isinstance(class_names, list) or not class_names
                or not all(isinstance(item, str) and item for item in class_names)
                or not set(class_names) - {IGNORED_CLASS}
                or not (set(class_names) - {IGNORED_CLASS}).issubset({str(item) for item in manifest.get("classes") or []})
                or not isinstance(input_size, int) or isinstance(input_size, bool) or not 64 <= input_size <= 4096
            ):
                raise SystemExit(localized(language, "Ungültige Angaben zum ONNX-Modell im Manifest.", "Invalid ONNX model details in the manifest."))
        weight_suffixes = {".onnx"} if onnx_package else {".pth", ".ckpt"}
        for name in names:
            path = Path(name)
            if path.is_absolute() or ".." in path.parts:
                raise SystemExit(localized(language, "Unsicherer Pfad im Modellpaket.", "Unsafe path in model package.", "Ruta no segura en el paquete.", "Chemin non sécurisé dans le paquet."))
            if name != "manifest.json" and not (name.startswith("weights/") and path.suffix in weight_suffixes):
                raise SystemExit(localized(language, f"Unzulässige Datei im Modellpaket: {name}", f"Disallowed file in model package: {name}"))
            # Defense in depth: reject anything that isn't a plain regular file
            # entry (e.g. a symlink) even though the extraction path below reads
            # entry bytes directly rather than following filesystem links, so
            # this isn't a live traversal exploit today - it closes the door on
            # that ever becoming one if the extraction method changes later.
            unix_mode = archive.getinfo(name).external_attr >> 16
            if unix_mode and stat.S_ISLNK(unix_mode):
                raise SystemExit(localized(language, f"Unzulässiger Symlink im Modellpaket: {name}", f"Disallowed symlink in model package: {name}"))

        ensemble = manifest.get("ensemble") if schema_version == 2 else None
        if ensemble:
            # A combined model bundles one weights file per member instead of
            # the usual single manifest + weights pair - verify each member's
            # own checksum instead of one top-level "weights" entry.
            members = ensemble.get("members") or []
            if not members or len(names) != 1 + len(members):
                raise SystemExit(localized(language, "Kombiniertes Modellpaket muss Manifest und genau eine Gewichtsdatei je Mitglied enthalten.", "A combined model package must contain the manifest and exactly one weights file per member."))
            for member in members:
                weight_name = member.get("weightsFile")
                if weight_name not in names:
                    raise SystemExit(localized(language, f"Gewichtsdatei fehlt: {member.get('packageID')}", f"Weights file is missing: {member.get('packageID')}"))
                weight_info = archive.getinfo(weight_name)
                if weight_info.file_size > 4 * 1024**3:
                    raise SystemExit(localized(language, "Gewichtsdatei ist zu groß.", "Weights file is too large."))
                verify_zip_weight_entry(archive, weight_name, str(member.get("sha256")), language, str(member.get("packageID") or weight_name))
        else:
            if len(names) != 2:
                raise SystemExit(localized(language, "Modellpaket muss genau Manifest und Gewichte enthalten.", "The model package must contain exactly a manifest and weights.", "El paquete debe contener exactamente el manifiesto y los pesos.", "Le paquet doit contenir exactement le manifeste et les poids."))
            weight_name = manifest.get("weights", {}).get("file")
            if weight_name not in names:
                raise SystemExit(localized(language, "Gewichtsdatei fehlt.", "Weights file is missing."))
            weight_info = archive.getinfo(weight_name)
            if weight_info.file_size > 4 * 1024**3:
                raise SystemExit(localized(language, "Gewichtsdatei ist zu groß.", "Weights file is too large."))
            verify_zip_weight_entry(archive, weight_name, str(manifest.get("weights", {}).get("sha256")), language, "")
    return manifest


def install_model_package(args: argparse.Namespace) -> None:
    project_root = Path(args.project).resolve()
    document = require_project(project_root, args.language)
    package = Path(args.file).expanduser().resolve()
    manifest = validate_model_package_file(package, args.language)
    package_id = str(manifest.get("packageID", ""))
    if not package_id or len(package_id) > 120 or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for character in package_id):
        raise SystemExit(localized(args.language, "Ungültige Paket-ID.", "Invalid package ID.", "ID de paquete no válido.", "Identifiant de paquet non valide."))
    sport = manifest.get("sport")
    if sport != document.get("sport"):
        raise SystemExit(localized(
            args.language,
            f"Das Modell ist für {sport}, das Projekt aber für {document.get('sport')}.",
            f"The model is for {sport}, but the project is for {document.get('sport')}.",
            f"El modelo es para {sport}, pero el proyecto es para {document.get('sport')}.",
            f"Le modèle est prévu pour {sport}, mais le projet pour {document.get('sport')}.",
        ))
    model_size = manifest.get("modelSize")
    if model_size not in MODEL_CLASSES:
        raise SystemExit(localized(args.language, "Unbekannte Modellgröße.", "Unknown model size."))
    allowed_classes = {
        "football": {"ball", "player", "goalkeeper", "referee", "goal"},
        "futsal": {"ball", "player", "goalkeeper", "referee", "goal"},
        "basketball": {"ball", "player", "referee", "hoop"},
        "handball": {"ball", "player", "goalkeeper", "referee", "goal"},
        "hockey": {"puck", "player", "goalkeeper", "referee", "goal"},
        "rugby": {"ball", "player", "referee", "goalpost"},
        "lacrosse": {"ball", "player", "goalkeeper", "referee", "goal"},
        "american_football": {"ball", "player", "referee", "goalpost"},
    }.get(str(sport), set())
    if not set(manifest.get("classes") or []).issubset(allowed_classes):
        raise SystemExit(localized(args.language, "Das Paket enthält unzulässige Klassen.", "The package contains unsupported classes."))

    ensemble = manifest.get("ensemble")
    weight_entries = (
        [(str(member["weightsFile"]), str(member["sha256"]), str(member.get("packageID"))) for member in ensemble.get("members", [])]
        if ensemble else
        [(str(manifest["weights"]["file"]), str(manifest["weights"]["sha256"]), None)]
    )

    library_root = project_root / "models" / "library"
    final = library_root / package_id
    if final.exists():
        existing_manifest = load_json(final / "manifest.json")
        existing_hashes = (
            {member.get("weightsFile"): member.get("sha256") for member in (existing_manifest.get("ensemble") or {}).get("members", [])}
            if existing_manifest.get("ensemble") else
            {existing_manifest.get("weights", {}).get("file"): existing_manifest.get("weights", {}).get("sha256")}
        )
        if any(existing_hashes.get(weights_file) != digest for weights_file, digest, _ in weight_entries):
            raise SystemExit(localized(args.language, "Paket-ID ist bereits mit anderen Gewichten installiert.", "This package ID is already installed with different weights."))
    else:
        staging = project_root / "models" / f".install-{uuid.uuid4().hex}"
        try:
            (staging / "weights").mkdir(parents=True, exist_ok=False)
            atomic_json(staging / "manifest.json", manifest)
            with zipfile.ZipFile(package) as archive:
                for weights_file, expected_digest, member_id in weight_entries:
                    destination = staging / weights_file
                    destination.parent.mkdir(parents=True, exist_ok=True)
                    with archive.open(weights_file) as source, destination.open("wb") as sink:
                        shutil.copyfileobj(source, sink, length=1024 * 1024)
                    if sha256_file(destination) != expected_digest:
                        label = f" ({member_id})" if member_id else ""
                        raise SystemExit(localized(args.language, f"Prüfsumme nach dem Import ungültig{label}.", f"Checksum is invalid after import{label}."))
            library_root.mkdir(parents=True, exist_ok=True)
            staging.replace(final)
        finally:
            if staging.exists():
                shutil.rmtree(staging)

    active = activate_library_model(project_root, final / "manifest.json", manifest)
    print(json.dumps({"installed": True, "active": active, "manifest": manifest}, ensure_ascii=False))


def safe_package_id(value: str) -> str:
    if not value or len(value) > 120 or any(character not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-" for character in value):
        raise ValueError("Invalid package ID")
    return value


def managed_model(project_root: Path, package_id: str) -> tuple[Path, dict[str, Any]]:
    package_id = safe_package_id(package_id)
    library_root = (project_root / "models" / "library").resolve()
    manifest_path = (library_root / package_id / "manifest.json").resolve()
    if library_root not in manifest_path.parents or not manifest_path.is_file():
        raise ValueError("Model does not exist")
    manifest = load_json(manifest_path)
    if manifest.get("packageID") != package_id:
        raise ValueError("Model manifest does not match its directory")
    return manifest_path, manifest


def list_models(args: argparse.Namespace) -> None:
    project_root = Path(args.project).resolve()
    require_project(project_root, args.language)
    active_id = None
    active_path = project_root / "models" / "active.json"
    if active_path.is_file():
        try:
            active_id = load_json(active_path).get("packageID")
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    entries = library_manifests(project_root)
    scored = [(manifest_comparison_score(manifest), manifest.get("packageID")) for _, manifest in entries]
    valid_scores = [item for item in scored if item[0] is not None]
    best_id = max(valid_scores, default=(None, None), key=lambda item: item[0] if item[0] is not None else -1)[1]
    models = []
    for _, manifest in entries:
        item = dict(manifest)
        item["isActive"] = manifest.get("packageID") == active_id
        item["isBest"] = manifest.get("packageID") == best_id
        item["validationScore"] = manifest_validation_score(manifest)
        item["testScore"] = manifest_test_score(manifest)
        models.append(item)
    models.sort(key=lambda item: (not item["isActive"], not item["isBest"], str(item.get("createdAt", ""))), reverse=False)
    print(json.dumps({"models": models, "activePackageID": active_id, "bestPackageID": best_id}, ensure_ascii=False))


def activate_model(args: argparse.Namespace) -> None:
    project_root = Path(args.project).resolve()
    document = require_project(project_root, args.language)
    manifest_path, manifest = managed_model(project_root, args.package_id)
    if manifest.get("sport") != document.get("sport"):
        raise SystemExit(localized(args.language, "Das Modell gehört zu einer anderen Sportart.", "The model belongs to a different sport."))
    active = activate_library_model(project_root, manifest_path, manifest)
    print(json.dumps({"active": active}, ensure_ascii=False))


def rename_model(args: argparse.Namespace) -> None:
    project_root = Path(args.project).resolve()
    require_project(project_root, args.language)
    name = " ".join(str(args.name).split()).strip()
    if not name or len(name) > 80 or any(ord(character) < 32 for character in name):
        raise SystemExit(localized(args.language, "Der Modellname ist ungültig.", "The model name is invalid."))
    manifest_path, manifest = managed_model(project_root, args.package_id)
    manifest["displayName"] = name
    atomic_json(manifest_path, manifest)
    active_path = project_root / "models" / "active.json"
    if active_path.is_file():
        active = load_json(active_path)
        if active.get("packageID") == args.package_id:
            active["displayName"] = name
            atomic_json(active_path, active)
    print(json.dumps({"renamed": True, "packageID": args.package_id, "displayName": name}, ensure_ascii=False))


def delete_model(args: argparse.Namespace) -> None:
    project_root = Path(args.project).resolve()
    require_project(project_root, args.language)
    manifest_path, _ = managed_model(project_root, args.package_id)
    active_path = project_root / "models" / "active.json"
    if active_path.is_file() and load_json(active_path).get("packageID") == args.package_id:
        raise SystemExit(localized(args.language, "Das aktive Modell kann nicht gelöscht werden. Zuerst ein anderes aktivieren.", "The active model cannot be deleted. Activate another model first."))
    shutil.rmtree(manifest_path.parent)
    print(json.dumps({"deleted": True, "packageID": args.package_id}, ensure_ascii=False))


def export_model(args: argparse.Namespace) -> None:
    project_root = Path(args.project).resolve()
    document = require_project(project_root, args.language)
    checkpoint = newest_checkpoint(project_root, args.model)
    if checkpoint is None:
        raise SystemExit(localized(
            args.language,
            "Kein trainiertes Modell gefunden. Zuerst lokal trainieren.",
            "No trained model was found. Train locally first.",
        ))

    model_class = import_model_class(args.model, args.language)
    verify_weights_pickle_safety(checkpoint, args.language, checkpoint.name)
    model = model_class(pretrain_weights=str(checkpoint), device="cpu", **resolution_kwargs(checkpoint))
    export_dir = project_root / "exports" / args.format
    export_dir.mkdir(parents=True, exist_ok=True)
    output_name = f"reco-{document['sport']}-{args.model}"
    emit(localized(
        args.language,
        f"Exportiere {args.format.upper()} auf CPU-Basis …",
        f"Exporting {args.format.upper()} using the CPU path …",
    ))
    export_kwargs = {
        "format": args.format,
        "output_dir": str(export_dir),
    }
    optional_export_kwargs = {
        "notes": {
            "sport": document["sport"],
            "source_checkpoint_sha256": sha256_file(checkpoint),
            "license": "Apache-2.0 base; verify training-data rights before redistribution",
        },
    }
    if args.format == "coreml":
        optional_export_kwargs["coreml_precision"] = "float16"
    supported_optional = explicitly_supported_kwargs(model.export, optional_export_kwargs)
    export_kwargs.update(supported_optional)
    exported = model.export(**export_kwargs)
    if args.format == "coreml" and "coreml_precision" not in supported_optional:
        emit(localized(
            args.language,
            "Diese RF-DETR-Version exportiert Core ML mit ihrer sicheren Standardpräzision.",
            "This RF-DETR version exports Core ML with its safe default precision.",
        ))

    artifacts = [path for path in export_dir.rglob("*") if path.is_file()]
    card = {
        "name": output_name,
        "sport": document["sport"],
        "model_size": args.model,
        "format": args.format,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "source_checkpoint": checkpoint.name,
        "source_checkpoint_sha256": sha256_file(checkpoint),
        "artifacts": [
            {"file": str(path.relative_to(export_dir)), "sha256": sha256_file(path)}
            for path in artifacts
        ],
        "privacy": "No source videos or extracted frames are included.",
        "redistribution_warning": "Confirm rights to the local training material before sharing weights.",
    }
    atomic_json(export_dir / "model-card.json", card)
    emit(localized(
        args.language,
        f"Export abgeschlossen: {exported or export_dir}",
        f"Export completed: {exported or export_dir}",
    ))


RECO_CALIBRATION_IMAGES = 200


def reco_score_thresholds(path: Path, project_root: Path, document: dict[str, Any], categories: list[str], language: str) -> tuple[list[float], int] | None:
    """The confidence per class at which this Reco file works best on the project's validation
    images, run the way Reco runs it: (thresholds by class id, images used). None without
    validation images of these classes - then the scores stay as the model gives them."""
    try:
        valid, _ = sweep_validation_frames(project_root, document, language)
    except (OSError, KeyError, ValueError, TypeError):
        return None
    valid = [frame for frame in valid if any(item.get("category") in categories for item in frame.get("annotations", []))]
    if not valid:
        return None
    valid = valid[:: max(1, len(valid) // RECO_CALIBRATION_IMAGES)][:RECO_CALIBRATION_IMAGES]
    from PIL import Image
    session, size = reco_export.open_file(path)
    predictions: list[dict[str, Any]] = []
    used: list[dict[str, Any]] = []
    for frame in valid:
        try:
            with Image.open(project_root / str(frame["relativePath"])) as opened_image:
                source_image = opened_image.convert("RGB")
            for left, right in reco_export.camera_pieces(*source_image.size):
                rows = reco_export.detect_like_reco(session, size, source_image.crop((left, 0, right, source_image.height)), SWEEP_THRESHOLDS[0])
                inside = [item for item in frame.get("annotations", []) if left <= float(item["x"]) and float(item["x"]) + float(item["width"]) <= right]
                piece = {**frame, "id": f"{frame.get('id')}-{left}", "annotations": [{**item, "x": float(item["x"]) - left} for item in inside]}
                used.append(piece)
                predictions.extend({"frameID": piece["id"], "category": categories[class_id], "confidence": confidence, "box": [x1, y1, x2, y2]}
                                   for x1, y1, x2, y2, confidence, class_id in rows if 0 <= class_id < len(categories))
        except (OSError, KeyError, ValueError, TypeError):
            continue
    if not used:
        return None
    per_class: dict[str, dict[str, Any]] = {}
    for threshold in SWEEP_THRESHOLDS:
        kept = [item for item in predictions if item["confidence"] >= threshold]
        result = evaluate_predictions(used, kept, categories)["perClass"]
        for name in categories:
            entry = result[name]
            score = reco_export.operating_score(name, float(entry["precision"]), float(entry["recall"]))
            if name not in per_class or score >= per_class[name]["f1"]:
                per_class[name] = {"threshold": threshold, "f1": score, "groundTruth": entry["groundTruth"]}
    return reco_export.calibrated_thresholds(per_class, categories), len(valid)


def watch_like_reco(args: argparse.Namespace) -> None:
    """Follow the ball through the two camera videos by Reco's own rules (see reco_view.py)."""
    def progress(done: int, total: int) -> None:
        print(f"RECO_PROGRESS {done} {total}", file=sys.stderr, flush=True)

    result = reco_view.run({"left": Path(args.left), "right": Path(args.right)}, Path(args.calibration), [Path(item) for item in args.file], Path(args.folder),
                           mode=args.mode, start=args.start, length=args.length, every=args.every, offset=args.offset, progress=progress)
    if args.ffmpeg:
        result["soundOffset"] = reco_view.sound_offset({"left": Path(args.left), "right": Path(args.right)}, args.ffmpeg, result["videoFps"], result["duration"])
    print(json.dumps(result, ensure_ascii=False))


def export_reco(args: argparse.Namespace) -> None:
    """Write one library model as an ONNX file for the Reco camera app (see reco_export.py)."""
    project_root = Path(args.project).resolve()
    document = require_project(project_root, args.language)
    language = args.language
    library_root = (project_root / "models" / "library").resolve()
    package_dir = (library_root / str(args.package)).resolve()
    manifest_path = package_dir / "manifest.json"
    if library_root not in package_dir.parents or not manifest_path.is_file():
        raise SystemExit(localized(language, f"Modell nicht in der Bibliothek gefunden: {args.package}", f"Model not found in the library: {args.package}",
                                   f"Modelo no encontrado en la biblioteca: {args.package}", f"Modèle introuvable dans la bibliothèque : {args.package}"))
    manifest = load_json(manifest_path)
    label = str(manifest.get("displayName") or manifest.get("packageID") or args.package)
    known = [str(item) for item in manifest.get("classes", [])]
    wanted = [item.strip() for item in str(args.classes).split(",") if item.strip()]
    categories = [item for item in wanted if item in known]
    if not categories:
        raise SystemExit(localized(language, f"„{label}“ erkennt keine der gewählten Klassen ({', '.join(wanted)}).", f"“{label}” detects none of the chosen classes ({', '.join(wanted)}).",
                                   f"«{label}» no detecta ninguna de las clases elegidas ({', '.join(wanted)}).", f"« {label} » ne détecte aucune des classes choisies ({', '.join(wanted)})."))
    target = Path(args.output).resolve() if getattr(args, "output", "") else project_root / "exports" / "reco" / f"{package_file_slug(label)}-{'-'.join(categories)}.onnx"
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    frames = [frame for frame in document.get("frames", []) if trains_on(frame)]
    emit(localized(language, f"Exportiere „{label}“ für Reco: {', '.join(categories)} …", f"Exporting “{label}” for Reco: {', '.join(categories)} …",
                   f"Exportando «{label}» para Reco: {', '.join(categories)} …", f"Export de « {label} » pour Reco : {', '.join(categories)} …"))
    aspect = None
    aspect_share = 1.0
    panorama = False
    thresholds: list[float] | None = None
    calibration_images = 0
    try:
        if is_onnx_manifest(manifest):
            weight_name = Path(str(manifest.get("weights", {}).get("file", ""))).name
            source = (package_dir / "weights" / weight_name).resolve()
            if package_dir not in source.parents or not source.is_file():
                raise SystemExit(localized(language, "ONNX-Gewichtsdatei fehlt.", "The ONNX weights file is missing.", "Falta el archivo de pesos ONNX.", "Le fichier de poids ONNX est manquant."))
            class_names = [str(item) for item in manifest.get("classNames", [])] or known
            try:
                size = reco_export.filter_yolo_onnx(source, partial, class_names, categories)
            except ValueError as error:
                raise SystemExit(localized(language, f"Dieses ONNX-Modell hat nicht das YOLO-Format, das Reco liest ({error}).", f"This ONNX model does not have the YOLO layout Reco reads ({error}).",
                                           f"Este modelo ONNX no tiene el formato YOLO que lee Reco ({error}).", f"Ce modèle ONNX n’a pas le format YOLO que lit Reco ({error})."))
        else:
            members = []
            sources = manifest.get("ensemble", {}).get("members") if manifest.get("ensemble") else None
            for member in sources or [None]:
                if member is None:
                    size_name = str(manifest.get("modelSize") or "")
                    if size_name not in MODEL_CLASSES:
                        raise SystemExit(localized(language, f"Unbekannte Modellgröße in „{label}“.", f"Unknown model size in “{label}”.", f"Tamaño de modelo desconocido en «{label}».", f"Taille de modèle inconnue dans « {label} »."))
                    weight_path = (package_dir / "weights" / Path(str(manifest.get("weights", {}).get("file", ""))).name).resolve()
                    if package_dir not in weight_path.parents or not weight_path.is_file():
                        raise SystemExit(localized(language, f"Gewichtsdatei fehlt: {label}", f"Weights file is missing: {label}", f"Falta el archivo de pesos: {label}", f"Fichier de poids manquant : {label}"))
                    verify_weights_pickle_safety(weight_path, language, str(args.package))
                    model = import_model_class(size_name, language)(pretrain_weights=str(weight_path), device="cpu", **resolution_kwargs(weight_path, manifest))
                    member_categories = [item for item in categories]
                else:
                    member_categories = [item for item in categories if item in set(member.get("categories", []))]
                    if not member_categories:
                        continue
                    model = ensemble_member_model(package_dir, member, language)
                class_map = {name.strip().lower(): class_id for class_id, name in rfdetr_class_names(model).items()}
                missing = [item for item in member_categories if item not in class_map]
                if missing:
                    raise SystemExit(localized(language, f"Das Modell kennt diese Klassen nicht: {', '.join(missing)}", f"The model does not know these classes: {', '.join(missing)}",
                                               f"El modelo no conoce estas clases: {', '.join(missing)}", f"Le modèle ne connaît pas ces classes : {', '.join(missing)}"))
                network, resolution = reco_export.export_ready_rfdetr(model)
                members.append({"net": network, "resolution": resolution, "means": list(model.means), "stds": list(model.stds),
                                "columns": [class_map[item] for item in member_categories], "ids": [float(categories.index(item)) for item in member_categories]})
            size = reco_export.input_size_for([member["resolution"] for member in members])
            aspect, aspect_share = reco_export.project_aspect(project_root, frames, image_size)
            if aspect > reco_export.PANORAMA_ASPECT:
                # The file cuts Reco's grey borders off at fixed rows. Cut for a panorama it would take
                # away the upper and lower part of every camera picture, and those are all Reco shows it.
                aspect, aspect_share, panorama = reco_export.CAMERA_ASPECT, 1.0, True
            reco_export.export_onnx(reco_export.rfdetr_wrapper(members, size, aspect), size, partial)
            if not getattr(args, "raw_scores", False):
                emit(localized(language, "Passe die Sicherheiten an Recos Schwelle an …", "Fitting the confidences to Reco's threshold …",
                               "Ajustando las confianzas al umbral de Reco …", "Ajustement des confiances au seuil de Reco …"))
                measured = reco_score_thresholds(partial, project_root, document, categories, language)
                if measured is not None:
                    thresholds, calibration_images = measured
                    if any(abs(value - reco_export.RECO_DEFAULT_CONFIDENCE) > 1e-6 for value in thresholds):
                        uncalibrated = partial.with_name(partial.name + ".raw")
                        partial.replace(uncalibrated)
                        try:
                            reco_export.calibrate_scores(uncalibrated, partial, thresholds)
                        finally:
                            uncalibrated.unlink(missing_ok=True)
        reco_export.write_metadata(partial, categories, size, {
            "description": f"Reco Trainer export of {label}",
            "author": "Reco Trainer",
            "reco_trainer_package": str(manifest.get("packageID") or args.package),
            "reco_trainer_sport": str(document.get("sport", "")),
            **({"reco_trainer_aspect": f"{aspect:.4f}"} if aspect else {}),
            **({"reco_trainer_thresholds": ", ".join(f"{reco_export.reco_name(item)}={value:.2f}" for item, value in zip(categories, thresholds)),
                "reco_trainer_calibrated_to": f"{reco_export.RECO_DEFAULT_CONFIDENCE:.2f}"} if thresholds else {}),
        })
        labelled = [frame for frame in frames if any(item.get("category") in categories for item in frame.get("annotations", []))]
        samples = []
        if labelled:
            from PIL import Image
            for frame in labelled[:: max(1, len(labelled) // 8)][:8]:
                try:
                    with Image.open(project_root / str(frame["relativePath"])) as source_image:
                        boxes = [(float(item["x"]), float(item["y"]), float(item["width"]), float(item["height"]))
                                 for item in frame.get("annotations", []) if item.get("category") in categories]
                        picture = source_image.convert("RGB")
                        pieces = [(left, right, [(x - left, y, w, h) for x, y, w, h in boxes if left <= x and x + w <= right])
                                  for left, right in reco_export.camera_pieces(*picture.size)]
                        samples += [(picture.crop((left, 0, right, picture.height)), inside) for left, right, inside in pieces if inside]
                except (OSError, KeyError, ValueError, TypeError):
                    continue
        # A calibrated file is checked at the threshold Reco uses without any setting.
        check_threshold = reco_export.RECO_DEFAULT_CONFIDENCE if thresholds else 0.25
        check = reco_export.check_file(partial, samples, check_threshold)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    names = ", ".join(f"{index} = {reco_export.reco_name(item)}" for index, item in enumerate(categories))
    emit(localized(language, f"Reco-Modell gespeichert: {target}", f"Reco model saved: {target}", f"Modelo para Reco guardado: {target}", f"Modèle pour Reco enregistré : {target}"))
    emit(localized(language, f"Eingang {check['inputSize']} × {check['inputSize']} px, eine Ausgabe [1, {reco_export.MAX_DETECTIONS}, 6], Klassen: {names}.",
                   f"Input {check['inputSize']} × {check['inputSize']} px, one output [1, {reco_export.MAX_DETECTIONS}, 6], classes: {names}.",
                   f"Entrada {check['inputSize']} × {check['inputSize']} px, una salida [1, {reco_export.MAX_DETECTIONS}, 6], clases: {names}.",
                   f"Entrée {check['inputSize']} × {check['inputSize']} px, une sortie [1, {reco_export.MAX_DETECTIONS}, 6], classes : {names}."))
    if check["samples"]:
        found, total = check["found"], check["samples"]
        percent = round(check_threshold * 100)
        emit(localized(language, f"Probelauf wie in Reco (graue Ränder, ab {percent} %): markierte Objekte auf {found} von {total} Projektbildern gefunden.",
                       f"Test run as in Reco (grey borders, {percent} % or more): labelled objects found on {found} of {total} project images.",
                       f"Prueba como en Reco (bordes grises, desde {percent} %): objetos marcados encontrados en {found} de {total} imágenes del proyecto.",
                       f"Essai comme dans Reco (bords gris, à partir de {percent} %) : objets annotés trouvés sur {found} des {total} images du projet."))
    if thresholds:
        listed = ", ".join(f"{reco_export.reco_name(item)} {round(value * 100)} %" for item, value in zip(categories, thresholds))
        emit(localized(language,
                       f"Sicherheiten angepasst ({calibration_images} Validierungsbilder): Die beste Schwelle je Klasse ({listed}) liegt in der Datei bei 10 %, Recos Standard. In Reco die Schwelle auf 0,10 lassen.",
                       f"Confidences fitted ({calibration_images} validation images): the best threshold per class ({listed}) sits at 10 % in the file, Reco's default. Leave Reco's threshold at 0.10.",
                       f"Confianzas ajustadas ({calibration_images} imágenes de validación): el mejor umbral por clase ({listed}) queda en el 10 % en el archivo, el valor por defecto de Reco. Deja el umbral de Reco en 0,10.",
                       f"Confiances ajustées ({calibration_images} images de validation) : le meilleur seuil par classe ({listed}) se trouve à 10 % dans le fichier, la valeur par défaut de Reco. Laissez le seuil de Reco à 0,10."))
    elif aspect is not None and not getattr(args, "raw_scores", False):
        emit(localized(language,
                       "Keine Validierungsbilder dieser Klassen: Die Sicherheiten bleiben unverändert. Recos Standardschwelle 0,10 ist für RF-DETR meist zu niedrig; dort eher 0,25 bis 0,5 einstellen.",
                       "No validation images of these classes: the confidences stay unchanged. Reco's default threshold 0.10 is usually too low for RF-DETR; set 0.25 to 0.5 there.",
                       "Sin imágenes de validación de estas clases: las confianzas no cambian. El umbral por defecto de Reco, 0,10, suele ser demasiado bajo para RF-DETR; ajusta allí entre 0,25 y 0,5.",
                       "Aucune image de validation de ces classes : les confiances restent inchangées. Le seuil par défaut de Reco, 0,10, est souvent trop bas pour RF-DETR ; réglez-y plutôt 0,25 à 0,5."))
    if panorama:
        emit(localized(language,
                       "Die Projektbilder sind Panoramen. Reco sieht nie das Panorama, sondern jede Kamera einzeln. Die Datei ist deshalb für Kamerabilder im Format 16:9 gebaut. Am besten trainierst du mit den einzelnen Kameravideos.",
                       "The project images are panoramas. Reco never sees the panorama, it looks at each camera by itself. The file is therefore built for 16:9 camera images. It is best to train with the single camera videos.",
                       "Las imágenes del proyecto son panorámicas. Reco nunca ve la panorámica, mira cada cámara por separado. Por eso el archivo está hecho para imágenes de cámara 16:9. Lo mejor es entrenar con los vídeos de cada cámara.",
                       "Les images du projet sont des panoramas. Reco ne voit jamais le panorama, il regarde chaque caméra séparément. Le fichier est donc conçu pour des images de caméra 16:9. Le mieux est d’entraîner avec les vidéos de chaque caméra."))
    if aspect is not None and aspect_share < 0.9:
        other = round((1 - aspect_share) * 100)
        emit(localized(language,
                       f"Achtung: Die Datei ist für Kamerabilder im Format {aspect:.2f}:1 gebaut, {other} % der Projektbilder haben ein anderes Format. Reco sieht die rohen Kamerabilder; für Kameras mit anderem Format ein eigenes Projekt verwenden.",
                       f"Note: the file is built for camera images shaped {aspect:.2f}:1; {other} % of the project images have another shape. Reco sees the raw camera images; use a separate project for cameras with another shape.",
                       f"Atención: el archivo está hecho para imágenes de cámara con formato {aspect:.2f}:1; el {other} % de las imágenes del proyecto tiene otro formato. Reco ve las imágenes de cámara sin procesar; usa un proyecto aparte para cámaras con otro formato.",
                       f"Attention : le fichier est conçu pour des images de caméra au format {aspect:.2f}:1 ; {other} % des images du projet ont un autre format. Reco voit les images brutes des caméras ; utilisez un projet séparé pour les caméras d’un autre format."))
    if "ball" in categories and len(categories) == 1:
        emit(localized(language, "Nur Ball: in Reco den Tracking-Modus „ball“ wählen (--tracking ball).", "Ball only: choose the tracking mode “ball” in Reco (--tracking ball).",
                       "Solo balón: en Reco elige el modo de seguimiento «ball» (--tracking ball).", "Ballon seul : dans Reco, choisissez le mode de suivi « ball » (--tracking ball)."))
    print(json.dumps({"path": str(target), "classes": categories, "inputSize": check["inputSize"], "found": check["found"], "samples": check["samples"],
                      "thresholds": dict(zip(categories, thresholds)) if thresholds else None}), flush=True)


IMPORT_IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def dataset_rglob(source: Path, pattern: str):
    """rglob without hidden entries and the project Reco Trainer keeps inside a working folder."""
    for path in source.rglob(pattern):
        parts = path.relative_to(source).parts
        if not any(part.startswith(".") or part == "Reco Training" for part in parts):
            yield path


LABEL_CLASS_ALIASES = {
    "player": "player", "players": "player", "person": "player", "people": "player",
    "ball": "ball", "soccer ball": "ball", "soccerball": "ball", "sports ball": "ball", "basketball": "ball",
    "football": "ball", "handball": "ball", "rugby ball": "ball", "balls": "ball",
    "referee": "referee", "ref": "referee", "referees": "referee", "umpire": "referee",
    "spieler": "player", "schiedsrichter": "referee", "torwart": "goalkeeper", "tor": "goal", "korb": "hoop",
    "basketball hoop": "hoop",
    "goalkeeper": "goalkeeper", "keeper": "goalkeeper", "goalie": "goalkeeper",
    "goal": "goal", "goalpost": "goalpost", "hoop": "hoop", "basket": "hoop", "rim": "hoop", "puck": "puck",
}


def normalized_label_class(name: str, allowed: list[str]) -> str | None:
    """Map an external class name onto one of the sport's Reco categories, or None."""
    key = re.sub(r"[\s_\-]+", " ", str(name).strip().lower())
    if key in allowed:
        return key
    mapped = LABEL_CLASS_ALIASES.get(key)
    return mapped if mapped in allowed else None


def image_size(path: Path) -> tuple[int, int] | None:
    """Pixel size of a JPEG/PNG read from its header (no image library needed)."""
    try:
        with path.open("rb") as handle:
            head = handle.read(26)
            if head[:8] == b"\x89PNG\r\n\x1a\n":
                return struct.unpack(">II", head[16:24])
            if head[:2] != b"\xff\xd8":
                return None
            handle.seek(2)
            while True:
                marker = handle.read(2)
                if len(marker) < 2 or marker[0] != 0xFF:
                    return None
                while marker[1] == 0xFF:
                    marker = marker[1:] + handle.read(1)
                code = marker[1]
                if code in (0xD8, 0x01) or 0xD0 <= code <= 0xD7:
                    continue
                length = struct.unpack(">H", handle.read(2))[0]
                if code in {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}:
                    _, height, width = struct.unpack(">BHH", handle.read(5))
                    return width, height
                handle.seek(length - 2, 1)
    except (OSError, struct.error):
        return None


def parse_class_map(text: str | None) -> dict[int, str]:
    mapping: dict[int, str] = {}
    for part in str(text or "").split(","):
        if "=" in part:
            key, value = part.split("=", 1)
            if key.strip().isdigit() and value.strip():
                mapping[int(key.strip())] = value.strip()
    return mapping


def yolo_class_names(source: Path) -> dict[int, str]:
    """Class id -> name from data.yaml (names: list / inline list / id: name block) or classes.txt."""
    for yaml_path in sorted(dataset_rglob(source, "*.yaml"))[:20]:
        try:
            lines = yaml_path.read_text(encoding="utf-8").splitlines()
        except (OSError, UnicodeDecodeError):
            continue
        for index, line in enumerate(lines):
            if not line.startswith("names:"):
                continue
            rest = line[len("names:"):].strip()
            if rest.startswith("[") and rest.endswith("]"):
                names = [item.strip().strip("'\"") for item in rest[1:-1].split(",") if item.strip()]
                return dict(enumerate(names))
            if rest.startswith("{") and rest.endswith("}"):
                result = {}
                for item in rest[1:-1].split(","):
                    key, _, value = item.partition(":")
                    if key.strip().isdigit() and value.strip():
                        result[int(key.strip())] = value.strip().strip("'\"")
                return result
            result = {}
            list_names: list[str] = []
            for block_line in lines[index + 1:]:
                if not block_line.strip() or block_line.lstrip().startswith("#"):
                    continue
                if not block_line.startswith((" ", "\t", "-")):
                    break
                stripped = block_line.strip()
                if stripped.startswith("- "):
                    list_names.append(stripped[2:].strip().strip("'\""))
                else:
                    key, _, value = stripped.partition(":")
                    if key.strip().isdigit() and value.strip():
                        result[int(key.strip())] = value.strip().strip("'\"")
            return result or dict(enumerate(list_names))
    for name_file in ("classes.txt", "obj.names", "labels.txt"):
        for candidate in sorted(dataset_rglob(source, name_file))[:1]:
            try:
                names = [line.strip() for line in candidate.read_text(encoding="utf-8").splitlines() if line.strip()]
            except (OSError, UnicodeDecodeError):
                continue
            return dict(enumerate(names))
    return {}


def yolo_label_path(image: Path) -> Path | None:
    candidate = image.with_suffix(".txt")
    if candidate.is_file():
        return candidate
    parts = list(image.parts)
    for index in range(len(parts) - 2, -1, -1):
        if parts[index] == "images":
            swapped = Path(*parts[:index], "labels", *parts[index + 1:]).with_suffix(".txt")
            if swapped.is_file():
                return swapped
    return None


def parse_yolo_labels(source: Path, class_names: dict[int, str]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Images with YOLO txt labels -> items with pixel boxes; counts what was left out."""
    items: list[dict[str, Any]] = []
    stats = {"imagesWithoutLabels": 0, "invalidLines": 0, "unreadableImages": 0}
    for image in sorted(path for path in dataset_rglob(source, "*") if path.suffix.lower() in IMPORT_IMAGE_SUFFIXES and path.is_file()):
        label_file = yolo_label_path(image)
        if label_file is None:
            stats["imagesWithoutLabels"] += 1
            continue
        size = image_size(image)
        if size is None:
            stats["unreadableImages"] += 1
            continue
        width, height = size
        boxes: list[dict[str, Any]] = []
        for line in label_file.read_text(encoding="utf-8", errors="replace").splitlines():
            values = line.split()
            if not values:
                continue
            try:
                class_id = int(values[0])
                numbers = [float(value) for value in values[1:]]
            except ValueError:
                stats["invalidLines"] += 1
                continue
            if len(numbers) in (4, 5):
                center_x, center_y, box_w, box_h = numbers[:4]
                x1, y1 = (center_x - box_w / 2) * width, (center_y - box_h / 2) * height
                x2, y2 = (center_x + box_w / 2) * width, (center_y + box_h / 2) * height
                confidence = numbers[4] if len(numbers) == 5 else None
            elif len(numbers) >= 6 and len(numbers) % 2 == 0:
                xs, ys = numbers[0::2], numbers[1::2]
                x1, x2, y1, y2 = min(xs) * width, max(xs) * width, min(ys) * height, max(ys) * height
                confidence = None
            else:
                stats["invalidLines"] += 1
                continue
            boxes.append({"class": class_names.get(class_id, f"class {class_id}"), "x1": x1, "y1": y1, "x2": x2, "y2": y2, "confidence": confidence})
        items.append({"image": image, "width": width, "height": height, "boxes": boxes})
    return items, stats


def parse_coco_labels(source: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    items: list[dict[str, Any]] = []
    stats = {"imagesWithoutLabels": 0, "invalidLines": 0, "unreadableImages": 0}
    for json_path in sorted(dataset_rglob(source, "*.json")):
        try:
            document = json.loads(json_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, UnicodeDecodeError):
            continue
        if not (isinstance(document, dict) and isinstance(document.get("images"), list)
                and isinstance(document.get("annotations"), list) and isinstance(document.get("categories"), list)):
            continue
        names = {category.get("id"): str(category.get("name", "")) for category in document["categories"] if isinstance(category, dict)}
        boxes_by_image: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        for annotation in document["annotations"]:
            bbox = annotation.get("bbox") if isinstance(annotation, dict) else None
            if not (isinstance(bbox, list) and len(bbox) == 4):
                stats["invalidLines"] += 1
                continue
            x, y, box_w, box_h = (float(value) for value in bbox)
            boxes_by_image[annotation.get("image_id")].append({
                "class": names.get(annotation.get("category_id"), f"class {annotation.get('category_id')}"),
                "x1": x, "y1": y, "x2": x + box_w, "y2": y + box_h, "confidence": annotation.get("score"),
            })
        for entry in document["images"]:
            file_name = str(entry.get("file_name", ""))
            image = next((c for c in (json_path.parent / file_name, source / file_name) if c.is_file()), None)
            if image is None:
                matches = [p for p in dataset_rglob(source, Path(file_name).name) if p.is_file()] if file_name else []
                image = matches[0] if matches else None
            if image is None or image.suffix.lower() not in IMPORT_IMAGE_SUFFIXES:
                stats["unreadableImages"] += 1
                continue
            size = image_size(image)
            if size is None:
                stats["unreadableImages"] += 1
                continue
            items.append({"image": image, "width": size[0], "height": size[1], "boxes": boxes_by_image.get(entry.get("id"), [])})
    return items, stats


SPLIT_FOLDER_ROLES = {"train": "train", "valid": "valid", "val": "valid", "validation": "valid", "test": "test"}


def reco_split_source(source: Path) -> bool:
    """A dataset made by Reco Trainer: an "Export dataset" folder (metadata.json) or a copy of a
    project's own dataset/ folder (its COCO files say so). Both were split per video, so their
    train/valid/test folders are worth keeping on import - unlike most downloaded datasets, whose
    split is random and would put near-identical frames in training and test."""
    for metadata in (source / "metadata.json", source.parent / "metadata.json"):
        try:
            if metadata.is_file() and load_json(metadata).get("generator") == "Reco Trainer":
                return True
        except (OSError, ValueError, AttributeError):
            pass
    for coco in sorted(dataset_rglob(source, "_annotations.coco.json"))[:3]:
        try:
            if str((load_json(coco).get("info") or {}).get("description", "")).startswith("Local Reco Trainer dataset"):
                return True
        except (OSError, ValueError, AttributeError):
            pass
    return False


def split_role_of(image: Path, source: Path) -> str | None:
    try:
        parts = image.resolve().relative_to(source.resolve()).parts[:-1]
    except ValueError:
        return None
    roles = [SPLIT_FOLDER_ROLES[part.lower()] for part in parts if part.lower() in SPLIT_FOLDER_ROLES]
    return roles[-1] if roles else None


def dataset_format(source: Path) -> str:
    coco_present = any(
        path.suffix.lower() == ".json" and '"annotations"' in path.read_text(encoding="utf-8", errors="ignore")[:2_000_000]
        for path in sorted(dataset_rglob(source, "*.json"))[:50]
    )
    return "coco" if coco_present else "yolo"


def dataset_class_counts(source: Path) -> dict[str, int]:
    """Class name in the labels -> number of boxes, named exactly as import_labels meets them."""
    counts: dict[str, int] = defaultdict(int)
    if dataset_format(source) == "coco":
        for json_path in sorted(dataset_rglob(source, "*.json")):
            try:
                document = load_json(json_path)
            except (OSError, ValueError):
                continue
            if not (isinstance(document, dict) and all(isinstance(document.get(key), list) for key in ("images", "annotations", "categories"))):
                continue
            names = {item.get("id"): str(item.get("name", "")) for item in document["categories"] if isinstance(item, dict)}
            for annotation in document["annotations"]:
                if isinstance(annotation, dict):
                    category = annotation.get("category_id")
                    counts[names.get(category, f"class {category}")] += 1
        return dict(counts)
    class_names = yolo_class_names(source)
    for image in dataset_rglob(source, "*"):
        label_file = yolo_label_path(image) if image.suffix.lower() in IMPORT_IMAGE_SUFFIXES else None
        for line in label_file.read_text(encoding="utf-8", errors="replace").splitlines() if label_file else []:
            class_id = line.split()[0] if line.strip() else ""
            if class_id.isdigit():
                counts[class_names.get(int(class_id), f"class {int(class_id)}")] += 1
    return dict(counts)


def import_classes(args: argparse.Namespace) -> None:
    """The classes of a foreign model or dataset with a suggestion which of ours each one is, as JSON."""
    source = Path(args.source).expanduser().resolve()
    allowed = sport_categories(args.sport)
    result: dict[str, Any] = {"categories": allowed}
    if source.is_dir():
        counts = dataset_class_counts(source)
        result["classes"] = [{"name": name, "count": count} for name, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))]
    else:
        import onnx_info
        try:
            info = onnx_info.read(source)
        except (OSError, ValueError):
            raise SystemExit(localized(args.language, "Diese Datei ist kein lesbares ONNX-Modell.", "This file is not a readable ONNX model.", "Este archivo no es un modelo ONNX legible.", "Ce fichier n’est pas un modèle ONNX lisible."))
        if not onnx_info.has_nms_layout(info["outputs"]):
            raise SystemExit(localized(
                args.language,
                "Dieses Modell hat nicht das passende Format. Es muss ein YOLO-Modell sein, das mit eingebautem NMS exportiert wurde (Ausgabe 1 × N × 6).",
                "This model does not have the right format. It has to be a YOLO model exported with NMS built in (output 1 × N × 6).",
                "Este modelo no tiene el formato adecuado. Debe ser un modelo YOLO exportado con NMS integrado (salida 1 × N × 6).",
                "Ce modèle n’a pas le bon format. Il doit s’agir d’un modèle YOLO exporté avec NMS intégré (sortie 1 × N × 6).",
            ))
        result.update(inputSize=info["inputSize"], license=info["license"], classes=[{"name": name} for name in info["names"]])
    for item in result["classes"]:
        item["suggested"] = normalized_label_class(item["name"], allowed)
    print(json.dumps(result, ensure_ascii=False))


def parse_class_choice(text: str | None) -> dict[str, str]:
    """{"Basketball": "ball", "Fan": ""} - the user's answer for the classes of a dataset, "" = leave out."""
    try:
        choice = json.loads(text or "{}")
    except ValueError:
        choice = None
    if not isinstance(choice, dict):
        raise SystemExit("--class-choice must be a JSON object")
    return {str(name): str(category or "") for name, category in choice.items()}


def import_labels(args: argparse.Namespace) -> None:
    """Import YOLO-txt or COCO labelled images from a folder into the project.

    Images are copied to frames/imported/ and added as frames of one pseudo-video per
    import (split_frames treats these separately from real videos). A frame already in the project with the
    same file name only gets the labels. Re-importing the same image is skipped.
    With include_unlabelled (working folder) images without labels become frames to label.
    """
    project_root = Path(args.project).resolve()
    document = require_project(project_root, args.language)
    sport = str(document.get("sport", ""))
    allowed = sport_categories(sport)
    source = Path(args.source).expanduser().resolve()
    if not source.is_dir():
        raise SystemExit(localized(args.language, "Der Quellordner wurde nicht gefunden.", "The source folder was not found."))

    class_choice = parse_class_choice(getattr(args, "class_choice", ""))
    chosen = args.format if args.format != "auto" else dataset_format(source)
    include_unlabelled = bool(getattr(args, "include_unlabelled", False))
    if chosen == "coco":
        items, stats = parse_coco_labels(source)
    else:
        class_names = {**yolo_class_names(source), **parse_class_map(args.class_map)}
        if not class_names and not class_choice and not include_unlabelled:
            raise SystemExit(localized(
                args.language,
                "Keine Klassennamen gefunden. Eine data.yaml/classes.txt in den Ordner legen oder --class-map \"0=player,1=ball,2=referee\" angeben.",
                "No class names found. Put a data.yaml/classes.txt in the folder or pass --class-map \"0=player,1=ball,2=referee\".",
            ))
        items, stats = parse_yolo_labels(source, class_names)
    if include_unlabelled:
        labelled = {item["image"].resolve() for item in items}
        for image in sorted(path for path in dataset_rglob(source, "*") if path.suffix.lower() in IMPORT_IMAGE_SUFFIXES and path.is_file()):
            if image.resolve() in labelled:
                continue
            size = image_size(image)
            if size is None:
                stats["unreadableImages"] += 1
                continue
            items.append({"image": image, "width": size[0], "height": size[1], "boxes": [], "unlabelled": True})
        stats["imagesWithoutLabels"] = 0
    if not items:
        raise SystemExit(localized(args.language, "Keine Bilder mit Labels gefunden.", "No labelled images were found."))

    as_candidates = bool(args.candidates)
    keep_roles = reco_split_source(source)
    roles_kept: dict[str, int] = defaultdict(int)
    batch_id = "import-" + hashlib.sha256(source.name.encode("utf-8")).hexdigest()[:8]
    frames = document.setdefault("frames", [])
    by_name = {Path(str(frame.get("relativePath", ""))).name: frame for frame in frames}
    known_ids = {str(frame.get("id")) for frame in frames}
    by_id = {str(frame.get("id")): frame for frame in frames}
    target_dir = project_root / "frames" / "imported"
    skipped_classes: dict[str, int] = defaultdict(int)
    summary = {"imported": 0, "unlabelled": 0, "matched": 0, "duplicates": 0, "annotations": 0, "rolesSet": 0, "format": chosen}
    pending_copies: list[tuple[Path, Path]] = []

    for order, item in enumerate(items):
        if include_unlabelled and order % 50 == 0:
            print(f"RECO_PROGRESS {order} {len(items) * 2}", file=sys.stderr, flush=True)
        unlabelled = bool(item.get("unlabelled"))
        annotations: list[dict[str, Any]] = []
        for box in item["boxes"]:
            category = class_choice.get(str(box["class"]))
            if category is None:
                category = normalized_label_class(box["class"], allowed)
            if category not in allowed:
                skipped_classes[str(box["class"])] += 1
                continue
            x1, y1 = max(0.0, box["x1"]), max(0.0, box["y1"])
            x2, y2 = min(float(item["width"]), box["x2"]), min(float(item["height"]), box["y2"])
            if x2 - x1 < 1.0 or y2 - y1 < 1.0:
                stats["invalidLines"] += 1
                continue
            confidence = box.get("confidence")
            annotations.append({
                "id": str(uuid.uuid4()), "category": category,
                "x": x1, "y": y1, "width": x2 - x1, "height": y2 - y1,
                "confidence": float(confidence) if confidence is not None else (None if as_candidates else 1.0),
                "source": "auto" if as_candidates else "manual",
            })
        existing = by_name.get(item["image"].name)
        if existing is not None and not is_imported_frame(existing):
            if unlabelled or (existing.get("annotations") and not args.overwrite):
                summary["duplicates"] += 1
                continue
            existing["annotations"] = annotations
            existing["reviewStatus"] = "candidate" if as_candidates else "reviewed"
            summary["matched"] += 1
            summary["annotations"] += len(annotations)
            continue
        digest = sha256_file(item["image"])
        frame_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"imported:{digest}"))
        if frame_id in known_ids:
            summary["duplicates"] += 1
            # Imported before without its role (before 0.31.8): importing again sets it.
            role = split_role_of(item["image"], source) if keep_roles and not unlabelled else None
            earlier = by_id.get(frame_id)
            if role and earlier is not None and is_imported_frame(earlier) and earlier.get("split") not in dataset_split.ROLES:
                earlier["split"] = role
                roles_kept[role] += 1
                summary["rolesSet"] += 1
            continue
        known_ids.add(frame_id)
        safe_name = package_file_slug(item["image"].stem)[:60] + item["image"].suffix.lower()
        destination = target_dir / f"{digest[:10]}-{safe_name}"
        pending_copies.append((item["image"], destination))
        role = split_role_of(item["image"], source) if keep_roles and not unlabelled else None
        if role:
            roles_kept[role] += 1
        frames.append({
            "id": frame_id,
            "relativePath": f"frames/imported/{destination.name}",
            "videoID": batch_id,
            "videoName": source.name,
            "timestamp": float(order),
            "width": item["width"],
            "height": item["height"],
            "annotations": annotations,
            **({} if unlabelled else {"reviewStatus": "candidate" if as_candidates else "reviewed"}),
            **({"split": role} if role else {}),
        })
        summary["imported"] += 1
        summary["unlabelled"] += int(unlabelled)
        summary["annotations"] += len(annotations)

    if summary["imported"] or summary["matched"] or summary["rolesSet"]:
        target_dir.mkdir(parents=True, exist_ok=True)
        for copied, (source_file, destination) in enumerate(pending_copies):
            if include_unlabelled and copied % 50 == 0:
                print(f"RECO_PROGRESS {len(items) + copied * len(items) // len(pending_copies)} {len(items) * 2}", file=sys.stderr, flush=True)
            shutil.copy2(source_file, destination)
        backup = project_file(project_root).with_name("project.json.before-import")
        shutil.copy2(project_file(project_root), backup)
        document["updatedAt"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        atomic_json(project_file(project_root), document)
    summary.update({
        "roles": dict(roles_kept),
        "skippedClasses": dict(skipped_classes),
        "imagesWithoutLabels": stats["imagesWithoutLabels"],
        "invalidLines": stats["invalidLines"],
        "unreadableImages": stats["unreadableImages"],
    })
    emit(localized(
        args.language,
        f"Label-Import ({chosen}): {summary['imported']} neue Bilder, {summary['matched']} bestehende Frames beschriftet, "
        f"{summary['annotations']} Boxen, {summary['duplicates']} übersprungen (bereits vorhanden).",
        f"Label import ({chosen}): {summary['imported']} new images, {summary['matched']} existing frames labelled, "
        f"{summary['annotations']} boxes, {summary['duplicates']} skipped (already present).",
    ))
    if roles_kept:
        emit(localized(
            args.language,
            f"Datensatz aus Reco Trainer: Rollen übernommen ({roles_kept['train']} Training, {roles_kept['valid']} Validierung, {roles_kept['test']} Test).",
            f"Dataset from Reco Trainer: roles kept ({roles_kept['train']} training, {roles_kept['valid']} validation, {roles_kept['test']} test).",
            f"Conjunto de Reco Trainer: se conservaron los roles ({roles_kept['train']} entrenamiento, {roles_kept['valid']} validación, {roles_kept['test']} prueba).",
            f"Jeu de données de Reco Trainer : rôles conservés ({roles_kept['train']} entraînement, {roles_kept['valid']} validation, {roles_kept['test']} test).",
        ))
    if skipped_classes:
        emit(localized(
            args.language,
            "Nicht übernommene Klassen: " + ", ".join(f"{name} ({count})" for name, count in sorted(skipped_classes.items())),
            "Classes not imported: " + ", ".join(f"{name} ({count})" for name, count in sorted(skipped_classes.items())),
        ))
    print(json.dumps(summary, ensure_ascii=False))



def augment_scan(args: argparse.Namespace) -> None:
    """What the source folder holds; stops right away when annotations are missing."""
    import augment_studio
    try:
        images, classes = augment_studio.load_source(Path(args.source), args.language)
    except augment_studio.StudioError as error:
        raise SystemExit(str(error))
    print(json.dumps({"images": len(images), "classes": classes, "roles": augment_studio.default_roles(classes)}, ensure_ascii=False))


def augment_config(args: argparse.Namespace) -> dict[str, Any]:
    return json.loads((Path(args.work) / "config.json").read_text(encoding="utf-8"))


def augment_analyze(args: argparse.Namespace) -> None:
    import augment_studio
    project_root = Path(args.project).resolve()

    def make_masks():
        import teachers
        model_id = teachers.tier_plan(hardware_tier())["refiner"] or "sam2.1-hiera-small"
        return augment_studio.Sam2Masks(download_registry_model(project_root, model_id, args.language), detect_device())

    def make_inpaint():
        try:
            folder = download_registry_model(project_root, "lama-inpainting", args.language)
            lama = augment_studio.LamaInpaint(next(Path(folder).rglob("*.onnx")))
        except (ImportError, OSError, StopIteration, SystemExit) as error:
            emit(localized(args.language, f"Hinweis: LaMa nicht verfügbar ({error}), es wird mit OpenCV gefüllt.", f"Note: LaMa is not available ({error}), OpenCV fills the gaps instead."))
            return augment_studio.opencv_inpaint
        return lama

    try:
        analysis = augment_studio.analyze(Path(args.source), Path(args.work), augment_config(args), args.language, make_masks, make_inpaint)
    except augment_studio.StudioError as error:
        raise SystemExit(str(error))
    print(json.dumps({"sessions": len(analysis["sessions"]), "instances": len(analysis["instances"]), "dropped": analysis["dropped"]}, ensure_ascii=False))


def augment_generate(args: argparse.Namespace) -> None:
    import augment_studio
    config = augment_config(args)
    face_model = download_registry_model(Path(args.project).resolve(), "yunet-face", args.language) if config.get("anonymize") else None
    try:
        report = augment_studio.generate(Path(args.work), config, args.language, face_model=face_model)
    except augment_studio.StudioError as error:
        raise SystemExit(str(error))
    print(json.dumps(report, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reco Trainer local ML worker")
    commands = parser.add_subparsers(dest="command", required=True)

    scan_parser = commands.add_parser("augment-scan")
    scan_parser.add_argument("--source", required=True)
    scan_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    scan_parser.set_defaults(func=augment_scan)

    for name, handler in (("augment-analyze", augment_analyze), ("augment-generate", augment_generate)):
        studio_parser = commands.add_parser(name)
        studio_parser.add_argument("--project", required=True)
        studio_parser.add_argument("--source", required=True)
        studio_parser.add_argument("--work", required=True)
        studio_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
        studio_parser.set_defaults(func=handler)

    doctor_parser = commands.add_parser("doctor")
    doctor_parser.set_defaults(func=doctor)

    gpu_parser = commands.add_parser("gpu-diagnose")
    gpu_parser.add_argument("--out", required=True)
    gpu_parser.add_argument("--project")
    gpu_parser.add_argument("--context")
    gpu_parser.add_argument("--app-version", default="")
    gpu_parser.add_argument("--language", default="de", choices=["de", "en", "es", "fr"])
    gpu_parser.set_defaults(func=gpu_diagnose)

    refine_parser = commands.add_parser("refine-boxes")
    refine_parser.add_argument("--method", choices=["auto", "sam2", "opencv"], default="auto")
    refine_parser.add_argument("--tier", choices=["auto", "strong", "medium", "weak"], default="auto")
    refine_parser.add_argument("--project", required=True)
    refine_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    refine_parser.set_defaults(func=refine_boxes)

    train_parser = commands.add_parser("train")
    train_parser.add_argument("--project", required=True)
    train_parser.add_argument("--model", choices=[*MODEL_CLASSES, *yolo_training.VARIANTS], default="nano")
    train_parser.add_argument("--image-size", type=int, default=640, help="YOLO only: training and model input size")
    train_parser.add_argument("--resolution", type=int, default=0, help="RF-DETR only: larger input size (640, 768 or 896); 0 keeps the model's own")
    train_parser.add_argument("--epochs", type=int, default=20)
    train_parser.add_argument("--category", nargs="+")
    train_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    train_parser.add_argument("--fresh-start", action="store_true")
    train_parser.add_argument("--auto-epochs", action="store_true", help="train until the score stops improving")
    train_parser.add_argument("--patience", type=int, help="epochs without improvement before stopping")
    train_parser.add_argument("--no-tiles", action="store_true", help="train wide images only as a whole")
    train_parser.add_argument("--anonymize-fraction", type=float, default=0.0, help="share of training images whose heads are blurred (0-0.5)")
    train_parser.set_defaults(func=train)

    batch_parser = commands.add_parser("train-batch")
    batch_parser.add_argument("--project", required=True)
    batch_parser.add_argument("--models", required=True, help="comma-separated model sizes")
    batch_parser.add_argument("--epochs", type=int, default=100)
    batch_parser.add_argument("--auto-epochs", action="store_true")
    batch_parser.add_argument("--patience", type=int, default=10)
    batch_parser.add_argument("--fresh-start", action="store_true")
    batch_parser.add_argument("--sweep", action="store_true", help="find the best confidence of every model afterwards")
    batch_parser.add_argument("--anonymize-fraction", type=float, default=0.0)
    batch_parser.add_argument("--image-size", type=int, default=640, help="YOLO only")
    batch_parser.add_argument("--resolution", type=int, default=0, help="RF-DETR only: larger input size (640, 768 or 896)")
    batch_parser.add_argument("--rfdetr-python", help="interpreter for the RF-DETR models (AMD training environment)")
    batch_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    batch_parser.set_defaults(func=train_batch)

    keep_parser = commands.add_parser("keep-best", help="after a cancelled training: file the best checkpoint so far")
    keep_parser.add_argument("--project", required=True)
    keep_parser.add_argument("--model", choices=[*MODEL_CLASSES, *yolo_training.VARIANTS], required=True)
    keep_parser.add_argument("--since", type=float, default=0.0, help="only a checkpoint newer than this Unix time")
    keep_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    keep_parser.set_defaults(func=keep_best)

    sweep_parser = commands.add_parser("confidence-sweep")
    sweep_parser.add_argument("--project", required=True)
    sweep_parser.add_argument("--model", choices=[*MODEL_CLASSES, *yolo_training.VARIANTS], required=True)
    sweep_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    sweep_parser.set_defaults(func=confidence_sweep)

    hub_install_parser = commands.add_parser("hub-install")
    hub_install_parser.add_argument("--project", required=True)
    hub_install_parser.add_argument("--size", required=True)
    hub_install_parser.add_argument("--id", required=True)
    hub_install_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    hub_install_parser.set_defaults(func=hub_install)

    hub_share_parser = commands.add_parser("hub-share")
    hub_share_parser.add_argument("--project", required=True)
    hub_share_parser.add_argument("--package", required=True)
    hub_share_parser.add_argument("--name", required=True)
    hub_share_parser.add_argument("--description", default="")
    hub_share_parser.add_argument("--version", default="1.0.0")
    hub_share_parser.add_argument("--camera", required=True)
    hub_share_parser.add_argument("--venue", choices=["indoor", "outdoor"], required=True)
    hub_share_parser.add_argument("--games", type=int, required=True)
    hub_share_parser.add_argument("--trainer-version", required=True)
    hub_share_parser.add_argument("--rights-confirmed", action="store_true")
    hub_share_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    hub_share_parser.set_defaults(func=hub_share)

    export_parser = commands.add_parser("export")
    export_parser.add_argument("--project", required=True)
    export_parser.add_argument("--model", choices=MODEL_CLASSES, default="nano")
    export_parser.add_argument("--format", choices=["onnx", "coreml"], required=True)
    export_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    export_parser.set_defaults(func=export_model)

    reco_parser = commands.add_parser("export-reco")
    reco_parser.add_argument("--project", required=True)
    reco_parser.add_argument("--package", required=True)
    reco_parser.add_argument("--classes", default="ball")
    reco_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    reco_parser.add_argument("--output", default="", help="write this file instead of one in exports/reco")
    reco_parser.add_argument("--raw-scores", action="store_true", help="keep the model's own confidences instead of fitting them to Reco's 0.10 threshold")
    reco_parser.set_defaults(func=export_reco)

    view_parser = commands.add_parser("reco-view")
    for name in ("--left", "--right", "--calibration", "--folder"):
        view_parser.add_argument(name, required=True)
    view_parser.add_argument("--file", action="append", required=True, help="a model file made by export-reco")
    view_parser.add_argument("--mode", choices=list(reco_view.CONFIDENCE), default="field")
    view_parser.add_argument("--start", type=float, default=0.0)
    view_parser.add_argument("--length", type=float, default=25.0)
    view_parser.add_argument("--every", type=int, default=reco_view.EVERY)
    view_parser.add_argument("--offset", type=int, default=None)
    view_parser.add_argument("--ffmpeg", default="", help="compare the sound of both videos with this program")
    view_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    view_parser.set_defaults(func=watch_like_reco)

    package_parser = commands.add_parser("package")
    package_parser.add_argument("--project", required=True)
    package_parser.add_argument("--model", choices=MODEL_CLASSES, default="nano")
    package_parser.add_argument("--name", default="")
    package_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    package_parser.set_defaults(func=package_model)

    verify_parser = commands.add_parser("verify-package")
    verify_parser.add_argument("--file", required=True)
    verify_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    verify_parser.set_defaults(func=verify_model_package)

    install_parser = commands.add_parser("install-package")
    install_parser.add_argument("--project", required=True)
    install_parser.add_argument("--file", required=True)
    install_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    install_parser.set_defaults(func=install_model_package)

    install_onnx_parser = commands.add_parser("install-onnx")
    install_onnx_parser.add_argument("--project", required=True)
    install_onnx_parser.add_argument("--file", required=True, help="YOLO ONNX export with NMS built in (output 1 x N x 6)")
    install_onnx_parser.add_argument("--name", default="")
    install_onnx_parser.add_argument("--class-names", required=True, help='Reco class names in class-id order, e.g. "player,ball,referee"')
    install_onnx_parser.add_argument("--input-size", type=int, default=640, help="used only when the model has no fixed square input")
    install_onnx_parser.add_argument("--license", default="")
    install_onnx_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    install_onnx_parser.set_defaults(func=install_onnx_model)

    combine_parser = commands.add_parser("combine-models")
    combine_parser.add_argument("--project", required=True)
    combine_parser.add_argument("--member", action="append", required=True, help="packageID:category1,category2 - repeatable")
    combine_parser.add_argument("--name", default="")
    combine_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    combine_parser.set_defaults(func=combine_models)

    closely_parser = commands.add_parser("find-balls-closely")
    closely_parser.add_argument("--project", required=True)
    closely_parser.add_argument("--frames-dir", required=True)
    closely_parser.add_argument("--model", choices=MODEL_CLASSES, default="nano")
    closely_parser.add_argument("--package", default="", help="library package ID to use instead of the active model")
    closely_parser.add_argument("--threshold", type=float, default=0.08)
    closely_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    closely_parser.add_argument("--partial", default=None)
    closely_parser.set_defaults(func=find_balls_closely)

    simulate_parser = commands.add_parser("simulate-ball-tracking")
    simulate_parser.add_argument("--project", required=True)
    simulate_parser.add_argument("--frames-dir", required=True)
    simulate_parser.add_argument("--model", choices=MODEL_CLASSES, default="nano")
    simulate_parser.add_argument("--threshold", type=float, default=0.25)
    simulate_parser.add_argument("--package", default="", help="library package ID to use instead of the active model")
    simulate_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    simulate_parser.add_argument("--partial", default=None, help="file that receives every finished frame as a JSON line, for a cancelled run")
    simulate_parser.set_defaults(func=simulate_ball_tracking)

    gaps_parser = commands.add_parser("recover-ball-gaps")
    gaps_parser.add_argument("--project", required=True)
    gaps_parser.add_argument("--frames-dir", required=True)
    gaps_parser.add_argument("--requests", required=True, help="JSON file with the gap frames to look at again")
    gaps_parser.add_argument("--model", choices=MODEL_CLASSES, default="nano")
    gaps_parser.add_argument("--threshold", type=float, default=0.15)
    gaps_parser.add_argument("--package", default="", help="library package ID to use instead of the active model")
    gaps_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    gaps_parser.set_defaults(func=recover_ball_gaps)

    extra_parser = commands.add_parser("find-extra-balls")
    extra_parser.add_argument("--project", required=True)
    extra_parser.add_argument("--frames-dir", required=True)
    extra_parser.add_argument("--requests", required=True, help="JSON file with the images to check for further balls")
    extra_parser.add_argument("--model", choices=MODEL_CLASSES, default="nano")
    extra_parser.add_argument("--threshold", type=float, default=0.2)
    extra_parser.add_argument("--package", default="", help="library package ID to use instead of the active model")
    extra_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    extra_parser.set_defaults(func=find_extra_balls)

    list_models_parser = commands.add_parser("list-models")
    list_models_parser.add_argument("--project", required=True)
    list_models_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    list_models_parser.set_defaults(func=list_models)

    activate_model_parser = commands.add_parser("activate-model")
    activate_model_parser.add_argument("--project", required=True)
    activate_model_parser.add_argument("--package-id", required=True)
    activate_model_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    activate_model_parser.set_defaults(func=activate_model)

    rename_model_parser = commands.add_parser("rename-model")
    rename_model_parser.add_argument("--project", required=True)
    rename_model_parser.add_argument("--package-id", required=True)
    rename_model_parser.add_argument("--name", required=True)
    rename_model_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    rename_model_parser.set_defaults(func=rename_model)

    delete_model_parser = commands.add_parser("delete-model")
    delete_model_parser.add_argument("--project", required=True)
    delete_model_parser.add_argument("--package-id", required=True)
    delete_model_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    delete_model_parser.set_defaults(func=delete_model)

    benchmark_parser = commands.add_parser("benchmark")
    benchmark_parser.add_argument("--project", required=True)
    benchmark_parser.add_argument("--threshold", type=float, default=0.05)
    benchmark_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    benchmark_parser.set_defaults(func=benchmark)

    consistency_parser = commands.add_parser("consistency-check")
    consistency_parser.add_argument("--project", required=True)
    consistency_parser.add_argument("--iou", type=float, default=0.5, help="boxes of both detectors match from this IoU on")
    consistency_parser.add_argument("--threshold", type=float, default=0.35, help="confidence of the second detector")
    consistency_parser.add_argument("--vlm", action="store_true", help="let the local VLM look at flagged images and a sample")
    consistency_parser.add_argument("--vlm-model", default="qwen3.5-4b-vlm", choices=["qwen3.5-4b-vlm", "qwen3.5-9b-vlm"])
    consistency_parser.add_argument("--sample", type=float, default=0.05, help="share of unflagged images the VLM also checks")
    consistency_parser.add_argument("--teacher", choices=["auto", "nano", "small", "medium", "large"], default="auto")
    consistency_parser.add_argument("--tier", choices=["auto", "strong", "medium", "weak"], default="auto")
    consistency_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    consistency_parser.set_defaults(func=consistency_check)
    detect_parser = commands.add_parser("ml-label-detect")
    detect_parser.add_argument("--project", required=True)
    detect_parser.add_argument("--run", required=True)
    detect_parser.add_argument("--model", default="nano")
    detect_parser.add_argument("--categories", required=True, help="the classes chosen for this run, comma separated")
    detect_parser.add_argument("--thresholds", default="", help="minimum confidence per class as JSON")
    detect_parser.add_argument("--tier", default="auto")
    detect_parser.add_argument("--teacher", default="auto")
    detect_parser.add_argument("--final", action="store_true", help="no VLM follows: apply the squad limits now")
    detect_parser.add_argument("--ball-needs-model", action="store_true", help="a ball only SAM 3 finds is left out where the model knows the ball")
    detect_parser.add_argument("--language", default="de")
    detect_parser.set_defaults(func=ml_label_detect)

    verify_parser = commands.add_parser("ml-label-verify")
    verify_parser.add_argument("--project", required=True)
    verify_parser.add_argument("--run", required=True)
    verify_parser.add_argument("--vlm-model", choices=["qwen4-35b-a3b-vlm", "qwen3.6-35b-a3b-vlm", "qwen3.5-9b-vlm", "qwen3.5-4b-vlm"], default="qwen4-35b-a3b-vlm")
    verify_parser.add_argument("--offload-experts", action="store_true", help="keep the experts of a MoE VLM in system memory (small graphics cards)")
    verify_parser.add_argument("--categories", default="", help="the classes chosen for this run, comma separated; empty: all of the sport")
    verify_parser.add_argument("--language", default="de")
    verify_parser.set_defaults(func=ml_label_verify)

    suggest_parser = commands.add_parser("consistency-suggest")
    suggest_parser.add_argument("--project", required=True)
    suggest_parser.add_argument("--iou", type=float, default=0.5)
    suggest_parser.add_argument("--threshold", type=float, default=0.35)
    suggest_parser.add_argument("--teacher", choices=["auto", "nano", "small", "medium", "large"], default="auto")
    suggest_parser.add_argument("--tier", choices=["auto", "strong", "medium", "weak"], default="auto")
    suggest_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    suggest_parser.set_defaults(func=consistency_suggest)

    share_clean_parser = commands.add_parser("share-clean")
    share_clean_parser.add_argument("--project", required=True)
    share_clean_parser.add_argument("--hall", action="store_true", help="another hall, painted by FLUX")
    share_clean_parser.add_argument("--court", action="store_true", help="another court, painted by FLUX")
    share_clean_parser.add_argument("--players", action="store_true", help="invented players, only in the videos named by --adults")
    share_clean_parser.add_argument("--adults", default="[]", help="JSON list of video ids that show only adults, confirmed by a person")
    share_clean_parser.add_argument("--flux-python", default="")
    share_clean_parser.add_argument("--flux-folder", default="", help="where the FLUX model is or goes")
    share_clean_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    share_clean_parser.set_defaults(func=share_clean)

    export_dataset_parser = commands.add_parser("export-dataset")
    export_dataset_parser.add_argument("--project", required=True)
    export_dataset_parser.add_argument("--formats", default="yolo,coco", help="yolo, coco or both (comma-separated)")
    export_dataset_parser.add_argument("--draft", action="store_true", help="export the cleaned images a person approved (see share-clean)")
    export_dataset_parser.add_argument("--zip", action="store_true")
    export_dataset_parser.add_argument("--app-version", default="")
    export_dataset_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    export_dataset_parser.set_defaults(func=export_dataset)

    download_parser = commands.add_parser("download-models")
    download_parser.add_argument("--project", required=True)
    download_parser.add_argument("--ids", required=True, help="comma-separated ids from model_registry.json")
    download_parser.add_argument("--language", choices=["de", "en", "es", "fr"], default="de")
    download_parser.set_defaults(func=download_models)

    import_classes_parser = commands.add_parser("import-classes")
    import_classes_parser.add_argument("--source", required=True, help="ONNX model or folder with a labelled dataset")
    import_classes_parser.add_argument("--sport", required=True)
    import_classes_parser.add_argument("--language", default="de", choices=["de", "en", "es", "fr"])
    import_classes_parser.set_defaults(func=import_classes)

    import_labels_parser = commands.add_parser("import-labels")
    import_labels_parser.add_argument("--project", required=True)
    import_labels_parser.add_argument("--source", required=True, help="folder with images and YOLO-txt or COCO labels")
    import_labels_parser.add_argument("--format", choices=["auto", "yolo", "coco"], default="auto")
    import_labels_parser.add_argument("--class-map", default="", help='YOLO class ids, e.g. "0=player,1=ball,2=referee"')
    import_labels_parser.add_argument("--class-choice", default="", help='JSON, class name in the labels -> our class or "" to leave it out')
    import_labels_parser.add_argument("--candidates", action="store_true", help="import as unreviewed suggestions instead of reviewed labels")
    import_labels_parser.add_argument("--overwrite", action="store_true", help="replace labels of frames that already have some")
    import_labels_parser.add_argument("--include-unlabelled", action="store_true", help="also add images without labels as frames to label (working folder)")
    import_labels_parser.add_argument("--language", default="de", choices=["de", "en", "es", "fr"])
    import_labels_parser.set_defaults(func=import_labels)
    return parser


USER_ERROR_PREFIX = "RECO_USER_ERROR "
USER_ERROR_EXIT = 3


def stage(index: int, count: int, label: str) -> None:
    """Announce a step of a multi-step command; local_worker.py shows "Step 2/5: label"."""
    print(f"RECO_STAGE {index} {count} {label}", flush=True)


def hard_exit_after_work() -> bool:
    """A process in the AMD training environment on Windows (local_worker sets
    ROCM_SDK_TARGET_FAMILY only there). A tester's batch stopped after a finished step whose
    process never ended."""
    return os.name == "nt" and os.environ.get("ROCM_SDK_TARGET_FAMILY") == "custom"


def main() -> None:
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    # A cancel from the app sends SIGTERM to this process group. Turning it into SystemExit
    # lets every finally/except block run, so staging folders and partial files are removed.
    signal.signal(signal.SIGTERM, lambda _signum, _frame: sys.exit(143))
    args = build_parser().parse_args()
    try:
        args.func(args)
        if hard_exit_after_work():
            # Everything is written and flushed; skip the driver teardown that can keep the
            # process (and with it a batch training) from ending.
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
    except SystemExit as stop:
        if isinstance(stop.code, str):
            # A message for the user ("no flagged images", "no model yet"), not a crash: the app
            # shows it as it is and does not start a graphics card diagnosis.
            print(USER_ERROR_PREFIX + " ".join(stop.code.split()), flush=True)
            sys.exit(USER_ERROR_EXIT)
        raise


if __name__ == "__main__":
    main()
