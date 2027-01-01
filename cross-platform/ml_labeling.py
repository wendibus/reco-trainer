"""ML labeling: SAM 3, the own model and Qwen label images, and the majority decides (see label_vote).

"ML labeling" takes one video from a folder the user picks, a rectangle of the image the user
draws on a preview and a number of images: it extracts that many evenly spaced images, cuts
them to the rectangle (or keeps the whole image and only labels inside it) and lets SAM 3 draw
the boxes from short text prompts per class. The images land in the review queue like the ones
of "Extend dataset". SAM 3 runs in its own environment (sam3_venv) after the user accepted
Meta's SAM License; nothing is installed or downloaded before that.

Standard library only. Must never import local_worker, which runs as a script (__main__).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
import time
import uuid
from pathlib import Path

import field_geometry
import sam3_labeler
import vlm
from graphics_card import detect_nvidia_gpu_name, detected_tier, hardware_summary, nvidia_vram_gb
from project_store import load_project, model_library_snapshot, SPORT_CATEGORIES, tier_argument, trained_classes
from torch_setup import ensure_cuda_torch
from video_files import discover_videos, extract_frames_for_video, media_info, native_frame_extractor
from worker_base import (
    atomic_json,
    backup_project,
    ml_venv,
    OperationCancelled,
    raise_if_cancelled,
    shared_ml_env_dir,
    utc_now,
    venv_python_path,
)
from worker_run import find_ml_worker, run_logged, system_python
from worker_state import STATE, localized


BASE_DIR = Path(__file__).resolve().parent


ML_LABELING: dict = {"folder": None, "videos": []}
ML_LABELING_MAX_VIDEOS = 50
ML_LABELING_MAX_IMAGES = 500
SAM3_LABELER = BASE_DIR / "sam3_labeler.py"


def sam3_venv(root: Path) -> Path:
    shared = shared_ml_env_dir()
    return shared / "sam3-venv" if shared is not None else root / ".runtime" / "sam3-venv"


def sam3_license_file() -> Path | None:
    base = vlm.app_data_dir()
    return base / "sam3-license.json" if base is not None else None


def sam3_license_accepted() -> bool:
    path = sam3_license_file()
    if path is None:
        return bool(ML_LABELING.get("licenseAccepted"))
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("accepted") is True
    except (OSError, ValueError, AttributeError):
        return False


def remember_sam3_license() -> None:
    ML_LABELING["licenseAccepted"] = True
    path = sam3_license_file()
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(path, {"accepted": True, "license": "SAM License (Meta)", "acceptedAt": utc_now()})
    except OSError:
        pass


def sam3_ready(python: Path) -> bool:
    try:
        return subprocess.run([str(python), str(SAM3_LABELER), "check"], capture_output=True, timeout=300).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def ensure_sam3(root: Path) -> Path:
    """The Python of the SAM 3 environment, created and filled on first use."""
    venv = sam3_venv(root)
    python = venv_python_path(venv)
    gpu_name = detect_nvidia_gpu_name() if os.name == "nt" else None
    if python.is_file() and sam3_ready(python):
        if gpu_name:
            # An environment from an earlier run may hold a CPU build of torch (see below): repair it.
            ensure_cuda_torch(python)
        return python
    STATE.update(message=localized(
        "Installiere SAM 3 (einmalig, kann einige Minuten dauern) …", "Installing SAM 3 (once, may take a few minutes) …",
        "Instalando SAM 3 (una sola vez, puede tardar unos minutos) …", "Installation de SAM 3 (une seule fois, peut prendre quelques minutes) …",
    ))
    if not python.is_file():
        venv.parent.mkdir(parents=True, exist_ok=True)
        run_logged([str(system_python()), "-m", "venv", str(venv)])
    run_logged([str(python), "-m", "pip", "install", "--upgrade", "pip"])
    requirements = sam3_labeler.requirements()
    if gpu_name and "torch" in requirements:
        # As in "Set up ML": PyPI only has CPU builds of torch for Windows. cu128 runs on the
        # RTX 50 series (Blackwell), which cu121 cannot use.
        run_logged([str(python), "-m", "pip", "install", "torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cu128"])
        # Leave torch/torchvision out of the --upgrade below: PyPI's newer CPU build would replace
        # the CUDA build just installed.
        requirements = [package for package in requirements if package not in {"torch", "torchvision"}]
    run_logged([str(python), "-m", "pip", "install", "--upgrade", *requirements])
    if gpu_name:
        ensure_cuda_torch(python)  # safety net if a dependency still pulled in a CPU build
    if not sam3_ready(python):
        raise RuntimeError(localized(
            "SAM 3 konnte nicht eingerichtet werden. Details stehen im Protokoll.", "SAM 3 could not be set up. See the log for details.",
            "No se pudo configurar SAM 3. Los detalles están en el registro.", "SAM 3 n’a pas pu être installé. Voir le journal pour les détails.",
        ))
    return python


# Memory the second-check VLM needs on the graphics side (model + projector + some context), GB.
VLM_NEEDS_GB = {"qwen4-35b-a3b-vlm": 28.0, "qwen3.6-35b-a3b-vlm": 25.0, "qwen3.5-9b-vlm": 8.0, "qwen3.5-4b-vlm": 4.5}


def recommended_vlm_models(memory_gb: float | None = None, vram_gb: float | None = None, apple: bool | None = None) -> list[str]:
    """The VLM choices with the largest one that fits first. On Apple silicon the graphics part may
    use about 75 % of the unified memory; on other computers the card's own memory counts (a model
    that does not fit there would crawl on the CPU)."""
    if apple is None:
        apple = sys.platform == "darwin" and platform.machine() == "arm64"
    if apple:
        if memory_gb is None:
            memory_gb = hardware_summary().get("memoryGB")
        budget = float(memory_gb or 0) * 0.75
    else:
        budget = float((nvidia_vram_gb() if vram_gb is None else vram_gb) or 0)
    fitting = [model for model in sam3_labeler.VLM_MODELS if VLM_NEEDS_GB.get(model, 99) <= budget]
    rest = [model for model in sam3_labeler.VLM_MODELS if model not in fitting]
    return fitting + rest if fitting else ["qwen3.5-4b-vlm", *[model for model in sam3_labeler.VLM_MODELS if model != "qwen3.5-4b-vlm"]]


MOE_VLMS = {"qwen4-35b-a3b-vlm", "qwen3.6-35b-a3b-vlm"}


def vlm_needs_offload(model: str, vram_gb: float | None = None, apple: bool | None = None) -> bool:
    """A mixture-of-experts VLM on a graphics card that cannot hold it (e.g. 16 GB): run it with the
    experts in system memory instead of not at all. Apple silicon shares its memory, so never there."""
    if apple is None:
        apple = sys.platform == "darwin" and platform.machine() == "arm64"
    if apple or model not in MOE_VLMS:
        return False
    vram = nvidia_vram_gb() if vram_gb is None else vram_gb
    return bool(vram) and float(vram) < VLM_NEEDS_GB.get(model, 0)


def ml_labeling_extractors(root: Path) -> tuple[str | None, Path | None]:
    ffmpeg = shutil.which("ffmpeg")
    apple_extractor = native_frame_extractor(root) if not ffmpeg or not shutil.which("ffprobe") else None
    return ffmpeg, apple_extractor


def video_key(video: Path) -> str:
    return hashlib.sha256(str(video).encode("utf-8")).hexdigest()[:12]


def same_recording(first: str, second: str) -> bool:
    """Two names of what is probably one recording: "game.mov", "game.mp4", "game.converted.mp4"."""
    one, two = (Path(name).stem.casefold() for name in (first, second))
    return one == two or one.startswith(two + ".") or two.startswith(one + ".")


def video_list(project: dict) -> list[dict]:
    """The chosen videos. known: already in the project. twin: probably another copy of a video that
    is in the project or further up in the list - it can be added, but only on purpose."""
    frames = project.get("frames") or []
    known = {str(frame.get("videoID")) for frame in frames}
    names = {str(frame.get("videoName") or "") for frame in frames} - {""}
    result: list[dict] = []
    for index, (video, duration, width, height) in enumerate(ML_LABELING["videos"]):
        twin = next((name for name in sorted(names) if same_recording(name, video.name)), None) \
            or next((item["name"] for item in result if same_recording(item["name"], video.name) and abs(item["duration"] - duration) < 2), None)
        result.append({"index": index, "name": video.name, "folder": video.parent.name, "duration": duration, "width": width, "height": height, "known": video_key(video) in known, "twin": twin})
    return result


def add_videos_job(payload: dict) -> None:
    """Take images from the chosen videos (ML_LABELING) into the project, nothing else: they are
    labelled afterwards like every other image. Named as "Prepare working folder" names them."""
    written: list[Path] = []
    try:
        root = STATE.project_root
        if root is None or STATE.project is None:
            raise RuntimeError(localized("Zuerst ein Trainingsprojekt öffnen.", "Open a training project first.", "Primero abre un proyecto de entrenamiento.", "Ouvrez d’abord un projet d’entraînement."))
        known = {str(frame.get("videoID")) for frame in STATE.project.get("frames") or []}
        indices = payload.get("videos") if isinstance(payload.get("videos"), list) else []
        videos = [info for info in (ml_labeling_video(index) for index in dict.fromkeys(indices)) if video_key(info[0]) not in known]
        if not videos:
            raise RuntimeError(localized("Diese Videos sind schon im Projekt.", "These videos are already in the project.", "Estos vídeos ya están en el proyecto.", "Ces vidéos sont déjà dans le projet."))
        try:
            count = max(4, min(5000, int(payload.get("framesPerVideo") or 60)))
        except (TypeError, ValueError):
            count = 60
        parts = [video_part(payload.get("part"), duration, video.name) for video, duration, _width, _height in videos]
        STATE.update(operation="extracting", busy=True, progress=0.0, error=None, log=[], detail=None, stage=None)
        ffmpeg, apple_extractor = ml_labeling_extractors(root)
        frames_dir = root / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        started, total = time.time(), len(videos) * count
        new_frames: list[dict] = []
        for position, (video, duration, width, height) in enumerate(videos, start=1):
            raise_if_cancelled()
            done_before, key = len(new_frames), video_key(video)

            def report(done: int, position=position, video=video, done_before=done_before) -> None:
                STATE.update(progress=min(0.99, ((position - 1) * count + done) / total), detail={"phase": "extract", "videoIndex": position, "videoCount": len(videos), "videoName": video.name, "framesDone": done_before + done, "framesTarget": total, "startedAt": started})

            start, end = parts[position - 1]
            section = even_section(start, max(end - start, 1.0), count)
            STATE.update(message=localized(f"Hole Bilder aus {video.name}", f"Taking images from {video.name}", f"Extrayendo imágenes de {video.name}", f"Extraction des images de {video.name}"))
            report(0)
            try:
                generated, rate, out_width, out_height = extract_frames_for_video(
                    video, duration, width, height, count, frames_dir, key, ffmpeg, apple_extractor,
                    localized("Bildextraktion fehlgeschlagen", "Image extraction failed", "La extracción de imágenes falló", "L’extraction des images a échoué"),
                    on_frames=report, section=section,
                )
            finally:
                written += frames_dir.glob(f"{key}-*.jpg")
            new_frames += [{
                "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{key}:{index}")), "relativePath": f"frames/{path.name}", "videoID": key, "videoName": video.name,
                "timestamp": min(section[0] + (index - 1) / rate, duration), "width": out_width, "height": out_height, "annotations": [],
            } for index, path in enumerate(generated, start=1)]
        raise_if_cancelled()
        if not new_frames:
            raise RuntimeError(localized("Aus den Videos ließen sich keine Bilder lesen.", "No images could be read from the videos.", "No se pudieron leer imágenes de los vídeos.", "Aucune image n’a pu être lue dans les vidéos."))
        backup_project(root, "videos")
        project = load_project(root) or STATE.project
        project["frames"] = [*project.get("frames", []), *new_frames]
        project.setdefault("videoSources", {}).update({video_key(info[0]): str(info[0]) for info in videos})
        project["updatedAt"] = utc_now()
        atomic_json(root / "project.json", project)
        written = []
        STATE.update(project=project, operation="ready", busy=False, progress=1.0, detail=None, message=localized(
            f"{len(new_frames)} Bilder aus {len(videos)} Videos hinzugefügt.", f"{len(new_frames)} images from {len(videos)} videos added.",
            f"{len(new_frames)} imágenes de {len(videos)} vídeos añadidas.", f"{len(new_frames)} images de {len(videos)} vidéos ajoutées.",
        ))
    except OperationCancelled:
        STATE.update(operation="cancelled", busy=False, progress=0.0, detail=None, error=None, message=localized(
            "Abgebrochen. Das Projekt ist unverändert.", "Cancelled. The project is unchanged.", "Cancelado. El proyecto no ha cambiado.", "Annulé. Le projet est inchangé.",
        ))
    except Exception as error:
        STATE.append_log(str(error))
        STATE.update(operation="error", busy=False, detail=None, error=str(error), message=localized(
            "Videos konnten nicht hinzugefügt werden.", "The videos could not be added.", "No se pudieron añadir los vídeos.", "Les vidéos n’ont pas pu être ajoutées.",
        ))
    finally:
        for path in written:
            path.unlink(missing_ok=True)


def find_video_source(project: dict, video_id: str, working_folder: Path | None) -> Path | None:
    """The file of a video in the project, if it is still where it was. Only its key is in the images;
    the place is in videoSources since 0.39, earlier projects are searched in the working folder."""
    remembered = (project.get("videoSources") or {}).get(video_id)
    if remembered and Path(remembered).is_file():
        return Path(remembered)
    if working_folder is None or not working_folder.is_dir():
        return None
    return next((video for video in discover_videos(working_folder) if video_key(video) == video_id), None)


def video_frames(project: dict, video_id: str) -> list[dict]:
    """The images of a video that more images can be added to: not an import and not a cut-out."""
    frames = [frame for frame in project.get("frames") or [] if str(frame.get("videoID")) == video_id]
    if not frames or video_id.startswith("import-") or any((frame.get("mlLabeling") or {}).get("crop") for frame in frames):
        raise RuntimeError(localized("Aus diesem Eintrag lassen sich keine weiteren Bilder holen.", "No more images can be taken from this entry.", "No se pueden extraer más imágenes de esta entrada.", "Impossible d’extraire d’autres images de cette entrée."))
    return frames


def check_same_video(project: dict, video_id: str, video: Path, root: Path) -> None:
    """A file picked by hand has to be the video the images came from: same size, long enough."""
    frames = video_frames(project, video_id)
    _ffmpeg, apple_extractor = ml_labeling_extractors(root)
    duration, width, height = media_info(video, apple_extractor)
    if (width, height) != (frames[0].get("width"), frames[0].get("height")) or duration + 1 < max(float(frame.get("timestamp") or 0) for frame in frames):
        raise RuntimeError(localized(
            f"{video.name} ist ein anderes Video: Bildgröße oder Länge passen nicht.", f"{video.name} is a different video: image size or length do not match.",
            f"{video.name} es otro vídeo: el tamaño o la duración no coinciden.", f"{video.name} est une autre vidéo : la taille ou la durée ne correspondent pas.",
        ))


def video_part(part: object, duration: float, name: str) -> tuple[float, float]:
    """(start, end) in seconds of the stretch asked for: {"from": s, "to": s}.
    Without one, the whole video. One part counts for videos of different lengths, so it is cut to fit."""
    asked = part if isinstance(part, dict) else {}

    def number(key: str) -> float | None:
        value = asked.get(key)
        return float(value) if isinstance(value, (int, float)) and math.isfinite(value) and value >= 0 else None

    start, end = number("from"), number("to")
    start, end = start or 0.0, duration if end is None else min(end, duration)
    if (start or end < duration) and end - start < 1:
        raise RuntimeError(localized(
            f"Der gewählte Teil liegt außerhalb von {name}.", f"The chosen part lies outside {name}.",
            f"La parte elegida queda fuera de {name}.", f"La partie choisie est en dehors de {name}.",
        ))
    return start, end


def moments_between(taken: list[float], duration: float, count: int, closed: tuple[float, float] | None = None, within: tuple[float, float] | None = None) -> list[float]:
    """`count` new moments of a video, each in the middle of the widest gap left. closed: a stretch
    that belongs to the independent test; nothing for training may come from there.
    within: (start, end) when only that part of the video is asked for."""
    low, high = within or (0.0, duration)
    edges = sorted({low, *(min(max(moment, low), high) for moment in taken), high})
    gaps = [(b - a, a, b) for a, b in zip(edges, edges[1:]) if not (closed and a < closed[1] and b > closed[0])]
    moments: list[float] = []
    while gaps and len(moments) < count:
        width, start, end = max(gaps)
        if width < 0.4:
            break
        gaps.remove((width, start, end))
        middle = (start + end) / 2
        moments.append(middle)
        gaps += [(middle - start, start, middle), (end - middle, middle, end)]
    return sorted(moments)


def more_images_job(payload: dict) -> None:
    written: list[Path] = []
    try:
        root, video_id, video = STATE.project_root, str(payload["videoID"]), Path(str(payload["video"]))
        project = load_project(root) if root is not None else None
        if root is None or project is None:
            raise RuntimeError(localized("Zuerst ein Trainingsprojekt öffnen.", "Open a training project first.", "Primero abre un proyecto de entrenamiento.", "Ouvrez d’abord un projet d’entraînement."))
        earlier = video_frames(project, video_id)
        try:
            count = max(1, min(1000, int(payload.get("count") or 30)))
        except (TypeError, ValueError):
            count = 30
        STATE.update(operation="extracting", busy=True, progress=0.0, error=None, log=[], detail=None, stage=None, message=localized(f"Hole Bilder aus {video.name}", f"Taking images from {video.name}", f"Extrayendo imágenes de {video.name}", f"Extraction des images de {video.name}"))
        ffmpeg, apple_extractor = ml_labeling_extractors(root)
        duration, width, height = media_info(video, apple_extractor)
        test = [float(frame.get("timestamp") or 0) for frame in earlier if frame.get("heldOut")]
        all_test = len(test) == len(earlier)
        closed = (min(test) - 5, max(test) + 5) if test and not all_test else None
        moments = moments_between([float(frame.get("timestamp") or 0) for frame in earlier], duration, count, closed, video_part(payload.get("part"), duration, video.name))
        if not moments:
            raise RuntimeError(localized("In diesem Video ist kein Platz für weitere Bilder: Sie lägen zu dicht beieinander.", "There is no room for more images in this video: they would be too close together.", "No caben más imágenes en este vídeo: estarían demasiado juntas.", "Plus de place pour d’autres images dans cette vidéo : elles seraient trop proches."))
        name, started, tag = str(earlier[0].get("videoName") or video.name), time.time(), uuid.uuid4().hex[:6]
        new_frames: list[dict] = []
        for index, moment in enumerate(moments):
            raise_if_cancelled()
            STATE.update(progress=min(0.99, index / len(moments)), detail={"phase": "extract", "videoIndex": 1, "videoCount": 1, "videoName": name, "framesDone": index, "framesTarget": len(moments), "startedAt": started})
            prefix = f"{video_id}-{tag}-{index:04d}"
            generated, _rate, out_width, out_height = extract_frames_for_video(
                video, duration, width, height, 1, root / "frames", prefix, ffmpeg, apple_extractor,
                localized("Bildextraktion fehlgeschlagen", "Image extraction failed", "La extracción de imágenes falló", "L’extraction des images a échoué"),
                section=(moment, 1.0, 1.0),
            )
            written += generated
            new_frames += [{
                "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"{prefix}:1")), "relativePath": f"frames/{path.name}", "videoID": video_id, "videoName": name,
                "timestamp": moment, "width": out_width, "height": out_height, "annotations": [],
                **({"heldOut": True, "reviewStatus": "candidate"} if all_test else {}),
            } for path in generated]
        raise_if_cancelled()
        if not new_frames:
            raise RuntimeError(localized("Aus dem Video ließen sich keine Bilder lesen.", "No images could be read from the video.", "No se pudieron leer imágenes del vídeo.", "Aucune image n’a pu être lue dans la vidéo."))
        backup_project(root, "mehr-bilder")
        project = load_project(root) or project
        frames = project.get("frames") or []
        own = sorted([frame for frame in frames if str(frame.get("videoID")) == video_id] + new_frames, key=lambda frame: float(frame.get("timestamp") or 0))
        first = next((position for position, frame in enumerate(frames) if str(frame.get("videoID")) == video_id), len(frames))
        others = [frame for frame in frames[first:] if str(frame.get("videoID")) != video_id]
        project["frames"] = [*frames[:first], *own, *others]
        project.setdefault("videoSources", {})[video_id] = str(video)
        project["updatedAt"] = utc_now()
        atomic_json(root / "project.json", project)
        written = []
        STATE.update(project=project, operation="ready", busy=False, progress=1.0, detail=None, message=localized(
            f"{len(new_frames)} Bilder aus {name} hinzugefügt.", f"{len(new_frames)} images from {name} added.",
            f"{len(new_frames)} imágenes de {name} añadidas.", f"{len(new_frames)} images de {name} ajoutées.",
        ))
    except OperationCancelled:
        STATE.update(operation="cancelled", busy=False, progress=0.0, detail=None, error=None, message=localized(
            "Abgebrochen. Das Projekt ist unverändert.", "Cancelled. The project is unchanged.", "Cancelado. El proyecto no ha cambiado.", "Annulé. Le projet est inchangé.",
        ))
    except Exception as error:
        STATE.append_log(str(error))
        STATE.update(operation="error", busy=False, detail=None, error=str(error), message=localized(
            "Es konnten keine Bilder geholt werden.", "No images could be taken.", "No se pudieron extraer imágenes.", "Aucune image n’a pu être extraite.",
        ))
    finally:
        for path in written:
            path.unlink(missing_ok=True)


def active_model_summary(root: Path) -> dict | None:
    """Name and size of the active model in the library, so the dialog can say which model labels."""
    try:
        library = model_library_snapshot(root)
    except Exception:
        return None
    active = next((item for item in library.get("packages") or [] if item.get("packageID") == library.get("activePackageID")), None)
    if not active:
        return None
    return {"name": active.get("displayName") or active.get("packageID"), "size": active.get("modelSize")}


def ml_labeling_info() -> dict:
    """What the labeling dialog offers: the chosen videos (if any), the images already in the project,
    the classes, and which of the three methods this computer and project have."""
    root, project = STATE.project_root, STATE.project
    if root is None or project is None:
        raise RuntimeError(localized("Zuerst ein Trainingsprojekt öffnen.", "Open a training project first.", "Primero abre un proyecto de entrenamiento.", "Ouvrez d’abord un projet d’entraînement."))
    sport = str(project.get("sport") or "basketball")
    frames = [frame for frame in project.get("frames") or [] if not frame.get("emptyConfirmed")]
    trained = trained_classes(root, project)
    return {
        "activeModel": active_model_summary(root),
        "folder": str(ML_LABELING["folder"] or ""),
        "videos": video_list(project),
        "images": {
            "all": len(frames), "unlabelled": sum(1 for frame in frames if not frame.get("annotations")),
            "candidates": sum(1 for frame in frames if frame.get("reviewStatus") == "candidate"),
        },
        "trainedClasses": [name for name in SPORT_CATEGORIES.get(sport, SPORT_CATEGORIES["basketball"]) if name in trained], "tier": detected_tier(),
        "categories": list(SPORT_CATEGORIES.get(sport, SPORT_CATEGORIES["basketball"])),
        "prompts": sam3_labeler.default_prompts(sport),
        "backend": sam3_labeler.backend_name(), "model": sam3_labeler.model_id(),
        "models": {"accurate": sam3_labeler.model_id(quality="accurate"), "sam3": sam3_labeler.model_id(quality="sam3"), "fast": sam3_labeler.model_id(quality="fast")},
        "thresholds": sam3_labeler.default_thresholds(list(SPORT_CATEGORIES.get(sport, SPORT_CATEGORIES["basketball"]))),
        "vlmModels": recommended_vlm_models(), "squadLimits": sam3_labeler.squad_limits(sport), "mlReady": venv_python_path(ml_venv(root)).is_file(),
        "licenseAccepted": sam3_license_accepted(), "licenseUrl": sam3_labeler.LICENSE_URL,
        "maxImages": ML_LABELING_MAX_IMAGES, "projectCreated": not (project.get("frames") or []),
    }


def ml_labeling_video(index: object) -> tuple[Path, float, int, int]:
    try:
        video, duration, width, height = ML_LABELING["videos"][int(index)]
    except (TypeError, ValueError, IndexError):
        raise RuntimeError(localized("Bitte zuerst einen Ordner mit einem Video wählen.", "Choose a folder with a video first.", "Primero elige una carpeta con un vídeo.", "Choisissez d’abord un dossier contenant une vidéo.")) from None
    if not video.is_file():
        raise RuntimeError(localized(f"Das Video ist nicht mehr vorhanden: {video.name}", f"The video is no longer there: {video.name}", f"El vídeo ya no está: {video.name}", f"La vidéo n’est plus là : {video.name}"))
    return video, duration, width, height


def ml_labeling_preview(index: object, position: object) -> Path:
    """One full-resolution image of the video at position (0..1 of its length), cached."""
    root = STATE.project_root
    if root is None:
        raise RuntimeError("no project")
    video, duration, width, height = ml_labeling_video(index)
    try:
        share = min(0.98, max(0.0, float(position)))
    except (TypeError, ValueError):
        share = 0.5
    folder = root / ".runtime" / "ml-labeling"
    folder.mkdir(parents=True, exist_ok=True)
    prefix = f"preview-{int(index)}-{int(share * 1000):04d}"
    existing = sorted(folder.glob(f"{prefix}-*.jpg"))
    if existing:
        return existing[0]
    ffmpeg, apple_extractor = ml_labeling_extractors(root)
    generated, *_rest = extract_frames_for_video(
        video, duration, width, height, 1, folder, prefix, ffmpeg, apple_extractor,
        localized("Vorschau fehlgeschlagen", "Preview failed", "La vista previa falló", "L’aperçu a échoué"),
        section=(share * duration, max(1.0, min(2.0, duration - share * duration)), 1.0),
    )
    if not generated:
        raise RuntimeError(localized("Aus dem Video ließ sich kein Bild lesen.", "No image could be read from the video.", "No se pudo leer ninguna imagen del vídeo.", "Aucune image n’a pu être lue dans la vidéo."))
    return generated[0]


def restore_ml_mark(frame: dict) -> None:
    """Takes back this run's mark on an image that was in the project before."""
    previous = (frame.pop("mlLabeling", None) or {}).get("previous")
    if previous:
        frame["mlLabeling"] = previous


def mark_existing_frames(project: dict, run: str, categories: list[str], scope: str, info: dict, only: set[str] | None = None) -> int:
    """Puts images of the project into a labeling run. Skipped: images the user confirmed as empty and
    those that already have every chosen class. only: ids of the images to take. Returns how many images take part."""
    count = 0
    for frame in project.get("frames", []):
        annotations = frame.get("annotations") or []
        if (only is not None and frame.get("id") not in only) or frame.get("emptyConfirmed") or (scope == "unlabelled" and annotations) or (scope == "candidates" and frame.get("reviewStatus") != "candidate"):
            continue
        if set(categories) <= {annotation.get("category") for annotation in annotations}:
            continue
        outline = (field_geometry.geometry_for(project, field_geometry.video_key(frame)) or {}).get("corners") or []
        previous = {key: value for key, value in (frame.get("mlLabeling") or {}).items() if key != "previous"}
        frame["mlLabeling"] = {
            **info, "run": run, "existing": True, "region": None, "crop": False,
            **({"outline": outline} if len(outline) >= 4 else {}), **({"previous": previous} if previous else {}),
        }
        count += 1
    return count


def drop_unfinished_ml_frames(root: Path, run: str, prefix: str) -> int:
    """After a cancel or an error: keep what is finished, remove the rest of this run. Images that were
    in the project before the run are the user's: they only lose the mark of this run."""
    project = load_project(root)
    kept = 0
    if project is not None:
        frames = []
        for frame in project.get("frames", []):
            info = frame.get("mlLabeling") or {}
            if info.get("run") == run and not info.get("done") and info.get("existing"):
                restore_ml_mark(frame)
                frames.append(frame)
                continue
            if info.get("run") == run and not info.get("done"):
                (root / frame["relativePath"]).unlink(missing_ok=True)
                continue
            if info.get("run") == run:
                kept += 1
            frames.append(frame)
        project["frames"] = frames
        project["updatedAt"] = utc_now()
        atomic_json(root / "project.json", project)
        STATE.update(project=project)
    known = {frame.get("relativePath") for frame in (project or {}).get("frames", [])}
    for path in (root / "frames").glob(f"{prefix}*.jpg"):
        if f"frames/{path.name}" not in known:
            path.unlink(missing_ok=True)
    return kept


def test_images(count: int) -> int:
    """How many independent test images to make next to `count` training images: a fifth, at least
    10 (fewer give no stable benchmark) and at most 150 (more only cost review time)."""
    return max(10, min(150, round(count * 0.2))) if count > 0 else 0


def even_section(start: float, length: float, count: int) -> tuple[float, float, float]:
    """`count` images evenly spread over a part of a video, each near the middle of its share: the
    very first picture of a video is often black or a title. (0.4, not 0.5: ffmpeg's fps filter rounds
    and would drop the last image.)"""
    rate = count / length
    return start + 0.4 / rate, length - 0.4 / rate, rate


def ml_labeling_plan(chosen: list[tuple], count: int, tests: int) -> list[dict]:
    """What to extract from which video. Training images are spread over the videos by length.
    Test images come from a video of their own when there are two or more (the last one chosen),
    otherwise from the last 15 % of the single video, after a gap, so they show other scenes."""
    plan: list[dict] = []
    if tests and len(chosen) >= 2:
        train_videos, test_video = chosen[:-1], chosen[-1]
        plan.append({"video": test_video, "count": tests, "role": "test", "section": even_section(0.0, max(test_video[1], 1.0), tests)})
    else:
        train_videos, test_video = chosen, None
    total = sum(max(item[1], 1.0) for item in train_videos)
    remaining = count
    for position, item in enumerate(train_videos):
        share = remaining if position == len(train_videos) - 1 else max(1, round(count * max(item[1], 1.0) / total))
        share = min(share, remaining)
        remaining -= share
        if share <= 0:
            continue
        entry = {"video": item, "count": share, "role": "train", "section": even_section(0.0, max(item[1], 1.0), share)}
        if tests and test_video is None:
            duration = max(item[1], 1.0)
            entry["section"] = even_section(0.0, duration * 0.8, share)
        plan.append(entry)
    if tests and test_video is None and train_videos:
        item = train_videos[0]
        duration = max(item[1], 1.0)
        start, length = duration * 0.85, duration * 0.15
        plan.append({"video": item, "count": tests, "role": "test", "section": even_section(start, length, tests)})
    return [entry for entry in plan if entry["count"] > 0]


def labeling_summary_text(summary: dict, language: str) -> str:
    """One line per method at the end of a labeling run: what was used and how long it took."""
    german = language == "de"
    lines = []
    if summary.get("sam3"):
        item = summary["sam3"]
        lines.append(f"SAM 3 ({item['model']}): {item.get('secondsPerImage')} s/" + ("Bild" if german else "image") + f", {item['minutes']} min")
    if summary.get("model"):
        item = summary["model"]
        for detector in item.get("detectors") or [{}]:
            lines.append(("Modell " if german else "Model ") + f"{item.get('name')} ({', '.join(detector.get('classes') or [])}): {detector.get('provider', '?')}, "
                         + ("Kacheln " if german else "tiles ") + f"{detector.get('tile', '?')} px, {detector.get('secondsPerImage', '?')} s/" + ("Bild" if german else "image"))
    if summary.get("vlm"):
        item = summary["vlm"]
        lines.append(f"Qwen ({item['model']}): {item.get('checked')} " + ("geprüft" if german else "checked") + f", {item.get('removed')} "
                     + ("entfernt" if german else "removed") + f", {item['minutes']} min")
    thresholds = ", ".join(f"{name} {value:.2f}" for name, value in (summary.get("thresholds") or {}).items())
    lines.append(("Schwellen: " if german else "Thresholds: ") + thresholds)
    return "\n".join(lines)


def ml_labeling_job(payload: dict, stages_before: int = 0) -> None:
    """The labeling run: SAM 3 and/or the own model, then Qwen. stages_before: steps the job already
    did (extending the dataset extracts its images first)."""
    run = uuid.uuid4().hex[:8]
    prefix = ""
    root = STATE.project_root
    try:
        project = STATE.project
        if root is None or project is None:
            raise RuntimeError(localized("Zuerst ein Trainingsprojekt öffnen.", "Open a training project first.", "Primero abre un proyecto de entrenamiento.", "Ouvrez d’abord un projet d’entraînement."))
        # "project": label images that are already there; otherwise new ones from the chosen videos.
        existing = payload.get("source") == "project"
        chosen = []
        width = height = 0
        if not existing:
            indices = payload.get("videos") if isinstance(payload.get("videos"), list) and payload.get("videos") else [payload.get("video", 0)]
            for index in dict.fromkeys(indices):
                chosen.append(ml_labeling_video(index))
            _video, _duration, width, height = chosen[0]
        methods = [name for name in ("sam3", "model") if name in (payload.get("methods") or ["sam3"])]
        if not methods:
            raise RuntimeError(localized("Mindestens SAM 3 oder das eigene Modell auswählen.", "Select SAM 3 or your own model, at least one.", "Selecciona al menos SAM 3 o tu propio modelo.", "Sélectionnez au moins SAM 3 ou votre propre modèle."))
        sport = str(project.get("sport") or "basketball")
        allowed = SPORT_CATEGORIES.get(sport, SPORT_CATEGORIES["basketball"])
        categories = [str(item) for item in payload.get("categories") or [] if str(item) in allowed]
        if not categories:
            raise RuntimeError(localized("Mindestens eine Klasse auswählen.", "Select at least one class.", "Selecciona al menos una clase.", "Sélectionnez au moins une classe."))
        prompts_in = payload.get("prompts") if isinstance(payload.get("prompts"), dict) else {}
        prompts = {category: [str(text).strip()[:80] for text in (prompts_in.get(category) or []) if str(text).strip()][:4] for category in categories}
        polygon = None if existing else sam3_labeler.clean_polygon(payload.get("polygon"), width, height)
        region_in = payload.get("region") or {}

        def polygon_for(info: tuple) -> list[tuple[float, float]] | None:
            _video, _duration, video_width, video_height = info
            sx, sy = video_width / max(width, 1), video_height / max(height, 1)
            return [(px * sx, py * sy) for px, py in polygon] if polygon else None

        def region_for(info: tuple) -> tuple[int, int, int, int]:
            """The drawn area applies to every chosen video (a fixed camera); a video of another
            size gets it scaled."""
            _video, _duration, video_width, video_height = info
            sx, sy = video_width / max(width, 1), video_height / max(height, 1)
            if polygon:
                return 0, 0, video_width, video_height  # the area says where people stand; the image stays whole
            return sam3_labeler.clamp_region([float(region_in.get("x") or 0) * sx, float(region_in.get("y") or 0) * sy, float(region_in.get("width") or width) * sx, float(region_in.get("height") or height) * sy], video_width, video_height)
        try:
            count = max(1, min(ML_LABELING_MAX_IMAGES, int(payload.get("count") or 20)))
            threshold = min(0.95, max(0.05, float(payload.get("threshold") or 0.3)))
        except (TypeError, ValueError):
            count, threshold = 20, 0.3
        crop = bool(payload.get("crop", True)) and not polygon
        quality = payload.get("quality") if payload.get("quality") in {"accurate", "sam3", "fast"} else "accurate"
        tile_all = bool(payload.get("tileAll", True))
        thresholds_in = payload.get("thresholds") if isinstance(payload.get("thresholds"), dict) else {}
        thresholds = {}
        for category in categories:
            try:
                thresholds[category] = min(0.95, max(0.05, float(thresholds_in.get(category, sam3_labeler.DEFAULT_THRESHOLDS.get(category, threshold)))))
            except (TypeError, ValueError):
                thresholds[category] = sam3_labeler.DEFAULT_THRESHOLDS.get(category, threshold)
        limits = sam3_labeler.clean_limits(payload.get("limits"), categories) if payload.get("fullField") else {}
        vlm_check = bool(payload.get("vlmCheck"))
        vlm_model = payload.get("vlmModel") if payload.get("vlmModel") in sam3_labeler.VLM_MODELS else sam3_labeler.VLM_MODELS[0]
        steps = stages_before + ("sam3" in methods) * 2 + ("model" in methods) + (not existing) + vlm_check
        step = stages_before

        def next_stage(german: str, english: str, spanish: str, french: str, **values) -> None:
            nonlocal step
            step += 1
            STATE.update(**{"progress": 0.0, "detail": None, "stage": {"index": step, "count": steps, "label": localized(german, english, spanish, french)}, **values})

        ml_python = venv_python_path(ml_venv(root))
        if (vlm_check or "model" in methods) and not ml_python.is_file():
            raise RuntimeError(localized(
                "Für das eigene Modell und die Prüfung mit Qwen zuerst „ML einrichten“ anklicken.", "For your own model and the check with Qwen, click “Set up ML” first.",
                "Para tu propio modelo y la revisión con Qwen, pulsa primero «Configurar ML».", "Pour votre propre modèle et la vérification avec Qwen, cliquez d’abord sur « Configurer le ML ».",
            ))
        if payload.get("licenseAccepted") is True:
            remember_sam3_license()
        if "sam3" in methods and not sam3_license_accepted():
            raise RuntimeError(localized(
                "Für SAM 3 zuerst der SAM License von Meta zustimmen.", "Accept Meta’s SAM License first to use SAM 3.",
                "Acepta primero la SAM License de Meta para usar SAM 3.", "Acceptez d’abord la SAM License de Meta pour utiliser SAM 3.",
            ))

        STATE.update(operation="ml-labeling", busy=True, progress=0.0, error=None, log=[], detail=None, stage=None,
                     message=localized("Labeling wird vorbereitet …", "Preparing labeling …", "Preparando el etiquetado …", "Préparation de l’annotation …"))
        python = None
        if "sam3" in methods:
            next_stage("SAM 3 vorbereiten", "Prepare SAM 3", "Preparar SAM 3", "Préparer SAM 3",
                       message=localized("Prüfe SAM 3 …", "Checking SAM 3 …", "Comprobando SAM 3 …", "Vérification de SAM 3 …"))
            python = ensure_sam3(root)
            raise_if_cancelled()

        backup_project(root, "ml-labeling")
        prefix = f"ml-*-{run}"
        run_info = {
            "methods": methods, "limits": limits, "vote": len(methods) == 2,
            **({"model": sam3_labeler.model_id(quality=quality)} if "sam3" in methods else {}),
        }
        new_frames: list[dict] = []
        if not existing:
            ffmpeg, apple_extractor = ml_labeling_extractors(root)
            frames_dir = root / "frames"
            frames_dir.mkdir(parents=True, exist_ok=True)
            plan = ml_labeling_plan(chosen, count, test_images(count) if payload.get("autoTest", True) else 0)
            total_images = sum(item["count"] for item in plan)
            started = time.time()
            next_stage("Bilder extrahieren", "Extract images", "Extraer imágenes", "Extraire les images",
                       message=localized(f"Extrahiere {total_images} Bilder …", f"Extracting {total_images} images …", f"Extrayendo {total_images} imágenes …", f"Extraction de {total_images} images …"))
            done_before = 0
            for item in plan:
                item_video, item_duration, item_width, item_height = item["video"]
                x, y, w, h = item["region"] = region_for(item["video"])
                item_polygon = polygon_for(item["video"])
                video_id = hashlib.sha256(str(item_video).encode("utf-8")).hexdigest()[:12]
                item_prefix = f"ml-{video_id}-{run}-{item['role']}"

                def report(written: int, done_before=done_before, item_video=item_video) -> None:
                    STATE.update(progress=min(0.99, (done_before + written) / max(total_images, 1)), detail={"phase": "extract", "videoIndex": 1, "videoCount": 1, "videoName": item_video.name, "framesDone": done_before + written, "framesTarget": total_images, "startedAt": started})

                section = item.get("section")
                generated, rate, out_width, out_height = extract_frames_for_video(
                    item_video, item_duration, item_width, item_height, item["count"], frames_dir, item_prefix, ffmpeg, apple_extractor,
                    localized("Bildextraktion fehlgeschlagen", "Image extraction failed", "La extracción de imágenes falló", "L’extraction des images a échoué"),
                    on_frames=report, section=section,
                )
                raise_if_cancelled()
                done_before += len(generated)
                offset = section[0] if section else 0.0
                if crop:
                    # The cut-out is its own camera view: own video key, so a field outline of the
                    # whole video is never applied to it.
                    frame_video_id = hashlib.sha256(f"{item_video}|{x},{y},{w},{h}|".encode("utf-8")).hexdigest()[:12]
                    frame_video_name = f"{item_video.name} · {w}×{h}+{x}+{y}"
                else:
                    frame_video_id, frame_video_name = video_id, item_video.name
                for index, path in enumerate(generated, start=1):
                    frame = {
                        "id": str(uuid.uuid5(uuid.NAMESPACE_URL, f"ml-labeling:{run}:{item['role']}:{video_id}:{index}")),
                        "relativePath": f"frames/{path.name}", "videoID": frame_video_id, "videoName": frame_video_name,
                        "timestamp": min(offset + (index - 1) / rate, item_duration), "width": out_width, "height": out_height,
                        "annotations": [], "reviewStatus": "candidate",
                        "mlLabeling": {"run": run, "region": [x, y, w, h], "polygon": [[round(px, 1), round(py, 1)] for px, py in item_polygon] if item_polygon else None, "crop": crop, "video": item_video.name, "role": item["role"], **run_info},
                    }
                    if item["role"] == "test":
                        # Independent test: never trained on, the source of a benchmark ground truth.
                        frame["heldOut"] = True
                    new_frames.append(frame)
            if not new_frames:
                raise RuntimeError(localized("Aus den Videos ließen sich keine Bilder lesen.", "No images could be read from the videos.", "No se pudieron leer imágenes de los vídeos.", "Aucune image n’a pu être lue dans les vidéos."))
        project = load_project(root) or project
        if existing:
            images = mark_existing_frames(project, run, categories, str(payload.get("scope") or "all"), run_info, set(payload["frameIds"]) if isinstance(payload.get("frameIds"), list) else None)
            if not images:
                raise RuntimeError(localized(
                    "Kein Bild braucht diese Klassen: Sie sind überall schon markiert oder das Bild ist als leer bestätigt.",
                    "No image needs these classes: they are already marked everywhere, or the image is confirmed as empty.",
                    "Ninguna imagen necesita estas clases: ya están marcadas o la imagen está confirmada como vacía.",
                    "Aucune image n’a besoin de ces classes : elles sont déjà annotées ou l’image est confirmée vide.",
                ))
        else:
            images = len(new_frames)
            project["frames"] = [*project.get("frames", []), *new_frames]
        project["updatedAt"] = utc_now()
        atomic_json(root / "project.json", project)
        STATE.update(project=project)

        summary: dict = {"methods": methods, "categories": categories, "thresholds": thresholds, "startedAt": utc_now()}
        if "sam3" in methods:
            next_stage("SAM 3 markiert", "SAM 3 labels", "SAM 3 etiqueta", "SAM 3 annote")
            stage_started = time.time()
            sam_result = run_logged([
                str(python), str(SAM3_LABELER), "label", "--project", str(root), "--run", run,
                "--categories", ",".join(categories), "--prompts", json.dumps(prompts, ensure_ascii=False),
                "--threshold", f"{threshold:.2f}", "--thresholds", json.dumps(thresholds), "--quality", quality,
                *(["--tile-all"] if tile_all else []), "--language", STATE.language,
            ]) or {}
            summary["sam3"] = {"model": sam3_labeler.model_id(quality=quality), "quality": quality, "tileAll": tile_all,
                               "secondsPerImage": sam_result.get("secondsPerImage"), "minutes": round((time.time() - stage_started) / 60, 1)}
            raise_if_cancelled()
        if "model" in methods:
            next_stage("Eigenes Modell markiert", "Your model labels", "Tu modelo etiqueta", "Votre modèle annote")
            library = model_library_snapshot(root)
            active = next((item for item in library["packages"] if item.get("packageID") == library.get("activePackageID")), None) or {}
            # The active model counts, not the size chosen for the next training.
            size = next((name for name in (active.get("modelSize"), payload.get("model")) if name in {"nano", "small", "medium", "large"}), "nano")
            teacher = payload.get("teacher") if payload.get("teacher") in {"nano", "small", "medium", "large"} else "auto"
            stage_started = time.time()
            detect_result = run_logged([
                str(ml_python), str(find_ml_worker()), "ml-label-detect", "--project", str(root), "--run", run,
                "--model", size, "--categories", ",".join(categories), "--tier", tier_argument(payload), "--teacher", teacher, "--thresholds", json.dumps(thresholds),
                *([] if vlm_check else ["--final"]), *(["--ball-needs-model"] if payload.get("ballNeedsModel", True) else []), "--language", STATE.language,
            ]) or {}
            summary["model"] = {"package": active.get("packageID"), "name": active.get("displayName") or active.get("packageID"), "size": size, "ballNeedsModel": bool(payload.get("ballNeedsModel", True)),
                                "detectors": detect_result.get("detectors") or [], "minutes": round((time.time() - stage_started) / 60, 1)}
            raise_if_cancelled()
        tests = sum(1 for frame in new_frames if frame.get("heldOut"))
        verified = None
        if vlm_check:
            next_stage("Qwen entscheidet", "Qwen decides", "Qwen decide", "Qwen décide")
            stage_started = time.time()
            verified = run_logged([str(ml_python), str(find_ml_worker()), "ml-label-verify", "--project", str(root), "--run", run, "--vlm-model", vlm_model, "--categories", ",".join(categories), *(["--offload-experts"] if vlm_needs_offload(vlm_model) else []), "--language", STATE.language]) or {}
            summary["vlm"] = {"model": vlm_model, "checked": verified.get("checked"), "removed": verified.get("removed"), "relabelled": verified.get("relabelled"),
                              "minutes": round((time.time() - stage_started) / 60, 1)}
        project = load_project(root)
        boxes = sum(1 for frame in project.get("frames", []) if (frame.get("mlLabeling") or {}).get("run") == run for box in frame.get("annotations", []) if box.get("labelRun") == run)
        # What this run used, so results can be compared and repeated later (kept in project.json).
        summary.update(images=images, boxes=boxes, finishedAt=utc_now())
        project.setdefault("labelingRuns", {})[run] = summary
        atomic_json(root / "project.json", project)
        STATE.append_log(labeling_summary_text(summary, STATE.language))
        STATE.update(project=project, operation="ready", busy=False, progress=1.0, detail=None, message=localized(
            f"Labeling fertig: {images} Bilder mit {boxes} Boxen stehen zur Prüfung bereit"
            + (f", davon {tests} unabhängige Testbilder." if tests else ".")
            + (f" Qwen: {verified.get('removed', 0)} entfernt, {verified.get('relabelled', 0)} umbenannt." if verified else ""),
            f"Labeling finished: {images} images with {boxes} boxes are ready for review.",
            f"Etiquetado terminado: {images} imágenes con {boxes} cajas listas para revisar.",
            f"Annotation terminée : {images} images avec {boxes} boîtes prêtes à être vérifiées.",
        ))
    except OperationCancelled:
        kept = drop_unfinished_ml_frames(root, run, prefix) if root is not None and prefix else 0
        STATE.update(operation="cancelled", busy=False, progress=0.0, detail=None, error=None, message=localized(
            f"Abgebrochen. {kept} fertig markierte Bilder wurden behalten.", f"Cancelled. {kept} finished images were kept.",
            f"Cancelado. Se conservaron {kept} imágenes terminadas.", f"Annulé. {kept} images terminées ont été conservées.",
        ))
    except Exception as error:
        if root is not None and prefix:
            drop_unfinished_ml_frames(root, run, prefix)
        STATE.append_log(str(error))
        STATE.update(operation="error", busy=False, detail=None, error=str(error), message=localized(
            "Labeling fehlgeschlagen.", "Labeling failed.", "El etiquetado falló.", "L’annotation a échoué.",
        ))
