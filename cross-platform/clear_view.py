"""The field of a video without players and titles, and finding the outline of the field.

The idea comes from Reco Minimap ("clear view"): the median of moments spread over the video. The
pictures are made in field_detect.py, which needs numpy and Pillow; this file only needs the
standard library. Must never import local_worker, which runs as a script (__main__).
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from ml_labeling import find_video_source, ml_labeling_extractors
from video_files import media_info
from worker_base import ml_venv, venv_python_path
from worker_run import BASE_DIR
from worker_state import STATE, localized

MOMENTS = 25            # from the images of the project
VIDEO_MOMENTS = 15      # read from the video when the project has too few: each one takes a moment
ENOUGH_IMAGES = 9
MINIMUM = 5
LOCK = threading.Lock()
FIXED_CATEGORIES = {"hoop", "goal", "goalpost"}  # part of the field, so they stay visible


def field_tool(request: dict) -> dict:
    """Runs field_detect here, or with the ML environment when this Python has no numpy or Pillow."""
    try:
        import field_detect  # needs numpy and Pillow, which the worker only loads when asked
    except ImportError:
        python = venv_python_path(ml_venv(STATE.project_root))
        if not python.is_file():
            raise RuntimeError(localized("Dafür bitte zuerst „ML einrichten“ ausführen.", "Please run “Set up ML” first.", "Primero ejecuta «Configurar ML».", "Lancez d’abord « Configurer ML ».")) from None
        done = subprocess.run([str(python), str(BASE_DIR / "field_detect.py")], input=json.dumps(request), capture_output=True, text=True, encoding="utf-8", timeout=180)
        if done.returncode != 0:
            raise RuntimeError((done.stderr or "field_detect failed").strip()[-500:])
        return json.loads(done.stdout)
    if request["action"] == "clear-view":
        return {"steady": field_detect.clear_view(request["moments"], Path(request["output"]))}
    try:
        return field_detect.detect_field(Path(request["path"]), request.get("ignore"))
    except field_detect.FieldNotFound:
        return {"notFound": True}


def moments_from_video(video: Path, root: Path, folder: Path) -> list[dict]:
    """Single pictures spread over the video; its first and last 3 % are left out (titles, setting up)."""
    ffmpeg, apple_extractor = ml_labeling_extractors(root)
    duration, _width, _height = media_info(video, apple_extractor)

    def grab(index: int) -> Path | None:
        at = duration * (0.03 + 0.94 * (index + 0.5) / VIDEO_MOMENTS)
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-ss", f"{at:.3f}", "-i", str(video), "-frames:v", "1", "-q:v", "2", str(folder / f"m{index:02d}-000001.jpg")] if ffmpeg \
            else [str(apple_extractor), str(video), str(folder), f"m{index:02d}", "1", f"{at:.3f}", "1.0"]
        try:
            subprocess.run(command, capture_output=True, stdin=subprocess.DEVNULL, timeout=90, check=False)
        except (OSError, subprocess.TimeoutExpired):
            return None
        return next(iter(sorted(folder.glob(f"m{index:02d}-*.jpg"))), None)

    with ThreadPoolExecutor(max_workers=4) as pool:
        return [{"path": str(path), "boxes": []} for path in pool.map(grab, range(VIDEO_MOMENTS)) if path is not None]


def clear_view_for_frame(frame_id: str) -> Path:
    """The field of this frame's video without players. Uses the images of the project and their
    boxes, or the video itself when there are only a few. Kept until those images or boxes change."""
    root = STATE.project_root
    project = STATE.project or {}
    frames = project.get("frames") or []
    frame = next((item for item in frames if item.get("id") == frame_id), None)
    if root is None or frame is None:
        raise RuntimeError(localized("Bild nicht gefunden.", "Frame not found.", "Imagen no encontrada.", "Image introuvable."))
    video = str(frame.get("videoID") or "")
    size = (frame.get("width"), frame.get("height"))
    whole = not video.startswith("import-") and not (frame.get("mlLabeling") or {}).get("crop")
    own = sorted((item for item in frames if str(item.get("videoID") or "") == video and (item.get("width"), item.get("height")) == size
                  and not (item.get("mlLabeling") or {}).get("crop") and (root / str(item.get("relativePath"))).is_file()), key=lambda item: float(item.get("timestamp") or 0)) if whole else []
    source = find_video_source(project, video, STATE.selected_folder) if whole and len(own) < ENOUGH_IMAGES else None
    if source is None and len(own) < MINIMUM:
        raise RuntimeError(localized(
            f"Dafür braucht es das Video oder mindestens {MINIMUM} Bilder davon im Projekt.", f"This needs the video, or at least {MINIMUM} images of it in the project.",
            f"Para ello se necesita el vídeo o al menos {MINIMUM} imágenes suyas en el proyecto.", f"Il faut pour cela la vidéo, ou au moins {MINIMUM} de ses images dans le projet.",
        ))
    moments = []
    if source is None:
        count = min(MOMENTS, len(own))
        width, height = max(1.0, float(size[0] or 1)), max(1.0, float(size[1] or 1))
        moments = [{"path": str(root / str(item["relativePath"])), "boxes": [
            [float(box["x"]) / width, float(box["y"]) / height, (float(box["x"]) + float(box["width"])) / width, (float(box["y"]) + float(box["height"])) / height]
            for box in item.get("annotations") or [] if box.get("category") not in FIXED_CATEGORIES]} for item in (own[int((index + 0.5) * len(own) / count)] for index in range(count))]
    state = hashlib.sha256(json.dumps(moments or [str(source), source.stat().st_size], sort_keys=True).encode("utf-8")).hexdigest()[:12]
    folder = root / ".runtime" / "clear-view"
    name = re.sub(r"[^A-Za-z0-9_-]", "_", video) or "video"
    target = folder / f"{name}.{state}.jpg"
    moving = target.with_suffix(".moving")
    with LOCK:
        if not target.is_file() and not moving.is_file():
            folder.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryDirectory(dir=folder) as temporary:
                if source is not None:
                    moments = moments_from_video(source, root, Path(temporary))
                    if len(moments) < MINIMUM:
                        raise RuntimeError(localized("Aus dem Video ließen sich keine Bilder lesen.", "No images could be read from the video.", "No se pudieron leer imágenes del vídeo.", "Aucune image n’a pu être lue dans la vidéo."))
                if not field_tool({"action": "clear-view", "moments": moments, "output": str(target)}).get("steady"):
                    moving.touch()
            for old in folder.glob(f"{name}.*"):
                if old not in (target, moving):
                    old.unlink(missing_ok=True)
    if moving.is_file():
        raise RuntimeError(localized(
            "Die Kamera bewegt sich in diesem Video, deshalb siehst du das Originalbild.", "The camera moves in this video, so you see the original picture.",
            "La cámara se mueve en este vídeo, por eso ves la imagen original.", "La caméra bouge dans cette vidéo, tu vois donc l’image d’origine.",
        ))
    return target


def detect_field_for_frame(payload: dict) -> dict:
    """Propose a field outline for one frame (light detection, nothing is saved).
    payload: frameId, optional ignore = rectangles [x0, y0, x1, y1] in fractions,
    clearView = look at the picture without players instead of this one frame."""
    root = STATE.project_root
    project = STATE.project or {}
    frame = next((item for item in project.get("frames", []) if item.get("id") == payload.get("frameId")), None)
    if root is None or frame is None:
        raise RuntimeError(localized("Bild nicht gefunden.", "Frame not found.", "Imagen no encontrada.", "Image introuvable."))
    target = (root / frame["relativePath"]).resolve()
    if (root / "frames").resolve() not in target.parents or not target.is_file():
        raise RuntimeError(localized("Bild nicht gefunden.", "Frame not found.", "Imagen no encontrada.", "Image introuvable."))
    if payload.get("clearView"):
        target = clear_view_for_frame(str(frame["id"]))
    ignore = payload.get("ignore") if isinstance(payload.get("ignore"), list) else []
    result = field_tool({"action": "detect", "path": str(target), "ignore": ignore[:12]})
    if result.get("notFound"):
        raise RuntimeError(localized(
            "Das Spielfeld wurde nicht gefunden. Blende Störendes aus oder setze die Punkte von Hand.",
            "No field found. Hide distracting areas or place the points by hand.",
            "No se encontró el campo. Oculta lo que molesta o coloca los puntos a mano.",
            "Terrain introuvable. Masquez les zones gênantes ou placez les points à la main."))
    return result
