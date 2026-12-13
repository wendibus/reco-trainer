"""Ball tracking as the Reco camera app does it: the job around reco_view.py. The user picks the video of
the left camera, the one of the right camera and Reco's calibration file; the model is exported for Reco
and that very file is searched with. Pictures and the last result wait in .runtime/reco-view.

Standard library only. Must never import local_worker, which runs as a script (__main__).
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import uuid
from pathlib import Path

from hard_cases import ball_class, opened
from ml_labeling import ml_labeling_extractors
from project_store import model_library_snapshot
from reco_view import CAMERAS, EVERY, CalibrationError, load_calibration
from video_files import VIDEO_EXTENSIONS, extract_frames_for_video, media_info
from worker_base import OperationCancelled, atomic_json, ml_venv, raise_if_cancelled, venv_python_path
from worker_run import find_ml_worker, run_json
from worker_state import STATE, localized

PARTS = (*CAMERAS, "calibration")
MODES = {"players": ("field", True), "field": ("field", False), "ball": ("ball", False)}
LONGEST = 300  # seconds
MEASURED: dict[tuple[str, int], tuple[float, int, int, float]] = {}
PICTURE_BYTES = 450_000  # a full HD picture, generously
NAMES = {"left": re.compile(r"(?<![a-z])(links|left|izquierda|gauche)(?![a-z])", re.I), "right": re.compile(r"(?<![a-z])(rechts|right|derecha|droite)(?![a-z])", re.I)}


def folder_of(root: Path) -> Path:
    return root / ".runtime" / "reco-view"


def read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def usable_calibration(path: Path) -> bool:
    try:
        load_calibration(path)
        return True
    except CalibrationError:
        return False


def suggested(folder: Path | None) -> dict[str, str]:
    """Files in the working folder whose names say what they are. Only when there is exactly one."""
    found: dict[str, str] = {}
    try:
        files = [path for path in folder.iterdir() if path.is_file() and not path.name.startswith(".")] if folder else []
    except OSError:
        return found
    for side, name in NAMES.items():
        videos = [path for path in files if path.suffix.lower() in VIDEO_EXTENSIONS and name.search(path.stem)]
        if len(videos) == 1:
            found[side] = str(videos[0])
    calibrations = [path for path in files if path.suffix.lower() == ".json" and path.stat().st_size < 1_000_000 and usable_calibration(path)]
    if len(calibrations) == 1:
        found["calibration"] = str(calibrations[0])
    return found


def choice(root: Path) -> dict[str, Path]:
    chosen = {**suggested(STATE.selected_folder), **read(folder_of(root) / "choice.json")}
    return {part: Path(str(chosen[part])) for part in PARTS if chosen.get(part)}


def measure(root: Path, video: Path) -> tuple[float, int, int, float]:
    """(seconds, width, height, pictures per second or 0 when unknown)"""
    key = (str(video), video.stat().st_mtime_ns)
    if key not in MEASURED:
        rate = 0.0
        ffprobe = shutil.which("ffprobe")
        if ffprobe:
            answer = subprocess.run([ffprobe, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=avg_frame_rate", "-of", "csv=p=0", str(video)], capture_output=True, text=True, check=False).stdout
            parts = re.match(r"(\d+)/(\d+)", answer.strip())
            rate = int(parts[1]) / int(parts[2]) if parts and int(parts[2]) else 0.0
        MEASURED[key] = (*media_info(video, ml_labeling_extractors(root)[1]), rate)
    return MEASURED[key]


def preview(camera: str, seconds: object, offset: object) -> Path:
    """One picture of a camera at a moment of the match, to choose the section by. Kept until other files are chosen."""
    root, _project = opened()
    video = choice(root).get(camera) if camera in CAMERAS else None
    if video is None or not video.is_file():
        raise RuntimeError("camera")
    duration, width, height, rate = measure(root, video)
    at, shift = float(seconds), int(offset)  # type: ignore[call-overload]
    skipped = max(0, -shift if camera == "left" else shift)
    at = min(max(0.0, at + (skipped / rate if rate else 0.0)), max(0.0, duration - 1))
    key = hashlib.sha256(f"{video}|{video.stat().st_mtime_ns}".encode()).hexdigest()[:10]
    folder = folder_of(root) / "preview"
    folder.mkdir(parents=True, exist_ok=True)
    prefix = f"{camera}-{key}-{round(at * 100):07d}"
    ready = sorted(folder.glob(f"{prefix}-*.jpg"))
    if ready:
        return ready[0]
    old = sorted(folder.glob("*.jpg"), key=lambda path: path.stat().st_mtime)
    for path in old[:-60]:
        path.unlink(missing_ok=True)
    failure = localized("Vorschau fehlgeschlagen", "Preview failed", "La vista previa falló", "L’aperçu a échoué")
    ffmpeg, apple_extractor = ml_labeling_extractors(root)
    generated, *_rest = extract_frames_for_video(video, duration, width, height, 1, folder, prefix, ffmpeg, apple_extractor, failure, section=(at, 1.0, 1.0))
    if not generated:
        raise RuntimeError(failure)
    return generated[0]


def reco_view_info() -> dict:
    root, project = opened()
    files = {part: {"name": path.name, "found": path.is_file()} for part, path in choice(root).items()}
    calibration = choice(root).get("calibration")
    offset = field = None
    if calibration and files["calibration"]["found"]:
        try:
            loaded = load_calibration(calibration)
            offset, field = loaded["offset"], any(len(outline) >= 3 for outline in loaded["field"].values())
        except CalibrationError:
            files["calibration"]["found"] = False
    duration = None
    try:
        if all(files.get(side, {}).get("found") for side in CAMERAS):
            duration = min(measure(root, choice(root)[side])[0] for side in CAMERAS)
    except (OSError, RuntimeError, ValueError, KeyError):
        pass
    return {"files": files, "duration": duration, "offset": offset, "field": field, "result": read(folder_of(root) / "result.json") or None, "ball": ball_class(project) == "ball"}


def keep_choice(part: str, path: Path) -> None:
    """Remember a file the user picked. Two cameras never share one video."""
    root, _project = opened()
    if part not in PARTS:
        raise RuntimeError("part")
    if part == "calibration" and not usable_calibration(path):
        raise RuntimeError(localized(
            "Das ist keine Kalibrierung von Reco. Wähle die JSON-Datei, die Reco beim Kalibrieren dieses Spiels gespeichert hat.", "This is not a Reco calibration. Choose the JSON file Reco saved when it calibrated this match.",
            "No es una calibración de Reco. Elige el archivo JSON que Reco guardó al calibrar este partido.", "Ce n’est pas un calibrage de Reco. Choisis le fichier JSON que Reco a enregistré en calibrant ce match."))
    other = choice(root).get({"left": "right", "right": "left"}.get(part, ""))
    if other is not None and other == path:
        raise RuntimeError(localized(
            "Dieses Video ist schon für die andere Kamera gewählt.", "This video is already chosen for the other camera.",
            "Este vídeo ya está elegido para la otra cámara.", "Cette vidéo est déjà choisie pour l’autre caméra."))
    folder = folder_of(root)
    folder.mkdir(parents=True, exist_ok=True)
    atomic_json(folder / "choice.json", {**read(folder / "choice.json"), part: str(path)})


def picture_path(root: Path, name: str) -> Path | None:
    folder = folder_of(root).resolve()
    target = (folder / name).resolve()
    return target if name and folder in target.parents and target.suffix == ".jpg" and target.is_file() else None


def exported(root: Path, project: dict, package: dict, classes: list[str], python: Path) -> Path:
    """The model as the file Reco loads. Kept until the model or the images its confidences are fitted to change."""
    labels = [[frame.get("id"), frame.get("annotations")] for frame in project.get("frames") or []]
    state = json.dumps([package, labels, project.get("videoRoles"), Path(__file__).with_name("reco_export.py").stat().st_mtime], sort_keys=True, default=str)
    key = hashlib.sha256(state.encode()).hexdigest()[:16]
    name = re.sub(r"[^A-Za-z0-9._-]", "_", str(package["packageID"]))
    folder = folder_of(root) / "models"
    target = folder / f"{name}-{'-'.join(classes)}-{key}.onnx"
    if not target.is_file():
        for old in folder.glob(f"{name}-{'-'.join(classes)}-*.onnx"):
            old.unlink(missing_ok=True)
        run_json([str(python), str(find_ml_worker()), "export-reco", "--project", str(root), "--package", str(package["packageID"]), "--classes", ",".join(classes), "--output", str(target), "--language", STATE.language])
    return target


def reco_view_job(payload: dict) -> None:
    folder: Path | None = None
    done = False
    try:
        root, project = opened()
        python = venv_python_path(ml_venv(root))
        if not python.is_file():
            raise RuntimeError(localized("ML-Umgebung fehlt. Zuerst „ML einrichten“ anklicken.", "The ML environment is missing. Click “Set up ML” first.", "Falta el entorno de ML. Primero haz clic en «Configurar ML».", "L’environnement ML est manquant. Cliquez d’abord sur « Configurer le ML »."))
        files = choice(root)
        if any(part not in files or not files[part].is_file() for part in PARTS):
            raise RuntimeError(localized(
                "Es fehlt noch etwas: das Video der linken Kamera, das der rechten Kamera und die Kalibrierung von Reco.", "Something is missing: the video of the left camera, the one of the right camera and Reco's calibration.",
                "Falta algo: el vídeo de la cámara izquierda, el de la derecha y la calibración de Reco.", "Il manque quelque chose : la vidéo de la caméra gauche, celle de droite et le calibrage de Reco."))
        library = model_library_snapshot(root)
        packages = {str(item.get("packageID")): item for item in library["packages"]}
        wanted = [str(item or library.get("activePackageID") or "") for item in (payload.get("packages") or [""])[:2]]
        chosen = [packages[item] for item in dict.fromkeys(wanted) if item in packages]
        if not chosen or len(chosen) < len(set(wanted)):
            raise RuntimeError(localized("Dafür brauchst du ein eigenes Modell.", "You need a model of your own for this.", "Para esto necesitas un modelo propio.", "Il te faut pour cela ton propre modèle."))
        mode, with_players = MODES.get(str(payload.get("mode")), MODES["players"])
        ball = ball_class(project)
        if ball != "ball":
            raise RuntimeError(localized("Reco kennt nur Ball und Spieler, keinen Puck.", "Reco only knows balls and players, no puck.", "Reco solo conoce balones y jugadores, no el disco.", "Reco ne connaît que le ballon et les joueurs, pas le palet."))
        for package in chosen:
            if ball not in (package.get("classes") or []):
                label = package.get("displayName") or package["packageID"]
                raise RuntimeError(localized(f"„{label}“ kennt keinen Ball.", f"“{label}” does not know a ball.", f"«{label}» no conoce ningún balón.", f"« {label} » ne connaît pas de ballon."))
        length = min(LONGEST, max(1.0, float(payload.get("length") or 25)))
        every = min(12, max(1, int(payload.get("every") or EVERY)))
        start = max(0.0, float(payload.get("start") or 0))
        offset = payload.get("offset")
        offset = int(offset) if isinstance(offset, (int, float)) and not isinstance(offset, bool) else None

        tag = uuid.uuid4().hex[:8]
        folder = folder_of(root) / tag
        folder.mkdir(parents=True)
        needed = round(length * 60 / every) * 2 * PICTURE_BYTES
        free = shutil.disk_usage(folder).free
        if free < needed + 1_000_000_000:
            raise RuntimeError(localized(
                f"Zu wenig Platz: Die Bilder brauchen etwa {needed / 1e9:.1f} GB. Wähle einen kürzeren Abschnitt.", f"Not enough space: the images need about {needed / 1e9:.1f} GB. Choose a shorter section.",
                f"No hay espacio suficiente: las imágenes necesitan unos {needed / 1e9:.1f} GB. Elige un tramo más corto.", f"Espace insuffisant : les images demandent environ {needed / 1e9:.1f} Go. Choisis un passage plus court."))

        def stage(index: int, label: str, **values) -> None:
            STATE.update(operation="reco-view", busy=True, progress=0.0, error=None, detail=None, stage={"index": index, "count": 2, "label": label}, message=f"{label} …", **values)

        stage(1, localized("Modell für Reco vorbereiten", "Prepare the model for Reco", "Preparar el modelo para Reco", "Préparer le modèle pour Reco"), log=[])
        models = []
        for number, package in enumerate(chosen):
            raise_if_cancelled()
            STATE.update(progress=number / len(chosen))
            classes = [ball, *(["player"] if with_players and "player" in (package.get("classes") or []) else [])]
            models.append(exported(root, project, package, classes, python))
        raise_if_cancelled()

        stage(2, localized("Ball suchen", "Look for the ball", "Buscar el balón", "Chercher le ballon"))
        ffmpeg = shutil.which("ffmpeg")
        result = run_json([
            str(python), str(find_ml_worker()), "reco-view", "--left", str(files["left"]), "--right", str(files["right"]), "--calibration", str(files["calibration"]), "--folder", str(folder),
            *(value for model in models for value in ("--file", str(model))), "--mode", mode, "--start", str(start), "--length", str(length), "--every", str(every), "--language", STATE.language,
            *(["--offset", str(offset)] if offset is not None else []), *(["--ffmpeg", ffmpeg] if ffmpeg else []),
        ], on_progress=lambda finished, total: STATE.update(progress=finished / max(total, 1)))
        raise_if_cancelled()
        for entry, package in zip(result["models"], chosen):
            entry.update(name=package.get("displayName") or package["packageID"], package=package["packageID"])
        old = read(folder_of(root) / "result.json").get("id")
        atomic_json(folder_of(root) / "result.json", {"id": tag, "videos": {side: files[side].name for side in CAMERAS}, **result})
        done = True
        if old and re.fullmatch(r"[0-9a-f]{8}", str(old)):
            shutil.rmtree(folder_of(root) / str(old), ignore_errors=True)
        STATE.update(operation="ready", busy=False, progress=1.0, detail=None, stage=None, message=localized("Ball-Tracking wie in Reco ist fertig.", "Ball tracking as in Reco is finished.", "El seguimiento del balón como en Reco ha terminado.", "Le suivi du ballon comme dans Reco est terminé."))
    except OperationCancelled:
        STATE.update(operation="cancelled", busy=False, progress=0.0, detail=None, stage=None, error=None, message=localized("Ball-Tracking abgebrochen.", "Ball tracking cancelled.", "Seguimiento del balón cancelado.", "Suivi du ballon annulé."))
    except Exception as error:
        STATE.append_log(str(error))
        STATE.update(operation="error", busy=False, detail=None, stage=None, error=str(error), message=localized("Das Ball-Tracking ist fehlgeschlagen.", "Ball tracking failed.", "El seguimiento del balón falló.", "Le suivi du ballon a échoué."))
    finally:
        if folder is not None and not done:
            shutil.rmtree(folder, ignore_errors=True)
