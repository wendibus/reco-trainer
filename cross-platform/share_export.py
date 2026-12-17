"""Sharing a dataset without anything personal in it: the draft between cleaning and export.

`ml_worker.py share-clean` cleans every checked picture (privacy_clean.py) into .runtime/share. Then a person
looks at each one: good, leave out, or cover something more. `export-dataset --draft` writes only the pictures
somebody called good. A picture is cleaned again only when it or its boxes changed; answers stay otherwise.

Standard library only. Must never import local_worker, which runs as a script (__main__).
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path

import flux_scene
from graphics_card import detect_nvidia_gpu_name, hardware_summary, nvidia_vram_gb
from hard_cases import opened
from torch_setup import ensure_cuda_torch
from worker_base import OperationCancelled, atomic_json, ml_venv, raise_if_cancelled, shared_ml_env_dir, venv_python_path
from worker_run import BASE_DIR, find_ml_worker, run_json, run_logged, system_python
from worker_state import STATE, localized

LOCK = threading.Lock()
ANSWERS = ("good", "out", None)
PARTS = ("hall", "court", "players")
INDOOR = ("basketball", "futsal", "handball", "hockey")  # as in scene_swap.py, which needs numpy
FLUX_SPACE = 25  # GB: packages and model


def folder_of(root: Path) -> Path:
    return root / ".runtime" / "share"


def load_draft(root: Path) -> dict:
    """{"items": [{id, video, key, file, width, height, look, answer, areas}], "videoAreas": {video: [[x, y, w, h]]},
    "swap": {"hall": bool, "court": bool, "players": bool}, "adults": [video ids confirmed to show only adults]}"""
    try:
        data = json.loads((folder_of(root) / "draft.json").read_text(encoding="utf-8"))
        if isinstance(data.get("items"), list) and isinstance(data.get("videoAreas"), dict):
            return data
    except (OSError, ValueError, AttributeError):
        pass
    return {"items": [], "videoAreas": {}}


def save_draft(root: Path, draft: dict) -> None:
    folder_of(root).mkdir(parents=True, exist_ok=True)
    atomic_json(folder_of(root) / "draft.json", draft)


def swap_of(draft: dict) -> dict[str, bool]:
    chosen = draft.get("swap") if isinstance(draft.get("swap"), dict) else {}
    return {part: chosen.get(part) is True for part in PARTS}


def adults_of(draft: dict) -> set[str]:
    """Only these videos may get invented players: somebody confirmed that nobody in them is a minor."""
    return {str(video) for video in draft.get("adults") or []}


def picture_key(root: Path, frame: dict, version: object) -> str:
    """Changes when the picture, its boxes or the way of cleaning change."""
    try:
        stat = (root / str(frame.get("relativePath"))).stat()
        picture = [stat.st_size, stat.st_mtime_ns]
    except OSError:
        picture = []
    boxes = sorted([str(a.get("category")), *(round(float(a.get(side) or 0), 1) for side in ("x", "y", "width", "height"))] for a in frame.get("annotations") or [])
    return hashlib.sha256(json.dumps([version, frame.get("id"), picture, boxes]).encode()).hexdigest()[:20]


def areas_for(draft: dict, item: dict) -> list[list[float]]:
    return [*(item.get("areas") or []), *(draft["videoAreas"].get(str(item.get("video"))) or [])]


def covered(box: tuple[float, float, float, float], areas: list[list[float]]) -> bool:
    """Whether a box (shares of the picture) lies mostly under one covered area: then nothing is left to learn there."""
    x, y, w, h = box
    return any(max(0.0, min(x + w, a + c) - max(x, a)) * max(0.0, min(y + h, b + d) - max(y, b)) > 0.5 * w * h for a, b, c, d in areas)


def valid_geometry(frame: dict) -> bool:
    """Reject the entire image: dropping a bad box would create an unlabelled example."""
    seen = set()
    try:
        width, height = float(frame["width"]), float(frame["height"])
        for a in frame.get("annotations", []):
            x, y, w, h = (float(a[k]) for k in ("x", "y", "width", "height"))
            if not (0 <= x < x+w <= width and 0 <= y < y+h <= height):
                return False
            key = (a["category"], x, y, w, h)
            if key in seen:
                return False
            seen.add(key)
    except (KeyError, TypeError, ValueError):
        return False
    return True


def share_info() -> dict:
    root, project = opened()
    names = {str(frame.get("videoID")): str(frame.get("videoName") or "") for frame in project.get("frames") or []}
    draft = load_draft(root)
    return {"items": [{**{key: item.get(key) for key in ("id", "key", "video", "width", "height", "look", "answer", "replaced", "labels", "quality")}, "areas": item.get("areas") or [], "videoName": names.get(str(item.get("video")), "")} for item in draft["items"]],
            "videoAreas": draft["videoAreas"], "swap": swap_of(draft), "adults": sorted(adults_of(draft)), "indoor": project.get("sport") in INDOOR, "flux": flux_state(root),
            "videos": [{"id": key, "name": name} for key, name in names.items()]}


def share_picture(root: Path, identity: str) -> Path | None:
    item = next((item for item in load_draft(root)["items"] if item.get("id") == identity), None)
    if item is None or not re.fullmatch(r"[0-9a-f]{20}\.jpg", str(item.get("file"))):
        return None
    path = folder_of(root) / "pictures" / item["file"]
    return path if path.is_file() else None


def clean_areas(value: object) -> list[list[float]]:
    areas = []
    for area in value if isinstance(value, list) else []:
        x, y, w, h = (float(number) for number in area)
        left, top, right, bottom = max(0.0, x), max(0.0, y), min(1.0, x + w), min(1.0, y + h)
        if right - left > 0.001 and bottom - top > 0.001:
            areas.append([round(number, 5) for number in (left, top, right - left, bottom - top)])
    return areas[:60]


def share_answer(payload: dict) -> None:
    """{"id", "answer": "good" | "out" | null} or {"id", "areas": [...], "scope": "picture" | "video"}"""
    root, _project = opened()
    with LOCK:
        if STATE.operation == "share-prepare":
            raise RuntimeError(localized("Die Bilder werden gerade vorbereitet.", "The images are being prepared right now.", "Las imágenes se están preparando.", "Les images sont en cours de préparation."))
        draft = load_draft(root)
        item = next((item for item in draft["items"] if item.get("id") == str(payload.get("id"))), None)
        if item is None:
            raise RuntimeError(localized("Dieses Bild ist nicht mehr in der Liste.", "This image is no longer in the list.", "Esta imagen ya no está en la lista.", "Cette image n’est plus dans la liste."))
        if "areas" in payload:
            areas = clean_areas(payload["areas"])
            if payload.get("scope") == "video":
                draft["videoAreas"][str(item.get("video"))] = areas
            else:
                item["areas"] = areas
        else:
            if payload.get("answer") not in ANSWERS:
                raise RuntimeError("unknown answer")
            if payload.get("answer") == "good" and (item.get("quality") or {}).get("passed") is False:
                raise RuntimeError(localized("Automatische Prüfung fehlgeschlagen. Bitte neu erzeugen.", "Automatic checks failed. Regenerate this picture.", "La comprobación falló. Vuelve a generar la imagen.", "Échec de la vérification. Régénérez cette image."))
            item["answer"] = payload.get("answer")
        save_draft(root, draft)


def flux_venv(root: Path) -> Path:
    shared = shared_ml_env_dir()
    return (shared or root / ".runtime") / "flux-venv"


def flux_folders(root: Path) -> list[Path]:
    """Where the model may be: the usual place, or next to the project when that disk is full."""
    usual = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME") or Path.home() / ".cache" / "huggingface") / "hub")
    return [usual, root / ".runtime" / "flux-model"]


def flux_folder(root: Path) -> Path | None:
    """The folder with the model, else the first one with enough space for it."""
    folders = flux_folders(root)
    name = Path("models--" + flux_scene.MODEL.replace("/", "--")) / "snapshots" / flux_scene.REVISION / "transformer"
    for folder in folders:
        if (folder / name).is_dir():
            return folder
    for folder, disk in zip(folders, (Path.home(), root)):
        try:
            if shutil.disk_usage(disk).free > FLUX_SPACE * 1e9:
                return folder
        except OSError:
            continue
    return None


def flux_model_there(root: Path) -> bool:
    return any((folder / ("models--" + flux_scene.MODEL.replace("/", "--")) / "snapshots" / flux_scene.REVISION / "transformer").is_dir() for folder in flux_folders(root))


def flux_state(root: Path) -> str:
    """"ready", "download" (works here, has to be fetched first) or why not: "computer", "space"."""
    hardware = hardware_summary()
    if hardware["accelerator"].get("kind") == "apple-gpu":
        strong = float(hardware.get("memoryGB") or 0) >= 24
    else:
        strong = float(nvidia_vram_gb() or 0) >= 11.5
    if not strong:
        return "computer"
    if flux_model_there(root) and venv_python_path(flux_venv(root)).is_file():
        return "ready"
    return "download" if flux_folder(root) else "space"


def ensure_flux(root: Path) -> Path:
    """The Python of the FLUX environment, created and filled on first use."""
    state = flux_state(root)
    if state == "computer":
        raise RuntimeError(localized("Dafür ist dieser Computer zu schwach: nötig sind ein Mac mit Apple-Chip und 24 GB Arbeitsspeicher oder eine NVIDIA-Karte mit 12 GB.", "This computer is too weak for that: it takes a Mac with an Apple chip and 24 GB of memory, or an NVIDIA card with 12 GB.",
                                     "Este ordenador no es lo bastante potente: se necesita un Mac con chip de Apple y 24 GB de memoria o una tarjeta NVIDIA con 12 GB.", "Cet ordinateur n’est pas assez puissant : il faut un Mac avec une puce Apple et 24 Go de mémoire, ou une carte NVIDIA de 12 Go."))
    if state == "space":
        raise RuntimeError(localized(f"Dafür müssen {FLUX_SPACE} GB auf der Festplatte frei sein.", f"That needs {FLUX_SPACE} GB of free disk space.", f"Para ello se necesitan {FLUX_SPACE} GB libres en el disco.", f"Il faut pour cela {FLUX_SPACE} Go libres sur le disque."))
    venv = flux_venv(root)
    python = venv_python_path(venv)
    works = lambda: python.is_file() and subprocess.run([str(python), str(BASE_DIR / "flux_scene.py"), "check"], capture_output=True, timeout=300).returncode == 0  # noqa: E731
    if works():
        return python
    STATE.update(message=localized("FLUX wird eingerichtet (einmalig, kann einige Minuten dauern) …", "Setting up FLUX (once, may take a few minutes) …", "Configurando FLUX (una sola vez, puede tardar unos minutos) …", "Installation de FLUX (une seule fois, peut prendre quelques minutes) …"))
    if not python.is_file():
        venv.parent.mkdir(parents=True, exist_ok=True)
        run_logged([str(system_python()), "-m", "venv", str(venv)])
    requirements = list(flux_scene.REQUIREMENTS)
    windows_card = os.name == "nt" and detect_nvidia_gpu_name()
    if windows_card:  # PyPI only has CPU builds of torch for Windows
        run_logged([str(python), "-m", "pip", "install", "torch", "torchvision", "--index-url", "https://download.pytorch.org/whl/cu128"])
        requirements = [package for package in requirements if package not in {"torch", "torchvision"}]
    run_logged([str(python), "-m", "pip", "install", *requirements])
    if windows_card:
        ensure_cuda_torch(python)
    if not works():
        raise RuntimeError(localized("FLUX konnte nicht eingerichtet werden. Details stehen im Protokoll.", "FLUX could not be set up. See the log for details.", "No se pudo configurar FLUX. Los detalles están en el registro.", "FLUX n’a pas pu être installé. Voir le journal pour les détails."))
    return python


def share_prepare_job(payload: dict) -> None:
    try:
        root, project = opened()
        python = venv_python_path(ml_venv(root))
        if not python.is_file():
            raise RuntimeError(localized("ML-Umgebung fehlt. Zuerst „ML einrichten“ anklicken.", "The ML environment is missing. Click “Set up ML” first.", "Falta el entorno de ML. Primero haz clic en «Configurar ML».", "L’environnement ML est manquant. Cliquez d’abord sur « Configurer le ML »."))
        STATE.update(operation="share-prepare", busy=True, progress=0.0, error=None, detail=None, log=[], message=localized("Persönliches wird entfernt …", "Removing everything personal …", "Eliminando los datos personales …", "Suppression des données personnelles …"))
        options = [f"--{part}" for part in PARTS if payload.get(part) is True]
        videos = {str(frame.get("videoID") or "") for frame in project.get("frames") or []}
        adults = sorted(videos & {str(video) for video in payload.get("adults") or []}) if payload.get("players") is True else []
        if payload.get("players") is True and not adults:
            raise RuntimeError(localized("Neue Spieler gibt es nur für Videos, bei denen du bestätigst, dass nur Erwachsene zu sehen sind.", "New players are only for videos that you confirm show only adults.", "Los jugadores nuevos solo se usan en vídeos en los que confirmas que solo se ven adultos.", "Les nouveaux joueurs sont réservés aux vidéos dont tu confirmes qu’elles ne montrent que des adultes."))
        if options:
            options += ["--adults", json.dumps(adults), "--flux-python", str(ensure_flux(root)), "--flux-folder", str(flux_folder(root))]
            STATE.update(message=localized("FLUX gestaltet die Bilder neu …", "FLUX is repainting the images …", "FLUX está rediseñando las imágenes …", "FLUX refait les images …") if flux_model_there(root) else localized(
                "FLUX wird geladen (einmalig 16 GB), danach werden die Bilder neu gestaltet …", "Downloading FLUX (once, 16 GB), then the images are repainted …", "Descargando FLUX (una vez, 16 GB); después se rediseñan las imágenes …", "Téléchargement de FLUX (une fois, 16 Go), puis les images sont refaites …"))

        def show(done: int, total: int) -> None:
            STATE.update(progress=min(0.99, done / max(total, 1)))
            if options and done < total:  # the model is loaded by now
                STATE.update(message=localized(f"FLUX gestaltet Bild {done + 1} von {total} …", f"FLUX is repainting image {done + 1} of {total} …", f"FLUX está rediseñando la imagen {done + 1} de {total} …", f"FLUX refait l’image {done + 1} sur {total} …"))

        summary = run_json([str(python), str(find_ml_worker()), "share-clean", "--project", str(root), "--language", STATE.language, *options],
                           on_progress=show)
        raise_if_cancelled()
        count, look = int(summary["images"]), int(summary["look"])
        STATE.update(operation="ready", busy=False, progress=1.0, detail=None, message=localized(
            f"{count} Bilder sind vorbereitet, {look} davon mit auffälligen Stellen. Sieh sie dir jetzt an.", f"{count} images are prepared, {look} of them with places to look at. Check them now.",
            f"{count} imágenes preparadas, {look} con zonas llamativas. Revísalas ahora.", f"{count} images sont prêtes, dont {look} avec des endroits à vérifier. Regarde-les maintenant."))
    except OperationCancelled:
        STATE.update(operation="cancelled", busy=False, progress=0.0, detail=None, error=None, message=localized("Vorbereitung abgebrochen. Fertige Bilder bleiben erhalten.", "Preparation cancelled. Finished images are kept.", "Preparación cancelada. Las imágenes terminadas se conservan.", "Préparation annulée. Les images terminées sont conservées."))
    except Exception as error:
        STATE.append_log(str(error))
        STATE.update(operation="error", busy=False, detail=None, error=str(error), message=localized("Die Vorbereitung ist fehlgeschlagen.", "Preparation failed.", "La preparación falló.", "La préparation a échoué."))
