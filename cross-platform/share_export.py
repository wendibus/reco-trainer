"""Sharing a dataset without anything personal in it: the draft between cleaning and export.

`ml_worker.py share-clean` cleans every checked picture (privacy_clean.py) into .runtime/share. Then a person
looks at each one: good, leave out, or cover something more. `export-dataset --draft` writes only the pictures
somebody called good. A picture is cleaned again only when it or its boxes changed; answers stay otherwise.

Standard library only. Must never import local_worker, which runs as a script (__main__).
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
from pathlib import Path

from hard_cases import opened
from worker_base import OperationCancelled, atomic_json, ml_venv, raise_if_cancelled, venv_python_path
from worker_run import find_ml_worker, run_json
from worker_state import STATE, localized

LOCK = threading.Lock()
ANSWERS = ("good", "out", None)


def folder_of(root: Path) -> Path:
    return root / ".runtime" / "share"


def load_draft(root: Path) -> dict:
    """{"items": [{id, video, key, file, width, height, look, answer, areas}], "videoAreas": {video: [[x, y, w, h]]}}"""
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


def picture_key(root: Path, frame: dict, version: int) -> str:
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


def share_info() -> dict:
    root, project = opened()
    names = {str(frame.get("videoID")): str(frame.get("videoName") or "") for frame in project.get("frames") or []}
    draft = load_draft(root)
    return {"items": [{**{key: item.get(key) for key in ("id", "key", "video", "width", "height", "look", "answer")}, "areas": item.get("areas") or [], "videoName": names.get(str(item.get("video")), "")} for item in draft["items"]],
            "videoAreas": draft["videoAreas"]}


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
            item["answer"] = payload.get("answer")
        save_draft(root, draft)


def share_prepare_job(_payload: dict) -> None:
    try:
        root, _project = opened()
        python = venv_python_path(ml_venv(root))
        if not python.is_file():
            raise RuntimeError(localized("ML-Umgebung fehlt. Zuerst „ML einrichten“ anklicken.", "The ML environment is missing. Click “Set up ML” first.", "Falta el entorno de ML. Primero haz clic en «Configurar ML».", "L’environnement ML est manquant. Cliquez d’abord sur « Configurer le ML »."))
        STATE.update(operation="share-prepare", busy=True, progress=0.0, error=None, detail=None, log=[], message=localized("Persönliches wird entfernt …", "Removing everything personal …", "Eliminando los datos personales …", "Suppression des données personnelles …"))
        summary = run_json([str(python), str(find_ml_worker()), "share-clean", "--project", str(root), "--language", STATE.language],
                           on_progress=lambda done, total: STATE.update(progress=min(0.99, done / max(total, 1))))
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
