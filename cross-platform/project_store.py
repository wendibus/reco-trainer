"""The project on disk: project.json, the classes per sport and the models in the library.

Standard library only. Must never import local_worker,
which runs as a script (__main__).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
from pathlib import Path

import field_geometry
import teachers
import vlm
from worker_base import atomic_json, backup_project, utc_now
from worker_state import STATE, localized


DEFAULT_FRAMES_PER_VIDEO = 60
SPORT_CATEGORIES = {
    "football": ["ball", "player", "goalkeeper", "referee", "goal"],
    "futsal": ["ball", "player", "goalkeeper", "referee", "goal"],
    "basketball": ["ball", "player", "referee", "hoop"],
    "handball": ["ball", "player", "goalkeeper", "referee", "goal"],
    "hockey": ["puck", "player", "goalkeeper", "referee", "goal"],
    "rugby": ["ball", "player", "referee", "goalpost"],
    "lacrosse": ["ball", "player", "goalkeeper", "referee", "goal"],
    "american_football": ["ball", "player", "referee", "goalpost"],
}


def tier_argument(payload: dict) -> str:
    tier = str(payload.get("tier") or "auto")
    return tier if tier in teachers.TIERS else "auto"


def project_root_for(folder: Path) -> Path:
    root = folder / ".reco-training"
    # Dot-prefixed folders are hidden on macOS and Linux. Keep the stable
    # internal path, but expose the same project permanently under a visible
    # name. Windows Explorer already shows dot-prefixed directories and often
    # requires elevated privileges for symlinks, so it is intentionally skipped.
    if os.name != "nt":
        visible = folder / "Reco Training"
        if not os.path.lexists(visible):
            try:
                visible.symlink_to(Path(".reco-training"), target_is_directory=True)
            except OSError:
                pass
    return root


# --- projects opened before ---------------------------------------------------------------------

MAX_RECENT_PROJECTS = 12


def recent_projects_file() -> Path | None:
    base = vlm.app_data_dir()
    return base / "projects.json" if base is not None else None


def recent_folders() -> list[Path]:
    path = recent_projects_file()
    try:
        entries = json.loads(path.read_text(encoding="utf-8"))["folders"] if path is not None else []
        return [Path(str(entry)) for entry in entries][:MAX_RECENT_PROJECTS]
    except (OSError, ValueError, KeyError, TypeError):
        return []


def remember_project(folder: Path) -> None:
    """Newest first. Only a convenience: a computer where this cannot be written works the same."""
    path = recent_projects_file()
    if path is None:
        return
    folders = list(dict.fromkeys([str(folder), *(str(entry) for entry in recent_folders())]))[:MAX_RECENT_PROJECTS]
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_json(path, {"folders": folders})
    except OSError:
        pass


def project_key(folder: Path) -> str:
    return hashlib.sha256(str(folder).encode("utf-8")).hexdigest()[:12]


def recent_projects(current: Path | None) -> list[dict]:
    """For the project menu. A folder on a drive that is not connected stays in the list."""
    result = []
    for folder in recent_folders():
        entry = {"id": project_key(folder), "name": folder.name, "place": str(folder.parent), "current": folder == current, "missing": not folder.is_dir(), "sport": None, "images": 0}
        try:
            project = json.loads((folder / ".reco-training" / "project.json").read_text(encoding="utf-8"))
            entry.update(sport=project.get("sport"), images=len(project.get("frames") or []))
        except (OSError, ValueError, AttributeError):
            pass
        result.append(entry)
    return result


def projects_home() -> Path:
    """Where new projects go unless the user picks another place."""
    configured = os.environ.get("RECO_PROJECTS_HOME")
    if configured:
        return Path(configured).expanduser()
    documents = Path.home() / "Documents"
    return (documents if documents.is_dir() else Path.home()) / "Reco Trainer"


def new_project_folder(parent: Path, name: str) -> Path:
    """An empty folder for a new project; never one that already holds something."""
    clean = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', " ", name).strip(" .")[:80]
    if not clean:
        raise RuntimeError(localized("Bitte einen Namen eingeben.", "Please enter a name.", "Escribe un nombre.", "Veuillez saisir un nom."))
    folder = parent / clean
    if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
        raise RuntimeError(localized(f"„{clean}“ gibt es dort schon. Bitte einen anderen Namen wählen.", f"“{clean}” already exists there. Please choose another name.", f"«{clean}» ya existe ahí. Elige otro nombre.", f"« {clean} » existe déjà à cet endroit. Choisissez un autre nom."))
    folder.mkdir(parents=True, exist_ok=True)
    return folder.resolve()


def start_empty_project(folder: Path, root: Path, sport: str) -> None:
    """A project without frames, as "Prepare working folder" creates it for a folder of images."""
    if sport not in SPORT_CATEGORIES:
        raise RuntimeError(localized("Unbekannte Sportart.", "Unknown sport.", "Deporte desconocido.", "Sport inconnu."))
    now = utc_now()
    for directory in ("frames", "dataset", "runs", "exports"):
        (root / directory).mkdir(parents=True, exist_ok=True)
    atomic_json(root / "project.json", {
        "schemaVersion": 2, "name": folder.name, "sourceFolder": str(folder), "createdAt": now, "updatedAt": now,
        "framesPerVideo": DEFAULT_FRAMES_PER_VIDEO, "frames": [], "sport": sport,
    })
    STATE.update(project=load_project(root))


def load_project(root: Path) -> dict | None:
    path = root / "project.json"
    if not path.is_file():
        return None
    project = json.loads(path.read_text(encoding="utf-8"))
    if field_geometry.needs_migration(project):
        # 0.29: one field outline per video. The old single outline is copied to every video
        # (and kept as fieldGeometryBeforePerVideo); a backup of project.json comes first.
        backup_project(root, "feldgrenze-pro-video")
        field_geometry.migrate(project)
        atomic_json(path, project)
    return project


def trained_classes(root: Path | None, project: dict | None) -> set[str]:
    """The classes of the active model (else of the last training); empty when none is known."""
    if root is None:
        return set()
    snapshot = model_library_snapshot(root)
    active = next((item for item in snapshot["packages"] if item.get("packageID") == snapshot.get("activePackageID")), None)
    classes = set((active or {}).get("classes") or []) or set(((project or {}).get("lastTraining") or {}).get("classes") or [])
    return {str(name) for name in classes}


def model_library_snapshot(root: Path | None) -> dict:
    if root is None:
        return {"packages": [], "activePackageID": None}
    packages = []
    library = root / "models" / "library"
    if library.is_dir():
        for manifest_path in sorted(library.glob("*/manifest.json")):
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                packages.append({
                    "packageID": manifest.get("packageID"),
                    "displayName": manifest.get("displayName") or manifest.get("packageID"),
                    "createdAt": manifest.get("createdAt"),
                    "sport": manifest.get("sport"),
                    "modelSize": manifest.get("modelSize"),
                    "classes": manifest.get("classes", []),
                    "description": manifest.get("description"),
                    "source": manifest.get("source"),
                    "statistics": manifest.get("statistics", {}),
                    "validationMetrics": manifest.get("validationMetrics") or (manifest.get("trainingSummary") or {}).get("validationMetrics", {}),
                    "testMetrics": manifest.get("testMetrics") or (manifest.get("trainingSummary") or {}).get("testMetrics", {}),
                })
            except (OSError, ValueError, TypeError, json.JSONDecodeError):
                continue
    active_id = None
    active_path = root / "models" / "active.json"
    if active_path.is_file():
        try:
            active_id = json.loads(active_path.read_text(encoding="utf-8")).get("packageID")
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            pass
    def score_metrics(metrics: dict) -> float | None:
        for key, value in metrics.items():
            normalized = str(key).lower().replace("val/", "").replace("val_", "")
            normalized = normalized.replace("test/", "").replace("test_", "")
            if normalized in {"map_50_95", "map50_95", "ap/ball", "ap_ball"}:
                try:
                    return float(value)
                except (TypeError, ValueError):
                    return None
        return None
    def score(item: dict) -> float | None:
        test_score = score_metrics(item.get("testMetrics") or {})
        return test_score if test_score is not None else score_metrics(item.get("validationMetrics") or {})
    scored = [(score(item), item.get("packageID")) for item in packages]
    scored = [item for item in scored if item[0] is not None]
    best_id = max(scored, default=(None, None), key=lambda item: item[0])[1]
    for item in packages:
        item["isActive"] = item.get("packageID") == active_id
        item["isBest"] = item.get("packageID") == best_id
        item["validationScore"] = score_metrics(item.get("validationMetrics") or {})
        item["testScore"] = score_metrics(item.get("testMetrics") or {})
    packages.sort(key=lambda item: (not item["isActive"], not item["isBest"], str(item.get("createdAt") or "")))
    return {"packages": packages, "activePackageID": active_id, "bestPackageID": best_id}


# --- removing a video --------------------------------------------------------------------------

def open_project() -> tuple[Path, dict]:
    root, project = STATE.project_root, STATE.project
    if root is None or project is None:
        raise RuntimeError(localized("Kein lokales Projekt geöffnet.", "No local project is open.", "No hay ningún proyecto local abierto.", "Aucun projet local n’est ouvert."))
    return root, project


def remove_video(payload: dict) -> None:
    """Takes all images of a video out of the project. They move to "removed" and can be brought back
    until the next video is removed. The video file itself is never touched."""
    root, project = open_project()
    ids = payload.get("videoIDs")
    wanted = {str(item) for item in ids} if isinstance(ids, list) else set()
    frames = project.get("frames") or []
    gone = [frame for frame in frames if str(frame.get("videoID")) in wanted]
    if not gone:
        raise RuntimeError(localized("Dieses Video ist nicht im Projekt.", "This video is not in the project.", "Este vídeo no está en el proyecto.", "Cette vidéo n’est pas dans le projet."))
    frames_root = (root / "frames").resolve()
    if any(frames_root not in (root / str(frame.get("relativePath", ""))).resolve().parents for frame in gone):
        raise RuntimeError(localized("Ungültiger Frame-Pfad.", "Invalid frame path.", "Ruta de fotograma no válida.", "Chemin d’image non valide."))
    kept = [frame for frame in frames if str(frame.get("videoID")) not in wanted]
    names = {str(frame.get("videoName") or "") for frame in gone} - {str(frame.get("videoName") or "") for frame in kept}
    changed = dict(project)
    entry = {"frames": gone, "position": next(index for index, frame in enumerate(frames) if str(frame.get("videoID")) in wanted)}
    for key, owners in (("videoSources", wanted), ("videoRoles", wanted), ("fieldGeometries", names)):
        values = project.get(key)
        if isinstance(values, dict):
            entry[key] = {owner: value for owner, value in values.items() if owner in owners}
            changed[key] = {owner: value for owner, value in values.items() if owner not in owners}
    changed.update(frames=kept, updatedAt=utc_now())

    backup_project(root, "video-entfernt")
    removed = root / "removed"
    shutil.rmtree(removed, ignore_errors=True)
    (removed / "frames").mkdir(parents=True)
    # In this order an interruption never leaves the project with images that are missing.
    atomic_json(removed / "video.json", entry)
    atomic_json(root / "project.json", changed)
    STATE.update(project=changed)
    for frame in gone:
        image = root / str(frame["relativePath"])
        if image.is_file():
            shutil.move(str(image), str(removed / "frames" / image.name))
        for split in ("train", "valid", "test"):
            (root / "dataset" / split / image.name).unlink(missing_ok=True)
    if any(frame.get("heldOut") for frame in gone):
        for name in ("ground-truth.json", "latest.json"):  # the model test no longer matches its images
            (root / "benchmarks" / name).unlink(missing_ok=True)
    STATE.update(message=localized(
        f"{len(gone)} Bilder aus dem Projekt entfernt. Das Video bleibt unverändert.", f"{len(gone)} images removed from the project. The video remains unchanged.",
        f"{len(gone)} imágenes quitadas del proyecto. El vídeo no cambia.", f"{len(gone)} images retirées du projet. La vidéo reste inchangée.",
    ))


def restore_video() -> None:
    """Brings the video removed last back, with its boxes, outline and role."""
    root, project = open_project()
    removed = root / "removed"
    try:
        entry = json.loads((removed / "video.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise RuntimeError(localized("Es gibt nichts wiederherzustellen.", "There is nothing to bring back.", "No hay nada que restaurar.", "Il n’y a rien à restaurer.")) from None
    frames = project.get("frames") or []
    if {str(frame.get("videoID")) for frame in entry["frames"]} & {str(frame.get("videoID")) for frame in frames}:
        raise RuntimeError(localized("Dieses Video ist schon wieder im Projekt.", "This video is already back in the project.", "Este vídeo ya está de nuevo en el proyecto.", "Cette vidéo est déjà de retour dans le projet."))
    for frame in entry["frames"]:
        image = root / str(frame["relativePath"])
        saved = removed / "frames" / image.name
        if saved.is_file() and not image.exists():
            shutil.move(str(saved), str(image))
    back = [frame for frame in entry["frames"] if (root / str(frame["relativePath"])).is_file()]
    changed = dict(project)
    position = min(int(entry.get("position") or 0), len(frames))
    changed.update(frames=[*frames[:position], *back, *frames[position:]], updatedAt=utc_now())
    for key in ("videoSources", "videoRoles", "fieldGeometries"):
        if entry.get(key):
            changed[key] = {**entry[key], **(project.get(key) or {})}
    backup_project(root, "video-zurueck")
    atomic_json(root / "project.json", changed)
    shutil.rmtree(removed, ignore_errors=True)
    STATE.update(project=changed, message=localized(
        f"{len(back)} Bilder sind wieder im Projekt.", f"{len(back)} images are back in the project.",
        f"{len(back)} imágenes están de nuevo en el proyecto.", f"{len(back)} images sont de retour dans le projet.",
    ))
