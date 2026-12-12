"""The project on disk: project.json, the classes per sport and the models in the library.

Standard library only. Must never import local_worker,
which runs as a script (__main__).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import field_geometry
import teachers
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
