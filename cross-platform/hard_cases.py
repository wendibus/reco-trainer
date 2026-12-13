"""Finds the pictures a model has trouble with, for labeling: short moments spread over whole videos
are searched for the ball, and one picture is kept of every stretch that went wrong. The user answers
picture by picture; only answered pictures enter the project.

Answers and pictures wait in .runtime/hard-cases, so a break or a restart loses nothing.
Standard library only. Must never import local_worker, which runs as a script (__main__).
"""

from __future__ import annotations

import json
import shutil
import threading
import uuid
from pathlib import Path

import teachers
from ml_labeling import check_same_video, find_video_source, ml_labeling_extractors, ml_labeling_job, video_key
from project_store import SPORT_CATEGORIES, load_project, model_library_snapshot, trained_classes
from video_files import extract_frames_for_video, media_info
from worker_base import OperationCancelled, atomic_json, backup_project, ml_venv, raise_if_cancelled, utc_now, venv_python_path
from worker_run import find_ml_worker, run_json
from worker_state import STATE, localized

RATE = 6.0            # images per second: enough to see gaps and jumps of a ball
MOMENT_SECONDS = 4.0
EFFORT = {"quick": 12, "normal": 30, "thorough": 80}  # moments over all chosen videos
LIMIT = {"quick": 20, "normal": 40, "thorough": 80}   # more would not be answered in one go
CONTEXT = 6           # pictures before and after, to see the ball move
SAME_MOMENT = 0.3     # seconds; closer to a project image shows nothing new
SURE = 0.25           # below this a find is only a suggestion, as in the ball tracking
EDGE = 0.03           # titles, setting up
LOCK = threading.Lock()
OTHER_VIDEOS: dict[str, dict[str, Path]] = {}  # per project: videos chosen by hand, not in the project (yet)


def ball_class(project: dict) -> str:
    return "puck" if project.get("sport") == "hockey" else "ball"


def opened() -> tuple[Path, dict]:
    if STATE.project_root is None or STATE.project is None:
        raise RuntimeError(localized("Zuerst ein Trainingsprojekt öffnen.", "Open a training project first.", "Primero abre un proyecto de entrenamiento.", "Ouvrez d’abord un projet d’entraînement."))
    return STATE.project_root, STATE.project


def folder_of(root: Path) -> Path:
    return root / ".runtime" / "hard-cases"


def load(root: Path) -> dict:
    try:
        data = json.loads((folder_of(root) / "cases.json").read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("cases"), list):
            return data
    except (OSError, ValueError):
        pass
    return {"cases": [], "runs": 0}


def save(root: Path, data: dict) -> None:
    """Writes the list and deletes the pictures nothing in it needs any more."""
    folder = folder_of(root)
    folder.mkdir(parents=True, exist_ok=True)
    atomic_json(folder / "cases.json", data)
    used = {moment["file"] for case in data["cases"] for moment in case["trail"]}
    for path in folder.glob("*/*.jpg"):
        if f"{path.parent.name}/{path.name}" not in used:
            path.unlink(missing_ok=True)
    for path in folder.iterdir():
        if path.is_dir() and not any(path.iterdir()):
            path.rmdir()


def image_path(root: Path, name: str) -> Path | None:
    folder = folder_of(root).resolve()
    target = (folder / name).resolve()
    return target if folder in target.parents and target.suffix == ".jpg" and target.is_file() else None


def videos_of(root: Path, project: dict) -> dict[str, dict]:
    """The videos that can be searched, by key. A video that only supplies the independent test is not
    offered: nothing of it may be trained on."""
    videos: dict[str, dict] = {}
    for frame in project.get("frames") or []:
        key = str(frame.get("videoID") or "")
        if not key or key.startswith("import-") or (frame.get("mlLabeling") or {}).get("crop"):
            continue
        entry = videos.setdefault(key, {"id": key, "name": str(frame.get("videoName") or ""), "images": 0, "test": [], "source": None})
        entry["images"] += 1
        if frame.get("heldOut"):
            entry["test"].append(float(frame.get("timestamp") or 0))
    videos = {key: entry for key, entry in videos.items() if len(entry["test"]) < entry["images"]}
    for key, entry in videos.items():
        entry["source"] = find_video_source(project, key, STATE.selected_folder)
    for key, path in OTHER_VIDEOS.get(str(root), {}).items():
        if path.is_file():
            videos.setdefault(key, {"id": key, "name": path.name, "images": 0, "test": [], "source": path})
    return videos


def hard_cases_info() -> dict:
    root, project = opened()
    return {
        "cases": load(root)["cases"],
        "videos": [{"id": entry["id"], "name": entry["name"], "images": entry["images"], "found": entry["source"] is not None} for entry in videos_of(root, project).values()],
        "modelKnowsBall": ball_class(project) in trained_classes(root, project),
    }


def add_hard_case_video(video_id: str, video: Path) -> dict:
    """A file picked by hand: where a video of the project is now, or another video."""
    root, project = opened()
    if video_id:
        check_same_video(project, video_id, video, root)
    else:
        video_id = video_key(video)
        if any(str(frame.get("videoID")) == video_id for frame in project.get("frames") or []) and video_id not in videos_of(root, project):
            raise RuntimeError(localized(
                "Dieses Video liefert die unabhängigen Testbilder. Es darf nicht ins Training.", "This video supplies the independent test images. It must not be trained on.",
                "Este vídeo aporta las imágenes de prueba independientes. No debe entrenarse.", "Cette vidéo fournit les images de test indépendantes. Elle ne doit pas être entraînée.",
            ))
    if any(str(frame.get("videoID")) == video_id for frame in project.get("frames") or []):
        project = load_project(root) or project
        project.setdefault("videoSources", {})[video_id] = str(video)
        atomic_json(root / "project.json", project)
        STATE.update(project=project)
    else:
        OTHER_VIDEOS.setdefault(str(root), {})[video_id] = video
    return {"id": video_id}


def moments(duration: float, count: int, run: int, closed: tuple[float, float] | None = None) -> list[tuple[float, float]]:
    """(start, length) of `count` short stretches spread over a video. Every run looks at other places.
    closed: a stretch that belongs to the independent test."""
    low, high = duration * EDGE, duration * (1 - EDGE)
    length = min(MOMENT_SECONDS, high - low)
    if length < 1:
        return []
    count = max(1, min(count, int((high - low) / length)))
    share = (high - low - length) / count
    shift = (0.5 + run * 0.618034) % 1
    starts = [low + share * (index + shift) for index in range(count)]
    return [(start, length) for start in starts if not (closed and start < closed[1] and start + length > closed[0])]


def boxed(ball: dict | None) -> dict | None:
    """A detection (centre and size) as a box with its top left corner."""
    if not ball or not ball.get("width") or not ball.get("height"):
        return None
    return {"x": ball["x"] - ball["width"] / 2, "y": ball["y"] - ball["height"] / 2, "width": ball["width"], "height": ball["height"], "confidence": ball.get("confidence")}


def odd_one_out(frames: list[dict], first: int, last: int) -> int:
    """Of the detections around a jump, the one furthest from all others: most likely the mistake."""
    seen = [index for index in range(first, last + 1) if frames[index].get("ball")]

    def distance(index: int) -> float:
        here = frames[index]["ball"]
        return sum(((here["x"] - frames[other]["ball"]["x"]) ** 2 + (here["y"] - frames[other]["ball"]["y"]) ** 2) ** 0.5 for other in seen)

    return max(seen, key=lambda index: (round(distance(index)), -float(frames[index]["ball"].get("confidence") or 0)))


def one_case(kind: str, frames: list[dict], index: int) -> dict:
    trail = range(max(0, index - CONTEXT), min(len(frames), index + CONTEXT + 1))
    return {
        "kind": kind, "timestamp": frames[index]["timestamp"], "width": frames[index]["width"], "height": frames[index]["height"],
        "guess": boxed(frames[index].get("ball")), "at": index - trail.start,
        "trail": [{"file": frames[item]["file"], "ball": boxed(frames[item].get("ball"))} for item in trail],
    }


def cases_of(frames: list[dict]) -> list[dict]:
    """One picture of every stretch of a moment where the model most likely got something wrong."""
    found = []
    for scene in teachers.tracking_scenes(frames, limit=0):
        pick: dict = {}
        if scene["kind"] == "jump":
            index = odd_one_out(frames, scene["start"], scene["end"])
        elif scene["kind"] == "weak":
            index = min(range(scene["start"], scene["end"] + 1), key=lambda item: float(frames[item]["ball"].get("confidence") or 0))
        else:
            if not scene["picks"]:
                continue
            # A picture with a weak find in it is answered with one key instead of a search for the ball.
            middle = scene["picks"][len(scene["picks"]) // 2]
            offered = scene["picks"] if scene["kind"] == "gap" else [middle, *({"index": item} for item in range(scene["start"], scene["end"] + 1))]
            pick = max(offered, key=lambda item: (float((frames[item["index"]].get("maybe") or {}).get("confidence") or 0), item is middle))
            index = pick["index"]
        case = one_case(scene["kind"], frames, index)
        maybe = frames[index].get("maybe")
        # In a gap the detections around it say where the ball must be; a weak find elsewhere is none.
        if maybe and ("radius" not in pick or ((maybe["x"] - pick["x"]) ** 2 + (maybe["y"] - pick["y"]) ** 2) ** 0.5 <= pick["radius"]):
            case["guess"] = boxed(maybe)
            if case["kind"] == "lost":
                case["kind"] = "weak"  # seen after all, only not believed
        found.append(case)
    return found


def still_cases(stretches: list[list[dict]]) -> list[tuple[int, dict]]:
    """(number of the moment, case) for every place of one video where the model sees a ball again and
    again, at quite different times: a lamp, a logo, a ball nobody plays with. Nothing is missing and
    nothing jumps there, so cases_of finds none of it."""
    spots: dict[tuple[int, int], dict[int, list[int]]] = {}
    for number, frames in enumerate(stretches):
        for index, frame in enumerate(frames):
            if frame.get("ball"):
                cell = max(frame["width"], frame["height"]) * 0.015
                spots.setdefault((round(frame["ball"]["x"] / cell), round(frame["ball"]["y"] / cell)), {}).setdefault(number, []).append(index)
    found: list[tuple[int, dict]] = []
    taken: list[tuple[int, int]] = []
    often = {spot: {number: seen for number, seen in places.items() if len(seen) >= 3} for spot, places in spots.items()}
    for spot, places in sorted(often.items(), key=lambda item: -len(item[1])):
        if len(places) < max(3, len(stretches) * 0.2) or any(abs(spot[0] - x) <= 1 and abs(spot[1] - y) <= 1 for x, y in taken):
            continue
        taken.append(spot)
        # Two pictures: what is there can be hidden or look different at another time.
        numbers = sorted(places)
        for number in {numbers[0], numbers[-1]}:
            found.append((number, one_case("still", stretches[number], places[number][len(places[number]) // 2])))
    return found[:8]


def choose(cases: list[dict], limit: int) -> list[dict]:
    """The most useful ones: clear mistakes first, at most a third pictures in which the ball may simply
    not be there, and never two of the same second."""
    kept: list[dict] = []
    lost = 0
    for kind in ("still", "jump", "gap", "weak", "lost"):
        # One of every moment before a second one of the same moment.
        turns: dict[int, int] = {}
        ranked = []
        for case in (item for item in cases if item["kind"] == kind):
            turns[case["moment"]] = turns.get(case["moment"], 0) + 1
            # Jumping through the moments keeps the choice spread over the video when the limit cuts it.
            ranked.append((turns[case["moment"]], case["moment"] * 0.618034 % 1, case))
        for _turn, _place, case in sorted(ranked, key=lambda item: item[:2]):
            if len(kept) >= limit or (kind == "lost" and lost >= max(1, limit // 3)):
                break
            if any(other["videoID"] == case["videoID"] and abs(other["timestamp"] - case["timestamp"]) < 1 for other in kept):
                continue
            kept.append(case)
            lost += kind == "lost"
    return sorted(kept, key=lambda case: (case["videoName"], case["timestamp"]))


def find_hard_cases_job(payload: dict) -> None:
    folder: Path | None = None
    done = False
    try:
        root, project = opened()
        python = venv_python_path(ml_venv(root))
        if not python.is_file():
            raise RuntimeError(localized("ML-Umgebung fehlt. Zuerst „ML einrichten“ anklicken.", "The ML environment is missing. Click “Set up ML” first.", "Falta el entorno de ML. Primero haz clic en «Configurar ML».", "L’environnement ML est manquant. Cliquez d’abord sur « Configurer le ML »."))
        wanted = {str(item) for item in payload.get("videos") or []}
        videos = [entry for key, entry in videos_of(root, project).items() if key in wanted and entry["source"]]
        if not videos:
            raise RuntimeError(localized("Bitte mindestens ein Video auswählen.", "Please choose at least one video.", "Elige al menos un vídeo.", "Choisissez au moins une vidéo."))
        effort = payload.get("effort") if payload.get("effort") in EFFORT else "normal"
        tag = uuid.uuid4().hex[:8]
        folder = folder_of(root) / tag
        folder.mkdir(parents=True)

        def stage(index: int, label: str, **values) -> None:
            STATE.update(operation="hard-cases", busy=True, progress=0.0, error=None, detail=None, stage={"index": index, "count": 2, "label": label}, message=f"{label} …", **values)

        stage(1, localized("Stellen aus den Videos holen", "Take moments from the videos", "Extraer momentos de los vídeos", "Extraire des moments des vidéos"), log=[])
        ffmpeg, apple_extractor = ml_labeling_extractors(root)
        info = {entry["id"]: media_info(entry["source"], apple_extractor) for entry in videos}
        total = sum(item[0] for item in info.values())
        runs = int(load(root).get("runs") or 0)
        plan = []
        for entry in videos:
            test = entry["test"]
            closed = (min(test) - 5, max(test) + 5) if test else None
            share = max(1, round(EFFORT[effort] * info[entry["id"]][0] / max(total, 1)))
            plan += [(entry, start, length) for start, length in moments(info[entry["id"]][0], share, runs, closed)]
        stretches = []
        for number, (entry, start, length) in enumerate(plan):
            raise_if_cancelled()
            STATE.update(progress=number / len(plan), detail={"phase": "extract", "videoIndex": videos.index(entry) + 1, "videoCount": len(videos), "videoName": entry["name"], "framesDone": number * int(MOMENT_SECONDS * RATE), "framesTarget": len(plan) * int(MOMENT_SECONDS * RATE), "startedAt": 0})
            duration, width, height = info[entry["id"]]
            generated, rate, out_width, out_height = extract_frames_for_video(
                entry["source"], duration, width, height, max(1, round(length * RATE)), folder, f"m{number:03d}", ffmpeg, apple_extractor,
                localized("Bildextraktion fehlgeschlagen", "Image extraction failed", "La extracción de imágenes falló", "L’extraction des images a échoué"), section=(start, length, RATE),
            )
            stretches.append((entry, [{"name": path.name, "file": f"{tag}/{path.name}", "timestamp": start + index / rate, "width": out_width, "height": out_height} for index, path in enumerate(generated)]))
        raise_if_cancelled()
        if not any(frames for _entry, frames in stretches):
            raise RuntimeError(localized("Aus den Videos ließen sich keine Bilder lesen.", "No images could be read from the videos.", "No se pudieron leer imágenes de los vídeos.", "Aucune image n’a pu être lue dans les vidéos."))

        stage(2, localized("Ball suchen", "Look for the ball", "Buscar el balón", "Chercher le ballon"))
        library = model_library_snapshot(root)
        active = next((item for item in library["packages"] if item.get("packageID") == library.get("activePackageID")), None) or {}
        size = active.get("modelSize") if active.get("modelSize") in {"nano", "small", "medium", "large"} else "nano"
        options = ["--project", str(root), "--frames-dir", str(folder), "--model", str(size), "--language", STATE.language]

        def report(done_images: int, all_images: int) -> None:
            STATE.update(progress=done_images / max(all_images, 1))

        balls = {item["file"]: item.get("ball") for item in run_json([str(python), str(find_ml_worker()), "find-balls-closely", *options], on_progress=report).get("frames", [])}
        cases = []
        known = [(str(frame.get("videoID")), float(frame.get("timestamp") or 0)) for frame in project.get("frames") or []]
        with LOCK:
            answered = [case for case in load(root)["cases"] if case.get("answer")]
        known += [(case["videoID"], case["timestamp"]) for case in answered]
        for _entry, frames in stretches:
            for frame in frames:
                ball = balls.get(frame["name"])
                frame["ball"], frame["maybe"] = (ball, None) if ball and ball["confidence"] >= SURE else (None, ball)
        for entry in videos:
            own = [(number, frames) for number, (owner, frames) in enumerate(stretches) if owner is entry]
            suspects = [(own[position][0], case) for position, case in still_cases([frames for _number, frames in own])]
            for number, case in [*suspects, *((number, case) for number, frames in own for case in cases_of(frames))]:
                if not any(video == entry["id"] and abs(moment - case["timestamp"]) < SAME_MOMENT for video, moment in known):
                    cases.append({"id": uuid.uuid4().hex, "moment": number, "videoID": entry["id"], "videoName": entry["name"], "source": str(entry["source"]), **case})
        cases = choose(cases, LIMIT[effort])

        raise_if_cancelled()
        with LOCK:
            data = load(root)
            answered = [case for case in data["cases"] if case.get("answer")]
            save(root, {"cases": [*answered, *cases], "runs": runs + 1})
        done = True
        STATE.update(operation="ready", busy=False, progress=1.0, detail=None, stage=None, message=localized(
            f"{len(cases)} knifflige Bilder gefunden.", f"{len(cases)} tricky images found.", f"{len(cases)} imágenes difíciles encontradas.", f"{len(cases)} images difficiles trouvées.",
        ) if cases else localized(
            "An den geprüften Stellen ist nichts Neues aufgefallen. Suche gründlicher oder in einem anderen Video.", "Nothing new stood out at the places checked. Search more thoroughly or in another video.",
            "No llamó la atención nada nuevo en los puntos revisados. Busca más a fondo o en otro vídeo.", "Rien de nouveau aux endroits vérifiés. Cherche plus en détail ou dans une autre vidéo.",
        ))
    except OperationCancelled:
        STATE.update(operation="cancelled", busy=False, progress=0.0, detail=None, stage=None, error=None, message=localized("Suche abgebrochen.", "Search cancelled.", "Búsqueda cancelada.", "Recherche annulée."))
    except Exception as error:
        STATE.append_log(str(error))
        STATE.update(operation="error", busy=False, detail=None, stage=None, error=str(error), message=localized("Die Suche ist fehlgeschlagen.", "The search failed.", "La búsqueda falló.", "La recherche a échoué."))
    finally:
        if folder is not None and not done:
            shutil.rmtree(folder, ignore_errors=True)


def answer_hard_case(payload: dict) -> None:
    """answer: {"x", "y", "width", "height"} = there is the ball, "none" = no ball to be seen,
    "skip" = do not use this picture, None = take the answer back."""
    root, _project = opened()
    answer = payload.get("answer")
    with LOCK:
        data = load(root)
        case = next((item for item in data["cases"] if item["id"] == str(payload.get("id"))), None)
        if case is None:
            raise RuntimeError(localized("Dieses Bild ist nicht mehr in der Liste.", "This image is no longer in the list.", "Esta imagen ya no está en la lista.", "Cette image n’est plus dans la liste."))
        if isinstance(answer, dict):
            left, top = max(0.0, float(answer["x"])), max(0.0, float(answer["y"]))
            right = min(float(case["width"]), float(answer["x"]) + float(answer["width"]))
            bottom = min(float(case["height"]), float(answer["y"]) + float(answer["height"]))
            if right - left < 1 or bottom - top < 1:
                raise RuntimeError(localized("Die Markierung liegt nicht im Bild.", "The mark is not inside the image.", "La marca no está dentro de la imagen.", "Le repère n’est pas dans l’image."))
            answer = {"x": left, "y": top, "width": right - left, "height": bottom - top}
        elif answer not in ("none", "skip", None):
            raise RuntimeError("unknown answer")
        case["answer"] = answer
        atomic_json(folder_of(root) / "cases.json", data)


def adopt_hard_cases_job(payload: dict) -> None:
    """Puts the answered pictures into the project. Where the project also has other classes, they wait
    as candidates and the own model marks those classes: an unmarked player in a training image
    would teach the model that it is background."""
    copied: list[Path] = []
    try:
        root, project = opened()
        project = load_project(root) or project
        ball = ball_class(project)
        with LOCK:
            data = load(root)
        ready = [case for case in data["cases"] if case.get("answer") and case["answer"] != "skip"]
        if not ready:
            raise RuntimeError(localized("Noch kein Bild beantwortet.", "No image answered yet.", "Aún no hay ninguna imagen respondida.", "Aucune image n’a encore de réponse."))
        STATE.update(operation="hard-cases", busy=True, progress=0.0, error=None, log=[], detail=None, stage=None, message=localized("Übernehme Bilder …", "Adding images …", "Añadiendo imágenes …", "Ajout des images …"))
        used = {box.get("category") for frame in project.get("frames") or [] for box in frame.get("annotations") or []}
        others = [name for name in SPORT_CATEGORIES.get(str(project.get("sport")), []) if name != ball and name in used]
        backup_project(root, "knifflige-bilder")
        (root / "frames").mkdir(exist_ok=True)
        test = {str(frame.get("videoID")) for frame in project.get("frames") or [] if frame.get("heldOut")}
        test -= set(videos_of(root, project))  # became a pure test video since the search
        known = {frame["id"] for frame in project.get("frames") or []}
        added: list[dict] = []
        for case in ready:
            source = image_path(root, case["trail"][case["at"]]["file"])
            identity = str(uuid.uuid5(uuid.NAMESPACE_URL, f"hard-case:{case['videoID']}:{round(case['timestamp'] * 1000)}"))
            if source is None or identity in known or case["videoID"] in test:
                continue
            target = root / "frames" / f"hard-{case['videoID']}-{round(case['timestamp'] * 1000):08d}.jpg"
            shutil.copyfile(source, target)
            copied.append(target)
            box = case["answer"] if isinstance(case["answer"], dict) else None
            added.append({
                "id": identity, "relativePath": f"frames/{target.name}", "videoID": case["videoID"], "videoName": case["videoName"],
                "timestamp": case["timestamp"], "width": case["width"], "height": case["height"], "origin": f"hard-{case['kind']}",
                "annotations": [{"id": str(uuid.uuid4()), "category": ball, **box, "confidence": None, "source": "manual"}] if box else [],
                **({"reviewStatus": "candidate"} if others else {"reviewStatus": "reviewed", "reviewedAt": utc_now(), **({} if box else {"emptyConfirmed": True})}),
            })
            project.setdefault("videoSources", {}).setdefault(case["videoID"], case["source"])
        frames = project.get("frames") or []
        for frame in added:
            own = [position for position, item in enumerate(frames) if item.get("videoID") == frame["videoID"]]
            later = [position for position in own if float(frames[position].get("timestamp") or 0) > frame["timestamp"]]
            frames.insert(later[0] if later else own[-1] + 1 if own else len(frames), frame)
        project["frames"] = frames
        project["updatedAt"] = utc_now()
        atomic_json(root / "project.json", project)
        copied = []
        with LOCK:
            data = load(root)
            save(root, {**data, "cases": [case for case in data["cases"] if not case.get("answer")]})
        STATE.update(project=project, operation="ready", busy=False, progress=1.0, message=localized(
            f"{len(added)} Bilder ins Projekt übernommen.", f"{len(added)} images added to the project.", f"{len(added)} imágenes añadidas al proyecto.", f"{len(added)} images ajoutées au projet.",
        ))
    except OperationCancelled:
        for path in copied:
            path.unlink(missing_ok=True)
        STATE.update(operation="cancelled", busy=False, progress=0.0, error=None, message=localized("Abgebrochen. Das Projekt ist unverändert.", "Cancelled. The project is unchanged.", "Cancelado. El proyecto no ha cambiado.", "Annulé. Le projet est inchangé."))
        return
    except Exception as error:
        for path in copied:
            path.unlink(missing_ok=True)
        STATE.append_log(str(error))
        STATE.update(operation="error", busy=False, error=str(error), message=localized("Die Bilder konnten nicht übernommen werden.", "The images could not be added.", "No se pudieron añadir las imágenes.", "Les images n’ont pas pu être ajoutées."))
        return
    if others and added:
        ml_labeling_job({"source": "project", "frameIds": [frame["id"] for frame in added], "methods": ["model"], "categories": others})
