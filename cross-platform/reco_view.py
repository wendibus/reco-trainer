"""Follows the ball the way the Reco camera app does, to see what a model will do there: the two camera
videos are searched one by one and whole, the finds are placed in the shared view with the match's
calibration, and Reco's rules decide which find is the ball. Nothing here may be better than Reco.

Written from the behaviour of Reco (commit fedd351, November 2026); when Reco changes, change it here.
Runs inside the ML environment (numpy, cv2 and onnxruntime are only imported where needed).
Must never import local_worker.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

CAMERAS = ("left", "right")
BALL_NAMES = ("ball", "sports ball")
PLAYER_NAME = "person"
CONFIDENCE = {"field": 0.10, "ball": 0.25}   # what Reco asks for in its two tracking modes
MAX_JUMP = {"field": 0.8, "ball": 0.5}       # radians
NEAR_PLAYER = 0.20                           # radians
HOLD_FRAMES = 20                             # pictures of the video, not searches
EVERY = 3                                    # Reco's app searches every third picture
PLANE_WIDTH = 1.0


class CalibrationError(ValueError):
    pass


def load_calibration(path: Path) -> dict[str, Any]:
    """Reco's calibration file; also one that keeps it under "calibration_source_pixels"."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data = data.get("calibration_source_pixels") or data
        cameras = {}
        for side in CAMERAS:
            values = data[f"{side}_uniforms"]
            camera = {key: float(values[key]) for key in ("width", "height", "fx", "fy", "cx", "cy")}
            camera["d"] = [float(item) for item in values["d"]]
            if len(camera["d"]) != 4 or min(camera["width"], camera["height"], camera["fx"], camera["fy"]) <= 0:
                raise ValueError(side)
            cameras[side] = camera
        layout = {key: float(data["params"].get(key) or 0) for key in ("intersect", "xTy", "xRz", "xRx", "zRx", "zRz", "cameraAxisOffset")}
        if layout["cameraAxisOffset"] == 0:
            raise ValueError("cameraAxisOffset")
        field = data.get("field_roi") or {}
        return {"cameras": cameras, "layout": layout, "offset": int(data.get("sync_offset") or 0),
                "field": {side: [(float(x), float(y)) for x, y in field.get(side) or []] for side in CAMERAS}}
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise CalibrationError(str(error)) from error


def flat_point(x: float, y: float, camera: dict[str, Any]) -> tuple[float, float] | None:
    """A place in the camera picture (0..1) -> the same place without the lens bending (0..1 inside the
    picture, more outside). Newton's method on the fisheye curve t(1 + k1 t^2 + k2 t^4 + k3 t^6 + k4 t^8)."""
    fx, fy = camera["fx"] / camera["width"], camera["fy"] / camera["height"]
    cx, cy = camera["cx"] / camera["width"], camera["cy"] / camera["height"]
    dx, dy = (x - cx) / fx, (y - cy) / fy
    bent = math.hypot(dx, dy)
    if bent < 1e-12:
        return cx, cy
    angle = bent
    for _ in range(20):
        square = angle * angle
        value, slope = 1.0, 1.0
        for power, k in enumerate(camera["d"], start=1):
            value += k * square ** power
            slope += (2 * power + 1) * k * square ** power
        if abs(slope) < 1e-15:
            return None
        step = (angle * value - bent) / slope
        angle -= step
        if abs(step) < 1e-10:
            break
    stretch = math.tan(angle) / bent if abs(angle) >= 1e-12 else 1.0
    place = fx * dx * stretch + cx, fy * dy * stretch + cy
    return place if all(math.isfinite(value) for value in place) else None


def turned(roll: float, pitch: float, yaw: float) -> list[list[float]]:
    """Rotation about x, then y, then z."""
    sr, cr, sp, cp, sy, cy = math.sin(roll), math.cos(roll), math.sin(pitch), math.cos(pitch), math.sin(yaw), math.cos(yaw)
    return [[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr]]


def times(matrix: list[list[float]], vector: tuple[float, float, float]) -> tuple[float, float, float]:
    return tuple(sum(a * b for a, b in zip(row, vector)) for row in matrix)  # type: ignore[return-value]


def place_in_view(side: str, x: float, y: float, calibration: dict[str, Any]) -> tuple[float, float] | None:
    """A place in one camera picture (0..1) -> (yaw, pitch) in radians in the view both cameras share.
    Reco hangs the two pictures up as walls that meet in a corner and looks into that corner."""
    camera, layout = calibration["cameras"][side], calibration["layout"]
    flat = flat_point(x, y, camera)
    if flat is None:
        return None
    # The wall shows the picture enlarged: from -0.5 to 1.5 in both directions.
    on_wall = ((flat[0] + 0.5) / 2 - 0.5, (0.5 - (flat[1] + 0.5) / 2) / (camera["width"] / camera["height"]), 0.0)
    corner = PLANE_WIDTH / 2 * (1 - layout["intersect"])
    if side == "left":
        point = times(turned(layout["zRx"], 0, 0), times(turned(0, math.pi / 2, layout["zRz"]), on_wall))
        point = (point[0], point[1], point[2] + corner)
    else:
        point = times(turned(layout["xRx"], 0, layout["xRz"]), on_wall)
        point = (point[0] + corner, point[1] + layout["xTy"], point[2])
    eye = layout["cameraAxisOffset"]
    ray = (point[0] - eye, point[1], point[2] - eye)
    length = math.sqrt(sum(value * value for value in ray))
    if length < 1e-12:
        return None
    # The eye is at (e, 0, e) and looks at the origin: forward (-1, 0, -1)/sqrt 2, right (1, 0, -1)/sqrt 2.
    ahead = -math.copysign(1, eye) * (ray[0] + ray[2])
    aside = math.copysign(1, eye) * (ray[0] - ray[2])
    return math.atan2(-aside, ahead) if math.hypot(ray[0], ray[2]) > 1e-6 * length else 0.0, math.asin(max(-1.0, min(1.0, ray[1] / length)))


def inside(x: float, y: float, outline: list[tuple[float, float]]) -> bool:
    result = False
    for (x1, y1), (x2, y2) in zip(outline, outline[-1:] + outline[:-1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            result = not result
    return result


def on_field(find: dict[str, Any], calibration: dict[str, Any]) -> bool:
    """Reco ignores what is off the field: a player counts by the feet, everything else by its centre."""
    outline = calibration["field"][find["camera"]]
    if len(outline) < 3:
        return True
    if find["name"] != PLAYER_NAME:
        return inside(find["x"], find["y"], outline)
    return all(inside(find["x"], find["y"] + find["height"] * part, outline) for part in (0.5, 0.25))


class BallFollower:
    """Reco's rules for the ball. `step` is called once for every picture of the video, with the finds of
    the last search: between two searches Reco counts the same finds again."""

    def __init__(self, mode: str):
        self.jump = MAX_JUMP[mode]
        self.last: dict[str, Any] | None = None
        self.held = 0

    def step(self, balls: list[dict[str, Any]], players: list[dict[str, Any]]) -> tuple[str, dict[str, Any] | None]:
        """("tracking", the find), ("holding", the last find) or ("lost", None)."""
        def far(a: dict[str, Any], b: dict[str, Any]) -> float:
            return math.hypot(a["place"][0] - b["place"][0], a["place"][1] - b["place"][1])

        best, best_score = None, math.inf
        for ball in balls:
            if players and not any(far(ball, player) <= NEAR_PLAYER for player in players):
                continue
            if self.last is None:
                score = -ball["confidence"]
            else:
                distance = far(ball, self.last)
                if distance > self.jump:
                    continue
                score = distance - 0.1 * ball["confidence"]
            if score < best_score:
                best, best_score = ball, score
        if best is not None:
            self.last, self.held = best, 0
            return "tracking", best
        if self.last is not None and self.held < HOLD_FRAMES:
            self.held += 1
            return "holding", self.last
        self.last, self.held = None, 0
        return "lost", None


def follow(searches: list[list[dict[str, Any]]], every: int, mode: str) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """What Reco makes of the finds: one entry per search, and how many pictures of the video were
    tracking, holding and lost. A find has camera, name, x, y, width, height (0..1), confidence, place."""
    follower = BallFollower(mode)
    counts = {"tracking": 0, "holding": 0, "lost": 0}
    steps = []
    for finds in searches:
        placed = [find for find in finds if find["place"] is not None]
        balls = [find for find in placed if find["name"] in BALL_NAMES]
        players = [find for find in placed if find["name"] == PLAYER_NAME] if mode == "field" else []
        for number in range(every):
            state, ball = follower.step(balls, players)
            counts[state] += 1
            if number == 0:
                steps.append({"state": state, "ball": ball})
    return steps, counts


class Searcher:
    """One exported model file, run the way Reco runs it."""

    def __init__(self, path: Path, mode: str, calibration: dict[str, Any]):
        import onnxruntime
        from reco_export import open_file
        _, self.size = open_file(path)
        wanted = ("CUDAExecutionProvider", "CoreMLExecutionProvider", "DmlExecutionProvider")
        present = onnxruntime.get_available_providers()
        try:
            self.session = onnxruntime.InferenceSession(str(path), providers=[*(name for name in wanted if name in present), "CPUExecutionProvider"])
        except Exception:  # noqa: BLE001 - a graphics card that fails: the processor gives the same finds, only slower
            self.session = onnxruntime.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        text = self.session.get_modelmeta().custom_metadata_map.get("names", "")
        import ast
        self.names = {int(key): str(value) for key, value in ast.literal_eval(text).items()}
        self.mode, self.calibration = mode, calibration

    def search(self, side: str, pixels: Any) -> list[dict[str, Any]]:
        from reco_export import detect_like_reco
        height, width = pixels.shape[:2]
        finds = []
        for x1, y1, x2, y2, confidence, class_id in detect_like_reco(self.session, self.size, pixels, CONFIDENCE[self.mode]):
            x, y = (x1 + x2) / 2 / width, (y1 + y2) / 2 / height
            if not (math.isfinite(confidence) and 0 <= x <= 1 and 0 <= y <= 1):
                continue
            find = {"camera": side, "name": self.names.get(class_id, ""), "x": float(x), "y": float(y), "width": float(abs(x2 - x1) / width),
                    "height": float(abs(y2 - y1) / height), "confidence": float(confidence)}
            if on_field(find, self.calibration):
                find["place"] = place_in_view(side, find["x"], find["y"], self.calibration)
                finds.append(find)
        return finds


class Video:
    """Pictures of a video by their number, as Reco pairs the two cameras."""

    def __init__(self, path: Path):
        import cv2
        self.cv2, self.capture = cv2, cv2.VideoCapture(str(path))
        self.fps = float(self.capture.get(cv2.CAP_PROP_FPS) or 0)
        self.count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if not self.capture.isOpened() or self.fps <= 0 or self.count <= 0:
            raise ValueError(Path(path).name)

    def start(self, number: int) -> None:
        self.capture.set(self.cv2.CAP_PROP_POS_FRAMES, number)

    def next(self, every: int):
        """The next picture (BGR), or None at the end; the ones up to the next search are passed over."""
        good, picture = self.capture.read()
        for _ in range(every - 1):
            self.capture.grab()
        return picture if good else None


def sound_offset(videos: dict[str, Path], ffmpeg: str, fps: float, duration: float) -> int | None:
    """By how many pictures the right video has to be moved, heard from the sound as Reco does it when it
    makes a calibration: 20 seconds from the middle of the left video are looked for in the right one."""
    import subprocess
    import numpy as np
    rate, piece, reach = 8000, 20.0, 120.0

    def listen(path: Path, start: float, length: float):
        command = [ffmpeg, "-v", "error", "-ss", f"{start:.3f}", "-t", f"{length:.3f}", "-i", str(path), "-vn", "-ac", "1", "-ar", str(rate), "-f", "f32le", "-"]
        sound = np.frombuffer(subprocess.run(command, capture_output=True, check=False, timeout=120).stdout, dtype=np.float32).astype(np.float64)
        return (sound - sound.mean()) / sound.std() if len(sound) and sound.std() > 1e-6 else sound[:0]

    middle = max(0.0, duration / 2 - piece / 2)
    begin = max(0.0, middle - reach)
    try:
        wanted, heard = listen(videos["left"], middle, piece), listen(videos["right"], begin, middle - begin + piece + reach)
    except (OSError, subprocess.SubprocessError):
        return None
    if len(wanted) < rate * 2 or len(heard) <= len(wanted):
        return None
    size = 2 ** math.ceil(math.log2(len(heard) + len(wanted)))
    match = np.fft.irfft(np.fft.rfft(heard, size) * np.conj(np.fft.rfft(wanted, size)), size)[:len(heard) - len(wanted) + 1]
    best = int(match.argmax())
    others = np.concatenate([match[:max(0, best - rate // 10)], match[best + rate // 10:]])
    if len(others) and match[best] < 1.5 * others.max():
        return None  # nothing stands out: two different recordings, or only noise
    return round((begin + best / rate - middle) * fps)


def run(videos: dict[str, Path], calibration_path: Path, models: list[Path], folder: Path, mode: str = "field", start: float = 0.0,
        length: float = 25.0, every: int = EVERY, offset: int | None = None, progress: Callable[[int, int], None] | None = None) -> dict[str, Any]:
    """Search a section of both videos and write the searched pictures to `folder`."""
    import cv2
    calibration = load_calibration(calibration_path)
    offset = calibration["offset"] if offset is None else offset
    opened = {side: Video(videos[side]) for side in CAMERAS}
    fps = opened["left"].fps
    # A positive offset passes over pictures of the right video, a negative one of the left video.
    skipped = {"left": max(0, -offset), "right": max(0, offset)}
    first = max(0, round(start * fps))
    total = min([math.ceil(length * fps / every), *((video.count - skipped[side] - first) // every for side, video in opened.items())])
    if total < 1:
        raise ValueError("empty section")
    searchers = [Searcher(path, mode, calibration) for path in models]
    for side, video in opened.items():
        video.start(first + skipped[side])
    found: list[list[list[dict[str, Any]]]] = [[] for _ in models]
    sizes: dict[str, list[int]] = {}
    for number in range(total):
        if progress:
            progress(number, total)
        pictures = {side: video.next(every) for side, video in opened.items()}
        if any(picture is None for picture in pictures.values()):
            break
        for side, picture in pictures.items():
            sizes[side] = [picture.shape[1], picture.shape[0]]
            written, data = cv2.imencode(".jpg", picture, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not written:
                raise ValueError("jpg")
            (folder / f"{side}-{number:06d}.jpg").write_bytes(data.tobytes())
        colours = {side: cv2.cvtColor(picture, cv2.COLOR_BGR2RGB) for side, picture in pictures.items()}
        for searcher, searches in zip(searchers, found):
            searches.append([find for side in CAMERAS for find in searcher.search(side, colours[side])])
    results = []
    for searcher, searches in zip(searchers, found):
        steps, counts = follow(searches, every, mode)
        results.append({"steps": steps, "counts": counts, "players": PLAYER_NAME in searcher.names.values(),
                        # Balls Reco saw and did not take: they explain why it follows something else, or nothing.
                        "others": [[find for find in finds if find["name"] in BALL_NAMES and find is not step["ball"]] for finds, step in zip(searches, steps)]})
    return {"fps": fps / every, "videoFps": fps, "every": every, "start": first / fps, "count": len(found[0]), "offset": offset, "mode": mode,
            "duration": opened["left"].count / fps, "field": any(len(outline) >= 3 for outline in calibration["field"].values()), "sizes": sizes, "models": results}
