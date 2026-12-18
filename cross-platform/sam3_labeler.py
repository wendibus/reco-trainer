#!/usr/bin/env python3
"""ML labeling with SAM 3 - text prompts per class, only inside a chosen image region.

Runs in its own Python environment (see local_worker.sam3_venv), not in the RF-DETR one:
on Apple silicon it uses MLX (mlx-vlm, model mlx-community/sam3-5bit), elsewhere PyTorch with
transformers (model facebook/sam3, gated on Hugging Face). Keeping it apart means a newer
transformers for SAM 3 can never break training.

The SAM 3 weights are under Meta's SAM License, which the user accepts in the app before the
first run; nothing of SAM 3 is bundled with Reco Trainer.

Standard library only at module level, so local_worker.py and the tests can import the
geometry and prompt helpers without any ML packages.

CLI (called by local_worker.py):
    sam3_labeler.py label --project <root> --run <id> --categories ball,player
                          --prompts '{"ball": ["basketball"]}' --threshold 0.3 --language de
Every frame of project.json with frame["mlLabeling"]["run"] == <id> and not yet "done" is
labelled: cropped to the region (when "crop" is set), boxes added as source "auto" so they go
through the normal review, and the frame is marked done. project.json is written after every
few frames, so a cancelled run keeps what it has finished.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import label_vote  # standard library only: majority vote between the methods

# "accurate" is the largest model that runs comfortably on a laptop: SAM 3.1 unquantized (~0.9B
# parameters, 3.5 GB). "fast" is the 5-bit SAM 3 (0.7 GB). PyTorch has only facebook/sam3.
# "sam3" is SAM 3 unquantized (bf16): SAM 3.1 mainly speeds up video tracking, so on single images
# the two are worth comparing on your own footage.
MLX_MODELS = {"accurate": "mlx-community/sam3.1-bf16", "sam3": "mlx-community/sam3-bf16", "fast": "mlx-community/sam3-5bit"}
MLX_MODEL = MLX_MODELS["accurate"]
TORCH_MODEL = "facebook/sam3"
MLX_VLM_MIN = (0, 4, 3)
LICENSE_URL = "https://huggingface.co/facebook/sam3"
# What the SAM 3 environment needs, per backend (installed by local_worker.ensure_sam3).
MLX_REQUIREMENTS = ["mlx-vlm>=0.4.3", "pillow", "numpy"]
TORCH_REQUIREMENTS = ["torch", "torchvision", "transformers>=5.0.0", "accelerate", "pillow", "numpy", "huggingface_hub"]

# SAM 3 looks at 1008x1008 pixels; larger regions are also searched in tiles for small objects.
TILE_SIZE = 1008
TILE_OVERLAP = 0.25
TILE_SLACK = 1.15  # a side only this much longer than a tile is not split into two nearly equal ones
TILE_ABOVE = 1400
# The project's own detector (RF-DETR small) works on 512 pixels, so labeling gives it smaller tiles. Measured
# on a 3840x1040 match: ball AP50 0.79 instead of 0.60 with the tiles above, for about twice the time.
# A model that looks at more pixels gets tiles of its own size (ml_worker.detector_tile).
DETECTOR_TILE = 672
SMALL_CATEGORIES = {"ball", "puck"}
PERSON_CATEGORIES = {"player", "goalkeeper", "referee"}
CLASS_NMS = 0.6
PERSON_NMS = 0.7
MIN_BOX = 3.0
SAVE_EVERY = 5

USER_ERROR_PREFIX = "RECO_USER_ERROR "
USER_ERROR_EXIT = 3

# Short English noun phrases work best for SAM 3. The user can change them in the dialog.
DEFAULT_PROMPTS: dict[str, dict[str, list[str]]] = {
    "basketball": {"ball": ["basketball"], "player": ["basketball player"], "referee": ["referee"], "hoop": ["basketball hoop"]},
    "football": {"ball": ["soccer ball"], "player": ["soccer player"], "goalkeeper": ["goalkeeper"], "referee": ["referee"], "goal": ["soccer goal"]},
    "futsal": {"ball": ["futsal ball"], "player": ["futsal player"], "goalkeeper": ["goalkeeper"], "referee": ["referee"], "goal": ["futsal goal"]},
    "handball": {"ball": ["handball"], "player": ["handball player"], "goalkeeper": ["goalkeeper"], "referee": ["referee"], "goal": ["handball goal"]},
    "hockey": {"puck": ["puck"], "player": ["hockey player"], "goalkeeper": ["hockey goalie"], "referee": ["referee"], "goal": ["hockey goal"]},
    "rugby": {"ball": ["rugby ball"], "player": ["rugby player"], "referee": ["referee"], "goalpost": ["rugby goal posts"]},
    "lacrosse": {"ball": ["lacrosse ball"], "player": ["lacrosse player"], "goalkeeper": ["lacrosse goalie"], "referee": ["referee"], "goal": ["lacrosse goal"]},
    "american_football": {"ball": ["american football"], "player": ["american football player"], "referee": ["referee"], "goalpost": ["goal post"]},
}


# "Whole pitch in view - squad limit": with the whole field in the picture, no frame can show more
# than a team sport allows on the field at once (players without goalkeepers; referees including
# assistants on the sideline). Everything above that is a false hit: a spectator, a coach, a ball
# on the bench. Only the most confident boxes up to the limit are kept.
SQUAD_LIMITS: dict[str, dict[str, int]] = {
    "basketball": {"player": 10, "referee": 2, "ball": 1, "hoop": 2},
    "football": {"player": 20, "goalkeeper": 2, "referee": 3, "ball": 1, "goal": 2},
    "futsal": {"player": 8, "goalkeeper": 2, "referee": 2, "ball": 1, "goal": 2},
    "handball": {"player": 12, "goalkeeper": 2, "referee": 2, "ball": 1, "goal": 2},
    "hockey": {"player": 10, "goalkeeper": 2, "referee": 4, "puck": 1, "goal": 2},
    "rugby": {"player": 30, "referee": 3, "ball": 1, "goalpost": 2},
    "lacrosse": {"player": 18, "goalkeeper": 2, "referee": 3, "ball": 1, "goal": 2},
    "american_football": {"player": 22, "referee": 7, "ball": 1, "goalpost": 2},
}


def squad_limits(sport: str) -> dict[str, int]:
    return dict(SQUAD_LIMITS.get(sport, SQUAD_LIMITS["basketball"]))


def clean_limits(value: Any, categories: list[str]) -> dict[str, int]:
    """{class: maximum} for the given classes; missing, broken or non-positive values are dropped."""
    limits: dict[str, int] = {}
    if isinstance(value, dict):
        for category in categories:
            try:
                number = int(value.get(category))
            except (TypeError, ValueError):
                continue
            if number > 0:
                limits[category] = min(number, 99)
    return limits


def apply_limits(items: list[Any], limits: dict[str, int], category_of: Callable[[Any], str], score_of: Callable[[Any], float]) -> tuple[list[Any], int]:
    """Keeps at most limits[class] items per class, the most confident first; the order of the
    kept items does not change. Returns the kept items and how many were cut."""
    if not limits:
        return list(items), 0
    ranked: dict[str, list[int]] = {}
    for index, item in enumerate(items):
        ranked.setdefault(category_of(item), []).append(index)
    dropped: set[int] = set()
    for category, indices in ranked.items():
        limit = limits.get(category)
        if limit is None or len(indices) <= limit:
            continue
        ordered = sorted(indices, key=lambda index: score_of(items[index]), reverse=True)
        dropped.update(ordered[limit:])
    return [item for index, item in enumerate(items) if index not in dropped], len(dropped)


def apply_vote_limits(boxes: list[dict[str, Any]], limits: dict[str, int]) -> tuple[list[dict[str, Any]], int, bool]:
    """apply_limits after a vote, boxes with more votes first. A ball with two of three votes stays even above
    the limit: in a warm-up there really are several, and an unmarked one teaches the model to miss
    balls. Returns the kept boxes, how many were cut, and whether a class was over its limit."""
    def sure_ball(box: dict[str, Any]) -> bool:
        return box.get("category") in SMALL_CATEGORIES and label_vote.rank(box)[0] >= 2

    room = dict(limits)
    for box in boxes:
        if sure_ball(box) and box["category"] in room:
            room[box["category"]] = max(0, room[box["category"]] - 1)
    others, cut = apply_limits([box for box in boxes if not sure_ball(box)], room, lambda box: str(box.get("category")), label_vote.rank)
    kept_ids = {id(box) for box in others}
    kept = [box for box in boxes if sure_ball(box) or id(box) in kept_ids]
    over = cut > 0 or any(sum(box.get("category") == category for box in kept) > limit for category, limit in limits.items())
    return kept, cut, over


def default_prompts(sport: str) -> dict[str, list[str]]:
    return {category: list(prompts) for category, prompts in DEFAULT_PROMPTS.get(sport, DEFAULT_PROMPTS["basketball"]).items()}


def backend_name() -> str:
    """"mlx" on Apple silicon, otherwise "torch". RECO_SAM3_BACKEND overrides (tests, experiments)."""
    forced = os.environ.get("RECO_SAM3_BACKEND", "").strip().lower()
    if forced in {"mlx", "torch"}:
        return forced
    return "mlx" if sys.platform == "darwin" and platform.machine() == "arm64" else "torch"


def requirements(backend: str | None = None) -> list[str]:
    return list(MLX_REQUIREMENTS if (backend or backend_name()) == "mlx" else TORCH_REQUIREMENTS)


def model_id(backend: str | None = None, quality: str = "accurate") -> str:
    configured = os.environ.get("RECO_SAM3_MODEL", "").strip()
    if configured:
        return configured
    if (backend or backend_name()) != "mlx":
        return TORCH_MODEL
    return MLX_MODELS.get(quality, MLX_MODEL)


# Default minimum confidence per class: the ball is small and scores low, goals score high.
DEFAULT_THRESHOLDS = {"ball": 0.35, "puck": 0.35, "player": 0.35, "goalkeeper": 0.35, "referee": 0.35}
FALLBACK_THRESHOLD = 0.4


def default_thresholds(categories: list[str]) -> dict[str, float]:
    return {category: DEFAULT_THRESHOLDS.get(category, FALLBACK_THRESHOLD) for category in categories}


# --- geometry (pure) -----------------------------------------------------------------------------

Box = tuple[float, float, float, float]  # x1, y1, x2, y2


def clamp_region(region: Any, width: int, height: int) -> tuple[int, int, int, int]:
    """(x, y, w, h) in whole pixels inside the image; the whole image when region is missing
    or too small to hold anything (under 16 px)."""
    try:
        x, y, w, h = (float(value) for value in region)
    except (TypeError, ValueError):
        return 0, 0, int(width), int(height)
    x1 = max(0, min(int(round(x)), width - 1))
    y1 = max(0, min(int(round(y)), height - 1))
    x2 = max(x1, min(int(round(x + w)), width))
    y2 = max(y1, min(int(round(y + h)), height))
    if x2 - x1 < 16 or y2 - y1 < 16:
        return 0, 0, int(width), int(height)
    return x1, y1, x2 - x1, y2 - y1


MAX_POLYGON_POINTS = 64
FOOT_MARGIN = 0.05  # how far behind the line feet may be, as a share of the person's height


def clean_polygon(points: Any, width: int, height: int) -> list[tuple[float, float]] | None:
    """A free-form area as at least three points inside the image, or None when there is none."""
    if not isinstance(points, (list, tuple)):
        return None
    cleaned: list[tuple[float, float]] = []
    for point in points[:MAX_POLYGON_POINTS]:
        try:
            x, y = float(point[0]), float(point[1])
        except (TypeError, ValueError, IndexError):
            return None
        cleaned.append((min(max(x, 0.0), float(width)), min(max(y, 0.0), float(height))))
    return cleaned if len(cleaned) >= 3 else None


def inside_polygon(x: float, y: float, points: list[tuple[float, float]]) -> bool:
    """Ray casting; points on the edge may go either way."""
    inside = False
    count = len(points)
    for index in range(count):
        x1, y1 = points[index]
        x2, y2 = points[(index + 1) % count]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


def keep_inside(detections: list[tuple[Box, float, str]], points: list[tuple[float, float]]) -> list[tuple[Box, float, str]]:
    """What belongs to the free-form area: people who stand in it (their feet, as on_field), and fixed
    things like hoops with their centre in it. A ball may be in the air anywhere, so it always stays."""
    return [
        item for item in on_field(detections, points)
        if item[2] in PERSON_CATEGORIES or item[2] in SMALL_CATEGORIES
        or inside_polygon((item[0][0] + item[0][2]) / 2, (item[0][1] + item[0][3]) / 2, points)
    ]


def iou(a: Box, b: Box) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    if inter <= 0:
        return 0.0
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms(detections: list[tuple[Box, float, str]], threshold: float) -> list[tuple[Box, float, str]]:
    """Highest score first; a box overlapping a kept one by IoU >= threshold is dropped."""
    kept: list[tuple[Box, float, str]] = []
    for item in sorted(detections, key=lambda entry: entry[1], reverse=True):
        if all(iou(item[0], other[0]) < threshold for other in kept):
            kept.append(item)
    return kept


def tiles(width: int, height: int, size: int = TILE_SIZE, overlap: float = TILE_OVERLAP) -> list[tuple[int, int, int, int]]:
    """Overlapping (x1, y1, x2, y2) windows covering the image; one window when it is small."""
    if width <= size and height <= size:
        return [(0, 0, width, height)]
    step = max(1, int(size * (1.0 - overlap)))

    def starts(length: int) -> list[int]:
        if length <= size * TILE_SLACK:
            return [0]
        values = list(range(0, length - size + 1, step))
        if values[-1] + size < length:
            values.append(length - size)
        return values

    rows, columns = starts(height), starts(width)
    return [(x, y, width if len(columns) == 1 else min(x + size, width), height if len(rows) == 1 else min(y + size, height)) for y in rows for x in columns]


def touches_inner_edge(box: Box, window: tuple[int, int, int, int], width: int, height: int, margin: float = 2.0) -> bool:
    """A box cut off by a tile edge that is not the image edge; the overlapping tile sees it whole."""
    x1, y1, x2, y2 = window
    return ((box[0] - x1 < margin and x1 > 0) or (box[1] - y1 < margin and y1 > 0)
            or (x2 - box[2] < margin and x2 < width) or (y2 - box[3] < margin and y2 < height))


def merge_detections(per_category: dict[str, list[tuple[Box, float]]]) -> list[tuple[Box, float, str]]:
    """NMS per class, then once more across the person classes (a referee is not also a player)."""
    merged: list[tuple[Box, float, str]] = []
    for category, found in per_category.items():
        merged += nms([(box, score, category) for box, score in found], CLASS_NMS)
    people = [item for item in merged if item[2] in PERSON_CATEGORIES]
    others = [item for item in merged if item[2] not in PERSON_CATEGORIES]
    return [*others, *nms(people, PERSON_NMS)]


# Plausibility: what SAM 3 calls a person or a ball but cannot be one.
PERSON_ASPECT = (0.8, 6.0)  # height / width of a standing, running or jumping person
BALL_ASPECT = (0.5, 2.0)
BALL_TO_PERSON = 0.6  # a ball is at most this share of a typical person's height
SURE_BALL = 0.8  # the detector's own ball from this confidence on is kept whatever its size
BALL_MAX_AREA = 0.02  # without people to compare with: share of the searched area
GIANT_PERSON = 2.5  # a wide "person" this many times the typical height may be a group or the stands
GROUP_ASPECT = 1.6  # ... boxes flatter than this (height / width) are, if other people are found in them
STANDS_ASPECT = 0.9  # ... and flatter than this in any case. A camera high up with a wide-angle lens sees near
# players from above, down to 0.96: the shape alone must not decide above this value.
GROUP_MEMBER = 0.5  # someone in a group is at least this share of its height; people far behind are smaller


def median(values: list[float]) -> float:
    ordered = sorted(values)
    middle = len(ordered) // 2
    return ordered[middle] if len(ordered) % 2 else (ordered[middle - 1] + ordered[middle]) / 2


def plausible(detections: list[tuple[Box, float, str]], width: int, height: int) -> tuple[list[tuple[Box, float, str]], int]:
    """Drops impossible shapes and sizes; returns the kept boxes and how many were dropped."""
    def size(box: Box) -> tuple[float, float]:
        return max(box[2] - box[0], 1e-6), max(box[3] - box[1], 1e-6)

    people = [size(box)[1] for box, _score, category in detections if category in PERSON_CATEGORIES and PERSON_ASPECT[0] <= size(box)[1] / size(box)[0] <= PERSON_ASPECT[1]]
    typical = median(people) if len(people) >= 3 else None
    # In a wide-angle shot people near the camera are many times the size of those far away, so a
    # ball is compared with the tallest person, not with the typical one.
    def group(box: Box) -> bool:
        w, h = size(box)
        if not typical or h <= GIANT_PERSON * typical or h / w >= GROUP_ASPECT:
            return False
        if h / w < STANDS_ASPECT:
            return True
        members = [
            other for other, _score, category in detections
            if category in PERSON_CATEGORIES and other is not box and size(other)[0] < w and GROUP_MEMBER * h <= size(other)[1] <= h * 1.05
            and box[0] <= (other[0] + other[2]) / 2 <= box[2] and box[1] <= (other[1] + other[3]) / 2 <= box[3]
        ]
        return len(members) >= 2

    upright = [size(box)[1] for box, _score, category in detections if category in PERSON_CATEGORIES and PERSON_ASPECT[0] <= size(box)[1] / size(box)[0] <= PERSON_ASPECT[1] and not group(box)]
    tallest = max(upright) if len(people) >= 3 and upright else None
    kept = []
    for box, score, category in detections:
        w, h = size(box)
        if category in PERSON_CATEGORIES:
            if not PERSON_ASPECT[0] <= h / w <= PERSON_ASPECT[1]:
                continue
            if group(box):
                continue
        elif category in SMALL_CATEGORIES:
            if not BALL_ASPECT[0] <= h / w <= BALL_ASPECT[1]:
                continue
            if tallest and max(w, h) > BALL_TO_PERSON * tallest:
                continue
            if not typical and w * h > BALL_MAX_AREA * width * height:
                continue
        kept.append((box, score, category))
    return kept, len(detections) - len(kept)


def to_annotations(detections: list[tuple[Box, float, str]], offset: tuple[float, float], limit: tuple[float, float]) -> list[dict[str, Any]]:
    """Boxes (in region coordinates) as project annotations, shifted by offset into the stored
    image and clipped to it; tiny ones are dropped."""
    ox, oy = offset
    max_x, max_y = limit
    annotations = []
    for (x1, y1, x2, y2), score, category in detections:
        left, top = max(0.0, x1 + ox), max(0.0, y1 + oy)
        right, bottom = min(max_x, x2 + ox), min(max_y, y2 + oy)
        if right - left < MIN_BOX or bottom - top < MIN_BOX:
            continue
        annotations.append({
            "id": str(uuid.uuid4()), "category": category,
            "x": round(left, 2), "y": round(top, 2), "width": round(right - left, 2), "height": round(bottom - top, 2),
            "confidence": round(float(score), 4), "source": "auto",
        })
    return annotations


# --- models -------------------------------------------------------------------------------------

class UserError(Exception):
    """Something the user can fix (licence, login, missing package): shown as is, no traceback."""


def localized(language: str, german: str, english: str, spanish: str | None = None, french: str | None = None) -> str:
    return {"de": german, "es": spanish or english, "fr": french or english}.get(language, english)


class MlxSam3:
    def __init__(self, model: str, threshold: float) -> None:
        from mlx_vlm.models.sam3.generate import Sam3Predictor
        from mlx_vlm.utils import get_model_path, load_model

        if "sam3.1" in model:
            from mlx_vlm.models.sam3_1.processing_sam3_1 import Sam31Processor as Processor
        else:
            from mlx_vlm.models.sam3.processing_sam3 import Sam3Processor as Processor
        path = get_model_path(model)
        self.predictor = Sam3Predictor(load_model(path), Processor.from_pretrained(str(path)), score_threshold=threshold)

    def predict(self, image: Any, prompt: str, threshold: float) -> list[tuple[Box, float]]:
        import numpy as np

        result = self.predictor.predict(image, text_prompt=prompt)
        boxes = np.array(result.boxes, dtype=float).reshape(-1, 4)
        scores = np.array(result.scores, dtype=float).reshape(-1)
        return [(tuple(float(v) for v in box), float(score)) for box, score in zip(boxes, scores) if score >= threshold]


class TorchSam3:
    def __init__(self, model: str, threshold: float) -> None:
        import torch
        from transformers import Sam3Model, Sam3Processor

        self.torch = torch
        self.device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.processor = Sam3Processor.from_pretrained(model)
        self.model = Sam3Model.from_pretrained(model, torch_dtype=dtype).to(self.device).eval()

    def predict(self, image: Any, prompt: str, threshold: float) -> list[tuple[Box, float]]:
        inputs = self.processor(images=image, text=prompt, return_tensors="pt").to(self.device)
        with self.torch.inference_mode():
            outputs = self.model(**inputs)
        result = self.processor.post_process_instance_segmentation(
            outputs, threshold=threshold, mask_threshold=0.5, target_sizes=inputs.get("original_sizes").tolist(),
        )[0]
        boxes = result["boxes"].float().cpu().tolist()
        scores = result["scores"].float().cpu().tolist()
        return [(tuple(float(v) for v in box), float(score)) for box, score in zip(boxes, scores)]


def load_model(language: str, threshold: float, quality: str = "accurate") -> Any:
    backend = backend_name()
    name = model_id(backend, quality)
    try:
        return MlxSam3(name, threshold) if backend == "mlx" else TorchSam3(name, threshold)
    except ImportError as error:
        raise UserError(localized(
            language,
            f"SAM 3 ist nicht vollständig installiert ({error}). Bitte ML-Labeling erneut starten, die Installation wird dann wiederholt.",
            f"SAM 3 is not fully installed ({error}). Start ML labeling again to repeat the installation.",
            f"SAM 3 no está instalado por completo ({error}). Vuelve a iniciar el etiquetado ML para repetir la instalación.",
            f"SAM 3 n’est pas entièrement installé ({error}). Relancez l’annotation ML pour répéter l’installation.",
        )) from error
    except Exception as error:  # gated repo, no login, no network on first download ...
        text = f"{type(error).__name__}: {error}"
        if any(marker in text for marker in ("GatedRepo", "401", "403", "gated", "Unauthorized", "Access to model")):
            raise UserError(localized(
                language,
                f"Kein Zugriff auf die SAM-3-Gewichte ({name}). Auf {LICENSE_URL} den Zugang beantragen (Meta SAM License), danach im Terminal „hf auth login“ ausführen und erneut starten.",
                f"No access to the SAM 3 weights ({name}). Request access at {LICENSE_URL} (Meta SAM License), then run `hf auth login` in a terminal and start again.",
                f"Sin acceso a los pesos de SAM 3 ({name}). Solicita acceso en {LICENSE_URL} (Meta SAM License), ejecuta «hf auth login» en una terminal y vuelve a empezar.",
                f"Pas d’accès aux poids SAM 3 ({name}). Demandez l’accès sur {LICENSE_URL} (Meta SAM License), exécutez « hf auth login » dans un terminal puis relancez.",
            )) from error
        raise


def detect_region(model: Any, image: Any, prompts: dict[str, list[str]], thresholds: dict[str, float] | float, tile_all: bool = False) -> list[tuple[Box, float, str]]:
    """All classes in one image (the region already cut out). Small objects - and with tile_all
    every class - are also searched tile by tile when the region is clearly larger than what
    SAM 3 looks at (about 1000 pixels)."""
    width, height = image.size
    windows = tiles(width, height) if max(width, height) > TILE_ABOVE else [(0, 0, width, height)]
    per_category: dict[str, list[tuple[Box, float]]] = {}
    for category, texts in prompts.items():
        threshold = thresholds if isinstance(thresholds, (int, float)) else thresholds.get(category, FALLBACK_THRESHOLD)
        found: list[tuple[Box, float]] = []
        for text in texts:
            found += model.predict(image, text, threshold)
            if (tile_all or category in SMALL_CATEGORIES) and len(windows) > 1:
                for window in windows:
                    piece = image.crop(window)
                    for (x1, y1, x2, y2), score in model.predict(piece, text, threshold):
                        box = (x1 + window[0], y1 + window[1], x2 + window[0], y2 + window[1])
                        if not touches_inner_edge(box, window, width, height):
                            found.append((box, score))
        per_category[category] = found
    return merge_detections(per_category)


# --- second check with a local VLM (run by ml_worker.py, which manages the server) -----------

VLM_MODELS = ("qwen4-35b-a3b-vlm", "qwen3.6-35b-a3b-vlm", "qwen3.5-9b-vlm", "qwen3.5-4b-vlm")
PERSON_ROLES = ("player", "goalkeeper", "referee", "spectator", "coach", "other", "no person")
SPORT_BALL_WORDS = {"basketball": "basketball", "football": "soccer ball", "futsal": "futsal ball", "handball": "handball",
                    "hockey": "puck", "rugby": "rugby ball", "lacrosse": "lacrosse ball", "american_football": "american football"}


def verify_crop_box(box: dict[str, Any], width: int, height: int, margin: float = 0.6, minimum: int = 96) -> tuple[int, int, int, int]:
    """The part of the image shown to the VLM for one box: the box with context around it."""
    cx, cy = box["x"] + box["width"] / 2, box["y"] + box["height"] / 2
    side_w = max(box["width"] * (1 + 2 * margin), minimum)
    side_h = max(box["height"] * (1 + 2 * margin), minimum)
    x1, y1 = max(0, int(cx - side_w / 2)), max(0, int(cy - side_h / 2))
    x2, y2 = min(width, int(cx + side_w / 2)), min(height, int(cy + side_h / 2))
    return x1, y1, max(x2, x1 + 1), max(y2, y1 + 1)


def verify_prompt(category: str, sport: str, roles: list[str]) -> str:
    """Question about the object inside the red rectangle of a crop."""
    sport_name = sport.replace("_", " ")
    if category in PERSON_CATEGORIES:
        options = [role for role in PERSON_ROLES if role in roles or role not in PERSON_CATEGORIES]
        return (
            f"This is a crop from a {sport_name} game video. Look only at what is inside the red rectangle. "
            f"Is it a person, and if so, who: one of {json.dumps(options)}? A referee usually wears a different uniform than both teams. "
            + ("A goalkeeper wears a different colour than his team. " if "goalkeeper" in roles else "")
            +             'Answer only with JSON: {"role": "<one of the options>"}'
        )
    ball = SPORT_BALL_WORDS.get(sport, "ball")
    return (
        f"This is a crop from a {sport_name} game video. Look only at what is inside the red rectangle. "
        f"Is it a {ball}? Answer only with JSON: {{\"is_ball\": true or false}}"
    )


def usable_answer(category: str, answer: Any) -> bool:
    """Did the VLM really vote? A deciding vote needs a clear answer, not a missing or invented one."""
    if not isinstance(answer, dict):
        return False
    if category in PERSON_CATEGORIES:
        return str(answer.get("role", "")).strip().lower() in PERSON_ROLES
    return str(answer.get("is_ball")).strip().lower() in {"true", "false"}


def verify_decision(category: str, answer: Any, roles: list[str]) -> str | None:
    """What to do with a box after the VLM answered: the (possibly new) category, None to remove
    it, or the old category when the answer is unusable (the VLM never removes on doubt)."""
    if not isinstance(answer, dict):
        return category
    if category in PERSON_CATEGORIES:
        role = str(answer.get("role", "")).strip().lower()
        if role in roles and role in PERSON_CATEGORIES:
            return role
        if role in {"spectator", "coach", "other", "no person"}:
            return None
        return category
    if category in SMALL_CATEGORIES:
        value = answer.get("is_ball")
        if value is False or str(value).strip().lower() == "false":
            return None
    return category


# --- project --------------------------------------------------------------------------------------

def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def run_frames(document: dict[str, Any], run: str) -> list[dict[str, Any]]:
    return [frame for frame in document.get("frames", []) if (frame.get("mlLabeling") or {}).get("run") == run and not frame["mlLabeling"].get("done")]


def on_field(detections: list[tuple[Box, float, str]], outline: list[tuple[float, float]]) -> list[tuple[Box, float, str]]:
    """Drops people whose feet are outside the field outline, with a small margin for a foot on the
    line. It grows with the person: far away a few pixels are already the bench behind the line.
    Balls may be in the air anywhere, so they always stay."""
    def near(x: float, y: float, margin: float) -> bool:
        if inside_polygon(x, y, outline):
            return True
        for (ax, ay), (bx, by) in zip(outline, [*outline[1:], outline[0]]):
            length = (bx - ax) ** 2 + (by - ay) ** 2
            share = 0.0 if length == 0 else max(0.0, min(1.0, ((x - ax) * (bx - ax) + (y - ay) * (by - ay)) / length))
            if math.hypot(x - ax - share * (bx - ax), y - ay - share * (by - ay)) <= margin:
                return True
        return False
    return [item for item in detections if item[2] not in PERSON_CATEGORIES or near((item[0][0] + item[0][2]) / 2, item[0][3], FOOT_MARGIN * (item[0][3] - item[0][1]))]


class Region:
    """The searched part of one image: its pixels, where it lies, and the drawn area inside it."""

    def __init__(self, project_root: Path, frame: dict[str, Any]) -> None:
        from PIL import Image

        info = frame["mlLabeling"]
        self.path = project_root / frame["relativePath"]
        with Image.open(self.path) as opened:
            image = opened.convert("RGB")
        self.image_size = image.size
        # A finished crop is already the searched area.
        cropped = bool(info.get("crop") and info.get("done"))
        polygon = None if cropped else clean_polygon(info.get("polygon"), image.width, image.height)
        if polygon:
            # People stand in the drawn area but reach above it, and balls fly over it. The image stays
            # whole: cutting or masking it would leave only legs to learn from.
            info["crop"] = False
        self.box = clamp_region(None if cropped or polygon else info.get("region"), image.width, image.height)
        x, y, w, h = self.box
        self.whole = (x, y, w, h) == (0, 0, image.width, image.height)
        self.image = image if self.whole else image.crop((x, y, x + w, y + h))
        self.polygon = polygon

    def finish(self, frame: dict[str, Any], detections: list[tuple[Box, float, str]], confirmed: list[dict[str, Any]] | None = None) -> list[dict[str, Any]]:
        """Filters detections (in region coordinates) and returns them as boxes of the stored image;
        confirmed: boxes another method found. The size check is a guess from the people in the image
        (spectators far away make a real ball look too big), so it never drops what both found
        or a ball the detector is sure of (confirmed is given for the detector only);
        stores the cut-out when the run asks for it and that has not happened yet."""
        info = frame["mlLabeling"]
        x, y, w, h = self.box
        offset, limit = ((0.0, 0.0), (float(w), float(h))) if info.get("crop") else ((float(x), float(y)), (float(self.image_size[0]), float(self.image_size[1])))
        if self.polygon:
            detections = keep_inside(detections, self.polygon)
        likely, _dropped = plausible(detections, w, h)
        if confirmed is not None:
            def trusted(item: tuple[Box, float, str]) -> bool:
                (x1, y1, x2, y2), score, category = item
                if category in SMALL_CATEGORIES and score >= SURE_BALL and BALL_ASPECT[0] <= (y2 - y1) / max(x2 - x1, 1e-6) <= BALL_ASPECT[1]:
                    return True
                return any(label_vote.similarity(box, other) > 0 for box in to_annotations([item], offset, limit) for other in confirmed)

            likely += [item for item in detections if item not in likely and trusted(item)]
        info["implausible"] = int(info.get("implausible") or 0) + len(detections) - len(likely)
        detections = likely
        outline = info.get("outline")
        if outline:
            width, height = self.image_size
            points = [(float(px) * width - x, float(py) * height - y) for px, py in outline]
            detections = on_field(detections, points)
        if not info.get("crop"):
            info["region"] = [x, y, w, h]
        elif not info.get("done"):
            self.image.save(self.path, quality=95)
            frame["width"], frame["height"] = w, h
            info["region"] = [x, y, w, h]
        boxes = [{**box, "labelRun": info.get("run")} for box in to_annotations(detections, offset, limit)]
        return new_boxes(frame, boxes)


def new_boxes(frame: dict[str, Any], boxes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """An image that was in the project before keeps its boxes: only classes it does not have yet are
    added, and nothing on top of a person or ball that is already marked."""
    info = frame["mlLabeling"]
    if not info.get("existing"):
        return boxes
    before = [box for box in frame.get("annotations", []) if box.get("labelRun") != info.get("run")]
    present = {box.get("category") for box in before}
    taken = {index for index, _other in label_vote.match(boxes, before)}
    return [box for index, box in enumerate(boxes) if box["category"] not in present and index not in taken]


def label_frame(model: Any, project_root: Path, frame: dict[str, Any], prompts: dict[str, list[str]], threshold: dict[str, float] | float, tile_all: bool = False) -> int:
    """Crop (if asked) and label one frame in place. Returns the number of boxes added."""
    info = frame["mlLabeling"]
    region = Region(project_root, frame)
    added = region.finish(frame, detect_region(model, region.image, prompts, threshold, tile_all))
    limits = info.get("limits") or {}
    if not info.get("vote"):
        added = label_vote.one_box_per_person(added)
    if limits and not info.get("vote"):  # with a vote the limits wait until all methods were heard
        added, cut = apply_limits(added, limits, lambda box: box["category"], lambda box: box["confidence"])
        info["overLimit"] = cut
        if cut:
            label_vote.set_flag(frame, "over-limit", True)
    frame["annotations"] = [*frame.get("annotations", []), *added]
    info["done"] = True
    return len(added)


def label(args: argparse.Namespace) -> int:
    language = args.language
    project_root = Path(args.project).resolve()
    project_path = project_root / "project.json"
    document = json.loads(project_path.read_text(encoding="utf-8"))
    frames = run_frames(document, args.run)
    if not frames:
        print(localized(language, "Keine Bilder für das ML-Labeling gefunden.", "No images found for ML labeling."), flush=True)
        return 0
    try:
        given = json.loads(args.prompts) if args.prompts else {}
    except ValueError:
        given = {}
    defaults = default_prompts(document.get("sport", "basketball"))
    prompts: dict[str, list[str]] = {}
    for category in [item for item in args.categories.split(",") if item]:
        texts = [str(text).strip() for text in (given.get(category) or defaults.get(category) or [category]) if str(text).strip()]
        prompts[category] = texts[:4] or [category]
    try:
        given_thresholds = json.loads(args.thresholds) if getattr(args, "thresholds", "") else {}
    except ValueError:
        given_thresholds = {}
    base = min(0.95, max(0.05, float(args.threshold)))
    threshold = {category: min(0.95, max(0.05, float(given_thresholds.get(category, DEFAULT_THRESHOLDS.get(category, base))))) for category in prompts}
    quality = getattr(args, "quality", "accurate")
    tile_all = bool(getattr(args, "tile_all", False))

    print(localized(language, f"Lade SAM 3 ({model_id(quality=quality)}) …", f"Loading SAM 3 ({model_id(quality=quality)}) …"), flush=True)
    model = load_model(language, min(threshold.values()), quality)
    total, boxes, started = len(frames), 0, time.time()
    for index, frame in enumerate(frames, start=1):
        boxes += label_frame(model, project_root, frame, prompts, threshold, tile_all)
        if not frame["mlLabeling"].get("existing"):
            frame["reviewStatus"] = "candidate"
        if index % SAVE_EVERY == 0 or index == total:
            document["updatedAt"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            atomic_json(project_path, document)
        per_image = (time.time() - started) / index
        print(f"RECO_PROGRESS {index} {total}", flush=True)
        if index % 10 and index != total:
            continue  # the progress bar shows every image; the log gets every tenth and the last
        print(localized(
            language,
            f"SAM 3: {index}/{total} Bilder, {boxes} Boxen ({per_image:.1f} s/Bild)",
            f"SAM 3: {index}/{total} images, {boxes} boxes ({per_image:.1f} s/image)",
            f"SAM 3: {index}/{total} imágenes, {boxes} cajas ({per_image:.1f} s/imagen)",
            f"SAM 3 : {index}/{total} images, {boxes} boîtes ({per_image:.1f} s/image)",
        ), flush=True)
    print(json.dumps({"images": total, "boxes": boxes, "secondsPerImage": round((time.time() - started) / max(total, 1), 2)}), flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Reco Trainer ML labeling with SAM 3")
    commands = parser.add_subparsers(dest="command", required=True)
    label_parser = commands.add_parser("label")
    label_parser.add_argument("--project", required=True)
    label_parser.add_argument("--run", required=True)
    label_parser.add_argument("--categories", required=True)
    label_parser.add_argument("--prompts", default="")
    label_parser.add_argument("--threshold", type=float, default=0.3)
    label_parser.add_argument("--thresholds", default="")
    label_parser.add_argument("--quality", choices=["accurate", "sam3", "fast"], default="accurate")
    label_parser.add_argument("--tile-all", action="store_true")
    label_parser.add_argument("--language", default="de")
    commands.add_parser("check")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "check":
        # Used after installing: are the packages for this backend importable?
        import importlib.util
        needed = ["mlx_vlm", "PIL"] if backend_name() == "mlx" else ["torch", "transformers", "PIL"]
        missing = [name for name in needed if importlib.util.find_spec(name) is None]
        if not missing and backend_name() == "mlx":
            import importlib.metadata
            try:
                version = tuple(int(part) for part in importlib.metadata.version("mlx-vlm").split(".")[:3] if part.isdigit())
            except importlib.metadata.PackageNotFoundError:
                version = ()
            missing = [] if version >= MLX_VLM_MIN else ["mlx-vlm>=" + ".".join(map(str, MLX_VLM_MIN))]
        if not missing and backend_name() == "torch":
            import transformers
            missing = [] if hasattr(transformers, "Sam3Model") else ["transformers.Sam3Model"]
        print(json.dumps({"backend": backend_name(), "missing": missing}), flush=True)
        sys.exit(0 if not missing else 1)
    try:
        sys.exit(label(args))
    except UserError as error:
        print(USER_ERROR_PREFIX + str(error), flush=True)
        sys.exit(USER_ERROR_EXIT)


if __name__ == "__main__":
    main()
