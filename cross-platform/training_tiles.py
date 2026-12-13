"""Training on parts of wide pictures.

A detector squeezes every picture to a few hundred pixels. On a 3840x1040 panorama a ball is then about
3x11 pixels, too little to learn from. Labeling and the ball tools already look at such pictures in tiles as
well (sam3_labeler.tiles); this adds the same tiles to the training data, next to the whole pictures.

Works on a finished COCO dataset folder, so it is the same for RF-DETR, YOLO and the Augmentation Studio.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import sam3_labeler

PREFIX = "tile-"
SPLITS = ("train", "valid", "test")
KEEP_VISIBLE = 0.4  # an object cut off by the tile stays labelled when at least this share of it is inside
OTHER_TILES = 0.3  # share of the tiles without a ball that is used as well
GREY = (114, 114, 114)


def is_wide(width: float, height: float) -> bool:
    return max(width, height) > sam3_labeler.TILE_ABOVE


def chosen(name: str, share: float) -> bool:
    """The same tiles with every training, without a random generator."""
    return int(hashlib.sha1(name.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF < share


def boxes_in(window: tuple[int, int, int, int], boxes: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[tuple[int, int, int, int]]]:
    """(labelled objects, leftovers) in tile coordinates. A leftover is the small visible rest of an
    object cut off by the tile: neither a good example nor background, so it gets painted over."""
    left, top, right, bottom = window
    kept, leftovers = [], []
    for box in boxes:
        x, y, width, height = (float(value) for value in box["bbox"])
        x1, y1, x2, y2 = max(x, left), max(y, top), min(x + width, right), min(y + height, bottom)
        if x2 - x1 <= 0 or y2 - y1 <= 0:
            continue
        inside = (x1 - left, y1 - top, x2 - left, y2 - top)
        if (x2 - x1) * (y2 - y1) >= KEEP_VISIBLE * width * height and min(x2 - x1, y2 - y1) >= 2:
            kept.append({**box, "bbox": [inside[0], inside[1], x2 - x1, y2 - y1], "area": (x2 - x1) * (y2 - y1)})
        else:
            leftovers.append((int(inside[0]), int(inside[1]), int(inside[2] + 0.999), int(inside[3] + 0.999)))
    return kept, leftovers


def overlaps(area: tuple[int, int, int, int], box: dict[str, Any]) -> bool:
    x, y, width, height = box["bbox"]
    return area[0] < x + width and area[2] > x and area[1] < y + height and area[3] > y


def add_tiles(dataset_root: Path, size: int = sam3_labeler.TILE_SIZE) -> dict[str, int]:
    """Adds tiles of all wide pictures to every split. Returns the number of added pictures per split."""
    from PIL import Image, ImageDraw

    added: dict[str, int] = {}
    for split in SPLITS:
        folder = dataset_root / split
        path = folder / "_annotations.coco.json"
        if not path.is_file():
            continue
        document = json.loads(path.read_text(encoding="utf-8"))
        small = {item["id"] for item in document["categories"] if item["name"] in sam3_labeler.SMALL_CATEGORIES}
        by_image: dict[int, list[dict[str, Any]]] = {}
        for annotation in document["annotations"]:
            by_image.setdefault(annotation["image_id"], []).append(annotation)
        image_id = max((item["id"] for item in document["images"]), default=0)
        box_id = max((item["id"] for item in document["annotations"]), default=0)
        pictures, boxes = [], []
        for item in document["images"]:
            source = folder / item["file_name"]
            if not is_wide(item["width"], item["height"]) or not source.is_file():
                continue
            with Image.open(source) as opened:
                image = opened.convert("RGB")
            if image.size != (item["width"], item["height"]):
                continue  # the boxes would not fit
            for number, window in enumerate(sam3_labeler.tiles(*image.size, size)):
                name = f"{PREFIX}{Path(item['file_name']).stem}-{number}.jpg"
                kept, leftovers = boxes_in(window, by_image.get(item["id"], []))
                if not any(box["category_id"] in small for box in kept) and not chosen(name, OTHER_TILES if small else 1.0):
                    continue
                tile = image.crop(window)
                draw = ImageDraw.Draw(tile)
                for area in leftovers:
                    if not any(overlaps(area, box) for box in kept):
                        draw.rectangle((area[0], area[1], area[2] - 1, area[3] - 1), fill=GREY)
                tile.save(folder / name, quality=95)
                image_id += 1
                pictures.append({"id": image_id, "file_name": name, "width": tile.width, "height": tile.height})
                for box in kept:
                    box_id += 1
                    boxes.append({**box, "id": box_id, "image_id": image_id})
        if pictures:
            document["images"] += pictures
            document["annotations"] += boxes
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(document, ensure_ascii=False), encoding="utf-8")
            temporary.replace(path)
        added[split] = len(pictures)
    return added
