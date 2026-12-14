"""Take everything personal out of a sports picture before it is shared, and keep the labels true.

In this order:
  * every person is searched for, in the whole picture and in square parts (small people on the bench),
  * heads are found by body pose, so also from behind, bent over or behind a raised arm; where the pose
    shows no head, the top of the person's box is taken. Faces found by YuNet are added,
  * heads, shirts (number, name, club) and writing are smoothed until only colour and shape are left.
    Only colours from inside the area are mixed, so a head cannot be computed back from its edge,
  * people without a label (spectators, bench, table) are removed and the background is filled in.

Nothing is generated here and nobody is replaced (scene_swap.py can do that): what is gone is gone, and players stay where their boxes are.
The result is then searched again. Whatever still looks like a face or a head is reported, and a person
decides. No program can promise that nothing personal is left.

Runs in the ML environment; heavy imports stay inside the functions that need them.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

PERSON_CATEGORIES = {"player", "goalkeeper", "referee"}
PROTECTED_CATEGORIES = {"ball", "puck"}
VERSION = 1  # raise it when pictures have to be cleaned again
Box = tuple[float, float, float, float]  # x, y, width, height


def overlap(a: Box, b: Box) -> tuple[float, float]:
    """(intersection over union, intersection over the smaller box)"""
    across = max(0.0, min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0]))
    down = max(0.0, min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1]))
    shared, first, second = across * down, a[2] * a[3], b[2] * b[3]
    return shared / max(first + second - shared, 1e-6), shared / max(min(first, second), 1e-6)


def parts(width: int, height: int) -> list[tuple[int, int, int, int]]:
    """The whole picture and overlapping squares of full and half height (left, top, right, bottom)."""
    result = [(0, 0, width, height)]
    for side in (height, height // 2):
        if side < 200 or side >= width:
            continue
        step = side * 3 // 4
        for top in sorted({min(y, height - side) for y in range(0, height, step)}):
            result += [(left, top, left + side, top + side) for left in sorted({min(x, width - side) for x in range(0, width, step)})]
    return result


def merge_people(found: Iterable[tuple[float, bool, Box]]) -> list[Box]:
    """One box per person. A box cut off at the edge of a part only counts when nothing whole covers it."""
    kept: list[Box] = []
    for _score, cut, box in sorted(found, key=lambda item: (item[1], -item[0])):
        if all(overlap(box, other)[0] < 0.55 and not (cut and overlap(box, other)[1] > 0.6) for other in kept):
            kept.append(box)
    return kept


def body_parts(points: Any, sure: Any, bottom: float) -> tuple[tuple[float, float, float, float] | None, list[tuple[float, float]] | None]:
    """(head as centre x, centre y, half width, half height; shirt and shorts as a polygon) of one COCO pose."""
    import numpy as np

    shoulders, hips = points[5:7], points[11:13]
    wide = float(np.linalg.norm(shoulders[0] - shoulders[1])) if sure[5] and sure[6] else 0.0
    long = float(np.linalg.norm(shoulders.mean(0) - hips.mean(0))) if wide and sure[11] and sure[12] else 0.0
    head = None
    if any(sure[:5]):
        seen = points[:5][np.asarray(sure[:5], dtype=bool)]
        centre, spread = (seen.min(0) + seen.max(0)) / 2, float(np.linalg.norm(seen.max(0) - seen.min(0)))
        size = max(spread * 0.95, wide * 0.42, long * 0.33, 2.0)
        head = (float(centre[0]), float(centre[1]) - size * 0.15, size * 1.05, size * 1.25)
    shirt = None
    if wide:
        if long:  # and half the thighs: shorts carry numbers too. A bent body goes on towards the knees, not along the back
            thighs = [hips[side] + (points[13 + side] - hips[side]) * 0.55 for side in (0, 1) if sure[13 + side]]
            upright = hips.mean(0)[1] - shoulders.mean(0)[1] > 0.8 * long
            lower = [hips[1], hips[0], *(thighs or ([hips[1] + (0, long * 0.45), hips[0] + (0, long * 0.45)] if upright else []))]
        else:  # hips hidden or outside the picture
            deep = np.array([0.0, min(wide * 2.0, max(0.0, bottom - float(shoulders[:, 1].max())))])
            lower = [shoulders[1] + deep, shoulders[0] + deep]
        shirt = [tuple(map(float, point)) for point in (shoulders[0], shoulders[1], *lower)]
    return head, shirt


def smear(image: Any, mask: Any, size: float) -> None:
    """Smooth the masked area in place. Only colours from inside are mixed; the edge fades over a few pixels."""
    import cv2
    import numpy as np

    rows, columns = np.where(mask > 0)
    if not len(columns):
        return
    size = max(1.5, float(size))
    height, width = mask.shape
    edge = int(size * 2) + 2
    area = np.s_[max(0, rows.min() - edge):min(height, rows.max() + edge), max(0, columns.min() - edge):min(width, columns.max() + edge)]
    inside = (mask[area] > 0).astype(np.float32)
    patch = image[area].astype(np.float32)
    weight = cv2.GaussianBlur(inside, (0, 0), size) + 1e-4
    mixed = cv2.GaussianBlur(patch * inside[..., None], (0, 0), size) / weight[..., None]
    depth = cv2.distanceTransform(np.pad(inside.astype(np.uint8), 1), cv2.DIST_L2, 5)[1:-1, 1:-1]
    share = np.minimum(depth / max(1.5, size * 0.12), 1)[..., None]
    image[area] = (mixed * share + patch * (1 - share)).clip(0, 255).astype(np.uint8)


def hide(image: Any, areas: Iterable[Any]) -> None:
    """Areas somebody marked by hand: shares of the picture (x, y, width, height), one even colour each."""
    import numpy as np

    height, width = image.shape[:2]
    for x, y, w, h in areas:
        left, top = max(0, int(np.floor(x * width))), max(0, int(np.floor(y * height)))
        right, bottom = min(width, int(np.ceil((x + w) * width))), min(height, int(np.ceil((y + h) * height)))
        if right > left and bottom > top:
            image[top:bottom, left:right] = np.median(image[top:bottom, left:right].reshape(-1, 3), axis=0).astype(np.uint8)


class Cleaner:
    def __init__(self, face_model: Path | None, text_model: Path | None, fill_model: Path | None, people: Any, pose: Any) -> None:
        """`people` and `pose` are RF-DETR models (or stand-ins in tests) with predict(images, threshold)."""
        from anonymize import Anonymizer

        self.faces = Anonymizer(face_model, text_model=text_model)
        self.people_model, self.pose_model = people, pose
        self.fill_model = None
        if fill_model is not None:
            import onnxruntime

            self.fill_model = onnxruntime.InferenceSession(str(fill_model), providers=["CPUExecutionProvider"])

    @staticmethod
    def _predict(model: Any, image: Any, areas: list[tuple[int, int, int, int]], threshold: float) -> list[Any]:
        from PIL import Image

        answers: list[Any] = []
        for start in range(0, len(areas), 8):
            batch = [Image.fromarray(image[top:bottom, left:right, ::-1].copy()) for left, top, right, bottom in areas[start:start + 8]]
            result = model.predict(batch, threshold=threshold)
            answers += result if isinstance(result, list) else [result]
        return answers

    def find_people(self, image: Any) -> list[Box]:
        height, width = image.shape[:2]
        areas, found = parts(width, height), []
        for (left, top, right, bottom), answer in zip(areas, self._predict(self.people_model, image, areas, 0.25)):
            for (x1, y1, x2, y2), kind, score in zip(answer.xyxy, answer.class_id, answer.confidence):
                if int(kind) != 1:  # COCO person
                    continue
                cut = (x1 < 3 and left > 0) or (y1 < 3 and top > 0) or (x2 > right - left - 3 and right < width) or (y2 > bottom - top - 3 and bottom < height)
                found.append((float(score), bool(cut), (float(x1 + left), float(y1 + top), float(x2 - x1), float(y2 - y1))))
        return merge_people(found)

    def find_balls(self, image: Any, people: list[Box]) -> list[Box]:
        """Balls close to these people, also small ones: each person is looked at enlarged."""
        height, width = image.shape[:2]
        areas, found = [], []
        for x, y, w, h in people:
            margin = h * 0.35
            areas.append((int(max(0, x - margin)), int(max(0, y - margin)), int(min(width, x + w + margin)), int(min(height, y + h + margin))))
        for (left, top, _right, _bottom), answer in zip(areas, self._predict(self.people_model, image, areas, 0.3)):
            for (x1, y1, x2, y2), kind, score in zip(answer.xyxy, answer.class_id, answer.confidence):
                if int(kind) == 37:  # COCO sports ball
                    found.append((float(score), False, (float(x1 + left), float(y1 + top), float(x2 - x1), float(y2 - y1))))
        return merge_people(found)

    def find_bodies(self, image: Any, people: list[Box]) -> tuple[list[Any], list[Any]]:
        import numpy as np

        height, width = image.shape[:2]
        areas = []
        for x, y, w, h in people:
            margin = max(w, h) * 0.2
            areas.append((int(max(0, x - margin)), int(max(0, y - margin)), int(min(width, x + w + margin)), int(min(height, y + h + margin))))
        heads, shirts = [], []
        for (left, top, right, bottom), answer in zip(areas, self._predict(self.pose_model, image, areas, 0.3)):
            for points, scores in zip(answer.xy, answer.keypoint_confidence):
                head, shirt = body_parts(np.asarray(points) + (left, top), np.asarray(scores) > 0.4, bottom)
                heads += [head] if head else []
                shirts += [shirt] if shirt else []
        return heads, shirts

    def find_writing(self, image: Any) -> list[Any]:
        if self.faces.text_detector is None:
            return []
        self.faces.text_detector.setPolygonThreshold(0.35)
        height, width = image.shape[:2]
        regions = self.faces.detect_text(image, [])
        for top in range(0, max(1, height - 80), 360):
            for left in range(0, max(1, width - 120), 540):
                for region in self.faces.detect_text(image[top:top + 480, left:left + 720].copy(), []):
                    region.x, region.y = region.x + left, region.y + top
                    regions.append(region)
        return regions

    def fill(self, image: Any, mask: Any) -> None:
        """Replace the masked places with what the surroundings suggest (LaMa)."""
        import cv2
        import numpy as np

        height, width = mask.shape
        count, groups, stats, _centres = cv2.connectedComponentsWithStats(cv2.dilate(mask, np.ones((15, 15), np.uint8)))
        for index in range(1, count):
            x, y, w, h = stats[index][:4]
            side = max(256, int(1.7 * max(w, h)))
            left, top = max(0, min(width - side, x + w // 2 - side // 2)), max(0, min(height - side, y + h // 2 - side // 2))
            area = np.s_[top:min(height, top + side), left:min(width, left + side)]
            wanted = ((mask[area] > 0) & (groups[area] == index)).astype(np.uint8)
            if not wanted.any():
                continue
            if self.fill_model is None:
                whole = np.zeros_like(mask)
                whole[area] = wanted * 255
                smear(image, whole, max(w, h) * 0.25)
                continue
            patch = image[area]
            small = cv2.resize(patch[..., ::-1], (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
            holes = (cv2.resize((mask[area] > 0).astype(np.float32), (512, 512), interpolation=cv2.INTER_AREA) > 0).astype(np.float32)
            filled = self.fill_model.run(None, {"image": small.transpose(2, 0, 1)[None], "mask": holes[None, None]})[0][0].transpose(1, 2, 0)[..., ::-1]
            filled = cv2.resize(filled, (patch.shape[1], patch.shape[0]), interpolation=cv2.INTER_CUBIC).clip(0, 255)
            share = np.minimum(cv2.distanceTransform(wanted, cv2.DIST_L2, 5) / 3, 1)[..., None]
            image[area] = (filled * share + patch * (1 - share)).astype(np.uint8)

    def without(self, image: Any, items: list[dict[str, Any]]) -> Any:
        """The picture with everything in these boxes filled in from its surroundings."""
        import numpy as np

        gone = np.zeros(image.shape[:2], np.uint8)
        for item in items:
            x, y, w, h = (float(item[key]) for key in ("x", "y", "width", "height"))
            edge = max(6.0, h * 0.12)
            gone[int(max(0, y - edge)):int(y + h + edge) + 1, int(max(0, x - edge)):int(x + w + edge) + 1] = 255
        result = image.copy()
        if gone.any():
            self.fill(result, gone)
        return result

    def clean(self, image: Any, annotations: list[dict[str, Any]], bodies: bool = True) -> tuple[Any, dict[str, Any]]:
        """(clean picture, report). Without `bodies` people with a box stay as they are: they are going to be replaced. `annotations` are in this picture's pixels and are only read.
        `look` in the report names places (shares of the picture) that a person should look at."""
        import cv2
        import numpy as np
        from anonymize import head_region

        height, width = image.shape[:2]
        box = lambda item: tuple(float(item[key]) for key in ("x", "y", "width", "height"))  # noqa: E731
        labelled = [box(item) for item in annotations if item.get("category") in PERSON_CATEGORIES]
        others = [person for person in self.find_people(image) if all(overlap(person, own)[0] < 0.5 for own in labelled)]
        heads, shirts = self.find_bodies(image, labelled + others)
        for x, y, w, h in labelled + others:
            if not any(x - 0.1 * w <= head[0] <= x + 1.1 * w and y - 0.15 * h <= head[1] <= y + 0.75 * h for head in heads):
                top = head_region((x, y, w, h))
                heads.append((top.x + top.width / 2, top.y + top.height / 2, top.width * 0.55, top.height * 0.6))
            if not any(x <= np.mean([p[0] for p in shirt]) <= x + w and y <= np.mean([p[1] for p in shirt]) <= y + h for shirt in shirts):
                shirts.append([(x + w * 0.2, y + h * 0.2), (x + w * 0.8, y + h * 0.2), (x + w * 0.8, y + h * 0.6), (x + w * 0.2, y + h * 0.6)])
        heads += [(x + w / 2, y + h / 2, w * 0.85, h * 0.85) for x, y, w, h, _score in self.faces.detect_faces(image)]
        writing = self.find_writing(image)
        if not bodies:
            heads, shirts = [], []
            writing = [region for region in writing if not any(x <= region.x + region.width / 2 <= x + w and y <= region.y + region.height / 2 <= y + h for x, y, w, h in labelled)]

        result = image.copy()
        covered = np.zeros((height, width), np.uint8)
        blank = lambda: np.zeros((height, width), np.uint8)  # noqa: E731
        for shirt in shirts:
            outline = cv2.convexHull(np.asarray(shirt, np.float32).astype(np.int32))
            _x, _y, w, h = cv2.boundingRect(outline)
            size, mask = max(min(w, h), max(w, h) * 0.45), blank()
            cv2.fillConvexPoly(mask, outline, 255)
            grow = max(1, int(size * 0.1))
            mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)))
            smear(result, mask, size * 0.2)
        for region in writing:
            area = region.clipped(width, height)
            if area:
                mask = blank()
                mask[area[1]:area[3], area[0]:area[2]] = 255
                smear(result, mask, min(region.width, region.height) * 0.5)
        for x, y, across, down in heads:
            mask = blank()
            cv2.ellipse(mask, (int(x), int(y)), (max(2, int(across)), max(2, int(down))), 0, 0, 360, 255, -1)
            smear(result, mask, min(across, down) * 0.5)
            covered |= mask
        for item in annotations:  # the ball itself stays as it was, but not the corners of its box: a face may be behind them
            if item.get("category") in PROTECTED_CATEGORIES:
                x, y, w, h = box(item)
                mask = blank()
                cv2.ellipse(mask, (int(x + w / 2), int(y + h / 2)), (max(1, int(w / 2)), max(1, int(h / 2))), 0, 0, 360, 255, -1)
                result[mask > 0] = image[mask > 0]

        gone = blank()
        for x, y, w, h in others:
            edge = max(6.0, h * 0.08)
            gone[int(max(0, y - edge)):int(y + h + edge * 1.3), int(max(0, x - edge)):int(x + w + edge)] = 255
        for item in annotations:
            x, y, w, h = box(item)
            gone[int(max(0, y - 3)):int(y + h + 4), int(max(0, x - 3)):int(x + w + 4)] = 0
        if gone.any():
            self.fill(result, gone)
        covered |= gone

        look = []
        for x, y, w, h, score in self.faces.detect_faces(result, 0.6):
            area = covered[int(max(0, y)):int(y + h) + 1, int(max(0, x)):int(x + w) + 1]
            if area.size and (area > 0).mean() < 0.6:
                look.append((x, y, w, h))
        again = [person for person in self.find_people(result) if all(overlap(person, own)[1] < 0.5 for own in labelled)]
        for x, y, w, h in again:
            area = covered[int(max(0, y)):int(y + h) + 1, int(max(0, x)):int(x + w) + 1]
            if area.size and (area > 0).mean() < 0.7:
                look.append((x, y, w, h))
        return result, {
            "heads": len(heads), "removed": len(others), "writing": len(writing),
            "look": [[round(x / width, 4), round(y / height, 4), round(w / width, 4), round(h / height, 4)] for x, y, w, h in look],
        }


def load(project_root: Path, download: Any, language: str, device: str) -> Cleaner:
    """The cleaner with its models. `download(project_root, registry id, language)` gives a model file."""
    import rfdetr

    if not hasattr(rfdetr, "RFDETRKeypointPreview"):  # set up before RF-DETR 1.8
        raise SystemExit({"de": "Die ML-Umgebung ist zu alt dafür. Klicke einmal auf „ML einrichten“ und versuche es noch einmal.",
                          "es": "El entorno de ML es demasiado antiguo. Haz clic una vez en «Configurar ML» e inténtalo de nuevo.",
                          "fr": "L’environnement ML est trop ancien. Cliquez une fois sur « Configurer le ML » et réessayez."}.get(
                              language, "The ML environment is too old for this. Click “Set up ML” once and try again."))
    files = [Path(download(project_root, key, language)) for key in ("yunet-face", "ppocr-text-detector", "lama-inpainting")]
    if files[2].is_dir():
        files[2] = next(files[2].rglob("*.onnx"))
    return Cleaner(files[0], files[1], files[2], rfdetr.RFDETRMedium(device=device), rfdetr.RFDETRKeypointPreview(device=device))
