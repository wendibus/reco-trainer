"""Another hall, another court and other players in pictures that are going to be shared.

FLUX.2 klein paints them (flux_scene.py, in its own environment). The empty hall of a video is worked out from many of its
pictures and painted anew a few times; nobody is in the picture FLUX gets for that. Then people, balls and goals with a box are put
back where they were: smoothed by privacy_clean.py, or, where somebody confirmed that a video shows only adults,
replaced by invented people. FLUX sees them with smoothed shirts, and near heads are painted anew over a blur. A likeness
cannot be ruled out all the same: a person approves every picture, and whatever the checks here doubt is pointed out.

For confirmed adults, the local ComfyUI basketball adapter can instead edit
the spectator-free source directly. Its outputs still require human review.

Runs in the ML environment (numpy, OpenCV).
"""
from __future__ import annotations

import json
import subprocess
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import cv2
import numpy as np

VERSION = 2
PLAYERS_VERSION = 10  # raise this one when only new players change: halls that are done stay
NEAR = 0.35  # people taller than this share of the picture: FLUX changes them least, and they are the easiest to recognise
GOAL_LIKENESS = 0.2
SAME_PERSON = 20  # mean difference in colour levels, about what the same person gets from another light
PEOPLE = ("player", "referee", "goalkeeper")
INDOOR = ("basketball", "futsal", "handball", "hockey")
Box = tuple[float, float, float, float]  # x, y, width, height

# (floor, walls, windows, ceiling)
LOOKS = (
    ("light grey-blue sports flooring", "red brick with dark green wall padding", "narrow frosted windows in black frames", "dark steel trusses with round lamps"),
    ("dark walnut parquet", "white concrete with burgundy wall padding", "plain wooden wall panels", "white ceiling with long LED light strips"),
    ("green sports flooring", "light plaster with light wood panels and navy padding", "high horizontal skylight windows", "glulam timber beams"),
    ("pale maple parquet", "dark blue painted concrete with light grey padding", "large square windows with white blinds", "white acoustic tiles with square lamps"),
    ("terracotta red sports flooring", "grey concrete blocks with black padding", "a row of small windows high up", "corrugated metal with hanging lamps"),
    ("royal blue sports flooring", "cream painted brick with light wood padding", "tall narrow windows", "white steel beams with bright panel lights"),
)
KITS = (("golden yellow", "midnight navy"), ("white", "dark green"), ("bright orange", "black"), ("light blue", "burgundy"))
COLOURS = {  # BGR
    "white": (225, 225, 225), "black": (35, 35, 35), "gray": (125, 125, 125), "red": (45, 40, 185), "burgundy": (45, 25, 95), "bright orange": (30, 120, 235), "golden yellow": (40, 190, 235),
    "dark green": (55, 85, 30), "green": (70, 160, 50), "blue": (180, 80, 30), "light blue": (225, 180, 110), "midnight navy": (75, 40, 25), "purple": (130, 45, 100),
}
ALIKE = {"burgundy": {"red", "burgundy"}, "midnight navy": {"midnight navy"}, "dark green": {"green", "dark green"}, "golden yellow": {"golden yellow", "bright orange"},
         "bright orange": {"bright orange", "red", "golden yellow"}, "light blue": {"light blue", "blue"}, "white": {"white", "gray"}, "black": {"black", "midnight navy"}}


def practice_mask(shape, regions, annotations):
    """Camera-calibrated practice baskets only; never erase annotated objects."""
    height, width = shape[:2]
    mask = np.zeros((height, width), np.uint8)
    if regions.get("size") != [width, height]:
        return mask
    for left, top, right, bottom in regions.get("rects", []):
        if 0 <= left < right <= width and 0 <= top < bottom <= height:
            mask[top:bottom, left:right] = 255
    for item in annotations:
        x, y, w, h = (float(item[key]) for key in ("x", "y", "width", "height"))
        mask[max(0, int(y)-3):int(y+h)+4, max(0, int(x)-3):int(x+w)+4] = 0
    return mask


def place(sport: str) -> str:
    return {"hockey": "ice rink"}.get(sport, "sports hall")


def hall_prompt(sport: str, look: int, hall: bool, court: bool) -> str:
    floor, walls, windows, ceiling = LOOKS[look % len(LOOKS)]
    if sport == "hockey":
        floor = "clean white ice"
    change = ([f"Change the floor to {floor} with {'the' if sport == 'hockey' else 'white ' + sport} court lines." if sport != "hockey" else f"Change the floor to {floor}, keep the ice markings."] if court else []) + (
        [f"Change the walls to {walls}. Replace the windows by {windows}. Change the ceiling to {ceiling}."] if hall else [])
    return (f"Redesign this {place(sport)}. {' '.join(change)} Photorealistic documentary photo of an empty {place(sport)}, real materials, natural light. "
            "Keep the camera position, perspective, room shape and the hoops, backboards and goals exactly where they are. The hall is empty: no people. No text, no logos, no banners.")


def colour_name(colour: Iterable[float]) -> str:
    lab = lambda value: cv2.cvtColor(np.uint8([[list(value)]]), cv2.COLOR_BGR2LAB)[0, 0].astype(float) * (0.6, 1, 1)  # noqa: E731
    wanted = lab(np.clip(list(colour), 0, 255))
    return min(COLOURS, key=lambda name: float(np.linalg.norm(lab(COLOURS[name]) - wanted)))


def shirt_colours(image: Any, annotations: list[dict[str, Any]], kind: str = "player") -> list[tuple[float, float, float]]:
    found = []
    for item in annotations:
        if item.get("category") == kind:
            x, y, w, h = (float(item[key]) for key in ("x", "y", "width", "height"))
            part = image[int(max(0, y + 0.25 * h)):int(y + 0.5 * h) + 1, int(max(0, x + 0.35 * w)):int(x + 0.65 * w) + 1]
            if part.size:
                found.append(tuple(np.median(part.reshape(-1, 3), axis=0).tolist()))
    return found


def team_names(colours: list[tuple[float, float, float]]) -> list[str]:
    """The two shirt colours seen most often."""
    names = [colour_name(colour) for colour in colours]
    ranked = sorted(dict.fromkeys(names), key=names.count, reverse=True)
    return ranked[:2]


def player_prompt(sport: str, teams: list[str], referees: int) -> str:
    """`referees` in the picture; 3 stands for more."""
    teams = teams if len(teams) == 2 else ["lighter", "darker"]
    # Either team may get either kit, as long as nobody keeps the colour they had.
    (first, second), kits = next(((pair, kit) for kit in KITS for pair in (teams, teams[::-1]) if pair[0] not in ALIKE[kit[0]] and pair[1] not in ALIKE[kit[1]]), (teams, KITS[0]))
    officials = "There is no referee: everybody wears one of the two team uniforms, nobody wears gray." if not referees else (
        f"{'Exactly one referee' if referees == 1 else 'Exactly two referees' if referees == 2 else 'The referees'} in gray shirt and black trousers, where a referee stands now. Everybody else wears one of the two team uniforms, never gray.")
    name = sport.replace("_", " ")
    return (f"Photorealistic documentary {'indoor ' if sport in INDOOR else ''}{name} photo, wide game footage, candid natural motion. Preserve camera distance, motion softness and lighting. Reconstruct obscured heads at their original small size with realistic adult proportions. "
            "Replace each athlete and each referee with a different fictional adult, also those seen from behind: another hairstyle, hair length and hair colour for everybody. Give them distinctly different faces, "
            "different natural skin tones between individuals. Each individual has consistent complexion from face to arms to legs. Mix shaved heads, short tight curls, fair hair and dark cropped hair. "
            f"Exactly two uniform designs: replace {first} uniforms with solid {kits[0]} jerseys and matching shorts, "
            f"replace {second} uniforms with {kits[1]} jerseys and matching {kits[1]} shorts. "
            "Plain matte breathable mesh, no lettering or emblems. White socks and realistic athletic shoes. "
            f"{officials} "
            f"Preserve every pose, silhouette, body size, position, {'puck' if sport == 'hockey' else 'ball'} and camera framing exactly. No extra people. Do not add any {'puck' if sport == 'hockey' else 'ball'}: hands that are empty stay empty.")


# Painted from scratch over a smoothed head, so nothing of the real face is left for FLUX to copy.
HEAD_PROMPTS = [
    "Photorealistic documentary sports photo. The head of the person in the middle is hidden by a smooth blur. Replace the blur with a sharp, natural, complete head of a fictional adult "
    f"with {hair}, with ears, hair and, when seen from the side or the front, a distinct face. Same direction of view as the body. The head is exactly as large as the blurred area and never larger: "
    "the same size as before, in natural proportion to these shoulders seen from this distance, natural neck, "
    "skin tone matching the arms. Keep the body, clothes and background unchanged. No blur."
    for hair in ("short tight dark curls", "fair short hair", "a shaved head", "wavy brown hair", "dark cropped hair", "a dark blond ponytail")]
HEAD_GROWTH = 1.3  # a new head measured this much larger than the real one is painted again, then pointed out
HEAD_FROM = 0.15  # people taller than this share of the picture get one: painted with everything else, only their hair changed


class Flux:
    """flux_scene.py in its own environment. Started late, because loading it takes a while."""

    def __init__(self, python: str, models: str, prompts: list[str]) -> None:
        self.prompts = prompts
        self.process = subprocess.Popen([python, str(Path(__file__).with_name("flux_scene.py")), "serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding="utf-8")
        self._ask({"prompts": prompts, "models": models})

    def _ask(self, message: dict[str, Any]) -> None:
        try:
            self.process.stdin.write(json.dumps(message) + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
        except OSError:
            line = ""
        answer = json.loads(line) if line.strip() else {"error": f"FLUX stopped (code {self.process.poll()})"}
        if answer.get("error"):
            raise RuntimeError(answer["error"])

    def edit(self, image: Any, prompt: str, folder: Path, steps: int, start: int, seed: int) -> Any:
        source, target = folder / "flux-in.png", folder / "flux-out.png"
        try:
            cv2.imwrite(str(source), image)
            self._ask({"source": str(source), "target": str(target), "prompt": self.prompts.index(prompt), "steps": steps, "start": start, "seed": seed % 2**31})
            return cv2.imread(str(target))
        finally:
            source.unlink(missing_ok=True)
            target.unlink(missing_ok=True)

    def close(self) -> None:
        self.process.stdin.close()
        try:
            self.process.wait(20)
        except subprocess.TimeoutExpired:
            self.process.kill()


def camera(people: Iterable[Box], height: int) -> tuple[float, float]:
    """(horizon as a row, growth): somebody whose feet are on row y is growth * (y - horizon) pixels tall."""
    feet = np.array([(y + h, h) for _x, y, w, h in people if h > 1.2 * w], np.float64)
    if len(feet) >= 4 and np.ptp(feet[:, 0]) > 0.06 * height:
        a, b = np.triu_indices(len(feet), 1)
        far = np.abs(feet[a, 0] - feet[b, 0]) > 0.03 * height
        growth = float(np.median((feet[a, 1] - feet[b, 1])[far] / (feet[a, 0] - feet[b, 0])[far]))
        if 0.12 < growth < 2.0:
            horizon = float(np.median(feet[:, 0] - feet[:, 1] / growth))
            if -1.5 * height < horizon < float(feet[:, 0].min()) - 4:
                return horizon, growth
    if len(feet):  # too few to tell: a camera in the stands
        row, size = np.median(feet, axis=0)
        horizon = min(row - size * 1.6, 0.35 * height)
        return float(horizon), float(size / (row - horizon))
    return 0.25 * height, 0.35


def floor_edge(width: int, height: int, outlines: Iterable[list[list[float]]], people: Iterable[Box], horizon: float) -> np.ndarray:
    """Row where the wall meets the floor, for every column. `outlines` are polygons in shares of the picture;
    everybody with a box stands on the floor, so the edge never lies below their feet."""
    edges = []
    for corners in outlines:
        mask = np.zeros((height, width), np.uint8)
        cv2.fillPoly(mask, [np.round(np.asarray(corners, np.float64) * (width, height)).astype(np.int32)], 1)
        there = mask.any(axis=0)
        if there.mean() > 0.3:
            columns = np.flatnonzero(there)
            edges.append(np.interp(np.arange(width), columns, mask.argmax(axis=0)[columns].astype(float)))
    feet = [(x + w / 2, y + h) for x, y, w, h in people]
    columns = np.arange(width)
    if edges:
        edge = np.min(edges, axis=0)
        span = columns / width - 0.5
        wanted = np.ones(width, bool)
        for _ in range(3):  # a wall is straight or, through a wide lens, evenly curved
            curve = np.polyval(np.polyfit(span[wanted], edge[wanted], 2), span)
            away = np.abs(edge - curve)
            wanted = away <= max(2.0, float(np.quantile(away, 0.7)))
        edge = curve
    else:
        edge = np.full(width, max(min((row for _x, row in feet), default=0.55 * height) - 0.03 * height, 0.3 * height))
    lifts = [edge[int(np.clip(column, 0, width - 1))] - (row - 0.015 * height) for column, row in feet]
    edge = edge - max([lift for lift in lifts if 0 < lift < 0.15 * height], default=0.0)  # more than that is somebody in the stands
    return np.clip(edge, max(horizon + 0.02 * height, 0.08 * height), 0.95 * height).astype(np.float32)


class SceneSwapper:
    def __init__(self, shapes: Any, flux: Any, folder: Path) -> None:
        """`shapes` is an RF-DETR segmentation model, `flux` a Flux (or stand-ins in tests)."""
        self.shapes, self.flux, self.folder = shapes, flux, folder

    def cutout(self, image: Any, annotations: list[dict[str, Any]], goals: bool = True) -> np.ndarray:
        """0..1 for every pixel: what belongs to somebody or something with a box."""
        from PIL import Image

        height, width = image.shape[:2]
        keep = np.zeros((height, width), np.float32)
        areas, boxes = [], []
        for item in annotations:
            x, y, w, h = (float(item[key]) for key in ("x", "y", "width", "height"))
            kind = item.get("category")
            if kind in PEOPLE:
                margin = max(w, h) * 0.18
                areas.append((int(max(0, x - margin)), int(max(0, y - margin)), int(min(width, x + w + margin)) + 1, int(min(height, y + h + margin)) + 1))
                boxes.append((x, y, w, h))
            elif kind in ("ball", "puck"):
                cv2.ellipse(keep, (int(x + w / 2), int(y + h / 2)), (max(1, round(w / 2)), max(1, round(h / 2))), 0, 0, 360, 1.0, -1)
            elif goals:  # hoops, goals: their box
                keep[int(max(0, y)):int(y + h) + 1, int(max(0, x)):int(x + w) + 1] = 1
        for start in range(0, len(areas), 8):
            batch = [Image.fromarray(image[top:bottom, left:right, ::-1].copy()) for left, top, right, bottom in areas[start:start + 8]]
            answers = self.shapes.predict(batch, threshold=0.3)
            for area, box, answer in zip(areas[start:start + 8], boxes[start:start + 8], answers if isinstance(answers, list) else [answers]):
                self._add(keep, area, box, answer)
        return cv2.GaussianBlur(keep, (0, 0), max(0.7, height / 1500))

    @staticmethod
    def _add(keep: np.ndarray, area: tuple[int, int, int, int], box: Box, answer: Any) -> None:
        from privacy_clean import overlap

        left, top, right, bottom = area
        best, score = None, 0.35
        masks = getattr(answer, "mask", None)
        for index, (x1, y1, x2, y2) in enumerate(answer.xyxy if masks is not None else []):
            if int(answer.class_id[index]) == 1:
                fit = overlap(box, (x1 + left, y1 + top, x2 - x1, y2 - y1))[0]
                if fit > score:
                    best, score = masks[index], fit
        target = keep[top:bottom, left:right]
        if best is None:  # not recognised: a body-shaped outline is better than nobody
            x, y, w, h = box
            shape = np.zeros(target.shape, np.float32)
            cv2.ellipse(shape, (int(x + w / 2 - left), int(y + h / 2 - top)), (max(2, int(w * 0.42)), max(2, int(h * 0.5))), 0, 0, 360, 1.0, -1)
        else:
            shape = np.asarray(best, np.float32)[:target.shape[0], :target.shape[1]]
        np.maximum(target, shape, out=target)

    def _keep_person(self, painted: Any, before: Any, real_head: Any, centre: tuple[float, float]) -> Any:
        """A head made smaller does not fill the place of the real one: FLUX painted a light patch there. Only the new
        person is kept; the rest of that place is filled from the picture around it."""
        from PIL import Image

        if self.shapes is None:
            return painted
        answer = self.shapes.predict([Image.fromarray(np.ascontiguousarray(painted.clip(0, 255).astype(np.uint8)[..., ::-1]))], threshold=0.3)
        answer = answer[0] if isinstance(answer, list) else answer
        masks, column, row = getattr(answer, "mask", None), int(centre[0]), int(centre[1])
        people = [np.asarray(masks[index], bool) for index in range(len(answer.xyxy) if masks is not None else 0) if int(answer.class_id[index]) == 1]
        body = next((mask for mask in people if mask[min(row, mask.shape[0] - 1), min(column, mask.shape[1] - 1)]), None)
        if body is None:
            return painted
        empty = cv2.inpaint(np.ascontiguousarray(before), (real_head > 0).astype(np.uint8) * 255, 5, cv2.INPAINT_TELEA).astype(np.float32)
        body = cv2.GaussianBlur(body.astype(np.float32), (0, 0), 1.0)[..., None]
        return painted * body + empty * (1 - body)

    def hall(self, empty: Any, prompt: str, seed: int) -> Any:
        """The empty hall painted anew."""
        return self.flux.edit(empty, prompt, self.folder, 4, 0, seed)

    def stage(self, original: Any, people: Any, empty: Any, hall: Any, annotations: list[dict[str, Any]], outlines: list[Any], swap: dict[str, bool]) -> tuple[Any, Any]:
        """(those of `people` with a box in front of the new hall, 0..1 for every pixel: how much of the old picture is still there).
        Who stands where is read from the original: a smoothed head is not recognised as a part of somebody."""
        height, width = people.shape[:2]
        boxes = [tuple(float(item[key]) for key in ("x", "y", "width", "height")) for item in annotations if item.get("category") in PEOPLE]
        fit = lambda picture: cv2.resize(picture, (width, height), interpolation=cv2.INTER_CUBIC).astype(np.float32)  # noqa: E731
        scene = fit(hall)
        if not (swap["hall"] and swap["court"]):
            edge = floor_edge(width, height, outlines, boxes, camera(boxes, height)[0])
            below = np.clip(np.arange(height, dtype=np.float32)[:, None] - edge[None] + 0.5, 0, 1)
            share = (below if swap["court"] else 1 - below)[..., None]
            scene = scene * share + fit(empty) * (1 - share)
        for x, y, w, h in boxes:  # a soft shadow keeps them on the ground
            left, top, right, bottom = int(max(0, x - w)), int(max(0, y + h * 0.8)), int(min(width, x + 2 * w)), int(min(height, y + h * 1.2))
            if right - left > 1 and bottom - top > 1:
                shadow = np.zeros((bottom - top, right - left), np.float32)
                cv2.ellipse(shadow, (int(x + w / 2) - left, int(y + h * 0.985) - top), (max(2, int(w * 0.55)), max(2, int(h * 0.05))), 0, 0, 360, 1.0, -1)
                scene[top:bottom, left:right] *= 1 - 0.4 * cv2.GaussianBlur(shadow, (0, 0), max(1.0, h * 0.025))[..., None]
        keep = self.cutout(original, annotations, goals=not swap["hall"])
        return (people * keep[..., None] + scene * (1 - keep[..., None])).clip(0, 255).astype(np.uint8), keep

    def players(self, scene: Any, annotations: list[dict[str, Any]], prompt: str, seed: int) -> Any:
        """Other people in the same places. Only the surroundings of their boxes change, balls and goals stay."""
        height, width = scene.shape[:2]
        box = lambda item: tuple(float(item[key]) for key in ("x", "y", "width", "height"))  # noqa: E731
        people = [box(item) for item in annotations if item.get("category") in PEOPLE]
        if not people:
            return scene
        left, top = int(max(0, min(p[0] for p in people) - 80)), int(max(0, min(p[1] for p in people) - 60))
        right, bottom = int(min(width, max(p[0] + p[2] for p in people) + 80)), int(min(height, max(p[1] + p[3] for p in people) + 60))
        edited = self.flux.edit(scene[top:bottom, left:right], prompt, self.folder, 7, 2, seed)
        mask = np.zeros((height, width), np.float32)
        for x, y, w, h in people:
            # Rounded shoulders prevent a rectangular patch of the old wall around a player.
            cv2.rectangle(mask, (int(x), int(y)), (round(x + w), round(y + h)), 1.0, -1)
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
        mask = cv2.GaussianBlur(mask, (0, 0), 5)
        for item in annotations:
            x, y, w, h = box(item)
            if item.get("category") in ("ball", "puck"):
                cv2.ellipse(mask, (int(x + w / 2), int(y + h / 2)), (max(1, round(w / 2)), max(1, round(h / 2))), 0, 0, 360, 0.0, -1)
            elif item.get("category") not in PEOPLE:
                mask[int(max(0, y - 1)):int(y + h + 2), int(max(0, x - 1)):int(x + w + 2)] = 0
        share = mask[top:bottom, left:right, None]
        result = scene.copy()
        result[top:bottom, left:right] = (edited * share + scene[top:bottom, left:right] * (1 - share)).clip(0, 255).astype(np.uint8)
        return result

    def heads(self, image: Any, heads: list[tuple[float, float, float, float]], balls: list[Box], seed: int, measure: Any = None) -> Any:
        """A new head for each of these (centre x, centre y, half width, half height), the small ones first.

        FLUX does not know how large the head should be and often paints it larger, or a bit off. `measure(painted
        part, expected head in it)` finds the new head; the painted part is then scaled and moved so that it has
        the size and place of the real one."""
        from privacy_clean import smear

        height, width = image.shape[:2]
        result = image.copy()
        for number, (x, y, across, down) in enumerate(sorted(heads, key=lambda head: head[3])):
            # Include the shoulders for scale, keeping the head at the prompt's centre near edges.
            space = min(2 * x, 2 * (width - x), y / 0.4, (height - y) / 0.6)
            side = int(min(height, width, max(160, min(space, max(256, 10 * down)))))
            left, top = int(np.clip(x - side / 2, 0, width - side)), int(np.clip(y - side * 0.4, 0, height - side))
            area = np.s_[top:top + side, left:left + side]
            head = np.zeros((height, width), np.uint8)
            cv2.ellipse(head, (int(x), int(y)), (max(2, int(across)), max(2, int(down))), 0, 0, 360, 255, -1)
            before = result[area].copy()
            smear(result, head, min(across, down) * 0.5)
            hidden = result[area]
            work = min(640, max(400, side // 16 * 16))  # larger takes much longer and shows nothing more
            painted = cv2.resize(self.flux.edit(cv2.resize(hidden, (work, work), interpolation=cv2.INTER_CUBIC), HEAD_PROMPTS[(seed + number) % len(HEAD_PROMPTS)], self.folder, 4, 0, seed + number),
                                 (side, side), interpolation=cv2.INTER_AREA)
            found = measure(painted, (x - left, y - top, across, down)) if measure is not None else None
            margin = 0.35  # how far around the real head the painted part is taken
            if found:
                fx, fy, _fa, fd = found
                scale = float(np.clip(down / max(fd, 1.0), 1 / HEAD_GROWTH ** 2, HEAD_GROWTH ** 2))
                if abs(scale - 1) > 0.08 or np.hypot(fx - (x - left), fy - (y - top)) > 0.25 * down:
                    move = np.float32([[scale, 0, (x - left) - scale * fx], [0, scale, (y - top) - scale * fy]])
                    flags = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
                    painted = cv2.warpAffine(painted, move, (side, side), flags=flags, borderMode=cv2.BORDER_REPLICATE)
                    # Where the smaller painting does not reach, the picture's own background stays (no smeared edge).
                    inside = cv2.warpAffine(np.ones((side, side), np.float32), move, (side, side), flags=cv2.INTER_LINEAR, borderValue=0)[..., None]
                    painted = painted * inside + before * (1 - inside)
                    margin = 0.15  # the head fits now; less of the painted background around it
                    if scale < 1:
                        painted = self._keep_person(painted, before, head[area], (x - left, y - top))
            wide = int(down * margin) | 1
            share = cv2.GaussianBlur(cv2.dilate(head, np.ones((wide, wide), np.uint8))[area].astype(np.float32) / 255, (0, 0), max(2.0, down * 0.06))[..., None]
            share = np.maximum(share, (head[area] > 0)[..., None].astype(np.float32))  # the soft edge only outside the real head
            # Around the head the picture from before the blur: the blur spreads beyond the head, and a new head that
            # fits would leave that light patch around it. Inside the head `share` is 1, so nothing of the real one stays.
            mixed = painted * share + before * (1 - share)
            for bx, by, bw, bh in balls:
                ball = np.zeros((side, side), np.uint8)
                cv2.ellipse(ball, (int(bx + bw / 2) - left, int(by + bh / 2) - top), (max(1, round(bw / 2)), max(1, round(bh / 2))), 0, 0, 360, 1, -1)
                mixed[ball > 0] = before[ball > 0]
            result[area] = mixed.clip(0, 255).astype(np.uint8)
        return result


def smooth_heads(image: Any, heads: list[tuple[float, float, float, float]]) -> list[tuple[float, float, float, float]]:
    """Flag featureless patches left by face masking, even if hair has texture."""
    flat = []
    for head in heads:
        x, y, a, b = head
        r = int(min(a, b) * 0.65)
        if r < 8:
            continue
        patch = image[max(0, round(y)-r):round(y)+r, max(0, round(x)-r):round(x)+r]
        if not patch.size:
            continue
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.float32)
        variance = cv2.blur(gray**2, (7, 7)) - cv2.blur(gray, (7, 7))**2
        if np.percentile(variance, 20) < 30:
            flat.append(head)
    return flat


def large_heads(people: list[Box], heads: list[tuple[float, float, float, float]], height: int) -> tuple[list[tuple[float, float, float, float]], list[Box]]:
    """(the heads of people large enough to be recognised, those people without a visible head)."""
    chosen, without = [], []
    for x, y, w, h in people:
        if h <= HEAD_FROM * height:
            continue
        # Of a size that fits this person: somebody further away may stand in the same box.
        own = [head for head in heads if x - 0.1 * w <= head[0] <= x + 1.1 * w and y - 0.1 * h <= head[1] <= y + 0.5 * h and 0.05 * h < head[3] < 0.35 * h]
        if not own:
            without.append((x, y, w, h))
            continue
        head = min(own, key=lambda head: (head[1] - y) / h + abs(head[0] - x - w / 2) / w)
        if all(np.hypot(head[0] - other[0], head[1] - other[1]) > 0.5 * max(head[3], other[3]) for other in chosen):
            chosen.append(head)
    return chosen, without


def wrong_shirts(image: Any, annotations: list[dict[str, Any]]) -> list[Box]:
    """Players dressed as referees, or the other way round: they no longer fit their label."""
    places = []
    for item in annotations:
        kind = item.get("category")
        for colour in shirt_colours(image, [item], kind) if kind in ("player", "referee") else []:
            if (max(colour) - min(colour) < 28 and 70 < np.mean(colour) < 190) if kind == "player" else max(colour) - min(colour) > 90:
                places.append(tuple(float(item[key]) for key in ("x", "y", "width", "height")))
    return places


def unmatched_people(people: list[Box], found: list[Box]) -> list[Box]:
    from privacy_clean import overlap

    places = []
    # A detection cannot confirm two overlapping labels, or vice versa.
    matched, used = set(), set()
    pairs = sorted(((overlap(own, person)[0], i, j) for i, own in enumerate(people)
                    for j, person in enumerate(found)), reverse=True)
    for score, i, j in pairs:
        if score >= 0.5 and i not in matched and j not in used:
            matched.add(i)
            used.add(j)
    places += [own for i, own in enumerate(people) if i not in matched]
    places += [person for j, person in enumerate(found) if j not in used]
    return places


def doubts(original: Any, result: Any, annotations: list[dict[str, Any]], found: list[Box], bodies: Any, hall: bool) -> list[Box]:
    """Places somebody should look at: a box without its person, a person without a box, hardly any change, a goal that is gone.
    `bodies` (0..1 for every pixel, None without new players) tells where people are: the new hall around them is no change."""
    from privacy_clean import overlap

    box = lambda item: tuple(float(item[key]) for key in ("x", "y", "width", "height"))  # noqa: E731
    people = [box(item) for item in annotations if item.get("category") in PEOPLE]
    part = lambda image, area: image[int(max(0, area[1])):int(area[1] + area[3]) + 1, int(max(0, area[0])):int(area[0] + area[2]) + 1]  # noqa: E731
    places = []
    if bodies is not None:
        places += unmatched_people(people, found)
        for own in people:
            before, after, body = (cv2.resize(part(image, own), (32, 64), interpolation=cv2.INTER_AREA).astype(float) for image in (original, result, bodies))
            if body.sum() and (np.abs(before - after).mean(axis=2) * body).sum() / body.sum() < SAME_PERSON:
                places.append(own)
        places += wrong_shirts(result, annotations)
        places += [own for own in people if own[3] > NEAR * original.shape[0]]
    else:
        places += [person for person in found if not any(overlap(person, own)[1] >= 0.5 for own in people)]
    if hall:
        for item in annotations:
            if item.get("category") in ("hoop", "goal", "goalpost"):
                x, y, w, h = box(item)
                area = (x - 0.4 * w, y - 0.4 * h, 1.8 * w, 1.8 * h)
                before, after = (cv2.Laplacian(cv2.GaussianBlur(cv2.resize(cv2.cvtColor(part(image, area), cv2.COLOR_BGR2GRAY), (48, 48), interpolation=cv2.INTER_AREA), (0, 0), 2), cv2.CV_64F).ravel() for image in (original, result))
                if np.corrcoef(before, after)[0, 1] < GOAL_LIKENESS:
                    places.append((x, y, w, h))
    return list(dict.fromkeys(places))


def odd_balls(annotations: list[dict[str, Any]], height: int) -> list[Box]:
    """Balls far too big for their place: mostly a logo laid over the video. It stays in the picture, so somebody should look."""
    boxes = [(str(item.get("category")), tuple(float(item[key]) for key in ("x", "y", "width", "height"))) for item in annotations]
    people = [box for kind, box in boxes if kind in PEOPLE]
    if not people:
        return []
    horizon, growth = camera(people, height)
    largest = max(h for _x, _y, _w, h in people)
    return [box for kind, box in boxes if kind == "ball" and box[3] > 0.3 * max(growth * (box[1] + box[3] - horizon), largest)]


def load(device: str, flux: Any, folder: Path) -> SceneSwapper:
    import rfdetr

    return SceneSwapper(rfdetr.RFDETRSegMedium(device=device), flux, folder)


def find_floor(path: Path) -> list[Any]:
    """Outline of the floor found by its colour; empty when there is no clear one."""
    import field_detect

    try:
        return [field_detect.detect_field(path)["corners"]]
    except (field_detect.FieldNotFound, OSError, ValueError):
        return []
