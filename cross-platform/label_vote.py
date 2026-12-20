"""Majority vote between the labeling methods: SAM 3, the project's own detector and the VLM (Qwen).

SAM 3 and the detector search independently. A box both find has two of three votes and is accepted.
A box only one of them finds is disputed: the VLM looks at it and decides. A detector that never
learned a class abstains there, which is no vote against. Without the VLM a disputed box stays, and
its image is flagged for review. For the ball the detector's vote can be required: a ball only SAM 3
finds is then left out, because a tester measured that this removes almost all false balls (56 to 6 at
0.35) for few missed ones, mostly under 12 pixels. Standard library only.
"""

from __future__ import annotations

import math
from typing import Any

PERSONS = {"player", "goalkeeper", "referee"}
BALLS = {"ball", "puck"}
PERSON_IOU = 0.5
OTHER_IOU = 0.4
FLAG = "ensemble-disagreement"  # the review flag the app already shows as "models disagree"


def group(category: str) -> str:
    return "person" if category in PERSONS else "ball" if category in BALLS else category


def iou(a: dict[str, Any], b: dict[str, Any]) -> float:
    width = min(a["x"] + a["width"], b["x"] + b["width"]) - max(a["x"], b["x"])
    height = min(a["y"] + a["height"], b["y"] + b["height"]) - max(a["y"], b["y"])
    if width <= 0 or height <= 0:
        return 0.0
    shared = width * height
    return shared / (a["width"] * a["height"] + b["width"] * b["height"] - shared)


def similarity(a: dict[str, Any], b: dict[str, Any]) -> float:
    """0 when the boxes are different objects, else how well they match (up to 1)."""
    kind = group(a["category"])
    if kind != group(b["category"]):
        return 0.0
    overlap = iou(a, b)
    if kind == "ball":
        # A ball is a few pixels wide: two good boxes may hardly overlap, so the distance decides.
        distance = math.hypot(a["x"] + a["width"] / 2 - b["x"] - b["width"] / 2, a["y"] + a["height"] / 2 - b["y"] - b["height"] / 2)
        reach = max(a["width"], a["height"], b["width"], b["height"])
        return max(overlap, 1 - distance / reach) if distance < reach else 0.0
    return overlap if overlap >= (PERSON_IOU if kind == "person" else OTHER_IOU) else 0.0


def match(first: list[dict[str, Any]], second: list[dict[str, Any]]) -> list[tuple[int, int]]:
    """Pairs (index in first, index in second) of the same object, best matches first, each box once."""
    scored = sorted(((similarity(a, b), i, j) for i, a in enumerate(first) for j, b in enumerate(second)), key=lambda item: -item[0])
    used_first: set[int] = set()
    used_second: set[int] = set()
    pairs = []
    for score, i, j in scored:
        if score <= 0:
            break
        if i not in used_first and j not in used_second:
            used_first.add(i)
            used_second.add(j)
            pairs.append((i, j))
    return pairs


def one_box_per_person(boxes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drops a box around two people who have their own, and parts of a person (an arm, the legs) inside
    that person's box. Somebody small behind a person near the camera looks like such a part too: that
    box stays when both methods found it on their own."""
    def inside(a: dict[str, Any], b: dict[str, Any]) -> bool:
        width = min(a["x"] + a["width"], b["x"] + b["width"]) - max(a["x"], b["x"])
        height = min(a["y"] + a["height"], b["y"] + b["height"]) - max(a["y"], b["y"])
        area = a["width"] * a["height"]
        return width > 0 and height > 0 and width * height >= 0.85 * area and area < b["width"] * b["height"]

    def both(box: dict[str, Any]) -> bool:
        return bool((box.get("votes") or {}).get("sam3") and box["votes"].get("model"))

    people = [box for box in boxes if group(box["category"]) == "person"]
    gone: set[int] = set()
    for outer in people:
        grown = [box for box in people if box is not outer and inside(box, outer) and box["height"] >= 0.6 * outer["height"]]
        if any(iou(a, b) < 0.3 for index, a in enumerate(grown) for b in grown[index + 1:]):
            gone.add(id(outer))
    for part in people:
        outer = next((box for box in people if box is not part and id(box) not in gone and inside(part, box)), None)
        if id(part) in gone or outer is None:
            continue
        tall = part["height"] >= 0.6 * outer["height"]
        if both(part) and not tall:
            continue
        gone.add(id(part))
        if tall and outer.get("votes") and part.get("votes"):
            # The other method saw the same person, only less of it: that is its vote.
            outer["votes"] = {name: bool(outer["votes"].get(name) or part["votes"].get(name)) for name in {**outer["votes"], **part["votes"]}}
            if both(outer) and outer.get("disputed") == "found-by-one":
                outer.pop("disputed")
    return [box for box in boxes if id(box) not in gone]


def vote(sam: list[dict[str, Any]], model: list[dict[str, Any]], known: set[str], generic: set[str],
         model_required: set[str] = frozenset()) -> list[dict[str, Any]]:
    """The boxes of both methods as one list, each with "votes" and, when they disagree, "disputed".

    known:   classes the detector can find; for all others it abstains.
    generic: classes it only knows in general (the base model's "person" as "player"): it confirms
             that somebody is there, but has no opinion on the role.
    model_required: classes whose box needs the detector's vote; only counts where it knows the class.
    """
    pairs = dict(match(sam, model))
    result = []
    for index, box in enumerate(sam):
        partner = model[pairs[index]] if index in pairs else None
        box = {**box, "votes": {"sam3": True}}
        if partner is not None:
            box["votes"]["model"] = True
            # A model that never learned SAM 3's role cannot object to it.
            if partner["category"] != box["category"] and partner["category"] not in generic and box["category"] in known:
                box["disputed"] = "role"
        elif box["category"] in model_required and box["category"] in known and box["category"] not in generic:
            continue
        elif box["category"] in known or (group(box["category"]) == "person" and "player" in generic):
            box["votes"]["model"] = False
            box["disputed"] = "found-by-one"
        result.append(box)
    matched = set(pairs.values())
    result += [{**box, "votes": {"sam3": False, "model": True}, "disputed": "found-by-one"} for index, box in enumerate(model) if index not in matched]
    return result


def settle(box: dict[str, Any], decision: str | None) -> dict[str, Any] | None:
    """A disputed box after the VLM's vote (its class, or None for "not there"): the box, or None to
    remove it. Two methods that both found the person outvote a VLM that sees nobody on the field."""
    reason = box.get("disputed")
    settled = {key: value for key, value in box.items() if key != "disputed"}
    settled["votes"] = {**(box.get("votes") or {}), "vlm": decision is not None}
    if decision is None:
        return settled if reason == "role" else None
    settled["category"] = decision
    return settled


def rank(box: dict[str, Any]) -> tuple[int, float]:
    """For squad limits: agreed boxes before disputed ones, then by confidence."""
    return sum(1 for value in (box.get("votes") or {}).values() if value), float(box.get("confidence") or 0)


def set_flag(frame: dict[str, Any], flag: str, on: bool) -> None:
    flags = [item for item in frame.get("reviewFlags", []) if item != flag]
    if on:
        flags.append(flag)
    if flags:
        frame["reviewFlags"] = flags
    else:
        frame.pop("reviewFlags", None)
