"""Sharing without personal data: what is taken out, and that only pictures a person approved leave the project."""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import types
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

import privacy_clean
import share_export
from worker_state import STATE

try:
    import cv2
    import numpy as np
    HAS_CV = True
except ImportError:
    HAS_CV = False

spec = importlib.util.spec_from_file_location("share_ml_worker", ROOT / "ml_worker.py")
ml_worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ml_worker)

PLAYER = {"id": "p", "category": "player", "x": 100.0, "y": 60.0, "width": 60.0, "height": 180.0}
BALL = {"id": "b", "category": "ball", "x": 120.0, "y": 64.0, "width": 18.0, "height": 18.0}


def noise(width: int = 400, height: int = 280):
    return np.random.default_rng(1).integers(0, 255, size=(height, width, 3), dtype=np.uint8)


class People:
    """Stands in for RF-DETR: one spectator at the right edge of the whole picture, until they are gone."""
    def __init__(self, box=(300.0, 80.0, 340.0, 200.0)):
        self.box, self.calls = box, 0

    def predict(self, images, threshold):
        self.calls += 1
        answers = []
        for image in images:
            seen = image.size == (400, 280) and self.calls == 1
            answers.append(types.SimpleNamespace(xyxy=[self.box] if seen else [], class_id=[1] if seen else [], confidence=[0.9] if seen else []))
        return answers


class Pose:
    def predict(self, images, threshold):
        return [types.SimpleNamespace(xy=[], keypoint_confidence=[]) for _ in images]


class PlaceTests(unittest.TestCase):
    def test_a_person_cut_off_by_a_part_counts_once(self):
        whole, cut = (100.0, 100.0, 50.0, 120.0), (100.0, 100.0, 20.0, 120.0)
        self.assertEqual(privacy_clean.merge_people([(0.99, True, cut), (0.4, False, whole)]), [whole])
        self.assertEqual(len(privacy_clean.merge_people([(0.9, False, whole), (0.5, True, (400.0, 100.0, 20.0, 120.0))])), 2)

    def test_parts_cover_the_whole_picture(self):
        areas = privacy_clean.parts(3840, 1040)
        self.assertEqual(areas[0], (0, 0, 3840, 1040))
        self.assertEqual(max(area[2] for area in areas[1:]), 3840)
        self.assertTrue(all(0 <= l < r <= 3840 and 0 <= t < b <= 1040 for l, t, r, b in areas))

    def test_a_box_under_a_covered_area_is_no_label_any_more(self):
        self.assertTrue(share_export.covered((0.1, 0.1, 0.1, 0.1), [[0.0, 0.0, 0.2, 0.18]]))
        self.assertFalse(share_export.covered((0.1, 0.1, 0.1, 0.1), [[0.0, 0.0, 0.2, 0.12]]))

    def test_marked_areas_stay_inside_the_picture(self):
        self.assertEqual(share_export.clean_areas([[-0.5, 0.5, 0.6, 0.9], [0.2, 0.2, 0, 0.5]]), [[0.0, 0.5, 0.1, 0.5]])


@unittest.skipUnless(HAS_CV, "OpenCV / numpy are not installed")
class CleanerTests(unittest.TestCase):
    def test_head_shirt_and_spectator_go_and_the_ball_stays(self):
        image = noise()
        before = image.copy()
        result, report = privacy_clean.Cleaner(None, None, None, People(), Pose()).clean(image, [PLAYER, BALL])
        self.assertTrue(np.array_equal(image, before))
        self.assertEqual(report["removed"], 1)
        rough = lambda picture, t, b, l, r: float(picture[t:b, l:r].astype(float).std())  # noqa: E731
        self.assertLess(rough(result, 66, 84, 112, 118), 30)      # head beside the ball
        self.assertLess(rough(result, 120, 150, 115, 145), 30)    # number on the shirt
        self.assertLess(rough(result, 100, 180, 305, 335), 30)    # spectator
        self.assertTrue(np.array_equal(result[70:76, 126:132], image[70:76, 126:132]))  # the ball
        self.assertFalse(np.array_equal(result[64:66, 120:122], image[64:66, 120:122]))  # the corner of its box may show a face
        self.assertTrue(np.array_equal(result[215:235, 110:150], image[215:235, 110:150]))  # legs

    def test_the_hidden_area_takes_no_colour_from_outside(self):
        image = np.zeros((100, 100, 3), np.uint8)
        image[:, 50:] = 255
        mask = np.zeros((100, 100), np.uint8)
        mask[20:80, 10:50] = 255
        privacy_clean.smear(image, mask, 10)
        self.assertEqual(int(image[:, :50].max()), 0)

    def test_hips_out_of_the_picture_still_hide_the_name(self):
        points = np.zeros((17, 2))
        points[5], points[6] = (100, 100), (160, 100)
        sure = [False] * 17
        sure[5] = sure[6] = True
        head, shirt = privacy_clean.body_parts(points, sure, 200)
        self.assertIsNone(head)
        self.assertEqual(max(y for _x, y in shirt), 200)


class DraftTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.frames = []
        for video in ("v1", "v2", "v3"):
            for index in range(2):
                path = self.root / "frames" / f"{video}-{index}.jpg"
                path.parent.mkdir(exist_ok=True)
                if HAS_CV:
                    cv2.imwrite(str(path), noise())
                else:
                    path.write_bytes(b"x")
                self.frames.append({"id": f"{video}-{index}", "relativePath": f"frames/{path.name}", "videoID": video, "videoName": f"Secret {video}.mp4", "width": 400, "height": 280,
                                    "reviewStatus": "reviewed", "annotations": [dict(PLAYER), dict(BALL)]})
        self.save()
        old = (STATE.project_root, STATE.project, STATE.operation)
        self.addCleanup(lambda: STATE.update(project_root=old[0], project=old[1], operation=old[2]))
        STATE.update(project_root=self.root, project={"sport": "basketball", "frames": self.frames}, operation="ready")

    def save(self):
        ml_worker.atomic_json(self.root / "project.json", {"sport": "basketball", "frames": self.frames})

    def run_command(self, command, **values):
        output = io.StringIO()
        with contextlib.redirect_stdout(output), contextlib.redirect_stderr(io.StringIO()):
            command(argparse.Namespace(project=str(self.root), language="en", **values))
        return json.loads(output.getvalue().strip().splitlines()[-1])

    def clean(self):
        cleaner = types.SimpleNamespace(clean=mock.Mock(side_effect=lambda image, boxes: (image // 2, {"look": []})))
        with mock.patch.object(privacy_clean, "load", lambda *_args: cleaner):
            return self.run_command(ml_worker.share_clean), cleaner.clean.call_count

    def export(self):
        return self.run_command(ml_worker.export_dataset, formats="yolo,coco", draft=True, zip=True, app_version="1")

    @unittest.skipUnless(HAS_CV, "OpenCV / numpy are not installed")
    def test_only_approved_and_unchanged_pictures_leave_the_project(self):
        self.assertEqual(self.clean(), ({"images": 6, "new": 6, "look": 0}, 6))
        with self.assertRaises(SystemExit):
            self.export()
        for frame in self.frames[:5]:
            share_export.share_answer({"id": frame["id"], "answer": "good"})
        share_export.share_answer({"id": "v3-1", "answer": "out"})
        share_export.share_answer({"id": "v1-0", "areas": [[0.2, 0.15, 0.3, 0.8]], "scope": "picture"})  # over the player
        self.frames[1]["annotations"][0]["x"] = 90.0  # changed after it was looked at
        self.save()
        summary = self.export()
        self.assertEqual((summary["images"], summary["annotations"], summary["leftOut"]), (4, 6, 2))
        with zipfile.ZipFile(summary["zip"]) as archive:
            names = archive.namelist()
            texts = "".join(archive.read(name).decode("utf-8", "ignore") for name in names if not name.endswith(".jpg"))
            pictures = [cv2.imdecode(np.frombuffer(archive.read(name), np.uint8), 1) for name in names if name.endswith(".jpg")]
        for secret in ("Secret", str(self.root), "v1-", "v2-", "v3-"):
            self.assertNotIn(secret, texts + " ".join(names))
        self.assertTrue(all(picture.max() < 150 for picture in pictures))  # every one is the cleaned copy
        self.assertEqual(self.clean(), ({"images": 6, "new": 1, "look": 0}, 1))
        answers = {item["id"]: item["answer"] for item in share_export.load_draft(self.root)["items"]}
        self.assertEqual((answers["v1-0"], answers["v1-1"], answers["v3-1"]), ("good", None, "out"))

    def test_answers_are_checked_and_paths_cannot_escape(self):
        share_export.save_draft(self.root, {"items": [{"id": "v1-0", "video": "v1", "key": "k", "file": "../../project.json"}], "videoAreas": {}})
        self.assertIsNone(share_export.share_picture(self.root, "v1-0"))
        share_export.share_answer({"id": "v1-0", "areas": [[0.1, 0.1, 0.2, 0.2]], "scope": "video"})
        self.assertEqual(share_export.share_info()["videoAreas"], {"v1": [[0.1, 0.1, 0.2, 0.2]]})
        for wrong in ({"id": "v1-0", "answer": "maybe"}, {"id": "gone", "answer": "good"}):
            with self.assertRaises(RuntimeError):
                share_export.share_answer(wrong)


if __name__ == "__main__":
    unittest.main()
