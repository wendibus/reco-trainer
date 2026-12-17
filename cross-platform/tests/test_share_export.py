"""Sharing without personal data: what is taken out, and that only pictures a person approved leave the project."""
from __future__ import annotations

import argparse
import contextlib
import importlib.util
import io
import json
import re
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
    def test_reviewed_player_is_scoped_to_one_frame_and_size(self):
        frame = {"id":"one","width":400,"height":280,"annotations":[BALL]}
        draft = {"profile":{"corrections":{"one":{"size":[400,280],"players":[PLAYER]}}}}
        corrected = ml_worker.share_frame(frame, draft)
        self.assertEqual(corrected["annotations"], [BALL, PLAYER])
        self.assertEqual(ml_worker.share_frame(corrected, draft), corrected)
        self.assertEqual(ml_worker.share_frame(dict(frame, width=800), draft)["annotations"], [BALL])
        self.assertEqual(frame["annotations"], [BALL])

    def test_background_official_only_for_the_selected_picture(self):
        official = dict(PLAYER, category="referee")
        frame = {"id": "test", "annotations": [official, BALL]}
        draft = {"profile": {"backgroundOfficials": {"test": ["p", "b"]}}}
        self.assertEqual(ml_worker.background_cleanup(frame, draft, 400, 280)["rects"], [[88, 44, 172, 250]])
        self.assertEqual(ml_worker.share_frame(frame, draft)["annotations"], [BALL])
        self.assertEqual(ml_worker.share_frame(dict(frame, id="other"), draft)["annotations"], [official, BALL])

    def test_bad_geometry_blocks_anonymized_export(self):
        frame = {"width": 400, "height": 280, "annotations": [PLAYER, BALL]}
        self.assertTrue(share_export.valid_geometry(frame))
        for bad in (PLAYER, dict(BALL, width=0), dict(BALL, x=-1), dict(BALL, height=300), dict(BALL, y=float("nan"))):
            self.assertFalse(share_export.valid_geometry({**frame, "annotations": [PLAYER, bad]}))

    def test_head_conflict_requires_pose_evidence(self):
        heads = [(100, 50, 12, 14)]
        self.assertEqual(ml_worker.head_conflicts([(100, 120, 25, 30)], heads), [])
        self.assertEqual(ml_worker.head_conflicts([(90, 35, 20, 30)], heads), [(100, 50, 12, 18)])

    def test_suspected_ball_never_erases_a_person_or_label(self):
        for x in (110, 156, 165):  # on a head, touching, or within the fill margin
            self.assertFalse(ml_worker.removable_ball((x, 65, 14, 14), [PLAYER]))
        self.assertTrue(ml_worker.removable_ball((210, 65, 14, 14), [PLAYER]))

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

    def test_flux_never_sees_a_number_or_a_name(self):
        image = noise()
        result, _report = privacy_clean.Cleaner(None, None, None, People(), Pose()).clean(image, [PLAYER, BALL], bodies=False)
        self.assertLess(float(result[120:150, 115:145].astype(float).std()), 30)  # number on the shirt
        self.assertTrue(np.array_equal(result[66:84, 112:118], image[66:84, 112:118]))  # the head: somebody else gets painted there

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


class Flux:
    """Stands in for FLUX: everything comes back in one colour."""
    def __init__(self, colour=200):
        self.colour, self.calls = colour, []

    def edit(self, image, prompt, _folder, steps, start, _seed):
        self.calls.append((image.copy(), prompt, steps, start))
        return np.full_like(image, self.colour)

    def close(self):
        pass


@unittest.skipUnless(HAS_CV, "OpenCV / numpy are not installed")
class SceneTests(unittest.TestCase):
    def test_overlapping_people_require_distinct_detections(self):
        import scene_swap
        a, b = (10, 10, 50, 90), (18, 12, 50, 90)
        self.assertEqual(scene_swap.unmatched_people([a, b], [a]), [b])
        self.assertEqual(scene_swap.unmatched_people([a], [b, a]), [b])
        self.assertEqual(scene_swap.unmatched_people([a, b], [b, a]), [])

    def test_only_featureless_heads_need_repair(self):
        import scene_swap
        image = noise()
        image[50:100, 50:100] = 128
        heads = [(75, 75, 18, 19), (150, 75, 18, 19)]
        self.assertEqual(scene_swap.smooth_heads(image, heads), heads[:1])

    def test_a_head_painted_too_large_is_painted_again_and_then_pointed_out(self):
        person, head = (100.0, 50.0, 60.0, 200.0), (130.0, 70.0, 10.0, 14.0)
        # half heights measured after each try (the real one is 14): kept try, people pointed out
        for sizes, kept, doubtful in (([25.0, 15.0], 2, []), ([25.0, 30.0], 1, [person]), ([14.0], 1, [])):
            measured, seeds = iter(sizes), []

            def paint(image, heads, balls, seed, measure):
                seeds.append(seed)
                return np.full((4, 4), len(seeds))
            cleaner = types.SimpleNamespace(find_bodies=lambda image, people: ([(131.0, 71.0, 10.0, next(measured))], []))
            result, flagged = ml_worker.fitting_heads(types.SimpleNamespace(heads=paint), cleaner, np.zeros((4, 4)), [head], [person], [], 3)
            self.assertEqual(len(seeds), len(sizes))
            self.assertEqual(len(set(seeds)), len(seeds))  # another seed for the second try
            self.assertEqual(result[0, 0], kept)
            self.assertEqual(flagged, doubtful)

    def test_a_head_painted_too_large_is_shrunk_to_the_real_size(self):
        import cv2
        import scene_swap

        class Large(Flux):  # paints a head twice as large as the real one, where the real one was
            def edit(self, image, prompt, _folder, steps, start, _seed):
                work = image.shape[0] / 256
                painted = np.zeros_like(image)
                cv2.circle(painted, (round(128 * work), round(103 * work)), round(40 * work), (200, 200, 200), -1)
                return painted
        head, image = (300.0, 200.0, 20.0, 20.0), np.zeros((400, 600, 3), np.uint8)
        swapper = scene_swap.SceneSwapper(None, Large(), Path("."))
        seen = []
        measure = lambda painted, expected: seen.append(expected) or (128.0, 103.0, 40.0, 40.0)  # noqa: E731
        plain, fitted = swapper.heads(image, [head], [], 1), swapper.heads(image, [head], [], 1, measure)
        self.assertEqual([tuple(round(value) for value in expected) for expected in seen], [(128, 103, 20, 20)])
        self.assertGreater(int(plain[200, 324].max()), 60)  # at the edge of what is pasted: inside the large head
        self.assertLess(int(fitted[200, 324].max()), 20)
        self.assertGreater(int(fitted[200, 300].max()), 150)  # the head itself is still painted
        self.assertTrue(int(fitted[200, 281:320].min()) > 150 and int(fitted[181:220, 300].min()) > 150)  # all of the real head

    def test_where_a_smaller_head_leaves_room_the_background_comes_back(self):
        import cv2
        import scene_swap

        body = np.zeros((100, 100), bool)
        body[40:100, 40:60] = True  # the new person: a narrow head and its body
        shapes = types.SimpleNamespace(predict=lambda images, threshold: [types.SimpleNamespace(xyxy=[(40, 40, 60, 100)], class_id=[1], mask=[body])])
        before, painted = np.full((100, 100, 3), 60, np.uint8), np.full((100, 100, 3), 220.0, np.float32)
        real = np.zeros((100, 100), np.uint8)
        cv2.ellipse(real, (50, 50), (25, 25), 0, 0, 360, 255, -1)
        kept = scene_swap.SceneSwapper(shapes, Flux(), Path("."))._keep_person(painted, before, real, (50.0, 50.0))
        self.assertGreater(float(kept[60, 50].min()), 200)  # the new person
        self.assertLess(float(kept[50, 30].max()), 80)  # the rest of the old head: background, no light patch
        nobody = types.SimpleNamespace(predict=lambda images, threshold: [types.SimpleNamespace(xyxy=[], class_id=[], mask=[])])
        self.assertTrue(np.array_equal(scene_swap.SceneSwapper(nobody, Flux(), Path("."))._keep_person(painted, before, real, (50.0, 50.0)), painted))

    def test_a_near_head_is_painted_without_seeing_the_real_one(self):
        import scene_swap
        near, far = (100.0, 60.0, 60.0, 180.0), (300.0, 100.0, 12.0, 30.0)
        heads, without = scene_swap.large_heads([near, far, (200.0, 20.0, 50.0, 150.0)], [(130.0, 78.0, 14.0, 18.0), (306.0, 103.0, 2.0, 3.0), (140.0, 90.0, 3.0, 4.0)], 400)
        self.assertEqual((heads, without), ([(130.0, 78.0, 14.0, 18.0)], [(200.0, 20.0, 50.0, 150.0)]))  # too small to recognise; hidden, so somebody looks
        image, flux = np.random.default_rng(3).integers(0, 255, (400, 600, 3), np.uint8), Flux()
        result = scene_swap.SceneSwapper(None, flux, Path(".")).heads(image, heads, [(138.0, 80.0, 10.0, 10.0)], 5)
        seen, prompt, steps, start = flux.calls[0]
        self.assertTrue("head" in prompt and (steps, start) == (4, 0))
        middle, size = seen.shape[0] // 2, seen.shape[0]
        self.assertLess(float(seen[int(size * 0.36):int(size * 0.44), middle - 10:middle + 10].std()), 30)  # only a blur where the head was
        self.assertEqual(set(result[72:76, 128:132].ravel()), {200})
        self.assertTrue(np.array_equal(result[84:86, 142:144], image[84:86, 142:144]))  # the ball
        self.assertTrue(np.array_equal(result[200:, :], image[200:, :]))

    PEOPLE = [{"category": "player", "x": x, "y": y - h, "width": h * 0.4, "height": h} for x, y, h in ((60, 160, 40), (200, 200, 60), (120, 240, 80), (300, 260, 90))]
    BALL = {"category": "ball", "x": 350.0, "y": 20.0, "width": 16.0, "height": 16.0}
    HOOP = {"category": "hoop", "x": 20.0, "y": 20.0, "width": 20.0, "height": 14.0}

    def swapper(self):
        import scene_swap
        shapes = types.SimpleNamespace(predict=lambda images, threshold: [types.SimpleNamespace(xyxy=[], class_id=[], mask=None) for _ in images])
        return scene_swap.SceneSwapper(shapes, Flux(), Path("."))

    def test_the_camera_is_read_from_the_people(self):
        import scene_swap
        horizon, growth = scene_swap.camera([(item["x"], item["y"], item["width"], item["height"]) for item in self.PEOPLE], 280)
        self.assertAlmostEqual(horizon, 80, delta=3)
        self.assertAlmostEqual(growth, 0.5, delta=0.02)

    def test_only_the_chosen_part_is_replaced_and_boxes_stay(self):
        image, empty, hall = noise(), np.full((280, 400, 3), 50, np.uint8), np.full((140, 200, 3), 220, np.uint8)
        for swap in ({"hall": True, "court": False}, {"hall": False, "court": True}, {"hall": True, "court": True}):
            result, left = self.swapper().stage(image, image, empty, hall, [*self.PEOPLE, self.BALL], [[[0, 0.5], [1, 0.5], [1, 1], [0, 1]]], swap)
            self.assertEqual(result[5, 5, 0], 220 if swap["hall"] else 50)
            self.assertEqual(result[275, 5, 0], 220 if swap["court"] else 50)
            for rows, columns in ((slice(26, 30), slice(356, 360)), (slice(205, 215), slice(134, 138))):  # ball, middle of a player
                self.assertTrue(np.array_equal(result[rows, columns], image[rows, columns]))
            self.assertEqual(float(left[5, 5]), 0.0)

    def test_new_players_leave_ball_goal_and_the_rest_alone(self):
        image, swapper = noise(), self.swapper()
        held = {"category": "ball", "x": 130.0, "y": 190.0, "width": 14.0, "height": 14.0}
        result = swapper.players(image, [*self.PEOPLE, held, self.HOOP], "prompt", 3)
        self.assertEqual(swapper.flux.calls[0][1:], ("prompt", 7, 2))
        self.assertTrue(np.all(result[170:180, 130:140] == 200))
        self.assertTrue(np.array_equal(result[195:199, 135:139], image[195:199, 135:139]))
        self.assertTrue(np.array_equal(result[:60], image[:60]))
        self.assertTrue(np.array_equal(swapper.players(image, [held], "prompt", 3), image))

    def test_new_shirts_never_have_the_old_colours(self):
        import scene_swap
        for teams in (["blue", "red"], ["golden yellow", "black"], ["white", "golden yellow"], ["midnight navy", "golden yellow"]):
            prompt = scene_swap.player_prompt("basketball", teams, 1)
            for old, new in re.findall(r"replace ([a-z ]+) uniforms with (?:solid )?([a-z ]+) jerseys", prompt):
                self.assertNotIn(old, scene_swap.ALIKE[new])
                teams.remove(old)
            self.assertEqual(teams, [])
        self.assertIn("burgundy uniforms with midnight navy", scene_swap.player_prompt("basketball", ["midnight navy", "burgundy"], 2))  # the usual kits whenever they fit
        self.assertEqual([scene_swap.colour_name(colour) for colour in ((180, 80, 30), (30, 30, 30), (240, 240, 240), (40, 190, 235))], ["blue", "black", "white", "golden yellow"])
        self.assertIn("adult", scene_swap.player_prompt("handball", [], 0))

    def test_what_looks_wrong_is_shown_to_somebody(self):
        import scene_swap
        image = noise()
        boxes = [(item["x"], item["y"], item["width"], item["height"]) for item in self.PEOPLE]
        other = np.full_like(image, (40, 190, 235))
        self.assertEqual(scene_swap.doubts(image, other, self.PEOPLE, boxes, np.ones((280, 400)), False), [])
        self.assertIn(boxes[0], scene_swap.doubts(image, other, self.PEOPLE + [self.PEOPLE[0]], boxes, np.ones((280, 400)), False))
        self.assertIn(boxes[0], scene_swap.doubts(image, other, self.PEOPLE, boxes + [boxes[0]], np.ones((280, 400)), False))
        self.assertEqual(scene_swap.doubts(image, other, self.PEOPLE, boxes[1:] + [(5.0, 5.0, 10.0, 30.0)], np.ones((280, 400)), False), [boxes[0], (5.0, 5.0, 10.0, 30.0)])
        self.assertEqual(scene_swap.doubts(image, image, self.PEOPLE, boxes, np.ones((280, 400)), False), boxes)  # hardly changed
        self.assertEqual(scene_swap.doubts(image, image, self.PEOPLE, boxes, None, False), [])
        grey = np.full_like(image, 130)
        self.assertEqual(scene_swap.doubts(image, grey, self.PEOPLE, boxes, np.ones((280, 400)), False), boxes)  # players in referee shirts
        self.assertEqual(scene_swap.doubts(255 - grey // 8, grey, [{**item, "category": "referee"} for item in self.PEOPLE], boxes, np.ones((280, 400)), False), [])
        ball = lambda size: {"category": "ball", "x": 340.0, "y": 270.0 - size, "width": size, "height": size}  # noqa: E731
        self.assertEqual(len(scene_swap.odd_balls(self.PEOPLE + [ball(60.0)], 280)), 1)
        self.assertEqual(scene_swap.odd_balls(self.PEOPLE + [ball(14.0)], 280), [])

    def test_the_flux_helper_reports_its_errors(self):
        import scene_swap
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "flux_scene.py").write_text("import sys\nfor line in sys.stdin:\n    print('{\"ok\": true}' if 'prompts' in line else '{\"error\": \"no memory\"}', flush=True)\n", encoding="utf-8")
            with mock.patch.object(scene_swap, "__file__", str(Path(folder) / "scene_swap.py")):
                flux = scene_swap.Flux(sys.executable, "", ["a"])
            self.addCleanup(flux.process.stdout.close)
            with self.assertRaisesRegex(RuntimeError, "no memory"):
                flux.edit(noise(), "a", Path(folder), 4, 0, 1)
            self.assertEqual(sorted(path.name for path in Path(folder).iterdir()), ["flux_scene.py"])
            flux.close()


class FluxSetupTests(unittest.TestCase):
    def test_weak_computers_and_full_disks_are_told_so(self):
        import flux_scene
        apple, card = {"accelerator": {"kind": "apple-gpu"}, "memoryGB": 48}, {"accelerator": {"kind": "nvidia"}, "memoryGB": 32}
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(share_export, "flux_venv", lambda _root: Path(folder)), mock.patch.object(share_export, "flux_folders", lambda _root: [Path(folder) / "a", Path(folder) / "b"]):
            for hardware, vram, free, expected in ((apple, None, 99e9, "download"), ({**apple, "memoryGB": 16}, None, 99e9, "computer"), (apple, None, 9e9, "space"), (card, 12.0, 99e9, "download"), (card, 8.0, 99e9, "computer"), (card, None, 99e9, "computer")):
                with mock.patch.object(share_export, "hardware_summary", lambda: hardware), mock.patch.object(share_export, "nvidia_vram_gb", lambda: vram), mock.patch.object(share_export.shutil, "disk_usage", lambda _path: types.SimpleNamespace(free=free)):
                    self.assertEqual(share_export.flux_state(Path(folder)), expected)
            home = Path.home()
            with mock.patch.object(share_export.shutil, "disk_usage", lambda path: types.SimpleNamespace(free=9e9 if path == home else 99e9)):
                self.assertEqual(share_export.flux_folder(Path(folder)), Path(folder) / "b")  # the disk of the project has room
        for size in ((1920, 1080), (3840, 1040), (300, 200)):
            width, height = flux_scene.working_size(*size)
            self.assertTrue(width % 16 == height % 16 == 0 and width * height < 1.05e6)


class DraftTests(unittest.TestCase):
    def setUp(self):
        adapter = mock.patch.object(ml_worker, "comfy_adapter", return_value=None)
        self.adapter = adapter.start()
        self.addCleanup(adapter.stop)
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

    def clean(self, hall=False, court=False, players=False, adults="[]"):
        cleaner = types.SimpleNamespace(clean=mock.Mock(side_effect=lambda image, boxes, bodies=True: (image // 2 if bodies else image, {"look": []})),
                                        find_people=lambda _image: [(100.0, 60.0, 60.0, 180.0)], find_balls=lambda _image, _people: [(120.0, 64.0, 18.0, 18.0), (140.0, 200.0, 9.0, 9.0)],
                                        without=mock.Mock(side_effect=lambda image, _boxes: image), find_bodies=lambda _image, _people: ([], []))
        with mock.patch.object(privacy_clean, "load", lambda *_args: cleaner):
            return self.run_command(ml_worker.share_clean, hall=hall, court=court, players=players, adults=adults, flux_python="python", flux_folder=""), cleaner.clean.call_count

    def export(self):
        return self.run_command(ml_worker.export_dataset, formats="yolo,coco", draft=True, zip=True, app_version="1")

    @unittest.skipUnless(HAS_CV, "OpenCV / numpy are not installed")
    def test_camera_profile_and_lossless_transfer(self):
        import scene_swap
        frame = self.frames[0]
        frame["timestamp"] = 0.0
        self.save()
        self.clean()
        draft = share_export.load_draft(self.root)
        prior = ml_worker.share_key(self.root, frame, draft)
        draft["profile"] = {"backgroundPlayers": {"v1-0": ["p", "b"]}}
        self.assertNotEqual(prior, ml_worker.share_key(self.root, frame, draft))
        self.assertEqual(ml_worker.share_frame(frame, draft)["annotations"], [BALL])
        self.assertEqual(len(frame["annotations"]), 2)
        share_export.save_draft(self.root, draft)
        self.assertEqual(self.clean()[0]["new"], 1)
        share_export.share_answer({"id":"v1-0","answer":"good"})
        item = share_export.load_draft(self.root)["items"][0]
        self.assertEqual([a[0] for a in item["labels"]], ["ball"])
        approved = (share_export.folder_of(self.root) / "pictures" / item["file"]).read_bytes()
        result = self.export()
        self.assertEqual(result["annotations"], 1)
        with zipfile.ZipFile(result["zip"]) as archive:
            photos = [archive.read(name) for name in archive.namelist() if name.endswith(".jpg")]
            self.assertEqual(photos, [approved, approved])
        camera = {"size":[400,280], "rects":[[90,40,180,210]]}
        draft["swap"]["hall"] = True
        draft["profile"]["practiceHoops"] = {"v1": camera}
        key = ml_worker.share_key(self.root, frame, draft)
        share_export.save_draft(self.root, draft)
        self.assertEqual(key, ml_worker.share_key(self.root, frame, share_export.load_draft(self.root)))
        mask = scene_swap.practice_mask((280,400,3), camera, [BALL])
        self.assertEqual(mask[72,130], 0)
        self.assertEqual(mask[55,95], 255)
        self.assertFalse(scene_swap.practice_mask((280,410,3), camera, []).any())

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

    @unittest.skipUnless(HAS_CV, "OpenCV / numpy are not installed")
    def test_comfy_uses_source_and_rejects_bad_matches(self):
        import scene_swap
        self.adapter.return_value = self.root
        session = mock.Mock()
        session.render.side_effect = lambda root, frame, background, image: image // 2
        session.check.return_value = {"passed": False, "labels": "missing", "change": "OK"}
        with mock.patch.object(ml_worker, "start_comfy", return_value=session), mock.patch.object(scene_swap, "Flux", side_effect=AssertionError):
            self.clean(hall=True, court=True, players=True, adults='["v1","v2","v3"]')
            self.assertEqual(session.render.call_count, 6)
            source = cv2.imread(str(self.root / self.frames[-1]["relativePath"]))
            self.assertTrue(np.array_equal(session.render.call_args.args[-1], source))
            session.close.assert_called_once()
            self.assertTrue(all(i["answer"] == "out" for i in share_export.share_info()["items"]))
            with self.assertRaises(RuntimeError):
                share_export.share_answer({"id":"v1-0","answer":"good"})
            session.check.return_value = {"passed": True, "labels": "OK", "change": "OK"}
            self.assertEqual(self.clean(hall=True, court=True, players=True, adults='["v1","v2","v3"]')[0]["new"], 6)
            self.assertTrue(all(i["answer"] is None for i in share_export.share_info()["items"]))

    @unittest.skipUnless(HAS_CV, "OpenCV / numpy are not installed")
    def test_new_players_only_where_everybody_is_confirmed_to_be_an_adult(self):
        import scene_swap
        self.clean()
        for frame in self.frames:
            share_export.share_answer({"id": frame["id"], "answer": "good"})
        share_export.share_answer({"id": "v1-0", "areas": [[0.1, 0.1, 0.2, 0.2]], "scope": "video"})
        flux, shapes = Flux(), types.SimpleNamespace(predict=lambda images, threshold: [types.SimpleNamespace(xyxy=[], class_id=[], mask=None) for _ in images])
        with mock.patch.object(scene_swap, "Flux", lambda _python, _folder, _prompts: flux), mock.patch.object(scene_swap, "load", lambda _device, flux, folder: scene_swap.SceneSwapper(shapes, flux, folder)):
            self.assertEqual(self.clean(players=True, adults='["v2"]')[0]["new"], 2)  # the others are as before
            self.assertEqual(len(flux.calls), 4)  # two variants per frame for the extra ball on a player
            self.assertTrue(all("adult" in prompt and start == 2 for _image, prompt, _steps, start in flux.calls))
            items = {item["id"]: item for item in share_export.share_info()["items"]}
            self.assertEqual({key for key, item in items.items() if item["replaced"]}, {"v2-0", "v2-1"})
            self.assertIn([0.35, 0.7143, 0.0225, 0.0321], items["v2-0"]["look"])  # an invented ball; the one with a box is none
            self.assertNotIn([0.3, 0.2286, 0.045, 0.0643], items["v2-0"]["look"])
            self.assertEqual((items["v2-0"]["answer"], items["v1-0"]["answer"]), (None, "good"))
            self.assertEqual(share_export.share_info()["videoAreas"], {})
            flux.calls.clear()
            self.assertEqual(self.clean(hall=True, court=True, players=True, adults='["v2"]')[0]["new"], 6)
            self.assertEqual(len(flux.calls), 10)  # six halls, two roster variants on each of two frames
            self.assertEqual(self.clean(hall=True, court=True, players=True, adults='["v2"]')[0]["new"], 0)
        for frame in self.frames[::2]:
            share_export.share_answer({"id": frame["id"], "answer": "good"})
        with zipfile.ZipFile(self.export()["zip"]) as archive:
            texts = {name.rsplit("/", 1)[-1]: archive.read(name).decode("utf-8") for name in archive.namelist() if name.endswith(("metadata.json", "README.txt"))}
        metadata = json.loads(texts["metadata.json"])
        self.assertEqual(metadata["anonymization"]["replaced"], ["hall", "court", "players"])
        self.assertIn("flux-2-klein-4b", [entry["id"] for entry in metadata["models"]])
        self.assertIn("likeness", texts["README.txt"])

    @unittest.skipUnless(HAS_CV, "OpenCV / numpy are not installed")
    def test_pictures_of_a_steady_camera_share_a_few_halls(self):
        import scene_swap
        more = []
        for index in range(8):
            path = self.root / "frames" / f"s-{index}.jpg"
            cv2.imwrite(str(path), noise())
            more.append({**self.frames[0], "id": f"s-{index}", "relativePath": f"frames/{path.name}", "videoID": "steady"})
        self.frames[:] = more
        self.save()
        flux, shapes = Flux(), types.SimpleNamespace(predict=lambda images, threshold: [types.SimpleNamespace(xyxy=[], class_id=[], mask=None) for _ in images])
        with mock.patch.object(scene_swap, "Flux", lambda _python, _folder, _prompts: flux), mock.patch.object(scene_swap, "load", lambda _device, flux, folder: scene_swap.SceneSwapper(shapes, flux, folder)):
            self.assertEqual(self.clean(hall=True, court=True)[0]["new"], 8)
        self.assertTrue(1 <= len(flux.calls) <= 2 and all(call[2:] == (4, 0) for call in flux.calls))
        self.assertEqual(len(list((share_export.folder_of(self.root) / "halls").glob("*.png"))), 1 + len(flux.calls))

    def test_without_a_confirmed_video_nothing_starts(self):
        with mock.patch.object(share_export, "venv_python_path", lambda _venv: Path(sys.executable)), mock.patch.object(share_export, "ensure_flux") as setup, mock.patch.object(share_export, "run_json") as run:
            share_export.share_prepare_job({"players": True, "adults": ["unknown"]})
            self.assertEqual((STATE.operation, setup.called, run.called), ("error", False, False))
            setup.return_value, run.return_value = Path("flux"), {"images": 1, "look": 0}
            share_export.share_prepare_job({"hall": True, "players": True, "adults": ["v1", "unknown"]})
        command = run.call_args.args[0]
        self.assertEqual(command[-8:-1], ["--hall", "--players", "--adults", '["v1"]', "--flux-python", "flux", "--flux-folder"])
        STATE.update(error=None, busy=False)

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
