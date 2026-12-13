"""Ball tracking by the rules of the Reco app (reco_view.py, reco_watch.py)."""
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import reco_view  # noqa: E402
import reco_watch  # noqa: E402

LENS = {"width": 1920, "height": 1080, "fx": 900, "fy": 900, "cx": 960, "cy": 540, "d": [0.03, 0.06, -0.07, 0.03]}
MATCH = {"left_uniforms": LENS, "right_uniforms": LENS, "params": {"intersect": 0.55, "xTy": 0, "xRz": 0, "xRx": 0, "zRx": 0, "zRz": 0, "cameraAxisOffset": 0.25}, "sync_offset": -3}


def find(yaw, confidence=0.5, camera="left", name="ball"):
    return {"camera": camera, "name": name, "x": 0.5, "y": 0.5, "width": 0.01, "height": 0.02, "confidence": confidence, "place": (yaw, 0.0)}


class Temporary(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)

    def write(self, data, name="match.json"):
        path = self.folder / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return path


class CalibrationTests(Temporary):
    def test_reads_both_forms_and_refuses_other_files(self):
        plain = reco_view.load_calibration(self.write(MATCH))
        self.assertEqual((plain["offset"], plain["field"]), (-3, {"left": [], "right": []}))
        self.assertEqual(reco_view.load_calibration(self.write({"calibration_source_pixels": MATCH})), plain)
        for wrong in ({}, [], {"left_uniforms": LENS}, {**MATCH, "left_uniforms": {**LENS, "d": [0]}}):
            with self.assertRaises(reco_view.CalibrationError):
                reco_view.load_calibration(self.write(wrong))

    def test_the_lens_is_undone_exactly(self):
        for x in (0.1, 0.4, 0.5, 0.9):
            flat_x, flat_y = reco_view.flat_point(x, 0.3, LENS)
            a, b = (flat_x * 1920 - 960) / 900, (flat_y * 1080 - 540) / 900
            r = math.hypot(a, b)
            angle = math.atan(r)
            bent = angle * (1 + sum(k * angle ** (2 * power) for power, k in enumerate(LENS["d"], start=1)))
            self.assertAlmostEqual((a * bent / r * 900 + 960) / 1920, x, places=7)
            self.assertAlmostEqual((b * bent / r * 900 + 540) / 1080, 0.3, places=7)

    def test_the_two_cameras_look_to_both_sides_and_meet_in_the_middle(self):
        calibration = reco_view.load_calibration(self.write(MATCH))
        left, right = (reco_view.place_in_view(side, 0.5, 0.5, calibration) for side in reco_view.CAMERAS)
        self.assertGreater(left[0], 0.2)
        self.assertAlmostEqual(left[0], -right[0], places=6)
        self.assertAlmostEqual(left[1], 0, places=6)
        steps = [reco_view.place_in_view("left", x / 10, 0.5, calibration)[0] for x in range(1, 10)]
        self.assertEqual(steps, sorted(steps, reverse=True))  # to the right in the picture is to the right in the view
        self.assertGreater(reco_view.place_in_view("left", 0.5, 0.2, calibration)[1], 0)

    def test_only_what_is_on_the_field_counts(self):
        calibration = reco_view.load_calibration(self.write({**MATCH, "field_roi": {"left": [[0, 0.5], [1, 0.5], [1, 1], [0, 1]]}}))
        ball = {**find(0), "y": 0.4}
        self.assertFalse(reco_view.on_field(ball, calibration))
        self.assertTrue(reco_view.on_field({**ball, "camera": "right"}, calibration))  # nothing drawn there
        self.assertTrue(reco_view.on_field({**ball, "name": "person", "height": 0.6}, calibration))  # the feet are on the field
        self.assertFalse(reco_view.on_field({**ball, "name": "person", "height": 0.3}, calibration))


class RuleTests(unittest.TestCase):
    def follow(self, searches, every=1, mode="field"):
        return reco_view.follow(searches, every, mode)

    def test_first_the_surest_then_the_nearest(self):
        first, far, near = find(0, 0.9), find(0.5, 0.95), find(0.1, 0.2)
        steps, _ = self.follow([[find(1, 0.3), first], [far, near]])
        self.assertEqual([step["ball"] for step in steps], [first, near])

    def test_a_jump_is_not_followed_until_the_ball_is_lost(self):
        ball, other = find(0), find(0.7)
        steps, counts = self.follow([[ball], *[[other]] * 22], mode="ball")
        self.assertEqual([step["state"] for step in steps], ["tracking", *["holding"] * 20, "lost", "tracking"])
        self.assertEqual(counts, {"tracking": 2, "holding": 20, "lost": 1})
        self.assertEqual(self.follow([[ball], [other]])[0][1]["state"], "tracking")  # field mode allows more

    def test_holding_is_counted_in_pictures_of_the_video_not_in_searches(self):
        steps, counts = self.follow([[find(0)], *[[]] * 10], every=3)
        self.assertEqual(counts, {"tracking": 3, "holding": 20, "lost": 10})
        self.assertEqual([step["state"] for step in steps].count("holding"), 7)

    def test_a_ball_away_from_every_player_is_no_ball_in_field_mode(self):
        ball, player = find(0), find(0.3, name="person")
        self.assertEqual(self.follow([[ball, player]])[0][0]["state"], "lost")
        self.assertEqual(self.follow([[ball, {**player, "place": (0.1, 0)}]])[0][0]["state"], "tracking")
        self.assertEqual(self.follow([[ball, player]], mode="ball")[0][0]["state"], "tracking")
        self.assertEqual(self.follow([[ball]])[0][0]["state"], "tracking")  # no player seen at all


class ChoiceTests(Temporary):
    def setUp(self):
        super().setUp()
        self.root = self.folder / ".reco-training"
        self.root.mkdir()
        state = mock.patch.multiple(reco_watch.STATE, project_root=self.root, project={"sport": "basketball", "frames": []}, selected_folder=self.folder)
        state.start()
        self.addCleanup(state.stop)

    def test_files_whose_names_say_what_they_are_are_suggested(self):
        for name in ("links.mov", "Spiel rechts.mp4", "blinks.mov", "pano.mp4"):
            (self.folder / name).touch()
        self.write({"other": 1}, "notes.json")
        self.write(MATCH)
        info = reco_watch.reco_view_info()
        self.assertEqual({part: entry["name"] for part, entry in info["files"].items()}, {"left": "links.mov", "right": "Spiel rechts.mp4", "calibration": "match.json"})
        self.assertEqual((info["offset"], info["field"]), (-3, False))
        (self.folder / "left 2.mov").touch()
        self.assertNotIn("left", reco_watch.reco_view_info()["files"])  # two candidates: ask

    def test_the_preview_moves_the_camera_the_offset_names(self):
        for part in ("left", "right"):
            (self.folder / f"{part}.mov").touch()
        seen = []

        def extract(video, duration, width, height, count, folder, prefix, *rest, section):
            seen.append((video.name, section[0]))
            target = folder / f"{prefix}-0001.jpg"
            target.touch()
            return [target], 1.0, width, height

        with mock.patch.object(reco_watch, "measure", lambda root, video: (100.0, 1920, 1080, 50.0)), mock.patch.object(reco_watch, "ml_labeling_extractors", lambda root: (None, None)), mock.patch.object(reco_watch, "extract_frames_for_video", extract):
            for camera, offset in (("left", "-100"), ("right", "-100"), ("right", "100"), ("left", "-100")):
                reco_watch.preview(camera, "10", offset)
            self.assertEqual(seen, [("left.mov", 12.0), ("right.mov", 10.0), ("right.mov", 12.0)])  # the last one was kept
            with self.assertRaises(RuntimeError):
                reco_watch.preview("../x", "1", "0")

    def test_wrong_files_are_refused(self):
        video = self.folder / "a.mov"
        video.touch()
        reco_watch.keep_choice("left", video)
        with self.assertRaises(RuntimeError):
            reco_watch.keep_choice("right", video)
        with self.assertRaises(RuntimeError):
            reco_watch.keep_choice("calibration", self.write({"other": 1}))
        with self.assertRaises(RuntimeError):
            reco_watch.keep_choice("../x", video)

    def test_only_pictures_of_this_view_are_served(self):
        folder = reco_watch.folder_of(self.root) / "tag"
        folder.mkdir(parents=True)
        (folder / "left-000000.jpg").touch()
        (self.root / "secret.jpg").touch()
        self.assertIsNotNone(reco_watch.picture_path(self.root, "tag/left-000000.jpg"))
        for name in ("", "../../secret.jpg", "tag"):
            self.assertIsNone(reco_watch.picture_path(self.root, name))

    def test_the_job_searches_with_the_exported_file_and_replaces_the_last_result(self):
        for part, name in (("left", "l.mov"), ("right", "r.mov")):
            (self.folder / name).touch()
            reco_watch.keep_choice(part, self.folder / name)
        reco_watch.keep_choice("calibration", self.write(MATCH))
        old = reco_watch.folder_of(self.root) / "0123abcd"
        old.mkdir()
        (reco_watch.folder_of(self.root) / "result.json").write_text('{"id": "0123abcd"}', encoding="utf-8")
        commands = []

        def helper(command, on_progress=None):
            commands.append(command)
            return {"models": [{"counts": {}}], "offset": -3}

        library = {"activePackageID": "m", "packages": [{"packageID": "m", "displayName": "M", "classes": ["ball", "player"]}]}
        python = self.folder / "python"
        python.touch()
        with mock.patch.object(reco_watch, "run_json", helper), mock.patch.object(reco_watch, "model_library_snapshot", lambda root: library), mock.patch.object(reco_watch, "venv_python_path", lambda venv: python):
            reco_watch.reco_view_job({"packages": [""], "mode": "players", "length": 10})
        self.assertIsNone(reco_watch.STATE.error)
        self.assertEqual([command[2] for command in commands], ["export-reco", "reco-view"])
        self.assertIn("ball,player", commands[0])
        self.assertNotIn("--offset", commands[1])
        self.assertFalse(old.exists())
        self.assertEqual(reco_watch.reco_view_info()["result"]["models"][0]["name"], "M")


if __name__ == "__main__":
    unittest.main()
