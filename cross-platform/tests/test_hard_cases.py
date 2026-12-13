import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parents[1]))
import hard_cases  # noqa: E402
import ml_labeling  # noqa: E402
from worker_base import OperationCancelled  # noqa: E402
from worker_state import STATE  # noqa: E402


def moment(balls, start=100.0):
    """Pictures of one moment; each entry is None or (x, y, confidence)."""
    return [{"file": f"t/{start:.0f}-{index}.jpg", "name": f"{index}.jpg", "timestamp": start + index / 6, "width": 1000, "height": 500, "maybe": None,
             "ball": {"x": ball[0], "y": ball[1], "width": 10, "height": 10, "confidence": ball[2]} if ball else None} for index, ball in enumerate(balls)]


class FindingTests(unittest.TestCase):
    def test_moments_cover_the_video_and_change_with_every_run(self):
        first, second = hard_cases.moments(3600, 12, 0), hard_cases.moments(3600, 12, 1)
        self.assertEqual(len(first), 12)
        self.assertNotEqual(first, second)
        for start, length in first + second:
            self.assertGreaterEqual(start, 3600 * 0.03)
            self.assertLessEqual(start + length, 3600 * 0.97 + 0.001)
        self.assertGreater(first[-1][0], 3000)
        self.assertEqual(hard_cases.moments(0.5, 12, 0), [])
        self.assertEqual(len(hard_cases.moments(10, 12, 0)), 2)  # no overlapping moments in a short clip

    def test_nothing_is_taken_from_the_independent_test(self):
        for run in range(4):
            for start, length in hard_cases.moments(1000, 30, run, (800, 1000)):
                self.assertLessEqual(start + length, 800)

    def test_a_jump_asks_about_the_odd_detection(self):
        balls = [(100 + index, 100, 0.9) for index in range(12)]
        balls[6] = (900, 400, 0.8)
        cases = hard_cases.cases_of(moment(balls))
        self.assertEqual([case["kind"] for case in cases], ["jump"])
        self.assertEqual(cases[0]["guess"]["x"], 895)
        self.assertEqual(cases[0]["trail"][cases[0]["at"]]["ball"], cases[0]["guess"])

    def test_a_weak_find_becomes_the_suggestion_only_where_the_ball_can_be(self):
        frames = moment([(100, 100, 0.9)] * 4 + [None] * 3 + [(110, 100, 0.9)] * 4)
        for frame in frames[4:7]:
            frame["maybe"] = {"x": 900, "y": 400, "width": 10, "height": 10, "confidence": 0.1}
        self.assertIsNone(hard_cases.cases_of(frames)[0]["guess"])
        frames[5]["maybe"] = {"x": 105, "y": 100, "width": 10, "height": 10, "confidence": 0.1}
        self.assertEqual(hard_cases.cases_of(frames)[0]["guess"]["x"], 100)
        never = moment([None] * 24)
        self.assertEqual([(case["kind"], case["guess"]) for case in hard_cases.cases_of(never)], [("lost", None)])
        never[3]["maybe"] = frames[5]["maybe"]
        never[12]["maybe"] = frames[5]["maybe"]
        self.assertEqual([case["kind"] for case in hard_cases.cases_of(never)], ["weak"])

    def test_a_ball_that_is_always_at_the_same_place_is_asked_about(self):
        lamp = [moment([(500, 20, 0.9)] * 24, 100.0 * number) for number in range(5)]
        self.assertEqual([case for frames in lamp for case in hard_cases.cases_of(frames)], [])
        self.assertEqual([case["kind"] for _number, case in hard_cases.still_cases(lamp)], ["still", "still"])
        playing = [moment([(100 + number * 150 + index, 100, 0.9) for index in range(24)], 100.0 * number) for number in range(5)]
        self.assertEqual(hard_cases.still_cases(playing), [])

    def test_the_choice_is_spread_over_the_video_and_not_only_lost_balls(self):
        cases = [{"kind": "lost", "moment": number, "videoID": "a", "videoName": "a", "timestamp": number * 60.0} for number in range(60)]
        kept = hard_cases.choose(cases, 30)
        self.assertEqual(len(kept), 10)
        self.assertGreater(kept[-1]["timestamp"], 2400)
        self.assertLess(kept[0]["timestamp"], 1200)


class AdoptTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name).resolve() / ".reco-training"
        self.before = {name: getattr(STATE, name) for name in ("selected_folder", "project_root", "project", "operation", "error", "message", "progress", "busy", "log", "stage", "detail")}
        self.video = self.root.parent / "a.mp4"
        self.video.write_bytes(b"film")
        self.use([{"category": "player", "x": 1, "y": 1, "width": 5, "height": 9, "id": "p", "source": "manual"}])
        folder = hard_cases.folder_of(self.root) / "tag"
        folder.mkdir(parents=True)
        cases = []
        for index in range(4):
            (folder / f"{index}.jpg").write_bytes(b"picture %d" % index)
            cases.append({"id": str(index), "kind": "weak", "videoID": "a", "videoName": "a.mp4", "source": str(self.video), "timestamp": 10.0 * index + 5, "width": 1000, "height": 500, "guess": None, "at": 0, "trail": [{"file": f"tag/{index}.jpg", "ball": None}]})
        hard_cases.save(self.root, {"cases": cases, "runs": 1})

    def tearDown(self):
        STATE.update(**self.before)
        self.temporary.cleanup()

    def use(self, annotations):
        frames = [{"id": f"f{index}", "relativePath": f"frames/{index}.jpg", "videoID": "a", "videoName": "a.mp4", "timestamp": index * 20.0, "width": 1000, "height": 500, "annotations": annotations} for index in range(2)]
        self.project = {"sport": "basketball", "frames": frames, "videoSources": {"a": str(self.video)}}
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "project.json").write_text(json.dumps(self.project))
        STATE.update(project_root=self.root, project=self.project, selected_folder=self.root.parent)

    def answer(self):
        hard_cases.answer_hard_case({"id": "0", "answer": {"x": -5, "y": 100, "width": 20, "height": 20}})
        hard_cases.answer_hard_case({"id": "1", "answer": "none"})
        hard_cases.answer_hard_case({"id": "2", "answer": "skip"})

    def saved(self):
        return json.loads((self.root / "project.json").read_text())["frames"]

    def test_pictures_wait_for_the_other_classes_before_they_train(self):
        self.answer()
        with mock.patch.object(hard_cases, "ml_labeling_job") as label:
            hard_cases.adopt_hard_cases_job({})
        frames = self.saved()
        self.assertEqual([frame["timestamp"] for frame in frames], [0.0, 5.0, 15.0, 20.0])
        self.assertEqual([frame for frame in frames if frame["id"].startswith("f")], self.project["frames"][:2] if len(self.project["frames"]) == 2 else [frame for frame in self.project["frames"] if frame["id"].startswith("f")])
        new = frames[1:3]
        self.assertEqual([frame["reviewStatus"] for frame in new], ["candidate"] * 2)
        self.assertEqual([(box["category"], box["x"], box["width"], box["source"]) for box in new[0]["annotations"]], [("ball", 0.0, 15.0, "manual")])
        self.assertEqual(new[1]["annotations"], [])
        self.assertEqual((self.root / new[0]["relativePath"]).read_bytes(), b"picture 0")
        # Never asked about the ball again: the user has answered that.
        self.assertEqual(label.call_args.args[0]["categories"], ["player"])
        self.assertEqual(label.call_args.args[0]["frameIds"], [frame["id"] for frame in new])
        self.assertEqual([case["id"] for case in hard_cases.load(self.root)["cases"]], ["3"])
        self.assertEqual([path.name for path in hard_cases.folder_of(self.root).glob("*/*.jpg")], ["3.jpg"])

    def test_with_only_the_ball_the_pictures_are_finished(self):
        self.use([{"category": "ball", "x": 1, "y": 1, "width": 5, "height": 9, "id": "b", "source": "manual"}])
        self.answer()
        with mock.patch.object(hard_cases, "ml_labeling_job") as label:
            hard_cases.adopt_hard_cases_job({})
        label.assert_not_called()
        new = [frame for frame in self.saved() if not frame["id"].startswith("f")]
        self.assertEqual([(frame["reviewStatus"], frame.get("emptyConfirmed")) for frame in new], [("reviewed", None), ("reviewed", True)])

    def test_only_the_new_pictures_are_labelled(self):
        count = ml_labeling.mark_existing_frames(self.project, "run", ["hoop"], "all", {}, {"f1"})
        self.assertEqual(count, 1)
        self.assertEqual(["mlLabeling" in frame for frame in self.project["frames"]], [False, True])

    def test_a_video_of_the_independent_test_is_not_offered(self):
        self.assertEqual(list(hard_cases.videos_of(self.root, self.project)), ["a"])
        for frame in self.project["frames"]:
            frame["heldOut"] = True
        self.assertEqual(hard_cases.videos_of(self.root, self.project), {})

    def test_a_cancelled_search_keeps_the_earlier_pictures(self):
        before = hard_cases.load(self.root)
        python = self.root / "python"
        python.write_bytes(b"")
        with mock.patch.object(hard_cases, "venv_python_path", return_value=python), mock.patch.object(hard_cases, "ml_labeling_extractors", return_value=("ffmpeg", None)), \
                mock.patch.object(hard_cases, "media_info", return_value=(100.0, 1000, 500)), mock.patch.object(hard_cases, "extract_frames_for_video", side_effect=OperationCancelled()):
            hard_cases.find_hard_cases_job({"videos": ["a"], "effort": "quick"})
        self.assertEqual(STATE.operation, "cancelled")
        self.assertEqual(hard_cases.load(self.root), before)
        self.assertEqual([path.name for path in hard_cases.folder_of(self.root).iterdir() if path.is_dir()], ["tag"])

    def test_only_pictures_of_the_search_are_served(self):
        self.assertIsNotNone(hard_cases.image_path(self.root, "tag/0.jpg"))
        for name in ("../../project.json", "cases.json", "tag/9.jpg", "/etc/hosts"):
            self.assertIsNone(hard_cases.image_path(self.root, name))


if __name__ == "__main__":
    unittest.main()
