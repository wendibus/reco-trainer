"""One labeling run with several methods: SAM 3, the own detector and the VLM vote on each box, and
images that were in the project before keep their files and boxes."""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw

try:
    import cv2  # noqa: F401
    HAS_OPENCV = True
except ImportError:
    HAS_OPENCV = False

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import label_vote  # noqa: E402
import local_worker  # noqa: E402
import ml_labeling  # noqa: E402
import ml_worker  # noqa: E402
import sam3_labeler  # noqa: E402
import vlm  # noqa: E402


def box(category, x, y, width=20, height=60, confidence=0.8, **more):
    return {"id": f"{category}-{x}-{y}-{confidence}", "category": category, "x": x, "y": y, "width": width, "height": height, "confidence": confidence, "source": "auto", **more}


class VoteTests(unittest.TestCase):
    def test_both_find_it_one_finds_it_and_abstaining(self):
        sam = [box("player", 0, 0), box("ball", 200, 50, 8, 8), box("referee", 100, 0)]
        model = [box("player", 1, 1), box("ball", 300, 50, 8, 8)]
        result = label_vote.vote(sam, model, known={"player", "ball"}, generic=set())
        self.assertEqual([item.get("disputed") for item in result], [None, "found-by-one", None, "found-by-one"])
        self.assertEqual(result[0]["votes"], {"sam3": True, "model": True})
        self.assertEqual(result[2]["votes"], {"sam3": True})  # the model never learned "referee"
        self.assertEqual(result[3]["votes"], {"sam3": False, "model": True})

    def test_small_balls_match_by_distance(self):
        near = label_vote.vote([box("ball", 100, 100, 8, 8)], [box("ball", 105, 103, 8, 8)], {"ball"}, set())
        self.assertEqual(len(near), 1)
        far = label_vote.vote([box("ball", 100, 100, 8, 8)], [box("ball", 120, 100, 8, 8)], {"ball"}, set())
        self.assertEqual(len(far), 2)

    def test_a_ball_can_require_the_models_vote(self):
        sam = [box("ball", 100, 100, 8, 8), box("ball", 400, 300, 8, 8), box("player", 10, 10, 40, 90)]
        model = [box("ball", 104, 102, 8, 8)]
        kept = label_vote.vote(sam, model, {"ball", "player"}, set(), {"ball"})
        self.assertEqual([(item["category"], item["x"]) for item in kept], [("ball", 100), ("player", 10)])
        self.assertEqual(kept[1]["disputed"], "found-by-one")  # only the ball needs the model
        # Without the rule the ball only SAM 3 found stays, disputed.
        self.assertEqual(len(label_vote.vote(sam, model, {"ball", "player"}, set())), 3)
        # A model that never learned the ball cannot be required: it abstains.
        self.assertEqual(len(label_vote.vote(sam, [], {"player"}, set(), {"ball"})), 3)

    def test_role_is_disputed_only_with_a_trained_opinion(self):
        sam, model = [box("referee", 0, 0)], [box("player", 0, 0)]
        self.assertEqual(label_vote.vote(sam, model, {"player", "referee"}, set())[0]["disputed"], "role")
        self.assertNotIn("disputed", label_vote.vote(sam, model, {"player"}, {"player"})[0])
        self.assertNotIn("disputed", label_vote.vote(sam, model, {"player"}, set())[0])  # never learned "referee"

    def test_one_box_per_person(self):
        names = lambda boxes: [item["x"] for item in label_vote.one_box_per_person(boxes)]
        left, right = box("player", 0, 0, 40, 100), box("player", 50, 0, 40, 98)
        self.assertEqual(names([left, right]), [0, 50])
        self.assertEqual(names([box("player", -1, 0, 93, 100), left, right]), [0, 50])  # around both
        self.assertEqual(names([left, box("player", 5, 30, 12, 30), box("referee", 2, 40, 30, 60)]), [0])  # an arm, the legs
        self.assertEqual(names([left, box("ball", 5, 30, 8, 8)]), [0, 5])
        behind = box("player", 5, 10, 10, 30, votes={"sam3": True, "model": True})
        self.assertEqual(names([left, behind]), [0, 5])  # both methods found somebody there

    def test_less_of_the_same_person_is_a_vote_for_them(self):
        whole = box("player", 0, 0, 40, 100, votes={"sam3": True, "model": False}, disputed="found-by-one")
        legs = box("player", 2, 30, 36, 68, votes={"sam3": False, "model": True}, disputed="found-by-one")
        kept = label_vote.one_box_per_person([whole, legs])
        self.assertEqual([(item["height"], item["votes"], item.get("disputed")) for item in kept], [(100, {"sam3": True, "model": True}, None)])

    def test_the_majority_wins(self):
        one = box("ball", 0, 0, disputed="found-by-one", votes={"sam3": False, "model": True})
        kept = label_vote.settle(one, "ball")
        self.assertNotIn("disputed", kept)
        self.assertEqual(kept["votes"], {"sam3": False, "model": True, "vlm": True})
        self.assertIsNone(label_vote.settle(one, None))
        both = box("referee", 0, 0, disputed="role", votes={"sam3": True, "model": True})
        self.assertEqual(label_vote.settle(both, None)["category"], "referee")  # 2 : 1
        self.assertEqual(label_vote.settle(both, "player")["category"], "player")


class Detections:
    def __init__(self, rows):
        self.xyxy = [row[0] for row in rows]
        self.confidence = [row[1] for row in rows]
        self.class_id = [0] * len(rows)
        self.data = {"class_name": [row[2] for row in rows]}


class RunTests(unittest.TestCase):
    """The three commands one after the other on a 400x200 image, with fake models."""

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "frames").mkdir()
        Image.new("RGB", (400, 200), (30, 120, 40)).save(self.root / "frames" / "a.jpg")

    def write(self, annotations=(), **info):
        frame = {"id": "a", "relativePath": "frames/a.jpg", "width": 400, "height": 200, "annotations": list(annotations), "reviewStatus": "reviewed",
                 "mlLabeling": {"run": "r", "vote": True, "existing": True, **info}}
        (self.root / "project.json").write_text(json.dumps({"sport": "basketball", "frames": [frame]}), encoding="utf-8")

    def frame(self):
        return json.loads((self.root / "project.json").read_text(encoding="utf-8"))["frames"][0]

    def sam(self, found):
        model = types.SimpleNamespace(predict=lambda image, prompt, threshold: found.get(prompt, []))
        args = argparse.Namespace(project=str(self.root), run="r", categories="ball,player,referee", prompts=json.dumps({"ball": ["ball"], "player": ["player"], "referee": ["referee"]}), threshold=0.3, language="en")
        with mock.patch.object(sam3_labeler, "load_model", return_value=model):
            sam3_labeler.label(args)

    def detect(self, rows, known=("ball", "player"), final=False):
        model = types.SimpleNamespace(predict=lambda paths, threshold: [Detections(rows)])
        args = argparse.Namespace(project=str(self.root), run="r", model="nano", categories="ball,player,referee", thresholds=json.dumps({"ball": 0.5}), tier="weak", teacher="auto", final=final, language="en")
        with mock.patch.object(ml_worker, "labeling_detectors", return_value=[(lambda: model, list(known), set())] if known else []):
            ml_worker.ml_label_detect(args)

    def qwen(self, answer):
        asked = []

        class Server:
            url = "http://127.0.0.1:1"
            def __init__(self, *args, **kwargs): pass
            def __enter__(self): return self
            def __exit__(self, *exc): return False

        args = argparse.Namespace(project=str(self.root), run="r", vlm_model="qwen3.5-4b-vlm", language="en", categories="ball,player,referee", offload_experts=False)
        with mock.patch.object(ml_worker, "prepare_vlm", return_value=(Path("s"), Path("m"), Path("p"), "relative-1000")) as prepare, \
                mock.patch.object(vlm, "LlamaServer", Server), \
                mock.patch.object(vlm, "ask_image", side_effect=lambda url, path, prompt, max_tokens: (asked.append(prompt), json.dumps(answer))[1]), \
                mock.patch.object(ml_worker, "report_vlm_fallback", lambda server: None):
            ml_worker.ml_label_verify(args)
        return asked, prepare.called

    PLAYER_SAM = {"player": [((50, 50, 80, 150), 0.9)]}
    PLAYER = ((51, 50, 80, 150), 0.8, "player")
    BALL = ((200, 60, 212, 72), 0.6, "ball")

    def test_model_and_qwen_outvote_sam_on_the_ball(self):
        self.write()
        self.sam(self.PLAYER_SAM)
        self.detect([self.PLAYER, self.BALL])
        self.assertEqual(self.frame()["reviewFlags"], [label_vote.FLAG])
        asked, _ = self.qwen({"is_ball": True})
        self.assertEqual(len(asked), 1)  # the player both found is not asked again
        frame = self.frame()
        self.assertEqual(sorted(item["category"] for item in frame["annotations"]), ["ball", "player"])
        self.assertFalse(any(item.get("disputed") for item in frame["annotations"]))
        self.assertNotIn("reviewFlags", frame)
        self.assertEqual(frame["reviewStatus"], "reviewed")

    def test_sam_and_qwen_outvote_the_model(self):
        self.write()
        self.sam(self.PLAYER_SAM)
        self.detect([self.PLAYER, self.BALL])
        self.qwen({"is_ball": False})
        self.assertEqual([item["category"] for item in self.frame()["annotations"]], ["player"])

    def test_the_minimum_confidence_counts_per_class(self):
        self.write(vote=False)
        self.detect([((200, 60, 212, 72), 0.45, "ball"), ((50, 50, 80, 150), 0.45, "player")], final=True)
        self.assertEqual([item["category"] for item in self.frame()["annotations"]], ["player"])

    def test_an_unclear_answer_is_no_vote(self):
        self.write()
        self.sam({})
        self.detect([self.BALL])
        self.qwen({"answer": "maybe"})
        frame = self.frame()
        self.assertEqual(frame["annotations"][0]["disputed"], "found-by-one")
        self.assertEqual(frame["reviewFlags"], [label_vote.FLAG])

    def test_small_spectators_do_not_make_a_confirmed_ball_implausible(self):
        crowd = [((20 + 30 * i, 10, 30 + 30 * i, 35), 0.6, "player") for i in range(5)]
        ball = ((200, 60, 240, 100), 0.95, "ball")
        self.write()
        self.sam({"ball": [(ball[0], 0.9)]})
        self.detect([*crowd, ball])
        kept = next(item for item in self.frame()["annotations"] if item["category"] == "ball")
        self.assertEqual(kept["votes"], {"sam3": True, "model": True})
        self.write()
        self.sam({})
        self.detect([*crowd, ball])  # nobody confirms it, but the detector is sure
        self.assertIn("ball", [item["category"] for item in self.frame()["annotations"]])
        self.write()
        self.sam({})
        self.detect([*crowd, (ball[0], 0.6, "ball")])  # unsure and unconfirmed: dropped
        self.assertNotIn("ball", [item["category"] for item in self.frame()["annotations"]])

    def test_the_detector_looks_at_tiles_of_a_wide_image(self):
        Image.new("RGB", (3000, 900), (30, 120, 40)).save(self.root / "frames" / "a.jpg")
        self.write(vote=False)
        sizes = []

        def predict(paths, threshold):
            with Image.open(paths[0]) as image:
                sizes.append(image.size)
            # The ball is only seen close up, in the middle of the first tile.
            return [Detections([((500, 400, 530, 430), 0.9, "ball")] if len(sizes) == 2 else [])]

        args = argparse.Namespace(project=str(self.root), run="r", model="nano", categories="ball", thresholds="", tier="weak", teacher="auto", final=True, language="en")
        with mock.patch.object(ml_worker, "labeling_detectors", return_value=[(lambda: types.SimpleNamespace(predict=predict), ["ball"], set())]):
            ml_worker.ml_label_detect(args)
        self.assertEqual(sizes[0], (3000, 900))
        self.assertTrue(all(size == (672, 672) for size in sizes[1:]) and len(sizes) > 3)
        self.assertEqual([(item["x"], item["y"]) for item in self.frame()["annotations"]], [(500, 400)])

    def test_qwen_is_not_started_when_all_agree(self):
        self.write()
        self.sam(self.PLAYER_SAM)
        self.detect([self.PLAYER])
        asked, started = self.qwen({})
        self.assertEqual((asked, started), ([], False))

    def test_agreed_boxes_survive_the_squad_limit(self):
        self.write(limits={"ball": 1})
        self.sam({"ball": [((20, 20, 32, 32), 0.95), ((200, 60, 212, 72), 0.4)]})
        self.detect([self.BALL], final=True)
        balls = self.frame()["annotations"]
        self.assertEqual([item["x"] for item in balls], [200])  # found by both beats 0.95 from one

    def test_model_alone_crops_a_new_image(self):
        self.write(existing=False, crop=True, region=[100, 0, 200, 200], vote=False)
        self.detect([((100, 60, 112, 72), 0.6, "ball")], final=True)
        frame = self.frame()
        self.assertEqual((frame["width"], frame["height"]), (200, 200))
        self.assertEqual(frame["annotations"][0]["x"], 100)
        self.assertNotIn("disputed", frame["annotations"][0])
        self.assertTrue(frame["mlLabeling"]["done"])

    def test_boxes_after_a_crop_are_not_cropped_twice(self):
        self.write(existing=False, crop=True, region=[100, 0, 200, 200])
        self.sam(self.PLAYER_SAM)
        self.detect([self.PLAYER])
        frame = self.frame()
        self.assertEqual((frame["width"], frame["height"]), (200, 200))
        self.assertEqual(len(frame["annotations"]), 1)

    def test_a_model_without_the_classes_abstains_or_says_so(self):
        self.write()
        self.sam(self.PLAYER_SAM)
        self.detect([], known=())
        self.assertNotIn("disputed", self.frame()["annotations"][0])
        self.write()
        with self.assertRaises(SystemExit):
            self.detect([], known=())

    def test_existing_boxes_stay_and_are_never_asked_about(self):
        mine = {**box("player", 50, 50, 30, 100), "source": "manual"}
        old = box("player", 300, 50, 30, 100)
        self.write([mine, old])
        self.sam({"referee": [((52, 50, 80, 150), 0.9)], "player": [((120, 50, 150, 150), 0.9)]})
        self.assertEqual(self.frame()["annotations"], [mine, old])  # "player" exists; the referee lies on a marked player
        self.detect([self.BALL])
        asked, _ = self.qwen({"is_ball": False})
        self.assertEqual(len(asked), 1)
        self.assertEqual(self.frame()["annotations"], [mine, old])

    def dressed(self, *lefts):
        """People on the image in a grey shirt and black trousers; returns them as detections."""
        path = self.root / "frames" / "a.jpg"
        image = Image.new("RGB", (400, 200), (30, 120, 40))
        draw = ImageDraw.Draw(image)
        for x in lefts:
            draw.rectangle((x, 50, x + 30, 105), fill=(128, 128, 128))
            draw.rectangle((x, 106, x + 30, 150), fill=(10, 10, 10))
        image.save(path, quality=95)
        return [((x, 50, x + 30, 150), 0.8, "player") for x in lefts]

    @unittest.skipUnless(HAS_OPENCV, "OpenCV is not installed in this environment")
    def test_clothing_makes_a_player_a_referee(self):
        rows = [*self.dressed(50), ((200, 50, 230, 150), 0.8, "player")]
        self.write(vote=False)
        self.detect(rows, final=True)
        self.assertEqual(sorted(item["category"] for item in self.frame()["annotations"]), ["player", "referee"])
        self.write(vote=False)  # a model trained on referees decides itself
        self.detect(rows, known=("ball", "player", "referee"), final=True)
        self.assertEqual([item["category"] for item in self.frame()["annotations"]], ["player", "player"])

    @unittest.skipUnless(HAS_OPENCV, "OpenCV is not installed in this environment")
    def test_a_whole_team_in_grey_and_black_stays_players(self):
        self.write(vote=False)
        self.detect(self.dressed(20, 100, 180, 260), final=True)
        self.assertEqual([item["category"] for item in self.frame()["annotations"]], ["player"] * 4)

    @unittest.skipUnless(HAS_OPENCV, "OpenCV is not installed in this environment")
    def test_clothing_against_sam_is_settled_by_qwen(self):
        rows = self.dressed(50)
        self.write()
        self.sam(self.PLAYER_SAM)
        self.detect(rows)
        box = self.frame()["annotations"][0]
        self.assertEqual((box["category"], box["disputed"]), ("player", "role"))  # a hint, it overrules nobody
        self.qwen({"role": "referee"})
        self.assertEqual([item["category"] for item in self.frame()["annotations"]], ["referee"])

    @unittest.skipUnless(HAS_OPENCV, "OpenCV is not installed in this environment")
    def test_other_clothing_does_not_question_sams_referee(self):
        self.write()
        self.sam({"referee": [((50, 50, 80, 150), 0.9)]})
        self.detect([self.PLAYER])
        box = self.frame()["annotations"][0]
        self.assertEqual(box["category"], "referee")
        self.assertNotIn("disputed", box)

    def test_the_field_outline_filters_people_not_balls(self):
        self.write(outline=[[0, 0.5], [0.5, 0.5], [0.5, 1], [0, 1]])
        self.sam({"player": [((50, 50, 80, 150), 0.9), ((300, 50, 330, 150), 0.9)], "ball": [((300, 20, 312, 32), 0.9)]})
        self.assertEqual(sorted((item["category"], item["x"]) for item in self.frame()["annotations"]), [("ball", 300), ("player", 50)])


class ExistingImageTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "frames").mkdir()

    def frame(self, name, **more):
        Image.new("RGB", (40, 20)).save(self.root / "frames" / f"{name}.jpg")
        return {"id": name, "relativePath": f"frames/{name}.jpg", "videoID": "v", "width": 40, "height": 20, "annotations": [], **more}

    def test_which_images_take_part(self):
        frames = [self.frame("open"), self.frame("empty", emptyConfirmed=True), self.frame("full", annotations=[{"category": "ball"}]), self.frame("new", reviewStatus="candidate", annotations=[{"category": "player"}])]
        def marked(scope, categories):
            project = json.loads(json.dumps({"frames": frames}))
            count = ml_labeling.mark_existing_frames(project, "r", categories, scope, {})
            names = [frame["id"] for frame in project["frames"] if frame.get("mlLabeling")]
            self.assertEqual(count, len(names))
            return names
        self.assertEqual(marked("all", ["ball"]), ["open", "new"])
        self.assertEqual(marked("all", ["ball", "player"]), ["open", "full", "new"])
        self.assertEqual(marked("unlabelled", ["ball"]), ["open"])
        self.assertEqual(marked("candidates", ["ball"]), ["new"])

    def test_cancelling_never_deletes_images_of_the_project(self):
        before = [self.frame("a"), self.frame("b", mlLabeling={"run": "old", "done": True})]
        project = {"sport": "basketball", "frames": json.loads(json.dumps(before))}
        ml_labeling.mark_existing_frames(project, "r", ["ball"], "all", {})
        self.assertEqual({frame["mlLabeling"]["run"] for frame in project["frames"]}, {"r"})
        project["frames"].append(self.frame("ml-x-r-1", mlLabeling={"run": "r"}))
        (self.root / "project.json").write_text(json.dumps(project), encoding="utf-8")
        state = {name: getattr(local_worker.STATE, name) for name in ("project",)}
        self.addCleanup(lambda: local_worker.STATE.update(**state))
        ml_labeling.drop_unfinished_ml_frames(self.root, "r", "ml-*-r")
        after = json.loads((self.root / "project.json").read_text(encoding="utf-8"))["frames"]
        self.assertEqual(after, before)
        self.assertEqual(sorted(path.stem for path in (self.root / "frames").iterdir()), ["a", "b"])


class DetectorChoiceTests(unittest.TestCase):
    """Which model answers for which class (labeling_detectors)."""

    def choose(self, categories, manifest=None):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            if manifest:
                ml_worker.atomic_json(root / "models" / "library" / "p" / "manifest.json", {"packageID": "p", "sport": "basketball", "modelSize": "nano", **manifest})
                ml_worker.atomic_json(root / "models" / "active.json", {"packageID": "p", "modelSize": "nano"})
            used = []
            with mock.patch.object(ml_worker, "model_instance", side_effect=lambda root, size, trained, language: used.append("own" if trained else f"base {size}")), \
                    mock.patch.object(ml_worker, "ensemble_member_model", side_effect=lambda package, member, language: used.append(member["packageID"])):
                detectors = ml_worker.labeling_detectors(root, "nano", "large", categories, "en")
                for load, _classes, _generic in detectors:
                    load()
            return [(name, classes, generic) for name, (_load, classes, generic) in zip(used, detectors)]

    def test_without_a_model_the_base_model_finds_people_and_the_ball(self):
        self.assertEqual(self.choose(["ball", "player", "referee"]), [("base large", ["ball", "player"], {"player"})])

    def test_the_base_model_fills_in_people_the_own_model_does_not_know(self):
        self.assertEqual(self.choose(["ball", "player", "referee"], {"classes": ["ball"]}), [("own", ["ball"], set()), ("base large", ["player"], {"player"})])

    def test_each_member_of_a_combined_model_answers_for_its_classes(self):
        members = [{"packageID": "one", "modelSize": "nano", "categories": ["referee"]}, {"packageID": "two", "modelSize": "nano", "categories": ["ball"]}]
        chosen = self.choose(["ball", "referee"], {"classes": ["ball", "referee"], "ensemble": {"members": members}})
        self.assertEqual(chosen, [("one", ["referee"], set()), ("two", ["ball"], set())])


class ExpandDatasetTests(unittest.TestCase):
    """"Extend dataset" and the independent test use the same labeling run."""

    def expand(self, payload, held_out=False, licensed=False, known=()):
        with tempfile.TemporaryDirectory() as temporary:
            folder = Path(temporary) / "new"
            root = Path(temporary) / ".reco-training"
            folder.mkdir()
            (root / "frames").mkdir(parents=True)
            old = {"id": "old", "relativePath": "frames/old.jpg", "videoID": "v", "width": 4, "height": 2, "annotations": [], "reviewStatus": "reviewed"}
            project = {"sport": "basketball", "frames": [old], "lastTraining": {"classes": list(known)}}
            (root / "project.json").write_text(json.dumps(project), encoding="utf-8")
            python = Path(temporary) / "python"
            python.touch()
            names = ("project_root", "project", "selected_folder", "operation", "busy", "error", "message", "stage", "progress", "detail")
            before = {name: getattr(local_worker.STATE, name) for name in names}
            commands, stages = [], []

            def extract(*args, **kwargs):
                path = root / "frames" / "al-1.jpg"
                path.touch()
                return [path], 1.0, 4, 2

            def run(command, extra_env=None):
                commands.append(command)
                stages.append((local_worker.STATE.stage["index"], local_worker.STATE.stage["count"]))
                return {}

            local_worker.STATE.update(project_root=root, project=project, selected_folder=None, busy=False, error=None)
            try:
                with mock.patch.object(ml_labeling, "run_logged", side_effect=run), mock.patch.object(ml_labeling, "ensure_sam3", return_value=python), \
                        mock.patch.object(ml_labeling, "venv_python_path", return_value=python), mock.patch.object(ml_labeling, "sam3_license_accepted", return_value=licensed), \
                        mock.patch.object(local_worker, "sam3_license_accepted", return_value=licensed), \
                        mock.patch.object(local_worker, "discover_videos", return_value=[folder / "a.mp4"]), mock.patch.object(local_worker, "media_info", return_value=(10.0, 4, 2)), \
                        mock.patch.object(local_worker, "native_frame_extractor", return_value=None), mock.patch.object(local_worker, "extract_frames_for_video", side_effect=extract):
                    local_worker.expand_dataset(folder, payload, held_out=held_out)
                frames = json.loads((root / "project.json").read_text(encoding="utf-8"))["frames"]
                return commands, stages, local_worker.STATE.error, frames
            finally:
                local_worker.STATE.update(**before)

    @staticmethod
    def option(command, name):
        return command[command.index(name) + 1]

    def test_the_own_model_labels_only_the_new_candidates(self):
        commands, stages, error, frames = self.expand({"category": "ball", "threshold": 0.12})
        self.assertIsNone(error)
        self.assertEqual([command[2] for command in commands], ["ml-label-detect"])
        self.assertEqual(json.loads(self.option(commands[0], "--thresholds")), {"ball": 0.12})
        self.assertEqual(stages, [(2, 2)])
        self.assertEqual([("mlLabeling" in frame, frame["reviewStatus"]) for frame in frames], [(False, "reviewed"), (True, "candidate")])

    def test_the_independent_test_uses_the_trained_classes(self):
        commands, _stages, error, frames = self.expand({"threshold": 0.12}, held_out=True, known=["ball", "player"])
        self.assertIsNone(error)
        self.assertEqual(self.option(commands[0], "--categories"), "ball,player")
        self.assertTrue(frames[1]["heldOut"])

    def test_sam_votes_too_when_asked(self):
        commands, stages, error, _frames = self.expand({"category": "ball", "threshold": 0.12, "samVotes": True}, licensed=True)
        self.assertIsNone(error)
        self.assertEqual([command[2] for command in commands], ["label", "ml-label-detect"])
        self.assertEqual(stages, [(3, 4), (4, 4)])
        self.assertEqual(json.loads(self.option(commands[1], "--thresholds")), {"ball": sam3_labeler.DEFAULT_THRESHOLDS["ball"]})

    def test_a_missing_license_is_reported_before_any_extraction(self):
        commands, _stages, error, frames = self.expand({"category": "ball", "samVotes": True})
        self.assertIn("SAM License", error)
        self.assertEqual((commands, len(frames)), ([], 1))


class JobTests(unittest.TestCase):
    def run_job(self, payload, licensed=False, results=None):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / ".reco-training"
            (root / "frames").mkdir(parents=True)
            python = Path(temporary) / "python"
            python.touch()
            project = {"sport": "basketball", "frames": [{"id": "a", "relativePath": "frames/a.jpg", "videoID": "v", "width": 4, "height": 2, "annotations": []}]}
            (root / "project.json").write_text(json.dumps(project), encoding="utf-8")
            names = ("project_root", "project", "operation", "busy", "error", "message", "stage", "progress")
            before = {name: getattr(local_worker.STATE, name) for name in names}
            commands, stages = [], []

            def run(command, extra_env=None):
                commands.append(command[2] + (" final" if "--final" in command else ""))
                stages.append(local_worker.STATE.stage)
                return (results or {}).get(command[2], {})
            local_worker.STATE.update(project_root=root, project=project, busy=False, error=None)
            try:
                with mock.patch.object(ml_labeling, "run_logged", side_effect=run), mock.patch.object(ml_labeling, "ensure_sam3", return_value=python) as sam3, \
                        mock.patch.object(ml_labeling, "venv_python_path", return_value=python), mock.patch.object(ml_labeling, "sam3_license_accepted", return_value=licensed):
                    ml_labeling.ml_labeling_job({"source": "project", "categories": ["ball"], **payload})
                self.saved = json.loads((root / "project.json").read_text(encoding="utf-8"))
                self.log = list(local_worker.STATE.log or [])
                return commands, stages, local_worker.STATE.error, sam3.called
            finally:
                local_worker.STATE.update(**before)

    def test_own_model_alone_needs_neither_sam_nor_its_license(self):
        commands, stages, error, sam3 = self.run_job({"methods": ["model"]})
        self.assertIsNone(error)
        self.assertFalse(sam3)
        self.assertEqual(commands, ["ml-label-detect final"])
        self.assertEqual((stages[-1]["index"], stages[-1]["count"]), (1, 1))

    def test_all_three_run_in_order(self):
        commands, stages, error, _ = self.run_job({"methods": ["sam3", "model"], "vlmCheck": True}, licensed=True)
        self.assertIsNone(error)
        self.assertEqual(commands, ["label", "ml-label-detect", "ml-label-verify"])
        self.assertEqual([(stage["index"], stage["count"]) for stage in stages], [(2, 4), (3, 4), (4, 4)])

    def test_the_run_keeps_what_it_used(self):
        results = {"label": {"images": 1, "boxes": 2, "secondsPerImage": 3.2},
                   "ml-label-detect": {"detectors": [{"classes": ["ball"], "tile": 1920, "provider": "CUDAExecutionProvider", "secondsPerImage": 0.41}]},
                   "ml-label-verify": {"checked": 5, "removed": 2, "relabelled": 0}}
        _commands, _stages, error, _ = self.run_job({"methods": ["sam3", "model"], "vlmCheck": True}, licensed=True, results=results)
        self.assertIsNone(error)
        (run, summary), = self.saved["labelingRuns"].items()
        self.assertEqual(summary["sam3"]["secondsPerImage"], 3.2)
        self.assertEqual(summary["model"]["detectors"][0]["provider"], "CUDAExecutionProvider")
        self.assertEqual((summary["vlm"]["checked"], summary["vlm"]["removed"]), (5, 2))
        self.assertIn("ball", summary["thresholds"])
        text = "\n".join(self.log)
        self.assertIn("CUDAExecutionProvider", text)
        self.assertIn("1920 px", text)

    def test_sam_still_needs_its_license(self):
        commands, _stages, error, _ = self.run_job({"methods": ["sam3", "model"]})
        self.assertIn("SAM License", error)
        self.assertEqual(commands, [])


if __name__ == "__main__":
    unittest.main()
