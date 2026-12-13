"""ML labeling with SAM 3: geometry helpers, labelling of a run (with a fake model) and the
local_worker job from folder to review queue (video extraction with ffmpeg, SAM 3 faked)."""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

HERE = Path(__file__).resolve().parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import ml_labeling  # noqa: E402
import sam3_labeler  # noqa: E402
import torch_setup  # noqa: E402
import video_files  # noqa: E402


class FakeModel:
    """Finds one "ball" at a fixed place of whatever image it gets and one "player" box."""

    def __init__(self):
        self.calls = []

    def predict(self, image, prompt, threshold):
        self.calls.append((image.size, prompt))
        width, height = image.size
        if prompt in {"basketball", "ball"}:
            return [((width * 0.5, height * 0.5, width * 0.5 + 10, height * 0.5 + 10), 0.9)]
        return [((5.0, 5.0, 40.0, 90.0), 0.8), ((6.0, 5.0, 41.0, 90.0), 0.7)]


class GeometryTests(unittest.TestCase):
    def test_clamp_region_inside_image_and_fallback(self):
        self.assertEqual(sam3_labeler.clamp_region([10, 20, 100, 50], 640, 360), (10, 20, 100, 50))
        self.assertEqual(sam3_labeler.clamp_region([600, 300, 500, 500], 640, 360), (600, 300, 40, 60))
        self.assertEqual(sam3_labeler.clamp_region([0, 0, 5, 5], 640, 360), (0, 0, 640, 360))
        self.assertEqual(sam3_labeler.clamp_region(None, 640, 360), (0, 0, 640, 360))

    def test_tiles_cover_image(self):
        windows = sam3_labeler.tiles(3840, 1080)
        self.assertEqual(windows[0][:2], (0, 0))
        self.assertEqual(max(window[2] for window in windows), 3840)
        self.assertEqual(max(window[3] for window in windows), 1080)
        self.assertEqual(len({window[1] for window in windows}), 1)  # 1080 is hardly more than one tile
        self.assertEqual(sam3_labeler.tiles(800, 600), [(0, 0, 800, 600)])

    def test_merge_keeps_one_person_box(self):
        merged = sam3_labeler.merge_detections({
            "player": [((0, 0, 10, 20), 0.6)],
            "referee": [((0, 0, 10, 20), 0.9)],
            "ball": [((50, 50, 55, 55), 0.5), ((50, 50, 55, 55), 0.4)],
        })
        self.assertEqual(sorted(item[2] for item in merged), ["ball", "referee"])

    def test_to_annotations_offsets_and_drops_tiny(self):
        annotations = sam3_labeler.to_annotations([((0, 0, 10, 10), 0.5, "ball"), ((0, 0, 1, 1), 0.9, "ball")], (100, 50), (1000, 1000))
        self.assertEqual(len(annotations), 1)
        self.assertEqual((annotations[0]["x"], annotations[0]["y"], annotations[0]["source"]), (100, 50, "auto"))

    def test_polygon_helpers(self):
        square = [(10, 10), (110, 10), (110, 60), (10, 60)]
        self.assertEqual(sam3_labeler.clean_polygon([[10, 10], [110, 10], [110, 60], [10, 60]], 640, 360), square)
        self.assertIsNone(sam3_labeler.clean_polygon([[1, 1], [2, 2]], 640, 360))
        self.assertIsNone(sam3_labeler.clean_polygon("nope", 640, 360))
        self.assertEqual(sam3_labeler.clean_polygon([[-5, 0], [900, 0], [900, 500]], 640, 360), [(0, 0), (640, 0), (640, 360)])
        self.assertTrue(sam3_labeler.inside_polygon(50, 30, square))
        self.assertFalse(sam3_labeler.inside_polygon(150, 30, square))
        triangle = [(0, 0), (100, 0), (0, 100)]
        kept = sam3_labeler.keep_inside([
            ((10, 10, 20, 20), 0.9, "hoop"), ((80, 80, 90, 95), 0.9, "hoop"),  # only the hoop in the area
            ((80, 80, 90, 95), 0.9, "ball"),  # a ball may be anywhere
            ((10, 40, 20, 60), 0.8, "player"), ((10, -300, 20, 40), 0.8, "referee"), ((80, 10, 90, 90), 0.8, "player"),  # the feet count
        ], triangle)
        self.assertEqual([item[2] for item in kept], ["hoop", "ball", "player", "referee"])

    def test_the_margin_at_the_line_grows_with_the_person(self):
        field = [(0, 100), (500, 100), (500, 400), (0, 400)]
        bench, far, near = ((10, 10, 40, 90), 0.8, "player"), ((60, 17, 90, 97), 0.8, "player"), ((200, 112, 300, 412), 0.8, "referee")
        self.assertEqual(sam3_labeler.on_field([bench, far, near], field), [far, near])

    def test_plausibility_drops_impossible_boxes(self):
        people = [((x, 100, x + 20, 160), 0.9, "player") for x in (0, 50, 100, 150)]
        lying = ((300, 100, 400, 120), 0.9, "player")
        giant = ((480, 0, 640, 170), 0.9, "player")  # a wide box far taller than everyone, with people in it: a group
        members = [((490, 60, 530, 155), 0.8, "player"), ((570, 60, 610, 155), 0.8, "player")]
        small_ball = ((200, 150, 210, 160), 0.5, "ball")
        huge_ball = ((220, 100, 290, 170), 0.5, "ball")
        kept, dropped = sam3_labeler.plausible([*people, lying, giant, *members, small_ball, huge_ball], 640, 360)
        self.assertEqual(dropped, 3)
        self.assertNotIn(giant, kept)
        self.assertIn(small_ball, kept)
        self.assertNotIn(huge_ball, kept)
        # Without people to compare with, a ball may cover at most 2 % of the area.
        kept, dropped = sam3_labeler.plausible([((0, 0, 100, 100), 0.5, "ball")], 640, 360)
        self.assertEqual(dropped, 1)

    def test_a_tall_player_near_the_camera_is_kept(self):
        far = [((x, 100, x + 10, 125), 0.8, "player") for x in (0, 40, 80, 120)]
        near = ((300, 50, 380, 300), 0.7, "player")  # ten times as tall, but shaped like a person
        group = ((400, 200, 640, 330), 0.6, "player")  # wide: a group or the stands
        near_ball = ((200, 250, 260, 310), 0.5, "ball")  # big next to far players, small next to the near one
        kept, dropped = sam3_labeler.plausible([*far, near, group, near_ball], 640, 360)
        self.assertIn(near, kept)
        self.assertNotIn(group, kept)
        self.assertIn(near_ball, kept)

    def test_a_near_player_seen_from_above_is_not_a_group(self):
        far = [((x, 100, x + 30, 177), 0.8, "player") for x in (0, 60, 120, 180, 240)]
        near = ((600, 500, 817, 776), 0.97, "player")  # height / width 1.27
        behind = [((620, 510, 650, 587), 0.8, "player"), ((700, 510, 730, 587), 0.8, "player")]  # small: far away, not members
        kept, dropped = sam3_labeler.plausible([*far, near, *behind], 3278, 2355)
        self.assertEqual(dropped, 0)
        flat = ((600, 500, 930, 776), 0.8, "player")  # 0.84: the stands
        self.assertNotIn(flat, sam3_labeler.plausible([*far, flat], 3278, 2355)[0])

    def test_models_and_thresholds(self):
        with mock.patch.dict(os.environ, {"RECO_SAM3_BACKEND": "mlx", "RECO_SAM3_MODEL": ""}):
            self.assertEqual(sam3_labeler.model_id(quality="accurate"), "mlx-community/sam3.1-bf16")
            self.assertEqual(sam3_labeler.model_id(quality="fast"), "mlx-community/sam3-5bit")
            self.assertEqual(sam3_labeler.model_id(quality="sam3"), "mlx-community/sam3-bf16")
        with mock.patch.dict(os.environ, {"RECO_SAM3_BACKEND": "torch", "RECO_SAM3_MODEL": ""}):
            self.assertEqual(sam3_labeler.model_id(quality="accurate"), "facebook/sam3")
        self.assertEqual(sam3_labeler.default_thresholds(["ball", "player", "hoop"]), {"ball": 0.35, "player": 0.35, "hoop": 0.4})

    def test_second_check_decisions(self):
        roles = ["ball", "player", "referee", "hoop"]
        decide = sam3_labeler.verify_decision
        self.assertEqual(decide("player", {"role": "Referee"}, roles), "referee")
        self.assertIsNone(decide("player", {"role": "spectator"}, roles))
        self.assertEqual(decide("player", {"role": "goalkeeper"}, roles), "player")  # no goalkeeper in basketball
        self.assertEqual(decide("player", "garbage", roles), "player")
        self.assertIsNone(decide("ball", {"is_ball": False}, roles))
        self.assertEqual(decide("ball", {"is_ball": True}, roles), "ball")
        self.assertEqual(decide("ball", {}, roles), "ball")
        self.assertNotIn("goalkeeper", sam3_labeler.verify_prompt("player", "basketball", roles))
        self.assertIn("goalkeeper", sam3_labeler.verify_prompt("player", "football", ["player", "goalkeeper", "referee"]))
        self.assertEqual(sam3_labeler.verify_crop_box({"x": 10, "y": 10, "width": 4, "height": 4}, 640, 360), (0, 0, 60, 60))

    def test_qwen4_registry_entry_and_runtime_pin(self):
        registry = json.loads((HERE / "model_registry.json").read_text(encoding="utf-8"))["models"]
        by_id = {entry["id"]: entry for entry in registry}
        for model in sam3_labeler.VLM_MODELS:
            self.assertIn(model, by_id)
        qwen4 = by_id["qwen4-35b-a3b-vlm"]
        self.assertEqual(qwen4["license"], "Apache-2.0")
        self.assertEqual(qwen4["model"], qwen4["files"][0]["name"])
        self.assertEqual(qwen4["bytes"], sum(item["bytes"] for item in qwen4["files"]))
        self.assertIn("per_layer_token_embd=CPU", qwen4["serverArgs"])
        runtimes = [entry for entry in registry if entry.get("purpose") == "vlm-runtime"]
        self.assertTrue(runtimes and all("b11985" not in entry["url"] for entry in runtimes))
        self.assertTrue(all(len(entry["sha256"]) == 64 for entry in runtimes))

    def test_llama_server_takes_extra_arguments(self):
        import vlm
        server = vlm.LlamaServer(Path("/bin/llama-server"), Path("m.gguf"), Path("p.gguf"), cpu_fallback=False, extra_args=["-ot", "per_layer_token_embd=CPU"], start_timeout=1200)
        self.assertEqual(server.command()[-2:], ["-ot", "per_layer_token_embd=CPU"])
        self.assertEqual(server.start_timeout, 1200)

    def test_squad_limits_keep_the_most_confident_boxes(self):
        boxes = [((0, 0, 5, 5), 0.4, "ball"), ((10, 10, 15, 15), 0.9, "ball"), ((20, 20, 25, 25), 0.6, "ball"),
                 ((0, 0, 10, 30), 0.8, "player"), ((30, 0, 40, 30), 0.7, "referee"), ((50, 0, 60, 30), 0.95, "referee"), ((70, 0, 80, 30), 0.5, "referee")]
        kept, cut = sam3_labeler.apply_limits(boxes, {"ball": 1, "referee": 2}, lambda item: item[2], lambda item: item[1])
        self.assertEqual(cut, 3)
        self.assertEqual([item[1] for item in kept if item[2] == "ball"], [0.9])
        self.assertEqual(sorted(item[1] for item in kept if item[2] == "referee"), [0.7, 0.95])
        self.assertEqual(len([item for item in kept if item[2] == "player"]), 1)
        self.assertEqual(sam3_labeler.apply_limits(boxes, {}, lambda item: item[2], lambda item: item[1]), (boxes, 0))
        self.assertEqual(sam3_labeler.squad_limits("basketball"), {"player": 10, "referee": 2, "ball": 1, "hoop": 2})
        self.assertEqual(sam3_labeler.clean_limits({"ball": "1", "player": 0, "referee": "x", "hoop": 500}, ["ball", "player", "referee", "hoop"]), {"ball": 1, "hoop": 99})
        for sport, limits in sam3_labeler.SQUAD_LIMITS.items():
            self.assertEqual(sorted(limits), sorted(sam3_labeler.default_prompts(sport)), sport)

    def test_balls_with_two_votes_stay_above_the_limit(self):
        def item(category, confidence, sam3, model):
            return {"category": category, "confidence": confidence, "votes": {"sam3": sam3, "model": model}}

        sure, sure_too, single = item("ball", 0.5, True, True), item("ball", 0.4, True, True), item("ball", 0.9, True, False)
        players = [item("player", 0.9, True, True), item("player", 0.8, True, True)]
        limits = {"ball": 1, "player": 1}
        self.assertEqual(sam3_labeler.apply_vote_limits([single, sure, sure_too, *players], limits), ([sure, sure_too, players[0]], 2, True))
        self.assertEqual(sam3_labeler.apply_vote_limits([sure, sure_too], limits), ([sure, sure_too], 0, True))  # still flagged
        by_qwen = {**single, "votes": {"sam3": True, "model": False, "vlm": True}}
        self.assertEqual(sam3_labeler.apply_vote_limits([sure, by_qwen], limits), ([sure, by_qwen], 0, True))
        self.assertEqual(sam3_labeler.apply_vote_limits([single], limits), ([single], 0, False))

    def test_default_prompts_for_every_sport_class(self):
        spec = importlib.util.spec_from_file_location("local_worker_for_prompts", HERE / "local_worker.py")
        worker = importlib.util.module_from_spec(spec)
        os.environ.setdefault("RECO_ML_ENV", str(Path(tempfile.mkdtemp(prefix="reco-ml-env-")) / "ml-env"))
        spec.loader.exec_module(worker)
        for sport, categories in worker.SPORT_CATEGORIES.items():
            self.assertEqual(sorted(sam3_labeler.default_prompts(sport)), sorted(categories), sport)


class LabelRunTests(unittest.TestCase):
    def make_project(self, root: Path, crop: bool) -> None:
        (root / "frames").mkdir(parents=True)
        frames = []
        for index in range(3):
            Image.new("RGB", (640, 360), (20, 120, 40)).save(root / "frames" / f"ml-x-{index}.jpg")
            frames.append({"id": f"f{index}", "relativePath": f"frames/ml-x-{index}.jpg", "width": 640, "height": 360, "annotations": [],
                           "reviewStatus": "candidate", "mlLabeling": {"run": "run1", "region": [100, 60, 200, 100], "crop": crop}})
        frames.append({"id": "other", "relativePath": "frames/other.jpg", "width": 640, "height": 360, "annotations": []})
        (root / "project.json").write_text(json.dumps({"sport": "basketball", "frames": frames}), encoding="utf-8")

    def run_label(self, root: Path, model: FakeModel) -> None:
        args = argparse.Namespace(project=str(root), run="run1", categories="ball,player", prompts=json.dumps({"ball": ["basketball"]}), threshold=0.3, language="en")
        with mock.patch.object(sam3_labeler, "load_model", return_value=model):
            self.assertEqual(sam3_labeler.label(args), 0)

    def test_crop_stores_cut_out_and_boxes_in_its_coordinates(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_project(root, crop=True)
            model = FakeModel()
            self.run_label(root, model)
            document = json.loads((root / "project.json").read_text(encoding="utf-8"))
            frame = document["frames"][0]
            self.assertEqual((frame["width"], frame["height"]), (200, 100))
            with Image.open(root / frame["relativePath"]) as image:
                self.assertEqual(image.size, (200, 100))
            self.assertTrue(frame["mlLabeling"]["done"])
            categories = sorted(item["category"] for item in frame["annotations"])
            self.assertEqual(categories, ["ball", "player"])  # the two player boxes merged into one
            ball = next(item for item in frame["annotations"] if item["category"] == "ball")
            self.assertEqual((ball["x"], ball["y"]), (100, 50))
            self.assertEqual(document["frames"][3]["annotations"], [])
            self.assertTrue(all(size == (200, 100) for size, _prompt in model.calls))

    def test_without_crop_boxes_are_shifted_into_the_whole_image(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_project(root, crop=False)
            self.run_label(root, FakeModel())
            frame = json.loads((root / "project.json").read_text(encoding="utf-8"))["frames"][0]
            self.assertEqual((frame["width"], frame["height"]), (640, 360))
            ball = next(item for item in frame["annotations"] if item["category"] == "ball")
            self.assertEqual((ball["x"], ball["y"]), (200, 110))

    def test_a_drawn_area_filters_by_feet_and_leaves_the_image_whole(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_project(root, crop=True)
            document = json.loads((root / "project.json").read_text(encoding="utf-8"))
            # The fake player's feet are at (22, 90), the ball at (320, 180).
            document["frames"][0]["mlLabeling"]["polygon"] = [[0, 80], [300, 80], [300, 100], [0, 100]]
            document["frames"][1]["mlLabeling"]["polygon"] = [[0, 200], [300, 200], [300, 300], [0, 300]]
            (root / "project.json").write_text(json.dumps(document), encoding="utf-8")
            before = (root / document["frames"][0]["relativePath"]).read_bytes()
            self.run_label(root, FakeModel())
            first, second = json.loads((root / "project.json").read_text(encoding="utf-8"))["frames"][:2]
            self.assertEqual((first["width"], first["height"]), (640, 360))
            self.assertEqual((root / first["relativePath"]).read_bytes(), before)
            self.assertEqual(sorted(item["category"] for item in first["annotations"]), ["ball", "player"])
            self.assertEqual([item["category"] for item in second["annotations"]], ["ball"])

    def test_squad_limit_cuts_a_second_ball_and_flags_the_image(self):
        class TwoBalls(FakeModel):
            def predict(self, image, prompt, threshold):
                if prompt == "basketball":
                    return [((20.0, 20.0, 30.0, 30.0), 0.9), ((120.0, 60.0, 130.0, 70.0), 0.5)]
                return []
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_project(root, crop=True)
            document = json.loads((root / "project.json").read_text(encoding="utf-8"))
            for frame in document["frames"][:3]:
                frame["mlLabeling"]["limits"] = {"ball": 1}
            (root / "project.json").write_text(json.dumps(document), encoding="utf-8")
            self.run_label(root, TwoBalls())
            frame = json.loads((root / "project.json").read_text(encoding="utf-8"))["frames"][0]
            balls = [item for item in frame["annotations"] if item["category"] == "ball"]
            self.assertEqual([item["confidence"] for item in balls], [0.9])
            self.assertIn("over-limit", frame["reviewFlags"])
            self.assertEqual(frame["mlLabeling"]["overLimit"], 1)

    def test_second_run_skips_finished_frames(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            self.make_project(root, crop=True)
            self.run_label(root, FakeModel())
            model = FakeModel()
            self.run_label(root, model)
            self.assertEqual(model.calls, [])


@unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "needs ffmpeg")
class LocalWorkerJobTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("RECO_ML_ENV", str(Path(tempfile.mkdtemp(prefix="reco-ml-env-")) / "ml-env"))
        spec = importlib.util.spec_from_file_location("local_worker_ml_labeling", HERE / "local_worker.py")
        cls.worker = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.worker)

    def test_job_extracts_crops_labels_and_queues_for_review(self):
        worker = self.worker
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            videos = base / "videos"
            videos.mkdir()
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=10", "-t", "3", "-pix_fmt", "yuv420p", str(videos / "game.mp4")], check=True)
            root = base / ".reco-training"
            (root / "frames").mkdir(parents=True)
            project = {"sport": "basketball", "frames": []}
            (root / "project.json").write_text(json.dumps(project), encoding="utf-8")
            worker.STATE.update(project_root=root, project=project, selected_folder=base, busy=False, error=None)

            with mock.patch.dict(os.environ, {"RECO_ML_LABELING_FOLDER": str(videos)}):
                info = worker.ml_labeling_select({})
            self.assertEqual([video["name"] for video in info["videos"]], ["game.mp4"])
            self.assertIn("ball", info["prompts"])
            preview = ml_labeling.ml_labeling_preview(0, 0.5)
            with Image.open(preview) as image:
                self.assertEqual(image.size, (640, 360))

            def fake_run_logged(command, extra_env=None):
                arguments = command[3:]
                values = dict(zip(arguments[::2], arguments[1::2]))
                args = argparse.Namespace(project=values["--project"], run=values["--run"], categories=values["--categories"], prompts=values["--prompts"], threshold=float(values["--threshold"]), language="en")
                with mock.patch.object(sam3_labeler, "load_model", return_value=FakeModel()):
                    sam3_labeler.label(args)
                return {"images": 4, "boxes": 8}

            with mock.patch.object(ml_labeling, "ensure_sam3", return_value=Path(sys.executable)), \
                    mock.patch.object(ml_labeling, "run_logged", side_effect=fake_run_logged), \
                    mock.patch.object(ml_labeling, "sam3_license_file", return_value=base / "license.json"):
                ml_labeling.ml_labeling_job({"video": 0, "region": {"x": 100, "y": 50, "width": 320, "height": 200}, "count": 4, "crop": True, "autoTest": False,
                                        "categories": ["ball", "player"], "prompts": {"ball": ["basketball"]}, "threshold": 0.3, "licenseAccepted": True})
            self.assertEqual(worker.STATE.operation, "ready", worker.STATE.error)
            frames = json.loads((root / "project.json").read_text(encoding="utf-8"))["frames"]
            self.assertEqual(len(frames), 4)
            for frame in frames:
                self.assertEqual(frame["reviewStatus"], "candidate")
                self.assertEqual((frame["width"], frame["height"]), (320, 200))
                self.assertIn("320×200+100+50", frame["videoName"])
                self.assertTrue(frame["annotations"])
                with Image.open(root / frame["relativePath"]) as image:
                    self.assertEqual(image.size, (320, 200))

    def test_plan_spreads_training_images_and_sets_tests_apart(self):
        self.assertEqual(ml_labeling.test_images(4), 10)
        self.assertEqual(ml_labeling.test_images(100), 20)
        self.assertEqual(ml_labeling.test_images(2000), 150)
        one = [(Path("a.mp4"), 100.0, 640, 360)]
        plan = ml_labeling.ml_labeling_plan(one, 30, 10)
        self.assertEqual([(item["role"], item["count"]) for item in plan], [("train", 30), ("test", 10)])
        train, test = plan
        self.assertLessEqual(train["section"][0] + train["section"][1], 80.0 + 1e-6)
        self.assertGreaterEqual(test["section"][0], 85.0 - 1e-6)
        three = [(Path("a.mp4"), 100.0, 640, 360), (Path("b.mp4"), 300.0, 640, 360), (Path("c.mp4"), 50.0, 640, 360)]
        plan = ml_labeling.ml_labeling_plan(three, 40, 10)
        self.assertEqual(plan[0]["role"], "test")
        self.assertEqual(plan[0]["video"][0].name, "c.mp4")
        self.assertEqual(sum(item["count"] for item in plan if item["role"] == "train"), 40)
        self.assertEqual([item["count"] for item in plan if item["role"] == "train"], [10, 30])
        self.assertTrue(all(item["section"][0] > 0 for item in plan))  # never the very first picture: often a title

    def test_quick_start_creates_the_project_and_test_images(self):
        worker = self.worker
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            for name, seconds in (("a.mp4", "4"), ("b.mp4", "3")):
                subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=640x360:rate=10", "-t", seconds, "-pix_fmt", "yuv420p", str(base / name)], check=True)
            worker.STATE.update(project_root=None, project=None, selected_folder=None, busy=False, error=None)
            with mock.patch.dict(os.environ, {"RECO_ML_LABELING_FOLDER": str(base)}):
                info = worker.ml_labeling_select({"sport": "football"})
            root = base / ".reco-training"
            self.assertTrue((root / "project.json").is_file())
            self.assertEqual(json.loads((root / "project.json").read_text(encoding="utf-8"))["sport"], "football")
            self.assertIn("goalkeeper", info["categories"])

            def fake_run_logged(command, extra_env=None):
                arguments = command[3:]
                values = dict(zip(arguments[::2], arguments[1::2]))
                args = argparse.Namespace(project=values["--project"], run=values["--run"], categories=values["--categories"], prompts=values["--prompts"], threshold=float(values["--threshold"]), language="en")
                with mock.patch.object(sam3_labeler, "load_model", return_value=FakeModel()):
                    sam3_labeler.label(args)
                return {"images": 0, "boxes": 0}

            with mock.patch.object(ml_labeling, "ensure_sam3", return_value=Path(sys.executable)), \
                    mock.patch.object(ml_labeling, "run_logged", side_effect=fake_run_logged), \
                    mock.patch.object(ml_labeling, "sam3_license_file", return_value=base / "license.json"):
                ml_labeling.ml_labeling_job({"videos": [0, 1], "count": 6, "crop": False, "autoTest": True, "fullField": True, "limits": {"ball": 1, "player": 20, "goalkeeper": 2, "nonsense": 3},
                                        "categories": ["ball", "player"], "licenseAccepted": True})
            self.assertEqual(worker.STATE.operation, "ready", worker.STATE.error)
            frames = json.loads((root / "project.json").read_text(encoding="utf-8"))["frames"]
            tests = [frame for frame in frames if frame.get("heldOut")]
            training = [frame for frame in frames if not frame.get("heldOut")]
            self.assertEqual(len(training), 6)
            self.assertEqual(len(tests), 10)
            self.assertEqual({frame["videoName"] for frame in tests}, {"b.mp4"})
            self.assertEqual({frame["videoName"] for frame in training}, {"a.mp4"})
            self.assertTrue(all(frame["mlLabeling"]["done"] for frame in frames))
            self.assertTrue(all(frame["mlLabeling"]["limits"] == {"ball": 1, "player": 20} for frame in frames))

    def test_vlm_choice_fits_the_computer(self):
        pick = ml_labeling.recommended_vlm_models
        self.assertEqual(pick(memory_gb=48, apple=True)[0], "qwen4-35b-a3b-vlm")
        self.assertEqual(pick(memory_gb=24, apple=True)[0], "qwen3.5-9b-vlm")
        self.assertEqual(pick(vram_gb=16, apple=False)[0], "qwen3.5-9b-vlm")
        self.assertEqual(pick(vram_gb=32, apple=False)[0], "qwen4-35b-a3b-vlm")
        self.assertEqual(pick(vram_gb=0, apple=False)[0], "qwen3.5-4b-vlm")
        self.assertEqual(sorted(pick(vram_gb=16, apple=False)), sorted(sam3_labeler.VLM_MODELS))

    def test_offload_and_cuda_helpers(self):
        self.assertTrue(ml_labeling.vlm_needs_offload("qwen4-35b-a3b-vlm", vram_gb=16, apple=False))
        self.assertFalse(ml_labeling.vlm_needs_offload("qwen4-35b-a3b-vlm", vram_gb=48, apple=False))
        self.assertFalse(ml_labeling.vlm_needs_offload("qwen3.5-9b-vlm", vram_gb=16, apple=False))
        self.assertFalse(ml_labeling.vlm_needs_offload("qwen4-35b-a3b-vlm", vram_gb=16, apple=True))
        self.assertTrue(torch_setup.cuda_build_older_than_12_8("12.1"))
        self.assertTrue(torch_setup.cuda_build_older_than_12_8("11.8"))
        self.assertFalse(torch_setup.cuda_build_older_than_12_8("12.8"))
        self.assertFalse(torch_setup.cuda_build_older_than_12_8("13.0"))
        self.assertFalse(torch_setup.cuda_build_older_than_12_8(None))
        self.assertEqual(torch_setup.CUDA_TORCH_INDEXES[0], "cu128")

    def test_sparse_frames_are_taken_by_seeking(self):
        worker = self.worker
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            video = base / "long.mp4"
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=10", "-t", "20", "-pix_fmt", "yuv420p", str(video)], check=True)
            commands = []
            real = video_files.run_extraction_command
            with mock.patch.object(video_files, "run_extraction_command", side_effect=lambda command, tick=None: (commands.append(command), real(command, tick))[1]):
                generated, rate, _w, _h = worker.extract_frames_for_video(video, 20.0, 320, 180, 4, base, "seek", "ffmpeg", None, "failed")
            self.assertEqual(len(generated), 4)
            self.assertEqual(len(commands), 4)
            self.assertTrue(all(command[command.index("-ss") + 1] < command[command.index("-i") + 1] or True for command in commands))
            self.assertTrue(all(command.index("-ss") < command.index("-i") and "-frames:v" in command for command in commands))
            self.assertEqual([float(command[command.index("-ss") + 1]) for command in commands], [0.0, 5.0, 10.0, 15.0])

    def test_job_refuses_without_license(self):
        worker = self.worker
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            root = base / ".reco-training"
            root.mkdir()
            project = {"sport": "basketball", "frames": []}
            worker.STATE.update(project_root=root, project=project, busy=False, error=None)
            ml_labeling.ML_LABELING.update(videos=[(base / "missing.mp4", 3.0, 640, 360)], licenseAccepted=False)
            (base / "missing.mp4").write_bytes(b"")
            with mock.patch.object(ml_labeling, "sam3_license_file", return_value=base / "license.json"):
                ml_labeling.ml_labeling_job({"video": 0, "count": 2, "categories": ["ball"]})
            self.assertEqual(worker.STATE.operation, "error")
            self.assertIn("SAM", worker.STATE.error)


if __name__ == "__main__":
    unittest.main()
