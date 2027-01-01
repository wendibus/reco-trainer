import os as _os
import tempfile as _tempfile
import argparse
import contextlib
import importlib.util
import io
import json
import shutil
import subprocess
import tempfile
import unittest
import unittest.mock
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).parents[1]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    # Never touch the real per-computer ML environment from a test.
    _os.environ.setdefault("RECO_ML_ENV", str(Path(_tempfile.mkdtemp(prefix="reco-ml-env-")) / "ml-env"))
    spec.loader.exec_module(module)
    return module


ml_worker = load_module("label_import_ml_worker", ROOT / "ml_worker.py")


def run_import(project: Path, source: Path, **overrides) -> dict:
    values = dict(project=str(project), source=str(source), format="auto", class_map="",
                  candidates=False, overwrite=False, language="en")
    values.update(overrides)
    output = io.StringIO()
    with contextlib.redirect_stdout(output):
        ml_worker.import_labels(argparse.Namespace(**values))
    return json.loads(output.getvalue().strip().splitlines()[-1])


class LabelImportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.project = self.root / "project"
        self.project.mkdir()
        ml_worker.atomic_json(self.project / "project.json", {"sport": "football", "frames": []})
        self.original_emit = ml_worker.emit
        ml_worker.emit = lambda message: None

    def tearDown(self):
        ml_worker.emit = self.original_emit
        self.temporary.cleanup()

    def frames(self) -> list[dict]:
        return ml_worker.load_json(self.project / "project.json")["frames"]

    def yolo_dataset(self, names_yaml: str = "names:\n  0: person\n  1: ball\n  2: referee\n  3: ghost\n") -> Path:
        source = self.root / "dataset"
        (source / "images" / "train").mkdir(parents=True)
        (source / "labels" / "train").mkdir(parents=True)
        (source / "data.yaml").write_text("path: .\ntrain: images/train\n" + names_yaml, encoding="utf-8")
        Image.new("RGB", (200, 100), (10, 90, 10)).save(source / "images" / "train" / "a.jpg")
        Image.new("RGB", (100, 100), (90, 10, 10)).save(source / "images" / "train" / "b.png")
        (source / "labels" / "train" / "a.txt").write_text(
            "0 0.5 0.5 0.5 0.5\n"            # player: x 50..150, y 25..75
            "1 0.1 0.2 0.1 0.2 0.8\n"       # ball with confidence column
            "3 0.5 0.5 0.1 0.1\n"           # unknown class "ghost"
            "2 0.2 0.2 0.1 0.1 0.9 0.3\n"   # 6 numbers = polygon? (cls + 6 values) -> polygon bbox
            "bad line\n", encoding="utf-8")
        (source / "labels" / "train" / "b.txt").write_text("", encoding="utf-8")  # background image
        Image.new("RGB", (50, 50)).save(source / "images" / "train" / "unlabelled.jpg")  # no label file
        return source

    def test_imports_yolo_dataset_with_pixel_boxes_and_reports_what_was_skipped(self):
        summary = run_import(self.project, self.yolo_dataset())

        self.assertEqual(summary["format"], "yolo")
        self.assertEqual(summary["imported"], 2)
        self.assertEqual(summary["imagesWithoutLabels"], 1)
        self.assertEqual(summary["invalidLines"], 1)
        self.assertEqual(summary["skippedClasses"], {"ghost": 1})
        frames = {Path(frame["relativePath"]).name.split("-", 1)[1]: frame for frame in self.frames()}
        frame = frames["a.jpg"]
        self.assertEqual((frame["width"], frame["height"]), (200, 100))
        self.assertEqual(frame["reviewStatus"], "reviewed")
        self.assertTrue(frame["videoID"].startswith("import-"))
        player = next(item for item in frame["annotations"] if item["category"] == "player")
        self.assertEqual((player["x"], player["y"], player["width"], player["height"]), (50.0, 25.0, 100.0, 50.0))
        self.assertEqual(player["source"], "manual")
        ball = next(item for item in frame["annotations"] if item["category"] == "ball")
        self.assertAlmostEqual(ball["x"], 10.0)
        self.assertAlmostEqual(ball["y"], 10.0)
        self.assertEqual(frames["b.png"]["annotations"], [])
        self.assertTrue((self.project / frame["relativePath"]).is_file())

    def classes(self, source: Path, sport: str = "football") -> dict:
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            ml_worker.import_classes(argparse.Namespace(source=str(source), sport=sport, language="en"))
        return json.loads(output.getvalue())

    def test_classes_of_a_dataset_come_with_count_and_suggestion(self):
        found = self.classes(self.yolo_dataset())["classes"]
        self.assertEqual({item["name"]: (item["count"], item["suggested"]) for item in found},
                         {"person": (1, "player"), "ball": (1, "ball"), "referee": (1, "referee"), "ghost": (1, None)})

    def test_classes_of_a_coco_dataset_are_the_names_the_import_meets(self):
        source = self.root / "coco"
        source.mkdir()
        Image.new("RGB", (100, 100)).save(source / "a.jpg")
        (source / "labels.json").write_text(json.dumps({
            "images": [{"id": 1, "file_name": "a.jpg"}], "categories": [{"id": 0, "name": "all"}, {"id": 4, "name": "Basketball"}],
            "annotations": [{"image_id": 1, "category_id": 4, "bbox": [10, 10, 20, 20]}, {"image_id": 1, "category_id": 9, "bbox": [50, 50, 20, 20]}],
        }), encoding="utf-8")
        found = self.classes(source, "basketball")["classes"]
        self.assertEqual([(item["name"], item["suggested"]) for item in found], [("Basketball", "ball"), ("class 9", None)])
        run_import(self.project, source, class_choice=json.dumps({"Basketball": "", "class 9": "goal"}))
        self.assertEqual([box["category"] for box in self.frames()[0]["annotations"]], ["goal"])

    def test_the_users_choice_wins_over_the_suggestion_and_can_leave_classes_out(self):
        summary = run_import(self.project, self.yolo_dataset(), class_choice=json.dumps({"ghost": "goalkeeper", "person": ""}))
        boxes = [box["category"] for frame in self.frames() for box in frame["annotations"]]
        self.assertEqual(sorted(boxes), ["ball", "goalkeeper", "referee"])
        self.assertEqual(summary["skippedClasses"], {"person": 1})

    def test_labels_without_names_can_be_imported_with_a_choice(self):
        source = self.yolo_dataset()
        (source / "data.yaml").unlink()
        self.assertIn(("class 0", None), [(item["name"], item["suggested"]) for item in self.classes(source)["classes"]])
        run_import(self.project, source, class_choice=json.dumps({"class 0": "player"}))
        self.assertEqual([box["category"] for frame in self.frames() for box in frame["annotations"]], ["player"])

    def test_polygon_lines_become_their_bounding_box(self):
        source = self.root / "poly"
        (source / "images").mkdir(parents=True)
        (source / "labels").mkdir()
        (source / "data.yaml").write_text("names: [player, ball]\n", encoding="utf-8")
        Image.new("RGB", (100, 100)).save(source / "images" / "p.jpg")
        (source / "labels" / "p.txt").write_text("0 0.1 0.2 0.5 0.2 0.3 0.8\n", encoding="utf-8")

        run_import(self.project, source)

        box = self.frames()[0]["annotations"][0]
        self.assertEqual(box["category"], "player")
        self.assertAlmostEqual(box["x"], 10.0)
        self.assertAlmostEqual(box["y"], 20.0)
        self.assertAlmostEqual(box["width"], 40.0)
        self.assertAlmostEqual(box["height"], 60.0)

    def test_reimporting_the_same_images_is_skipped(self):
        source = self.yolo_dataset()
        run_import(self.project, source)
        again = run_import(self.project, source)
        self.assertEqual(again["imported"], 0)
        self.assertEqual(again["duplicates"], 2)
        self.assertEqual(len(self.frames()), 2)

    def test_class_map_is_needed_without_class_names_and_is_used_when_given(self):
        source = self.root / "bare"
        (source / "images").mkdir(parents=True)
        (source / "labels").mkdir()
        Image.new("RGB", (100, 100)).save(source / "images" / "x.jpg")
        (source / "labels" / "x.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")

        with self.assertRaises(SystemExit):
            run_import(self.project, source)
        summary = run_import(self.project, source, class_map="0=person")
        self.assertEqual(summary["annotations"], 1)
        self.assertEqual(self.frames()[0]["annotations"][0]["category"], "player")

    def test_candidates_option_imports_unreviewed_auto_suggestions(self):
        run_import(self.project, self.yolo_dataset(), candidates=True)
        frame = next(item for item in self.frames() if item["relativePath"].endswith("a.jpg"))
        self.assertEqual(frame["reviewStatus"], "candidate")
        self.assertTrue(all(item["source"] == "auto" for item in frame["annotations"]))

    def test_labels_are_attached_to_an_existing_frame_with_the_same_file_name(self):
        (self.project / "frames").mkdir()
        Image.new("RGB", (200, 100)).save(self.project / "frames" / "a.jpg")
        ml_worker.atomic_json(self.project / "project.json", {"sport": "football", "frames": [
            {"id": "f1", "relativePath": "frames/a.jpg", "videoID": "v1", "videoName": "v", "timestamp": 0, "width": 200, "height": 100, "annotations": []},
        ]})

        summary = run_import(self.project, self.yolo_dataset())

        self.assertEqual(summary["matched"], 1)
        self.assertEqual(summary["imported"], 1)  # only b.png is new
        existing = next(frame for frame in self.frames() if frame["id"] == "f1")
        self.assertTrue(existing["annotations"])
        self.assertEqual(existing["reviewStatus"], "reviewed")

    def test_imports_coco_with_class_name_aliases(self):
        source = self.root / "coco"
        source.mkdir()
        Image.new("RGB", (200, 100)).save(source / "c.jpg")
        (source / "_annotations.coco.json").write_text(json.dumps({
            "images": [{"id": 1, "file_name": "c.jpg", "width": 200, "height": 100}],
            "categories": [{"id": 0, "name": "objects"}, {"id": 1, "name": "Sports Ball"}, {"id": 2, "name": "Goalkeeper"}],
            "annotations": [
                {"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40]},
                {"id": 2, "image_id": 1, "category_id": 2, "bbox": [100, 10, 50, 80]},
                {"id": 3, "image_id": 1, "category_id": 0, "bbox": [0, 0, 5, 5]},
            ],
        }), encoding="utf-8")

        summary = run_import(self.project, source)

        self.assertEqual(summary["format"], "coco")
        self.assertEqual(summary["annotations"], 2)
        self.assertEqual(summary["skippedClasses"], {"objects": 1})
        by_category = {item["category"]: item for item in self.frames()[0]["annotations"]}
        self.assertEqual((by_category["ball"]["x"], by_category["ball"]["width"]), (10.0, 30.0))
        self.assertIn("goalkeeper", by_category)

    def reco_dataset(self, description: str = "Local Reco Trainer dataset: football") -> Path:
        source = self.root / "reco"
        colors = {"train": (10, 10, 10), "valid": (20, 20, 20), "test": (30, 30, 30)}
        for split, color in colors.items():
            (source / split).mkdir(parents=True)
            Image.new("RGB", (200, 100), color).save(source / split / f"{split}.jpg")
            (source / split / "_annotations.coco.json").write_text(json.dumps({
                "info": {"description": description},
                "images": [{"id": 1, "file_name": f"{split}.jpg", "width": 200, "height": 100}],
                "categories": [{"id": 1, "name": "ball"}],
                "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 20, 30, 40]}],
            }), encoding="utf-8")
        return source

    def test_a_reco_trainer_dataset_keeps_its_train_valid_test_roles(self):
        summary = run_import(self.project, self.reco_dataset())
        self.assertEqual(summary["roles"], {"train": 1, "valid": 1, "test": 1})
        roles = {Path(frame["relativePath"]).name.split("-", 1)[1]: frame.get("split") for frame in self.frames()}
        self.assertEqual(roles, {"train.jpg": "train", "valid.jpg": "valid", "test.jpg": "test"})
        splits, _ = ml_worker.split_frames(self.frames(), "en")
        self.assertEqual({name: len(items) for name, items in splits.items()}, {"train": 1, "valid": 1, "test": 1})

    def test_other_datasets_still_import_as_training_images(self):
        run_import(self.project, self.reco_dataset("Roboflow export"))
        self.assertFalse(any("split" in frame for frame in self.frames()))

    def test_importing_again_sets_the_roles_of_images_imported_before(self):
        source = self.reco_dataset()
        document = ml_worker.load_json(self.project / "project.json")
        run_import(self.project, source)
        frames = self.frames()
        for frame in frames:
            frame.pop("split")
        ml_worker.atomic_json(self.project / "project.json", {**document, "frames": frames})
        summary = run_import(self.project, source)
        self.assertEqual(summary["rolesSet"], 3)
        self.assertEqual(sorted(frame["split"] for frame in self.frames()), ["test", "train", "valid"])

    def test_boxes_are_clamped_to_the_image(self):
        source = self.root / "clamp"
        (source / "images").mkdir(parents=True)
        (source / "labels").mkdir()
        (source / "data.yaml").write_text("names: [player]\n", encoding="utf-8")
        Image.new("RGB", (100, 100)).save(source / "images" / "e.jpg")
        (source / "labels" / "e.txt").write_text("0 0.95 0.5 0.3 0.2\n", encoding="utf-8")
        run_import(self.project, source)
        box = self.frames()[0]["annotations"][0]
        self.assertAlmostEqual(box["x"] + box["width"], 100.0)

    def test_image_size_reads_png_and_jpeg_headers(self):
        png, jpg = self.root / "a.png", self.root / "a.jpg"
        Image.new("RGB", (321, 123)).save(png)
        Image.new("RGB", (640, 480)).save(jpg, quality=85)
        self.assertEqual(ml_worker.image_size(png), (321, 123))
        self.assertEqual(ml_worker.image_size(jpg), (640, 480))
        self.assertIsNone(ml_worker.image_size(self.root / "missing.jpg"))


if __name__ == "__main__":
    unittest.main()


class WorkingFolderImportTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        self.project = self.folder / ".reco-training"
        self.project.mkdir()
        (self.project / "project.json").write_text(json.dumps({"sport": "football", "frames": []}), encoding="utf-8")

    def image(self, path: Path, shade: int) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (100, 50), (shade, shade, shade)).save(path)

    def frames(self) -> list[dict]:
        return json.loads((self.project / "project.json").read_text(encoding="utf-8"))["frames"]

    def test_images_without_labels_become_frames_to_label(self):
        self.image(self.folder / "a.jpg", 10)
        self.image(self.folder / "sub" / "b.png", 20)
        summary = run_import(self.project, self.folder, include_unlabelled=True)
        self.assertEqual((summary["imported"], summary["unlabelled"]), (2, 2))
        frames = self.frames()
        self.assertTrue(all(frame["annotations"] == [] and "reviewStatus" not in frame for frame in frames))
        self.assertTrue(all((self.project / frame["relativePath"]).is_file() for frame in frames))

    def test_a_dataset_keeps_its_labels_next_to_plain_images(self):
        self.image(self.folder / "images" / "labelled.jpg", 10)
        self.image(self.folder / "images" / "plain.jpg", 20)
        (self.folder / "labels").mkdir()
        (self.folder / "labels" / "labelled.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        (self.folder / "data.yaml").write_text("names:\n  0: Ball\n", encoding="utf-8")
        summary = run_import(self.project, self.folder, include_unlabelled=True)
        self.assertEqual((summary["imported"], summary["unlabelled"], summary["annotations"]), (2, 1, 1))
        self.assertEqual(sorted(frame.get("reviewStatus", "none") for frame in self.frames()), ["none", "reviewed"])

    def test_labels_without_class_names_do_not_stop_the_images(self):
        self.image(self.folder / "images" / "a.jpg", 10)
        (self.folder / "labels").mkdir()
        (self.folder / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
        summary = run_import(self.project, self.folder, include_unlabelled=True)
        self.assertEqual(summary["imported"], 1)
        self.assertEqual(summary["skippedClasses"], {"class 0": 1})

    def test_the_project_and_hidden_folders_are_not_read_as_images(self):
        self.image(self.folder / "a.jpg", 10)
        self.image(self.project / "frames" / "old.jpg", 30)
        self.image(self.folder / ".thumbnails" / "t.jpg", 40)
        self.assertEqual(run_import(self.project, self.folder, include_unlabelled=True)["imported"], 1)
        self.assertEqual(run_import(self.project, self.folder, include_unlabelled=True)["duplicates"], 1)


class ImportedFramesSplitTests(unittest.TestCase):
    @staticmethod
    def frames(video_id: str, count: int) -> list[dict]:
        return [{"id": f"{video_id}-{index}", "videoID": video_id, "timestamp": float(index)} for index in range(count)]

    def test_import_only_split_is_mixed_not_by_file_order_and_says_it_is_not_independent(self):
        frames = self.frames("import-a", 1000)
        splits, warning = ml_worker.split_frames(frames, "en")
        self.assertEqual([len(splits[name]) for name in ("train", "valid", "test")], [700, 200, 100])
        self.assertTrue(any(frame["timestamp"] >= 900 for frame in splits["train"]))
        self.assertTrue(any(frame["timestamp"] < 700 for frame in splits["test"]))
        self.assertIn("not independent", warning)
        self.assertEqual(ml_worker.split_frames(list(reversed(frames)), "en")[0]["test"], splits["test"])

    def test_very_small_import_still_has_training_and_validation_images(self):
        splits, _ = ml_worker.split_frames(self.frames("import-a", 2), "en")
        self.assertEqual(len(splits["train"]), 1)
        self.assertEqual(len(splits["valid"]), 1)

    def test_next_to_three_videos_imports_only_train_and_the_split_stays_independent(self):
        imported = self.frames("import-a", 50)
        videos = self.frames("a", 5) + self.frames("b", 5) + self.frames("c", 5)
        splits, warning = ml_worker.split_frames(imported + videos, "en")
        self.assertIsNone(warning)
        self.assertEqual(sum(ml_worker.is_imported_frame(frame) for frame in splits["train"]), 50)
        for name in ("valid", "test"):
            self.assertEqual(len(splits[name]), 5)
            self.assertFalse(any(ml_worker.is_imported_frame(frame) for frame in splits[name]))

    def test_next_to_one_video_only_that_video_is_evaluated(self):
        splits, warning = ml_worker.split_frames(self.frames("import-a", 50) + self.frames("a", 10), "en")
        self.assertIn("Only one video", warning)
        self.assertEqual(sum(ml_worker.is_imported_frame(frame) for frame in splits["train"]), 50)
        self.assertFalse(any(ml_worker.is_imported_frame(frame) for frame in splits["valid"] + splits["test"]))


class CarryOverImportedFramesTests(unittest.TestCase):
    def test_imported_frames_survive_preparing_videos_again(self):
        local_worker = load_module("label_import_local_worker", ROOT / "local_worker.py")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "project"
            (root / "frames" / "imported").mkdir(parents=True)
            (root / "frames" / "imported" / "abc-a.jpg").write_bytes(b"x")
            (root / "frames" / "video-000001.jpg").write_bytes(b"y")
            project = {"frames": [
                {"id": "i1", "relativePath": "frames/imported/abc-a.jpg", "videoID": "import-1234",
                 "annotations": [{"category": "player"}, {"category": "hoop"}]},
                {"id": "v1", "relativePath": "frames/video-000001.jpg", "videoID": "v", "annotations": []},
                {"id": "evil", "relativePath": "../outside.jpg", "videoID": "import-1234", "annotations": []},
            ]}
            new_frames = Path(temporary) / "frames.next"
            new_frames.mkdir()

            kept = local_worker.carry_over_frames(root, project, new_frames, "football", {"v"})

            self.assertEqual([frame["id"] for frame in kept], ["i1"])
            self.assertEqual([item["category"] for item in kept[0]["annotations"]], ["player"])
            self.assertTrue((new_frames / "imported" / "abc-a.jpg").is_file())


class RefreshKeepsFramesOfMissingVideosTests(unittest.TestCase):
    """A tester moved the videos to an external drive and refreshed: the labelled images of the
    videos no longer in the folder must stay, and videos prepared before are not extracted again."""

    def test_frames_of_a_missing_video_and_of_extend_dataset_are_kept(self):
        local_worker = load_module("label_import_local_worker_keep", ROOT / "local_worker.py")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "project"
            (root / "frames").mkdir(parents=True)
            for name in ("gone-000001.jpg", "al-x-000001.jpg", "here-000001.jpg"):
                (root / "frames" / name).write_bytes(b"x")
            project = {"framesPerVideo": 100, "frames": [
                {"id": "g1", "relativePath": "frames/gone-000001.jpg", "videoID": "gone", "annotations": [{"category": "ball"}]},
                {"id": "a1", "relativePath": "frames/al-x-000001.jpg", "videoID": "other", "reviewStatus": "candidate", "annotations": []},
                {"id": "h1", "relativePath": "frames/here-000001.jpg", "videoID": "here", "annotations": []},
            ]}
            new_frames = Path(temporary) / "frames.next"
            new_frames.mkdir()
            kept = local_worker.carry_over_frames(root, project, new_frames, "basketball", {"here"})
            self.assertEqual(sorted(frame["id"] for frame in kept), ["a1", "g1"])
            self.assertEqual(kept[[frame["id"] for frame in kept].index("g1")]["annotations"], [{"category": "ball"}])
            self.assertTrue((new_frames / "gone-000001.jpg").is_file())

    def test_worked_on_images_of_a_video_extracted_again_are_kept(self):
        local_worker = load_module("label_import_local_worker_again", ROOT / "local_worker.py")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "project"
            (root / "frames").mkdir(parents=True)
            extra = {"boxes": {"annotations": [{"category": "ball"}]}, "empty": {"emptyConfirmed": True}, "test": {"heldOut": True}, "queue": {"reviewStatus": "candidate"}, "untouched": {}}
            for name in extra:
                (root / "frames" / f"{name}.jpg").write_bytes(b"x")
            project = {"frames": [{"id": name, "relativePath": f"frames/{name}.jpg", "videoID": "here", "annotations": [], **fields} for name, fields in extra.items()]}
            new_frames = Path(temporary) / "frames.next"
            new_frames.mkdir()
            kept = local_worker.carry_over_frames(root, project, new_frames, "basketball", {"here"}, {"queue"})
            self.assertEqual([frame["id"] for frame in kept], ["boxes", "empty", "test"])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg is not installed")
    def test_another_number_of_images_moves_no_box_and_keeps_the_field(self):
        local_worker = load_module("label_import_local_worker_count", ROOT / "local_worker.py")
        before = {name: getattr(local_worker.STATE, name) for name in ("selected_folder", "project_root", "project", "operation", "busy", "error", "message", "progress")}
        try:
            with tempfile.TemporaryDirectory() as temporary:
                folder, root = Path(temporary), Path(temporary) / ".reco-training"
                subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=10:duration=20", "-pix_fmt", "yuv420p", str(folder / "a.mp4")], check=True)
                local_worker.STATE.update(selected_folder=folder, project_root=root, project=None, error=None)
                local_worker.extract_project("basketball", 10)
                project = ml_worker.load_json(root / "project.json")
                labelled = project["frames"][5]
                labelled["annotations"] = [{"id": "box", "category": "ball", "x": 1, "y": 1, "width": 9, "height": 9}]
                picture = (root / labelled["relativePath"]).read_bytes()
                project.update(fieldGeometries={"a.mp4": {"corners": [[0, 0], [1, 0], [1, 1]]}}, videoRoles={labelled["videoID"]: "train"})
                ml_worker.atomic_json(root / "project.json", project)
                for count in (20, 10, 10):
                    local_worker.extract_project("basketball", count)
                    self.assertIsNone(local_worker.STATE.error)
                    after = ml_worker.load_json(root / "project.json")
                    [kept] = [frame for frame in after["frames"] if frame["annotations"]]
                    self.assertEqual((kept["timestamp"], (root / kept["relativePath"]).read_bytes()), (labelled["timestamp"], picture))
                    self.assertEqual(len(after["frames"]), count)
                    self.assertEqual(len({frame["id"] for frame in after["frames"]}), count)
                    self.assertTrue(all((root / frame["relativePath"]).is_file() for frame in after["frames"]))
                    self.assertEqual((after["fieldGeometries"], after["videoRoles"]), (project["fieldGeometries"], project["videoRoles"]))
        finally:
            local_worker.STATE.update(**before)

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg is not installed")
    def test_added_videos_bring_images_to_label_and_only_once(self):
        local_worker = load_module("label_import_local_worker_add", ROOT / "local_worker.py")
        import ml_labeling
        before = {name: getattr(local_worker.STATE, name) for name in ("selected_folder", "project_root", "project", "operation", "busy", "error", "message", "progress")}
        try:
            with tempfile.TemporaryDirectory() as temporary:
                root, videos = Path(temporary) / "project", Path(temporary) / "new"
                (root / "frames").mkdir(parents=True)
                videos.mkdir()
                for name in ("a", "b"):
                    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=320x180:rate=10:duration=6", "-pix_fmt", "yuv420p", str(videos / f"{name}.mp4")], check=True)
                project = {"sport": "basketball", "frames": [{"id": "old", "relativePath": "frames/old.jpg", "videoID": "old", "annotations": [{"category": "ball"}]}]}
                ml_worker.atomic_json(root / "project.json", project)
                local_worker.STATE.update(selected_folder=Path(temporary), project_root=root, project=project, error=None)
                with unittest.mock.patch.dict(_os.environ, {"RECO_ML_LABELING_FOLDER": str(videos)}):
                    info = local_worker.ml_labeling_select({})
                self.assertEqual([video["known"] for video in info["videos"]], [False, False])
                with unittest.mock.patch.object(ml_labeling, "raise_if_cancelled", side_effect=[None, ml_labeling.OperationCancelled()]):
                    ml_labeling.add_videos_job({"videos": [0, 1], "framesPerVideo": 5})
                self.assertEqual((local_worker.STATE.operation, list((root / "frames").iterdir())), ("cancelled", []))
                for indices in ([0], [0, 1], [1]):
                    ml_labeling.add_videos_job({"videos": indices, "framesPerVideo": 5})
                self.assertEqual(local_worker.STATE.operation, "error")  # nothing new the third time
                frames = ml_worker.load_json(root / "project.json")["frames"]
                self.assertEqual([frame["videoName"] for frame in frames[1:]], ["a.mp4"] * 5 + ["b.mp4"] * 5)
                self.assertEqual(frames[0], project["frames"][0])
                # Near the middle of each share: second 0 is often black or a title.
                self.assertEqual([round(frame["timestamp"], 1) for frame in frames[1:6]], [0.5, 1.7, 2.9, 4.1, 5.3])
                self.assertTrue(all((root / frame["relativePath"]).is_file() and not frame["annotations"] and "reviewStatus" not in frame for frame in frames[1:]))
                self.assertEqual([video["known"] for video in ml_labeling.ml_labeling_info()["videos"]], [True, True])
        finally:
            ml_labeling.ML_LABELING.update(folder=None, videos=[])
            local_worker.STATE.update(**before)

    def test_a_second_copy_of_a_recording_is_recognised(self):
        import ml_labeling
        for first, second, same in (("Game.mov", "game.mp4", True), ("Game.converted.mp4", "Game.mov", True), ("Game 1.mp4", "Game 10.mp4", False), ("Game.mp4", "Gameday.mp4", False)):
            self.assertIs(ml_labeling.same_recording(first, second), same)
        try:
            ml_labeling.ML_LABELING["videos"] = [(Path("/x/a.mp4"), 60, 1, 1), (Path("/x/b.mp4"), 60, 1, 1), (Path("/x/b.converted.mp4"), 60.5, 1, 1), (Path("/y/b.mov"), 900, 1, 1)]
            listed = ml_labeling.video_list({"frames": [{"videoID": "elsewhere", "videoName": "a.mov"}]})
            self.assertEqual([video["twin"] for video in listed], ["a.mov", None, "b.mp4", None])
            self.assertFalse(any(video["known"] for video in listed))
        finally:
            ml_labeling.ML_LABELING["videos"] = []

    def test_the_dialog_names_the_active_model(self):
        import ml_labeling
        library = {"activePackageID": "p2", "packages": [{"packageID": "p1", "displayName": "Old"}, {"packageID": "p2", "displayName": "Round 13", "modelSize": "small"}]}
        with unittest.mock.patch.object(ml_labeling, "model_library_snapshot", return_value=library):
            self.assertEqual(ml_labeling.active_model_summary(Path("/x")), {"name": "Round 13", "size": "small"})
        with unittest.mock.patch.object(ml_labeling, "model_library_snapshot", return_value={"packages": []}):
            self.assertIsNone(ml_labeling.active_model_summary(Path("/x")))
        with unittest.mock.patch.object(ml_labeling, "model_library_snapshot", side_effect=OSError("broken")):
            self.assertIsNone(ml_labeling.active_model_summary(Path("/x")))

    def test_new_moments_go_into_the_widest_gaps_and_never_into_the_test_part(self):
        import ml_labeling
        self.assertEqual(ml_labeling.moments_between([0, 10, 80], 100, 2), [45.0, 62.5])
        moments = ml_labeling.moments_between([0, 50, 90, 95], 100, 20, closed=(85, 100))
        self.assertEqual(len(moments), 20)
        self.assertLess(max(moments), 85)
        self.assertEqual(ml_labeling.moments_between([0, 0.3, 0.6], 0.9, 5), [])

    @unittest.skipUnless(shutil.which("ffmpeg") and shutil.which("ffprobe"), "ffmpeg is not installed")
    def test_videos_from_anywhere_and_more_images_after_the_video_moved(self):
        local_worker = load_module("label_import_local_worker_more", ROOT / "local_worker.py")
        import ml_labeling
        before = {name: getattr(local_worker.STATE, name) for name in ("selected_folder", "project_root", "project", "operation", "busy", "error", "message", "progress")}
        try:
            with tempfile.TemporaryDirectory() as temporary:
                base = Path(temporary).resolve()
                working, root = base / "work", base / "work" / ".reco-training"
                working.mkdir()
                for name, size in (("one.mp4", "320x180"), ("other.mp4", "160x90")):
                    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"testsrc=size={size}:rate=10:duration=20", "-pix_fmt", "yuv420p", str(base / name)], check=True)
                shutil.copy(base / "other.mp4", working / "waiting.mp4")
                local_worker.STATE.update(selected_folder=working, project_root=root, project=None, error=None)
                self.assertEqual(local_worker.new_working_videos(), {"count": 1})
                with unittest.mock.patch.dict(_os.environ, {"RECO_VIDEO_FILES": str(base / "one.mp4")}):
                    info = local_worker.ml_labeling_select({"pick": "files", "sport": "handball"})
                self.assertEqual(([video["name"] for video in info["videos"]], local_worker.STATE.project["sport"]), (["one.mp4"], "handball"))
                self.assertEqual(local_worker.STATE.selected_folder, working)
                ml_labeling.add_videos_job({"videos": [0], "framesPerVideo": 4})
                project = ml_worker.load_json(root / "project.json")
                key = project["frames"][0]["videoID"]
                project["frames"][1]["annotations"] = [{"id": "box", "category": "ball"}]
                ml_worker.atomic_json(root / "project.json", project)
                local_worker.STATE.update(project=project)
                (base / "one.mp4").rename(base / "moved.mp4")
                self.assertEqual(local_worker.start_more_images({"videoID": key, "count": 3}), {"needsFile": True})
                with unittest.mock.patch.dict(_os.environ, {"RECO_VIDEO_FILES": str(base / "other.mp4")}), self.assertRaises(RuntimeError):
                    local_worker.start_more_images({"videoID": key, "count": 3, "locate": True})
                ml_labeling.check_same_video(project, key, base / "moved.mp4", root)
                with unittest.mock.patch.object(ml_labeling, "raise_if_cancelled", side_effect=[None, ml_labeling.OperationCancelled()]):
                    ml_labeling.more_images_job({"videoID": key, "count": 3, "video": str(base / "moved.mp4")})
                self.assertEqual(len(list((root / "frames").iterdir())), 4)
                ml_labeling.more_images_job({"videoID": key, "count": 3, "video": str(base / "moved.mp4")})
                self.assertIsNone(local_worker.STATE.error)
                after = ml_worker.load_json(root / "project.json")
                moments = [frame["timestamp"] for frame in after["frames"]]
                self.assertEqual((len(moments), moments), (7, sorted(moments)))
                self.assertEqual([frame for frame in after["frames"] if frame["id"] in {item["id"] for item in project["frames"]}], project["frames"])
                # Only a part of the video: new images all lie there.
                ml_labeling.more_images_job({"videoID": key, "count": 3, "video": str(base / "moved.mp4"), "part": {"from": 16}})
                added = {frame["timestamp"] for frame in ml_worker.load_json(root / "project.json")["frames"]} - set(moments)
                self.assertEqual((len(added), min(added) >= 16), (3, True))
                # A second video from elsewhere joins the list, and only its asked-for stretch is read.
                with unittest.mock.patch.dict(_os.environ, {"RECO_VIDEO_FILES": str(base / "moved.mp4")}):
                    local_worker.ml_labeling_select({"pick": "files"})
                with unittest.mock.patch.dict(_os.environ, {"RECO_VIDEO_FILES": str(working / "waiting.mp4")}):
                    info = local_worker.ml_labeling_select({"pick": "files", "append": True})
                self.assertEqual([(video["name"], video["folder"]) for video in info["videos"]], [("moved.mp4", base.name), ("waiting.mp4", "work")])
                ml_labeling.add_videos_job({"videos": [1], "framesPerVideo": 4, "part": {"from": 5, "to": 9}})
                stretch = [frame["timestamp"] for frame in ml_worker.load_json(root / "project.json")["frames"] if frame["videoName"] == "waiting.mp4"]
                self.assertEqual((len(stretch), min(stretch) >= 5, max(stretch) <= 9), (4, True, True))
                with self.assertRaises(RuntimeError):
                    ml_labeling.video_part({"from": 30}, 20.0, "short.mp4")
                self.assertTrue(all((root / frame["relativePath"]).is_file() for frame in after["frames"]))
                self.assertEqual(ml_labeling.find_video_source(after, key, working), base / "moved.mp4")
        finally:
            ml_labeling.ML_LABELING.update(folder=None, videos=[])
            local_worker.STATE.update(**before)

    def test_a_video_prepared_with_the_same_count_is_reused(self):
        local_worker = load_module("label_import_local_worker_reuse", ROOT / "local_worker.py")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "frames").mkdir()
            (root / "frames" / "v-000001.jpg").write_bytes(b"x")
            project = {"framesPerVideo": 100, "frames": [{"id": "1", "relativePath": "frames/v-000001.jpg", "videoID": "v", "annotations": []}]}
            self.assertEqual(len(local_worker.reusable_video_frames(root, project, "v", 100)), 1)
            self.assertIsNone(local_worker.reusable_video_frames(root, project, "v", 200))
            (root / "frames" / "v-000001.jpg").unlink()
            self.assertIsNone(local_worker.reusable_video_frames(root, project, "v", 100))


class SplitPreviewTests(unittest.TestCase):
    def test_preview_gives_each_training_image_its_role_and_warns_about_a_missing_test(self):
        import dataset_split
        frames = [{"id": f"a{i}", "videoID": "a", "timestamp": i, "annotations": [{"category": "ball"}]} for i in range(10)]
        frames += [{"id": "candidate", "videoID": "x", "timestamp": 0, "reviewStatus": "candidate", "annotations": [{"category": "ball"}]}]
        frames += [{"id": f"i{i}", "videoID": "import-1", "timestamp": i, "annotations": [{"category": "ball"}]} for i in range(20)]
        result = dataset_split.preview(frames, "en")
        self.assertNotIn("candidate", result["roles"])
        self.assertEqual(sum(result["counts"].values()), 30)
        self.assertEqual(result["roles"]["i0"], "train")
        self.assertTrue(result["warning"])
        self.assertTrue(any("validation" in problem for problem in result["problems"]))

    def test_three_videos_give_an_independent_test_without_problems(self):
        import dataset_split
        frames = [{"id": f"{video}{i}", "videoID": video, "timestamp": i, "annotations": [{"category": "ball"}]} for video in "abc" for i in range(40)]
        result = dataset_split.preview(frames, "en")
        self.assertEqual(sorted(result["counts"].values()), [40, 40, 40])
        self.assertEqual(result["problems"], [])

