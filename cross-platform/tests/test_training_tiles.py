import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image

sys.path.insert(0, str(Path(__file__).parents[1]))
import ml_worker  # noqa: E402
import sam3_labeler  # noqa: E402
import training_tiles  # noqa: E402


class TrainingTilesTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def dataset(self, width, height, boxes, split="train"):
        folder = self.root / split
        folder.mkdir()
        Image.new("RGB", (width, height), (200, 30, 30)).save(folder / "a.jpg")
        (folder / "_annotations.coco.json").write_text(json.dumps({
            "categories": [{"id": 1, "name": "ball"}, {"id": 2, "name": "player"}],
            "images": [{"id": 7, "file_name": "a.jpg", "width": width, "height": height}],
            "annotations": [{"id": index + 1, "image_id": 7, "category_id": category, "bbox": box, "area": box[2] * box[3], "iscrowd": 0} for index, (category, box) in enumerate(boxes)],
        }))
        return folder

    def test_a_ball_keeps_its_size_and_place(self):
        folder = self.dataset(3840, 1040, [(1, [3000, 500, 22, 23]), (2, [3100, 400, 40, 90])])
        before = (folder / "a.jpg").read_bytes()
        self.assertGreater(training_tiles.add_tiles(self.root)["train"], 0)
        document = json.loads((folder / "_annotations.coco.json").read_text())
        self.assertEqual((folder / "a.jpg").read_bytes(), before)
        self.assertEqual(document["images"][0]["file_name"], "a.jpg")
        self.assertEqual([item["bbox"] for item in document["annotations"][:2]], [[3000, 500, 22, 23], [3100, 400, 40, 90]])
        self.assertEqual(len({item["id"] for item in document["annotations"]}), len(document["annotations"]))
        windows = sam3_labeler.tiles(3840, 1040)
        names = {item["id"]: item for item in document["images"][1:]}
        balls = [item for item in document["annotations"][2:] if item["category_id"] == 1]
        self.assertEqual(len(balls), sum(window[0] <= 3000 and window[2] >= 3022 for window in windows))  # every tile with the ball
        for ball in balls:
            window = windows[int(Path(names[ball["image_id"]]["file_name"]).stem.rsplit("-", 1)[1])]
            self.assertEqual(ball["bbox"], [3000 - window[0], 500 - window[1], 22, 23])

    def test_the_rest_of_a_cut_object_is_painted_over(self):
        self.assertEqual(training_tiles.boxes_in((0, 0, 1008, 1040), [{"bbox": [1000, 100, 40, 100]}]), ([], [(1000, 100, 1008, 200)]))
        kept, rest = training_tiles.boxes_in((0, 0, 1008, 1040), [{"bbox": [980, 100, 40, 100]}])
        self.assertEqual(([box["bbox"] for box in kept], rest), ([[980, 100, 28, 100]], []))
        folder = self.dataset(3840, 1040, [(1, [500, 500, 20, 20]), (2, [1000, 100, 40, 100])])
        training_tiles.add_tiles(self.root)
        with Image.open(folder / "tile-a-0.jpg") as tile:
            self.assertLess(abs(tile.getpixel((1004, 150))[0] - 114), 12)
            self.assertGreater(tile.getpixel((700, 150))[0], 180)

    def test_small_pictures_stay_as_they_are(self):
        folder = self.dataset(1280, 720, [(1, [500, 500, 20, 20])])
        before = (folder / "_annotations.coco.json").read_bytes()
        self.assertEqual(training_tiles.add_tiles(self.root), {"train": 0})
        self.assertEqual((folder / "_annotations.coco.json").read_bytes(), before)

    def test_only_a_share_of_the_tiles_without_a_ball_is_used(self):
        share = sum(training_tiles.chosen(f"tile-{number}.jpg", training_tiles.OTHER_TILES) for number in range(1000)) / 1000
        self.assertAlmostEqual(share, training_tiles.OTHER_TILES, delta=0.05)


class ViewTests(unittest.TestCase):
    """Models are compared on what Reco would see: whole camera pictures, never a panorama."""

    def look(self, width, height, box):
        seen = []

        class Model:
            def predict(self, paths, threshold):
                results = []
                for path in paths:
                    with Image.open(path) as image:
                        seen.append(image.size)
                    results.append(mock.Mock(xyxy=[box], confidence=[0.9], class_id=[0], data={"class_name": ["ball"]}))
                return results

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            (root / "frames").mkdir()
            Image.new("RGB", (width, height)).save(root / "frames" / "a.jpg")
            predictions, _ = ml_worker.run_benchmark_pass(Model(), [{"id": "a", "relativePath": "frames/a.jpg"}], {"ball"}, "basketball", 0.1, 2, root, "x", "en")
        return seen, [item["box"] for item in predictions]

    def test_a_camera_picture_stays_whole(self):
        self.assertEqual(self.look(1920, 1080, [10, 20, 30, 40]), ([(1920, 1080)], [[10.0, 20.0, 30.0, 40.0]]))

    def test_a_panorama_is_taken_in_camera_shaped_parts(self):
        seen, boxes = self.look(3840, 1040, [100, 20, 130, 50])
        self.assertEqual(seen, [(1849, 1040)] * 3)
        self.assertEqual(sorted(box[0] for box in boxes), [100, 1096, 2091])
        self.assertEqual(len(self.look(3840, 1040, [0, 20, 30, 50])[1]), 1)  # cut off at an inner edge: the next part sees it whole


class PromotionTests(unittest.TestCase):
    """A model trained with tiles has scores from other test pictures than the one before."""

    def promote(self, new_tiled, old_tiled, measured):
        def manifest(name, tiled, score):
            return {"packageID": name, "displayName": name, "classes": ["ball"], "trainingSummary": {"tiled": tiled}, "testMetrics": {"test/mAP_50_95": score}}
        new, old = manifest("new", new_tiled, 0.3), manifest("old", old_tiled, 0.4)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "models").mkdir()
            (root / "models" / "active.json").write_text(json.dumps({"packageID": "old"}))
            with mock.patch.object(ml_worker, "library_manifests", return_value=[(root, old)]), mock.patch.object(ml_worker, "activate_library_model") as activate, \
                    mock.patch.object(ml_worker, "scores_on_own_images", return_value=measured) as measure, mock.patch.object(ml_worker, "emit"):
                ml_worker.promote_if_better(root, root / "manifest.json", new, "en")
            return activate.called, measure.called

    def test_different_ways_of_training_are_measured_on_the_same_images(self):
        self.assertEqual(self.promote(True, False, [0.8, 0.5]), (True, True))
        self.assertEqual(self.promote(True, False, [0.5, 0.8]), (False, True))
        self.assertEqual(self.promote(True, False, None), (False, True))  # not measurable: keep what works

    def test_the_same_way_uses_the_stored_scores(self):
        self.assertEqual(self.promote(True, True, [0.8, 0.5]), (False, False))


if __name__ == "__main__":
    unittest.main()
