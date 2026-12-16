import argparse
import contextlib
import importlib.util
import io
import json
import subprocess
import sys
import tempfile
import unittest
import unittest.mock
import zipfile
from pathlib import Path

ROOT = Path(__file__).parents[1]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ml_worker = load_module("onnx_test_ml_worker", ROOT / "ml_worker.py")

try:
    import numpy as np
    import onnx
    import onnxruntime  # noqa: F401
    from onnx import TensorProto, helper
    from PIL import Image
    HAS_ONNX = True
except ImportError:
    HAS_ONNX = False
try:
    from PIL import Image
    HAS_PIL = True
except ImportError:
    HAS_PIL = False


def write_constant_detector(path: Path, size: int, rows: list[list[float]]) -> None:
    """A tiny ONNX 'detector' whose NMS-style output (1 x N x 6) is constant."""
    value = helper.make_tensor("rows", TensorProto.FLOAT, [1, len(rows), 6], [v for row in rows for v in row])
    graph = helper.make_graph(
        [helper.make_node("Constant", [], ["detections"], value=value)],
        "constant-detector",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, size, size])],
        [helper.make_tensor_value_info("detections", TensorProto.FLOAT, [1, len(rows), 6])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    onnx.save(model, str(path))


def make_package(onnx_path: Path, output: Path, **overrides) -> None:
    command = [
        sys.executable, str(ROOT / "tools" / "make_onnx_package.py"), str(onnx_path),
        "--name", overrides.get("name", "soccer"), "--sport", overrides.get("sport", "football"),
        "--class-names", overrides.get("class_names", "player,ball,referee"),
        "--input-size", str(overrides.get("input_size", 64)), "-o", str(output),
    ]
    subprocess.run(command, check=True, capture_output=True)


class FakeRuntime:
    def __init__(self, providers):
        self.providers = providers
        self.preloaded = False

    def get_available_providers(self):
        return list(self.providers)

    def preload_dlls(self):
        self.preloaded = True


class DetectorProviderTests(unittest.TestCase):
    """Imported models labeled on the processor although the tester had an NVIDIA card."""

    def providers(self, available, device="cpu"):
        runtime = FakeRuntime(available)
        log = io.StringIO()
        with contextlib.redirect_stderr(log), unittest.mock.patch.object(ml_worker, "detect_device", return_value=device):
            chosen = ml_worker.detector_providers(runtime, "en")
        return chosen, log.getvalue()

    def test_uses_cuda_before_the_cpu(self):
        chosen, log = self.providers(["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"], "cuda")
        self.assertEqual(chosen, ["CUDAExecutionProvider", "CPUExecutionProvider"])
        self.assertEqual(log, "")

    def test_uses_directml(self):
        chosen, _ = self.providers(["DmlExecutionProvider", "CPUExecutionProvider"])
        self.assertEqual(chosen, ["DmlExecutionProvider", "CPUExecutionProvider"])

    def test_warns_when_the_nvidia_card_sits_idle(self):
        chosen, log = self.providers(["AzureExecutionProvider", "CPUExecutionProvider"], "cuda")
        self.assertEqual(chosen, ["CPUExecutionProvider"])
        self.assertIn("onnxruntime-gpu", log)
        self.assertIn("Set up ML", log)

    def test_no_warning_without_a_graphics_card(self):
        chosen, log = self.providers(["CPUExecutionProvider"])
        self.assertEqual(chosen, ["CPUExecutionProvider"])
        self.assertEqual(log, "")


class SizedDetector:
    """Looks at `input_size` pixels and finds nothing; counts the pictures it gets."""

    def __init__(self, input_size=None, resolution=None):
        if input_size is not None:
            self.input_size = input_size
        if resolution is not None:
            self.model = argparse.Namespace(resolution=resolution)
        self.sizes = []

    def predict(self, paths, threshold):
        from PIL import Image
        with Image.open(paths[0]) as picture:
            self.sizes.append(picture.size)
        return ml_worker.OnnxDetections([], [], [], [])


class DetectorTileTests(unittest.TestCase):
    """A 1920-pixel YOLO got 672 tiles blown up three times and found many false balls."""

    def test_tile_is_never_smaller_than_what_the_model_looks_at(self):
        self.assertEqual(ml_worker.detector_tile(SizedDetector(input_size=1920)), 1920)
        self.assertEqual(ml_worker.detector_tile(SizedDetector(resolution=704)), 704)

    def test_small_models_keep_the_measured_tile(self):
        self.assertEqual(ml_worker.detector_tile(SizedDetector(resolution=512)), 672)
        self.assertEqual(ml_worker.detector_tile(SizedDetector(input_size=640)), 672)
        self.assertEqual(ml_worker.detector_tile(SizedDetector()), 672)

    @unittest.skipUnless(HAS_PIL, "Pillow is not installed")
    def test_labeling_uses_the_tile_of_the_model(self):
        picture = Image.new("RGB", (3840, 2880))
        with tempfile.TemporaryDirectory() as folder:
            for model, largest, looks in ((SizedDetector(input_size=1920), (1920, 1920), 7), (SizedDetector(resolution=512), (672, 672), 49)):
                ml_worker.detect_in_tiles(model, picture, {"ball": "ball"}, {"ball": 0.35}, Path(folder))
                self.assertEqual(model.sizes[0], (3840, 2880))
                self.assertEqual(max(model.sizes[1:]), largest)
                self.assertEqual(len(model.sizes), looks)  # the whole picture and its tiles

    @unittest.skipUnless(HAS_PIL, "Pillow is not installed")
    def test_no_second_look_when_one_tile_is_the_whole_picture(self):
        model = SizedDetector(input_size=1920)
        with tempfile.TemporaryDirectory() as folder:
            ml_worker.detect_in_tiles(model, Image.new("RGB", (1600, 900)), {"ball": "ball"}, {"ball": 0.35}, Path(folder))
        self.assertEqual(model.sizes, [(1600, 900)])


@unittest.skipUnless(HAS_ONNX, "onnx / onnxruntime / Pillow are not installed")
class OnnxYoloModelTests(unittest.TestCase):
    def test_predict_maps_letterboxed_boxes_back_to_the_original_image(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            weights = root / "detector.onnx"
            # 64 px input; a 200x100 image is scaled by 0.32 to 64x32 and padded 16 px top/bottom.
            write_constant_detector(weights, 64, [
                [0, 16, 32, 32, 0.9, 0],    # -> (0, 0, 100, 50), class 0
                [10, 20, 20, 30, 0.1, 1],   # below threshold
                [0, 16, 64, 48, 0.8, 2],    # -> (0, 0, 200, 100), class 2
            ])
            image = root / "frame.png"
            Image.new("RGB", (200, 100), (30, 120, 30)).save(image)

            model = ml_worker.OnnxYoloModel(weights, ["player", "ball", "referee"], 64)
            [detections] = model.predict([str(image)], threshold=0.25)

            self.assertEqual(len(detections.xyxy), 2)
            np.testing.assert_allclose(detections.xyxy[0], [0, 0, 100, 50], atol=1.0)
            np.testing.assert_allclose(detections.xyxy[1], [0, 0, 200, 100], atol=1.0)
            self.assertEqual(list(detections.data["class_name"]), ["player", "referee"])
            self.assertTrue(all(0 <= value <= 200 for box in detections.xyxy for value in box[::2]))

            [kept] = ml_worker.OnnxYoloModel(weights, ["player", "ball", "-"], 64).predict([str(image)], threshold=0.25)
            self.assertEqual((list(kept.data["class_name"]), len(kept.xyxy), len(kept.confidence)), (["player"], 1, 1))

    def test_model_without_built_in_nms_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            weights = Path(temporary) / "raw.onnx"
            value = helper.make_tensor("raw", TensorProto.FLOAT, [1, 8, 10], [0.0] * 80)
            graph = helper.make_graph(
                [helper.make_node("Constant", [], ["out"], value=value)], "raw",
                [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 64, 64])],
                [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 8, 10])],
            )
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
            model.ir_version = 8
            onnx.save(model, str(weights))
            with self.assertRaises(SystemExit):
                ml_worker.OnnxYoloModel(weights, ["player"], 64, "en")


@unittest.skipUnless(HAS_ONNX, "onnx / onnxruntime / Pillow are not installed")
class OnnxPackageTests(unittest.TestCase):
    def _project(self, root: Path, sport: str = "football") -> None:
        (root / "frames").mkdir(parents=True)
        Image.new("RGB", (200, 100), (30, 120, 30)).save(root / "frames" / "one.png")
        ml_worker.atomic_json(root / "project.json", {
            "sport": sport,
            "frames": [{"id": "one", "relativePath": "frames/one.png", "width": 200, "height": 100, "annotations": []}],
        })

    def _install(self, root: Path, package: Path) -> dict:
        args = argparse.Namespace(project=str(root), file=str(package), language="en")
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            ml_worker.install_model_package(args)
        return json.loads(output.getvalue().strip().splitlines()[-1])

    def test_install_activates_an_onnx_package_for_any_model_size(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "project"
            weights = Path(temporary) / "detector.onnx"
            write_constant_detector(weights, 64, [[0, 16, 32, 32, 0.9, 0]])
            package = Path(temporary) / "soccer.recomodel"
            make_package(weights, package)
            self._project(root)

            result = self._install(root, package)

            self.assertEqual(result["active"]["packageID"], "soccer")
            self.assertEqual(result["active"]["format"], "onnx-yolo")
            self.assertTrue((root / "models" / "library" / "soccer" / "weights" / "soccer.onnx").is_file())
            for size in ("nano", "small"):
                self.assertEqual(ml_worker.active_model_classes(root, size), {"ball", "player", "referee"})
                self.assertTrue(ml_worker.is_onnx_manifest(ml_worker.active_model_manifest(root, size)))
                # An ONNX file is never mistaken for a trainable RF-DETR checkpoint.
                self.assertIsNone(ml_worker.newest_checkpoint(root, size))

    def test_package_with_onnx_weights_but_without_the_format_flag_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            weights = Path(temporary) / "detector.onnx"
            write_constant_detector(weights, 64, [[0, 16, 32, 32, 0.9, 0]])
            package = Path(temporary) / "soccer.recomodel"
            make_package(weights, package)
            tampered = Path(temporary) / "tampered.recomodel"
            with zipfile.ZipFile(package) as source, zipfile.ZipFile(tampered, "w") as target:
                for name in source.namelist():
                    data = source.read(name)
                    if name == "manifest.json":
                        manifest = json.loads(data)
                        del manifest["format"]
                        data = json.dumps(manifest).encode()
                    target.writestr(name, data)
            with self.assertRaises(SystemExit):
                ml_worker.validate_model_package_file(tampered, "en")

    def test_package_with_invalid_input_size_is_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            weights = Path(temporary) / "detector.onnx"
            write_constant_detector(weights, 64, [[0, 16, 32, 32, 0.9, 0]])
            package = Path(temporary) / "soccer.recomodel"
            make_package(weights, package)
            tampered = Path(temporary) / "tampered.recomodel"
            with zipfile.ZipFile(package) as source, zipfile.ZipFile(tampered, "w") as target:
                for name in source.namelist():
                    data = source.read(name)
                    if name == "manifest.json":
                        manifest = json.loads(data)
                        manifest["inputSize"] = 100000
                        data = json.dumps(manifest).encode()
                    target.writestr(name, data)
            with self.assertRaises(SystemExit):
                ml_worker.validate_model_package_file(tampered, "en")

    def test_validator_tool_accepts_the_generated_package(self):
        with tempfile.TemporaryDirectory() as temporary:
            weights = Path(temporary) / "detector.onnx"
            write_constant_detector(weights, 64, [[0, 16, 32, 32, 0.9, 0]])
            package = Path(temporary) / "soccer.recomodel"
            make_package(weights, package)
            result = subprocess.run(
                [sys.executable, str(ROOT / "tools" / "validate_model_package.py"), str(package)],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertTrue(result.stdout.startswith("VALID"))
            self.assertEqual(json.loads(result.stdout.split("\n", 1)[1])["format"], "onnx-yolo")

    def test_is_onnx_manifest_only_matches_the_onnx_format(self):
        self.assertTrue(ml_worker.is_onnx_manifest({"format": "onnx-yolo"}))
        self.assertFalse(ml_worker.is_onnx_manifest({"format": None}))
        self.assertFalse(ml_worker.is_onnx_manifest(None))


if __name__ == "__main__":
    unittest.main()


class InstallOnnxTests(unittest.TestCase):
    """install-onnx: wrap a plain .onnx file and install it from the app."""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)
        self.project = self.root / "project"
        self.project.mkdir()
        ml_worker.atomic_json(self.project / "project.json", {"sport": "football", "frames": []})
        self.weights = self.root / "best.onnx"
        self.weights.write_bytes(b"not a real graph - install does not load it")

    def tearDown(self):
        self.temporary.cleanup()

    def install(self, **overrides) -> dict:
        values = dict(project=str(self.project), file=str(self.weights), name="Soccer YOLO",
                      class_names="person, sports ball, referee", input_size=1280, license="", language="en")
        values.update(overrides)
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            ml_worker.install_onnx_model(argparse.Namespace(**values))
        return json.loads(output.getvalue().strip().splitlines()[-1])

    def test_builds_a_package_in_the_inbox_and_activates_it(self):
        result = self.install()
        self.assertTrue(result["installed"])
        manifest = result["manifest"]
        self.assertEqual(manifest["packageID"], "Soccer-YOLO")
        self.assertEqual(manifest["displayName"], "Soccer YOLO")
        self.assertEqual(manifest["classNames"], ["player", "ball", "referee"])
        self.assertEqual(manifest["format"], ml_worker.ONNX_FORMAT)
        self.assertEqual(manifest["inputSize"], 1280)
        package = self.project / "inbox" / "Soccer-YOLO.recomodel"
        self.assertTrue(package.is_file())
        with zipfile.ZipFile(package) as archive:
            self.assertEqual(sorted(archive.namelist()), ["manifest.json", "weights/Soccer-YOLO.onnx"])
        self.assertTrue((self.project / "models" / "library" / "Soccer-YOLO" / "weights" / "Soccer-YOLO.onnx").is_file())

    def test_classes_left_out_keep_their_place_but_are_not_listed(self):
        manifest = self.install(class_names="player,-,ball,player")["manifest"]
        self.assertEqual(manifest["classNames"], ["player", "-", "ball", "player"])
        self.assertEqual(manifest["classes"], ["ball", "player"])
        self.assertNotIn("-,", manifest["description"])

    def test_at_least_one_class_has_to_be_used(self):
        with self.assertRaises(SystemExit):
            self.install(class_names="-,-")

    def test_rejects_classes_the_sport_does_not_have(self):
        with self.assertRaises(SystemExit) as raised:
            self.install(class_names="player,hoop")
        self.assertIn("not recognised: hoop", str(raised.exception))
        self.assertFalse((self.project / "inbox").exists())

    def test_rejects_a_file_that_is_not_onnx(self):
        other = self.root / "best.pt"
        other.write_bytes(b"x")
        with self.assertRaises(SystemExit):
            self.install(file=str(other))
