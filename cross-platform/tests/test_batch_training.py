import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

import ml_worker


def box(x: float, y: float, category: str = "player") -> dict:
    return {"category": category, "x": x, "y": y, "width": 10.0, "height": 10.0}


def prediction(frame: str, x: float, y: float, confidence: float, category: str = "player") -> dict:
    return {"frameID": frame, "category": category, "confidence": confidence, "box": [x, y, x + 10.0, y + 10.0]}


class SweepValidationFramesTests(unittest.TestCase):
    def test_studio_split_is_used_instead_of_the_project_split(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "dataset" / "valid").mkdir(parents=True)
            (root / "dataset" / "valid" / "_annotations.coco.json").write_text(json.dumps({
                "categories": [{"id": 1, "name": "player"}],
                "images": [{"id": 0, "file_name": "real0-a.png"}, {"id": 1, "file_name": "real0-empty.png"}],
                "annotations": [{"image_id": 0, "category_id": 1, "bbox": [1, 2, 3, 4]}],
            }), encoding="utf-8")
            document = {"augmentation": {"mode": "mixed"}, "frames": [{"id": "project", "annotations": [box(0, 0)]}]}
            frames, images = ml_worker.sweep_validation_frames(root, document, "en")
        self.assertEqual(images, root / "dataset" / "valid")
        self.assertEqual(frames, [{"id": "0", "relativePath": "dataset/valid/real0-a.png", "annotations": [{"category": "player", "x": 1, "y": 2, "width": 3, "height": 4}]}])


class ConfidenceSweepTests(unittest.TestCase):
    def setUp(self):
        self.frames = [{"id": "a", "annotations": [box(0, 0), box(50, 0), box(100, 100, "ball")]}]

    def predictions(self):
        return [
            prediction("a", 0, 0, 0.9), prediction("a", 50, 0, 0.8),
            prediction("a", 200, 200, 0.3), prediction("a", 300, 300, 0.2),  # wrong, only at low confidence
            prediction("a", 100, 100, 0.25, "ball"),  # right, but the ball is unsure
        ]

    def test_the_best_threshold_drops_wrong_boxes_and_keeps_right_ones(self):
        result = ml_worker.sweep_thresholds(self.frames, self.predictions(), ["player"])
        self.assertGreaterEqual(result["bestThreshold"], 0.35)
        self.assertLessEqual(result["bestThreshold"], 0.8)
        self.assertEqual(result["f1"], 1.0)

    def test_every_class_gets_its_own_threshold(self):
        result = ml_worker.sweep_thresholds(self.frames, self.predictions(), ["player", "ball"])
        self.assertLessEqual(result["perClass"]["ball"]["threshold"], 0.25)
        self.assertGreaterEqual(result["perClass"]["player"]["threshold"], 0.35)

    def test_without_predictions_nothing_breaks(self):
        result = ml_worker.sweep_thresholds(self.frames, [], ["player"])
        self.assertEqual(result["f1"], 0.0)


class RecommendationTests(unittest.TestCase):
    def test_the_best_model_wins(self):
        results = [{"model": "nano", "status": "done", "mAP50": 0.70}, {"model": "small", "status": "done", "mAP50": 0.80}]
        self.assertEqual(ml_worker.recommended_model(results), "small")

    def test_a_smaller_model_wins_when_the_difference_is_within_one_point(self):
        results = [{"model": "small", "status": "done", "mAP50": 0.795}, {"model": "medium", "status": "done", "mAP50": 0.80}]
        self.assertEqual(ml_worker.recommended_model(results), "small")

    def test_failed_models_do_not_count(self):
        results = [{"model": "nano", "status": "failed"}, {"model": "small", "status": "done", "mAP50": 0.5}, {"model": "medium", "status": "skipped"}]
        self.assertEqual(ml_worker.recommended_model(results), "small")
        self.assertIsNone(ml_worker.recommended_model([{"model": "nano", "status": "failed"}]))


class ProfileTests(unittest.TestCase):
    def test_larger_models_never_get_a_bigger_batch_than_small(self):
        for device in ("mps", "cuda", "cpu"):
            for memory in (8, 16, 32, 64, 128):
                bytes_total = memory * 1024**3
                small = ml_worker.training_profile("small", device, bytes_total, 8)["batch_size"]
                for size in ("medium", "large"):
                    profile = ml_worker.training_profile(size, device, bytes_total, 8)
                    self.assertLessEqual(profile["batch_size"], small)
                    self.assertGreaterEqual(profile["batch_size"], 1)

    def test_all_sizes_can_be_trained(self):
        self.assertEqual(list(ml_worker.MODEL_CLASSES), ["nano", "small", "medium", "large"])


class BatchRunTests(unittest.TestCase):
    """The run itself, with a stand-in for the training step: failures and order, no ML needed."""

    def run_batch(self, models: str, fail: set[str], rfdetr_python: str | None = None) -> tuple[dict, str]:
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "project.json").write_text(json.dumps({"schemaVersion": 1, "sport": "basketball", "frames": []}), encoding="utf-8")
            calls = []
            interpreters = self.interpreters = []

            def fake_step(command, prefix, index, count, env=None, **options):
                calls.append((command[2], command[command.index("--model") + 1]))
                interpreters.append((command[0], command[2], command[command.index("--model") + 1], env))
                if command[2] == "train" and command[command.index("--model") + 1] in fail:
                    return 1, None, ["out of memory"]
                if command[2] == "confidence-sweep":
                    return 0, json.dumps({"mAP50": {"nano": 0.5, "small": 0.7, "medium": 0.9, "yolo-nano": 0.6}[command[command.index("--model") + 1]], "bestThreshold": 0.4}), []
                return 0, None, []

            original = ml_worker.run_batch_step
            ml_worker.run_batch_step = fake_step
            try:
                args = type("Args", (), {"project": str(root), "models": models, "epochs": 5, "auto_epochs": True, "patience": 10, "fresh_start": True, "sweep": True, "anonymize_fraction": 0.0, "image_size": 640, "rfdetr_python": rfdetr_python, "language": "en"})()
                original_awake = ml_worker.keep_awake
                ml_worker.keep_awake = lambda: None
                # The batch skips models below 5 GB free; the test must not depend on this disk.
                from unittest import mock
                try:
                    with mock.patch.object(ml_worker.shutil, "disk_usage", return_value=mock.Mock(free=100 * 1024 ** 3)):
                        ml_worker.train_batch(args)
                finally:
                    ml_worker.keep_awake = original_awake
            finally:
                ml_worker.run_batch_step = original
            return json.loads((root / "batch-training" / "latest.json").read_text(encoding="utf-8")), calls

    def test_smallest_first_and_a_failure_does_not_end_the_night(self):
        report, calls = self.run_batch("medium,small,nano", {"small"})
        self.assertEqual([item["model"] for item in report["models"]], ["nano", "small", "medium"])
        self.assertEqual(report["models"][1]["status"], "failed")
        self.assertEqual(report["models"][1]["error"], "out of memory")
        self.assertEqual(report["models"][2]["status"], "done")
        self.assertEqual(report["recommended"], "medium")
        self.assertTrue(report["finishedAt"])
        self.assertNotIn(("confidence-sweep", "small"), calls)


    def test_rfdetr_trains_with_the_amd_python_and_yolo_with_the_normal_one(self):
        self.run_batch("nano,yolo-nano", set(), rfdetr_python="C:/rocm/python.exe")
        trains = {model: (python, env) for python, step, model, env in self.interpreters if step == "train"}
        self.assertEqual(trains["nano"], ("C:/rocm/python.exe", ml_worker.ROCM_STEP_ENV))
        self.assertEqual(trains["yolo-nano"], (sys.executable, None))
        self.run_batch("nano", set())
        self.assertEqual(self.interpreters[0][0], sys.executable)


    def test_each_model_is_announced_before_its_step_starts(self):
        import contextlib
        import io
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            self.run_batch("nano,small", set())
        self.assertIn("RECO_STAGE 1 2 Nano: starting …", output.getvalue())
        self.assertIn("RECO_STAGE 2 2 Small: starting …", output.getvalue())

    def test_only_rocm_processes_on_windows_exit_hard(self):
        from unittest import mock
        with mock.patch.object(ml_worker.os, "name", "nt"), mock.patch.dict(ml_worker.os.environ, {"ROCM_SDK_TARGET_FAMILY": "custom"}):
            self.assertTrue(ml_worker.hard_exit_after_work())
        with mock.patch.object(ml_worker.os, "name", "nt"), mock.patch.dict(ml_worker.os.environ, {"ROCM_SDK_TARGET_FAMILY": ""}):
            self.assertFalse(ml_worker.hard_exit_after_work())
        with mock.patch.object(ml_worker.os, "name", "posix"), mock.patch.dict(ml_worker.os.environ, {"ROCM_SDK_TARGET_FAMILY": "custom"}):
            self.assertFalse(ml_worker.hard_exit_after_work())

    def test_the_report_names_the_cause_of_a_crash(self):
        tail = ["  File \"x.py\", line 1, in train", "pydantic_core._pydantic_core.ValidationError: 1 validation error for TrainConfig",
                "  Value error, Unknown parameter(s): 'old'.", "    For further information visit https://errors.pydantic.dev/2.14/v/value_error"]
        self.assertEqual(ml_worker.failure_cause(tail, 1), "pydantic_core._pydantic_core.ValidationError: 1 validation error for TrainConfig Value error, Unknown parameter(s): 'old'.")
        self.assertEqual(ml_worker.failure_cause(["RuntimeError: MPS out of memory", "a note"], 1), "RuntimeError: MPS out of memory")
        self.assertEqual(ml_worker.failure_cause(["Killed"], 137), "Killed")
        self.assertEqual(ml_worker.failure_cause([], 137), "exit code 137")


class BatchStepProcessTests(unittest.TestCase):
    """run_batch_step with real child processes: a step that hangs must not stop the batch."""

    def step(self, code: str, **options):
        import contextlib
        import io
        import time
        started = time.monotonic()
        with contextlib.redirect_stdout(io.StringIO()):
            result = ml_worker.run_batch_step([sys.executable, "-c", code], "Medium", 1, 2, **options)
        return result, time.monotonic() - started

    def test_a_normal_step_returns_its_result(self):
        (code, line, _), _ = self.step("print('hello'); print('{\"a\": 1}')")
        self.assertEqual((code, line), (0, '{"a": 1}'))

    def test_a_step_that_prints_its_result_but_does_not_end_is_stopped(self):
        (code, line, _), seconds = self.step("import time; print('{\"a\": 1}', flush=True); time.sleep(120)", result_grace=2)
        self.assertEqual((code, line), (0, '{"a": 1}'))
        self.assertLess(seconds, 60)

    def test_a_silent_step_is_stopped_after_the_idle_limit(self):
        (code, line, tail), seconds = self.step("import time; print('53/53', flush=True); time.sleep(120)", idle_limit=2)
        self.assertNotEqual(code, 0)
        self.assertIsNone(line)
        self.assertLess(seconds, 60)

    def test_a_child_holding_the_pipe_does_not_block_the_batch(self):
        child = "import subprocess, sys; subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(120)']); print('{\"a\": 2}', flush=True)"
        (code, line, _), seconds = self.step(child)
        self.assertEqual((code, line), (0, '{"a": 2}'))
        self.assertLess(seconds, 60)


class StaticContractTests(unittest.TestCase):
    def test_a_training_dialog_opens_instead_of_training_right_away(self):
        page = "".join((ROOT / "app" / name).read_text(encoding="utf-8") for name in ("useTrainer.ts", "ClassicView.tsx"))
        self.assertIn("setTrainDialogOpen(true)", page)
        self.assertNotIn("onClick={() => void runML('/api/train'", page)


if __name__ == "__main__":
    unittest.main()
