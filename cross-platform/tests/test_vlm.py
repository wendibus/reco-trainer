"""The app-managed VLM: platform builds, answer parsing, coordinates, safe downloads."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import os
import sys
import tarfile
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
import vlm  # noqa: E402

spec = importlib.util.spec_from_file_location("vlm_ml_worker", ROOT / "ml_worker.py")
assert spec and spec.loader
ml_worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ml_worker)
REGISTRY = {entry["id"]: entry for entry in json.loads((ROOT / "model_registry.json").read_text())["models"]}


class PlatformTests(unittest.TestCase):
    def test_every_platform_has_a_registered_build(self):
        cases = {
            ("Darwin", "arm64", False): ["llama-server-macos-arm64"],
            ("Windows", "AMD64", True): ["llama-server-windows-cuda", "llama-server-windows-cudart"],
            ("Windows", "AMD64", False): ["llama-server-windows-vulkan"],  # AMD, Intel or CPU
            ("Windows", "ARM64", False): ["llama-server-windows-cpu"],
            ("Linux", "x86_64", True): ["llama-server-linux-cuda", "llama-server-linux-cudart"],
            ("Linux", "x86_64", False): ["llama-server-linux-vulkan"],
            ("Linux", "aarch64", False): ["llama-server-linux-arm64"],  # Docker on Apple silicon
        }
        for (system, machine, nvidia), expected in cases.items():
            ids = vlm.runtime_ids(system, machine, nvidia, glibc=(2, 41), choice="")
            self.assertEqual(ids, expected)
            for model_id in ids:
                self.assertEqual(REGISTRY[model_id]["license"], "MIT")
        with self.assertRaises(RuntimeError):
            vlm.runtime_ids("Darwin", "x86_64")

    def test_linux_build_follows_the_c_library(self):
        # Ubuntu 22.04 (glibc 2.35) with NVIDIA: the CUDA build needs 2.38, so the Vulkan build is used.
        self.assertEqual(vlm.runtime_ids("Linux", "x86_64", True, glibc=(2, 35), choice=""), ["llama-server-linux-vulkan"])
        self.assertEqual(vlm.runtime_ids("Linux", "x86_64", True, glibc=(2, 39), choice=""), ["llama-server-linux-cuda", "llama-server-linux-cudart"])
        with self.assertRaises(RuntimeError):
            vlm.runtime_ids("Linux", "aarch64", False, glibc=(2, 36), choice="")  # Debian 12 on arm64
        with self.assertRaises(RuntimeError):
            vlm.runtime_ids("Linux", "x86_64", False, glibc=(2, 31), choice="")

    def test_runtime_can_be_chosen_by_hand(self):
        self.assertEqual(vlm.runtime_ids("Windows", "AMD64", False, choice="cpu"), ["llama-server-windows-cpu"])
        self.assertEqual(vlm.runtime_ids("Windows", "AMD64", True, choice="vulkan"), ["llama-server-windows-vulkan"])
        self.assertEqual(vlm.runtime_ids("Linux", "x86_64", False, glibc=(2, 41), choice="cpu"), ["llama-server-linux-cpu"])
        self.assertEqual(vlm.runtime_ids("Linux", "x86_64", False, glibc=(2, 41), choice="nonsense"), ["llama-server-linux-vulkan"])
        with mock.patch.dict(os.environ, {"RECO_VLM_RUNTIME": "cpu"}):
            self.assertEqual(vlm.runtime_ids("Windows", "AMD64", False), ["llama-server-windows-cpu"])

    def test_vulkan_builds_are_pinned_like_the_others(self):
        for model_id in ("llama-server-windows-vulkan", "llama-server-linux-vulkan"):
            entry = REGISTRY[model_id]
            self.assertEqual((entry["license"], entry["accelerator"], entry["purpose"]), ("MIT", "vulkan", "vlm-runtime"))
            self.assertIn("/b13146/", entry["url"])
            self.assertRegex(entry["sha256"], r"^[0-9a-f]{64}$")

    def test_vulkan_server_retries_on_the_cpu(self):
        with tempfile.TemporaryDirectory() as folder:
            binary = Path(folder) / "llama-server"
            binary.write_text("")
            plain = vlm.LlamaServer(binary, Path("m.gguf"), Path("p.gguf"))
            self.assertFalse(plain.cpu_fallback)
            (Path(folder) / "libggml-vulkan.so").write_text("")
            server = vlm.LlamaServer(binary, Path("m.gguf"), Path("p.gguf"))
            self.assertTrue(server.cpu_fallback)
            self.assertIn("99", server.command())
            commands: list[list[str]] = []

            def fake_start(timeout):
                commands.append(server.command())
                if len(commands) == 1:
                    raise RuntimeError("llama-server stopped while starting: vk::DeviceLostError")
                return server
            with mock.patch.object(server, "_start", side_effect=fake_start):
                self.assertIs(server.start(), server)
            self.assertTrue(server.on_cpu)
            self.assertNotIn("--device", commands[0])
            self.assertEqual(commands[1][-4:], ["--device", "none", "-ngl", "0"])

            failing = vlm.LlamaServer(binary, Path("m.gguf"), Path("p.gguf"))
            with mock.patch.object(failing, "_start", side_effect=RuntimeError("out of memory")):
                with self.assertRaisesRegex(RuntimeError, "graphics card before that: out of memory"):
                    failing.start()
            plain = vlm.LlamaServer(binary, Path("m.gguf"), Path("p.gguf"), cpu_fallback=False)
            with mock.patch.object(plain, "_start", side_effect=RuntimeError("boom")) as started:
                with self.assertRaises(RuntimeError):
                    plain.start()
            self.assertEqual(started.call_count, 1)

    def test_cuda_runtime_installs_next_to_its_server(self):
        self.assertEqual(REGISTRY["llama-server-windows-cudart"]["installInto"], "llama-server-windows-cuda")
        self.assertEqual(REGISTRY["llama-server-linux-cudart"]["installInto"], "llama-server-linux-cuda")

    def test_shared_folder_per_platform_and_none_in_docker(self):
        with mock.patch.dict(os.environ, {"RECO_SHARED_MODELS": "/tmp/shared-test"}):
            self.assertEqual(vlm.shared_models_dir(), Path("/tmp/shared-test"))
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("RECO_SHARED_MODELS", None)
            with mock.patch.object(vlm.Path, "exists", lambda self: str(self) == "/.dockerenv"):
                self.assertIsNone(vlm.shared_models_dir())


class AnswerTests(unittest.TestCase):
    def test_json_in_fences_or_prose(self):
        self.assertEqual(vlm.parse_json_answer('```json\n{"missing": 1}\n```'), {"missing": 1})
        self.assertEqual(vlm.parse_json_answer('Sure! [{"label": "ball", "bbox_2d": [1, 2, 3, 4]}] Done.'), [{"label": "ball", "bbox_2d": [1, 2, 3, 4]}])
        with self.assertRaises(ValueError):
            vlm.parse_json_answer("no idea")

    def test_coordinates_are_normalized_per_model_format(self):
        # Qwen3.5 answered [390, 604, 399, 622] for a ball at pixel (499, 435) of a 1280x720 frame.
        x, y, w, h = vlm.to_pixels([390, 604, 399, 622], 1280, 720, "relative-1000")
        self.assertAlmostEqual(x, 499.2)
        self.assertAlmostEqual(y, 434.88)
        self.assertAlmostEqual(w, 11.52)
        self.assertEqual(vlm.to_pixels([10, 20, 30, 50], 1280, 720, "absolute"), (10.0, 20.0, 20.0, 30.0))
        self.assertEqual(vlm.to_pixels([0.5, 0.5, 0.25, 0.75], 100, 100, "relative-1"), (25.0, 50.0, 25.0, 25.0))
        self.assertEqual(vlm.to_pixels([-50, -50, 2000, 2000], 100, 100, "absolute"), (0.0, 0.0, 100.0, 100.0))
        self.assertEqual(REGISTRY["qwen3.5-4b-vlm"]["coordinates"], "relative-1000")

    def test_counts_are_robust(self):
        self.assertEqual(vlm.as_count("2"), 2)
        self.assertEqual(vlm.as_count(None), 0)
        self.assertEqual(vlm.as_count(-3), 0)


class FakeResponse(io.BytesIO):
    def __init__(self, data: bytes):
        super().__init__(data)
        self.headers = {"Content-Length": str(len(data))}

    def __exit__(self, *exc):
        self.close()
        return False


class DownloadTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.root = Path(self.temporary.name)

    def tearDown(self):
        self.temporary.cleanup()

    def test_zip_slip_and_foreign_links_are_refused(self):
        bad_zip = self.root / "bad.zip"
        with zipfile.ZipFile(bad_zip, "w") as archive:
            archive.writestr("../escape.txt", "x")
        with self.assertRaises(SystemExit):
            ml_worker.safe_extract(bad_zip, "zip", self.root / "out1")
        bad_tar = self.root / "bad.tar.gz"
        with tarfile.open(bad_tar, "w:gz") as archive:
            link = tarfile.TarInfo("llama/evil")
            link.type, link.linkname = tarfile.SYMTYPE, "/etc/passwd"
            archive.addfile(link)
        with self.assertRaises(SystemExit):
            ml_worker.safe_extract(bad_tar, "tar.gz", self.root / "out2")
        self.assertFalse((self.root / "escape.txt").exists())

    def test_runtime_archive_is_checked_unpacked_and_marked_complete(self):
        payload = io.BytesIO()
        with tarfile.open(fileobj=payload, mode="w:gz") as archive:
            data = b"#!/bin/sh\necho server\n"
            info = tarfile.TarInfo("llama-b1/llama-server")
            info.size = len(data)
            archive.addfile(info, io.BytesIO(data))
        blob = payload.getvalue()
        entry = {"id": "rt", "name": "runtime", "url": "https://example.com/rt.tar.gz", "sha256": hashlib.sha256(blob).hexdigest(), "bytes": len(blob), "archive": "tar.gz"}
        with mock.patch.object(ml_worker.urllib.request, "urlopen", lambda *_a, **_k: FakeResponse(blob)):
            folder = ml_worker.download_archive(entry, self.root / "rt", "en")
        server = vlm.find_server_binary(folder)
        self.assertIsNotNone(server)
        if os.name != "nt":
            self.assertTrue(os.access(server, os.X_OK))
        self.assertTrue(ml_worker.completion_marker(folder, "rt").is_file())
        self.assertEqual([path.name for path in folder.iterdir() if path.name.endswith(".tar.gz")], [])

    def test_an_older_runtime_build_is_replaced(self):
        def archive(text: bytes) -> bytes:
            payload = io.BytesIO()
            with tarfile.open(fileobj=payload, mode="w:gz") as handle:
                info = tarfile.TarInfo("llama/llama-server")
                info.size = len(text)
                handle.addfile(info, io.BytesIO(text))
            return payload.getvalue()
        old, new = archive(b"old build"), archive(b"new build")
        entry = {"id": "rt", "name": "runtime", "url": "https://example.com/rt.tar.gz", "sha256": hashlib.sha256(old).hexdigest(), "bytes": len(old), "archive": "tar.gz"}
        with mock.patch.object(ml_worker.urllib.request, "urlopen", lambda *_a, **_k: FakeResponse(old)):
            folder = ml_worker.download_archive(entry, self.root / "rt", "en")
        (folder / "leftover.dylib").write_text("from the old build")
        entry = {**entry, "sha256": hashlib.sha256(new).hexdigest(), "bytes": len(new)}
        with mock.patch.object(ml_worker.urllib.request, "urlopen", lambda *_a, **_k: FakeResponse(new)):
            folder = ml_worker.download_archive(entry, self.root / "rt", "en")
        self.assertEqual(vlm.find_server_binary(folder).read_bytes(), b"new build")
        self.assertFalse((folder / "leftover.dylib").exists())
        self.assertEqual(ml_worker.completion_marker(folder, "rt").read_text().strip(), entry["sha256"])

    def test_second_check_respects_chosen_classes_and_squad_limits(self):
        import json as json_module
        import sam3_labeler
        root = self.root / "verify"
        (root / "frames").mkdir(parents=True)
        from PIL import Image
        Image.new("RGB", (400, 200), (30, 120, 40)).save(root / "frames" / "f.jpg")
        boxes = [{"id": f"p{i}", "category": "player", "x": 10 + 60 * i, "y": 50, "width": 20, "height": 60, "confidence": 0.5 + i / 10, "source": "auto"} for i in range(5)]
        document = {"sport": "basketball", "frames": [{"id": "f", "relativePath": "frames/f.jpg", "width": 400, "height": 200, "annotations": boxes,
                    "mlLabeling": {"run": "r1", "done": True, "limits": {"player": 10, "referee": 2}}}]}
        (root / "project.json").write_text(json_module.dumps(document), encoding="utf-8")

        class Server:
            url = "http://127.0.0.1:1"
            def __init__(self, *args, **kwargs):
                Server.kwargs = kwargs
            def __enter__(self):
                return self
            def __exit__(self, *exc):
                return False

        def run(categories, offload=False):
            args = ml_worker.argparse.Namespace(project=str(root), run="r1", vlm_model="qwen4-35b-a3b-vlm", language="en", categories=categories, offload_experts=offload)
            with mock.patch.object(ml_worker, "prepare_vlm", return_value=(Path("s"), Path("m"), Path("p"), "relative-1000")), \
                    mock.patch.object(vlm, "LlamaServer", Server), \
                    mock.patch.object(vlm, "ask_image", return_value='{"role": "referee"}'), \
                    mock.patch.object(ml_worker, "report_vlm_fallback", lambda server: None):
                ml_worker.ml_label_verify(args)
            return json_module.loads((root / "project.json").read_text(encoding="utf-8"))["frames"][0]

        # Only "player" chosen: a "referee" answer does not turn players into referees.
        frame = run("ball,player")
        self.assertEqual({box["category"] for box in frame["annotations"]}, {"player"})
        self.assertNotIn("--cpu-moe", Server.kwargs["extra_args"])
        # With referees chosen, at most two may come out of it; the rest go back to player.
        frame["mlLabeling"].pop("vlm")
        document["frames"][0] = {**document["frames"][0], "annotations": boxes}
        (root / "project.json").write_text(json_module.dumps(document), encoding="utf-8")
        frame = run("ball,player,referee", offload=True)
        categories = sorted(box["category"] for box in frame["annotations"])
        self.assertEqual(categories, ["player", "player", "player", "referee", "referee"])
        referees = sorted(box["confidence"] for box in frame["annotations"] if box["category"] == "referee")
        self.assertEqual(referees, [0.8, 0.9])
        self.assertTrue(all("previousCategory" not in box for box in frame["annotations"]))
        self.assertIn("--cpu-moe", Server.kwargs["extra_args"])

    def test_model_files_are_each_checked(self):
        model, projector = b"model-bytes" * 10, b"projector"
        entry = {"id": "vlm-test", "name": "VLM", "files": [
            {"name": "m.gguf", "url": "https://huggingface.co/x/resolve/abc/m.gguf", "sha256": hashlib.sha256(model).hexdigest(), "bytes": len(model)},
            {"name": "mmproj.gguf", "url": "https://huggingface.co/x/resolve/abc/mmproj.gguf", "sha256": hashlib.sha256(projector).hexdigest(), "bytes": len(projector)},
        ]}
        responses = {"m.gguf": model, "mmproj.gguf": b"tampered"}
        opener = lambda request, **_k: FakeResponse(responses[request.full_url.rsplit("/", 1)[1]])  # noqa: E731
        with mock.patch.object(ml_worker.urllib.request, "urlopen", opener), mock.patch("sys.stderr", io.StringIO()):
            with self.assertRaises(SystemExit):
                ml_worker.download_model_files(entry, self.root / "vlm", "en")
            self.assertFalse(ml_worker.completion_marker(self.root / "vlm", "vlm-test").exists())
            self.assertFalse((self.root / "vlm" / "mmproj.gguf").exists())
            responses["mmproj.gguf"] = projector
            ml_worker.download_model_files(entry, self.root / "vlm", "en")
        self.assertTrue(ml_worker.completion_marker(self.root / "vlm", "vlm-test").is_file())
        self.assertEqual((self.root / "vlm" / "m.gguf").read_bytes(), model)


if __name__ == "__main__":
    unittest.main()
