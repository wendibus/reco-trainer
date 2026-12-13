import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
import clear_view  # noqa: E402
import project_store  # noqa: E402
from test_label_import import load_module  # noqa: E402


class ProjectListTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.base = Path(self.temporary.name).resolve()
        self.worker = load_module("projects_local_worker", ROOT / "local_worker.py")
        self.before = {name: getattr(self.worker.STATE, name) for name in ("selected_folder", "project_root", "project", "folder_empty", "operation", "error", "message", "progress")}
        # Never the list of the person running the tests.
        self.patches = [mock.patch.object(project_store, "recent_projects_file", return_value=self.base / "app" / "projects.json"),
                        mock.patch.dict(os.environ, {"RECO_PROJECTS_HOME": str(self.base / "home")})]
        for patch in self.patches:
            patch.start()

    def tearDown(self):
        for patch in self.patches:
            patch.stop()
        self.worker.STATE.update(**self.before)
        self.temporary.cleanup()

    def test_a_new_project_is_empty_and_becomes_the_last_one(self):
        self.assertEqual(self.worker.open_recent_project({"last": True}), {"opened": False})
        for name in ("First", "Second: home/away"):
            self.assertTrue(self.worker.new_project({"name": name, "sport": "handball"})["opened"])
        self.assertEqual(self.worker.STATE.selected_folder.parent, self.base / "home")
        self.assertEqual((self.worker.STATE.project["sport"], self.worker.STATE.project["frames"]), ("handball", []))
        listed = project_store.recent_projects(self.worker.STATE.selected_folder)
        self.assertEqual([(entry["current"], entry["missing"], entry["images"]) for entry in listed], [(True, False, 0), (False, False, 0)])
        self.assertNotIn("/", listed[0]["name"])
        self.worker.open_recent_project({"id": listed[1]["id"]})
        self.assertEqual(self.worker.STATE.selected_folder.name, "First")
        self.worker.STATE.update(selected_folder=None, project=None, project_root=None)
        self.worker.open_recent_project({"last": True})
        self.assertEqual(self.worker.STATE.selected_folder.name, "First")

    def test_a_folder_with_something_in_it_is_never_taken(self):
        (self.base / "home" / "Full").mkdir(parents=True)
        (self.base / "home" / "Full" / "diary.txt").write_text("x")
        for name in ("Full", "", " .. ", "///"):
            with self.assertRaises(RuntimeError):
                self.worker.new_project({"name": name, "sport": "handball"})
        self.assertEqual([path.name for path in (self.base / "home" / "Full").iterdir()], ["diary.txt"])

    def test_a_missing_drive_stays_listed_but_is_not_opened(self):
        gone, here = self.base / "gone", self.base / "here"
        here.mkdir()
        project_store.remember_project(here)
        project_store.remember_project(gone)
        self.assertEqual([entry["missing"] for entry in project_store.recent_projects(None)], [True, False])
        with self.assertRaises(RuntimeError):
            self.worker.open_recent_project({"id": project_store.project_key(gone)})
        self.worker.open_recent_project({"last": True})
        self.assertEqual(self.worker.STATE.selected_folder, here)
        (self.base / "app" / "projects.json").write_text("broken")
        self.assertEqual(project_store.recent_projects(None), [])

    def test_a_removed_video_comes_back_with_its_work(self):
        self.worker.new_project({"name": "Cup", "sport": "handball"})
        root = self.worker.STATE.project_root
        (root / "frames").mkdir(exist_ok=True)
        (root / "dataset" / "train").mkdir(parents=True)
        (root / "benchmarks").mkdir(exist_ok=True)
        frames = []
        for index, video in enumerate(("a", "b", "b", "c")):
            (root / "frames" / f"{index}.jpg").write_bytes(bytes([index]))
            (root / "dataset" / "train" / f"{index}.jpg").write_bytes(b"x")
            frames.append({"id": str(index), "relativePath": f"frames/{index}.jpg", "videoID": video, "videoName": f"{video}.mp4", "timestamp": index, "annotations": [{"id": "box"}], **({"heldOut": True} if video == "c" else {})})
        film = self.base / "b.mp4"
        film.write_bytes(b"film")
        project = {**self.worker.STATE.project, "frames": frames, "videoSources": {"a": "/x/a.mp4", "b": str(film)}, "videoRoles": {"b": "test"}, "fieldGeometries": {"a.mp4": {"corners": 1}, "b.mp4": {"corners": 2}}, "unknown": 1}
        project_store.atomic_json(root / "project.json", project)
        self.worker.STATE.update(project=project)
        (root / "benchmarks" / "ground-truth.json").write_text("{}")

        project_store.remove_video({"videoIDs": ["b"]})
        left = project_store.load_project(root)
        self.assertEqual([frame["id"] for frame in left["frames"]], ["0", "3"])
        self.assertEqual((left["videoSources"], left["videoRoles"], left["fieldGeometries"], left["unknown"]), ({"a": "/x/a.mp4"}, {}, {"a.mp4": {"corners": 1}}, 1))
        self.assertEqual(sorted(path.name for path in (root / "frames").iterdir()), ["0.jpg", "3.jpg"])
        self.assertFalse((root / "dataset" / "train" / "1.jpg").exists())
        self.assertTrue((root / "benchmarks" / "ground-truth.json").is_file())
        self.assertEqual(film.read_bytes(), b"film")

        project_store.restore_video()
        back = project_store.load_project(root)
        self.assertEqual({key: value for key, value in back.items() if key != "updatedAt"}, {key: value for key, value in project.items() if key != "updatedAt"})
        self.assertEqual((root / "frames" / "2.jpg").read_bytes(), bytes([2]))
        self.assertFalse((root / "removed").exists())
        with self.assertRaises(RuntimeError):
            project_store.restore_video()

        # The independent test changes: its reference is no longer valid.
        project_store.remove_video({"videoIDs": ["c"]})
        self.assertFalse((root / "benchmarks" / "ground-truth.json").exists())
        for wrong in ({}, {"videoIDs": "b"}, {"videoIDs": ["nobody"]}):
            with self.assertRaises(RuntimeError):
                project_store.remove_video(wrong)
        # Added again in the meantime: nothing is doubled or overwritten.
        current = dict(self.worker.STATE.project)
        current["frames"] = [*current["frames"], {"id": "new", "videoID": "c"}]
        self.worker.STATE.update(project=current)
        with self.assertRaises(RuntimeError):
            project_store.restore_video()
        self.assertTrue((root / "removed" / "frames" / "3.jpg").is_file())

    def test_the_clear_view_is_kept_until_the_images_change(self):
        try:
            import numpy  # noqa: F401
            from PIL import Image
        except ImportError:
            self.skipTest("numpy and Pillow are not installed")
        self.worker.new_project({"name": "Field", "sport": "handball"})
        root = self.worker.STATE.project_root
        (root / "frames").mkdir(exist_ok=True)
        frames = []
        for index in range(6):
            Image.new("RGB", (64, 36), (30, 120, 50)).save(root / "frames" / f"{index}.jpg")
            frames.append({"id": str(index), "relativePath": f"frames/{index}.jpg", "videoID": "a", "videoName": "a.mp4", "timestamp": index, "width": 64, "height": 36, "annotations": [{"category": "player", "x": 1, "y": 1, "width": 5, "height": 9}]})
        self.worker.STATE.update(project={**self.worker.STATE.project, "frames": frames})
        first = self.worker.clear_view_for_frame("2")
        with mock.patch.object(clear_view, "field_tool", side_effect=AssertionError("made again")):
            self.assertEqual(self.worker.clear_view_for_frame("4"), first)
        self.assertGreaterEqual(len(self.worker.detect_field_for_frame({"frameId": "2", "clearView": True})["corners"]), 4)
        frames[0]["annotations"] = []
        second = self.worker.clear_view_for_frame("2")
        self.assertNotEqual(first, second)
        self.assertEqual([path.name for path in second.parent.iterdir()], [second.name])
        self.worker.STATE.update(project={**self.worker.STATE.project, "frames": frames[:4]})
        with self.assertRaises(RuntimeError):
            self.worker.clear_view_for_frame("2")
        # With few images the video itself is read; a moving camera is noticed, and only once.
        film = self.base / "film.mp4"
        film.write_bytes(b"film")
        self.worker.STATE.update(project={**self.worker.STATE.project, "videoSources": {"a": str(film)}})
        taken = [{"path": str(root / "frames" / f"{index}.jpg"), "boxes": []} for index in range(6)]
        with mock.patch.object(clear_view, "moments_from_video", return_value=taken) as read:
            self.assertTrue(self.worker.clear_view_for_frame("2").is_file())
            film.write_bytes(b"another film")
            with mock.patch.object(clear_view, "field_tool", return_value={"steady": False}):
                for _ in range(2):
                    with self.assertRaises(RuntimeError):
                        self.worker.clear_view_for_frame("2")
        self.assertEqual(read.call_count, 2)


if __name__ == "__main__":
    unittest.main()
