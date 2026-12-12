"""Field outline per video (field_geometry.py) and its migration from the single outline."""
import copy
import json
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import field_geometry
import local_worker
import ml_labeling

OLD = {"corners": [[0.1, 0.1], [0.9, 0.1], [0.9, 0.9], [0.1, 0.9]], "realWidth": 20.0, "realLength": 40.0}
LEFT = [[0.0, 0.2], [0.6, 0.2], [0.6, 1.0], [0.0, 1.0]]


def frame(frame_id: str, video: str) -> dict:
    return {"id": frame_id, "videoName": video, "relativePath": f"frames/{frame_id}.jpg", "width": 1000, "height": 1000, "annotations": []}


def old_project() -> dict:
    """A project as 0.28 stored it: one outline for every frame."""
    return {"schemaVersion": 2, "sport": "football", "fieldGeometry": copy.deepcopy(OLD),
            "frames": [frame("a1", "links.mp4"), frame("a2", "links.mp4"), frame("b1", "rechts.mp4")]}


def outlines_in_a_run(project: dict) -> dict:
    """The outline each video's images take into a labeling run."""
    project = copy.deepcopy(project)
    ml_labeling.mark_existing_frames(project, "r", ["player"], "all", {})
    return {item["videoName"]: item["mlLabeling"].get("outline") for item in project["frames"]}


class MigrationTests(unittest.TestCase):
    def test_old_outline_is_copied_to_every_video_and_kept(self):
        project = old_project()
        self.assertTrue(field_geometry.migrate(project))
        self.assertEqual(project["fieldGeometries"], {"links.mp4": OLD, "rechts.mp4": OLD})
        self.assertEqual(project["fieldGeometryBeforePerVideo"], OLD)
        self.assertNotIn("fieldGeometry", project)
        self.assertFalse(field_geometry.migrate(project), "runs once")

    def test_readers_get_the_same_outline_before_and_after_migration(self):
        before = old_project()
        after = copy.deepcopy(before)
        field_geometry.migrate(after)
        for video in ("links.mp4", "rechts.mp4"):
            self.assertEqual(field_geometry.geometry_for(before, video), field_geometry.geometry_for(after, video))

    def test_a_project_without_videos_keeps_the_single_outline(self):
        project = {"fieldGeometry": copy.deepcopy(OLD), "frames": []}
        self.assertFalse(field_geometry.migrate(project))
        self.assertEqual(field_geometry.geometry_for(project, "new.mp4"), OLD)

    def test_changing_one_video_leaves_the_others(self):
        project = old_project()
        field_geometry.set_geometry(project, ["links.mp4"], {"corners": LEFT})
        self.assertEqual(field_geometry.geometry_for(project, "links.mp4"), {"corners": LEFT})
        self.assertEqual(field_geometry.geometry_for(project, "rechts.mp4"), OLD)
        self.assertIsNone(field_geometry.geometry_for(project, "neu.mp4"), "a video added later has no outline yet")


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.enterContext(unittest.mock.patch.object(local_worker, "STATE", local_worker.LocalState()))

    def _open(self, project: dict) -> dict:
        local_worker.atomic_json(self.root / "project.json", project)
        local_worker.STATE.update(project_root=self.root, project=local_worker.load_project(self.root))
        return json.loads((self.root / "project.json").read_text())

    def test_opening_an_existing_project_migrates_it_with_a_backup(self):
        original = old_project()
        stored = self._open(original)
        self.assertEqual(stored["fieldGeometries"], {"links.mp4": OLD, "rechts.mp4": OLD})
        self.assertEqual(stored["frames"], original["frames"], "frames and boxes untouched")
        backups = list((self.root / "backups").glob("project-*feldgrenze-pro-video.json"))
        self.assertEqual(len(backups), 1)
        self.assertEqual(json.loads(backups[0].read_text()), original, "backup holds the project as it was")
        snapshot = local_worker.status_snapshot()
        self.assertEqual(snapshot["fieldGeometries"]["rechts.mp4"], OLD)

    def test_saves_the_outline_of_one_video_or_all(self):
        self._open(old_project())
        local_worker.save_field_geometry({"corners": LEFT, "video": "links.mp4"})
        stored = json.loads((self.root / "project.json").read_text())["fieldGeometries"]
        self.assertEqual(stored, {"links.mp4": {"corners": LEFT}, "rechts.mp4": OLD})
        local_worker.save_field_geometry({"corners": LEFT, "video": "links.mp4", "applyToAll": True})
        stored = json.loads((self.root / "project.json").read_text())["fieldGeometries"]
        self.assertEqual(stored, {"links.mp4": {"corners": LEFT}, "rechts.mp4": {"corners": LEFT}})
        with self.assertRaises(RuntimeError):
            local_worker.save_field_geometry({"corners": LEFT, "video": "unknown.mp4"})

    def test_removes_the_outline_of_one_video_or_all_with_a_backup(self):
        self._open(old_project())
        local_worker.save_field_geometry({"remove": True, "video": "links.mp4"})
        stored = json.loads((self.root / "project.json").read_text())
        self.assertEqual(stored["fieldGeometries"], {"rechts.mp4": OLD})
        self.assertIsNone(field_geometry.geometry_for(stored, "links.mp4"), "no fallback to the old single outline")
        self.assertEqual(len(list((self.root / "backups").glob("project-*spielfeld-entfernt.json"))), 1)
        local_worker.save_field_geometry({"remove": True, "video": "links.mp4", "applyToAll": True})
        stored = json.loads((self.root / "project.json").read_text())
        self.assertEqual(stored["fieldGeometries"], {})
        self.assertNotIn("fieldGeometry", stored)
        self.assertEqual(outlines_in_a_run(stored), {"links.mp4": None, "rechts.mp4": None}, "labeling no longer filters")
        with self.assertRaises(RuntimeError):
            local_worker.save_field_geometry({"remove": True, "video": "unknown.mp4"})


class LabelingOutlineTests(unittest.TestCase):
    def test_each_frame_uses_the_outline_of_its_video(self):
        project = old_project()
        field_geometry.set_geometry(project, ["links.mp4"], {"corners": LEFT})
        project["frames"].append(frame("c1", "neu.mp4"))
        self.assertEqual(outlines_in_a_run(project), {"links.mp4": LEFT, "rechts.mp4": OLD["corners"], "neu.mp4": None})


if __name__ == "__main__":
    unittest.main()
