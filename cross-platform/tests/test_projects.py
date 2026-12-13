import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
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


if __name__ == "__main__":
    unittest.main()
