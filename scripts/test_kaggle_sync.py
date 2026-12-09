"""Fake-CLI checks: no live downloads or Kaggle submissions."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import kaggle_sync as sync

REAL_CLI = sync.cli


class KaggleSyncTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(dir=sync.ROOT / "data")
        self.addCleanup(self.temporary.cleanup)
        self.destination = Path(self.temporary.name) / "kaggle_sync"
        patcher = patch.object(sync, "DEST", self.destination)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.entries = [self.row(111, "manual")]
        self.commands = []
        self.no_direct_csv = False

        def fake_cli(*args):
            self.commands.append(args[:2])
            if args[:2] == ("competitions", "submissions"):
                return json.dumps(self.entries)
            if args[:2] == ("competitions", "submission-download"):
                if not self.no_direct_csv:
                    (Path(args[-1]) / "submission.csv").write_text("id,RH,T,U,V\n", encoding="utf-8")
            elif args[:2] == ("kernels", "pull"):
                (Path(args[-1]) / "submission_notebook.ipynb").write_text("{}", encoding="utf-8")
            elif args[:2] == ("kernels", "output"):
                if "submission" in args[4]:
                    (Path(args[-1]) / "submission.csv").write_text("id,RH,T,U,V\n", encoding="utf-8")
                else:
                    (Path(args[-1]) / "model_final.pt").write_bytes(b"weights")
            else:
                self.fail(f"Unexpected or unsafe command: {args}")
            return ""

        patcher = patch.object(sync, "cli", side_effect=fake_cli)
        patcher.start()
        self.addCleanup(patcher.stop)

    @staticmethod
    def row(ref, description):
        return {"ref": ref, "status": "SubmissionStatus.COMPLETE", "description": description}

    def test_first_check_only_baselines_old_submissions(self):
        sync.poll()
        state = json.loads((self.destination / "state.json").read_text(encoding="utf-8"))
        self.assertEqual(state, {"baseline": ["111"], "jobs": {}})
        self.assertEqual(self.commands, [("competitions", "submissions")])

    def test_new_notebook_submission_downloads_exact_version_once(self):
        sync.poll()
        self.entries.append(self.row(222, "Notebook Starter-Notebook 35e18e | Version 2"))
        sync.poll()
        directory = self.destination / "222"
        for name in ("submission/submission.csv", "notebook/submission_notebook.ipynb",
                     "weights/model_final.pt"):
            self.assertTrue((directory / name).is_file(), name)
        state = json.loads((self.destination / "state.json").read_text(encoding="utf-8"))
        self.assertEqual(len(state["jobs"]["222"]["weights"]), 1)
        self.assertEqual(self.commands[-2:], [("kernels", "pull"), ("kernels", "output")])
        count = len(self.commands)
        sync.poll()
        self.assertEqual(len(self.commands), count + 1)

    def test_manual_submission_has_csv_but_no_guessed_notebook(self):
        sync.poll()
        self.entries.append(self.row(333, "subido manualmente"))
        sync.poll()
        self.assertTrue((self.destination / "333" / "submission" / "submission.csv").exists())
        self.assertFalse((self.destination / "333" / "notebook").exists())
        self.assertEqual(self.commands[-1], ("competitions", "submission-download"))

    def test_falls_back_to_exact_notebook_output_when_submitted_file_is_unavailable(self):
        sync.poll()
        self.no_direct_csv = True
        self.entries.append(self.row(444, "Notebook Fork of Starter-Notebook 35e18e | Version 2"))
        sync.poll()
        directory = self.destination / "444"
        self.assertTrue((directory / "submission" / "submission.csv").exists())
        self.assertTrue((directory / "notebook" / "submission_notebook.ipynb").exists())
        self.assertTrue((directory / "weights" / "model_final.pt").exists())
        self.assertEqual(self.commands[-4:], [("competitions", "submission-download"),
                                              ("kernels", "output"), ("kernels", "pull"),
                                              ("kernels", "output")])

    def test_submit_command_is_rejected_before_running_kaggle(self):
        with self.assertRaises(ValueError):
            with patch.object(sync, "cli", REAL_CLI):
                sync.cli("competitions", "submit", "hackathon-ia-pucp-2026")

if __name__ == "__main__":
    unittest.main()
