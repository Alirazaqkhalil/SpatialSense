import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from spatialsense.perception import train_yolo as training

class RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = self.root / "dataset.yaml"
        self.data.write_text("synthetic placeholder; not a real dataset")
        self.run = training.run_directory(self.root, "experiment_01")

    def test_new_run_save_options(self):
        with patch.object(training, "_load_yolo") as load:
            training.start_training(self.root, "experiment_01", self.data)
            self.assertEqual(load.call_args.args, ("yolo11n.pt",))
            args = load.return_value.train.call_args.kwargs
            self.assertEqual(args["project"], str(self.run.parent))
            self.assertEqual(args["name"], self.run.name)
            self.assertTrue(args["save"])
            self.assertEqual(args["save_period"], 5)
            self.assertFalse(args["exist_ok"])

    def test_existing_run_protected(self):
        self.run.mkdir(parents=True)
        with patch.object(training, "_load_yolo") as load:
            with self.assertRaises(FileExistsError):
                training.start_training(self.root, "experiment_01", self.data)
            load.assert_not_called()

    def test_resume_last(self):
        path = self.run / "weights" / "last.pt"
        path.parent.mkdir(parents=True)
        path.write_bytes(b"fake checkpoint; not real model")
        with patch.object(training, "_load_yolo") as load:
            training.resume_training(self.root, "experiment_01", self.data)
            self.assertEqual(load.call_args.args, (path,))
            self.assertTrue(load.return_value.train.call_args.kwargs["resume"])

    def test_missing_checkpoint_no_retrain(self):
        with patch.object(training, "_load_yolo") as load:
            with self.assertRaises(FileNotFoundError):
                training.resume_training(self.root, "experiment_01", self.data)
            load.assert_not_called()

    def test_checkpoint_order(self):
        folder = self.run / "weights"
        folder.mkdir(parents=True)
        for name in ["last.pt", "epoch5.pt", "epoch10.pt", "best.pt"]:
            (folder / name).write_bytes(b"placeholder")
        (folder / "epoch15.pt").touch()
        self.assertEqual([p.name for p in training.list_checkpoints(self.root, "experiment_01")],
                         ["last.pt", "epoch10.pt", "epoch5.pt"])

    def test_best_not_used_for_resume(self):
        with self.assertRaises(ValueError):
            training.resume_training(self.root, "experiment_01", self.data, checkpoint="best.pt")

    def test_bad_run_name(self):
        with self.assertRaises(ValueError):
            training.run_directory(self.root, "../other")
