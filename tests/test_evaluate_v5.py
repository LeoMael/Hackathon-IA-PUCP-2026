import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from train.evaluate_v5 import main, materialize_modules, prepare_replay, stratified_kernel_weights


class V5ReplayTests(unittest.TestCase):
    def test_official_test_replay_preserves_context_without_test_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory)
            replay = source / "replay"
            replay.mkdir()
            train_times = ["2024060100", "2024063000"]
            test_times = ["2024070200", "2024070201", "2024070203"]
            np.savez(source / "train.npz", times=train_times, X=[0, 1], Y=[4, 5])
            np.savez(source / "test.npz", times=test_times, X=[2, 3, 4])
            np.savez(source / "static.npz", dem=[0])
            _, y, times = prepare_replay(source, replay, test_times[0], "2024070300", official_test=True)
            np.testing.assert_array_equal(y, [4, 5])
            np.testing.assert_array_equal(times, [train_times[-1], *test_times])
            with np.load(replay / "test.npz") as archive:
                self.assertEqual(set(archive.files), {"X", "times"})
                np.testing.assert_array_equal(archive["X"], [1, 2, 3, 4])

    def test_neural_replay_saves_aligned_predictions_and_all_fold_checkpoints(self):
        times = np.array(["2024061600", "2024061601", "2024061603", "2024070100"])
        predictions = np.array([[50, 280, 0, 1], [60, 281, 1, 2], [70, 282, 2, 3], [80, 283, 3, 4]])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoints = []
            for fold in range(2):
                checkpoint = root / f"direct_fold{fold}.pt"
                checkpoint.write_bytes(f"state {fold}".encode())
                checkpoints.append(checkpoint)
            argv = [
                "evaluate_v5", "--family", "direct", "--inner-folds", "2",
                "--direct-wind-gfs-anchor", "--direct-gradient-loss", "--direct-seed", "2026",
                "--direct-base-dim", "96", "--outer-gfs-lookahead",
                "--block-start", "2024061600", "--output-dir", directory,
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(sys, "path", sys.path.copy()),
                patch.dict(os.environ),
                patch("train.evaluate_v5.materialize_modules"),
                patch("train.evaluate_v5.prepare_replay", return_value=(None, None, times)),
                patch("train.evaluate_v5.neural_predictions", return_value=(predictions, checkpoints)) as train,
            ):
                main()
            train.assert_called_once_with(
                "direct", 2, direct_recency=False, wind_gfs_anchor=False,
                wind_no_speed_loss=False, dayseq_train_stride=3, direct_wind_gfs_anchor=True,
                wind_recent_climatology=False, wind_gradient_loss=False, wind_wide_dilation=False,
                wind_trailing_memory=False, wind_high_speed_v_loss=False, direct_narrow=False,
                direct_gradient_loss=True,
                direct_wide=False,
                wind_wide=False,
                wind_coarse_loss=False,
                direct_seed=2026,
                direct_base_dim=96,
            )
            with np.load(root / "2024061600.npz") as archive:
                np.testing.assert_array_equal(archive["times"], times[[0, 2]])
                np.testing.assert_array_equal(archive["predictions"], predictions[[0, 2]])
            with ZipFile(root / "2024061600.zip") as bundle:
                self.assertEqual(bundle.namelist(), [checkpoint.name for checkpoint in checkpoints])
                for checkpoint in checkpoints:
                    self.assertEqual(bundle.read(checkpoint.name), checkpoint.read_bytes())

    def test_mos_weights_use_elevation_and_hour_with_global_fallback(self):
        hours = np.repeat([0, 3], 8)
        elevation = np.array([[1200, 3000, 4600]])
        local = np.zeros((len(hours), 1, 3, 4))
        kernel = np.ones_like(local)
        truth = np.zeros_like(local)
        truth[:8, :, 0] = 1
        truth[8:, :, 2] = 1
        weights = stratified_kernel_weights(kernel, local, truth, hours, elevation, np.full(4, 0.5))
        np.testing.assert_allclose(weights[0, 0, :, 0], [0.75, 0.25, 0.25])
        np.testing.assert_allclose(weights[1, 0, :, 0], [0.25, 0.25, 0.75])
        np.testing.assert_allclose(weights[2, 0, :, 0], 0.5)

    def test_replay_never_exposes_outer_targets_to_training(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            replay = root / "replay"
            source.mkdir()
            replay.mkdir()
            times = np.array([
                "2024060900", "2024061200", "2024061521", "2024061600", "2024061603", "2024061700",
            ])
            values = np.arange(len(times))
            np.savez(source / "train.npz", X=values, Y=values + 100, times=times)
            np.savez(source / "static.npz", elevations=[100])

            train_times, train_truth, holdout_times = prepare_replay(
                source, replay, "2024061600", "2024061700"
            )
            np.testing.assert_array_equal(train_times, times[:3])
            np.testing.assert_array_equal(train_truth, [100, 101, 102])
            np.testing.assert_array_equal(holdout_times, times[2:5])
            with np.load(replay / "train.npz") as training, np.load(replay / "test.npz") as test:
                np.testing.assert_array_equal(training["Y"], [100, 101, 102])
                np.testing.assert_array_equal(test["X"], [2, 3, 4])
                self.assertNotIn("Y", test.files)

            _, recent_truth, recent_context = prepare_replay(
                source, replay, "2024061600", "2024061700", history_days=1
            )
            np.testing.assert_array_equal(recent_truth, [102])
            np.testing.assert_array_equal(recent_context, holdout_times)

            _, _, trailing_context = prepare_replay(
                source, replay, "2024061600", "2024061700", context_hours=168
            )
            np.testing.assert_array_equal(trailing_context, times[:5])
            with np.load(replay / "test.npz") as test:
                self.assertNotIn("Y", test.files)

            _, fit_truth, extended_context = prepare_replay(
                source, replay, "2024061600", "2024061700", lookahead_hours=84
            )
            np.testing.assert_array_equal(fit_truth, [100, 101, 102])
            np.testing.assert_array_equal(extended_context, times[2:])
            with np.load(replay / "test.npz") as test:
                self.assertNotIn("Y", test.files)

    def test_materializes_only_python_module_cells_and_rejects_path_escape(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            notebook = root / "notebook.ipynb"
            cells = [
                {"cell_type": "code", "source": ["!pip install package\n"]},
                {"cell_type": "markdown", "source": ["%%writefile src/not_python.py\n"]},
                {"cell_type": "code", "source": ["%%writefile src/model.py\n", "MODEL = 1\n"]},
            ]
            notebook.write_text(json.dumps({"cells": cells}), encoding="utf-8")
            materialize_modules(notebook, root)
            self.assertEqual((root / "src/model.py").read_text(), "MODEL = 1\n")
            self.assertFalse((root / "src/not_python.py").exists())

            cells.append({"cell_type": "code", "source": ["%%writefile src/../../escape.py\n"]})
            notebook.write_text(json.dumps({"cells": cells}), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "module path"):
                materialize_modules(notebook, root / "other-workspace")
