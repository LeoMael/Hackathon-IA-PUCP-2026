import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from train.daily_transfer import daily_fields, HistoricalBlend
from train.ensemble_residual import evaluate


class DailyTransferTests(unittest.TestCase):
    def test_missing_hours_use_nearest_observation_from_same_day(self):
        times = np.array(["2024040121", "2024040203", "2024040209"])
        raw = np.array([100., 3., 9.], dtype=np.float32)[:, None, None, None]
        fields = daily_fields(raw, times)
        np.testing.assert_array_equal(fields[:, 0, 0, 0, 2], [100., 3., 3.])
        np.testing.assert_array_equal(fields[:, 0, 0, 0, 1], [0., 0., 6.])
        np.testing.assert_array_equal(fields[:, 0, 0, 0, 3], [100., 6.75, 6.75])

    def test_blend_uses_only_previously_observed_errors(self):
        history = HistoricalBlend()
        base = np.zeros((2, 2, 2, 4))
        expert = base + np.array([1., 1., 1., 0.])
        truth = base + np.array([1., -1., .5, 1.])
        np.testing.assert_allclose(history.weights(), [.35] * 4)
        history.observe(base, expert, truth)
        np.testing.assert_allclose(history.weights(), [.87, .07, .47, .35])

    def test_export_is_invariant_to_scored_block_labels(self):
        for preset in ("e203", "e232"):
            with self.subTest(preset=preset):
                self.check_blind_forecast(preset)

    def check_blind_forecast(self, preset):
        days = ["20240614", "20240615", "20240616"]
        times = np.array([f"{day}{h:02d}" for day in days for h in range(24)])
        rng = np.random.default_rng(42)
        raw = (rng.normal(size=(72, 2, 2, 4)) + [50, 280, 0, 0]).astype(np.float32)
        truth = raw.mean(axis=(1, 2), keepdims=True)
        with TemporaryDirectory() as directory:
            root = Path(directory)
            np.savez(root / "static.npz", wrf_lats=[.5], wrf_lons=[.5], gfs_lats=[1, 0], gfs_lons=[0, 1])
            for offset, day in enumerate(days[1:], start=1):
                block = slice(offset * 24, (offset + 1) * 24, 3)
                np.savez(root / f"{day}00.npz", times=times[block], predictions=truth[block] + 1)
            predictions = []
            for perturbation in (0., 10.):
                labels = truth.copy()
                labels[48:] += perturbation
                np.savez(root / "train.npz", times=times, X=raw, Y=labels)
                with patch("train.ensemble_residual.ROLLING_BOUNDARIES", ("2024061500", "2024061600", "2024061700")):
                    evaluate(root, root, root, root, root, prediction_dir=root / "selected", preset=preset)
                with np.load(root / "selected/2024061600.npz") as archive:
                    np.testing.assert_array_equal(archive["times"], times[48::3])
                    predictions.append(archive["predictions"])
            np.testing.assert_array_equal(predictions[0], predictions[1])
            if preset == "e203":
                np.testing.assert_array_equal(predictions[0][0], (truth + 1)[48])

            # The same block as a genuinely unlabeled test, not a perturbed holdout.
            np.savez(root / "train.npz", times=times[:48], X=raw[:48], Y=truth[:48])
            np.savez(root / "test.npz", times=times[48:], X=raw[48:])
            for name in ("mos", "direct", "wind", "e186"):
                (root / name).mkdir()
                (root / name / "2024061600.npz").symlink_to(root / "2024061600.npz")
            with patch("train.ensemble_residual.ROLLING_BOUNDARIES", ("2024061500", "2024061600")):
                stamps, blind, scores = evaluate(root, root, root, root, root, test_dir=root, preset=preset)
            np.testing.assert_array_equal(stamps, times[48::3])
            np.testing.assert_array_equal(predictions[0], blind)
            self.assertEqual(scores, {})
