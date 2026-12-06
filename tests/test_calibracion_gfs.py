import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from train.calibracion_gfs import (
    evaluate_fold,
    fit_calibration,
    interpolate_gfs,
    load_fold_predictions,
    predict,
    score_errors,
    split_rows,
    validation_rows,
)


class CalibrationTests(unittest.TestCase):
    def test_interpolation_preserves_values_and_south_first_orientation(self):
        gfs = np.array([[[[12], [14]], [[2], [4]]]], dtype=np.float32)
        grid = {
            "gfs_lats": [1, 0],
            "gfs_lons": [0, 1],
            "wrf_lats": [0, 0.5, 1],
            "wrf_lons": [0.5],
        }
        result = interpolate_gfs(gfs, grid)
        np.testing.assert_allclose(result[0, :, 0, 0], [3, 8, 13])

    def test_predicts_anomaly_from_training_and_handles_constant_predictor(self):
        hours = np.tile(np.arange(24), 2)
        anomalies = np.repeat([-1.0, 1.0], 24)
        gfs = np.stack([hours + anomalies, hours], axis=-1)[:, None, None, :]
        target = np.stack([2 * hours + 3 * anomalies, 10 + hours], axis=-1)
        calibration = fit_calibration(gfs, target[:, None, None, :], hours)

        held_out = np.array([[[[10.0, 30.0]]]])
        result = predict(held_out, np.array([7]), calibration)
        np.testing.assert_allclose(result, [[[[23.0, 17.0]]]])

    def test_only_official_evaluation_hours_are_selected_after_the_cutoff(self):
        times = np.array(["2024061521", "2024061600", "2024061601", "2024061603"])
        result = validation_rows(times, "2024061600")
        np.testing.assert_array_equal(result, [False, True, False, True])

    def test_prediction_bounds_relative_humidity_without_changing_other_variables(self):
        means = np.zeros((24, 1, 1, 4))
        calibration = (means, means, np.ones((1, 1, 4)))
        gfs = np.array([[[[-12, 270, -2, 3]]], [[[110, 290, 2, -3]]]])
        result = predict(gfs, np.array([0, 3]), calibration)
        np.testing.assert_array_equal(result[:, 0, 0, 0], [0, 100])
        np.testing.assert_array_equal(result[..., 1:], gfs[..., 1:])

    def test_fold_excludes_future_rows_and_keeps_training_hours_before_start(self):
        times = np.array([
            "2024061523", "2024061600", "2024061601", "2024061621", "2024061700"
        ])
        train, validation = split_rows(times, "2024061600", "2024061700")
        np.testing.assert_array_equal(train, [True, False, False, False, False])
        np.testing.assert_array_equal(validation, [False, True, False, True, False])

    def test_skill_uses_fixed_denominators_and_pools_squared_errors(self):
        squared_errors = np.square([25.360, 2.0652, 2.6776, 2.0876])
        errors = np.stack([np.zeros(4), 2 * squared_errors])
        score, rmse = score_errors(errors)
        self.assertAlmostEqual(score, 0.0)
        np.testing.assert_allclose(rmse, [25.360, 2.0652, 2.6776, 2.0876])

    def test_external_predictions_require_aligned_timestamps_shape_and_values(self):
        times = np.array(["2024061600", "2024061603"])
        predictions = np.zeros((2, 1, 1, 4))
        predictions[..., 1] = 280
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "fold.npz"
            np.savez(path, times=times, predictions=predictions)
            np.testing.assert_array_equal(
                load_fold_predictions(path, times, predictions.shape), predictions
            )
            for wrong_times, wrong_values, message in (
                (times[::-1], predictions, "timestamps"),
                (times, predictions[:, 0], "shape"),
                (times, predictions * np.nan, "finite"),
            ):
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                    np.savez(path, times=wrong_times, predictions=wrong_values)
                    load_fold_predictions(path, times, predictions.shape)

    def test_fixed_mean_scores_averaged_predictions_not_averaged_errors(self):
        times = np.array([f"20240615{hour:02d}" for hour in range(24)] + ["2024061600"])
        truth = np.broadcast_to([50.0, 280.0, 0.0, 0.0], (25, 1, 1, 4))
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("above", "below")]
            for path, delta in zip(paths, (1, -1)):
                path.mkdir()
                np.savez(path / "2024061600.npz", times=times[-1:], predictions=truth[-1:] + delta)
            with patch("train.calibracion_gfs.print_metrics"):
                errors = evaluate_fold(
                    truth, truth, times, "2024061600", "2024061603",
                    rolling=False, comparisons=paths, mean_of=paths,
                )
        np.testing.assert_array_equal(errors["Fixed 50/50 mean"], np.zeros((1, 4)))


if __name__ == "__main__":
    unittest.main()
