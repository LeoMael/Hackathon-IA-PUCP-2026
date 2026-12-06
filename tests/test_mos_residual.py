import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from train.calibracion_gfs import ROLLING_BOUNDARIES
from train.mos_residual import ResidualCorrection, analog_bias, evaluate, main, wind_analog_regions, zonal_wind_bias


class ResidualCorrectionTests(unittest.TestCase):
    @patch("train.mos_residual.evaluate")
    def test_e171_preset_preserves_warmup_scoring_and_all_accepted_improvements(self, run):
        main(["--preset", "e171", "--data-dir", "../data"])

        run.assert_called_once_with(
            Path("../data"), Path("outputs/e168-mos-history"), ("2024032500", "2024040700", *ROLLING_BOUNDARIES),
            analog_share=1.0, analog_strength=0.5, raw_analog_blend=False,
            direct_dir=Path("outputs/v5-direct-2fold-width80"), wind_dir=Path("outputs/v5-wind-2fold"),
            score_starts=ROLLING_BOUNDARIES[1:-1], boosted_wind_bias=False,
            zonal_wind_analogs=True, local_linear_analogs=True, ensemble_v_residuals=False,
            initial_hour_specialist=False, exclude_midnight_analogs=False, prediction_dir=None,
        )

    @patch("train.mos_residual.evaluate")
    def test_e171_preset_allows_a_paired_mos_candidate(self, run):
        main(["--preset", "e171", "--mos-dir", "outputs/candidate"])

        self.assertEqual(run.call_args.args[1], Path("outputs/candidate"))
        self.assertEqual(run.call_args.kwargs["score_starts"], ROLLING_BOUNDARIES[1:-1])

    def test_local_linear_analog_bias_accounts_for_the_querys_gfs_difference(self):
        history = np.array([[-1.0], [0.0], [1.0]])
        residuals = 3 * history + 2
        query = np.array([[0.9]])
        hours, past_hours = np.zeros(1), np.zeros(3)
        regional = analog_bias(query, hours, history, past_hours, residuals)
        local = analog_bias(query, hours, history, past_hours, residuals, local_linear=True)
        expected_residual = 3 * query + 2

        self.assertLess(np.abs(local - expected_residual).item(), np.abs(regional - expected_residual).item())
        constant = analog_bias(query, hours, history, past_hours, np.full((3, 1), 2), local_linear=True)
        np.testing.assert_allclose(constant, [[2.0]])

    def test_zonal_analogs_select_local_wind_without_changing_thermodynamics(self):
        gfs = np.zeros((1, 8))
        past_gfs = np.repeat([[0] * 4 + [10] * 4, [10] * 4 + [0] * 4], 24, axis=0)
        past_residuals = np.repeat([np.arange(8), -np.arange(8)], 24, axis=0)
        hours, past_hours = np.zeros(1), np.zeros(48)
        coordinates = np.array([0.0]), np.array([-2.0, 2.0])
        regions = wind_analog_regions(*coordinates, *coordinates)
        regional = analog_bias(gfs, hours, past_gfs, past_hours, past_residuals).reshape(1, 1, 2, 4)
        wind_bias = zonal_wind_bias(gfs, hours, past_gfs, past_hours, past_residuals, regions, regional)

        np.testing.assert_array_equal(wind_bias[..., :2], regional[..., :2])
        np.testing.assert_allclose(wind_bias[..., 2:], [[[[2, 3], [-6, -7]]]])

    def test_new_block_predictions_do_not_use_its_targets(self):
        mos = np.full((2, 1, 1, 4), 50.0)
        calibrated = mos + 4
        model = ResidualCorrection()

        np.testing.assert_array_equal(model.predict(mos, calibrated), mos)
        model.observe(mos, calibrated, mos + 2)
        np.testing.assert_allclose(model.predict(mos, calibrated), mos + 2.5)
        model.observe(mos, calibrated, mos - 2)
        np.testing.assert_allclose(model.predict(mos, calibrated), mos)

    def test_zero_differences_and_physical_humidity_bounds(self):
        mos = np.array([[[[99.0, 280.0, 0.0, 0.0]]]])
        model = ResidualCorrection()
        model.observe(mos, mos, mos + np.array([12.0, 0.0, 0.0, 0.0]))
        np.testing.assert_array_equal(model.predict(mos, mos), [[[[100.0, 280.0, 0.0, 0.0]]]])

    def test_analog_bias_favors_similar_forecasts_and_wraps_midnight(self):
        past_gfs = np.array([[0.0], [0.0], [4.0]])
        past_hours = np.array([23, 11, 23])
        past_residuals = np.array([[3.0], [-3.0], [-3.0]])

        bias = analog_bias(np.array([[0.0]]), np.array([0]), past_gfs, past_hours, past_residuals)

        self.assertGreater(bias.item(), 2.5)

    def test_daytime_analog_history_omits_midnight_but_preserves_alignment(self):
        blocks = ("2024061500", "2024061600", "2024061700")
        replay_times = ["2024061500", "2024061503", "2024061600", "2024061603"]
        times = np.array([f"20240614{hour:02d}" for hour in range(24)] + replay_times)
        truth = np.broadcast_to([50.0, 280.0, 2.0, 2.0], (len(times), 1, 1, 4))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            np.savez(root / "train.npz", times=times, X=np.broadcast_to(truth, (len(times), 2, 2, 4)), Y=truth)
            np.savez(root / "static.npz", gfs_lats=[1, 0], gfs_lons=[0, 1], wrf_lats=[0.5], wrf_lons=[0.5])
            warmup = truth[-4:-2].copy()
            warmup[0, ..., 3] = -8
            warmup[1, ..., 3] = 1
            np.savez(root / "2024061500.npz", times=times[-4:-2], predictions=warmup)
            np.savez(root / "2024061600.npz", times=times[-2:], predictions=truth[-2:])
            with (
                patch("train.mos_residual.analog_bias", wraps=analog_bias) as fit_analogs,
                patch("train.mos_residual.print_metrics"),
            ):
                evaluate(root, root, blocks, analog_share=1.0, exclude_midnight_analogs=True)
            fit_analogs.assert_called_once()
            _, _, fields, hours, residuals = fit_analogs.call_args.args
            self.assertEqual(len(fields), 1)
            np.testing.assert_array_equal(hours, [3])
            np.testing.assert_array_equal(residuals, [[0, 0, 0, 1]])

    def test_selected_neural_blends_keep_prior_residuals_and_exclude_wind_thermodynamics(self):
        blocks = ("2024061500", "2024061600", "2024061700", "2024061800")
        times = np.array([f"20240614{hour:02d}" for hour in range(24)] + list(blocks[:-1]))
        truth = np.broadcast_to([50.0, 280.0, 2.0, 2.0], (len(times), 1, 1, 4))
        mos = truth[-1:].copy()
        mos[..., 2:] = 1.0
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            mos_dir, direct_dir, wind_dir = root / "mos", root / "direct", root / "wind"
            for folder in (mos_dir, direct_dir, wind_dir):
                folder.mkdir()
            np.savez(root / "train.npz", times=times, X=np.broadcast_to(truth, (len(times), 2, 2, 4)), Y=truth)
            np.savez(
                root / "static.npz", gfs_lats=[1, 0], gfs_lons=[0, 1], wrf_lats=[0.5], wrf_lons=[0.5],
                dem=[[1200.0]],
            )
            skipped_mos = mos.copy()
            skipped_mos[..., 2:] = 0.0
            for start, prediction in zip(blocks, (mos, skipped_mos, mos)):
                np.savez(mos_dir / f"{start}.npz", times=[start], predictions=prediction)
            np.savez(direct_dir / "2024061700.npz", times=times[-1:], predictions=truth[-1:])
            wind = np.array([[[[0.0, 250.0, 1.0, 1.0]]]])
            np.savez(wind_dir / "2024061700.npz", times=times[-1:], predictions=wind)
            with patch("train.mos_residual.print_metrics") as print_metrics:
                evaluate(
                    root, mos_dir, blocks,
                    analog_share=1.0, analog_strength=0.5, direct_dir=direct_dir, wind_dir=wind_dir,
                    score_starts=("2024061700",),
                )
            pooled, = print_metrics.call_args.args
            np.testing.assert_allclose(pooled["Direct"], [[0.0, 0.0, 0.0, 0.0]])
            np.testing.assert_allclose(pooled["MOS + Direct"], [[0.0, 0.0, 0.5625, 0.5625]])
            np.testing.assert_allclose(pooled["MOS analog + Direct"], [[0.0, 0.0, 0.5625**2, 0.5625**2]])
            np.testing.assert_allclose(pooled["MOS analog + Direct + wind"], [[0.0, 0.0, 0.171875**2, 0.171875**2]])

            def predict_wind_bias(features, past_features, past_residuals):
                self.assertEqual(sum(len(block) for block in past_features), 2)
                np.testing.assert_array_equal(np.concatenate(past_residuals).reshape(-1, 2), [[1, 1], [2, 2]])
                return np.zeros((*features.shape[:-1], 2))

            with (
                patch("train.mos_residual.fit_wind_bias", side_effect=predict_wind_bias) as fit_wind,
                patch("train.mos_residual.print_metrics") as print_metrics,
            ):
                evaluate(
                    root, mos_dir, blocks, analog_share=1.0, analog_strength=0.5,
                    direct_dir=direct_dir, wind_dir=wind_dir, score_starts=("2024061700",),
                    boosted_wind_bias=True,
                )
            fit_wind.assert_called_once()
            pooled, = print_metrics.call_args.args
            np.testing.assert_allclose(pooled["MOS analog + Direct + wind"], [[0.0, 0.0, 0.0390625**2, 0.0390625**2]])

            # Initial warmup has no neural artifacts; the later warmup does.
            np.savez(direct_dir / "2024061600.npz", times=["2024061600"], predictions=truth[-1:])
            np.savez(wind_dir / "2024061600.npz", times=["2024061600"], predictions=wind)
            with (
                patch("train.mos_residual.analog_bias", wraps=analog_bias) as fit_analog,
                patch("train.mos_residual.print_metrics"),
            ):
                evaluate(
                    root, mos_dir, blocks, analog_share=1.0, analog_strength=0.5,
                    direct_dir=direct_dir, wind_dir=wind_dir, score_starts=("2024061700",),
                    ensemble_v_residuals=True,
                )
            fit_analog.assert_called_once()
            np.testing.assert_allclose(fit_analog.call_args.args[-1], [[0, 0, 1, 1], [0, 0, 2, 0.25]])

            with (
                patch("train.mos_residual.predict_initial_utc", return_value=truth[-1:]) as fit_initial,
                patch("train.mos_residual.print_metrics") as print_metrics,
            ):
                evaluate(
                    root, mos_dir, blocks, analog_share=1.0, analog_strength=0.5,
                    direct_dir=direct_dir, wind_dir=wind_dir, score_starts=("2024061700",),
                    ensemble_v_residuals=True, initial_hour_specialist=True, prediction_dir=root / "export",
                )
            fit_initial.assert_called_once()
            _, _, _, _, fit_truth, _ = fit_initial.call_args.args
            np.testing.assert_array_equal(fit_truth, truth[[0, 24, 25]])
            pooled, = print_metrics.call_args.args
            np.testing.assert_array_equal(pooled["MOS analog + Direct + wind"], [[0, 0, 0, 0]])
            with np.load(root / "export" / "2024061700.npz") as exported:
                np.testing.assert_array_equal(exported["times"], ["2024061700"])
                np.testing.assert_array_equal(exported["predictions"], truth[-1:])
