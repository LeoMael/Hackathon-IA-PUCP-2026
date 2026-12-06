"""Replay the E250 downscaler and optionally write a validated official-test CSV."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from train.calibracion_gfs import (
    ROLLING_BOUNDARIES, forecast_series, load_fold_predictions, score_errors, split_rows, utc_hours,
)
from train.cycle_smoother import smooth_forecast
from train.predict_e203 import save_fold, write_validated_csv
from train.run_v5_reference import DATA_FILES, file_sha256, write_manifest
from train.scale_blend import ScaleBlend


def metrics(errors):
    skill, rmse = score_errors(errors)
    return {"hours": len(errors), "skill": float(skill), "rmse_rh_t_u_v": rmse.tolist()}


def run(data_dir, base_dir, destination, *, official_test=False):
    if destination.exists():
        raise FileExistsError(f"Choose a new run directory: {destination}")
    destination.parent.mkdir(exist_ok=True, parents=True)
    times, raw, truth, test_period = forecast_series(data_dir, include_test=official_test)
    with np.load(data_dir / "static.npz") as archive:
        grid = {key: archive[key] for key in ("wrf_lats", "wrf_lons", "gfs_lats", "gfs_lons")}
    periods = list(zip(ROLLING_BOUNDARIES, ROLLING_BOUNDARIES[1:]))
    if test_period:
        periods.append(test_period)
    history = ScaleBlend()
    report = {"model": "E250", "blocks": {}, "base_sha256": {}}
    errors, baselines, hours = [], [], []
    with TemporaryDirectory(dir=destination.parent) as work:
        staging = Path(work) / "result"
        staging.mkdir()
        for i, (start, end) in enumerate(periods):
            train, query = split_rows(times, start, end)
            stamps = times[query]
            active = utc_hours(stamps) != 0
            is_test = (start, end) == test_period
            if is_test:
                folder = base_dir / "e232-kaggle" / "e232"
            else:
                folder = base_dir / ("e232-aligned" if i else "e186-aligned")
            path = folder / f"{start}.npz"
            base = load_fold_predictions(path, stamps, (len(stamps), *truth.shape[1:]))
            report["base_sha256"][start] = file_sha256(path)
            context = times < end
            # Only historical WRF enters either state estimator.
            prior = truth[:int(train.sum())]
            a, b = cycle_experts(raw[context], times[context], prior, grid)
            forecast = base.copy()
            forecast[active] = history.predict(base[active], a, b, stamps[active])
            np.clip(forecast[..., 0], 0, 100, out=forecast[..., 0])
            if i:
                file = staging / "predictions" / path.name
                save_fold(file, stamps, forecast)
                forecast = load_fold_predictions(file, stamps, base.shape)
            if is_test:
                if len(stamps) != 264 or forecast.shape[1:] != (70, 35, 4):
                    raise ValueError("Unexpected official-test geometry.")
                name = "submission_e250.csv"
                csv_path, rows = write_validated_csv(forecast, times[len(truth):], data_dir, Path(work), name)
                csv_path.rename(staging / name)
                report.update(csv=name, csv_rows=rows, csv_sha256=file_sha256(staging / name))
                break
            # Score and update weights only after the block has been predicted.
            actual = truth[np.flatnonzero(query)]
            if i:
                errors.append(((forecast - actual)**2).mean(axis=(1, 2)))
                baselines.append(((base - actual)**2).mean(axis=(1, 2)))
                hours.append(utc_hours(stamps))
                report["blocks"][start] = metrics(errors[-1])
                print(start, report["blocks"][start], flush=True)
            history.observe(base[active], a, b, actual[active], stamps[active])

        error, control = np.concatenate(errors), np.concatenate(baselines)
        report.update(pooled=metrics(error), control=metrics(control))
        if len(error) != 439 or abs(report["control"]["skill"] - .506358737) > 1.e-6:
            raise ValueError(f"E232 historical control not reproduced: {report['control']}")
        if abs(report["pooled"]["skill"] - .512070232) > 1.e-6:
            raise ValueError(f"E250 did not reproduce the selected recipe: {report['pooled']}")
        utc = np.concatenate(hours)
        report["utc"] = {str(h): {"e250": metrics(error[utc == h]), "e232": metrics(control[utc == h])}
                         for h in np.unique(utc)}
        report["data_sha256"] = {f: file_sha256(data_dir / f) for f in DATA_FILES
                                 if official_test or f in ("train.npz", "static.npz")}
        write_manifest(staging, report)
        staging.rename(destination)
    print(json.dumps(report["pooled"]))
    return report


def cycle_experts(raw, times, prior, grid):
    inputs = raw, times, prior, grid
    regional = smooth_forecast(*inputs, radius=.50, wrf_rank=44, observation_noise=.28)
    regional_regime = smooth_forecast(*inputs, radius=.50, wrf_rank=44, observation_noise=.38,
                                      continuous=False, regimes=True)
    local = smooth_forecast(*inputs, radius=.35, weather_rank=32, wrf_rank=52, observation_noise=.35)
    local_regime = smooth_forecast(*inputs, radius=.34, weather_rank=36, wrf_rank=52,
                                   observation_noise=.40, regimes=True)
    return .5 * (regional + regional_regime), .5 * (local + local_regime)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--base-dir", type=Path, default=Path("outputs"), help="Root of the E232 replay artifacts.")
    parser.add_argument("--run-dir", type=Path, required=True, help="New directory for dated forecasts and metrics.")
    parser.add_argument("--official-test", action="store_true", help="Also generate the CSV. Does not upload.")
    args = parser.parse_args()
    run(args.data_dir.resolve(), args.base_dir.resolve(), args.run_dir.resolve(), official_test=args.official_test)
