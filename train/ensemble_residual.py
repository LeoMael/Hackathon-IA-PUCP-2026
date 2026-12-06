"""Replay the selected GFS downscaler and its controls on chronological WRF blocks."""

import argparse
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from train.calibracion_gfs import (
    ROLLING_BOUNDARIES, forecast_series, hourly_climatology, interpolate_gfs, load_fold_predictions,
    print_metrics, split_rows, utc_hours,
)
from train.daily_transfer import HistoricalBlend, daily_fields, trajectory_experts
from train.initial_tendency import midnight_forecast
from train.scale_blend import ScaleBlend


SELECTED_PRESET = "e232"
PRESETS = ("e194", "e202", "e203", "e204", "e232")


def forecast_features(ensemble, mos, direct, wind, gfs, climatology, times):
    height, width = ensemble.shape[1:3]
    timestamps = [datetime.strptime(stamp, "%Y%m%d%H") for stamp in times]
    index = {timestamp: row for row, timestamp in enumerate(timestamps)}
    step = timedelta(hours=3)
    prior = [index.get(timestamp - step, row) for row, timestamp in enumerate(timestamps)]
    following = [index.get(timestamp + step, row) for row, timestamp in enumerate(timestamps)]
    padded = np.pad(ensemble, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="edge")
    neighborhood = sum(padded[:, y:y + height, x:x + width] for x in range(3) for y in range(3)) / 9
    phase = utc_hours(times)[:, None, None] * (np.pi / 12)
    common = (
        ensemble - climatology, direct - ensemble, mos - ensemble, gfs - ensemble,
        ensemble - neighborhood, ensemble - ensemble[prior], ensemble[following] - ensemble,
    )
    harmonics = (np.sin(phase), np.cos(phase), np.sin(2 * phase), np.cos(2 * phase))
    specialist = wind - ensemble
    features = []
    for component in range(4):
        channels = [field[..., component] for field in common]
        if component >= 2:
            channels.append(specialist[..., component])
        features.append(np.stack(np.broadcast_arrays(*channels, *harmonics), axis=-1).astype(np.float32))
    return features


def fit_ridge(features, residual):
    x = features.reshape(-1, features.shape[-1]).astype(np.float64)
    y = residual.ravel()
    mean = x.mean(axis=0)
    scale = x.std(axis=0).clip(min=1e-6)
    x = (x - mean) / scale
    bias = y.mean()
    penalty = 0.5 * len(x) * np.eye(x.shape[-1])
    beta = np.linalg.solve(x.T @ x + penalty, x.T @ (y - bias)) / scale
    return beta, bias - mean @ beta


def residual_zones(height, width):
    return [
        (slice(row[0], row[-1] + 1), slice(col[0], col[-1] + 1))
        for row in np.array_split(np.arange(height), min(5, height))
        for col in np.array_split(np.arange(width), min(3, width))
    ]


def evaluate(data_dir, ensemble_dir, mos_dir, direct_dir, wind_dir, *, prediction_dir=None, preset=SELECTED_PRESET,
             test_dir=None):
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset: {preset}.")
    if prediction_dir is not None:
        if prediction_dir.resolve() in {path.resolve() for path in (ensemble_dir, mos_dir, direct_dir, wind_dir)}:
            raise ValueError("Export predictions to a directory distinct from the inputs.")
        prediction_dir.mkdir(parents=True, exist_ok=True)
    times, raw, truth, test_period = forecast_series(data_dir, include_test=test_dir is not None)
    with np.load(data_dir / "static.npz") as static:
        grid = {key: static[key] for key in ("gfs_lats", "gfs_lons", "wrf_lats", "wrf_lons")}
        gfs = interpolate_gfs(raw, grid)
    zones = residual_zones(*truth.shape[1:3])
    previous_features, previous_residuals = [], []
    pooled = {"E186": [], "E194": []}
    use_trajectory = preset != "e194"
    if use_trajectory:
        pooled[preset.upper()] = []
        trajectory = daily_fields(raw, times, surface_memory=preset == "e204")
        blend = HistoricalBlend()
        scale_blend = ScaleBlend() if preset == "e232" else None
        hours = utc_hours(times)
        # These fits contain only entire days strictly before each midnight boundary.
        hourly_history = preset not in ("e202", "e204")
        training_hours = hours != 0 if hourly_history else (hours != 0) & (hours % 3 == 0)

    periods = list(zip(ROLLING_BOUNDARIES, ROLLING_BOUNDARIES[1:]))
    if test_period:
        if test_period[0] < ROLLING_BOUNDARIES[-1]:
            raise ValueError("The official test must follow the historical replay.")
        periods.append(test_period)
    for start, end in periods:
        is_test = (start, end) == test_period
        history, validation = split_rows(times, start, end)
        fit = np.flatnonzero(history)
        stamps = times[validation]
        shape = (len(stamps), *truth.shape[1:])
        utc = utc_hours(stamps)

        def load(path, name):
            directory = test_dir / name if is_test else path
            return load_fold_predictions(directory / f"{start}.npz", stamps, shape)

        forecast = load(ensemble_dir, "e186")
        climatology = hourly_climatology(truth[fit], utc_hours(times[fit]))[utc]
        features = forecast_features(forecast, load(mos_dir, "mos"), load(direct_dir, "direct"),
                                    load(wind_dir, "wind"), gfs[validation], climatology, stamps)
        daytime = utc != 0
        revised = forecast.copy()
        if previous_features:
            past_y = np.concatenate(previous_residuals)
            for component, current in enumerate(features):
                past_x = np.concatenate([block[component] for block in previous_features])
                global_beta, global_bias = fit_ridge(past_x, past_y[..., component])
                for row, col in zones:
                    local_beta, local_bias = fit_ridge(past_x[:, row, col], past_y[:, row, col, component])
                    beta = 0.5 * (global_beta + local_beta)
                    bias = 0.5 * (global_bias + local_bias)
                    correction = current[daytime, row, col] @ beta + bias
                    revised[daytime, row, col, component] += 0.5 * correction
            np.clip(revised[..., 0], 0, 100, out=revised[..., 0])
        predictions = {"E186": forecast, "E194": revised}
        selected = revised
        if use_trajectory and daytime.any():
            training = fit[training_hours[fit]]
            rows = np.r_[training, np.flatnonzero(validation & (hours != 0))]
            direct, conditional = trajectory_experts(
                trajectory[rows], times[rows], gfs[rows], truth[training], grid, zones,
                noise_scale=3. if hourly_history else 1.,
                learn_bias_patterns=preset == "e232",
            )
            expert = .5 * (direct + conditional)
            selected = revised.copy()
            if scale_blend is not None:
                selected[daytime] = scale_blend.predict(revised[daytime], direct, conditional, stamps[daytime])
            else:
                selected[daytime] += blend.weights() * (expert - revised[daytime])
            np.clip(selected[..., 0], 0, 100, out=selected[..., 0])
        if preset == "e232" and np.any(utc == 0):
            context = times < end
            initial = midnight_forecast(raw[context], times[context], truth[fit], grid)
            selected = selected.copy()
            selected[utc == 0] = .25 * revised[utc == 0] + .75 * initial
            np.clip(selected[..., 0], 0, 100, out=selected[..., 0])
        if is_test:
            return stamps, selected, {name: np.concatenate(blocks) for name, blocks in pooled.items() if blocks}
        actual = truth[np.flatnonzero(validation)]
        if use_trajectory:
            predictions[preset.upper()] = selected
        if previous_features:
            if prediction_dir is not None:
                with TemporaryDirectory(dir=prediction_dir) as directory:
                    archive = Path(directory) / f"{start}.npz"
                    np.savez_compressed(archive, times=stamps, predictions=selected)
                    archive.replace(prediction_dir / archive.name)
            print(f"\nUTC: [{start}, {end}) | scored hours: {len(stamps)}")
            errors = {}
            for name, prediction in predictions.items():
                errors[name] = np.mean((prediction - actual) ** 2, axis=(1, 2), dtype=np.float64)
                pooled[name].append(errors[name])
            print_metrics(errors)

        # Record this block only after completing its prediction.
        if daytime.any():
            previous_features.append([channel[daytime] for channel in features])
            previous_residuals.append((actual - forecast)[daytime])
            if use_trajectory:
                if scale_blend is None:
                    blend.observe(revised[daytime], expert, actual[daytime])
                else:
                    scale_blend.observe(revised[daytime], direct, conditional, actual[daytime], stamps[daytime])

    print("\nPooled evaluation:")
    errors = {name: np.concatenate(blocks) for name, blocks in pooled.items()}
    print_metrics(errors)
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--ensemble-dir", type=Path, default=Path("outputs/e186-aligned"))
    parser.add_argument("--preset", choices=PRESETS, default=SELECTED_PRESET, help=f"Default: {SELECTED_PRESET}.")
    parser.add_argument("--prediction-dir", type=Path, help="Export the selected forecast for each scored block.")
    parser.add_argument("--mos-dir", type=Path, default=Path("outputs/e168-mos-history"))
    parser.add_argument("--direct-dir", type=Path, default=Path("outputs/v5-direct-2fold-width80"))
    parser.add_argument("--wind-dir", type=Path, default=Path("outputs/v5-wind-2fold"))
    args = parser.parse_args()
    try:
        evaluate(args.data_dir, args.ensemble_dir, args.mos_dir, args.direct_dir, args.wind_dir,
                 prediction_dir=args.prediction_dir, preset=args.preset)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
