"""Validate a per-cell calibration of GFS anomalies against the official WRF data."""

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator


VARIABLES = ("RH", "T", "U", "V")
KAGGLE_CLIMATOLOGY_RMSE = np.array([25.360, 2.0652, 2.6776, 2.0876])
TRAIN_CUTOFF = "2024061600"
ROLLING_BOUNDARIES = (
    "2024042100", "2024050500", "2024051900", "2024060200", TRAIN_CUTOFF, "2024070100"
)


def utc_hours(times):
    return np.array([int(timestamp[-2:]) for timestamp in times])


def validation_rows(times, cutoff):
    return (times >= cutoff) & (utc_hours(times) % 3 == 0)


def split_rows(times, start, end):
    return times < start, validation_rows(times, start) & (times < end)


def forecast_series(data_dir, *, include_test=False):
    """Keep WRF on its original, labeled axis even when appending test GFS."""
    with np.load(data_dir / "train.npz") as archive:
        times, raw, truth = archive["times"], archive["X"], archive["Y"]
    if not include_test:
        return times, raw, truth, None
    with np.load(data_dir / "test.npz") as archive:
        test_times, test_gfs = archive["times"], archive["X"]
    if (not len(times) or not len(test_times) or len(test_gfs) != len(test_times)
            or len(times) != len(raw) or len(times) != len(truth)
            or times[-1] >= test_times[0] or np.any(times[1:] <= times[:-1])
            or np.any(test_times[1:] <= test_times[:-1])):
        raise ValueError("Expected ordered, disjoint training and official test series.")
    end = datetime.strptime(test_times[-1], "%Y%m%d%H") + timedelta(hours=1)
    return (np.concatenate((times, test_times)), np.concatenate((raw, test_gfs)), truth,
            (str(test_times[0]), end.strftime("%Y%m%d%H")))


def interpolate_gfs(values, grid, batch_size=64):
    """Use the supplied coordinates so the result follows the WRF row order."""
    latitude, longitude = np.meshgrid(
        grid["wrf_lats"], grid["wrf_lons"], indexing="ij"
    )
    points = np.stack((latitude, longitude), axis=-1)
    result = np.empty((len(values), *latitude.shape, values.shape[-1]), dtype=np.float32)
    for start in range(0, len(values), batch_size):
        batch = values[start:start + batch_size]
        interpolator = RegularGridInterpolator(
            (grid["gfs_lats"], grid["gfs_lons"]), np.moveaxis(batch, 0, 2)
        )
        result[start:start + len(batch)] = np.moveaxis(interpolator(points), 2, 0)
    return result


def hourly_climatology(values, hours):
    climatology = np.empty((24, *values.shape[1:]), dtype=values.dtype)
    for hour in range(24):
        samples = values[hours == hour]
        if not len(samples):
            raise ValueError(f"Training data has no observations at {hour:02d}:00 UTC.")
        climatology[hour] = samples.mean(axis=0)
    return climatology


def fit_calibration(gfs, wrf, hours):
    gfs_mean = hourly_climatology(gfs, hours)
    wrf_mean = hourly_climatology(wrf, hours)
    gfs_anomaly = gfs - gfs_mean[hours]
    wrf_anomaly = wrf - wrf_mean[hours]
    cross_product = np.einsum("tijv,tijv->ijv", gfs_anomaly, wrf_anomaly, dtype=np.float64)
    sum_squares = np.einsum("tijv,tijv->ijv", gfs_anomaly, gfs_anomaly, dtype=np.float64)
    slope = np.divide(
        cross_product, sum_squares, out=np.zeros_like(wrf_mean[0]), where=sum_squares > 0
    )
    return gfs_mean, wrf_mean, slope


def predict(gfs, hours, calibration):
    gfs_mean, wrf_mean, slope = calibration
    return apply_calibration(gfs, gfs_mean[hours], wrf_mean[hours], slope)


def apply_calibration(gfs, gfs_mean, wrf_mean, slope):
    result = wrf_mean + slope * (gfs - gfs_mean)
    np.clip(result[..., 0], 0, 100, out=result[..., 0])
    return result


def score_errors(spatial_mse):
    rmse = np.sqrt(spatial_mse.mean(axis=0))
    score = 1 - np.mean(rmse / KAGGLE_CLIMATOLOGY_RMSE)
    return score, rmse


def print_metrics(errors):
    print(f"{'Model':<20} {'Skill':>8} " + " ".join(f"{name:>8}" for name in VARIABLES))
    for label, spatial_mse in errors.items():
        score, rmse = score_errors(spatial_mse)
        print(f"{label:<20} {score:>8.5f} " + " ".join(f"{value:>8.4f}" for value in rmse))


def load_fold_predictions(path, expected_times, expected_shape):
    with np.load(path) as archive:
        if not {"times", "predictions"}.issubset(archive.files):
            raise ValueError(f"{path}: expected times and predictions arrays.")
        times, predictions = archive["times"], archive["predictions"]
    if not np.array_equal(times, expected_times):
        raise ValueError(f"{path}: timestamps must match the evaluated UTC rows in order.")
    if predictions.shape != expected_shape:
        raise ValueError(f"{path}: prediction shape must be {expected_shape}.")
    if predictions.dtype.kind not in "fiu" or not np.isfinite(predictions).all():
        raise ValueError(f"{path}: predictions must be finite real numbers.")
    if np.any((predictions[..., 0] < 0) | (predictions[..., 0] > 100)):
        raise ValueError(f"{path}: RH must be between 0 and 100.")
    if np.any(predictions[..., 1] <= 0):
        raise ValueError(f"{path}: temperature in Kelvin must be positive.")
    return predictions.astype(np.float64, copy=False)


def evaluate_fold(gfs, wrf, times, start, end, *, rolling, comparisons, mean_of=None):
    training, validation = split_rows(times, start, end)
    if not training.any() or not validation.any():
        raise ValueError(f"Empty training or validation set for {start}–{end}.")

    calibration = fit_calibration(gfs[training], wrf[training], utc_hours(times[training]))
    hours = utc_hours(times[validation])
    raw_gfs = gfs[validation]
    truth = wrf[validation]
    gfs_mean, wrf_mean, _ = calibration
    climatology = wrf_mean[hours]
    predictions = {"WRF climatology": climatology, "Interpolated GFS": raw_gfs}
    if rolling:
        predictions["Bias-corrected GFS"] = apply_calibration(raw_gfs, gfs_mean[hours], climatology, 1)
    predictions["Calibrated GFS"] = predict(raw_gfs, hours, calibration)
    directories = list(comparisons)
    if mean_of is not None:
        first, second = mean_of
        if first.resolve() == second.resolve():
            raise ValueError("The fixed mean requires two distinct model directories.")
        directories.extend(directory for directory in mean_of if directory not in comparisons)
    for directory in directories:
        name = directory.name
        if not name or name in predictions or name == "Fixed 50/50 mean":
            raise ValueError(f"Each comparison needs a distinct directory name: {directory}.")
        path = directory / f"{start}.npz"
        predictions[name] = load_fold_predictions(path, times[validation], truth.shape)
    if mean_of is not None:
        predictions["Fixed 50/50 mean"] = 0.5 * (predictions[first.name] + predictions[second.name])
    errors = {
        name: np.mean((values - truth) ** 2, axis=(1, 2), dtype=np.float64)
        for name, values in predictions.items()
    }
    print(f"\nUTC: [{start}, {end}) | train: {training.sum()} | validation: {validation.sum()}")
    print_metrics(errors)
    return errors


def evaluate(data_dir, cutoff, *, rolling=False, comparisons=(), mean_of=None):
    with np.load(data_dir / "train.npz") as dataset, np.load(data_dir / "static.npz") as static:
        gfs, wrf, times = (dataset[name] for name in ("X", "Y", "times"))
        grid = {name: static[name] for name in ("gfs_lats", "gfs_lons", "wrf_lats", "wrf_lons")}
        if tuple(static["vars"]) != VARIABLES:
            raise ValueError(f"Expected variables in this order: {', '.join(VARIABLES)}.")

    if not len(times) or len(gfs) != len(wrf) or len(gfs) != len(times):
        raise ValueError("Expected matching, non-empty time axes.")
    if np.any(times[1:] <= times[:-1]):
        raise ValueError("Expected matching time axes with strictly increasing timestamps.")
    if not np.isfinite(gfs).all() or not np.isfinite(wrf).all():
        raise ValueError("GFS and WRF values must be finite.")

    print("Validation uses 00/03/06/09/12/15/18/21 UTC and fixed Kaggle RMSE denominators.")
    interpolated = interpolate_gfs(gfs, grid)
    last_hour = datetime.strptime(times[-1], "%Y%m%d%H")
    data_end = (last_hour + timedelta(hours=1)).strftime("%Y%m%d%H")
    boundaries = ROLLING_BOUNDARIES if rolling else (cutoff, data_end)
    folds = [
        evaluate_fold(
            interpolated, wrf, times, start, end,
            rolling=rolling, comparisons=comparisons, mean_of=mean_of,
        )
        for start, end in zip(boundaries, boundaries[1:])
    ]
    if rolling:
        pooled = {name: np.concatenate([fold[name] for fold in folds]) for name in folds[0]}
        print(f"\nPooled held-out errors | validation: {len(pooled['Calibrated GFS'])}")
        print_metrics(pooled)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--validation-start", default=TRAIN_CUTOFF, metavar="YYYYMMDDHH",
        help="First UTC hour for validation; defaults to %(default)s.",
    )
    modes.add_argument("--rolling", action="store_true", help="Evaluate five fixed chronological blocks.")
    parser.add_argument(
        "--compare", action="append", type=Path, default=[], metavar="DIR",
        help="Score DIR/<block-start>.npz against the same validation rows; repeat for other models.",
    )
    parser.add_argument(
        "--mean-of", nargs=2, type=Path, metavar=("DIR_A", "DIR_B"),
        help="Score two aligned models and their fixed 50/50 mean.",
    )
    args = parser.parse_args()
    try:
        cutoff = datetime.strptime(args.validation_start, "%Y%m%d%H")
        if cutoff.strftime("%Y%m%d%H") != args.validation_start:
            raise ValueError("The validation start must use YYYYMMDDHH.")
        evaluate(
            args.data_dir, args.validation_start, rolling=args.rolling,
            comparisons=args.compare, mean_of=args.mean_of,
        )
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
