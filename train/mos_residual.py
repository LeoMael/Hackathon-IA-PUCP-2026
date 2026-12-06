"""Measure a conservative correction to v5 MOS using only earlier block errors."""

import argparse
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.distance import cdist

from train.calibracion_gfs import (
    ROLLING_BOUNDARIES, fit_calibration, forecast_series, interpolate_gfs, load_fold_predictions,
    predict, print_metrics, split_rows, utc_hours,
)


class ResidualCorrection:
    """Blend local and global calibration weights; retain one quarter of past bias."""

    def __init__(self):
        self.numerator = 0.0
        self.denominator = 0.0
        self.residual_sum = 0.0
        self.hours = 0

    def predict(self, mos, calibrated):
        if not self.hours:
            return mos

        numerator = self.numerator.sum(axis=(0, 1))
        denominator = self.denominator.sum(axis=(0, 1))
        global_weight = np.clip(
            np.divide(numerator, denominator, out=np.zeros_like(numerator), where=denominator > 0),
            0, 1,
        )
        local_weight = np.clip(
            np.divide(self.numerator, self.denominator, out=np.zeros_like(self.numerator),
                      where=self.denominator > 0),
            0, 1,
        )
        bias = self.residual_sum / self.hours
        result = mos + 0.5 * (global_weight + local_weight) * (calibrated - mos) + 0.25 * bias
        np.clip(result[..., 0], 0, 100, out=result[..., 0])
        return result

    def observe(self, mos, calibrated, truth):
        difference = calibrated - mos
        residual = truth - mos
        self.numerator += np.einsum("tijv,tijv->ijv", difference, residual, dtype=np.float64)
        self.denominator += np.einsum("tijv,tijv->ijv", difference, difference, dtype=np.float64)
        self.residual_sum += residual.sum(axis=0, dtype=np.float64)
        self.hours += len(mos)


def analog_bias(gfs, hours, past_gfs, past_hours, past_residuals, *, spatial_weights=None, local_linear=False):
    """Estimate each time's residual map from similar earlier GFS fields."""
    scale = past_gfs.std(axis=0).clip(min=1e-6)
    if spatial_weights is not None:
        gfs, past_gfs = gfs * spatial_weights, past_gfs * spatial_weights
    feature_count = past_gfs.shape[1]
    if local_linear:
        scale *= np.sqrt(feature_count)
        gfs, past_gfs = gfs / scale, past_gfs / scale
        distance = cdist(gfs, past_gfs, "sqeuclidean")
    else:
        distance = cdist(gfs / scale, past_gfs / scale, "sqeuclidean") / feature_count
    hour_difference = np.abs(hours[:, None] - past_hours[None, :])
    distance += (np.minimum(hour_difference, 24 - hour_difference) / 6) ** 2
    count = min(24, len(past_gfs))
    neighbors = np.argpartition(distance, count - 1, axis=1)[:, :count]
    selected = np.take_along_axis(distance, neighbors, axis=1)
    weights = np.exp(selected.min(axis=1, keepdims=True) - selected)
    weights /= weights.sum(axis=1, keepdims=True)
    if local_linear:
        neighbor_fields = past_gfs[neighbors]
        center = np.einsum("tk,tkf->tf", weights, neighbor_fields)
        root_weights = np.sqrt(weights)
        design = root_weights[..., None] * (neighbor_fields - center[:, None, :])
        # Solve ridge in the smaller neighbor space, then apply it to every residual cell.
        gram = design @ design.transpose(0, 2, 1)
        cross = np.einsum("tkf,tf->tk", design, gfs - center)
        adjustment = np.linalg.solve(gram + 0.1 * np.eye(count), cross[..., None])[..., 0]
        weights += root_weights * adjustment
    all_weights = np.zeros_like(distance)
    np.put_along_axis(all_weights, neighbors, weights, axis=1)
    return all_weights @ past_residuals


def wind_analog_regions(wrf_lats, wrf_lons, gfs_lats, gfs_lons):
    """Weight each coarse GFS cell by proximity to a WRF zone."""
    regions = []
    lat_bands = np.array_split(np.arange(len(wrf_lats)), min(5, len(wrf_lats)))
    lon_bands = np.array_split(np.arange(len(wrf_lons)), min(3, len(wrf_lons)))
    for lat_band in lat_bands:
        latitude = wrf_lats[lat_band].mean()
        for lon_band in lon_bands:
            longitude = wrf_lons[lon_band].mean()
            lat_offset = gfs_lats[:, None] - latitude
            lon_offset = (gfs_lons[None, :] - longitude) * np.cos(np.deg2rad(latitude))
            radius_squared = lat_offset**2 + lon_offset**2
            weights = 0.25 + 0.75 * np.exp(-0.5 * radius_squared / 0.6**2)
            weights /= np.sqrt(np.mean(weights**2))
            regions.append((
                slice(lat_band[0], lat_band[-1] + 1),
                slice(lon_band[0], lon_band[-1] + 1),
                weights.ravel(),
            ))
    return regions


def zonal_wind_bias(gfs, hours, past_gfs, past_hours, past_residuals, regions, regional_bias, *, local_linear=False):
    """Keep the regional thermodynamic bias and find local analogs for wind."""
    bias = regional_bias.copy()
    residual_maps = past_residuals.reshape(-1, *bias.shape[1:])
    for lat, lon, weights in regions:
        wind_residuals = residual_maps[:, lat, lon, 2:]
        local_bias = analog_bias(
            gfs, hours, past_gfs, past_hours, wind_residuals.reshape(len(past_hours), -1),
            spatial_weights=np.repeat(weights, gfs.shape[1] // len(weights)),
            local_linear=local_linear,
        )
        bias[:, lat, lon, 2:] = local_bias.reshape(-1, *wind_residuals.shape[1:])
    return bias


def wind_bias_features(mos, gfs, hours, terrain):
    latitude, longitude, elevation = terrain
    phase = hours[:, None, None] * (np.pi / 12)
    fields = [
        *np.moveaxis(mos, -1, 0),
        gfs[..., 2], gfs[..., 3],
        gfs[..., 2] - mos[..., 2], gfs[..., 3] - mos[..., 3],
        latitude[None, :, None], longitude[None, None, :], elevation[None],
        np.sin(phase), np.cos(phase),
    ]
    return np.stack(np.broadcast_arrays(*fields), axis=-1).astype(np.float32)


def fit_wind_bias(features, past_features, past_residuals):
    """Learn the wind residual of past out-of-sample MOS forecasts."""
    from sklearn.ensemble import HistGradientBoostingRegressor

    old_x = np.concatenate(past_features).reshape(-1, features.shape[-1])
    old_y = np.concatenate(past_residuals).reshape(-1, 2)
    new_x = features.reshape(-1, features.shape[-1])
    prediction = np.empty((len(new_x), 2), dtype=np.float32)
    for component in range(2):
        regressor = HistGradientBoostingRegressor(
            learning_rate=0.08, max_iter=80, max_leaf_nodes=15, min_samples_leaf=256,
            l2_regularization=2.0, early_stopping=False, random_state=42,
        )
        regressor.fit(old_x, old_y[:, component])
        prediction[:, component] = regressor.predict(new_x)
    return prediction.reshape(*features.shape[:-1], 2)


def initial_utc_neighbors(grid):
    """Locate the coarse-grid stencil around each WRF cell."""
    longitude_scale = np.cos(np.deg2rad(grid["wrf_lats"].mean()))
    wrf_lat, wrf_lon = np.meshgrid(grid["wrf_lats"], grid["wrf_lons"] * longitude_scale, indexing="ij")
    gfs_lat, gfs_lon = np.meshgrid(grid["gfs_lats"], grid["gfs_lons"] * longitude_scale, indexing="ij")
    distances = cdist(
        np.column_stack((wrf_lat.ravel(), wrf_lon.ravel())),
        np.column_stack((gfs_lat.ravel(), gfs_lon.ravel())),
        "sqeuclidean",
    )
    return np.argsort(distances, axis=1)[:, :9]


def predict_initial_utc(raw_train, raw_query, gfs_train, gfs_query, wrf_train, neighbors):
    """Fit a local transfer from the GFS stencil to the 00 UTC WRF residual."""
    n_train, n_query = len(raw_train), len(raw_query)
    n_cells, n_variables = len(neighbors), raw_train.shape[-1]
    train_stencils = raw_train.reshape(n_train, -1, n_variables)[:, neighbors]
    query_stencils = raw_query.reshape(n_query, -1, n_variables)[:, neighbors]
    residual = (wrf_train - gfs_train).reshape(n_train, n_cells, n_variables)
    prediction = gfs_query.reshape(n_query, n_cells, n_variables).astype(np.float64)

    for components in (slice(0, 2), slice(2, 4)):
        features = train_stencils[..., components].reshape(n_train, n_cells, -1).transpose(1, 0, 2)
        query = query_stencils[..., components].reshape(n_query, n_cells, -1).transpose(1, 0, 2)
        features = features.astype(np.float64)
        mean = features.mean(axis=1, keepdims=True)
        scale = features.std(axis=1, keepdims=True).clip(min=1e-6)
        standardized = (features - mean) / scale
        target = residual[..., components].transpose(1, 0, 2).astype(np.float64)
        bias = target.mean(axis=1, keepdims=True)
        transpose = standardized.transpose(0, 2, 1)
        penalty = 0.05 * n_train * np.eye(standardized.shape[-1])
        weights = np.linalg.solve(transpose @ standardized + penalty, transpose @ (target - bias))
        prediction[..., components] += (bias + ((query - mean) / scale) @ weights).transpose(1, 0, 2)

    np.clip(prediction[..., 0], 0, 100, out=prediction[..., 0])
    return prediction.reshape(gfs_query.shape)


def evaluate(
    data_dir, mos_dir, boundaries, *, analog_share=0.0, analog_strength=0.25, raw_analog_blend=False,
    direct_dir=None, wind_dir=None, score_starts=None, boosted_wind_bias=False, zonal_wind_analogs=False,
    local_linear_analogs=False, ensemble_v_residuals=False, initial_hour_specialist=False,
    exclude_midnight_analogs=False, prediction_dir=None, test_dir=None,
):
    if not analog_share and (
        raw_analog_blend or direct_dir is not None or boosted_wind_bias or zonal_wind_analogs or local_linear_analogs
        or exclude_midnight_analogs
    ):
        raise ValueError("Extra blends require --analog-bias.")
    if wind_dir is not None and direct_dir is None:
        raise ValueError("--wind-dir requires --direct-dir.")
    if ensemble_v_residuals and (not analog_share or wind_dir is None):
        raise ValueError("Ensemble V residuals require analog correction and both neural predictions.")
    if initial_hour_specialist and (not analog_share or wind_dir is None):
        raise ValueError("The 00 UTC specialist requires the corrected ensemble.")
    if prediction_dir is not None:
        if not analog_share or wind_dir is None:
            raise ValueError("Prediction export requires the corrected ensemble.")
        prediction_dir.mkdir(parents=True, exist_ok=True)
    available = set(boundaries[1:-1])
    scored = available if score_starts is None else set(score_starts)
    if not scored or not scored <= available:
        raise ValueError("Score starts must select at least one block after the initial correction block.")
    last_scored = max(scored)
    times, raw, wrf, test_period = forecast_series(data_dir, include_test=test_dir is not None)
    periods = list(zip(boundaries, boundaries[1:]))
    if test_period:
        if test_period[0] < boundaries[-1] or not initial_hour_specialist:
            raise ValueError("Official inference requires the midnight ensemble and completed historical blocks.")
        periods.append(test_period)
        last_scored = test_period[0]
    with np.load(data_dir / "static.npz") as grid:
        gfs = interpolate_gfs(raw, grid)
        if boosted_wind_bias:
            terrain = grid["wrf_lats"], grid["wrf_lons"], grid["dem"]
            past_wind_features, past_wind_errors = [], []
        if zonal_wind_analogs:
            regions = wind_analog_regions(
                grid["wrf_lats"], grid["wrf_lons"], grid["gfs_lats"][::2], grid["gfs_lons"][::2],
            )
        if initial_hour_specialist:
            initial_neighbors = initial_utc_neighbors(grid)
            initial_rows = utc_hours(times) == 0
    if analog_share:
        analog_fields = raw[:, ::2, ::2, :].reshape(len(raw), -1).astype(np.float64)
        history_fields, history_hours, history_residuals = [], [], []
    correction = ResidualCorrection()
    pooled = {"MOS v5": [], "MOS corrected": []}
    if analog_share:
        pooled["MOS analog bias"] = []
    if raw_analog_blend:
        pooled["MOS + GFS analogs"] = []
    if direct_dir is not None:
        pooled["Direct"] = []
        pooled["MOS + Direct"] = []
        pooled["MOS analog + Direct"] = []
    if wind_dir is not None:
        pooled["MOS analog + Direct + wind"] = []
    for start, end in periods:
        if start > last_scored:
            break
        is_test = (start, end) == test_period
        score_block = start in scored or is_test
        history, validation = split_rows(times, start, end)
        train = np.flatnonzero(history)
        truth = None if is_test else wrf[np.flatnonzero(validation)]
        if not len(train) or not validation.any():
            raise ValueError(f"Empty training or validation set for {start}–{end}.")
        shape = (int(validation.sum()), *wrf.shape[1:])
        mos_path = test_dir / "mos" if is_test else mos_dir
        mos = load_fold_predictions(mos_path / f"{start}.npz", times[validation], shape)
        calibration = fit_calibration(gfs[train], wrf[train], utc_hours(times[train]))
        hours = utc_hours(times[validation])
        calibrated = predict(gfs[validation], hours, calibration)
        corrected = correction.predict(mos, calibrated)
        predictions = {"MOS v5": mos, "MOS corrected": corrected}
        direct = wind = None
        if direct_dir is not None:
            direct_folder = test_dir / "direct" if is_test else direct_dir
            wind_folder = test_dir / "wind" if is_test else wind_dir
            direct_path = direct_folder / f"{start}.npz"
            wind_path = wind_folder / f"{start}.npz" if wind_folder is not None else None
            # The earliest warmup blocks have MOS predictions only.
            if score_block or (ensemble_v_residuals and (direct_path.is_file() or wind_path.is_file())):
                direct = load_fold_predictions(direct_path, times[validation], shape)
                if wind_path is not None:
                    wind = load_fold_predictions(wind_path, times[validation], shape)
        analog_base = corrected
        if correction.hours and (score_block or ensemble_v_residuals) and analog_share:
            mean_bias = correction.residual_sum / correction.hours
            analog_base = corrected - 0.25 * analog_share * mean_bias
        if boosted_wind_bias:
            features = wind_bias_features(mos, gfs[validation], hours, terrain)
        if analog_share and score_block:
            past_fields, past_hours, past_residuals = (
                np.concatenate(history) for history in (history_fields, history_hours, history_residuals)
            )
            if exclude_midnight_analogs:
                within_day = past_hours != 0
                if within_day.any():
                    past_fields = past_fields[within_day]
                    past_hours = past_hours[within_day]
                    past_residuals = past_residuals[within_day]
            analog_inputs = analog_fields[validation], hours, past_fields, past_hours, past_residuals
            local_bias = analog_bias(*analog_inputs, local_linear=local_linear_analogs).reshape(mos.shape)
            if zonal_wind_analogs:
                local_bias = zonal_wind_bias(*analog_inputs, regions, local_bias, local_linear=local_linear_analogs)
            if boosted_wind_bias:
                learned_bias = fit_wind_bias(features, past_wind_features, past_wind_errors)
                local_bias[..., 2:] = 0.5 * (local_bias[..., 2:] + learned_bias)
            candidate = analog_base + analog_strength * analog_share * local_bias
            np.clip(candidate[..., 0], 0, 100, out=candidate[..., 0])
            predictions["MOS analog bias"] = candidate
            if direct is not None:
                predictions["Direct"] = direct
                predictions["MOS + Direct"] = 0.75 * mos + 0.25 * direct
                direct_blend = 0.75 * candidate + 0.25 * direct
                predictions["MOS analog + Direct"] = direct_blend
                if wind is not None:
                    wind_blend = direct_blend.copy()
                    wind_blend[..., 2:] = 0.75 * direct_blend[..., 2:] + 0.25 * wind[..., 2:]
                    if initial_hour_specialist and (hours == 0).any():
                        fit_rows = train[initial_rows[train]]
                        query_rows = validation & initial_rows
                        wind_blend[hours == 0] = predict_initial_utc(
                            raw[fit_rows], raw[query_rows], gfs[fit_rows], gfs[query_rows],
                            wrf[fit_rows], initial_neighbors,
                        )
                    predictions["MOS analog + Direct + wind"] = wind_blend
                    if is_test:
                        return times[validation], wind_blend
                    if prediction_dir is not None:
                        with TemporaryDirectory(dir=prediction_dir) as directory:
                            archive = Path(directory) / f"{start}.npz"
                            np.savez_compressed(archive, times=times[validation], predictions=wind_blend)
                            archive.replace(prediction_dir / archive.name)
            if raw_analog_blend:
                raw_residual = (wrf[train] - gfs[train]).reshape(len(train), -1)
                raw_bias = analog_bias(
                    analog_fields[validation], hours, analog_fields[train], utc_hours(times[train]), raw_residual,
                ).reshape(mos.shape)
                raw_candidate = gfs[validation] + raw_bias
                np.clip(raw_candidate[..., 0], 0, 100, out=raw_candidate[..., 0])
                predictions["MOS + GFS analogs"] = 0.75 * candidate + 0.25 * raw_candidate
        if score_block or score_starts is None:
            errors = {
                name: np.mean((values - truth) ** 2, axis=(1, 2), dtype=np.float64)
                for name, values in predictions.items()
            }
            print(f"\nUTC: [{start}, {end}) | current hours: {len(truth)} | prior correction hours: {correction.hours}")
            print_metrics(errors)
            if score_block:
                for name, values in errors.items():
                    pooled[name].append(values)
        # Current targets are only used to adjust future blocks.
        correction.observe(mos, calibrated, truth)
        if boosted_wind_bias:
            past_wind_features.append(features[:, ::2, ::2].copy())
            past_wind_errors.append(truth[:, ::2, ::2, 2:] - mos[:, ::2, ::2, 2:])
        if analog_share:
            history_fields.append(analog_fields[validation])
            history_hours.append(hours)
            residual = truth - mos
            if ensemble_v_residuals and wind is not None:
                direct_v = 0.75 * analog_base[..., 3] + 0.25 * direct[..., 3]
                ensemble_v = 0.75 * direct_v + 0.25 * wind[..., 3]
                residual[..., 3] = truth[..., 3] - ensemble_v
            history_residuals.append(residual.reshape(len(mos), -1))

    print("\nPooled evaluation (selected blocks):" if score_starts is not None
          else "\nPooled evaluation (excluding the first block used to initialize the correction):")
    print_metrics({name: np.concatenate(errors) for name, errors in pooled.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--preset", choices=("e171", "e172", "e177", "e186"),
        help="Use stored predictions and chronological analog settings for a development reference.",
    )
    parser.add_argument("--prediction-dir", type=Path, help="Save the final ensemble on each scored UTC block.")
    parser.add_argument("--test-dir", type=Path, help="Read official-test member forecasts after historical blocks.")
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--mos-dir", type=Path, help="MOS predictions; required without --preset.")
    parser.add_argument("--boundaries", nargs="+", default=ROLLING_BOUNDARIES, metavar="YYYYMMDDHH")
    parser.add_argument(
        "--score-starts", nargs="+", metavar="YYYYMMDDHH",
        help="Score only these blocks; retain preceding MOS blocks for correction history.",
    )
    parser.add_argument(
        "--analog-bias", nargs="?", type=float, choices=(0.5, 1.0), const=0.5, default=0.0,
        help="Share of the bias term estimated from prior GFS analogs (default when specified: 0.5).",
    )
    parser.add_argument(
        "--analog-strength", type=float, choices=(0.25, 0.5), default=0.25,
        help="Fraction of the analog residual applied at full analog share.",
    )
    parser.add_argument(
        "--raw-analog-blend", action="store_true",
        help="Blend 25%% GFS corrected with analogs from the entire prior training history.",
    )
    parser.add_argument(
        "--boosted-wind-bias", action="store_true",
        help="Average the analog wind bias with a tree model fitted to preceding MOS wind residuals.",
    )
    parser.add_argument(
        "--zonal-wind-analogs", action="store_true",
        help="Choose analogs for U/V separately in each zone using nearby GFS cells.",
    )
    parser.add_argument(
        "--local-linear-analogs", action="store_true",
        help="Fit a local ridge model to analog residuals instead of using their weighted mean.",
    )
    parser.add_argument(
        "--direct-dir", type=Path,
        help="Score a fixed 25%% Direct blend with MOS before and after analog correction.",
    )
    parser.add_argument(
        "--wind-dir", type=Path,
        help="Add the specialist at 25%% in U/V only, on top of the corrected MOS and Direct blend.",
    )
    args = parser.parse_args(argv)
    if args.preset is not None:
        parser.set_defaults(
            mos_dir=Path("outputs/e168-mos-history"),
            direct_dir=Path("outputs/v5-direct-2fold-width80"),
            wind_dir=Path("outputs/v5-wind-2fold"),
            boundaries=("2024032500", "2024040700", *ROLLING_BOUNDARIES),
            score_starts=ROLLING_BOUNDARIES[1:-1],
            analog_bias=1.0,
            analog_strength=0.5,
            zonal_wind_analogs=True,
            local_linear_analogs=True,
        )
        args = parser.parse_args(argv)
    if args.mos_dir is None:
        parser.error("--mos-dir is required without --preset.")
    try:
        boundaries = args.boundaries
        if len(boundaries) < 3 or list(boundaries) != sorted(set(boundaries)):
            raise ValueError("Provide at least three strictly increasing UTC boundaries.")
        for boundary in boundaries:
            if datetime.strptime(boundary, "%Y%m%d%H").strftime("%Y%m%d%H") != boundary:
                raise ValueError("Validation timestamps must use YYYYMMDDHH.")
        return evaluate(
            args.data_dir, args.mos_dir, boundaries,
            analog_share=args.analog_bias, analog_strength=args.analog_strength,
            raw_analog_blend=args.raw_analog_blend, direct_dir=args.direct_dir, wind_dir=args.wind_dir,
            score_starts=args.score_starts,
            boosted_wind_bias=args.boosted_wind_bias,
            zonal_wind_analogs=args.zonal_wind_analogs,
            local_linear_analogs=args.local_linear_analogs,
            ensemble_v_residuals=args.preset in ("e172", "e177", "e186"),
            initial_hour_specialist=args.preset in ("e177", "e186"),
            exclude_midnight_analogs=args.preset == "e186",
            prediction_dir=args.prediction_dir,
            **({"test_dir": args.test_dir} if args.test_dir is not None else {}),
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
