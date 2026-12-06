"""Evaluate v5 model families on a historical holdout without writing a submission."""

import argparse
import json
import os
import shutil
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from train.calibracion_gfs import ROLLING_BOUNDARIES, TRAIN_CUTOFF, utc_hours, validation_rows


MOS_RUNS = ("mos_v5_kernel_5f", "mos_v5_local_5f")
LIGHTGBM_RUN = "lgbm_v5_5f"
CONTEXT_HOURS = 84


def materialize_modules(notebook, workspace):
    """Extract Python modules, skipping notebook setup, training and publication cells."""
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    for cell in cells:
        if cell["cell_type"] != "code":
            continue
        header, _, code = "".join(cell["source"]).partition("\n")
        command, _, filename = header.partition(" ")
        if command != "%%writefile":
            continue
        relative = Path(filename.strip())
        if (
            relative.is_absolute()
            or not relative.parts
            or relative.parts[0] not in {"src", "scripts"}
            or ".." in relative.parts
            or relative.suffix != ".py"
        ):
            raise ValueError(f"Unexpected Python module path: {filename}.")
        target = workspace / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("x", encoding="utf-8") as output:
            output.write(code)

    for package in ("src", "src/models", "scripts"):
        (workspace / package).mkdir(parents=True, exist_ok=True)
        (workspace / package / "__init__.py").touch()


def prepare_replay(
    data_dir, replay_dir, start, end, *, history_days=None, context_hours=CONTEXT_HOURS, lookahead_hours=0,
    official_test=False,
):
    boundary = datetime.strptime(start, "%Y%m%d%H")
    first_context = boundary - timedelta(hours=context_hours)
    after_context = datetime.strptime(end, "%Y%m%d%H") + timedelta(hours=lookahead_hours)
    with np.load(data_dir / "train.npz") as dataset:
        times = dataset["times"]
        if np.any(times[1:] <= times[:-1]):
            raise ValueError("Expected strictly increasing training timestamps.")
        training = times < start
        if history_days is not None:
            earliest = boundary - timedelta(days=history_days)
            training &= times >= earliest.strftime("%Y%m%d%H")
        if not training.any() or (not official_test and not np.any(validation_rows(times, start) & (times < end))):
            raise ValueError("The replay requires training rows and evaluated holdout timestamps.")
        features = (times >= first_context.strftime("%Y%m%d%H")) & (times < after_context.strftime("%Y%m%d%H"))
        gfs = dataset["X"]
        train_times, train_truth = times[training], dataset["Y"][training]
        holdout_context_times = times[features]
        np.savez(replay_dir / "train.npz", X=gfs[training], Y=train_truth, times=train_times)
        holdout_gfs = gfs[features]
        if official_test:
            with np.load(data_dir / "test.npz") as test:
                stamps = test["times"]
                if (not len(stamps) or np.any(stamps[1:] <= stamps[:-1]) or times[-1] >= start
                        or stamps[0] != start or stamps[-1] >= end):
                    raise ValueError("Expected all official test hours strictly after training and inside the block.")
                holdout_gfs = np.concatenate((holdout_gfs, test["X"]))
                holdout_context_times = np.concatenate((holdout_context_times, stamps))
        np.savez(replay_dir / "test.npz", X=holdout_gfs, times=holdout_context_times)
    shutil.copyfile(data_dir / "static.npz", replay_dir / "static.npz")
    return train_times, train_truth, holdout_context_times


def stratified_kernel_weights(kernel, local, truth, hours, elevation, global_weight):
    """Fit by valid hour and elevation, shrinking each weight toward the global blend."""
    elevation_band = np.digitize(elevation, (2500, 4000))
    weights = np.broadcast_to(global_weight, (8, *elevation.shape, 4)).copy()
    for hour in range(0, 24, 3):
        rows = hours == hour
        if rows.sum() < 8:
            continue
        difference = kernel[rows] - local[rows]
        residual = truth[rows] - local[rows]
        for band in np.unique(elevation_band):
            cells = elevation_band == band
            feature = difference[:, cells]
            target = residual[:, cells]
            numerator = np.einsum("tpv,tpv->v", feature, target, dtype=np.float64)
            denominator = np.einsum("tpv,tpv->v", feature, feature, dtype=np.float64)
            weight = np.divide(
                numerator, denominator, out=global_weight.astype(np.float64), where=denominator > 0
            )
            weights[hour // 3, cells] = 0.5 * (global_weight + np.clip(weight, 0, 1))
    return weights


def scoreable_mos_predictions(
    workspace, train_times, train_truth, inner_folds, *, stratify_times=None,
    wind_interactions=False, gfs_anchor=False, val_days=14, local_wind_gradients=False, local_wind_frame=False,
    kernel_partial_whitening=False, wind_deformation=False, wind_change=False, gfs_anchor_share=1.0,
    calibrated_anchor=False, local_pcs=24, local_wind_advection=False, seasonal_solar=False, kernel_diurnal=False,
    score_hours_only=False, kernel_spatial_taper=False, local_spatial_taper=False, spatial_taper_scale=1.0,
    local_thermo_advection=False, daily_lag=False, kernel_wind_scales=False, local_quadratic=False,
    local_vapor_pressure=False, kernel_latitude_taper=False, kernel_wind_inputs=False, kernel_wind_physical=False,
    kernel_wind_recency=False, kernel_wind_supervised=False, refit_full_history=False,
):
    from scripts.ensemble import fit_simplex_weights_per_var
    from src.models.mos_v5_gpu import run_mos_v5_gpu_cv

    run_mos_v5_gpu_cv(
        n_folds=inner_folds, val_days=val_days, wind_interactions=wind_interactions, gfs_anchor=gfs_anchor,
        local_wind_gradients=local_wind_gradients,
        local_wind_frame=local_wind_frame,
        kernel_partial_whitening=kernel_partial_whitening,
        wind_deformation=wind_deformation,
        wind_change=wind_change,
        gfs_anchor_share=gfs_anchor_share,
        calibrated_anchor=calibrated_anchor,
        local_pcs=local_pcs,
        local_wind_advection=local_wind_advection,
        seasonal_solar=seasonal_solar,
        kernel_diurnal=kernel_diurnal,
        score_hours_only=score_hours_only,
        kernel_spatial_taper=kernel_spatial_taper,
        local_spatial_taper=local_spatial_taper,
        spatial_taper_scale=spatial_taper_scale,
        local_thermo_advection=local_thermo_advection,
        daily_lag=daily_lag,
        kernel_wind_scales=kernel_wind_scales,
        local_quadratic=local_quadratic,
        local_vapor_pressure=local_vapor_pressure,
        kernel_latitude_taper=kernel_latitude_taper,
        kernel_wind_inputs=kernel_wind_inputs,
        kernel_wind_physical=kernel_wind_physical,
        kernel_wind_recency=kernel_wind_recency,
        kernel_wind_supervised=kernel_wind_supervised,
        refit_full_history=refit_full_history,
    )
    out_of_fold, holdout, coverage = [], [], []
    for name in MOS_RUNS:
        with np.load(workspace / "outputs" / name / "oof_and_test.npz") as artifact:
            out_of_fold.append(artifact["oof_preds"])
            holdout.append(artifact["test_preds"])
            coverage.append(artifact["oof_covered"])
    common = np.logical_and.reduce(coverage) & validation_rows(train_times, train_times[0])
    if not common.any():
        raise ValueError("No common inner validation hours to fit MOS ensemble weights.")
    inner_predictions = np.stack([prediction[common] for prediction in out_of_fold])
    inner_truth = train_truth[common]
    weights = fit_simplex_weights_per_var(inner_predictions, inner_truth)
    print(f"Weighted ensemble fitted on {int(common.sum())} pre-holdout hours.")
    for name, row in zip(MOS_RUNS, weights):
        print(f"{name}: RH,T,U,V = {row.tolist()}")
    if stratify_times is None:
        return np.einsum("mthwv,mv->thwv", np.stack(holdout), weights)

    with np.load(workspace / "replay" / "static.npz") as data:
        elevation = data["dem"]
    kernel_weight = stratified_kernel_weights(
        *inner_predictions, inner_truth, utc_hours(train_times[common]), elevation, weights[0]
    )
    weights_by_hour = kernel_weight[utc_hours(stratify_times) // 3]
    return holdout[1] + weights_by_hour * (holdout[0] - holdout[1])


def lightgbm_predictions(workspace, inner_folds):
    from src.trainer_v5 import run_lgbm_v5_cv

    run_lgbm_v5_cv(exp_name=LIGHTGBM_RUN, n_folds=inner_folds)
    with np.load(workspace / "outputs" / LIGHTGBM_RUN / "oof_and_test.npz") as result:
        return result["test_preds"]


def neural_predictions(
    family, inner_folds, *, direct_recency=False, wind_gfs_anchor=False,
    wind_no_speed_loss=False, dayseq_train_stride=3, direct_wind_gfs_anchor=False,
    wind_recent_climatology=False, wind_gradient_loss=False, wind_wide_dilation=False,
    wind_trailing_memory=False, wind_high_speed_v_loss=False, direct_narrow=False, direct_gradient_loss=False,
    direct_wide=False, wind_wide=False, wind_coarse_loss=False, direct_seed=None, direct_base_dim=None,
):
    import torch
    from src.data import load_raw_data, make_temporal_splits
    from src.features import build_static_features
    from src.features_v5 import build_base_raw_cache_v5
    from src.trainer_v5 import TrainConfigV5, train_fold_v5

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    if direct_narrow or direct_wide:
        direct_base_dim = 80 if direct_wide else 48
    config = TrainConfigV5(
        n_folds=inner_folds, save_fp16_weights=False, recency_power=1.0 if direct_recency else 0.0,
        direct_wind_gfs_anchor=direct_wind_gfs_anchor,
        spatial_gradient_weight=0.10 if direct_gradient_loss else 0.0,
        model_kwargs={"base_dim": direct_base_dim} if direct_base_dim is not None else None,
    )
    if direct_seed is not None:
        config.seed = direct_seed
    if family == "wind":
        model_kwargs = {}
        if wind_wide_dilation:
            model_kwargs["wind_dilations"] = (4, 8)
        if wind_wide:
            model_kwargs["base_dim"] = 80
        config = TrainConfigV5(
            exp_name="wind_specialist_v5_5f", arch="wind_specialist_v5",
            n_folds=inner_folds, epochs=22, patience=6, batch_size=32, lr=1.3e-3, weight_decay=4.5e-2,
            save_fp16_weights=False, wind_gfs_anchor=wind_gfs_anchor,
            wind_specialist_speed_weight=0.0 if wind_no_speed_loss else 0.08,
            wind_recent_climatology=wind_recent_climatology,
            wind_gradient_weight=0.10 if wind_gradient_loss else 0.0,
            wind_coarse_weight=0.15 if wind_coarse_loss else 0.0,
            model_kwargs=model_kwargs or None,
            trailing_memory=wind_trailing_memory,
            high_speed_v_loss=wind_high_speed_v_loss,
        )
    elif family == "dayseq":
        config = TrainConfigV5(
            exp_name="dayseq24h_v5_5f", arch="dayseq24h_v5",
            n_folds=inner_folds, epochs=22, patience=6, batch_size=24, seq_len=24,
            seq_train_stride=dayseq_train_stride, seq_tta_stride=6, lr=1.2e-3, weight_decay=3.5e-2,
            save_fp16_weights=False,
        )
    print(f"{config.arch} training on {device}.")

    data = load_raw_data()
    grid = (data.gfs_lats, data.gfs_lons, data.wrf_lats, data.wrf_lons)
    static = build_static_features(data.dem, data.wrf_lats, data.wrf_lons, data.gfs_lats, data.gfs_lons)
    training_cache = build_base_raw_cache_v5(data.X_train, data.t_train, static, *grid)
    holdout_cache = build_base_raw_cache_v5(data.X_test, data.t_test, static, *grid)
    splits = make_temporal_splits(
        data.t_train, n_folds=config.n_folds, val_days=config.val_days, gap_hours=config.gap_hours
    )
    holdout_predictions, checkpoints = [], []
    for fold, (training, internal_validation) in enumerate(splits):
        _, predictions, _, checkpoint, _ = train_fold_v5(
            fold, training, internal_validation, training_cache, holdout_cache, static, data, config, device,
        )
        holdout_predictions.append(predictions)
        checkpoints.append(checkpoint)
    return np.mean(holdout_predictions, axis=0), checkpoints


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--notebook", type=Path, default=Path(__file__).with_name("colab_v5_champion.ipynb"))
    parser.add_argument("--inner-folds", type=int, default=5)
    parser.add_argument("--family", choices=("mos", "lightgbm", "direct", "wind", "dayseq"), default="mos")
    parser.add_argument("--mos-stratified", action="store_true", help="Blend MOS by elevation and UTC hour.")
    parser.add_argument("--mos-wind-interactions", action="store_true", help="Extend the local MOS wind features.")
    parser.add_argument("--mos-gfs-anchor", action="store_true", help="Fit MOS residuals around bias-corrected GFS.")
    parser.add_argument(
        "--mos-gfs-anchor-share", type=float,
        help="Scale the GFS anomaly in the MOS residual anchor (default: 1). Requires --mos-gfs-anchor.",
    )
    parser.add_argument(
        "--mos-calibrated-anchor", action="store_true",
        help="Estimate the MOS GFS anomaly scale per WRF cell using only fold training rows.",
    )
    parser.add_argument("--mos-val-days", type=int, help="Length of each internal MOS validation block (default: 14).")
    parser.add_argument("--mos-local-wind-gradients", action="store_true", help="Add local GFS wind gradients.")
    parser.add_argument("--mos-local-wind-advection", action="store_true", help="Add local GFS wind self-advection.")
    parser.add_argument(
        "--mos-local-thermo-advection", action="store_true",
        help="Add GFS temperature and humidity advection to the local MOS fit.",
    )
    parser.add_argument("--mos-seasonal-solar", action="store_true", help="Use date-specific solar incidence in local MOS.")
    parser.add_argument("--mos-local-wind-frame", action="store_true", help="Fit local wind along and across GFS flow.")
    parser.add_argument(
        "--mos-local-quadratic", action="store_true",
        help="Include squared current GFS anomalies in the local MOS fit.",
    )
    parser.add_argument(
        "--mos-local-vapor-pressure", action="store_true",
        help="Fit local moisture as vapor pressure and convert back to relative humidity.",
    )
    parser.add_argument(
        "--mos-local-pcs", type=int,
        help="Number of regional GFS components supplied to the local MOS fit (default: 24).",
    )
    parser.add_argument(
        "--mos-wind-deformation", action="store_true",
        help="Include normal and shear wind deformation in the MOS regional features.",
    )
    parser.add_argument(
        "--mos-wind-change", action="store_true",
        help="Include six-hour GFS wind speed and direction changes in the MOS regional features.",
    )
    parser.add_argument(
        "--mos-daily-lag", action="store_true",
        help="Include GFS anomalies from the same UTC hour on the previous day.",
    )
    parser.add_argument(
        "--mos-kernel-partial-whitening", action="store_true",
        help="Give leading principal components greater weight in the MOS kernel.",
    )
    parser.add_argument(
        "--mos-kernel-diurnal", action="store_true",
        help="Reduce nonlinear MOS kernel similarity between opposite times of day.",
    )
    parser.add_argument(
        "--mos-kernel-wind-scales", action="store_true",
        help="Select separate kernel regularization for large and small wind features.",
    )
    parser.add_argument(
        "--mos-kernel-wind-inputs", action="store_true",
        help="Fit the wind outputs of the MOS kernel on GFS wind anomaly lags and means.",
    )
    parser.add_argument(
        "--mos-kernel-wind-physical", action="store_true",
        help="Include GFS wind speed, divergence and vorticity in the wind-specific MOS kernel.",
    )
    parser.add_argument(
        "--mos-kernel-wind-recency", action="store_true",
        help="Weight wind-specific MOS kernel fit rows by age with a 45-day half-life and 0.25 floor.",
    )
    parser.add_argument(
        "--mos-kernel-wind-supervised", action="store_true",
        help="Reserve up to a quarter of the wind kernel's regional modes for directions associated with WRF wind.",
    )
    parser.add_argument(
        "--mos-refit-full-history", action="store_true",
        help="Fit final MOS predictions on all eligible pre-holdout rows after estimating inner blend weights.",
    )
    parser.add_argument(
        "--mos-score-hours-only", action="store_true",
        help="Fit MOS residuals only on the official three-hour grid, preserving hourly GFS context.",
    )
    parser.add_argument(
        "--mos-kernel-spatial-taper", action="store_true",
        help="Downweight GFS cells far from the WRF domain center before kernel PCA.",
    )
    parser.add_argument(
        "--mos-kernel-latitude-taper", action="store_true",
        help="Use separate latitude-centered kernels with smooth north-south blending.",
    )
    parser.add_argument(
        "--mos-local-spatial-taper", action="store_true",
        help="Use the same distance weighting before fitting the regional PCA for local MOS.",
    )
    parser.add_argument(
        "--mos-spatial-taper-scale", type=float,
        help="Gaussian scale in latitude-equivalent degrees (default: 1). Requires a MOS spatial taper.",
    )
    parser.add_argument("--direct-recency", action="store_true", help="Weight Direct training rows by recency.")
    parser.add_argument("--direct-seed", type=int, help="Override Direct's base training seed (default: 42).")
    parser.add_argument(
        "--direct-gradient-loss", action="store_true",
        help="Give Direct a 0.10 auxiliary loss on spatial gradients of all four variables.",
    )
    direct_width = parser.add_mutually_exclusive_group()
    direct_width.add_argument(
        "--direct-narrow", action="store_true",
        help="Reduce DirectConvNeXt's base width from 64 to 48 channels.",
    )
    direct_width.add_argument(
        "--direct-wide", action="store_true",
        help="Increase DirectConvNeXt's base width from 64 to 80 channels.",
    )
    direct_width.add_argument(
        "--direct-base-dim", type=int,
        help="Set DirectConvNeXt's base width in channels (default: 64).",
    )
    parser.add_argument(
        "--direct-wind-gfs-anchor", action="store_true",
        help="Add half the hourly GFS wind anomaly to the Direct residual anchor.",
    )
    wind_anchor = parser.add_mutually_exclusive_group()
    wind_anchor.add_argument("--wind-gfs-anchor", action="store_true", help="Fit specialist residuals around bias-corrected GFS.")
    wind_anchor.add_argument(
        "--wind-recent-climatology", action="store_true",
        help="Weight the specialist's WRF anchor using a 30-day half-life.",
    )
    parser.add_argument("--wind-no-speed-loss", action="store_true", help="Train the specialist on U/V RMSE only.")
    parser.add_argument(
        "--wind-wide", action="store_true",
        help="Increase WindSpecialist's base width from 64 to 80 channels.",
    )
    parser.add_argument(
        "--wind-gradient-loss", action="store_true",
        help="Penalize errors in wind differences between neighboring WRF cells during training.",
    )
    parser.add_argument(
        "--wind-coarse-loss", action="store_true",
        help="Add normalized wind RMSE on 7-by-7 WRF averages with weight 0.15.",
    )
    parser.add_argument(
        "--wind-wide-dilation", action="store_true",
        help="Double the sampling offsets of the wind specialist's two dilated convolutions.",
    )
    parser.add_argument(
        "--wind-trailing-memory", action="store_true",
        help="Use trailing rather than centered 24h, 72h and 168h wind-specialist anomaly averages.",
    )
    parser.add_argument(
        "--wind-high-speed-v-loss", action="store_true",
        help="Weight V errors 1.5 times as much on the highest GFS-speed third of training rows.",
    )
    parser.add_argument(
        "--dayseq-train-stride", type=int, help="Hours between training windows for DaySeq (default: 3).",
    )
    parser.add_argument("--block-start", default=TRAIN_CUTOFF, metavar="YYYYMMDDHH")
    parser.add_argument("--official-test", action="store_true", help="Predict the separate official test.npz.")
    parser.add_argument("--block-end", metavar="YYYYMMDDHH", help="Exclusive end; required for custom blocks.")
    parser.add_argument("--history-days", type=int, help="Restrict training to recent calendar days.")
    parser.add_argument(
        "--outer-gfs-lookahead", action="store_true",
        help="Include up to 84 hours of feature-only GFS beyond the block end, without scoring those hours.",
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--scratch-dir", type=Path)
    args = parser.parse_args()
    if args.inner_folds < 1:
        parser.error("--inner-folds must be at least 1.")
    if args.history_days is not None and args.history_days < 1:
        parser.error("--history-days must be at least 1.")
    neural = args.family in {"direct", "wind", "dayseq"}
    direct_options = (
        args.direct_recency, args.direct_wind_gfs_anchor, args.direct_narrow, args.direct_gradient_loss, args.direct_wide,
    )
    if any(direct_options) and args.family != "direct":
        parser.error("Direct options require --family direct.")
    if args.direct_base_dim is not None and (args.family != "direct" or args.direct_base_dim < 1):
        parser.error("--direct-base-dim requires --family direct and a positive channel count.")
    if args.direct_seed is not None:
        if args.family != "direct":
            parser.error("--direct-seed requires --family direct.")
        if not 0 <= args.direct_seed < 2**32 - 100 * (args.inner_folds - 1):
            parser.error("--direct-seed and the last fold's seed must fit in an unsigned 32-bit integer.")
    wind_options = (
        args.wind_gfs_anchor, args.wind_no_speed_loss, args.wind_recent_climatology,
        args.wind_gradient_loss, args.wind_wide_dilation, args.wind_trailing_memory,
        args.wind_high_speed_v_loss, args.wind_wide, args.wind_coarse_loss,
    )
    if any(wind_options) and args.family != "wind":
        parser.error("Wind options require --family wind.")
    if args.dayseq_train_stride is not None:
        if args.family != "dayseq":
            parser.error("--dayseq-train-stride requires --family dayseq.")
        if args.dayseq_train_stride < 1:
            parser.error("--dayseq-train-stride must be at least 1.")
    if args.mos_val_days is not None and args.mos_val_days < 1:
        parser.error("--mos-val-days must be at least 1.")
    if args.mos_local_pcs is not None and args.mos_local_pcs < 1:
        parser.error("--mos-local-pcs must be at least 1.")
    if args.mos_gfs_anchor_share is not None:
        if not args.mos_gfs_anchor or not 0 < args.mos_gfs_anchor_share <= 1:
            parser.error("--mos-gfs-anchor-share requires --mos-gfs-anchor and a value in (0, 1].")
    if args.mos_calibrated_anchor and (not args.mos_gfs_anchor or args.mos_gfs_anchor_share is not None):
        parser.error("--mos-calibrated-anchor requires --mos-gfs-anchor and no fixed anchor share.")
    if args.mos_spatial_taper_scale is not None:
        scale = args.mos_spatial_taper_scale
        has_taper = args.mos_kernel_spatial_taper or args.mos_kernel_latitude_taper or args.mos_local_spatial_taper
        if not has_taper or not (np.isfinite(scale) and scale > 0):
            parser.error("--mos-spatial-taper-scale requires a MOS spatial taper and a finite positive value.")
    if args.mos_kernel_spatial_taper and args.mos_kernel_latitude_taper:
        parser.error("Choose either a single spatial taper or the two latitude tapers for the MOS kernel.")
    if args.mos_kernel_wind_physical and not args.mos_kernel_wind_inputs:
        parser.error("--mos-kernel-wind-physical requires --mos-kernel-wind-inputs.")
    if args.mos_kernel_wind_recency and not args.mos_kernel_wind_inputs:
        parser.error("--mos-kernel-wind-recency requires --mos-kernel-wind-inputs.")
    if args.mos_kernel_wind_supervised and not args.mos_kernel_wind_inputs:
        parser.error("--mos-kernel-wind-supervised requires --mos-kernel-wind-inputs.")
    mos_options = (
        args.mos_stratified, args.mos_wind_interactions, args.mos_gfs_anchor,
        args.mos_val_days, args.mos_local_wind_gradients, args.mos_local_wind_frame,
        args.mos_kernel_partial_whitening, args.mos_wind_deformation, args.mos_wind_change, args.mos_local_pcs,
        args.mos_local_wind_advection, args.mos_local_thermo_advection, args.mos_seasonal_solar, args.mos_kernel_diurnal,
        args.mos_score_hours_only, args.mos_kernel_spatial_taper, args.mos_local_spatial_taper, args.mos_daily_lag,
        args.mos_kernel_wind_scales, args.mos_local_quadratic, args.mos_local_vapor_pressure,
        args.mos_kernel_latitude_taper, args.mos_kernel_wind_inputs, args.mos_kernel_wind_physical,
        args.mos_kernel_wind_recency, args.mos_kernel_wind_supervised, args.mos_refit_full_history,
    )
    if any(mos_options) and args.family != "mos":
        parser.error("MOS options require --family mos.")
    start = args.block_start
    end = args.block_end
    if end is None:
        if start not in ROLLING_BOUNDARIES[:-1]:
            parser.error("--block-end is required for a custom validation block.")
        end = ROLLING_BOUNDARIES[ROLLING_BOUNDARIES.index(start) + 1]
    try:
        for bound in (start, end):
            if datetime.strptime(bound, "%Y%m%d%H").strftime("%Y%m%d%H") != bound:
                raise ValueError
    except ValueError:
        parser.error("Validation timestamps must use YYYYMMDDHH.")
    if end <= start:
        parser.error("--block-end must be later than --block-start.")
    output = args.output_dir / f"{start}.npz"
    model = output.with_suffix(".pt" if args.inner_folds == 1 else ".zip")
    if output.exists() or (neural and model.exists()):
        parser.error(f"Refusing to overwrite {output}.")

    with tempfile.TemporaryDirectory(prefix="alpacoin-v5-", dir=args.scratch_dir) as directory:
        workspace = Path(directory)
        replay = workspace / "replay"
        replay.mkdir()
        materialize_modules(args.notebook, workspace)
        train_times, train_truth, times = prepare_replay(
            args.data_dir, replay, start, end, history_days=args.history_days,
            context_hours=2 * CONTEXT_HOURS if args.wind_trailing_memory else CONTEXT_HOURS,
            lookahead_hours=CONTEXT_HOURS if args.outer_gfs_lookahead else 0,
            official_test=args.official_test,
        )
        os.environ.update(
            HACKATHON_RUNTIME="local",
            HACKATHON_RAW_DIR=str(replay),
            HACKATHON_WORK_DIR=str(workspace),
        )
        sys.path.insert(0, str(workspace))
        checkpoints = []
        if args.family == "mos":
            predictions = scoreable_mos_predictions(
                workspace, train_times, train_truth, args.inner_folds,
                stratify_times=times if args.mos_stratified else None,
                wind_interactions=args.mos_wind_interactions,
                gfs_anchor=args.mos_gfs_anchor,
                val_days=args.mos_val_days if args.mos_val_days is not None else 14,
                local_wind_gradients=args.mos_local_wind_gradients,
                local_wind_frame=args.mos_local_wind_frame,
                kernel_partial_whitening=args.mos_kernel_partial_whitening,
                wind_deformation=args.mos_wind_deformation,
                wind_change=args.mos_wind_change,
                gfs_anchor_share=args.mos_gfs_anchor_share if args.mos_gfs_anchor_share is not None else 1.0,
                calibrated_anchor=args.mos_calibrated_anchor,
                local_pcs=args.mos_local_pcs if args.mos_local_pcs is not None else 24,
                local_wind_advection=args.mos_local_wind_advection,
                local_thermo_advection=args.mos_local_thermo_advection,
                daily_lag=args.mos_daily_lag,
                kernel_wind_scales=args.mos_kernel_wind_scales,
                local_quadratic=args.mos_local_quadratic,
                local_vapor_pressure=args.mos_local_vapor_pressure,
                kernel_latitude_taper=args.mos_kernel_latitude_taper,
                kernel_wind_inputs=args.mos_kernel_wind_inputs,
                kernel_wind_physical=args.mos_kernel_wind_physical,
                kernel_wind_recency=args.mos_kernel_wind_recency,
                kernel_wind_supervised=args.mos_kernel_wind_supervised,
                refit_full_history=args.mos_refit_full_history,
                seasonal_solar=args.mos_seasonal_solar,
                kernel_diurnal=args.mos_kernel_diurnal,
                score_hours_only=args.mos_score_hours_only,
                kernel_spatial_taper=args.mos_kernel_spatial_taper,
                local_spatial_taper=args.mos_local_spatial_taper,
                spatial_taper_scale=args.mos_spatial_taper_scale if args.mos_spatial_taper_scale is not None else 1.0,
            )
        elif args.family == "lightgbm":
            predictions = lightgbm_predictions(workspace, args.inner_folds)
        else:
            predictions, checkpoints = neural_predictions(
                args.family, args.inner_folds, direct_recency=args.direct_recency,
                wind_gfs_anchor=args.wind_gfs_anchor, wind_no_speed_loss=args.wind_no_speed_loss,
                dayseq_train_stride=args.dayseq_train_stride or 3, direct_wind_gfs_anchor=args.direct_wind_gfs_anchor,
                wind_recent_climatology=args.wind_recent_climatology,
                wind_gradient_loss=args.wind_gradient_loss,
                wind_wide_dilation=args.wind_wide_dilation,
                wind_trailing_memory=args.wind_trailing_memory,
                wind_high_speed_v_loss=args.wind_high_speed_v_loss,
                direct_narrow=args.direct_narrow,
                direct_gradient_loss=args.direct_gradient_loss,
                direct_wide=args.direct_wide,
                wind_wide=args.wind_wide,
                wind_coarse_loss=args.wind_coarse_loss,
                direct_seed=args.direct_seed,
                direct_base_dim=args.direct_base_dim,
            )
        evaluated = validation_rows(times, start) & (times < end)
        prediction_rows = predictions[evaluated]
        if not np.isfinite(prediction_rows).all():
            raise ValueError("Non-finite predictions on the historical holdout.")
        np.clip(prediction_rows[..., 0], 0, 100, out=prediction_rows[..., 0])
        output.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=output.parent) as temporary:
            archive = Path(temporary) / output.name
            np.savez_compressed(archive, times=times[evaluated], predictions=prediction_rows)
            if checkpoints:
                staged_model = Path(temporary) / model.name
                if len(checkpoints) == 1:
                    shutil.copyfile(checkpoints[0], staged_model)
                else:
                    with ZipFile(staged_model, "w") as bundle:
                        for checkpoint in checkpoints:
                            bundle.write(checkpoint, arcname=checkpoint.name)
                os.link(staged_model, model)
            try:
                os.link(archive, output)
            except OSError:
                if checkpoints:
                    model.unlink()
                raise

    print(f"Saved predictions: {output} ({int(evaluated.sum())} selected UTC hours).")


if __name__ == "__main__":
    main()
