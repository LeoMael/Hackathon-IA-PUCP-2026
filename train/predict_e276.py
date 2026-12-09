"""Reproduce the E274 / E276 solar-elevation and Clausius-Clapeyron calibrated E260+E270
ensembles, and optionally export a validated official-test submission CSV (never uploads).

Physics motivation:
- Between Feb-Apr and Jun-Jul in Cordillera Blanca (~9.3S, 77.6W), solar declination and
  the equation of time delay sunrise by ~35 min, lowering 12 UTC (7:00 AM PET) solar
  elevation from 10.4 deg to 7.1 deg in June and 6.6 deg in mid-July.
- Strictly causal per-UTC temperature affine calibration + 12 UTC solar elevation slope
  corrects the resulting sunrise warm bias and seasonal winter cooling shrinkage.
- Thermodynamic Clausius-Clapeyron adjustment (conserving specific humidity q via
  saturation vapor pressure e_s(T)) updates RH consistently without fitting noisy RH bias.
"""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

from train.calibracion_gfs import (
    ROLLING_BOUNDARIES,
    forecast_series,
    load_fold_predictions,
    score_errors,
    split_rows,
    utc_hours,
)
from train.meta_blend import (
    CenteredSimplexBlend,
    MultiScaleBlend,
    SimpleSimplexBlend,
    load_expert_map,
    metrics,
)
from train.predict_e203 import save_fold, write_validated_csv
from train.predict_e260 import build_specs as build_e260
from train.predict_e270 import build_specs as build_e270
from train.run_v5_reference import DATA_FILES, file_sha256, write_manifest

PRESETS = {
    "e274": {
        "w_e260": 0.60,
        "la": 25.0,
        "lb": 12.0,
        "reg_se": 0.02,
        "cc_frac": 1.0,
        "expected_skill": 0.519874,
        "csv_name": "submission_e274.csv",
    },
    "e276": {
        "w_e260": 0.60,
        "la": 18.0,
        "lb": 8.0,
        "reg_se": 0.004,
        "cc_frac": 1.35,
        "expected_skill": 0.519922,
        "csv_name": "submission_e276.csv",
    },
}


def solar_sin_elevation(stamps, lat_deg, lon_deg):
    """Return clipped sin(solar elevation angle) for each YYYYMMDDHH UTC stamp."""
    lat_r = np.deg2rad(float(lat_deg))
    out = np.zeros(len(stamps), dtype=np.float64)
    for i, stamp in enumerate(stamps):
        dt = datetime.strptime(str(stamp), "%Y%m%d%H")
        doy = dt.timetuple().tm_yday
        gamma = 2.0 * np.pi / 365.0 * (doy - 1 + (dt.hour - 12.0) / 24.0)
        eqtime = 229.18 * (
            0.000075
            + 0.001868 * np.cos(gamma)
            - 0.032077 * np.sin(gamma)
            - 0.014615 * np.cos(2.0 * gamma)
            - 0.040849 * np.sin(2.0 * gamma)
        )
        decl = (
            0.006918
            - 0.399912 * np.cos(gamma)
            + 0.070257 * np.sin(gamma)
            - 0.006758 * np.cos(2.0 * gamma)
            + 0.000907 * np.sin(2.0 * gamma)
            - 0.002697 * np.cos(3.0 * gamma)
            + 0.00148 * np.sin(3.0 * gamma)
        )
        tst = dt.hour * 60.0 + eqtime + 4.0 * float(lon_deg)
        ha = np.deg2rad((tst / 4.0) - 180.0)
        sin_el = np.sin(lat_r) * np.sin(decl) + np.cos(lat_r) * np.cos(decl) * np.cos(ha)
        out[i] = max(0.0, float(sin_el))
    return out


def saturation_vapor_pressure(temp_k):
    """Bolton (1980) saturation vapor pressure in hPa for temperature in Kelvin."""
    tc = temp_k - 273.15
    return 6.112 * np.exp(17.67 * tc / (tc + 243.5))


def _collect_series(data_dir, base_dir, specs, zero_specs, *, official_test=False, **kw):
    times, _, truth, test_period = forecast_series(data_dir, include_test=official_test)
    periods = list(zip(ROLLING_BOUNDARIES, ROLLING_BOUNDARIES[1:]))
    if test_period:
        periods.append(test_period)

    bm = kw.get("blend_mode", "multiscale")
    cm = None
    if kw.get("strict_channel_mask", False) or bm != "multiscale":
        cm = np.ones((4, len(specs)), dtype=np.float64)
        for j, spec in enumerate(specs):
            if "channels" in spec:
                cm[:, j] = 0.0
                cm[spec["channels"], j] = 1.0

    if bm == "multiscale":
        blender = MultiScaleBlend(
            len(specs),
            penalty=kw.get("penalty", 0.15),
            mix=kw.get("mix", 0.75),
            prior_weights=kw.get("prior_weights"),
            channel_masks=cm,
        )
    else:
        pw_full = np.concatenate([[kw.get("base_prior_weight", 1.5)], kw.get("prior_weights")])
        cm_full = np.concatenate([np.ones((4, 1), dtype=np.float64), cm], axis=1)
        blender = CenteredSimplexBlend(
            len(specs) + 1,
            penalty=kw.get("penalty", 1.2),
            prior_weights=pw_full,
            channel_masks=cm_full,
            use_bands=True,
        )
    zero_blender = SimpleSimplexBlend(
        len(zero_specs),
        penalty=kw.get("zero_penalty", 0.35),
        mix=kw.get("zero_mix", 0.70),
        prior_total=kw.get("zero_prior", 0.10),
    )

    preds, trues, hrs, stmps, clims = [], [], [], [], []
    for i, (start, end) in enumerate(periods):
        is_test = (start, end) == test_period
        tr_mask, query = split_rows(times, start, end)
        stamps = times[query]
        u = utc_hours(stamps)
        active = u != 0
        folder = base_dir / ("e232-kaggle/e232" if is_test else ("e232-aligned" if i else "e186-aligned"))
        base = load_fold_predictions(folder / f"{start}.npz", stamps, (len(stamps), 70, 35, 4)).astype(np.float64)

        active_exps = []
        for spec in specs:
            if "combine" in spec:
                parts = [load_expert_map(sub, start, stamps, active, base.shape, is_test=is_test)[0] for sub in spec["combine"]]
                w = spec.get("weights")
                arr = np.mean(parts, axis=0) if w is None else sum((wi / sum(w)) * pi for wi, pi in zip(w, parts))
            else:
                arr = load_expert_map(spec, start, stamps, active, base.shape, is_test=is_test)[0]
            if "channels" in spec:
                masked = base[active].copy()
                masked[..., spec["channels"]] = arr[..., spec["channels"]]
                arr = masked
            active_exps.append(arr)

        fc = base.copy()
        fc[active] = blender.predict(base[active], active_exps, stamps[active])
        zero_exps = [
            np.mean([load_expert_map(sub, start, stamps, active, base.shape, is_test=is_test)[1] for sub in spec["combine"]], axis=0)
            if "combine" in spec
            else load_expert_map(spec, start, stamps, active, base.shape, is_test=is_test)[1]
            for spec in zero_specs
        ]
        fc[~active] = zero_blender.predict(base[~active], zero_exps)
        np.clip(fc[..., 0], 0.0, 100.0, out=fc[..., 0])

        tr_idx = np.flatnonzero(tr_mask)
        tr_u = utc_hours(times[tr_idx])
        tr_y = truth[tr_idx]
        clim_map = np.zeros_like(fc)
        for h in range(0, 24, 3):
            hm = u == h
            if np.any(hm):
                clim_map[hm] = tr_y[tr_u == h].mean(axis=0, dtype=np.float64)

        preds.append(fc)
        hrs.append(u)
        stmps.append(stamps)
        clims.append(clim_map)
        if not is_test:
            actual = truth[np.flatnonzero(query)].astype(np.float64)
            trues.append(actual)
            blender.observe(base[active], active_exps, actual[active], stamps[active])
            zero_blender.observe(base[~active], zero_exps, actual[~active])
    return preds, trues, hrs, stmps, clims, periods, times, truth


def run(data_dir, base_dir, run_dir=None, *, preset="e276", official_test=False):
    if preset not in PRESETS:
        raise ValueError(f"Unknown preset: {preset}")
    cfg = PRESETS[preset]
    data_dir = Path(data_dir).resolve()
    base_dir = Path(base_dir).resolve()

    with np.load(data_dir / "static.npz") as st:
        lat_deg = float(np.mean(st["wrf_lats"]))
        lon_deg = float(np.mean(st["wrf_lons"]))

    s260, z260, p260 = build_e260(base_dir)
    s270, z270, p270 = build_e270(base_dir)
    p260_seq, trues, hrs, stmps, clims, periods, times, truth = _collect_series(
        data_dir, base_dir, s260, z260, official_test=official_test, prior_weights=p260
    )
    p270_seq, _, _, _, _, _, _, _ = _collect_series(
        data_dir,
        base_dir,
        s270,
        z270,
        official_test=official_test,
        penalty=1.2,
        prior_weights=p270,
        strict_channel_mask=True,
        blend_mode="centered_band4",
        base_prior_weight=1.5,
        zero_penalty=0.10,
        zero_mix=0.90,
        zero_prior=0.50,
    )

    w260 = cfg["w_e260"]
    base_seq = [w260 * a + (1.0 - w260) * b for a, b in zip(p260_seq, p270_seq)]
    se_seq = [solar_sin_elevation(s, lat_deg, lon_deg) for s in stmps]

    la = cfg["la"]
    lb = cfg["lb"]
    reg_se = cfg["reg_se"]
    cc_frac = cfg["cc_frac"]

    val_errors, val_hours = [], []
    report = {"model": preset.upper(), "preset": cfg, "blocks": {}}
    test_forecast = None

    for i in range(1, len(periods)):
        p = base_seq[i].copy()
        prior_blocks = list(range(1, i))
        if prior_blocks:
            pr = np.concatenate([trues[j] - base_seq[j] for j in prior_blocks], axis=0)
            pa = np.concatenate([base_seq[j] - clims[j] for j in prior_blocks], axis=0)
            ph = np.concatenate([hrs[j] for j in prior_blocks], axis=0)
            pse = np.concatenate([se_seq[j] for j in prior_blocks], axis=0)
            for hv in range(0, 24, 3):
                pm = ph == hv
                qm = hrs[i] == hv
                if not (np.any(pm) and np.any(qm)):
                    continue
                n_eff = float(pm.sum())
                npx = 70.0 * 35.0
                xa = pa[pm, ..., 1]
                rt = pr[pm, ..., 1]
                sxx = float(np.sum(xa * xa) / npx)
                sx = float(np.sum(xa) / npx)
                sxy = float(np.sum(xa * rt) / npx)
                sy = float(np.sum(rt) / npx)
                if hv == 12 and len(prior_blocks) >= 2:
                    se_tr = pse[pm]
                    se_q = se_seq[i][qm]
                    se_c = se_tr - se_tr.mean()
                    se_qc = se_q - se_tr.mean()
                    sse = float(np.sum(se_c * se_c))
                    sxe = float(np.sum(xa * se_c[:, None, None]) / npx)
                    sye = float(np.sum(rt * se_c[:, None, None]) / npx)
                    mat = np.array([[sxx + la, sxe, sx], [sxe, sse + reg_se, 0.0], [sx, 0.0, n_eff + lb]])
                    da, ds, db = np.linalg.solve(mat, np.array([sxy, sye, sy]))
                    dt_corr = da * (p[qm, ..., 1] - clims[i][qm, ..., 1]) + ds * se_qc[:, None, None] + db
                else:
                    mat = np.array([[sxx + la, sx], [sx, n_eff + lb]])
                    da, db = np.linalg.solve(mat, np.array([sxy, sy]))
                    dt_corr = da * (p[qm, ..., 1] - clims[i][qm, ..., 1]) + db

                t_old = p[qm, ..., 1].copy()
                rh_old = p[qm, ..., 0].copy()
                p[qm, ..., 1] = t_old + dt_corr
                rh_cc = rh_old * (saturation_vapor_pressure(t_old) / saturation_vapor_pressure(t_old + dt_corr))
                p[qm, ..., 0] = np.clip((1.0 - cc_frac) * rh_old + cc_frac * rh_cc, 0.0, 100.0)
                p[qm, ..., 2] += (n_eff / (n_eff + lb)) * float(pr[pm, ..., 2].mean())
                if hv == 21:
                    p[qm, ..., 3] += (n_eff / (n_eff + lb)) * float(pr[pm, ..., 3].mean())

        if official_test and i == len(periods) - 1:
            test_forecast = p
        else:
            err = ((p - trues[i]) ** 2).mean(axis=(1, 2))
            val_errors.append(err)
            val_hours.append(hrs[i])
            start = periods[i][0]
            report["blocks"][start] = metrics(err)
            print(
                f"  {start}: skill={report['blocks'][start]['skill']:.6f} "
                f"rmse={np.round(report['blocks'][start]['rmse_rh_t_u_v'], 4)}",
                flush=True,
            )

    pooled_err = np.concatenate(val_errors, axis=0)
    pooled_u = np.concatenate(val_hours, axis=0)
    report["pooled"] = metrics(pooled_err)
    report["utc"] = {str(h): round(metrics(pooled_err[pooled_u == h])["skill"], 5) for h in np.unique(pooled_u)}
    report["data_sha256"] = {
        f: file_sha256(data_dir / f) for f in DATA_FILES if official_test or f in ("train.npz", "static.npz")
    }
    print(
        f"POOLED 439h ({preset.upper()}): {report['pooled']['skill']:.6f} "
        f"RMSE={np.round(report['pooled']['rmse_rh_t_u_v'], 5)}",
        flush=True,
    )
    if abs(report["pooled"]["skill"] - cfg["expected_skill"]) > 2e-5:
        raise ValueError(f"Unexpected {preset.upper()} historical skill: {report['pooled']}")

    if official_test:
        if run_dir is None:
            raise ValueError("run_dir is required when official_test=True")
        run_dir = Path(run_dir).resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        save_fold(run_dir / "predictions" / f"{periods[-1][0]}.npz", stmps[-1], test_forecast)
        csv_path, rows = write_validated_csv(test_forecast, times[len(truth):], data_dir, run_dir, cfg["csv_name"])
        report.update(csv=str(csv_path), csv_rows=int(rows), csv_sha256=file_sha256(csv_path))
        write_manifest(run_dir, report)
        print(f"Manifest saved in {run_dir / 'manifest.json'}", flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preset", choices=sorted(PRESETS), default="e276")
    parser.add_argument("--data-dir", type=Path, default=Path("../data"))
    parser.add_argument("--base-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--run-dir", type=Path, default=None)
    parser.add_argument("--official-test", action="store_true", help="Generate validated official-test CSV. Never uploads.")
    args = parser.parse_args()
    out_dir = args.run_dir or (Path("outputs") / f"{args.preset}-kaggle")
    run(args.data_dir, args.base_dir, out_dir if args.official_test else None, preset=args.preset, official_test=args.official_test)
