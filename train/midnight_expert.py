"""Enhanced strictly-causal 00 UTC initialization downscaler using recency, moisture physics, and +/- tendencies."""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np

from train.calibracion_gfs import ROLLING_BOUNDARIES, forecast_series, interpolate_gfs, split_rows, utc_hours
from train.mos_residual import initial_utc_neighbors
from train.state_experts import saturation_vapor_pressure


def midnight_forecast_v2(raw_ctx, times_ctx, prior_truth, grid, *, halflife=22.0, ridge_local=0.05, ridge_dyn=0.90):
    """Estimate 00 UTC WRF fields using recency-weighted ridge on GFS init, vapor pressure, and [-3,-1,+1,+3,+6]h tendencies."""
    n = len(prior_truth)
    if not 0 < n < len(times_ctx) or times_ctx[n - 1][:8] >= times_ctx[n][:8]:
        raise ValueError("WRF targets must end before the forecast dates.")
    midnight = np.flatnonzero(utc_hours(times_ctx) == 0)
    fit = midnight < n
    base = datetime(2024, 1, 1)
    ah = np.array([int((datetime.strptime(s, "%Y%m%d%H") - base).total_seconds() // 3600) for s in times_ctx])
    idx_map = {int(h): i for i, h in enumerate(ah)}

    anchor = interpolate_gfs(raw_ctx[midnight], grid).astype(np.float64)
    cells = initial_utc_neighbors(grid)

    ev = (np.clip(raw_ctx[..., 0], 0.0, 100.0) / 100.0) * saturation_vapor_pressure(raw_ctx[..., 1])
    raw5 = np.concatenate([raw_ctx, ev[..., None]], axis=-1).astype(np.float64)
    flat = raw5.reshape(len(raw5), -1, 5)
    initial = flat[midnight][:, cells]

    changes = []
    for dh in (-3, -1, 1, 3, 6):
        rows = [idx_map.get(int(ah[i]) + dh, i) for i in midnight]
        changes.append(flat[rows][:, cells, :4] - initial[..., :4])

    age_days = (ah[midnight[fit]] - ah[midnight[fit]].max()) / 24.0
    w_rec = np.exp2(age_days / halflife)
    w_rec = w_rec / w_rec.mean()

    target = (prior_truth[midnight[fit]] - anchor[fit]).reshape(fit.sum(), len(cells), 4)
    forecast = anchor[~fit].reshape((~fit).sum(), len(cells), 4).copy()

    for begin in range(0, len(cells), 80):
        tile = slice(begin, begin + 80)
        current = initial[:, tile]
        dynamic = [d[:, tile, :4].reshape(len(d), current.shape[1], -1) for d in changes]
        y = target[:, tile].transpose(1, 0, 2)
        mean_y = np.average(y, axis=1, weights=w_rec)[:, None, :]
        for components, use_ev in ((slice(0, 2), True), (slice(2, 4), False)):
            loc_ch = np.concatenate([current[..., :2], current[..., 4:5]], axis=-1) if use_ev else current[..., 2:4]
            local = loc_ch.reshape(len(initial), current.shape[1], -1)
            x = np.concatenate([local, *dynamic], axis=-1).transpose(1, 0, 2).astype(np.float64)
            xm = np.average(x[:, fit], axis=1, weights=w_rec)[:, None, :]
            xs = np.sqrt(np.average((x[:, fit] - xm) ** 2, axis=1, weights=w_rec))[:, None, :].clip(min=0.01)
            x = (x - xm) / xs
            penalty = np.full(x.shape[-1], ridge_dyn)
            penalty[: local.shape[-1]] = ridge_local
            tr = x[:, fit]
            tr_w = tr.transpose(0, 2, 1) * w_rec[None, None, :]
            beta = np.linalg.solve(tr_w @ tr + fit.sum() * np.diag(penalty), tr_w @ (y - mean_y)[..., components])
            update = mean_y[..., components] + x[:, ~fit] @ beta
            forecast[:, tile, components] += update.transpose(1, 0, 2)

    out = forecast.reshape(anchor[~fit].shape)
    np.clip(out[..., 0], 0.0, 100.0, out=out[..., 0])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("../data"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/midnight-v2"))
    parser.add_argument("--halflife", type=float, default=22.0)
    parser.add_argument("--include-test", action="store_true")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    times, raw, truth, test_period = forecast_series(args.data_dir.resolve(), include_test=args.include_test)
    with np.load(args.data_dir.resolve() / "static.npz") as z:
        grid = {k: z[k] for k in ("wrf_lats", "wrf_lons", "gfs_lats", "gfs_lons")}

    periods = list(zip(ROLLING_BOUNDARIES, ROLLING_BOUNDARIES[1:]))
    if args.include_test and test_period:
        periods.append(test_period)

    for start, end in periods:
        path = out_dir / f"{start}.npz"
        train, query = split_rows(times, start, end)
        stamps = times[query]
        m_z = utc_hours(stamps) == 0
        ctx = times < end
        pred0 = midnight_forecast_v2(raw[ctx], times[ctx], truth[: int(train.sum())], grid, halflife=args.halflife)
        # Store in full stamps shape (00 UTC rows populated, others zero — only ~active used by SimpleSimplexBlend)
        full = np.zeros((len(stamps), 70, 35, 4), dtype=np.float32)
        full[m_z] = pred0.astype(np.float32)
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, times=stamps, predictions=full)
        tmp.rename(path)
        print(f"midnight_v2/{start} done ({int(m_z.sum())} midnight rows)", flush=True)


if __name__ == "__main__":
    main()
