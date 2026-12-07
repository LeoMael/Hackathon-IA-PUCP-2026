"""Compute the four E250 cycle experts once per period and cache them for fast experiments.

Mirrors train.predict_cycle exactly (same context, same WRF prior), but stores each
smooth_forecast output separately so blending variants can be replayed in seconds.
Resumable: periods already cached are skipped.
"""

import argparse
from pathlib import Path

import numpy as np

from train.calibracion_gfs import ROLLING_BOUNDARIES, forecast_series, split_rows, utc_hours
from train.cycle_smoother import smooth_forecast

EXPERTS = {
    "regional": dict(radius=.50, wrf_rank=44, observation_noise=.28),
    "regional_regime": dict(radius=.50, wrf_rank=44, observation_noise=.38, continuous=False, regimes=True),
    "local": dict(radius=.35, weather_rank=32, wrf_rank=52, observation_noise=.35),
    "local_regime": dict(radius=.34, weather_rank=36, wrf_rank=52, observation_noise=.40, regimes=True),
}


def main(data_dir, cache_dir, only=None):
    cache_dir.mkdir(parents=True, exist_ok=True)
    times, raw, truth, test_period = forecast_series(data_dir, include_test=True)
    with np.load(data_dir / "static.npz") as archive:
        grid = {key: archive[key] for key in ("wrf_lats", "wrf_lons", "gfs_lats", "gfs_lons")}
    periods = [*zip(ROLLING_BOUNDARIES, ROLLING_BOUNDARIES[1:]), test_period]
    for start, end in periods:
        if only and start not in only:
            continue
        path = cache_dir / f"{start}.npz"
        if path.exists():
            print(start, "cached", flush=True)
            continue
        train, query = split_rows(times, start, end)
        stamps = times[query]
        context = times < end
        prior = truth[:int(train.sum())]
        inputs = raw[context], times[context], prior, grid
        out = {"times": stamps}
        for name, kwargs in EXPERTS.items():
            out[name] = smooth_forecast(*inputs, **kwargs)
            print(start, name, "done", flush=True)
        active = utc_hours(stamps) != 0
        if out["regional"].shape[0] != active.sum():
            raise ValueError(f"{start}: expert rows do not match active hours.")
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp, **out)
        tmp.rename(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--cache-dir", type=Path, default=Path("outputs/y-cache/experts"))
    parser.add_argument("--only", nargs="*", help="Period starts to compute (default: all).")
    args = parser.parse_args()
    main(args.data_dir.resolve(), args.cache_dir.resolve(), args.only)
