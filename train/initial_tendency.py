"""Estimate initial WRF fields using the early hours of the same GFS cycle."""

import numpy as np

from train.calibracion_gfs import interpolate_gfs, utc_hours
from train.mos_residual import initial_utc_neighbors


def midnight_stencils(raw, times, cells):
    midnight = np.flatnonzero(utc_hours(times) == 0)
    indices = {stamp: i for i, stamp in enumerate(times)}
    flat = raw.reshape(len(raw), -1, 4)
    initial = flat[midnight][:, cells]
    changes = []
    for hour in (1, 3, 6):
        rows = [indices.get(f"{times[i][:8]}{hour:02d}", i) for i in midnight]
        changes.append(flat[rows][:, cells] - initial)
    return initial, changes


def midnight_forecast(raw, times, prior_truth, grid):
    n = len(prior_truth)
    if not 0 < n < len(times) or times[n-1][:8] >= times[n][:8]:
        raise ValueError("WRF targets must end before the forecast dates.")
    midnight = np.flatnonzero(utc_hours(times) == 0)
    fit = midnight < n
    anchor = interpolate_gfs(raw[midnight], grid).astype(np.float64)
    cells = initial_utc_neighbors(grid)
    initial, changes = midnight_stencils(raw, times, cells)
    target = (prior_truth[midnight[fit]] - anchor[fit]).reshape(fit.sum(), len(cells), 4)
    forecast = anchor[~fit].reshape((~fit).sum(), len(cells), 4).copy()
    for begin in range(0, len(cells), 80):
        tile = slice(begin, begin+80)
        current = initial[:, tile]
        dynamic = [d[:, tile, :4].reshape(len(d), current.shape[1], -1) for d in changes]
        y = target[:, tile].transpose(1, 0, 2)
        mean_y = y.mean(axis=1, keepdims=True)
        for components in (slice(0, 2), slice(2, 4)):
            local = current[..., components].reshape(len(initial), current.shape[1], -1)
            x = np.concatenate([local, *dynamic], axis=-1).transpose(1, 0, 2).astype(np.float64)
            x -= x[:, fit].mean(axis=1, keepdims=True)
            x /= x[:, fit].std(axis=1, keepdims=True).clip(min=.01)
            # Preserve initialization features; shrink additional tendencies more strongly.
            penalty = np.full(x.shape[-1], .8)
            penalty[:local.shape[-1]] = .05
            train = x[:, fit]
            xt = train.transpose(0, 2, 1)
            beta = np.linalg.solve(xt @ train + fit.sum() * np.diag(penalty),
                                   xt @ (y - mean_y)[..., components])
            update = mean_y[..., components] + x[:, ~fit] @ beta
            forecast[:, tile, components] += update.transpose(1, 0, 2)
    return forecast.reshape(anchor[~fit].shape)
