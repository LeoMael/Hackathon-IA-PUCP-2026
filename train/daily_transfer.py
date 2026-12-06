"""Regional kernels for daily GFS trajectories and chronological ensemble weights."""

from datetime import datetime

import numpy as np

from train.calibracion_gfs import utc_hours
from train.mos_residual import initial_utc_neighbors


def daily_fields(raw, times, *, surface_memory=False):
    """Describe each valid time using only the supplied GFS from its UTC day."""
    dates = np.array([t[:8] for t in times])
    hours = utc_hours(times)
    initial, change, average = (np.empty_like(raw) for _ in range(3))
    history = {}
    if surface_memory:
        trailing, curvature = np.empty_like(raw), np.empty_like(raw)
    for day in np.unique(dates):
        rows = np.flatnonzero(dates == day)
        nearest = rows[np.argmin(abs(hours[rows, None] - np.arange(24)), axis=0)]
        initial[rows] = raw[nearest[0]]
        average[rows] = raw[nearest[::3]].mean(axis=0)
        change[rows] = raw[nearest[(hours[rows] + 3).clip(max=23)]] - raw[nearest[(hours[rows] - 3).clip(min=0)]]
        if surface_memory:
            ordinal = datetime.strptime(day, "%Y%m%d").toordinal()
            prior = [value for stamp, value in history.items() if 0 < ordinal - stamp <= 7]
            trailing[rows] = np.mean(prior, axis=0) if prior else average[rows[0]]
            history[ordinal] = average[rows[0]]
            before = nearest[(hours[rows] - 1).clip(min=0)]
            after = nearest[(hours[rows] + 1).clip(max=23)]
            curvature[rows] = raw[rows] - .5 * (raw[before] + raw[after])
    channels = (raw, change, initial, average)
    if surface_memory:
        channels += (trailing, curvature)
    return np.stack(channels, axis=-1)


class HistoricalBlend:
    def __init__(self):
        self.cross = np.zeros(4)
        self.energy = np.zeros(4)

    def weights(self):
        weight = np.divide(self.cross, self.energy, out=np.full(4, 0.35), where=self.energy > 0)
        return 0.07 + 0.8 * weight.clip(0, 1)

    def observe(self, base, expert, truth):
        delta = expert - base
        self.cross += np.sum(delta * (truth - base), axis=(0, 1, 2), dtype=np.float64)
        self.energy += np.sum(delta**2, axis=(0, 1, 2), dtype=np.float64)


def local_anchor(fields, hours, truth, neighbors):
    """Fit a separate linear transfer per cell and UTC hour before the cutoff."""
    n = len(truth)
    # Nearest coarse cell plus the mean of its surrounding stencil.
    flat = fields[..., :4].reshape(len(hours), -1, 16)
    targets = truth.reshape(n, -1, 4)
    anchor = np.empty((len(hours), len(neighbors), 4))
    for start in range(0, len(neighbors), 64):
        region = slice(start, start + 64)
        stencil = neighbors[region]
        x = np.concatenate((flat[:, stencil[:, 0]], flat[:, stencil].mean(axis=2)), axis=-1)
        for hour in np.unique(hours):
            fit = hours[:n] == hour
            rows = hours == hour
            features = x[:n][fit].transpose(1, 0, 2).astype(np.float64)
            mean = features.mean(axis=1, keepdims=True)
            scale = features.std(axis=1, keepdims=True).clip(min=1e-5)
            features = (features - mean) / scale
            transpose = features.transpose(0, 2, 1)
            y = targets[fit, region].transpose(1, 0, 2)
            bias = y.mean(axis=1, keepdims=True)
            weights = np.linalg.solve(transpose @ features + .2 * fit.sum() * np.eye(x.shape[-1]),
                                      transpose @ (y - bias))
            query = (x[rows].transpose(1, 0, 2) - mean) / scale
            anchor[rows, region] = (bias + query @ weights).transpose(1, 0, 2)
    return anchor.reshape(len(hours), *truth.shape[1:])


def weather_kernel(fields, n):
    gram = 0.
    weights = np.array([.50, .15, .15, .20])
    if fields.shape[-1] == 6:
        weights = np.r_[.7 * weights, .15, .15]
    for k, weight in enumerate(weights):
        x = np.ascontiguousarray(fields[..., k].reshape(len(fields), -1))
        norm = (x**2).sum(axis=1)
        scale = max(norm[:n].mean(), 1e-12)
        dot = (x @ x[:n].T) / scale
        distance = np.maximum(0, (norm[:, None] + norm[:n]) / scale - 2 * dot)
        gram += weight * (.6 * dot + .4 * np.exp(-.5 * distance))
    return gram


def bias_signatures(observed, hours):
    """Regional spread, quadrant means, and six leading bias patterns per variable."""
    n = len(observed)
    signatures = [observed.std(axis=(1, 2))]
    for r in np.array_split(np.arange(observed.shape[1]), min(2, observed.shape[1])):
        for c in np.array_split(np.arange(observed.shape[2]), min(2, observed.shape[2])):
            signatures.append(observed[:, r][:, :, c].mean(axis=(1, 2)))
    blocks = observed.reshape(n, -1, 4).astype(np.float64)
    for h in np.unique(hours):
        mask = hours == h
        blocks[mask] -= blocks[mask].mean(axis=0)
    for v in range(4):
        z = np.ascontiguousarray(blocks[..., v])
        _, vectors = np.linalg.eigh(z.T @ z)
        signatures.append(z @ vectors[:, -6:])
    targets = np.concatenate(signatures, axis=1).astype(np.float64)
    for h in np.unique(hours):
        mask = hours == h
        targets[mask] -= targets[mask].mean(axis=0)
    return targets / targets.std(axis=0).clip(min=.05)


def circulation_kernel(local, observed, hours, days):
    """Learn to recognize historical WRF–GFS bias patterns from GFS alone."""
    n = len(observed)
    targets = bias_signatures(observed, hours[:n])
    x = np.ascontiguousarray(local[:, ::2, ::2].reshape(len(local), -1))
    gram = 0.
    groups = ((days[:n] - days[:n].min()) // 5) % 2
    for group in np.unique(groups):
        mask = groups == group
        train = x[:n][mask]
        ridge = .22 * mask.sum() * np.eye(x.shape[1])
        beta = np.linalg.solve(train.T @ train + ridge, train.T @ targets[mask])
        regime = x @ beta
        residual = targets[mask] - train @ beta
        for center in (3, 9, 15, 21):
            use = abs(hours - center) < 6
            local_weight = np.exp(-.5 * ((hours[:n][mask] - center) / 3.5)**2)
            weighted = train.T * local_weight
            correction = np.linalg.solve(weighted @ train + ridge, weighted @ residual)
            phase_share = 1 - abs(hours[use] - center) / 6
            regime[use] += (x[use] @ correction) * phase_share[:, None]
        gram += regime_similarity(regime, n)
    return gram / len(np.unique(groups))


def regime_similarity(regime, n):
    energy = np.sum(regime**2, axis=1)
    scale = max(energy[:n].mean(), 1e-8)
    similarity = regime @ regime[:n].T / scale
    distance = np.maximum(0, (energy[:, None] + energy[:n]) / scale - 2 * similarity)
    return .45 * similarity + .55 * np.exp(-.5 * distance)


def hourly_noise(block, dates, hours):
    consecutive = (np.diff(dates) == 0) & (np.diff(hours) == 1)
    noise = np.ones(len(hours))
    if consecutive.any():
        innovation = np.mean(np.diff(block, axis=0)**2, axis=(1, 2))
        normalized = innovation / innovation[consecutive].mean(axis=0).clip(min=1e-8)
        for h in np.unique(hours):
            adjacent = consecutive & (abs(hours[1:] - h) <= 2)
            if adjacent.any():
                noise[hours == h] = .35 + .65 * np.clip(normalized[adjacent].mean(), .25, 4)
    return noise


def trajectory_experts(fields, times, gfs, prior_truth, grid, zones, *, noise_scale=1., learn_bias_patterns=False):
    """Predict the trailing queries; prior_truth covers just the leading training rows."""
    n = len(prior_truth)
    hours = utc_hours(times)
    if not 0 < n < len(times) or max(times[:n])[:8] >= min(times[n:])[:8]:
        raise ValueError("Daily transfer requires complete separation of fitting and forecast dates.")
    if not set(hours[n:]) <= set(hours[:n]):
        raise ValueError("No prior examples for a requested UTC hour.")
    dates = np.array([datetime.strptime(t[:8], "%Y%m%d").toordinal() for t in times])
    hour_diff = hours[:, None] - hours[:n]
    day_diff = dates[:, None] - dates[:n]
    phase = np.exp(-.5 * (hour_diff / 3)**2)
    season = .5 * phase * np.exp(-.5 * (day_diff / 21)**2)
    persistence = .55 * (day_diff == 0) * np.exp(-abs(hour_diff) / 3)
    phase_weight = .25 + .75 * phase
    inputs = fields.astype(np.float64)
    for hour in np.unique(hours):
        inputs[hours == hour] -= inputs[:n][hours[:n] == hour].mean(axis=0)
    inputs /= inputs[:n].std(axis=0).clip(min=1e-3)

    bias = np.zeros((24, *prior_truth.shape[1:]), dtype=prior_truth.dtype)
    for hour in np.unique(hours):
        fit = hours[:n] == hour
        bias[hour] = (prior_truth[fit] - gfs[:n][fit]).mean(axis=0)
    direct_y = prior_truth - gfs[:n] - bias[hours[:n]]
    direct_forecast = bias[hours[n:]].astype(np.float64) + gfs[n:]
    anchor = local_anchor(fields, hours, prior_truth, initial_utc_neighbors(grid))
    conditional_y = prior_truth - anchor[:n]
    conditional_forecast = anchor[n:].copy()

    for row, col in zones:
        dy = grid["gfs_lats"][:, None] - grid["wrf_lats"][row].mean()
        dx = (grid["gfs_lons"][None, :] - grid["wrf_lons"][col].mean()) * .985
        spatial = np.exp(-.25 * (dy**2 + dx**2) / .55**2)
        local = inputs * spatial[None, :, :, None, None]
        common = weather_kernel(local, n)
        if learn_bias_patterns:
            response = prior_truth[:, row, col] - gfs[:n, row, col]
            common = .35 * common + .65 * circulation_kernel(local, response, hours, dates)
        cov = common * phase_weight + season
        block = direct_y[:, row, col]
        weights = np.linalg.solve(cov[:n] + .35 * noise_scale * np.eye(n), block.reshape(n, -1))
        direct_forecast[:, row, col] += (cov[n:] @ weights).reshape(-1, *block.shape[1:])
        for components in (slice(0, 2), slice(2, 4)):
            specific = weather_kernel(local[..., components, :], n)
            cov = .5 * (specific + common) * phase_weight + season + persistence
            block = conditional_y[:, row, col, components]
            noise = hourly_noise(block, dates[:n], hours[:n]) if learn_bias_patterns else np.ones(n)
            weights = np.linalg.solve(cov[:n] + .25 * noise_scale * np.diag(noise), block.reshape(n, -1))
            conditional_forecast[:, row, col, components] += (cov[n:] @ weights).reshape(-1, *block.shape[1:])
    return direct_forecast, conditional_forecast
