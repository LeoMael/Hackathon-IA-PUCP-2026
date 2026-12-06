"""Learn convex expert weights separately for the daily mean and within-day variations."""

import numpy as np
from scipy.fft import dctn, idctn

from train.daily_transfer import HistoricalBlend


def split_bands(values, stamps):
    days = np.array([stamp[:8] for stamp in stamps])
    daily = np.empty_like(values)
    for date in np.unique(days):
        rows = days == date
        daily[rows] = values[rows].mean(axis=0)
    h, w = values.shape[1:3]
    fine = (np.arange(h)[:, None] / (2*h))**2 + (np.arange(w)[None, :] / (2*w))**2 > (1/12)**2
    result = []
    for field in (daily, values - daily):
        spectrum = dctn(field, axes=(1, 2), norm="ortho")
        spectrum[:, fine] = 0
        broad = idctn(spectrum, axes=(1, 2), norm="ortho")
        result.extend((broad, field - broad))
    return result


class ScaleBlend:
    def __init__(self):
        self.gram = np.zeros((4, 4, 2, 2))
        self.cross = np.zeros((4, 4, 2))
        self.history = HistoricalBlend()

    def coefficients(self, band):
        prior = np.repeat((self.history.weights() / 2)[:, None], 2, axis=1)
        gram, cross = self.gram[band], self.cross[band]
        penalty = .15 * gram.trace(axis1=1, axis2=2) + 1e-8
        gram = gram + penalty[:, None, None] * np.eye(2)
        cross = cross + penalty[:, None] * prior
        free = np.linalg.solve(gram, cross[..., None])[..., 0]
        # A constrained quadratic optimum lies inside the triangle or on one of its three edges.
        candidates = [free]
        for i in range(2):
            edge = np.zeros_like(free)
            edge[:, i] = (cross[:, i] / gram[:, i, i]).clip(0, 1)
            candidates.append(edge)
        direction = np.array([1., -1.])
        fraction = (((cross - gram[:, :, 1]) @ direction) / (direction @ gram @ direction)).clip(0, 1)
        candidates.append(np.column_stack((fraction, 1 - fraction)))
        candidates = np.stack(candidates, axis=1)
        costs = np.sum(((candidates @ gram) - 2 * cross[:, None]) * candidates, axis=-1)
        costs[(candidates < 0).any(axis=-1) | (candidates.sum(axis=-1) > 1 + 1e-12)] = np.inf
        best = candidates[np.arange(4), costs.argmin(axis=1)]
        return .75 * best + .25 * prior

    def predict(self, base, direct, conditional, stamps):
        result = base.copy()
        pairs = zip(split_bands(direct - base, stamps), split_bands(conditional - base, stamps))
        for band, (a, b) in enumerate(pairs):
            weights = self.coefficients(band)
            result += weights[:, 0] * a + weights[:, 1] * b
        return result

    def observe(self, base, direct, conditional, truth, stamps):
        self.history.observe(base, (direct + conditional) / 2, truth)
        bands = [split_bands(field - base, stamps) for field in (direct, conditional, truth)]
        for band, (a, b, y) in enumerate(zip(*bands)):
            x = np.stack((a.reshape(-1, 4), b.reshape(-1, 4)), axis=-1).transpose(1, 0, 2)
            xt = x.transpose(0, 2, 1)
            self.gram[band] += xt @ x
            self.cross[band] += (xt @ y.reshape(-1, 4).T[..., None])[..., 0]
