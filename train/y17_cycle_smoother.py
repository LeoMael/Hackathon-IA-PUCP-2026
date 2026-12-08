"""Copia parametrizable de `train.cycle_smoother` (expertos de E250) usada en Y15-Y17.

Con las variables de entorno por defecto reproduce `cycle_smoother` exactamente (diferencia 0.0).
Variables `CS_*`:
  CS_ZR, CS_ZC      número de zonas en filas/columnas (E250: 5x3). Y17 promedia expertos con varias divisiones.
  CS_ROFF, CS_COFF  desplaza los bordes de las zonas esas celdas.
  CS_ANCHOR, CS_RECT, CS_RECM, CS_MEANF, CS_CLIMREC  constantes internas (sin efecto útil en Y15-Y17).
  CS_BAG            pesos aleatorios por día en las transiciones (bagging; empeoró).
  CS_REGIME         'moist' (E250), 'wind' o 'calm' para definir los regímenes (sin efecto).
  CS_NNW            con ANCH asignado: fracción del anclaje tomada de la U-Net (experimento 3; empeoró).
Infer regional WRF states from hourly GFS by Gaussian conditioning and smoothing."""

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh

from train.calibracion_gfs import hourly_climatology, interpolate_gfs, utc_hours
import os
P = {k: float(os.environ.get("CS_" + k, v)) for k, v in dict(ZR=5, ZC=3, ANCHOR=.55, RECT=38, RECM=32, MEANF=.7, CLIMREC=0).items()}


BAG = int(os.environ.get("CS_BAG", 0))
REGIME = os.environ.get("CS_REGIME", "moist")
ANCH = None   # (anclaje en filas de entrenamiento, anclaje en filas consultadas) o None
NNW = float(os.environ.get("CS_NNW", 1))
ROFF, COFF = int(os.environ.get("CS_ROFF", 0)), int(os.environ.get("CS_COFF", 0))


def _split(n, k, off):
    """k zonas; con off>0 se desplazan los bordes off celdas (la primera y la última quedan más cortas/largas)."""
    if not off:
        return np.array_split(np.arange(n), k)
    parts = [p - off for p in np.array_split(np.arange(n + off), k)]
    parts = [p[(p >= 0) & (p < n)] for p in parts]
    return [p for p in parts if len(p)]


def residual_zones(height, width):
    return [(slice(r[0], r[-1] + 1), slice(c[0], c[-1] + 1))
            for r in _split(height, int(P["ZR"]), ROFF)
            for c in _split(width, int(P["ZC"]), COFF)]


def principal_states(fields, n, rank):
    matrix = fields.reshape(len(fields), -1).astype(np.float64)
    gram = matrix[:n].T @ matrix[:n] / n
    variance, vectors = eigh(gram, subset_by_index=(max(0, len(gram) - rank), len(gram) - 1))
    keep = variance > 1e-7
    scale = np.sqrt(variance[keep])
    return (matrix @ vectors[:, keep]) / scale, (vectors[:, keep] * scale).T


def predictable_weather(features, wrf, hours, dates):
    """Retain GFS directions whose WRF responses agree between disjoint groups of days."""
    n = len(wrf)
    wide, _ = principal_states(features, n, 96)
    if not wide.shape[1]:
        return wide
    groups = (np.unique(dates[:n], return_inverse=True)[1] // 4) % 2
    agreement = np.zeros((wide.shape[1], wide.shape[1]))
    for center in (2., 8., 14., 20.):
        covariances = []
        for group in np.unique(groups):
            keep = groups == group
            weight = np.exp(-.5 * ((hours[:n][keep] - center) / 3.5)**2)
            covariances.append((wide[:n][keep].T * (weight / weight.sum())) @ wrf[keep])
        agreement += covariances[0] @ covariances[-1].T
    gram = .5 * (agreement + agreement.T)
    _, axes = eigh(gram, subset_by_index=(max(0, len(gram) - 22), len(gram) - 1))
    return np.column_stack((wide[:, -16:], wide @ axes))


def fit_transitions(joint, hours, dates, continuous, day_weights):
    n, dims = joint.shape
    identity = np.eye(dims)
    previous = np.flatnonzero((np.diff(hours[:n]) == 1) & (dates[1:n] == dates[:n-1]))
    a, b = joint[previous], joint[previous + 1]
    transitions = []
    for h in range(1, 24):
        phase = np.exp(-.5 * ((hours[previous + 1] - h) / 2.)**2)
        # The first integration step after initialization has its own dynamics.
        phase *= (hours[previous + 1] == 1) == (h == 1)
        if continuous:
            phase *= np.exp2((previous - n) / (24 * P["RECT"]))
        weight = phase * day_weights[previous]
        if BAG:
            udays, inv = np.unique(dates[:n], return_inverse=True)
            bw = np.random.default_rng(BAG).exponential(1., len(udays))[inv]
            weight = weight * bw[previous]
        weight /= max(weight.sum(), 1.)
        weighted = a.T * weight
        transition = cho_solve(cho_factor(weighted @ a + .10 * identity),
                               weighted @ b + .065 * identity).T
        innovation = b - a @ transition.T
        covariance = (innovation.T * weight) @ innovation + .035 * identity
        transitions.append((transition, covariance))
    return transitions


def smooth_days(weather, joint, hours, dates, transitions, noise):
    """Condition on exactly the GFS observations available in each UTC day."""
    n, dims = joint.shape
    nx = weather.shape[1]
    zero = joint[hours[:n] == 0]
    covariance = np.zeros((24, dims, 24, dims))
    covariance[0, :, 0] = zero.T @ zero / len(zero) + .09 * np.eye(dims)
    for h, (transition, innovation) in enumerate(transitions, 1):
        past = covariance[h-1, :, :h].reshape(dims, -1)
        cross = (transition @ past).reshape(dims, h, dims)
        covariance[h, :, :h] = cross
        covariance[:h, :, h] = cross.transpose(1, 2, 0)
        covariance[h, :, h] = cross[:, -1] @ transition.T + innovation
    observed = covariance[:, :nx, :, :nx].reshape(24 * nx, 24 * nx) + noise * np.eye(24 * nx)
    hidden = covariance[:, nx:, :, :nx].reshape(24 * (dims-nx), 24 * nx)
    forecast = np.empty((len(weather) - n, dims - nx))
    gains = {}
    for day in np.unique(dates[n:]):
        rows = np.flatnonzero(dates[n:] == day)
        available = hours[n:][rows]
        key = tuple(available)
        if key not in gains:
            columns = (available[:, None] * nx + np.arange(nx)).ravel()
            gains[key] = cho_solve(cho_factor(observed[np.ix_(columns, columns)]), hidden[:, columns].T)
        estimate = weather[n:][rows].ravel() @ gains[key]
        forecast[rows] = estimate.reshape(24, -1)[available]
    return forecast


def smooth_sequence(weather, joint, hours, dates, transitions, noise):
    """Kalman forward filter and backward smoother; never propagate through a missing hour."""
    n, dims = joint.shape
    nx = weather.shape[1]
    identity = np.eye(dims)
    days = np.array([f"{s[:4]}-{s[4:6]}-{s[6:8]}" for s in dates], dtype="datetime64[D]").astype(int)
    timeline = 24 * days + hours
    midnight = np.flatnonzero((hours[1:n] == 0) & (np.diff(timeline[:n]) == 1))
    a, b = joint[midnight], joint[midnight + 1]
    count = max(len(a), 1)
    reset = cho_solve(cho_factor(a.T @ a + count * .45 * identity), a.T @ b).T
    residual = b - a @ reset.T
    transitions = [(reset, residual.T @ residual / count + .15 * identity), *transitions]
    initial = []
    for h in range(24):
        z = joint[hours[:n] == h]
        initial.append(z.T @ z / len(z) + .12 * identity)
    first = max(0, n - 24)
    filtered, smoothers, priors = [], [], []
    for i in range(first, len(weather)):
        h = hours[i]
        if i == first or timeline[i] - timeline[i-1] != 1:
            mean = np.zeros(dims)
            cov = initial[h]
            gain = None
        else:
            transition, innovation = transitions[h]
            mean = transition @ filtered[-1]
            cross = posterior @ transition.T
            cov = transition @ cross + innovation
            gain = cho_solve(cho_factor(cov), cross.T).T
        kalman = cho_solve(cho_factor(cov[:nx, :nx] + noise * identity[:nx, :nx]), cov[:nx]).T
        filtered.append(mean + kalman @ (weather[i] - mean[:nx]))
        posterior = cov - kalman @ cov[:nx]
        posterior = .5 * (posterior + posterior.T)
        smoothers.append(gain)
        priors.append(mean)
    estimate = np.array(filtered)
    for i in range(len(estimate) - 2, n - first - 1, -1):
        if smoothers[i + 1] is not None:
            estimate[i] += smoothers[i + 1] @ (estimate[i+1] - priors[i+1])
    return estimate[n-first:, nx:]


def moisture_regime(raw, dates, spatial, n):
    region = (raw[..., :2] * (spatial / spatial.sum())[None, :, :, None]).sum(axis=(1, 2))
    days, lookup = np.unique(dates, return_inverse=True)
    conditions = np.stack([[region[lookup == i, 0].mean(), np.ptp(region[lookup == i, 1])]
                           for i in range(len(days))])
    fit = conditions[days < dates[n]]
    standardized = (conditions - fit.mean(axis=0)) / fit.std(axis=0).clip(min=.05)
    dryness = -.70 * standardized[:, 0] + .30 * standardized[:, 1]
    if REGIME != "moist":
        wind = (np.hypot(raw[..., 2], raw[..., 3]) * (spatial / spatial.sum())[None]).sum(axis=(1, 2))
        wc = np.array([wind[lookup == i].mean() for i in range(len(days))])
        wf = wc[days < dates[n]]
        sw = (wc - wf.mean()) / max(wf.std(), .05)
        dryness = sw if REGIME == "wind" else -sw
    return 1 / (1 + np.exp(-1.6 * dryness[lookup].clip(-10, 10)))


def phase_means(values, hours, weights):
    fit = values[:len(weights)]
    return np.stack([np.average(fit[hours == h], axis=0, weights=weights[hours == h]) for h in range(24)])


def estimate_state(x, y, hours, dates, dry, continuous, noise):
    n = len(y)
    mean = np.zeros((24, y.shape[1]))
    if continuous:
        recent = np.exp2((np.arange(n) - n) / (24 * P["RECM"]))
        mean = P["MEANF"] * phase_means(y, hours[:n], recent)
        x = x - P["MEANF"] * phase_means(x, hours[:n], recent)[hours]
        y = y - mean[hours[:n]]
    smoother = smooth_sequence if continuous else smooth_days
    if dry is None:
        joint = np.column_stack((x[:n], y))
        transitions = fit_transitions(joint, hours, dates, continuous, np.ones(n))
        return smoother(x, joint, hours, dates, transitions, noise) + mean[hours[n:]]
    state = np.zeros((len(hours) - n, y.shape[1]))
    for affiliation in (dry, 1 - dry):
        reliability = .15 + .85 * affiliation[:n]
        mx = phase_means(x, hours[:n], reliability)
        my = phase_means(y, hours[:n], reliability)
        weather = x - mx[hours]
        joint = np.column_stack((weather[:n], y - my[hours[:n]]))
        transitions = fit_transitions(joint, hours, dates, continuous, reliability)
        local = smoother(weather, joint, hours, dates, transitions, noise) + my[hours[n:]]
        state += affiliation[n:, None] * local
    return state + mean[hours[n:]]


def smooth_forecast(raw, stamps, prior_truth, grid, *, radius, wrf_rank, observation_noise,
                    continuous=True, regimes=False, weather_rank=None):
    """Return three-hourly maps after midnight, using only WRF from earlier dates."""
    n = len(prior_truth)
    if (len(raw) != len(stamps) or not 0 < n < len(stamps) or np.any(stamps[1:] <= stamps[:-1])
            or stamps[n-1][:8] >= stamps[n][:8]):
        raise ValueError("Expected ordered GFS with training dates strictly before query dates.")
    hours = utc_hours(stamps)
    dates = np.array([s[:8] for s in stamps])
    query = (hours[n:] % 3 == 0) & (hours[n:] != 0)
    coarse = interpolate_gfs(raw, grid)
    if ANCH is None:
        target = prior_truth - P["ANCHOR"] * coarse[:n]
    else:
        target = prior_truth - (NNW * ANCH[0] + (1 - NNW) * P["ANCHOR"] * coarse[:n])
    mean = hourly_climatology(target, hours[:n]) if not P["CLIMREC"] else phase_means(target, hours[:n], np.exp2((np.arange(n) - n) / (24 * P["CLIMREC"])))
    target -= mean[hours[:n]]
    if ANCH is None:
        result = (P["ANCHOR"] * coarse[n:][query] + mean[hours[n:][query]]).astype(np.float64)
    else:
        result = (NNW * ANCH[1] + (1 - NNW) * P["ANCHOR"] * coarse[n:][query] + mean[hours[n:][query]]).astype(np.float64)
    u, v = raw[..., 2], raw[..., 3]
    fields = np.concatenate((raw, np.hypot(u, v)[..., None],
                             (np.gradient(u, axis=2) - np.gradient(v, axis=1))[..., None]), axis=-1)
    fields -= hourly_climatology(fields[:n], hours[:n])[hours]
    fields /= fields[:n].std(axis=0).clip(min=.02)
    if weather_rank is not None:
        # Material tendency on the ~27 km GFS grid; latitude decreases with row number.
        deriv = np.empty_like(raw)
        for day in np.unique(dates):
            rows = np.flatnonzero(dates == day)
            deriv[rows] = np.gradient(raw[rows], hours[rows], axis=0) if len(rows) > 1 else 0.
        deriv += (u[..., None] * np.gradient(raw, axis=2) - v[..., None] * np.gradient(raw, axis=1)) * (3.6 / 27.)
        deriv -= hourly_climatology(deriv[:n], hours[:n])[hours]
        deriv /= deriv[:n].std(axis=0).clip(min=.02)
    for r, c in residual_zones(*target.shape[1:3]):
        dy = grid["gfs_lats"][:, None] - grid["wrf_lats"][r].mean()
        dx = .985 * (grid["gfs_lons"][None, :] - grid["wrf_lons"][c].mean())
        spatial = np.exp(-.5 * (dy**2 + dx**2) / radius**2)
        roi = spatial > .10
        local = fields[:, roi] * spatial[roi][None, :, None]
        block = target[:, r, c]
        scale = block.std(axis=(0, 1, 2)).clip(min=.05)
        y, basis = principal_states(block / scale, n, wrf_rank)
        if weather_rank is None:
            x = predictable_weather(local, y, hours, dates)
        else:
            x, _ = principal_states(local, n, weather_rank)
            tendency, _ = principal_states(deriv[:, roi] * spatial[roi][None, :, None], n, 12)
            x = np.column_stack((x, tendency))
        if x.shape[1] and y.shape[1]:
            dry = moisture_regime(raw, dates, spatial, n) if regimes else None
            state = estimate_state(x, y, hours, dates, dry, continuous, observation_noise)
            result[:, r, c] += (state[query] @ basis).reshape(-1, *block.shape[1:]) * scale
    np.clip(result[..., 0], 0, 100, out=result[..., 0])
    return result
