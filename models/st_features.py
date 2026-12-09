"""Numpy feature builders, copied verbatim from train/st_unet.py by models/export_onnx.py.
Do not edit by hand: change train/st_unet.py and run `python -m models.export_onnx` again."""
import math
from datetime import datetime

import numpy as np
from scipy.ndimage import uniform_filter

LOCAL_OFFSETS = [-24, -18, -12, -6, -3, -2, -1, 0, 1, 2, 3, 6, 12, 18, 24]
SYN_OFFSETS = [-24, -12, -6, -3, 0, 3, 6, 12, 24]


def saturation_vapor_pressure(temp_k):
    tc = np.clip(temp_k - 273.15, -60.0, 50.0)
    return 6.112 * np.exp(17.67 * tc / (tc + 243.5))


def abs_hours(times):
    base = datetime(2024, 1, 1)
    return np.array([int((datetime.strptime(s, "%Y%m%d%H") - base).total_seconds() // 3600) for s in times], dtype=np.int64)


def build_static_terrain(dem, wrf_lats, wrf_lons):
    """Build 9 physically informative 3 km topographic channels (H, W) -> (9, H, W)."""
    dem = dem.astype(np.float32)
    # wrf_lats increases with row index (south->north), wrf_lons increases with col index (west->east).
    dz_dy, dz_dx = np.gradient(dem)
    slope = np.hypot(dz_dx, dz_dy)
    tpi3 = dem - uniform_filter(dem, size=3, mode="nearest")
    tpi9 = dem - uniform_filter(dem, size=9, mode="nearest")
    lap = uniform_filter(dem, size=3, mode="nearest") - dem
    lat_g = np.broadcast_to(wrf_lats[:, None], dem.shape)
    lon_g = np.broadcast_to(wrf_lons[None, :], dem.shape)

    raw_ch = [dem, dz_dx, dz_dy, slope, tpi3, tpi9, lap, lat_g, lon_g]
    norm_ch = [(c - c.mean()) / (c.std() + 1e-6) for c in raw_ch]
    # Keep raw normalized dz_dx, dz_dy separately for orographic lift computation.
    grad_scale = np.std(slope) + 1e-6
    return np.stack(norm_ch, axis=0).astype(np.float32), (dz_dx / grad_scale).astype(np.float32), (dz_dy / grad_scale).astype(np.float32)


def build_synoptic_base(X):
    """Compute 10 synoptic physical channels on the 17x13 GFS grid: RH, T, U, V, speed, div, vort, ev, dTdx, dTdy."""
    rh, temp, u, v = X[..., 0], X[..., 1], X[..., 2], X[..., 3]
    speed = np.hypot(u, v)
    div = np.gradient(u, axis=2) - np.gradient(v, axis=1)
    vort = np.gradient(v, axis=2) + np.gradient(u, axis=1)
    ev = (np.clip(rh, 0.0, 100.0) / 100.0) * saturation_vapor_pressure(temp)
    dt_dx = np.gradient(temp, axis=2)
    dt_dy = -np.gradient(temp, axis=1)
    return np.stack([rh, temp, u, v, speed, div, vort, ev, dt_dx, dt_dy], axis=-1).astype(np.float32)


def build_period_context(X_ctx, times_ctx, G_ctx, S_ctx, offsets, means):
    """Build strictly-causal temporal indices and moving means within context (< end)."""
    ah = abs_hours(times_ctx)
    utc = (ah % 24).astype(np.int64)
    dates = np.array([s[:8] for s in times_ctx])
    idx_map = {int(h): i for i, h in enumerate(ah)}

    def neighbor(i, k):
        while k:
            j = idx_map.get(int(ah[i]) + k)
            if j is not None:
                return j
            k -= int(np.sign(k))
        return i

    win = np.array([[neighbor(i, k) for k in offsets] for i in range(len(times_ctx))], dtype=np.int64)

    # Moving averages on GFS interpolated grid G_ctx (N, H, W, 4).
    csum = np.concatenate([np.zeros((1, *G_ctx.shape[1:]), dtype=np.float64), np.cumsum(G_ctx, axis=0, dtype=np.float64)])
    mean_list = []
    for a, b in means:
        lo = np.searchsorted(ah, ah + a)
        hi = np.searchsorted(ah, ah + b, side="right")
        cnt = np.maximum(hi - lo, 1)[:, None, None, None]
        mean_list.append(((csum[hi] - csum[lo]) / cnt).astype(np.float32))
    m_arr = np.stack(mean_list, axis=1)  # (N, len(means), H, W, 4)

    # Same-day 00 UTC anchor, daily mean, daily T amplitude, daily mean RH (within context).
    day_init = np.empty_like(G_ctx)
    day_mean = np.empty_like(G_ctx)
    day_trange = np.empty((len(times_ctx), *G_ctx.shape[1:3], 1), dtype=np.float32)
    syn_init = np.empty_like(X_ctx)
    syn_mean = np.empty_like(X_ctx)
    for d in np.unique(dates):
        rows = np.flatnonzero(dates == d)
        h0 = rows[np.argmin(utc[rows])]
        day_init[rows] = G_ctx[h0]
        day_mean[rows] = G_ctx[rows].mean(axis=0)
        day_trange[rows, ..., 0] = np.ptp(G_ctx[rows, ..., 1], axis=0)
        syn_init[rows] = X_ctx[h0]
        syn_mean[rows] = X_ctx[rows].mean(axis=0)

    return {
        "ah": ah,
        "utc": utc,
        "dates": dates,
        "win": win,
        "means": m_arr,
        "day_init": day_init,
        "day_mean": day_mean,
        "day_trange": day_trange,
        "syn_init": syn_init,
        "syn_mean": syn_mean,
    }


def assemble_features(rows, G_ctx, X_ctx, S_ctx, ctx, static_ch, dz_dx, dz_dy, stats, *, arch="dual", extra_ctx=None, extra_stats=None):
    """Assemble strictly normalized (x_local, x_syn) for given context row indices."""
    mu, sd, bias, bsd, tr_sd, s_mu, s_sd, x_mu, x_sd, phys_mu, phys_sd = stats
    H, W = static_ch.shape[1:]
    n = len(rows)
    utc = ctx["utc"][rows]

    # Local temporal stack
    if arch in ("dual", "dct", "cnxt", "classic"):
        g_win = (G_ctx[ctx["win"][rows]] - mu) / sd  # (n, 15, H, W, 4)
        g_win = g_win.transpose(0, 1, 4, 2, 3).reshape(n, -1, H, W)
    else:
        # DayCycleSTUNet already sees all 24h via attention; use compact cross-day lags [-24, -6, -1, 0, +1, +6, +24]
        keep = [LOCAL_OFFSETS.index(k) for k in (-24, -6, -1, 0, 1, 6, 24)]
        g_win = (G_ctx[ctx["win"][rows][:, keep]] - mu) / sd
        g_win = g_win.transpose(0, 1, 4, 2, 3).reshape(n, -1, H, W)

    # Moving averages
    m = ((ctx["means"][rows] - mu) / sd).transpose(0, 1, 4, 2, 3).reshape(n, -1, H, W)

    # Same-day cycle anchors
    d_init = ((ctx["day_init"][rows] - mu) / sd).transpose(0, 3, 1, 2)
    d_diff = ((G_ctx[rows] - ctx["day_init"][rows]) / sd).transpose(0, 3, 1, 2)
    d_mean = ((ctx["day_mean"][rows] - mu) / sd).transpose(0, 3, 1, 2)
    d_tr = (ctx["day_trange"][rows] / tr_sd).transpose(0, 3, 1, 2)

    # Local physical forcing at hour t
    g0 = G_ctx[rows]
    u0, v0 = g0[..., 2], g0[..., 3]
    spd = np.hypot(u0, v0)
    oro_lift = u0 * dz_dx[None] + v0 * dz_dy[None]
    cross_slope = -u0 * dz_dy[None] + v0 * dz_dx[None]
    ev = (np.clip(g0[..., 0], 0.0, 100.0) / 100.0) * saturation_vapor_pressure(g0[..., 1])
    # Local 2-hour tendency
    i_plus1 = LOCAL_OFFSETS.index(1)
    i_minus1 = LOCAL_OFFSETS.index(-1)
    dt_g = G_ctx[ctx["win"][rows, i_plus1]] - G_ctx[ctx["win"][rows, i_minus1]]  # t+1 minus t-1
    phys = np.concatenate([np.stack([spd, oro_lift, cross_slope, ev], axis=-1), dt_g], axis=-1)
    phys = ((phys - phys_mu) / phys_sd).transpose(0, 3, 1, 2)

    # Hourly climatology bias anchor + harmonics + midnight indicator
    b_ch = (bias[utc] / bsd).transpose(0, 3, 1, 2)
    ang = (2.0 * np.pi * utc / 24.0).astype(np.float32)
    time_feats = np.stack(
        [
            np.sin(ang), np.cos(ang),
            np.sin(2 * ang), np.cos(2 * ang),
            np.sin(3 * ang), np.cos(3 * ang),
            (utc == 0).astype(np.float32),
        ],
        axis=1,
    )[:, :, None, None] * np.ones((1, 1, H, W), dtype=np.float32)
    st = np.broadcast_to(static_ch[None], (n, *static_ch.shape))

    loc_parts = [g_win, m, d_init, d_diff, d_mean, d_tr, phys, b_ch, st, time_feats]
    if extra_ctx is not None and extra_stats is not None:
        e_mu, e_sd = extra_stats
        e_arr = ((extra_ctx[rows] - e_mu) / e_sd).transpose(0, 3, 1, 2).astype(np.float32)
        loc_parts.append(e_arr)
    x_local = np.concatenate(loc_parts, axis=1).astype(np.float32)

    # Synoptic 17x13 tensor
    if arch in ("dual", "dct", "cnxt", "classic"):
        syn_idx = [LOCAL_OFFSETS.index(k) for k in SYN_OFFSETS]
        xw = ((X_ctx[ctx["win"][rows][:, syn_idx]] - x_mu) / x_sd).transpose(0, 1, 4, 2, 3).reshape(n, -1, 17, 13)
        si = ((ctx["syn_init"][rows] - x_mu) / x_sd).transpose(0, 3, 1, 2)
        sm = ((ctx["syn_mean"][rows] - x_mu) / x_sd).transpose(0, 3, 1, 2)
        sp = ((S_ctx[rows] - s_mu) / s_sd).transpose(0, 3, 1, 2)
        x_syn = np.concatenate([xw, si, sm, sp], axis=1).astype(np.float32)
    else:
        # Compact synoptic per hour (temporal attention in DayCycleSTUNet mixes across the 24h)
        syn_idx = [LOCAL_OFFSETS.index(k) for k in (-24, -6, 0, 6)]
        xw = ((X_ctx[ctx["win"][rows][:, syn_idx]] - x_mu) / x_sd).transpose(0, 1, 4, 2, 3).reshape(n, -1, 17, 13)
        sp = ((S_ctx[rows] - s_mu) / s_sd).transpose(0, 3, 1, 2)
        x_syn = np.concatenate([xw, sp], axis=1).astype(np.float32)

    return x_local, x_syn
