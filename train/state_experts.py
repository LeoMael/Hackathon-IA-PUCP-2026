"""Enhanced physical state-space smoother experts for high-resolution Andean downscaling.

Extends train.cycle_smoother with:
- True atmospheric physics channels (vorticity, divergence, vapor pressure, horizontal gradients)
- Separate thermodynamic (RH, T) vs wind (U, V) WRF latent subspaces
- Overlapping seam-free zone tiling and finer spatial partitions
- Wind/easterly-flow regime conditioning alongside moisture regime
- Multi-scale GFS spatial radii and variable-specific GFS coupling
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve, eigh

from train.calibracion_gfs import ROLLING_BOUNDARIES, forecast_series, hourly_climatology, interpolate_gfs, split_rows, utc_hours
from train.cycle_smoother import estimate_state, moisture_regime, predictable_weather, principal_states
from train.ensemble_residual import residual_zones


def saturation_vapor_pressure(temp_k):
    """Tetens formula in hPa for temperature in Kelvin."""
    tc = np.clip(temp_k - 273.15, -60.0, 50.0)
    return 6.112 * np.exp(17.67 * tc / (tc + 243.5))


def build_gfs_fields(raw, n, hours, *, rich_physics=False):
    """Construct standardized hourly GFS anomaly channels (row 0 = north, col 0 = west)."""
    rh, temp, u, v = raw[..., 0], raw[..., 1], raw[..., 2], raw[..., 3]
    speed = np.hypot(u, v)
    # Row index increases southward, so d/dy = -d/drow.
    div = np.gradient(u, axis=2) - np.gradient(v, axis=1)
    channels = [raw, speed[..., None], div[..., None]]
    if rich_physics:
        vort = np.gradient(v, axis=2) + np.gradient(u, axis=1)
        vapor = (np.clip(rh, 0.0, 100.0) / 100.0) * saturation_vapor_pressure(temp)
        dt_dx = np.gradient(temp, axis=2)
        dt_dy = -np.gradient(temp, axis=1)
        drh_dx = np.gradient(rh, axis=2)
        drh_dy = -np.gradient(rh, axis=1)
        channels.append(np.stack((vort, vapor, dt_dx, dt_dy, drh_dx, drh_dy), axis=-1))
    fields = np.concatenate(channels, axis=-1).astype(np.float64)
    fields -= hourly_climatology(fields[:n], hours[:n])[hours]
    fields /= fields[:n].std(axis=0).clip(min=0.02)
    return fields


def build_material_tendency(raw, n, hours, dates):
    """Material tendency D/Dt = d/dt + u d/dx + v d/dy on the ~27 km GFS grid."""
    u, v = raw[..., 2], raw[..., 3]
    deriv = np.empty_like(raw, dtype=np.float64)
    for day in np.unique(dates):
        rows = np.flatnonzero(dates == day)
        deriv[rows] = np.gradient(raw[rows], hours[rows], axis=0) if len(rows) > 1 else 0.0
    deriv += (u[..., None] * np.gradient(raw, axis=2) - v[..., None] * np.gradient(raw, axis=1)) * (3.6 / 27.0)
    deriv -= hourly_climatology(deriv[:n], hours[:n])[hours]
    deriv /= deriv[:n].std(axis=0).clip(min=0.02)
    return deriv


def wind_regime(raw, dates, spatial, n):
    """Diagnose strong easterly cross-barrier synoptic flow vs weak/westerly flow per day."""
    w = (spatial / spatial.sum())[None, :, :, None]
    region = (raw[..., 2:4] * w).sum(axis=(1, 2))
    speed = (np.hypot(raw[..., 2], raw[..., 3]) * (spatial / spatial.sum())[None, :, :]).sum(axis=(1, 2))
    days, lookup = np.unique(dates, return_inverse=True)
    conditions = np.stack(
        [[region[lookup == i, 0].mean(), speed[lookup == i].mean()] for i in range(len(days))]
    )
    fit = conditions[days < dates[n]]
    standardized = (conditions - fit.mean(axis=0)) / fit.std(axis=0).clip(min=0.05)
    easterly = -0.65 * standardized[:, 0] + 0.35 * standardized[:, 1]
    return 1.0 / (1.0 + np.exp(-1.5 * np.clip(easterly[lookup], -10.0, 10.0)))


def make_zone_specs(height, width, zone_mode="default"):
    """Return list of (row_slice, col_slice, 2D weight_mask) covering the WRF grid."""
    if zone_mode == "default":
        return [(r, c, None) for r, c in residual_zones(height, width)]
    if zone_mode == "coarse_4x2":
        return [
            (slice(r[0], r[-1] + 1), slice(c[0], c[-1] + 1), None)
            for r in np.array_split(np.arange(height), min(4, height))
            for c in np.array_split(np.arange(width), min(2, width))
        ]
    if zone_mode == "fine":
        return [
            (slice(r[0], r[-1] + 1), slice(c[0], c[-1] + 1), None)
            for r in np.array_split(np.arange(height), min(7, height))
            for c in np.array_split(np.arange(width), min(4, width))
        ]
    if zone_mode == "shifted":
        # Half-shifted 6x4 grid to average out 5x3 seam boundaries.
        r_edges = [0, 7, 21, 35, 49, 63, height]
        c_edges = [0, 6, 17, 29, width]
        return [
            (slice(r0, r1), slice(c0, c1), None)
            for r0, r1 in zip(r_edges[:-1], r_edges[1:])
            for c0, c1 in zip(c_edges[:-1], c_edges[1:])
        ]
    if zone_mode == "overlap":
        # Smoothly overlapping raised-cosine tiles (zero hard seams).
        r_size = min(20, height)
        c_size = min(14, width)
        r_starts = [r for r in (0, 10, 20, 30, 40, 50) if r < height] or [0]
        c_starts = [c for c in (0, 7, 15, 21) if c < width] or [0]
        specs = []
        for r0 in r_starts:
            r1 = min(r0 + r_size, height)
            rh = r1 - r0
            if rh <= 0:
                continue
            wr = np.sin(np.pi * (np.arange(rh) + 0.5) / rh) ** 2 + 0.05
            if r0 == 0:
                wr[: rh // 2] = 1.05
            if r1 == height:
                wr[rh // 2 :] = 1.05
            for c0 in c_starts:
                c1 = min(c0 + c_size, width)
                cw = c1 - c0
                if cw <= 0:
                    continue
                wc = np.sin(np.pi * (np.arange(cw) + 0.5) / cw) ** 2 + 0.05
                if c0 == 0:
                    wc[: cw // 2] = 1.05
                if c1 == width:
                    wc[cw // 2 :] = 1.05
                specs.append((slice(r0, r1), slice(c0, c1), wr[:, None] * wc[None, :]))
        return specs
    if zone_mode == "overlap_fine":
        # Finer smoothly overlapping raised-cosine tiles (14x10 stepped by 7x5) for high-res wind/valley detail.
        r_size = min(14, height)
        c_size = min(10, width)
        r_starts = list(range(0, max(1, height - r_size + 1), max(1, r_size // 2)))
        if r_starts[-1] + r_size < height:
            r_starts.append(height - r_size)
        c_starts = list(range(0, max(1, width - c_size + 1), max(1, c_size // 2)))
        if c_starts[-1] + c_size < width:
            c_starts.append(width - c_size)
        specs = []
        for r0 in r_starts:
            r1 = min(r0 + r_size, height)
            rh = r1 - r0
            wr = np.sin(np.pi * (np.arange(rh) + 0.5) / rh) ** 2 + 0.05
            if r0 == 0:
                wr[: rh // 2] = 1.05
            if r1 == height:
                wr[rh // 2 :] = 1.05
            for c0 in c_starts:
                c1 = min(c0 + c_size, width)
                cw = c1 - c0
                wc = np.sin(np.pi * (np.arange(cw) + 0.5) / cw) ** 2 + 0.05
                if c0 == 0:
                    wc[: cw // 2] = 1.05
                if c1 == width:
                    wc[cw // 2 :] = 1.05
                specs.append((slice(r0, r1), slice(c0, c1), wr[:, None] * wc[None, :]))
        return specs
    raise ValueError(f"Unknown zone_mode: {zone_mode}")


def smooth_forecast_v2(
    raw,
    stamps,
    prior_truth,
    grid,
    *,
    radius=0.35,
    wrf_rank=52,
    observation_noise=0.35,
    continuous=True,
    regime_mode="none",
    weather_rank=None,
    rich_physics=False,
    family_split=False,
    var_split=False,
    zone_mode="default",
    anchor_alpha=0.55,
    tendency_rank=12,
    use_tendency=None,
):
    """Enhanced strictly-causal state-space smoother for 03-21 UTC hours."""
    n = len(prior_truth)
    if (
        len(raw) != len(stamps)
        or not 0 < n < len(stamps)
        or np.any(stamps[1:] <= stamps[:-1])
        or stamps[n - 1][:8] >= stamps[n][:8]
    ):
        raise ValueError("Expected ordered GFS with training dates strictly before query dates.")

    hours = utc_hours(stamps)
    dates = np.array([s[:8] for s in stamps])
    query = (hours[n:] % 3 == 0) & (hours[n:] != 0)
    coarse = interpolate_gfs(raw, grid)
    alpha = np.broadcast_to(np.asarray(anchor_alpha, dtype=np.float64), (4,))
    target = prior_truth - alpha * coarse[:n]
    mean = hourly_climatology(target, hours[:n])
    target -= mean[hours[:n]]
    base_out = (alpha * coarse[n:][query] + mean[hours[n:][query]]).astype(np.float64)

    fields = build_gfs_fields(raw, n, hours, rich_physics=rich_physics)
    add_tendency = (weather_rank is not None) if use_tendency is None else bool(use_tendency)
    deriv = build_material_tendency(raw, n, hours, dates) if add_tendency else None

    h, w = target.shape[1:3]
    accum = np.zeros_like(base_out)
    weight_sum = np.zeros((h, w), dtype=np.float64)
    if var_split:
        families = (slice(0, 1), slice(1, 2), slice(2, 3), slice(3, 4))
    elif family_split:
        families = (slice(0, 2), slice(2, 4))
    else:
        families = (slice(0, 4),)

    for r, c, tile_w in make_zone_specs(h, w, zone_mode):
        dy = grid["gfs_lats"][:, None] - grid["wrf_lats"][r].mean()
        dx = 0.985 * (grid["gfs_lons"][None, :] - grid["wrf_lons"][c].mean())
        spatial = np.exp(-0.5 * (dy**2 + dx**2) / radius**2)
        roi = spatial > 0.10
        if not np.any(roi):
            roi[np.unravel_index(np.argmax(spatial), spatial.shape)] = True
        local = fields[:, roi] * spatial[roi][None, :, None]
        if deriv is not None:
            tendency, _ = principal_states(deriv[:, roi] * spatial[roi][None, :, None], n, tendency_rank)
        else:
            tendency = None

        if regime_mode == "moisture":
            aff = moisture_regime(raw, dates, spatial, n)
        elif regime_mode == "wind":
            aff = wind_regime(raw, dates, spatial, n)
        elif regime_mode == "none":
            aff = None
        else:
            raise ValueError(f"Unknown regime_mode: {regime_mode}")

        tw = np.ones((r.stop - r.start, c.stop - c.start), dtype=np.float64) if tile_w is None else tile_w
        weight_sum[r, c] += tw

        for fam in families:
            block = target[:, r, c, fam]
            scale = block.std(axis=(0, 1, 2)).clip(min=0.05)
            y, basis = principal_states(block / scale, n, wrf_rank)
            if weather_rank is None:
                x = predictable_weather(local, y, hours, dates)
                if tendency is not None:
                    x = np.column_stack((x, tendency))
            else:
                x, _ = principal_states(local, n, weather_rank)
                if tendency is not None:
                    x = np.column_stack((x, tendency))
            if x.shape[1] and y.shape[1]:
                state = estimate_state(x, y, hours, dates, aff, continuous, observation_noise)
                delta = (state[query] @ basis).reshape(-1, *block.shape[1:]) * scale
                accum[:, r, c, fam] += delta * tw[None, :, :, None]

    result = base_out + accum / np.maximum(weight_sum[None, :, :, None], 1e-12)
    np.clip(result[..., 0], 0.0, 100.0, out=result[..., 0])
    return result


# Curated suite of physically diverse state-space experts.
EXPERT_SUITE = {
    # Tight-radius local pair (motivated by Y15, plus richer physics / overlap)
    "tight_local": dict(
        radius=0.15, weather_rank=32, wrf_rank=52, observation_noise=0.35,
        continuous=True, regime_mode="none", rich_physics=False, family_split=False, zone_mode="default",
    ),
    "tight_local_regime": dict(
        radius=0.15, weather_rank=36, wrf_rank=52, observation_noise=0.40,
        continuous=True, regime_mode="moisture", rich_physics=False, family_split=False, zone_mode="default",
    ),
    # Tight-radius regional pair (motivated by Y16)
    "tight_regional": dict(
        radius=0.25, wrf_rank=44, observation_noise=0.28,
        continuous=True, regime_mode="none", rich_physics=False, family_split=False, zone_mode="default",
    ),
    "tight_regional_regime": dict(
        radius=0.35, wrf_rank=44, observation_noise=0.38,
        continuous=False, regime_mode="moisture", rich_physics=False, family_split=False, zone_mode="default",
    ),
    # NEW 1: Family-split (dedicated RH/T vs U/V subspaces!) + rich physics (vorticity, vapor, gradients)
    "phys_split_local": dict(
        radius=0.22, weather_rank=40, wrf_rank=56, observation_noise=0.38,
        continuous=True, regime_mode="none", rich_physics=True, family_split=True, zone_mode="default",
        tendency_rank=16,
    ),
    "phys_split_regional": dict(
        radius=0.40, wrf_rank=52, observation_noise=0.34,
        continuous=True, regime_mode="none", rich_physics=True, family_split=True, zone_mode="default",
        use_tendency=True, tendency_rank=12,
    ),
    # NEW 2: Seam-free overlapping tiles + family split + tight radius
    "overlap_split_local": dict(
        radius=0.18, weather_rank=36, wrf_rank=56, observation_noise=0.38,
        continuous=True, regime_mode="moisture", rich_physics=True, family_split=True, zone_mode="overlap",
        tendency_rank=14,
    ),
    "overlap_split_regional": dict(
        radius=0.36, wrf_rank=48, observation_noise=0.34,
        continuous=True, regime_mode="none", rich_physics=True, family_split=True, zone_mode="overlap",
    ),
    # NEW 3: Wind/easterly-flow regime + rich physics + fine 7x4 zones
    "wind_regime_fine": dict(
        radius=0.20, weather_rank=36, wrf_rank=48, observation_noise=0.40,
        continuous=True, regime_mode="wind", rich_physics=True, family_split=True, zone_mode="fine",
        tendency_rank=14,
    ),
    "wind_regime_regional": dict(
        radius=0.45, wrf_rank=48, observation_noise=0.36,
        continuous=False, regime_mode="wind", rich_physics=True, family_split=True, zone_mode="default",
    ),
    # NEW 4: Ultra-local shifted zones (radius=0.12) targeting fine 3 km wind/valley channels
    "ultra_local_shifted": dict(
        radius=0.12, weather_rank=28, wrf_rank=52, observation_noise=0.38,
        continuous=True, regime_mode="none", rich_physics=True, family_split=True, zone_mode="shifted",
        tendency_rank=14,
    ),
    # --- ROUND 2: Seam-free OVERLAP + Fine-Overlap + Per-Variable + Non-Continuous Regimes ---
    # Overlap non-continuous moisture regime (mirroring E250's strongest standalone expert!)
    "overlap_reg_regime": dict(
        radius=0.45, wrf_rank=48, observation_noise=0.36,
        continuous=False, regime_mode="moisture", rich_physics=True, family_split=True, zone_mode="overlap",
    ),
    # Overlap standard-physics (cleaner GFS signal, zero noise from extra gradients, joint PCA)
    "overlap_clean_reg": dict(
        radius=0.45, wrf_rank=52, observation_noise=0.28,
        continuous=True, regime_mode="none", rich_physics=False, family_split=False, zone_mode="overlap",
    ),
    "overlap_clean_reg_regime": dict(
        radius=0.45, wrf_rank=52, observation_noise=0.38,
        continuous=False, regime_mode="moisture", rich_physics=False, family_split=False, zone_mode="overlap",
    ),
    # Overlap tight local (radius=0.14) with clean physics + moisture regime (beats Y15 without seams!)
    "overlap_tight_local": dict(
        radius=0.14, weather_rank=32, wrf_rank=56, observation_noise=0.34,
        continuous=True, regime_mode="none", rich_physics=False, family_split=False, zone_mode="overlap",
    ),
    "overlap_tight_local_regime": dict(
        radius=0.14, weather_rank=36, wrf_rank=56, observation_noise=0.40,
        continuous=True, regime_mode="moisture", rich_physics=False, family_split=False, zone_mode="overlap",
    ),
    # Fine-overlap (14x10 cosine tiles!) with tight radius + wind regime -> laser-focused on fine 3 km U/V!
    "overlap_fine_wind": dict(
        radius=0.16, weather_rank=32, wrf_rank=48, observation_noise=0.36,
        continuous=True, regime_mode="wind", rich_physics=False, family_split=True, zone_mode="overlap_fine",
        tendency_rank=12,
    ),
    "overlap_fine_local": dict(
        radius=0.15, weather_rank=32, wrf_rank=48, observation_noise=0.34,
        continuous=True, regime_mode="none", rich_physics=False, family_split=False, zone_mode="overlap_fine",
        tendency_rank=12,
    ),
    # Per-variable dedicated subspaces (RH, T, U, V each get 40 dedicated modes on overlap!)
    "overlap_varsplit_reg": dict(
        radius=0.32, wrf_rank=40, observation_noise=0.32,
        continuous=True, regime_mode="none", rich_physics=True, var_split=True, zone_mode="overlap",
    ),
    "overlap_varsplit_loc": dict(
        radius=0.18, weather_rank=32, wrf_rank=40, observation_noise=0.36,
        continuous=True, regime_mode="moisture", rich_physics=True, var_split=True, zone_mode="overlap",
        tendency_rank=12,
    ),
    # Wide synoptic overlap (radius=0.75) for broad-scale Pacific/Amazon moisture & pressure
    "overlap_wide_synoptic": dict(
        radius=0.75, wrf_rank=48, observation_noise=0.30,
        continuous=True, regime_mode="moisture", rich_physics=True, family_split=True, zone_mode="overlap",
    ),
    # --- ROUND 3: Wind-targeted fine-overlap + variable-specific GFS coupling + daily wind regime ---
    "overlap_fine_varsplit_tight": dict(
        radius=0.12, weather_rank=28, wrf_rank=36, observation_noise=0.36,
        continuous=True, regime_mode="moisture", rich_physics=False, var_split=True, zone_mode="overlap_fine",
        tendency_rank=12,
    ),
    "overlap_fine_wind_daily": dict(
        radius=0.22, wrf_rank=48, observation_noise=0.36,
        continuous=False, regime_mode="wind", rich_physics=False, family_split=True, zone_mode="overlap_fine",
    ),
    "overlap_alpha_local": dict(
        radius=0.15, weather_rank=34, wrf_rank=52, observation_noise=0.38,
        continuous=True, regime_mode="moisture", rich_physics=True, family_split=True, zone_mode="overlap",
        anchor_alpha=[0.45, 0.85, 0.35, 0.35], tendency_rank=14,
    ),
    "overlap_alpha_reg": dict(
        radius=0.40, wrf_rank=48, observation_noise=0.34,
        continuous=False, regime_mode="moisture", rich_physics=True, family_split=True, zone_mode="overlap",
        anchor_alpha=[0.45, 0.85, 0.35, 0.35],
    ),
    # --- ROUND 4: Coarse 4x2 + Shifted + Fine 7x4 clean zone-diverse E250 experts ---
    "coarse_4x2_reg": dict(
        radius=0.50, wrf_rank=48, observation_noise=0.28,
        continuous=True, regime_mode="none", rich_physics=False, family_split=False, zone_mode="coarse_4x2",
    ),
    "coarse_4x2_reg_regime": dict(
        radius=0.50, wrf_rank=48, observation_noise=0.38,
        continuous=False, regime_mode="moisture", rich_physics=False, family_split=False, zone_mode="coarse_4x2",
    ),
    "coarse_4x2_loc": dict(
        radius=0.32, weather_rank=34, wrf_rank=54, observation_noise=0.35,
        continuous=True, regime_mode="none", rich_physics=False, family_split=False, zone_mode="coarse_4x2",
    ),
    "shifted_clean_reg": dict(
        radius=0.40, wrf_rank=46, observation_noise=0.30,
        continuous=True, regime_mode="none", rich_physics=False, family_split=False, zone_mode="shifted",
    ),
    "shifted_clean_loc": dict(
        radius=0.22, weather_rank=32, wrf_rank=52, observation_noise=0.36,
        continuous=True, regime_mode="moisture", rich_physics=False, family_split=False, zone_mode="shifted",
    ),
    "fine_7x4_clean_reg": dict(
        radius=0.32, wrf_rank=44, observation_noise=0.30,
        continuous=True, regime_mode="none", rich_physics=False, family_split=False, zone_mode="fine",
    ),
    "fine_7x4_clean_loc": dict(
        radius=0.18, weather_rank=32, wrf_rank=48, observation_noise=0.36,
        continuous=True, regime_mode="moisture", rich_physics=False, family_split=False, zone_mode="fine",
    ),
    # --- ROUND 5: Sharp lower observation_noise (0.20/0.25) combined with seam-free overlap + rich physics ---
    "overlap_sharp_reg": dict(
        radius=0.25, wrf_rank=44, observation_noise=0.20,
        continuous=True, regime_mode="none", rich_physics=False, family_split=False, zone_mode="overlap",
    ),
    "overlap_sharp_loc": dict(
        radius=0.15, weather_rank=32, wrf_rank=44, observation_noise=0.25,
        continuous=True, regime_mode="none", rich_physics=False, family_split=False, zone_mode="overlap",
    ),
    "overlap_sharp_split_loc": dict(
        radius=0.15, weather_rank=34, wrf_rank=48, observation_noise=0.25,
        continuous=True, regime_mode="none", rich_physics=True, family_split=True, zone_mode="overlap",
        tendency_rank=14,
    ),
    "overlap_sharp_fine_loc": dict(
        radius=0.15, weather_rank=32, wrf_rank=42, observation_noise=0.25,
        continuous=True, regime_mode="none", rich_physics=False, family_split=False, zone_mode="overlap_fine",
    ),
    "coarse_4x2_sharp_reg": dict(
        radius=0.25, wrf_rank=44, observation_noise=0.20,
        continuous=True, regime_mode="none", rich_physics=False, family_split=False, zone_mode="coarse_4x2",
    ),
    "coarse_4x2_sharp_loc": dict(
        radius=0.15, weather_rank=32, wrf_rank=40, observation_noise=0.25,
        continuous=True, regime_mode="none", rich_physics=False, family_split=False, zone_mode="coarse_4x2",
    ),
    "fine_7x4_sharp_reg": dict(
        radius=0.25, wrf_rank=44, observation_noise=0.20,
        continuous=True, regime_mode="none", rich_physics=False, family_split=False, zone_mode="fine",
    ),
    "fine_7x4_sharp_loc": dict(
        radius=0.15, weather_rank=32, wrf_rank=40, observation_noise=0.25,
        continuous=True, regime_mode="none", rich_physics=False, family_split=False, zone_mode="fine",
    ),
    "shifted_sharp_reg": dict(
        radius=0.25, wrf_rank=44, observation_noise=0.20,
        continuous=True, regime_mode="none", rich_physics=False, family_split=False, zone_mode="shifted",
    ),
    "shifted_sharp_loc": dict(
        radius=0.15, weather_rank=32, wrf_rank=40, observation_noise=0.25,
        continuous=True, regime_mode="none", rich_physics=False, family_split=False, zone_mode="shifted",
    ),
}


def _compute_one(task):
    data_dir, out_dir, name, kwargs, start, end = task
    path = out_dir / name / f"{start}.npz"
    if path.exists():
        return f"{name}/{start} cached"
    times, raw, truth, _ = forecast_series(data_dir, include_test=True)
    with np.load(data_dir / "static.npz") as archive:
        grid = {k: archive[k] for k in ("wrf_lats", "wrf_lons", "gfs_lats", "gfs_lons")}
    train, query = split_rows(times, start, end)
    stamps = times[query]
    context = times < end
    prior = truth[: int(train.sum())]
    pred = smooth_forecast_v2(raw[context], times[context], prior, grid, **kwargs).astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, times=stamps, predictions=pred)
    tmp.rename(path)
    return f"{name}/{start} done {pred.shape}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("../data"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/state-experts"))
    parser.add_argument("--experts", nargs="*", default=list(EXPERT_SUITE.keys()))
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--include-test", action="store_true")
    args = parser.parse_args()

    times, _, _, test_period = forecast_series(args.data_dir.resolve(), include_test=args.include_test)
    periods = list(zip(ROLLING_BOUNDARIES, ROLLING_BOUNDARIES[1:]))
    if args.include_test and test_period:
        periods.append(test_period)

    tasks = [
        (args.data_dir.resolve(), args.out_dir.resolve(), name, EXPERT_SUITE[name], start, end)
        for name in args.experts
        for start, end in periods
    ]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for msg in pool.map(_compute_one, tasks):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
