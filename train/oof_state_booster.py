"""Strictly-Causal Block-OOF State-Space + 2.5D Nonlinear Physics Residual Booster.

Stage 1: Computes leak-free K-fold contiguous-day OOF predictions of fast seam-free
regional & local physical state-space smoothers (A_reg, A_loc) across ALL 24 hours of
train_rows (< block start), and full-train predictions across query_rows (< block end).

Stage 2: Trains a zero-initialized 2.5D 8-step Trajectory Cross-Attention ResUNet directly
on the nonlinear residual (Y - A_base) using:
- A_base (4 ch), A_reg - A_loc expert disagreement map (4 ch), intraday tendencies A(t±3h)-A(t),
- 3 km fluid-physics diagnostics of A_base (speed, div, vort, vapor pressure, orographic lift),
- Full GFS local + 5-point shifted advection + 7-day/3-day seasonal means + 17x13 Cross-Attention,
- 5-fold CV with validation early stopping, same-phase trajectory Mixup, and EMA.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
import math
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve
import torch
import torch.nn as nn
import torch.nn.functional as F

from train.calibracion_gfs import (
    KAGGLE_CLIMATOLOGY_RMSE,
    ROLLING_BOUNDARIES,
    forecast_series,
    hourly_climatology,
    interpolate_gfs,
    score_errors,
    split_rows,
    utc_hours,
)
from train.cross_attn_unet import (
    CrossAttn25DUNet,
    build_calendar_tensors,
    get_device,
    traj_kaggle_loss,
)
from train.cycle_smoother import fit_transitions, moisture_regime, phase_means, principal_states
from train.state_experts import (
    build_gfs_fields,
    build_material_tendency,
    make_zone_specs,
    saturation_vapor_pressure,
)


# ---------------------------------------------------------------------------
# Stage 1: Arbitrary-Block Strictly-Causal State-Space Smoother (All 24h)
# ---------------------------------------------------------------------------


def _timeline_hours(dates, hours):
    days = np.array([f"{s[:4]}-{s[4:6]}-{s[6:8]}" for s in dates], dtype="datetime64[D]").astype(int)
    return 24 * days + hours


def smooth_sequence_oof(x_tr, y_tr, h_tr, d_tr, x_ev, h_ev, d_ev, noise, *, continuous=True, dry_tr=None, dry_ev=None):
    """Fit Gaussian state-space transitions on (x_tr, y_tr) and Kalman-smooth x_ev (no y_ev used)."""
    n_tr = len(y_tr)
    dims = x_tr.shape[1] + y_tr.shape[1]
    nx = x_tr.shape[1]
    identity = np.eye(dims)

    mean_y = np.zeros((24, y_tr.shape[1]))
    if continuous:
        recent = np.exp2((np.arange(n_tr) - n_tr) / (24.0 * 32.0))
        mean_y = 0.7 * phase_means(y_tr, h_tr, recent)
        mean_x = 0.7 * phase_means(x_tr, h_tr, recent)
        x_tr_c = x_tr - mean_x[h_tr]
        x_ev_c = x_ev - mean_x[h_ev]
        y_tr_c = y_tr - mean_y[h_tr]
    else:
        x_tr_c, x_ev_c, y_tr_c = x_tr, x_ev, y_tr

    tl_tr = _timeline_hours(d_tr, h_tr)
    tl_ev = _timeline_hours(d_ev, h_ev)

    def run_single(xt, yt, xe, day_w):
        joint = np.column_stack((xt, yt))
        transitions = fit_transitions(joint, h_tr, d_tr, continuous, day_w)
        # Fit midnight reset transition strictly on contiguous training days
        mid = np.flatnonzero((h_tr[1:] == 0) & (np.diff(tl_tr) == 1))
        if len(mid) >= 2:
            a, b = joint[mid], joint[mid + 1]
            cnt = len(a)
            reset = cho_solve(cho_factor(a.T @ a + cnt * 0.45 * identity), a.T @ b).T
            res = b - a @ reset.T
            t0 = (reset, res.T @ res / cnt + 0.15 * identity)
        else:
            t0 = (0.3 * identity, 0.8 * identity)
        full_trans = [t0, *transitions]

        initial = []
        for h in range(24):
            z = joint[h_tr == h]
            if len(z):
                initial.append(z.T @ z / len(z) + 0.12 * identity)
            else:
                initial.append(identity.copy())

        filtered, smoothers, priors = [], [], []
        for i in range(len(xe)):
            h = int(h_ev[i])
            if i == 0 or tl_ev[i] - tl_ev[i - 1] != 1:
                mean = np.zeros(dims)
                cov = initial[h]
                gain = None
            else:
                trans, innov = full_trans[h]
                mean = trans @ filtered[-1]
                cross = posterior @ trans.T
                cov = trans @ cross + innov
                gain = cho_solve(cho_factor(cov), cross.T).T
            kalman = cho_solve(cho_factor(cov[:nx, :nx] + noise * identity[:nx, :nx]), cov[:nx]).T
            filtered.append(mean + kalman @ (xe[i] - mean[:nx]))
            posterior = cov - kalman @ cov[:nx]
            posterior = 0.5 * (posterior + posterior.T)
            smoothers.append(gain)
            priors.append(mean)

        est = np.array(filtered)
        for i in range(len(est) - 2, -1, -1):
            if smoothers[i + 1] is not None:
                est[i] += smoothers[i + 1] @ (est[i + 1] - priors[i + 1])
        return est[:, nx:]

    if dry_tr is None:
        return run_single(x_tr_c, y_tr_c, x_ev_c, np.ones(n_tr)) + mean_y[h_ev]

    state = np.zeros((len(x_ev), y_tr.shape[1]))
    for aff_tr, aff_ev in ((dry_tr, dry_ev), (1.0 - dry_tr, 1.0 - dry_ev)):
        rel = 0.15 + 0.85 * aff_tr
        mx = phase_means(x_tr_c, h_tr, rel)
        my = phase_means(y_tr_c, h_tr, rel)
        loc = run_single(x_tr_c - mx[h_tr], y_tr_c - my[h_tr], x_ev_c - mx[h_ev], rel) + my[h_ev]
        state += aff_ev[:, None] * loc
    return state + mean_y[h_ev]


def moisture_regime_oof(raw, dates, spatial, n_tr):
    """Moisture regime standardized strictly on training dates dates[:n_tr] (supports interior OOF blocks)."""
    region = (raw[..., :2] * (spatial / spatial.sum())[None, :, :, None]).sum(axis=(1, 2))
    days, lookup = np.unique(dates, return_inverse=True)
    conditions = np.stack([[region[lookup == i, 0].mean(), np.ptp(region[lookup == i, 1])] for i in range(len(days))])
    tr_days = np.unique(dates[:n_tr])
    fit = conditions[np.isin(days, tr_days)]
    standardized = (conditions - fit.mean(axis=0)) / fit.std(axis=0).clip(min=0.05)
    dryness = -0.70 * standardized[:, 0] + 0.30 * standardized[:, 1]
    return 1.0 / (1.0 + np.exp(-1.6 * dryness[lookup].clip(-10.0, 10.0)))


def _fit_predict_state_subset(args):
    """Worker to fit one seam-free state-space expert on tr_idx and predict ev_idx (with buffer)."""
    raw_all, times_all, Y_tr_full, tr_idx, ev_buf_idx, ev_keep_mask, grid, cfg = args
    hours_all = utc_hours(times_all)
    dates_all = np.array([s[:8] for s in times_all])

    # Build concatenated [train_subset, eval_buffer] so existing builders run strictly on [:n_tr]!
    n_tr = len(tr_idx)
    cat_idx = np.concatenate([tr_idx, ev_buf_idx])
    raw = raw_all[cat_idx]
    hours = hours_all[cat_idx]
    dates = dates_all[cat_idx]
    prior_truth = Y_tr_full[tr_idx]

    coarse = interpolate_gfs(raw, grid).astype(np.float64)
    target = prior_truth - 0.55 * coarse[:n_tr]
    hmean = hourly_climatology(target, hours[:n_tr])
    target -= hmean[hours[:n_tr]]

    base_out = (0.55 * coarse[n_tr:] + hmean[hours[n_tr:]]).astype(np.float64)
    fields = build_gfs_fields(raw, n_tr, hours, rich_physics=cfg.get("rich_physics", False))
    if cfg.get("weather_rank") is not None:
        # Compute material tendency separately on train and eval buffers so overlapping buffer days never collide.
        def _raw_tend(r_seg, h_seg, d_seg):
            u, v = r_seg[..., 2], r_seg[..., 3]
            d = np.empty_like(r_seg, dtype=np.float64)
            for day in np.unique(d_seg):
                rr = np.flatnonzero(d_seg == day)
                d[rr] = np.gradient(r_seg[rr], h_seg[rr], axis=0) if len(rr) > 1 else 0.0
            d += (u[..., None] * np.gradient(r_seg, axis=2) - v[..., None] * np.gradient(r_seg, axis=1)) * (3.6 / 27.0)
            return d

        deriv = np.concatenate(
            [_raw_tend(raw[:n_tr], hours[:n_tr], dates[:n_tr]), _raw_tend(raw[n_tr:], hours[n_tr:], dates[n_tr:])],
            axis=0,
        )
        deriv -= hourly_climatology(deriv[:n_tr], hours[:n_tr])[hours]
        deriv /= deriv[:n_tr].std(axis=0).clip(min=0.02)
    else:
        deriv = None

    zones = make_zone_specs(70, 35, cfg.get("zone_mode", "overlap"))
    accum = np.zeros_like(base_out)
    weight_sum = np.zeros((70, 35), dtype=np.float64)
    families = [[0, 1], [2, 3]] if cfg.get("family_split", False) else [[0, 1, 2, 3]]

    for r, c, wmask in zones:
        tw = np.ones((r.stop - r.start, c.stop - c.start), dtype=np.float64) if wmask is None else wmask
        weight_sum[r, c] += tw
        dy = grid["gfs_lats"][:, None] - grid["wrf_lats"][r].mean()
        dx = 0.985 * (grid["gfs_lons"][None, :] - grid["wrf_lons"][c].mean())
        spatial = np.exp(-0.5 * (dy ** 2 + dx ** 2) / (cfg["radius"] ** 2))
        roi = spatial > 0.10
        local = fields[:, roi] * spatial[roi][None, :, None]
        dry = moisture_regime_oof(raw, dates, spatial, n_tr) if cfg.get("regimes", False) else None
        tend = (
            principal_states(deriv[:, roi] * spatial[roi][None, :, None], n_tr, 12)[0]
            if deriv is not None
            else None
        )
        for fam in families:
            block = target[:, r, c][:, :, :, fam]
            scale = block.std(axis=(0, 1, 2)).clip(min=0.05)
            y_all, basis = principal_states(block / scale, n_tr, cfg["wrf_rank"])
            if cfg.get("weather_rank") is None:
                from train.cycle_smoother import predictable_weather
                x_all = predictable_weather(local, y_all, hours, dates)
            else:
                x_all, _ = principal_states(local, n_tr, cfg["weather_rank"])
                if tend is not None:
                    x_all = np.column_stack((x_all, tend))
            if x_all.shape[1] and y_all.shape[1]:
                state = smooth_sequence_oof(
                    x_all[:n_tr], y_all, hours[:n_tr], dates[:n_tr],
                    x_all[n_tr:], hours[n_tr:], dates[n_tr:],
                    cfg["noise"],
                    continuous=cfg.get("continuous", True),
                    dry_tr=dry[:n_tr] if dry is not None else None,
                    dry_ev=dry[n_tr:] if dry is not None else None,
                )
                delta = (state @ basis).reshape(-1, *block.shape[1:]) * scale
                accum[:, r, c, fam] += delta * tw[None, :, :, None]

    res = base_out + accum / np.maximum(weight_sum[None, :, :, None], 1e-12)
    np.clip(res[..., 0], 0.0, 100.0, out=res[..., 0])
    return res[ev_keep_mask].astype(np.float32)


def build_or_load_oof_state(cache_path, X_ctx, times_ctx, Y_train, n_train, grid, n_oof_folds=6, verbose=True, four_experts=False):
    """Compute or load strictly-causal 6-fold block-OOF state-space ensemble on train + full-train on query."""
    cache_path = Path(cache_path)
    if cache_path.exists():
        with np.load(cache_path) as z:
            if np.array_equal(z["times"], times_ctx):
                if verbose:
                    print(f"  Loaded cached OOF state-space from {cache_path}", flush=True)
                if four_experts and "A_wind" in z and "A_coarse" in z:
                    return z["A_reg"], z["A_loc"], z["A_wind"], z["A_coarse"]
                if not four_experts:
                    return z["A_reg"], z["A_loc"]

    t0 = time.time()
    dates_tr = np.array([s[:8] for s in times_ctx[:n_train]])
    uniq_days = np.unique(dates_tr)
    blocks = np.array_split(uniq_days, n_oof_folds)

    cfgs = {
        "reg": dict(radius=0.25, wrf_rank=44, noise=0.20, continuous=True, regimes=False, zone_mode="overlap"),
        "loc": dict(radius=0.15, weather_rank=32, wrf_rank=44, noise=0.25, continuous=True, regimes=True, zone_mode="overlap"),
    }
    if four_experts:
        cfgs["wind"] = dict(
            radius=0.16, weather_rank=34, wrf_rank=48, noise=0.25, continuous=True,
            regimes=False, rich_physics=True, family_split=True, zone_mode="overlap",
        )
        cfgs["coarse"] = dict(
            radius=0.35, wrf_rank=44, noise=0.22, continuous=True, regimes=False, zone_mode="coarse_4x2",
        )

    jobs, meta = [], []
    tr_all_idx = np.arange(n_train, dtype=np.int64)
    q_idx = np.arange(n_train, len(times_ctx), dtype=np.int64)
    q_buf_start = max(0, n_train - 24)
    q_buf_idx = np.arange(q_buf_start, len(times_ctx), dtype=np.int64)
    q_keep = q_buf_idx >= n_train

    for name, cfg in cfgs.items():
        jobs.append((X_ctx, times_ctx, Y_train, tr_all_idx, q_buf_idx, q_keep, grid, cfg))
        meta.append((name, "query", q_idx))
        for fi, blk_days in enumerate(blocks):
            in_blk = np.isin(dates_tr, blk_days)
            tr_sub = np.flatnonzero(~in_blk)
            ev_sub = np.flatnonzero(in_blk)
            lo = max(0, int(ev_sub[0]) - 24)
            hi = min(n_train, int(ev_sub[-1]) + 25)
            buf_idx = np.arange(lo, hi, dtype=np.int64)
            keep_m = np.isin(buf_idx, ev_sub)
            jobs.append((X_ctx, times_ctx, Y_train, tr_sub, buf_idx, keep_m, grid, cfg))
            meta.append((name, f"oof_{fi}", ev_sub))

    out_maps = {name: np.zeros((len(times_ctx), 70, 35, 4), dtype=np.float32) for name in cfgs}
    with ProcessPoolExecutor(max_workers=min(12, len(jobs))) as ex:
        results = list(ex.map(_fit_predict_state_subset, jobs))

    for (name, tag, target_idx), arr in zip(meta, results):
        out_maps[name][target_idx] = arr

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(".tmp.npz")
    save_kw = {"times": times_ctx, **{f"A_{k}": v for k, v in out_maps.items()}}
    np.savez(tmp, **save_kw)
    tmp.rename(cache_path)

    if verbose:
        tr_nz = utc_hours(times_ctx[:n_train]) != 0
        A_mid = np.mean([v[:n_train] for v in out_maps.values()], axis=0)
        sk_oof = score_errors(((A_mid[tr_nz] - Y_train[tr_nz]) ** 2).mean(axis=(1, 2)))[0]
        print(f"  Built 6-fold {len(cfgs)}-expert OOF cache in {time.time()-t0:.1f}s | OOF non-00z={sk_oof:.5f}", flush=True)

    if four_experts:
        return out_maps["reg"], out_maps["loc"], out_maps["wind"], out_maps["coarse"]
    return out_maps["reg"], out_maps["loc"]


# ---------------------------------------------------------------------------
# Stage 2: Zero-Initialized 2.5D Physics Residual Booster on (Y - A_base)
# ---------------------------------------------------------------------------


def weighted_traj_kaggle_loss(out, target, w_mask, rsd_t, clim_t, var_w_t):
    """Variable-weighted exact Kaggle hybrid RMSE+MSE loss on (B, S, 4, 70, 35)."""
    sq_phys = ((out - target) * rsd_t) ** 2
    w = w_mask[:, :, None, None, None]
    w_sum = w.sum().clamp_min(1e-6) * 70.0 * 35.0
    mse_v = (sq_phys * w).sum(dim=(0, 1, 3, 4)) / w_sum
    rmse_norm = torch.sqrt(mse_v + 1e-6) / clim_t
    mse_norm = mse_v / (clim_t ** 2)
    per_var = 0.55 * rmse_norm + 0.45 * mse_norm
    return (per_var * var_w_t).sum() / var_w_t.sum()


def run_booster_period(
    data_dir, cache_dir, start, end, *, n_folds=5, width=40, drop=0.18, epochs=24,
    batch=8, lr=1.0e-3, wd=3e-3, mixup=0.4, noise_std=0.04, recency_days=45.0,
    seed=0, include_test=False, verbose=True, four_experts=False, var_weights=(1.0, 1.0, 1.0, 1.0),
    norm="bn", add_solar=False
):
    times, raw, truth, test_period = forecast_series(Path(data_dir), include_test=include_test)
    with np.load(Path(data_dir) / "static.npz") as z:
        grid = {k: z[k] for k in ("wrf_lats", "wrf_lons", "gfs_lats", "gfs_lons", "dem")}

    train_m, query_m = split_rows(times, start, end)
    ctx_m = times < end
    X_ctx = raw[ctx_m]
    t_ctx = times[ctx_m]
    n_train = int(train_m.sum())
    Y_train = truth[:n_train]
    query_local = np.flatnonzero(query_m[ctx_m])
    stamps = t_ctx[query_local]

    # Stage 1: Strictly-causal OOF state-space base (2 or 4 diverse seam-free experts)
    if four_experts:
        A_reg, A_loc, A_wind, A_coarse = build_or_load_oof_state(
            Path(cache_dir) / f"{start}.npz", X_ctx, t_ctx, Y_train, n_train, grid,
            n_oof_folds=6, verbose=verbose, four_experts=True,
        )
        A_base = 0.25 * (A_reg + A_loc + A_wind + A_coarse)
        A_diff = A_reg - A_loc
        A_diff2 = A_wind - A_coarse
    else:
        A_reg, A_loc = build_or_load_oof_state(
            Path(cache_dir) / f"{start}.npz", X_ctx, t_ctx, Y_train, n_train, grid,
            n_oof_folds=6, verbose=verbose, four_experts=False,
        )
        A_base = 0.5 * (A_reg + A_loc)
        A_diff = A_reg - A_loc
        A_diff2 = None

    # Build calendar tensors from CrossAttn25DUNet pipeline
    cal = build_calendar_tensors(X_ctx, t_ctx, Y_train, n_train, grid, add_solar=add_solar)
    T = cal["T"]
    pos = cal["pos"]
    train_cal_pos = cal["train_cal_pos"]
    query_cal_pos = pos[query_local]
    q_days = np.unique(cal["cal_day"][query_cal_pos])

    # Place A_base and disagreement maps on the exact hourly calendar
    A_cal = np.zeros((T, 70, 35, 4), dtype=np.float32)
    D_cal = np.zeros((T, 70, 35, 4), dtype=np.float32)
    D2_cal = np.zeros((T, 70, 35, 4), dtype=np.float32) if A_diff2 is not None else None
    obs = np.zeros(T, dtype=np.bool_)
    A_cal[pos] = A_base
    D_cal[pos] = A_diff
    if D2_cal is not None:
        D2_cal[pos] = A_diff2
    obs[pos] = True
    if not np.all(obs):
        oi = np.flatnonzero(obs)
        mi = np.flatnonzero(~obs)
        arrs = [A_cal, D_cal] + ([D2_cal] if D2_cal is not None else [])
        for arr in arrs:
            flat = arr[oi].reshape(len(oi), -1)
            fill = np.empty((len(mi), flat.shape[1]), dtype=np.float32)
            for c in range(flat.shape[1]):
                fill[:, c] = np.interp(mi, oi, flat[:, c])
            arr[mi] = fill.reshape(-1, 70, 35, 4)

    # Compute 3 km fluid-physics diagnostics of A_cal + intraday tendencies!
    idx_arr = np.arange(T)
    A_m3 = A_cal[np.clip(idx_arr - 3, 0, T - 1)] - A_cal
    A_p3 = A_cal[np.clip(idx_arr + 3, 0, T - 1)] - A_cal
    A_m24 = A_cal[np.clip(idx_arr - 24, 0, T - 1)] - A_cal
    A_p24 = A_cal[np.clip(idx_arr + 24, 0, T - 1)] - A_cal

    dem = grid["dem"].astype(np.float32)
    dz_dy, dz_dx = np.gradient(dem)
    gscale = float(np.std(np.hypot(dz_dx, dz_dy))) + 1e-6
    dz_dx, dz_dy = dz_dx / gscale, dz_dy / gscale

    au, av = A_cal[..., 2], A_cal[..., 3]
    a_spd = np.hypot(au, av)
    a_div = np.gradient(au, axis=2) + np.gradient(av, axis=1)  # wrf row increases northward!
    a_vort = np.gradient(av, axis=2) - np.gradient(au, axis=1)
    a_oro = au * dz_dx[None] + av * dz_dy[None]
    a_ev = (np.clip(A_cal[..., 0], 0.0, 100.0) / 100.0) * saturation_vapor_pressure(A_cal[..., 1])
    a_phys = np.stack([a_spd, a_div, a_vort, a_oro, a_ev], axis=-1).astype(np.float32)

    def norm_tr(arr):
        mu = arr[train_cal_pos].mean(axis=(0, 1, 2), keepdims=True)
        sd = arr[train_cal_pos].std(axis=(0, 1, 2), keepdims=True).clip(min=1e-4)
        return ((arr - mu) / sd).astype(np.float32)

    extra_blocks = [
        norm_tr(A_cal),      # 4
        norm_tr(D_cal),      # 4 (disagreement reg-loc)
        norm_tr(A_m3),       # 4
        norm_tr(A_p3),       # 4
        norm_tr(A_m24),      # 4
        norm_tr(A_p24),      # 4
        norm_tr(a_phys),     # 5
    ]
    if D2_cal is not None:
        extra_blocks.append(norm_tr(D2_cal))  # 4 (disagreement wind-coarse)
    extra_loc = np.concatenate(extra_blocks, axis=-1).transpose(0, 3, 1, 2).astype(np.float32)

    # Replace cal["loc_dyn"] with [existing loc_dyn (60) + extra_loc (29)] = 89 ch!
    cal["loc_dyn"] = np.concatenate([cal["loc_dyn"], extra_loc], axis=1)

    # Target residual: Y_train - A_base[:n_train] strictly on non-00 UTC!
    tr_utc = cal["cal_utc"][train_cal_pos]
    nz_tr = tr_utc != 0
    res_nz = (Y_train[nz_tr] - A_base[:n_train][nz_tr]).astype(np.float32)
    rsd = res_nz.std(axis=(0, 1, 2)).clip(min=1e-4).astype(np.float32)
    cal["rsd"] = rsd
    cal["Y_res_cal"] = np.zeros((T, 4, 70, 35), dtype=np.float32)
    cal["Y_res_cal"][train_cal_pos[nz_tr]] = (res_nz / rsd).transpose(0, 3, 1, 2)

    # Reference base score on query
    if verbose and not (test_period and (start, end) == test_period):
        act = utc_hours(stamps) != 0
        sk_b, rm_b = score_errors(((A_base[query_local][act] - truth[np.flatnonzero(query_m)][act]) ** 2).mean(axis=(1, 2)))
        print(f"  [Booster {start}] Base StateSpace A_base query non-00z={sk_b:.5f} | RMSE={np.round(rm_b, 3)}", flush=True)

    device = get_device()
    tr_days = np.unique(cal["cal_day"][train_cal_pos])
    # Interleaved 6-day block CV so every fold sees all seasonal regimes with minimal boundary correlation
    block_ids = (np.arange(len(tr_days)) // 6) % n_folds
    fold_splits = [tr_days[block_ids == fi] for fi in range(n_folds)]
    rsd_t = torch.tensor(rsd, dtype=torch.float32, device=device).view(1, 1, 4, 1, 1)
    clim_t = torch.tensor(KAGGLE_CLIMATOLOGY_RMSE, dtype=torch.float32, device=device)
    var_w_t = torch.tensor(var_weights, dtype=torch.float32, device=device)

    c_loc = cal["loc_dyn"].shape[1] + 4 + 9 + 7
    c_syn = 30 + 2 + 7

    from train.cross_attn_unet import assemble_trajectory_batch

    preds_folds = []
    oof_err_sq = []

    for fi in range(n_folds):
        torch.manual_seed(seed * 100 + fi)
        np.random.seed(seed * 100 + fi)
        val_days = fold_splits[fi]
        val_set = set(int(d) for d in val_days)
        tr_fold_days = np.array([d for d in tr_days if int(d) not in val_set], dtype=np.int64)

        pairs_d, pairs_p = [], []
        for d in tr_fold_days:
            for ph in (0, 1, 2):
                idxs = d * 24 + np.arange(0, 24, 3) + ph
                if cal["y_mask"][idxs].sum() >= 4:
                    pairs_d.append(d)
                    pairs_p.append(ph)
        pairs_d = np.array(pairs_d, dtype=np.int64)
        pairs_p = np.array(pairs_p, dtype=np.int64)

        max_tr_h = int(train_cal_pos.max())
        sw_cal = np.zeros(T, dtype=np.float32)
        tr_valid = cal["y_mask"].copy()
        for d in val_days:
            tr_valid[d * 24 : (d + 1) * 24] = False
        tr_idx = np.flatnonzero(tr_valid)
        w_r = np.exp2((tr_idx - max_tr_h) / (24.0 * recency_days)) if recency_days > 0 else np.ones(len(tr_idx))
        w_r = w_r * np.where(cal["cal_utc"][tr_idx] % 3 == 0, 1.20, 0.90)
        sw_cal[tr_idx] = (w_r / w_r.mean()).astype(np.float32)

        model = CrossAttn25DUNet(c_loc, c_syn, width=width, drop=drop, norm=norm).to(device)
        # Zero-init residual head so epoch 0 == exact A_base!
        nn.init.zeros_(model.head.weight)
        nn.init.zeros_(model.head.bias)
        ema = CrossAttn25DUNet(c_loc, c_syn, width=width, drop=drop, norm=norm).to(device)
        ema.load_state_dict(model.state_dict())

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        steps_tot = epochs * int(math.ceil(len(pairs_d) / batch))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(steps_tot, 1), pct_start=0.15)

        @torch.no_grad()
        def predict_phase0(net, days_arr):
            net.eval()
            out_map = {}
            ph0 = np.zeros(len(days_arr), dtype=np.int64)
            for i in range(0, len(days_arr), 8):
                xl, xs, cidx = assemble_trajectory_batch(cal, days_arr[i : i + 8], ph0[i : i + 8], device)
                o = net(xl, xs).float().cpu().numpy()
                for bi in range(len(cidx)):
                    for si in range(8):
                        out_map[int(cidx[bi, si])] = o[bi, si]
            return out_map

        # Independent per-variable early stopping so RH/T never over-train U/V (and vice versa!)
        v_keys_all = [int(d * 24 + s) for d in val_days for s in range(3, 24, 3) if cal["y_mask"][d * 24 + s]]
        vt_all = cal["Y_res_cal"][v_keys_all]  # (Nv, 4, 70, 35)
        base_sq = ((vt_all * rsd[None, :, None, None]) ** 2).mean(axis=(2, 3))
        base_v_sk, base_v_rm = score_errors(base_sq)
        best_rm_v = base_v_rm.copy()
        best_ep_v = np.zeros(4, dtype=np.int64)
        best_oof_v = np.zeros_like(vt_all)  # zero delta == exact A_base
        best_q_v = np.zeros((len(query_cal_pos), 4, 70, 35), dtype=np.float32)

        if verbose:
            print(f"  [Booster {start}] Fold {fi+1}/{n_folds} base_val_nz={base_v_sk:.5f} rm={np.round(base_v_rm,3)}", flush=True)

        for ep in range(1, epochs + 1):
            t_ep = time.time()
            model.train()
            perm = np.random.permutation(len(pairs_d))
            tot_loss, nb = 0.0, 0
            for b in range(0, len(pairs_d), batch):
                sel = perm[b : b + batch]
                xl, xs, cidx = assemble_trajectory_batch(cal, pairs_d[sel], pairs_p[sel], device)
                yb = torch.from_numpy(cal["Y_res_cal"][cidx]).to(device)
                wb = torch.from_numpy(sw_cal[cidx]).to(device)

                if noise_std > 0:
                    xl = xl + noise_std * torch.randn_like(xl)
                    xs = xs + noise_std * torch.randn_like(xs)

                if mixup > 0 and len(sel) >= 2 and np.random.rand() < 0.65:
                    ph_b = pairs_p[sel]
                    partner = np.arange(len(sel))
                    for ph_val in (0, 1, 2):
                        m_ph = np.flatnonzero(ph_b == ph_val)
                        if len(m_ph) >= 2:
                            partner[m_ph] = np.roll(m_ph, 1)
                    rp = torch.from_numpy(partner).to(device)
                    lam = float(np.random.beta(mixup, mixup))
                    xl = lam * xl + (1.0 - lam) * xl[rp]
                    xs = lam * xs + (1.0 - lam) * xs[rp]
                    yb = lam * yb + (1.0 - lam) * yb[rp]
                    wb = torch.where((wb > 0) & (wb[rp] > 0), lam * wb + (1.0 - lam) * wb[rp], torch.zeros_like(wb))

                out = model(xl, xs)
                loss = weighted_traj_kaggle_loss(out, yb, wb, rsd_t, clim_t, var_w_t)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()
                tot_loss += float(loss.detach())
                nb += 1

            with torch.no_grad():
                ema_d = 0.85 if ep > 4 else 0.50
                for pe, pm in zip(ema.parameters(), model.parameters()):
                    pe.mul_(ema_d).add_(pm.detach(), alpha=1.0 - ema_d)
                for be, bm in zip(ema.buffers(), model.buffers()):
                    be.copy_(bm)
            if device.type == "mps":
                torch.mps.synchronize()
                if ep % 6 == 0:
                    torch.mps.empty_cache()

            if ep >= 4 and (ep % 2 == 0 or ep == epochs):
                vmap = predict_phase0(ema, val_days)
                vp = np.stack([vmap[k] for k in v_keys_all])
                sq = (((vp - vt_all) * rsd[None, :, None, None]) ** 2).mean(axis=(2, 3))
                v_sk, v_rm = score_errors(sq)
                improved = [v for v in range(4) if v_rm[v] < best_rm_v[v]]
                if improved:
                    qmap = predict_phase0(ema, q_days)
                    q_cur = np.stack([qmap[int(k)] for k in query_cal_pos], axis=0)
                    for v in improved:
                        best_rm_v[v] = v_rm[v]
                        best_ep_v[v] = ep
                        best_oof_v[:, v] = vp[:, v]
                        best_q_v[:, v] = q_cur[:, v]
                if verbose and (ep % 6 == 0 or ep == epochs):
                    best_sk_per_v = 1.0 - float(np.mean(best_rm_v / KAGGLE_CLIMATOLOGY_RMSE))
                    print(f"    [f={fi+1}] ep {ep:02d}/{epochs} loss={tot_loss/nb:.4f} val={v_sk:.5f} best_pv={best_sk_per_v:.5f} (eps={best_ep_v.tolist()}, d={best_sk_per_v-base_v_sk:+.5f}) ({time.time()-t_ep:.1f}s)", flush=True)

        oof_err_sq.append((((best_oof_v - vt_all) * rsd[None, :, None, None]) ** 2).mean(axis=(2, 3)))
        q_out = best_q_v.transpose(0, 2, 3, 1)
        pred_q = (A_base[query_local].astype(np.float64) + q_out * rsd)
        np.clip(pred_q[..., 0], 0.0, 100.0, out=pred_q[..., 0])
        preds_folds.append(pred_q.astype(np.float32))

    oof_sk, oof_rm = score_errors(np.concatenate(oof_err_sq, axis=0))
    pred_ens = np.mean(preds_folds, axis=0).astype(np.float32)
    delta_ens = (pred_ens - A_base[query_local]).astype(np.float32)

    if verbose:
        print(f"  [Booster {start}] {n_folds}-fold OOF non-00z={oof_sk:.5f} | RMSE={np.round(oof_rm, 3)}", flush=True)
        if not (test_period and (start, end) == test_period):
            actual = truth[np.flatnonzero(query_m)].astype(np.float64)
            act = utc_hours(stamps) != 0
            for fi, pf in enumerate(preds_folds):
                print(f"    Fold {fi+1} query nz={score_errors(((pf[act]-actual[act])**2).mean(axis=(1,2)))[0]:.5f}", flush=True)
            sk_e, rm_e = score_errors(((pred_ens[act] - actual[act]) ** 2).mean(axis=(1, 2)))
            print(f"  >>> [Booster {start}] {n_folds}-fold ENS query non-00z={sk_e:.5f} | RMSE={np.round(rm_e, 3)}", flush=True)

    return stamps, pred_ens, delta_ens, oof_sk


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("../data"))
    p.add_argument("--cache-dir", type=Path, default=Path("outputs/oof-state-cache"))
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--periods", nargs="*", default=["2024061600"])
    p.add_argument("--include-test", action="store_true")
    p.add_argument("--four-experts", action="store_true")
    p.add_argument("--var-weights", type=float, nargs=4, default=[1.0, 1.0, 1.0, 1.0])
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--width", type=int, default=40)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--lr", type=float, default=1.0e-3)
    p.add_argument("--wd", type=float, default=4e-3)
    p.add_argument("--drop", type=float, default=0.20)
    p.add_argument("--mixup", type=float, default=0.4)
    p.add_argument("--recency", type=float, default=45.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--norm", choices=("bn", "gn"), default="bn")
    p.add_argument("--add-solar", action="store_true")
    p.add_argument("--skip-existing", action="store_true")
    args = p.parse_args()

    _, _, _, test_period = forecast_series(args.data_dir, include_test=args.include_test)
    all_periods = list(zip(ROLLING_BOUNDARIES, ROLLING_BOUNDARIES[1:]))
    if args.include_test and test_period:
        all_periods.append(test_period)
    if args.periods:
        wanted = set(args.periods)
        all_periods = [pe for pe in all_periods if pe[0] in wanted]

    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=True)

    for start, end in all_periods:
        if args.out_dir is not None and args.skip_existing and (args.out_dir / f"{start}.npz").exists():
            print(f"  Skipping cached {args.out_dir / f'{start}.npz'}", flush=True)
            continue
        t0 = time.time()
        stamps, pred, delta, _ = run_booster_period(
            args.data_dir, args.cache_dir, start, end,
            n_folds=args.folds, width=args.width, drop=args.drop, epochs=args.epochs,
            batch=args.batch, lr=args.lr, wd=args.wd, mixup=args.mixup,
            recency_days=args.recency, seed=args.seed, include_test=args.include_test,
            four_experts=args.four_experts, var_weights=tuple(args.var_weights),
            norm=args.norm, add_solar=args.add_solar,
        )
        print(f"  Period {start} completed in {time.time()-t0:.1f}s", flush=True)
        if args.out_dir is not None:
            tmp = args.out_dir / f"{start}.tmp.npz"
            dst = args.out_dir / f"{start}.npz"
            np.savez(tmp, times=stamps, predictions=pred, delta=delta)
            tmp.rename(dst)


if __name__ == "__main__":
    main()
