"""Frame-Level ConvNeXt-ASPP Nonlinear Physics Residual Booster over 4-Expert OOF State-Space.

Architecturally orthogonal to 2.5D CrossAttnUNet (OOFStateBooster) and HistGBDT (GBDTBooster):
- Operates on ALL 23 non-00 UTC hourly frames with large 7x7 depthwise ConvNeXt blocks +
  multi-dilation ASPP (rates 1, 2, 4, 6) + exact separable 17x13->70x35 synoptic projection
  + 12-dim per-pixel microclimate embeddings to capture sharp 3 km Andean wind channeling.
- Zero-initialized residual head on (Y - A_base_4exp), Same-Hour Mixup, interleaved 6-day
  block CV with independent per-variable early stopping, and configurable wind-heavy loss.
"""

import argparse
import math
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter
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
from train.cross_attn_unet import abs_hours, build_solar_geometry, build_static_terrain, get_device, interp_shifted_gfs
from train.oof_state_booster import build_or_load_oof_state
from train.state_experts import saturation_vapor_pressure
from train.st_unet import ConvNeXtASPPUNet, DualStreamResUNet, build_bilinear_matrices


def build_frame_booster_features(X_ctx, t_ctx, A_maps, n_train, grid, *, add_solar=False):
    """Build frame-level 70x35 local + 17x13 synoptic feature tensors strictly within < end."""
    N = len(t_ctx)
    hours = utc_hours(t_ctx)
    dates = np.array([s[:8] for s in t_ctx])
    A_base = np.mean(A_maps, axis=0).astype(np.float32)
    A_diff1 = (A_maps[0] - A_maps[1]).astype(np.float32)
    A_diff2 = (A_maps[2] - A_maps[3]).astype(np.float32) if len(A_maps) >= 4 else None

    G = interpolate_gfs(X_ctx, grid).astype(np.float32)
    G_n = interp_shifted_gfs(X_ctx, grid, +0.25, 0.0) - G
    G_s = interp_shifted_gfs(X_ctx, grid, -0.25, 0.0) - G
    G_e = interp_shifted_gfs(X_ctx, grid, 0.0, +0.25) - G
    G_w = interp_shifted_gfs(X_ctx, grid, 0.0, -0.25) - G

    # Strict temporal neighbor offsets via exact index clamping within < end
    idx = np.arange(N)
    im1, ip1 = np.clip(idx - 1, 0, N - 1), np.clip(idx + 1, 0, N - 1)
    im3, ip3 = np.clip(idx - 3, 0, N - 1), np.clip(idx + 3, 0, N - 1)
    im6, ip6 = np.clip(idx - 6, 0, N - 1), np.clip(idx + 6, 0, N - 1)
    im24, ip24 = np.clip(idx - 24, 0, N - 1), np.clip(idx + 24, 0, N - 1)

    # Same-day 00 UTC & daily means
    G_00 = np.empty_like(G)
    A_dmean = np.empty_like(A_base)
    X_00 = np.empty_like(X_ctx, dtype=np.float32)
    for d in np.unique(dates):
        rows = np.flatnonzero(dates == d)
        h0 = rows[np.argmin(hours[rows])]
        G_00[rows] = G[h0]
        X_00[rows] = X_ctx[h0]
        nz = rows[hours[rows] != 0]
        A_dmean[rows] = A_base[nz].mean(axis=0) if len(nz) else A_base[rows].mean(axis=0)

    # 3 km terrain + curvature
    static_ch, dz_dx, dz_dy = build_static_terrain(grid["dem"], grid["wrf_lats"], grid["wrf_lons"])
    dem = grid["dem"].astype(np.float32)
    lap = uniform_filter(dem, 3, mode="nearest") - dem
    lap = ((lap - lap.mean()) / (lap.std() + 1e-6))[None]
    static_10 = np.concatenate([static_ch, lap], axis=0).astype(np.float32)  # (10, 70, 35)

    # 3 km fluid-physics diagnostics of A_base + local GFS
    au, av = A_base[..., 2], A_base[..., 3]
    a_spd = np.hypot(au, av)
    a_div = np.gradient(au, axis=2) + np.gradient(av, axis=1)
    a_vort = np.gradient(av, axis=2) - np.gradient(au, axis=1)
    a_oro = au * dz_dx[None] + av * dz_dy[None]
    a_cross = -au * dz_dy[None] + av * dz_dx[None]
    es = saturation_vapor_pressure(A_base[..., 1]).astype(np.float32)
    a_ev = (np.clip(A_base[..., 0], 0.0, 100.0) / 100.0) * es
    a_vpd = np.maximum(es - a_ev, 0.0)
    gu, gv = G[..., 2], G[..., 3]
    g_oro = gu * dz_dx[None] + gv * dz_dy[None]
    g_cross = -gu * dz_dy[None] + gv * dz_dx[None]
    phys = np.stack([a_spd, a_div, a_vort, a_oro, a_cross, a_ev, a_vpd, g_oro, g_cross], axis=-1).astype(np.float32)

    def norm_tr(arr):
        mu = arr[:n_train].mean(axis=(0, 1, 2), keepdims=True)
        sd = arr[:n_train].std(axis=(0, 1, 2), keepdims=True).clip(min=1e-4)
        return ((arr - mu) / sd).astype(np.float32)

    loc_blocks = [
        norm_tr(A_base),
        norm_tr(A_diff1),
        norm_tr(A_base - A_dmean),
        norm_tr(A_dmean),
        norm_tr(A_base[im1] - A_base),
        norm_tr(A_base[ip1] - A_base),
        norm_tr(A_base[im3] - A_base),
        norm_tr(A_base[ip3] - A_base),
        norm_tr(A_base[im24] - A_base),
        norm_tr(A_base[ip24] - A_base),
        norm_tr(G),
        norm_tr(G - A_base),
        norm_tr(G_00),
        norm_tr(G - G_00),
        norm_tr(G[im3] - G),
        norm_tr(G[ip3] - G),
        norm_tr(G_n),
        norm_tr(G_s),
        norm_tr(G_e),
        norm_tr(G_w),
        norm_tr(phys),
    ]
    if A_diff2 is not None:
        loc_blocks.append(norm_tr(A_diff2))
    if add_solar:
        loc_blocks.append(norm_tr(build_solar_geometry(abs_hours(t_ctx), grid)))

    # Concatenate dynamic local channels (N, C_dyn, 70, 35)
    loc_dyn = np.concatenate(loc_blocks, axis=-1).transpose(0, 3, 1, 2).astype(np.float32)

    # Synoptic 17x13 tensor (N, C_syn, 17, 13)
    rh, temp, u, v = X_ctx[..., 0], X_ctx[..., 1], X_ctx[..., 2], X_ctx[..., 3]
    s_spd = np.hypot(u, v)
    s_div = np.gradient(u, axis=2) - np.gradient(v, axis=1)
    s_vort = np.gradient(v, axis=2) + np.gradient(u, axis=1)
    s_ev = (np.clip(rh, 0.0, 100.0) / 100.0) * saturation_vapor_pressure(temp)
    s_phys = np.stack([s_spd, s_div, s_vort, s_ev], axis=-1).astype(np.float32)

    syn_all = np.concatenate(
        [
            norm_tr(X_ctx.astype(np.float32)),
            norm_tr(X_00),
            norm_tr(X_ctx.astype(np.float32) - X_00),
            norm_tr(X_ctx[im6].astype(np.float32) - X_ctx.astype(np.float32)),
            norm_tr(X_ctx[ip6].astype(np.float32) - X_ctx.astype(np.float32)),
            norm_tr(X_ctx[im24].astype(np.float32) - X_ctx.astype(np.float32)),
            norm_tr(X_ctx[ip24].astype(np.float32) - X_ctx.astype(np.float32)),
            norm_tr(s_phys),
        ],
        axis=-1,
    ).transpose(0, 3, 1, 2).astype(np.float32)

    ang = 2.0 * np.pi * (hours / 24.0)
    time_vec = np.stack(
        [np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang), np.sin(3 * ang), np.cos(3 * ang), hours / 23.0],
        axis=-1,
    ).astype(np.float32)

    return A_base, loc_dyn, syn_all, static_10, time_vec, hours, dates


def assemble_batch(loc_dyn, syn_all, static_10, time_vec, rows, device):
    n = len(rows)
    ld = loc_dyn[rows]
    st = np.broadcast_to(static_10[None], (n, static_10.shape[0], 70, 35))
    tv = np.broadcast_to(time_vec[rows, :, None, None], (n, 7, 70, 35))
    xl = np.ascontiguousarray(np.concatenate([ld, st, tv], axis=1), dtype=np.float32)
    xs = np.ascontiguousarray(syn_all[rows], dtype=np.float32)
    return torch.from_numpy(xl).to(device), torch.from_numpy(xs).to(device)


def weighted_frame_loss(out, target, w_sample, rsd_t, clim_t, var_w_t):
    sq_phys = ((out - target) * rsd_t) ** 2
    w_sum = w_sample.sum().clamp_min(1e-6) * 70.0 * 35.0
    mse_v = (sq_phys * w_sample).sum(dim=(0, 2, 3)) / w_sum
    rmse_norm = torch.sqrt(mse_v + 1e-6) / clim_t
    mse_norm = mse_v / (clim_t ** 2)
    per_var = 0.55 * rmse_norm + 0.45 * mse_norm
    return (per_var * var_w_t).sum() / var_w_t.sum()


def build_standalone_features(X_ctx, t_ctx, Y_train, n_train, grid):
    """Pure GFS+Terrain standalone features (ZERO StateSpace input -> maximum diversity vs StateSpace!)."""
    N = len(t_ctx)
    hours = utc_hours(t_ctx)
    dates = np.array([s[:8] for s in t_ctx])
    G = interpolate_gfs(X_ctx, grid).astype(np.float32)

    alpha = np.array([1.0, 1.0, 0.55, 0.55], dtype=np.float32)
    hmean = hourly_climatology((Y_train - alpha * G[:n_train]).astype(np.float64), hours[:n_train]).astype(np.float32)
    A_base = (alpha * G + hmean[hours]).astype(np.float32)

    G_n = interp_shifted_gfs(X_ctx, grid, +0.25, 0.0) - G
    G_s = interp_shifted_gfs(X_ctx, grid, -0.25, 0.0) - G
    G_e = interp_shifted_gfs(X_ctx, grid, 0.0, +0.25) - G
    G_w = interp_shifted_gfs(X_ctx, grid, 0.0, -0.25) - G

    idx = np.arange(N)
    im1, ip1 = np.clip(idx - 1, 0, N - 1), np.clip(idx + 1, 0, N - 1)
    im2, ip2 = np.clip(idx - 2, 0, N - 1), np.clip(idx + 2, 0, N - 1)
    im3, ip3 = np.clip(idx - 3, 0, N - 1), np.clip(idx + 3, 0, N - 1)
    im6, ip6 = np.clip(idx - 6, 0, N - 1), np.clip(idx + 6, 0, N - 1)
    im12, ip12 = np.clip(idx - 12, 0, N - 1), np.clip(idx + 12, 0, N - 1)
    im24, ip24 = np.clip(idx - 24, 0, N - 1), np.clip(idx + 24, 0, N - 1)

    # Causal rolling means (-72:0, -24:0, 0:24) strictly within < end
    cs = np.concatenate([np.zeros((1, *G.shape[1:]), dtype=np.float64), np.cumsum(G, axis=0, dtype=np.float64)])
    def rmean(a, b):
        lo = np.clip(idx + a, 0, N - 1)
        hi = np.clip(idx + b + 1, 1, N)
        return ((cs[hi] - cs[lo]) / np.maximum(hi - lo, 1)[:, None, None, None]).astype(np.float32)
    G_m72, G_m24, G_p24 = rmean(-72, 0), rmean(-24, 0), rmean(0, 24)

    G_00 = np.empty_like(G)
    G_dmean = np.empty_like(G)
    X_00 = np.empty_like(X_ctx, dtype=np.float32)
    X_dmean = np.empty_like(X_ctx, dtype=np.float32)
    for d in np.unique(dates):
        rows = np.flatnonzero(dates == d)
        h0 = rows[np.argmin(hours[rows])]
        G_00[rows] = G[h0]
        G_dmean[rows] = G[rows].mean(axis=0)
        X_00[rows] = X_ctx[h0]
        X_dmean[rows] = X_ctx[rows].mean(axis=0)

    static_ch, dz_dx, dz_dy = build_static_terrain(grid["dem"], grid["wrf_lats"], grid["wrf_lons"])
    dem = grid["dem"].astype(np.float32)
    lap = uniform_filter(dem, 3, mode="nearest") - dem
    lap = ((lap - lap.mean()) / (lap.std() + 1e-6))[None]
    static_10 = np.concatenate([static_ch, lap], axis=0).astype(np.float32)

    gu, gv = G[..., 2], G[..., 3]
    g_spd = np.hypot(gu, gv)
    g_oro = gu * dz_dx[None] + gv * dz_dy[None]
    g_cross = -gu * dz_dy[None] + gv * dz_dx[None]
    es = saturation_vapor_pressure(G[..., 1]).astype(np.float32)
    g_ev = (np.clip(G[..., 0], 0.0, 100.0) / 100.0) * es
    g_vpd = np.maximum(es - g_ev, 0.0)
    phys = np.stack([g_spd, g_oro, g_cross, g_ev, g_vpd], axis=-1).astype(np.float32)

    def norm_tr(arr):
        mu = arr[:n_train].mean(axis=(0, 1, 2), keepdims=True)
        sd = arr[:n_train].std(axis=(0, 1, 2), keepdims=True).clip(min=1e-4)
        return ((arr - mu) / sd).astype(np.float32)

    hmean_sd = hmean.std(axis=(0, 1, 2), keepdims=True).clip(min=1e-4)
    loc_blocks = [
        norm_tr(G), norm_tr(G_00), norm_tr(G - G_00), norm_tr(G_dmean), norm_tr(G - G_dmean),
        norm_tr(G_m72), norm_tr(G_m24), norm_tr(G_p24),
        norm_tr(G[im1] - G), norm_tr(G[ip1] - G), norm_tr(G[im2] - G), norm_tr(G[ip2] - G),
        norm_tr(G[im3] - G), norm_tr(G[ip3] - G), norm_tr(G[im6] - G), norm_tr(G[ip6] - G),
        norm_tr(G[im12] - G), norm_tr(G[ip12] - G), norm_tr(G[im24] - G), norm_tr(G[ip24] - G),
        norm_tr(G_n), norm_tr(G_s), norm_tr(G_e), norm_tr(G_w),
        norm_tr(phys), (hmean[hours] / hmean_sd).astype(np.float32),
    ]
    loc_dyn = np.concatenate(loc_blocks, axis=-1).transpose(0, 3, 1, 2).astype(np.float32)

    rh, temp, u, v = X_ctx[..., 0], X_ctx[..., 1], X_ctx[..., 2], X_ctx[..., 3]
    s_spd = np.hypot(u, v)
    s_div = np.gradient(u, axis=2) - np.gradient(v, axis=1)
    s_vort = np.gradient(v, axis=2) + np.gradient(u, axis=1)
    s_ev = (np.clip(rh, 0.0, 100.0) / 100.0) * saturation_vapor_pressure(temp)
    s_phys = np.stack([s_spd, s_div, s_vort, s_ev], axis=-1).astype(np.float32)
    xf = X_ctx.astype(np.float32)
    syn_all = np.concatenate(
        [
            norm_tr(xf), norm_tr(X_00), norm_tr(xf - X_00), norm_tr(X_dmean),
            norm_tr(xf[im3] - xf), norm_tr(xf[ip3] - xf),
            norm_tr(xf[im6] - xf), norm_tr(xf[ip6] - xf),
            norm_tr(xf[im24] - xf), norm_tr(xf[ip24] - xf),
            norm_tr(s_phys),
        ],
        axis=-1,
    ).transpose(0, 3, 1, 2).astype(np.float32)

    ang = 2.0 * np.pi * (hours / 24.0)
    time_vec = np.stack(
        [np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang), np.sin(3 * ang), np.cos(3 * ang), hours / 23.0],
        axis=-1,
    ).astype(np.float32)
    return A_base, loc_dyn, syn_all, static_10, time_vec, hours, dates


def run_cnxt_booster_period(
    data_dir, cache_dir, start, end, *, n_folds=3, width=44, drop=0.14, epochs=22,
    batch=32, lr=1.2e-3, wd=3e-3, mixup=0.4, noise_std=0.04, recency_days=45.0,
    seed=0, include_test=False, four_experts=True, var_weights=(1.0, 1.0, 1.0, 1.0),
    arch="cnxt", standalone=False, norm="bn", add_solar=False, verbose=True
):
    times, raw, truth, test_period = forecast_series(Path(data_dir), include_test=include_test)
    with np.load(Path(data_dir) / "static.npz") as z:
        grid = {k: z[k] for k in ("wrf_lats", "wrf_lons", "gfs_lats", "gfs_lons", "dem")}

    train_m, query_m = split_rows(times, start, end)
    ctx_m = times < end
    X_ctx, t_ctx = raw[ctx_m], times[ctx_m]
    n_train = int(train_m.sum())
    Y_train = truth[:n_train]
    q_local = np.flatnonzero(query_m[ctx_m])
    stamps = t_ctx[q_local]
    act_q = utc_hours(stamps) != 0

    if standalone:
        A_base, loc_dyn, syn_all, static_10, time_vec, hours, dates = build_standalone_features(
            X_ctx, t_ctx, Y_train, n_train, grid
        )
    else:
        if four_experts:
            A_maps = list(
                build_or_load_oof_state(
                    Path(cache_dir) / f"{start}.npz", X_ctx, t_ctx, Y_train, n_train, grid,
                    n_oof_folds=6, verbose=verbose, four_experts=True,
                )
            )
        else:
            A_maps = list(
                build_or_load_oof_state(
                    Path(cache_dir) / f"{start}.npz", X_ctx, t_ctx, Y_train, n_train, grid,
                    n_oof_folds=6, verbose=verbose, four_experts=False,
                )
            )
        A_base, loc_dyn, syn_all, static_10, time_vec, hours, dates = build_frame_booster_features(
            X_ctx, t_ctx, A_maps, n_train, grid, add_solar=add_solar
        )
    nz_tr = hours[:n_train] != 0
    res_nz = (Y_train[nz_tr] - A_base[:n_train][nz_tr]).astype(np.float32)
    rsd = res_nz.std(axis=(0, 1, 2)).clip(min=1e-4).astype(np.float32)
    Y_res = np.zeros((n_train, 4, 70, 35), dtype=np.float32)
    Y_res[nz_tr] = (res_nz / rsd).transpose(0, 3, 1, 2)

    if verbose and not (test_period and (start, end) == test_period):
        sk_b, rm_b = score_errors(((A_base[q_local][act_q] - truth[np.flatnonzero(query_m)][act_q]) ** 2).mean(axis=(1, 2)))
        print(f"  [CnxtBooster {start}] Base A_base query non-00z={sk_b:.5f} | RMSE={np.round(rm_b, 3)}", flush=True)

    device = get_device()
    interp_mats = build_bilinear_matrices(grid)
    c_loc = loc_dyn.shape[1] + static_10.shape[0] + 7
    c_syn = syn_all.shape[1]

    tr_days = np.unique(dates[:n_train])
    block_ids = (np.arange(len(tr_days)) // 6) % n_folds
    fold_days = [tr_days[block_ids == fi] for fi in range(n_folds)]

    rsd_t = torch.tensor(rsd, dtype=torch.float32, device=device).view(1, 4, 1, 1)
    clim_t = torch.tensor(KAGGLE_CLIMATOLOGY_RMSE, dtype=torch.float32, device=device)
    var_w_t = torch.tensor(var_weights, dtype=torch.float32, device=device)

    preds_folds = []
    oof_err_sq = []

    for fi in range(n_folds):
        torch.manual_seed(seed * 100 + fi)
        np.random.seed(seed * 100 + fi)
        v_set = set(fold_days[fi])
        is_val = np.isin(dates[:n_train], list(v_set))
        tr_rows = np.flatnonzero((~is_val) & nz_tr)
        val_rows = np.flatnonzero(is_val & nz_tr & (hours[:n_train] % 3 == 0))

        # Recency + 3h emphasis weights
        age_d = (tr_rows - tr_rows.max()) / 24.0
        sw = np.exp2(age_d / recency_days) if recency_days > 0 else np.ones(len(tr_rows))
        sw = sw * np.where(hours[tr_rows] % 3 == 0, 1.20, 0.90)
        sw = (sw / sw.mean()).astype(np.float32)

        cls = ConvNeXtASPPUNet if arch == "cnxt" else DualStreamResUNet
        model = cls(c_loc, c_syn, interp_mats, width=width, dropout=drop, norm=norm).to(device)
        # Near-zero init residual head(s) so epoch 0 ~= A_base!
        heads = (model.head_thermo[-1], model.head_wind[-1]) if arch == "cnxt" else (model.head[-1],)
        for hd in heads:
            nn.init.normal_(hd.weight, std=1e-4)
            nn.init.zeros_(hd.bias)
        ema = cls(c_loc, c_syn, interp_mats, width=width, dropout=drop, norm=norm).to(device)
        ema.load_state_dict(model.state_dict())

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        n_steps_ep = max(len(tr_rows) // batch, 1)
        steps_tot = epochs * n_steps_ep
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=max(steps_tot, 1), pct_start=0.15)

        @torch.no_grad()
        def predict_rows(net, rows_arr):
            net.eval()
            outs = []
            for i in range(0, len(rows_arr), 64):
                xb, sb = assemble_batch(loc_dyn, syn_all, static_10, time_vec, rows_arr[i : i + 64], device)
                outs.append(net(xb, sb).float().cpu().numpy())
            return np.concatenate(outs, axis=0)

        vt = Y_res[val_rows]
        base_sq = ((vt * rsd[None, :, None, None]) ** 2).mean(axis=(2, 3))
        base_v_sk, base_v_rm = score_errors(base_sq)
        best_rm_v = base_v_rm.copy()
        best_ep_v = np.zeros(4, dtype=np.int64)
        best_oof_v = np.zeros_like(vt)
        best_q_v = np.zeros((len(q_local), 4, 70, 35), dtype=np.float32)

        if verbose:
            print(f"  [CnxtBooster {start}] Fold {fi+1}/{n_folds} base_val_nz={base_v_sk:.5f} rm={np.round(base_v_rm,3)}", flush=True)

        for ep in range(1, epochs + 1):
            t_ep = time.time()
            model.train()
            perm = np.random.permutation(len(tr_rows))
            tot_loss, nb = 0.0, 0
            for b in range(0, len(tr_rows) - batch + 1, batch):
                sel = perm[b : b + batch]
                r_b = tr_rows[sel]
                xb, sb = assemble_batch(loc_dyn, syn_all, static_10, time_vec, r_b, device)
                yb = torch.from_numpy(Y_res[r_b]).to(device)
                wb = torch.from_numpy(sw[sel]).to(device).view(-1, 1, 1, 1)

                if noise_std > 0:
                    xb = xb + noise_std * torch.randn_like(xb)
                    sb = sb + noise_std * torch.randn_like(sb)

                # Same-hour (or within +/-1h) Mixup inside minibatch!
                if mixup > 0 and len(sel) >= 4 and np.random.rand() < 0.60:
                    hb = hours[r_b]
                    partner = np.arange(len(sel))
                    for h_val in np.unique(hb):
                        mh = np.flatnonzero(hb == h_val)
                        if len(mh) >= 2:
                            partner[mh] = np.roll(mh, 1)
                    rp = torch.from_numpy(partner).to(device)
                    lam = float(np.random.beta(mixup, mixup))
                    xb = lam * xb + (1.0 - lam) * xb[rp]
                    sb = lam * sb + (1.0 - lam) * sb[rp]
                    yb = lam * yb + (1.0 - lam) * yb[rp]
                    wb = lam * wb + (1.0 - lam) * wb[rp]

                out = model(xb, sb)
                loss = weighted_frame_loss(out, yb, wb, rsd_t, clim_t, var_w_t)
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
                vp = predict_rows(ema, val_rows)
                sq = (((vp - vt) * rsd[None, :, None, None]) ** 2).mean(axis=(2, 3))
                v_sk, v_rm = score_errors(sq)
                improved = [v for v in range(4) if v_rm[v] < best_rm_v[v]]
                if improved:
                    q_cur = predict_rows(ema, q_local)
                    for v in improved:
                        best_rm_v[v] = v_rm[v]
                        best_ep_v[v] = ep
                        best_oof_v[:, v] = vp[:, v]
                        best_q_v[:, v] = q_cur[:, v]
                if verbose and (ep % 6 == 0 or ep == epochs):
                    best_pv = 1.0 - float(np.mean(best_rm_v / KAGGLE_CLIMATOLOGY_RMSE))
                    print(f"    [f={fi+1}] ep {ep:02d}/{epochs} loss={tot_loss/nb:.4f} val={v_sk:.5f} best_pv={best_pv:.5f} (eps={best_ep_v.tolist()}, d={best_pv-base_v_sk:+.5f}) ({time.time()-t_ep:.1f}s)", flush=True)

        oof_err_sq.append((((best_oof_v - vt) * rsd[None, :, None, None]) ** 2).mean(axis=(2, 3)))
        pred_q = A_base[q_local].astype(np.float64) + best_q_v.transpose(0, 2, 3, 1) * rsd
        np.clip(pred_q[..., 0], 0.0, 100.0, out=pred_q[..., 0])
        preds_folds.append(pred_q.astype(np.float32))

    oof_sk, oof_rm = score_errors(np.concatenate(oof_err_sq, axis=0))
    pred_ens = np.mean(preds_folds, axis=0).astype(np.float32)
    delta_ens = (pred_ens - A_base[q_local]).astype(np.float32)

    if verbose:
        print(f"  [CnxtBooster {start}] {n_folds}-fold OOF non-00z={oof_sk:.5f} | RMSE={np.round(oof_rm, 3)}", flush=True)
        if not (test_period and (start, end) == test_period):
            actual = truth[np.flatnonzero(query_m)][act_q].astype(np.float64)
            for fi, pf in enumerate(preds_folds):
                print(f"    Fold {fi+1} query nz={score_errors(((pf[act_q]-actual)**2).mean(axis=(1,2)))[0]:.5f}", flush=True)
            sk_e, rm_e = score_errors(((pred_ens[act_q] - actual) ** 2).mean(axis=(1, 2)))
            print(f"  >>> [CnxtBooster {start}] {n_folds}-fold ENS query non-00z={sk_e:.5f} | RMSE={np.round(rm_e, 3)}", flush=True)

    return stamps, pred_ens, delta_ens, oof_sk


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("../data"))
    p.add_argument("--cache-dir", type=Path, default=Path("outputs/oof-state-cache-v2"))
    p.add_argument("--out-dir", type=Path, default=None)
    p.add_argument("--periods", nargs="*", default=["2024061600"])
    p.add_argument("--include-test", action="store_true")
    p.add_argument("--two-experts", action="store_true")
    p.add_argument("--arch", choices=["cnxt", "dual"], default="cnxt")
    p.add_argument("--standalone", action="store_true", help="Pure GFS+Terrain Pillar-2 mode (zero StateSpace input).")
    p.add_argument("--var-weights", type=float, nargs=4, default=[1.0, 1.0, 1.0, 1.0])
    p.add_argument("--folds", type=int, default=3)
    p.add_argument("--width", type=int, default=44)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1.2e-3)
    p.add_argument("--wd", type=float, default=3e-3)
    p.add_argument("--drop", type=float, default=0.14)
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
        stamps, pred, delta, _ = run_cnxt_booster_period(
            args.data_dir, args.cache_dir, start, end,
            n_folds=args.folds, width=args.width, drop=args.drop, epochs=args.epochs,
            batch=args.batch, lr=args.lr, wd=args.wd, mixup=args.mixup,
            recency_days=args.recency, seed=args.seed, include_test=args.include_test,
            four_experts=not args.two_experts, var_weights=tuple(args.var_weights),
            arch=args.arch, standalone=args.standalone, norm=args.norm, add_solar=args.add_solar,
        )
        print(f"  Period {start} completed in {time.time()-t0:.1f}s", flush=True)
        if args.out_dir is not None:
            tmp = args.out_dir / f"{start}.tmp.npz"
            dst = args.out_dir / f"{start}.npz"
            np.savez(tmp, times=stamps, predictions=pred, delta=delta)
            tmp.rename(dst)


if __name__ == "__main__":
    main()
