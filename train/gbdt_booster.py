"""Strictly-Causal Spatial-Neighborhood Pixel HistGBDT Residual Booster over OOF State-Space.

Learns axis-aligned nonlinear threshold corrections (Y - A_base) using:
- A_base multi-scale spatial decomposition (point, 5x5 smooth, 15x15 broad, fine anomaly),
- Expert disagreement (A_reg - A_loc), intraday tendencies (t+/-3h, day mean),
- 3 km fluid physics (speed, divergence, vorticity, orographic lift, vapor pressure, VPD),
- GFS local + 00 UTC init + tendencies + upwind gradients + top-8 17x13 synoptic PCs,
- 3 km topography (DEM, gradients, slope, TPI3/9/21, lat/lon),
with strict interleaved 6-day block CV, day-block early stopping via warm_start, and
OOF-calibrated per-variable shrinkage so noisy variables never degrade A_base.
"""

import argparse
import copy
import time
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter
from sklearn.ensemble import HistGradientBoostingRegressor

from train.calibracion_gfs import (
    ROLLING_BOUNDARIES,
    forecast_series,
    interpolate_gfs,
    score_errors,
    split_rows,
    utc_hours,
)
from train.cross_attn_unet import interp_shifted_gfs
from train.oof_state_booster import build_or_load_oof_state
from train.state_experts import saturation_vapor_pressure


def _smooth_4d(arr, size):
    out = np.empty_like(arr, dtype=np.float32)
    for t in range(len(arr)):
        for v in range(arr.shape[-1]):
            out[t, :, :, v] = uniform_filter(arr[t, :, :, v], size=size, mode="nearest")
    return out


def build_feature_context(X_ctx, t_ctx, A_reg, A_loc, n_train, grid):
    """Precompute all per-timestamp spatial & synoptic arrays strictly within X_ctx (< end)."""
    N = len(t_ctx)
    hours = utc_hours(t_ctx)
    dates = np.array([s[:8] for s in t_ctx])
    A_base = (0.5 * (A_reg + A_loc)).astype(np.float32)
    A_diff = (A_reg - A_loc).astype(np.float32)
    G = interpolate_gfs(X_ctx, grid).astype(np.float32)

    # Multi-scale spatial decomposition of A_base
    A_sm5 = _smooth_4d(A_base, 5)
    A_sm15 = _smooth_4d(A_base, 15)
    A_fine = A_base - A_sm5

    # Day-level 00 UTC & daily means (strictly within each UTC day)
    G_00 = np.empty_like(G)
    A_dmean = np.empty_like(A_base)
    for d in np.unique(dates):
        rows = np.flatnonzero(dates == d)
        h0 = rows[np.argmin(hours[rows])]
        G_00[rows] = G[h0]
        nz = rows[hours[rows] != 0]
        A_dmean[rows] = A_base[nz].mean(axis=0) if len(nz) else A_base[rows].mean(axis=0)

    # Upwind/downwind GFS gradients (0.25 deg centered differences)
    G_dx = (interp_shifted_gfs(X_ctx, grid, 0.0, +0.25) - interp_shifted_gfs(X_ctx, grid, 0.0, -0.25)).astype(np.float32)
    G_dy = (interp_shifted_gfs(X_ctx, grid, +0.25, 0.0) - interp_shifted_gfs(X_ctx, grid, -0.25, 0.0)).astype(np.float32)

    # 3 km Topography
    dem = grid["dem"].astype(np.float32)
    dz_dy, dz_dx = np.gradient(dem)
    slope = np.hypot(dz_dx, dz_dy)
    tpi3 = dem - uniform_filter(dem, 3, mode="nearest")
    tpi9 = dem - uniform_filter(dem, 9, mode="nearest")
    tpi21 = dem - uniform_filter(dem, 21, mode="nearest")
    lat_g = np.broadcast_to(grid["wrf_lats"][:, None], (70, 35))
    lon_g = np.broadcast_to(grid["wrf_lons"][None, :], (70, 35))
    static_cells = np.stack(
        [dem.ravel(), dz_dx.ravel(), dz_dy.ravel(), slope.ravel(), tpi3.ravel(), tpi9.ravel(), tpi21.ravel(), lat_g.ravel(), lon_g.ravel()],
        axis=-1,
    ).astype(np.float32)  # (2450, 9)

    # 3 km fluid-physics diagnostics of A_base
    au, av = A_base[..., 2], A_base[..., 3]
    a_spd = np.hypot(au, av)
    a_div = np.gradient(au, axis=2) + np.gradient(av, axis=1)
    a_vort = np.gradient(av, axis=2) - np.gradient(au, axis=1)
    a_oro = au * dz_dx[None] + av * dz_dy[None]
    a_cross = -au * dz_dy[None] + av * dz_dx[None]
    es = saturation_vapor_pressure(A_base[..., 1]).astype(np.float32)
    a_ev = (np.clip(A_base[..., 0], 0.0, 100.0) / 100.0) * es
    a_vpd = np.maximum(es - a_ev, 0.0)
    A_phys = np.stack([a_spd, a_div, a_vort, a_oro, a_cross, a_ev, a_vpd], axis=-1).astype(np.float32)

    # Top-8 synoptic 17x13 GFS PCs fit strictly on [:n_train]
    xf = X_ctx.reshape(N, -1).astype(np.float64)
    xf = (xf - xf[:n_train].mean(0)) / xf[:n_train].std(0).clip(min=0.05)
    _, _, vt = np.linalg.svd(xf[:n_train], full_matrices=False)
    syn_pcs = (xf @ vt[:8].T).astype(np.float32)

    # Temporal +/-3h index arrays clamped to ctx
    idx = np.arange(N)
    im3 = np.clip(idx - 3, 0, N - 1)
    ip3 = np.clip(idx + 3, 0, N - 1)

    return {
        "N": N,
        "hours": hours,
        "dates": dates,
        "A_base": A_base,
        "A_diff": A_diff,
        "A_sm5": A_sm5,
        "A_sm15": A_sm15,
        "A_fine": A_fine,
        "A_dmean": A_dmean,
        "A_phys": A_phys,
        "G": G,
        "G_00": G_00,
        "G_dx": G_dx,
        "G_dy": G_dy,
        "static_cells": static_cells,
        "syn_pcs": syn_pcs,
        "im3": im3,
        "ip3": ip3,
    }


def extract_rows(ctx, rows, cell_idx=None):
    """Extract (len(rows)*n_cells, F) tabular matrix for specified timestamp rows and spatial cells."""
    nr = len(rows)
    if cell_idx is None:
        c_sel = np.arange(2450)
    else:
        c_sel = np.asarray(cell_idx, dtype=np.int64)
    nc = len(c_sel)

    def pick(arr, r_idx=rows):
        return arr[r_idx].reshape(nr, 2450, -1)[:, c_sel, :]

    im3 = ctx["im3"][rows]
    ip3 = ctx["ip3"][rows]
    a = pick(ctx["A_base"])
    g = pick(ctx["G"])

    feats = [
        a,
        pick(ctx["A_diff"]),
        pick(ctx["A_sm5"]),
        pick(ctx["A_sm15"]),
        pick(ctx["A_fine"]),
        pick(ctx["A_dmean"]),
        a - pick(ctx["A_dmean"]),
        pick(ctx["A_base"], im3) - a,
        pick(ctx["A_base"], ip3) - a,
        pick(ctx["A_phys"]),
        g,
        g - a,
        pick(ctx["G_00"]),
        g - pick(ctx["G_00"]),
        pick(ctx["G"], im3) - g,
        pick(ctx["G"], ip3) - g,
        pick(ctx["G_dx"]),
        pick(ctx["G_dy"]),
    ]

    st = np.broadcast_to(ctx["static_cells"][c_sel][None], (nr, nc, 9))
    h = ctx["hours"][rows].astype(np.float32)
    ang = 2.0 * np.pi * (h / 24.0)
    t_f = np.stack([h, np.sin(ang), np.cos(ang)], axis=-1)
    t_b = np.broadcast_to(t_f[:, None, :], (nr, nc, 3))
    sp = np.broadcast_to(ctx["syn_pcs"][rows][:, None, :], (nr, nc, 8))

    out = np.concatenate([*feats, st, t_b, sp], axis=-1)
    return out.reshape(nr * nc, -1).astype(np.float32)


def run_gbdt_period(
    data_dir, cache_dir, start, end, *, n_folds=5, cells_per_fold=200, max_iter=250,
    step_iter=25, lr=0.04, max_leaf=23, l2=25.0, min_leaf=100, recency_days=60.0,
    seed=42, include_test=False, four_experts=False, verbose=True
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

    if four_experts:
        A_reg, A_loc, A_wind, A_coarse = build_or_load_oof_state(
            Path(cache_dir) / f"{start}.npz", X_ctx, t_ctx, Y_train, n_train, grid,
            n_oof_folds=6, verbose=verbose, four_experts=True,
        )
        A_pair_reg = 0.5 * (A_reg + A_coarse)
        A_pair_loc = 0.5 * (A_loc + A_wind)
    else:
        A_pair_reg, A_pair_loc = build_or_load_oof_state(
            Path(cache_dir) / f"{start}.npz", X_ctx, t_ctx, Y_train, n_train, grid,
            n_oof_folds=6, verbose=verbose, four_experts=False,
        )
    fctx = build_feature_context(X_ctx, t_ctx, A_pair_reg, A_pair_loc, n_train, grid)
    A_base = fctx["A_base"]

    hours = fctx["hours"]
    dates = fctx["dates"]
    tr_days = np.unique(dates[:n_train])
    block_ids = (np.arange(len(tr_days)) // 6) % n_folds
    fold_days = [tr_days[block_ids == fi] for fi in range(n_folds)]

    # Evaluate on 3-hourly non-00z OOF rows for exact calibration of early stopping & shrinkage!
    oof_rows_3h = np.flatnonzero((np.arange(n_train) < n_train) & (hours[:n_train] != 0) & (hours[:n_train] % 3 == 0))
    oof_delta = np.zeros((len(oof_rows_3h), 2450, 4), dtype=np.float64)
    oof_row_map = {int(r): i for i, r in enumerate(oof_rows_3h)}

    q_nz_rows = q_local[act_q]
    X_q = extract_rows(fctx, q_nz_rows, None)  # (Nq_nz * 2450, F)
    q_delta_folds = np.zeros((n_folds, len(q_nz_rows), 2450, 4), dtype=np.float64)

    rng = np.random.default_rng(seed)
    t0 = time.time()

    for fi in range(n_folds):
        v_days = set(fold_days[fi])
        is_val = np.isin(dates[:n_train], list(v_days))
        tr_rows = np.flatnonzero((~is_val) & (hours[:n_train] != 0))
        val_rows = np.flatnonzero(is_val & (hours[:n_train] != 0) & (hours[:n_train] % 3 == 0))

        # Stratified spatial subsample covering different cells per fold!
        tr_cells = rng.choice(2450, size=cells_per_fold, replace=False)
        val_cells = rng.choice(2450, size=300, replace=False)

        X_tr = extract_rows(fctx, tr_rows, tr_cells)
        Y_tr_r = (Y_train[tr_rows] - A_base[tr_rows]).reshape(len(tr_rows), 2450, 4)[:, tr_cells].reshape(-1, 4)

        # Sample recency weight
        if recency_days > 0:
            age_d = (tr_rows - tr_rows.max()) / 24.0
            sw_row = np.exp2(age_d / recency_days)
            sw_row = sw_row / sw_row.mean()
            sw_tr = np.repeat(sw_row, len(tr_cells)).astype(np.float32)
        else:
            sw_tr = None

        X_val_sub = extract_rows(fctx, val_rows, val_cells)
        Y_val_sub = (Y_train[val_rows] - A_base[val_rows]).reshape(len(val_rows), 2450, 4)[:, val_cells].reshape(-1, 4)
        X_val_full = extract_rows(fctx, val_rows, None)
        v_out_idx = np.array([oof_row_map[int(r)] for r in val_rows], dtype=np.int64)

        for v in range(4):
            gb = HistGradientBoostingRegressor(
                max_iter=max_iter,
                learning_rate=lr,
                max_leaf_nodes=max_leaf,
                min_samples_leaf=min_leaf,
                l2_regularization=l2,
                early_stopping=False,
                random_state=seed * 10 + fi * 4 + v,
            )
            gb.fit(X_tr, Y_tr_r[:, v], sample_weight=sw_tr)
            base_mse = float(np.mean(Y_val_sub[:, v] ** 2))
            best_mse = base_mse
            best_it = 0
            for idx_it, vp in enumerate(gb.staged_predict(X_val_sub), start=1):
                if idx_it % 5 != 0 and idx_it != max_iter:
                    continue
                mse = float(np.mean((Y_val_sub[:, v] - vp) ** 2))
                if mse < best_mse - 1e-6:
                    best_mse = mse
                    best_it = idx_it

            if best_it > 0:
                gb._predictors = gb._predictors[:best_it]
                oof_delta[v_out_idx, :, v] = gb.predict(X_val_full).reshape(len(val_rows), 2450)
                q_delta_folds[fi, :, :, v] = gb.predict(X_q).reshape(len(q_nz_rows), 2450)

        if verbose:
            print(f"  [GBDT {start}] Fold {fi+1}/{n_folds} done ({time.time()-t0:.1f}s)", flush=True)

    # Calibrate optimal shrinkage alpha_v in [0, 1] strictly on 5-fold day-block OOF!
    Y_oof_res = (Y_train[oof_rows_3h] - A_base[oof_rows_3h]).reshape(len(oof_rows_3h), 2450, 4)
    alphas = np.zeros(4, dtype=np.float64)
    for v, nm in enumerate(["RH", "T", "U", "V"]):
        d_oof = oof_delta[..., v].ravel()
        y_oof = Y_oof_res[..., v].ravel()
        denom = float(np.dot(d_oof, d_oof))
        if denom > 1e-8:
            # Conservative 0.85x shrinkage factor on OOF LS slope to guard against shift
            a_opt = np.clip(0.85 * float(np.dot(d_oof, y_oof)) / denom, 0.0, 1.0)
        else:
            a_opt = 0.0
        alphas[v] = a_opt
        rm0 = np.sqrt(np.mean(y_oof ** 2))
        rm1 = np.sqrt(np.mean((y_oof - a_opt * d_oof) ** 2))
        if verbose:
            print(f"  [GBDT {start}] OOF {nm}: base={rm0:.4f} -> boosted={rm1:.4f} (d={rm1-rm0:+.4f}, alpha={a_opt:.3f})", flush=True)

    # Apply calibrated 5-fold average delta to query A_base
    pred_full = A_base[q_local].astype(np.float64).copy()
    q_delta_ens = q_delta_folds.mean(axis=0).reshape(len(q_nz_rows), 70, 35, 4)
    for v in range(4):
        pred_full[act_q, :, :, v] += alphas[v] * q_delta_ens[..., v]
    np.clip(pred_full[..., 0], 0.0, 100.0, out=pred_full[..., 0])

    if verbose and not (test_period and (start, end) == test_period):
        actual = truth[np.flatnonzero(query_m)][act_q].astype(np.float64)
        sk0, rm0 = score_errors(((A_base[q_local][act_q] - actual) ** 2).mean(axis=(1, 2)))
        sk1, rm1 = score_errors(((pred_full[act_q] - actual) ** 2).mean(axis=(1, 2)))
        print(f"  >>> [GBDT {start}] Query non-00z: A_base={sk0:.5f} -> GBDT={sk1:.5f} (delta={sk1-sk0:+.5f}) | RMSE={np.round(rm1, 3)} vs {np.round(rm0, 3)}", flush=True)

    return stamps, pred_full.astype(np.float32), (q_delta_ens * alphas).astype(np.float32)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=Path("../data"))
    p.add_argument("--cache-dir", type=Path, default=Path("outputs/oof-state-cache"))
    p.add_argument("--out-dir", type=Path, default=Path("outputs/gbdt-booster"))
    p.add_argument("--periods", nargs="*", default=["2024061600"])
    p.add_argument("--include-test", action="store_true")
    p.add_argument("--four-experts", action="store_true")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--cells", type=int, default=200)
    p.add_argument("--max-iter", type=int, default=250)
    p.add_argument("--recency", type=float, default=60.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--skip-existing", action="store_true")
    args = p.parse_args()

    _, _, _, test_period = forecast_series(args.data_dir, include_test=args.include_test)
    periods = list(zip(ROLLING_BOUNDARIES, ROLLING_BOUNDARIES[1:]))
    if args.include_test and test_period:
        periods.append(test_period)
    if args.periods:
        wanted = set(args.periods)
        periods = [pe for pe in periods if pe[0] in wanted]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for start, end in periods:
        dst = args.out_dir / f"{start}.npz"
        if args.skip_existing and dst.exists():
            print(f"  Skipping cached {dst}", flush=True)
            continue
        stamps, pred, delta = run_gbdt_period(
            args.data_dir, args.cache_dir, start, end,
            n_folds=args.folds, cells_per_fold=args.cells, max_iter=args.max_iter,
            recency_days=args.recency, seed=args.seed, include_test=args.include_test,
            four_experts=args.four_experts,
        )
        tmp = dst.with_suffix(".tmp.npz")
        np.savez(tmp, times=stamps, predictions=pred, delta=delta)
        tmp.rename(dst)


if __name__ == "__main__":
    main()
