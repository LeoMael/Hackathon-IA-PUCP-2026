"""Production inference loader for trained PyTorch checkpoints in models/.

Loads all saved `.pt` downscaling checkpoints (weights + normalization statistics)
and runs inference directly on raw hourly GFS grids `(H, 17, 13, 4)` returned by
`app/gfs_forecast.py` or competition `.npz` files, outputting 3 km WRF-calibrated
fields `(H, 70, 35, 4)` (RH %, T K, U m/s, V m/s; row 0 = south).
"""

from pathlib import Path

import numpy as np
import torch

from train.calibracion_gfs import interpolate_gfs
from train.cross_attn_unet import build_solar_geometry, interp_shifted_gfs
from train.st_unet import (
    ClassicPhysUNet,
    ConvNeXtASPPUNet,
    DualStreamResUNet,
    SynopticDCTConvNeXt,
    abs_hours,
    assemble_features,
    build_bilinear_matrices,
    build_period_context,
    build_static_terrain,
    build_synoptic_base,
    get_device,
)

ARCH_REGISTRY = {
    "cnxt": ConvNeXtASPPUNet,
    "dual": DualStreamResUNet,
    "classic": ClassicPhysUNet,
    "dct": SynopticDCTConvNeXt,
}

STAT_ORDER = ("mu", "sd", "bias", "bsd", "tr_sd", "s_mu", "s_sd", "x_mu", "x_sd", "phys_mu", "phys_sd")


def _resolve_device(device=None):
    if device is None:
        return get_device()
    return torch.device(device)


def load_checkpoints(models_dir=None, static=None, device=None):
    """Load all `.pt` model checkpoints from `models_dir` ready for inference."""
    models_dir = Path(models_dir) if models_dir is not None else Path(__file__).resolve().parent
    ckpt_paths = sorted(models_dir.glob("*.pt"))
    if not ckpt_paths:
        raise FileNotFoundError(f"No .pt checkpoints found in {models_dir}")
    dev = _resolve_device(device)
    interp_mats = build_bilinear_matrices(static) if static is not None else None

    loaded = []
    for path in ckpt_paths:
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        arch = ckpt["arch"]
        cls = ARCH_REGISTRY[arch]
        # Recover exact bilinear buffers from checkpoint if static was not passed.
        if interp_mats is None:
            w_lat = ckpt["state_dict"]["w_lat"]
            w_lon = ckpt["state_dict"]["w_lon"]
            mats = (w_lat, w_lon)
        else:
            mats = interp_mats
        kwargs = dict(width=int(ckpt["width"]), dropout=float(ckpt.get("dropout", 0.0)))
        if arch in ("cnxt", "dual", "classic"):
            kwargs["norm"] = ckpt.get("norm", "bn")
        model = cls(int(ckpt["c_local"]), int(ckpt["c_syn"]), mats, **kwargs)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.to(dev)
        model.eval()
        loaded.append({"path": path, "meta": ckpt, "model": model, "device": dev})
    return loaded


def predict_from_gfs(X, times, static, *, models_dir=None, checkpoints=None, device=None, batch_size=64, rows=None):
    """Predict 3 km fields `(H, 70, 35, 4)` from hourly GFS `(H, 17, 13, 4)` and UTC timestamps.

    `rows` (optional) selects the hours to predict; the other hours are used only as context
    (past and future GFS). Features are assembled per batch to keep memory low on small servers.
    """
    X = np.asarray(X, dtype=np.float32)
    times = np.asarray([str(t) for t in times])
    if X.ndim != 4 or X.shape[1:] != (17, 13, 4):
        raise ValueError(f"Expected X shape (H, 17, 13, 4), got {X.shape}")
    if len(times) != len(X):
        raise ValueError(f"Length mismatch: len(times)={len(times)} vs len(X)={len(X)}")

    grid = {k: static[k] for k in ("wrf_lats", "wrf_lons", "gfs_lats", "gfs_lons")}
    dem = static["dem"].astype(np.float32)
    if checkpoints is None:
        checkpoints = load_checkpoints(models_dir=models_dir, static=grid, device=device)

    G = interpolate_gfs(X, grid).astype(np.float32)
    S = build_synoptic_base(X)
    static_ch, dz_dx, dz_dy = build_static_terrain(dem, grid["wrf_lats"], grid["wrf_lons"])
    rows = np.arange(len(times), dtype=np.int64) if rows is None else np.asarray(rows, dtype=np.int64)

    need_adv = any(item["meta"].get("advection", False) for item in checkpoints)
    need_sol = any(item["meta"].get("add_solar", False) for item in checkpoints)
    adv_arr = None
    if need_adv:
        adv_arr = np.concatenate(
            [
                interp_shifted_gfs(X, grid, +0.25, 0.0) - G,
                interp_shifted_gfs(X, grid, -0.25, 0.0) - G,
                interp_shifted_gfs(X, grid, 0.0, +0.25) - G,
                interp_shifted_gfs(X, grid, 0.0, -0.25) - G,
            ],
            axis=-1,
        ).astype(np.float32)
    sol_arr = build_solar_geometry(abs_hours(times), {**grid, "dem": dem}) if need_sol else None

    ctx_cache = {}
    preds = []
    for item in checkpoints:
        meta = item["meta"]
        model = item["model"]
        dev = item["device"]
        offsets = tuple(meta["local_offsets"])
        means = tuple(tuple(w) for w in meta["mean_windows"])
        key = (offsets, means)
        if key not in ctx_cache:
            ctx_cache[key] = build_period_context(X, times, G, S, list(offsets), [tuple(w) for w in means])
        ctx = ctx_cache[key]

        stats = tuple(meta["stats"][k] for k in STAT_ORDER)
        extra_parts = []
        if meta.get("advection", False):
            extra_parts.append(adv_arr)
        if meta.get("add_solar", False):
            extra_parts.append(sol_arr)
        extra_ctx = np.concatenate(extra_parts, axis=-1) if extra_parts else None
        es = meta.get("extra_stats")
        extra_stats = (es["e_mu"], es["e_sd"]) if es is not None else None

        outs = []
        with torch.no_grad():
            for b in range(0, len(rows), batch_size):
                xl, xs = assemble_features(
                    rows[b : b + batch_size], G, X, S, ctx, static_ch, dz_dx, dz_dy, stats,
                    arch=meta["arch"], extra_ctx=extra_ctx, extra_stats=extra_stats,
                )
                o = model(torch.from_numpy(xl).to(dev), torch.from_numpy(xs).to(dev)).float().cpu().numpy()
                outs.append(o)
        out = np.concatenate(outs, axis=0)
        wa = float(meta.get("wind_anchor", 1.0))
        alpha = np.array([1.0, 1.0, wa, wa], dtype=np.float32)
        bias = meta["stats"]["bias"]
        rsd = meta["rsd"]
        pred = alpha * G[rows] + bias[ctx["utc"][rows]] + out.transpose(0, 2, 3, 1) * rsd
        pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
        preds.append(pred.astype(np.float64))

    ens = np.mean(preds, axis=0).astype(np.float32)
    ens[..., 0] = np.clip(ens[..., 0], 0.0, 100.0)
    return ens
