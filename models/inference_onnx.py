"""Torch-free production inference: same computation as models/inference.py, with the networks
exported to ONNX (models/onnx/, see models/export_onnx.py) and run by onnxruntime on CPU.
Needs only numpy, scipy and onnxruntime, so it fits small servers (~0.3 GB of RAM).
"""
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort

from models.st_features import (
    abs_hours,
    assemble_features,
    build_period_context,
    build_static_terrain,
    build_synoptic_base,
)
from train.calibracion_gfs import interpolate_gfs
from train.cross_attn_unet import interp_shifted_gfs

STAT_ORDER = ("mu", "sd", "bias", "bsd", "tr_sd", "s_mu", "s_sd", "x_mu", "x_sd", "phys_mu", "phys_sd")


def load_models(onnx_dir=None, threads=1):
    onnx_dir = Path(onnx_dir) if onnx_dir else Path(__file__).resolve().parent / "onnx"
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    models = []
    for path in sorted(onnx_dir.glob("*.onnx")):
        z = np.load(path.with_suffix(".npz"))
        cfg = json.loads(str(z["config"]))
        stats = {k: (z[f"stats_{k}"].item() if z[f"stats_{k}"].ndim == 0 else z[f"stats_{k}"]) for k in STAT_ORDER}
        extra = (z["extra_e_mu"], z["extra_e_sd"]) if "extra_e_mu" in z.files else None
        sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        models.append({"path": path, "cfg": cfg, "stats": stats, "rsd": z["rsd"], "extra": extra, "session": sess})
    if not models:
        raise FileNotFoundError(f"No .onnx models in {onnx_dir}")
    return models


def predict_from_gfs(X, times, static, *, models, rows=None, batch_size=8):
    """Predict 3 km fields for `rows` (default: all hours) from hourly GFS `(H, 17, 13, 4)`."""
    X = np.asarray(X, dtype=np.float32)
    times = np.asarray([str(t) for t in times])
    grid = {k: static[k] for k in ("wrf_lats", "wrf_lons", "gfs_lats", "gfs_lons")}
    dem = np.asarray(static["dem"], dtype=np.float32)
    G = interpolate_gfs(X, grid).astype(np.float32)
    S = build_synoptic_base(X)
    static_ch, dz_dx, dz_dy = build_static_terrain(dem, grid["wrf_lats"], grid["wrf_lons"])
    rows = np.arange(len(times), dtype=np.int64) if rows is None else np.asarray(rows, dtype=np.int64)

    adv = None
    if any(m["cfg"]["advection"] for m in models):
        adv = np.concatenate([interp_shifted_gfs(X, grid, +0.25, 0.0) - G, interp_shifted_gfs(X, grid, -0.25, 0.0) - G,
                              interp_shifted_gfs(X, grid, 0.0, +0.25) - G, interp_shifted_gfs(X, grid, 0.0, -0.25) - G],
                             axis=-1).astype(np.float32)
    if any(m["cfg"]["add_solar"] for m in models):
        raise NotImplementedError("Solar-geometry features are not supported in the ONNX server.")

    ctx_cache, preds = {}, []
    for m in models:
        cfg = m["cfg"]
        key = (tuple(cfg["local_offsets"]), tuple(tuple(w) for w in cfg["mean_windows"]))
        if key not in ctx_cache:
            ctx_cache[key] = build_period_context(X, times, G, S, list(key[0]), [tuple(w) for w in key[1]])
        ctx = ctx_cache[key]
        stats = tuple(m["stats"][k] for k in STAT_ORDER)
        outs = []
        for b in range(0, len(rows), batch_size):
            xl, xs = assemble_features(rows[b:b + batch_size], G, X, S, ctx, static_ch, dz_dx, dz_dy, stats,
                                       arch=cfg["arch"], extra_ctx=adv if cfg["advection"] else None,
                                       extra_stats=m["extra"])
            outs.append(m["session"].run(None, {"xl": xl.astype(np.float32), "xs": xs.astype(np.float32)})[0])
        out = np.concatenate(outs, axis=0)
        wa = cfg["wind_anchor"]
        alpha = np.array([1.0, 1.0, wa, wa], dtype=np.float32)
        pred = alpha * G[rows] + m["stats"]["bias"][ctx["utc"][rows]] + out.transpose(0, 2, 3, 1) * m["rsd"]
        pred[..., 0] = np.clip(pred[..., 0], 0.0, 100.0)
        preds.append(pred.astype(np.float64))
    ens = np.mean(preds, axis=0).astype(np.float32)
    ens[..., 0] = np.clip(ens[..., 0], 0.0, 100.0)
    return ens
