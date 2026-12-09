"""Interfaz del modelo de downscaling para el producto: GFS 17×13 -> WRF 70×35 (RH, T, U, V).

    predecir(X, times) -> Y
      X     : (N, 17, 13, 4) en unidades físicas (RH %, T K, U m/s, V m/s), fila 0 = NORTE (como gfs_forecast)
      times : (N,) 'YYYYMMDDHH' en UTC
      Y     : (N, 70, 35, 4) mismas unidades, fila 0 = SUR (como el WRF y el DEM)

    info() -> dict que la interfaz muestra en "Validación y límites".

MODELO REAL: las redes guardadas en models/*.pt (ensamble de 3 U-Net del equipo: ConvNeXt, Dual y
Classic, entrenadas con toda la data oficial; son la familia de redes de E270/E276). Se cargan con
models/inference.py y usan como contexto el GFS de las 72 h previas y las 24 h siguientes a cada hora.

Si no hay pesos o falta torch (o ROYA_MODELO=provisional), se usa el sustituto PROVISIONAL: interpolación
bilineal del GFS a 3 km y corrección de la temperatura por altura (-6,5 K/km). La interfaz lo indica.
"""
import hashlib
import os
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import uniform_filter

from grilla import cargar_grilla

RAIZ = Path(__file__).resolve().parent.parent
MODELOS = Path(os.environ.get("ROYA_MODELOS", RAIZ / "models"))
CONTEXTO_PASADO_H = 72   # horas de GFS previas que necesitan las redes
LAPSE_K_POR_M = -0.0065


def interpolar_gfs(X):
    """(N,17,13,C) fila 0 = norte -> (N,70,35,C) fila 0 = sur, bilineal sobre lat/lon."""
    g = cargar_grilla()
    glat = g["gfs_lats"][::-1]                     # ascendente (sur -> norte)
    Xs = X[:, ::-1]                                 # mismas filas, ahora fila 0 = sur
    LA, LO = np.meshgrid(g["lats"], g["lons"], indexing="ij")
    pts = np.stack([LA.ravel(), LO.ravel()], axis=1)
    N, _, _, C = X.shape
    datos = np.moveaxis(Xs, 0, -2).reshape(17, 13, N * C)   # (17,13,N*C) para interpolar todo de una vez
    f = RegularGridInterpolator((glat, g["gfs_lons"]), datos, method="linear", bounds_error=False, fill_value=None)
    Y = f(pts).reshape(70, 35, N, C)
    return np.moveaxis(Y, 2, 0).astype(np.float32)


@lru_cache(maxsize=1)
def _delta_altura():
    """Diferencia entre el relieve a 3 km y el relieve suavizado (~27 km) que 've' el GFS, en metros."""
    dem = cargar_grilla()["dem"]
    return dem - uniform_filter(dem, 9, mode="nearest")


def _predecir_provisional(X):
    Y = interpolar_gfs(X)
    Y[..., 1] += LAPSE_K_POR_M * _delta_altura()
    return Y


def _pesos():
    """Archivos de pesos que usa el servidor: las redes ONNX si existen, si no los .pt."""
    onnx = sorted((MODELOS / "onnx").glob("*.onnx"))
    return onnx or sorted(MODELOS.glob("*.pt"))


def _static():
    g = cargar_grilla()
    return {"wrf_lats": g["lats"], "wrf_lons": g["lons"], "gfs_lats": g["gfs_lats"],
            "gfs_lons": g["gfs_lons"], "dem": g["dem"]}


@lru_cache(maxsize=1)
def _real():
    """Carga las redes una sola vez. Prefiere ONNX (liviano, sin torch); si no, torch; si no, None."""
    if os.environ.get("ROYA_MODELO") == "provisional" or not _pesos():
        return None
    if str(RAIZ) not in sys.path:
        sys.path.insert(0, str(RAIZ))
    hilos = max(1, min(4, os.cpu_count() or 1))
    if list((MODELOS / "onnx").glob("*.onnx")):
        try:
            from models.inference_onnx import load_models, predict_from_gfs
            modelos = load_models(MODELOS / "onnx", threads=hilos)
            return lambda X, t, filas: predict_from_gfs(X, t, _static(), models=modelos, rows=filas, batch_size=4)
        except ImportError as e:
            print(f"onnxruntime no disponible ({e}); se prueba con torch.", flush=True)
    try:
        import torch
        torch.set_num_threads(hilos)
        from models.inference import load_checkpoints, predict_from_gfs
    except ImportError as e:
        print(f"Modelo real no disponible ({e}); se usa el provisional.", flush=True)
        return None
    st = _static()
    ckpts = load_checkpoints(models_dir=MODELOS, static={k: st[k] for k in ("wrf_lats", "wrf_lons", "gfs_lats", "gfs_lons")},
                             device="cpu")
    return lambda X, t, filas: predict_from_gfs(X, t, st, checkpoints=ckpts, device="cpu", batch_size=16, rows=filas)


def usa_modelo_real():
    return _real() is not None


def predecir(X, times, desde=0):
    """Predice las horas X[desde:]; las anteriores (y todas las siguientes) sirven de contexto."""
    X = np.asarray(X, dtype=np.float32)
    real = _real()
    if real is None:
        return _predecir_provisional(X[desde:])
    return real(X, [str(t) for t in times], np.arange(desde, len(X)))


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


@lru_cache(maxsize=1)
def info():
    if usa_modelo_real():
        pesos = _pesos()
        return {"provisional": False,
                "archivo": ", ".join(p.name for p in pesos),
                "sha256": " · ".join(f"{p.name}: {_sha256(p)[:16]}…" for p in pesos),
                "descripcion": "Ensamble de 3 redes U-Net del equipo (ConvNeXt, Dual y Classic), entrenadas con "
                               "la data oficial de la competencia; es la familia de redes del modelo final "
                               "E270/E276 (0,52456 en Kaggle). Corre sobre el GFS actual en CPU (redes exportadas a ONNX, mismos resultados que con PyTorch)."}
    return {"provisional": True, "archivo": None, "sha256": None,
            "descripcion": "Sustituto provisional: GFS interpolado a 3 km + corrección de temperatura por altura. "
                           "No es el modelo de la submission de Kaggle."}
