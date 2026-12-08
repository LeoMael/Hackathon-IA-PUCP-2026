"""Interfaz del modelo de downscaling para el producto: GFS 17×13 -> WRF 70×35 (RH, T, U, V).

    predecir(X, times) -> Y
      X     : (N, 17, 13, 4) en unidades físicas (RH %, T K, U m/s, V m/s), fila 0 = NORTE (como gfs_forecast)
      times : (N,) 'YYYYMMDDHH' en UTC
      Y     : (N, 70, 35, 4) mismas unidades, fila 0 = SUR (como el WRF y el DEM)

    info() -> dict que la interfaz muestra en "Validación y límites".

MODELO REAL: cuando exista el archivo de pesos de la submission final (models/, ver models/README.md),
se implementa `_cargar_real()` / `_predecir_real()` y `info()` devuelve archivo + SHA-256.

MIENTRAS TANTO, sustituto PROVISIONAL (no es el modelo de Kaggle): interpolación bilineal del GFS a la
grilla de 3 km y corrección de la temperatura por altura (-6,5 K/km respecto del relieve suavizado a ~27 km).
La humedad no se corrige: por eso, con el sustituto, 3 km y GFS casi no se diferencian en el riesgo.
La interfaz lo indica con un aviso; no presentar sus resultados como los del modelo.
"""
import hashlib
import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.ndimage import uniform_filter

from grilla import cargar_grilla

RAIZ = Path(__file__).resolve().parent.parent
PESOS = Path(os.environ.get("ROYA_PESOS", RAIZ / "models" / "modelo_producto.pt"))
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


def predecir(X, times):
    if PESOS.exists():
        raise NotImplementedError(f"Hay pesos en {PESOS}, pero falta conectar el modelo real en modelo.py.")
    return _predecir_provisional(np.asarray(X, dtype=np.float32))


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for bloque in iter(lambda: f.read(1 << 20), b""):
            h.update(bloque)
    return h.hexdigest()


def info():
    if PESOS.exists():
        return {"provisional": False, "archivo": PESOS.name, "sha256": _sha256(PESOS)}
    return {"provisional": True, "archivo": None, "sha256": None,
            "descripcion": "Sustituto provisional: GFS interpolado a 3 km + corrección de temperatura por altura. "
                           "No es el modelo de la submission de Kaggle."}
