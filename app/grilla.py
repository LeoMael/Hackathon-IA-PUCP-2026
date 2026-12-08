"""Grilla WRF de 3 km (lat, lon, relieve) y grilla GFS de 0,25°.

Lee data/static.npz si existe (data oficial, no se sube a GitHub). Si no, usa app/grilla.json,
una copia pequeña de esos mismos valores para que el producto corra sin la carpeta data/.

    python app/grilla.py      # regenera app/grilla.json desde data/static.npz
"""
import json
from functools import lru_cache
from pathlib import Path

import numpy as np

APP = Path(__file__).resolve().parent
STATIC = APP.parent / "data" / "static.npz"
JSON = APP / "grilla.json"


@lru_cache(maxsize=1)
def cargar_grilla():
    if STATIC.exists():
        s = np.load(STATIC)
        d = {"lats": s["wrf_lats"], "lons": s["wrf_lons"], "dem": s["dem"],
             "gfs_lats": s["gfs_lats"], "gfs_lons": s["gfs_lons"]}
    else:
        d = json.loads(JSON.read_text(encoding="utf-8"))
    return {k: np.asarray(v, dtype=float) for k, v in d.items()}


if __name__ == "__main__":
    g = cargar_grilla()
    salida = {"lats": np.round(g["lats"], 5).tolist(), "lons": np.round(g["lons"], 5).tolist(),
              "dem": np.round(g["dem"], 1).tolist(),
              "gfs_lats": g["gfs_lats"].tolist(), "gfs_lons": g["gfs_lons"].tolist()}
    JSON.write_text(json.dumps(salida, separators=(",", ":")), encoding="utf-8")
    print("escrito", JSON, JSON.stat().st_size // 1024, "KB")
