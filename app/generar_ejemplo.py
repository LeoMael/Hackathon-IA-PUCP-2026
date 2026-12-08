"""Genera web/datos_ejemplo.js: datos SINTÉTICOS con el formato del contrato, para diseñar la interfaz
antes de conectar el modelo. No son pronósticos: la interfaz los marca como "DATOS DE EJEMPLO".

Usa la grilla y el relieve reales (grilla.py) para que el mapa y las altitudes sean correctos.

    python app/generar_ejemplo.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

from grilla import cargar_grilla
from pronostico import armar

APP = Path(__file__).resolve().parent
EMISION_UTC = "2026120812"          # fija: es un ejemplo
N = 120


def campos_sinteticos(dem, lats, lons, horas_utc, suave):
    """RH (%), T (°C), U, V (m/s) con ciclo diario, relieve y diferencias entre vertientes."""
    hl = (np.array([int(h[-2:]) for h in horas_utc]) - 5) % 24          # hora de Lima
    fase = np.cos((hl - 15) / 24 * 2 * np.pi)[:, None, None]             # 1 a las 15 h, -1 a las 3 h
    z = (uniform_filter(dem, 9) if suave else dem) / 1000.0
    lon2d = np.broadcast_to(lons, dem.shape)
    t = 32.5 - 6.5 * z + 4.0 * fase + (3.0 if suave else 0.0)      # el GFS no ve el frío de las laderas
    oeste = (lon2d < -77.70).astype(float)
    este = (lon2d > -77.45).astype(float)
    dia = np.arange(len(horas_utc))[:, None, None] / 24.0
    evento = np.exp(-((dia - 1.6) / 0.35) ** 2) + 0.6 * np.exp(-((dia - 3.6) / 0.3) ** 2)
    rh = 68 - 27 * fase + 9 * evento
    if not suave:                                                         # solo 3 km distingue vertientes
        rh = rh + (8 * oeste - 9 * este) * (fase < 0)
    forma = (len(horas_utc), *dem.shape)
    rh = np.broadcast_to(np.clip(rh, 15, 100), forma)
    t = np.broadcast_to(t, forma)
    mag = 1.3 + 2.8 * np.clip(fase, 0, None)          # calma de madrugada y en la mañana, más viento en la tarde
    u = np.broadcast_to(np.where(fase > 0.2, -0.61, 0.66) * mag + (0.8 if suave else 0.0), forma)
    v = np.broadcast_to(np.where(fase > 0.2, 0.79, -0.75) * mag, forma)
    return rh, t, u, v, hl


def main():
    g = cargar_grilla()
    dem, lats, lons = g["dem"], g["lats"], g["lons"]
    t0 = np.datetime64(f"{EMISION_UTC[:4]}-{EMISION_UTC[4:6]}-{EMISION_UTC[6:8]}T{EMISION_UTC[8:]}")
    horas = [str(t0 + np.timedelta64(i, "h")).replace("-", "").replace("T", "")[:10] for i in range(N)]
    fino = campos_sinteticos(dem, lats, lons, horas, suave=False)[:4]
    grueso = campos_sinteticos(dem, lats, lons, horas, suave=True)[:4]
    datos = armar(horas, fino, grueso, emision_utc=EMISION_UTC, fuente="ejemplo", modelo_info=None, ejemplo=True)
    destino = APP / "web" / "datos_ejemplo.js"
    destino.write_text("// Generado por app/generar_ejemplo.py: DATOS SINTÉTICOS, no son pronósticos.\n"
                       "window.DATOS_EJEMPLO = " + json.dumps(datos, ensure_ascii=False, separators=(",", ":")) + ";\n",
                       encoding="utf-8")
    for p in datos["parcelas"]:
        print(p["nombre"], p["altitud"], {h: (v["nivel_3km"], v["nivel_gfs"], v["revisar_campo"]) for h, v in p["por_horizonte"].items()})
    print("escrito", destino, destino.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
