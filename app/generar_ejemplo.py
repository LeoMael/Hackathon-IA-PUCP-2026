"""Genera web/datos_ejemplo.js: datos SINTÉTICOS con el formato del contrato, para diseñar la interfaz
antes de conectar el modelo. No son pronósticos: la interfaz los marca como "DATOS DE EJEMPLO".

Usa la grilla y el relieve reales (data/static.npz) para que el mapa y las altitudes sean correctos.

    python app/generar_ejemplo.py
"""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter

from riesgo import RMSE_RH, cargar_perfiles, evaluar, franjas_calmas, ventana_critica

APP = Path(__file__).resolve().parent
RAIZ = APP.parent
HORIZONTES = (48, 72, 120)
EMISION_UTC = "2026120812"          # fija: es un ejemplo
N = 120

PARCELAS = [  # nombres de localidades reales; parcelas y cultivos ficticios (demo)
    ("p1", "Parcela demo · Cascapara (Yungay)", -9.17, -77.70, "cebada", "macollamiento"),
    ("p2", "Parcela demo · Pira (Huaraz)", -9.58, -77.71, "trigo", "encanado_espigado"),
    ("p3", "Parcela demo · Huari", -9.35, -77.17, "cebada", "emergencia"),
    ("p4", "Parcela demo · Recuay", -9.72, -77.45, "trigo", "llenado_madurez"),
    ("p5", "Parcela demo · Shilla (Carhuaz)", -9.23, -77.62, "cebada", "macollamiento"),
]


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


def a_lista(a, nd=1):
    return np.round(a.astype(float), nd).tolist()


def main():
    s = np.load(RAIZ / "data" / "static.npz")
    dem, lats, lons = s["dem"].astype(float), s["wrf_lats"].astype(float), s["wrf_lons"].astype(float)
    t0 = np.datetime64(f"{EMISION_UTC[:4]}-{EMISION_UTC[4:6]}-{EMISION_UTC[6:8]}T{EMISION_UTC[8:]}")
    horas = [str(t0 + np.timedelta64(i, "h")).replace("-", "").replace("T", "")[:10] for i in range(N)]
    perfil = cargar_perfiles()["trigo_roya"]
    zlo, zhi = perfil["zona_m"]
    zona = (dem >= zlo) & (dem <= zhi)

    fino = campos_sinteticos(dem, lats, lons, horas, suave=False)
    grueso = campos_sinteticos(dem, lats, lons, horas, suave=True)
    hl = fino[4]

    celdas = {"nivel_3km": {}, "nivel_gfs": {}}
    for h in HORIZONTES:
        for clave, (rh, t, *_rest) in (("nivel_3km", fino), ("nivel_gfs", grueso)):
            nivel, _ = evaluar(rh, t, perfil, h)
            celdas[clave][str(h)] = np.where(zona, nivel, -1).tolist()

    parcelas = []
    ii, jj = np.nonzero(zona)
    for pid, nombre, la, lo, cultivo, etapa in PARCELAS:
        k = np.argmin((lats[ii] - la) ** 2 + (lons[jj] - lo) ** 2)
        i, j = int(ii[k]), int(jj[k])
        rh, t, u, v = (c[:, i, j] for c in fino[:4])
        rhg, tg, ug, vg = (c[:, i, j] for c in grueso[:4])
        por_h = {}
        for h in HORIZONTES:
            n3, rc = evaluar(rh, t, perfil, h)
            ng, _ = evaluar(rhg, tg, perfil, h)
            vent = ventana_critica(rh, t, perfil, h)
            por_h[str(h)] = {
                "nivel_3km": int(n3), "nivel_gfs": int(ng), "revisar_campo": bool(rc),
                "ventana": None if vent is None else {"inicio": vent[0], "fin": vent[1], "horas": vent[2]},
            }
        parcelas.append({
            "id": pid, "nombre": nombre, "lat": round(float(lats[i]), 4), "lon": round(float(lons[j]), 4),
            "altitud": int(round(dem[i, j])), "celda": [i, j], "cultivo": cultivo, "etapa": etapa,
            "por_horizonte": por_h,
            "franjas_calmas": franjas_calmas(u, v, hl, perfil),
            "serie": {"rh": a_lista(rh), "t_c": a_lista(t), "u_ms": a_lista(u), "v_ms": a_lista(v)},
            "serie_gfs": {"rh": a_lista(rhg), "t_c": a_lista(tg)},
        })

    datos = {
        "ejemplo": True,
        "emision_utc": EMISION_UTC, "fuente": "ejemplo", "perfil": "trigo_roya",
        "modelo": None,
        "horas_utc": horas, "horizontes": list(HORIZONTES),
        "grilla": {"lats": a_lista(lats, 4), "lons": a_lista(lons, 4), "dem": np.round(dem).astype(int).tolist()},
        "perfil_cfg": {"rh_min": perfil["rh_min"], "t_rango_c": perfil["t_rango_c"], "rmse_rh": RMSE_RH,
                       "viento_foco": perfil["viento_foco"]},
        "celdas": celdas,
        "parcelas": parcelas,
    }
    destino = APP / "web" / "datos_ejemplo.js"
    destino.write_text("// Generado por app/generar_ejemplo.py: DATOS SINTÉTICOS, no son pronósticos.\n"
                       "window.DATOS_EJEMPLO = " + json.dumps(datos, ensure_ascii=False, separators=(",", ":")) + ";\n",
                       encoding="utf-8")
    for p in parcelas:
        print(p["nombre"], p["altitud"], {h: (v["nivel_3km"], v["nivel_gfs"], v["revisar_campo"]) for h, v in p["por_horizonte"].items()})
    print("escrito", destino, destino.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
