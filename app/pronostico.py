"""Pipeline del producto: GFS (Open-Meteo) -> modelo 3 km -> motor de riesgo -> JSON para la interfaz.

    python app/pronostico.py          # descarga (o usa la caché), calcula y resume en consola

La descarga de la grilla completa cuesta ~221 llamadas a Open-Meteo: se guarda en
app/salidas/gfs_cache.npz y se reusa durante CACHE_HORAS. Si Open-Meteo falla, se usa la última
caché aunque sea vieja (fuente = "cache"). Horas en UTC; la interfaz las muestra en hora de Lima.
"""
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import modelo
from gfs_forecast import get_gfs_forecast
from grilla import cargar_grilla
from riesgo import RMSE_RH, cargar_perfiles, evaluar, evaluar_por_dia, franjas_calmas, ventana_critica

APP = Path(__file__).resolve().parent
SALIDAS = APP / "salidas"
CACHE_GFS = SALIDAS / "gfs_cache.npz"
CACHE_HORAS = 3.0
HORIZONTES = (48, 72, 120)
PERFIL = "trigo_roya"
HORAS_PRONOSTICO = 122   # cubre 5 días aunque Open-Meteo descarte la última hora incompleta

PARCELAS_DEMO = [  # localidades reales; parcelas, cultivos y etapas ficticios (demo)
    ("p1", "Parcela demo · Cascapara (Yungay)", -9.17, -77.70, "cebada", "macollamiento"),
    ("p2", "Parcela demo · Pira (Huaraz)", -9.58, -77.71, "trigo", "encanado_espigado"),
    ("p3", "Parcela demo · Huari", -9.35, -77.17, "cebada", "emergencia"),
    ("p4", "Parcela demo · Recuay", -9.72, -77.45, "trigo", "llenado_madurez"),
    ("p5", "Parcela demo · Shilla (Carhuaz)", -9.23, -77.62, "cebada", "macollamiento"),
]


def a_lista(a, nd=1):
    return np.round(np.asarray(a, dtype=float), nd).tolist()


def horas_lima(horas_utc):
    return (np.array([int(h[-2:]) for h in horas_utc]) - 5) % 24


def dias_lima(horas_utc):
    """(lista de días [{fecha, inicio, fin}], índice de día por hora) según la fecha en hora de Lima."""
    t = np.array([np.datetime64(f"{h[:4]}-{h[4:6]}-{h[6:8]}T{h[8:10]}") for h in horas_utc]) - np.timedelta64(5, "h")
    fechas = [str(x)[:10] for x in t]
    unicas = list(dict.fromkeys(fechas))
    idx = np.array([unicas.index(f) for f in fechas])
    dias = [{"fecha": f, "inicio": int(np.argmax(idx == k)), "fin": int(len(idx) - 1 - np.argmax(idx[::-1] == k))}
            for k, f in enumerate(unicas)]
    return dias, idx


# ---------- GFS ----------

def obtener_gfs():
    """(X, times, fuente, desde). X (N,17,13,4) incluye horas pasadas de contexto para el modelo;
    desde = índice de la hora actual. fuente 'open-meteo', 'cache' o 'cache_vieja'."""
    SALIDAS.mkdir(exist_ok=True)
    pasado = modelo.CONTEXTO_PASADO_H if modelo.usa_modelo_real() else 0
    try:
        X, t = get_gfs_forecast(forecast_hours=HORAS_PRONOSTICO, past_hours=pasado,
                                cache_path=str(CACHE_GFS), cache_max_age_h=CACHE_HORAS)
        fuente = "open-meteo"
    except Exception as e:  # sin internet o límite de la API: última caché disponible
        if not CACHE_GFS.exists():
            raise RuntimeError(f"No se pudo descargar el GFS y no hay caché: {e}") from e
        d = np.load(CACHE_GFS)
        X, t = d["X"], d["times"]
        fuente = "cache"
    ahora = datetime.now(timezone.utc).strftime("%Y%m%d%H")
    desde = int(np.searchsorted(t, ahora))
    if len(t) - desde < HORIZONTES[0]:   # caché muy vieja: se usa entera antes que nada
        desde = 0
        if fuente == "cache" and len(t) and t[0] < ahora:
            fuente = "cache_vieja"           # la interfaz avisa que incluye horas que ya pasaron
    return X, t, fuente, desde


# ---------- armado del JSON (compartido con generar_ejemplo.py) ----------

def celda_mas_cercana(lat, lon, g=None):
    g = g or cargar_grilla()
    return int(np.argmin(np.abs(g["lats"] - lat))), int(np.argmin(np.abs(g["lons"] - lon)))


def datos_celda(i, j, fino, grueso, hl, perfil, horizontes, dia_idx):
    """Lo que la interfaz necesita de una celda: niveles por horizonte y por día, ventana, franjas calmas y series."""
    rh, t, u, v = (c[:, i, j] for c in fino)
    rhg, tg = grueso[0][:, i, j], grueso[1][:, i, j]
    por_h = {}
    for h in horizontes:
        n3, rc = evaluar(rh, t, perfil, h)
        ng, _ = evaluar(rhg, tg, perfil, h)
        vent = ventana_critica(rh, t, perfil, h)
        por_h[str(h)] = {"nivel_3km": int(n3), "nivel_gfs": int(ng), "revisar_campo": bool(rc),
                         "ventana": None if vent is None else {"inicio": vent[0], "fin": vent[1], "horas": vent[2]}}
    n_dias = int(dia_idx.max()) + 1
    nd3, rd3, hd3 = evaluar_por_dia(rh, t, perfil, dia_idx, n_dias)
    ndg, _, _ = evaluar_por_dia(rhg, tg, perfil, dia_idx, n_dias)
    por_dia = [{"nivel_3km": int(nd3[k]), "nivel_gfs": int(ndg[k]), "revisar_campo": bool(rd3[k]), "horas": int(hd3[k])}
               for k in range(n_dias)]
    g = cargar_grilla()
    return {"lat": round(float(g["lats"][i]), 4), "lon": round(float(g["lons"][j]), 4),
            "altitud": int(round(g["dem"][i, j])), "celda": [i, j], "por_horizonte": por_h, "por_dia": por_dia,
            "franjas_calmas": franjas_calmas(u, v, hl, perfil),
            "serie": {"rh": a_lista(rh), "t_c": a_lista(t), "u_ms": a_lista(u), "v_ms": a_lista(v)},
            "serie_gfs": {"rh": a_lista(rhg), "t_c": a_lista(tg)}}


def armar(horas, fino, grueso, *, emision_utc, fuente, modelo_info, ejemplo=False, perfil_nombre=PERFIL):
    """fino y grueso: tuplas (rh %, t °C, u, v) de forma (N, 70, 35), fila 0 = sur.

    fino = salida del modelo a 3 km; grueso = GFS interpolado a la misma grilla (para comparar con la misma regla).
    """
    g = cargar_grilla()
    perfil = cargar_perfiles()[perfil_nombre]
    horizontes = [h for h in HORIZONTES if h <= len(horas)] or [len(horas)]
    zlo, zhi = perfil["zona_m"]
    zona = (g["dem"] >= zlo) & (g["dem"] <= zhi)
    hl = horas_lima(horas)
    dias, dia_idx = dias_lima(horas)

    celdas = {"nivel_3km": {}, "nivel_gfs": {}, "dia_3km": [], "dia_gfs": []}
    for clave, campos in (("dia_3km", fino), ("dia_gfs", grueso)):
        nivel, _, _ = evaluar_por_dia(campos[0], campos[1], perfil, dia_idx, len(dias))
        celdas[clave] = [np.where(zona, n, -1).tolist() for n in nivel]
    for h in horizontes:
        for clave, campos in (("nivel_3km", fino), ("nivel_gfs", grueso)):
            nivel, _ = evaluar(campos[0], campos[1], perfil, h)
            celdas[clave][str(h)] = np.where(zona, nivel, -1).tolist()

    ii, jj = np.nonzero(zona)
    parcelas = []
    for pid, nombre, la, lo, cultivo, etapa in PARCELAS_DEMO:   # la celda dentro de la zona más cercana
        k = int(np.argmin((g["lats"][ii] - la) ** 2 + (g["lons"][jj] - lo) ** 2))
        parcelas.append({"id": pid, "nombre": nombre, "cultivo": cultivo, "etapa": etapa,
                         **datos_celda(int(ii[k]), int(jj[k]), fino, grueso, hl, perfil, horizontes, dia_idx)})

    return {
        "ejemplo": ejemplo, "emision_utc": emision_utc, "fuente": fuente, "perfil": perfil_nombre,
        "modelo": modelo_info, "horas_utc": list(horas), "horizontes": horizontes, "dias": dias,
        "grilla": {"lats": a_lista(g["lats"], 4), "lons": a_lista(g["lons"], 4),
                   "dem": np.round(g["dem"]).astype(int).tolist()},
        "perfil_cfg": {"rh_min": perfil["rh_min"], "t_rango_c": perfil["t_rango_c"], "rmse_rh": RMSE_RH,
                       "viento_foco": perfil["viento_foco"], "descenso_brusco": perfil.get("descenso_brusco")},
        "celdas": celdas, "parcelas": parcelas,
    }


# ---------- pronóstico real ----------

def campos(Y):
    """(N,70,35,4) con T en K -> tupla (rh, t °C, u, v)."""
    return (np.clip(Y[..., 0], 0, 100), Y[..., 1] - 273.15, Y[..., 2], Y[..., 3])


def calcular():
    """Devuelve (respuesta_json, estado_interno) con el pronóstico actual."""
    X, horas, fuente, desde = obtener_gfs()
    fino = campos(modelo.predecir(X, horas, desde=desde))
    grueso = campos(modelo.interpolar_gfs(X[desde:]))
    horas = [str(h) for h in horas[desde:]]
    respuesta = armar(horas, fino, grueso, emision_utc=horas[0], fuente=fuente, modelo_info=modelo.info())
    respuesta["generado_utc"] = datetime.now(timezone.utc).strftime("%Y%m%d%H%M")
    interno = {"fino": fino, "grueso": grueso, "hl": horas_lima(horas), "dia_idx": dias_lima(horas)[1],
               "perfil": cargar_perfiles()[PERFIL], "horizontes": respuesta["horizontes"]}
    return respuesta, interno


if __name__ == "__main__":
    r, _ = calcular()
    print("fuente:", r["fuente"], "| desde", r["horas_utc"][0], "hasta", r["horas_utc"][-1], "UTC |",
          len(r["horas_utc"]), "h | modelo provisional:", r["modelo"]["provisional"])
    for h in r["horizontes"]:
        a = np.array(r["celdas"]["nivel_3km"][str(h)]); b = np.array(r["celdas"]["nivel_gfs"][str(h)])
        z = a >= 0
        print(f"  {h:>3} h: celdas en alerta 3 km {np.mean(a[z] > 0):.1%} · GFS {np.mean(b[z] > 0):.1%}")
    for p in r["parcelas"]:
        print(" ", p["nombre"], p["altitud"], "m",
              {h: (v["nivel_3km"], v["nivel_gfs"], v["revisar_campo"]) for h, v in p["por_horizonte"].items()})
