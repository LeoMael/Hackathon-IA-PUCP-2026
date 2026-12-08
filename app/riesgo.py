"""Motor de riesgo climático: de mapas horarios (RH, T, U, V) a niveles de riesgo por celda.

Se usa igual para la salida del modelo a 3 km y para el GFS interpolado: así la comparación
3 km vs 27 km es justa (misma regla, distinta entrada).

Convenciones: el eje 0 es el tiempo (horas consecutivas). RH en %, T en °C, U y V en m/s.
Niveles: 0 = sin alerta, 1 = bajo, 2 = medio, 3 = alto.
"""
from pathlib import Path

import numpy as np
import yaml

RMSE_RH = 8.5          # error de RH del modelo en validación (%)
NOMBRES_NIVEL = ["sin_alerta", "bajo", "medio", "alto"]
PERFILES_PATH = Path(__file__).with_name("perfiles.yaml")


def cargar_perfiles(path=PERFILES_PATH):
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def horas_favorables(rh, t_c, perfil, margen_rh=0.0):
    """True en las horas que cumplen RH >= rh_min - margen y T dentro del rango."""
    t_lo, t_hi = perfil["t_rango_c"]
    return (rh >= perfil["rh_min"] - margen_rh) & (t_c >= t_lo) & (t_c <= t_hi)


def racha_maxima(mask):
    """Longitud de la racha más larga de True a lo largo del eje 0 (sirve para series y grillas)."""
    actual = np.zeros(mask.shape[1:], dtype=np.int32)
    mejor = np.zeros_like(actual)
    for m in mask:
        actual = np.where(m, actual + 1, 0)
        np.maximum(mejor, actual, out=mejor)
    return mejor


def nivel_desde_horas(horas, perfil):
    n = perfil["niveles_horas"]
    horas = np.asarray(horas)
    return ((horas >= n["bajo"]).astype(np.int8) + (horas >= n["medio"]) + (horas >= n["alto"])).astype(np.int8)


def evaluar(rh, t_c, perfil, horizonte_h):
    """Nivel por celda en las primeras `horizonte_h` horas.

    Devuelve (nivel, revisar_campo). `revisar_campo` es True donde contar las horas dudosas
    (RH entre rh_min - RMSE y rh_min) subiría el nivel: ahí se muestra el nivel más bajo
    con la etiqueta "revisar campo", nunca una orden de sí/no.
    """
    rh, t_c = rh[:horizonte_h], t_c[:horizonte_h]
    nivel = nivel_desde_horas(racha_maxima(horas_favorables(rh, t_c, perfil)), perfil)
    nivel_dudoso = nivel_desde_horas(racha_maxima(horas_favorables(rh, t_c, perfil, RMSE_RH)), perfil)
    return nivel, nivel_dudoso > nivel


def ventana_critica(rh, t_c, perfil, horizonte_h):
    """Para una serie 1D: (inicio, fin, horas) de la racha favorable más larga, o None."""
    mask = horas_favorables(rh[:horizonte_h], t_c[:horizonte_h], perfil)
    mejor, inicio_mejor, actual = 0, None, 0
    for i, m in enumerate(mask):
        actual = actual + 1 if m else 0
        if actual > mejor:
            mejor, inicio_mejor = actual, i - actual + 1
    if mejor == 0:
        return None
    return inicio_mejor, inicio_mejor + mejor - 1, mejor


def franjas_calmas(u, v, horas_lima, perfil):
    """Franjas diurnas de viento bajo (índices de inicio y fin), útiles si se decide aplicar."""
    cfg = perfil["viento_calmo"]
    h0, h1 = cfg["horas_lima"]
    calma = (np.hypot(u, v) <= cfg["velocidad_max_ms"]) & (horas_lima >= h0) & (horas_lima <= h1)
    franjas, inicio = [], None
    for i, c in enumerate(list(calma) + [False]):
        if c and inicio is None:
            inicio = i
        elif not c and inicio is not None:
            if i - inicio >= cfg["duracion_min_h"]:
                franjas.append((inicio, i - 1))
            inicio = None
    return franjas


def rachas_por_dia(mask, dia_idx, n_dias):
    """Racha favorable más larga de cada día, atribuida al día en que EMPIEZA (una noche húmeda
    de 21:00 a 06:00 cuenta entera para la tarde en que comienza, no se parte a medianoche).

    mask: (N, ...) bool; dia_idx: (N,) índice de día de cada hora. Devuelve (n_dias, ...) en horas.
    """
    forma = mask.shape[1:]
    m2 = mask.reshape(len(mask), -1)
    salida = np.zeros((n_dias, m2.shape[1]), dtype=np.int32)
    actual = np.zeros(m2.shape[1], dtype=np.int32)
    inicio = np.zeros(m2.shape[1], dtype=np.int64)
    columnas = np.arange(m2.shape[1])
    for t in range(len(m2) + 1):
        m = m2[t] if t < len(m2) else np.zeros(m2.shape[1], dtype=bool)
        termina = ~m & (actual > 0)
        if termina.any():
            np.maximum.at(salida, (dia_idx[inicio[termina]], columnas[termina]), actual[termina])
        inicio = np.where(m & (actual == 0), t, inicio)
        actual = np.where(m, actual + 1, 0)
    return salida.reshape((n_dias, *forma))


def evaluar_por_dia(rh, t_c, perfil, dia_idx, n_dias):
    """(nivel, revisar_campo, horas) por día; misma regla y misma zona dudosa que `evaluar`."""
    horas = rachas_por_dia(horas_favorables(rh, t_c, perfil), dia_idx, n_dias)
    horas_d = rachas_por_dia(horas_favorables(rh, t_c, perfil, RMSE_RH), dia_idx, n_dias)
    nivel = nivel_desde_horas(horas, perfil)
    return nivel, nivel_desde_horas(horas_d, perfil) > nivel, horas
