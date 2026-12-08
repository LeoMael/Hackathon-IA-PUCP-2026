"""Servidor del producto: API + interfaz web en un solo proceso.

    python app/servidor.py                       # http://localhost:8000
    uvicorn app.servidor:app --port 8000         # equivalente, desde la raíz del repo
    PORT=7860 python app/servidor.py             # Hugging Face Spaces

API:
    GET  /api/pronostico          pronóstico completo (formato en app/README.md)
    GET  /api/celda?lat=&lon=     niveles y series de la celda de 3 km más cercana (parcelas nuevas)
    POST /api/registro            guarda una verificación de campo en app/salidas/registros.csv
    GET  /api/estado              salud del servicio
"""
import csv
import json
import os
import sys
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path

APP = Path(__file__).resolve().parent
sys.path.insert(0, str(APP))  # los módulos de app/ se importan por nombre

from fastapi import Body, FastAPI, HTTPException, Query  # noqa: E402
from fastapi.responses import JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402

import pronostico  # noqa: E402
from grilla import cargar_grilla  # noqa: E402

REFRESCO_S = pronostico.CACHE_HORAS * 3600
REGISTROS = pronostico.SALIDAS / "registros.csv"

_lock = threading.Lock()
_estado = {"respuesta": None, "interno": None, "calculado": 0.0, "error": None}


def _actual():
    """Pronóstico en memoria; se recalcula si pasó REFRESCO_S (y la caché GFS evita descargas repetidas)."""
    with _lock:
        if _estado["respuesta"] is None or time.time() - _estado["calculado"] > REFRESCO_S:
            try:
                _estado["respuesta"], _estado["interno"] = pronostico.calcular()
                _estado["calculado"], _estado["error"] = time.time(), None
            except Exception as e:  # se sigue sirviendo el último pronóstico si lo hay
                _estado["error"] = str(e)
                if _estado["respuesta"] is None:
                    raise HTTPException(503, f"Pronóstico no disponible: {e}")
        return _estado["respuesta"], _estado["interno"]


def _precalentar():
    try:
        _actual()
    except HTTPException:
        pass  # se reintenta en la primera petición


@asynccontextmanager
async def ciclo_de_vida(_app):
    threading.Thread(target=_precalentar, daemon=True).start()  # descarga el GFS sin bloquear el arranque
    yield


app = FastAPI(title="Roya 3K", docs_url="/api/docs", openapi_url="/api/openapi.json", lifespan=ciclo_de_vida)


@app.get("/api/pronostico")
def api_pronostico():
    respuesta, _ = _actual()
    return JSONResponse(respuesta, headers={"Cache-Control": "no-store"})


@app.get("/api/celda")
def api_celda(lat: float = Query(...), lon: float = Query(...)):
    g = cargar_grilla()
    margen = 0.03
    if not (g["lats"].min() - margen <= lat <= g["lats"].max() + margen
            and g["lons"].min() - margen <= lon <= g["lons"].max() + margen):
        raise HTTPException(404, "Fuera de la grilla de 3 km")
    _, s = _actual()
    i, j = pronostico.celda_mas_cercana(lat, lon, g)
    d = pronostico.datos_celda(i, j, s["fino"], s["grueso"], s["hl"], s["perfil"], s["horizontes"])
    zlo, zhi = s["perfil"]["zona_m"]
    d["fuera_de_zona"] = not (zlo <= d["altitud"] <= zhi)
    d.pop("lat"), d.pop("lon")  # se conserva el punto que marcó el usuario
    return d


@app.post("/api/registro")
def api_registro(registro: dict = Body(...)):
    pronostico.SALIDAS.mkdir(exist_ok=True)
    nuevo = not REGISTROS.exists()
    with open(REGISTROS, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(["recibido_utc", "registro_json"])
        w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    json.dumps(registro, ensure_ascii=False)[:2000]])
    return {"ok": True}


@app.get("/api/estado")
def api_estado():
    r = _estado["respuesta"]
    return {"listo": r is not None, "error": _estado["error"],
            "fuente": r and r["fuente"], "emision_utc": r and r["emision_utc"],
            "modelo_provisional": r and r["modelo"]["provisional"]}


app.mount("/", StaticFiles(directory=APP / "web", html=True), name="web")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8000)))
