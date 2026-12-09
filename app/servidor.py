"""Servidor del producto: API + interfaz web en un solo proceso.

    python app/servidor.py                       # http://localhost:8000
    uvicorn app.servidor:app --port 8000         # equivalente, desde la raíz del repo
    HOST=0.0.0.0 PORT=7860 python app/servidor.py  # Hugging Face Spaces

API:
    GET    /api/pronostico            pronóstico completo (formato en app/README.md)
    GET    /api/celda?lat=&lon=       niveles y series de la celda de 3 km más cercana
    GET    /api/compartido            parcelas, etapas, verificaciones y reportes de roya del equipo
    POST   /api/parcelas              crea una parcela {nombre, lat, lon, cultivo, etapa}
    DELETE /api/parcelas/{id}         quita una parcela creada por el equipo
    PUT    /api/etapas/{id}           cambia la etapa de cualquier parcela {etapa}
    PUT    /api/obs/{id}              guarda la verificación de campo de una parcela {lluvia, hoja, accion}
    POST   /api/reportes              reporte de roya vista {lat, lon, tipo: rayas|polvillo, nota?, parcela?}
    DELETE /api/reportes/{id}         quita un reporte (error o ya controlado)
    GET    /api/contexto              avisos regionales vigentes de SENAMHI (fuente externa, app/avisos_senamhi.yaml)
    GET    /api/estado                salud del servicio

Lo compartido se guarda en app/salidas/compartido.json (sin cuentas: pensado para un equipo técnico
o una cooperativa). Cada verificación también se agrega a app/salidas/registros.csv.
"""
import csv
import json
import os
import sys
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta, timezone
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
COMPARTIDO = pronostico.SALIDAS / "compartido.json"
DIAS_REPORTE = 21                       # un reporte de roya deja de contar como foco a las 3 semanas
ETAPAS = {"emergencia", "macollamiento", "encanado_espigado", "llenado_madurez"}
CULTIVOS = {"trigo", "cebada"}
TIPOS_REPORTE = {"rayas", "polvillo"}
AVISOS = APP / "avisos_senamhi.yaml"
LIMA = timezone(timedelta(hours=-5))

_lock = threading.Lock()
_lock_datos = threading.Lock()
_estado = {"respuesta": None, "interno": None, "calculado": 0.0, "error": None, "refrescando": False}


# ---------- pronóstico en memoria ----------

def _recalcular():
    """Descarga el GFS y recalcula (puede tardar minutos si Open-Meteo limita las llamadas)."""
    with _lock:
        try:
            respuesta, interno = pronostico.calcular()
            _estado["respuesta"], _estado["interno"] = respuesta, interno
            _estado["calculado"], _estado["error"] = time.time(), None
        except Exception as e:  # se sigue sirviendo el último pronóstico si lo hay
            _estado["error"] = str(e)
        finally:
            _estado["refrescando"] = False


def _actual():
    """Pronóstico en memoria. Solo la primera carga espera la descarga; después, cuando pasa REFRESCO_S,
    se recalcula en segundo plano y mientras tanto se sigue sirviendo el pronóstico anterior."""
    if _estado["respuesta"] is None:   # aún no hay pronóstico: lo prepara el hilo de _precalentar
        raise HTTPException(503, f"Preparando el pronóstico de hoy. {_estado['error'] or ''}".strip())
    elif time.time() - _estado["calculado"] > REFRESCO_S and not _estado["refrescando"]:
        _estado["refrescando"] = True
        threading.Thread(target=_recalcular, daemon=True).start()
    return _estado["respuesta"], _estado["interno"]


REINTENTO_S = 300   # si Open-Meteo falla o limita las llamadas, se reintenta cada 5 min


def _precalentar():
    """Primera descarga en segundo plano; reintenta hasta lograrla sin bloquear ninguna petición."""
    while _estado["respuesta"] is None:
        _recalcular()
        if _estado["respuesta"] is None:
            print(f"Pronóstico no disponible ({_estado['error']}); reintento en {REINTENTO_S} s.", flush=True)
            time.sleep(REINTENTO_S)


@asynccontextmanager
async def ciclo_de_vida(_app):
    threading.Thread(target=_precalentar, daemon=True).start()  # descarga el GFS sin bloquear el arranque
    yield


app = FastAPI(title="Roya 3K", docs_url="/api/docs", openapi_url="/api/openapi.json", lifespan=ciclo_de_vida)


def _dentro(lat, lon, g, margen=0.03):
    return (g["lats"].min() - margen <= lat <= g["lats"].max() + margen
            and g["lons"].min() - margen <= lon <= g["lons"].max() + margen)


def _celda(lat, lon, interno):
    g = cargar_grilla()
    i, j = pronostico.celda_mas_cercana(lat, lon, g)
    s = interno
    d = pronostico.datos_celda(i, j, s["fino"], s["grueso"], s["hl"], s["perfil"], s["horizontes"], s["dia_idx"])
    zlo, zhi = s["perfil"]["zona_m"]
    d["fuera_de_zona"] = not (zlo <= d["altitud"] <= zhi)
    return d


# ---------- datos compartidos ----------

def _leer():
    if COMPARTIDO.exists():
        try:
            return json.loads(COMPARTIDO.read_text(encoding="utf-8"))
        except json.JSONDecodeError:   # no se pisa: se guarda aparte para recuperarlo a mano
            respaldo = COMPARTIDO.with_name(f"compartido-danado-{int(time.time())}.json")
            COMPARTIDO.replace(respaldo)
            print(f"[aviso] {COMPARTIDO.name} estaba dañado; se movió a {respaldo.name}", flush=True)
    return {"parcelas": [], "reportes": [], "etapas": {}, "obs": {}}


def _escribir(d):
    pronostico.SALIDAS.mkdir(exist_ok=True)
    tmp = COMPARTIDO.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(COMPARTIDO)


def _texto(v, n=80):
    return str(v or "").strip()[:n]


def _coordenadas(cuerpo):
    try:
        lat, lon = float(cuerpo["lat"]), float(cuerpo["lon"])
    except (KeyError, TypeError, ValueError):
        raise HTTPException(422, "lat y lon son obligatorios")
    if not _dentro(lat, lon, cargar_grilla()):
        raise HTTPException(422, "Fuera de la grilla de 3 km")
    return round(lat, 5), round(lon, 5)


def _registrar_csv(registro):
    pronostico.SALIDAS.mkdir(exist_ok=True)
    nuevo = not REGISTROS.exists()
    with open(REGISTROS, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nuevo:
            w.writerow(["recibido_utc", "registro_json"])
        w.writerow([datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    json.dumps(registro, ensure_ascii=False)[:2000]])


# ---------- API: pronóstico ----------

@app.get("/api/pronostico")
def api_pronostico():
    respuesta, _ = _actual()
    return JSONResponse(respuesta, headers={"Cache-Control": "no-store"})


@app.get("/api/celda")
def api_celda(lat: float = Query(...), lon: float = Query(...)):
    if not _dentro(lat, lon, cargar_grilla()):
        raise HTTPException(404, "Fuera de la grilla de 3 km")
    _, s = _actual()
    d = _celda(lat, lon, s)
    d.pop("lat"), d.pop("lon")  # se conserva el punto que marcó el usuario
    return d


# ---------- API: lo compartido por el equipo ----------

@app.get("/api/compartido")
def api_compartido():
    _, s = _actual()
    with _lock_datos:
        d = _leer()
    limite = (datetime.now(timezone.utc) - timedelta(days=DIAS_REPORTE)).isoformat()
    parcelas = []
    for p in d["parcelas"]:
        c = _celda(p["lat"], p["lon"], s)
        c.pop("lat"), c.pop("lon")
        parcelas.append({**p, **c})
    reportes = []
    for r in d["reportes"]:
        if r["fecha_utc"] < limite:
            continue
        c = _celda(r["lat"], r["lon"], s)
        reportes.append({**r, "celda": c["celda"], "serie": {"u_ms": c["serie"]["u_ms"], "v_ms": c["serie"]["v_ms"]}})
    # emision_utc permite a la interfaz notar que el pronóstico cambió y volver a pedirlo
    return JSONResponse({"emision_utc": _estado["respuesta"]["emision_utc"], "parcelas": parcelas, "reportes": reportes,
                         "etapas": d["etapas"], "obs": d["obs"]},
                        headers={"Cache-Control": "no-store"})


@app.post("/api/parcelas")
def api_crear_parcela(cuerpo: dict = Body(...)):
    lat, lon = _coordenadas(cuerpo)
    cultivo, etapa = cuerpo.get("cultivo"), cuerpo.get("etapa")
    if cultivo not in CULTIVOS or etapa not in ETAPAS:
        raise HTTPException(422, "cultivo o etapa no válidos")
    p = {"id": "u" + uuid.uuid4().hex[:10], "nombre": _texto(cuerpo.get("nombre"), 60) or "Parcela nueva",
         "lat": lat, "lon": lon, "cultivo": cultivo, "etapa": etapa,
         "creada_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with _lock_datos:
        d = _leer()
        d["parcelas"].append(p)
        _escribir(d)
    return p


@app.delete("/api/parcelas/{pid}")
def api_borrar_parcela(pid: str):
    with _lock_datos:
        d = _leer()
        antes = len(d["parcelas"])
        d["parcelas"] = [p for p in d["parcelas"] if p["id"] != pid]
        if len(d["parcelas"]) == antes:
            raise HTTPException(404, "No existe esa parcela")
        d["etapas"].pop(pid, None), d["obs"].pop(pid, None)
        d["reportes"] = [r for r in d["reportes"] if r.get("parcela") != pid]  # sin focos huérfanos
        _escribir(d)
    return {"ok": True}


@app.put("/api/etapas/{pid}")
def api_etapa(pid: str, cuerpo: dict = Body(...)):
    if cuerpo.get("etapa") not in ETAPAS:
        raise HTTPException(422, "etapa no válida")
    with _lock_datos:
        d = _leer()
        d["etapas"][_texto(pid, 40)] = cuerpo["etapa"]
        _escribir(d)
    return {"ok": True}


@app.put("/api/obs/{pid}")
def api_obs(pid: str, cuerpo: dict = Body(...)):
    permitidos = {"lluvia": {"si", "no"}, "hoja": {"nada", "rayas", "polvillo"}, "accion": {"esperar", "aplicar", "visita"}}
    obs = {k: v for k, v in cuerpo.items() if k in permitidos and v in permitidos[k]}
    resp = _estado["respuesta"]
    with _lock_datos:
        d = _leer()
        d["obs"][_texto(pid, 40)] = obs
        _escribir(d)
        _registrar_csv({"parcela": pid, "emision_utc": resp and resp["emision_utc"], **obs})
    return {"ok": True}


@app.post("/api/reportes")
def api_crear_reporte(cuerpo: dict = Body(...)):
    lat, lon = _coordenadas(cuerpo)
    if cuerpo.get("tipo") not in TIPOS_REPORTE:
        raise HTTPException(422, "tipo debe ser rayas o polvillo")
    r = {"id": "r" + uuid.uuid4().hex[:10], "lat": lat, "lon": lon, "tipo": cuerpo["tipo"],
         "nota": _texto(cuerpo.get("nota"), 140), "parcela": _texto(cuerpo.get("parcela"), 40) or None,
         "fecha_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    with _lock_datos:
        d = _leer()
        if r["parcela"]:  # un reporte vigente por parcela: el nuevo reemplaza al anterior
            d["reportes"] = [x for x in d["reportes"] if x.get("parcela") != r["parcela"]]
        d["reportes"].append(r)
        _escribir(d)
        _registrar_csv({"reporte": r["id"], **r})
    return r


@app.delete("/api/reportes/{rid}")
def api_borrar_reporte(rid: str):
    with _lock_datos:
        d = _leer()
        d["reportes"] = [x for x in d["reportes"] if x["id"] != rid]
        _escribir(d)
    return {"ok": True}


def _fecha_lima(v, hora_por_defecto):
    """'2026-12-09' o '2026-12-09T06:00' (hora de Lima) -> datetime con zona."""
    v = str(v)
    return datetime.fromisoformat(v if ("T" in v or ":" in v) else f"{v}T{hora_por_defecto}").replace(tzinfo=LIMA)


@app.get("/api/contexto")
def api_contexto():
    """Capa 2 · contexto macro externo: avisos regionales de SENAMHI cargados a mano en avisos_senamhi.yaml.
    No entran al modelo ni al riesgo; la interfaz los muestra aparte, como fuente externa."""
    ahora = datetime.now(timezone.utc)
    vigentes = []
    try:
        import yaml
        avisos = (yaml.safe_load(AVISOS.read_text(encoding="utf-8")) or []) if AVISOS.exists() else []
    except Exception:
        avisos = []
    for a in avisos if isinstance(avisos, list) else []:
        try:
            desde, hasta = _fecha_lima(a["desde"], "00:00"), _fecha_lima(a["hasta"], "23:59")
        except (KeyError, ValueError):
            continue
        if desde <= ahora <= hasta:
            vigentes.append({"titulo": _texto(a.get("titulo"), 140), "nivel": _texto(a.get("nivel"), 20),
                             "detalle": _texto(a.get("detalle"), 300), "url": _texto(a.get("url"), 300),
                             "hasta": hasta.isoformat()})
    return JSONResponse({"fuente": "SENAMHI", "avisos": vigentes}, headers={"Cache-Control": "no-store"})


@app.get("/api/estado")
def api_estado():
    r = _estado["respuesta"]
    return {"listo": r is not None, "error": _estado["error"],
            "fuente": r and r["fuente"], "emision_utc": r and r["emision_utc"],
            "modelo_provisional": r and r["modelo"]["provisional"]}


class Web(StaticFiles):
    """Archivos de la interfaz: el navegador puede guardarlos, pero debe preguntar si cambiaron antes de usarlos
    (así, tras una actualización, nunca muestra una página vieja; si no cambiaron, responde 304 sin reenviarlos)."""

    async def get_response(self, path, scope):
        r = await super().get_response(path, scope)
        r.headers["Cache-Control"] = "no-cache"
        return r


app.mount("/", Web(directory=APP / "web", html=True), name="web")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.environ.get("HOST", "127.0.0.1"), port=int(os.environ.get("PORT", 8000)))
