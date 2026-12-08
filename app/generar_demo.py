"""Genera web/datos_demo.js: un CASO HISTÓRICO REAL para la demostración y el video.

Toma 5 días de la data oficial (data/train.npz) y arma el mismo JSON que /api/pronostico:
  - capa de 27 km: el GFS de esos días, interpolado igual que en el producto;
  - capa de 3 km: por defecto, la referencia WRF de la data oficial (lo que el modelo aprende a
    reproducir). Con --modelo, la salida de modelo.predecir() sobre ese mismo GFS (usar cuando estén
    los pesos finales: así el caso muestra el modelo, no la referencia).

Se eligió el 14 de marzo de 2024 porque reúne lo que el producto quiere mostrar: parcelas donde el GFS
y los 3 km no coinciden, y viento de Shilla hacia Cascapara (para el reporte de roya → aviso viento abajo).

    python app/generar_demo.py            # referencia WRF
    python app/generar_demo.py --modelo   # modelo conectado
"""
import json
import sys
from pathlib import Path

import numpy as np

import modelo
from pronostico import armar, campos

APP = Path(__file__).resolve().parent
INICIO_UTC = "2024031409"     # 04:00 de Lima del jueves 14 de marzo de 2024
N = 120


def main(usar_modelo=False):
    d = np.load(APP.parent / "data" / "train.npz")
    t = list(d["times"])
    s0 = t.index(INICIO_UTC)
    horas = [str(h) for h in t[s0:s0 + N]]
    X = d["X"][s0:s0 + N]
    fino = campos(modelo.predecir(X, np.array(horas)) if usar_modelo else d["Y"][s0:s0 + N])
    grueso = campos(modelo.interpolar_gfs(X))
    info = modelo.info() if usar_modelo else {
        "provisional": False, "archivo": None, "sha256": None, "referencia_wrf": True,
        "descripcion": "Caso histórico: la capa de 3 km es la referencia WRF de la data oficial "
                       "(lo que el modelo aprende a reproducir), no la salida del modelo."}
    datos = armar(horas, fino, grueso, emision_utc=horas[0], fuente="historico", modelo_info=info)
    datos["caso"] = {
        "titulo": "Caso real · 14 al 18 de marzo de 2024",
        "capa_3km": "salida del modelo" if usar_modelo else "referencia WRF de la data oficial",
    }
    destino = APP / "web" / "datos_demo.js"
    destino.write_text("// Generado por app/generar_demo.py: caso histórico real (data oficial, mar 2024).\n"
                       "window.DATOS_DEMO = " + json.dumps(datos, ensure_ascii=False, separators=(",", ":")) + ";\n",
                       encoding="utf-8")
    for p in datos["parcelas"]:
        print(p["nombre"], {h: (v["nivel_3km"], v["nivel_gfs"]) for h, v in p["por_horizonte"].items()},
              "días 3 km:", [x["nivel_3km"] for x in p["por_dia"]])
    print("escrito", destino, destino.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main("--modelo" in sys.argv)
