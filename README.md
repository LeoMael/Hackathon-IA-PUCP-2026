# Roya 3K · Equipo AlpaCoin

**Roya 3K** avisa a técnicos agrarios y productores de la sierra de Áncash **cuándo el clima favorece la roya amarilla en el trigo y la cebada**, chacra por chacra, con un pronóstico a **3 km** en vez de los ~27 km del pronóstico global. Con eso deciden qué parcela revisar primero, si conviene aplicar un preventivo y en qué horas hay menos viento para hacerlo, y mandan el aviso al productor por WhatsApp.

El núcleo es nuestro modelo de **downscaling climático GFS ~27 km → WRF 3 km** para la Cordillera Blanca (humedad relativa, temperatura y viento), entrenado para la competencia [hackathon-ia-pucp-2026](https://www.kaggle.com/competitions/hackathon-ia-pucp-2026) (DSC PUCP × Grupo IA-PUCP).

| | |
|---|---|
| **App en línea** | https://roya-3k.onrender.com |
| **Video pitch** | https://youtu.be/ScL7fLb-j1Y |
| **Reporte del producto** | [`REPORTE_PRODUCTO.md`](REPORTE_PRODUCTO.md) |
| **Mejor modelo** | **E276: 0.52456** en el leaderboard público de Kaggle (envío `59582878`, 7.º puesto al cierre) |

> **Sobre las métricas:** todos los puntajes de este README y de la app son los de **E276**, el mejor modelo del equipo, salvo que se nombre otro modelo.

---

## Equipo · AlpaCoin

- Leo Mael Chacca Charca · [@LeoMael](https://github.com/LeoMael)
- Rendo Alfonte Tarqui · [@ForLess01](https://github.com/ForLess01)
- Miguel Angel Llusca Surco · [@Miguel7293](https://github.com/Miguel7293)
- Yoel Nhelio Canaza Chagua · [@YoelCanaza](https://github.com/YoelCanaza)

---

## 1. Probar el producto

**En línea:** https://roya-3k.onrender.com (el servidor gratuito se duerme sin uso: la primera carga puede tardar ~1 min).

**En local, en 3 pasos** (Python 3.11):

```bash
python -m venv .venv && source .venv/bin/activate   # en Windows: .venv\Scripts\activate
pip install -r app/requirements.txt
python app/servidor.py                              # abrir http://localhost:8000/alerta.html
```

No necesita claves de API ni la carpeta `data/`: descarga el GFS actual de Open-Meteo (gratis, con caché de 3 h) y carga las redes de `models/`. Para ver el caso real de marzo de 2024 sin internet: `http://localhost:8000/alerta.html?caso=demo`.

## 2. Qué hace y para quién

- **Usuario principal:** el técnico agrario o la cooperativa que acompaña a varias comunidades. Usa el tablero web para priorizar visitas y avisos de la semana.
- **Usuario final:** el productor de trigo o cebada, que recibe un aviso corto por WhatsApp y revisa su chacra antes de gastar en una aplicación.
- **Decisión que cambia:** qué parcela revisar primero, si conviene aplicar un preventivo esta semana y en qué franja horaria (con menos viento).

Lo que muestra la app:

1. **Mapa de riesgo a 3 km** de roya amarilla (horas seguidas con humedad ≥ 90 % y 5–15 °C), en 4 niveles, para 48 h, 72 h o 5 días, con la opción **Comparar con el GFS de 27 km** para ver qué alertas cambian.
2. **Parcelas ordenadas por prioridad**, según el riesgo climático y la etapa del cultivo.
3. **Detalle por parcela:** gráficos de humedad, temperatura y viento; aviso de descenso brusco de temperatura; franja con menos viento.
4. **Verificación en campo** de 3 clics (lluvia o neblina, síntomas en la hoja, acción tomada) que ajusta la recomendación.
5. **Aviso por WhatsApp** listo para enviar, en texto plano liviano para zonas con poca señal.
6. **Avisos regionales de SENAMHI** como contexto externo, separados del pronóstico a 3 km.

Indica **clima favorable** para la enfermedad: no la diagnostica. Más detalle en [`app/README.md`](app/README.md).

## 3. El modelo

**E276** es el modelo con mejor puntaje del equipo: **0.52456** en el leaderboard público (envío `59582878`) y `0.519922` en las 439 horas de validación local. Es una mezcla de dos ensambles con calibraciones físicas:

1. **E260** (60 %): expertos de estado regionales y locales sin costuras entre zonas, `midnight_v2` para las 00 UTC, 7 redes U-Net de 3 arquitecturas (ConvNeXt, Dual y Classic) y un especialista de viento.
2. **E270** (40 %): E260 con redes con GroupNorm y rasgos de advección, y boosters fuera de muestra (ConvNeXt y GBDT).
3. **Calibraciones de E276:** pendiente de elevación solar a las 12 UTC, ajuste afín de la temperatura por hora UTC y ajuste de la humedad con Clausius-Clapeyron (conserva la humedad específica al corregir T).

**Lo que corre la app:** las **3 redes U-Net de producción de E276** (`models/cnxt_s32.pt`, `dual_s22.pt`, `classic_s13.pt`), entrenadas con toda la data oficial. Toman el GFS horario de las 72 h previas y las 24 h siguientes y devuelven los campos a 3 km. Los expertos de estado, boosters y calibraciones de la mezcla completa no corren en tiempo real. En el servidor las redes corren con **ONNX** (`onnxruntime`): mismos pesos y mismos resultados que PyTorch (diferencia máxima 0,00003), con ~340 MB de RAM.

```bash
# Reproducir E276 (requiere en outputs/ los artefactos de E260 y E270: expertos de estado, midnight-v2, redes, boosters)
python -m train.predict_e276 --preset e276 --data-dir data --official-test   # validación + CSV, no envía nada
```

Historial de los envíos principales:

| Envío | Qué agrega | Validación local (439 h) | Público |
|---|---|---:|---:|
| E250 | MOS + expertos por escalas | 0.51207 | 0.51513 |
| Y11 | E250 + U-Net | 0.51493 | 0.51764 |
| Y17 | Y11 + ensamble de 21 U-Nets + expertos con zonas | 0.51753 | 0.51997 |
| E260 | expertos sin costuras + 7 redes de 3 arquitecturas | 0.51794 | 0.52304 |
| E274 | 60 % E260 + 40 % E270 + elevación solar + Clausius-Clapeyron | 0.51987 | 0.52450 |
| **E276** | E274 con calibraciones refinadas | **0.51992** | **0.52456** |

## 4. Estructura del repositorio

```text
├── README.md                    ← este archivo
├── REPORTE_PRODUCTO.md          ← reporte del producto para el jurado
├── BITACORA_EXPERIMENTOS.md     ← bitácora técnica completa de experimentos (v5 … E276)
├── requirements.txt             ← dependencias fijadas para entrenamiento y notebook
├── render.yaml                  ← despliegue de la app en Render
├── data/                        ← data oficial de Kaggle (no se sube a GitHub)
├── train/                       ← notebook final (submission_notebook.ipynb) y scripts (E232 … E276)
├── tests/                       ← pruebas unitarias de validación y ensamble (41 tests)
├── models/                      ← redes de producción de E276 que usa la app
│   ├── *.pt                     ← pesos PyTorch (ConvNeXt, Dual, Classic)
│   ├── onnx/                    ← las mismas redes en ONNX (las usa el servidor)
│   ├── inference.py             ← predicción con PyTorch
│   ├── inference_onnx.py        ← predicción sin PyTorch (onnxruntime)
│   └── export_onnx.py           ← .pt → onnx/
└── app/                         ← producto: alerta de roya en trigo y cebada
    ├── gfs_forecast.py          ← descarga del GFS desde Open-Meteo (archivo oficial)
    ├── modelo.py                ← GFS 17×13 → 3 km con las redes de models/
    ├── pronostico.py, riesgo.py ← pronóstico y regla de riesgo de roya
    ├── servidor.py              ← API y página web (FastAPI)
    ├── requirements.txt         ← dependencias de la app
    └── README.md                ← detalle del producto
```

---

## 5. Instalación para entrenar

```bash
python -m venv .venv
source .venv/bin/activate   # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## 6. Descarga de la data oficial (Kaggle)

La data **no se sube a GitHub** (excluida en `.gitignore`). Descárgala en `data/` desde la raíz del repositorio:

```bash
pip install kaggle
kaggle competitions download -c hackathon-ia-pucp-2026
unzip hackathon-ia-pucp-2026.zip -d data/
```

Archivos esperados en `data/`: `train.npz`, `test.npz`, `static.npz` y `sample_submission.csv`.

## 7. Reproducción y validación cronológica (`train/`)

### Notebook final con salidas guardadas

El flujo reproducible de principio a fin (semillas fijas `SEED=42`, rutas relativas, pruebas unitarias, validación de pesos en `models/`, gráficos de diagnóstico y verificación bit a bit del CSV de Kaggle) está consolidado en [`train/submission_notebook.ipynb`](train/submission_notebook.ipynb):

```bash
jupyter notebook train/submission_notebook.ipynb
```

### Protocolo de validación cronológica (439 h)

Toda la progresión de modelos se evaluó con un protocolo sin fuga temporal sobre **4 bloques cronológicos no solapados de 14 días** (`2024050500`, `2024051900`, `2024060200` y `2024061600`; **439 horas** en las 8 horas UTC puntuadas por Kaggle: `00, 03, 06, 09, 12, 15, 18, 21 UTC`). Cada bloque utiliza únicamente datos, pesos de ensamble y calibraciones aprendidos en bloques estrictamente anteriores, usando la métrica oficial de la competencia con sus denominadores fijos de climatología (`[25.360, 2.0652, 2.6776, 2.0876]` para `RH, T, U, V`).

### Comandos de verificación

```bash
# 1. Suite de pruebas unitarias (41 pruebas: proyección al símplex, enmascaramiento y protocolo)
python -m unittest discover -s tests -v

# 2. Reproducir E276 en validación cronológica (439 h) y generar el CSV validado (no sube a Kaggle)
python -m train.predict_e276 --preset e276 --data-dir data --official-test

# 3. Verificar encabezados, 646 800 IDs, finitud y rangos físicos contra sample_submission.csv
python train/check_submission.py outputs/e276-kaggle/submission_e276.csv --sample data/sample_submission.csv
```

El CSV generado por `train/predict_e276.py` reproduce exactamente el envío oficial `59582878` (`0.52456` en el leaderboard público; huella SHA-256 `17c993138674e4f7c007dff3cd6f4aab1210337627b345884d655716b4f4c081`).

### Componentes del pipeline desde cero

En una instalación limpia sin artefactos precalculados en `outputs/`, los componentes de E276 se generan en este orden:

| Etapa | Script | Rol en E276 |
|---|---|---|
| Base MOS + redes v5 | `bash train/fit_e203_test.sh`, `train/predict_e203.py` | Base `E232` y especialista de viento UV |
| Expertos de estado | `train/state_experts.py`, `train/midnight_expert.py` | Expertos regionales/locales sin costuras y experto `00 UTC` (`midnight_v2`) |
| Redes U-Net (3 arquitecturas) | `train/st_unet.py` | Ensamble `NN9` (ConvNeXt, Dual, Classic + GroupNorm/advección/Mixup) y checkpoints `models/*.pt` |
| Boosters fuera de muestra | `train/convnext_booster.py`, `train/gbdt_booster.py` | Boosters residuales en 2 familias para E270 |
| Ensamble y calibración final | `train/predict_e260.py`, `train/predict_e270.py`, `train/predict_e276.py` | Mezcla `60 % E260 + 40 % E270` + elevación solar 12 UTC + Clausius-Clapeyron |

El registro detallado de todos los experimentos, ablaciones, hiperparámetros y decisiones descartadas (`v5 → E203 → E232 → E250 → Y11–Y17 → E260 → E276`) se encuentra en [`BITACORA_EXPERIMENTOS.md`](BITACORA_EXPERIMENTOS.md).

---

## Entregables del equipo

| Entregable | Ubicación / Enlace |
|---|---|
| Aplicación desplegada (con modelos de `models/onnx/`) | https://roya-3k.onrender.com · [`app/`](app/) |
| Video pitch | https://youtu.be/ScL7fLb-j1Y |
| Reporte del producto | [`REPORTE_PRODUCTO.md`](REPORTE_PRODUCTO.md) |
| Notebook final reproducible (con salidas y gráficos) | [`train/submission_notebook.ipynb`](train/submission_notebook.ipynb) |
| Pesos de producción (<100 MB, PyTorch y ONNX) | [`models/`](models/) (`cnxt_s32`, `dual_s22`, `classic_s13`) |
| Dependencias con versiones fijas | [`requirements.txt`](requirements.txt) · [`app/requirements.txt`](app/requirements.txt) |
| Envíos finales en Kaggle | **E276 (`0.52456`, #7, `ref 59582878`)** · **E277c (`0.52453`, `ref 59582985`)** |

---

## Referencia

Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E., & Castromonte, M. (2025). *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* Artificial Intelligence in Geosciences, 6, 100143. https://doi.org/10.1016/j.aiig.2025.100143
