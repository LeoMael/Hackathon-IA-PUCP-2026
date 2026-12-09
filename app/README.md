# app/ · Producto AlpaCoin: alerta de roya en trigo y cebada a 3 km

Guía técnica del producto para el equipo: qué hace, con qué está hecho, cómo se organiza el código y cómo correrlo.

> **Qué hace:** a partir del GFS actual (Open-Meteo), nuestro modelo de downscaling genera mapas horarios de 3 km de humedad, temperatura y viento. La app los convierte en **qué parcelas de trigo y cebada tendrán clima favorable para la roya esta semana**, en qué orden revisarlas, hacia dónde puede moverse la enfermedad con el viento desde un foco reportado, y un aviso de WhatsApp para el productor.

---

## 1. Reglas del reto que condicionan el diseño

| Regla (Bases / Guía) | Consecuencia en el código |
|---|---|
| El núcleo debe ser **el mismo modelo y los mismos pesos** de la submission final de Kaggle | `modelo.py` carga los pesos de `models/`; no hay modelo de relleno en la versión entregada |
| Entrada = **GFS de Open-Meteo** vía `gfs_forecast.py` | No modificar `gfs_forecast.py`; solo se llama desde `pronostico.py` |
| `gfs_forecast.py` **nunca** sirve para entrenar ni para Kaggle | El GFS en vivo solo entra en inferencia |
| Funciona **de punta a punta con el GFS actual**; caché como respaldo | `pronostico.py` guarda la caché; la app funciona sin internet usando el último pronóstico |
| ~221 llamadas por descarga de la grilla (límite gratis: 5 000/h) | Se descarga cada 1–6 h, **nunca por consulta de usuario** |
| Sin claves de API en el código | Variables de entorno; la app funciona completa **sin ninguna clave** |
| README permite instalar y correr en pocos pasos | 2 comandos (sección 6) |
| Horas en UTC en la data | Todo se guarda en UTC y se **muestra en hora de Lima (UTC−5)** |

**¿El producto va solo en `app/`?** El **código del producto** sí va en `app/`. Pero el entregable usa otras tres partes del repo:
- `models/`: los **pesos** que carga la app. Son los mismos de Kaggle y se cargan, no se copian.
- `requirements.txt` en la raíz: las dependencias de la app se agregan ahí, **con versiones fijas**.
- `README.md` de la raíz: debe explicar el producto, cómo instalarlo y correrlo, el enlace al video y los integrantes. Puede enlazar a este archivo para el detalle técnico.

`data/` no se sube a GitHub, así que **la app no debe necesitar `train.npz`**. Si el modelo necesita algo derivado del entrenamiento (climatologías, normalización), eso se guarda como artefacto en `models/`.

---

## 2. Stack

| Pieza | Elección | Por qué |
|---|---|---|
| Backend | **Python 3.11+ con FastAPI + uvicorn** | El modelo ya está en Python (numpy, scipy, torch). FastAPI sirve la API **y** los archivos del frontend: **un solo proceso, un solo comando** |
| Frontend | **HTML + CSS + JavaScript (módulos ES), sin compilación** | Control total del diseño (referencia: Agricolus). Sin Node ni npm: el evaluador solo necesita Python |
| Mapa espacial | **Leaflet** + mapa base satelital (atribución visible) | Clic nativo para añadir parcela o marcar foco; capas de celdas de 3 km, comparación con GFS y abanico de viento |
| Gráficos | **Chart.js** | Gráfico horario de RH (banda de ±8,5 %), T y viento |
| Datos | **numpy + pandas** | Mapas en `.npz`; parcelas en `.csv` |
| Configuración | **PyYAML** | Umbrales por cultivo en `perfiles.yaml`, sin tocar código |
| Mensajería | **Enlace `wa.me`** | Abre WhatsApp con el texto listo; sin API, sin clave, reproducible |

- **Librerías del frontend copiadas en `web/vendor/`** (Leaflet, Chart.js y la fuente Inter), para que la demo funcione sin internet. Sin red, el mapa base satelital no carga: se muestran las celdas sobre un fondo neutro.
- **Por qué FastAPI y no solo archivos estáticos:** al añadir una parcela nueva en el mapa hace falta la serie horaria de su celda. Mandar la grilla completa al navegador serían millones de valores; `/api/celda` la entrega bajo demanda.
- **Descartado:** Streamlit (diseño y mapa limitados), React con Vite (obliga a tener Node o a subir archivos compilados), base de datos, login.

---

## 3. Arquitectura

```
                    ┌──────────────────────── pronostico.py (cada 3 h, en memoria) ────────────────────┐
Open-Meteo GFS ──▶ │ gfs_forecast.get_gfs_forecast(cache) ──▶ modelo.predecir() ──▶ mapas 3 km (RH,T,U,V) │
(17×13, horario)   │                     │                                              │                │
                    │                     └──▶ GFS interpolado a 70×35 (misma regla) ────┤                │
                    │                                                                    ▼                │
                    │                         riesgo.py (perfil de perfiles.yaml) ──▶ nivel por celda    │
                    │                                                                    │                │
                    │                         JSON del contrato (en memoria) ◀───────────┘                │
                    └──────────────────────────────────────────────────────────────────────────────────┘
                                                         │
                    ┌──────────── servidor.py (FastAPI, uvicorn) ─────────────────────┐
                    │ GET  /api/pronostico  → JSON del contrato                       │
                    │ GET  /api/celda?lat&lon → serie horaria 3 km y GFS de esa celda  │
                    │ GET  /api/compartido  → parcelas, etapas, verificaciones, reportes│
                    │ POST/PUT/DELETE       → /api/parcelas, /api/etapas, /api/obs,   │
                    │                         /api/reportes (salidas/compartido.json)  │
                    │ GET  /api/estado      → salud · GET /api/docs → documentación    │
                    │ GET  /                → web/ (index.html y alerta.html)          │
                    └──────────────────────────────┬──────────────────────────────────┘
                                                   │ fetch()
                    ┌──────────── navegador (web/) ▼──────────────────────────────────┐
                    │ mapa Leaflet · parcelas priorizadas · Chart.js · WhatsApp        │
                    │ priorización (nivel × etapa × observación) y foco de viento      │
                    └─────────────────────────────────────────────────────────────────┘
```

**Cómo se reparte el cálculo:** al arrancar, `servidor.py` corre `pronostico.calcular()` en segundo plano y guarda el resultado en memoria. Lo recalcula si pasaron más de 3 h. El GFS descargado queda en `salidas/gfs_cache.npz` y se reusa durante 3 h, así que las consultas de los usuarios **nunca** descargan. Si Open-Meteo falla, se usa la última caché (la barra dice "caché") y, si el recálculo falla, se sigue sirviendo el último pronóstico.

### Archivos

```
app/
├── README.md            ← este archivo
├── servidor.py          ← FastAPI: API + archivos de web/ (python app/servidor.py)
├── pronostico.py        ← GFS → modelo → riesgo (3 km y GFS) → JSON; armar() también lo usa generar_ejemplo.py
├── modelo.py            ← predecir() e info(): ensamble de 3 U-Net de models/ (o el provisional si no hay torch)
├── grilla.py            ← lat/lon/relieve de 3 km: data/static.npz o, si no está, grilla.json
├── grilla.json          ← copia pequeña de la grilla y el DEM (17 KB) para correr sin data/
├── riesgo.py            ← rachas favorables, niveles, horas dudosas, franjas calmas
├── generar_ejemplo.py   ← genera web/datos_ejemplo.js (sintético) para diseñar sin modelo
├── generar_demo.py      ← genera web/datos_demo.js: caso REAL de la data oficial (14–18 mar 2024) para la demo
├── perfiles.yaml        ← umbrales por cultivo
├── gfs_forecast.py      ← OFICIAL, no modificar
├── ejemplo_producto.py  ← ejemplo oficial de la plantilla (referencia)
├── salidas/             ← gfs_cache.npz, compartido.json y registros.csv (generados; no se versionan)
└── web/
    ├── index.html       ← portada del proyecto (lo primero que se abre; acerca.css, acerca.js)
    ├── alerta.html      ← la alerta: una sola pantalla (mapa + panel)
    ├── img/             ← capturas del producto y fondo satelital de la portada
    ├── app.js           ← estado, llamadas a la API, priorización, recomendación, detalle, WhatsApp
    ├── datos_ejemplo.js ← datos SINTÉTICOS con el formato del contrato (la interfaz avisa "DATOS DE EJEMPLO")
    ├── mapa.js          ← Leaflet: celdas, comparación con GFS, foco y abanico de viento
    ├── estilos.css      ← paleta y tipografía
    ├── datos_demo.js    ← caso real de marzo de 2024 (lo genera generar_demo.py)
    ├── sw.js            ← modo sin conexión: guarda la app y el último pronóstico
    ├── manifest.webmanifest, icono.svg ← para instalarla en el celular
    └── vendor/          ← copias de Leaflet, Chart.js y la fuente Inter (OFL)
```

### Interfaz del modelo (`modelo.py`)

```python
def predecir(X: np.ndarray, times: np.ndarray) -> np.ndarray:
    """
    X     : (N, 17, 13, 4) GFS horario consecutivo, unidades físicas (RH %, T K, U m/s, V m/s), fila 0 = norte
            (tal como lo devuelve get_gfs_forecast).
    times : (N,) 'YYYYMMDDHH' en UTC.
    return: (N, 70, 35, 4) mapas a 3 km, mismas unidades, FILA 0 = SUR (como el WRF de Kaggle).
    """
```

Recibe la **secuencia completa** (no ventanas sueltas), porque el modelo final puede usar la evolución temporal. Si el modelo usa ventanas `[t-2, t-1, t]`, las arma internamente con `make_windows`. `riesgo.py` y la interfaz no saben qué modelo hay detrás: cambiar de modelo solo toca este archivo.

**Modelo conectado (9 dic 2026):** `modelo.py` carga las redes de `models/*.pt` con `models/inference.py`
(ensamble de 3 U-Net: ConvNeXt `cnxt_s32`, Dual `dual_s22` y Classic `classic_s13`, entrenadas con toda la
data oficial; son la familia de redes de E270/E276, que dio 0,52456 en Kaggle). Las redes usan como contexto
el GFS de las **72 h previas** y las 24 h siguientes, por eso `pronostico.py` pide `past_hours=72` y predice
solo desde la hora actual. En CPU tarda ~12 s para 122 h. `train/cross_attn_unet.py` (features de advección)
se reconstruyó porque no estaba en el repo; con la convención usada las redes reproducen junio de 2024
(RMSE RH 4,0 · T 0,51 · U 0,84 · V 0,71, dentro de la muestra de entrenamiento).

En el servidor las redes corren con **onnxruntime** (`models/inference_onnx.py`, redes exportadas a
`models/onnx/` con `python -m models.export_onnx`): mismos resultados que PyTorch (diferencia máx. 3e-5),
sin instalar torch, con un pico de ~330 MB de RAM, así que entra en el plan gratuito de Render (512 MB).
Si no hay `models/onnx/`, usa los `.pt` con torch (`app/requirements-modelo.txt`, ~1 GB de RAM). Sin
ninguno de los dos, o con `ROYA_MODELO=provisional`, usa el **sustituto provisional** y la interfaz lo avisa.
Si se reentrenan las redes, hay que volver a correr `python -m models.export_onnx`.

### Contrato de `/api/pronostico`

```json
{
  "emision_utc": "2026120806", "fuente": "open-meteo | cache", "perfil": "trigo_roya",
  "modelo": {"archivo": "models/<pesos>", "sha256": "<huella>"},
  "horas_utc": ["2026120806", "..."],
  "celdas": {"nivel_3km": [[0, 1, ...]], "nivel_gfs": [[0, 2, ...]]},
  "parcelas": [{
    "id": "p1", "nombre": "...", "lat": -9.30, "lon": -77.70, "altitud": 3450, "celda": [40, 12],
    "cultivo": "trigo", "etapa": "macollamiento",
    "nivel_3km": "medio", "nivel_gfs": "bajo", "revisar_campo": false,
    "ventana": {"inicio_utc": "2026120902", "fin_utc": "2026120912", "horas": 10},
    "franjas_calmas_utc": [["2026120911", "2026120914"]],
    "serie": {"rh": [], "t_c": [], "u_ms": [], "v_ms": []}
  }]
}
```
Los niveles van de 0 a 3 (sin alerta, bajo, medio, alto); -1 marca celdas fuera de la zona evaluada. La interfaz convierte UTC a hora de Lima.

**Formato real (el que ya usa la interfaz, ver `generar_ejemplo.py`):** además de lo anterior, el JSON trae `horizontes` ([48, 72, 120]), `grilla` (`lats`, `lons`, `dem`), `perfil_cfg` (umbrales que usa la interfaz) y, por parcela, `por_horizonte` con `nivel_3km`, `nivel_gfs`, `revisar_campo` y `ventana` (índices de hora) para cada horizonte, `franjas_calmas` (índices), `serie` (rh, t_c, u_ms, v_ms) y `serie_gfs` (rh, t_c). `celdas.nivel_3km` y `celdas.nivel_gfs` vienen por horizonte.

**Por día (hora de Lima):** `dias` = `[{fecha, inicio, fin}]` (índices de hora; el primer y el último día pueden ser parciales), `celdas.dia_3km` y `celdas.dia_gfs` = una matriz por día, y por parcela `por_dia` = `[{nivel_3km, nivel_gfs, revisar_campo, horas}]`. Cada racha favorable cuenta para el día en que **empieza** (`riesgo.rachas_por_dia`), así una noche húmeda de 21:00 a 06:00 no se parte a medianoche.

**Se calcula en el navegador (no en el servidor):** la priorización (nivel × etapa × lo observado), la recomendación de la matriz y los focos de viento.

**Lo que agrega el equipo** (parcelas, etapas, verificaciones de campo y reportes de roya) se guarda en el servidor, en `salidas/compartido.json`, y lo ve todo el equipo; la interfaz lo vuelve a pedir cada minuto. No hay cuentas: está pensado para un equipo técnico o una cooperativa. Sin servidor (datos de ejemplo), se guarda en el `localStorage` del navegador. Cada verificación y reporte también se agrega a `salidas/registros.csv`.

**Reportes de roya → focos automáticos:** cada reporte vigente (últimas 3 semanas) es un foco. `/api/compartido` lo devuelve con la serie de viento de su celda; el navegador marca como "viento de foco" a las parcelas a menos de 15 km que quedan dentro de un abanico de ±30° en las horas con viento ≥ 3 m/s de las próximas 48 h. Marcar "rayas" o "polvillo" en la verificación de una parcela crea su reporte; "nada" lo quita.

---

## 4. Motor de riesgo (`riesgo.py` + `perfiles.yaml`)

Usa las **4 salidas del modelo**:
- **RH y T:** la roya amarilla, principal enfermedad del trigo en la sierra según INIA, se favorece con **clima fresco y húmedo**.
- **U y V (dirección y velocidad):** el viento mueve las esporas. Desde un foco reportado por el técnico, la app marca las parcelas **viento abajo** (abanico de ±30°, hasta ~15 km, próximas 48 h).

```yaml
# Valores PROVISIONALES: confirmar contra la referencia agronómica (INIA) antes de entregar,
# y fijarlos antes de mirar la demo (no ajustarlos para que "se vea bien").
trigo_roya:
  rh_min: 90            # proxy de hoja mojada / rocío
  t_rango_c: [5, 15]    # clima fresco
  niveles_horas: {bajo: 4, medio: 6, alto: 10}
  etapas: [emergencia, macollamiento, encanado_espigado, llenado_madurez]
  viento_foco: {velocidad_min_ms: 3.0, horizonte_h: 48, abanico_grados: 30, alcance_km: 15}
cebada_roya:
  rh_min: 90
  t_rango_c: [5, 15]
  niveles_horas: {bajo: 4, medio: 6, alto: 10}
  etapas: [emergencia, macollamiento, encanado_espigado, llenado_madurez]
  viento_foco: {velocidad_min_ms: 3.0, horizonte_h: 48, abanico_grados: 30, alcance_km: 15}
```

- **Nivel por celda:** la racha más larga de horas que cumplen RH y T dentro del horizonte, comparada con `niveles_horas`.
- **Horas dudosas:** RH entre `rh_min − 8.5` y `rh_min` (8,5 % es el RMSE de RH del modelo). Si contarlas sube el nivel, se muestra el nivel más bajo con la etiqueta "revisar campo". **Nunca hay órdenes de sí/no.**
- **Comparación con GFS:** la **misma función** sobre el GFS interpolado a 70×35. Así la app muestra cuántas parcelas cambian de nivel.
- **Viento abajo desde un foco:** solo cuenta horas con velocidad ≥ 3 m/s, el doble del RMSE de viento (~1,5 m/s). Con menos viento, la dirección no es confiable. En la zona, el WRF supera 3 m/s en ~42 % de las horas.
- **Franjas calmas:** horas de menos viento, como ventana sugerida si el productor decide aplicar.
- **Descenso brusco de temperatura (alerta secundaria):** la mínima de un día baja al menos `descenso_brusco.caida_min_c` (4 °C) respecto de la del día anterior; solo se comparan días con 18 h o más de pronóstico. Se calcula en la interfaz con la T a 2 m de cada parcela y se muestra como etiqueta, en el detalle y en el WhatsApp. Es un aviso de estrés por frío (más sensible en encañado–espigado): **no mide helada en la hoja ni en el suelo**.

### Las 4 capas de la decisión

| Capa | Qué aporta | De dónde sale |
|---|---|---|
| 1 · Clima a 3 km | Riesgo de roya (4 niveles), viento para focos y franjas calmas, descenso brusco de T | Modelo (RH, T, U, V) |
| 2 · Contexto SENAMHI | Banner con avisos regionales vigentes, etiquetado "Fuente externa SENAMHI · no modelado a 3 km" | `avisos_senamhi.yaml` (se carga a mano) vía `GET /api/contexto`; no entra al modelo ni al riesgo |
| 3 · Etapa del cultivo | Prioridad (emergencia 1,0 · macollamiento 1,2 · encañado–espigado 1,5 · llenado–madurez 0) | El técnico la elige por parcela |
| 4 · Verificación en campo | Lluvia o neblina, síntoma (rayas amarillas) o signo (polvillo), acción tomada | 3 clics en el detalle; se guarda en `salidas/registros.csv` |

**Matriz de recomendación** (`recomendacion()` en `web/app.js`):

| Clima 3 km | Etapa | Hoja | Recomendación |
|---|---|---|---|
| Sin alerta / Bajo | cualquiera | sin roya | Vigilancia de rutina; no hace falta aplicar (ahorrar insumos) |
| Medio / Alto o viento desde un foco | emergencia a espigado | sin roya | Ventana preventiva: revisar primero; si hubo lluvia o neblina, evaluar un preventivo con el técnico en la franja de menos viento |
| Medio / Alto o viento desde un foco | emergencia a espigado | con roya | Prioridad máxima: intervenir y avisar viento abajo |
| cualquiera | llenado–madurez | con o sin roya | No conviene aplicar; priorizar la cosecha |

**Evidencia en `train.npz`** (feb–jun 2024, 2 800–3 900 m, RH ≥ 90 % y 5–15 °C, día ≥ 6 h): WRF 28,4 % de celda-días con riesgo, GFS 20,3 %. **La decisión cambia en 36 % de los casos, en ambos sentidos**: el GFS omite el 22,1 % y da falsa alarma en el 13,9 %.

---

## 5. Interfaz (`web/`): una sola pantalla

Distribución: mapa satelital ocupando la mayor parte (izquierda) y panel lateral (derecha). En escritorio la página ocupa justo la pantalla (el panel se desplaza por dentro); en celular, el mapa va arriba y el panel debajo.

0. **Bienvenida** (primera visita y botón "Cómo funciona"): los 4 pasos GFS → modelo 3 km → riesgo → acción, y el dato clave del 36 %.
1. **Banner SENAMHI** (solo si hay un aviso regional vigente en `avisos_senamhi.yaml`), separado del pronóstico y marcado como fuente externa.
1. **Barra superior** (verde oscuro): marca, emisión del pronóstico en hora de Lima y fuente (en vivo, caché o caso histórico), horizonte (48 h / 72 h / 5 días), cultivo, enlaces "Caso real (mar 2024)", "Cómo funciona" y "Validación y límites" (este último incluye el enlace a los avisos de SENAMHI).
2. **Mapa:** cada celda de 3 km es un cuadro nítido con una línea fina entre celdas, para que se vea la resolución; en la capa global las celdas iguales se juntan en sus bloques. Al pasar el mouse se marca la celda bajo el puntero. Una sola barra flotante arriba con la vista **Modelo 3 km / Global 27 km / Comparar** (lado a lado con un divisor que se arrastra) y la **línea de tiempo** (horizonte completo o un día; el botón ▶ recorre los días). Leyenda abajo a la derecha. Clic en cualquier punto → popup con "Ver pronóstico", "Añadir parcela" y "Reportar roya". Botón "Mi ubicación". Los reportes de roya se ven como rombos con su abanico de viento.
3. **Indicadores** arriba del panel: parcelas a revisar, royas reportadas (21 días), día más crítico y % de la zona en alerta (frente al global).
4. **Tarjeta "Qué hacer":** roya en campo, parcelas viento abajo, a quién revisar primero y desde qué día, y cuántas están sin alerta. Cada nombre lleva a su parcela. La comparación con el global queda debajo, en letra chica.
5. **Parcelas como tarjetas**, ordenadas por prioridad: franja de color y etiqueta del nivel, cultivo · etapa · altitud, cuándo (inicio y horas seguidas), nivel según el global y mini-calendario de días.
6. **Detalle:** cabecera con el nivel en grande y la etapa editable; recomendación en una frase; resumen del clima (humedad máx. y horas ≥ 90 %, temperatura mín.–máx., viento máx., racha favorable); riesgo por día (clic en un día lo muestra en el mapa); gráficos horarios plegados (RH con banda de ±8,5 %, T con franja favorable, viento con franjas calmas); verificación en campo de 3 clics; WhatsApp y "Reportar roya".
7. **Modal "Validación y límites":** archivo y SHA-256 de los pesos, evidencia de la sección 4, límites (sin lluvia ni radiación; RMSE de RH ~8,5 % y de viento ~1,5 m/s; favorabilidad climática, no diagnóstico).
8. **Aviso WhatsApp:** texto plano de menos de 1 KB, castellano (quechua solo con plantillas revisadas), mediante enlace `wa.me`.

**Identidad visual:** verde oscuro de marca (`#123a26`) solo en la barra y los controles activos; el resto, superficies claras para que el mapa y el riesgo resalten. Riesgo con una rampa ordinal de un solo tono (`#f5b679` bajo, `#d9622b` medio, `#a13a17` alto), siempre acompañada de la palabra. Tipografía Inter (licencia OFL, en `web/vendor/fuentes/`, funciona sin internet) e íconos SVG propios en línea.

**Portada (`web/index.html`, lo primero que se abre en `/`):** para el jurado y para quien llega por primera vez. Arriba, sobre una imagen satelital de Áncash, la app en una laptop y un celular (capturas reales del caso de marzo de 2024, en `web/img/`), el mensaje principal y un botón grande "Abrir la alerta de hoy" (lleva a `alerta.html`) junto a "Ver el caso real". Debajo: problema, por qué 3 km (36 %), cómo funciona, resultados y límites, equipo y cómo correrlo. La figura 27 km vs 3 km se dibuja con la data real del caso de marzo de 2024 (`datos_demo.js`) sobre el relieve del DEM. La alerta vuelve a la portada desde el logo y el nombre "Roya 3K", el enlace "El proyecto" y la bienvenida. Los enlaces usan `index.html` (no `./`) para que funcionen también abriendo los archivos sin servidor. El servidor manda `Cache-Control: no-cache` en los archivos de la interfaz: tras una actualización el navegador nunca muestra una página vieja. Para rehacer las capturas tras un cambio visual, abrir `alerta.html?caso=demo` y guardar pantallas de 1440×900 (escritorio) y 390×844 (celular). El puntaje de Kaggle está escrito en la sección "Modelo y resultados": actualizarlo si cambia el envío final.

**Sin conexión (`web/sw.js`, `manifest.webmanifest`):** con servidor, el navegador guarda la app y el último pronóstico. Todo pide primero a la red (con conexión nunca se ve una versión vieja); sin red se abre con lo guardado, la barra dice "guardado en el teléfono (sin conexión)" y un aviso explica que lo nuevo no se guardará hasta tener señal. El mapa base satelital no se guarda. En el celular se puede instalar como app ("Añadir a pantalla de inicio").

**Criterios de experiencia de uso:**
- Primero lo que hay que hacer (tarjeta "Qué hacer"), después la evidencia (tarjetas, días, gráficos). Los gráficos horarios van plegados en "Ver el clima hora a hora".
- Palabras del técnico, no del modelador: "Global 27 km" en vez de "GFS", "Cuándo" en vez de "ventana crítica", sin índices de celda. Los términos llevan un botón **?** con la explicación en una frase.
- Nada de ventanas emergentes del navegador: avisos dentro de la página (abajo, se cierran solos) y confirmación propia para quitar parcelas o reportes.
- Pantalla de carga mientras se descarga el pronóstico; guía cuando no hay parcelas; en celular, cabecera compacta y el aviso superior en dos líneas (se despliega al tocarlo).

Fuera del alcance: órdenes de sí/no, lluvia o radiación presentadas como salida del modelo, marcas o dosis de productos, diagnóstico por foto, login.

---

## 6. Cómo correrlo

```bash
# desde la raíz del repo
pip install -r app/requirements.txt   # solo la app (sin torch); el repo completo usa requirements.txt
python app/servidor.py            # o: uvicorn app.servidor:app --port 8000
# abrir http://localhost:8000  → portada; botón "Abrir la alerta de hoy" (o directo: http://localhost:8000/alerta.html)
# el primer pronóstico tarda unos segundos: descarga ~221 puntos
```

- Sin internet, o si Open-Meteo falla, usa `app/salidas/gfs_cache.npz` (si existe) y lo indica en la barra. Sin caché y sin internet, la interfaz cae a los datos de ejemplo con su aviso.
- **Caso real para la demostración:** `http://localhost:8000/alerta.html?caso=demo` (o el enlace "Caso real (mar 2024)" de la barra). 5 días de la data oficial: la capa de 3 km es la referencia WRF (con `python app/generar_demo.py --modelo`, la salida del modelo) y la de 27 km, el GFS de esos días. Lo que se agregue en ese modo se guarda aparte, en el navegador. Regenerarlo requiere `data/train.npz`.
- **Ver solo el diseño, sin servidor:** abrir `app/web/alerta.html` en el navegador. Sin `/api/pronostico`, la interfaz usa `datos_ejemplo.js` y muestra el aviso "DATOS DE EJEMPLO". Para regenerarlo: `python app/generar_ejemplo.py`.
- Para ver el pronóstico en consola (sin servidor): `python app/pronostico.py`. Para forzar una descarga nueva, borrar `app/salidas/gfs_cache.npz`.
- No necesita la carpeta `data/`: la grilla viene en `grilla.json`. Los pesos se leen de `models/`.

## 7. Despliegue

No es obligatorio (Bases: el producto puede correr en local si se reproduce siguiendo el README). La forma oficial de probarlo es la sección 6. Mantenerlo en línea es responsabilidad del equipo y no hay extensiones de plazo; para la final, llevar también la versión local con la caché del GFS como respaldo.

**Render (plan gratuito), con `render.yaml` en la raíz del repo:**
1. En https://render.com, entrar con la cuenta de GitHub que tiene acceso al repo.
2. **New + → Blueprint**, elegir el repo y la rama del producto. Render lee `render.yaml`: instala solo `app/requirements.txt` (sin torch) y corre `python app/servidor.py` con `HOST=0.0.0.0` y el `PORT` que asigna.
3. En unos minutos queda una URL `https://roya-3k-….onrender.com` con HTTPS. `/api/estado` sirve como chequeo de salud.

Límites del plan gratuito: el servicio se duerme tras 15 min sin visitas (la primera visita tarda ~1 min en despertar y otro poco en bajar el GFS); el disco no es permanente, así que **las parcelas y reportes del equipo (`app/salidas/`) se pierden al reiniciar** y vuelven las parcelas de demostración. Para la demo en vivo, abrir la URL unos minutos antes.

**Avisos de SENAMHI en producción:** editar `app/avisos_senamhi.yaml` (formato en el mismo archivo), hacer commit y Render vuelve a desplegar solo.

## 8. Convenciones

- GFS 17×13: fila 0 = norte. WRF y DEM 70×35: fila 0 = sur. `modelo.predecir` devuelve fila 0 = sur.
- Variables siempre en el orden RH, T, U, V. Se guarda en K y m/s, se muestra en °C y km/h.
- Tiempos guardados en UTC (`YYYYMMDDHH`), mostrados en hora de Lima.
- No versionar: `app/salidas/` (ya cubierto por `.gitignore`), `.env`.
