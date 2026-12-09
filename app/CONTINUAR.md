# Roya 3K · estado del producto y cómo continuarlo

Para el equipo AlpaCoin. Estado al **8 de diciembre de 2026, 19:10 (Lima)**; el cierre de entregables es **hoy a las 23:59**.
El detalle técnico (arquitectura, contrato de datos, reglas de riesgo) está en [`README.md`](README.md); este archivo dice **qué está hecho, qué falta y cómo seguir**.

---

## 1. En una frase

La app funciona de punta a punta con el GFS de hoy (Open-Meteo), pero la capa de 3 km sale de un **modelo provisional** (GFS interpolado + corrección de temperatura por altura), **no del modelo de Kaggle**. Conectar el modelo real es lo único que bloquea el filtro de preselección del producto.

## 2. Qué está listo

| Parte | Estado |
|---|---|
| Servidor (`python app/servidor.py`) | FastAPI: descarga el GFS cada 3 h (con caché si Open-Meteo falla), calcula el riesgo en memoria, guarda parcelas y reportes compartidos por el equipo |
| Portada (`/`, `web/index.html`) | Presentación del proyecto: imagen satelital, la app en laptop y celular, botón grande "Abrir la alerta de hoy", el problema, cómo funciona, resultados, límites y equipo |
| Alerta (`/alerta.html`) | Mapa de celdas de 3 km (vista 3 km / global 27 km / comparar lado a lado), línea de tiempo por día, indicadores, tarjeta "Qué hacer", parcelas priorizadas, detalle con clima y riesgo por día, verificación en campo, reportes de roya con aviso viento abajo, WhatsApp, "Mi ubicación" |
| Caso real (`/alerta.html?caso=demo`) | 14–18 de marzo de 2024 con la data oficial (3 km = referencia WRF). Sirve para la demo y el video |
| Sin conexión | Con servidor, el navegador guarda la app y el último pronóstico; sin señal abre igual y lo avisa |
| Sin servidor | Abrir `app/web/alerta.html` muestra datos de ejemplo con su aviso (solo para ver el diseño) |

Probado con navegador automatizado (flujo completo con y sin servidor, celular, caso real, sin conexión): sin errores. Esas pruebas no están en el repo.

### Agregado el 8 de diciembre, 20:45 (rama `feat/app-mvp-roya`)

Lo que faltaba del MVP acordado (las 4 capas), adaptado a roya en trigo y cebada:
- **Capa 2 · SENAMHI:** banner con avisos regionales vigentes, marcado "Fuente externa SENAMHI · no modelado a 3 km". Se cargan a mano en `app/avisos_senamhi.yaml` y se sirven en `GET /api/contexto`.
- **Descenso brusco de temperatura** (alerta secundaria de la capa 1): etiqueta en la parcela, aviso en el detalle, línea en el WhatsApp y nota en la recomendación si la parcela está en encañado–espigado.
- **Matriz de recomendación:** con clima medio o alto y sin roya en la hoja, "ventana preventiva"; si el técnico marcó lluvia o neblina, sugiere evaluar un preventivo en la franja de menos viento.

Correcciones de la revisión de código:
- el servidor ya no bloquea la API mientras baja el GFS (se refresca en segundo plano);
- la pestaña se recarga sola cuando hay un pronóstico nuevo;
- al borrar una parcela se borran sus reportes;
- el registro CSV se escribe dentro del lock;
- `compartido.json` dañado se respalda en vez de pisarse;
- la caché antigua se avisa;
- el service worker usa la copia guardada si el servidor responde 5xx;
- el nombre del foco se escapa en la recomendación (XSS).

Portada: ya no dice que la app carga los pesos finales mientras el modelo sea provisional, y el puntaje dice 0,52304. Diseño: tono "Bajo" más claro, mapa satelital atenuado, "72 H" corregido, en celular el encabezado es más compacto y "Qué hacer" va primero, y `aria-pressed` en la vista del mapa.

## 3. Qué falta para entregar hoy (por prioridad)

- [ ] **Conectar el modelo real** (sección 4). Sin esto el producto no pasa el filtro "usa el modelo de Kaggle como núcleo".
- [ ] **`REPORTE_PRODUCTO.md`** (raíz): sigue siendo la plantilla. 6 respuestas breves. Datos útiles: el 36 % (sección 6), el usuario (técnico agrario o extensionista que atiende chacras de trigo y cebada entre 2 800 y 3 900 m en Áncash), la decisión (qué chacras revisar primero esta semana y desde qué día), lo distinto (aviso viento abajo desde un reporte de roya, "revisar campo" cuando la humedad está dentro del error del modelo, comparación global vs 3 km en pantalla).
- [ ] **`README.md` de la raíz**: reescribirlo para el producto. Hoy su sección 4 todavía manda a correr `ejemplo_producto.py`. Debe tener: qué hace Roya 3K y para quién, cómo correrlo (sección 5 de este archivo), **link al video** e **integrantes** (las Bases lo exigen).
- [x] **Dependencias de la app con versiones fijas:** `app/requirements.txt` (solo numpy, scipy, requests, pyyaml, fastapi y uvicorn; sin torch).
- [ ] **Desplegar en Render** con `render.yaml` (pasos en `README.md` §7). Hace falta una cuenta de Render con acceso al repo de GitHub.
- [ ] **Video** (≤ 5 min, público): grabarlo **después** de conectar el modelo, para que no aparezca "MODELO PROVISIONAL". Yoel tiene el guion (`GUION_VIDEO.md`, fuera del repo).
- [ ] **Prueba desde un clon limpio** por alguien de fuera del equipo, siguiendo solo el README.
- [ ] Registrar todo en el **formulario de entregables** antes de las 23:59.

## 4. Cómo conectar el modelo real

Todo pasa por **un solo archivo: `app/modelo.py`**. El resto de la app no cambia.

**Contrato que debe cumplir `predecir(X, times)`:**

| | Forma | Unidades | Orientación |
|---|---|---|---|
| Entrada `X` | `(N, 17, 13, 4)` en orden RH, T, U, V | RH %, T **K**, U y V m/s | fila 0 = **norte** (como `gfs_forecast`) |
| Entrada `times` | `(N,)` texto `YYYYMMDDHH` | UTC | |
| Salida `Y` | `(N, 70, 35, 4)` en orden RH, T, U, V | las mismas | fila 0 = **sur** (como el WRF y el DEM) |

Debe devolver **un mapa por cada hora de entrada** (N = N). Si el modelo usa la ventana `[t-2, t-1, t]`, resolver las 2 primeras horas (por ejemplo, repitiendo la primera hora en la ventana). La app pide unas 122 horas seguidas.

**Pasos:**

1. Guardar los pesos de **la misma submission final de Kaggle** en `models/` (si pasan de 100 MB, en Drive o Hugging Face con link en el README) y todo lo que el modelo necesite para inferir: normalización, climatologías, etc. **La app no puede leer `data/train.npz`** (no se sube a GitHub).
2. En `modelo.py`: la ruta esperada es `models/modelo_producto.pt` (o la variable de entorno `ROYA_PESOS`). Reemplazar el `raise NotImplementedError` de `predecir()` por la carga (una sola vez, con caché) y la inferencia. Mismo preprocesamiento que en el entrenamiento: orden de variables, volteo norte/sur, normalización.
3. `info()` ya devuelve el nombre del archivo y su SHA-256 cuando el archivo existe; la interfaz los muestra en "Validación y límites" y el aviso "MODELO PROVISIONAL" desaparece solo.
4. Probar en consola: `python app/pronostico.py` (debe imprimir el resumen sin errores) y luego levantar el servidor.
5. Regenerar el caso real con el modelo: `python app/generar_demo.py --modelo` (necesita `data/train.npz` en local; el archivo generado `web/datos_demo.js` sí se sube).
6. Rehacer las capturas de la portada (`web/img/app-escritorio.jpg` de 1440×900 y `web/img/app-movil.jpg` de 390×844, desde `alerta.html?caso=demo`).
7. Si cambió el puntaje de Kaggle, actualizarlo en la portada (`web/index.html`, sección "Modelo y resultados").

**Riesgo conocido:** el modelo de la mejor submission (E250 / Y11) hoy **no se puede correr sobre un GFS cualquiera**: no hay pesos guardados en el repo, `train/predict_cycle.py` usa predicciones base precalculadas de E232 y el suavizado necesita el histórico WRF de entrenamiento. Hay que decidir qué modelo alimenta la app (sección 7).

## 5. Cómo correrlo

```bash
cd repo
source .venv/bin/activate          # o crear el entorno: python -m venv .venv && pip install -r requirements.txt
python app/servidor.py
```

- `http://localhost:8000` → portada · `http://localhost:8000/alerta.html` → alerta de hoy · `http://localhost:8000/alerta.html?caso=demo` → caso real.
- La primera carga tarda unos segundos (descarga ~221 puntos de Open-Meteo). Si el navegador muestra una versión vieja: Ctrl+Shift+R.
- Ctrl+C para detenerlo. Puerto o host: variables `PORT` y `HOST`.
- Antes de subir, borrar lo que se haya creado probando: `app/salidas/compartido.json` y `app/salidas/registros.csv` (de todos modos `salidas/` está en el `.gitignore`).

**Revisión manual mínima después de cambiar algo** (unos 3 minutos):
1. Portada → "Abrir la alerta de hoy" → se ve el mapa con cuadros de colores y las parcelas.
2. Cambiar a "Comparar" y mover el divisor; tocar un día en la línea de tiempo y el botón ▶.
3. Clic en una parcela → detalle → marcar "Polvillo" en la verificación → aparece el rombo y la tarjeta "Qué hacer" se actualiza → quitar el reporte.
4. Clic en un punto vacío del mapa → "Añadir parcela" → se guarda.
5. Abrir el caso real y la vista de celular (herramientas del navegador, 390 px).
6. Consola del navegador (F12) sin errores en rojo.

## 6. Datos que se pueden citar (verificados)

- Data oficial, feb–jun 2024, celdas entre 2 800 y 3 900 m, regla de 6 h o más con humedad ≥ 90 % y 5–15 °C: la **decisión cambia en el 36 %** de los días-celda entre el GFS y la referencia WRF. El GFS **no avisa en el 22,1 %** y da **falsa alarma en el 13,9 %**. Clima favorable: WRF 28,4 % frente a GFS 20,3 %.
- Caso real (72 h desde el 14 de marzo de 2024): zona con riesgo 39 % con el global frente a 63 % a 3 km; 2 de 5 parcelas en alerta con el global y 4 a 3 km.
- Error del modelo usado en la app: RH ~8,5 % (margen de "revisar campo"), viento ~1,5 m/s (por eso el aviso viento abajo solo usa horas con 3 m/s o más).
- Mejor puntaje público en Kaggle: 0,51764 (Y11: E250 + U-Net).
- Los umbrales de la regla de roya son provisionales hasta contrastarlos con especialistas (INIA).

## 7. Decisiones que el equipo debe tomar

1. **Qué modelo alimenta la app.** Las Bases exigen el mismo modelo y pesos de la submission final. Si E250 no puede inferir sobre GFS en vivo, la salida es elegir como una de las 2 submissions finales un modelo que sí pueda, y conectar ese. Conviene confirmar con la organización cuál de las 2 finales debe coincidir con el producto.
2. **`app/web/datos_demo.js` contiene un extracto de la data oficial** (series horarias de 5 celdas y mapas de riesgo derivados del caso de marzo de 2024). Las Bases no lo prohíben, pero la plantilla dice no subir la data y no revisamos las reglas de Kaggle sobre redistribución. Si se prefiere no arriesgar: quitar el caso real del repo (se regenera con `generar_demo.py` teniendo `data/`).
3. **`submissions/*.csv.zip` en `main`** (12 MB cada uno): al hacer público el repo, esas predicciones quedan a la vista. Decidir si se quedan.
4. **Publicar en internet** (opcional según las Bases). Yoel tiene un `Dockerfile` sin probar y sin subir; solo vale la pena si sobra tiempo después de lo obligatorio.

## 8. Reglas a respetar al tocar el código

- No modificar `app/gfs_forecast.py` (oficial). El GFS en vivo solo entra en el producto, **nunca** para entrenar ni para Kaggle.
- No subir `data/`, ni claves de API (la app no usa ninguna).
- Horas siempre en hora de Lima (UTC−5) en pantalla; unidades °C, km/h y %.
- El riesgo indica **clima favorable**, no diagnóstico: nada de órdenes de aplicar ni nombres de productos.
- La rama del producto es `feat/app-trigo-cebada`.
