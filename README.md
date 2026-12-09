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
├── requirements.txt             ← dependencias para entrenar
├── render.yaml                  ← despliegue de la app en Render
├── data/                        ← data oficial de Kaggle (no se sube a GitHub)
├── train/                       ← entrenamiento y experimentos (E232 … E276, U-Nets)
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

## 7. Entrenamiento e historial de experimentos (`train/`)

```bash
jupyter notebook train/submission_notebook.ipynb
```

La versión final reproducible (con semillas fijas, rutas relativas, pruebas unitarias, validación de pesos en `models/` y salidas/gráficos guardados) está en [`train/submission_notebook.ipynb`](train/submission_notebook.ipynb) y sus pesos de producción en `models/`. Para referencia inicial, se conserva `train/starter_notebook.ipynb`.

### Punto de partida: el `v5` del equipo

Usamos [`train/colab_v5_champion.ipynb`](train/colab_v5_champion.ipynb) como base para mejorar el modelo. Los pesos de la corrida original ya no se pueden recuperar. El CSV del envío público `0.49081` queda como referencia de sus predicciones. La referencia reproducible será una **nueva corrida del código de Leo**, con sus artefactos guardados fuera del entorno temporal. A continuación, evaluamos **un cambio por vez** frente a esa nueva referencia, manteniendo los mismos cortes, datos y métrica. Conservamos GFS calibrado y los dos componentes MOS como referencias de diagnóstico.

#### Entrenar y guardar una referencia local de `v5`

Este comando ejecuta los módulos del notebook en un directorio persistente y separado. Se puede correr MOS (`kernel` y `local`, con ensamble por variable) o LightGBM (cuatro variables en cinco cortes). Estas corridas recuperan familias de `v5`; no incluyen las redes neuronales ni las familias opcionales de `v4`.

```bash
python -m train.run_v5_reference --data-dir data --family mos \
  --run-dir outputs/v5-reference-mos
```

Para LightGBM, instalar `lightgbm==4.6.0` en el entorno de entrenamiento y cambiar `--family mos` por `--family lightgbm`, con otro `--run-dir`. En macOS, si PyTorch y LightGBM fallan al usar distintas bibliotecas OpenMP, ejecutar Python con la `libomp` de PyTorch primero en la búsqueda dinámica:

```bash
torch_lib=$(python -c 'from importlib.util import find_spec; from pathlib import Path; print(Path(find_spec("torch").origin).parent / "lib")')
DYLD_LIBRARY_PATH="$torch_lib" OMP_THREAD_LIMIT=5 \
  python -m train.run_v5_reference --data-dir data --family lightgbm \
  --run-dir outputs/v5-reference-lightgbm
```

Cada corrida conserva `manifest.json` con hashes del notebook y de los datos, versiones, configuración y CSV verificado. No se sobrescriben directorios preexistentes. Solo las corridas con `status: completed` pasaron el control de formato. LightGBM conserva sus modelos por corte y variable; el entrenamiento original de MOS exporta predicciones, métricas y pesos de ensamble, pero no serializa los dos modelos ajustados. Las métricas OOF del notebook son diagnósticas: para comparar en un bloque excluido del ajuste, usar la validación histórica de abajo. Los artefactos dentro de `outputs/` quedan fuera de Git.

Para contrastar el CSV nuevo contra el original del equipo, usar `--reference` con el archivo descargado de Kaggle. El comando compara los cuatro valores para cada ID y muestra la diferencia RMS por variable; **no calcula precisión ni un puntaje de Kaggle**.

```bash
python train/check_submission.py outputs/v5-reference-mos/submissions/mos_reference.csv \
  --sample data/sample_submission.csv --reference outputs/v5-original/submission_59131975.csv
```

La corrida local MOS de cinco cortes terminó en `outputs/v5-reference-mos-retry/`. Su CSV pasó la comprobación de **646 800 filas**. Frente al CSV original, la diferencia RMS fue `RH` **3.75318 pp**, `T` **0.36784 K**, `U` **0.49576 m/s** y `V` **0.45459 m/s**: es una referencia distinta y no una reproducción exacta. El **0.49020** que imprime el ensamble es su diagnóstico OOF sobre las mismas filas usadas para ajustar sus ponderaciones. La comparación externa para MOS de cinco cortes sigue siendo **0.45050 en las 112 horas de junio**.

La corrida LightGBM de cinco cortes terminó en `outputs/v5-reference-lightgbm-omp/`. Se volvieron a cargar sus **20 modelos** (cinco cortes × cuatro variables) y se comprobaron las **646 800 filas** de su CSV. Frente al CSV original, la diferencia RMS fue `RH` **5.56736 pp**, `T` **0.49939 K**, `U` **0.80970 m/s** y `V` **0.70608 m/s**. El **0.45493** del log corresponde a la validación interna. La medición externa de LightGBM que figura más abajo corresponde a la corrida de **un corte interno**.

### Validación local antes de enviar a Kaggle

La [bitácora de experimentos](BITACORA_EXPERIMENTOS.md) registra qué probamos, qué mejoró, qué descartamos y en qué datos se medirá el objetivo de 0.60.

```bash
python -m unittest discover -s tests -v
python train/calibracion_gfs.py --data-dir data --rolling
```

En este protocolo, cada modelo se ajusta con horas anteriores al inicio de cada bloque, y se evalúa contra WRF en las horas de Kaggle (00, 03, 06, 09, 12, 15, 18 y 21 UTC). Los bloques no se solapan; el resultado global acumula errores cuadrados antes de calcular el RMSE, en lugar de promediar los puntajes de los bloques. Se usan los denominadores fijos de Kaggle (`25.360`, `2.0652`, `2.6776`, `2.0876`) y se informa el RMSE de cada variable. El score local del starter se calcula con otros denominadores, por lo que debe volver a medirse con este protocolo para comparar.

| Bloque de 2024 (UTC, fin excluido) | Horas | Climatología WRF | GFS interpolado | GFS con sesgo corregido | GFS calibrado |
|---|---:|---:|---:|---:|---:|
| 21 abr – 5 may | 79 | 0.45126 | 0.02604 | 0.49031 | **0.50798** |
| 5 – 19 may | 111 | 0.30771 | −0.05558 | 0.37815 | **0.39855** |
| 19 may – 2 jun | 104 | 0.16477 | −0.11383 | 0.32152 | **0.35057** |
| 2 – 16 jun | 112 | 0.08218 | −0.12081 | 0.32362 | **0.36374** |
| 16 jun – 1 jul | 112 | 0.15485 | −0.13252 | 0.31726 | **0.34637** |
| **Global** | **518** | **0.20235** | **−0.08769** | **0.35493** | **0.38327** |

La calibración ajusta una pendiente por celda y variable sobre la anomalía horaria de GFS; la corrección de sesgo usa la misma anomalía con pendiente 1. Ambos limitan `RH` a 0–100 %. El calibrado gana en los cinco bloques, pero **su RMSE de humedad empeora frente a la corrección de sesgo en dos bloques de mayo**. La mejora agregada es histórica: no mide el *leaderboard* privado ni demuestra haber superado el `v5` de Leo. Estos bloques ya se inspeccionaron y deben tratarse como referencia de desarrollo.

#### Comparar otro modelo y revisar el CSV

Para comparar un candidato y el modelo vigente, exportar un `.npz` por bloque y modelo, nombrado por la hora inicial (`2024042100.npz`, etc.). Cada archivo debe contener `times` (`YYYYMMDDHH`, UTC, exactamente las filas evaluadas en orden) y `predictions` (`N × 70 × 35 × 4`, fila 0 al sur, variables `RH,T,U,V`: %, K, m/s, m/s). Reentrenar cada modelo usando solo horas anteriores al bloque. Si se ajustan hiperparámetros, normalización o época de parada, hacerlo dentro de ese tramo anterior, sin consultar los objetivos del bloque evaluado. El comando comprueba la alineación de las predicciones; el registro del experimento debe demostrar su procedencia.

```bash
python train/calibracion_gfs.py --data-dir data --rolling \
  --compare outputs/v5 --compare outputs/candidato
python train/check_submission.py submissions/candidato.csv --sample data/sample_submission.csv
```

**Criterio propuesto para autorizar un envío de mejora:** acordar el margen de mejora exigido y las regresiones tolerables antes de mirar la comparación final. Exigir que el candidato supere al modelo vigente en *skill* global y en la mayoría de los bloques con el mismo protocolo, revisar cualquier regresión en las variables relevantes para el producto y comprobar que el CSV exacto pasa el validador y está vinculado a sus pesos, configuración y código. Si se usaron estos bloques para iterar, realizar una evaluación adicional con datos oficiales y un bloque reservado sin usarlo para selección. El validador comprueba encabezado, 646 800 filas, IDs en orden, números finitos, `RH` en rango y temperatura positiva; no mide precisión ni puede acreditar las unidades o los pesos. Ninguno de estos comandos envía datos a Kaggle.

#### Comparación histórica con los componentes MOS de `v5`

El [notebook de Leo](train/colab_v5_champion.ipynb) contiene varios modelos. Su ensamble final incluye los artefactos que estén disponibles, incluso de `v4`, y calcula los pesos y el puntaje OOF del ensamble sobre las mismas muestras. El puntaje de junio impreso allí tampoco usa muestras independientes de ese ajuste.

El siguiente experimento ejecuta **solo los dos componentes MOS** del notebook (kernel y calibración local). Usa sus módulos originales en un directorio temporal, sin ejecutar las celdas de descarga ni las de publicación. Para cada bloque, el entrenamiento y el ajuste de ponderaciones por variable reciben objetivos WRF **solo anteriores a ese bloque**. Durante el bloque evaluado reciben únicamente GFS; el comparador calcula la métrica después, con las mismas horas que las referencias locales. Los bloques son externos a cada ajuste, pero ya los usamos como referencia de desarrollo, así que este resultado no reemplaza una evaluación final aún no inspeccionada.

```bash
for inicio in 2024042100 2024050500 2024051900 2024060200 2024061600; do
  python -m train.evaluate_v5 --data-dir data --inner-folds 1 \
    --block-start "$inicio" --output-dir outputs/v5-mos-1fold || break
done
python train/calibracion_gfs.py --data-dir data --rolling --compare outputs/v5-mos-1fold
```

`--inner-folds 1` ejecuta una versión reducida para medirla localmente; el valor predeterminado es `5`, como en el notebook. El `.npz` resultante contiene predicciones históricas, no un envío. Los resultados de este experimento no corresponden al ensamble completo ni son directamente comparables con el `0.49081` del leaderboard público. MOS utiliza ventanas centradas de hasta ±84 horas de GFS disponible; la comparación es para Kaggle, no una validación de que el producto funcione con el horizonte de un pronóstico en vivo.

| Bloque de 2024 (UTC, fin excluido) | GFS calibrado | MOS `v5` (1 corte interno) | Diferencia |
|---|---:|---:|---:|
| 21 abr – 5 may | 0.50798 | **0.51677** | +0.00879 |
| 5 – 19 may | 0.39855 | **0.44763** | +0.04908 |
| 19 may – 2 jun | 0.35057 | **0.36569** | +0.01512 |
| 2 – 16 jun | 0.36374 | **0.38004** | +0.01630 |
| 16 jun – 1 jul | 0.34637 | **0.42243** | +0.07606 |
| **Global (518 horas)** | **0.38327** | **0.41881** | **+0.03554** |

El RMSE global de MOS fue menor para las cuatro variables: `RH` 10.5564 frente a 12.0872, `T` 1.0207 frente a 1.0807, `U` 1.7516 frente a 1.8021 y `V` 1.5868 frente a 1.6575. No ganó en todas las variables de cada bloque; por ejemplo, entre el 19 de mayo y el 2 de junio empeoró en `T` y `U`. La calibración simple se conserva como referencia local, no como reemplazo del modelo del equipo.

Como control, se repitió junio con **cinco cortes internos**: MOS subió de **0.42243 a 0.45050**, con menor RMSE en las cuatro variables. Esa configuración se midió en junio; la tabla global corresponde a un solo corte interno por bloque.

LightGBM con un corte interno obtuvo **0.36215** en las mismas 112 horas de junio. Con el mismo número de cortes internos, MOS obtuvo **0.42243** y dejó menos error en las cuatro variables. El **0.43215** que imprime el entrenador de LightGBM corresponde a su validación interna, no a este bloque externo.

```bash
python -m train.evaluate_v5 --data-dir data --output-dir outputs/v5-mos-5fold
python train/calibracion_gfs.py --data-dir data \
  --compare outputs/v5-mos-1fold --compare outputs/v5-mos-5fold \
  --compare outputs/v5-lightgbm-1fold
```

En la nueva corrida, fijar explícitamente qué familias del notebook entran al ensamble y conservar `ensemble_weights.json`, la revisión de código, configuración y semillas. Guardar los `oof_and_test.npz` para reconstruir las predicciones del ensamble, y los pesos y el preprocesamiento para inferir con GFS nuevo. Comparar la salida con el CSV original para medir cuánto difieren; ese CSV no aporta las etiquetas privadas para calcular el puntaje de la nueva corrida.

#### Reproducir Y11 (E250 + U-Net)

Y11 mezcla E250 con una U-Net independiente. La U-Net predice el residual `WRF − GFS interpolado − sesgo por celda y hora UTC` a partir del GFS en `t−24…t+12` h, promedios de 24–72 h, relieve y hora; se entrena en Kaggle por bloque, solo con horas anteriores. La mezcla, `E250 + w·(U-Net − E250)` fuera de las 00 UTC, aprende un peso por variable solo con bloques ya terminados (0.13–0.29). Detalle en la [bitácora](BITACORA_EXPERIMENTOS.md#y11y12--u-net-reforzada-y-anclaje-al-reinicio-diario-del-wrf).

Requisitos: `data/` oficial y los artefactos de E250 en `outputs/` (`e186-aligned/`, `e232-aligned/`, `e232-kaggle/e232/`; ver [Reproducir E250](#reproducir-e250)).

```bash
# 1. Expertos de E250 en caché (una sola vez, ~40 min en CPU) y control desde la caché (~4 s)
python -m train.y_cache_experts --data-dir data
python -m train.y_blend --variant e250                      # debe dar 0.512070

# 2. U-Net: correr train/y_unet11_kaggle.ipynb en Kaggle (GPU T4, ~66 min, Save & Run All)
#    y descomprimir su salida y_unet11_outputs.zip en outputs/y-unet11/
mkdir -p outputs/y-unet11 && unzip y_unet11_outputs.zip -d outputs/y-unet11

# 3. Mezcla en las 439 horas de desarrollo y CSV del test oficial (no envía nada)
python -m train.y_blend --variant nnmix --set nn_dir=outputs/y-unet11 shrink=0.25   # 0.514928
python -m train.y_blend --variant nnmix --set nn_dir=outputs/y-unet11 shrink=0.25 \
  --official-test --run-dir outputs/y11-mix-test
python train/check_submission.py outputs/y11-mix-test/submission_nnmix.csv --sample data/sample_submission.csv
```

| Modelo | Desarrollo (439 h) | Público Kaggle | Envío |
|---|---:|---:|---|
| E250 | 0.51207 | 0.51513 | `59462164` |
| U-Net Y11 sola | 0.47839 | — | — |
| **Y11 = E250 + U-Net** | **0.51493** | **0.51764** | `59510685` |

Limitaciones de reproducibilidad: el entrenamiento en GPU no es bit a bit determinista (cuDNN), así que una nueva corrida de la U-Net da predicciones muy cercanas pero no idénticas; el CSV enviado tiene SHA-256 `1212d36208ec53b15c8455012f10e9e7508db70c6c4ba719cedf2493912f0bf8`. El notebook todavía no guarda los pesos de la U-Net en `models/`.

#### Reproducir E250

E250 combina E232 con dos predictores de la evolución regional de humedad, temperatura y viento. Estima un estado WRF a partir de las observaciones GFS de la secuencia, reinicia el filtro cuando faltan horas y conserva E232 a las 00 UTC. Los pesos solo aprenden de bloques históricos ya terminados. La inferencia utiliza el GFS horario suministrado para todo el período de Kaggle.

Desde un clon nuevo, con Python 3.11 o posterior, las dependencias instaladas y los archivos oficiales en `data/`, ejecutar desde la raíz:

```bash
python -m train.prepare_cycle_history --data-dir data
bash train/fit_e203_test.sh mos data
bash train/fit_e203_test.sh neural data
python -m train.predict_e203 --preset e203 --data-dir data
python -m train.predict_e203 --preset e232 --data-dir data --member-dir outputs/e203-kaggle
```

La preparación histórica ajusta los modelos base para cada corte y comprueba los archivos existentes antes de combinar los mapas. El ajuste completo de los miembros MOS y neuronales es la parte más costosa. Si ya están disponibles los [artefactos de E232](#control-e232) (`outputs/e186-aligned/`, `outputs/e232-aligned/` y `outputs/e232-kaggle/e232/`), ejecutar directamente:

```bash
python -m train.predict_cycle --data-dir data --run-dir outputs/e250-kaggle --official-test
```

El comando comprueba ambos puntajes históricos y guarda los mapas fechados, `submission_e250.csv` y `manifest.json` en un directorio nuevo. El manifiesto contiene los resultados por bloque y hora UTC y las huellas SHA-256 de datos, pronósticos base y CSV. Sin `--official-test` solo se evalúa el histórico. [Resultados por variable y bloque](BITACORA_EXPERIMENTOS.md#e250--estado-regional-condicionado-por-la-secuencia-gfs).

#### Control E232

El control predeterminado de `train.ensemble_residual` es **E232: 0.50700 en el tablero público de Kaggle** (envío `59454570`), frente a **0.50480** de E203. En las mismas 439 horas de validación local, E232 obtuvo **0.506358737** y E203 **0.504417361**. E232 mejoró los cuatro bloques. Los resultados por variable y bloque están en la [bitácora](BITACORA_EXPERIMENTOS.md#e207e234--objetivo-de-skill-superior-a-054).

```bash
python -m train.ensemble_residual --data-dir ../data --prediction-dir outputs/e232-aligned
python -m train.predict_e203 --preset e232 --member-dir outputs/e203-kaggle --data-dir ../data
```

El segundo comando reutiliza las predicciones base del test de E203 y escribe `outputs/e232-kaggle/submission_e232.csv` y su manifiesto en un directorio separado.

#### Referencia pública: E203

**E203 obtuvo 0.504417361 de *skill* en 439 horas** (E194: 0.501158284; E186: 0.500139381). Para reproducirlo y guardar los cuatro pronósticos fechados con los artefactos locales:

```bash
python -m train.ensemble_residual --preset e203 --data-dir ../data --prediction-dir outputs/e203-aligned
```

Usar `--data-dir data` si los `.npz` oficiales están dentro del repositorio. Si falta `outputs/e186-aligned/`, [regenerar las cinco ventanas de E186](BITACORA_EXPERIMENTOS.md#e194--corrección-supervisada-sobre-el-ensamble-fuera-de-muestra) a partir de MOS, Direct80 y WindSpecialist. La ventana de abril prepara los ajustes; no entra en las 439 horas puntuadas. Para repetir el control sin los modelos de trayectoria, usar `--preset e194`.

E203 conserva el pronóstico de medianoche. Para las demás horas combina E194 con dos modelos de la trayectoria GFS diaria; entrena con las horas previas de 01 a 23 UTC y calcula los pesos por variable con pronósticos de bloques ya terminados. El [desglose por bloque y variable](BITACORA_EXPERIMENTOS.md#e203e204--más-etiquetas-horarias-y-memoria-de-la-superficie) corresponde a desarrollo histórico. El test oficial de julio–agosto no trae los mapas WRF para puntuarlo localmente.

**Generar el CSV de E203 para Kaggle.** Desde la raíz del repositorio, con los mismos artefactos de desarrollo:

```bash
bash train/fit_e203_test.sh mos ../data
bash train/fit_e203_test.sh neural ../data
python -m train.predict_e203 --data-dir ../data
```

Los dos primeros comandos ajustan las cuatro ramas MOS y las dos redes para el test oficial. El último verifica el control histórico, alinea las 264 horas y comprueba los 646 800 IDs contra `sample_submission.csv`. Guarda `outputs/e203-kaggle/submission_e203.csv` y su huella SHA-256 en `manifest.json`. Ninguno de estos comandos publica el archivo.

**Comparación histórica.** La primera corrección combinó la diferencia con GFS calibrado y el sesgo histórico por celda con un solo corte interno. Los pesos y el sesgo se actualizan **después** de puntuar cada bloque.

```bash
python -m train.mos_residual --data-dir data --mos-dir outputs/v5-mos-1fold
```

| Evaluación | MOS v5 | MOS corregido | Diferencia |
|---|---:|---:|---:|
| Desarrollo, 4 bloques posteriores al primero (439 horas) | 0.40301 | 0.42323 | +0.02022 |
| 7–21 de abril, bloque adicional tras ajustar solo con 24 de marzo–7 de abril (112 horas) | 0.49905 | 0.51555 | +0.01650 |
| Secuencia continua, 6 bloques posteriores al primero (630 horas) | 0.43219 | 0.44888 | +0.01669 |

La secuencia continua mejora en cinco de seis bloques, pero pierde entre el 5 y el 19 de mayo. En junio, aun con ganancia global, empeora ligeramente `T` y `U`. Los resultados son de pruebas históricas de MOS con un corte interno; todavía no alcanzan `0.60` y no corresponden al `v5` completo.

El mismo evaluador histórico admite `--family direct --inner-folds 1` para medir la familia DirectConvNeXt del notebook, con aceleración CUDA o Apple MPS cuando esté disponible. La corrida guarda las predicciones fechadas y el checkpoint de ese corte bajo el directorio de salida.

---

## Entregables

- [x] `README.md` del producto: qué hace y para quién, cómo ejecutarlo, integrantes.
- [x] Link al video pitch en este README.
- [x] `train/submission_notebook.ipynb` reproducible de principio a fin con semillas fijas, rutas relativas y salidas guardadas (reproduce E260 → E270 → E274 → E276 con el mismo SHA-256 del envío `59582878` y verifica los pesos en `models/`).
- [x] Pesos en `models/`: las 3 redes de producción de E276 (`.pt` y `onnx/`).
- [x] Producto en `app/` que carga esos pesos, desplegado en https://roya-3k.onrender.com.
- [x] `requirements.txt` con versiones fijas (alineado con `app/requirements.txt`).
- [x] Sin claves de API en el código.
- [x] `REPORTE_PRODUCTO.md` completo.

---

## Referencia

Carhuancho, C., Villanueva, E., Yarlequé, C., Principe, R. E., & Castromonte, M. (2025). *Generating high-resolution climate data in the Andes using artificial intelligence: A lightweight alternative to the WRF model.* Artificial Intelligence in Geosciences, 6, 100143. https://doi.org/10.1016/j.aiig.2025.100143
