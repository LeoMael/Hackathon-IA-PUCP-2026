# Reporte del producto · AlpaCoin

**Integrantes:** Leo Mael Chacca Charca (@LeoMael), Rendo Alfonte Tarqui (@ForLess01), Miguel Angel Llusca Surco (@Miguel7293), Yoel Nhelio Canaza Chagua (@YoelCanaza)
**Producto:** https://roya-3k.onrender.com (también se ejecuta en local: ver el [README](README.md#1-probar-el-producto))
**Video pitch:** https://youtu.be/ScL7fLb-j1Y

> Todas las métricas del modelo en este reporte son las de **E276**, el mejor modelo del equipo, salvo que se nombre otro.

---

## 1. ¿Qué modelo o arquitectura usaron?

Nuestro mejor modelo, **E276**, es un ensamble que lleva el GFS (17×13, ~27 km) a la grilla WRF de 3 km (70×35) para humedad relativa, temperatura y viento U/V. Combina **E260** (60 %) y **E270** (40 %):
- **expertos de estado:** modelos lineales de espacio de estado, regionales y locales, con varias divisiones del mapa en zonas;
- **`midnight_v2`** para las 00 UTC;
- **redes U-Net de 3 arquitecturas** (ConvNeXt+ASPP, Dual-stream ResU-Net y Classic), con GroupNorm y rasgos de advección;
- **un especialista de viento** y **boosters fuera de muestra** (ConvNeXt y GBDT).

Encima van **calibraciones físicas:** la elevación solar a las 12 UTC, un ajuste afín de la temperatura por hora UTC y un ajuste de la humedad con Clausius-Clapeyron, que conserva la humedad específica al corregir la temperatura.

**Entradas** (todas salen de la data oficial):
- el GFS horario con ventanas de −24 h a +24 h y medias de 72 h;
- el relieve (DEM, pendientes);
- diferencias del GFS desplazado (advección);
- la hora del día.

**Pérdida de las redes:** mezcla 0,55·RMSE + 0,45·MSE por variable, normalizada con el RMSE de la climatología, igual que la métrica de Kaggle.

**Validación:** corte temporal *rolling origin*. Hay 4 bloques de 2 semanas (5 de mayo – 1 de julio de 2024, 439 horas evaluadas) y cada bloque se predice entrenando solo con datos anteriores.

| | |
|---|---|
| Arquitectura | Ensamble E276: expertos de estado + U-Nets (ConvNeXt, Dual, Classic) + boosters + calibración física |
| Parámetros / tamaño de los pesos | Redes que corre la app: 3 U-Net con 8,7 M de parámetros en total (2,5 M + 3,1 M + 3,1 M), 39 MB en `.pt` y 35 MB en ONNX |
| Score en el leaderboard público | **0.52456** (E276, envío `59582878`) |
| Score en tu validación local | **0.519922** (439 h, 4 bloques temporales) |
| Tiempo de inferencia (24 horas de pronóstico) y hardware | ~2,6 s con las 3 redes en CPU (1 hilo, AMD Ryzen 7 7445HS, ONNX Runtime); 122 h en ~8 s |

## 2. ¿Para quién es y qué problema le resuelve?

**Usuarios:**
- **El técnico agrario o la cooperativa** que acompaña a productores de **trigo y cebada** en la sierra de Áncash (2 800–3 900 m). Es el usuario principal.
- **El productor**, que recibe el aviso.

**El problema:** la **roya amarilla** puede llevarse hasta la mitad de la cosecha (FAO/CIMMYT), y el preventivo solo sirve si se aplica antes de que la enfermedad se vea en la hoja. Hoy el técnico decide qué chacra visitar y cuándo aplicar con el pronóstico global de ~27 km, que ve todo un valle como una sola celda y no distingue el fondo con neblina de la ladera soleada.

**La diferencia es grande.** Con la data oficial del reto (febrero–junio de 2024), la regla de riesgo de roya da una **decisión distinta en el 36 % de los días** según se use el clima a 3 km (WRF) o el global: el global **no avisa en el 22,1 %** de los días y **da una falsa alarma en el 13,9 %**.

**Lo que cambia con Roya 3K:** el técnico sabe qué parcela revisar primero, si conviene aplicar un preventivo esta semana y en qué horas hay menos viento para hacerlo. El productor recibe el aviso en su celular.

## 3. ¿Cuál es la propuesta de valor del producto?

**El clima a 3 km convertido en una decisión de campo: qué chacra revisar, cuándo aplicar y cuándo no hace falta gastar.** El valor está en avisar a tiempo en los días que el pronóstico global pasa por alto (22,1 % de los días) y en ahorrar visitas y aplicaciones en sus falsas alarmas (13,9 %).

Un ejemplo real, del 14 al 18 de marzo de 2024 con la referencia WRF del reto:
- con el pronóstico global, el **39 %** de la zona aparecía con clima favorable para la roya; a 3 km, el **63 %**;
- de 5 parcelas, el global alertaba **2** y el de 3 km, **4**.

## 4. ¿Por qué tu producto es diferente a algo usual?

Una app de clima común muestra temperatura y lluvia a la resolución del modelo global. Roya 3K se diferencia en cuatro puntos:
1. **Resolución de chacra (3 km),** con nuestro modelo de downscaling sobre el GFS de hoy, gratis y en segundos, sin correr el WRF.
2. **Responde una decisión agronómica concreta** en vez de mostrar datos sueltos. Cruza el clima con la etapa del cultivo y con lo que el técnico ve en campo (lluvia o neblina, síntomas en la hoja).
3. **Muestra lo que cambia frente al pronóstico global.** La vista "Comparar con el GFS de 27 km" marca las falsas alarmas y las alertas que el global no ve.
4. **Llega al productor por WhatsApp** con un mensaje de texto liviano (menos de 1 KB), pensado para zonas con poca señal; el 88 % de los hogares rurales tiene celular (INEI 2025).

Además es **honesto con la incertidumbre:**
- da 4 niveles de riesgo en vez de un "sí o no";
- marca "revisar campo" cuando la humedad está dentro del margen de error del modelo;
- deja claro que indica clima favorable, no que diagnostica la enfermedad.

## 5. ¿Cómo usa el producto la salida de tu modelo?

1. **GFS:** el servidor descarga el pronóstico GFS actual de Open-Meteo con el script oficial `gfs_forecast.py` (17×13 puntos, 72 h previas + 5 días), con caché de 3 h.
2. **Modelo:** las **3 redes U-Net de producción de E276** (`models/`) lo llevan a la grilla de 3 km (70×35) hora por hora. En el servidor corren exportadas a **ONNX**, con los mismos pesos y resultados que PyTorch (diferencia máxima 0,00003), para entrar en un servidor gratuito (~340 MB de RAM).
3. **Riesgo:** a partir de la humedad y la temperatura a 3 km, se cuentan las horas seguidas favorables para la roya amarilla (humedad ≥ 90 % y 5–15 °C) y se clasifica cada celda y cada parcela en 4 niveles para 48 h, 72 h o 5 días. Con la temperatura se detectan descensos bruscos.
4. **Viento:** el viento a 10 m marca las franjas calmas para aplicar sin deriva y la dirección de dispersión desde los focos reportados.
5. **Recomendación:** una matriz combina el riesgo, la etapa del cultivo y la verificación en campo del técnico.
6. **Interfaz:**
   - mapa de riesgo;
   - comparación con la misma regla aplicada al GFS;
   - lista de parcelas por prioridad;
   - aviso de WhatsApp (enlace `wa.me`, sin API de pago).

   Como contexto externo se muestran los **avisos regionales de SENAMHI**, separados del pronóstico a 3 km.

## 6. Limitaciones y próximos pasos

**Limitaciones:**
- **La app no corre E276 completo.** Corre en vivo sus 3 redes U-Net; los expertos de estado, boosters y calibraciones de la mezcla completa no corren en tiempo real.
- **Margen de error:** en validación, el error en humedad es de ~8 % y el de viento de ~1,5 m/s, por eso el riesgo es gradual y no un "sí o no". El modelo imita al WRF, que también tiene su propio sesgo diario: ningún modelo basado solo en el GFS puede corregirlo.
- **Variables que no predice:** lluvia, radiación ni temperatura de la hoja; la app las pide como observación del técnico.
- **La regla de riesgo** usa umbrales de la literatura que hay que validar con especialistas locales (INIA).
- **La app indica clima favorable, no diagnostica la enfermedad.**
- **El servidor gratuito** se duerme sin uso y depende del límite gratuito de Open-Meteo.

**Próximos pasos:**
1. Un piloto con técnicos de Áncash, usando los registros de verificación en campo para medir aciertos frente al pronóstico global.
2. Calibrar los umbrales con INIA.
3. Avisos en quechua, revisados por hablantes de la zona.
4. Extender el mismo motor a otras enfermedades: la **rancha de la papa**, para decidir si fumigar esta semana (hasta 25 fumigaciones por campaña), y el **mildiu de la quinua**, donde el preventivo debe llegar antes del brote. También a **alertas de heladas**.
5. Correr la mezcla E276 completa por lotes en un servidor con más recursos.
