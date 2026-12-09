# Bitácora de experimentos · AlpaCoin

**Referencia aplicada: E203, 0.504417361 de *skill* en 439 horas de desarrollo.** Es el mayor agregado medido en esas filas y supera a E194 (0.501158284) en los cuatro bloques. El objetivo es superar **0.60**; **0.70** es la meta ambiciosa. El test oficial local no tiene etiquetas WRF.

Partimos del [`v5` de Leo](train/colab_v5_champion.ipynb). El **0.49081** es el puntaje público del envío original y se conserva como referencia histórica; su CSV permite comparar predicciones, no calcular *skill* local sin las etiquetas privadas. Los pesos de esa corrida se perdieron y los resultados de abajo corresponden a nuevas corridas o retrospectivas.

## Qué se considera un avance

- **Control común:** mismas fechas UTC, IDs, datos oficiales y métrica de Kaggle. Se mide *skill* global, RMSE de `RH`, `T`, `U`, `V` y el resultado por bloque. El global se calcula sobre los errores acumulados, no promediando los puntajes de cada bloque.
- **Separación temporal:** el WRF del bloque puntuado se excluye del ajuste del modelo, de la elección de época, y del aprendizaje de ponderaciones o correcciones. Los bloques ya consultados sirven para desarrollo; un nuevo candidato necesita una comprobación adicional con criterios fijados antes de ver el resultado.
- **Decisión de desarrollo desde E197:** aplicar el mayor *skill* global válido en las mismas 439 horas y reportar las regresiones por bloque y variable. Se conservan los criterios originales de cada experimento como registro histórico. La selección no acredita el puntaje del test.
- **Registro por iteración:** anotar el único cambio evaluado, la referencia, el rango temporal, el resultado global y por variable, el comando o artefacto, qué empeoró y si se conserva, repite o descarta.

**Continuidad:** al cerrar una iteración, registrar el resultado y arrancar la siguiente que la evidencia justifique. Si hay una corrida pendiente, avanzar con trabajo independiente y evitar duplicarla. La revisión automática cada 30 minutos sirve de respaldo hasta el cierre de la entrega; se detiene antes si el objetivo queda validado. No hace commits, pushes ni envíos a Kaggle.

## Resultados y decisiones

| ID | Cambio y comparación | Resultado | Decisión |
|---|---|---|---|
| E01 | Calibrar por celda la anomalía de GFS; 5 bloques, 518 horas | **0.38327** vs **0.35493** con corrección de sesgo y **−0.08769** con interpolación. Ganó 5/5, pero `RH` empeoró en dos bloques frente al sesgo corregido. | Conservar como diagnóstico, no como sustituto de `v5`. |
| E02 | Ejecutar los dos MOS originales de `v5` con un corte interno; mismas 518 horas | **0.41881** vs **0.38327** de GFS calibrado. Ganó 5/5 y bajó el RMSE global de las cuatro variables. | Usar MOS como control principal. |
| E03 | Pasar MOS de uno a cinco cortes internos; mismas 112 horas del 16 al 30 de junio | **0.45050** vs **0.42243**. Mejoraron `RH`, `T`, `U`, `V`; solo se midió en junio. | Conservar como referencia de junio. No extrapolar la ganancia a otros meses. |
| E04 | LightGBM nativo vs MOS, ambos con un corte interno; 112 horas de junio | **0.36215** vs **0.42243**. LightGBM tuvo mayor RMSE en las cuatro variables. | No usar LightGBM solo como reemplazo. Cualquier mezcla requiere una prueba separada. |
| E05 | Mezcla global MOS + GFS calibrado; pesos ajustados solo con bloques previos | En las 518 horas, incluyendo el bloque inicial sin corrección: **0.42825** vs **0.41881**. Solo ganó 2/4 bloques donde se aplicó y empeoró en junio. | Descartar como variante principal por inconsistencia. |
| E06 | Combinar pesos globales y por celda, más 25 % del sesgo residual anterior | Desarrollo: **0.40301 → 0.42323** en 439 horas, ganó 4/4. Abril adicional: **0.49905 → 0.51555** en 112 horas. Secuencia continua: **0.43219 → 0.44888** en 630 horas, ganó 5/6. | Conservar como candidato local. Faltan estabilidad y margen para alcanzar la meta. |
| E07 | Pasar de la corrección espacial a regresión *ridge* que cruza variables; 439 horas de desarrollo | **0.41146** global y **0.41724** con ajuste local/global, ambos debajo de **0.42323** de E06. | Descartar: más complejidad y menor *skill*. |
| E08 | Ajustar E06 solo con el último bloque en vez de acumular todo el historial; mismas 439 horas | **0.42472** vs **0.42323** global; en junio bajó de **0.42770** a **0.42544**. | No promover: ganancia global de solo **0.00149** con regresión en junio. |
| E09 | DirectConvNeXt original de Leo, un corte interno, junio separado (112 horas) | **0.42842** vs **0.42243** de MOS con un corte, y **0.45050** de MOS con cinco. Menor RMSE en `T,V` frente a MOS de un corte; mayor en `RH,U`. | Conservar como candidato complementario, no como reemplazo. Su checkpoint original no conserva los dos estados que produjeron esas predicciones. |
| E10 | Ponderar MOS por altitud y hora UTC, con ajuste previo al bloque y mezcla global como control | **0.41803 → 0.41957** en los cuatro bloques completados (406 horas). El quinto agotó el tiempo de ejecución. | No promover: mejora de solo **0.00154**. Se conservan los cuatro artefactos; no se da por evaluado junio. |
| E11 | Diagnóstico retrospectivo: mejor mezcla global por variable de cuatro referencias de junio, usando las etiquetas de junio | Incluso ajustada sobre las mismas 112 horas, dio **0.45321** vs **0.45050** de MOS de cinco cortes. | Descartar como candidato: usa etiquetas de evaluación. Sirve para ver que ajustar pesos globales de estas cuatro series aporta poco. |
| E12 | Especialista de viento de Leo, un corte interno, junio separado | *Skill* de viento **0.29469** frente a **0.27870** de MOS de un corte y **0.29834** de MOS de cinco. Menor RMSE `V` que ambos, pero mayor `U` que MOS de cinco. | Complementario: mantener `RH,T` de MOS; no reemplazar directamente su viento de cinco cortes. |
| E13 | Repetir la comparación de uno a cinco cortes internos de MOS en los cinco bloques de abril a junio | **0.41881 → 0.47151** en 518 horas. Ganó 5/5 y redujo las cuatro variables en cada bloque. | Adoptar MOS de cinco cortes como control principal en estos bloques. |
| E14 | Diagnosticar por altitud y variable el error del MOS de un corte interno en las 518 horas | *Skill* **0.37341 / 0.42096 / 0.44014** de menor a mayor altitud. RMSE normalizado `RH/T/U/V`: **0.416/0.494/0.654/0.760**. | Priorizar viento, en particular `V`, y revisar temperatura en celdas bajas. El diagnóstico no modifica predicciones. |
| E15 | Corregir solo `U,V` de MOS con una regresión de residuos por banda de altitud; historial previo, sin reajustar `RH,T` | **0.40301 → 0.40592** en 439 horas. Ganó 4/4 frente a MOS, pero E06 obtuvo **0.42323** y menor RMSE global de `U` y `V`. | No promover: mejora estable pero pequeña, inferior a la corrección espacial anterior. |
| E16 | Mezcla fija 50/50 de MOS y DirectConvNeXt en las 112 horas de junio, sin ajustar pesos | **0.44670** con MOS de un corte, y **0.45849** con MOS de cinco cortes, frente a **0.45050** de ese último solo. | Candidato de desarrollo. La mezcla con MOS de cinco cortes empeoró `RH`; confirmar en otros bloques antes de promover. |
| E17 | Entrenar DaySeq24h, la familia temporal del `v5` de Leo, con un corte interno | Tiempo agotado a los 60 minutos; dos épocas reportadas (último diagnóstico interno **0.36648**). | Sin predicciones externas ni comparación contra MOS. Aplazar el reintento mientras se completa E13. |
| E18 | Reemplazar o promediar solo `U,V` con el especialista en junio | Sustituir en MOS de cinco cortes bajó **0.45050 → 0.44867**; mezclar 50/50 subió a **0.45922**. Al agregarlo a E16, **0.45849 → 0.45870**. | La mezcla con MOS es más prometedora que la sustitución; sobre E16 el efecto es casi nulo. Resultado exploratorio en un bloque ya inspeccionado. |
| E19 | Comprobar la mezcla de las redes con MOS de un corte en un segundo bloque, 7–21 de abril | MOS **0.49905**; mezcla con Direct **0.51067**; con especialista **0.50759**; ambas mezclas **0.50980**. | Direct al 50 % mejora las cuatro variables, pero no alcanza **0.51555** de E06 en abril. Agregar el especialista a esa mezcla empeora levemente el agregado. |
| E20 | Remuestrear días completos de junio para estimar la variación de la diferencia frente a MOS de cinco cortes | Intervalos centrales del 95 %: **[+0.00198, +0.01416]** para E16 y **[+0.00473, +0.01292]** para E18 al 50 %. | La mejora no depende de un solo día de junio. El remuestreo no acredita generalización a otro período. |
| E21 | Ampliar las interacciones diurnas del MOS local con memoria de `U,V` (72 y 168 h) y viento–terreno a `t−1` y `t+1`. | **0.37307 → 0.37459** en 216 horas. Mejoró `RH,U` en el agregado; empeoraron `T,V`. | No promover: ganancia de **0.00152** y no redujo el error de `V`, la variable prioritaria. |
| E22 | Probar DaySeq24h en 7–21 de abril como segunda medición temporal | Tiempo agotado a los 60 minutos; cuatro épocas reportadas (último diagnóstico interno **0.46764**). | Sin predicciones externas. No interpretar los tiempos como evidencia a favor o en contra del modelo. |
| E23 | Mezclar al 50 % DirectConvNeXt y el MOS corregido E06, en abril y junio | Abril **0.51555 → 0.51618**; junio **0.42770 → 0.44703**. El empeoramiento en `T` en abril y `RH` en junio acompaña la mejora global. | Mantener como comparación exploratoria: casi nula en abril y no supera el MOS de cinco cortes de junio. |
| E24 | Limitar MOS a los 60 días previos para probar sensibilidad al cambio de régimen entre estaciones. | **0.37307 → 0.37517** en 216 horas; ganó 1/2. Mejoraron `U,V` y empeoraron `RH,T` en el agregado. | No promover como reemplazo: la ganancia modesta depende del período. |
| E25 | Entrenar MOS sobre residuo de GFS interpolado con sesgo horario corregido, en vez de residuo sobre climatología WRF. | **0.37307 → 0.38991** en 216 horas. Ganó 2/2 con menor RMSE en las cuatro variables de cada bloque. | Repetir con cinco cortes, cuyo control obtuvo **0.46395** en esas mismas horas. |
| E26 | Ajustar la mitad del término de sesgo de E06 según situaciones GFS análogas en bloques anteriores. | **0.42323 → 0.42964** en 439 horas (4/4 bloques); **0.44888 → 0.45459** en la secuencia continua de 630 horas (6/6). | Conservar como candidato de desarrollo. Las cuatro variables mejoran en el agregado; mayo 5–19 todavía pierde por poco frente a MOS sin corregir. |
| E27 | Usar solo análogos en el término de sesgo de E26, manteniendo el mismo peso total del término (25 %). | **0.45459 → 0.45911** en 630 horas; ganó 6/6 frente a E26 y frente a MOS, con menor RMSE agregado en las cuatro variables. | Preferir a E26 para la siguiente comparación amplia. Los bloques son de desarrollo; no confirma la meta. |
| E28 | Dar a la corrección por análogos el 50 % del residuo estimado, frente al 25 % de E27. | **0.45911 → 0.46547** en 630 horas, ganó 5/6 y bajó los cuatro RMSE agregados. | Conservar para comparar con MOS de cinco cortes cuando estén los artefactos. Empeoró en el bloque de 112 horas del 7–21 abr. |
| E29 | Añadir la evolución de `U,V` durante las tres horas anteriores a la distancia que selecciona análogos de E28. | **0.46547 → 0.46482** en 630 horas; ganó 2/6 y el RMSE de `V` pasó de **1.47438 a 1.47724**. | No incorporar: cambio pequeño y desfavorable en el agregado. |
| E30 | Aplicar la corrección fija de E28 al MOS de cinco cortes de E13. | **0.46019 → 0.47009** en 439 horas, ganó 4/4. E06 dio **0.46238** en el mismo control. | Transferencia positiva del sesgo de análogos; `RH` empeoró en los dos bloques de junio frente al MOS sin corregir. |
| E31 | Calcular el residuo de cada análogo después de aplicar la mezcla MOS/GFS de su bloque, en vez de calcularlo contra MOS puro. | **0.46547 → 0.46663** en 630 horas: ganó tres bloques, perdió dos y empató uno. Bajaron los cuatro RMSE agregados. | Mantener E28 por estabilidad: **+0.00116** global y retroceso en los dos bloques de junio. |
| E32 | Agregar a E28 un candidato de análogos que usa todo el historial oficial previo de WRF, a partir de diferencias `WRF − GFS interpolado`. | **0.46547 → 0.47073** en 630 horas (4/6), con menor RMSE global en las cuatro variables; el candidato aislado obtuvo **0.42630**. | Conservar el ensamble de peso fijo como candidato de desarrollo. Pierde por poco del 21 abr al 19 may en ambos bloques. |
| E33 | Evaluar si el ensamble E32 sigue aportando con MOS de cinco cortes. | **0.47009 → 0.47162** en 439 horas; ganó 3/4. Mejoraron `RH,U,V` en el agregado, empeoró `T`. | Aporte marginal; conservar E30 como candidato más simple y E33 como variante. |
| E34 | Repetir E25 con cinco cortes internos y comparar con E13. | **0.46395 → 0.46747** en 216 horas; ganó solo el primer bloque. El RMSE agregado bajó en `RH,U` y subió en `T,V`. | No sustituir E13 directamente. La diferencia por variable justifica medir una mezcla fija en los cinco bloques. |
| E35 | Buscar los análogos GFS del componente independiente de E33 por anomalía horaria en vez de por campo absoluto. | **0.47162 → 0.47036** en 439 horas. Dos ganancias de menos de **0.0001** y dos pérdidas en junio. | Descartar: leve mejora global en `RH`, pero `T,U,V` empeoran y el resultado prácticamente empata con E30 (**0.47009**). |
| E36 | Promediar al 50 % E13 y E34, sin ajustar los pesos. | **0.47151 → 0.47509** en 518 horas. Ganó 4/5 y bajó los cuatro RMSE globales. E34 solo obtuvo **0.47044**. | Conservar como candidato de desarrollo. El bloque de abril fue un empate práctico (**−0.00002** aproximadamente). |
| E37 | Aplicar el sesgo de análogos fijo de E30 al promedio E36. | **0.46432 → 0.47268** en 439 horas (4/4). En la misma comparación, E30 obtuvo **0.47009** y E33 **0.47162**. | Conservar como candidato de desarrollo. Baja los cuatro RMSE agregados frente a E30, pero el sesgo de análogos empeora `RH` en ambos bloques de junio frente a E36. |
| E38 | Aumentar los cortes internos de MOS nativo de cinco a nueve, manteniendo entradas y regla de ensamble. | **0.46395 → 0.46564** en 216 horas; ganó 1/2 y empeoró `RH` en el agregado. | Mantener cinco cortes: la ganancia es pequeña para cuatro ajustes adicionales por bloque. |
| E39 | Mezclar E37 con el componente independiente de GFS de E33 al 25 % fijo. | **0.47268 → 0.47120** en 439 horas; ganó 1/4. `RH,V` mejoraron ligeramente; `T,U` empeoraron. | Descartar para E37. El mismo componente ayudó al control más sencillo en E33. |
| E40 | Reducir de 14 a 7 días el bloque de validación interno de MOS de cinco cortes. | **0.47151 → 0.47339** en 518 horas; ganó 3/5 y mejoró los cuatro RMSE agregados, aunque `U` casi no cambió. | Conservar como referencia de desarrollo para probar nuevas entradas. Las dos pérdidas fueron menores que **0.0006**. |
| E41 | Dar al MOS local las cuatro derivadas espaciales de `U,V` de GFS interpoladas hacia la malla WRF. | **0.46854 → 0.46905** en 216 horas; ganó 2/2, con mejoras pequeñas en los cuatro RMSE globales. | No promover. El aporte de **0.00052** es marginal; `RH` empeoró ligeramente en el segundo bloque. |
| E42 | Aplicar la corrección por análogos de E30 a MOS de siete días (E40). | **0.46215 → 0.46973** en 439 horas, ganó 3/4 y bajó los cuatro RMSE agregados. | No reemplazar E37 (**0.47268**) ni E30 (**0.47009**) en la misma comparación. Empeoró al inicio de junio. |
| E43 | Agregar DirectConvNeXt nativo al control E36 con una mezcla fija **75 % E36 / 25 % Direct**. | **0.46415 → 0.46635** en 328 horas. Ganó 2/3; `T,U,V` mejoraron en el agregado y `RH` empeoró ligeramente. | Mantener E36 como control. Direct solo dio **0.38893** y la mezcla mejora poco; el retroceso de fines de mayo exige mejorar el componente neuronal. |
| E44 | Ajustar por separado el viento suave y el detalle local de E36, conservando su climatología horaria. | **0.46432 → 0.46412** en 439 horas; ganó 1/4. Empeoraron ligeramente ambos RMSE agregados de viento. | Descartar: efecto casi nulo y desfavorable. `RH,T` se mantuvieron iguales. |
| E45 | Reentrenar DirectConvNeXt dando más peso a las filas recientes según la opción nativa `recency_power=1`. | Direct solo **0.37000 → 0.37137** en 216 horas (1/2); la mezcla con E36 bajó **0.46910 → 0.46863**. | No promover: mejora pequeña del modelo aislado, menor *skill* de la mezcla y mayor error de `V`. |
| E46 | Corregir la presión de vapor en E37 y convertirla a `RH` con la temperatura final del mismo modelo. | **0.47268 → 0.47225** en 439 horas; RMSE de `RH` **9.40580 → 9.44876 pp**. `T,U,V` no cambiaron. | Descartar. Dos ganancias prácticamente nulas y dos regresiones, incluida la segunda mitad de junio. |
| E47 | Retomar DaySeq24h nativo como candidato complementario, en una corrida aislada del 16 jun al 1 jul. | Agotó dos horas tras reportar 12 épocas; no produjo predicciones para las 112 horas externas. El mejor diagnóstico interno reportado fue **0.45378**. | No relanzar la misma configuración. El límite de tiempo impidió medir la calidad externa. |
| E48 | Ajustar por variable la fuerza del sesgo por análogos de E37 con predicciones previas fuera de muestra. | **0.47268 → 0.47255** en 439 horas; ganó dos bloques, perdió uno y empató el primero. | Mantener la fuerza fija de E37. `RH` bajó apenas, y los otros tres RMSE subieron. |
| E49 | Ajustar el viento del MOS local en componentes paralela y perpendicular al flujo GFS. | **0.46854 → 0.46598** en 216 horas; perdió ambos bloques y subieron los dos RMSE de viento. | Descartar. `RH,T` quedaron idénticos; el ensamble redujo el peso del MOS local para ambos componentes. |
| E50 | Sumar el especialista de viento nativo a E36 con **25 %** fijo solo en `U,V`. | **0.46415 → 0.46625** en 328 horas; ganó 2/3. `RH,T` no cambiaron y bajaron los RMSE agregados de `U,V`. | Similar a E43 (**0.46635**), pero el especialista solo fue claramente inferior en viento. Mejorar el especialista antes de ampliar la mezcla. |
| E51 | Incorporar la media GFS de las últimas 24 h en la distancia entre análogos de E37. | **0.47268 → 0.47261** en 439 horas; ganó ambos bloques de mayo y perdió ambos de junio. | No incorporar: efecto global casi nulo con caída en junio y mayor RMSE agregado de `V`. |
| E52 | Cambiar solo el anclaje residual del especialista de viento: GFS interpolado con sesgo horario previo en vez de climatología WRF. | En 216 horas, *skill* de viento aislado **0.25446 → 0.25439** y *skill* de la mezcla al 25 % **0.46963 → 0.46959**. | No promover. `U` mejora pero `V` empeora; ambas mezclas siguen por debajo de E36 (**0.46996**). |
| E53 | Dar mayor peso a las componentes principales de mayor varianza en el kernel de MOS. | **0.46854 → 0.46905** en 216 horas; ganó 1/2. Mejoró `RH`; empeoraron `T,U,V` en el agregado. | No promover: la mejora global es marginal y la pérdida de `V` fue mayor a inicios de junio. |
| E54 | Aprender una corrección espacial compartida para `U,V` de E36 usando su vecindad de 3×3. | **0.46432 → 0.46449** en 439 horas; ganó los cuatro bloques, pero el mayor avance fue inferior a **0.0004**. | No promover: cambios casi nulos. `RH,T` quedaron idénticos. |
| E55 | Promediar DirectConvNeXt de dos cortes internos, en vez de usar el último solo. | La mezcla con E36 subió **0.47509 → 0.48264** en 518 horas, con 5/5 victorias y los cuatro RMSE agregados menores. | Conservar como candidato de desarrollo. Direct solo dio **0.46195** en esas mismas horas. |
| E56 | Cambiar E36 por E37 (el mismo MOS con corrección por análogos) en la mezcla fija de E55. | **0.48168** en 439 horas, frente a **0.47268** de E37 y **0.47240** de E55 en el mismo tramo. Mejoró los cuatro RMSE frente a ambos controles. | Conservar como candidato de desarrollo; las 439 horas ya se usaron para desarrollo y no certifican el objetivo. |
| E57 | Escalar DirectConvNeXt de dos a cinco cortes, como en el `v5` nativo. | Direct aislado **0.44754 → 0.45162** en 216 horas. La mezcla corregida bajó **0.49032 → 0.48816** y perdió 2/2. | Mantener dos cortes: el menor error de viento del Direct aislado no se trasladó a E56. |
| E58 | Aprender por variable el peso de Direct en E56, usando únicamente predicciones de bloques anteriores. | **0.48168 → 0.48230** en 439 horas. Mejoró los tres bloques donde se aplicó; el primero usó los pesos de E56. | No promover: la ganancia de **0.00062** es marginal; empeoró ligeramente `RH` y `T` prácticamente no cambió. |
| E59 | Medir el margen máximo de una mezcla convexa global por variable entre E37 y Direct de dos cortes, como diagnóstico retrospectivo. | **0.48168 → 0.48288** incluso ajustando sobre las mismas 439 horas. Los pesos no se guardaron ni se usan para predecir. | Priorizar modelos que reduzcan error de viento; retocar pesos de estas dos series aportaría como máximo **0.00120** en este conjunto. |
| E60 | Promediar dos cortes internos del especialista de viento nativo, en lugar de un único corte. | En 518 horas, la mezcla con E36 subió **0.47509 → 0.48064** y ganó 5/5. El *skill* de viento pasó de **0.34479 a 0.35588**. | Conservar como fuente complementaria de viento, con 25 % fijo en `U,V` y `RH,T` de E36. |
| E61 | Probar si suavizar `U,V` de E56 a ±3 h reduce el error de fase sin retocar `RH,T`. | **0.48168 → 0.48165** en 439 horas. El peso aprendido de los vecinos no superó **3.8 %**. | Descartar: efecto casi nulo y ambos RMSE de viento aumentaron ligeramente. |
| E62 | Añadir el especialista de dos cortes al mejor candidato corregido, E56, con 25 % fijo en `U,V`. | **0.48168 → 0.48400** en 439 horas, ganó 4/4; el primero fue un empate práctico. `RH,T` no cambian. | Mantener como candidato corregido. Revisar la regresión de `V` en 5–19 may. |
| E63 | Estimar la variación de la mejora de E56 frente a E37 con remuestreo pareado de tramos de tres días. | Intervalo central del 95 % del delta: **+0.00698 a +0.01100** en las 439 horas ya puntuadas; los cuatro intervalos de cambio de RMSE quedaron debajo de cero. | La mejora de E56 no depende de un único episodio de tres días en estas fechas. Sigue siendo evidencia de desarrollo. |
| E64 | Entrenar el especialista de dos cortes con solo el RMSE normalizado de `U,V`, retirando la penalización de rapidez. | *Skill* de viento **0.35665 → 0.35280**. La mezcla bajó **0.49343 → 0.49264** en 216 horas. | Mantener la penalización original. `U,V` mejoraron ligeramente en mayo y empeoraron a inicios de junio. |
| E65 | Reducir el solapamiento de ventanas de entrenamiento de DaySeq24h: empezar una ventana cada 6 h en lugar de cada 3 h. | Primer pronóstico DaySeq completo: **0.37364** en 104 horas. La mezcla bajó **0.49244 → 0.48227** y empeoró los cuatro RMSE. | No incorporar esta variante de un corte. El cambio permitió medirla; todavía no hay comparación externa de 3 h contra 6 h. |
| E66 | Auditar la cobertura de etiquetas y fijar de antemano una comprobación temporal adicional. | `train.npz` tiene 980 horas puntuables; de ellas, 88 corresponden al 10–24 mar, un bloque que no se puntuó en esta bitácora. `test.npz` tiene 264 horas y no contiene WRF. | Reservar 10–24 mar para una comprobación única de transferencia si hay un candidato sólido; no usarla para ajustar ni como evidencia independiente de julio. |
| E67 | Promediar DaySeq de dos cortes internos con ventanas de entrenamiento cada 6 h. | DaySeq solo **0.37364 → 0.44584** en 104 horas. La mezcla llegó a **0.49040**, debajo de **0.49244** de E62. | No ampliar DaySeq: la mezcla sigue empeorando los cuatro RMSE frente a E62. |
| E68 | Seleccionar análogos de viento por franja de latitud, en lugar de usar los mismos para toda la malla. | **0.48400 → 0.48388** en 439 horas. Ganó 1/4 y subieron los dos RMSE agregados de viento. | Conservar los análogos de dominio completo de E62. |
| E69 | Corregir residuos de `U,V` de E62 según los cambios regionales de viento GFS de las últimas 3 y 12 h. | **0.48400 → 0.48411** en 439 horas. Ganó dos bloques, perdió uno y empató el de arranque. | No incorporar: el avance agregado fue de solo **0.00011**, con retroceso en ambos componentes de viento a inicios de junio. |
| E70 | Entrenar DirectConvNeXt de dos cortes alrededor de un anclaje de viento que incluya la mitad de la anomalía GFS horaria. | Direct solo **0.44754 → 0.45402** en 216 horas. La mezcla E55 quedó prácticamente igual (**0.47969 → 0.47974**) y E62 bajó **0.49343 → 0.49320**. | Mantener Direct nativo en el ensamble: empeora `V` en ambas mezclas y el avance no se repite por bloque. |
| E71 | Medir el LightGBM nativo de cinco cortes, frente a uno, en la segunda mitad de junio. | LightGBM aislado **0.36215 → 0.39680** en 112 horas. La mezcla logró **0.46513**, frente a **0.47419** de E62; empeoraron los cuatro RMSE. | No agregar LightGBM al ensamble con esta configuración. |
| E72 | Sustituir el anclaje de viento de WindSpecialist por una climatología con semivida de 30 días en cada corte de entrenamiento. | *Skill* de viento **0.35665 → 0.35414**; mezcla sobre E62 **0.49343 → 0.49258** en 216 horas. | Mantener la climatología original. La mejora de mayo se revirtió a principios de junio. |
| E73 | Medir qué fracción del error de viento de E62 es un sesgo espacial uniforme o suave. | Incluso ajustando con el WRF de cada hora, el *skill* en 439 horas pasa de **0.48400** a **0.48902** con el sesgo uniforme y a **0.49754** con el suave. | Una corrección de ese tipo es insuficiente; priorizar errores espaciales que no explica esta base. |
| E74 | Agregar a WindSpecialist una penalización por errores de diferencias entre celdas WRF vecinas, solo en `U,V`. | *Skill* de viento **0.35665 → 0.35381**; la mezcla E62 bajó **0.49343 → 0.49262** en 216 horas. El RMSE de las diferencias también empeoró. | Mantener la pérdida original. |
| E75 | Duplicar el alcance de las dos convoluciones dilatadas de WindSpecialist sin sumar parámetros. | *Skill* de viento **0.35665 → 0.35359**; la mezcla E62 bajó **0.49343 → 0.49258** en 216 horas. | Conservar el alcance original: el avance de mayo no se trasladó a junio. |
| E76 | Corregir desfases de `U,V` de E62 con la diferencia temporal centrada de sus predicciones. | **0.48400 → 0.48412** en 439 horas; todos los desplazamientos estimados fueron menores a 12 minutos. | No incorporar: el avance fue marginal y requiere disponer de predicciones vecinas. |
| E77 | Usar promedios GFS de 24, 72 y 168 h que terminen en la hora objetivo, en lugar de centrarlos en ella. | Tras recuperar la corrida, *skill* de viento **0.35665 → 0.34760** y mezcla E62 **0.49343 → 0.49209** en 216 horas. | Mantener los promedios centrados en esta evaluación histórica: retroceso en junio y en los dos RMSE de viento agregados. |
| E78 | Seleccionar modos GFS por su covarianza con las anomalías de viento WRF, en lugar de por su varianza GFS. | **0.45442 → 0.45702** frente a PCA en 439 horas, ganó 4/4. La mejor mezcla obtuvo **0.48154**, debajo de **0.48400** de E62. | La representación supervisada ayuda al modelo reducido, pero su viento no complementa suficientemente a E62. |
| E79 | Ajustar cuánto aporta WindSpecialist según la rapidez media del viento GFS del instante. | **0.48400 → 0.48393** en 439 horas; ganó un bloque, perdió dos y empató el de arranque. | Mantener el 25 % fijo. El tercil de viento alto sigue concentrando el mayor error de `V`. |
| E80 | Ponderar el error de `V` al entrenar WindSpecialist en el tercil superior de rapidez GFS. | *Skill* de viento **0.35665 → 0.35162**; mezcla E62 **0.49343 → 0.49227**. En las 78 horas de viento alto, el RMSE `V` de la mezcla también subió. | Mantener la pérdida original. |
| E81 | Promediar tres cortes internos del especialista original en lugar de dos. | Viento aislado **0.35665 → 0.36173** en 216 horas; E62 **0.49343 → 0.49302**. | Mantener dos cortes en la mezcla: la ganancia de mayo no se repitió a inicios de junio. |
| E82 | Separar el error de viento de E56 y E62 por escala espacial con una transformada discreta de coseno. | E62 redujo error a ambas escalas en 439 horas; los modos grandes explicaron **62 %** de la mejora de `U` y **67 %** de la de `V`. | Aproximadamente la mitad del error restante está a cada escala. Un cambio centrado en una sola escala tiene margen limitado. |
| E83 | Reducir el ancho base de DirectConvNeXt de 64 a 48 canales, con dos cortes. | Direct aislado **0.44754 → 0.44111**, E55 **0.47969 → 0.47844**, E62 **0.49343 → 0.49255** en 216 horas. | Mantener ancho 64 para el ensamble; la variante estrecha mejoró `RH` en el agregado pero empeoró `T,U,V`. |
| E84 | Corregir el ciclo diurno de los residuos de `RH,T` de E62 con dos armónicos UTC por celda. | **0.48400 → 0.48443** en 439 horas, mejoró los tres bloques corregidos. | Ganancia pequeña; subió `RH` al final de junio. Mantener E62 como control y registrar la señal diurna. |
| E85 | Reducir la validación interna del MOS anclado a GFS de 14 a 7 días, manteniendo cinco cortes. | Promedio de anclajes **0.47509 → 0.47694** en 518 horas, ganó 3/5. Con los componentes de E62: **0.48400 → 0.48489** en 439 horas, ganó 2/4. | Conservar como variante de desarrollo, sin sustituir E62: retrocede en mayo temprano y junio tardío con la corrección completa. |
| E86 | Suministrar al MOS el contexto GFS disponible más allá del final del bloque evaluado. | La media pasó de **0.47493 a 0.47485** en 216 horas y **0.46586 → 0.46550** en las 48 horas de borde. | No incorporar: el único cambio está en las 84 h finales y no beneficia el *skill* agregado. |
| E87 | Agregar deformación normal y cortante del viento GFS como entradas regionales del MOS anclado. | GFS aislado **0.47218 → 0.47239** y mezcla **0.47493 → 0.47503** en 216 horas. | No incorporar por un avance de solo **0.00010** en la mezcla. |
| E88 | Comparar la cobertura GFS de fines de junio y del test oficial sin etiquetas. | **44 de 264 horas** de test superan el percentil 90 de distancia de fines de junio a la referencia anterior. | Las entradas de julio–agosto difieren de las de desarrollo; la auditoría no estima el *skill* de esos meses. |
| E89 | Limitar a 60 días el historial de entrenamiento del MOS GFS de cinco cortes de siete días. | Mezcla MOS de siete días **0.47694 → 0.48102** en 518 horas (4/5); ensamble corregido **0.48400 → 0.48610** frente a E62 en 439 horas (3/4). | Conservar como candidato de desarrollo: redujo los cuatro RMSE agregados, pero el ensamble empeoró a principios de mayo. |
| E90 | Reducir del 50 % al 25 % la fuerza del sesgo de análogos sobre la nueva base E89. | El ensamble bajó **0.48610 → 0.48360** en 439 horas y perdió los cuatro bloques; el MOS corregido aislado subió de **0.47435 a 0.47471**. | Mantener 50 % para el ensamble. La fuerza que da un buen MOS aislado no siempre favorece la mezcla. |
| E91 | Limitar también a 60 días el historial del MOS WRF de E89. | MOS WRF **0.46854 → 0.46747**, mezcla **0.48072 → 0.47657** en 216 horas. | Mantener todo el historial para la rama WRF; recortar las dos ramas empeora los cuatro RMSE de la mezcla. |
| E92 | Añadir cambio de rapidez y giro del viento GFS en seis horas a la rama reciente de E89. | GFS aislado **0.47491 → 0.47498**; mezcla **0.48072 → 0.48074** en 216 horas. | Cambio prácticamente nulo. No incorporar ni ampliar. |
| E93 | Limitar a 60 días el historial de DirectConvNeXt de dos cortes. | Direct aislado **0.44754 → 0.39070**, ensamble corregido **0.49769 → 0.49023** en 216 horas. | Mantener el historial completo: retrocedieron ambos bloques y los cuatro RMSE. |
| E94 | Reducir a la mitad la anomalía GFS que alimenta el anclaje reciente del MOS de E89. | GFS aislado **0.47491 → 0.47462** y mezcla **0.48072 → 0.47757** en 216 horas. | Mantener el anclaje completo: perdió ambos bloques en mezcla y empeoraron `RH,T,U` agregados. |
| E95 | Ponderar las ramas kernel y local del MOS GFS reciente por altitud y hora UTC. | Mezcla sin corregir **0.48102 → 0.48188** en 518 horas (5/5); ensamble corregido **0.48610 → 0.48664** en 439 horas (4/4). | Conservar como candidato de desarrollo por consistencia; los cuatro RMSE agregados bajan. |
| E96 | Aplicar la estratificación también al MOS WRF de historial completo. | WRF aislado **0.46854 → 0.46830**; la media **0.48211 → 0.48214** en 216 horas. | No incorporar por un efecto prácticamente nulo: solo mejoró `T` en el agregado. |
| E97 | Medir cuánto varían las diferencias E95–E89 y E95–E62 con el remuestreo temporal de E63. | Intervalos centrales del 95 %: E95−E89 **[+0.00044, +0.00063]** y E95−E62 **[+0.00217, +0.00325]**. | La ganancia es pequeña y persiste bajo el remuestreo de estas fechas. No se considera confirmación independiente. |
| E98 | Estimar por celda qué fracción de la anomalía GFS conservar en el anclaje del MOS reciente. | GFS aislado **0.47706 → 0.47925**; mezcla **0.48211 → 0.48199** en 216 horas. | Mantener el anclaje completo en la mezcla. La mejora en `T,U,V` no compensó el mayor error de `RH`. |
| E99 | Ampliar de 24 a 48 los modos regionales que recibe la regresión local de MOS GFS reciente. | GFS aislado **0.47706 → 0.47740**; mezcla **0.48211 → 0.48234** en 216 horas, ganó solo junio. | Mantener 24 modos: la ganancia es marginal y `RH,U` empeoraron en el agregado de la mezcla. |
| E100 | Elegir los análogos del ensamble E95 por similitud del pronóstico MOS local, en vez de los campos GFS gruesos. | **0.48664 → 0.48705** en 439 horas; ganó 3/4 pero empeoraron los dos RMSE agregados de viento. | Mantener E95 como control: el margen es pequeño y el último bloque pierde **0.00097**. |
| E101 | Reprobar el anclaje GFS del especialista de viento con dos cortes internos. | *Skill* de viento **0.35665 → 0.35140**; ensamble corregido **0.49834 → 0.49784** en 216 horas. | Mantener el especialista nativo. Junio pierde y suben ambos errores de viento agregados. |
| E102 | Dar a la rama local del MOS GFS reciente la autoadvección de `U,V`. | GFS aislado **0.47706 → 0.47741**; media **0.48211 → 0.48228** en 216 horas. | Ganó los dos bloques y bajaron los cuatro RMSE, pero el margen es demasiado pequeño para ampliar. |
| E103 | Sustituir la incidencia solar de equinoccio por la de la fecha real en el MOS local. | GFS aislado **0.477059 → 0.477052**; mezcla **0.482108 → 0.482102** en 216 horas. | Efecto prácticamente nulo. Mantener las columnas de equinoccio. |
| E104 | Reducir la similitud no lineal del kernel MOS GFS entre horas opuestas del día. | GFS aislado **0.47706 → 0.47782**; mezcla **0.48211 → 0.48225** en 216 horas. | No ampliar. La mezcla ganó ambos bloques por poco; `RH,U` agregados empeoraron. |
| E105 | Entrenar las dos regresiones del MOS GFS reciente solo sobre las horas puntuables. | Mezcla **0.48188 → 0.48130** en 518 horas; ensamble corregido **0.48664 → 0.48644** en 439 horas. | Mantener el ajuste horario: la ganancia del piloto se revirtió al añadir los otros bloques. |
| E106 | Dar prioridad a las celdas GFS próximas al dominio WRF en los modos del kernel MOS. | Media **0.48188 → 0.48358** en 518 horas (5/5); ensamble corregido **0.48664 → 0.48768** en 439 horas (4/4). | Conservar como candidato de desarrollo: bajan los cuatro RMSE agregados. |
| E107 | Aplicar el peso espacial de E106 al kernel del MOS WRF con historial completo. | Media **0.48358 → 0.48528** en 518 horas (5/5); ensamble corregido **0.48768 → 0.48870** en 439 horas (4/4). | Conservar como candidato de desarrollo; bajaron los cuatro RMSE agregados. |
| E108 | Aplicar la misma ponderación a los modos regionales de la regresión local del MOS GFS. | GFS aislado **0.48095 → 0.48155**; mezcla **0.48563 → 0.48585** en 216 horas. | Ganó los dos bloques, pero el avance de la mezcla fue demasiado pequeño para ampliar. |
| E109 | Dar prioridad al GFS cercano al dominio WRF también al elegir los análogos de E107. | **0.48870 → 0.48891** en 439 horas, ganó 2/4. | Mantener la distancia original: el aumento es pequeño y el último bloque pierde. |
| E110 | Reducir de 1° a 0.6° la escala espacial del kernel GFS de E107. | GFS aislado **0.48095 → 0.48192**; mezcla **0.48563 → 0.48591** en 216 horas. | Mantener 1°: la ganancia en la mezcla es pequeña y el RMSE de `T` sube levemente. |
| E111 | Restaurar historial completo para el MOS GFS con kernel espacial. | GFS aislado **0.48095 → 0.47759**; mezcla **0.48563 → 0.47937** en 216 horas. | Mantener 60 días: empeoraron ambos bloques y los cuatro RMSE agregados de la mezcla. |
| E112 | Incorporar al MOS local la advección GFS de temperatura y humedad. | GFS **0.48095 → 0.48132**; mezcla **0.48563 → 0.48582** en 216 horas. | Bajo impacto, aunque ganó los dos bloques y redujo los cuatro RMSE agregados. No ampliar. |
| E113 | Ponderar observaciones recientes al ajustar DirectConvNeXt de dos cortes, sin recortar su historial. | Direct **0.44754 → 0.44522**; ensamble corregido **0.50023 → 0.49951** en 216 horas. | Mantener el ajuste uniforme: el ensamble pierde ambos bloques y empeoran los RMSE de `T,U,V`. |
| E114 | Descomponer el error de viento de E107 en las direcciones paralela y transversal al GFS. | En `0.5–4 m/s`, el componente paralelo explica **53 %** del error cuadrático de viento; por encima de `4 m/s` explica **49 %** y varía entre bloques. | No concentrar el ajuste en una sola dirección: ambas contribuyen sustancialmente. |
| E115 | Añadir el GFS de la misma hora del día anterior a los modos regionales del MOS GFS. | GFS aislado **0.48095 → 0.48115**; mezcla **0.48563 → 0.48582** en 216 horas. | No ampliar: la ganancia de mayo se revirtió en junio y `T,U` empeoraron en el agregado de la mezcla. |
| E116 | Elegir regularizaciones distintas para escalas grandes y pequeñas de `U,V` en el kernel MOS GFS. | GFS aislado **0.48095 → 0.48149**; mezcla **0.48563 → 0.48584** en 216 horas. | Ganaron los dos bloques y mejoró el viento, con efecto marginal en el ensamble. No ampliar. |
| E117 | Acortar de 60 a 45 días el historial efectivo del MOS GFS con peso espacial. | GFS aislado **0.48095 → 0.47589**; mezcla **0.48563 → 0.48551** en 216 horas. | Mantener 60 días: el modelo aislado perdió ambos bloques y la mezcla quedó prácticamente empatada. |
| E118 | Reducir de siete a cinco días las cinco validaciones internas del MOS WRF espacial. | Media **0.48528 → 0.48596** en 518 horas (4/5); ensamble corregido **0.48870 → 0.48916** en 439 horas (4/4). | Conservar como candidato de desarrollo: los cuatro RMSE agregados bajaron, aunque el bloque de arranque quedó prácticamente empatado. |
| E119 | Reducir también a cinco días las validaciones internas del MOS GFS reciente. | GFS aislado **0.48095 → 0.48180**; mezcla **0.48634 → 0.48670** en 216 horas. | Mantener siete días en GFS: la mejora de la mezcla fue pequeña y aumentó el RMSE agregado de `RH`. |
| E120 | Agregar términos cuadráticos locales de las anomalías GFS a la hora objetivo. | Media **0.48596 → 0.48653** en 518 horas (5/5); ensamble corregido **0.48916 → 0.48959** en 439 horas (4/4). | Conservar como candidato de desarrollo. Bajaron `RH,T,U`; `V` subió levemente. |
| E121 | Aplicar los términos cuadráticos locales también al MOS WRF de cinco días. | WRF aislado **0.47342 → 0.47464**; media **0.48712 → 0.48721** en 216 horas. | Mantener el WRF original de E120: margen casi nulo, solo ganó junio y empeoró `V` en el agregado. |
| E122 | Ajustar la humedad local del MOS GFS como presión de vapor, con conversión final a `RH`. | GFS **0.48125 → 0.48114**; mezcla **0.48712 → 0.48707** en 216 horas. | Mantener el ajuste directo de `RH`. Mayo pierde y junio gana; `T,U,V` quedaron idénticos. |
| E123 | Penalizar los errores de gradientes espaciales de las cuatro variables en DirectConvNeXt de dos cortes. | Direct **0.44754 → 0.44748**; ensamble corregido **0.50123 → 0.50131** en 216 horas. | Mantener Direct nativo: mejoran los gradientes, con efecto prácticamente nulo en el ensamble. |
| E124 | Medir la estabilidad de las ganancias de E120 frente a E107 y E62. | Intervalos centrales del 95 %: E120−E107 **[+0.00072, +0.00109]** y E120−E62 **[+0.00487, +0.00644]**. | Ganancias consistentes bajo remuestreo de desarrollo; no equivalen a una prueba en otras fechas. |
| E125 | Ajustar dos kernels MOS con centros GFS al norte y sur del dominio WRF. | GFS aislado **0.48125 → 0.48173**; media **0.48712 → 0.48728** en 216 horas. | Conservar un centro: la mezcla perdió mayo, empeoró `RH` agregado y apenas ganó en total. |
| E126 | Ampliar de 64 a 80 canales el ancho base de DirectConvNeXt de dos cortes. | Direct aislado **0.46195 → 0.46578** en 518 horas; ensamble corregido **0.48959 → 0.49031** en 439 horas (3/4). | Conservar como candidato de desarrollo: mejora los cuatro RMSE agregados del ensamble y retrocede levemente a principios de mayo. |
| E127 | Dar prioridad a los análogos recientes de E120 con una semivida fija de 28 días. | **0.48959 → 0.48898** en 439 horas; ganó 1/4. | Mantener la distancia original. La mejora de `RH` no compensó los aumentos de `T,U,V`, especialmente al final de junio. |
| E128 | Medir dónde se concentran los errores y las ganancias de E120 por altitud. | E120 mejora las cuatro variables frente a E62 en las tres bandas. El menor *skill* sigue en `< 2500 m`: **0.45900**. | Una mejora concentrada solo en la banda baja no alcanza: aun anulando hipotéticamente todos sus errores, el agregado sería **0.54476**. |
| E129 | Promediar a partes iguales las dos variantes de DirectConvNeXt de dos cortes. | Direct aislado **0.46578 → 0.46814** en 518 horas; ensamble corregido **0.49031 → 0.49018** en 439 horas. | Mantener Direct de 80 canales: el promedio reduce `V`, pero empeora el agregado y el último bloque. |
| E130 | Ampliar de 64 a 80 canales el especialista de viento de dos cortes. | Viento aislado **0.35665 → 0.34245**; ensamble corregido **0.50190 → 0.50028** en 216 horas. | Mantener 64 canales: la caída de junio supera el avance de mayo. |
| E131 | Cuantificar la reducción de error necesaria para pasar de E126 a 0.60. | El RMSE normalizado promedio debe bajar **21.52 %**. Si solo cambia el viento, sus dos RMSE deben bajar **34.35 %** en igual proporción. | El viento aporta **62.64 %** del error normalizado restante; ninguna de las dos variables termodinámicas alcanza la meta por sí sola. |
| E132 | Penalizar el error de viento promediado en mosaicos WRF de 7×7 celdas al entrenar el especialista. | Viento aislado **0.35665 → 0.35140**; ensamble corregido **0.50190 → 0.50099** en 216 horas. | No ampliar. El error a escala de mosaico también subió en el agregado. |
| E133 | Usar un kernel GFS específico para viento, con solo las anomalías de `U,V`. | Media **0.48653 → 0.48711** en 518 horas (4/5); ensamble corregido **0.49031 → 0.49061** en 439 horas (4/4). | Conservar como candidato de desarrollo: mejoraron ambos RMSE agregados de viento; `RH,T` permanecieron iguales. |
| E134 | Aplicar también el kernel específico de viento al MOS WRF de historial completo. | Media **0.48711 → 0.48721** en 518 horas (3/5); ensamble corregido **0.49061 → 0.49083** en 439 horas (3/4). | Conservar como candidato de desarrollo; mejora agregada pequeña, con retroceso a principios de mayo. |
| E135 | Localizar por escala espacial la mejora de viento de E133 frente a E126. | En 439 horas, bajó el MSE agregado de `U,V` en ambas bandas; la banda grande explica **59 %** de la reducción de `U` y **70 %** de la de `V`. | La ganancia es pequeña y abarca ambas escalas. |
| E136 | Agregar rapidez, divergencia y vorticidad al kernel de viento del MOS GFS. | Media **0.48721 → 0.48755** en 518 horas (5/5); ensamble corregido **0.49083 → 0.49101** en 439 horas (4/4). | Conservar como candidato de desarrollo: menor RMSE en `U,V`, con `RH,T` idénticos en la media MOS. |
| E137 | Agregar las mismas tres entradas físicas al kernel de viento de la rama MOS WRF. | Media **0.48755 → 0.48805** en 518 horas (5/5); corregido **0.49101 → 0.49124** en 439 horas (4/4). | Conservar como candidato de desarrollo: bajaron `U,V` en el agregado, con `RH,T` idénticos. |
| E138 | Remuestrear la diferencia entre E136 y sus controles E134 y E126 en tramos de tres días. | En 439 horas, intervalos descriptivos del 95 % de **[+0.00014, +0.00023]** frente a E134 y **[+0.00019, +0.00114]** frente a E126. | La mejora se sostiene en el remuestreo de estas fechas de desarrollo; su magnitud sigue lejos de la brecha a 0.60. |
| E139 | Dar más peso a las muestras recientes al ajustar el kernel de viento WRF, sin recortar el historial. | Media **0.48805 → 0.48836** en 518 horas (5/5); corregido **0.49124 → 0.49137** en 439 horas (3/4). | Conservar como candidato de desarrollo: mejoran `U,V` agregados y el bloque del 19 de mayo queda prácticamente empatado. |
| E140 | Aplicar al kernel de viento GFS la misma ponderación por recencia que a WRF. | GFS aislado **0.48291 → 0.48385**; media **0.48997 → 0.49021** en 216 horas (1/2). | Mantener E139: junio retrocedió levemente y no se cumple el criterio previo de ampliación. |
| E141 | Elegir los análogos para corregir `U,V` usando solo los campos GFS de viento. | **0.49137 → 0.49110** en 439 horas corregidas (0/4). | Mantener las cuatro variables para seleccionar los análogos: subieron ambos RMSE de viento. |
| E142 | Separar la regularización de viento a gran y pequeña escala en el kernel específico del MOS WRF de E139. | Media **0.48836 → 0.48863** en 518 horas (4/5); corregido **0.49137 → 0.49148** en 439 horas (3/4). | Conservar como candidato de desarrollo: menor error de viento agregado; retrocede levemente del 2 al 16 de junio en el ensamble. |
| E143 | Separar la regularización por escala en el kernel específico de viento de GFS con el WRF de E142 fijo. | GFS aislado **0.48291 → 0.48343**; media **0.49058 → 0.49067** en 216 horas (1/2). | Mantener E142: el bloque de junio retrocedió y el RMSE agregado `V` aumentó ligeramente. |
| E144 | Reducir la fuerza de la corrección por análogos cuando el pronóstico GFS tiene pocos vecinos cercanos. | **0.49148 → 0.49034** en 439 horas (0/4); afectó 172 horas. | Mantener la fuerza constante: empeoraron los cuatro RMSE, incluso en las horas que activaron el criterio. |
| E145 | Repetir el anclaje de viento GFS de E70 en el DirectConvNeXt de 80 canales de E142. | Direct **0.45209 → 0.45105**; corregido **0.50351 → 0.50288** en 216 horas (0/2). | Conservar el anclaje WRF: bajó `U`, pero aumentaron `RH,T,V` en el ensamble. |
| E146 | Ajustar el peso de WindSpecialist por mosaico geográfico y componente a partir de bloques anteriores. | **0.49148 → 0.49133** en 439 horas; un empate, una mejora y dos retrocesos. | Mantener el 25 % fijo: el beneficio a fines de junio no compensó el aumento agregado de `U,V`. |
| E147 | Promediar dos entrenamientos de Direct80 con las mismas fechas y semillas base distintas. | Direct promedio **0.45209 → 0.45227**; corregido **0.50351 → 0.50287** en 216 horas (0/2). | Mantener un solo entrenamiento por corte con semilla base 42; el promedio encarece el modelo y empeora el agregado. |
| E148 | Medir el margen de un selector ideal entre los miembros de E142, por hora y variable. | Con selección a posteriori, **0.49148 → 0.50147** en 439 horas. | Seleccionar entre estos pronósticos por hora y variable no cierra la brecha, incluso con las etiquetas disponibles. |
| E149 | Agregar autoadvección GFS al MOS local reciente de E142. | Media **0.48863 → 0.48872** en 518 horas (5/5); corregido **0.49148 → 0.49152** en 439 horas (3/4). | Conservar como candidato de desarrollo. La ganancia agregada corregida es de apenas **0.000035**. |
| E150 | Agregar la autoadvección de E149 solo al MOS local WRF de historial completo. | Media **0.48872 → 0.48879** en 518 horas (5/5); corregido **0.491518 → 0.491543** en 439 horas (4/4). | Conservar como candidato de desarrollo; la diferencia en el último bloque es prácticamente nula. |
| E151 | Reducir las validaciones internas de la rama WRF de cinco a cuatro días. | Media **0.49077 → 0.49099** en 216 horas (2/2); la réplica completa se interrumpió por un corte interno vacío. | El calendario de cuatro días no admite los cinco cortes previstos en todas las fechas. E153 mide el protocolo con omisión explícita. |
| E152 | Aumentar de 0.5 a 0.75 la fuerza de la corrección por análogos de E150. | **0.491543 → 0.491563** en 439 horas: tres mejoras y una caída de **0.00244**. | Mantener fuerza 0.5: empate práctico en el agregado, mayor RMSE de `RH` y pérdida a principios de junio. |
| E153 | Completar la prueba de cuatro días de E151 omitiendo los cortes internos no puntuables. | Media **0.48879 → 0.48891** en 518 horas; corregido **0.491543 → 0.491576** en 439 horas (3/4). | Mantener E150 como control: la mejora del ensamble es de **0.000033** y empeoran `RH,T`; se conserva el arreglo del corte vacío. |
| E154 | Aplicar blanqueo parcial a los modos del kernel en la rama GFS de E150. | GFS aislado **0.48313 → 0.48536**; media **0.49077 → 0.49109** en 216 horas (1/2). | Mantener la versión original para `RH,T`; la ganancia agregada de viento no evitó el retroceso de junio. |
| E155 | Aplicar el blanqueo parcial únicamente a las salidas de viento del MOS GFS. | Media **0.48788 → 0.48867** en 302 horas fuera del piloto (3/3); corregido **0.49154 → 0.49213** en 439 horas (4/4). | Conservar como candidato de desarrollo; `RH,T` idénticos y menor RMSE de `U,V`. |
| E156 | Aplicar el blanqueo parcial también a las salidas `U,V` del MOS WRF. | Media **0.48968 → 0.49035** en 518 horas (5/5); corregido **0.49213 → 0.49247** en 439 horas (4/4). | Conservar como candidato de desarrollo: `U,V` mejoran y `RH,T` no cambian. |
| E157 | Incorporar `RH,T` del WRF con blanqueo parcial ya entrenado. | Media **0.49035 → 0.49124** en 518 horas (4/5); corregido **0.49247 → 0.49289** en 439 horas (3/4). | Conservar como candidato de desarrollo: baja el RMSE de `RH,T`, con retroceso leve al final de junio. |
| E158 | Reducir a 0.6° el alcance del peso espacial del kernel GFS en las salidas de viento de E157. | Media **0.49124 → 0.49141** en 518 horas (4/5); corregido **0.49289 → 0.49298** en 439 horas (3/4). | Conservar como candidato de desarrollo; baja el error agregado de viento, pero `V` empeora a fines de junio. |
| E159 | Reducir a 0.6° la escala espacial del kernel WRF en las salidas de viento de E158. | Media **0.49141 → 0.49163** en 518 horas (5/5); corregido **0.49298 → 0.49312** en 439 horas (4/4). | Conservar como candidato de desarrollo: baja el RMSE de `U,V` con `RH,T` idénticos. |
| E160 | Retirar WindSpecialist del ensamble E158 y medir su aporte actual. | **0.49298 → 0.49170** en 439 horas (1/4). | Mantener el especialista al 25 % en `U,V`: ambos RMSE empeoran al retirarlo. |
| E161 | Modular por hora UTC la similitud no lineal del kernel GFS para las salidas de viento de E159. | Media **0.491631 → 0.491658** en 518 horas; corregido **0.493116 → 0.493134** en 439 horas. | Empate práctico. Conservar E159 como control por simplicidad; `RH,T` idénticos. |
| E162 | Ampliar DirectConvNeXt de 80 a 96 canales manteniendo semilla y dos cortes. | Direct **0.45209 → 0.45222**; corregido **0.50549 → 0.50527** en 216 horas (1/2). | Mantener 80 canales: aumentar la capacidad no mejoró el ensamble. |
| E163 | Estimar por variable el peso entre los MOS GFS y WRF a partir de bloques externos anteriores. | Crudo **0.491631 → 0.491626** (518 horas); corregido **0.493116 → 0.493084** (439 horas). | Mantener pesos 50/50: empate práctico, empeoraron `RH,T` agregados y cayó el bloque del 19 de mayo. |
| E164 | Ampliar el historial de corrección de E159 con dos bloques adicionales de pronósticos fuera de muestra. | Corregido **0.493116 → 0.493622** en 439 horas (3/4). | Nuevo mejor agregado de desarrollo. Bajaron `RH,T`; subieron levemente `U,V`. |
| E165 | Aprender el sesgo del viento por celda con árboles sobre residuos MOS de bloques anteriores. | Corregido **0.49312 → 0.49269** en 439 horas (1/4). | Mantener los análogos: la alternativa incrementó ambos RMSE de viento. |
| E166 | Incorporar modos regionales supervisados por viento WRF al kernel GFS de E159. | Media **0.49418 → 0.49403** en 216 horas (0/2). | No ampliar: conservar el PCA de E159. |
| E167 | Elegir análogos diferentes para 15 zonas de viento WRF con el historial de E164. | Corregido **0.493622 → 0.493848** en 439 horas (3/4). | Conservar como mejor candidato de desarrollo: bajaron `U,V` sin cambiar `RH,T`. |
| E168 | Reajustar kernel y regresión local de la rama GFS con todas las filas disponibles antes del bloque. | Media MOS **0.491631 → 0.492112** en 518 horas; corregido **0.493848 → 0.494186** en 439 horas (3/4). | Conservar como referencia de desarrollo. Bajaron `RH,T,V`; `U` subió levemente. |
| E169 | Ajustar cuánto aporta cada red al ensamble según la escala del patrón espacial. | Corregido **0.494186 → 0.494179** en 439 horas (2/4). | Empate práctico; conservar los pesos fijos de E168. |
| E170 | Aplicar el reajuste final a la rama WRF de historial completo y mantener el GFS de E168. | Media MOS **0.494398 → 0.494176** en 216 horas (1/2). | No ampliar: mantener el promedio de los cinco ajustes WRF. |
| E171 | Corregir las diferencias meteorológicas entre cada análogo y el pronóstico actual con regresión lineal local. | Corregido **0.494186 → 0.494763** en 439 horas (3/4); bajaron los cuatro RMSE agregados. | Conservar como nuevo candidato de desarrollo. El bloque del 2 de junio retrocede. |
| E172 | Calcular los residuos análogos de `V` respecto al ensamble previo a la corrección. | **0.494763 → 0.494840** en 439 horas (3/4); `V` **1.42199 → 1.42135**. | Conservar como mejor referencia de desarrollo: gana las dos ventanas débiles, con ganancia agregada muy pequeña. |
| E173 | Ajustar el sesgo de `V` por celda con la fase diurna y el viento pronosticado. | **0.494763 → 0.494434** en 439 horas (2/4); `V` **1.42199 → 1.42474**. | Descartar: baja el *skill* y sube el RMSE de `V`. |
| E174 | Ampliar de 24 a 96 vecinos el ajuste local de `V`. | **0.494763 → 0.494386** en 439 horas (0/4); `V` **1.42199 → 1.42514**. | Descartar; mantener el soporte de 24 vecinos. |
| E175 | Agregar la evolución previa de `V` al ajuste lineal de análogos, sin cambiar la búsqueda. | **0.494763 → 0.494801** en 439 horas (4/4); `V` **1.42199 → 1.42167**. | Ganancia marginal frente a E171, inferior a E172. Mantener E172. |
| E176 | Separar las 00 UTC: usar el GFS interpolado para `U,V` solo en esa hora. | **0.494840 → 0.496357** en 439 horas (4/4). | Confirma que el viento de medianoche se beneficia de un tratamiento separado. |
| E177 | Entrenar un adaptador espacial exclusivo para las 00 UTC con las nueve celdas GFS más próximas. | **0.494840 → 0.500092** en 439 horas (4/4), bajan los cuatro RMSE. | Conservar como referencia de desarrollo: mejora E176 en todos los bloques. |
| E178 | Entrenar una regresión local de viento para las 21 UTC usando el GFS actual y el cambio desde las 00 UTC. | **0.500092 → 0.500157** en 439 horas (3/4); `V` alto **1.56600 → 1.56617**. | No incorporar: el pequeño beneficio viene de `U`; empeoran `V` y el último bloque. |
| E179 | Modelar el mismo cambio de viento con un kernel regional en vez de una regresión por celda. | **0.500092 → 0.500016** en 439 horas (2/4); `V` alto **1.56600 → 1.56951**. | No incorporar: empeoran el agregado y `V`. |
| E180 | En el adaptador de 00 UTC, predecir humedad como presión de vapor logarítmica. | **0.500092 → 0.500093** en 439 horas (2/4). | Empate práctico; empeoran las dos ventanas más débiles. |
| E181 | Aprovechar la trayectoria de 00 a 03 UTC con una regresión local para `RH,T` de las primeras horas del día. | **0.500092 → 0.500158** en 439 horas (2/4). | No incorporar: leve mejora agregada, con retroceso al final de junio. |
| E182 | Ajustar los residuos tardíos de viento por análogos de trayectoria en lugar de un único modelo lineal. | **0.500092 → 0.499516** en 439 horas (0/4). | No incorporar: ambos errores de viento suben a las 21 UTC. |
| E183 | Separar por hora la pendiente de calibración del GFS para `V`. | **0.500092 → 0.500072** en 439 horas (0/4). | No incorporar: empeora levemente `V` en los cuatro bloques. |
| E184 | Elegir la regularización del adaptador de medianoche por variable, con validación cronológica interna. | **0.500092 → 0.500078** en 439 horas (2/4). | Mantener la penalización fija de E177. |
| E185 | Permitir un adaptador cuadrático a medianoche, sujeto a la misma selección cronológica. | **0.500078** en 439 horas, idéntico a E184. | La validación interna eligió el adaptador lineal para las cuatro variables y los cuatro cortes. |
| E186 | Separar el régimen de medianoche también en el historial de la corrección por análogos. | **0.500092 → 0.500139** en 439 horas (3/4). | Aplicado como referencia; bajan levemente los cuatro RMSE agregados. |
| E187 | Respetar el orden dentro del día al medir la distancia horaria de los análogos. | **0.500092 → 0.500135** en 439 horas (tres mejoras y un empate). | Pequeña mejora en `V` a las 21 UTC y con viento alto. |
| E188 | Combinar el historial sin las 00 UTC y la distancia horaria no circular. | **0.500139** en 439 horas, igual a E186. | No incorporar la distancia no circular: no mejoró el agregado. |
| E189 | Entrenar un especialista de detalle de viento condicionado al flujo de gran escala que predice E186. | **0.500139 → 0.498249** en 439 horas (0/4). | No incorporar: empeora la banda fina de los dos componentes. |
| E190 | Entrenar el mismo especialista usando solo el GFS y sus cambios recientes como entradas. | **0.500139 → 0.497401** en 439 horas (0/4). | No incorporar: omitir el flujo a gran escala empeora el resultado. |
| E191 | Entrenar un downscaler convolucional anclado al GFS de las 00 UTC y condicionado a la trayectoria diaria. | **0.487499 → 0.475745** en las 223 horas del piloto (0/2). | No ampliar: la mezcla empeoró las cuatro variables y las dos ventanas. |
| E192 | Ajustar un modelo local entre los estados GFS de las dos medianoches que rodean la consulta. | **0.500139 → 0.498605** en 439 horas (1/4). | No incorporar: baja `RH`, pero empeoran `T,U,V`. |
| E193 | Entrenar un kernel regional sobre la misma trayectoria GFS entre las dos medianoches. | **0.500139 → 0.495479** en 439 horas (0/4). | No incorporar: empeoran los cuatro RMSE. |
| E194 | Aprender errores del ensamble con predicciones previas fuera de muestra, considerando desacuerdos y gradientes locales. | **0.500139 → 0.501158** en 439 horas (3/4). | Nuevo máximo medido, pero la mejora queda por debajo de 0.002 y sube el RMSE de `RH`. |
| E195 | Calibrar la fuerza de E194 según la escala espacial y la variable con pronósticos ya puntuados. | **0.500704** en 439 horas, por debajo de E194 (**0.501158**). | La ponderación aprendida no mejora la corrección fija. |
| E196 | Aprender el residuo de humedad de E194 como presión de vapor logarítmica. | **0.501077** en 439 horas, por debajo de E194 (**0.501158**). | No incorporar: el RMSE agregado de `RH` vuelve a subir ligeramente. |
| E197–E199 | Kernel diario directo, kernel sobre errores de E186 y corrección centrada. | **0.501437 / 0.496250 / 0.501241**. | Solo el kernel directo mejora `RH` y `T` a la vez. |
| E200–E202 | Ponderar por variable con errores anteriores el kernel directo, el de anclaje local o ambos. | **0.502983 / 0.503672 / 0.504008**. | Los tres ganan 4/4 frente a E194. |
| E203–E204 | Entrenar también con las horas intermedias o incorporar memoria GFS semanal. | **0.504417 / 0.503449**. | **E203 aplicado**; gana 3/4 frente a E202 y 4/4 frente a E194. |
| E205–E206 | Modelar la transición entre mapas WRF, usando mapas pronosticados al evaluar. | **0.502243 / 0.502456**. | Ambos pierden 4/4 frente a E203. |

### E01–E04 · Qué nos enseñaron las referencias

- **Lo que sí subió:** reutilizar las dos familias MOS de Leo, en vez de sustituirlas por calibración simple. Con cinco cortes internos también se redujo el error de las cuatro variables en junio.
- **Lo que afectó negativamente:** la calibración simple generó **5 446 valores de `RH`** fuera de 0–100 % en el test. La prueba del CSV los detectó. Se acotó `RH`, se volvieron a medir todos los bloques y se verificaron las **646 800 filas**. LightGBM solo empeoró todas las variables frente a MOS en el control de junio.
- **Qué no es una mejora comprobada:** los diagnósticos internos nativos de **0.49020** (MOS) y **0.45493** (LightGBM) no son los resultados de junio externo ni puntajes públicos nuevos. En el ensamble MOS, el diagnóstico usa las mismas filas con las que ajusta sus ponderaciones. Las corridas completas conservan sus manifiestos bajo `outputs/v5-reference-mos-retry/` y `outputs/v5-reference-lightgbm-omp/`.
- **Incidencias de ejecución:** MOS necesitó un tiempo límite mayor para completar los cinco cortes. El fallo de LightGBM en macOS se reprodujo al cargar bibliotecas OpenMP distintas con PyTorch; se corrigió usando la misma biblioteca y se verificó que vuelven a cargar los 20 modelos. Estas correcciones habilitaron la medición, pero no aumentan el puntaje por sí mismas.

### E06 · Qué cambió con la corrección espacial

| Evaluación | Variable | MOS v5 | MOS corregido |
|---|---|---:|---:|
| Abril adicional, 112 horas | `RH` (pp) | 8.5787 | **7.9909** |
| Abril adicional, 112 horas | `T` (K) | 0.8570 | **0.8266** |
| Abril adicional, 112 horas | `U` (m/s) | 1.5885 | **1.5449** |
| Abril adicional, 112 horas | `V` (m/s) | 1.3722 | **1.3475** |
| Secuencia continua, 630 horas | `RH` (pp) | 10.2327 | **9.8844** |
| Secuencia continua, 630 horas | `T` (K) | 0.9936 | **0.9520** |
| Secuencia continua, 630 horas | `U` (m/s) | 1.7237 | **1.6769** |
| Secuencia continua, 630 horas | `V` (m/s) | 1.5508 | **1.5187** |

**Límites:** entre el 5 y el 19 de mayo, agregar más historial en la secuencia continua bajó el *skill* de **0.44763 a 0.44362**. En el último bloque continuo, `T` pasó de **0.9924 a 0.9995 K** y `U` de **1.7118 a 1.7427 m/s**. El agregado mejora, pero no en todos los regímenes ni variables.

```bash
python -m train.mos_residual --data-dir data --mos-dir outputs/v5-mos-1fold
python -m train.mos_residual --data-dir data --mos-dir outputs/v5-mos-reserved \
  --boundaries 2024032400 2024040700 2024042100
```

### E10 · Ponderaciones por altitud y hora

**Hipótesis.** El kernel y el calibrador local de MOS pueden tener ventajas distintas según el relieve y el ciclo diario. Mantener sus predicciones y entrenamientos intactos y variar solo cómo se combinan.

**Protocolo fijado antes de evaluar.** Tres bandas de elevación (`<2500`, `2500–3999`, `≥4000 m`) y las ocho horas UTC evaluadas. Cada grupo estima una ponderación por variable con pronósticos históricos fuera de su ajuste directo; se promedia 50/50 con la ponderación global para limitar el sobreajuste. Con menos de ocho timestamps interiores para esa hora se usa el peso global. El bloque externo no participa.

**Resultado parcial.** Diferencias por bloque, en el orden del comando: **+0.00024**, **+0.00002**, **+0.00188** y **+0.00318**; el quinto no produjo un artefacto completo. En las 406 horas, los RMSE pasaron de `10.75123 / 1.02843 / 1.76239 / 1.56099` a `10.69941 / 1.02374 / 1.76048 / 1.55865` (`RH/T/U/V`). La ganancia es pequeña y no cambia la estrategia.

```bash
for inicio in 2024042100 2024050500 2024051900 2024060200 2024061600; do
  python -m train.evaluate_v5 --data-dir data --inner-folds 1 --mos-stratified \
    --block-start "$inicio" --output-dir outputs/v5-mos-stratified || break
done
python train/calibracion_gfs.py --data-dir data --rolling \
  --compare outputs/v5-mos-1fold --compare outputs/v5-mos-stratified
```

### E11–E12 · Dónde buscar un salto mayor

La mezcla de E11 usó MOS con uno y cinco cortes internos, LightGBM y GFS calibrado. El ajuste retrospectivo favoreció MOS de cinco cortes con **78–99 %** del peso por variable. Es un diagnóstico de esa mezcla y ese bloque, no una cota para todo `v5`. Como ya se usaron las etiquetas de junio en este diagnóstico, junio sirve para desarrollo, no para certificar el objetivo.

E12 vuelve al código original del especialista de viento: es un cambio de modelo para `U,V`, no otra búsqueda de pesos sobre series casi iguales. Las cifras de la corrida se compararán en el mismo orden de timestamps y con los denominadores fijos de Kaggle.

```bash
python -m train.evaluate_v5 --data-dir data --family wind --inner-folds 1 \
  --output-dir outputs/v5-wind-1fold
```

La evidencia todavía no autoriza un envío. Al cerrar una corrida, actualizar esta bitácora con sus métricas externas y decidir el siguiente cambio sin reutilizar el bloque designado para la comprobación final.

### E14 · Error que falta reducir

| Elevación | Celdas | Skill | RMSE `RH` (pp) | RMSE `T` (K) | RMSE `U` (m/s) | RMSE `V` (m/s) |
|---|---:|---:|---:|---:|---:|---:|
| <2500 m | 441 | 0.37341 | 9.92311 | 1.28156 | 1.76826 | 1.74135 |
| 2500–3999 m | 1006 | 0.42096 | 10.23088 | 0.99242 | 1.79075 | 1.59368 |
| ≥4000 m | 1003 | 0.44014 | 11.13215 | 0.91384 | 1.70381 | 1.50655 |

Sobre este control (`0.41881`), llegar a `0.60` equivale a bajar el **promedio de RMSE normalizado** de `0.58119` a `0.40`, una reducción relativa de aproximadamente **31 %**. La prioridad de viento se basa en su aporte al error normalizado, no solo en el RMSE en unidades físicas.

### E13 · Uno frente a cinco cortes internos

| Bloque externo, 2024 | Horas | MOS un corte | MOS cinco cortes |
|---|---:|---:|---:|
| 21 abr–5 may | 79 | 0.51677 | 0.54004 |
| 5–19 may | 111 | 0.44763 | 0.46465 |
| 19 may–2 jun | 104 | 0.36569 | 0.45796 |
| 2–16 jun | 112 | 0.38004 | 0.47002 |
| 16 jun–1 jul | 112 | 0.42243 | 0.45050 |
| Total pareado | 518 | 0.41881 | 0.47151 |

En las 302 horas, el RMSE `RH/T/U/V` pasó de `9.10628 / 0.93333 / 1.68650 / 1.54379` a `8.53894 / 0.88068 / 1.62614 / 1.50050`. Los resultados se conservan en `outputs/v5-mos-5fold/`. El lote se reinició para los dos bloques faltantes con un límite de 90 minutos; no se repitieron los bloques ya guardados.

El reintento anterior solo reportó dos cortes internos, sin artefacto. Las ejecuciones aisladas del 19 de mayo y 2 de junio terminaron en **1997 s** y **3638 s**, respectivamente. En el agregado de 518 horas, el RMSE `RH/T/U/V` bajó de `10.5564 / 1.0207 / 1.7516 / 1.5868` a `9.3072 / 0.8953 / 1.6259 / 1.4743`.

### E15 · Corrección regularizada del vector de viento

Se ajustó una regresión *ridge* de los residuos `WRF − MOS` para `U,V` en las tres bandas de E14. Predictores: intercepto, `U,V` de MOS, diferencia `U,V` entre GFS calibrado y MOS, y diferencia en velocidad del viento. Las magnitudes de viento y los residuos se dividieron entre `2.4 m/s`. Se usó una penalización de `0.05` para el intercepto y `0.25` para las demás variables, aplicando la mitad de la corrección estimada. Cada bloque puntuado usa solo el historial anterior para el ajuste. Se conservaron `RH,T` de MOS.

| Variante | Skill global (439 horas) | RMSE `U` (m/s) | RMSE `V` (m/s) |
|---|---:|---:|---:|
| MOS | 0.40301 | 1.78314 | 1.63014 |
| MOS + corrección de viento E15 | 0.40592 | 1.76052 | 1.62353 |
| MOS + corrección espacial E06 | **0.42323** | **1.72764** | **1.58776** |

Las ganancias de E15 frente a MOS fueron **+0.00162**, **+0.00275**, **+0.00538** y **+0.00173** en orden cronológico. La evidencia favorece conservar E06 y evaluar un modelo de viento distinto (E12), en lugar de seguir ajustando esta regresión.

### E09, E16 y E17 · Aporte de las redes del `v5`

| Candidato, 112 horas de junio | Skill | RMSE `RH` (pp) | RMSE `T` (K) | RMSE `U` (m/s) | RMSE `V` (m/s) |
|---|---:|---:|---:|---:|---:|
| MOS, un corte | 0.42243 | 9.81758 | 0.99240 | 1.71179 | 1.67697 |
| DirectConvNeXt, un corte | 0.42842 | 10.5940 | 0.9387 | 1.7213 | 1.6099 |
| MOS, cinco cortes | 0.45050 | **9.06839** | 0.90271 | 1.67153 | 1.62634 |
| Mezcla 50/50, MOS un corte + DirectConvNeXt | 0.44670 | 9.69388 | 0.91986 | 1.66130 | 1.59717 |
| Mezcla 50/50, MOS cinco cortes + DirectConvNeXt | **0.45849** | 9.37887 | **0.88384** | **1.64431** | **1.57433** |

**Reproducibilidad:** DirectConvNeXt eligió una época para `RH,T` y otra para `U,V`, pero el entrenador original guardó solo el estado con mejor puntaje global. El `.npz` de E09 es válido para la comparación; su `.pt` no contiene los dos estados que lo produjeron. A partir de E17, el notebook guarda también `output_state_dicts` cuando combina épocas, sin reemplazar el `state_dict` existente. El evaluador conserva los estados de nuevas corridas neuronales en precisión original.

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python -m train.evaluate_v5 --data-dir data \
  --family dayseq --inner-folds 1 --output-dir outputs/v5-dayseq-1fold
```

### E12 y E18 · Cuándo aporta el especialista de viento

El `0.35094` del log es *skill* de viento interno durante la selección de época; el resultado externo fue **0.29469** (`U` **1.70459**, `V` **1.61584 m/s**). Su climatología de `RH,T` no entra a ninguna variante.

| Variante, junio (112 horas) | Skill global | Skill de viento | RMSE `U` | RMSE `V` |
|---|---:|---:|---:|---:|
| MOS, un corte | 0.42243 | 0.27870 | 1.71179 | 1.67697 |
| MOS, un corte + 50 % del especialista en `U,V` | 0.43674 | 0.30731 | 1.65358 | 1.60291 |
| MOS, cinco cortes | 0.45050 | 0.29834 | 1.67153 | 1.62634 |
| MOS, cinco cortes + sustitución completa de `U,V` | 0.44867 | 0.29469 | 1.70459 | 1.61584 |
| MOS, cinco cortes + 50 % del especialista en `U,V` | **0.45922** | 0.31578 | **1.63620** | 1.58109 |
| E16 (MOS cinco cortes + Direct) + 50 % del especialista en `U,V` | 0.45870 | 0.31630 | 1.64533 | **1.57178** |

### E19 · Qué se compara en abril

Con las mismas 112 fechas de E06, comparar MOS de un corte (sin corrección), MOS + Direct al 50 % en las cuatro variables, MOS + especialista al 50 % en `U,V` y la combinación de las dos mezclas en ese orden. Mantener las proporciones fijas. Abril ya fue visto al evaluar E06, pero estas redes aún no se probaron ahí; esto mide transferencia a otro período y no acredita por sí solo una confirmación final de la meta.

| Variante, abril (112 horas) | Skill | RMSE `RH` (pp) | RMSE `T` (K) | RMSE `U` (m/s) | RMSE `V` (m/s) |
|---|---:|---:|---:|---:|---:|
| MOS, un corte | 0.49905 | 8.57869 | 0.85699 | 1.58852 | 1.37217 |
| Direct, un corte (diagnóstico) | 0.49628 | 8.37709 | 0.89928 | 1.58918 | 1.36865 |
| MOS + Direct al 50 % | **0.51067** | **8.26182** | **0.85168** | **1.53666** | 1.34701 |
| MOS + especialista al 50 % en `U,V` | 0.50759 | 8.57869 | 0.85699 | 1.53751 | **1.34060** |
| Ambas mezclas | 0.50980 | **8.26182** | **0.85168** | 1.54920 | 1.34454 |

La mezcla de MOS y Direct mejoró en abril y en junio con pesos fijos. Agregar el especialista después no mejoró la mezcla de Direct en abril (−0.00087), aunque sí redujo el RMSE de `V` ligeramente.

### E20 · Incertidumbre dentro de junio

Se remuestrearon con reemplazo los 14 días observados de junio (ocho timestamps evaluados por día), con **10 000 réplicas pareadas** y semilla `42`. En cada réplica se promediaron los errores cuadrados diarios antes de calcular el *skill* de ambos modelos y restar el del control. Se informan los percentiles 2.5 y 97.5. Las muestras conservan la dependencia intradiaria, pero no representan otros meses ni capturan toda la dependencia entre días consecutivos.

### E21 · Interacciones diurnas para el viento en MOS local

Las entradas ya existían en `v5`, pero no todas se multiplicaban por el seno y coseno del ciclo de 24 h. E21 agrega esas interacciones para `U,V` de las ventanas de 72 y 168 h, y para el viento en relación con el relieve a `t−1` y `t+1`. Se mantiene el resto de la regresión local y su selección interna de regularización. Cambia el conjunto de entradas del MOS local; la ponderación del ensamble, con la misma regla que el control, se reajusta únicamente con predicciones de la fase interna anterior al bloque evaluado.

En 19 may–2 jun pasó de **0.36569 a 0.36599**; en 2–16 jun, de **0.38004 a 0.38278**. En las 216 horas, el RMSE `RH/T/U/V` pasó de `12.30045 / 1.13171 / 1.83869 / 1.64502` a `12.22025 / 1.13654 / 1.82401 / 1.64549`. `V` empeoró en ambos bloques.

```bash
for inicio in 2024051900 2024060200; do
  python -m train.evaluate_v5 --data-dir data --inner-folds 1 \
    --mos-wind-interactions --block-start "$inicio" \
    --output-dir outputs/v5-mos-wind-interactions || break
done
```


### E23 · Aporte de Direct después de corregir MOS

Mezcla fija 50/50 de Direct y E06 en las cuatro variables. Para E06 se conservó el mismo historial anterior a cada período que en las mediciones originales. Cada período contiene 112 horas. Ninguno es una prueba final sin consultar.

| Período | Variante | Skill | RMSE `RH` (pp) | RMSE `T` (K) | RMSE `U` (m/s) | RMSE `V` (m/s) |
|---|---|---:|---:|---:|---:|---:|
| Abril | E06 | 0.51555 | 7.99089 | 0.82663 | 1.54487 | 1.34752 |
| Abril | E06 + Direct | 0.51618 | 7.93884 | 0.84206 | 1.52932 | 1.34303 |
| Junio | E06 | 0.42770 | 9.37120 | 0.99587 | 1.73342 | 1.64933 |
| Junio | E06 + Direct | 0.44703 | 9.48173 | 0.92776 | 1.67867 | 1.59036 |

### E24 · Ventana reciente de entrenamiento

Se mantienen los dos componentes y la regla de ensamble de MOS con un corte interno. Para cada bloque, el archivo de entrenamiento solo contiene filas desde 60 días antes de su inicio hasta la última hora anterior. El GFS disponible para el bloque de evaluación no se recorta y el WRF de ese bloque sigue excluido.

| Bloque | Control: todos los días disponibles | MOS con últimos 60 días |
|---|---:|---:|
| 19 may–2 jun (104 horas) | 0.36569 | 0.37798 |
| 2–16 jun (112 horas) | 0.38004 | 0.37294 |
| Agregado (216 horas) | 0.37307 | 0.37517 |

El RMSE `RH/T/U/V` pasó de `12.30045 / 1.13171 / 1.83869 / 1.64502` a `12.69976 / 1.14190 / 1.80569 / 1.61007`. El viento gana, en especial `V` al inicio de junio, pero no compensa de manera estable las pérdidas termodinámicas.

```bash
for inicio in 2024051900 2024060200; do
  python -m train.evaluate_v5 --data-dir data --inner-folds 1 --history-days 60 \
    --block-start "$inicio" --output-dir outputs/v5-mos-recent60 || break
done
```

### E25 · Acercar el residuo a la señal GFS

Se usa como base cada mapa GFS interpolado más el sesgo medio por hora y celda (`climatología WRF − climatología GFS`), calculado solo dentro del entrenamiento de cada corte interno. Se ajustan los mismos modelos MOS sobre el nuevo residuo; ningún objetivo de validación externa se usa para calcular la base. Se aplica a las cuatro variables, con el mismo protocolo de puntuación que E21/E24.

El primer intento agotó el tiempo para el segundo bloque, que se completó en un reintento aislado. Del 19 may al 2 jun, **0.36569 → 0.37686**; del 2 al 16 jun, **0.38004 → 0.40234**. En las 216 horas, el RMSE `RH/T/U/V` pasó de `12.30045 / 1.13171 / 1.83869 / 1.64502` a `11.52754 / 1.10689 / 1.80024 / 1.62314`.

```bash
for inicio in 2024051900 2024060200; do
  python -m train.evaluate_v5 --data-dir data --inner-folds 1 --mos-gfs-anchor \
    --block-start "$inicio" --output-dir outputs/v5-mos-gfs-anchor || break
done
```

### E26 · Sesgo condicionado por el pronóstico

La mezcla MOS/GFS de E06 queda igual. La mitad de su término de sesgo usa el promedio histórico de E06; la otra mitad estima un mapa a partir de hasta 24 pronósticos anteriores similares. La distancia combina los campos GFS de `RH/T/U/V` a resolución reducida, normalizados con las desviaciones históricas anteriores al bloque, y la distancia circular entre horas UTC. Los análogos más cercanos tienen más peso. El error del bloque se incorpora al historial recién después de calcular sus predicciones.

| Ámbito | E06 | E26 | RMSE E06 `RH/T/U/V` | RMSE E26 `RH/T/U/V` |
|---|---:|---:|---|---|
| Desarrollo, 439 horas | 0.42323 | **0.42964** | `10.5889 / 0.9991 / 1.7276 / 1.5878` | `10.4651 / 0.9849 / 1.7127 / 1.5704` |
| 7–21 abr, 112 horas | 0.51555 | **0.51704** | `7.9909 / 0.8266 / 1.5449 / 1.3475` | `7.9947 / 0.8243 / 1.5368 / 1.3434` |
| Secuencia continua, 630 horas | 0.44888 | **0.45459** | `9.8844 / 0.9520 / 1.6769 / 1.5187` | `9.7828 / 0.9397 / 1.6619 / 1.5034` |

En abril `RH` empeoró ligeramente. En mayo 5–19, el problema de la secuencia continua se redujo: **0.44362 → 0.44711**, aún por debajo de **0.44763** del MOS sin corregir.

```bash
python -m train.mos_residual --data-dir data --mos-dir outputs/v5-mos-1fold --analog-bias
python -m train.mos_residual --data-dir data --mos-dir outputs/v5-mos-reserved \
  --boundaries 2024032400 2024040700 2024042100 --analog-bias
```

Para reproducir las 630 horas, reunir los `.npz` de ambos directorios en uno solo y usar las fronteras `2024032400 2024040700 2024042100 2024050500 2024051900 2024060200 2024061600 2024070100`. El bloque inicial de 96 horas solo prepara la corrección.

### E27 · Sesgo totalmente condicionado por el pronóstico

Ejecutar las mismas fronteras y artefactos que en E26, cambiando `--analog-bias` por `--analog-bias 1`. Se mantiene en 25 % el peso total del sesgo residual y solo se cambia de dónde se estima. Los seis resultados pasan de `0.51704 / 0.53149 / 0.44711 / 0.40661 / 0.42540 / 0.43311` a `0.51778 / 0.53477 / 0.44972 / 0.41365 / 0.43178 / 0.43908`, en orden cronológico. En el agregado, el RMSE `RH/T/U/V` pasa de `9.78276 / 0.93971 / 1.66194 / 1.50342` a `9.70620 / 0.92956 / 1.65059 / 1.49115`.

### E28 · Cuánto corregir con análogos

Ejecutar E27 con `--analog-bias 1 --analog-strength 0.5`. El *skill* resultante por bloque es `0.51640 / 0.53843 / 0.45603 / 0.43314 / 0.43428 / 0.44488`. El RMSE agregado `RH/T/U/V` pasa de `9.70620 / 0.92956 / 1.65059 / 1.49115` a `9.57932 / 0.91327 / 1.63842 / 1.47438`. La mayor mejora fue **+0.01949** del 19 may al 2 jun. Del 7 al 21 abr el *skill* cayó **0.00138** y empeoraron las cuatro variables; `V` también retrocedió a principios de junio y `RH` en la segunda mitad de junio.

### E29 · Tendencia del viento para elegir análogos

Al vector GFS de E28 se agregan las diferencias `U(t) − U(t−3 h)` y `V(t) − V(t−3 h)` para cada celda gruesa ya seleccionada. Si falta la fecha exacta previa, la diferencia se fija en cero. Se conserva la misma normalización por campo con bloques anteriores y no se cambia el peso del sesgo. El RMSE agregado `RH/T/U/V` queda en `9.57948 / 0.91495 / 1.63953 / 1.47724`. Solo mejora el *skill* de 7–21 abr (**+0.00065**) y 2–16 jun (**+0.00044**); no se añade una opción al evaluador.

### E30 · Transferir la corrección al control de cinco cortes

Usar las salidas de cinco cortes para **todo** el historial y todos los bloques puntuados, antes de mirar el resultado. No rellenar huecos con predicciones de un corte. Se mantiene la comparación con E06 y se mide si E28 baja el RMSE de viento más allá de la mejora que ya aporta E13.

```bash
python -m train.mos_residual --data-dir data --mos-dir outputs/v5-mos-5fold \
  --analog-bias 1 --analog-strength 0.5
```

### E31 · Residuos medidos después de la mezcla

Se usa la predicción base de E28 antes de aplicar los análogos (mezcla MOS/GFS con el término de sesgo medio retirado). Después de puntuar cada bloque se agrega al historial `WRF − mezcla`, reemplazando `WRF − MOS` de E28. La mezcla se calculó sin consultar el WRF de su bloque. El bloque inicial usa MOS para ambos métodos, por lo que el primer bloque puntuado empata. El RMSE agregado `RH/T/U/V` pasó de `9.57932 / 0.91327 / 1.63842 / 1.47438` a `9.53883 / 0.91275 / 1.63333 / 1.47251`. El mejor delta fue **+0.00482** en 19 may–2 jun y el peor **−0.00093** en 16 jun–1 jul, donde el RMSE de `RH` subió de `9.31282` a `9.54948`.

### E32 · Complementar MOS con correcciones históricas de GFS

Por bloque, el candidato independiente estima `GFS interpolado + promedio ponderado de (WRF − GFS interpolado)`. Usa los mismos 24 vecinos y la misma distancia de E28, pero busca en todas las horas oficiales de entrenamiento anteriores al corte. Se acota `RH` y se mezcla al **25 %** con **75 %** de E28. Los deltas de *skill* frente a E28 fueron `+0.00300 / −0.00034 / −0.00035 / +0.01026 / +0.01246 / +0.00389`. El RMSE agregado `RH/T/U/V` baja de `9.57932 / 0.91327 / 1.63842 / 1.47438` a `9.40302 / 0.91001 / 1.62629 / 1.45776`. El nuevo candidato por sí solo queda debajo de E28 y en la mezcla todavía empeora `T` en los tres primeros bloques.

Usar los mismos artefactos y fronteras de E26, pasando `--analog-bias 1 --analog-strength 0.5 --raw-analog-blend`.

### E33 · Comprobar el ensamble en el control de cinco cortes

Ejecutar el comando de E30 agregando `--raw-analog-blend`, que imprime en una sola corrida MOS de cinco cortes, E06, E30 y E33. Solo se incorpora el candidato independiente de E32 al 25 %. Se puntúan íntegramente los cuatro bloques previstos para E30, tras el mismo arranque del 21 de abril. El resultado confirma o descarta el aporte sobre ese control de desarrollo; estos bloques no certifican el umbral de 0.60.

| Candidato (439 horas) | Skill | RMSE `RH` | RMSE `T` | RMSE `U` | RMSE `V` |
|---|---:|---:|---:|---:|---:|
| MOS de cinco cortes | 0.46019 | 9.6165 | 0.9120 | 1.6500 | 1.5078 |
| MOS de cinco cortes + E06 | 0.46238 | 9.5634 | 0.9058 | 1.6457 | 1.5034 |
| E30 | 0.47009 | 9.5439 | **0.8799** | 1.6289 | 1.4799 |
| E33 | **0.47162** | **9.4560** | 0.8836 | **1.6273** | **1.4718** |

Los puntajes de E30 por bloque fueron `0.47084 / 0.47593 / 0.47373 / 0.46251`; los de E33, `0.46845 / 0.48095 / 0.47572 / 0.46434`. La peor regresión de E33 frente a E30 fue en 5–19 may: `T` pasó de `0.9021 a 0.9224 K` y el *skill* bajó **0.00239**.

### E34 · Anclaje GFS sobre el control más fuerte

Repetir el comando de E25 con `--inner-folds 5 --output-dir outputs/v5-mos-5fold-gfs-anchor`. Los bloques externos son 19 may–2 jun y 2–16 jun. Comparar con `outputs/v5-mos-5fold/`, cuyo *skill* por bloque fue **0.45796 / 0.47002** y cuyo RMSE agregado `RH/T/U/V` fue `10.28565 / 0.91527 / 1.62566 / 1.43693`. Todavía no se aplica ninguna corrección adicional.

En el primer bloque, el RMSE bajó de `11.02373 / 0.90546` a `10.35363 / 0.89401` para `RH/T`; en viento subió de `1.63374 / 1.42973` a `1.63438 / 1.43247`. El entrenamiento aislado de cinco cortes tardó **83 s**.

En el segundo bloque, el *skill* pasó de **0.47002 a 0.46949**. El RMSE agregado de E34 `RH/T/U/V` fue `9.91283 / 0.91606 / 1.62157 / 1.44057`. Los cinco cortes del segundo bloque tardaron **108 s**.

### E35 · Anomalías horarias para la distancia entre campos GFS

Restar de cada campo grueso GFS su media por celda, variable y hora UTC, calculada solo con las horas anteriores al corte. Esta transformación se usa únicamente para buscar los 24 vecinos del componente independiente de E33; los mapas de residuo `WRF − GFS interpolado` siguen intactos. El RMSE `RH/T/U/V` pasó de `9.45597 / 0.88364 / 1.62735 / 1.47179` a `9.42989 / 0.89064 / 1.62931 / 1.47584`. Los cambios de *skill* por bloque fueron aproximadamente `+0.00008 / +0.00008 / −0.00208 / −0.00305`.

### E36 · Complementar los dos anclajes

La media aritmética de los mapas de E13 y E34 obtuvo **0.46606** y **0.47393** en los dos bloques ya puntuados, con RMSE agregado `RH/T/U/V` de `10.01083 / 0.90003 / 1.61528 / 1.43284`. Para la extensión, entrenar E34 únicamente en los tres bloques restantes (`2024042100`, `2024050500`, `2024061600`), guardar cada uno en `outputs/v5-mos-5fold-gfs-anchor/` y contrastar E13, E34 y el promedio de ambos sobre las 518 horas pareadas. Se mantienen las fechas que ya definía E13; la extensión mide estabilidad retrospectiva, no valida la meta en datos nuevos.

```bash
python3 train/calibracion_gfs.py --data-dir data --rolling \
  --mean-of outputs/v5-mos-5fold outputs/v5-mos-5fold-gfs-anchor
```

En los cinco bloques, E36 obtuvo `0.54001 / 0.46521 / 0.46606 / 0.47393 / 0.45427`. El RMSE global `RH/T/U/V` bajó de `9.3072 / 0.8953 / 1.6259 / 1.4743` a `9.1811 / 0.8822 / 1.6219 / 1.4711`. El anclaje GFS solo empeoró `T,U,V` en el agregado; la mezcla amortiguó esas regresiones.

### E37 · Corrección por análogos sobre el promedio de dos anclajes

Se guardaron los cinco mapas promediados, previa verificación de timestamps y dimensiones, en `outputs/v5-mos-5fold-anchor-mean/`. El primer bloque alimenta el historial y los cuatro siguientes se puntúan. El *skill* de E37 por bloque fue `0.47162 / 0.48101 / 0.47541 / 0.46516`. El RMSE agregado `RH/T/U/V` pasó de `9.4686 / 0.8971 / 1.6460 / 1.5035` (E36 sin corrección) a `9.4058 / 0.8743 / 1.6279 / 1.4761`. La aplicación de E06 a ese mismo promedio dio **0.46530**.

```bash
python3 -m train.mos_residual --data-dir data --mos-dir outputs/v5-mos-5fold-anchor-mean \
  --analog-bias 1 --analog-strength 0.5
```

### E38 · Más cortes internos para MOS

De uno a cinco cortes, E13 aportó más que los cambios de sesgo y de anclaje. E38 comprueba si ampliar los cortes da estabilidad adicional o solo repite conjuntos de entrenamiento muy parecidos. Se mantiene la duración y separación de los cortes del `v5`, así como la exclusión de etiquetas externas. Usar `--inner-folds 9 --output-dir outputs/v5-mos-9fold` en los dos bloques definidos. No se cambia el criterio global de promoción.

En el primer bloque, `19 may–2 jun`, el *skill* bajó de **0.45796 a 0.45731**; en el segundo, subió de **0.47002 a 0.47409**. En el agregado, el RMSE `RH/T/U/V` pasó de `10.28565 / 0.91527 / 1.62566 / 1.43693` a `10.29686 / 0.90899 / 1.62284 / 1.43042`. Los nueve cortes tardaron **148 s** y **186 s** en las dos corridas.

### E39 · Comprobar el componente GFS adicional sobre E37

Se repitió el comando de E37 con `--raw-analog-blend`. Sin alterar las fechas, muestras ni el peso fijo, el RMSE agregado `RH/T/U/V` pasó de `9.4058 / 0.8743 / 1.6279 / 1.4761` a `9.4020 / 0.8886 / 1.6301 / 1.4726`. El único bloque que ganó fue `19 may–2 jun` (**+0.00151**); la mayor pérdida estuvo en `5–19 may` (**−0.00432**).

### E40 · Más datos por corte sin aumentar su cantidad

Usar la duración ya parametrizada por el entrenador nativo de Leo. Se cambian las ventanas internas a siete días y se mantienen cinco cortes, la separación de 24 h, las entradas, el criterio de regularización y la regla de ensamble. Ajustar y puntuar exactamente como en E13, con las etiquetas externas excluidas. El control agregado es **0.46395** y su RMSE `RH/T/U/V` es `10.28565 / 0.91527 / 1.62566 / 1.43693`.

```bash
for inicio in 2024051900 2024060200; do
  python3 -m train.evaluate_v5 --data-dir data --inner-folds 5 --mos-val-days 7 \
    --block-start "$inicio" --output-dir outputs/v5-mos-5fold-val7 || break
done
```

El *skill* quedó en **0.46174** y **0.47530**, frente a **0.45796** y **0.47002**. El RMSE agregado `RH/T/U/V` fue `10.19718 / 0.89991 / 1.62326 / 1.42327`. El RMSE `U` del primer bloque subió de **1.63374 a 1.63670 m/s**; es la única regresión por variable y bloque. Se usaron **268 y 237** horas UTC internas para ajustar los pesos, frente a **472 y 479** del control. Las corridas tardaron **88 y 107 s**.

Para comprobar estabilidad, conservar los dos artefactos ya puntuados y ejecutar el mismo comando para `2024042100`, `2024050500` y `2024061600`. La comparación amplia usa las 518 horas de E13, con los cuatro RMSE y sin mezclar otros modelos. Las fechas ya se usaron para desarrollo; el resultado no confirma 0.60 de forma independiente.

La réplica completó las **518 horas**. Los puntajes por bloque con siete días fueron `0.54140 / 0.46420 / 0.46174 / 0.47530 / 0.44994`. El RMSE global `RH/T/U/V` de E13 (`9.3072 / 0.8953 / 1.6259 / 1.4743`) pasó a `9.2511 / 0.8885 / 1.6253 / 1.4705`. El conjunto de siete días perdió el 5–19 may (**−0.00045**) y 16 jun–1 jul (**−0.00056**).

### E41 · Gradientes de viento disponibles por celda

El `v5` ya calcula `∂U/∂x`, `∂U/∂y`, `∂V/∂x` y `∂V/∂y` sobre GFS para sus canales gruesos de divergencia y vorticidad. El MOS local recibe cuatro canales interpolados de esas derivadas, detrás de `--mos-local-wind-gradients`. Se mantienen el kernel, las demás entradas y la regla de ajuste. El modelo control es E40, con cinco cortes de siete días. Comparar exclusivamente los bloques `2024051900` y `2024060200` antes de ampliar la prueba.

```bash
for inicio in 2024051900 2024060200; do
  python3 -m train.evaluate_v5 --data-dir data --inner-folds 5 --mos-val-days 7 \
    --mos-local-wind-gradients --block-start "$inicio" \
    --output-dir outputs/v5-mos-5fold-val7-wind-gradients || break
done
```

El *skill* por bloque pasó de **0.46174 a 0.46237** y de **0.47530 a 0.47570**. Los RMSE agregados `RH/T/U/V` pasaron de `10.19718 / 0.89991 / 1.62326 / 1.42327` a `10.18990 / 0.89848 / 1.62139 / 1.42246`. En 2–16 jun, `RH` subió de `9.50961 a 9.51259 pp`. La magnitud no justifica ampliar la prueba.

### E42 · Análogos sobre MOS de siete días

Repetir el comando de E37 con `--mos-dir outputs/v5-mos-5fold-val7`. E42 obtuvo `0.46997 / 0.47456 / 0.47438 / 0.46257` en los cuatro bloques posteriores a la preparación. El RMSE agregado `RH/T/U/V` pasó de `9.5515 / 0.9050 / 1.6495 / 1.5042` a `9.5097 / 0.8792 / 1.6334 / 1.4829`. Al inicio de junio, `RH` pasó de **9.5096 a 9.7750 pp** y `V` de **1.4301 a 1.4361 m/s**. El agregado mejora frente a E40 pero queda por debajo de E30 y E37.

### E43 · Complementar E36 con DirectConvNeXt

E16/E19 encontraron señales complementarias con MOS en junio y abril. E43 compara contra un MOS más fuerte (E36) en tres bloques consecutivos: `2024051900`, `2024060200` y `2024061600`. Reutilizar el Direct ya puntuado del 16 de junio de E09 y entrenar solo los otros dos, con idéntico corte interno prebloque y sin etiquetas WRF externas. El control es `outputs/v5-mos-5fold-anchor-mean/`; los dos nuevos archivos se guardan en `outputs/v5-direct-rolling/`. La mezcla de predicciones es fija para las cuatro variables. Mayo y principios de junio no se usaron antes para comparar Direct, pero sí para el desarrollo de otros modelos.

En el bloque ya disponible de fines de junio, el RMSE `RH/T/U/V` cambió de `9.03445 / 0.88019 / 1.67152 / 1.62044` a `9.06306 / 0.86804 / 1.64557 / 1.58613`. Direct solo dio **0.42842**; la mezcla mejora `T,U,V` mientras `RH` empeora levemente.

En las 328 horas, el RMSE `RH/T/U/V` pasó de `9.68850 / 0.89331 / 1.63470 / 1.49954` a `9.69838 / 0.89077 / 1.62440 / 1.49092`. Por bloque, la mezcla dio `0.46243 / 0.47569 / 0.46199`, frente a `0.46606 / 0.47393 / 0.45427` de E36. El mayor retroceso fue del 19 may al 2 jun (**−0.00363**), con mayores RMSE `RH,T,V`. Las dos corridas nuevas guardaron checkpoints de precisión completa con ambos estados de época; se mantiene la salvedad de E09 para el checkpoint viejo.

### E44 · Corrección de viento por escala espacial

Restar a `U,V` de E36 la climatología WRF horaria del historial anterior a cada corte. Aplicar un filtro gaussiano espacial de `σ = 3` celdas WRF a cada anomalía y tomar como detalle la diferencia con esa versión suave. Ajustar el residuo `WRF − E36` con ambos campos por componente, usando exclusivamente bloques anteriores, penalización *ridge* de `0.1 × traza(XᵀX)` y cambios de coeficiente acotados a ±0.5. Mantener `RH,T`. El RMSE `U/V` pasó de `1.64602 / 1.50353` a `1.64641 / 1.50486`. Solo ganó en 5–19 may (**+0.00068**); la mayor pérdida fue del 2 al 16 jun (**−0.00103**). Prueba exploratoria en memoria; no se incorpora al evaluador.

### E45 · Adaptación temporal de DirectConvNeXt sin recortar filas

El peso en la función de pérdida crece linealmente de `0.65` a `1.35` según la posición de cada fila en el entrenamiento interno. Se mantienen las fechas, semilla, entradas, arquitectura y selección de época de E43. Se puntúa el Direct modificado frente a Direct nativo y luego se compara la misma mezcla al 25 % con E36 en las **216 horas** compartidas. Cualquier mejora debe sostenerse en otra fecha antes de promoverla.

```bash
for inicio in 2024051900 2024060200; do
  PYTORCH_ENABLE_MPS_FALLBACK=1 python3 -m train.evaluate_v5 --data-dir data \
    --family direct --inner-folds 1 --direct-recency --block-start "$inicio" \
    --output-dir outputs/v5-direct-recency || break
done
```

| Variante, 216 horas | Skill | RMSE `RH` | RMSE `T` | RMSE `U` | RMSE `V` |
|---|---:|---:|---:|---:|---:|
| E36 | **0.46996** | **10.01083** | **0.90003** | 1.61528 | **1.43284** |
| Direct nativo | 0.37000 | 12.52944 | 1.15669 | 1.83039 | 1.63300 |
| Direct con peso reciente | 0.37137 | 12.51595 | 1.15577 | 1.80935 | 1.64004 |
| E43 (25 % Direct nativo) | 0.46910 | 10.01195 | 0.90233 | 1.61332 | 1.43907 |
| E45 (25 % Direct reciente) | 0.46863 | 10.06222 | 0.90306 | **1.61110** | 1.43990 |

Las dos mezclas perdieron frente a E36 en el agregado. Direct con peso reciente empeoró en mayo (**0.36723 → 0.36177**) y mejoró a inicios de junio (**0.37275 → 0.38050**); ese patrón se trasladó a la mezcla. Se guardaron los checkpoints de ambas corridas con estados separados para `RH,T` y `U,V`.

### E46 · Presión de vapor en lugar de humedad relativa

Se convirtió el primer canal de MOS, GFS calibrado y WRF histórico a `e = RH × eₛ(T) / 100`, usando la fórmula Magnus–Tetens presente en el notebook. Se aplicó E37 en ese espacio con los mismos análogos y se volvió a `RH` usando `100 × e / eₛ(T corregida)`, acotado a 0–100 %. Los residuos y pesos se estimaron con bloques previos. El RMSE global `RH/T/U/V` quedó en `9.44876 / 0.87433 / 1.62786 / 1.47611`; solo cambió `RH`. La mayor pérdida fue del 19 may al 2 jun (**−0.00108**). En 16 jun–1 jul, el RMSE `RH` subió de **9.09608 a 9.15856 pp**. Prueba exploratoria en memoria; se mantiene E37.

### E47 · Aislar el entrenamiento de la red temporal

E17 y E22 no produjeron predicciones externas dentro de una hora cuando coincidieron con otros entrenamientos. Para E47 se usa el mismo comando de E17 sin otra corrida pesada y con dos horas disponibles. Se mantienen 22 épocas máximas, corte interno de 14 días, ventanas de 24 h y las mismas horas externas de E09. Las referencias son E36 (**0.45427**) y E43 (**0.46199**) del 16 jun al 1 jul. La mezcla será **75 % E36 / 25 % DaySeq** sin reajuste. No se usa la puntuación interna para declarar una mejora.

El reintento aislado también agotó el tiempo. El log reportó la época 12 con **0.45345** interno y el mejor valor reportado fue **0.45378** en la época 9. No quedó `.npz` de evaluación; el desempeño con E36 es desconocido.

### E48 · Fuerza del sesgo por variable, aprendida antes del bloque

Se conservó la mezcla base de E37 y su estimación de sesgo por análogos. Antes de puntuar cada bloque, se ajustó por mínimos cuadrados un único coeficiente por variable usando los pares `(sesgo estimado, WRF − predicción base)` de bloques **ya puntuados**. Se acotó a `[0, 1]` y se promedió con `0.5`; sin ese historial se usó `0.5`. Los coeficientes aplicados quedaron entre `0.416` y `0.589`. Los RMSE `RH/T/U/V` cambiaron de `9.40580 / 0.87433 / 1.62786 / 1.47611` a `9.40150 / 0.87472 / 1.62808 / 1.47693`. El mayor cambio fue **−0.00099** del 2 al 16 jun. Prueba exploratoria en memoria; no se agrega otra opción al evaluador.

### E49 · Marco de referencia orientado por el viento

En cada celda y hora, se rota el viento objetivo y la climatología del modelo local según la dirección del GFS interpolado. Si la velocidad GFS es inferior a `0.2 m/s`, se conservan los ejes originales. La regresión ajusta residuos a favor del flujo y perpendiculares al flujo. Antes de combinar con el kernel y puntuar, se invierte la rotación para recuperar `U,V`. La hipótesis es que un mismo error de velocidad o de giro puede generalizar entre direcciones que el ajuste por `U,V` trata por separado. No requiere etiquetas externas.

```bash
for inicio in 2024051900 2024060200; do
  python3 -m train.evaluate_v5 --data-dir data --inner-folds 5 --mos-val-days 7 \
    --mos-local-wind-frame --block-start "$inicio" \
    --output-dir outputs/v5-mos-5fold-val7-wind-frame || break
done
```

El control E40 tiene RMSE `RH/T/U/V` de `10.19718 / 0.89991 / 1.62326 / 1.42327`. Se comparan ambas fechas y el agregado antes de elegir.

E49 obtuvo **0.45945 / 0.47249** frente a **0.46174 / 0.47530** de E40. El RMSE `U` global subió de **1.62326 a 1.64467 m/s** y `V` de **1.42327 a 1.42791 m/s**. `RH,T` quedaron iguales en ambos bloques. En el ensamble, el peso del MOS local para `U,V` se redujo de `0.482/0.459` a `0.273/0.240` en mayo y de `0.482/0.398` a `0.342/0.255` en junio; los pesos se estimaron antes de cada bloque. El resultado externo empeoró pese a esa reducción.

### E50 · Especializar viento sin modificar termodinámica

Se fijó antes de puntuar una mezcla `0.75 × E36 + 0.25 × WindSpecialist` solo para `U,V`. `RH,T` vienen íntegramente de E36. El período es 19 may–1 jul con los mismos tres bloques de E43. Se conservan las 112 predicciones ya generadas para el 16 de junio y se reentrenan únicamente las otras dos fechas con un corte interno y las etiquetas del bloque externo excluidas.

```bash
for inicio in 2024051900 2024060200; do
  PYTORCH_ENABLE_MPS_FALLBACK=1 python3 -m train.evaluate_v5 --data-dir data \
    --family wind --inner-folds 1 --block-start "$inicio" \
    --output-dir outputs/v5-wind-rolling || break
done
```

En las 112 horas disponibles, el RMSE `U/V` pasa de `1.67152 / 1.62044` a `1.64155 / 1.59015`; `RH,T` quedan en `9.03445 / 0.88019`. E43 obtuvo **0.46199** en esas horas, con una pequeña pérdida en `RH`; es una referencia adicional, no el control de E50.

En las 328 horas de E50, el RMSE `U/V` bajó de `1.63470 / 1.49954` a `1.62048 / 1.49304`; `RH,T` quedaron en `9.68850 / 0.89331`. El *skill* de viento agregado **0.33559 → 0.33980**, frente a **0.26792** del especialista aislado. E50 por bloque: `0.46456 / 0.47469 / 0.46069`. La pérdida de mayo (**−0.00150**) vino de `V`, cuyo RMSE subió de **1.42541 a 1.44234 m/s**.

### E51 · Contexto de 24 horas para los análogos

Se concatenó el campo grueso instantáneo de E37 con su media por celda y variable de `t−23 h` a `t`, usando solo las filas GFS disponibles en esa ventana. Se conservó la normalización por característica con análogos históricos, la distancia circular entre horas y la fuerza de corrección del 50 %. Los deltas de *skill* por bloque respecto a E37 fueron `+0.00048 / +0.00193 / −0.00125 / −0.00128`. RMSE agregado `RH/T/U/V`: `9.40790 / 0.87405 / 1.62747 / 1.47708`, frente a `9.40580 / 0.87433 / 1.62786 / 1.47611`. Prueba en memoria, sin cambio al evaluador.

### E52 · Especialista residual con una base dinámica

Para `U,V`, la salida del especialista se ancla al campo GFS interpolado más el sesgo horario por celda (`media WRF − media GFS`) calculado únicamente con las filas internas de entrenamiento. La climatología continúa como entrada y se mantiene la escala de los residuos, para aislar el cambio de base. Se conserva el sesgo en el checkpoint. `RH,T` de la mezcla provienen íntegramente de E36.

La primera ejecución falló antes de entrenar: el cálculo nativo de climatología espera cuatro canales y se le pasaron solo dos. El reintento usa la climatología de cuatro canales y toma solo `U,V` para el sesgo. Una prueba sintética confirmó que el viento de validación no participa en ese cálculo.

```bash
for inicio in 2024051900 2024060200; do
  PYTORCH_ENABLE_MPS_FALLBACK=1 python3 -m train.evaluate_v5 --data-dir data \
    --family wind --wind-gfs-anchor --inner-folds 1 --block-start "$inicio" \
    --output-dir outputs/v5-wind-gfs-anchor || break
done
```

En el especialista aislado, `U/V` pasaron de `1.84027 / 1.67799` a `1.81643 / 1.69690`. En la mezcla del 25 %, pasaron de `1.60945 / 1.44011` a `1.60410 / 1.44463`; `RH,T` quedaron en `10.01083 / 0.90003`. La mezcla mejoró **+0.00030** en 19 may–2 jun y perdió **−0.00035** en 2–16 jun. Las dos corridas guardaron predicciones y checkpoints con el sesgo horario de GFS.

### E53 · Escalado parcial de componentes principales del kernel

El kernel nativo divide cada componente por su desviación estándar, dando la misma varianza a todos los modos retenidos. E53 usa `√(desviación × media de desviaciones)` como divisor: las componentes dominantes pesan más al comparar patrones GFS, sin cambiar de forma sustancial la varianza media de todas las entradas del kernel. Se estiman las componentes y su escala únicamente dentro del corte interno. Se conservan los mismos 128 componentes máximos, armónicos, regresión local y criterio de regularización. Comparar con E40 en 19 may–2 jun y 2–16 jun, antes de ampliar.

```bash
for inicio in 2024051900 2024060200; do
  python3 -m train.evaluate_v5 --data-dir data --inner-folds 5 --mos-val-days 7 \
    --mos-kernel-partial-whitening --block-start "$inicio" \
    --output-dir outputs/v5-mos-5fold-val7-kernel-partial-whitening || break
done
```

El *skill* pasó de **0.46174 a 0.46495** en mayo y de **0.47530 a 0.47318** al inicio de junio. RMSE agregado `RH/T/U/V`: `10.05914 / 0.90047 / 1.62384 / 1.42936`, frente a `10.19718 / 0.89991 / 1.62326 / 1.42327` del control. El mayor retroceso de viento fue `V` del 2 al 16 jun, **1.43005 → 1.44164 m/s**.

### E54 · Corregir viento con la vecindad 3×3

Para cada `U,V` de E36, se calcularon las diferencias con los ocho vecinos en la malla WRF (se repite el valor del borde fuera de la malla). Se ajustó un modelo *ridge* por componente de viento con los 16 campos de diferencias, parámetros compartidos en la malla, sin intercepto y penalización del 10 % de la diagonal de `XᵀX`. Se aplicó la mitad de la corrección; solo se ajustó con bloques anteriores al evaluado. En 439 horas, el RMSE `U/V` pasó de `1.64602 / 1.50353` a `1.64461 / 1.50321`. El *skill* mejoró `+0.00008 / +0.00014 / +0.00005 / +0.00039`. Prueba exploratoria en memoria.

### E55 · Diversidad temporal para DirectConvNeXt

Los ensayos neuronales anteriores usaron un solo corte interno, aunque el `v5` permite varios. E55 ejecuta dos cortes del generador nativo y promedia sus mapas en partes iguales. Se mantiene la arquitectura, salida, función de pérdida y selección de época de Direct nativo. Cada corte guarda su checkpoint y sus estados de época dentro del `.zip` de su bloque externo. El ajuste puede usar etiquetas posteriores a un corte interno si siguen dentro del historial de entrenamiento anterior al bloque externo. El WRF externo queda excluido.

Comparar con `outputs/v5-direct-rolling/` (un corte), cuyo *skill* global fue **0.37000** en las dos fechas. La mezcla del 25 % con E36 dio **0.46910**, frente a **0.46996** de E36 solo. No se mezclan los pesos de las redes ni se ajustan las proporciones sobre el bloque evaluado.

Una prueba del evaluador verificó que el `.npz` conserva solo las horas oficiales en orden, y que el `.zip` conserva íntegros los checkpoints de ambos cortes.

| Variante, mismas 216 horas | Skill | RMSE `RH` | RMSE `T` | RMSE `U` | RMSE `V` |
|---|---:|---:|---:|---:|---:|
| Direct de un corte | 0.37000 | 12.52944 | 1.15669 | 1.83039 | 1.63300 |
| Direct de dos cortes | 0.44754 | 10.97396 | 0.97807 | 1.65508 | 1.43084 |
| E36 | 0.46996 | 10.01083 | 0.90003 | 1.61528 | 1.43284 |
| E36 + 25 % Direct de un corte | 0.46910 | 10.01195 | 0.90233 | 1.61332 | 1.43907 |
| E36 + 25 % Direct de dos cortes | **0.47969** | **9.86534** | **0.87728** | **1.58965** | **1.40655** |

En 19 may–2 jun la mezcla obtuvo **0.47592** frente a **0.46606** de E36; del 2 al 16 jun, **0.48364** frente a **0.47393**. Los dos `.zip` contienen ambos checkpoints y pasan la verificación de integridad. El segundo corte no es una mera copia del único corte anterior: cambian ligeramente sus fronteras y su semilla de entrenamiento según el generador del notebook. La prueba mide el protocolo completo de dos cortes.

La extensión reutilizó esas dos fechas y completó solo `2024042100`, `2024050500` y `2024061600`, verificando dos checkpoints por `.zip` en los cinco bloques. La mezcla obtuvo `0.54416 / 0.47110 / 0.47592 / 0.48364 / 0.46124`, frente a `0.54001 / 0.46521 / 0.46606 / 0.47393 / 0.45427` de E36. RMSE global `RH/T/U/V`: `9.08502 / 0.86749 / 1.59927 / 1.44851` frente a `9.18109 / 0.88220 / 1.62190 / 1.47112`. En el primer bloque `RH` empeoró ligeramente (`7.38190 → 7.39670 pp`); `T,U,V` mejoraron en todos.

```bash
for inicio in 2024051900 2024060200; do
  PYTORCH_ENABLE_MPS_FALLBACK=1 python3 -m train.evaluate_v5 --data-dir data \
    --family direct --inner-folds 2 --block-start "$inicio" \
    --output-dir outputs/v5-direct-2fold || break
done
```

### E56 · Direct de dos cortes sobre MOS corregido

Se aplicó la corrección E37 al MOS en su cronología completa, empezando el 21 de abril y acumulando solo residuos de bloques anteriores. Sobre los dos bloques con Direct de dos cortes disponible se puntuó `0.75 × E37 + 0.25 × Direct`, sin reajustar pesos ni volver a entrenar. E56 dio **0.49059 / 0.49056**, frente a `0.48101 / 0.47541` de E37 y `0.47592 / 0.48364` de E55. El RMSE `RH/T/U/V` agregado fue `9.64186 / 0.84971 / 1.57166 / 1.37807`, frente a `9.93221 / 0.87533 / 1.60087 / 1.40879` de E37. Es una comparación exploratoria sobre dos bloques de desarrollo; no valida 0.60.

En la verificación completa de **439 horas**, E56 obtuvo `0.47714 / 0.49059 / 0.49056 / 0.47105`. Ganó los cuatro bloques frente a E37 y E55. RMSE agregado `RH/T/U/V`: `9.2099 / 0.8587 / 1.6031 / 1.4522`, frente a `9.4058 / 0.8743 / 1.6279 / 1.4761` de E37. El 21 de abril sigue siendo solo para inicializar. El evaluador se detiene si falta una predicción posterior o sus timestamps no coinciden.

```bash
python3 -m train.mos_residual --data-dir data --mos-dir outputs/v5-mos-5fold-anchor-mean \
  --analog-bias 1 --analog-strength 0.5 --direct-dir outputs/v5-direct-2fold
```

### E57 · DirectConvNeXt con cinco cortes

Repetir el comando de E55 con `--inner-folds 5 --output-dir outputs/v5-direct-5fold`, solo en `2024051900` y `2024060200`. Comparar en las 216 horas el Direct de dos cortes (**0.44754**) y su mezcla con E36 (**0.47969**) y E37 (**0.49032**). Mantener el peso al 25 % en las dos mezclas, y medir por bloque y variable. Las etiquetas del bloque externo siguen excluidas de los cinco cortes internos y de la selección de épocas.

Con cinco cortes, el RMSE `RH/T/U/V` del Direct aislado pasó de `10.97396 / 0.97807 / 1.65508 / 1.43084` a `11.04036 / 0.98988 / 1.62536 / 1.40248`. La mezcla con E36 bajó de **0.47969 a 0.47865** y la mezcla con E37 perdió en mayo (**0.49059 → 0.48781**) y junio (**0.49056 → 0.48913**). El RMSE agregado de la mezcla con E37 empeoró en los cuatro canales: `9.64186 / 0.84971 / 1.57166 / 1.37807` pasó a `9.76481 / 0.85415 / 1.57250 / 1.38081`. Ambos archivos `.zip` pasan la comprobación de integridad y contienen cinco checkpoints.

### E58 · Pesos por variable para combinar Direct y E37

Antes de cada bloque se ajustó por mínimos cuadrados el peso de `Direct − E37` para predecir `WRF − E37`, acumulando predicciones ya puntuadas. Se acotó el peso a `[0,1]` y se promedió con `0.25`. El primer bloque puntuado mantuvo `0.25` porque no había historial de E37 corregido. El RMSE agregado `RH/T/U/V` pasó de `9.20990 / 0.85866 / 1.60315 / 1.45216` a `9.21256 / 0.85868 / 1.60089 / 1.44854`. La mayor mejora fue **+0.00116** del 19 may al 2 jun. Es una medición en memoria; la versión reproducible E56 mantiene el peso fijo.

### E59 · Cuánto margen queda en la mezcla actual

**Diagnóstico retrospectivo, con etiquetas de evaluación.** Se minimizó el error cuadrado de `E37 + w × (Direct − E37)` con un peso fijo `w` por variable, acotado a `[0,1]`, usando las 439 horas para ajustar y medir. Dieron `0.312 / 0.287 / 0.392 / 0.454` (`RH/T/U/V`), con RMSE `9.20181 / 0.85839 / 1.59940 / 1.44603`. El **0.48288** es un techo únicamente para esta familia de mezclas y estas fechas. No es validación ni descarta otros modelos.

En E56, el RMSE normalizado es `0.36317 / 0.41578 / 0.59873 / 0.69561`. Aun con `RH` perfecta y las otras variables iguales, el *skill* sería **0.57247**; con `T` perfecta, **0.58562**. Si la mejora viniera solo del viento, llegar a **0.60** requeriría bajar aproximadamente **36.6 %** los RMSE normalizados de `U,V` en proporción igual. Esto cuantifica la brecha actual, no pronostica una mejora alcanzable.

### E60 · Diversidad temporal para el especialista de viento

Se aplica al especialista la misma regla de dos cortes internos nativos y promedio de predicciones de E55. Se conserva el anclaje original (climatología WRF) y la pérdida de viento. En las 216 horas, el especialista de un corte obtuvo **0.25446** de *skill* de viento; su mezcla del 25 % con E36 dio **0.46963** de *skill* global, frente a **0.46996** de E36. En la comparación, `RH,T` siempre se toman de E36. No se eligen semillas ni pesos después de observar los bloques externos.

```bash
for inicio in 2024051900 2024060200; do
  PYTORCH_ENABLE_MPS_FALLBACK=1 python3 -m train.evaluate_v5 --data-dir data \
    --family wind --inner-folds 2 --block-start "$inicio" \
    --output-dir outputs/v5-wind-2fold || break
done
```

El especialista de dos cortes superó por poco el *skill* de viento de E36 (**0.35665 vs 0.35519**) y la mezcla alcanzó **0.36851**. RMSE `U/V` del control E36 `1.61528 / 1.43284`, del especialista de dos cortes `1.61374 / 1.42796` y de la mezcla `1.57970 / 1.40496`. El *skill* global de la mezcla quedó en `0.47212 / 0.48114` por bloque. Ambos `.zip` contienen dos checkpoints y pasan la comprobación de integridad.

La extensión completó solo `2024042100`, `2024050500`, `2024061600`. En las 518 horas, el RMSE de `U/V` pasó de `1.62190 / 1.47112` a `1.59100 / 1.44888`, con `RH,T` iguales (`9.18109 / 0.88220`). Los cinco *skills* de E60 fueron `0.54366 / 0.46783 / 0.47212 / 0.48114 / 0.46177`. Se verificaron los cinco `.zip`, con dos checkpoints íntegros cada uno.

### E61 · Suavizado temporal del viento

Para cada timestamp con ambos vecinos a ±3 h dentro del mismo bloque, se probó sumar a `U,V` de E56 una fracción de la diferencia entre la media de los vecinos y la predicción actual. Los vecinos son predicciones, sin etiquetas WRF del bloque. La fracción se ajustó por mínimos cuadrados sobre bloques anteriores, se acotó a `[0,1]` y se aplicó al 50 %. El primer bloque quedó igual por falta de historial; **425 de las 439 horas** tenían ambos vecinos. RMSE `U/V`: `1.60315 / 1.45216 → 1.60316 / 1.45241`; `RH,T` no cambiaron. Se mantiene E56.

### E62 · Complementar Direct con el especialista de viento

Se combina `0.75 × E56 + 0.25 × WindSpecialist` únicamente en `U,V`. Con el historial de E56 intacto, el *skill* pasó de **0.49059 a 0.49244** en 19 may–2 jun y de **0.49056 a 0.49483** en 2–16 jun. RMSE agregado `U/V`: `1.57166 / 1.37807 → 1.55289 / 1.36669`; `RH,T` permanecen en `9.64186 / 0.84971`. Al completar las fechas faltantes, usar el comando de E56 con `--wind-dir outputs/v5-wind-2fold`. El evaluador valida el alineamiento y usa solo `U,V` de esos archivos.

En el agregado de 439 horas, el RMSE `U/V` pasó de `1.6031 / 1.4522` a `1.5885 / 1.4442`; `RH,T` se mantuvieron en `9.2099 / 0.8587`. E62 puntuó `0.47718 / 0.49244 / 0.49483 / 0.47419`. En 5–19 may la ganancia fue de aproximadamente **0.00004**: bajó `U`, pero `V` empeoró de **1.4860 a 1.4911 m/s**.

### E63 · Incertidumbre de la mejora de E56

Con predicciones fijas, se agruparon los errores cuadrados horarios en tramos consecutivos de tres días dentro de cada uno de los cuatro bloques puntuados de E56. Se remuestrearon **10 000** réplicas con reemplazo (semilla `42`), usando las mismas selecciones para E37 y E56 y conservando el peso total en horas de cada bloque. Se recalculó la métrica oficial a partir de los errores acumulados. Los intervalos centrales del 95 % de `RMSE E56 − RMSE E37` fueron `[-0.32636, -0.04841]` para `RH`, `[-0.02315, -0.01032]` para `T`, `[-0.03050, -0.01957]` para `U` y `[-0.03011, -0.01909]` para `V`. El remuestreo conserva los episodios dentro de cada tramo, pero no contempla otros meses, ni corrige la selección previa de modelos en estas fechas.

### E64 · Alinear la pérdida del especialista con el puntaje oficial

El especialista de Leo suma al RMSE normalizado de `U,V` una penalización de `0.08` por la diferencia de rapidez del viento. E64 elimina solo ese término durante el entrenamiento. No cambia la métrica externa, los cortes, semillas ni pesos del ensamble. En las 216 horas, los controles fijados son **0.35665** de *skill* de viento aislado, **0.47662** para E60 y **0.49343** para E62.

```bash
for inicio in 2024051900 2024060200; do
  PYTORCH_ENABLE_MPS_FALLBACK=1 python3 -m train.evaluate_v5 --data-dir data \
    --family wind --inner-folds 2 --wind-no-speed-loss --block-start "$inicio" \
    --output-dir outputs/v5-wind-2fold-no-speed-loss || break
done
```

Al quitar la penalización, el RMSE del especialista aislado `U/V` pasó de `1.61374 / 1.42796` a `1.62661 / 1.43400`. La mezcla sobre E36 bajó de **0.47662 a 0.47595**. En la mezcla corregida, `U/V` pasaron de `1.55289 / 1.36669` a `1.55833 / 1.36910`; `RH,T` permanecieron iguales. Por bloque, E64 dio `0.49305 / 0.49275` frente a `0.49244 / 0.49483`. Ambos `.zip` se verificaron.

### E65 · Menos ventanas redundantes para DaySeq

Las corridas DaySeq con la configuración nativa no llegaron a guardar un pronóstico externo dentro del tiempo asignado (E17, E22 y E47). Se conserva la arquitectura de 24 h, las épocas, el corte interno y la inferencia con ventanas de 6 h de separación. Solo cambia el muestreo de ventanas durante entrenamiento de 3 h a 6 h. Se prueba en 19 may–2 jun con etiquetas WRF externas excluidas. Esa fecha es de desarrollo y no confirmará la meta.

```bash
PYTORCH_ENABLE_MPS_FALLBACK=1 python3 -m train.evaluate_v5 --data-dir data \
  --family dayseq --inner-folds 1 --dayseq-train-stride 6 --block-start 2024051900 \
  --output-dir outputs/v5-dayseq-stride6
```

Se entrenaron **255 ventanas** y se guardaron las 104 predicciones oficiales y los dos estados de época del checkpoint. El diagnóstico interno **0.45589** no se usa como medida externa. DaySeq dio RMSE `RH/T/U/V` de `11.96370 / 1.11650 / 1.84294 / 1.68005`. El 25 % sobre E62 dio `10.27668 / 0.85451 / 1.57583 / 1.38493`, peor que `10.26726 / 0.82734 / 1.55128 / 1.34738` de E62.

### E66 · Qué datos quedan para una comprobación adicional

La auditoría leyó **timestamps y nombres de campos**, sin puntuar marzo. `train.npz` tiene `X,Y,times`: 166 horas puntuables hasta el 10 mar, 88 entre el 10 y el 24 mar (11 días con observaciones) y 726 del 24 mar al 1 jul. El primer bloque de 96 h de la secuencia larga se usó para inicializar la corrección; las otras 630 h son de desarrollo. `test.npz` tiene `X,times`: 264 horas puntuables del 2 jul al 4 ago, sin `Y`.

Antes de acceder al resultado del 10–24 mar, habría que fijar una única variante, sus pesos y los comandos. El ajuste de esa comprobación solo podrá usar WRF anterior al 10 mar, con un control entrenado en exactamente el mismo historial. Este bloque tiene menos datos de ajuste y sus etiquetas ya formaron parte del historial con que se entrenaron modelos puntuados en abril–junio. Sirve para medir transferencia a una fecha no puntuada aquí; no es una reserva completamente independiente del proceso de desarrollo ni prueba de desempeño en julio. Para confirmar el objetivo se necesita una evaluación temporal con etiquetas oficiales que no hayan intervenido en la selección y que cubra los horarios del uso esperado.

### E67 · Diversidad de cortes para DaySeq

Cambiar `--inner-folds 1` a `--inner-folds 2` en E65 y usar `outputs/v5-dayseq-2fold-stride6`. Se mantienen el paso de entrenamiento de 6 h, inferencia, arquitectura y pérdida. Cada corte elige épocas con sus fechas internas y se promedian las dos predicciones externas. Se puntúan DaySeq solo y `0.75 × E62 + 0.25 × DaySeq`, con los mismos 104 timestamps de E65. Direct y WindSpecialist ganaron capacidad al usar dos cortes; se verifica si DaySeq reproduce ese efecto antes de gastar más tiempo en esta familia.

El segundo corte redujo los cuatro RMSE de DaySeq aislado a `11.18749 / 0.97516 / 1.65779 / 1.42827`. La mezcla pasó de **0.48227** con un corte a **0.49040** con dos, pero el RMSE `RH/T/U/V` de la mezcla quedó en `10.26819 / 0.83557 / 1.55709 / 1.35144`, frente a `10.26726 / 0.82734 / 1.55128 / 1.34738` de E62. El `.zip` contiene dos checkpoints íntegros. Se conserva E62 y se cierra esta prueba de DaySeq.

### E68 · Análogos por franja para el viento

Se fijan tres centros equiespaciados en la latitud WRF, desde el borde sur hasta el norte. Para cada centro se ejecuta la misma búsqueda de E37 con las tres latitudes más cercanas de la malla GFS submuestreada (`::2` en ambos ejes), todas las longitudes y los cuatro canales. Se interpola linealmente entre los tres mapas de sesgo en `U,V` según la latitud WRF. Se conserva el mapa global para `RH,T` y la fuerza de `0.5` antes de mezclar Direct y WindSpecialist. Los vecinos y las escalas se calculan con los mismos bloques anteriores de E62.

El *skill* por bloque fue `0.47741 / 0.49207 / 0.49468 / 0.47394`, frente a `0.47718 / 0.49244 / 0.49483 / 0.47419` de E62. El único avance fue del 5 al 19 may y no se repitió. RMSE agregado de `U/V`: `1.58847 / 1.44419 → 1.58929 / 1.44462`; `RH,T` quedaron en `9.20990 / 0.85866`. La prueba se hizo en memoria y no modifica el evaluador.

### E69 · Tendencias de viento GFS para corregir E62

Se divide la malla GFS en tres franjas por eje (`numpy.array_split`) y se promedian `U,V` en cada una de las nueve regiones. Para cada hora se concatenan las diferencias de esos promedios con las de `t−3 h` y `t−12 h` exactas. Si falta algún rezago, no se aplica corrección ni se usa esa fila para estimarla. Sobre los bloques anteriores ya puntuados de E62, se estandarizan las 36 características, se centran los residuos `WRF − E62` por celda y se ajustan por *ridge* con `λ = n` (número de filas de ajuste). Se suma a `U,V` de E62 la mitad del residuo estimado; no se agrega intercepto. No se cambia la búsqueda de análogos. El primer bloque puntuado se mantiene igual para ambos modelos.

La corrección se aplicó en **320 de las 328 horas** de los últimos tres bloques. Los *skills* por bloque fueron `0.47718 / 0.49394 / 0.49352 / 0.47455`, frente a `0.47718 / 0.49244 / 0.49483 / 0.47419` de E62. RMSE agregado `U/V`: `1.58847 / 1.44419 → 1.58793 / 1.44373`; `RH,T` permanecieron en `9.20990 / 0.85866`. La caída de **0.00131** en 2–16 jun prácticamente compensó el avance de **0.00150** del bloque anterior. Prueba en memoria; se conserva E62.

### E70 · Anclaje parcial del viento en DirectConvNeXt

En `U,V`, se cambia la predicción base de la climatología WRF horaria a `climatología WRF + 0.5 × (GFS interpolado − climatología GFS)`. Ambas climatologías se estiman solo con las filas de entrenamiento de cada corte interno. `RH,T` conservan su anclaje original; no se cambian las entradas, escalas de residuos, cortes, semillas ni pérdida. El 50 % fijo atenúa el campo de GFS respecto del anclaje completo que no mejoró WindSpecialist en E52. Para evaluar, se sustituye únicamente Direct en E55 y E62, con pesos y cronología intactos.

```bash
for inicio in 2024051900 2024060200; do
  PYTORCH_ENABLE_MPS_FALLBACK=1 python3 -m train.evaluate_v5 --data-dir data \
    --family direct --inner-folds 2 --direct-wind-gfs-anchor --block-start "$inicio" \
    --output-dir outputs/v5-direct-2fold-partial-wind-anchor || break
done
```

Para puntuar el control y la variante en las mismas filas, `--score-starts` limita qué bloques se puntúan sin quitar abril y principios de mayo del historial. No se necesitan checkpoints neuronales fuera de las dos fechas seleccionadas. Con el control se reprodujeron **0.44754** para Direct, **0.47969** para E55 y **0.49343** para E62. La corrección dispone de 190 y 294 horas anteriores, respectivamente.

```bash
for direct_dir in outputs/v5-direct-2fold outputs/v5-direct-2fold-partial-wind-anchor; do
  python3 -m train.mos_residual --data-dir data \
    --mos-dir outputs/v5-mos-5fold-anchor-mean --analog-bias 1 --analog-strength 0.5 \
    --direct-dir "$direct_dir" --wind-dir outputs/v5-wind-2fold \
    --score-starts 2024051900 2024060200 || break
done
```

Con el anclaje parcial, Direct aislado dio `0.45231 / 0.45594` por bloque, frente a `0.45693 / 0.43915` del nativo. El RMSE agregado `RH/T/U/V` pasó de `10.9740 / 0.9781 / 1.6551 / 1.4308` a `10.5240 / 0.9609 / 1.6392 / 1.4435`. En E62, el *skill* pasó de `0.49244 / 0.49483` a `0.49162 / 0.49509` y el RMSE agregado pasó de `9.6419 / 0.8497 / 1.5529 / 1.3667` a `9.6296 / 0.8489 / 1.5528 / 1.3705`. Los `.zip` de los dos bloques contienen dos checkpoints íntegros cada uno.

### E71 · LightGBM de cinco cortes fuera de muestra

El LightGBM de cinco cortes ya se ejecutó para generar el CSV de referencia, pero ese pronóstico no tiene etiquetas WRF locales. En E04, el LightGBM de un corte dio **0.36215** en 16 jun–1 jul. Esta corrida solo aumenta los cortes internos, conservando entradas, objetivo y regla de predicción del notebook. Se evalúa LightGBM aislado frente a E04 y una mezcla fija del 25 % sobre E62 en las cuatro variables; se conserva el historial completo para reconstruir E62.

En las 112 horas, el RMSE `RH/T/U/V` del control E62 es `8.97173 / 0.84968 / 1.60842 / 1.53928`. LightGBM de un corte dio `12.19540 / 1.09190 / 1.89732 / 1.73938`; su mezcla del 25 % obtuvo **0.46028**, con peores RMSE en las cuatro variables. La primera ejecución del candidato se detuvo antes de entrenar porque el Python activo no tenía `lightgbm`. Se instaló la versión `4.6.0` en un directorio temporal separado, se verificaron las importaciones con PyTorch y se reanudó la misma configuración.

```bash
# Install lightgbm==4.6.0 in the training environment first.
torch_lib=$(python3 -c 'import importlib.util; from pathlib import Path; print(Path(importlib.util.find_spec("torch").origin).parent / "lib")')
DYLD_LIBRARY_PATH="$torch_lib" OMP_THREAD_LIMIT=5 python3 -m train.evaluate_v5 --data-dir data \
  --family lightgbm --inner-folds 5 --block-start 2024061600 \
  --output-dir outputs/v5-lightgbm-5fold
```

El RMSE `RH/T/U/V` del LightGBM de cinco cortes quedó en `10.44913 / 1.00427 / 1.84712 / 1.72151`: bajaron los cuatro frente a un corte. Su mezcla con E62 dio `9.07702 / 0.86519 / 1.64274 / 1.56380`, peor en los cuatro canales que E62. También empeoró ligeramente `V` frente a la mezcla con LightGBM de un corte (`1.56112`). El **0.48077** del registro fue una métrica interna y no entra en esta comparación.

### E72 · Climatología de viento con más peso para fechas recientes

Para el anclaje de `U,V` de WindSpecialist se calcula una climatología horaria WRF por celda con pesos `2⁻⁽ᵈ⁄³⁰⁾`, donde `d` son días antes de la última observación de entrenamiento del corte interno. Se mantiene la climatología original de entrada, la escala de residuos, las filas de entrenamiento, las semillas y la función de pérdida. Las variantes comparadas son el especialista aislado, su mezcla fija al 25 % con E36 y su aporte en E62, siempre en las mismas 216 horas. Los controles correspondientes son **0.35665** de *skill* de viento, **0.47662** y **0.49343** de *skill* global.

```bash
for inicio in 2024051900 2024060200; do
  PYTORCH_ENABLE_MPS_FALLBACK=1 python3 -m train.evaluate_v5 --data-dir data \
    --family wind --inner-folds 2 --wind-recent-climatology --block-start "$inicio" \
    --output-dir outputs/v5-wind-2fold-recent-climatology || break
done
```

El RMSE `U/V` aislado pasó de `1.61374 / 1.42796` a `1.61298 / 1.43901`. La mezcla con E36 bajó **0.47662 → 0.47588**. Con E62, los *skills* fueron `0.49286 / 0.49281` frente a `0.49244 / 0.49483`, y el RMSE agrupado `U/V` pasó de `1.5529 / 1.3667` a `1.5572 / 1.3705`; `RH,T` no cambiaron. Se verificaron dos checkpoints íntegros por `.zip`.

### E73 · Cuánto error de viento puede explicar un sesgo espacial simple

Se toma el residuo `WRF − E62` por hora en `U,V`. Se compara cuánto error cuadrático puede retirar un sesgo uniforme por hora con lo que puede retirar una combinación por hora de `1`, latitud, longitud y elevación centradas. Los coeficientes se eligen por proyección ortogonal sobre el residuo de **esa misma hora**, una ventaja que no tendría un pronóstico real. Se conservan `RH,T`. El diagnóstico mide el mejor resultado posible para esas dos familias de corrección en estos datos.

El ajuste uniforme elimina **3.56 % / 2.69 %** del error cuadrático de `U/V`; el de cuatro términos, **9.07 % / 7.53 %**. El RMSE de `U/V` pasa de `1.58847 / 1.44419` a `1.55991 / 1.42460` y `1.51469 / 1.38872`, respectivamente. `RH,T` quedan en `9.20990 / 0.85866`. El mejor delta del ajuste suave por bloque fue **+0.01574** (16 jun–1 jul). El resultado acota estas dos correcciones sobre E62; no acota un modelo con estructura espacial más rica ni indica cuánto de ese error es predecible.

### E74 · Entrenar el detalle espacial del viento

Se añade `0.10 × RMSE normalizado` de los errores en diferencias de `U,V` entre celdas WRF vecinas. Para cada componente se promedia primero el error cuadrático en los ejes latitud y longitud con el mismo peso y luego se toma la raíz. Se conservan la pérdida de nivel, la penalización de rapidez y la climatología WRF original. El diagnóstico de diferencias entre celdas se reporta por separado; no reemplaza al *skill* oficial ni cambia la elección de época.

```bash
for inicio in 2024051900 2024060200; do
  PYTORCH_ENABLE_MPS_FALLBACK=1 python3 -m train.evaluate_v5 --data-dir data \
    --family wind --inner-folds 2 --wind-gradient-loss --block-start "$inicio" \
    --output-dir outputs/v5-wind-2fold-gradient-loss || break
done
```

El RMSE de diferencias `U/V` del especialista aislado pasó de `0.95668 / 0.85850` a `0.95820 / 0.86090`; el RMSE de nivel pasó de `1.61374 / 1.42796` a `1.62700 / 1.42949`. La mezcla con E36 bajó **0.47662 → 0.47601**. Sobre E62, mayo mejoró ligeramente (`0.49244 → 0.49263`) y junio perdió (`0.49483 → 0.49311`); el RMSE agregado `U/V` pasó de `1.5529 / 1.3667` a `1.5585 / 1.3691` y `RH,T` quedó igual. Se verificaron los dos checkpoints de cada `.zip`.

### E75 · Extender el contexto espacial de WindSpecialist

Los dos filtros de `3×3` del primer bloque usan dilataciones de `4` y `8` celdas WRF en lugar de `2` y `4`. El relleno reflectante conserva el tamaño de la salida y el número de parámetros no cambia. La hipótesis es que el viento local puede beneficiarse de consultar laderas o valles a mayor distancia, con las mismas entradas oficiales. Se mantiene la pérdida original y se comparan los tres controles de E74 con las mismas fechas y pesos.

```bash
for inicio in 2024051900 2024060200; do
  PYTORCH_ENABLE_MPS_FALLBACK=1 python3 -m train.evaluate_v5 --data-dir data \
    --family wind --inner-folds 2 --wind-wide-dilation --block-start "$inicio" \
    --output-dir outputs/v5-wind-2fold-wide-dilation || break
done
```

El RMSE de `U/V` aislado pasó de `1.61374 / 1.42796` a `1.61928 / 1.43643`. La mezcla con E36 bajó **0.47662 → 0.47582**. En E62, la mezcla por bloque dio `0.49293 / 0.49274`, frente a `0.49244 / 0.49483`, con RMSE agrupado `U/V` de `1.5574 / 1.3703` frente a `1.5529 / 1.3667`. `RH,T` se mantuvo igual. Los dos `.zip` tienen dos checkpoints íntegros cada uno.

### E76 · Ajuste temporal de fase en el viento

Para cada timestamp con ambas predicciones vecinas exactas a ±3 h dentro del bloque, se calcula por componente la pendiente `(P(t+3 h) − P(t−3 h)) / 6 h`. A diferencia del promedio simétrico de E61, esta diferencia permite desplazar un pico en el tiempo. Se estima un desplazamiento constante por `U,V` ajustando por mínimos cuadrados la pendiente contra el residuo `WRF − E62` de bloques anteriores. Cada desplazamiento queda acotado a ±1 h. El primer bloque y los timestamps sin alguno de los vecinos conservan E62, al igual que `RH,T`. La prueba usa predicciones de la misma ventana histórica y no acredita que ambos vecinos estén disponibles en un pronóstico en vivo.

Se aplicó en **318 de las 328 horas** posteriores al bloque inicial. Los deltas de *skill* fueron `0 / +0.00028 / +0.00007 / +0.00014`. RMSE agregado `U/V`: `1.58847 / 1.44419 → 1.58823 / 1.44338`; `RH,T` permanecieron en `9.20990 / 0.85866`. El mayor desplazamiento absoluto fue **0.1902 h** en `V`. La prueba descarta avances grandes con un desfase constante de esta forma, no con un desplazamiento que dependa del régimen.

### E77 · Promedios de anomalías que miran hacia atrás

WindSpecialist usa las mismas anomalías GFS estandarizadas por corte, pero promedia cada ventana de 24, 72 y 168 h de `t−ventana` a `t`. Se suministran hasta 168 h de GFS previo al comienzo de cada bloque y las etiquetas de evaluación quedan fuera del ajuste. Se conservan arquitectura, pérdida y otras características, incluidos los rezagos positivos cortos y la amplitud diurna centrada: este cambio no convierte toda la red en un pronóstico sin entradas futuras. Se usan los controles de E74 y los pesos fijos.

```bash
for inicio in 2024051900 2024060200; do
  PYTORCH_ENABLE_MPS_FALLBACK=1 python3 -m train.evaluate_v5 --data-dir data \
    --family wind --inner-folds 2 --wind-trailing-memory --block-start "$inicio" \
    --output-dir outputs/v5-wind-2fold-trailing-memory || break
done
```

La primera época reportó **3 265 s** de reloj y la corrida terminó por el límite de **7 200 s**. No se observó un error de inferencia ni se guardó el `.npz` de mayo; el resultado interno de esa época no permite comparar la calidad.

El registro de energía muestra que se cerró la tapa dos segundos después de iniciar el proceso y hubo suspensiones durante casi todo el intervalo. Se reintenta una vez con `caffeinate -i` antes de `python3`, para evitar la suspensión por inactividad mientras dura cada proceso; esta opción no impide la suspensión al cerrar la tapa.

El reintento completó ambos bloques, con dos checkpoints íntegros por archivo. RMSE aislado `U/V`: `1.61374 / 1.42796 → 1.63881 / 1.44619`; mezcla con E36 **0.47662 → 0.47550**. Mezcla con E62 por bloque `0.49290 / 0.49185` frente a `0.49244 / 0.49483`; RMSE agregado `U/V` `1.5529 / 1.3667 → 1.5611 / 1.3715`, con `RH,T` iguales.

### E78 · Modos GFS seleccionados por su relación con el viento WRF

En cada bloque se ajustan las climatologías de la hora UTC de GFS y WRF solo con observaciones anteriores al inicio. Se usa el GFS instantáneo de `RH,T,U,V` submuestreado cada dos celdas por eje; sus anomalías horarias se escalan por desviación de entrenamiento. Se proyecta ese vector a 24 modos: el control usa los de mayor varianza GFS, la variante los de mayor covarianza con los mapas de anomalía de `U,V` WRF (normalizados por los denominadores oficiales). Con ambos se ajusta el mismo *ridge* con `λ = 0.1 × n` después de estandarizar los 24 modos por sus desviaciones de entrenamiento. Se suma la climatología WRF al viento estimado; para el *skill* global aislado, `RH,T` se toman de E62. En la mezcla, los dos candidatos aportan 25 % solo en `U,V`, con E62 como control principal. Ninguna elección usa el WRF del bloque evaluado.

Los modos supervisados bajaron el RMSE aislado `U/V`: `1.73479 / 1.57715 → 1.71663 / 1.56962`. La mezcla supervisada dio `0.47587 / 0.48902 / 0.49327 / 0.47056` por bloque; ganó a la mezcla de PCA en 4/4 y perdió frente a E62 en 4/4. RMSE agregado de la mezcla supervisada: `9.20990 / 0.85866 / 1.59866 / 1.45681`, con más error de viento que E62 (`1.58847 / 1.44419`). No se incorporó al ensamble.

### E79 · Peso del especialista condicionado a la rapidez GFS

Las horas se agrupan por terciles de la media espacial de `sqrt(U² + V²)` en GFS. Antes de cada bloque se calculan los dos umbrales con GFS de todas las horas anteriores, usando solo las del horario de evaluación (múltiplos de 3 UTC). Con los pares de bloques ya puntuados `(WindSpecialist − E56, WRF − E56)` se ajusta por mínimos cuadrados el peso de cada componente en cada tercil. Los pesos se acotan a `[0, 0.5]` y se promedian al 50 % con `0.25`; un tercil sin datos y todo el primer bloque puntuado mantienen `0.25`. El historial y las correcciones de E56 no se cambian. Se reporta `RH/T/U/V` por bloque y en el agregado y el RMSE de viento de cada tercil usando grupos idénticos para ambos candidatos.

Los pesos aplicados quedaron entre **0.125 y 0.319**. Los deltas de *skill* fueron `0 / −0.00010 / −0.00026 / +0.00006`. RMSE agregado `U/V`: `1.58847 / 1.44419 → 1.58823 / 1.44496`; `RH,T` siguieron en `9.20990 / 0.85866`. Por tercil bajo, medio y alto (`93 / 186 / 160` horas), el RMSE `V` de E62 fue `1.45329 / 1.29955 / 1.59113`; en E79 fue `1.45376 / 1.29995 / 1.59242`. El tercil alto reúne **36.4 %** de las horas y **44.2 %** del error cuadrático de `V` de E62.

### E80 · Priorizar el error de `V` en regímenes de viento rápido

En cada corte interno se calcula el percentil `2/3` de rapidez media espacial GFS, solo con las filas de entrenamiento. La pérdida cuadrática de `V` lleva peso `1.5` en filas desde ese percentil y `1` en las demás, normalizado por la media de cada lote antes de tomar la raíz. `U` y la penalización de rapidez conservan su fórmula original. Se mantienen la selección de época, entradas, arquitectura y mezcla al 25 %. Además de los puntajes oficiales pareados, se reportará `V` en el tercil alto de evaluación definido usando solo GFS anterior al bloque, como en E79.

```bash
for inicio in 2024051900 2024060200; do
  PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i python3 -m train.evaluate_v5 --data-dir data \
    --family wind --inner-folds 2 --wind-high-speed-v-loss --block-start "$inicio" \
    --output-dir outputs/v5-wind-2fold-high-speed-v-loss || break
done
```

RMSE agregado `U/V` aislado `1.61374 / 1.42796 → 1.62759 / 1.43815`. La mezcla con E36 bajó **0.47662 → 0.47557**. En E62, la variante dio `0.49266 / 0.49241` frente a `0.49244 / 0.49483`, con RMSE agregado `U/V` de `1.55931 / 1.37138` frente a `1.55289 / 1.36669`; `RH,T` permanecieron en `9.64186 / 0.84971`. En el tercil alto, el cambio aislado de `V` fue `1.58771 → 1.58745`, prácticamente nulo; en E62 empeoró `1.52075 → 1.52369`. Ambos `.zip` tienen dos checkpoints íntegros.

### E81 · Ampliar la diversidad de cortes del especialista

La prueba E60 de uno frente a dos cortes fue el mayor avance del especialista. E81 mantiene la arquitectura, pérdida, anclaje y características nativas y pide tres cortes al mismo generador, promediados por igual. Se compara con los mismos `0.35665` de viento aislado, `0.47662` de E60 y `0.49343` de E62. Los dos bloques se eligieron antes de ejecutar esta variante.

```bash
for inicio in 2024051900 2024060200; do
  PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i python3 -m train.evaluate_v5 --data-dir data \
    --family wind --inner-folds 3 --block-start "$inicio" \
    --output-dir outputs/v5-wind-3fold || break
done
```

Se verificaron tres checkpoints íntegros por bloque. El RMSE agregado `U/V` aislado pasó de `1.61374 / 1.42796` a `1.60400 / 1.41436`. E60 bajó **0.47662 → 0.47642**. En E62 los resultados fueron `0.49388 / 0.49274` frente a `0.49244 / 0.49483`, y `U/V` pasaron de `1.5529 / 1.3667` a `1.5565 / 1.3673`. `RH,T` siguieron en `9.6419 / 0.8497`. El generador reelige las validaciones internas con el número de cortes; no fue solo añadir un checkpoint a los dos anteriores.

### E82 · Escalas espaciales del error de viento

Se descompone el residuo por hora de `U,V` de E56 y E62 con una DCT-II ortonormal sobre ambos ejes WRF. Se separan longitudes de onda mayores o iguales a 12 celdas de las menores a 12 celdas, usando la frecuencia radial `sqrt((k_lat / (2H))² + (k_lon / (2W))²)` por celda. Se incluye el modo constante en las escalas grandes. La suma de ambos errores cuadrados debe recuperar el error cuadrático total sin términos cruzados. Es un diagnóstico de los bloques de desarrollo, no una corrección ni una predicción de la mejora posible.

Los **62 modos grandes** de E62 contienen el **50.47 %** del error cuadrático de `U` y el **52.86 %** de `V`; el resto corresponde a los **2 388 modos finos**. MSE grande de `U/V` de E56 a E62: `1.30231 / 1.11796 → 1.27347 / 1.10242`; MSE fino: `1.26778 / 0.99080 → 1.24978 / 0.98325`. En 5–19 may, `V` empeoró en los dos grupos. La reconstrucción espectral recuperó el MSE directo en todas las horas; `RH,T` fueron idénticas en ambos modelos y el *skill* total fue **0.48168 → 0.48400**.

### E83 · DirectConvNeXt con menor ancho base

Se usa el parámetro nativo `base_dim=48` en DirectConvNeXt. Las anchuras derivadas de la U-Net cambian juntas; no se modifica el codificador regional, ni las entradas, anclaje, semillas, pérdida o selección de época. Menor capacidad puede reducir el sobreajuste cuando solo hay unas semanas efectivas de WRF por corte interno. Se reemplaza solo Direct en E55 y E62, con comparación por bloque y variable idéntica a E70.

```bash
for inicio in 2024051900 2024060200; do
  PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i python3 -m train.evaluate_v5 --data-dir data \
    --family direct --inner-folds 2 --direct-narrow --block-start "$inicio" \
    --output-dir outputs/v5-direct-2fold-narrow || break
done
```

El modelo estrecho tiene **1.78 M** parámetros frente a **2.61 M**. Ambos `.zip` contienen dos checkpoints íntegros. RMSE `RH/T/U/V` aislado `10.9740 / 0.9781 / 1.6551 / 1.4308 → 10.7729 / 1.0136 / 1.6728 / 1.4513`. La mezcla E62 obtuvo `0.49176 / 0.49371` frente a `0.49244 / 0.49483`. Su RMSE agregado pasó de `9.6419 / 0.8497 / 1.5529 / 1.3667` a `9.6163 / 0.8532 / 1.5557 / 1.3705`.

### E84 · Corregir el ciclo diario de `RH,T`

Se ajusta por celda el residuo `WRF − E62` de `RH,T` con seno y coseno de 24 y 12 horas. En cada bloque se centran esas cuatro características y los residuos por su media en bloques **anteriores** y se usa *ridge* con `λ = 0.25 × n`; se aplica el 50 % de la corrección, sin intercepto, con `RH` acotada a `[0,100]`. No se utiliza información del WRF del bloque puntuado. El primer bloque puntuado se deja igual al control. Se compara en las 439 horas de E62 y se conserva el viento exactamente.

RMSE agregado `RH/T` `9.20990 / 0.85866 → 9.19484 / 0.85633`; `U,V` quedaron en `1.58847 / 1.44419`. Los deltas de *skill* fueron `0 / +0.00098 / +0.00054 / +0.00023`. La temperatura mejoró en los tres bloques con corrección, pero `RH` pasó de **8.97173 a 8.97461 pp** al final de junio. No se agrega otra opción al evaluador por este margen de **0.00043** en desarrollo.

### E85 · Validación interna corta para ambos anclajes MOS

E40 midió un cambio de 14 a 7 días solo para el MOS con anclaje WRF. E85 ejecuta las dos fechas del piloto con el otro anclaje y las mismas cinco validaciones internas de siete días. Se comparan el MOS anclado a GFS de 7 y 14 días y los promedios 50/50 de ambos anclajes con la misma longitud interna, contra E36 (**0.46996** en estas 216 horas). No se aplica corrección por análogos en el piloto: si gana en ambos bloques, se puede repetir en las fechas faltantes antes de recalcular todo el historial de E62.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --block-start "$inicio" \
    --output-dir outputs/v5-mos-5fold-gfs-anchor-val7 || break
done
```

En las 216 horas, el MOS WRF pasó de **0.46395 a 0.46854** y el MOS GFS de **0.46747 a 0.47218**. La mezcla de siete días pasó de los controles `0.46606 / 0.47393` a `0.47025 / 0.47955`. Su RMSE agregado `RH/T/U/V` pasó de `10.01083 / 0.90003 / 1.61528 / 1.43284` a `9.91245 / 0.88340 / 1.61069 / 1.41977`. `U` quedó prácticamente igual en el primer bloque. Se ejecuta el mismo comando solo para `2024042100`, `2024050500`, `2024061600`; luego se promedian al 50 % los mapas GFS y WRF de siete días en los cinco bloques y se recalcula el historial de corrección desde el bloque inicial. No se mezclan anclajes de 7 y 14 días.

Con los cinco bloques completos, generar el promedio y volver a puntuar la corrección desde abril:

```bash
python3 - <<'PY'
from pathlib import Path
import numpy as np
from train.calibracion_gfs import ROLLING_BOUNDARIES, load_fold_predictions, split_rows

with np.load("data/train.npz") as data:
    times, truth = data["times"], data["Y"]

outputs = Path("outputs")
destination = outputs / "v5-mos-5fold-anchor-mean-val7"
sources = (outputs / "v5-mos-5fold-val7", outputs / "v5-mos-5fold-gfs-anchor-val7")
folds = []
for start, end in zip(ROLLING_BOUNDARIES, ROLLING_BOUNDARIES[1:]):
    _, rows = split_rows(times, start, end)
    filename = f"{start}.npz"
    control, anchored = [
        load_fold_predictions(directory / filename, times[rows], truth[rows].shape)
        for directory in sources
    ]
    folds.append((filename, times[rows], (control + anchored) * 0.5))

destination.mkdir()
for filename, stamps, prediction in folds:
    np.savez_compressed(destination / filename, times=stamps, predictions=prediction)
PY

python3 -m train.mos_residual --data-dir data \
  --mos-dir outputs/v5-mos-5fold-anchor-mean-val7 --analog-bias 1 --analog-strength 0.5 \
  --direct-dir outputs/v5-direct-2fold --wind-dir outputs/v5-wind-2fold
```

En las 518 horas, el RMSE `RH/T/U/V` del promedio de siete días pasó de `9.18109 / 0.88220 / 1.62190 / 1.47112` a `9.12960 / 0.87677 / 1.61994 / 1.46697`. Perdió por **0.00062** en 5–19 may y por **0.00153** en 16 jun–1 jul. En el ensamble corregido de 439 horas el RMSE pasó de `9.2099 / 0.8587 / 1.5885 / 1.4442` a `9.1575 / 0.8568 / 1.5884 / 1.4430`; los *skills* por bloque fueron `0.47650 / 0.49507 / 0.49715 / 0.47360`, frente a `0.47718 / 0.49244 / 0.49483 / 0.47419`. Los resultados son de desarrollo y el avance no se repite en la mayoría de los bloques corregidos.

### E86 · Separar el corte de puntuación del contexto GFS

Los promedios centrados nativos necesitan hasta 84 h por delante. En el evaluador histórico previo, el GFS se recorta al fin de cada bloque, de modo que las últimas horas tienen menos contexto y un pronóstico de una misma hora puede variar al cambiar el final del bloque. E86 conserva las mismas filas de ajuste y predicción de E85, y proporciona GFS de `train.npz` hasta 84 h después del límite exclusivo, donde exista. El reprocesamiento no usa `Y` del bloque ni posterior. Se miden las 216 horas de 19 may–16 jun y se separan las últimas 84 h de cada bloque para observar el efecto de borde. Esto mide un modo histórico con ese GFS disponible y no confirma el desempeño de un pronóstico operativo sin él.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-val-days 7 --outer-gfs-lookahead --block-start "$inicio" \
    --output-dir outputs/v5-mos-val7-lookahead-wrf || break
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --outer-gfs-lookahead --block-start "$inicio" \
    --output-dir outputs/v5-mos-val7-lookahead-gfs || break
done
```

Resultado preliminar del anclaje GFS: **0.47218 → 0.47206** en 216 horas. En las últimas 84 h de cada bloque (48 horas puntuables en total), **0.46433 → 0.46382**; las otras 168 predicciones quedaron iguales. RMSE agregado `RH/T/U/V`: `9.80595 / 0.90212 / 1.61446 / 1.42969 → 9.79274 / 0.90318 / 1.61449 / 1.43068`.

Para el anclaje WRF, antes de atribuir diferencias al contexto, se reproduce el control de siete días con el mismo notebook y entorno del candidato y **sin** `--outer-gfs-lookahead`, en `outputs/v5-mos-val7-lookahead-control-wrf`. Las métricas internas WRF y GFS son distintas entre sí y no sirven para verificar la equivalencia con el control WRF histórico. Los resultados del promedio se cierran después de comparar las dos ejecuciones WRF contemporáneas.

El nuevo control WRF reprodujo el artefacto anterior **exactamente** en ambos bloques. Con el contexto extendido, el WRF aislado pasó **0.46854 → 0.46849**. Ambos anclajes conservaron sus predicciones exactas fuera de las últimas 84 h. Para la media de anclajes, el RMSE `RH/T/U/V` en 216 horas pasó de `9.91245 / 0.88340 / 1.61069 / 1.41977` a `9.89393 / 0.88459 / 1.61077 / 1.42069`. En las 48 horas de borde pasó de `10.62325 / 0.93881 / 1.54084 / 1.43547` a `10.54529 / 0.94381 / 1.54122 / 1.43955`.

### E87 · Entradas regionales de deformación del viento

En la malla GFS se añaden `∂U/∂x − ∂V/∂y` y `∂V/∂x + ∂U/∂y`, con escalado de `10⁵` como en la divergencia y vorticidad que ya usa `v5`. Las dos combinaciones completan las componentes de deformación horizontal junto con las derivadas ya disponibles. A diferencia de E41, se dan a la representación regional, sin agregar canales a la malla WRF. Se cambian solo las entradas del MOS anclado a GFS; se mantienen cinco cortes de siete días, contexto truncado y el promedio 50/50 con el MOS WRF de E85. Se compara con **0.47218** aislado y **0.47493** para la media en 216 horas.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --mos-wind-deformation --block-start "$inicio" \
    --output-dir outputs/v5-mos-gfs-val7-deformation || break
done
```

El *skill* de la mezcla fue `0.47032 / 0.47968` frente a `0.47025 / 0.47955`. RMSE agregado `RH/T/U/V`: `9.91245 / 0.88340 / 1.61069 / 1.41977 → 9.90873 / 0.88341 / 1.61047 / 1.41940`. `U` empeoró ligeramente en mayo y `T` a inicios de junio.

### E88 · Cobertura de regímenes GFS sin consultar objetivos

Se usa como referencia común el GFS hasta el 16 jun (exclusivo), únicamente en horas UTC múltiplos de tres. Se sustrae la climatología GFS de cada hora UTC y se divide por su desviación histórica por celda y variable en la malla submuestreada de E37. Para cada fila de los dos tramos de comparación, se toma la menor distancia cuadrática media a una fila de **igual hora UTC** de la referencia. Se informa mediana, percentil 90 y fracción de test por encima del percentil 90 de fines de junio. También se comparan la rapidez media, `V` medio y las anomalías de `RH,T` en GFS. No se carga WRF ni se ajusta un pronóstico.

Sobre una referencia de **868 horas**, la mediana de distancia pasó de **0.94700** a **1.11366** y el percentil 90 de **1.42660** a **1.53162**. La rapidez media GFS pasó de `2.76416 a 3.03533 m/s`, y `V` medio de `1.23678 a 1.11370 m/s`. La anomalía media de `RH` pasó de `−3.91691 a −9.22236 pp` y la de `T` de `−1.61034 a −1.78750 K`, siempre respecto de la misma climatología GFS. La distancia es un diagnóstico de cobertura, no una relación calibrada con el error WRF.

### E89 · Un componente MOS con el historial reciente

Se replica el recorte de 60 días de E24 en el MOS anclado a GFS con cinco cortes de siete días, conservando las entradas de E85, métricas y GFS disponible para la inferencia. El cambio prueba si el historial más cercano al corte compensa la pérdida de muestras antiguas. La mezcla conserva intacto su 50 % de MOS WRF con historial completo. Los controles externos prefijados son **0.47218** para MOS GFS de historial completo y **0.47493** para la media de E85 en las mismas 216 horas.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --history-days 60 --block-start "$inicio" \
    --output-dir outputs/v5-mos-gfs-val7-history60 || break
done
```

La mezcla dio `0.47678 / 0.48464`, frente a `0.47025 / 0.47955`. RMSE agregado `RH/T/U/V`: `9.91245 / 0.88340 / 1.61069 / 1.41977 → 9.71591 / 0.87340 / 1.59664 / 1.40866`. El MOS GFS aislado empeoró `U` en el segundo bloque (`1.59914 → 1.60913`), aunque la mezcla bajó ese RMSE. Se repite el comando para `2024042100`, `2024050500` y `2024061600`. Para la fase corregida se promedian los cinco bloques de `outputs/v5-mos-5fold-val7` y `outputs/v5-mos-gfs-val7-history60` al 50 %, recreando el historial de análogos desde abril como en E85. Se mantienen Direct y el especialista de viento sin cambios.

En las 518 horas, el MOS GFS aislado pasó de **0.47243 a 0.47362**, con regresión agregada de `U` pese a mejorar las otras tres variables. En la media E89, los cuatro RMSE bajaron frente a E85: `9.12960 / 0.87677 / 1.61994 / 1.46697 → 8.99918 / 0.86857 / 1.61230 / 1.45783`. Solo perdió 21 abr–5 may (**−0.00042**). Los cinco promedios alineados se guardaron en `outputs/v5-mos-val7-anchor-mean-history60`. En las 439 horas con análogos y componentes neuronales, E89 obtuvo `0.47594 / 0.49722 / 0.49844 / 0.47552` frente a `0.47718 / 0.49244 / 0.49483 / 0.47419` de E62. RMSE agregado `RH/T/U/V`: `9.2099 / 0.8587 / 1.5885 / 1.4442 → 9.0978 / 0.8538 / 1.5880 / 1.4412`.

### E90 · Sesgo de análogos más conservador sobre E89

Cambiar solo `--analog-strength` a `0.25` en el ensamble corregido de E89. Las predicciones base, los vecinos, el historial cronológico de residuos y los modelos neuronales quedan fijos. Se mide en las 439 horas, sin elegir una fuerza por fecha.

```bash
python3 -m train.mos_residual --data-dir data \
  --mos-dir outputs/v5-mos-val7-anchor-mean-history60 --analog-bias 1 --analog-strength 0.25 \
  --direct-dir outputs/v5-direct-2fold --wind-dir outputs/v5-wind-2fold
```

El RMSE agregado del ensamble `RH/T/U/V` pasó de `9.0978 / 0.8538 / 1.5880 / 1.4412` a `9.1008 / 0.8613 / 1.5946 / 1.4491`. Los deltas por bloque fueron `−0.00226 / −0.00443 / −0.00071 / −0.00275`. La mejora marginal del MOS corregido aislado no justifica la degradación después de añadir los componentes neuronales.

### E91 · Historial reciente en el anclaje WRF

Se usa el mismo recorte de 60 días en el MOS con climatología WRF y cinco cortes de siete días. El control de esa rama es el MOS WRF de historial completo de E85/E89. El anclaje GFS se mantiene en los artefactos de E89 de 60 días; solo se reemplaza la mitad WRF de ese ensamble no corregido.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-val-days 7 --history-days 60 --block-start "$inicio" \
    --output-dir outputs/v5-mos-wrf-val7-history60 || break
done
```

La mezcla dio `0.47444 / 0.47873` frente a `0.47678 / 0.48464`. RMSE agregado `RH/T/U/V`: `9.71591 / 0.87340 / 1.59664 / 1.40866 → 9.75781 / 0.89020 / 1.60696 / 1.41488`. El modelo WRF aislado mejoró `RH,U,V` en el agregado pero empeoró `T`, de `0.89991 a 0.92531 K`; perdió la segunda fecha. No se amplía.

### E92 · Cambios de rapidez y dirección GFS

La rama GFS reciente añade en la malla gruesa `rapidez(t) − rapidez(t−6 h)` y el seno del ángulo orientado del viento de `t−6 h` a `t`, obtenido del producto cruzado de los dos vectores normalizados. Sin una hora exacta a −6 h, ambas entradas valen cero; el giro también vale cero si alguna rapidez es menor a `0.2 m/s`. No se agregan canales WRF ni se usa GFS posterior al bloque. Se mantienen las cinco ventanas de siete días y el recorte de 60 días de E89. Se usan las 216 horas fijas del piloto.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --history-days 60 --mos-wind-change --block-start "$inicio" \
    --output-dir outputs/v5-mos-gfs-val7-history60-wind-change || break
done
```

La mezcla dio `0.47676 / 0.48470` frente a `0.47678 / 0.48464`. RMSE agregado `RH/T/U/V`: `9.71591 / 0.87340 / 1.59664 / 1.40866 → 9.72464 / 0.87343 / 1.59576 / 1.40845`. El menor error de viento no compensó por un margen útil el retroceso termodinámico.

### E93 · DirectConvNeXt con un historial de 60 días

Se restringe solo el tramo disponible para ajustar Direct. Se conservan arquitectura nativa, dos cortes internos, anclaje, entradas, semillas y regla de elección de época. Para medir, se reemplaza Direct en el ensamble corregido de E89, con su mismo historial de análogos y especialista de viento, y en la mezcla no corregida de MOS E89 con Direct (control **0.48831**). Los controles actual y reciente se evalúan sobre los mismos 216 timestamps.

```bash
for inicio in 2024051900 2024060200; do
  PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i python3 -m train.evaluate_v5 --data-dir data \
    --family direct --inner-folds 2 --history-days 60 --block-start "$inicio" \
    --output-dir outputs/v5-direct-2fold-history60 || break
done
```

El Direct corto bajó la mezcla no corregida **0.48831 → 0.47919**. En el ensamble corregido dio `0.48914 / 0.49163`, frente a `0.49722 / 0.49844`. El RMSE agregado `RH/T/U/V` pasó de `9.4840 / 0.8383 / 1.5491 / 1.3586` a `9.8306 / 0.8527 / 1.5596 / 1.3696`. Se verificaron dos checkpoints por bloque. La reducción del historial también alteró las fechas internas elegidas por el generador; no se atribuye la caída exclusivamente a la cantidad de muestras.

### E94 · Anclaje MOS parcial a la anomalía GFS

La rama de 60 días aprende alrededor de `climatología horaria WRF + 0.5 × (GFS interpolado − climatología horaria GFS interpolada)`. Las dos climatologías solo usan las filas internas de ajuste. El control de E89 suma el 100 % de esa anomalía. Aquí se cambia el anclaje de las cuatro variables del MOS reciente; se conservan cinco cortes de siete días, entradas, algoritmo de ajuste y el promedio fijo con el MOS WRF de historial completo. No se reajustan pesos con las etiquetas externas.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-gfs-anchor-share 0.5 --mos-val-days 7 --history-days 60 \
    --block-start "$inicio" --output-dir outputs/v5-mos-gfs-val7-history60-anchor50 || break
done
```

El anclaje parcial redujo `T,U,V` en el modelo aislado, pero el RMSE `RH` aumentó de `9.65292 a 9.89388 pp`. En la media con WRF, los *skills* fueron `0.47238 / 0.48277` frente a `0.47678 / 0.48464`. RMSE agregado `RH/T/U/V`: `9.71591 / 0.87340 / 1.59664 / 1.40866 → 9.90839 / 0.88181 / 1.59972 / 1.40828`.

### E95 · Peso MOS condicionado por altitud y hora

Se usa el ajuste de `--mos-stratified` de E10 únicamente para el MOS GFS de 60 días. Sus pesos se ajustan sobre predicciones de los cortes internos previos con el mismo retorno al peso global para grupos sin datos. El control pondera kernel y regresión local por variable, sin distinguir horas ni altitudes. En ambos casos se combina 50/50 con MOS WRF de historial completo, que permanece intacto. Se comparan el MOS GFS aislado y la mezcla en las 216 horas de E89.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --history-days 60 --mos-stratified \
    --block-start "$inicio" --output-dir outputs/v5-mos-gfs-val7-history60-stratified || break
done
```

En las 216 horas, la mezcla dio `0.47850 / 0.48570` frente a `0.47678 / 0.48464`; RMSE `RH/T/U/V`: `9.71591 / 0.87340 / 1.59664 / 1.40866 → 9.67745 / 0.86964 / 1.59548 / 1.40497`. La extensión ejecuta solo `2024042100`, `2024050500` y `2024061600`. Luego se promedian los cinco artefactos estratificados con `outputs/v5-mos-5fold-val7` y se vuelven a medir en 518 horas sin corrección y 439 con los componentes de E89.

En las 518 horas, el MOS GFS aislado pasó de **0.47362 a 0.47500**. La media de ambos anclajes bajó los RMSE `RH/T/U/V` de `8.99918 / 0.86857 / 1.61230 / 1.45783` a `8.97973 / 0.86571 / 1.61138 / 1.45588`. `U` en abril y `V` al final de junio cambiaron menos de `0.0002 m/s` y empeoraron ligeramente. Con corrección y redes fijas, los *skills* por bloque fueron `0.47655 / 0.49820 / 0.49878 / 0.47575`, frente a `0.47594 / 0.49722 / 0.49844 / 0.47552` de E89. RMSE agregado `RH/T/U/V`: `9.0978 / 0.8538 / 1.5880 / 1.4412 → 9.0824 / 0.8517 / 1.5876 / 1.4404`. El comando de E89 con `--mos-dir outputs/v5-mos-val7-anchor-mean-history60-stratified` reproduce esta evaluación.

### E96 · Estratificación en los dos anclajes

Se repite el ajuste por altitud y hora UTC solo para el MOS WRF con cinco cortes de siete días e historial completo. La segunda mitad de la mezcla es el MOS GFS de 60 días estratificado de E95. La comparación aísla el cambio de ponderación de la rama WRF. Controles predefinidos en 216 horas: MOS WRF aislado **0.46854** y mezcla E95 **0.48211**.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-val-days 7 --mos-stratified --block-start "$inicio" \
    --output-dir outputs/v5-mos-wrf-val7-stratified || break
done
```

La mezcla dio `0.47836 / 0.48591` frente a `0.47850 / 0.48570`. RMSE agregado `RH/T/U/V`: `9.67745 / 0.86964 / 1.59548 / 1.40497 → 9.68250 / 0.86878 / 1.59567 / 1.40504`. Se conserva la rama WRF de peso global de E95.

### E97 · Estabilidad de la ganancia de E95

Se reutiliza el remuestreo de E63: 10 000 réplicas pareadas (semilla `42`), tramos de tres días calendario dentro de cada bloque y peso de bloque fijo por cantidad de horas. Cada réplica reutiliza los mismos tramos para E62, E89 y E95. Se recalcula el *skill* con los errores cuadrados agregados y se informa el intervalo central del 95 %. La prueba mide sensibilidad a los episodios del conjunto de desarrollo, sin incorporar nuevas fechas ni corregir la selección previa de modelos.

Las réplicas de E95 superaron a E89 y E62 en los dos contrastes. Para E95−E89, los intervalos de cambio del RMSE fueron `[-0.02047, -0.01017]` en `RH`, `[-0.00237, -0.00174]` en `T`, `[-0.00081, -0.00011]` en `U` y `[-0.00096, -0.00063]` en `V`. Para E95−E62, `U` fue la única variable cuyo intervalo incluyó cero (`[-0.00365, +0.00186]`). Esto no cuantifica la incertidumbre de julio–agosto.

### E98 · Calibrar el anclaje GFS por celda y variable

En las filas de entrenamiento de cada corte se calcula la pendiente entre las anomalías de GFS interpolado y WRF, tras restar sus climatologías por hora UTC. La pendiente se acota a `[0,1]` y se promedia con `1` para conservar entre 50 % y 100 % de la anomalía en el anclaje; cuando GFS no varía, se usa pendiente cero. Frente a E94, el factor es espacial y se estima con datos anteriores, sin usar las etiquetas internas de evaluación ni externas. Se conserva la estratificación, las cinco validaciones de siete días, el historial de 60 días y la mezcla 50/50 con WRF de E95.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-calibrated-anchor --mos-val-days 7 --history-days 60 --mos-stratified \
    --block-start "$inicio" --output-dir outputs/v5-mos-gfs-val7-history60-calibrated || break
done
```

El MOS GFS calibrado ganó ambas fechas por separado, con RMSE agregado `RH/T/U/V` de `9.64748 / 0.88029 / 1.60400 / 1.41388`, frente a `9.58899 / 0.89390 / 1.60953 / 1.41894`. En la mezcla, los *skills* fueron `0.47820 / 0.48579` frente a `0.47850 / 0.48570`. RMSE agregado `RH/T/U/V` de la mezcla: `9.67745 / 0.86964 / 1.59548 / 1.40497 → 9.72340 / 0.86750 / 1.59502 / 1.40472`.

### E99 · Más información regional en la regresión local

La regresión local de la rama GFS estratificada recibe 48 componentes principales GFS en lugar de 24, estimadas de la misma forma solo con entradas anteriores de cada corte. El kernel regional conserva sus componentes y su ajuste. No cambian los datos, cortes, anclaje ni la regla de ponderación. Se mide el MOS GFS aislado y su mezcla 50/50 con WRF, con los controles de E98: **0.47706** y **0.48211**.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --history-days 60 --mos-stratified --mos-local-pcs 48 \
    --block-start "$inicio" --output-dir outputs/v5-mos-gfs-val7-history60-localpcs48 || break
done
```

La media con WRF dio `0.47847 / 0.48618`, frente a `0.47850 / 0.48570`. RMSE agregado `RH/T/U/V`: `9.67745 / 0.86964 / 1.59548 / 1.40497 → 9.68225 / 0.86768 / 1.59570 / 1.40448`. No se repite en los otros tres bloques.

### E100 · Selección de análogos usando el pronóstico MOS

Se sustituye el vector de búsqueda de E37 por el mapa sin corregir de E95, submuestreado cada cinco celdas en ambos ejes WRF y con los cuatro canales. Se sigue usando solo el historial de bloques anteriores para la estandarización, la penalización por diferencia de hora, la elección de hasta 24 vecinos y el cálculo de residuos `WRF − MOS`. El candidato conserva todos los pesos de E95; se cambia únicamente qué pronósticos anteriores se reconocen como análogos.

RMSE agregado `RH/T/U/V`: `9.08242 / 0.85171 / 1.58757 / 1.44042 → 9.03670 / 0.85097 / 1.58813 / 1.44107`. Los *skills* por bloque fueron `0.47669 / 0.49891 / 0.50062 / 0.47478`, frente a `0.47655 / 0.49820 / 0.49878 / 0.47575`. El mejor bloque es desarrollo y no implica una mejora del objetivo global. No se incorpora al evaluador.

### E101 · Anclaje completo del viento con dos cortes

Con el mismo especialista de E60 se cambia solo de climatología WRF a GFS con sesgo horario corregido, como en E52. Ambas climatologías se estiman con las filas internas de ajuste. Se comparan dos cortes en ambos casos y las mezclas con el MOS de E95, sin corregir y con análogos y Direct fijos. El peso se mantiene en 25 %, solo en `U,V`.

El control con viento nativo sobre el MOS sin corregir tiene *skill* **0.48762** y RMSE `RH/T/U/V` de `9.67745 / 0.86964 / 1.56477 / 1.38293`. El ensamble corregido de E95 tiene *skill* **0.49834** y RMSE `9.4608 / 0.8366 / 1.5485 / 1.3573`, siempre en las mismas 216 horas.

```bash
for inicio in 2024051900 2024060200; do
  PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i python3 -m train.evaluate_v5 --data-dir data \
    --family wind --inner-folds 2 --wind-gfs-anchor --block-start "$inicio" \
    --output-dir outputs/v5-wind-2fold-gfs-anchor || break
done
```

Los resultados corregidos por bloque fueron `0.49866 / 0.49740`, frente a `0.49820 / 0.49878`. RMSE agregado `RH/T/U/V`: `9.4608 / 0.8366 / 1.5485 / 1.3573 → 9.4608 / 0.8366 / 1.5510 / 1.3595`. En la mezcla sin corregir, el *skill* bajó a **0.48678** y los RMSE `U/V` subieron de `1.56477 / 1.38293` a `1.56993 / 1.38589`. En el especialista aislado, `U/V` pasaron de `1.61374 / 1.42796` a `1.62977 / 1.43739`. Se verificaron dos checkpoints íntegros por bloque.

### E102 · Autoadvección de viento como entrada local

Se calculan en GFS `−(U ∂U/∂x + V ∂U/∂y)` y `−(U ∂V/∂x + V ∂V/∂y)` a la hora objetivo, en `m/s` por hora, y se interpolan a WRF. La señal combina velocidad y gradiente, a diferencia de las derivadas individuales de E41 o de la deformación regional de E87. Las dos columnas adicionales se incluyen solo en la regresión local del MOS GFS de E95; se conservan el kernel, los cortes, la estratificación, el historial y el MOS WRF. Se contrastan ambos bloques y el agregado con los mismos 216 timestamps del piloto de E95.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --history-days 60 --mos-stratified --mos-local-wind-advection \
    --block-start "$inicio" --output-dir outputs/v5-mos-gfs-val7-history60-local-advection || break
done
```

La mezcla dio `0.47871 / 0.48585` frente a `0.47850 / 0.48570`. RMSE `RH/T/U/V` agregado: `9.67745 / 0.86964 / 1.59548 / 1.40497 → 9.67392 / 0.86934 / 1.59512 / 1.40438`. El MOS GFS aislado bajó de `9.58899 / 0.89390 / 1.60953 / 1.41894` a `9.58279 / 0.89329 / 1.60864 / 1.41781`. Se conserva E95 para medir una señal distinta.

### E103 · Incidencia solar dependiente de la fecha

Se reutiliza el cálculo del vector solar del modelo original de Leo para reemplazar las tres columnas de incidencia en la ladera a `t`, `t−1 h` y `t−2 h`. La inclinación del terreno y la posición solar estiman la incidencia geométrica; no se estima nubosidad ni se aporta el día del año como una columna separada. Esta señal sí varía con el calendario. El piloto comprueba su transferencia en los dos bloques de E95, con el MOS regional, la rama WRF, los cortes y todo el resto fijos. No se incluye la autoadvección de E102.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --history-days 60 --mos-stratified --mos-seasonal-solar \
    --block-start "$inicio" --output-dir outputs/v5-mos-gfs-val7-history60-seasonal-solar || break
done
```

La mezcla dio `0.478498 / 0.485696` frente a `0.478504 / 0.485701`. RMSE agregado `RH/T/U/V`: `9.677454 / 0.869643 / 1.595485 / 1.404974 → 9.677767 / 0.869657 / 1.595477 / 1.404989`.

### E104 · Similitud no lineal condicionada por fase diurna

Los términos RBF y Laplaciano del kernel GFS de 60 días se multiplican por `0.75 + 0.25 cos(2π Δhora/24)`. Vale `1` a la misma hora y `0.5` con 12 horas de diferencia; el término lineal, los modos regionales y la selección cronológica de la regularización conservan sus reglas. La regresión local usa las entradas de E95, con solar de equinoccio. Se reestiman los pesos kernel/local a partir de las predicciones de validación interna, como en E95, y se mantiene el promedio 50/50 con el MOS WRF fijo. Se evalúan ambos bloques de mayo a junio con las mismas 216 horas.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --history-days 60 --mos-stratified --mos-kernel-diurnal \
    --block-start "$inicio" --output-dir outputs/v5-mos-gfs-val7-history60-kernel-diurnal || break
done
```

La media dio `0.47875 / 0.48576` frente a `0.47850 / 0.48570`. RMSE agregado `RH/T/U/V`: `9.67745 / 0.86964 / 1.59548 / 1.40497 → 9.67775 / 0.86952 / 1.59555 / 1.40380`. En el MOS GFS aislado, los cuatro RMSE bajaron de `9.58899 / 0.89390 / 1.60953 / 1.41894` a `9.57819 / 0.89325 / 1.60856 / 1.41489`. Se conserva E95.

### E105 · Ajuste MOS en la malla temporal de la métrica

El MOS GFS de E95 conserva los cinco cortes y el historial de 60 días. La climatología y el anclaje previo usan todas las filas internas de ajuste, y los canales GFS conservan su resolución de una hora. Solo pasan a los regresores las muestras de ajuste con hora UTC múltiplo de tres. Se mantiene la regla interna de regularización en cantidad de filas, por lo que su separación en horas aumenta al aplicarla sobre muestras más espaciadas. La validación interna para los pesos conserva las mismas horas puntuables de E95. Se compara la rama aislada y su media 50/50 con WRF fijo antes de la corrección. E104 queda desactivado.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --history-days 60 --mos-stratified --mos-score-hours-only \
    --block-start "$inicio" --output-dir outputs/v5-mos-gfs-val7-history60-score-hours || break
done
```

En el piloto, la media dio `0.47940 / 0.48662` frente a `0.47850 / 0.48570`. RMSE agregado de la mezcla `RH/T/U/V`: `9.67745 / 0.86964 / 1.59548 / 1.40497 → 9.61168 / 0.86472 / 1.59408 / 1.40884`. En la rama aislada, `9.58899 / 0.89390 / 1.60953 / 1.41894 → 9.55370 / 0.89439 / 1.62147 / 1.43755`. La extensión ejecuta solo `2024042100`, `2024050500` y `2024061600`; el resto se reutiliza. Se contrastarán las 518 horas con la media cruda de E95 (**0.48188**) y las 439 horas posteriores al arranque con el ensamble corregido (**0.48664**). Se regenerará el historial de análogos con las predicciones de E105, sin cambiar ni el criterio de selección ni la fuerza, y se usarán los mismos artefactos neuronales de E95.

En 518 horas, el MOS GFS aislado bajó de **0.47500 a 0.46976** y la media sin corregir perdió los tres bloques nuevos. RMSE agregado `RH/T/U/V` de la media: `8.97973 / 0.86571 / 1.61138 / 1.45588 → 8.95965 / 0.86401 / 1.61403 / 1.46201`. El ensamble corregido ganó 2/4; dio `0.47568 / 0.49880 / 0.49895 / 0.47511` frente a `0.47655 / 0.49820 / 0.49878 / 0.47575`, y sus RMSE pasaron de `9.0824 / 0.8517 / 1.5876 / 1.4404` a `9.0612 / 0.8509 / 1.5886 / 1.4438`. Se conserva E95.

### E106 · Prioridad espacial en el kernel regional

En el kernel de la rama GFS reciente se multiplica cada celda ya estandarizada por `0.25 + 0.75 exp(−d²/2)` antes de estimar los modos regionales. `d` es la distancia al centro de la malla WRF en grados equivalentes de latitud, corrigiendo la longitud por el coseno de la latitud central. El peso mínimo de 0.25 conserva información de celdas alejadas. Se mantiene el mismo número de modos, blanqueo y ajuste del kernel, la regresión local con todas las horas y el MOS WRF fijo de E95. Se puntúan las 216 horas del piloto cronológico habitual.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --history-days 60 --mos-stratified --mos-kernel-spatial-taper \
    --block-start "$inicio" --output-dir outputs/v5-mos-gfs-val7-history60-kernel-spatial || break
done
```

En el piloto, la mezcla dio `0.47987 / 0.48799` frente a `0.47850 / 0.48570`. RMSE agregado `RH/T/U/V`: `9.67745 / 0.86964 / 1.59548 / 1.40497 → 9.63858 / 0.86474 / 1.59019 / 1.40194`. Se extiende solo a `2024042100`, `2024050500` y `2024061600`. Se conservarán la media 50/50, el historial cronológico de corrección desde abril, la fuerza 0.5 y las redes de E95. Controles agregados predefinidos: **0.48188** en 518 horas para la media y **0.48664** en 439 horas para el ensamble corregido.

En las 518 horas, el MOS GFS aislado pasó de **0.47500 a 0.47853**. La media bajó los RMSE `RH/T/U/V` de `8.97973 / 0.86571 / 1.61138 / 1.45588` a `8.93120 / 0.86247 / 1.60552 / 1.45350`. El ensamble corregido dio `0.47759 / 0.49883 / 0.50010 / 0.47693` frente a `0.47655 / 0.49820 / 0.49878 / 0.47575`. El RMSE agregado bajó de `9.0824 / 0.8517 / 1.5876 / 1.4404` a `9.0581 / 0.8489 / 1.5843 / 1.4392`; hubo una pequeña regresión de `T` en el bloque del 19 de mayo y de `V` en el del 2 de junio. Para reproducir el ensamble, se usa el comando de E95 con `--mos-dir outputs/v5-mos-val7-anchor-mean-history60-kernel-spatial`.

### E107 · Peso espacial en el kernel del MOS WRF

Se aísla el mismo cambio de kernel de E106 en el MOS WRF con historial completo, cinco cortes de siete días y ponderación global kernel/local. La segunda mitad de la mezcla sigue siendo el MOS GFS reciente, estratificado y con peso espacial de E106. Se contrastan puntajes y RMSE de la rama WRF aislada y de la media 50/50 en las mismas 216 horas.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-val-days 7 --mos-kernel-spatial-taper --block-start "$inicio" \
    --output-dir outputs/v5-mos-wrf-val7-kernel-spatial || break
done
```

La mezcla dio `0.48148 / 0.48977` frente a `0.47987 / 0.48799`. RMSE agregado `RH/T/U/V`: `9.63858 / 0.86474 / 1.59019 / 1.40194 → 9.56427 / 0.86491 / 1.58518 / 1.39768`. En el MOS WRF aislado bajaron los cuatro errores de `10.19718 / 0.89991 / 1.62326 / 1.42327` a `10.03571 / 0.89677 / 1.61337 / 1.41529`. La extensión ejecuta solo `2024042100`, `2024050500` y `2024061600`; mantiene el GFS de E106 y reconstruye los residuos de análogos desde abril. Controles predefinidos: E106 **0.48358** en 518 horas para la media y **0.48768** en 439 horas para el ensamble corregido.

En las 518 horas, el WRF aislado pasó de **0.47339 a 0.47717** y la media redujo `RH/T/U/V` de `8.93120 / 0.86247 / 1.60552 / 1.45350` a `8.87905 / 0.86100 / 1.60064 / 1.44894`. El ensamble corregido dio `0.47840 / 0.49981 / 0.50094 / 0.47839` frente a `0.47759 / 0.49883 / 0.50010 / 0.47693`; RMSE agregado `9.0581 / 0.8489 / 1.5843 / 1.4392 → 9.0242 / 0.8474 / 1.5817 / 1.4369`. Se reproduce con `train.mos_residual`, `--mos-dir outputs/v5-mos-val7-both-kernel-spatial` y las opciones fijas de E106.

### E108 · Peso espacial en los modos compartidos de la regresión local

Se conserva el peso espacial de E107 en ambos kernels. Solo en la rama GFS reciente se usa ese mismo peso para estimar y proyectar los 24 modos regionales consumidos por la regresión local. Las entradas específicas de cada celda WRF y los modos del kernel quedan fijos; los pesos de mezcla kernel/local se vuelven a estimar en los cortes internos. Se compara contra la rama GFS de E106 y la media de E107 con el MOS WRF fijo, sobre el mismo piloto de 216 horas.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --history-days 60 --mos-stratified \
    --mos-kernel-spatial-taper --mos-local-spatial-taper \
    --block-start "$inicio" --output-dir outputs/v5-mos-gfs-val7-history60-both-tapers || break
done
```

Los *skills* de la mezcla fueron `0.48177 / 0.48992` frente a `0.48148 / 0.48977`. RMSE agregado `RH/T/U/V`: `9.56427 / 0.86491 / 1.58518 / 1.39768 → 9.56218 / 0.86387 / 1.58446 / 1.39762`. Se conserva E107.

### E109 · Prioridad espacial en la búsqueda de análogos

Se usa el mismo peso de E106 en las celdas GFS que ya usa la búsqueda de análogos (submuestreo cada dos celdas). El peso se aplica después de estandarizar por bloque previo y se normaliza para que la media de sus cuadrados sea uno; se conserva así la escala de la distancia espacial respecto a la penalización horaria en el caso de diferencias estandarizadas uniformes. Las predicciones, los residuos históricos, los 24 vecinos y la fuerza 0.5 de E107 se mantienen. Se mide el ensamble completo en 439 horas, con los residuos de abril como arranque.

Los *skills* por bloque fueron `0.47833 / 0.50035 / 0.50150 / 0.47823` frente a `0.47840 / 0.49981 / 0.50094 / 0.47839`. RMSE agregado `RH/T/U/V`: `9.02419 / 0.84741 / 1.58166 / 1.43693 → 9.00767 / 0.84726 / 1.58151 / 1.43687`. No se incorpora este peso al evaluador.

### E110 · Escala más corta para el kernel GFS

El kernel de la rama GFS reciente conserva el peso `0.25 + 0.75 exp(−(d/σ)²/2)`, con `σ=0.6°` (unos 67 km) en lugar de `1°`. Se mantienen la proyección de la regresión local sin peso espacial, la rama WRF de E107, el historial de 60 días y las ponderaciones externas fijas. Se miden la rama aislada y la mezcla sobre los 216 timestamps del piloto habitual. No se implementa el cambio de análogos de E109.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --history-days 60 --mos-stratified \
    --mos-kernel-spatial-taper --mos-spatial-taper-scale 0.6 \
    --block-start "$inicio" --output-dir outputs/v5-mos-gfs-val7-history60-kernel-scale06 || break
done
```

Los *skills* de la mezcla fueron `0.48159 / 0.49022` frente a `0.48148 / 0.48977`. RMSE agregado `RH/T/U/V`: `9.56427 / 0.86491 / 1.58518 / 1.39768 → 9.56100 / 0.86509 / 1.58340 / 1.39679`. El GFS aislado bajó sus cuatro RMSE de `9.51274 / 0.88352 / 1.59811 / 1.41210` a `9.49981 / 0.88179 / 1.59441 / 1.40975`. No se amplía ni se cambia la escala de E107.

### E111 · Historial completo para el MOS anclado a GFS con peso espacial

Se elimina el límite de 60 días de la rama GFS de E107, con el peso espacial de 1° y la ponderación local/kernel por altitud y hora intactos. Al ampliar el tramo para ajustar se amplía también el período en el que se pueden elegir los cinco cortes internos de siete días. La rama WRF con peso espacial de E107 se reutiliza sin cambios. Se contrastan el GFS aislado y el promedio 50/50 en los 216 timestamps habituales, sin repetir controles ni mirar la reserva para evaluar.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --mos-stratified --mos-kernel-spatial-taper \
    --block-start "$inicio" --output-dir outputs/v5-mos-gfs-val7-full-history-kernel-spatial || break
done
```

Los *skills* de la mezcla fueron `0.47400 / 0.48466` frente a `0.48148 / 0.48977`. RMSE agregado `RH/T/U/V`: `9.56427 / 0.86491 / 1.58518 / 1.39768 → 9.76507 / 0.87600 / 1.59983 / 1.41084`. En GFS aislado, el RMSE pasó de `9.51274 / 0.88352 / 1.59811 / 1.41210` a `9.67067 / 0.88758 / 1.60227 / 1.41983`.

### E112 · Advección termodinámica en el MOS local

Se reutilizan los canales de advección de `T` y `RH` que el `v5` ya calcula en GFS para la rama regional, se interpolan a la malla WRF y se incorporan a la regresión local de la rama de 60 días. El kernel de ambas ramas, la autoadvección de viento desactivada, los pesos espaciales de E107 y la media 50/50 se mantienen. Se reestiman solo los ajustes que dependen de las entradas locales, con los mismos cortes internos, y se evalúan las 216 horas pareadas.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --history-days 60 --mos-stratified \
    --mos-kernel-spatial-taper --mos-local-thermo-advection \
    --block-start "$inicio" --output-dir outputs/v5-mos-gfs-val7-history60-thermo-advection || break
done
```

Los *skills* de la mezcla fueron `0.48178 / 0.48986` frente a `0.48148 / 0.48977`. RMSE agregado `RH/T/U/V`: `9.56427 / 0.86491 / 1.58518 / 1.39768 → 9.55974 / 0.86463 / 1.58460 / 1.39721`. Se conserva E107.

### E113 · DirectConvNeXt de dos cortes con ponderación por recencia

Se activa la opción nativa de ponderación de E45 en los dos cortes de Direct, sin eliminar muestras como en E93. Se mantienen semillas, épocas y selección de checkpoint. E107 conserva su MOS con historial de análogos desde abril y el especialista de viento. Se evalúan tres comparaciones pareadas de 216 horas: Direct solo (**0.44754**), combinación con MOS sin corregir (**0.49210**) y ensamble completo (**0.50023**). Direct conserva su peso del 25 % en ambas mezclas; el RMSE `RH/T/U/V` del control corregido es `9.4018 / 0.8331 / 1.5436 / 1.3538`.

```bash
for inicio in 2024051900 2024060200; do
  PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i python3 -m train.evaluate_v5 --data-dir data \
    --family direct --inner-folds 2 --direct-recency --block-start "$inicio" \
    --output-dir outputs/v5-direct-2fold-recency || break
done
```

El ensamble corregido dio `0.49863 / 0.50067` frente a `0.49981 / 0.50094`. RMSE agregado `RH/T/U/V`: `9.4018 / 0.8331 / 1.5436 / 1.3538 → 9.3759 / 0.8355 / 1.5459 / 1.3576`. La mezcla sin corregir pasó de **0.49210 a 0.49120**, y se verificaron los dos checkpoints de cada bloque.

### E114 · Error de viento respecto al flujo GFS

Se reconstruye E107 desde el bloque de arranque con los pesos fijos. En cada celda y hora se proyecta el vector de error del ensamble sobre el viento GFS interpolado y sobre su perpendicular. Se agrupan las celdas por rapidez GFS con límites fijos `0.5`, `2` y `4 m/s`. El tramo por debajo de `0.5 m/s` se informa aparte porque la orientación del flujo es poco informativa allí. Para comprobar la descomposición se verifica que la suma de los cuadrados proyectados sea el cuadrado de la norma del error. No se modifica ninguna predicción ni se consulta otra fecha.

La reconstrucción dio *skill* **0.48870255** y RMSE `RH/T/U/V` de `9.02419 / 0.84741 / 1.58166 / 1.43693`.

| Rapidez GFS (m/s) | Muestras | % del error cuadrático de viento | RMSE vectorial (m/s) | RMSE paralelo / transversal (m/s) |
|---|---:|---:|---:|---:|
| < 0.5 | 96 383 | 9.72 % | 2.22598 | — |
| [0.5, 2) | 586 261 | 50.68 % | 2.06042 | 1.50605 / 1.40611 |
| [2, 4) | 357 824 | 35.79 % | 2.21631 | 1.61059 / 1.52250 |
| ≥ 4 | 35 082 | 3.81 % | 2.31082 | 1.61266 / 1.65506 |

En el grupo `≥ 4 m/s`, la participación del componente paralelo varió de **40 % a 58 %** según el bloque. El RMSE vectorial es más alto allí, pero son pocas celdas: **3.3 %** de las muestras y **3.8 %** del error cuadrático. Una corrección que solo actúe en ese grupo tendría poco alcance sobre el error total de estas fechas.

### E115 · Persistencia a la misma hora UTC

Se agregan las anomalías de `RH,T,U,V` del GFS a `t−24 h` a la representación regional del MOS reciente, además de los retrasos nativos hasta seis horas y las medias centradas. Se exige el timestamp exacto: si no existe, la anomalía es cero, que representa su climatología horaria. Los dos ajustes que usan componentes regionales reciben los nuevos canales; se conservan el peso espacial de E107, las entradas locales interpoladas existentes y la rama WRF fija. Se evalúan las mismas 216 horas pareadas.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --history-days 60 --mos-stratified \
    --mos-kernel-spatial-taper --mos-daily-lag \
    --block-start "$inicio" --output-dir outputs/v5-mos-gfs-val7-history60-daily-lag || break
done
```

La mezcla dio `0.48222 / 0.48946` frente a `0.48148 / 0.48977`. RMSE agregado `RH/T/U/V`: `9.56427 / 0.86491 / 1.58518 / 1.39768 → 9.55016 / 0.86502 / 1.58543 / 1.39693`. No se incorpora a E107.

### E116 · Regularización por escala espacial en el kernel de viento

El kernel GFS reciente aplica a los residuos de `U,V` la misma DCT-II ortonormal y el mismo umbral de 12 celdas que E82. Para cada variable y banda se elige la regularización con los subcortes internos previstos, minimizando el error cuadrático de sus coeficientes. Después de predecir, se aplica la transformada inversa y se suma el anclaje original. El kernel de `RH,T`, las entradas GFS, la regresión local y el MOS WRF de E107 se mantienen. Se compara la rama GFS aislada y la media en las 216 horas del piloto.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --history-days 60 --mos-stratified \
    --mos-kernel-spatial-taper --mos-kernel-wind-scales \
    --block-start "$inicio" --output-dir outputs/v5-mos-gfs-val7-history60-wind-scales || break
done
```

La mezcla dio `0.48171 / 0.48997` frente a `0.48148 / 0.48977`. RMSE agregado `RH/T/U/V`: `9.56427 / 0.86491 / 1.58518 / 1.39768 → 9.56427 / 0.86491 / 1.58378 / 1.39699`. Se conserva E107.

### E117 · Historial GFS de 45 días

Se prueba un tramo más reciente para la rama anclada a GFS. Se mantienen cinco cortes de siete días, peso espacial de 1° en el kernel y ponderación por altitud y hora. Cambia el tramo disponible para las fechas de los cortes internos; no se altera la regla con la que se eligen. La rama WRF de historial completo queda fija. Se comparan ambas mezclas y las ramas GFS aisladas sobre los mismos dos bloques de E107.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --history-days 45 --mos-stratified --mos-kernel-spatial-taper \
    --block-start "$inicio" --output-dir outputs/v5-mos-gfs-val7-history45-kernel-spatial || break
done
```

La mezcla dio `0.48191 / 0.48929` frente a `0.48148 / 0.48977`. RMSE agregado `RH/T/U/V`: `9.56427 / 0.86491 / 1.58518 / 1.39768 → 9.63868 / 0.86027 / 1.58858 / 1.39458`. Los cuatro errores de GFS aislado aumentaron a `9.74009 / 0.88918 / 1.61543 / 1.41645`, frente a `9.51274 / 0.88352 / 1.59811 / 1.41210`.

### E118 · Validaciones internas de cinco días para el MOS WRF

Se conserva todo el historial disponible del MOS WRF, su anclaje a la climatología, el peso espacial de 1° y la mezcla global kernel/local. Se reduce la duración de las cinco validaciones internas de siete a cinco días, sin modificar las fechas externas. Eso cambia las filas disponibles para los ajustes y para estimar sus pesos. El MOS GFS de 60 días de E107 se reutiliza y la media externa sigue en 50/50.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-val-days 5 --mos-kernel-spatial-taper \
    --block-start "$inicio" --output-dir outputs/v5-mos-wrf-val5-kernel-spatial || break
done
```

La mezcla dio `0.48287 / 0.48982` frente a `0.48148 / 0.48977`. RMSE agregado `RH/T/U/V`: `9.56427 / 0.86491 / 1.58518 / 1.39768 → 9.54970 / 0.86340 / 1.58454 / 1.39502`. El WRF aislado ganó en mayo y retrocedió al inicio de junio. La extensión ejecuta solo `2024042100`, `2024050500` y `2024061600`; se compara con la media E107 (**0.48528** en 518 horas) y su ensamble corregido (**0.48870** en 439 horas), con el arranque de análogos reconstruido y Direct y Wind fijos.

En las 518 horas, el WRF aislado pasó de **0.47717 a 0.47804** y la media bajó el RMSE `RH/T/U/V` de `8.87905 / 0.86100 / 1.60064 / 1.44894` a `8.86404 / 0.85964 / 1.59945 / 1.44680`. El ensamble corregido dio `0.47901 / 0.50062 / 0.50114 / 0.47862` frente a `0.47840 / 0.49981 / 0.50094 / 0.47839`. Los RMSE agregados pasaron de `9.0242 / 0.8474 / 1.5817 / 1.4369` a `9.0048 / 0.8469 / 1.5810 / 1.4357`. El bloque inicial perdió **0.00007** en la media. Se reproduce con `train.mos_residual`, `--mos-dir outputs/v5-mos-wrf5-gfs7-both-kernel-spatial` y los mismos componentes y pesos que E107.

### E119 · Validaciones internas de cinco días para el MOS GFS

Se acortan de siete a cinco días las validaciones internas del MOS GFS de E118, manteniendo su historial de 60 días, los pesos espaciales y la regla de estratificación. Se reutiliza el WRF de E118 en el promedio fijo 50/50. Se mide el efecto del cambio aislado y en la mezcla en las 216 horas del piloto habitual.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 5 --history-days 60 --mos-stratified --mos-kernel-spatial-taper \
    --block-start "$inicio" --output-dir outputs/v5-mos-gfs-val5-history60-kernel-spatial || break
done
```

La mezcla dio `0.48309 / 0.49033` frente a `0.48287 / 0.48982`. RMSE agregado `RH/T/U/V`: `9.54970 / 0.86340 / 1.58454 / 1.39502 → 9.55675 / 0.86131 / 1.58392 / 1.39397`. No se amplía E119.

### E120 · Respuesta cuadrática a anomalías actuales

La regresión local de la rama GFS de E118 recibe cuatro términos adicionales: el cuadrado de cada anomalía estandarizada e interpolada a la malla WRF de `RH,T,U,V` en la hora objetivo. El término lineal conserva el signo, y el término cuadrático permite que anomalías de gran magnitud tengan una respuesta distinta. Las cuatro columnas se escalan con las filas de ajuste como el resto de entradas locales. El kernel, el WRF de E118 y la media externa 50/50 se mantienen. El MOS GFS sigue con cortes de siete días y 60 días de historial.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --history-days 60 --mos-stratified \
    --mos-kernel-spatial-taper --mos-local-quadratic \
    --block-start "$inicio" --output-dir outputs/v5-mos-gfs-val7-history60-local-quadratic || break
done
```

La mezcla dio `0.48352 / 0.49071` frente a `0.48287 / 0.48982`. RMSE agregado `RH/T/U/V`: `9.54970 / 0.86340 / 1.58454 / 1.39502 → 9.52904 / 0.85786 / 1.58323 / 1.39684`. El GFS aislado perdió en mayo y ganó en junio; su RMSE de `V` pasó de `1.41210` a `1.41902 m/s`. Se repite solo en `2024042100`, `2024050500` y `2024061600`. Se compararán las cinco medias alineadas (518 horas, E118 **0.48596**) y el ensamble corregido con arranque de abril y redes fijas (439 horas, E118 **0.48916**).

En 518 horas, el GFS aislado pasó de **0.47853 a 0.47912**. La media sin corregir cambió el RMSE `RH/T/U/V` de `8.86404 / 0.85964 / 1.59945 / 1.44680` a `8.84719 / 0.85684 / 1.59832 / 1.44711`. El ensamble corregido dio `0.47940 / 0.50100 / 0.50176 / 0.47894` frente a `0.47901 / 0.50062 / 0.50114 / 0.47862`. RMSE agregado `9.0048 / 0.8469 / 1.5810 / 1.4357 → 8.9877 / 0.8449 / 1.5805 / 1.4359`. El error de `V` aumentó sobre todo en el bloque del 19 de mayo. Se reproduce con `train.mos_residual --mos-dir outputs/v5-mos-wrf5-gfs7-local-quadratic` y las mismas opciones de E118.

### E121 · Términos cuadráticos locales en el MOS WRF

La rama WRF suma los mismos cuatro cuadrados de anomalías actuales que E120, conservando todo el historial, cinco validaciones de cinco días, kernel con peso espacial de 1° y pesos internos globales. Se reutiliza el GFS reciente de E120 sin cambiar el promedio 50/50. Se miden la rama WRF y la media en 216 timestamps comunes.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-val-days 5 --mos-kernel-spatial-taper --mos-local-quadratic \
    --block-start "$inicio" --output-dir outputs/v5-mos-wrf-val5-local-quadratic || break
done
```

La media dio `0.48332 / 0.49106` frente a `0.48352 / 0.49071`. RMSE agregado `RH/T/U/V`: `9.52904 / 0.85786 / 1.58323 / 1.39684 → 9.50018 / 0.85712 / 1.58241 / 1.39986`.

### E122 · Ajuste local de humedad en presión de vapor

Se transforma la humedad del WRF de ajuste y la del anclaje GFS corregido a presión de vapor (`RH / 100 × e_s(T)`, en hPa) usando la función de saturación del `v5`. Se ajusta en ese espacio solo la salida local de humedad de la rama GFS. La predicción se convierte a `RH` con la temperatura **predicha por la misma rama local**, antes de estimar los pesos y combinar kernel/local. A diferencia de E46, no se aplica un sesgo a una predicción ya ajustada en `RH`: cambia el objetivo de la regresión. Se mantienen los términos cuadráticos de E120, el kernel, el MOS WRF y los dos bloques de evaluación.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --history-days 60 --mos-stratified \
    --mos-kernel-spatial-taper --mos-local-quadratic --mos-local-vapor-pressure \
    --block-start "$inicio" --output-dir outputs/v5-mos-gfs-val7-history60-local-vapor || break
done
```

La media dio `0.48318 / 0.49097` frente a `0.48352 / 0.49071`. El RMSE agregado `RH` pasó de `9.52904 a 9.53370 pp`; `T/U/V` permanecieron exactamente iguales (`0.85786 / 1.58323 / 1.39684`).

### E123 · Gradientes de las cuatro variables en DirectConvNeXt

Se activa el término de gradientes espaciales que ya implementa `SkillScoreLoss` con peso 0.10. Penaliza errores en diferencias de celdas contiguas en ambos ejes para `RH,T,U,V`, normalizados por los denominadores oficiales. Es un cambio en Direct, distinto del ajuste de viento de E74. Se conservan la pérdida principal, el término de rapidez, los dos cortes nativos, el historial completo y la regla de elección de época. En el ensamble se mantienen los mismos MOS, corrección, redes y pesos de E120 salvo por reemplazar sus predicciones de Direct. En 216 horas, las referencias de Direct aislado, MOS sin corregir más Direct y ensamble completo son **0.44754**, **0.49352** y **0.50123**. RMSE corregido de referencia `RH/T/U/V`: `9.3626 / 0.8290 / 1.5428 / 1.3533`.

```bash
for inicio in 2024051900 2024060200; do
  PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i python3 -m train.evaluate_v5 --data-dir data \
    --family direct --inner-folds 2 --direct-gradient-loss --block-start "$inicio" \
    --output-dir outputs/v5-direct-2fold-gradient-loss || break
done
```

El ensamble corregido dio `0.50103 / 0.50187` frente a `0.50100 / 0.50176`; RMSE agregado `RH/T/U/V`: `9.3626 / 0.8290 / 1.5428 / 1.3533 → 9.3634 / 0.8296 / 1.5420 / 1.3526`. La mezcla sin corregir pasó de **0.49352 a 0.49376**. En Direct aislado, los cuatro RMSE de diferencias espaciales bajaron en ambos bloques. Los dos checkpoints por bloque pasaron la verificación de integridad.

### E124 · Estabilidad del avance acumulado de E120

Se aplica el remuestreo de E97 a los errores cuadrados de los ensambles corregidos E62, E107 y E120: 10 000 réplicas pareadas, semilla `42`, tramos consecutivos de tres días calendario dentro de cada bloque y peso de bloque fijo por cantidad de horas. Se recalculan el *skill* y los RMSE agregados en cada réplica. Los contrastes son E120−E107 y E120−E62. Se conservan las 439 horas originales y las predicciones fijas; no se consulta la reserva ni se vuelve a entrenar.

Se reprodujeron los *skills* agregados de E62 (`0.48400447`), E107 (`0.48870255`) y E120 (`0.48959287`). E120 obtuvo mayor *skill* en las 10 000 réplicas de ambos contrastes. Los intervalos son descriptivos, condicionados a estos bloques y a modelos seleccionados con datos de desarrollo.

| Cambio de RMSE | `RH` | `T` | `U` | `V` |
|---|---:|---:|---:|---:|
| E120−E107 | [−0.05318, −0.02322] | [−0.00458, −0.00137] | [−0.00167, −0.00051] | [−0.00205, +0.00082] |
| E120−E62 | [−0.30898, −0.14811] | [−0.01772, −0.01072] | [−0.01103, −0.00452] | [−0.01056, −0.00480] |

### E125 · Kernels GFS con dos centros de latitud

La rama GFS de E120 reemplaza su único kernel centrado en el dominio WRF por dos ajustes. Ambos usan el peso espacial de 1° y el piso 0.25: un centro usa el percentil 25 de la latitud WRF y el otro el percentil 75, con la misma longitud central. Las predicciones del kernel se interpolan linealmente entre centros y usan el más cercano fuera de ese tramo. Se conserva la regresión local cuadrática y se reestiman los pesos kernel/local con las predicciones de validación interna. La rama WRF, el 50/50 y los 216 timestamps del piloto quedan fijos.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --history-days 60 --mos-stratified \
    --mos-kernel-latitude-taper --mos-local-quadratic \
    --block-start "$inicio" --output-dir outputs/v5-mos-gfs-val7-history60-latitude-taper || break
done
```

La media dio `0.48326 / 0.49130` frente a `0.48352 / 0.49071`. RMSE agregado `RH/T/U/V`: `9.52904 / 0.85786 / 1.58323 / 1.39684 → 9.55135 / 0.85672 / 1.58247 / 1.39539`.

### E126 · DirectConvNeXt más ancho

Se cambia solo su ancho base de 64 a 80 canales. Se conservan arquitectura, cortes, historial, pérdida original, anclaje WRF y regla de elección de época. Las mismas 216 horas se puntúan con Direct aislado (**0.44754**), el MOS sin corregir de E120 más Direct (**0.49352**) y el ensamble completo de E120 (**0.50123**). Se mantienen todos los demás componentes, incluido el historial de análogos desde abril.

```bash
for inicio in 2024051900 2024060200; do
  PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i python3 -m train.evaluate_v5 --data-dir data \
    --family direct --inner-folds 2 --direct-wide --block-start "$inicio" \
    --output-dir outputs/v5-direct-2fold-width80 || break
done
```

El ensamble corregido dio `0.50218 / 0.50190` frente a `0.50100 / 0.50176`. RMSE agregado `RH/T/U/V`: `9.3626 / 0.8290 / 1.5428 / 1.3533 → 9.2826 / 0.8279 / 1.5427 / 1.3555`. Direct aislado pasó de `10.9740 / 0.9781 / 1.6551 / 1.4308` a `10.5040 / 0.9722 / 1.6466 / 1.4441` y la mezcla sin corregir de **0.49352 a 0.49403**. El modelo pasa de 2.61 a 3.64 millones de parámetros; ambos archivos ZIP contienen los dos checkpoints íntegros. La extensión ajusta solo `2024042100`, `2024050500` y `2024061600`. Se compararán Direct y la mezcla sin corregir en las 518 horas, y el ensamble corregido en las 439 horas posteriores al arranque (control E120 **0.48959**), con el mismo MOS, corrección y Wind.

En 518 horas, la mezcla sin corregir pasó de **0.49158 a 0.49249** (4/5), con RMSE `RH/T/U/V` de `8.81154 / 0.84838 / 1.58166 / 1.42941 → 8.77688 / 0.84771 / 1.57738 / 1.42871`. El ensamble corregido dio `0.47900 / 0.50218 / 0.50190 / 0.48072` frente a `0.47940 / 0.50100 / 0.50176 / 0.47894`; RMSE agregado `8.9877 / 0.8449 / 1.5805 / 1.4359 → 8.9541 / 0.8436 / 1.5782 / 1.4358`. Se verificaron dos checkpoints íntegros en los cinco bloques. Para reproducir el resultado corregido se usa el comando de E120 con `--direct-dir outputs/v5-direct-2fold-width80`.

### E127 · Recencia de los análogos de E120

En cada bloque posterior al arranque se suma `ln(2) × edad_en_días / 28` a la distancia usada para elegir los 24 análogos y ponderar sus residuos. La edad se mide desde la hora más reciente del historial previo; restar la fecha objetivo agrega la misma constante a todos los candidatos y no altera la selección ni los pesos relativos. A igualdad de distancia original, un análogo de 28 días más de edad recibe la mitad del peso relativo. Se conservan los datos originales de cada análogo, las predicciones E120, la fuerza 0.5 y las redes. Se evalúan las 439 horas de desarrollo con arranque en abril.

El ensamble dio `0.47970 / 0.50067 / 0.50156 / 0.47692` frente a `0.47940 / 0.50100 / 0.50176 / 0.47894`. RMSE agregado `RH/T/U/V`: `8.98768 / 0.84486 / 1.58055 / 1.43594 → 8.95612 / 0.84651 / 1.58476 / 1.43871`. No se incorpora la penalización al evaluador.

### E128 · Error de los ensambles corregidos por altitud

Se reconstruyen E62 y E120 cronológicamente desde el bloque de arranque y se congelan sus predicciones. Se usa el DEM oficial para dividir las celdas en `< 2500`, `2500–3999` y `≥ 4000 m`. Se calcula el RMSE en cada banda y, como diagnóstico, el *skill* con los denominadores oficiales globales. El agregado de desarrollo se recompone a partir de los errores cuadrados y el número de celdas por banda. No se usa el DEM como una etiqueta nueva ni se reutilizan los errores del bloque objetivo para ajustar predicciones.

| Altitud | Celdas | *Skill* E62 → E120 | RMSE E62 `RH/T/U/V` | RMSE E120 `RH/T/U/V` |
|---|---:|---:|---|---|
| < 2500 m | 441 | 0.45170 → 0.45900 | 8.41860 / 1.04962 / 1.61095 / 1.56853 | 8.10271 / 1.02605 / 1.60471 / 1.56226 |
| [2500, 4000) m | 1006 | 0.48206 → 0.48607 | 8.94684 / 0.83356 / 1.64367 / 1.46439 | 8.78295 / 0.82437 / 1.63796 / 1.45816 |
| ≥ 4000 m | 1003 | 0.50284 → 0.50923 | 9.78500 / 0.78721 / 1.52075 / 1.36456 | 9.54344 / 0.77399 / 1.50963 / 1.35311 |

El agregado ponderado por celdas reproduce **0.48400447 → 0.48959287**. En E120, `T,V` tienen mayor RMSE en la banda baja, `U` en la intermedia y `RH` en la alta. Para dimensionar el margen, se anula en el cómputo el error de una banda por vez, manteniendo los demás errores: **0.54476 / 0.61019 / 0.59813** al anular respectivamente la banda baja, media o alta. Son límites hipotéticos con etiquetas ya observadas, no puntajes de candidatos.

### E129 · Promedio de los dos anchos de DirectConvNeXt

En cada bloque se alinean por timestamp las predicciones existentes de Direct con 64 y 80 canales y se promedian 50/50. Se conservan todas las predicciones MOS, análogos y Wind de E126, y el promedio de Direct recibe el mismo peso del 25 %. Se comparan Direct solo y la mezcla cruda en 518 horas, y el ensamble corregido en 439. No se reentrena ni se estiman ponderaciones con etiquetas de evaluación.

El Direct promedio baja los cuatro RMSE de `9.68270 / 0.92556 / 1.62561 / 1.46084` a `9.66539 / 0.92072 / 1.62312 / 1.44941`. La mezcla sin corregir baja de **0.49249 a 0.49232**. El ensamble corregido dio `0.47937 / 0.50185 / 0.50211 / 0.48005` frente a `0.47900 / 0.50218 / 0.50190 / 0.48072`; RMSE agregado `8.9541 / 0.8436 / 1.5782 / 1.4358 → 8.9633 / 0.8437 / 1.5789 / 1.4355`. Los promedios alineados quedan en `outputs/v5-direct-2fold-width64-80-mean`.

### E130 · Especialista de viento más ancho

Se cambia solo el ancho base del especialista de 64 a 80 canales, con la misma climatología de viento, pérdida, dilataciones, historial y dos cortes. Se mide el *skill* de viento aislado y el ensamble E126 con Direct de 80 canales y el nuevo especialista al 25 % fijo en `U,V`. El control corregido agrega RMSE `RH/T/U/V` de `9.2826 / 0.8279 / 1.5427 / 1.3555`, con las 216 horas habituales y la corrección desde abril.

```bash
for inicio in 2024051900 2024060200; do
  PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i python3 -m train.evaluate_v5 --data-dir data \
    --family wind --inner-folds 2 --wind-wide --block-start "$inicio" \
    --output-dir outputs/v5-wind-2fold-width80 || break
done
```

El especialista aislado pasó de `1.61374 / 1.42796` a `1.65202 / 1.45741` de RMSE `U/V`. El ensamble corregido dio `0.50261 / 0.49843` frente a `0.50218 / 0.50190`. RMSE agregado `RH/T/U/V`: `9.2826 / 0.8279 / 1.5427 / 1.3555 → 9.2826 / 0.8279 / 1.5520 / 1.3618`. Los ZIP de ambos bloques contienen dos checkpoints íntegros.

### E131 · Brecha de error respecto a 0.60

Se reproduce E126 y se divide cada RMSE agregado por su denominador oficial. Bajo la hipótesis de mantener fijas las demás variables, se calcula qué reducción relativa del grupo `RH,T` o `U,V` sería necesaria para alcanzar 0.60. También se calcula qué ocurriría si el error de una sola variable se anulara. Son escenarios aritméticos sobre errores observados; no son modelos ni estimaciones de desempeño para otros períodos.

Se reprodujo el *skill* **0.49030926** y el RMSE `RH/T/U/V` de `8.95406 / 0.84365 / 1.57822 / 1.43578`. Los RMSE normalizados son `0.35308 / 0.40851 / 0.58942 / 0.68776`. Con el viento fijo, reducir ambos errores termodinámicos en igual proporción exigiría **57.61 %**. Anular el error de una sola variable llevaría el *skill* a `0.57858 / 0.59244 / 0.63766 / 0.66225`, respectivamente. Estos escenarios ilustran la escala de la brecha: los avances de milésimas en desarrollo no la cierran.

### E132 · Pérdida auxiliar sobre el viento promedio

Se añade al especialista nativo de 64 canales el RMSE normalizado de los residuos de `U,V` promediados por mosaico no solapado de 7×7 celdas WRF, con peso 0.15. La malla de 70×35 se cubre completa. Se mantienen la pérdida por celda, la pérdida de rapidez y la selección de época con el *skill* de viento original. Se comparan el especialista solo y su aporte al 25 % en E126 sobre las mismas 216 horas. El diagnóstico adicional se calcula sobre esos mismos mosaicos.

```bash
for inicio in 2024051900 2024060200; do
  PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i python3 -m train.evaluate_v5 --data-dir data \
    --family wind --inner-folds 2 --wind-coarse-loss --block-start "$inicio" \
    --output-dir outputs/v5-wind-2fold-coarse-loss || break
done
```

El ensamble dio `0.50254 / 0.49982` frente a `0.50218 / 0.50190`; RMSE agregado `RH/T/U/V`: `9.2826 / 0.8279 / 1.5427 / 1.3555 → 9.2826 / 0.8279 / 1.5475 / 1.3595`. El RMSE `U/V` en mosaicos del especialista pasó de `0.95682 / 0.88535` a `0.95807 / 0.88916`. Los checkpoints de ambos bloques se verificaron.

### E133 · Modos de entrada específicos para el viento MOS

En la rama MOS GFS de E126, se ajusta un segundo kernel con solo las anomalías de `U,V`, sus retrasos nativos y sus medias de 24, 72 y 168 horas, usando los mismos cortes, anclaje y peso espacial de 1°. Solo se usan sus salidas `U,V`; `RH,T` conservan los modos completos originales. La regresión local cuadrática queda igual y los pesos kernel/local se estiman con el protocolo previo. Se comparan la rama GFS y la media con WRF sin corregir sobre las 216 horas usuales.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --history-days 60 --mos-stratified \
    --mos-kernel-spatial-taper --mos-local-quadratic --mos-kernel-wind-inputs \
    --block-start "$inicio" --output-dir outputs/v5-mos-gfs-val7-history60-wind-inputs || break
done
```

La media dio `0.48482 / 0.49122` frente a `0.48352 / 0.49071`. RMSE agregado `RH/T/U/V`: `9.52904 / 0.85786 / 1.58323 / 1.39684 → 9.52904 / 0.85786 / 1.57908 / 1.39265`. Las predicciones de `RH,T` coincidieron exactamente antes de la corrección. Se ajustan solo `2024042100`, `2024050500` y `2024061600`, se reconstruyen los análogos desde abril y se conservan Direct de 80 canales y Wind nativo de E126. Los controles agregados son **0.48653** en 518 horas para la media MOS y **0.49031** en 439 horas para el ensamble corregido.

En 518 horas, el MOS GFS aislado pasó de **0.47912 a 0.47936**. La media bajó `U/V` de `1.59832 / 1.44711` a `1.59615 / 1.44400`; `RH/T` no se movieron (`8.84719 / 0.85684`). El bloque del 5 de mayo retrocedió en la media, pero el ensamble corregido quedó prácticamente empatado en ese bloque. Los *skills* corregidos por bloque fueron `0.47902 / 0.50277 / 0.50206 / 0.48120` frente a `0.47900 / 0.50218 / 0.50190 / 0.48072`. RMSE agregado `RH/T/U/V`: `8.9541 / 0.8436 / 1.5782 / 1.4358 → 8.9541 / 0.8436 / 1.5769 / 1.4343`. Para reproducir la corrección se usa el comando de E126 con `--mos-dir outputs/v5-mos-wrf5-gfs7-wind-inputs`.

### E134 · Kernel específico de viento en el MOS WRF

Se prueba el mismo kernel de viento de E133 en la rama MOS WRF, que conserva todo el historial, las cinco validaciones de cinco días, la regresión local y la ponderación global. El MOS GFS de E133 se reutiliza sin cambios. Se evalúan la rama aislada y la media con GFS en los mismos 216 timestamps.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-val-days 5 --mos-kernel-spatial-taper --mos-kernel-wind-inputs \
    --block-start "$inicio" --output-dir outputs/v5-mos-wrf-val5-wind-inputs || break
done
```

La media dio `0.48665 / 0.49122` frente a `0.48482 / 0.49122`. RMSE agregado `RH/T/U/V`: `9.52904 / 0.85786 / 1.57908 / 1.39265 → 9.52904 / 0.85786 / 1.57275 / 1.39021`; el `U` de junio empeoró en `0.00173 m/s`. En WRF aislado, `U/V` bajaron de `1.61384 / 1.41103` a `1.59046 / 1.39780`. Se repiten solo `2024042100`, `2024050500` y `2024061600`; se mantienen Direct80, Wind nativo y la corrección de E133, y se reconstruye su historial desde abril. Los controles son **0.48711** en 518 horas y **0.49061** en 439 horas.

El WRF aislado pasó de **0.47804 a 0.47973** en 518 horas. RMSE `RH/T/U/V` de la media: `8.84719 / 0.85684 / 1.59615 / 1.44400 → 8.84719 / 0.85684 / 1.59576 / 1.44343`. El ensamble corregido dio `0.47812 / 0.50345 / 0.50247 / 0.48193` frente a `0.47902 / 0.50277 / 0.50206 / 0.48120`; RMSE agregado `8.9541 / 0.8436 / 1.5769 / 1.4343 → 8.9541 / 0.8436 / 1.5759 / 1.4332`. El comando de E133 con `--mos-dir outputs/v5-mos-wrf5-gfs7-both-wind-inputs` reproduce la comparación.

### E135 · Escala espacial de la mejora del kernel de viento

Con los ensambles corregidos E126 y E133 se reutiliza la descomposición DCT-II de E82, con el umbral de 12 celdas. Se calculan los errores cuadrados de `U,V` en cada banda y se dividen por la cantidad total de celdas, de modo que las contribuciones de ambas bandas suman el MSE por variable. Se comprueba esa igualdad y se reproduce el *skill* de los controles. No se modifican predicciones ni se reentrena.

Se reprodujeron los *skills* de E126 (`0.490309255`) y E133 (`0.490612721`). Los RMSE `RH,T` fueron `8.954056 / 0.843647` en ambos; `U,V` pasaron de `1.578217 / 1.435776` a `1.576905 / 1.434265`.

| Banda (celdas) | Contribución al MSE `U`: E126 → E133 | Contribución al MSE `V`: E126 → E133 |
|---|---:|---:|
| Longitudes de onda ≥ 12 | 1.2525685 → 1.2501315 | 1.0877468 → 1.0847060 |
| Longitudes de onda < 12 | 1.2382003 → 1.2364983 | 0.9737054 → 0.9724088 |

La reducción se reparte entre bandas en el agregado, con algunas regresiones pequeñas por bloque. Esto describe las fechas de desarrollo y no mide transferencia a julio.

### E136 · Entradas físicas en el kernel específico de viento

El kernel de viento de la rama GFS de 60 días incorpora tres canales disponibles en el `v5`: rapidez a la hora objetivo, divergencia horizontal y vorticidad. Se mantienen sus anomalías, retrasos y medias, la regresión local cuadrática y el kernel completo para `RH,T`. Se reutiliza el MOS WRF de E134 y el promedio 50/50. Se mide el MOS GFS aislado y la media para las mismas 216 horas del piloto.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --history-days 60 --mos-stratified \
    --mos-kernel-spatial-taper --mos-local-quadratic --mos-kernel-wind-inputs --mos-kernel-wind-physical \
    --block-start "$inicio" --output-dir outputs/v5-mos-gfs-val7-history60-wind-physical || break
done
```

La media dio `0.48704 / 0.49157` frente a `0.48665 / 0.49122`. RMSE agregado `RH/T/U/V`: `9.52904 / 0.85786 / 1.57275 / 1.39021 → 9.52904 / 0.85786 / 1.57156 / 1.38806`. Se ajustan solo `2024042100`, `2024050500` y `2024061600`. Los controles de E134 son **0.48721** para la media sin corregir en 518 horas y **0.49083** para el ensamble en 439 horas; se reconstruyen los análogos desde abril y se mantienen Direct80 y Wind nativo.

En 518 horas, el MOS GFS aislado pasó de **0.47936 a 0.48022**, y el RMSE `RH/T/U/V` de la media pasó de `8.84719 / 0.85684 / 1.59576 / 1.44343` a `8.84719 / 0.85684 / 1.59403 / 1.44192`. El ensamble corregido dio `0.47841 / 0.50358 / 0.50266 / 0.48203` frente a `0.47812 / 0.50345 / 0.50247 / 0.48193`. RMSE agregado: `8.9541 / 0.8436 / 1.5759 / 1.4332 → 8.9541 / 0.8436 / 1.5750 / 1.4324`. Se reproduce la corrección con el comando de E126 y `--mos-dir outputs/v5-mos-wrf5-gfs7-wind-physical`.

### E137 · Entradas físicas en el kernel de viento del MOS WRF

Se añade rapidez, divergencia y vorticidad al kernel específico de viento de la rama WRF de E136, con todo el historial, cinco cortes de cinco días y el taper de 1°. La rama GFS de E136, el kernel de `RH,T`, la regresión local y el protocolo de selección permanecen fijos. Se evalúan ambas medias al 50/50 y las ramas WRF aisladas en las 216 horas de `2024051900` y `2024060200`; las etiquetas de cada bloque quedan fuera de su ajuste y selección. RMSE `RH/T/U/V` de los controles: `10.01039 / 0.89418 / 1.59046 / 1.39780` en WRF, y `9.52904 / 0.85786 / 1.57156 / 1.38806` en la media. Si la media mejora en el agregado y no retrocede en ninguno de los dos bloques, se amplía a las tres fechas restantes.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir ../data --family mos --inner-folds 5 \
    --mos-val-days 5 --mos-kernel-spatial-taper --mos-kernel-wind-inputs --mos-kernel-wind-physical \
    --block-start "$inicio" --output-dir outputs/v5-mos-wrf-val5-wind-physical || break
done
```

La media dio `0.48774 / 0.49199` frente a `0.48704 / 0.49157`. RMSE agregado `RH/T/U/V`: `9.52904 / 0.85786 / 1.57156 / 1.38806 → 9.52904 / 0.85786 / 1.57003 / 1.38462`. En WRF aislado, `U/V` bajaron a `1.58744 / 1.39213` y las predicciones de `RH,T` fueron idénticas al control. Se cumple el criterio de ampliación. Se entrenan solo `2024042100`, `2024050500` y `2024061600`, con el mismo comando y reemplazando las fechas del bucle. Se comparará con E136 (`0.48755` en 518 horas sin corrección; `0.49101` en 439 horas corregidas), manteniendo fijos GFS, Direct80 y Wind nativo y reconstruyendo la corrección desde abril.

En 518 horas, WRF aislado pasó de **0.47973 a 0.48060** y la media de **0.48755 a 0.48805**. RMSE `RH/T/U/V` de la media: `8.84719 / 0.85684 / 1.59403 / 1.44192 → 8.84719 / 0.85684 / 1.59223 / 1.43922`. Con la corrección, los cuatro bloques dieron `0.47871 / 0.50387 / 0.50285 / 0.48217` frente a `0.47841 / 0.50358 / 0.50266 / 0.48203`. RMSE agregado: `8.95406 / 0.84365 / 1.57499 / 1.43245 → 8.95406 / 0.84365 / 1.57414 / 1.43119`. Se reproduce la corrección con el comando de E126 y `--mos-dir outputs/v5-mos-wrf5-gfs7-both-wind-physical`.

### E138 · Estabilidad pareada de la mejora del kernel de viento

Se retoman las predicciones corregidas y los cortes de E124: 10 000 réplicas pareadas con semilla `42`, tramos de tres días calendario consecutivos sin solapamiento desde el inicio de cada bloque y peso de cada bloque fijo por su cantidad original de horas. Se recalculan el *skill* y los RMSE de las cuatro variables a partir del error cuadrático remuestreado. Los contrastes fijados son E136−E134 (incorporar las tres entradas físicas al MOS GFS) y E136−E126 (cambio acumulado de ambos kernels). No se reentrena ni se consulta la reserva de marzo.

Se reprodujeron `0.490309255` (E126), `0.490829342` (E134) y `0.491009028` (E136). El cambio de *skill* fue positivo en el **100 %** de las réplicas frente a E134 y en el **99.52 %** frente a E126.

| Contraste: cambio de RMSE (percentiles 2.5 y 97.5) | `RH` | `T` | `U` | `V` |
|---|---:|---:|---:|---:|
| E136−E134 | 0 | 0 | [−0.00113, −0.00069] | [−0.00111, −0.00053] |
| E136−E126 | 0 | 0 | [−0.00561, −0.00044] | [−0.00592, −0.00069] |

Los intervalos describen la variación dentro de los bloques ya usados para desarrollar y seleccionar modelos; no estiman el desempeño en un período independiente.

### E139 · Recencia en el kernel de viento del MOS WRF

Se cambia únicamente el ajuste del kernel específico de viento de la rama WRF de E137. Cada muestra tiene peso `max(0.25, 2^(−edad_días/45))`, calculado desde la fecha más reciente del conjunto de ajuste de su corte. En la validación de regularización y en el ajuste final, se añade `λ/peso` a la diagonal del kernel en vez de `λ`. Las entradas físicas, el anclaje, los modos PCA, el MOS local, el ajuste de `RH,T` y el MOS GFS quedan fijos. El piloto reproduce los dos bloques, 216 horas, y exige que la media mejore agregada sin retroceder en ningún bloque antes de ampliar.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir ../data --family mos --inner-folds 5 \
    --mos-val-days 5 --mos-kernel-spatial-taper --mos-kernel-wind-inputs --mos-kernel-wind-physical \
    --mos-kernel-wind-recency --block-start "$inicio" --output-dir outputs/v5-mos-wrf-val5-wind-recency || break
done
```

El *skill* de la media por bloque pasó de `0.487742 / 0.491987` a `0.487848 / 0.492200`. RMSE agregado `RH/T/U/V`: `9.52904 / 0.85786 / 1.57003 / 1.38462 → 9.52904 / 0.85786 / 1.56985 / 1.38342`. Los campos `RH,T` son idénticos. En WRF aislado, `U/V` pasaron de `1.58744 / 1.39213` a `1.58553 / 1.38800`. Se entrenan solo `2024042100`, `2024050500` y `2024061600`, reutilizando GFS, Direct80 y Wind de E137. Se reconstruye la corrección desde abril y se compara contra **0.48805** en 518 horas y **0.49124** en 439 horas.

En 518 horas, WRF aislado pasó de **0.48060 a 0.48148**. RMSE `RH/T/U/V` de la media: `8.84719 / 0.85684 / 1.59223 / 1.43922 → 8.84719 / 0.85684 / 1.59160 / 1.43712`. Los cuatro *skills* corregidos cambiaron de `0.478713 / 0.503872 / 0.502854 / 0.482173` a `0.478797 / 0.503858 / 0.503045 / 0.482429`. RMSE agregado: `8.95406 / 0.84365 / 1.57414 / 1.43119 → 8.95406 / 0.84365 / 1.57388 / 1.43028`. Se reproduce con el comando de E126 y `--mos-dir outputs/v5-mos-wrf5-gfs7-wrf-wind-recency`.

### E140 · Recencia en el kernel de viento del MOS GFS

Se aplica al kernel específico GFS el mismo peso de E139, sin cambiar los 60 días de historial, los cinco cortes de siete días, la estratificación ni los términos locales. Se mantiene la rama WRF de E139. El criterio de ampliación sigue siendo una mejora agregada en la media al 50/50 sin retroceder en ninguno de los dos bloques. RMSE `RH/T/U/V` de los controles: `9.49729 / 0.87694 / 1.59170 / 1.40864` (GFS aislado) y `9.52904 / 0.85786 / 1.56985 / 1.38342` (media E139).

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir ../data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --history-days 60 --mos-stratified \
    --mos-kernel-spatial-taper --mos-local-quadratic --mos-kernel-wind-inputs --mos-kernel-wind-physical \
    --mos-kernel-wind-recency --block-start "$inicio" --output-dir outputs/v5-mos-gfs-val7-history60-wind-recency || break
done
```

Los *skills* de la media pasaron de `0.487848 / 0.492200` a `0.488389 / 0.492159`; en junio aumentó el RMSE `U` de `1.56904` a `1.56952`. RMSE agregado `RH/T/U/V`: `9.52904 / 0.85786 / 1.56985 / 1.38342 → 9.52904 / 0.85786 / 1.56796 / 1.38290`. Los dos campos termodinámicos fueron idénticos. En GFS aislado, `U/V` pasaron a `1.58432 / 1.40662`. Se conserva la recencia solo en WRF.

### E141 · Análogos de viento al corregir el ensamble

Se reutilizan las predicciones completas de E139. La corrección conserva los 24 vecinos, la distancia circular de hora UTC, la normalización usando solo el historial previo y la fuerza `0.5`. Para calcular el sesgo de `U,V` se excluyen de la distancia las columnas `RH,T` de los campos GFS submuestreados; para el sesgo de `RH,T` se conserva la distancia original con los cuatro canales. El historial conserva los residuos originales y empieza en abril. Se comparan las mismas 439 horas, sin reentrenar ni estimar parámetros con sus etiquetas antes de predecirlas.

Los *skills* por bloque dieron `0.478243 / 0.503777 / 0.502835 / 0.482239` frente a `0.478797 / 0.503858 / 0.503045 / 0.482429`. RMSE agregado `RH/T/U/V`: `8.95406 / 0.84365 / 1.57388 / 1.43028 → 8.95406 / 0.84365 / 1.57509 / 1.43158`. Los errores de `RH,T` coincidieron exactamente. Se ejecutó en memoria con `train.mos_residual.evaluate`, reutilizando `analog_bias` una vez con los campos completos y otra con las columnas de viento del predictor y del residuo, cuyos canales están intercalados por celda. Se conserva la corrección de E139.

### E142 · Regularización por escala en el kernel WRF de viento

Se reutiliza la descomposición DCT-II de E116 con el umbral fijo de 12 celdas. Se elige `λ` por componente y escala dentro de los cortes del MOS WRF de E139, con los mismos pesos por recencia. Se reconstruyen `U,V` antes de ponderar kernel y regresión local. El GFS de E139, el ajuste de `RH,T` y el anclaje quedan fijos. Se mide sobre `2024051900` y `2024060200` (216 horas), con etiquetas excluidas antes del ajuste de cada bloque. Se amplía solo si aumenta el *skill* agregado de la media y no retrocede en ninguno de los dos bloques.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir ../data --family mos --inner-folds 5 \
    --mos-val-days 5 --mos-kernel-spatial-taper --mos-kernel-wind-inputs --mos-kernel-wind-physical \
    --mos-kernel-wind-recency --mos-kernel-wind-scales \
    --block-start "$inicio" --output-dir outputs/v5-mos-wrf-val5-wind-recency-scales || break
done
```

La media dio `0.488915 / 0.492377` frente a `0.487848 / 0.492200`. RMSE agregado `RH/T/U/V`: `9.52904 / 0.85786 / 1.56985 / 1.38342 → 9.52904 / 0.85786 / 1.56720 / 1.38045`. En WRF aislado `U/V` bajaron a `1.58111 / 1.38249` y `RH,T` fueron idénticos al control. Se ajustan solo `2024042100`, `2024050500` y `2024061600`. Se mantienen GFS, Direct80 y Wind nativo y se rehace la corrección desde abril; los controles de E139 son **0.48836** en 518 horas y **0.49137** en 439 horas.

En 518 horas, el WRF aislado pasó de **0.48148 a 0.48192**. RMSE `RH/T/U/V` de la media: `8.84719 / 0.85684 / 1.59160 / 1.43712 → 8.84719 / 0.85684 / 1.59055 / 1.43564`. Con la corrección, los cuatro *skills* cambiaron de `0.478797 / 0.503858 / 0.503045 / 0.482429` a `0.478822 / 0.504374 / 0.502979 / 0.482446`. RMSE agregado: `8.95406 / 0.84365 / 1.57388 / 1.43028 → 8.95406 / 0.84365 / 1.57334 / 1.42978`. Se reproduce con el comando de E126 y `--mos-dir outputs/v5-mos-wrf5-gfs7-wrf-wind-recency-scales`.

### E143 · Regularización por escala en el kernel de viento GFS

Se separan las dos bandas del kernel de viento en la rama GFS de 60 días, sin modificar las entradas físicas, la regresión local cuadrática, la estratificación ni los cinco cortes de siete días. Se mantiene desactivada la recencia de E140 en GFS. El WRF permanece fijo en E142; se conservan `RH,T` y se miden las ramas GFS aisladas y el promedio 50/50 sobre las mismas 216 horas. Se amplía solo si mejora la media agregada sin perder en los dos bloques.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir ../data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --history-days 60 --mos-stratified \
    --mos-kernel-spatial-taper --mos-local-quadratic --mos-kernel-wind-inputs --mos-kernel-wind-physical \
    --mos-kernel-wind-scales --block-start "$inicio" --output-dir outputs/v5-mos-gfs-val7-history60-wind-physical-scales || break
done
```

La media dio `0.489162 / 0.492330` frente a `0.488915 / 0.492377`. RMSE agregado `RH/T/U/V`: `9.52904 / 0.85786 / 1.56720 / 1.38045 → 9.52904 / 0.85786 / 1.56607 / 1.38054`. En GFS aislado, `U/V` bajaron de `1.59170 / 1.40864` a `1.58636 / 1.40852`; `RH,T` coincidieron exactamente. No se cumple el criterio previo de ampliación.

### E144 · Atenuación de la corrección fuera de la cobertura de análogos

La distancia de E142 a su vecino número 24 se compara con el percentil 90 de esa misma distancia dentro del historial previo. Para calcular la referencia se excluye el propio registro del historial y se usa sólo GFS, incluida la penalización horaria original. Se reduce a la mitad el sesgo por análogos (`0.5 → 0.25` de fuerza) cuando la distancia es mayor que el umbral, para las cuatro variables. Se mantienen la selección y los pesos de los vecinos, así como las predicciones de todos los miembros. Se evalúan las mismas 439 horas con el arranque original; se registra cuántas horas activa el criterio y el cambio de RMSE por variable.

El criterio se activó en `38/111`, `71/104`, `45/112` y `18/112` horas. El *skill* en las 172 horas afectadas bajó de `0.460840` a `0.458081` y las otras 267 quedaron idénticas. Los cuatro bloques dieron `0.477526 / 0.501378 / 0.502872 / 0.482090` frente a `0.478822 / 0.504374 / 0.502979 / 0.482446`; RMSE agregado `RH/T/U/V`: `8.95406 / 0.84365 / 1.57334 / 1.42978 → 8.96105 / 0.84679 / 1.57627 / 1.43331`. La baja cobertura identifica casos difíciles en estos bloques, pero no demuestra que convenga reducir la corrección. La prueba en memoria conserva el evaluador original.

### E145 · Anclaje de viento GFS en Direct de 80 canales

Se incorpora al anclaje de Direct la mitad de la anomalía GFS de `U,V` respecto de la climatología horaria del corte, como en E70. Se conservan los 80 canales, los dos cortes, la pérdida, las entradas y el criterio de parada de E126. Se reemplazan únicamente los pronósticos Direct en E142, manteniendo su 25 % de peso, el MOS con corrección desde abril y el especialista nativo. Se evalúan las mismas 216 horas del piloto. Controles: Direct aislado **0.45209**, MOS sin corrección más Direct **0.49650**, y ensamble corregido **0.50351** con RMSE `RH/T/U/V` de `9.2826 / 0.8279 / 1.5356 / 1.3476`. Se amplía solo si mejora el ensamble corregido agregado sin perder en ninguno de los dos bloques.

```bash
for inicio in 2024051900 2024060200; do
  PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i python3 -m train.evaluate_v5 --data-dir ../data \
    --family direct --inner-folds 2 --direct-wide --direct-wind-gfs-anchor \
    --block-start "$inicio" --output-dir outputs/v5-direct-2fold-width80-wind-gfs-anchor || break
done
```

La mezcla sin corrección bajó de **0.49650 a 0.49577**. El ensamble corregido dio `0.503241 / 0.502862` frente a `0.504374 / 0.502979`. RMSE agregado `RH/T/U/V`: `9.28261 / 0.82789 / 1.53564 / 1.34762 → 9.29979 / 0.82941 / 1.53406 / 1.35114`. Direct aislado dio `10.53385 / 0.98046 / 1.62826 / 1.45623`. Se verificaron los dos checkpoints de cada ZIP. No se cumple el criterio de ampliación.

### E146 · Peso del especialista según la zona

Se conserva E142 hasta la incorporación de WindSpecialist. Para cada mosaico de 7×7 celdas WRF y cada componente `U,V`, se calcula el peso de mínimos cuadrados para mezclar el ensamble anterior y WindSpecialist, únicamente sobre los bloques corregidos anteriores. Si `D = WindSpecialist − ensamble anterior`, el peso ajustado es `Σ D × (WRF − ensamble anterior) / Σ D²`. Se acota a `[0, 0.5]` y se promedia al 50/50 con el peso fijo `0.25`. Los mosaicos sin historial conservan `0.25`. Se mantienen la corrección desde abril y los demás pronósticos; el bloque del 5 de mayo no tiene historial de mezclas corregidas y es un empate por diseño.

Los pesos abarcaron `[0.125, 0.375]` a partir del segundo bloque puntuado. Los *skills* fueron `0.478822 / 0.503826 / 0.502466 / 0.482820` frente a `0.478822 / 0.504374 / 0.502979 / 0.482446`; RMSE agregado `RH/T/U/V`: `8.95406 / 0.84365 / 1.57334 / 1.42978 → 8.95406 / 0.84365 / 1.57405 / 1.43050`. Ambos errores termodinámicos coincidieron exactamente. Se ejecutó en memoria y se reprodujo el control `0.491482627`.

### E147 · Promedio de dos semillas para Direct80

Se entrena Direct80 con semilla base `2026` además de la existente `42`, conservando el anclaje WRF, los dos cortes internos y el desplazamiento de 100 por corte, la pérdida y la selección de época. Se mide la nueva semilla por separado y el promedio fijo 50/50 de ambas semillas alineado por hora. El promedio reemplaza al Direct original con el mismo 25 % de peso en E142. El piloto usa las mismas 216 horas de E145, con la corrección desde abril. Para ampliar se exige que el promedio mejore el ensamble corregido agregado y que ninguno de los dos bloques retroceda. No se elige una semilla a partir de los puntajes externos.

```bash
for inicio in 2024051900 2024060200; do
  PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i python3 -m train.evaluate_v5 --data-dir ../data \
    --family direct --inner-folds 2 --direct-wide --direct-seed 2026 \
    --block-start "$inicio" --output-dir outputs/v5-direct-2fold-width80-seed2026 || break
done
```

Con semilla 2026 sola se obtuvo **0.44191** en Direct, **0.49444** en la mezcla cruda y **0.50167** en el ensamble corregido. Al promediar las semillas, la mezcla cruda pasó de **0.49650 a 0.49584**; el ensamble corregido dio `0.503544 / 0.502557` frente a `0.504374 / 0.502979`. Su RMSE agregado `RH/T/U/V` cambió de `9.28261 / 0.82789 / 1.53564 / 1.34762` a `9.33768 / 0.82740 / 1.53588 / 1.34874`. Se verificaron los dos checkpoints por ZIP y se guardaron los promedios alineados en `outputs/v5-direct-2fold-width80-seed42-2026-mean`. No se cumple el criterio de ampliación.

### E148 · Límite descriptivo para seleccionar entre pronósticos ya producidos

Para cada timestamp y variable se toma, a posteriori, el menor MSE espacial entre MOS sin corregir, MOS con análogos, Direct80, MOS con análogos más Direct y el ensamble final E142. Para `U,V` también se incluye WindSpecialist aislado. Se agregan los mínimos por variable y se aplica la métrica oficial. El ejercicio usa las etiquetas del bloque para elegir después de predecir: mide el límite de seleccionar **entre esos pronósticos** por hora y variable, no una evaluación válida ni un límite para nuevas mezclas o modelos.

RMSE `RH/T/U/V`: `8.95406 / 0.84365 / 1.57334 / 1.42978 → 8.65716 / 0.83134 / 1.54486 / 1.40550`. Los *skills* a posteriori por bloque son `0.487314 / 0.513534 / 0.513707 / 0.493803`. La mejora agregada máxima de este selector es **0.00998**, frente a la brecha de **0.10852** desde E142 a 0.60. En viento, el ensamble final fue seleccionado en `123/439` horas para `U` y `108/439` para `V`. La comparación se hizo en memoria, sin entrenar ni modificar pronósticos.

### E149 · Autoadvección de viento en el MOS local de E142

Se incorporan las dos columnas de autoadvección horizontal de E102 (`−u∂u/∂x − v∂u/∂y` y `−u∂v/∂x − v∂v/∂y`, interpoladas de GFS a WRF) solo a la regresión local de la rama GFS. Se conservan las columnas cuadráticas, el kernel físico de viento, los 60 días de historial, los cinco cortes de siete días y el MOS WRF de E142. Se ajustan los pesos kernel/local solo con los cortes internos anteriores al bloque. Se mide la rama aislada y la media 50/50 en las 216 horas; se amplía solo con mejora agregada de la media y sin pérdida en ninguno de los dos bloques.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir ../data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --history-days 60 --mos-stratified \
    --mos-kernel-spatial-taper --mos-local-quadratic --mos-kernel-wind-inputs --mos-kernel-wind-physical \
    --mos-local-wind-advection --block-start "$inicio" --output-dir outputs/v5-mos-gfs-val7-history60-wind-physical-local-advection || break
done
```

La media dio `0.489042 / 0.492476` frente a `0.488915 / 0.492377`; RMSE agregado `RH/T/U/V`: `9.52904 / 0.85786 / 1.56720 / 1.38045 → 9.52610 / 0.85772 / 1.56698 / 1.38006`. Se entrenan solo `2024042100`, `2024050500` y `2024061600`; se mantienen WRF, Direct80, Wind nativo y la corrección desde abril. Los controles de E142 son **0.48863** en 518 horas para la media y **0.49148** en 439 horas para el ensamble corregido.

En 518 horas, GFS aislado pasó de **0.48022 a 0.48039**; RMSE `RH/T/U/V` de la media: `8.84719 / 0.85684 / 1.59055 / 1.43564 → 8.84536 / 0.85674 / 1.59031 / 1.43535`. Los *skills* corregidos pasaron de `0.478822 / 0.504374 / 0.502979 / 0.482446` a `0.478865 / 0.504442 / 0.503028 / 0.482428`. RMSE agregado: `8.95406 / 0.84365 / 1.57334 / 1.42978 → 8.95313 / 0.84359 / 1.57324 / 1.42969`. Se reproduce con el comando de E126 y `--mos-dir outputs/v5-mos-wrf5-gfs7-wind-local-advection`.

### E150 · Autoadvección de viento en el MOS local WRF

Se agregan las dos columnas de E149 a la regresión local del MOS WRF de E142. Se mantienen su historial completo, cinco cortes de cinco días, ponderación global y kernel de viento con recencia y regularización por escala. Se fija MOS GFS de E149 y se ajustan los pesos de la rama WRF con los cortes anteriores a cada bloque. Se mide WRF aislado y la media 50/50 en las mismas 216 horas. Se amplía solo si mejora la media agregada sin retroceder en ninguno de los bloques.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir ../data --family mos --inner-folds 5 \
    --mos-val-days 5 --mos-kernel-spatial-taper --mos-kernel-wind-inputs --mos-kernel-wind-physical \
    --mos-kernel-wind-recency --mos-kernel-wind-scales --mos-local-wind-advection \
    --block-start "$inicio" --output-dir outputs/v5-mos-wrf-val5-wind-recency-scales-local-advection || break
done
```

Los *skills* de la media dieron `0.489074 / 0.492599` frente a `0.489042 / 0.492476`. RMSE agregado `RH/T/U/V`: `9.52610 / 0.85772 / 1.56698 / 1.38006 → 9.52127 / 0.85754 / 1.56681 / 1.38008`. Se entrenan solo `2024042100`, `2024050500` y `2024061600`, con el GFS de E149 fijo. Se comparan sus **0.48872** de media en 518 horas y **0.49152** de ensamble corregido en 439 horas, reconstruyendo el historial desde abril.

En 518 horas, el WRF aislado pasó de **0.48192 a 0.48216**. RMSE `RH/T/U/V` de la media: `8.84536 / 0.85674 / 1.59031 / 1.43535 → 8.84286 / 0.85670 / 1.59002 / 1.43520`. El ensamble corregido dio `0.478873 / 0.504475 / 0.503080 / 0.482430` frente a `0.478865 / 0.504442 / 0.503028 / 0.482428`; RMSE agregado `8.95313 / 0.84359 / 1.57324 / 1.42969 → 8.95155 / 0.84358 / 1.57321 / 1.42966`. Se reproduce con el comando de E126 y `--mos-dir outputs/v5-mos-wrf5-gfs7-both-local-wind-advection`.

### E151 · Cuatro días por corte de validación del MOS WRF

Se cambia únicamente la duración de la validación interna en cada uno de los cinco cortes WRF de E150. La ventana más corta deja más observaciones por corte para entrenar, a cambio de menos observaciones para estimar los pesos de mezcla. Se conservan el historial completo, el anclaje, el kernel de viento y la autoadvección local; GFS queda fijo. Se comparan WRF y la media 50/50 en los bloques de `2024051900` y `2024060200`. Se amplía solo si mejora el agregado y ningún bloque retrocede en la media.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir ../data --family mos --inner-folds 5 \
    --mos-val-days 4 --mos-kernel-spatial-taper --mos-kernel-wind-inputs --mos-kernel-wind-physical \
    --mos-kernel-wind-recency --mos-kernel-wind-scales --mos-local-wind-advection \
    --block-start "$inicio" --output-dir outputs/v5-mos-wrf-val4-wind-recency-scales-local-advection || break
done
```

La media dio `0.489295 / 0.492831` frente a `0.489074 / 0.492599`. RMSE agregado `RH/T/U/V`: `9.52127 / 0.85754 / 1.56681 / 1.38008 → 9.53844 / 0.85707 / 1.56523 / 1.37857`. Se ajustan solo `2024042100`, `2024050500` y `2024061600`, conservando GFS, Direct80 y Wind nativo de E150. Se reconstruyen los análogos desde abril y se compara contra la media de **0.48879** en 518 horas y el ensamble de **0.49154** en 439 horas.

La ampliación produjo el archivo del 21 de abril, pero en el bloque externo del 5 de mayo la segunda validación interna de cuatro días cayó enteramente en un hueco del histórico oficial de marzo. El modelo intentó ajustar con cero filas de validación y abortó antes de exportar el bloque. El control de cinco días tiene 11 filas en su segundo corte para esa fecha. E151 queda como piloto de 216 horas; no se informa un agregado incompleto como validación de cinco cortes.

### E152 · Corrección de análogos con fuerza 0.75

Se aplica una sola fuerza predefinida para todas las variables y bloques. Se conservan los 24 vecinos, su distancia, el historial de errores, la función de recorte de humedad y los pronósticos E150. La única diferencia es el coeficiente `analog_strength` del evaluador (0.5 frente a 0.75). Ambos candidatos usan el historial desde abril y se puntúan en las mismas 439 horas. No se cambia la opción del CLI mientras se mide la variante.

Los *skills* dieron `0.479989 / 0.505745 / 0.500637 / 0.482633` frente a `0.478873 / 0.504475 / 0.503080 / 0.482430`. RMSE agregado `RH/T/U/V`: `8.95155 / 0.84358 / 1.57321 / 1.42966 → 9.02456 / 0.84213 / 1.57095 / 1.42670`. El agregado mejora **0.000021**, con más error de `RH`; se conserva 0.5.

### E153 · Validaciones internas de cuatro días con huecos en el histórico

Se mantienen las ventanas de E151 y se omite en MOS cualquier corte con menos de dos filas de ajuste o sin filas de validación puntuables. La omisión depende de los timestamps disponibles, no de los valores WRF. Se conservan todas las fechas externas de E150; para el bloque externo del 5 de mayo quedan cuatro cortes, y para los otros cuatro se mantienen cinco. Para ejecutar la extensión se usa el comando de E151 solo en `2024050500` y `2024061600`; los tres archivos ya producidos conservan sus cortes originales, todos puntuables.

En 518 horas, el WRF aislado pasó de **0.48216 a 0.48202**. RMSE `RH/T/U/V` de la media: `8.84286 / 0.85670 / 1.59002 / 1.43520 → 8.84746 / 0.85649 / 1.58935 / 1.43457`. Con corrección, los *skills* fueron `0.478531 / 0.504622 / 0.503113 / 0.482769` frente a `0.478873 / 0.504475 / 0.503080 / 0.482430`. RMSE agregado: `8.95155 / 0.84358 / 1.57321 / 1.42966 → 8.95453 / 0.84366 / 1.57291 / 1.42929`. La variante se reproduce con `--mos-dir outputs/v5-mos-wrf4-gfs7-both-local-wind-advection` en el comando de E126.

### E154 · Blanqueo parcial del kernel GFS

Se usa el divisor `sqrt(desviación_del_modo × desviación_media)` de E53 para los modos de ambos kernels de la rama GFS de E150, en lugar de blanquearlos a varianza unitaria. Se conserva el espacio de entrada, número de modos, anclaje, 60 días de historial, cinco cortes de siete días, regresión local y MOS WRF. Los pesos entre kernel y regresión local se vuelven a estimar con los cortes internos. Se mide el GFS aislado y la media 50/50 en la misma ventana de 216 horas. Se amplía solo si mejora la media agregada sin retroceder en ningún bloque.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir ../data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --history-days 60 --mos-stratified \
    --mos-kernel-spatial-taper --mos-local-quadratic --mos-kernel-wind-inputs --mos-kernel-wind-physical \
    --mos-local-wind-advection --mos-kernel-partial-whitening \
    --block-start "$inicio" --output-dir outputs/v5-mos-gfs-val7-history60-wind-advection-partial-whitening || break
done
```

La media dio `0.490881 / 0.491545` frente a `0.489074 / 0.492599`. RMSE agregado `RH/T/U/V`: `9.52127 / 0.85754 / 1.56681 / 1.38008 → 9.51632 / 0.86389 / 1.56202 / 1.37515`. La mejora de `U,V` no compensó el mayor error de temperatura en el bloque de junio. No se amplía E154 como variante de cuatro salidas.

### E155 · Blanqueo parcial solo para el viento de GFS

Se congelan las salidas `RH,T` de la rama GFS de E150 y se reemplazan únicamente `U,V` por las de la rama con blanqueo parcial. Se mantiene la ponderación externa 50/50, con WRF de E150. La hipótesis se deriva del piloto E154; la prueba de transferencia se fija en las **302 horas** de `2024042100`, `2024050500` y `2024061600`, sin reutilizar los dos bloques del piloto para decidir. Se pide mejora agregada y al menos dos de esos tres bloques en la media sin corrección; luego se informa también el ensamble corregido de las 439 horas como comparación de desarrollo, conservando Direct80, Wind nativo y el historial desde abril. Los archivos GFS de E154 se reutilizan donde ya existen. Para las tres fechas nuevas se ejecuta su mismo comando y se copian solo sus dos canales de viento a la rama GFS de E150 alineada por hora antes de promediarla con WRF.

En las 302 horas definidas, el RMSE `RH/T/U/V` pasó de `8.32379 / 0.85610 / 1.60641 / 1.47336` a `8.32379 / 0.85610 / 1.60234 / 1.46991`. En las 518 horas la media pasó de **0.48879 a 0.48968**, con RMSE `8.84286 / 0.85670 / 1.58565 / 1.43116`; el bloque del 2 de junio quedó en empate práctico (`−0.000010`). En las 439 horas corregidas, los *skills* fueron `0.479466 / 0.505569 / 0.503546 / 0.482702` frente a `0.478873 / 0.504475 / 0.503080 / 0.482430`; RMSE agregado `8.95155 / 0.84358 / 1.57321 / 1.42966 → 8.95155 / 0.84358 / 1.56981 / 1.42740`. Se reproduce con el comando de E126 y `--mos-dir outputs/v5-mos-wrf5-gfs7-gfs-wind-only-partial-whitening`.

### E156 · Blanqueo parcial de viento en WRF

Se cambia el blanqueo del kernel de viento del MOS WRF de E155, conservando su historial completo, cinco cortes de cinco días, recencia, regularización por escala y autoadvección local. Se toma `RH,T` del WRF original y `U,V` del WRF parcial, sin usar sus salidas termodinámicas. GFS conserva el blanqueo parcial solo en viento, tal como en E155. El RMSE `RH/T/U/V` de la media de control es `9.52127 / 0.85754 / 1.56202 / 1.37515`; se requieren mejora agregada y ausencia de caída en ambos bloques del piloto antes de ampliar.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir ../data --family mos --inner-folds 5 \
    --mos-val-days 5 --mos-kernel-spatial-taper --mos-kernel-wind-inputs --mos-kernel-wind-physical \
    --mos-kernel-wind-recency --mos-kernel-wind-scales --mos-local-wind-advection --mos-kernel-partial-whitening \
    --block-start "$inicio" --output-dir outputs/v5-mos-wrf-val5-wind-advection-partial-whitening || break
done
```

La media dio `0.492399 / 0.492901` frente a `0.491258 / 0.492589`. RMSE agregado `RH/T/U/V`: `9.52127 / 0.85754 / 1.56202 / 1.37515 → 9.52127 / 0.85754 / 1.55720 / 1.37300`. Se repite el ajuste solo para `2024042100`, `2024050500` y `2024061600`. Se fijan GFS de E155, Direct80 y Wind nativo y se reconstruyen los análogos desde abril. Los controles son **0.48968** en 518 horas y **0.49213** en 439 horas.

En 518 horas, WRF aislado pasó de **0.48216 a 0.48387**; RMSE `RH/T/U/V` de la media: `8.84286 / 0.85670 / 1.58565 / 1.43116 → 8.84286 / 0.85670 / 1.58178 / 1.42859`. El ensamble corregido dio `0.480042 / 0.505894 / 0.503830 / 0.482878` frente a `0.479466 / 0.505569 / 0.503546 / 0.482702`; RMSE agregado `8.95155 / 0.84358 / 1.56981 / 1.42740 → 8.95155 / 0.84358 / 1.56774 / 1.42617`. Se reproduce con el comando de E126 y `--mos-dir outputs/v5-mos-wrf5-gfs7-both-wind-only-partial-whitening`.

### E157 · Evaluación de humedad y temperatura del WRF parcialmente blanqueado

Se conserva la rama GFS de E156 y se toma el WRF parcialmente blanqueado completo, en vez de usar solo su viento. Los campos `U,V` de ambas ramas son idénticos al control. Se usa el mismo promedio 50/50, la corrección cronológica desde abril y los mismos pronósticos de Direct y WindSpecialist. Se comparan las 518 horas de la media y 439 del ensamble corregido. Para preferir la variante se exige mejora agregada del ensamble y que no aumente el RMSE agregado de `RH` ni de `T`. La elección no valida el resultado en un período independiente.

RMSE `RH/T/U/V` de la media: `8.84286 / 0.85670 / 1.58178 / 1.42859 → 8.79255 / 0.85346 / 1.58178 / 1.42859`. Con corrección, los *skills* fueron `0.480789 / 0.506696 / 0.504011 / 0.482795` frente a `0.480042 / 0.505894 / 0.503830 / 0.482878`. RMSE agregado: `8.95155 / 0.84358 / 1.56774 / 1.42617 → 8.92299 / 0.84247 / 1.56774 / 1.42617`. Los campos de viento de la media fueron idénticos. Para reproducir, usar el comando de E126 con `--mos-dir outputs/v5-mos-wrf5-full-whitening-gfs7-wind-only-whitening`.

### E158 · Peso espacial más concentrado para el viento GFS

Se cambia de `1°` a `0.6°` la escala espacial de E110 para el kernel GFS con blanqueo parcial. Solo se conservan las dos salidas de viento de esta variante, combinadas con `RH,T` de E157 y la rama WRF fija. Se mantienen anclaje, 60 días, cortes de siete días y regresión local. Se amplía solo si mejora la media agregada del piloto y no retrocede en ninguno de los bloques.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir ../data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --history-days 60 --mos-stratified \
    --mos-kernel-spatial-taper --mos-spatial-taper-scale 0.6 --mos-local-quadratic \
    --mos-kernel-wind-inputs --mos-kernel-wind-physical --mos-local-wind-advection \
    --mos-kernel-partial-whitening --block-start "$inicio" \
    --output-dir outputs/v5-mos-gfs-val7-history60-wind-advection-whitening-taper06 || break
done
```

La media dio `0.494421 / 0.493428` frente a `0.494048 / 0.493221`. RMSE agregado `RH/T/U/V`: `9.44451 / 0.85569 / 1.55720 / 1.37300 → 9.44451 / 0.85569 / 1.55515 / 1.37222`. Se ajustan solo `2024042100`, `2024050500` y `2024061600`; WRF, termodinámica de GFS, Direct80 y Wind nativo quedan fijos. Se reconstruyen los análogos desde abril. Controles de E157: **0.49124** en 518 horas y **0.49289** en 439 horas.

En 518 horas, el RMSE `RH/T/U/V` de la media pasó de `8.79255 / 0.85346 / 1.58178 / 1.42859` a `8.79255 / 0.85346 / 1.58033 / 1.42832`. Con la corrección, los *skills* fueron `0.480906 / 0.506860 / 0.504145 / 0.482769` frente a `0.480789 / 0.506696 / 0.504011 / 0.482795`; RMSE agregado `8.92299 / 0.84247 / 1.56774 / 1.42617 → 8.92299 / 0.84247 / 1.56698 / 1.42597`. Se reproduce con el comando de E126 y `--mos-dir outputs/v5-mos-wrf5-gfs7-whitening-gfs-wind-taper06`.

### E159 · Peso espacial más concentrado para el viento WRF

Se reemplazan solo `U,V` de la rama WRF de E158 por las salidas del kernel con escala de `0.6°`. Se conservan el blanqueo parcial, la recencia, la separación por escala espacial, la regresión local, los cinco cortes de cinco días y GFS de E158. Se puntúan la rama híbrida y la media de ambos anclajes en las mismas 216 horas. Se amplía solo si mejora el agregado de la media y ninguno de los dos bloques retrocede.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir ../data --family mos --inner-folds 5 \
    --mos-val-days 5 --mos-kernel-spatial-taper --mos-spatial-taper-scale 0.6 \
    --mos-kernel-wind-inputs --mos-kernel-wind-physical --mos-kernel-wind-recency \
    --mos-kernel-wind-scales --mos-local-wind-advection --mos-kernel-partial-whitening \
    --block-start "$inicio" --output-dir outputs/v5-mos-wrf-val5-wind-advection-whitening-taper06 || break
done
```

La media dio `0.494829 / 0.493812` frente a `0.494421 / 0.493428`. RMSE agregado `RH/T/U/V`: `9.44451 / 0.85569 / 1.55515 / 1.37222 → 9.44451 / 0.85569 / 1.55322 / 1.37043`. Se ajustan solo `2024042100`, `2024050500` y `2024061600`, con GFS, Direct80 y Wind nativo fijos y recomputando la corrección desde abril. Los controles de E158 son **0.49141** en 518 horas y **0.49298** en 439 horas.

En 518 horas, RMSE `RH/T/U/V`: `8.79255 / 0.85346 / 1.58033 / 1.42832 → 8.79255 / 0.85346 / 1.57908 / 1.42745`. En el ensamble corregido, los *skills* fueron `0.480987 / 0.506994 / 0.504362 / 0.482888` frente a `0.480906 / 0.506860 / 0.504145 / 0.482769`. RMSE agregado: `8.92299 / 0.84247 / 1.56698 / 1.42597 → 8.92299 / 0.84247 / 1.56628 / 1.42540`. Se reproduce con el comando de E126 y `--mos-dir outputs/v5-mos-wrf5-gfs7-whitening-both-wind-taper06`.

### E160 · Aporte actual de WindSpecialist

Se compara el ensamble E158 con el resultado previo a aplicar el 25 % de WindSpecialist en `U,V`. Los pronósticos MOS y Direct, la corrección cronológica, el peso de Direct y todas las fechas se conservan. Es una ablación sin ajuste, con 439 horas corregidas y los cuatro RMSE. Se considera retirar el especialista solamente si el agregado mejora y la variante gana al menos tres de los cuatro bloques.

Sin especialista, los *skills* fueron `0.481596 / 0.506074 / 0.501046 / 0.480840` frente a `0.480906 / 0.506860 / 0.504145 / 0.482769`; RMSE agregado `RH/T/U/V`: `8.92299 / 0.84247 / 1.56698 / 1.42597 → 8.92299 / 0.84247 / 1.57603 / 1.42960`. Solo mejora la primera quincena de mayo. Se conserva WindSpecialist.

### E161 · Modulación diurna del kernel GFS de viento

En el MOS GFS de E159 se aplica la modulación diurna de E104 solo a las salidas `U,V`: para las similitudes RBF y Laplaciana, el factor es `0.75 + 0.25 cos(2π Δhora/24)`, con peso 1 a la misma hora y 0.5 para 12 horas de diferencia. Se toman `RH,T` del GFS original y se conserva WRF de E159. Se mantienen el historial, el kernel lineal, la escala de `0.6°`, el blanqueo parcial y el MOS local. Se amplía solo si la media mejora en el agregado y ningún bloque retrocede.

```bash
for inicio in 2024051900 2024060200; do
  caffeinate -i python3 -m train.evaluate_v5 --data-dir ../data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --history-days 60 --mos-stratified \
    --mos-kernel-spatial-taper --mos-spatial-taper-scale 0.6 --mos-local-quadratic \
    --mos-kernel-wind-inputs --mos-kernel-wind-physical --mos-local-wind-advection \
    --mos-kernel-partial-whitening --mos-kernel-diurnal --block-start "$inicio" \
    --output-dir outputs/v5-mos-gfs-val7-history60-wind-whitening-taper06-diurnal || break
done
```

La media pasó de `0.494829 / 0.493812` a `0.494834 / 0.493852`. RMSE agregado `RH/T/U/V`: `9.44451 / 0.85569 / 1.55322 / 1.37043 → 9.44451 / 0.85569 / 1.55299 / 1.37041`; `V` creció ligeramente en mayo y bajó en junio. Se ejecutan solo `2024042100`, `2024050500` y `2024061600` para comparar las **518/439** horas de E159 (**0.49163 / 0.49312**) con WRF y corrección fijos.

La media ganó en los cinco bloques sin corrección, con RMSE agregado `RH/T/U/V` de `8.79255 / 0.85346 / 1.57885 / 1.42740`. El ensamble corregido dio `0.480992 / 0.507013 / 0.504361 / 0.482936` frente a `0.480987 / 0.506994 / 0.504362 / 0.482888`; RMSE agregado `8.92299 / 0.84247 / 1.56628 / 1.42540 → 8.92299 / 0.84247 / 1.56617 / 1.42532`. Se guardaron las medias en `outputs/v5-mos-wrf5-gfs7-whitening-both-wind-taper06-gfs-diurnal`. El beneficio de **0.000018** corregido se registra como prácticamente nulo.

### E162 · Direct de 96 canales

Se aumenta solo el ancho de base de DirectConvNeXt de 80 a 96 canales, manteniendo los dos cortes, semilla 42, anclaje WRF, pérdida, entradas y selección de época. Se puntúa Direct solo, la mezcla sin corrección y el ensamble corregido con MOS E159, análogos desde abril y WindSpecialist nativo. El peso de Direct sigue en 25 %. En las 216 horas del piloto, el RMSE `RH/T/U/V` corregido del control es `9.2328 / 0.8273 / 1.5274 / 1.3422`; se amplía solo si mejora el agregado corregido y ambos bloques.

```bash
for inicio in 2024051900 2024060200; do
  PYTORCH_ENABLE_MPS_FALLBACK=1 caffeinate -i python3 -m train.evaluate_v5 --data-dir ../data \
    --family direct --inner-folds 2 --direct-base-dim 96 \
    --block-start "$inicio" --output-dir outputs/v5-direct-2fold-width96 || break
done
```

La mezcla cruda pasó de **0.499867 a 0.499849**. El ensamble corregido dio `0.506396 / 0.504482` frente a `0.506994 / 0.504362`. RMSE agregado `RH/T/U/V`: `9.23278 / 0.82727 / 1.52744 / 1.34218 → 9.25683 / 0.82917 / 1.52464 / 1.34235`. Ambos ZIP contienen dos checkpoints íntegros. Los puntajes de estos dos bloques no representan las 439 horas completas.

### E163 · Mezcla de los dos anclajes MOS con pesos aprendidos en bloques anteriores

Para los campos de E159, sea `D = MOS_GFS − MOS_WRF`. Se estima por variable el peso GFS por mínimos cuadrados, `Σ D × (WRF_observado − MOS_WRF) / Σ D²`, solo con pronósticos fuera de muestra y etiquetas de bloques externos ya terminados. Se limita el peso estimado a `[0, 1]` y se promedia al 50 % con `0.5`. El primer bloque usa exactamente `0.5` para cada variable; se incorpora al historial después de predecir. Se reconstruyen los análogos con la mezcla histórica resultante y se mantienen Direct80 y Wind nativo. Se compara 518 horas de media sin corregir y 439 horas corregidas. Se prefiere solo si sube el *skill* corregido agregado y mejora en al menos tres de sus cuatro bloques.

El ensamble corregido dio `0.481112 / 0.506349 / 0.504584 / 0.483061` frente a `0.480987 / 0.506994 / 0.504362 / 0.482888`. RMSE agregado `RH/T/U/V`: `8.92299 / 0.84247 / 1.56628 / 1.42540 → 8.93219 / 0.84259 / 1.56590 / 1.42508`. No se cumple la condición de promoción.

### E164 · Historial de residuos fuera de muestra desde marzo

Se amplía la biblioteca de análogos de E159 con pronósticos para `[2024032500, 2024040700)` y `[2024040700, 2024042100)`. Cada ajuste excluye todas las etiquetas de su propio bloque y conserva la receta E159: termodinámica WRF con blanqueo parcial, termodinámica GFS sin blanqueo parcial, viento de ambas ramas con blanqueo parcial y radio `0.6°`. La reserva del 10 al 24 de marzo no se puntúa ni se añade como historial de residuos; los ajustes siguen usando las etiquetas oficiales previas a cada corte. Se incorporan los residuos de los dos bloques solo después de predecirlos. Las 439 horas objetivo, los 24 vecinos, la corrección con fuerza `0.5`, los miembros neuronales y todos los pronósticos a partir del 21 de abril permanecen fijos. El control es E159: **0.493116153**, RMSE `8.92299 / 0.84247 / 1.56628 / 1.42540`.

```bash
for start in 2024032500 2024040700; do
  if [[ "$start" = 2024032500 ]]; then end=2024040700; else end=2024042100; fi
  common=(--data-dir ../data --family mos --inner-folds 5 --mos-kernel-spatial-taper \
    --mos-kernel-wind-inputs --mos-kernel-wind-physical --mos-local-wind-advection --block-start "$start" --block-end "$end")
  wrf=(--mos-val-days 5 --mos-kernel-wind-recency --mos-kernel-wind-scales --mos-kernel-partial-whitening)
  gfs=(--mos-gfs-anchor --mos-val-days 7 --history-days 60 --mos-stratified --mos-local-quadratic)
  python3 -m train.evaluate_v5 "${common[@]}" "${wrf[@]}" --output-dir outputs/e164-wrf-thermo || break
  python3 -m train.evaluate_v5 "${common[@]}" "${wrf[@]}" --mos-spatial-taper-scale 0.6 --output-dir outputs/e164-wrf-wind || break
  python3 -m train.evaluate_v5 "${common[@]}" "${gfs[@]}" --output-dir outputs/e164-gfs-thermo || break
  python3 -m train.evaluate_v5 "${common[@]}" "${gfs[@]}" --mos-kernel-partial-whitening --mos-spatial-taper-scale 0.6 \
    --output-dir outputs/e164-gfs-wind || break
done
```

Para reconstruir `outputs/e164-mos-history/`, tomar `RH,T` de `e164-wrf-thermo` y `U,V` de `e164-wrf-wind`; hacer lo mismo con `e164-gfs-thermo` y `e164-gfs-wind`. Promediar los dos mapas híbridos 50/50 después de validar los timestamps, y reutilizar los archivos de E159 para todos los cortes desde `2024042100`. Ejecutar:

```bash
python3 -m train.mos_residual --data-dir ../data --mos-dir outputs/e164-mos-history \
  --boundaries 2024032500 2024040700 2024042100 2024050500 2024051900 2024060200 2024061600 2024070100 \
  --score-starts 2024050500 2024051900 2024060200 2024061600 \
  --direct-dir outputs/v5-direct-2fold-width80 --wind-dir outputs/v5-wind-2fold \
  --analog-bias 1 --analog-strength 0.5
```

Las 208 horas adicionales elevan el historial del primer bloque puntuado de 79 a 287 horas. Los *skills* por bloque fueron `0.481724 / 0.508301 / 0.504801 / 0.482387`. En las 439 horas, el RMSE `RH/T/U/V` pasó de `8.92299 / 0.84247 / 1.56628 / 1.42540` a `8.88908 / 0.84021 / 1.56681 / 1.42583`. El *skill* agregado subió de **0.493116153** a **0.493622085**; el bloque final y los dos errores de viento retrocedieron ligeramente.

### E165 · Corrección no lineal del viento sobre residuos fuera de muestra

Se ajusta un regresor de árboles por componente `U,V` usando únicamente residuos `WRF − MOS` de bloques anteriores. Sus entradas son los cuatro campos MOS, `U,V` GFS interpolados, su diferencia con MOS, latitud, longitud, elevación y seno/coseno de la hora UTC. Se usa todo el historial temporal previo con submuestreo espacial cada dos celdas. Los árboles tienen 80 iteraciones, 15 hojas máximas, un mínimo de 256 filas por hoja y penalización L2 de 2; se desactiva la validación aleatoria. El sesgo estimado de viento se promedia al 50/50 con el sesgo por análogos, conservando su fuerza total de `0.5`. `RH,T` y las ponderaciones neuronales de E159 quedan intactos. Se evalúan las mismas 439 horas con el arranque original de abril. La comparación aísla el nuevo regresor, sin incorporar aún el historial adicional de E164.

```bash
OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 python3 -m train.mos_residual --data-dir ../data \
  --mos-dir outputs/v5-mos-wrf5-gfs7-whitening-both-wind-taper06 \
  --direct-dir outputs/v5-direct-2fold-width80 --wind-dir outputs/v5-wind-2fold \
  --analog-bias 1 --analog-strength 0.5 --boosted-wind-bias
```

*Skill* por bloque `0.48058 / 0.50615 / 0.50465 / 0.48214`. RMSE agregado `RH/T/U/V`: `8.9230 / 0.8425 / 1.5663 / 1.4254 → 8.9230 / 0.8425 / 1.5674 / 1.4281`. La variante conserva `RH,T`; no se incorpora al ensamble de referencia.

### E166 · Modos supervisados para el kernel GFS de viento

Se combina el PCA original con hasta 32 direcciones GFS obtenidas de la covarianza con los mapas de `U,V` WRF agregados por mosaico de 7×7 celdas, normalizados por los denominadores oficiales y centrados por hora UTC. La proyección usa etiquetas solo del primer cuarto de cada conjunto de ajuste, menos las últimas 24 filas de ese cuarto. Para la selección interna de `λ` se omite el tramo que sirvió para construir la proyección; el siguiente tramo comienza con al menos 24 filas de separación. El resto de los modos proviene del PCA ortogonal al espacio supervisado. El kernel lineal, RBF y Laplaciano consumen la nueva proyección; no se cambia la regresión local. Solo se toman `U,V` de esta variante GFS. WRF, `RH,T` y el resto de E159 permanecen fijos. Se amplía más allá de las 216 horas del piloto solo si mejora en ambos bloques y en el agregado.

```bash
for start in 2024051900 2024060200; do
  python3 -m train.evaluate_v5 --data-dir ../data --family mos --inner-folds 5 \
    --mos-gfs-anchor --mos-val-days 7 --history-days 60 --mos-stratified --mos-kernel-spatial-taper \
    --mos-spatial-taper-scale 0.6 --mos-local-quadratic --mos-kernel-wind-inputs --mos-kernel-wind-physical \
    --mos-local-wind-advection --mos-kernel-partial-whitening --mos-kernel-wind-supervised \
    --block-start "$start" --output-dir outputs/e166-gfs-supervised-wind || break
done
```

Los *skills* fueron `0.494606 / 0.493739` frente a `0.494829 / 0.493812`; RMSE agregado `RH/T/U/V`: `9.44451 / 0.85569 / 1.55322 / 1.37043 → 9.44451 / 0.85569 / 1.55380 / 1.37119`. Ambos bloqueos temporales se mantuvieron fijos. La ganancia aparente del ajuste interno no se trasladó a las ventanas externas del piloto.

### E167 · Análogos por zona para los residuos de viento

Se divide la malla WRF en cinco franjas de latitud por tres de longitud. Para cada zona, se multiplica cada campo GFS ya estandarizado por una gaussiana con escala `0.6°` centrada en esa zona y un piso de `0.25`. Se normaliza el peso a RMS unitario. `U,V` de cada zona reciben la corrección de sus propios 24 vecinos; `RH,T` conservan los vecinos regionales de E164. El resto de E164 y las 439 horas puntuadas permanecen fijos. La variante se prefiere si gana en el agregado y en tres de los cuatro bloques con menor error agregado en ambos componentes de viento.

Agregar `--zonal-wind-analogs` al comando de E164. Los *skills* fueron `0.482078 / 0.508668 / 0.505161 / 0.482245`. RMSE agregado `RH/T/U/V`: `8.88908 / 0.84021 / 1.56681 / 1.42583 → 8.88908 / 0.84021 / 1.56588 / 1.42466`. E167 cumple el criterio frente a E164, aunque el último bloque sigue siendo más débil que en E159.

### E168 · Reajuste final del MOS GFS de 60 días

Se mantienen los cinco cortes de siete días para estimar los pesos de la mezcla kernel/local. Después se recalculan anclajes, proyecciones, regularización y regresiones sobre los 60 días completos disponibles antes del corte, en lugar de promediar los cinco modelos ajustados con subconjuntos de esas filas. Se conserva la separación por variables de E159 (blanqueo parcial y escala `0.6°` solo para `U,V`). Se verifica primero la media MOS contra E159 en ambas ventanas del piloto, con WRF fijo. Para extender el reajuste a las demás ventanas, debe subir el agregado y ganar ambos bloques.

```bash
for start in 2024051900 2024060200; do
  common=(--data-dir ../data --family mos --inner-folds 5 --mos-gfs-anchor --mos-val-days 7 \
    --history-days 60 --mos-stratified --mos-kernel-spatial-taper --mos-local-quadratic \
    --mos-kernel-wind-inputs --mos-kernel-wind-physical --mos-local-wind-advection \
    --mos-refit-full-history --block-start "$start")
  python3 -m train.evaluate_v5 "${common[@]}" --output-dir outputs/e168-gfs-refit-thermo || break
  python3 -m train.evaluate_v5 "${common[@]}" --mos-kernel-partial-whitening \
    --mos-spatial-taper-scale 0.6 --output-dir outputs/e168-gfs-refit-wind || break
done
```

La rama GFS aislada dio **0.486886 → 0.487551**. Con WRF fijo, la media dio `0.495221 / 0.493864` frente a `0.494829 / 0.493812`; RMSE agregado `RH/T/U/V`: `9.44451 / 0.85569 / 1.55322 / 1.37043 → 9.44896 / 0.85493 / 1.55338 / 1.36885`. Subió en ambos bloques; se repite el comando para `2024042100`, `2024050500` y `2024061600`. Se reconstruye la media MOS desde el 21 de abril y se mantienen los dos pronósticos de calentamiento de E164 (25 de marzo y 7 de abril), los análogos zonales y las redes de E167. Los controles son **0.491630513** en 518 horas para la media MOS y **0.493847922** en las 439 horas corregidas. Para conservar el reajuste se requiere que suba el agregado corregido y al menos tres de sus cuatro bloques.

En 518 horas, el *skill* de la media MOS fue **0.492111835**; RMSE `RH/T/U/V`: `8.79255 / 0.85346 / 1.57908 / 1.42745 → 8.78630 / 0.85187 / 1.57886 / 1.42572`. El ensamble corregido dio `0.482479 / 0.508999 / 0.505139 / 0.482890`; RMSE agregado `8.88908 / 0.84021 / 1.56588 / 1.42466 → 8.87076 / 0.83954 / 1.56625 / 1.42374`. Cumple el criterio de promoción con **0.494185762** en 439 horas. Para regenerar `outputs/e168-mos-history/`, sumar a cada media de E159 la mitad de la diferencia entre las ramas GFS nueva y anterior, alineadas por UTC, conservando los dos cortes de marzo/abril de E164. Ejecutar el comando de E167 sustituyendo solo `--mos-dir`.

### E169 · Aporte de las redes por escala espacial

Descomponer con DCT-II ortonormal los incrementos de Direct y WindSpecialist respecto del MOS corregido, en longitudes de onda `≥12` y `<12` celdas WRF. En cada banda y variable, ajustar el residuo respecto al ensamble E168 con esos incrementos como regresores. Acumular solo pronósticos E168 fuera de muestra y observaciones de bloques terminados desde el 21 de abril. Penalizar los cambios a los pesos actuales con `λ = 0.25 × traza(XᵀX)`, aplicar la mitad del ajuste estimado y limitar cada cambio a `±0.15`, manteniendo pesos no negativos. WindSpecialist solo participa en `U,V`. Comparar el agregado corregido 439 y sus cuatro bloques; conservar solo si el agregado y al menos tres bloques mejoran.

El control se reprodujo con diferencia inferior a `1e−10` en *skill*. Los puntajes de la variante fueron `0.482689 / 0.509562 / 0.504426 / 0.482840`; RMSE agregado `RH/T/U/V`: `8.87076 / 0.83954 / 1.56625 / 1.42374 → 8.88041 / 0.83915 / 1.56628 / 1.42337`. Prueba en memoria, sin promover.

### E170 · Reajuste final del MOS WRF con historial completo

Se conserva E168 en GFS y se repite el reajuste solo en WRF. Los cinco cortes de cinco días siguen calibrando los pesos internos; el ajuste final usa todas las filas previas al corte externo. Se mantienen la regularización a dos escalas, el peso por recencia, el blanqueo parcial y los radios espaciales de E159. Se usa el resultado del radio por defecto para `RH,T` y `0.6°` para `U,V`. La media cruda de E168 en los dos bloques de 104/112 horas dio `0.495221 / 0.493864`, **0.494398** agregado. Se amplía solo si ambos bloques y el agregado mejoran.

```bash
for start in 2024051900 2024060200; do
  common=(--data-dir ../data --family mos --inner-folds 5 --mos-val-days 5 \
    --mos-kernel-spatial-taper --mos-kernel-wind-inputs --mos-kernel-wind-physical \
    --mos-kernel-wind-recency --mos-kernel-wind-scales --mos-local-wind-advection \
    --mos-kernel-partial-whitening --mos-refit-full-history --block-start "$start")
  python3 -m train.evaluate_v5 "${common[@]}" --output-dir outputs/e170-wrf-refit-thermo || break
  python3 -m train.evaluate_v5 "${common[@]}" --mos-spatial-taper-scale 0.6 \
    --output-dir outputs/e170-wrf-refit-wind || break
done
```

La media logró `0.494458 / 0.494167` frente a `0.495221 / 0.493864`. RMSE agregado `RH/T/U/V`: `9.44896 / 0.85493 / 1.55338 / 1.36885 → 9.46474 / 0.85530 / 1.55311 / 1.36925`. Solo gana junio; no se amplía ni se cambia E168.

### E171 · Corrección de análogos mediante regresión local

Se seleccionan los mismos 24 vecinos de E168 y se conservan sus pesos iniciales según la similitud GFS y la hora UTC. Dentro de cada consulta se centran los campos GFS de los vecinos respecto de su media ponderada y se ajusta un modelo lineal *ridge* con intercepto para sus mapas de residuos. Se dividen los campos por la desviación del historial de ajuste y por la raíz del número de entradas; en viento conservan además el peso espacial zonal. Se fija `λ = 0.1` en la pérdida cuadrática promediada por los pesos de los vecinos. Se evalúa el ajuste en el GFS actual y se mantiene la fuerza global de corrección `0.5`. Las redes y las fechas quedan fijas. Solo se amplía si ganan el agregado y al menos tres de los cuatro bloques; los WRF del bloque actual quedan fuera del ajuste.

Los *skills* fueron `0.483168 / 0.510585 / 0.504691 / 0.483402`, frente a `0.482479 / 0.508999 / 0.505139 / 0.482890`. RMSE agregado `RH/T/U/V`: `8.87076 / 0.83954 / 1.56625 / 1.42374 → 8.85137 / 0.83916 / 1.56486 / 1.42199`. Se conserva la variante por la mejora de **0.000577231** y sus tres bloques ganados. El retroceso del 2 al 16 de junio fue **−0.000448133**.

El preset **E171** fija la referencia para las próximas comparaciones con los artefactos de E168 y las mejoras de E164, E167 y E171:

```bash
python3 -m train.mos_residual --preset e171 --data-dir ../data
```

El resultado esperado en la fila final `MOS analog + Direct + wind` es **0.49476**. El comando explícito equivalente es el de E164 con `--mos-dir outputs/e168-mos-history --zonal-wind-analogs --local-linear-analogs`. Si solo se compara un candidato MOS, `--preset e171 --mos-dir outputs/<candidato>` sustituye sus predicciones y conserva las otras opciones del control.

### E172 · Análogos del error de `V` del ensamble

Desde el 21 de abril, guardar `V_WRF − V_ensamble sin análogos` en la biblioteca de residuos de `V`. Ese ensamble incluye la calibración local MOS/GFS de E171 antes de añadir el término de análogos y las mismas redes con sus pesos fijos. En los dos bloques de arranque anteriores se conserva `V_WRF − V_MOS`. Se mantienen las distancias, las zonas, la regresión local y la intensidad efectiva de la corrección de E171. Solo cambia la respuesta histórica usada por los análogos de `V`; esta variante y E173 se evalúan por separado.

Los *skills* por bloque fueron `0.483177 / 0.510520 / 0.504730 / 0.483694`, frente a `0.483168 / 0.510585 / 0.504691 / 0.483402`. RMSE agregado `RH/T/U/V`: **`8.85137 / 0.83916 / 1.56486 / 1.42135`**; solo cambia `V`. El agregado exacto fue **0.494839952**.

La comparación se reproduce con `python3 -m train.mos_residual --preset e172 --data-dir ../data`. Usa los mismos artefactos de E171. En los bloques de arranque sin archivos de Direct ni WindSpecialist, usa el residuo MOS.

### E173 · Calibración local de `V` por fase diurna y estado del viento

Partir del `V` final de E171. Desde el bloque del 21 de abril, observar el residuo `V_WRF − V_E171` después de predecir. Por celda, ajustar ese residuo mediante regresión *ridge* sobre el `U,V` final de E171 y la primera armónica de la hora UTC (seno y coseno). Centrar predictores y respuesta usando únicamente bloques previos. Penalizar cada coeficiente con `0.5 ×` la suma de cuadrados de su predictor centrado; no aprender un intercepto. Aplicar la mitad del ajuste estimado.

Para preferir E172 o E173 frente a E171, se exige menor RMSE agregado de `V`, mayor *skill* en las 439 horas y mejoras en al menos tres de los cuatro bloques, incluidos los dos de menor *skill* (5–19 de mayo y 16 de junio–1 de julio).

Los *skills* por bloque fueron `0.483581 / 0.508845 / 0.504873 / 0.483041`. RMSE agregado `RH/T/U/V`: **`8.85137 / 0.83916 / 1.56486 / 1.42474`**. Marcó **0.494434035** en el agregado y no cumplió el criterio.

### E174 · Mayor soporte del ajuste de análogos para `V`

Se amplía de 24 a 96 el máximo de vecinos que se usan en la regresión de residuos de `V`, con la misma distancia E171, ponderación exponencial y penalización *ridge* de `0.1`. El resto continúa como en E171. Se aplica el mismo criterio que E172.

Los *skills* por bloque fueron `0.482704 / 0.509824 / 0.504515 / 0.483236`. RMSE agregado `RH/T/U/V`: **`8.85137 / 0.83916 / 1.56486 / 1.42514`**. El agregado fue **0.494385891**. Prueba en memoria.

### E175 · Evolución del viento como predictor de residuos de `V`

Los mismos 24 vecinos de E171 se eligen con la distancia original. Solo se agrega `V_GFS(t) − V_GFS(t−6h)` en la malla gruesa submuestreada al ajuste lineal local de `V`, con la misma ponderación espacial por zona. Si falta el timestamp exacto de seis horas antes, el incremento se fija en cero. Se estandariza con las desviaciones de los bloques anteriores y se escala para que este grupo tenga la mitad del peso RMS del grupo original de campos instantáneos. La corrección de `RH,T,U` y todos los modelos base permanecen fijos. Se aplica el mismo criterio que E172.

Los *skills* por bloque fueron `0.483196 / 0.510703 / 0.504709 / 0.483406`. RMSE agregado `RH/T/U/V`: **`8.85137 / 0.83916 / 1.56486 / 1.42167`**. El agregado fue **0.494801477**. Se midió en memoria de forma aislada frente a E171; no se acumuló con E172.

### Auditoría del error de E172

- **Magnitud:** E172 supera E159 en **0.001724** sobre las 439 horas. El delta de E172 frente a E171 fue **+0.000077**; un remuestreo pareado de intervalos de tres días dentro de cada bloque dio percentiles 2.5–97.5 de **−0.000127 a +0.000267**. Sirve para dimensionar la variabilidad temporal en desarrollo, sin convertir esas fechas en una prueba independiente.
- **Escala:** `U,V` aportan **62.6 %** de la suma de RMSE normalizados. En la DCT-II, las longitudes de onda de al menos 12 celdas concentran **50.0 %** del error cuadrático de `U` y **52.5 %** del de `V`. El resto corresponde a escalas menores.
- **Régimen:** el tercil alto de rapidez GFS, con umbral calculado antes de cada bloque, contiene **160/439** horas y **44.5 %** del error cuadrático de `V`. Su RMSE de `V` es **1.570** frente a **1.328** en el resto. A las 21 UTC se concentra **20.4 %** del error cuadrático de `V` en **55/439** horas.
- **Separación por hora:** a las 00 UTC, los RMSE de `U,V` de GFS interpolado son **0.36578 / 0.30352** frente a **0.59241 / 0.47445** de E172. En las otras siete horas puntuables, E172 gana en ambos componentes. Este patrón justifica probar un modelo específico de 00 UTC; los archivos oficiales no documentan si la diferencia corresponde a una reinicialización de WRF.
- **Validación:** hay **2 935** filas horarias etiquetadas entre febrero y junio. El test oficial tiene **792** entradas horarias de julio–agosto, de las que 264 son puntuables, sin WRF. Si solo mejora el viento, para llegar a 0.50 se necesita bajar ambos RMSE de viento aproximadamente **1.63 %**; para 0.60, **33.2 %**.

### E176 · Viento GFS interpolado a las 00 UTC

Sustituir `U,V` de E172 por el GFS bilineal en las 55 horas de las 00 UTC. Mantener `RH,T` y todas las predicciones de las otras siete horas puntuables. Usar el mismo criterio para todos los bloques, sin ajuste a partir de etiquetas externas.

Los *skills* por bloque fueron `0.484879 / 0.512302 / 0.506645 / 0.484448`. RMSE agregado `RH/T/U/V`: `8.85137 / 0.83916 / 1.55614 / 1.41548`. El agregado fue **0.496357118**.

### E177 · Adaptador espacial exclusivo de las 00 UTC

En cada celda WRF, tomar las nueve celdas de GFS más próximas (distancia geográfica local con longitud escalada por el coseno de la latitud). Ajustar `WRF − GFS_bilineal` por celda y variable solo con filas oficiales de las 00 UTC anteriores al corte. Para `RH,T` se usan sus dos canales GFS y para `U,V` los dos de viento. Centrar y estandarizar cada columna con el conjunto de ajuste y emplear regresión *ridge* con `λ = 0.05 × n`, sin penalizar el intercepto. Acotar `RH`. Aplicar el experto completo solo a las 00 UTC. Comparar E172, E176 y E177 sobre los mismos 439 puntos temporales, y registrar los cuatro RMSE y el resultado por bloque. E177 solo desplaza a E176 si supera su agregado y al menos tres de sus bloques.

| Medida | E172 | E176 | E177 |
|---|---:|---:|---:|
| *Skill* en 439 horas | 0.494840 | 0.496357 | **0.500092** |
| *Skill* solo a las 00 UTC (55 horas) | 0.771385 | 0.813014 | **0.904086** |
| RMSE `RH` en 439 horas | 8.85137 | 8.85137 | **8.76710** |
| RMSE `T` en 439 horas | 0.83916 | 0.83916 | **0.82180** |
| RMSE `U` en 439 horas | 1.56486 | 1.55614 | **1.55177** |
| RMSE `V` en 439 horas | 1.42135 | 1.41548 | **1.41218** |

Los cuatro bloques de E177 dieron `0.487500 / 0.516447 / 0.511967 / 0.487429`. Las **384** horas restantes reproducen los errores de E172 exactamente. Con el mismo remuestreo pareado de la auditoría, los percentiles 2.5–97.5 de la **ganancia frente a E172** fueron **+0.004425 a +0.006088**; los del *skill* absoluto fueron **0.4791–0.5198**. La mejora sobre el control es clara en desarrollo; el margen sobre **0.50** es de **0.000092** y no acredita que el umbral se sostenga en julio–agosto.

```bash
python3 -m train.mos_residual --preset e177 --data-dir ../data
```

La siguiente hipótesis es separar el final del día en el modelo de viento: usar el GFS de las 00 UTC del mismo día y su evolución hasta la hora objetivo como entradas explícitas para `U,V`, conservando el adaptador de medianoche. Se debe comparar en las mismas 439 horas y reportar por separado las 21 UTC y el tercil alto de rapidez, porque concentran el error restante. El patrón horario es descriptivo y no prueba que esas entradas reduzcan el error.

### E178 · Regresión local de viento para las 21 UTC

Predecir anomalías de `U,V` respecto de su media WRF por hora UTC. Ajustar con las filas de las 18–23 UTC anteriores al corte que tengan un GFS exacto de las 00 UTC del mismo día. Para cada celda WRF, usar `RH,T,U,V` de las cinco celdas GFS más cercanas a la hora objetivo y su diferencia con las 00 UTC. Centrar las entradas por hora de ajuste, escalarlas y usar *ridge* con `λ = 0.25 × n`. Mezclar este candidato al 25 % con E177 solo en `U,V` a las 21 UTC. Sin GFS de las 00 UTC, conservar E177.

### E179 · Kernel regional de viento para las 21 UTC

Usar las mismas filas, anomalías objetivo, hora de aplicación y mezcla que E178. En vez de un ajuste por celda, usar un kernel lineal más RBF sobre 48 modos PCA de los campos GFS estandarizados, con ponderación espacial de escala `0.6°` centrada en el dominio WRF. El RBF usa el inverso de la mediana de distancias cuadráticas entre filas de ajuste y un peso gaussiano para la diferencia de hora (`σ = 3 h`). Se usa regularización fija `1.0`. Para ambas variantes, conservar solo si mejoran el *skill* agregado y el RMSE de `V` en las 439 horas y en el tercil alto de rapidez GFS, ganan al menos tres bloques y no empeoran las dos ventanas más débiles.

| Variante | *Skill* por bloque | *Skill* agregado | RMSE `RH/T/U/V` agregado | RMSE `V` a las 21 UTC | RMSE `V` con viento alto |
|---|---|---:|---|---:|---:|
| E177 | `0.487500 / 0.516447 / 0.511967 / 0.487429` | 0.500092 | `8.76710 / 0.82180 / 1.55177 / 1.41218` | 1.81554 | 1.56600 |
| E178 | `0.487619 / 0.516626 / 0.512034 / 0.487333` | 0.500157 | `8.76710 / 0.82180 / 1.55098 / 1.41225` | 1.81599 | 1.56617 |
| E179 | `0.487651 / 0.515977 / 0.512075 / 0.487283` | 0.500016 | `8.76710 / 0.82180 / 1.55077 / 1.41360` | 1.82434 | 1.56951 |

Los 55 casos de 21 UTC tenían GFS disponible de las 00 UTC. Ninguna variante cumple el criterio de incorporación.

### E180 · Humedad nocturna en espacio de presión de vapor

Mantener el adaptador de E177 e incorporar solo un candidato de `RH` a las 00 UTC. Transformar la humedad a `log(e)` con `e = RH/100 × e_s(T)`, usando Magnus–Tetens y un mínimo de 1 % de `RH` al tomar el logaritmo. Ajustar el residuo entre WRF y GFS en ese espacio con la misma vecindad de nueve celdas y regularización de E177. Convertir a humedad relativa con la temperatura ya predicha por E177; las salidas `T,U,V` y las demás horas se conservan. Incorporar si baja `RH` agregado y mejora el *skill* de tres bloques o más, sin perder en las dos ventanas más débiles.

Los *skills* por bloque fueron `0.487310 / 0.516532 / 0.512156 / 0.487342`. RMSE agregado `RH/T/U/V`: `8.76695 / 0.82180 / 1.55177 / 1.41218`. No se incorpora.

### E181 · Trayectoria termodinámica de las primeras horas del día

Aplicar la regresión local de E178 a `RH,T` a las 03 UTC, usando para el ajuste filas de 01–06 UTC. Usar las cuatro variables GFS actuales y su diferencia con las 00 UTC, centrar la climatología y los predictores por hora utilizando solo bloques previos y mezclar la predicción al 25 % sobre E177. Se mantiene el criterio de E180; deben conservarse las mejoras de las 00 UTC.

Los *skills* por bloque fueron `0.487680 / 0.516441 / 0.512190 / 0.487300`. RMSE agregado `RH/T/U/V`: `8.76349 / 0.82155 / 1.55177 / 1.41218`. No se incorpora.

### E182 · Análogos de trayectoria para el viento de las 21 UTC

Usar las filas de 18–23 UTC y el objetivo de anomalía WRF de E178. Buscar 24 vecinos por zona en el GFS actual y sus cambios desde las 00 UTC y desde seis horas antes. Centrar las entradas por UTC y usar la distancia circular de E171; cada grupo de cambios tiene la mitad del peso RMS del campo instantáneo. Si falta alguna hora GFS, no se usa esa fila en el ajuste y se conserva E177 para consultas incompletas. Ajustar los residuos con la regresión local de E171 y mezclar un 25 % del candidato en `U,V` a las 21 UTC.

Los *skills* por bloque fueron `0.486902 / 0.515729 / 0.511474 / 0.486916`. RMSE agregado `RH/T/U/V`: `8.76710 / 0.82180 / 1.55504 / 1.41443`. RMSE de `V` a las 21 UTC **1.81554 → 1.82950**; en el tercil alto, **1.56600 → 1.57157**.

### E183 · Calibración del viento meridional por hora UTC

Estimar las pendientes por celda de `V_WRF` sobre `V_GFS` separadamente por UTC, con las mismas climatologías y las mismas filas de entrenamiento que E177. Promediar la pendiente específica 50/50 con la pendiente de todas las horas. Recalcular el ensamble con la calibración de `V` modificada, incluyendo el historial de corrección, y mantener el adaptador E177 a medianoche. Para E182 y E183 se aplica el criterio de E179.

Los *skills* por bloque fueron `0.487460 / 0.516430 / 0.511952 / 0.487420`. RMSE agregado `RH/T/U/V`: `8.76710 / 0.82180 / 1.55177 / 1.41235`. El RMSE de `V` aumentó tanto a las 21 UTC (**1.81589**) como con viento alto (**1.56627**).

### E184 · Regularización de medianoche elegida con fechas anteriores

Probar `λ/n` en `{0.005, 0.025, 0.05, 0.2}` con el adaptador lineal de E177. Dividir la segunda mitad de las fechas de ajuste de las 00 UTC en tres tramos contiguos. Para cada tramo, ajustar solo con las fechas previas a ese tramo. Elegir por variable el valor con menor error acumulado en dichos tramos y reajustar con todo el historial disponible antes del corte externo. Se mantienen la malla, el anclaje, las 55 consultas y todas las demás horas de E177.

### E185 · Términos cuadráticos de medianoche

Sobre el protocolo de E184, también permitir cuadrados de las columnas GFS estandarizadas. Centrar y escalar los términos cuadrados usando las filas de ajuste de cada corte. Permitir que cada variable seleccione el adaptador lineal o cuadrático y su penalización por el error de sus validaciones cronológicas internas. Los dos candidatos se comparan en las 439 horas y conservan solo si mejoran al menos tres bloques, incluidas las dos ventanas más débiles.

Los *skills* de E184 y E185 fueron `0.487536 / 0.516488 / 0.511937 / 0.487331`. RMSE agregado `RH/T/U/V`: `8.76761 / 0.82186 / 1.55176 / 1.41220`. Se conserva E177.

### E186 · Historial de análogos sin medianoche

Como E177 pronostica por separado a las 00 UTC, excluir esa hora de los residuos históricos que entran en la selección y regresión de análogos. Mantener la corrección acumulada que mezcla MOS y GFS calibrado, los otros ajustes y los pronósticos de medianoche. Comparar los cuatro RMSE agregados, `V` a las 21 UTC y el tercil alto de rapidez GFS. Se requiere mejora de *skill* en al menos tres bloques y en el agregado, sin retroceso de `V` agregado ni de las dos ventanas más débiles.

Los *skills* fueron `0.487651 / 0.516487 / 0.511919 / 0.487468`. RMSE agregado `RH/T/U/V`: `8.76684 / 0.82158 / 1.55171 / 1.41208`. El RMSE `V` a las 21 UTC y con viento alto subió ligeramente a **1.81561 / 1.56606**.

Se incorporó el historial filtrado al preset **E186**. El resultado reproducido es **0.500139381** (+**0.000047427** frente a E177).

```bash
python3 -m train.mos_residual --preset e186 --data-dir ../data
```

### E187 · Distancia horaria no circular para análogos

En una ablación separada a E186, sustituir `min(|Δhora|, 24 − |Δhora|)` por `|Δhora|` para escoger análogos. Esto impide que registros del inicio y final del día reciban un peso alto por proximidad horaria. Los residuos de las 00 UTC siguen en la biblioteca y se mantienen las demás variantes de E177. Aplicar el mismo criterio de E186.

Los *skills* fueron `0.487642 / 0.516456 / 0.511967 / 0.487445`. RMSE agregado `RH/T/U/V`: `8.76607 / 0.82168 / 1.55162 / 1.41214`. El RMSE `V` a las 21 UTC y con viento alto se redujo ligeramente a **1.81531 / 1.56590**.

### E188 · Análogos dentro del ciclo diario

Combinar E186 y E187 manteniendo todos los modelos de E177, incluida la rama de medianoche. Para preferir E188, debe cumplir el criterio de E186, superar el agregado de ambas ablaciones y reducir el RMSE de `V` de E177 tanto a las 21 UTC como con viento alto.

E188 reprodujo los *skills* y los cuatro RMSE de E186, tanto en las 439 horas como en el subconjunto de 21 UTC y de viento alto. Se conserva E186.

### E189 · Reconstrucción supervisada del detalle local del viento

En las filas anteriores al corte, descomponer `U,V` con DCT-II ortonormal, separando longitudes de onda `≥12` y `<12` celdas WRF. Ajustar por celda las anomalías de la banda fina respecto de su climatología por hora UTC. Las entradas son `RH,T,U,V` GFS interpolados, el cambio de `U,V` en seis horas exactas, sus cuatro derivadas espaciales y el flujo de gran escala. Este último se toma del WRF histórico durante el ajuste y del pronóstico de E186 al evaluar. Si falta el rezago de GFS, la tendencia es cero. Se estandarizan las entradas con el conjunto de ajuste y se agregan sus cuadrados e interacciones con seno/coseno de la hora UTC. Se ajusta *ridge* con `λ = 0.15 × n`, solo con horas distintas de las 00 UTC. En la consulta se vuelve a proyectar el resultado sobre la banda fina y se promedia 50/50 con el detalle de E186; se preservan los modos grandes, `RH,T` y las predicciones de las 00 UTC. Solo se incorpora si sube el *skill* agregado y mejoran al menos tres bloques, sin una regresión del RMSE de viento agregado.

Los *skills* fueron `0.486049 / 0.513510 / 0.510784 / 0.485502`. RMSE agregado `RH/T/U/V`: `8.76684 / 0.82158 / 1.56144 / 1.42027`; el RMSE fino de `U,V` subió de `1.17790 / 1.04304` a `1.19252 / 1.05569`.

### E190 · Reconstrucción del detalle a partir de GFS

Repetir E189 omitiendo las dos entradas del flujo de gran escala WRF/E186. El resto se conserva. Esta variante elimina la diferencia de calidad entre el flujo observado durante el ajuste y el estimado durante la evaluación.

Los *skills* fueron `0.485800 / 0.512229 / 0.509985 / 0.484374`. RMSE agregado `RH/T/U/V`: `8.76684 / 0.82158 / 1.56648 / 1.42342`; el RMSE fino de `U,V` subió a `1.20006 / 1.06053`.

### E191 · Downscaler convolucional condicionado al ciclo diario

La red estima el residuo respecto del GFS interpolado de las 00 UTC más la evolución media WRF de cada hora, aprendida antes del corte. Consume GFS actual, cambios desde medianoche y desde 3 y 6 h antes, media GFS del día hasta la consulta, elevación y sus pendientes, y hora UTC. Una rama convolucional a resolución completa aprende detalles; otra a mitad de resolución amplía el contexto. Se aprende de las cuatro variables. Se reservan los 10 días anteriores al corte externo para elegir época, con un día de separación; luego se reentrena sobre todas las filas previas por esa cantidad de épocas. Las consultas sin GFS exacto de medianoche y todas las de las 00 UTC conservan E186. Se evalúa la mezcla fija al 25 % en 5–19 de mayo y 16 de junio–1 de julio (223 horas) contra E186. Para ampliar se exige que ambos bloques mejoren y que el agregado pareado suba al menos **0.002**.

```bash
python3 -m train.mos_residual --preset e186 --data-dir ../data \
  --score-starts 2024050500 2024061600 --prediction-dir outputs/e186-aligned-pilot
python3 -m train.cycle_downscaler --data-dir ../data --output-dir outputs/e191-cycle \
  --block-start 2024050500 2024061600
```

Los archivos E191 contienen `times`, `predictions` y `available`. Comparar solo con los UTC alineados de E186; usar el candidato al 25 % donde `available` sea verdadero y conservar E186 en las demás fechas.

El corte interno eligió **12 / 15** épocas. En los dos bloques, la mezcla dio `0.476213 / 0.475427` frente a `0.487651 / 0.487468`. El candidato con el adaptador E186 a las 00 UTC obtuvo **0.383469**; la mezcla obtuvo **0.475745** frente a **0.487499**. RMSE agregado `RH/T/U/V`: `8.49827 / 0.84133 / 1.59041 / 1.48960 → 8.74148 / 0.87234 / 1.61951 / 1.51369`. No se amplía.

### E192 · Transferencia local con contexto de dos medianoches

Para cada hora distinta de las 00 UTC, tomar el GFS de las 00 UTC del día actual y del siguiente, cuando ambas filas existen y el segundo timestamp está antes del fin del bloque. En entrenamiento se exige que ambas estén antes del corte externo. Construir un anclaje interpolando los dos mapas GFS según la fracción del día. El modelo predice `WRF − anclaje`: aprende su climatología horaria previa y un ajuste lineal por celda con GFS actual, diferencia entre las dos medianoches, diferencia del GFS actual respecto del anclaje y tendencias a ±3 h dentro del intervalo. Se usan las cinco celdas GFS más próximas y se estandarizan las entradas por hora con filas del ajuste. El *ridge* usa `λ = 0.2 × n`. Al evaluar se mezcla al 25 % con E186 en las cuatro variables fuera de medianoche. Cuando falta contexto se conserva E186. Es una prueba histórica con GFS de toda la ventana disponible, no un pronóstico operativo.

### E193 · Kernel regional de trayectoria entre medianoches

Conservar el anclaje, las fechas, entradas, máscara y mezcla de E192. Ajustar un kernel regional lineal más RBF con hasta 48 componentes PCA sobre las 8 horas puntuables del historial, excepto las 00 UTC. Usar la mediana de las distancias cuadráticas del ajuste para escalar el RBF, una gaussiana de `σ = 3 h` sobre la distancia horaria lineal y regularización `1.0`. Se adopta cualquiera de las dos variantes solo si mejora el agregado al menos **0.002** y gana en tres de los cuatro bloques.

Las variantes se aplicaron en **342/439** horas con contexto. E192 dio `0.486218 / 0.513325 / 0.511969 / 0.485711` y RMSE `RH/T/U/V` agregado `8.73484 / 0.82440 / 1.55980 / 1.41836`. E193 dio `0.482590 / 0.509096 / 0.509273 / 0.483802` y RMSE `8.80759 / 0.83416 / 1.56520 / 1.42440`. Ambas se descartan.

### E194 · Corrección supervisada sobre el ensamble fuera de muestra

Exportar E186 desde el 21 de abril y, para cada bloque evaluado, aprender `WRF − E186` solo de bloques anteriores de la exportación. Para cada variable usar la anomalía de E186 respecto de la climatología WRF de su corte, los desacuerdos con MOS, Direct, GFS interpolado y WindSpecialist (este último solo en viento), la diferencia de E186 con su media espacial de `3×3`, diferencias del pronóstico E186 a ±3 h cuando hay timestamps exactos dentro del bloque y dos armónicas UTC. Se ajustan esas entradas lineales mediante *ridge* con `λ = 0.5 × n` e intercepto, con escalado aprendido en el historial previo. Se promedian un ajuste global y el ajuste de cada una de 15 zonas WRF; se aplica la mitad del residuo estimado y se acota `RH`. Se conserva la rama de las 00 UTC. Para incorporar se exige **+0.002** en el agregado y mejora en al menos tres de los cuatro bloques.

Los *skills* fueron `0.488791 / 0.519185 / 0.510508 / 0.489196`. RMSE agregado `RH/T/U/V`: `8.76684 / 0.82158 / 1.55171 / 1.41208 → 8.82705 / 0.81603 / 1.54665 / 1.40817`. La mejora del *skill* agregado es **+0.001019** frente a E186. No cumple el criterio de incorporación.

```bash
python3 -m train.mos_residual --preset e186 --data-dir ../data \
  --score-starts 2024042100 2024050500 2024051900 2024060200 2024061600 \
  --prediction-dir outputs/e186-aligned
python3 -m train.ensemble_residual --preset e194 --data-dir ../data --ensemble-dir outputs/e186-aligned
```

El primer comando exporta 518 horas. El segundo usa las 79 horas de abril como historial y compara las mismas 439 horas del control; no se deben comparar sus agregados directamente.

### E195 · Fuerza calibrada por variable y escala

Separar el residuo estimado por E194 mediante DCT-II en las dos bandas de E189. En cada banda y variable estimar el peso de mínimos cuadrados usando únicamente las parejas `(residuo estimado fuera de muestra, WRF − E186)` de bloques terminados. Acotar el peso a `[0, 1]` y promediarlo 50/50 con `0.5`; al no tener aún parejas se usa `0.5`. La primera corrección solo aprende del pronóstico E186 de abril y se aplica en mayo, sin consultar etiquetas del bloque que puntúa. Se conserva el criterio de E194.

Los *skills* fueron `0.488791 / 0.517462 / 0.509613 / 0.489856`; RMSE agregado `RH/T/U/V`: `8.84858 / 0.81671 / 1.54594 / 1.41005`.

### E196 · Corrección conjunta de vapor y temperatura

Conservar los ajustes E194 de `T,U,V`. Solo para `RH`, aprender la diferencia `log(e_WRF) − log(e_E186)` con `e` definido como en E180. Aplicar la mitad del residuo estimado sobre `log(e_E186)` y convertir a `RH` con la temperatura corregida por E194. Se conservan el modelo de regresión, los predictores, el historial y el criterio de E194. E195 y E196 son ablaciones separadas.

Los *skills* fueron `0.488589 / 0.518745 / 0.511447 / 0.488542`; RMSE agregado `RH/T/U/V`: `8.83529 / 0.81603 / 1.54665 / 1.40817`.

### E197–E199 · Trayectoria diaria GFS y errores entre días

Comparar tres recetas fijas contra E194 en las mismas 439 horas, conservando las 00 UTC. E197 aprende mapas de `WRF − GFS` con un kernel por zona que combina el GFS local actual, su cambio en seis horas, el estado de medianoche y el promedio de ocho estados del mismo día. Los estados faltantes se reemplazan por el GFS disponible más próximo del mismo día. La similitud considera también hora UTC y distancia entre fechas. Se mezcla al 35 % con E194. E198 usa el mismo kernel sobre los residuos de E186 desde el 21 de abril, con media por hora y mayor regularización para el historial corto; reemplaza el 35 % de la corrección de E194. E199 prueba si el término medio de la corrección E194 se transfiere entre bloques: elimina su promedio espacial y temporal por variable del bloque pronosticado, conservando las variaciones del pronóstico. Este centrado usa solo salidas del modelo. Los tres son candidatos por separado; las etiquetas de cada bloque se abren para la métrica y pasan al historial después del pronóstico. Por pedido del equipo se selecciona el mayor agregado de desarrollo, incluso con una mejora menor a 0.002.

E197 obtuvo **0.501437** (2/4 contra E194), E198 **0.496250** y E199 **0.501241**. El nuevo kernel directo bajó el RMSE de humedad a `8.72358`, pero subió ambos RMSE de viento. El ajuste del kernel sobre residuos de E186 fue inestable con el historial corto.

### E200–E202 · Mezcla aprendida y transferencia local por hora

E200 combina la predicción directa del kernel de E197 con E194 usando un peso por variable estimado de las diferencias entre pronósticos y observaciones de **bloques anteriores**. Se inicia con E186 en abril, cuando aún no se puede calcular E194. Mínimos cuadrados acotados a `[0, 1]`, con 20 % de contracción hacia `0.35`. E201 sustituye el kernel directo por un modelo con anclaje lineal local de GFS por hora, ajustado antes del bloque; el kernel aprende solo lo que queda tras el anclaje. Se añade al ajuste una covarianza de errores dentro del día y una rama de similitud meteorológica específica por familia (`RH,T` o `U,V`). E202 usa ambos expertos en partes iguales antes de la ponderación histórica. Las tres recetas mantienen el pronóstico de medianoche y se evalúan sin cambiar pesos a la vista de sus cuatro resultados.

Los tres ganaron los cuatro bloques contra E194: **0.502983** (E200), **0.503672** (E201) y **0.504008486** (E202). E202 redujo los cuatro RMSE agregados a `8.68422 / 0.81120 / 1.54292 / 1.40391`.

### E203–E204 · Más etiquetas horarias y memoria de la superficie

E203 mantiene los dos expertos y la mezcla de E202, pero aprende también de las horas intermedias anteriores al corte. Se incluyen todas las horas de 01 a 23 UTC; se multiplica por tres la regularización diagonal de los kernels para mantener aproximadamente el peso relativo de un día. La climatología y la transferencia local se calculan por hora exacta. E204 mantiene las filas de E202 y añade dos descriptores al kernel: el promedio GFS de los días previos disponibles en los últimos siete días calendario y la diferencia del GFS actual respecto del promedio de sus vecinos a ±1 h dentro del día. Cada descriptor nuevo recibe 15 % y los cuatro anteriores, en conjunto, 70 %. Se usa el promedio del día actual si no hay días previos. Se mantienen las cuatro variables, la rama de medianoche y el mismo ajuste histórico de pesos por variable.

| Bloque UTC de 2024 (fin excluido) | Horas | E194 | E203 | RH (pp) | T (K) | U (m/s) | V (m/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5–19 may | 111 | 0.488791 | 0.493391 | 8.23892 | 0.85544 | 1.59373 | 1.44490 |
| 19 may–2 jun | 104 | 0.519185 | 0.521915 | 9.23989 | 0.76195 | 1.49394 | 1.29661 |
| 2–16 jun | 112 | 0.510508 | 0.514269 | 8.72130 | 0.81041 | 1.50694 | 1.34404 |
| 16 jun–1 jul | 112 | 0.489196 | 0.491209 | 8.50169 | 0.80969 | 1.56561 | 1.50966 |
| **Agregado** | **439** | **0.501158284** | **0.504417361** | **8.67376** | **0.81079** | **1.54132** | **1.40302** |

E203 gana **+0.003259** sobre E194 y **+0.004278** sobre E186. Frente a E202 gana tres bloques pero pierde `0.000154` en el último. Frente a E194 sube ligeramente el RMSE de `V` en ese último bloque (`1.50837 → 1.50966`). Las 55 predicciones de medianoche conservan el control. El viento representa **62.94 %** del RMSE normalizado total; llegar a 0.60 requiere reducir el promedio normalizado otro **19.29 %**. E204 obtuvo `0.491843 / 0.521224 / 0.511442 / 0.492387`; global `0.503449125`, RMSE `8.71943 / 0.81222 / 1.54361 / 1.40412`.

```bash
python3 -m train.ensemble_residual --preset e203 --data-dir ../data --prediction-dir outputs/e203-aligned
```

El comando selecciona E203 explícitamente; `--preset e202` y `--preset e204` reproducen las dos comparaciones. Los `.npz` exportados contienen los pronósticos históricos y sus timestamps; el *skill* se calcula con los denominadores oficiales después de acumular los errores de las 439 horas.

### E205–E206 · Transferencia de estado entre mapas WRF

Aprender de pares oficiales de mapas WRF separados exactamente por tres horas dentro del mismo día anterior al corte. Una regresión por celda usa el mapa previo (las cuatro variables, localmente y suavizado), el GFS actual, su incremento en tres horas y modos regionales del GFS y del mapa WRF previo. Las entradas y el objetivo se centran por hora UTC con datos de ajuste; las pendientes combinan un ajuste compartido entre horas con otro específico de la hora de consulta. En el bloque evaluado el mapa previo es siempre un **pronóstico E203**, nunca WRF observado. E205 usa la transición hacia adelante; E206 promedia la transición hacia adelante y su equivalente hacia atrás cuando existen ambas. Cada variante pesa 25 % frente a E203; sin mapas disponibles o a medianoche se conserva E203. No se mezclan los resultados por variable después de medir.

E205 obtuvo `0.491957 / 0.518950 / 0.513255 / 0.488035`; agregado **0.502242800**, RMSE `8.69881 / 0.81708 / 1.54771 / 1.40778`. E206 obtuvo `0.492019 / 0.519208 / 0.513467 / 0.488337`; agregado **0.502456225**, RMSE `8.68091 / 0.81709 / 1.54706 / 1.40796`. Ambos pierden los cuatro bloques frente a E203.

### E203 · Envío de julio–agosto y resultado público

Kaggle calificó el envío **59452019** (`submission_e203.csv`) con **0.50480** en el tablero público. Superó por **0.01399** el anterior mejor puntaje de AlpaCoin (**0.49081**) y quedó **0.00038** por encima de la validación local (**0.50442**). La distancia al objetivo de **0.60** es **0.09520**. El archivo validado contiene 646 800 filas; su SHA-256 figura en `outputs/e203-kaggle/manifest.json`.

El 6 de diciembre el equipo autorizó un envío de E203. Antes del envío, Kaggle mostraba **0.49081** como mejor puntaje público de AlpaCoin. Se mantiene la receta de desarrollo. Para la inferencia final se usa el historial WRF oficial anterior a julio; el tramo de predicción solo contiene GFS. Se reconstruyó el MOS de los cinco bloques previos combinando las cuatro ramas y se obtuvo diferencia máxima cero frente a los artefactos E168. Como prueba de la ruta completa de inferencia del ensamble, se retiraron todas las etiquetas del 16–30 de junio: con los pronósticos base de ese corte se reprodujeron exactamente los **112** mapas horarios de E203 ya medidos (diferencia máxima `0.0`). El procedimiento para generar el CSV figura en el [README](README.md#referencia-pública-e203).

### E207–E234 · Objetivo de skill superior a 0.54

Se midieron 28 candidatos con los mismos cuatro cortes cronológicos. Cada ajuste de la trayectoria y del estado inicial recibe solo WRF anterior al corte. Los pesos del ensamble se actualizan después de emitir el pronóstico del bloque. Todos los datos meteorológicos proceden de los archivos oficiales. Se conserva por separado el envío público E203.

| Bloque UTC de 2024 (fin excluido) | Horas | E203 | E232 | RMSE RH | RMSE T | RMSE U | RMSE V |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5–19 may | 111 | 0.493391 | 0.494757 | 8.1606 | 0.8529 | 1.5924 | 1.4436 |
| 19 may–2 jun | 104 | 0.521915 | 0.524507 | 8.9538 | 0.7596 | 1.4916 | 1.3028 |
| 2–16 jun | 112 | 0.514269 | 0.516573 | 8.6421 | 0.8052 | 1.5045 | 1.3385 |
| 16 jun–1 jul | 112 | 0.491209 | 0.492540 | 8.6026 | 0.8038 | 1.5583 | 1.5019 |
| **Agregado** | **439** | **0.504417361** | **0.506358737** | **8.58870** | **0.80675** | **1.53794** | **1.40054** |

Los RMSE corresponden a E232. Para E203 fueron `8.67376 / 0.81079 / 1.54132 / 1.40302` en el agregado. La mejora de *skill* es **+0.001941377**. En 2 000 remuestreos pareados de tramos circulares de tres fechas dentro de cada bloque (semilla 232), los percentiles 2.5–97.5 de la diferencia fueron **+0.00103 a +0.00294**. Son datos de desarrollo reutilizados para seleccionar candidatos; el intervalo no estima el puntaje público.

**Qué funcionó.** E232 aprende a reconocer en el GFS patrones del error histórico `WRF − GFS` por zona y hora. Usa promedios de cuadrantes, dispersión y seis modos espaciales por variable para describir esos errores; durante la predicción infiere los descriptores a partir del GFS. Distingue el promedio diario de la variación dentro del día y aprende pesos distintos para las escalas espaciales grandes y pequeñas. A medianoche incorpora los cambios GFS a 1, 3 y 6 h dentro del mismo día. La comparación supone que el GFS del período está disponible, como en el test de la competencia.

**Qué se descartó.** Los dos kernels de contexto sinóptico (E207–208), las correcciones por errores recientes (E209–210), las respuestas locales por terreno (E211–212), la reponderación de los miembros (E213–214) y la red con salida por tesela (E215–216) no superaron E203. La mejor variante de medianoche aislada llegó a **0.504504**; las de historial corto o covarianza estacional (E219–221) retrocedieron. Separar las escalas y sumar el cambio de medianoche llegó a **0.504643** (E225). Aprender el sesgo regional llevó a **0.505801** (E228), condicionar por fase a **0.506018** (E229) y añadir los modos espaciales a **0.506346** (E231). Ajustar el ruido por hora dio E232. Proyectar las entradas en frecuencias espaciales o estimar los descriptores por grupos excluidos dio **0.505463 / 0.504313** (E233–234).

`outputs/synoptic/comparison.csv` contiene las métricas por bloque y agregadas de los 28 candidatos y el control; `outputs/synoptic/recipes-e207-e234.zip` conserva el código experimental. El CSV oficial de E232 se validó contra los **646 800 IDs** de la muestra. Archivo: `outputs/e232-kaggle/submission_e232.csv`; SHA-256: `3a71f675c272c0944529f912b93427da8fa1a05210cfc01d94e641660aba4f29`.

El 6 de diciembre, Kaggle calificó el envío **59454570** de E232 con **0.50700** en el tablero público: **+0.00220** frente al envío E203 (`59452019`, **0.50480**). Quedó a **0.03300** de 0.54.

### E250 · Estado regional condicionado por la secuencia GFS

**Kaggle: 0.51513 público**, envío `59462164`, estado `COMPLETE`. Se usó un único envío nuevo. La mejora frente a E232 (`0.50700`) fue **+0.00813**; faltaron **0.02487** para igualar 0.54. El CSV de 646 800 filas tiene SHA-256 `8c2a4673a1fe7ca9962f8db1262856918fbfd18bdbd7749e3eab27cddf1b4285`. En la prueba con junio como test sin etiquetas, los 112 mapas de E250 coincidieron exactamente con el replay de ese bloque.

En las mismas 439 horas, **E250 alcanzó 0.512070232**, frente a **0.506358737** de E232. El mayor avance se dio en la última ventana de junio. Las 21 UTC siguieron siendo la hora más difícil: `0.41827 → 0.42388`. Las 00 UTC conservaron E232 (`0.90598`).

| Bloque UTC de 2024 (fin excluido) | Horas | E232 | E250 | RMSE RH (%) | T (K) | U (m/s) | V (m/s) |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5–19 may | 111 | 0.494757 | 0.499229 | 8.10837 | 0.83105 | 1.59529 | 1.43033 |
| 19 may–2 jun | 104 | 0.524507 | 0.527356 | 8.93929 | 0.74586 | 1.48307 | 1.30067 |
| 2–16 jun | 112 | 0.516573 | 0.524150 | 8.47569 | 0.78420 | 1.48614 | 1.32445 |
| 16 jun–1 jul | 112 | 0.492540 | 0.500265 | 8.33938 | 0.78402 | 1.54308 | 1.49091 |
| **Agregado E250** | **439** | | **0.512070** | **8.46315** | **0.78748** | **1.52823** | **1.39021** |
| Agregado E232 | 439 | 0.506359 | | 8.58870 | 0.80675 | 1.53794 | 1.40054 |

**Qué cambió.** Se estimó la dinámica conjunta de los modos espaciales de GFS y WRF con datos anteriores a cada corte. En inferencia se observa solo GFS. El predictor regional usa direcciones del GFS que coinciden en su respuesta WRF entre dos grupos de días. El local incluye la tendencia de los cuatro campos corregida por advección. Ambos promedian un ajuste general y otro que distingue días más secos y de mayor amplitud térmica. E250 incorpora esos mapas a E232 con pesos por escala estimados tras cada bloque; la primera ventana de abril usa E186 para inicializar los pesos y no se puntúa.

**Selección.** Un kernel de transporte no mejoró E232. La mezcla fija del primer modelo de estado con E232 alcanzó `0.509312`; con regularización de las observaciones y selección de modos regionales llegó a `0.510196`. El ensamble por escalas con continuidad entre días alcanzó `0.511981`; promediar además los ajustes por régimen produjo E250. Los cuatro cortes se reutilizaron para elegir la receta. En 2 000 remuestreos pareados de tres fechas consecutivas por bloque (circulares, semilla 250), el intervalo descriptivo de la ganancia fue `+0.00407 a +0.00729`: no es una predicción del tablero.

### Y01–Y05 · Ajustes de la capa de mezcla de E250 (rama `mejora/y-viento-21utc`)

**Infraestructura.** `train/y_cache_experts.py` calcula una sola vez los cuatro expertos de `cycle_experts` por periodo (incluido el test oficial) y los guarda en `outputs/y-cache/experts/` (~40 min). `train/y_blend.py` reproduce la capa `ScaleBlend` desde esa caché en ~4 s y verifica el control: **E250 = 0.512070** en las mismas 439 horas, idéntico a `predict_cycle`. Skill de E250 por hora UTC: 00 `0.906`, 03 `0.535`, 06 `0.478`, 09 `0.451`, 12 `0.456`, 15 `0.517`, 18 `0.515`, 21 `0.424`.

| ID | Cambio (todo lo demás igual a E250) | Mejor resultado (439 h) | Decisión |
|---|---|---|---|
| Y01 | Penalización ridge de `ScaleBlend` (0.05–0.25) y encogimiento hacia el prior (`mix` 0.6–1.0, E250 = 0.75) | `mix=0.6`: **+0.000053** (3/4) | No promover: dentro del ruido. Menos encogimiento empeora. |
| Y02 | Peso interno de cada par de expertos (0.3/0.7 en lugar de 0.5) | **−0.000001** | Descartar: el 50/50 ya es óptimo. |
| Y03 | `ScaleBlend` separado por grupos de horas UTC (21 sola, dos mitades, cuatro grupos), con y sin 50 % del global | cuatro grupos + 50 % global: **+0.000113** (4/4); 21 UTC `0.42388 → 0.42415` | No promover: mejora consistente pero de magnitud despreciable. |
| Y04 | Ganancia por variable (y por hora) sobre la corrección `E250 − base`, aprendida de bloques previos | **−0.000357** en el mejor caso | Descartar: amplificar o atenuar la corrección empeora. |
| Y05 | Restar el error medio pasado por celda (y por hora), con y sin decaimiento | **−0.000712** en el mejor caso; empeora 2–3 de 4 bloques | Descartar: el sesgo residual de E250 no persiste entre bloques. |

**Conclusión.** La capa de mezcla de E250 está saturada: ningún ajuste supera +0.00012, muy por debajo del umbral de +0.002 para justificar un envío. Las 21 UTC no mejoran con pesos propios. Una ganancia real requiere información nueva (otro experto o miembro base), no reponderar los existentes. No se consumieron envíos de Kaggle.

### Y10 · U-Net residual independiente mezclada con E250

**Modelo.** U-Net de 4 niveles (ancho 48) entrenada en Kaggle (GPU T4, 33 min) con `train/y_unet_kaggle.ipynb`. Predice el residual `WRF − GFS interpolado − sesgo medio por celda y hora UTC`. Entradas: GFS interpolado en `t−24, −12, −6, −3…+3, +6, +12` h, promedios GFS de `[t−72, t]`, `[t−24, t]` y `[t, t+24]`, sesgo horario, relieve, latitud, longitud y hora. Pérdida: MSE ponderado por `1/RMSE_clim²` de Kaggle. 40 épocas, OneCycle, EMA y 3 semillas promediadas. Se reentrena por bloque solo con horas anteriores a su inicio. Solo data oficial.

**U-Net sola:** **0.47130** en las 439 horas (E250: 0.51207). Por bloque: 5–19 may `0.45110`, 19 may–2 jun `0.47862`, 2–16 jun `0.48089`, 16 jun–1 jul `0.47640` (abril, no puntuado: `0.52704`).

**Mezcla** (`python -m train.y_blend --variant nnmix`): `E250 + w·(U-Net − E250)` solo en las horas ≠ 00 UTC, con `w` por variable aprendido únicamente de bloques anteriores (25 % hacia 0.3). Pesos aprendidos estables entre **0.13 y 0.29**.

| Variante | Skill 439 h | Δ vs E250 | Bloques ganados | 21 UTC |
|---|---:|---:|---:|---:|
| E250 (control) | 0.512070 | — | — | 0.42388 |
| Peso automático (secuencial) | **0.514152** | **+0.002081** | 3/4 | 0.42675 |
| Peso fijo 0.1 | 0.513814 | +0.001743 | 4/4 | 0.42610 |
| Peso fijo 0.2 (retrospectivo) | 0.514259 | +0.002189 | 3/4 | 0.42680 |

Bajan los RMSE agregados de `RH`, `T`, `U` y `V` (`8.3902 / 0.7867 / 1.5220 / 1.3845` con el peso automático). Pierde levemente solo en 5–19 may (−0.0008).

**Decisión.** Primera fuente nueva que mejora E250 de forma consistente, aunque la ganancia está justo en el umbral de +0.002. No se envía todavía: se entrena Y11 (5 semillas, 50 épocas, peso por antigüedad con vida media de 45 días) para fortalecer la U-Net antes de decidir. Predicciones en `outputs/y-unet/` (fuera de Git). No se consumieron envíos de Kaggle.

### Y11–Y12 · U-Net reforzada y anclaje al reinicio diario del WRF

**Y11** (`train/y_unet11_kaggle.ipynb`, 66 min en T4): Y10 con 5 semillas, 50 épocas y peso por antigüedad de cada muestra (vida media 45 días). **U-Net sola: 0.47839** en 439 h (Y10: 0.47130); mejoró los cinco bloques (abril `0.53302`, 5–19 may `0.46389`, 19 may–2 jun `0.48275`, 2–16 jun `0.48726`, 16 jun–1 jul `0.48109`).

| Mezcla con E250 (peso automático, 25 % hacia 0.3) | Skill 439 h | Δ vs E250 | Bloques ganados |
|---|---:|---:|---:|
| Y10 | 0.514152 | +0.002081 | 3/4 |
| **Y11** | **0.514928** | **+0.002858** | **4/4** (`+0.0010 / +0.0033 / +0.0016 / +0.0055`) |
| Promedio Y10 + Y11 | 0.514820 | +0.002750 | 4/4 |

RMSE agregado de la mezcla con Y11: `8.37796 / 0.78579 / 1.51950 / 1.38188`. Por hora UTC mejora todas las horas distintas de 00 (21 UTC: `0.42388 → 0.42687`).

**Diagnóstico del reinicio diario.** El cambio horario medio de WRF se dispara a las 00 UTC (`|ΔRH|` 5.6 → 12.1 %, `|ΔT|` 1.18 → 2.21 K): cada día es una simulación independiente iniciada a las 00 UTC. **Y12** probó explotarlo en la U-Net (prueba corta en CPU, bloque 16 jun–1 jul, 6 épocas): solo las 24 horas GFS del mismo día dio `0.37885` y el híbrido Y11 + GFS de 00 UTC + hora *one-hot* `0.38528`, frente a `0.38704` de Y11 en las mismas condiciones. Descartado: las horas GFS del día anterior sí aportan.

**CSV del test (no enviado).** `python -m train.y_blend --variant nnmix --set nn_dir=outputs/y-unet11 shrink=0.25 --official-test --run-dir outputs/y11-mix-test` genera `submission_nnmix.csv`, validado (646 800 filas; las 80 850 filas de 00 UTC son idénticas a E250). El exportador reproduce exactamente el SHA-256 de E232; el CSV de E250 regenerado en Linux difiere del SHA de la bitácora, probablemente por redondeo numérico de los expertos en otra plataforma (en desarrollo el *skill* coincide a 1e-7). Pendiente comparar contra el `submission_e250.csv` original.

**Decisión.** Candidato a envío: E250 + Y11, **+0.0029 local, 4/4 bloques**. Coordinar con el equipo antes de usar un envío.

### Y11 · Envío a Kaggle y resultado público

**Kaggle: 0.51764 público**, envío `59510685` (`submission_nnmix.csv`, 7 dic 2026), estado `COMPLETE`. Mejora de **+0.00251** frente a E250 (`0.51513`), en línea con la ganancia local (**+0.00286** en 439 horas). El público siguió a la validación local, como en E203, E232 y E250. SHA-256 del CSV: `1212d36208ec53b15c8455012f10e9e7508db70c6c4ba719cedf2493912f0bf8`. Se usó un único envío.

### E260 · Estado físico solapado, 00 UTC físico y ensamble neuronal sinóptico-topográfico de 3 arquitecturas

**Kaggle: 0.52304 público**, envío `59559846` (`submission_e260.csv`, 8 dic 2026), estado `COMPLETE` — puesto **#9** en el tablero público. Se realizó un único envío autorizado. Mejora de **+0.00791** frente a E250 (`0.51513`) y **+0.00307** frente a Y17 (`0.51997`, envío `59551360` en la rama `feat/y17-e250-experts`). El CSV de 646 800 filas pasó `train/check_submission.py` con SHA-256 `8e8b4aef940578396f65a436494e594d31eb378223354993ca55c23e6d4a9929`.

En las mismas 439 horas de validación cronológica estricta (WRF estrictamente anterior al inicio de cada bloque y contexto GFS `< fin` del bloque), **E260 alcanzó 0.517939**, frente a **0.512070** de E250 (**+0.005869**, 4/4 bloques y 8/8 horas UTC) y **0.517534** de Y17. El mayor avance volvió a darse en la última ventana de junio, la más próxima a la estación seca de julio–agosto (`0.500265 → 0.510820`, **+0.010555**). En 2 000 remuestreos pareados circulares de tres fechas consecutivas por bloque (semilla 260), el intervalo descriptivo 95 % de la ganancia sobre E250 fue **`+0.00456 a +0.00727`** (`P > 0 = 100 %`).

| Bloque UTC de 2024 (fin excluido) | Horas | E250 | Física pura (`MegaState+00z`) | **E260** | RMSE RH (%) | T (K) | U (m/s) | V (m/s) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5–19 may | 111 | 0.499229 | 0.502370 | **0.502591** | 7.9444 | 0.8245 | 1.5885 | 1.4276 |
| 19 may–2 jun | 104 | 0.527356 | 0.529190 | **0.533041** | 8.6916 | 0.7344 | 1.4740 | 1.2922 |
| 2–16 jun | 112 | 0.524150 | 0.526290 | **0.527904** | 8.3071 | 0.7790 | 1.4804 | 1.3167 |
| 16 jun–1 jul | 112 | 0.500265 | 0.504730 | **0.510820** | 8.0183 | 0.7650 | 1.5226 | 1.4644 |
| **Agregado E260** | **439** | **0.512070** | **0.515025** | **0.517939** | **8.23791** | **0.77706** | **1.51767** | **1.37852** |

Skill de E260 por hora UTC (vs E250): `00` **0.91015** (`0.90598`), `03` **0.54090** (`0.53532`), `06` **0.48495** (`0.47819`), `09` **0.45853** (`0.45116`), `12` **0.46090** (`0.45597`), `15` **0.52238** (`0.51668`), `18` **0.52222** (`0.51499`), `21` **0.42917** (`0.42388`).

**Qué cambió.**
1. **Expertos de espacio de estados sin bordes duros y física ampliada** (`train/state_experts.py`): se reemplazaron las divisiones rígidas 5×3 por mosaicos solapados con ventana cosenoidal suave (`overlap` y `overlap_fine`), se incorporaron canales físicos faltantes en GFS (vorticidad real, presión de vapor por Clausius-Clapeyron, gradientes horizontales de `T` y `RH`, régimen de flujo zonal del este), se separaron los subespacios WRF termodinámicos (`RH, T`) de los de viento (`U, V`) y por variable (`var_split`), y se combinaron con expertos agudos de menor ruido de observación (`0.20/0.25`) y particiones diversas (`4×2`, `7×4`, desplazadas). Solo la pata física + `midnight_v2` (sin redes) alcanzó **0.515025** (+0.002955 sobre E250).
2. **Especialista físico de 00 UTC** (`train/midnight_expert.py`): regresión ridge ponderada por recencia (`hl=22 d`) con presión de vapor y tendencias bilaterales (`-3, -1, +1, +3, +6 h`) alrededor de las 00 UTC; junto con el ensamble neuronal llevó 00 UTC de `0.90598` a **0.91015**.
3. **Ensamble neuronal sinóptico-topográfico de 3 arquitecturas** (`train/st_unet.py`, 7 modelos en total sobre MPS): a diferencia de las U-Nets previas (solo GFS interpolado), las tres arquitecturas integran un codificador CNN sobre la grilla sinóptica completa GFS `17×13` (proyectado bilinealmente con exactitud matricial + modulación FiLM), geometría del terreno a 3 km (`dem`, pendientes, TPI 3/9, laplaciano, forzamiento orográfico `u·∂z/∂x + v·∂z/∂y`, viento paralelo a ladera), embeddings aprendidos por celda, contexto horario `[-24..+24 h]` + ancla de 00 UTC y pérdida alineada con el *skill* de Kaggle. Las 7 redes (`ClassicPhysUNet` ×3: `0.47933`, `DualStreamResUNet` ×2: `0.47783`, `ConvNeXtASPPUNet` ×2 con cabezales separados termo/viento: `0.48126`) lograron **0.49107** solas en 439 h (**0.49137** balanceadas 1/3 por arquitectura, +0.0130 sobre las 5 semillas de Y11).
4. **Mezcla cronológica conjunta por bandas DCT** (`train/meta_blend.py`, `train/predict_e260.py`): `MultiScaleBlend` convexo sobre simplex con 5 grupos ortogonales (`super_reg`, `super_loc`, `varsplit_phys`, `nn7_3arch` y `wind_spec_uv` enmascarado estrictamente a `U, V`), más `SimpleSimplexBlend` para las 00 UTC (`midnight_v2` + `nn7_00z`). Todos los pesos se aprenden exclusivamente con bloques pasados ya terminados.

**Descartado durante la exploración:**
- Kernels RBF + circulación solapados (`train/kernel_experts.py`): `0.4386` solos, `−0.00012` sobre `MegaState` (redundantes con la base E232).
- Operador espectral 2D DCT + ConvNeXt (`arch="dct"`): `0.4544` en junio; sobre `MegaState + Dual` empeoró (`0.51009 → 0.50965`) porque suaviza gradientes topográficos bruscos.
- U-Net de ciclo completo 24 h (`arch="stday"` en `fp16`): subconvergió (`0.400` en junio) por pocos pasos por época e inestabilidad `fp16`.
- `Direct80` o `MOS` añadidos directamente a `Joint4` sin enmascarar: `WindSpec` completo dañó `RH/T` (`−0.00055`), mientras que enmascarado solo a `U, V` (`wind_spec_uv`) mejoró a `0.517939`.

**Reproducción:** `python3 -m train.predict_e260 --data-dir ../data --base-dir outputs --run-dir outputs/e260-kaggle --official-test` (requiere los artefactos cacheados en `outputs/{state-experts,midnight-v2,nn-*,y-cache/experts,e186-aligned,e232-aligned,e232-kaggle,v5-wind-2fold,e203-kaggle}`). Todos los 39 tests unitarios pasan (`python3 -m unittest discover -s tests`).
