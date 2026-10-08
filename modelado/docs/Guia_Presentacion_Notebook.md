# Guía para presentar el notebook `Hito2_Preentrenamiento_FineTuning.ipynb`

Cómo recorrer el notebook con la tutora, sección por sección: qué hace cada parte, cómo leer cada tabla y
gráfico, y qué decir. Las celdas de código no hace falta explicarlas línea por línea: alcanza con decir qué
hacen. El trabajo real está en el paquete `src/bioterio_ml`; el notebook lo llama paso a paso.

---

## El mensaje central (decirlo al principio y al final)

> "Implementamos el pipeline completo del Experimento 2: preentrenamiento en BCM, fine-tuning en FCQ,
> Walk-Forward 3-Fold, Holdout 50 % y MLflow, con los 4 modelos. Los modelos predicen mejor que una
> estimación simple, pero no alcanzan los criterios del cronograma. Mostramos que la causa principal es la
> cantidad y calidad de los datos de FCQ, no la elección de modelos, y proponemos cómo resolverlo."

---

## Sección 0 — Entorno

**Qué hace:** carga las librerías y el código del proyecto, y verifica que estén los dos archivos de datos.

**Qué decir:** "Primero preparamos el entorno y verificamos que estén los datos: BCM limpio del Hito 1 y el
Excel digitalizado de FCQ." La salida muestra `BCM limpio: True | FCQ: True`.

---

## Sección 1 — Construcción de los datasets

**Qué hace:** convierte los datos de los dos bioterios en una misma tabla, con una fila por **cepa y mes**.

**Tabla 1 (las primeras filas de FCQ):** cada fila dice cuántas crías nacieron, cuántos partos hubo y
cuántos animales salieron con uso o descartados en ese mes y cepa.

**Tabla 2 (resumen por cepa):** totales de todo el período. Qué remarcar:

- **Tamaño:** FCQ produce entre 3 y 4 veces menos por mes que BCM.
- **Intermitencia:** en FCQ, entre el 38 % y el 81 % de los meses no tienen nacimientos registrados (columna `pct_meses_sin_nacimientos`); en BCM, entre el 7 % y el 14 %.
- **Coherencia biológica:** nacimientos / camadas da entre 6 y 11 crías por parto, un tamaño normal de camada. Indica que la limpieza funcionó.

**Qué decir:** "Llevamos BCM y FCQ al mismo formato para que el modelo entrenado en uno se pueda ajustar en el
otro. Ya acá se ve el principal desafío: FCQ es chico y tiene muchos meses vacíos."

---

## Sección 2 — Variables y targets

**Qué hace:** arma lo que el modelo usa para predecir (variables) y lo que tiene que predecir (targets).

**Puntos clave:**

1. **Target:** nacimientos del mes siguiente por cepa. La alerta (sí/no) se activa si la tasa de descarte del mes supera la mediana histórica.
2. **Escalado por nivel:** como los bioterios tienen tamaños distintos, todo se mide relativo al promedio de los últimos 6 meses ("nació un 40 % más de lo habitual" en vez de "nacieron 73").
3. **Solo información pasada:** todas las variables usan meses anteriores al que se predice.

**Tablas que aparecen:** primeras filas de FCQ con las variables, y estadísticas descriptivas de cada variable.

**Qué decir:** "Partimos de las variables definidas en la guía del hito y las adaptamos para que BCM y FCQ
tengan exactamente las mismas columnas. Eso es lo que permite el fine-tuning."

---

## Sección 3 — Esquema de validación

**Qué hace:** imprime cómo se dividieron los meses para entrenar y evaluar.

**Cómo leerlo:**
- Cada bioterio se divide por fecha: **50 % más antiguo para desarrollo** y **50 % más reciente para el holdout** (examen final, nunca visto por el modelo).
- Dentro del desarrollo hay **3 folds de Walk-Forward**: se entrena con el pasado y se evalúa en el período siguiente, cada vez con más historia (fold 1: 3 meses → siguientes 3; fold 2: 6 → siguientes 3; …).

**Qué decir:** "Respetamos siempre el orden del tiempo: nunca se entrena con meses posteriores a los que se
evalúan. Es lo que pide el cronograma y lo correcto en series temporales (Bergmeir & Benítez, 2012)."

**Ojo:** en FCQ el primer fold entrena con solo 9 filas (3 meses × 3 cepas). Es un buen ejemplo de lo poco
que hay para trabajar.

---

## Sección 4 — Experimento completo + Figura 01

**Qué hace:** ejecuta todo el entrenamiento (≈ 2 min) y guarda resultados en MLflow.

**Qué decir:** "Para cada modelo: Etapa 1, buscamos hiperparámetros y entrenamos en BCM. Etapa 2, en FCQ
comparamos tres estrategias: usar el modelo de BCM tal cual, entrenar solo con FCQ, y el fine-tuning (BCM
ajustado con FCQ). También comparamos contra dos predicciones simples, que es la práctica estándar."

### Figura 01 — Series de nacimientos

- **Qué muestra:** nacimientos por mes de cada cepa. Arriba BCM (2014-2019), abajo FCQ (2024-2026). La **zona gris** es el holdout.
- **Cómo leerla:** cada línea de color es una cepa. Las subidas y bajadas son meses con más o menos partos.
- **Qué decir:**
  - "BCM tiene actividad todos los meses, pero con picos muy irregulares. Eso ya anticipa que es difícil de predecir mes a mes."
  - "En FCQ, en la zona gris (jul-2025 en adelante) casi todo está en cero. El modelo se evalúa sobre un período donde casi no hay nacimientos registrados. Hay que confirmar con el bioterio si realmente no hubo nacimientos o si faltan datos por digitalizar."

---

## Sección 5 — Resultados del preentrenamiento (BCM)

### Tabla de búsqueda de hiperparámetros

- **Qué muestra:** las configuraciones probadas de cada modelo (`config` 0, 1, 2) y su error promedio en los 3 folds.
- **Qué decir:** "De cada modelo elegimos la configuración con menor error (`cv_RMSE`)."

### Tabla de preentrenamiento

- **Qué muestra:** cómo le fue a cada modelo en el holdout de BCM.
- **Columnas a mirar:**
  - `holdout_MAE`: error promedio en animales por mes.
  - `holdout_R2`: qué tanto explica (1 = perfecto, 0 = igual que predecir el promedio).
  - `dR2`: sobreajuste.
- **Qué decir:** "El mejor fue el LSTM (R² 0.28, error ~42 animales/mes), pero empata con la predicción simple de repetir el promedio de 6 meses. Los modelos de árboles sobreajustan (dR2 entre 0.6 y 1.1): aprenden de memoria el entrenamiento. Conclusión: la serie mensual tiene poca señal predecible."

### Figura 08 — Curva ROC de alertas en BCM

- **Qué muestra:** qué tan bien distingue cada modelo los meses con sobreproducción de los normales.
- **Cómo leerla:**
  - Eje X: falsas alarmas. Eje Y: alertas correctas.
  - La diagonal punteada es "adivinar al azar".
  - Cuanto más se despega una curva hacia la esquina superior izquierda, mejor.
  - El **AUC** resume la curva: 0.5 = azar, 1 = perfecto. El cronograma pide más de 0.75.
- **Qué decir:** "Los modelos quedan pegados a la diagonal (AUC 0.41–0.51). Hoy el componente de alertas no distingue mejor que el azar. Curiosamente, la regla simple de mirar la tasa del mes anterior (línea gris, AUC 0.60) anda un poco mejor."

---

## Sección 6 — Entrenamiento final en FCQ (la parte más importante)

### Tabla comparativa (la tabla del cronograma)

- **Qué muestra:** una fila por modelo y estrategia, con todas las métricas en el holdout de FCQ y columnas Sí/No de cada criterio.
- **Cómo leerla:** para cada modelo hay 3 filas, una por estrategia (solo preentrenado / desde cero / fine-tuning). Al final están las 2 predicciones simples ("Naive").
- **Qué decir:**
  1. "En MAE, todos los modelos se equivocan unos 6–7 animales por mes, contra 9.6 de la predicción simple: entre 26 % y 36 % menos error."
  2. "Ninguno llega a R² > 0.70 ni MAPE < 20 %: con 75 % de meses en cero, esas métricas no funcionan bien."
  3. "El AUC figura n/d porque en el holdout de FCQ hay 8 meses de alerta y 1 sin alerta. Con un solo caso, cualquier número sería engañoso."

### Figura 02 — Comparación de errores en el holdout de FCQ

- **Qué muestra:**
  - Dos paneles: RMSE (izquierda) y MAE (derecha), en animales por mes.
  - Barras: azul = solo preentrenado, naranja = desde cero, verde = fine-tuning.
  - Líneas grises punteadas: las predicciones simples.
- **Cómo leerla:** **más bajo es mejor.** Todas las barras quedan por debajo de las líneas grises.
- **Qué decir:** "Todos los modelos le ganan a la predicción simple. Entre modelos y estrategias las diferencias son muy chicas: con 36 datos de evaluación no podemos decir que uno sea claramente mejor."

### Figura 03 — Aporte del preentrenamiento (Walk-Forward en FCQ)

- **Qué muestra:** el error promedio de los 3 folds para cada estrategia. Las **rayitas negras** muestran cuánto varió el error entre folds.
- **Cómo leerla:** las rayitas son muy largas y se superponen entre estrategias. Las diferencias entre barras no son significativas.
- **Qué decir, con honestidad:** "En error puro, el fine-tuning no gana claramente: en XGBoost y CatBoost incluso queda algo peor en esta validación. El aporte del preentrenamiento se ve en otra métrica, el sobreajuste. Entrenando solo con FCQ, los modelos de árboles memorizan los datos (dR2 ≈ 1.0); partiendo de BCM eso baja a ≈ 0.3. Además, el modelo solo preentrenado tiene el menor error porcentual (MAPE ~67–70 % vs. 86–96 % desde cero). El preentrenamiento funciona como un freno al sobreajuste, que es justamente su función cuando hay pocos datos."

### Figura 04 — Predicción vs. real

- **Qué muestra:** un panel por cepa en el holdout de FCQ.
  - Línea negra: lo que realmente nació.
  - Línea azul: la predicción del mejor modelo con fine-tuning.
  - Línea gris punteada: la predicción simple (promedio de 6 meses).
- **Cómo leerla:** cuanto más cerca está la azul de la negra, mejor.
- **Qué decir:**
  - "El modelo aprende el nivel bajo de producción y queda más cerca de la realidad que la línea gris en la mayoría de los meses."
  - "No anticipa los picos, como los de Albinos Suizos en mar-2026 y may-2026. Esos picos dependen de decisiones de manejo (cuántas parejas se arman) que no están en los datos."
  - "En Wistar todo es cero: no hay nada que predecir."

### Tabla de folds

- **Qué muestra:** el error de cada fold por separado.
- **Qué remarcar:** la columna `cv_pct_meses_cero` (% de meses en cero en cada fold) y los conteos de clases, que explican por qué los resultados varían tanto entre folds.

---

## Sección 7 — Interpretabilidad

### Figura 05 — Importancia de variables

- **Qué muestra:** cuánto usa cada modelo de árboles cada variable. Barra más larga = variable más usada.
- **Qué decir:** "Las variables más usadas son el uso reciente (`uso_lag1_rel`, `uso_r3_rel`) y la irregularidad de la serie (`nac_cv6`). Tiene sentido: la producción responde a la demanda."

### Figura 06 — SHAP

- **Qué muestra:** cómo empuja cada variable la predicción.
  - Cada punto es un mes-cepa de FCQ.
  - Posición horizontal: a la derecha del 0 la variable **sube** la predicción; a la izquierda la **baja**.
  - Color: rojo = valor alto de la variable, azul = valor bajo.
- **Cómo leer una fila, con un ejemplo:** en `nac_cv6` los puntos rojos (series muy irregulares) están a la izquierda. Cuando la serie es muy irregular, el modelo predice menos nacimientos.
- **Qué decir:** "SHAP permite explicar cada predicción: el bioterio puede ver por qué el modelo dice lo que dice, algo importante para que confíe en las alertas."

### Figura 07 — ROC en FCQ (si aparece en el notebook)

- **Qué decir:** "Con 8 casos positivos y 1 negativo la curva es solo un par de escalones. No es evaluable, y por eso el AUC figura n/d."

---

## Sección 8 — Sensibilidad: horizonte de 3 meses

- **Qué hace:** repite todo, pero predice el **promedio de los próximos 3 meses** en lugar del mes siguiente.
- **Qué decir:** "Probamos si predecir a nivel trimestral mejora. En BCM el R² sube de ~0.28 a ~0.31–0.37, pero sigue lejos de 0.70. Confirma que el límite está en los datos más que en el horizonte."

---

## Sección 9 — Export de MLflow

- **Qué hace:** exporta los 62 experimentos registrados a un CSV (`outputs/metricas/mlflow_export_runs.csv`). Es el entregable que pide el cronograma.
- **Qué decir:** "Cada corrida quedó registrada con sus parámetros y métricas, así que es trazable y reproducible. Con la misma semilla da siempre los mismos resultados."

---

## Sección 10 — Conclusiones (cerrar con esto)

1. El pipeline del Experimento 2 está completo y es reproducible.
2. Ningún modelo cumple los criterios del cronograma en FCQ.
3. La causa principal son los datos: serie mensual muy ruidosa y holdout de FCQ con 75 % de meses en cero.
4. Aun así, los modelos reducen el error un 26–36 % frente a la predicción simple, y el preentrenamiento reduce el sobreajuste.
5. **Próximos pasos:**
   - Completar la digitalización de FCQ 2025-2026.
   - Distinguir "mes sin registro" de "mes sin nacimientos".
   - Evaluar predicción trimestral.
   - Definir con el bioterio el umbral de alerta.
   - Sumar el SIGB si llega.

---

## Mini-glosario para tener a mano

| Término | En criollo |
|---|---|
| Preentrenamiento | Entrenar primero con un dataset grande (BCM) para que el modelo aprenda patrones generales. |
| Fine-tuning | Ajustar ese modelo con los datos propios (FCQ), que son pocos. |
| Holdout | Datos guardados para el examen final; el modelo nunca los ve al entrenar. |
| Walk-Forward | Validación que respeta el tiempo: entrena con el pasado y evalúa en el futuro inmediato. |
| Línea base / Naive | Predicción simple de referencia ("el mes que viene será igual al promedio"). Un modelo útil tiene que ganarle. |
| MAE | Error promedio en animales por mes. |
| RMSE | Como el MAE, pero castiga más los errores grandes. |
| R² | Cuánto de la variación real explica el modelo (1 perfecto, 0 igual que el promedio, negativo peor). |
| MAPE | Error en porcentaje. Se dispara cuando los valores reales son chicos. |
| AUC | Capacidad de la alerta para distinguir meses con y sin sobreproducción (0.5 azar, 1 perfecto). |
| ΔR² (dR2) | Sobreajuste: cuánto peor le va al modelo con datos nuevos que con los de entrenamiento. |
| SHAP | Técnica que explica cuánto aportó cada variable a cada predicción. |
| Sobreajuste | El modelo memoriza los datos de entrenamiento en vez de aprender patrones generales. |
