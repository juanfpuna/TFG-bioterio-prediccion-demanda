# Guía de la carpeta `modelado/` — qué hay, de dónde sale cada cosa y cómo leer los resultados

Esta guía sirve para explicarle a la tutora el Experimento 2 (Hito 2) recorriendo la carpeta.
La documentación metodológica completa, con la bibliografía, está en `docs/Documentacion_Modelado_Hito2.md`.

---

## 1. La idea en 30 segundos

```
 DATOS                      DATASETS                    ENTRENAMIENTO                    RESULTADOS
 BCM (est_clean.csv) ──┐                           ┌─► Etapa 1: preentrenar en BCM ──┐
                       ├─► panel mensual  ─► features ┤                                  ├─► outputs/metricas  (tablas)
 FCQ (Excel) ──────────┘   (mismo formato)  + targets └─► Etapa 2: ajustar en FCQ  ─────┤   outputs/figuras   (gráficos)
                                                                                         ├─► outputs/modelos   (modelos)
                                                                                         └─► mlruns            (MLflow)
```

- **Todo el código está en `src/bioterio_ml/`**, un paquete Python con un módulo por etapa.
- **Dos "botones" lo ejecutan:** el script `scripts/run_experimento.py` o el notebook
  `notebooks/Hito2_Preentrenamiento_FineTuning.ipynb`. Los dos llaman al mismo código y generan los mismos
  archivos.
- **No hace falta ejecutar nada a mano:** cada CSV, figura y modelo de la carpeta se genera con una sola
  corrida (≈ 2–3 minutos).

---

## 2. Árbol completo, archivo por archivo

### 2.1 Raíz de `modelado/`

| Archivo | Para qué sirve |
|---|---|
| `README.md` | Guía rápida: dónde está cada cosa y cómo ejecutar. |
| `requirements.txt` | Librerías necesarias (pandas, scikit-learn, xgboost, lightgbm, catboost, torch, mlflow, shap…). Se instalan con `pip install -r modelado/requirements.txt`. |
| `.gitignore` | Evita subir a GitHub el Excel de FCQ (son datos institucionales del bioterio). |

### 2.2 `src/bioterio_ml/` — el código (el "motor")

Cada módulo corresponde a una etapa del pipeline. Están en el orden en que se usan:

| Archivo | Qué hace | Funciones principales |
|---|---|---|
| `config.py` | **Panel de control.** Concentra rutas, semilla (42), qué cepas se agrupan o excluyen, qué cuenta como "uso" y como "descarte", la formulación del problema (horizonte, lags, % de holdout, n.º de folds) y las grillas de hiperparámetros. Si hay que cambiar un parámetro, se cambia acá. | `ConfigProblema`, `ConfigModelos`, `set_seeds()` |
| `datasets.py` | **Construye los paneles mensuales.** Lee BCM (`est_clean.csv`) y el Excel de FCQ, limpia FCQ con la misma lógica del notebook v4 (port exacto), consolida las camadas por código y agrega todo a una fila por cepa y mes. | `construir_panel_bcm()`, `construir_panel_fcq()`, `limpiar_fcq()`, `consolidar_fcq()`, `uso_descarte_por_fila()` |
| `features.py` | **Arma las variables y los targets.** Calcula lags, medias móviles, tasas de descarte y estacionalidad, todo relativo al nivel reciente de la serie ("escalado por nivel"). También arma el target de regresión, el binario de alerta y las secuencias de 6 meses para el LSTM. | `construir_features()`, `target_binario()`, `construir_secuencias()` |
| `models.py` | **Los modelos.** Una clase para el boosting (XGBoost, LightGBM, CatBoost), una para el LSTM (PyTorch) y una para las líneas base ingenuas. Todos tienen los mismos tres métodos: `fit` (entrenar), `finetune` (ajustar un modelo preentrenado con datos nuevos) y `predict`. | `ModeloBoosting`, `ModeloLSTM`, `ModeloNaive`, `crear_modelo()` |
| `evaluation.py` | **Validación y métricas.** Separa los meses en desarrollo y holdout (50/50), genera los 3 folds de Walk-Forward y calcula R², RMSE, MAE, MAPE, WAPE y AUC-ROC. También chequea los criterios del cronograma. | `split_holdout()`, `walk_forward_folds()`, `metricas_regresion()`, `auc()`, `cumple()` |
| `experiment.py` | **El director de orquesta.** Corre todo en orden: Etapa 1 (BCM) → Etapa 2 (FCQ), registra cada corrida en MLflow y guarda CSVs y modelos. | `cargar_todo()`, `preparar()`, `correr_experimento()`, `guardar_resultados()` |
| `reporting.py` | **Figuras y tablas finales.** Genera los 8 PNG y las tablas comparativas "lindas" (con la columna Sí/No de cada criterio). | `generar_todo()`, `tabla_resumen()`, `tabla_preentrenamiento()` |
| `__init__.py` | Marca la carpeta como paquete de Python (no tiene lógica). | — |

### 2.3 `scripts/` — cómo se ejecuta

| Archivo | Qué hace |
|---|---|
| `run_experimento.py` | **Script principal de entrenamiento.** Construye los paneles, corre el experimento completo y genera figuras y tablas. Con `--sensibilidad` corre además la variante de horizonte de 3 meses. Comando (desde la raíz del repo): `python modelado/scripts/run_experimento.py --sensibilidad` |
| `construir_notebook.py` | Genera el notebook entregable (celdas de texto + código). Solo se usa si hay que regenerar el notebook. |

### 2.4 `notebooks/`

| Archivo | Qué es |
|---|---|
| `Hito2_Preentrenamiento_FineTuning.ipynb` | **Entregable del cronograma.** Ya está ejecutado: tiene todas las tablas y figuras dentro. Recorre el experimento en 10 secciones: entorno → datasets → variables → esquema de validación → experimento → resultados BCM → resultados FCQ → interpretabilidad → sensibilidad → export de MLflow → conclusiones. **Es lo más cómodo para mostrarle a la tutora.** |

### 2.5 `data/` — los datos

**`data/raw_fcq/`** — entrada

| Archivo | Qué es |
|---|---|
| `FCQ_Digitalizado.xlsx` | Excel digitalizado del bioterio FCQ, exportado del Drive. **No se sube a GitHub** (por el `.gitignore`). |
| `.gitkeep` | Archivo vacío para que git conserve la carpeta. |

(El dato de BCM no está acá: se lee de `DATASET/limpieza/est_clean.csv`, que ya estaba en el repo desde el Hito 1.)

**`data/processed/`** — datasets generados (los produce `datasets.py` y `features.py` cuando corre el experimento)

| Archivo | Filas | Qué contiene | Columnas clave |
|---|---|---|---|
| `bcm_panel_mensual.csv` | 290 | **Panel BCM**: una fila por cepa y mes (5 cepas × 58 meses). | `cepa, periodo, nacimientos, n_camadas, uso, descarte, especie, tipo_genetico` |
| `fcq_panel_mensual.csv` | 78 | **Panel FCQ**, con el mismo formato (3 cepas × 26 meses). | ídem |
| `fcq_consolidado.csv` | 179 | Camadas de FCQ consolidadas (una por `codigo`) con fecha de nacimiento válida. De acá salen los nacimientos de FCQ. | `codigo, cepa_norm, fecha_nacimiento_parsed, cantidad_inicial, n_filas_origen` |
| `fcq_uso_descarte_filas.csv` | 478 | Cada fila válida de FCQ (sin duplicados exactos) con el **caso** aplicado (Solo inicial / Inicial+uso / …) y el uso y descarte calculados. De acá salen el uso y el descarte de FCQ. | `caso, uso_calc, descarte_calc` |
| `fcq_log_descartes.csv` | 780 | **Filas de FCQ que se descartaron** en la limpieza y el motivo (código ilegible, fecha inválida, etc.). Sirve para revisarlas a mano con el bioterio. | `motivo_descarte` + columnas originales |
| `bcm_dataset_modelado.csv` | 275 | **Lo que ve el modelo en BCM**: el panel más todas las variables y los targets. Tiene menos filas que el panel porque los primeros meses no tienen historia suficiente para calcular el nivel. | features `*_rel`, `tasa_desc_*`, `mes_sin/cos`, `es_rata`, `es_exocriada`; targets `y`, `z`, `y_bin` |
| `fcq_dataset_modelado.csv` | 69 | Lo mismo para FCQ. | ídem |
| `*_horizonte3.csv` | — | Las mismas tablas para el análisis de sensibilidad (target = promedio de los próximos 3 meses). | — |

En los `*_dataset_modelado.csv`:
- `y` = nacimientos reales del mes (lo que se quiere predecir, en animales).
- `z` = la misma `y` en escala relativa al nivel, que es lo que aprende el modelo.
- `nivel` = promedio de los 6 meses anteriores.
- `y_bin` = alerta de sobreproducción (1 = tasa de descarte del mes por encima del umbral).

### 2.6 `outputs/` — los resultados

**`outputs/metricas/`** — tablas (CSV; se abren con Excel)

| Archivo | Qué contiene | Para qué usarlo |
|---|---|---|
| **`tabla_comparativa_FCQ.csv`** | **Tabla final del cronograma**: una fila por modelo × estrategia, con R², RMSE, MAE, MAPE, WAPE, AUC, ΔR², error en Walk-Forward y columnas Sí/No de cada criterio. Se calcula sobre el holdout de FCQ (datos reales). | **La tabla principal para el informe y la tutora.** |
| **`tabla_preentrenamiento_BCM.csv`** | Lo mismo para la Etapa 1 (BCM): error en Walk-Forward y en el holdout de BCM. | Mostrar cómo quedó el preentrenamiento. |
| `metricas_entrenamiento_final_FCQ.csv` | Versión "cruda" y completa de la tabla FCQ: además de holdout trae las métricas de entrenamiento (`train_*`), de CV (`cv_*`), conteos de clases, % de meses en cero, hiperparámetros y tiempo de cada corrida. | Detalle y verificación. |
| `metricas_preentrenamiento_BCM.csv` | Ídem para BCM, incluidos los hiperparámetros elegidos. | Detalle. |
| `metricas_walkforward_folds_FCQ.csv` | Métricas **fold por fold** (1, 2, 3) del Walk-Forward en FCQ, para cada modelo y estrategia. | Mostrar la variabilidad entre folds. |
| `busqueda_hiperparametros_BCM.csv` | Las 11 configuraciones probadas (3 por modelo de boosting y 2 de LSTM) con su error en CV. Se eligió la de menor RMSE. | Justificar la elección de hiperparámetros. |
| `predicciones_holdout.csv` | Cada predicción individual del holdout: valor real (`y`), predicho (`y_hat`), alerta real (`y_bin`) y probabilidad de alerta (`p_alerta`), por cepa, mes, modelo y estrategia (1.344 filas). | Hacer gráficos propios o revisar casos puntuales. |
| `mlflow_export_runs.csv` | **Export de MLflow** (entregable del cronograma): los 62 runs con todos sus parámetros, métricas y tags. | Entregable "Export de experimentos MLflow (CSV)". |
| `info_datos.json` | Resumen de los datos: filas de desarrollo y holdout, meses, fecha de corte del holdout y umbral de alerta de cada bioterio. | Referencia rápida de los tamaños. |
| `*_horizonte3.*` | Todo lo anterior para la variante de 3 meses. | Análisis de sensibilidad. |

**`outputs/figuras/`** — gráficos (PNG)

| Figura | Qué muestra | Mensaje para la tutora |
|---|---|---|
| `01_series_nacimientos.png` | Nacimientos por mes y cepa en BCM y FCQ; la zona gris es el holdout (50 % final). | BCM es más grande y estable; FCQ es chico e intermitente, con muchos meses en 0 en el holdout. |
| `02_comparacion_holdout_FCQ.png` | RMSE y MAE en el holdout de FCQ por modelo y estrategia, con las líneas base punteadas. | Todos los modelos de ML están por debajo (mejor) de las líneas base. Entre ellos las diferencias son chicas. |
| `03_ablacion_walkforward_FCQ.png` | RMSE promedio (± desvío) de los 3 folds en FCQ para las 3 estrategias. | Cuánto aporta el preentrenamiento. |
| `04_prediccion_vs_real_FCQ.png` | Predicción vs. real en el holdout de FCQ, por cepa (mejor modelo con fine-tuning vs. línea base). | Visualmente: el modelo sigue el nivel pero no anticipa los picos. |
| `05_importancia_variables.png` | Importancia de cada variable en CatBoost, LightGBM y XGBoost preentrenados. | Las más importantes son el uso reciente y la volatilidad de la serie. |
| `06_shap_resumen.png` | SHAP del LightGBM: cómo empuja cada variable la predicción, hacia arriba o hacia abajo. | Interpretabilidad (la guía del hito pide SHAP). |
| `07_roc_alertas_FCQ.png` | Curva ROC del componente de alertas en el holdout de FCQ. | Con 8 casos positivos y 1 negativo el AUC no es confiable; por eso figura "n/d". |
| `08_roc_alertas_BCM.png` | Curva ROC de las alertas en el holdout de BCM (78 positivos / 60 negativos). | Ahí sí se puede medir, y da AUC ≈ 0.4–0.5: el componente de alertas todavía no discrimina. |

**`outputs/modelos/`** — modelos entrenados y guardados

| Archivo | Qué es |
|---|---|
| `{modelo}_preentrenado_BCM.pkl` | Modelo de boosting entrenado con todo BCM (Etapa 1). `{modelo}` = `xgboost`, `catboost` o `lightgbm`. |
| `{modelo}_finetuned_FCQ.pkl` | El mismo modelo después del fine-tuning con FCQ (Etapa 2). **Es el que usaría la API del Experimento 3.** |
| `lstm_preentrenado_BCM.pt`, `lstm_finetuned_FCQ.pt` | Pesos de la red LSTM (formato PyTorch), antes y después del fine-tuning. |
| `*_horizonte3.*` | Ídem para la variante de 3 meses. |

### 2.7 `mlruns/`

| Archivo | Qué es |
|---|---|
| `mlflow.db` | Base de datos de MLflow con los 62 runs. Para verlos en el navegador: `mlflow ui --backend-store-uri sqlite:///modelado/mlruns/mlflow.db` y abrir `http://127.0.0.1:5000`. |

### 2.8 `docs/`

| Archivo | Qué es |
|---|---|
| `Documentacion_Modelado_Hito2.md` | Documentación técnica completa: decisiones, metodología, resultados, limitaciones y bibliografía. |
| `Guia_Carpeta_Modelado.md` | Esta guía. |

---

## 3. ¿Qué script genera qué archivo?

| Archivo generado | Lo genera (función) | Se ejecuta desde |
|---|---|---|
| `bcm_panel_mensual.csv`, `fcq_panel_mensual.csv` | `datasets.construir_panel_bcm()` / `construir_panel_fcq()`, llamadas por `experiment.cargar_todo()` | `run_experimento.py` o la celda 1 del notebook |
| `fcq_consolidado.csv`, `fcq_uso_descarte_filas.csv`, `fcq_log_descartes.csv` | `datasets.construir_panel_fcq()` | ídem |
| `bcm_dataset_modelado.csv`, `fcq_dataset_modelado.csv` | `features.construir_features()` (dentro de `experiment.preparar()`), guardados por `experiment.guardar_resultados()` | ídem |
| Modelos `outputs/modelos/*` | `experiment.correr_experimento()` (con el método `.guardar()` de cada modelo) | ídem |
| `metricas_*.csv`, `busqueda_*.csv`, `predicciones_*.csv`, `info_datos.json`, `mlflow_export_runs.csv` | `experiment.guardar_resultados()` | ídem |
| `tabla_comparativa_FCQ.csv`, `tabla_preentrenamiento_BCM.csv`, figuras `01`–`08` | `reporting.generar_todo()` | ídem |
| `mlruns/mlflow.db` | `experiment._log_run()` en cada corrida | ídem |

**En resumen:** `run_experimento.py` llama, en orden, a `cargar_todo` (paneles), `correr_experimento` (datasets de
modelado + entrenamiento + métricas + MLflow + modelos) y `generar_todo` (tablas y figuras).

---

## 4. ¿Cómo funciona el entrenamiento? (`experiment.correr_experimento`)

Para **cada modelo** (XGBoost, CatBoost, LightGBM, LSTM, y las dos líneas base):

**Etapa 1 — Preentrenamiento en BCM**
1. Se prueban 3 configuraciones de hiperparámetros (2 en el LSTM) con **Walk-Forward 3-Fold** sobre el 50 %
   más antiguo de BCM. Se elige la de menor RMSE. → `busqueda_hiperparametros_BCM.csv`
2. Con esa configuración se entrena en ese 50 % y se evalúa en el 50 % más reciente (holdout de BCM).
   → `tabla_preentrenamiento_BCM.csv`
3. Se re-entrena con **todo** BCM. Ese es el **modelo preentrenado**. → `{modelo}_preentrenado_BCM.*`

**Etapa 2 — Entrenamiento final en FCQ (datos reales)**. Se comparan tres estrategias:

| Estrategia | Qué hace |
|---|---|
| `solo_preentrenado` | Usa el modelo de BCM tal cual, sin ver FCQ. |
| `desde_cero` | Entrena un modelo nuevo solo con FCQ. |
| `fine_tuning` | Parte del modelo de BCM y lo ajusta con FCQ. **Es la estrategia del proyecto.** |

Cada estrategia se evalúa con Walk-Forward 3-Fold en el 50 % antiguo de FCQ y luego en el **holdout de FCQ**
(jul-2025 a jun-2026), que nunca se usó para entrenar ni para elegir nada. Esas son las métricas del
cronograma. → `tabla_comparativa_FCQ.csv`, `{modelo}_finetuned_FCQ.*`

**¿Qué es el fine-tuning en cada modelo?**
- **Boosting:** se conservan los árboles de BCM y se agregan 60 árboles nuevos, entrenados con FCQ con un
  learning rate más bajo (0.02). Es la función nativa de las librerías (`init_model` / `xgb_model`).
- **LSTM:** se cargan los pesos de BCM y se sigue entrenando con un learning rate 3 veces menor y early stopping.

---

## 5. ¿Cómo leer y comparar las métricas?

### 5.1 Qué significa cada columna de `tabla_comparativa_FCQ.csv`

| Columna | Significado | Mejor si | Criterio del cronograma |
|---|---|---|---|
| R2 | Proporción de la variación real que explica el modelo (1 = perfecto; 0 = igual que predecir el promedio; negativo = peor que el promedio) | más alto | > 0.70 |
| RMSE | Error típico en animales/mes; castiga más los errores grandes | más bajo | se compara entre modelos |
| MAE | Error promedio en animales/mes (el más fácil de explicar: "nos equivocamos en ~6 animales por mes") | más bajo | se compara entre modelos |
| MAPE % | Error porcentual promedio, calculado solo en meses con nacimientos > 0 | más bajo | < 20 % |
| WAPE % | Error total / producción total; complementa al MAPE cuando hay muchos ceros | más bajo | (adicional) |
| AUC-ROC | Qué tan bien distingue la alerta los meses con sobreproducción de los que no (0.5 = azar; 1 = perfecto) | más alto | > 0.75 |
| n alerta=1 / n alerta=0 | Cuántos meses de cada clase hubo para calcular el AUC | — | Si alguna clase tiene < 3, AUC = n/d |
| Delta R2 | R² de entrenamiento − R² de holdout: mide el sobreajuste | más bajo | < 0.15 |
| RMSE / MAE WF-CV | Error promedio de los 3 folds de Walk-Forward | más bajo | — |
| R2>0.70 … dR2<0.15 | Sí / No / n/d según cada criterio | — | — |

### 5.2 Cómo comparar (tres preguntas, en este orden)

1. **¿Le gana a la línea base?** Comparar el MAE y el RMSE de cada modelo con `Naive (media 6m)` y
   `Naive (mes anterior)`. Si un modelo no le gana a "repetir el promedio", no aporta. → **Sí:** todos los
   modelos de ML tienen MAE de ≈ 6.2–7.1 contra 9.6 de la mejor línea base (26–36 % menos error).
2. **¿Cuál modelo es mejor?** Comparar MAE y RMSE entre modelos. → Las diferencias son menores a 1 animal/mes.
   Con 36 filas de holdout no se puede afirmar que uno sea mejor que otro.
3. **¿Sirve el preentrenamiento?** Comparar las tres estrategias de un mismo modelo, sobre todo el **ΔR²**.
   → En boosting, `desde_cero` tiene ΔR² ≈ 1.0 (memoriza los datos de FCQ) y `fine_tuning` lo baja a ≈ 0.3.
   El preentrenamiento funciona como freno al sobreajuste.

### 5.3 Resultado frente a los criterios

| Criterio | ¿Se cumple? | Por qué |
|---|---|---|
| R² > 0.70 | No | En el holdout de FCQ, el 75 % de los meses tiene 0 nacimientos registrados: la serie casi no varía y el R² queda cerca de 0 o negativo para todos los modelos. |
| MAPE < 20 % | No | 67–96 %. En meses con pocos nacimientos un error chico en animales es un % enorme. |
| AUC > 0.75 | No evaluable en FCQ | Solo 9 combinaciones mes-cepa tienen datos de uso/descarte (8 positivos, 1 negativo). En BCM, donde sí se puede medir, el AUC es ≈ 0.4–0.5. |
| ΔR² < 0.15 | Parcial | Lo cumplen el LSTM y la estrategia `solo_preentrenado`. |

---

## 6. Guion sugerido para la presentación a la tutora

1. **Qué se pidió:** preentrenar 4 modelos en BCM, hacer fine-tuning en FCQ y validar con Walk-Forward 3-Fold + Holdout 50 %, registrando todo en MLflow.
2. **Cómo se hizo:** figura 01 + sección 3 de esta guía (paneles con formato común y escalado por nivel para poder transferir entre bioterios de distinto tamaño).
3. **Resultados:** `tabla_comparativa_FCQ.csv` + figura 02. Los modelos le ganan a las líneas base en MAE (≈ 30 % menos error) pero no alcanzan los criterios.
4. **Por qué no se alcanzan:** figura 01 (holdout de FCQ casi vacío) + `info_datos.json` + figura 07 (AUC no estimable).
5. **Qué aporta el preentrenamiento:** sección 5.2 punto 3 + figura 03.
6. **Próximos pasos:** completar la digitalización de FCQ 2025-26 y distinguir "sin registro" de "sin nacimientos"; evaluar un horizonte trimestral; definir el umbral de alerta con el bioterio; sumar el SIGB si llega.

**Preguntas probables y respuesta corta**

- *¿Por qué XGBoost dice "(ref.)"?* No estaba implementado en el repo. Se incluyó en el mismo pipeline como referencia para comparar los 4 modelos en igualdad de condiciones.
- *¿Por qué no usar la cepa como variable?* Wistar no existe en BCM. Se usan atributos transferibles (especie, tipo genético).
- *¿Por qué el AUC dice n/d?* Con 1 solo caso negativo el AUC solo puede valer 0, 0.5 o 1. Reportar un número sería engañoso.
- *¿Hay fuga de información?* No: todas las variables usan solo meses anteriores, los cortes son por mes y el holdout no se usa para elegir nada.
- *¿Es reproducible?* Sí: semilla fija; dos corridas completas dan exactamente las mismas métricas.
