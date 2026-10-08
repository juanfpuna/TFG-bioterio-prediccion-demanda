# Hito 2 (versión 2) — Pronóstico de demanda animal
## Documentación de archivos, justificación metodológica y guía de ejecución manual

**Proyecto II — Facultad Politécnica, Universidad Nacional de Asunción**
Módulo de Análisis Predictivo para el SIGB · Experimento 2 (entrega 19/10/2026)
Integrantes: Fabrizio José Ruiz Diaz Benitez, Juan José Delvalle Santacruz
Versión 1.0 — 8 de octubre de 2026

---

## Índice

1. Resumen
2. Qué pide el cronograma y dónde se cumple
3. Por qué se cambió el target de *nacimientos* a *demanda*
4. Mapa de archivos (qué es cada uno, por qué existe y qué función cumple)
5. Metodología: qué método se usó en cada paso y por qué (con referencias)
6. Resultados y criterios de aceptación
7. Limitaciones
8. Guía de ejecución manual
9. Referencias bibliográficas

---

## 1. Resumen

La **versión 1** del Experimento 2 (carpeta `modelado/`, notebook `Hito2_Preentrenamiento_FineTuning.ipynb`)
pronosticaba **nacimientos** mensuales por cepa. Mostró que esa serie depende de decisiones de manejo y tiene
poca señal predecible. Además, el componente de alertas no discriminaba (AUC 0.41–0.51).

Esta **versión 2** mantiene el protocolo exigido por el cronograma, pero cambia lo que se pronostica:
- **Target:** la **demanda de animales** (cuántos se usan por cepa y por mes), que es lo que nombra el objetivo específico del experimento: *"desarrollar modelos predictivos de demanda animal"*.
- **Formato del pronóstico:** probabilístico, con cuantiles q10, q30, q50, q70 y q90. Entrega un valor central (q50) y un rango de incertidumbre (q10–q90).
- **Horizonte:** 2 meses, el tiempo que tarda en estar disponible un animal criado a partir de una decisión de apareamiento.
- **Alerta reformulada:** probabilidad de que la demanda sea menor que la producción ya en curso.

**Resultados principales:**
- **BCM:** el componente de alertas **cumple el criterio AUC > 0.75 en los cuatro modelos** (0.77–0.83). El pronóstico del LSTM está bien calibrado: su intervalo del 80 % contiene el 79 % de los valores reales.
- **FCQ:** el **LSTM con fine-tuning** reduce el error un 37 % frente a la línea base (MAE 9.6 vs. 15.3 animales/mes), y entrenar solo con FCQ ("desde cero") fracasa en todos los modelos. Es decir, el preentrenamiento resuelve el *cold start*.
- **Criterios no alcanzados:** R² > 0.70 y MAPE < 20 % no se cumplen, por la poca cantidad de datos de FCQ (15 meses-cepa en el holdout, 47 % en cero).

---

## 2. Qué pide el cronograma y dónde se cumple

| Exigencia (Experimento 2) | Cómo se cumple | Archivo / sección |
|---|---|---|
| Preentrenamiento de XGBoost, CatBoost, LightGBM y baseline LSTM sobre BCM | Los 4 modelos se entrenan con todo BCM y se guardan | `experimento.etapa1_bcm`, `outputs/hito2_demanda/modelos/*_preentrenado_BCM.*` |
| Ajuste fino y entrenamiento final sobre datos reales de FCQ | Fine-tuning (continuación del boosting / re-entrenamiento LSTM) comparado con "solo preentrenado" y "desde cero" | `experimento.etapa2_fcq`, `*_finetuned_FCQ.*` |
| Validación Walk-Forward (3-Fold) | 3 folds de ventana expansiva sobre el 50 % inicial, en BCM y en FCQ | `evaluation.walk_forward_folds` |
| Holdout Test (50 %) | 50 % final de los meses, no usado para entrenar ni para elegir | `evaluation.split_holdout` |
| Notebook (.ipynb) con código de preentrenamiento y fine-tuning | Ejecutado, con todas las salidas | `notebooks/Hito2_v2_Demanda_Preentrenamiento_FineTuning.ipynb` |
| Informe comparativo de métricas en PDF (R², RMSE, MAE, MAPE, AUC-ROC) | Tablas + figuras + criterios | `docs/Informe_Comparativo_Metricas_Hito2_v2.pdf` |
| Export de experimentos MLflow (capturas / CSV) | 42 runs exportados | `outputs/hito2_demanda/metricas/mlflow_export_runs.csv`, `mlruns/mlflow.db` |
| Criterios: R² > 0.70, MAPE < 20 %, AUC > 0.75, ΔR² < 0.15 | Columnas Sí/No por modelo | `tabla_preentrenamiento_BCM.csv`, `tabla_comparativa_FCQ.csv` |

---

## 3. Por qué se cambió el target de *nacimientos* a *demanda*

**3.1 El objetivo del experimento es la demanda.** El cronograma asocia el Experimento 2 al objetivo
*"desarrollar modelos predictivos de demanda animal"*. Los nacimientos fueron un proxy elegido en el Hito 2 v1.

**3.2 La causa de la sobreproducción está del lado de la demanda.** Con la tabla de pedidos de BCM se midió
(archivo `validacion_proxy_demanda_BCM.json`, figura `d01`):

| Indicador (BCM, 390 pedidos) | Valor |
|---|---|
| Mediana de anticipación del pedido (pedido → inicio del protocolo) | **3 días** |
| Pedidos con ≥ 6 semanas de anticipación | **7.6 %** |
| Edad de los animales al entregarse (percentiles 10–50–90) | 23 – 56 – 97 días |

Producir un animal utilizable lleva unas 6 semanas: la gestación del ratón es de unos 19–21 días y el destete
ocurre alrededor de los 21 días (Hedrich, 2012; National Research Council, 2011). Como los pedidos llegan con
días de anticipación, el bioterio tiene que criar antes de saber cuánto le van a pedir. Por eso anticipar la
**demanda** ataca la causa del sacrificio de animales no usados.

**3.3 Validación del proxy de demanda.** FCQ no tiene registro de pedidos, solo de uso. En gestión de ingresos
e inventarios es estándar estimar la demanda a partir de lo atendido. El sesgo aparece cuando hubo faltantes,
porque entonces lo atendido es menor que lo pedido (*unconstraining*; Weatherford & Pölt, 2002; Guo et al.,
2012). En BCM:
- El 88 % de los animales pedidos figura entregado.
- Pedidos y entregas mensuales se correlacionan (r = 0.70).
- En FCQ se descarta el 65–79 % de lo producido (EDA FCQ v4), así que casi nunca faltan animales.

Con lo cual **uso ≈ demanda** es una aproximación razonable en ambos bioterios.

**3.4 Uso de un dataset con una variable que el otro no tiene.** Los pedidos de BCM se usan solo para
**validar** el proxy, no como variable de entrada. El modelo que se aplica en FCQ usa únicamente variables
disponibles en FCQ. Es el escenario de transferencia entre dominios con distinta información (Pan & Yang, 2010;
Day & Khoshgoftaar, 2017) y respeta la regla de que la información solo disponible al entrenar no puede ser
requerida al predecir (Vapnik & Vashist, 2009).

---

## 4. Mapa de archivos

Todo lo nuevo de la versión 2 está separado de la versión 1, que queda intacta como evidencia comparativa.

```
modelado/
├── src/bioterio_ml/
│   ├── (v1, reutilizados) config.py · datasets.py · evaluation.py · models.py · reporting.py
│   └── demanda/                         <- NUEVO (versión 2)
│       ├── __init__.py
│       ├── config_demanda.py
│       ├── datos.py
│       ├── features.py
│       ├── modelos.py
│       ├── metricas.py
│       ├── experimento.py
│       └── reportes.py
├── scripts/
│   ├── run_hito2_demanda.py             <- NUEVO
│   ├── construir_notebook_hito2_demanda.py   <- NUEVO
│   └── generar_informe_pdf_hito2_demanda.py  <- NUEVO (genera el PDF)
├── notebooks/Hito2_v2_Demanda_Preentrenamiento_FineTuning.ipynb   <- NUEVO (entregable)
├── data/processed/hito2_demanda/        <- NUEVO (datasets generados)
├── outputs/hito2_demanda/{metricas,figuras,modelos}/   <- NUEVO (resultados)
├── mlruns/mlflow.db                     (nuevo experimento "Hito2_v2_Demanda_Preentrenamiento_FineTuning")
└── docs/
    ├── Hito2_Demanda_Documentacion_y_Guia.md    <- este documento
    └── Informe_Comparativo_Metricas_Hito2_v2.pdf   <- entregable PDF
```

### 4.1 Código: `src/bioterio_ml/demanda/`

| Archivo | Qué es | Por qué existe | Función |
|---|---|---|---|
| `__init__.py` | Marca la carpeta como subpaquete de Python | Para importar `bioterio_ml.demanda.*` | Sin lógica |
| `config_demanda.py` | **Panel de control** de la versión 2 | Todos los supuestos (horizonte, cuantiles, % holdout, folds, ventana de FCQ, mínimos de datos, parámetros de fine-tuning) en un solo lugar, documentados y modificables | Define `CFG`, `MOD`, las carpetas de salida y el nombre del experimento MLflow |
| `datos.py` | Carga y prepara los datos | Reutiliza la limpieza de la v1 (FCQ = port del notebook v4) y agrega lo nuevo: la columna `produccion` y la validación del proxy con los pedidos de BCM | `cargar_paneles()`, `produccion_fcq_por_filas()`, `validar_proxy_demanda_bcm()` |
| `features.py` | Ingeniería de variables | Arma las variables con información de *T − 2* (horizonte de 2 meses), escaladas por nivel, y los targets (demanda y alerta) | `construir_features_demanda()`, `destransformar()`, `secuencias()` (para el LSTM) |
| `modelos.py` | Los modelos de pronóstico cuantílico | Una interfaz común `fit / finetune / predict` para los 4 modelos + línea base, para compararlos en igualdad de condiciones | `CuantilBoosting` (XGBoost, CatBoost, LightGBM), `CuantilLSTM`, `CuantilNaive`, `pinball()` |
| `metricas.py` | Métricas del pronóstico | Calcula las métricas del cronograma sobre q50 y las propias de un pronóstico probabilístico, más el AUC de la alerta | `metricas_pronostico()`, `prob_menor_que()` |
| `experimento.py` | **Orquestador** del experimento | Ejecuta en orden la Etapa 1 (BCM) y la Etapa 2 (FCQ) con el protocolo del cronograma, registra todo en MLflow y guarda los resultados | `correr()`, `etapa1_bcm()`, `etapa2_fcq()`, `guardar()` |
| `reportes.py` | Figuras y tablas finales | Genera las 9 figuras y las 2 tablas comparativas con las columnas Sí/No de cada criterio | `generar_todo()`, `tablas()`, `fig_*()` |

**Módulos de la v1 que se reutilizan (sin cambios de comportamiento):**
- `datasets.py`: paneles mensuales y limpieza de FCQ.
- `evaluation.py`: particiones Walk-Forward/holdout y métricas base. En esta versión se agregó el parámetro `gap` y la regla de mínimo 3 casos por clase para el AUC.
- `models.py`: función `ajustar_a_n`.
- `reporting.py`: estilo de figuras.
- `config.py`: rutas, semilla y grillas de hiperparámetros.

### 4.2 Scripts: `scripts/`

| Archivo | Para qué sirve | Cómo se usa |
|---|---|---|
| `run_hito2_demanda.py` | Ejecuta **todo** el experimento v2 desde la terminal y genera tablas y figuras | `python modelado/scripts/run_hito2_demanda.py` (opción `--sin-mlflow`) |
| `construir_notebook_hito2_demanda.py` | Regenera el notebook entregable (texto + código) si se cambian las explicaciones | `python modelado/scripts/construir_notebook_hito2_demanda.py` y luego ejecutar el notebook |
| `generar_informe_pdf_hito2_demanda.py` | Arma el **Informe comparativo de métricas (PDF)** del cronograma leyendo las tablas y figuras de `outputs/hito2_demanda/`. No re-entrena nada: si se vuelve a correr el experimento, basta con re-ejecutarlo para actualizar el PDF | `python modelado/scripts/generar_informe_pdf_hito2_demanda.py` (requiere `wkhtmltopdf`; si no está, deja un HTML para imprimir a PDF desde el navegador) |

### 4.3 Notebook: `notebooks/Hito2_v2_Demanda_Preentrenamiento_FineTuning.ipynb`

**Entregable del cronograma.** Ejecuta el pipeline completo y muestra, en este orden:
1. Validación del proxy de demanda.
2. Datasets y variables.
3. Esquema de validación.
4. Preentrenamiento en BCM.
5. Fine-tuning en FCQ.
6. Comparación contra los criterios.
7. Interpretabilidad.
8. Export de MLflow.
9. Conclusiones.

Cada sección incluye una celda "Lectura" que interpreta los resultados.

### 4.4 Datos generados: `data/processed/hito2_demanda/`

| Archivo | Contenido | Uso |
|---|---|---|
| `bcm_panel_mensual.csv` | Panel BCM (cepa × mes): nacimientos, camadas, **uso (= demanda)**, descarte, producción | Entrada del dataset de modelado |
| `fcq_panel_mensual.csv` | Panel FCQ con el mismo esquema. `produccion` = contabilidad del EDA v4 §8 (inicial por fila = uso + descarte) | Ídem |
| `bcm_pedidos_vs_entregas_mensual.csv` | Animales pedidos vs. entregados por cepa y mes en BCM | Validación del proxy (figura d01) |
| `bcm_validacion_proxy_demanda.json` | Indicadores de la validación: % entregado, correlación, anticipación, edades | Sección 3 de este documento |
| `bcm_dataset_demanda.csv` | **Lo que ve el modelo en BCM:** variables `*_rel`, `dem_*`, `nivel`, target `y` (demanda), `z` (escala relativa), `y_alerta` | Entrenamiento |
| `fcq_dataset_demanda.csv` | Ídem para FCQ | Fine-tuning y evaluación |

### 4.5 Resultados: `outputs/hito2_demanda/metricas/`

| Archivo | Contenido |
|---|---|
| **`tabla_preentrenamiento_BCM.csv`** | Tabla final de BCM: pinball y MAE de WF-CV; R², RMSE, MAE, MAPE, WAPE, pinball, cobertura 80 %, AUC alerta y ΔR² en el holdout; columnas Sí/No por criterio |
| **`tabla_comparativa_FCQ.csv`** | **Tabla final del cronograma** (datos reales): lo mismo por modelo × estrategia × escenario, más "Folds con fallback" |
| `metricas_preentrenamiento_BCM.csv` | Versión completa de la de BCM, con métricas de entrenamiento, hiperparámetros elegidos y tiempo |
| `metricas_entrenamiento_final_FCQ.csv` | Versión completa de la de FCQ |
| `metricas_walkforward_folds_FCQ.csv` | Métricas **fold por fold** en FCQ, con tamaño de entrenamiento y si se usó fallback |
| `busqueda_hiperparametros_BCM.csv` | Las 11 configuraciones probadas y su error en WF-CV |
| `predicciones_holdout_BCM.csv` / `predicciones_holdout_FCQ.csv` | Cada predicción del holdout: real (`y`), cuantiles `q10…q90`, producción en curso y etiqueta de alerta |
| `info_datos.json` | Tamaños de desarrollo y holdout, fechas de corte y % de meses en cero por escenario |
| `validacion_proxy_demanda_BCM.json` | Copia de la validación del proxy |
| **`mlflow_export_runs.csv`** | **Export de MLflow** (entregable): 42 runs = 11 de búsqueda de hiperparámetros + 5 de preentrenamiento + 26 de entrenamiento final |

### 4.6 Figuras: `outputs/hito2_demanda/figuras/`

| Figura | Qué muestra |
|---|---|
| `d01_validacion_proxy_y_anticipacion.png` | Pedidos vs. entregas en BCM y anticipación de los pedidos (justifica el enfoque) |
| `d02_series_demanda.png` | Demanda mensual por cepa en BCM y FCQ, con el holdout y la zona de FCQ sin uso registrado |
| `d03_intervalos_pronostico.png` | Intervalo del 80 %, mediana y valor real en el holdout (BCM y FCQ) |
| `d04_comparacion_holdout_FCQ.png` | MAE y pinball en el holdout de FCQ por modelo y estrategia, vs. línea base |
| `d05_ablacion_walkforward_FCQ.png` | Pinball de los 3 folds por estrategia: aporte del preentrenamiento |
| `d06_calibracion_cuantiles.png` | Calibración: frecuencia observada vs. cuantil nominal (diagonal = perfecto) |
| `d07_roc_alerta_BCM.png` | Curva ROC del componente de alertas en el holdout de BCM |
| `d08_importancia_variables.png` | Importancia de variables de los modelos de boosting (q50) |
| `d09_shap_lightgbm_FCQ.png` | SHAP del LightGBM aplicado a FCQ |

### 4.7 Modelos: `outputs/hito2_demanda/modelos/`

| Archivo | Qué es |
|---|---|
| `demanda_{xgboost,catboost,lightgbm}_preentrenado_BCM.pkl` | Modelos cuantílicos de boosting entrenados con todo BCM (uno por cuantil dentro del objeto) |
| `demanda_lstm_preentrenado_BCM.pt` | Pesos del LSTM preentrenado (PyTorch) |
| `demanda_*_finetuned_FCQ.*` | Los mismos modelos después del fine-tuning con el desarrollo de FCQ (escenario principal) |

---

## 5. Metodología: qué método se usó en cada paso y por qué

### 5.1 Target: demanda observada (uso) por cepa y mes

- **Qué:** `uso` = entregas a protocolos + animales destinados a reproducción + uso experimental (BCM), y `uso_calc` (FCQ, regla del EDA v4).
- **Por qué:** es la demanda efectiva de animales. Con faltantes poco frecuentes, lo atendido aproxima la demanda real (Weatherford & Pölt, 2002; Guo et al., 2012). Se validó con los pedidos de BCM (sección 3.3).

### 5.2 Horizonte de 2 meses

- **Qué:** para pronosticar la demanda del mes *T* solo se usa información hasta *T − 2*.
- **Por qué:** una decisión de apareamiento en el mes *t* produce crías en *t + 1* (gestación ~19–21 días) que recién pueden usarse desde *t + 2* (destete ~21 días; Hedrich, 2012; National Research Council, 2011). Un pronóstico a 1 mes llegaría tarde para decidir cuánto criar.

### 5.3 Pronóstico probabilístico: regresión cuantílica

- **Qué:** cada modelo estima los cuantiles 0.1, 0.3, 0.5, 0.7 y 0.9 de la demanda futura, minimizando la **pérdida pinball** (Koenker & Bassett, 1978; Koenker, 2005).
- **Por qué:**
  1. La demanda es muy incierta, y un número solo no alcanza para decidir.
  2. Producir el cuantil α de la demanda es la decisión óptima del problema clásico de producción bajo incertidumbre, el *newsvendor* (Arrow, Harris & Marschak, 1951; Khouja, 1999; Ban & Rudin, 2019). Esa decisión es la que se simulará en el Hito 3.
  3. q50 da el pronóstico puntual que piden las métricas del cronograma.
- **Implementación:**
  - XGBoost: objetivo nativo `reg:quantileerror` (documentación de XGBoost ≥ 2.0).
  - LightGBM: `objective="quantile"`.
  - CatBoost: `loss_function="Quantile:alpha=…"`.
  - LSTM: una sola red con una salida por cuantil y pinball promedio, el enfoque multi-cuantil de Wen et al. (2017).
- **Cuantiles sin cruces:** si un modelo predice q70 < q50, los cuantiles se reordenan. Es el procedimiento de *rearrangement* de Chernozhukov, Fernández-Val & Galichon (2010).

### 5.4 Escalado por nivel y modelos globales

- **Qué:** variables y target en escala log relativa al nivel de los últimos 6 meses observables: z = log(1 + y) − log(1 + nivel).
- **Por qué:**
  - BCM y FCQ tienen escalas muy distintas. El escalado por serie permite entrenar un modelo **global**, uno solo para todas las series, que aprende patrones relativos transferibles (Salinas et al., 2020; Montero-Manso & Hyndman, 2021).
  - Los cuantiles son **equivariantes** ante transformaciones monótonas (Koenker, 2005): el cuantil q de z se des-transforma exactamente al cuantil q de la demanda.

### 5.5 Variables

| Variable | Por qué |
|---|---|
| `dem_lagL_rel`, `dem_lagL1_rel`, `dem_lagL2_rel`, `dem_r3_rel` | Historia reciente de la demanda observable (autocorrelación) |
| `dem_cv6`, `dem_ceros6` | Variabilidad e **intermitencia**: la demanda de FCQ tiene muchos meses en cero, y su tratamiento es un problema propio del pronóstico de demanda intermitente (Croston, 1972; Syntetos & Boylan, 2005) |
| `nac_lagL_rel`, `nac_r3_rel`, `desc_lagL_rel`, `tasa_desc_r3` | Contexto de la colonia (producción y descarte recientes) |
| `mes_sin`, `mes_cos` | Estacionalidad con codificación cíclica |
| `es_rata`, `es_exocriada` (CatBoost: `especie`, `tipo_genetico`) | Atributos de cepa transferibles entre bioterios (Wistar no existe en BCM) |

### 5.6 Modelos

| Modelo | Por qué se usa | Referencia |
|---|---|---|
| XGBoost | Gradient boosting con regularización explícita. Referencia de la industria | Chen & Guestrin (2016) |
| LightGBM | Boosting eficiente con crecimiento por hojas | Ke et al. (2017) |
| CatBoost | Boosting ordenado y manejo nativo de categóricas | Prokhorenkova et al. (2018) |
| LSTM | Red recurrente para secuencias, baseline de deep learning | Hochreiter & Schmidhuber (1997). Entrenada con Adam (Kingma & Ba, 2015) y dropout (Srivastava et al., 2014) |
| Naive (cuantil empírico de 6 meses) | Línea base obligatoria: un modelo útil tiene que superarla | Hyndman & Athanasopoulos (2021, cap. 5) |

**Hiperparámetros:** se usan las mismas grillas de la v1 (rangos de la guía del Hito 2) y se elige la
configuración con menor pinball promedio en Walk-Forward CV sobre BCM.

### 5.7 Transferencia: preentrenamiento y fine-tuning

- **Qué:** se entrena con todo BCM y se ajusta con FCQ.
  - **Boosting:** se conservan los árboles de BCM y se agregan 60 árboles nuevos con learning rate 0.02 (`xgb_model` / `init_model`).
  - **LSTM:** se sigue entrenando desde los pesos de BCM con learning rate 3 × 10⁻⁴ y early stopping.
- **Por qué:** es aprendizaje por transferencia inductiva desde un dominio fuente grande hacia uno objetivo pequeño (Pan & Yang, 2010). Las representaciones aprendidas sirven como inicialización (Yosinski et al., 2014), y un learning rate menor evita "olvidar" lo aprendido (Howard & Ruder, 2018). Aplicar un modelo entrenado en otras series a series nuevas está validado empíricamente en pronóstico (Oreshkin et al., 2021).
- **Ablación:** se compara contra *solo preentrenado* y *desde cero* para medir el aporte del preentrenamiento.
- **Regla de mínimo de datos:** con menos de 9 filas (3 meses × 3 cepas) no se hace fine-tuning y se usa el modelo preentrenado. En pruebas, el LSTM ajustado con 3 filas divergía. Esto queda registrado en "Folds con fallback".

### 5.8 Validación: Walk-Forward 3-Fold + Holdout 50 %

- **Qué:**
  - Por bioterio, el 50 % final de los meses es el holdout (evaluación ciega).
  - El 50 % inicial se divide en 4 bloques temporales: fold *k* entrena con los bloques 1..*k* y valida en el *k* + 1 (ventana expansiva).
- **Por qué:** en series temporales la validación cruzada aleatoria filtra información del futuro. La evaluación debe respetar el orden temporal (Tashman, 2000; Bergmeir & Benítez, 2012; Hyndman & Athanasopoulos, 2021, §5.10). La partición es por mes, para que todas las cepas de un mes queden del mismo lado.

### 5.9 Métricas

| Métrica | Por qué |
|---|---|
| R², RMSE, MAE, MAPE (sobre q50) | Exigidas por el cronograma. El MAPE se calcula solo sobre meses con demanda > 0 porque con y = 0 no está definido (Hyndman & Koehler, 2006) |
| WAPE | Error total relativo. Alternativa robusta al MAPE cuando hay muchos ceros (Hyndman & Koehler, 2006) |
| Pérdida pinball | Regla de puntaje propia para cuantiles: mide a la vez calibración y precisión del pronóstico probabilístico (Gneiting & Raftery, 2007) |
| Cobertura del intervalo 80 % y curva de calibración | Un pronóstico probabilístico debe estar calibrado: el intervalo del 80 % debería contener ~80 % de los valores (Gneiting, Balabdaoui & Raftery, 2007) |
| AUC-ROC de la alerta | Exigida por el cronograma (Fawcett, 2006). Se reporta "n/d" si alguna clase tiene menos de 3 casos, porque con 1 o 2 casos el AUC solo puede tomar unos pocos valores y no es una estimación confiable |
| ΔR² = R²_train − R²_holdout | Diagnóstico de sobreajuste exigido por el cronograma |

### 5.10 Alerta de sobreproducción (AUC-ROC)

- **Qué:**
  - **Etiqueta:** 1 si la demanda real del mes *T* resultó **menor que la producción ya en curso**, es decir, las crías nacidas en *T − 1*, concebidas cuando se tomó la decisión. Indica que lo que ya se está criando va a sobrar.
  - **Puntaje:** P(demanda ≤ producción en curso), leída de la distribución que definen los cuantiles pronosticados.
- **Por qué:** conecta la alerta con la decisión real del bioterio ("¿lo que ya estoy criando va a sobrar?") y usa directamente el pronóstico probabilístico. En la v1 la alerta se basaba en la tasa de descarte histórica y no discriminaba (AUC ≈ 0.5).

### 5.11 Escenarios de FCQ

- **Principal (ventana con uso registrado):** may-2024 a abr-2025. Es el único tramo con uso cargado.
- **Sensibilidad (ventana completa):** hasta jun-2026, asumiendo que los meses sin uso cargado tuvieron demanda cero.
- **Por qué:** no se puede distinguir "no hubo uso" de "no se digitalizó". Evaluar sobre ceros que podrían ser falsos daría métricas engañosas, así que se separan los dos escenarios y se reportan ambos.

### 5.12 Registro y reproducibilidad

- Todas las corridas se registran en **MLflow** (Zaharia et al., 2018) con tags `etapa`, `modelo`, `estrategia`, `escenario` y `target`.
- Semilla fija (42) en Python, NumPy, PyTorch y cada librería de boosting. Dos corridas completas producen métricas idénticas.
- Interpretabilidad con SHAP (Lundberg & Lee, 2017).

---

## 6. Resultados y criterios de aceptación

### 6.1 Preentrenamiento — holdout BCM (feb-2017 a may-2019; 140 meses-cepa)

| Modelo | R² | MAE | MAPE % | WAPE % | Pinball | Cobertura 80 % | AUC alerta | ΔR² |
|---|---|---|---|---|---|---|---|---|
| XGBoost | 0.18 | 28.9 | 238 | 72.8 | 11.46 | 65 % | **0.81** | −0.17 |
| CatBoost | 0.12 | 28.9 | 184 | 73.0 | 12.22 | 30 % | **0.77** | 0.18 |
| LightGBM | 0.11 | 29.1 | 226 | 73.3 | 11.54 | 54 % | **0.79** | −0.04 |
| **LSTM** | **0.24** | 26.9 | 208 | 67.8 | **9.91** | **79 %** | **0.82** | −0.31 |
| Naive (cuantil 6 m) | 0.21 | 26.4 | 167 | 66.5 | 10.11 | 63 % | 0.83 | −0.25 |

*AUC calculado sobre 93 meses con alerta y 36 sin alerta.*

### 6.2 Entrenamiento final — holdout FCQ, ventana con uso (dic-2024 a abr-2025; 15 meses-cepa, 47 % en cero)

| Modelo | Estrategia | R² | MAE | Pinball | Cobertura 80 % | ΔR² |
|---|---|---|---|---|---|---|
| XGBoost | solo preentrenado | −1.61 | 14.4 | 4.41 | 87 % | 1.18 |
| XGBoost | desde cero | −63.6 | 74.4 | 20.22 | 53 % | 64.2 |
| XGBoost | fine-tuning | −1.68 | 13.8 | 5.81 | 73 % | 1.40 |
| CatBoost | solo preentrenado | −0.65 | 12.4 | **4.28** | 27 % | 0.23 |
| CatBoost | desde cero | −13.2 | 38.4 | 14.03 | 13 % | 14.2 |
| CatBoost | fine-tuning | −2.92 | 18.4 | 6.24 | 13 % | 3.20 |
| LightGBM | solo preentrenado | −2.20 | 14.4 | 4.59 | 73 % | 1.66 |
| LightGBM | desde cero | −664 | 223.3 | 73.68 | 7 % | 665 |
| LightGBM | fine-tuning | −12.2 | 31.4 | 10.10 | 67 % | 12.3 |
| LSTM | solo preentrenado | −0.38 | 10.8 | 4.40 | 87 % | 0.08 |
| LSTM | desde cero | −0.52 | 12.1 | 7.17 | 60 % | 0.14 |
| **LSTM** | **fine-tuning** | **−0.05** | **9.6** | 4.64 | 87 % | **−0.30** |
| Naive | línea base | −2.26 | 15.3 | 6.12 | 73 % | 1.93 |

*AUC de la alerta: n/d (solo 2 meses sin alerta en el holdout).*

### 6.3 Cumplimiento de criterios

| Criterio | BCM (preentrenamiento) | FCQ (entrenamiento final) |
|---|---|---|
| R² > 0.70 | No (0.11–0.24) | No |
| MAPE < 20 % | No (184–238 %) | No |
| **AUC > 0.75** | **Sí, los 4 modelos (0.77–0.82)** | n/d (2 casos negativos) |
| ΔR² < 0.15 | Sí: XGBoost, LightGBM, LSTM | Sí: LSTM (las 3 estrategias) |

### 6.4 Comparación con la versión 1 (nacimientos)

| Aspecto | v1 (nacimientos) | v2 (demanda) |
|---|---|---|
| AUC alertas (holdout BCM) | 0.41–0.51 | **0.77–0.82** |
| Incertidumbre del pronóstico | No | Sí, calibrada en BCM (LSTM 79 % / 80 % nominal) |
| Mejor modelo vs. línea base en FCQ (MAE) | 6.2 vs 9.6 (−36 %) | 9.6 vs 15.3 (−37 %) |
| Utilidad para decidir cuánto criar | Indirecta | Directa (cuantiles → política de producción en el Hito 3) |

Las métricas de error de las dos versiones **no son comparables entre sí**, porque miden variables distintas.

---

## 7. Limitaciones

1. **Pocos datos en FCQ.**
   - El holdout del escenario principal tiene 15 meses-cepa, y el primer fold de Walk-Forward entrena con 6 filas.
   - Diferencias de pocos animales/mes entre modelos están dentro del ruido.
2. **Uso de FCQ 2025-2026 sin registrar.** No se sabe si esos meses no tuvieron uso o no se digitalizaron. El escenario de sensibilidad muestra que, si fueran ceros reales, el holdout queda dominado por ceros (97 %) y las métricas no son informativas.
3. **Wistar.** Tiene un solo mes con uso registrado, y su serie es casi toda cero.
4. **R² y MAPE en demanda intermitente.** Son métricas poco adecuadas para series con muchos ceros (Hyndman & Koehler, 2006). Se sugiere proponer a la tutora complementarlas con pinball, WAPE y cobertura.
5. **Calibración en FCQ.** Los modelos sobreestiman la demanda del holdout de FCQ, porque en ese período el uso bajó. Hay que recalibrar con más datos.
6. **Fine-tuning con resultados mixtos.** Mejora a LSTM y XGBoost en MAE, y empeora a CatBoost y LightGBM: con 15 filas, ajustar agrega casi tanto ruido como señal.
7. **Producción de FCQ.** Usa la contabilidad por filas del EDA v4. Puede contar más de una vez una misma camada registrada en varias fotos, una limitación ya documentada en el EDA. Solo afecta a la etiqueta de alerta de FCQ.

---

## 8. Guía de ejecución manual

### 8.1 Requisitos

1. Python ≥ 3.10.
2. Instalar dependencias desde la raíz del repo: `pip install -r modelado/requirements.txt`.
3. Datos:
   - BCM: `DATASET/limpieza/est_clean.csv` y `DATASET/limpieza/pedidos_model_clean.csv`, ya incluidos en el repo.
   - FCQ: descargar `FCQ_Digitalizado` del Drive del proyecto como `.xlsx` y copiarlo en `modelado/data/raw_fcq/FCQ_Digitalizado.xlsx`. No se sube a GitHub.

### 8.2 Opción A — todo con un comando

```bash
# desde la raiz del repositorio (bioterio-proyecto-2)
python modelado/scripts/run_hito2_demanda.py
```

- Tarda unos 1–2 minutos en CPU.
- Imprime una línea por modelo con las métricas de BCM y de FCQ.
- Al terminar, los resultados quedan en `modelado/outputs/hito2_demanda/`.
- Para actualizar el PDF entregable con esos resultados: `python modelado/scripts/generar_informe_pdf_hito2_demanda.py`.

### 8.3 Opción B — el notebook entregable

1. **Local:** `jupyter notebook modelado/notebooks/Hito2_v2_Demanda_Preentrenamiento_FineTuning.ipynb` y "Run All".
2. **Google Colab:**
   - Subir el notebook o clonar el repo.
   - Descomentar las líneas de la primera celda (`git clone`, `%cd`, `pip install`).
   - Copiar el Excel de FCQ a `modelado/data/raw_fcq/`.
   - Ejecutar todo.

### 8.4 Opción C — paso a paso en una consola de Python

Sirve para entender o depurar cada etapa por separado:

```python
import sys; sys.path.insert(0, "modelado/src")
from bioterio_ml.demanda import datos, features, experimento as X, reportes as R
from bioterio_ml.demanda.config_demanda import CFG

# 1) Datos y validacion del proxy
pb, pf = datos.cargar_paneles()                       # paneles BCM y FCQ (+ columna produccion)
proxy, ped_vs_ent = datos.validar_proxy_demanda_bcm()
print(proxy)                                          # % entregado, correlacion, anticipacion...

# 2) Variables y targets
dfb, dfb_full = features.construir_features_demanda(pb), features.construir_features_demanda(pb, filtrar=False)
dff, dff_full = features.construir_features_demanda(pf), features.construir_features_demanda(pf, filtrar=False)
dfb.head()

# 3) Etapa 1: preentrenamiento en BCM (grilla + WF-CV + holdout + modelo final)
met_bcm, grid_bcm, pred_bcm, pre, dev_b, hold_b = X.etapa1_bcm(dfb, dfb_full, mlf=None)

# 4) Etapa 2: FCQ, escenario principal (ventana con uso registrado)
met_fcq, folds_fcq, pred_fcq, info, dev_f, hold_f = X.etapa2_fcq(
    dff, dff_full, pre, "FCQ_ventana_uso", CFG.fcq_fin_ventana_uso, mlf=None)
met_fcq[["modelo", "estrategia", "holdout_MAE", "holdout_pinball", "holdout_R2", "dR2"]]

# 5) Usar un modelo para pronosticar (ej. LSTM con fine-tuning sobre todo el desarrollo de FCQ)
m = pre["lstm"].finetune(dev_f, dff_full)
cuantiles = m.predict(hold_f, dff_full)               # columnas = q10, q30, q50, q70, q90
```

Para correr todo y generar figuras y tablas desde la consola:
`res = X.correr(usar_mlflow=True); R.generar_todo(res)`.

### 8.5 Ver los experimentos en MLflow

```bash
mlflow ui --backend-store-uri sqlite:///modelado/mlruns/mlflow.db
# abrir http://127.0.0.1:5000 -> experimento "Hito2_v2_Demanda_Preentrenamiento_FineTuning"
```

Para el entregable "capturas de MLflow":
1. Captura de la lista de runs filtrada por `tags.etapa`.
2. Captura de la vista "Compare" de los runs de `entrenamiento_final`.

El CSV ya exportado es `outputs/hito2_demanda/metricas/mlflow_export_runs.csv`.

### 8.6 Cambiar parámetros

Todo se modifica en `src/bioterio_ml/demanda/config_demanda.py`:

| Parámetro | Efecto |
|---|---|
| `horizonte` | Meses de anticipación del pronóstico (por defecto 2) |
| `cuantiles` | Cuantiles estimados. Deben incluir 0.1, 0.5 y 0.9 |
| `holdout_frac`, `n_folds_wf` | Protocolo de validación (cronograma: 0.5 y 3) |
| `fcq_fin_ventana_uso` | Fin del escenario principal de FCQ (ampliarlo si se digitaliza más uso) |
| `min_filas_fine_tuning`, `min_filas_desde_cero` | Mínimo de datos para entrenar con FCQ |
| `MOD.ft_boost_rounds`, `MOD.ft_learning_rate`, `MOD.ft_lstm_lr` | Intensidad del fine-tuning |

Las grillas de hiperparámetros están en `src/bioterio_ml/config.py` (`ConfigModelos`).

### 8.7 Problemas frecuentes

| Síntoma | Causa y solución |
|---|---|
| `FileNotFoundError ... FCQ_Digitalizado.xlsx` | Falta el Excel de FCQ en `modelado/data/raw_fcq/` |
| `ModuleNotFoundError: bioterio_ml` | Ejecutar desde la raíz del repo, o agregar `modelado/src` al `sys.path` |
| Error de XGBoost con `reg:quantileerror` | Versión de XGBoost < 2.0: `pip install -U xgboost` |
| Runs duplicados en MLflow | Cada ejecución agrega runs nuevos. Para un export limpio, borrar el experimento desde la UI o filtrar por fecha |
| Métricas distintas a las de este documento | Verificar versiones de librerías y que el Excel de FCQ sea el mismo |

---

## 9. Referencias bibliográficas

**Gradient boosting, redes y entrenamiento**
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794. https://doi.org/10.1145/2939672.2939785
- Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems 30* (NeurIPS 2017).
- Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). CatBoost: Unbiased boosting with categorical features. *Advances in Neural Information Processing Systems 31* (NeurIPS 2018). https://arxiv.org/abs/1706.09516
- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *ICLR 2015*. https://arxiv.org/abs/1412.6980
- Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research, 15*, 1929–1958.
- XGBoost developers. *Quantile Regression* (documentación, versión ≥ 2.0). https://xgboost.readthedocs.io/en/stable/python/examples/quantile_regression.html

**Regresión cuantílica y pronóstico probabilístico**
- Koenker, R., & Bassett, G. (1978). Regression quantiles. *Econometrica, 46*(1), 33–50. https://doi.org/10.2307/1913643
- Koenker, R. (2005). *Quantile Regression*. Cambridge University Press.
- Chernozhukov, V., Fernández-Val, I., & Galichon, A. (2010). Quantile and probability curves without crossing. *Econometrica, 78*(3), 1093–1125.
- Wen, R., Torkkola, K., Narayanaswamy, B., & Madeka, D. (2017). A multi-horizon quantile recurrent forecaster. *NIPS 2017 Time Series Workshop*. https://arxiv.org/abs/1711.11053
- Gneiting, T., & Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. *Journal of the American Statistical Association, 102*(477), 359–378. https://doi.org/10.1198/016214506000001437
- Gneiting, T., Balabdaoui, F., & Raftery, A. E. (2007). Probabilistic forecasts, calibration and sharpness. *Journal of the Royal Statistical Society: Series B, 69*(2), 243–268. https://doi.org/10.1111/j.1467-9868.2007.00587.x
- Salinas, D., Flunkert, V., Gasthaus, J., & Januschowski, T. (2020). DeepAR: Probabilistic forecasting with autoregressive recurrent networks. *International Journal of Forecasting, 36*(3), 1181–1191. https://doi.org/10.1016/j.ijforecast.2019.07.001

**Pronóstico de series temporales, demanda intermitente y validación**
- Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and Practice* (3.ª ed.). OTexts. https://otexts.com/fpp3/
- Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting, 22*(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001
- Croston, J. D. (1972). Forecasting and stock control for intermittent demands. *Operational Research Quarterly, 23*(3), 289–303.
- Syntetos, A. A., & Boylan, J. E. (2005). The accuracy of intermittent demand estimates. *International Journal of Forecasting, 21*(2), 303–314. https://doi.org/10.1016/j.ijforecast.2004.10.001
- Montero-Manso, P., & Hyndman, R. J. (2021). Principles and algorithms for forecasting groups of time series: Locality and globality. *International Journal of Forecasting, 37*(4), 1632–1653. https://doi.org/10.1016/j.ijforecast.2021.03.004
- Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: An analysis and review. *International Journal of Forecasting, 16*(4), 437–450. https://doi.org/10.1016/S0169-2070(00)00065-0
- Bergmeir, C., & Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation. *Information Sciences, 191*, 192–213. https://doi.org/10.1016/j.ins.2011.12.028
- Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition Letters, 27*(8), 861–874. https://doi.org/10.1016/j.patrec.2005.10.010

**Transferencia de conocimiento**
- Pan, S. J., & Yang, Q. (2010). A survey on transfer learning. *IEEE Transactions on Knowledge and Data Engineering, 22*(10), 1345–1359. https://doi.org/10.1109/TKDE.2009.191
- Day, O., & Khoshgoftaar, T. M. (2017). A survey on heterogeneous transfer learning. *Journal of Big Data, 4*, 29. https://doi.org/10.1186/s40537-017-0089-0
- Vapnik, V., & Vashist, A. (2009). A new learning paradigm: Learning using privileged information. *Neural Networks, 22*(5–6), 544–557. https://doi.org/10.1016/j.neunet.2009.06.042
- Oreshkin, B. N., Carpov, D., Chapados, N., & Bengio, Y. (2021). Meta-learning framework with applications to zero-shot time-series forecasting. *Proceedings of the AAAI Conference on Artificial Intelligence, 35*(10), 9242–9250. https://ojs.aaai.org/index.php/AAAI/article/view/17115
- Yosinski, J., Clune, J., Bengio, Y., & Lipson, H. (2014). How transferable are features in deep neural networks? *Advances in Neural Information Processing Systems 27* (NIPS 2014).
- Howard, J., & Ruder, S. (2018). Universal language model fine-tuning for text classification. *Proceedings of ACL 2018*, 328–339. https://doi.org/10.18653/v1/P18-1031

**Demanda no observada y decisión de producción**
- Weatherford, L. R., & Pölt, S. (2002). Better unconstraining of airline demand data in revenue management systems for improved forecast accuracy and greater revenues. *Journal of Revenue and Pricing Management, 1*(3), 234–254. https://doi.org/10.1057/palgrave.rpm.5170027
- Guo, P., Xiao, B., & Li, J. (2012). Unconstraining methods in revenue management systems: Research overview and prospects. *Advances in Operations Research, 2012*, 270910. https://doi.org/10.1155/2012/270910
- Arrow, K. J., Harris, T., & Marschak, J. (1951). Optimal inventory policy. *Econometrica, 19*(3), 250–272. https://doi.org/10.2307/1906813
- Khouja, M. (1999). The single-period (news-vendor) problem: Literature review and suggestions for future research. *Omega, 27*(5), 537–553. https://doi.org/10.1016/S0305-0483(99)00017-1
- Ban, G.-Y., & Rudin, C. (2019). The big data newsvendor: Practical insights from machine learning. *Operations Research, 67*(1), 90–108. https://doi.org/10.1287/opre.2018.1757

**Interpretabilidad y seguimiento de experimentos**
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems 30* (NeurIPS 2017). https://arxiv.org/abs/1705.07874
- Zaharia, M., et al. (2018). Accelerating the machine learning lifecycle with MLflow. *IEEE Data Engineering Bulletin, 41*(4), 39–45.

**Dominio: bioterios y animales de laboratorio**
- Ferreira, C. R., Mazzarotto, G. A. C. A., & Silveira, G. F. (2021). Zootechnical data analysis in a breeding animal facility: Tracing the patterns of mouse production. *Laboratory Animal Research, 37*(1), 34. https://doi.org/10.1186/s42826-020-00082-w
- Castro, I. M. (2023). *Desenvolvimento de sistema de gestão integrada de biotérios apoiado por inteligência artificial* [Dissertação de Mestrado, ICTB – Fundação Oswaldo Cruz]. https://www.arca.fiocruz.br/handle/icict/61667
- Hedrich, H. J. (Ed.). (2012). *The Laboratory Mouse* (2.ª ed.). Academic Press.
- National Research Council. (2011). *Guide for the Care and Use of Laboratory Animals* (8.ª ed.). The National Academies Press. https://doi.org/10.17226/12910
- NC3Rs. *Colony management scenarios and strategies*. https://nc3rs.org.uk/3rs-resources/colony-management-scenarios-and-strategies
- Russell, W. M. S., & Burch, R. L. (1959). *The Principles of Humane Experimental Technique*. Methuen.
