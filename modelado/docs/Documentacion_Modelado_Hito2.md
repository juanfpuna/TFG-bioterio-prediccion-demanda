# Documentación técnica — Hito 2 / Experimento 2
## Preentrenamiento (Dataset BCM) y fine-tuning (Bioterio FCQ) de modelos predictivos de demanda animal

**Proyecto II — Facultad Politécnica, Universidad Nacional de Asunción**
Módulo de Análisis Predictivo para el Sistema Integral de Gestión de Bioterios (SIGB)
Integrantes: Fabrizio José Ruiz Diaz Benitez, Juan José Delvalle Santacruz
Versión 1.0 — 6 de octubre de 2026

---

## Índice

1. Resumen ejecutivo
2. Punto de partida: estado del repositorio
3. Arquitectura del pipeline y estructura de archivos
4. Datos: construcción de los datasets de modelado
5. Formulación del problema: targets y variables
6. Modelos
7. Estrategia de transferencia (preentrenamiento → fine-tuning)
8. Protocolo de validación y métricas
9. Registro de experimentos (MLflow) y reproducibilidad
10. Resultados
11. Discusión y limitaciones
12. Próximos pasos recomendados
13. Cómo ejecutar
14. Referencias bibliográficas

---

## 1. Resumen ejecutivo

Se implementó el pipeline completo del Experimento 2 definido en el cronograma de entregables:
preentrenamiento sobre el Dataset BCM, fine-tuning y entrenamiento final sobre los datos reales del Bioterio
FCQ, validación Walk-Forward 3-Fold + Holdout 50 %, cálculo de R², RMSE, MAE, MAPE, AUC-ROC y ΔR², y registro
de todas las corridas en MLflow.

Se desarrollaron **CatBoost, LightGBM y un baseline LSTM**, y se incorporó **XGBoost como modelo de referencia**
dentro del mismo pipeline (en el repositorio no había todavía ningún modelo entrenado; ver §2). Los cuatro
modelos comparten exactamente los mismos datos, variables, particiones y métricas, y se comparan además contra
dos **líneas base ingenuas** (media de los últimos 6 meses y "mismo valor que el mes anterior").

**Resultado principal.** Ningún modelo alcanza los criterios de aceptación del cronograma (R² > 0.70,
MAPE < 20 %, AUC-ROC > 0.75) en el holdout de FCQ. El análisis muestra que el cuello de botella son los
**datos**, no los algoritmos:

- La serie mensual de nacimientos por cepa es muy ruidosa incluso en BCM: la mejor predicción posible con
  la información disponible apenas supera a "repetir la media de los últimos 6 meses" (R² holdout ≈ 0.28).
- En FCQ, el tramo de holdout (jul-2025 a jun-2026) tiene **75 % de meses-cepa sin nacimientos registrados** y
  solo 9 meses con información de uso/descarte (8 de una clase y 1 de la otra), por lo que el R² no es
  informativo y el AUC-ROC no se puede estimar de forma confiable.

Aun así, los resultados permiten conclusiones útiles: (i) los modelos de ML **reducen el MAE ≈ 26–36 %**
respecto de las líneas base ingenuas en FCQ (≈ 6.2–7.1 vs. 9.6 animales/mes); (ii) el **preentrenamiento en BCM
actúa como regularizador**: en los modelos de boosting el entrenamiento "desde cero" con FCQ sobreajusta
(ΔR² ≈ 1.0) y el fine-tuning lo reduce a ΔR² ≈ 0.29–0.36. Se proponen pasos concretos de mejora de datos (§12).

---

## 2. Punto de partida: estado del repositorio

Se revisó el repositorio `juanfpuna/bioterio-proyecto-2` (rama `master`, sincronizada con GitHub el 06/10/2026,
commit `499e654`). Contenido encontrado:

| Archivo / carpeta | Contenido |
|---|---|
| `Analisis_BCM_Fabrizio.ipynb`, `Analisis_BCM_Juan.ipynb`, `Analisis_Unificado.ipynb` | EDA del Dataset BCM (Hito 1) |
| `analisis_brecha_g.ipynb`, `analisis_exploratorio_d.ipynb`, `analisis_exploratorio_g.ipynb` | Brecha producción/uso, limpieza de outliers, preparación de datasets |
| `Data_Processing - Belen - ejemplo.ipynb` | Notebook de ejemplo (otro dominio) |
| `DATASET/*.csv` | Export crudo de BCM (2019-06-18) |
| `DATASET/limpieza/*.csv` | Tablas limpias de BCM (`est_clean`, `nacimientos_clean`, `descartes_clean`, `pedidos_*`) |

**No había ningún modelo (XGBoost ni otro) implementado en el repositorio.** Las únicas menciones a
"XGBoost"/"LSTM" eran texto dentro de salidas de notebooks de EDA. Por decisión del equipo, se desarrollaron
CatBoost, LightGBM y LSTM, y se incluyó XGBoost como referencia en el mismo pipeline; si existe una versión
propia de XGBoost fuera del repositorio, puede reemplazar a la de referencia sin cambiar el resto (misma
interfaz `fit / finetune / predict`).

---

## 3. Arquitectura del pipeline y estructura de archivos

Todo lo nuevo vive en la carpeta `modelado/` del repositorio, separado de los notebooks de EDA:

```
modelado/
├── README.md                         guía rápida
├── requirements.txt
├── docs/
│   └── Documentacion_Modelado_Hito2.md   (este documento)
├── src/bioterio_ml/                  paquete Python reutilizable (también lo usará la API del Experimento 3)
│   ├── config.py        rutas, semillas, definiciones de negocio, hiperparámetros
│   ├── datasets.py      paneles mensuales BCM y FCQ (incluye el port de la limpieza FCQ v4)
│   ├── features.py      variables, escalado por nivel, targets, secuencias para el LSTM
│   ├── models.py        XGBoost / CatBoost / LightGBM / LSTM / líneas base, con fit-finetune-predict
│   ├── evaluation.py    particiones temporales (Walk-Forward, Holdout) y métricas
│   ├── experiment.py    orquestación: preentrenamiento → fine-tuning + MLflow
│   └── reporting.py     figuras y tablas comparativas
├── scripts/
│   ├── run_experimento.py        corre todo desde la terminal
│   └── construir_notebook.py     regenera el notebook entregable
├── notebooks/
│   └── Hito2_Preentrenamiento_FineTuning.ipynb   ENTREGABLE (ejecutado, con salidas)
├── data/
│   ├── raw_fcq/FCQ_Digitalizado.xlsx   (no se versiona en git; ver §13)
│   └── processed/                      datasets de modelado generados (CSV)
├── outputs/
│   ├── metricas/      tablas comparativas, métricas por fold, predicciones, export MLflow
│   ├── figuras/       01–08 *.png
│   └── modelos/       modelos preentrenados (BCM) y ajustados (FCQ)
└── mlruns/mlflow.db   base de MLflow (SQLite)
```

Flujo de datos:

```
 est_clean.csv (BCM, Hito 1) ──► panel mensual BCM ─┐                     ┌─► Etapa 1: preentrenamiento
                                                    ├─► features + targets ┤     (grilla + WF-CV + holdout BCM)
 FCQ_Digitalizado.xlsx ─► limpieza v4 ─► panel FCQ ─┘   (mismo esquema)    └─► Etapa 2: FCQ
                         consolidación                                          solo_preentrenado / desde_cero /
                                                                                fine_tuning (WF-CV + holdout FCQ)
                                                                                         │
                                                         MLflow + tablas + figuras ◄─────┘
```

Separar el código en un paquete (en lugar de dejarlo solo en el notebook) sigue las prácticas recomendadas de
ingeniería de ML (Sculley et al., 2015): evita duplicar lógica entre el notebook, los scripts y la futura API,
y permite que el mismo código produzca siempre los mismos resultados.

---

## 4. Datos: construcción de los datasets de modelado

### 4.1 Esquema común (panel mensual)

Ambos bioterios se transforman a un **panel**: una fila por cepa y por mes, con el mismo conjunto de columnas.
Esto es lo que hace posible el fine-tuning: el modelo entrenado con BCM recibe en FCQ exactamente las mismas
variables con el mismo significado.

| Columna | BCM (fuente: `DATASET/limpieza/est_clean.csv`) | FCQ (fuente: `FCQ_Digitalizado.xlsx`) |
|---|---|---|
| `nacimientos` | Σ `num_ani` de eventos `util = nasc` | Σ `cantidad_inicial` de la **camada consolidada** (fila más antigua de cada `codigo`) |
| `n_camadas` | n.º de eventos `nasc` | n.º de códigos de camada |
| `uso` | `forn` (entregas a protocolos) + `acas` (destinados a apareamiento) + `desc` clasificados como *Experimental* | `uso_calc` (regla por fila, §8 del notebook FCQ v4) |
| `descarte` | `desc` clasificados como *Zootécnico/Similar* u *Otro/No clasificado* | `descarte_calc` |
| fecha | fecha del evento (`date_hoje`) | nacimientos: `fecha_nacimiento`; uso/descarte: `fecha_registro` (si falta, nacimiento) |
| `especie`, `tipo_genetico` | según la cepa (tabla en `config.ATRIBUTOS_CEPA`) | ídem |

La definición de **uso** sigue la acordada en el EDA de FCQ: "no distinguimos entre uso experimental y uso para
nuevas reproducciones; todo cuenta como uso". Por eso en BCM se suman entregas (`forn`) y apareamientos
(`acas`). Los descartes tipo *Transferencia* no se cuentan (no son una salida real de la colonia).

**Fecha de evento vs. fecha de nacimiento.** Uso y descarte se fechan en el mes en que **ocurrieron** (no en el
mes de nacimiento de los animales). En BCM la mediana entre nacimiento y descarte es de 75 días y entre
nacimiento y entrega de 56 días; si se fecharan por cohorte de nacimiento, el uso/descarte de un mes no se
conocería hasta 2–5 meses después y usarlo como variable con rezago de 1 mes sería *data leakage*.

### 4.2 BCM

- 18.293 eventos limpios (Hito 1) → panel de **5 cepas × 58 meses = 290 filas** (ago-2014 a may-2019).
- Agrupamiento por línea genética: todas las sublíneas Swiss (A…E, Swiss-1, Swiss-2, CFW) → *Swiss*;
  C57BL/6 + C57BL06WT → *C57BL/6*; S129KO + S129WT + 129/SV-E → *129*; *Balb/c*; *C3H*.
- Excluidos: registros *Test*; DBA/1J y AG129 (más del 90 % de meses en cero, no forman una serie usable);
  junio 2019 (el export es del 18/06, mes incompleto).

### 4.3 FCQ

La limpieza es un **port exacto** (`datasets.py`) de la lógica del notebook `FCQ_Limpieza_EDA_Consolidacion_v4`
(EDA final del equipo), para que el preentrenamiento y el fine-tuning partan del mismo criterio:

| Paso | Filas |
|---|---|
| Filas crudas (todas las hojas del Excel) | 1.520 |
| − Filas fantasma | 14 |
| − Código tachado / ilegible / lectura incierta | 204 |
| − Código con formato inválido | 116 |
| − Fecha de nacimiento con formato inválido | 206 |
| − Fecha de registro con formato inválido | 99 |
| − Cantidad no numérica o negativa | 141 |
| **Filas válidas** | **740** |
| **Camadas consolidadas** (una por `codigo`) | **190** (179 con fecha de nacimiento válida) |

El panel FCQ resultante tiene **3 cepas × 26 meses = 78 filas** (may-2024 a jun-2026). Totales: Albinos Suizos
601 nacimientos, Balb-c 473, Wistar 118. El porcentaje de meses sin nacimientos registrados es 38 % (SW), 46 %
(BA) y 81 % (WI). El detalle de las filas descartadas queda en `data/processed/fcq_log_descartes.csv`.

### 4.4 Archivos generados

| Archivo | Descripción |
|---|---|
| `data/processed/bcm_panel_mensual.csv`, `fcq_panel_mensual.csv` | Paneles con el esquema común |
| `data/processed/bcm_dataset_modelado.csv`, `fcq_dataset_modelado.csv` | Panel + variables + targets (lo que ve el modelo) |
| `data/processed/fcq_consolidado.csv` | Camadas consolidadas de FCQ |
| `data/processed/fcq_uso_descarte_filas.csv` | Uso/descarte por fila de FCQ, con el caso aplicado |
| `data/processed/fcq_log_descartes.csv` | Filas de FCQ descartadas y motivo |
| `*_horizonte3.csv` | Ídem para el análisis de sensibilidad (§10.4) |

---

## 5. Formulación del problema: targets y variables

### 5.1 Target de regresión

**Nacimientos del mes *t* para cada cepa** (pronóstico a 1 mes), tal como se definió en
`Hito2_Resumen_y_Parametros.md`. Como sensibilidad se evalúa también el promedio de los próximos 3 meses (§10.4).

### 5.2 Escalado por nivel (clave para la transferencia)

BCM produce del orden de 50–100 animales por cepa y por mes; FCQ, del orden de 0–60. Un árbol de decisión
entrenado en BCM no puede extrapolar fuera del rango de valores que vio, y un modelo que aprende "en Balb/c
nacen ~70 por mes" no sirve en otro bioterio. Por eso **todas las magnitudes se expresan en escala logarítmica
relativa al nivel reciente de cada serie**, como hace el escalado por serie de DeepAR (Salinas et al., 2020):

  z_t = log(1 + y_t) − log(1 + nivel_t),  con nivel_t = media(y_{t−6}, …, y_{t−1})

El modelo predice *z_t* y luego se vuelve a animales/mes: ŷ_t = exp(ẑ_t + log(1 + nivel_t)) − 1.
Así lo que se aprende en BCM son patrones **relativos** ("si el uso del mes pasado fue el doble de lo habitual,
la producción tiende a subir"), que sí son transferibles entre bioterios. **Todas las métricas se calculan en la
escala original** (animales/mes).

### 5.3 Variables de entrada

Todas usan solo información hasta el mes *t − 1* (desplazamiento ≥ 1), para evitar fuga de información.

| Grupo | Variable | Descripción |
|---|---|---|
| Historia de nacimientos | `nac_lag1_rel`, `nac_lag2_rel`, `nac_lag3_rel` | Nacimientos de t−1, t−2, t−3 relativos al nivel |
| | `nac_r3_rel` | Media móvil de 3 meses relativa al nivel |
| | `nac_cv6` | Coeficiente de variación de los últimos 6 meses (volatilidad) |
| | `frac_ceros6` | Fracción de meses sin nacimientos en los últimos 6 |
| Camadas | `camadas_lag1_rel` | Camadas de t−1 relativas a su media de 6 meses |
| Demanda / uso | `uso_lag1_rel`, `uso_r3_rel` | Uso de t−1 y media de 3 meses, relativos al nivel |
| Descarte | `desc_lag1_rel`, `desc_r3_rel` | Descarte de t−1 y media de 3 meses, relativos al nivel |
| | `tasa_desc_lag1`, `tasa_desc_r3` | descarte / (descarte + uso) del mes anterior y de los últimos 3 meses |
| Estacionalidad | `mes_sin`, `mes_cos` | Codificación cíclica del mes del año |
| Cepa (transferible) | `es_rata`, `es_exocriada` | Atributos biológicos en lugar de la identidad de la cepa |

**Por qué atributos y no la cepa.** Wistar (rata) no existe en BCM y las cepas de BCM y FCQ no coinciden 1 a 1.
Se describe cada cepa por **especie** (ratón/rata) y **tipo genético** (endocriada/exocriada), atributos que sí
se comparten entre bioterios. CatBoost recibe estas dos variables como categóricas nativas (su ventaja
diferencial, Prokhorenkova et al., 2018); XGBoost y LightGBM, como indicadores 0/1.

**Variables sugeridas en la guía que no se incluyeron:** *pedidos del período anterior* (no existe equivalente
en FCQ; incluirla rompería el esquema común) y *proporción de sexos* (cobertura muy baja y heterogénea en FCQ).
Ambas pueden agregarse si el SIGB las provee.

### 5.4 Target binario (componente de alertas, AUC-ROC)

`y_bin = 1` si la **tasa de descarte del mes** — descarte / (descarte + uso) — supera un umbral; `NaN` si en el
mes no hubo salidas registradas. Como el umbral exacto sigue pendiente de definir con el bioterio, se adoptó como
**propuesta** la mediana de la tasa en el tramo de entrenamiento de cada bioterio (BCM: 0.44; FCQ: 0.88), lo que
da clases aproximadamente balanceadas y un AUC interpretable. Es un parámetro (`config.ConfigProblema.umbral_alerta`)
que se puede fijar en un valor acordado (por ejemplo 0.5) sin tocar el resto del código.

---

## 6. Modelos

Todos los modelos implementan la misma interfaz (`models.py`) con **dos cabezas**: una de regresión (predice
*z_t*) y una de clasificación (probabilidad de alerta).

### 6.1 Gradient boosting (XGBoost, LightGBM, CatBoost)

El *gradient boosting* construye un ensamble aditivo de árboles de decisión, donde cada árbol nuevo se ajusta al
gradiente de la pérdida de los anteriores (Friedman, 2001). Es la familia de referencia para datos tabulares
(Grinsztajn et al., 2022) y dominó competencias de pronóstico como M5 (Makridakis et al., 2022).

| Modelo | Qué lo distingue | Uso en este proyecto |
|---|---|---|
| **XGBoost** (Chen & Guestrin, 2016) | Regularización L1/L2 explícita en la función objetivo, crecimiento por niveles | Referencia |
| **LightGBM** (Ke et al., 2017) | Crecimiento por hojas (*leaf-wise*), histogramas, muy rápido | Desarrollado |
| **CatBoost** (Prokhorenkova et al., 2018) | *Ordered boosting* (reduce el sesgo de predicción) y codificación nativa de categóricas | Desarrollado |

Hiperparámetros: se evaluó una grilla chica de 3 configuraciones por modelo dentro de los rangos sugeridos en
`Hito2_Resumen_y_Parametros.md`, eligiendo la de menor RMSE promedio en Walk-Forward CV sobre BCM
(`outputs/metricas/busqueda_hiperparametros_BCM.csv`). Configuraciones elegidas:

| Modelo | Configuración elegida |
|---|---|
| XGBoost | n_estimators 200, max_depth 6, learning_rate 0.1, subsample 0.8, colsample_bytree 0.8, min_child_weight 10, reg_lambda 5 |
| CatBoost | iterations 500, depth 6, learning_rate 0.05, l2_leaf_reg 3 |
| LightGBM | n_estimators 200, num_leaves 7, max_depth 3, learning_rate 0.05, min_child_samples 20, subsample 0.8, colsample_bytree 0.8, reg_lambda 5 |

Cuando se entrena con FCQ (decenas de filas), la cantidad mínima de observaciones por hoja se escala a ≈ 10 % de
las filas (mínimo 3), porque un `min_child_samples = 20` pensado para BCM impediría cualquier división.

### 6.2 LSTM (baseline de deep learning)

Una red LSTM (Hochreiter & Schmidhuber, 1997) recibe la **secuencia de los últimos 6 meses** de cada cepa
(nacimientos, uso y descarte relativos al nivel, tasa de descarte, mes en seno/coseno) más los atributos de la
cepa, y produce las dos salidas (regresión y logit de alerta). Arquitectura (PyTorch):

```
secuencia (6 × 6) ─► LSTM(hidden 32, 1 capa) ─► h_T ─► [h_T ; especie, tipo] ─► Dense(32, ReLU) ─► Dropout(0.2) ─► Dense(2)
```

Entrenamiento: pérdida multitarea MSE(z) + 0.5·BCE(alerta), optimizador Adam (Kingma & Ba, 2015) con
lr = 0.001 y *weight decay* 1e-4, dropout 0.2 (Srivastava et al., 2014), *gradient clipping* 1.0, hasta 100
épocas con *early stopping* (paciencia 15) sobre el último 15 % de meses del tramo de entrenamiento. Se
probaron 2 configuraciones (32 unidades / 1 capa y 64 unidades / 2 capas); se eligió la primera.

### 6.3 Líneas base ingenuas

En pronóstico es obligatorio comparar contra métodos ingenuos (Hyndman & Athanasopoulos, 2021, §5.2): un
modelo que no los supera no aporta valor. Se usan **Naive (media 6 m)** — el mes próximo igual al promedio de
los últimos 6 meses — y **Naive (mes anterior)** — persistencia. Para la alerta, la base usa como puntaje la
tasa de descarte del mes anterior.

---

## 7. Estrategia de transferencia (preentrenamiento → fine-tuning)

El cronograma plantea preentrenar en BCM para resolver el *cold start* de un histórico local corto. Es un caso
de **aprendizaje por transferencia inductiva** (Pan & Yang, 2010): mismo tipo de tarea, distinto dominio.

**Gradient boosting — continuación del boosting.** Se conserva el ensamble preentrenado en BCM y se le **agregan
árboles nuevos** entrenados sobre los residuos que deja en FCQ, con *learning rate* menor (60 árboles,
lr = 0.02). La predicción final es F_FCQ(x) = F_BCM(x) + Σ árboles nuevos. Es el mecanismo nativo de las tres
librerías (`xgb_model` en XGBoost, `init_model` en LightGBM y CatBoost).

**LSTM — re-entrenamiento con learning rate reducido.** Se cargan los pesos preentrenados y se sigue entrenando
toda la red con lr = 3·10⁻⁴ (≈ 3 veces menor), hasta 60 épocas con early stopping (paciencia 10). Las capas
aprendidas en el dominio fuente sirven como inicialización (Yosinski et al., 2014); un lr menor evita
"olvidar" lo aprendido (Howard & Ruder, 2018).

**Ablación — tres estrategias evaluadas para cada modelo en FCQ:**

| Estrategia | Qué es | Pregunta que responde |
|---|---|---|
| `solo_preentrenado` | Modelo de BCM aplicado directo a FCQ (*zero-shot*) | ¿Lo aprendido en BCM sirve tal cual? |
| `desde_cero` | Entrenado solo con FCQ | ¿Cuánto se puede aprender sin BCM? |
| `fine_tuning` | Preentrenado en BCM + ajuste con FCQ | **Estrategia del proyecto** |

---

## 8. Protocolo de validación y métricas

### 8.1 Particiones temporales

Para cada bioterio, por **meses** (todas las cepas de un mes quedan del mismo lado):

```
|<---------------- desarrollo (50 %) ---------------->|<---------- holdout (50 %) ---------->|
| bloque 0 | bloque 1 | bloque 2 | bloque 3            |  evaluación final ciega              |
  fold 1: train b0         → valid b1
  fold 2: train b0..b1     → valid b2
  fold 3: train b0..b2     → valid b3
```

- **Walk-Forward CV (3 folds, ventana expansiva):** nunca se entrena con meses posteriores a los de validación
  (Tashman, 2000; Bergmeir & Benítez, 2012; Hyndman & Athanasopoulos, 2021, §5.10).
- **Holdout 50 %:** los meses más recientes, que no se usan para elegir hiperparámetros ni para entrenar. Es
  donde se calculan las métricas finales del cronograma.
- **Purga:** con horizonte h > 1 se eliminan los últimos h − 1 meses de entrenamiento antes de cada corte, para
  que los targets (que miran h meses hacia adelante) no se solapen con validación (López de Prado, 2018, cap. 7).

| | BCM | FCQ |
|---|---|---|
| Meses utilizables (tras la ventana inicial del nivel) | 55 | 23 |
| Filas desarrollo / holdout | 135 / 140 | 33 / 36 |
| Inicio del holdout | feb-2017 | jul-2025 |

### 8.2 Métricas

| Métrica | Fórmula / criterio | Observaciones |
|---|---|---|
| R² | 1 − SS_res/SS_tot; criterio > 0.70 | Se vuelve inestable si el tramo evaluado tiene poca varianza (muchos ceros) |
| RMSE | √(media de los errores²) | Penaliza errores grandes; en animales/mes |
| MAE | media de \|errores\| | La más interpretable para el bioterio |
| MAPE | media de \|error / y\| × 100, **solo sobre meses con y > 0**; criterio < 20 % | Con y = 0 el error porcentual no está definido (Hyndman & Koehler, 2006) |
| WAPE | Σ\|error\| / Σ\|y\| × 100 | Complemento robusto del MAPE cuando hay ceros (no es criterio del cronograma) |
| AUC-ROC | Área bajo la curva ROC del componente de alertas (Fawcett, 2006); criterio > 0.75 | Se reporta `NaN` si alguna clase tiene < 3 casos (no es estimable) |
| ΔR² | R²_train − R²_holdout; criterio < 0.15 | Solo es interpretable si R²_train es positivo |

---

## 9. Registro de experimentos (MLflow) y reproducibilidad

- Cada corrida se registra en MLflow (Zaharia et al., 2018) con nombre `modelo__dataset__estrategia`, *tags*
  (`modelo`, `etapa` = busqueda_hiperparametros / preentrenamiento / entrenamiento_final, `estrategia`,
  `variante`, `horizonte`), todos los hiperparámetros y todas las métricas (CV, train, holdout, conteos de clases).
- Base: `modelado/mlruns/mlflow.db` (SQLite). Export para el entregable: `outputs/metricas/mlflow_export_runs.csv`
  (62 runs: 22 de búsqueda de hiperparámetros, 12 de preentrenamiento y 28 de entrenamiento final, contando la
  variante principal y la de sensibilidad).
- Interfaz web: `mlflow ui --backend-store-uri sqlite:///modelado/mlruns/mlflow.db`.
- Reproducibilidad: semilla global 42 (Python, NumPy, PyTorch con algoritmos deterministas, y cada librería de
  boosting). Dos ejecuciones completas consecutivas dieron métricas idénticas.
- Modelos guardados en `outputs/modelos/`: `*_preentrenado_BCM.(pkl|pt)` y `*_finetuned_FCQ.(pkl|pt)`.

---

## 10. Resultados

### 10.1 Preentrenamiento (BCM, holdout feb-2017 a may-2019)

| Modelo | R² WF-CV | RMSE WF-CV | R² holdout | RMSE holdout | MAE holdout | MAPE % | WAPE % | AUC | ΔR² |
|---|---|---|---|---|---|---|---|---|---|
| XGBoost (ref.) | −0.46 | 58.1 | −0.11 | 78.5 | 48.5 | 108.5 | 72.9 | 0.42 | 1.07 |
| CatBoost | −0.28 | 55.0 | −0.03 | 75.8 | 47.5 | 98.0 | 71.3 | 0.51 | 0.99 |
| LightGBM | −0.19 | 52.8 | −0.17 | 80.6 | 45.6 | 109.7 | 68.4 | 0.48 | 0.58 |
| **LSTM** | −0.02 | 49.6 | **0.28** | **63.3** | **41.6** | 101.5 | **62.5** | 0.49 | −0.30 |
| Naive (media 6 m) | −0.02 | 49.5 | 0.28 | 63.5 | 42.1 | 111.8 | 63.3 | 0.60 | −0.32 |
| Naive (mes anterior) | −0.59 | 63.3 | 0.08 | 71.6 | 47.7 | 130.8 | 71.6 | 0.60 | −0.88 |

*AUC calculado sobre 78 meses de alerta y 60 sin alerta.*

**Lectura.** El LSTM es el mejor modelo en BCM, pero queda prácticamente empatado con la línea base de media
móvil: la serie mensual por cepa tiene muy poca señal predecible más allá de su nivel. Los modelos de boosting
sobreajustan (ΔR² 0.6–1.1): con ~135 filas de entrenamiento aprenden ruido. Ningún modelo discrimina los meses de
sobreproducción mejor que el azar (AUC 0.42–0.51).

### 10.2 Entrenamiento final sobre FCQ (holdout jul-2025 a jun-2026) — métricas del cronograma

| Modelo | Estrategia | R² | RMSE | MAE | MAPE % | WAPE % | AUC | ΔR² | RMSE WF-CV |
|---|---|---|---|---|---|---|---|---|---|
| XGBoost (ref.) | solo preentrenado | −0.10 | 15.5 | **6.28** | 70.3 | 110.2 | n/d | −0.59 | 28.0 |
| XGBoost (ref.) | desde cero | −0.08 | 15.4 | 6.74 | 95.3 | 118.4 | n/d | 1.08 | 25.0 |
| XGBoost (ref.) | fine-tuning | −0.10 | 15.5 | 6.42 | 74.3 | 112.7 | n/d | 0.33 | 37.5 |
| CatBoost | solo preentrenado | −0.10 | 15.5 | 7.05 | **67.0** | 123.8 | n/d | −0.34 | 25.3 |
| CatBoost | desde cero | −0.08 | 15.4 | 6.67 | 86.2 | 117.1 | n/d | 1.08 | 22.1 |
| CatBoost | fine-tuning | −0.11 | 15.6 | 6.98 | 74.8 | 122.6 | n/d | 0.36 | 28.9 |
| LightGBM | solo preentrenado | −0.09 | 15.4 | 6.46 | 70.4 | 113.5 | n/d | −0.51 | 25.8 |
| LightGBM | desde cero | −0.07 | 15.3 | 6.77 | 96.0 | 118.8 | n/d | 1.01 | 31.2 |
| LightGBM | fine-tuning | −0.10 | 15.5 | 6.55 | 72.1 | 114.9 | n/d | 0.29 | 30.2 |
| LSTM | solo preentrenado | −0.07 | 15.3 | 7.07 | 67.4 | 124.2 | n/d | 0.01 | **21.6** |
| LSTM | desde cero | −0.12 | 15.6 | **6.17** | 93.9 | **108.4** | n/d | 0.04 | 24.6 |
| LSTM | fine-tuning | −0.11 | 15.6 | 6.25 | 89.9 | 109.8 | n/d | 0.10 | 22.9 |
| Naive (media 6 m) | línea base | −0.19 | 16.1 | 9.61 | 75.3 | 168.7 | n/d | 0.02 | 24.1 |
| Naive (mes anterior) | línea base | −1.10 | 21.4 | 10.47 | 150.6 | 183.9 | n/d | 0.49 | 24.2 |

*Holdout FCQ: 36 meses-cepa, 75 % con 0 nacimientos registrados; solo 9 meses con salidas registradas para el
componente de alertas (8 positivos, 1 negativo), por lo que el AUC no es estimable (n/d).*

**Cumplimiento de criterios de aceptación (holdout FCQ):**

| Criterio | Resultado |
|---|---|
| R² > 0.70 | **No cumple** ningún modelo (R² entre −0.12 y −0.07) |
| MAPE < 20 % | **No cumple** ningún modelo (67–96 %) |
| AUC-ROC > 0.75 | **No evaluable** en FCQ (1 caso negativo); en BCM ningún modelo cumple (≤ 0.51) |
| ΔR² < 0.15 | Cumplen *solo preentrenado* (los 4 modelos) y LSTM en todas las estrategias. En *solo preentrenado* se cumple de forma trivial (R² de entrenamiento también negativo) |

Figuras: `02_comparacion_holdout_FCQ.png`, `03_ablacion_walkforward_FCQ.png`, `04_prediccion_vs_real_FCQ.png`.

### 10.3 Aporte del preentrenamiento (ablación)

| Modelo | R² train desde cero | R² train fine-tuning | ΔR² desde cero | ΔR² fine-tuning |
|---|---|---|---|---|
| XGBoost (ref.) | 1.00 | 0.22 | 1.08 | 0.33 |
| CatBoost | 1.00 | 0.25 | 1.08 | 0.36 |
| LightGBM | 0.94 | 0.19 | 1.01 | 0.29 |

Entrenados solo con las 33 filas de FCQ, los modelos de boosting **memorizan** el entrenamiento (R² ≈ 1) y no
generalizan. Partiendo del modelo de BCM, el fine-tuning mantiene la estructura aprendida y solo corrige
residuos, reduciendo el sobreajuste a un tercio. Además, *solo preentrenado* obtiene el MAPE más bajo en los
cuatro modelos (67–70 % vs. 86–96 % desde cero): el conocimiento de BCM ayuda en los meses con producción. En
MAE/RMSE las tres estrategias quedan a menos de 1 animal/mes entre sí, diferencia que con 36 filas no es
estadísticamente distinguible.

### 10.4 Sensibilidad: horizonte de 3 meses

Target = media mensual de nacimientos de los próximos 3 meses (planificación trimestral), con purga de 2 meses.

| | R² holdout BCM | MAE holdout FCQ (mejor estrategia) |
|---|---|---|
| CatBoost | 0.31 | 6.15 (desde cero) |
| LightGBM | 0.04 | 5.84 (desde cero) |
| LSTM | 0.31 | 5.60 (fine-tuning) |
| XGBoost (ref.) | 0.21 | 5.58 (desde cero) |
| Naive (media 6 m) | **0.37** | 8.05 |

Suavizar el horizonte mejora el R² en BCM (de ≈ 0.28 a ≈ 0.31–0.37) pero sigue lejos de 0.70, y la línea base
sigue siendo competitiva. Archivos: `outputs/metricas/*_horizonte3.csv`.

### 10.5 Interpretabilidad

Las importancias de los modelos preentrenados y el análisis SHAP (Lundberg & Lee, 2017) coinciden en que las
variables más influyentes son el **uso reciente** (`uso_lag1_rel`, `uso_r3_rel`) y la **irregularidad** de la
serie (`nac_cv6`, `frac_ceros6`): cuando la demanda reciente supera el nivel habitual el modelo espera más
nacimientos (la colonia responde a la demanda), y en series muy intermitentes reduce la predicción. Figuras
`05_importancia_variables.png` y `06_shap_resumen.png`.

---

## 11. Discusión y limitaciones

1. **Relación señal/ruido.** A nivel mensual y por cepa, los nacimientos dependen de decisiones de manejo
   (cuántas parejas se arman, cuándo) que no están en los datos. Es esperable que un pronóstico de un mes tenga
   un techo bajo; el que la línea base de media móvil empate con el mejor modelo en BCM lo confirma.
2. **Cobertura de FCQ.** El 51 % de las filas crudas se descarta por calidad de digitalización (códigos o fechas
   ilegibles, cantidades no numéricas) y quedan 190 camadas de 509 códigos. Desde mediados de 2025 la mayoría
   de los meses no tiene nacimientos registrados. No es posible distinguir con los datos actuales entre "no hubo
   nacimientos" y "no se digitalizó ese registro"; si es lo segundo, el holdout está midiendo ceros artificiales.
3. **Tamaño de muestra.** 33 filas de desarrollo y 36 de holdout en FCQ. El primer fold de Walk-Forward entrena
   con solo 9 filas (3 meses). Cualquier diferencia de pocos animales/mes entre modelos está dentro del ruido.
4. **R² y MAPE en series intermitentes.** Con muchos ceros, R² y MAPE no son buenas métricas (Hyndman &
   Koehler, 2006); por eso se reportan también MAE y WAPE. Se sugiere conversar con la tutora la posibilidad de
   complementar los criterios con MAE/WAPE para series intermitentes.
5. **Umbral de alerta.** La mediana del entrenamiento es una propuesta técnica, no una definición de negocio. En
   FCQ la tasa de descarte es alta casi todos los meses (mediana 0.88), lo que deja muy pocos meses "sin alerta".
6. **Diferencias de definición BCM ↔ FCQ.** En BCM las salidas son eventos fechados; en FCQ se reconstruyen a
   partir de "fotos" de cada camada con una regla (notebook v4, §8). El escalado por nivel mitiga diferencias de
   magnitud, pero no de definición.
7. **Hiperparámetros.** La búsqueda es deliberadamente chica (3 configuraciones por modelo) para no sobreajustar
   la selección a un dataset ruidoso; una búsqueda más amplia (p. ej. Optuna) no cambiaría la conclusión
   principal, dado que ni siquiera el mejor modelo supera claramente a la línea base.

---

## 12. Próximos pasos recomendados

1. **Datos FCQ (mayor impacto):** completar/verificar la digitalización de 2025-2026 y marcar explícitamente los
   meses "sin registro" vs. "sin nacimientos"; recuperar las filas descartadas por código o fecha ilegible que
   se puedan corregir a mano (`fcq_log_descartes.csv` lista cuáles son).
2. **SIGB:** si la planilla del IICS llega, sumarla como tercer panel con el mismo esquema (`datasets.py`).
3. **Granularidad:** evaluar con la tutora un target trimestral o a nivel de bioterio total, más acorde a la
   planificación real y con más señal (§10.4).
4. **Alertas:** definir con el bioterio el umbral de "riesgo de sobreproducción"; con más meses etiquetados el
   AUC será estimable.
5. **Incertidumbre:** con tan pocos datos, reportar intervalos de confianza por *bootstrap* por bloques y/o
   predicciones por cuantiles (LightGBM y CatBoost lo soportan), más útiles para planificar que un valor puntual.
6. **Experimento 3:** el paquete `bioterio_ml` ya expone `fit / finetune / predict`, por lo que la API REST puede
   cargar `outputs/modelos/*_finetuned_FCQ.*` directamente.

---

## 13. Cómo ejecutar

**Requisitos:** Python ≥ 3.10 y `pip install -r modelado/requirements.txt`.

**Datos:** `DATASET/limpieza/est_clean.csv` ya está en el repositorio. El archivo de FCQ **no se sube a GitHub**
(datos institucionales del bioterio; está excluido en `.gitignore`): descargar `FCQ_Digitalizado` desde el Drive
del proyecto como `.xlsx` y copiarlo en `modelado/data/raw_fcq/FCQ_Digitalizado.xlsx`.

```bash
# todo el experimento (principal + sensibilidad), desde la raíz del repo
python modelado/scripts/run_experimento.py --sensibilidad

# o abrir y ejecutar el notebook entregable
jupyter notebook modelado/notebooks/Hito2_Preentrenamiento_FineTuning.ipynb

# interfaz de MLflow
mlflow ui --backend-store-uri sqlite:///modelado/mlruns/mlflow.db
```

En **Google Colab**: clonar el repo, `%cd bioterio-proyecto-2`, instalar requirements, copiar el Excel de FCQ
desde Drive a `modelado/data/raw_fcq/` y ejecutar el notebook (la primera celda tiene los comandos comentados).
Tiempo de ejecución completo: ≈ 2–3 minutos en CPU.

**Versiones con las que se validó:** pandas 3.0, numpy 2.5, scikit-learn 1.9, xgboost 3.4, lightgbm 4.7,
catboost 1.2, torch 2.9, mlflow 3.16, shap 0.52.

---

## 14. Referencias bibliográficas

**Algoritmos**
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 785–794. https://doi.org/10.1145/2939672.2939785
- Friedman, J. H. (2001). Greedy function approximation: A gradient boosting machine. *Annals of Statistics, 29*(5), 1189–1232. https://doi.org/10.1214/aos/1013203451
- Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory. *Neural Computation, 9*(8), 1735–1780. https://doi.org/10.1162/neco.1997.9.8.1735
- Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., & Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. *Advances in Neural Information Processing Systems 30* (NeurIPS 2017).
- Prokhorenkova, L., Gusev, G., Vorobev, A., Dorogush, A. V., & Gulin, A. (2018). CatBoost: Unbiased boosting with categorical features. *Advances in Neural Information Processing Systems 31* (NeurIPS 2018). https://arxiv.org/abs/1706.09516

**Entrenamiento de redes neuronales**
- Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. *3rd International Conference on Learning Representations (ICLR)*. https://arxiv.org/abs/1412.6980
- Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014). Dropout: A simple way to prevent neural networks from overfitting. *Journal of Machine Learning Research, 15*, 1929–1958.

**Aprendizaje por transferencia y fine-tuning**
- Pan, S. J., & Yang, Q. (2010). A survey on transfer learning. *IEEE Transactions on Knowledge and Data Engineering, 22*(10), 1345–1359. https://doi.org/10.1109/TKDE.2009.191
- Yosinski, J., Clune, J., Bengio, Y., & Lipson, H. (2014). How transferable are features in deep neural networks? *Advances in Neural Information Processing Systems 27* (NIPS 2014).
- Howard, J., & Ruder, S. (2018). Universal language model fine-tuning for text classification. *Proceedings of ACL 2018*, 328–339. https://doi.org/10.18653/v1/P18-1031

**Pronóstico de series temporales, validación y métricas**
- Hyndman, R. J., & Athanasopoulos, G. (2021). *Forecasting: Principles and practice* (3.ª ed.). OTexts. https://otexts.com/fpp3/
- Hyndman, R. J., & Koehler, A. B. (2006). Another look at measures of forecast accuracy. *International Journal of Forecasting, 22*(4), 679–688. https://doi.org/10.1016/j.ijforecast.2006.03.001
- Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy: An analysis and review. *International Journal of Forecasting, 16*(4), 437–450. https://doi.org/10.1016/S0169-2070(00)00065-0
- Bergmeir, C., & Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation. *Information Sciences, 191*, 192–213. https://doi.org/10.1016/j.ins.2011.12.028
- López de Prado, M. (2018). *Advances in financial machine learning* (cap. 7: Cross-validation in finance). Wiley.
- Salinas, D., Flunkert, V., Gasthaus, J., & Januschowski, T. (2020). DeepAR: Probabilistic forecasting with autoregressive recurrent networks. *International Journal of Forecasting, 36*(3), 1181–1191. https://doi.org/10.1016/j.ijforecast.2019.07.001
- Makridakis, S., Spiliotis, E., & Assimakopoulos, V. (2022). M5 accuracy competition: Results, findings, and conclusions. *International Journal of Forecasting, 38*(4), 1346–1364. https://doi.org/10.1016/j.ijforecast.2021.11.013
- Fawcett, T. (2006). An introduction to ROC analysis. *Pattern Recognition Letters, 27*(8), 861–874. https://doi.org/10.1016/j.patrec.2005.10.010
- Grinsztajn, L., Oyallon, E., & Varoquaux, G. (2022). Why do tree-based models still outperform deep learning on typical tabular data? *Advances in Neural Information Processing Systems 35* (NeurIPS 2022), Datasets and Benchmarks Track.

**Interpretabilidad**
- Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. *Advances in Neural Information Processing Systems 30* (NeurIPS 2017). https://arxiv.org/abs/1705.07874
- Mi, J.-X., Li, A.-D., & Zhou, L.-F. (2020). Review study of interpretation methods for future interpretable machine learning. *IEEE Access, 8*, 191969–191985. https://doi.org/10.1109/ACCESS.2020.3032756

**Revisiones de apoyo (IEEE Access, acceso abierto) — ya citadas en la Guía del Hito 2**
- Mienye, I. D., & Sun, Y. (2022). A survey of ensemble learning: Concepts, algorithms, applications, and prospects. *IEEE Access, 10*, 99129–99149. https://doi.org/10.1109/ACCESS.2022.3207287
- Khan, A., Fouda, M. M., Do, D.-T., Almaleh, A., & Rahman, A. U. (2023). Short-term traffic prediction using deep learning long short-term memory: Taxonomy, applications, challenges, and future trends. *IEEE Access, 11*, 94371–94391. https://doi.org/10.1109/ACCESS.2023.3309601

**Ingeniería y seguimiento de experimentos**
- Sculley, D., Holt, G., Golovin, D., Davydov, E., Phillips, T., Ebner, D., Chaudhary, V., Young, M., Crespo, J.-F., & Dennison, D. (2015). Hidden technical debt in machine learning systems. *Advances in Neural Information Processing Systems 28* (NIPS 2015).
- Zaharia, M., Chen, A., Davidson, A., Ghodsi, A., Hong, S. A., Konwinski, A., Murching, S., Nykodym, T., Ogilvie, P., Parkhe, M., Xie, F., & Zumar, C. (2018). Accelerating the machine learning lifecycle with MLflow. *IEEE Data Engineering Bulletin, 41*(4), 39–45.

**Dominio**
- Ferreira, C. R., Mazzarotto, G. A. C. A., & Silveira, G. F. (2021). Zootechnical data analysis in a breeding animal facility: Tracing the patterns of mouse production. *Laboratory Animal Research, 37*(1), 34. https://doi.org/10.1186/s42826-020-00082-w
- Russell, W. M. S., & Burch, R. L. (1959). *The principles of humane experimental technique*. Methuen.
