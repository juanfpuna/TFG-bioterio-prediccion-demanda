"""Genera notebooks/Hito2_Preentrenamiento_FineTuning.ipynb (luego se ejecuta con nbconvert)."""
from pathlib import Path

import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))       # noqa: E731
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))         # noqa: E731

md("""
# Hito 2 — Experimento 2: Preentrenamiento (BCM) y Fine-tuning (FCQ)
**Sistema de Análisis Predictivo para la Gestión de Bioterios** — Proyecto II, FPUNA
Integrantes: Fabrizio José Ruiz Diaz Benitez, Juan José Delvalle Santacruz

Este notebook es el entregable de código del Experimento 2 (cronograma, entrega 19/10/2026):

1. **Preentrenamiento** de XGBoost, CatBoost, LightGBM y un baseline LSTM sobre el Dataset BCM.
2. **Fine-tuning / entrenamiento final** sobre los datos reales del Bioterio FCQ.
3. **Validación** Walk-Forward 3-Fold + Holdout Test 50 %, con las métricas R², RMSE, MAE, MAPE, AUC-ROC y ΔR².
4. **Registro en MLflow** de todas las corridas y export a CSV.

> XGBoost se incluye como **modelo de referencia** dentro del mismo pipeline (mismos datos, folds y métricas),
> para que la comparación de los 4 modelos sea justa. El código vive en el paquete `modelado/src/bioterio_ml`;
> este notebook lo ejecuta paso a paso y muestra los resultados. La explicación metodológica completa y la
> bibliografía están en `modelado/docs/Documentacion_Modelado_Hito2.md`.

**Índice**
0. Entorno
1. Construcción de los datasets de modelado (BCM y FCQ)
2. Variables (features) y targets
3. Esquema de validación temporal
4. Experimento completo (preentrenamiento → fine-tuning) con MLflow
5. Resultados del preentrenamiento (BCM)
6. Resultados del entrenamiento final (FCQ) y criterios de aceptación
7. Interpretabilidad (importancia de variables y SHAP)
8. Análisis de sensibilidad: horizonte de 3 meses
9. Export de MLflow
10. Conclusiones
""")

md("## 0. Entorno")
code(r'''
# En Google Colab: clonar el repo (o montar Drive) y posicionarse en la raiz del repositorio.
# !git clone https://github.com/juanfpuna/bioterio-proyecto-2.git && %cd bioterio-proyecto-2
# !pip install -q -r modelado/requirements.txt
import sys, warnings
from pathlib import Path

RAIZ = Path.cwd()
while not (RAIZ / "modelado").exists() and RAIZ != RAIZ.parent:   # funciona desde la raiz o desde notebooks/
    RAIZ = RAIZ.parent
sys.path.insert(0, str(RAIZ / "modelado" / "src"))
warnings.filterwarnings("ignore")

import numpy as np, pandas as pd
from IPython.display import Image, display
from bioterio_ml import config as C, datasets as D, features as F, evaluation as V, experiment as E, reporting as R
pd.set_option("display.max_columns", 40); pd.set_option("display.width", 200)
C.set_seeds()
print("Raiz del repo:", RAIZ)
print("BCM limpio:", (C.BCM_LIMPIEZA_DIR / "est_clean.csv").exists(), "| FCQ:", (C.FCQ_RAW_DIR / "FCQ_Digitalizado.xlsx").exists())
''')

md("""
## 1. Construcción de los datasets de modelado

Ambos bioterios se llevan a un **panel mensual** con el mismo esquema
(`dataset, cepa, especie, tipo_genetico, periodo, nacimientos, n_camadas, uso, descarte`):

| Columna | BCM (`est_clean.csv`, Hito 1) | FCQ (`FCQ_Digitalizado.xlsx`) |
|---|---|---|
| nacimientos | Σ `num_ani` de eventos `nasc` | Σ `cantidad_inicial` de la camada consolidada (fila más antigua por `codigo`) |
| n_camadas | n.º de eventos `nasc` | n.º de códigos de camada |
| uso | `forn` (entregas) + `acas` (apareamiento) + `desc` de tipo *Experimental* | `uso_calc` (regla por fila del notebook v4, §8) |
| descarte | `desc` de tipo *Zootécnico/Similar* u *Otro/No clasificado* | `descarte_calc` |
| fecha | fecha del evento (`date_hoje`) | nacimientos: `fecha_nacimiento`; uso/descarte: `fecha_registro` (o nacimiento) |

Decisiones: (i) cepas BCM agrupadas por línea genética (Swiss A…E, Swiss-1/2, CFW → *Swiss*; C57BL/6 + C57BL06WT;
129 = S129KO/S129WT/129-SV-E); (ii) se excluyen *Test*, DBA/1J y AG129 (>90 % de meses en cero) y el mes
incompleto de jun-2019; (iii) la limpieza de FCQ es un port exacto del notebook `FCQ_Limpieza_EDA_Consolidacion_v4`.
""")
code('''
panel_bcm, panel_fcq = E.cargar_todo()          # guarda data/processed/{bcm,fcq}_panel_mensual.csv
for nombre, p in [("BCM", panel_bcm), ("FCQ", panel_fcq)]:
    print(f"{nombre}: {len(p)} filas | {p.cepa.nunique()} cepas | {p.periodo.min():%Y-%m} a {p.periodo.max():%Y-%m}")
display(panel_fcq.head())
''')
code('''
resumen = pd.concat([p.groupby(["dataset", "cepa"])[["nacimientos", "n_camadas", "uso", "descarte"]].sum()
                     .assign(meses=p.groupby(["dataset","cepa"]).size(),
                             pct_meses_sin_nacimientos=p.groupby(["dataset","cepa"]).nacimientos.apply(lambda s: round((s==0).mean()*100,1)))
                     for p in (panel_bcm, panel_fcq)])
resumen
''')
md("""
**Lectura.** FCQ es ~10 veces más chico que BCM y muy intermitente: muchos meses sin nacimientos registrados
(en especial desde mediados de 2025 y en Wistar). Parte de esos ceros pueden ser **meses sin digitalizar**
más que meses sin producción — es la principal limitación de datos de este hito (ver documentación, §8).
""")

md("""
## 2. Variables y targets

**Escalado por nivel.** BCM y FCQ tienen escalas muy distintas, así que todas las magnitudes se expresan en
escala log **relativa al nivel reciente de la serie** (media de los 6 meses previos):
$z_t = \\log(1+y_t) - \\log(1+\\text{nivel}_t)$. El modelo aprende patrones relativos (transferibles) y luego
se des-transforma a animales/mes. Solo se usa información hasta $t-1$ (sin *data leakage*).

| Grupo | Variables |
|---|---|
| Historia de nacimientos | `nac_lag1/2/3_rel`, `nac_r3_rel`, `nac_cv6`, `frac_ceros6` |
| Camadas | `camadas_lag1_rel` |
| Demanda / uso | `uso_lag1_rel`, `uso_r3_rel` |
| Descarte | `desc_lag1_rel`, `desc_r3_rel`, `tasa_desc_lag1`, `tasa_desc_r3` |
| Estacionalidad | `mes_sin`, `mes_cos` |
| Cepa (transferible) | `es_rata`, `es_exocriada` (CatBoost: `especie`, `tipo_genetico` categóricas nativas) |

**Targets.** Regresión: nacimientos del mes $t$ por cepa. Clasificación (alertas, AUC-ROC): `y_bin = 1` si la
tasa de descarte del mes, $\\text{descarte}/(\\text{descarte}+\\text{uso})$, supera la **mediana del tramo de
entrenamiento** de ese bioterio (propuesta de umbral; queda parametrizado en `config.ConfigProblema.umbral_alerta`).
""")
code('''
bcm, bcm_dev, bcm_hold, bcm_full, umb_bcm = E.preparar(panel_bcm)
fcq, fcq_dev, fcq_hold, fcq_full, umb_fcq = E.preparar(panel_fcq)
print(f"Umbral de alerta (tasa de descarte): BCM = {umb_bcm:.2f} | FCQ = {umb_fcq:.2f}")
display(fcq[["cepa", "periodo", "nivel"] + F.FEATURES_NUM[:6] + ["y", "z", "tasa_desc", "y_bin"]].head(8))
fcq[F.FEATURES_NUM].describe().T.round(2)
''')

md("""
## 3. Esquema de validación temporal

Por cada bioterio: 50 % inicial de **meses** = desarrollo, 50 % final = **holdout** (no se toca hasta la
evaluación final). Dentro del desarrollo, **Walk-Forward 3-Fold** con ventana expansiva. La partición es por
mes para que todas las cepas de un mismo mes queden del mismo lado.
""")
code('''
for nombre, dev in [("BCM", bcm_dev), ("FCQ", fcq_dev)]:
    print(f"--- {nombre}")
    for k, (itr, iva) in enumerate(V.walk_forward_folds(dev, 3), 1):
        tr, va = dev.loc[itr], dev.loc[iva]
        print(f"  fold {k}: train {tr.periodo.min():%Y-%m}..{tr.periodo.max():%Y-%m} ({len(tr)} filas) -> valid {va.periodo.min():%Y-%m}..{va.periodo.max():%Y-%m} ({len(va)} filas)")
print(f"Holdout BCM: {bcm_hold.periodo.min():%Y-%m}..{bcm_hold.periodo.max():%Y-%m} ({len(bcm_hold)} filas)")
print(f"Holdout FCQ: {fcq_hold.periodo.min():%Y-%m}..{fcq_hold.periodo.max():%Y-%m} ({len(fcq_hold)} filas)")
''')

md("""
## 4. Experimento completo

`correr_experimento` ejecuta, para cada modelo:
- **Etapa 1 (BCM):** búsqueda de hiperparámetros (grilla chica, Walk-Forward CV) → evaluación en holdout BCM →
  re-entrenamiento con todo BCM = **modelo preentrenado**.
- **Etapa 2 (FCQ):** tres estrategias — `solo_preentrenado` (zero-shot), `desde_cero` (solo FCQ) y
  `fine_tuning` (BCM + ajuste con FCQ: continuación del boosting / re-entrenamiento del LSTM con lr menor).

Además se evalúan dos **líneas base ingenuas** (media de 6 meses y mes anterior), obligatorias en pronóstico
para saber si un modelo aporta algo. Todo queda registrado en MLflow (`modelado/mlruns/mlflow.db`).
""")
code('''
res = E.correr_experimento(panel_bcm, panel_fcq, verbose=False)
R.generar_todo(res)
print(res["info_datos"])
''')
code('display(Image(str(C.FIGURAS_DIR / "01_series_nacimientos.png")))')

md("## 5. Resultados del preentrenamiento (BCM)")
code('''
display(res["grid_bcm"][["modelo", "config", "cv_RMSE", "cv_MAE", "cv_R2"]].round(3))
R.tabla_preentrenamiento(res)
''')
code('display(Image(str(C.FIGURAS_DIR / "08_roc_alertas_BCM.png")))')
md("""
**Lectura.** En BCM la serie mensual por cepa es muy ruidosa: ningún modelo supera con claridad a la línea
base "media de los últimos 6 meses" (R² holdout ≈ 0.28). Los modelos de boosting muestran ΔR² alto
(memorizan ruido del tramo de entrenamiento), y el LSTM —más regularizado por early stopping— queda a la par
de la línea base. El componente de alertas tampoco discrimina (AUC ≈ 0.4–0.5, < 0.75).
""")

md("## 6. Entrenamiento final sobre FCQ (datos reales) — métricas del cronograma")
code('''
tabla = R.tabla_resumen(res)
tabla
''')
code('display(Image(str(C.FIGURAS_DIR / "02_comparacion_holdout_FCQ.png")))')
code('display(Image(str(C.FIGURAS_DIR / "03_ablacion_walkforward_FCQ.png")))')
code('display(Image(str(C.FIGURAS_DIR / "04_prediccion_vs_real_FCQ.png")))')
code('''
# Detalle por fold (Walk-Forward 3-Fold en FCQ) - incluye % de meses sin nacimientos en cada fold
res["fcq_folds"][["modelo", "estrategia", "fold", "cv_RMSE", "cv_MAE", "cv_R2", "cv_pct_meses_cero", "cv_n_pos", "cv_n_neg"]].round(2)
''')
md("""
**Lectura.**
- En el holdout de FCQ (jul-2025 a jun-2026) **75 % de los meses-cepa tienen 0 nacimientos registrados**; con
  una varianza tan baja el R² queda cerca de 0 o negativo para todos los modelos, y el MAPE (calculado solo sobre
  meses con y > 0) es alto. RMSE y MAE son las métricas más informativas aquí.
- Todos los modelos de ML mejoran a las líneas base ingenuas en MAE (≈ 6–7 vs. 9.6 animales/mes).
- El **AUC-ROC en el holdout FCQ no es estimable**: solo 9 meses tienen salidas registradas y de ellos 1 es
  negativo; con < 3 casos por clase el pipeline reporta `NaN` en lugar de un número engañoso.
- **Aporte del preentrenamiento:** en los modelos de boosting, entrenar *desde cero* con las 33 filas de FCQ
  produce sobreajuste severo (ΔR² > 1), mientras que partiendo del modelo preentrenado el *fine-tuning* lo reduce
  a ΔR² ≈ 0.29–0.36 (y el *solo preentrenado* no sobreajusta: ΔR² ≤ 0). El preentrenamiento actúa como
  regularizador, que es justamente su función en un escenario de *cold start*. El LSTM, con early stopping,
  no sobreajusta en ninguna estrategia (ΔR² < 0.1).
""")

md("## 7. Interpretabilidad")
code('display(Image(str(C.FIGURAS_DIR / "05_importancia_variables.png")))')
code('display(Image(str(C.FIGURAS_DIR / "06_shap_resumen.png")))')
md("""
Las variables de **uso reciente** (`uso_lag1_rel`, `uso_r3_rel`) y la **volatilidad** de la serie (`nac_cv6`,
`frac_ceros6`) son las más influyentes: cuando la demanda reciente sube respecto del nivel, el modelo espera más
nacimientos (la colonia responde a la demanda), y en series muy irregulares el modelo "baja" la predicción.
""")

md("""
## 8. Análisis de sensibilidad: horizonte de 3 meses

Misma metodología, pero el target es la **media mensual de nacimientos de los próximos 3 meses** (planificación
trimestral). Se aplica una purga de 2 meses entre entrenamiento y validación para que los targets no se solapen.
""")
code('''
import dataclasses
cfg3 = dataclasses.replace(C.PROBLEMA, horizonte=3)
res3 = E.correr_experimento(panel_bcm, panel_fcq, cfg=cfg3, variante="horizonte3", verbose=False)
R.generar_todo(res3, sufijo="_horizonte3")
display(R.tabla_preentrenamiento(res3))
R.tabla_resumen(res3)[["Modelo", "Estrategia", "R2", "RMSE", "MAE", "WAPE %", "Delta R2", "RMSE WF-CV"]]
''')
md("""
Con horizonte trimestral la señal en BCM mejora (R² holdout 0.31 CatBoost/LSTM, 0.37 línea base), pero sigue
lejos del 0.70 y la línea base ingenua sigue siendo competitiva. En FCQ el resultado no cambia de fondo.
""")

md("## 9. Export de MLflow")
code('''
import mlflow
mlflow.set_tracking_uri(f"sqlite:///{C.MLFLOW_DIR / 'mlflow.db'}")
runs = mlflow.search_runs(experiment_names=[C.MLFLOW_EXPERIMENT])
runs.to_csv(C.METRICAS_DIR / "mlflow_export_runs.csv", index=False)
print(len(runs), "runs exportados a outputs/metricas/mlflow_export_runs.csv")
print("Para ver la UI:  mlflow ui --backend-store-uri sqlite:///modelado/mlruns/mlflow.db")
runs[["tags.mlflow.runName", "tags.etapa", "tags.estrategia", "metrics.holdout_RMSE", "metrics.holdout_MAE", "metrics.holdout_R2"]].head(15)
''')

md("""
## 10. Conclusiones

1. **El pipeline del Experimento 2 está completo y es reproducible**: datasets con esquema común, 4 modelos
   (CatBoost, LightGBM, LSTM + XGBoost de referencia), preentrenamiento en BCM, fine-tuning en FCQ,
   Walk-Forward 3-Fold, Holdout 50 %, líneas base y registro en MLflow.
2. **Ningún modelo cumple los criterios de aceptación** (R² > 0.70, MAPE < 20 %, AUC > 0.75) en el holdout de FCQ.
   La causa principal es de **datos**, no de algoritmo: la serie mensual por cepa es muy ruidosa en BCM y en FCQ
   el holdout tiene 75 % de meses sin nacimientos registrados y solo 9 meses con información de uso/descarte.
3. Aun así: los modelos de ML **reducen el MAE ≈ 26–36 %** frente a las líneas base ingenuas en FCQ y el
   **preentrenamiento reduce el sobreajuste** de los modelos de boosting (ΔR² ≈ 0.3 con fine-tuning vs. > 1 desde cero).
4. **Próximos pasos** recomendados (detalle en la documentación): completar la digitalización 2025-2026 de FCQ y
   distinguir "mes sin dato" de "mes sin nacimientos"; evaluar agregación trimestral o a nivel bioterio;
   incorporar el SIGB si llega; definir con el bioterio el umbral de alerta; reportar intervalos de confianza
   (bootstrap) dada la poca cantidad de datos.
""")

nb["cells"] = C
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = Path(__file__).resolve().parents[1] / "notebooks" / "Hito2_Preentrenamiento_FineTuning.ipynb"
nbf.write(nb, out)
print("Notebook escrito en", out)
