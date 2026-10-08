"""Genera notebooks/Hito2_v2_Demanda_Preentrenamiento_FineTuning.ipynb (luego se ejecuta con nbconvert)."""
from pathlib import Path

import nbformat as nbf

C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))   # noqa: E731
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))     # noqa: E731

md("""
# Hito 2 (versión 2) — Pronóstico de **demanda** animal: preentrenamiento (BCM) y fine-tuning (FCQ)
**Sistema de Análisis Predictivo para la Gestión de Bioterios** — Proyecto II, FPUNA
Integrantes: Fabrizio José Ruiz Diaz Benitez, Juan José Delvalle Santacruz

Entregable de código del **Experimento 2** del cronograma (entrega 19/10/2026):

| Exigencia del cronograma | Dónde se cumple |
|---|---|
| Preentrenamiento de XGBoost, CatBoost, LightGBM y baseline LSTM sobre BCM | Sección 4 |
| Ajuste fino y entrenamiento final sobre datos reales de FCQ | Sección 5 |
| Walk-Forward 3-Fold y Holdout 50 % sobre los datos del entrenamiento final | Secciones 3 y 5 |
| Métricas R², RMSE, MAE, MAPE, AUC-ROC (+ ΔR²) | Secciones 4–6 |
| Export de experimentos MLflow | Sección 8 |

**¿Qué cambia respecto de la versión 1?** La versión 1 pronosticaba *nacimientos*. Esta versión pronostica la
**demanda de animales** (cuántos se usan por cepa y mes), que es lo que nombra el objetivo específico del
experimento (*"desarrollar modelos predictivos de demanda animal"*). Además el pronóstico es
**probabilístico**: cada modelo entrega cuantiles (q10, q30, q50, q70, q90), es decir, un valor central y un
rango de incertidumbre. La justificación completa, con referencias, está en
`modelado/docs/Hito2_Demanda_Documentacion_y_Guia.md`.

**Índice**
0. Entorno · 1. Por qué demanda: validación con pedidos de BCM · 2. Datasets y variables · 3. Esquema de validación ·
4. Preentrenamiento (BCM) · 5. Fine-tuning y entrenamiento final (FCQ) · 6. Comparación de métricas y criterios ·
7. Interpretabilidad · 8. Export de MLflow · 9. Conclusiones
""")

md("## 0. Entorno")
code(r'''
# Google Colab: clonar el repo, posicionarse en la raiz e instalar dependencias
# !git clone https://github.com/juanfpuna/bioterio-proyecto-2.git && %cd bioterio-proyecto-2
# !pip install -q -r modelado/requirements.txt
# y copiar FCQ_Digitalizado.xlsx (Drive del proyecto) en modelado/data/raw_fcq/
import sys, json, warnings
from pathlib import Path
RAIZ = Path.cwd()
while not (RAIZ / "modelado").exists() and RAIZ != RAIZ.parent:
    RAIZ = RAIZ.parent
sys.path.insert(0, str(RAIZ / "modelado" / "src"))
warnings.filterwarnings("ignore")

import numpy as np, pandas as pd
from IPython.display import Image, display
from bioterio_ml import config as C
from bioterio_ml.demanda import config_demanda as CD, experimento as X, reportes as R
from bioterio_ml.demanda.features import FEATURES_DEM
pd.set_option("display.max_columns", 40); pd.set_option("display.width", 220)
C.set_seeds()
print("BCM limpio:", (C.BCM_LIMPIEZA_DIR / "est_clean.csv").exists(),
      "| pedidos BCM:", (C.BCM_LIMPIEZA_DIR / "pedidos_model_clean.csv").exists(),
      "| FCQ:", (C.FCQ_RAW_DIR / "FCQ_Digitalizado.xlsx").exists())
''')

md("""
## Ejecución del experimento completo

Esta celda corre todo el pipeline (≈ 1–2 minutos): construye los datasets, valida el proxy de demanda,
preentrena en BCM, ajusta en FCQ con las tres estrategias, registra cada corrida en MLflow y genera tablas y
figuras. Las secciones siguientes muestran y explican los resultados.
""")
code('''
res = X.correr(usar_mlflow=True, verbose=False)
tabla_bcm, tabla_fcq = R.generar_todo(res)
print(json.dumps(res["info_datos"], indent=1))
''')

md("""
## 1. Por qué pronosticar demanda: validación con los pedidos de BCM

BCM tiene la tabla de **pedidos** de los investigadores; FCQ no. Antes de usar el **uso registrado** como
medida de la demanda en ambos bioterios, se verifica en BCM que lo entregado sigue a lo pedido. En la literatura
de *unconstraining*, la demanda real solo se observa a través de lo atendido, y el sesgo aparece cuando faltan
animales (Weatherford & Pölt, 2002; Guo et al., 2012).
""")
code('''
display(pd.Series(res["proxy"]).to_frame("valor"))
display(Image(str(CD.DEM_FIGURAS / "d01_validacion_proxy_y_anticipacion.png")))
''')
md("""
**Lectura.**
- El 88 % de los animales pedidos figura entregado, y pedidos y entregas mensuales se correlacionan (r ≈ 0.70): cuando no faltan animales, lo usado aproxima bien lo demandado.
- La mediana de anticipación de un pedido es de **3 días**, y solo ~8 % se hace con 6 semanas o más, que es el tiempo mínimo para producir un animal. Por eso el bioterio cría "por las dudas": **anticipar la demanda** ataca la causa de la sobreproducción.
""")

md("""
## 2. Datasets y variables

Panel mensual por cepa (mismo esquema que la versión 1) con una columna nueva, `produccion`, usada para la alerta.
El **target** es `uso` = demanda del mes *T*. Las variables usan solo información disponible en *T − 2*:
producir un animal lleva ~2 meses (21 días de gestación + ~3 semanas hasta el destete), así que el pronóstico
tiene que hacerse con esa anticipación. Todo se expresa relativo al nivel reciente de la serie, para poder
transferir de BCM a FCQ.
""")
code('''
dfb, dff = res["datos"]["dfb"], res["datos"]["dff"]
print("Variables:", FEATURES_DEM)
print(f"BCM: {len(dfb)} filas | FCQ: {len(dff)} filas")
display(dff[["cepa", "periodo", "y", "nivel", "dem_lagL_rel", "dem_r3_rel", "dem_ceros6", "plan_en_curso", "y_alerta"]].head(9))
display(Image(str(CD.DEM_FIGURAS / "d02_series_demanda.png")))
''')
md("""
**Lectura.** En FCQ el uso solo está registrado entre may-2024 y abr-2025. Desde mayo de 2025 hay nacimientos
pero ningún uso cargado, y no podemos saber si no hubo uso o no se digitalizó. Por eso el **escenario principal**
usa solo la ventana con uso registrado. La ventana completa queda como análisis de sensibilidad (zona rosada).
""")

md("""
## 3. Esquema de validación (cronograma)

En cada bioterio: 50 % inicial de los meses para desarrollo y 50 % final como **holdout** (evaluación ciega).
Dentro del desarrollo, **Walk-Forward 3-Fold** con ventana expansiva (Tashman, 2000; Bergmeir & Benítez, 2012).
""")
code('''
from bioterio_ml.evaluation import walk_forward_folds
def mostrar(nombre, dev, hold):
    print(f"--- {nombre}")
    for k, (itr, iva) in enumerate(walk_forward_folds(dev, 3), 1):
        tr, va = dev.loc[itr], dev.loc[iva]
        print(f"  fold {k}: train {tr.periodo.min():%Y-%m}..{tr.periodo.max():%Y-%m} ({len(tr)} filas) -> valid {va.periodo.min():%Y-%m}..{va.periodo.max():%Y-%m} ({len(va)} filas)")
    print(f"  holdout: {hold.periodo.min():%Y-%m}..{hold.periodo.max():%Y-%m} ({len(hold)} filas, {(hold.y == 0).mean():.0%} meses en cero)")
mostrar("BCM", res["datos"]["dev_bcm"], res["datos"]["hold_bcm"])
for esc, (dev, hold) in res["datos"]["splits_fcq"].items():
    mostrar(esc, dev, hold)
''')
md("""
**Nota.** En FCQ (ventana con uso), el primer fold entrena con 6 filas. Por debajo de 9 filas (3 meses × 3 cepas)
el fine-tuning es inestable, así que en ese fold se usa el modelo preentrenado. Queda registrado en la columna
"Folds con fallback".
""")

md("""
## 4. Preentrenamiento en BCM

Para cada modelo se probó una grilla de hiperparámetros (rangos de la guía del Hito 2) con Walk-Forward 3-Fold,
eligiendo la de **menor pérdida pinball**, la métrica propia de la regresión cuantílica (Koenker & Bassett, 1978).
""")
code('''
display(res["grid_bcm"][["modelo", "config", "cv_pinball", "cv_MAE", "cv_R2"]].round(3))
tabla_bcm
''')
code('display(Image(str(CD.DEM_FIGURAS / "d07_roc_alerta_BCM.png")))')
md("""
**Lectura.**
- **El componente de alertas cumple el criterio del cronograma (AUC > 0.75) en todos los modelos** (0.77–0.83). La alerta estima la probabilidad de que la demanda del mes sea menor que la producción ya en curso. En la versión 1 el AUC de alertas era 0.41–0.51.
- R² (0.10–0.24) y MAPE no alcanzan los umbrales. El MAPE se infla en los meses con muy poca demanda, por eso se reporta también el WAPE.
- El **LSTM** es el mejor modelo de ML: menor pinball, y su intervalo del 80 % contiene el 79 % de los valores reales (bien calibrado). Aun así queda cerca de la línea base ingenua.
- ΔR² < 0.15 en XGBoost, LightGBM y LSTM: no hay sobreajuste relevante.
""")
code('display(Image(str(CD.DEM_FIGURAS / "d03_intervalos_pronostico.png")))')

md("""
## 5. Fine-tuning y entrenamiento final en FCQ

Tres estrategias por modelo: **solo preentrenado** (modelo de BCM aplicado directo), **desde cero** (solo FCQ)
y **fine-tuning** (BCM + ajuste con FCQ: continuación del boosting / re-entrenamiento del LSTM con learning rate
menor). Cada una se valida con Walk-Forward 3-Fold en el desarrollo de FCQ y se evalúa en el holdout.
""")
code('tabla_fcq[tabla_fcq["Escenario"] == "FCQ_ventana_uso"]')
code('display(Image(str(CD.DEM_FIGURAS / "d04_comparacion_holdout_FCQ.png")))')
code('display(Image(str(CD.DEM_FIGURAS / "d05_ablacion_walkforward_FCQ.png")))')
code('''
res["folds_fcq"].query("escenario == 'FCQ_ventana_uso'")[["modelo", "estrategia", "fold", "n_train", "fallback", "cv_MAE", "cv_pinball", "cv_pct_meses_cero"]].round(2)
''')
md("""
**Lectura (escenario principal, holdout dic-2024 a abr-2025, 15 meses-cepa).**
- **Mejor modelo: LSTM con fine-tuning**, con MAE 9.6 animales/mes contra 15.3 de la línea base (−37 %), el R² menos negativo (−0.05) y ΔR² < 0.15.
- En pérdida pinball los modelos preentrenados quedan entre 4.3 y 4.6, contra 6.1 de la línea base (~30 % mejor).
- **Desde cero** falla en todos los modelos (MAE 12–223): con 15 filas no se puede aprender. Es el problema de *cold start* que el preentrenamiento debía resolver, y lo resuelve.
- El fine-tuning da resultados mixtos. En MAE mejora a LSTM (10.8 → 9.6) y XGBoost (14.4 → 13.8), y empeora a CatBoost y LightGBM. En pinball, *solo preentrenado* queda levemente mejor que fine-tuning en los cuatro modelos. Con 15 filas, ajustar con datos de FCQ agrega casi tanto ruido como señal.
- El AUC de alertas no es estimable en FCQ: hay solo 2 casos negativos.
""")
code('tabla_fcq[tabla_fcq["Escenario"] == "FCQ_ventana_completa"]')
md("""
**Sensibilidad (ventana completa).** El holdout cae en jul-2025 a jun-2026, con 97 % de meses sin uso
registrado. Todas las métricas quedan dominadas por ceros y no son informativas. Este escenario solo muestra que,
si esos ceros fueran reales, los modelos los aprenden (MAE entre 0.8 y 2.5). Confirma que hace falta verificar los datos de
2025-2026 con el bioterio.
""")

md("## 6. Comparación de métricas contra los criterios de aceptación")
code('''
crit = ["R2>0.70", "MAPE<20%", "AUC>0.75", "dR2<0.15"]
resumen = pd.concat([
    tabla_bcm.assign(Escenario="BCM_holdout", Estrategia="preentrenamiento"),
    tabla_fcq[tabla_fcq["Escenario"] == "FCQ_ventana_uso"]])
resumen[["Escenario", "Modelo", "Estrategia", "R2", "MAE", "MAPE %", "WAPE %", "Pinball", "Cobertura 80 %", "AUC alerta", "Delta R2"] + crit].round(3)
''')
code('display(Image(str(CD.DEM_FIGURAS / "d06_calibracion_cuantiles.png")))')
md("""
**Lectura de la calibración.** En BCM los cuantiles del LSTM son los más cercanos a la diagonal, es decir, el
rango que entrega es confiable. En FCQ todas las curvas quedan por encima de la diagonal: los modelos
**sobreestiman** la demanda del holdout, porque en ese período el uso bajó. Para el objetivo de reducir el
sacrificio, una sobreestimación es el error menos grave, pero indica que hay que recalibrar con más datos de FCQ.
""")

md("## 7. Interpretabilidad")
code('display(Image(str(CD.DEM_FIGURAS / "d08_importancia_variables.png")))')
code('display(Image(str(CD.DEM_FIGURAS / "d09_shap_lightgbm_FCQ.png")))')
md("""
Las variables con más peso son la demanda reciente relativa al nivel y su irregularidad (fracción de meses en
cero, coeficiente de variación). Es coherente con un proceso de demanda intermitente (Syntetos & Boylan, 2005).
""")

md("## 8. Export de MLflow (entregable del cronograma)")
code('''
import mlflow
mlflow.set_tracking_uri(f"sqlite:///{C.MLFLOW_DIR / 'mlflow.db'}")
runs = mlflow.search_runs(experiment_names=[CD.MLFLOW_EXPERIMENT_DEM])
runs.to_csv(CD.DEM_METRICAS / "mlflow_export_runs.csv", index=False)
print(len(runs), "runs -> outputs/hito2_demanda/metricas/mlflow_export_runs.csv")
print("UI: mlflow ui --backend-store-uri sqlite:///modelado/mlruns/mlflow.db")
runs[["tags.mlflow.runName", "tags.etapa", "tags.estrategia", "tags.escenario", "metrics.holdout_MAE", "metrics.holdout_pinball"]].head(12)
''')

md("""
## 9. Conclusiones

1. **Pipeline completo según el cronograma:** cuatro modelos preentrenados en BCM y ajustados en FCQ, Walk-Forward 3-Fold, Holdout 50 %, R², RMSE, MAE, MAPE, AUC y ΔR², todo registrado en MLflow.
2. **Mejora respecto de la versión 1:** el componente de **alertas cumple AUC > 0.75 en BCM** (0.77–0.83, contra 0.41–0.51 en la versión 1), y el pronóstico entrega un **rango de incertidumbre calibrado** (LSTM: 79 % de cobertura para un intervalo nominal del 80 %).
3. **En FCQ**, el LSTM con fine-tuning reduce el error un 37 % frente a la línea base, y el preentrenamiento evita el fracaso del entrenamiento desde cero. R² y MAPE siguen sin cumplir los umbrales, por la poca cantidad de datos (15 meses-cepa en el holdout) y los meses en cero.
4. **Próximos pasos:** completar y verificar el registro de uso de FCQ 2025-2026, conseguir el registro de pedidos de FCQ, y usar estos pronósticos por cuantiles para la política de producción y la simulación retrospectiva del Hito 3.
""")

nb = nbf.v4.new_notebook()
nb["cells"] = C
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = Path(__file__).resolve().parents[1] / "notebooks" / "Hito2_v2_Demanda_Preentrenamiento_FineTuning.ipynb"
nbf.write(nb, out)
print("Notebook escrito en", out)
