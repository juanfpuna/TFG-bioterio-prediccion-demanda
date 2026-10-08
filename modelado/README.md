# Modelado predictivo — Hito 2 / Experimento 2

Preentrenamiento sobre el **Dataset BCM** y fine-tuning sobre los datos reales del **Bioterio FCQ** de
CatBoost, LightGBM y un baseline LSTM (+ XGBoost como referencia), con Walk-Forward 3-Fold, Holdout 50 % y MLflow.

| Qué | Dónde |
|---|---|
| Notebook entregable (ejecutado) | `notebooks/Hito2_Preentrenamiento_FineTuning.ipynb` |
| Documentación técnica + bibliografía | `docs/Documentacion_Modelado_Hito2.md` |
| Código (paquete reutilizable) | `src/bioterio_ml/` |
| Datasets de modelado generados | `data/processed/` |
| Tablas comparativas y export MLflow | `outputs/metricas/` (`tabla_comparativa_FCQ.csv`, `mlflow_export_runs.csv`) |
| Figuras | `outputs/figuras/` |
| Modelos preentrenados / ajustados | `outputs/modelos/` |

### Versión 2 (vigente) — target *demanda* con 2 meses de anticipación

| Qué | Dónde |
|---|---|
| Notebook entregable v2 (ejecutado) | `notebooks/Hito2_v2_Demanda_Preentrenamiento_FineTuning.ipynb` |
| **Informe comparativo de métricas (PDF)** | `docs/Informe_Comparativo_Metricas_Hito2_v2.pdf` |
| Documentación por archivo + justificación con referencias + guía de ejecución | `docs/Hito2_Demanda_Documentacion_y_Guia.md` |
| Código | `src/bioterio_ml/demanda/` |
| Datasets generados | `data/processed/hito2_demanda/` |
| Métricas, figuras, modelos, export MLflow | `outputs/hito2_demanda/` |

```bash
python modelado/scripts/run_hito2_demanda.py                 # entrena y evalúa todo (v2)
python modelado/scripts/generar_informe_pdf_hito2_demanda.py # regenera el PDF
```

La tabla de arriba corresponde a la versión 1 (target nacimientos), que se conserva como antecedente.

## Ejecutar (versión 1)

```bash
pip install -r modelado/requirements.txt
# copiar FCQ_Digitalizado.xlsx (Drive del proyecto) en modelado/data/raw_fcq/
python modelado/scripts/run_experimento.py --sensibilidad
mlflow ui --backend-store-uri sqlite:///modelado/mlruns/mlflow.db
```

`DATASET/limpieza/est_clean.csv` (BCM, Hito 1) ya está en el repo. El Excel de FCQ no se sube a GitHub
(ver `.gitignore`). Detalles, decisiones metodológicas y resultados: ver la documentación.
