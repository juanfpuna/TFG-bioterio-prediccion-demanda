"""Ejecuta el Hito 2 - enfoque demanda (version 2) completo desde la terminal.

    python modelado/scripts/run_hito2_demanda.py            # con registro en MLflow
    python modelado/scripts/run_hito2_demanda.py --sin-mlflow

Requiere (ya incluidos o generados en el repo):
  DATASET/limpieza/est_clean.csv y pedidos_model_clean.csv   (BCM, limpieza del Hito 1)
  modelado/data/raw_fcq/FCQ_Digitalizado.xlsx                  (FCQ digitalizado; no se sube a GitHub)
Salidas:
  modelado/data/processed/hito2_demanda/   datasets de modelado
  modelado/outputs/hito2_demanda/          metricas, figuras y modelos
  modelado/mlruns/mlflow.db                experimento "Hito2_v2_Demanda_Preentrenamiento_FineTuning"
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bioterio_ml.demanda import experimento as X     # noqa: E402
from bioterio_ml.demanda import reportes as R        # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sin-mlflow", action="store_true", help="no registra las corridas en MLflow")
    a = ap.parse_args()
    res = X.correr(usar_mlflow=not a.sin_mlflow)
    R.generar_todo(res)
    print("\nListo. Resultados en modelado/outputs/hito2_demanda/")
