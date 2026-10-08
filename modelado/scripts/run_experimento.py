"""Ejecuta el Experimento 2 completo desde la linea de comandos.

    python modelado/scripts/run_experimento.py            # corrida principal (horizonte 1 mes)
    python modelado/scripts/run_experimento.py --sensibilidad   # + variante horizonte 3 meses

Requiere: DATASET/limpieza/est_clean.csv (BCM, Hito 1) y
          modelado/data/raw_fcq/FCQ_Digitalizado.xlsx (FCQ digitalizado).
"""
import argparse
import dataclasses
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from bioterio_ml import config as C              # noqa: E402
from bioterio_ml import experiment as E          # noqa: E402
from bioterio_ml import reporting as R           # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensibilidad", action="store_true", help="corre tambien la variante horizonte=3")
    a = ap.parse_args()

    panel_bcm, panel_fcq = E.cargar_todo()
    res = E.correr_experimento(panel_bcm, panel_fcq)
    R.generar_todo(res)
    if a.sensibilidad:
        cfg3 = dataclasses.replace(C.PROBLEMA, horizonte=3)
        res3 = E.correr_experimento(panel_bcm, panel_fcq, cfg=cfg3, variante="horizonte3")
        R.generar_todo(res3, sufijo="_horizonte3")
    print("\nListo. Metricas en modelado/outputs/metricas, figuras en modelado/outputs/figuras")
