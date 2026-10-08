"""
Configuracion central del pipeline de modelado (Hito 2 / Experimento 2).

Todas las rutas, semillas, definiciones de negocio (mapeo de cepas, que cuenta como
"uso" y que como "descarte") e hiperparametros viven aca, para que los scripts y el
notebook usen exactamente los mismos valores y los experimentos sean reproducibles.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

# ---------------------------------------------------------------------------
# Rutas
# ---------------------------------------------------------------------------
# Raiz del modulo de modelado: <repo>/modelado
MODELADO_DIR = Path(__file__).resolve().parents[2]
REPO_DIR = MODELADO_DIR.parent

BCM_LIMPIEZA_DIR = REPO_DIR / "DATASET" / "limpieza"          # salidas del EDA de Hito 1
FCQ_RAW_DIR = MODELADO_DIR / "data" / "raw_fcq"                 # FCQ_Digitalizado.xlsx va aca
PROCESSED_DIR = MODELADO_DIR / "data" / "processed"
OUTPUTS_DIR = MODELADO_DIR / "outputs"
MODELOS_DIR = OUTPUTS_DIR / "modelos"
METRICAS_DIR = OUTPUTS_DIR / "metricas"
FIGURAS_DIR = OUTPUTS_DIR / "figuras"
MLFLOW_DIR = MODELADO_DIR / "mlruns"

for _d in (PROCESSED_DIR, MODELOS_DIR, METRICAS_DIR, FIGURAS_DIR, FCQ_RAW_DIR):
    _d.mkdir(parents=True, exist_ok=True)

SEED = 42
MLFLOW_EXPERIMENT = "Hito2_Preentrenamiento_FineTuning"

# ---------------------------------------------------------------------------
# Definiciones de negocio compartidas BCM <-> FCQ
# ---------------------------------------------------------------------------
# Cepas BCM agrupadas por linea genetica (las sublineas Swiss A..E, Swiss-1, Swiss-2,
# Swiss/CFW son la misma linea exocriada; C57BL/6 y C57BL06WT la misma linea, etc.)
BCM_GRUPOS_CEPA = {
    "Swiss": "Swiss",
    "Balb": "Balb/c",
    "C57": "C57BL/6",
    "129": "129",
    "C3H": "C3H",
}
# Grupos con actividad demasiado esporadica para formar una serie mensual util
# (DBA/1J, AG129: >90% de meses en cero) y registros de prueba.
BCM_GRUPOS_EXCLUIDOS = {"Otras"}
BCM_LINHAGENS_EXCLUIDAS = {"Test"}

# Descriptores transferibles de cada cepa. El modelo NO recibe la identidad de la cepa
# (Wistar no existe en BCM), sino atributos biologicos que si se comparten entre bioterios.
ATRIBUTOS_CEPA = {
    # cepa_grupo:            (especie, tipo_genetico)
    "Swiss":                 ("raton", "exocriada"),
    "Balb/c":                ("raton", "endocriada"),
    "C57BL/6":               ("raton", "endocriada"),
    "129":                   ("raton", "endocriada"),
    "C3H":                   ("raton", "endocriada"),
    "Albinos Suizos (SW)":   ("raton", "exocriada"),
    "Balb-c (BA)":           ("raton", "endocriada"),
    "Wistar (WI)":           ("rata",  "exocriada"),
}

# Tipos de descarte BCM (columna tipo_descarte del EDA de Hito 1)
BCM_DESCARTE_ES_USO = {"Experimental"}                         # se uso en protocolo
BCM_DESCARTE_EVITABLE = {"Zootécnico/Similar", "Otro/No clasificado"}
BCM_DESCARTE_IGNORAR = {"Transferencia"}                       # no es salida real

# ---------------------------------------------------------------------------
# Formulacion del problema
# ---------------------------------------------------------------------------
@dataclass
class ConfigProblema:
    frecuencia: str = "MS"            # mensual (inicio de mes)
    horizonte: int = 1                # meses hacia adelante que se predicen
    lags: tuple = (1, 2, 3)
    ventanas: tuple = (3, 6)
    ventana_nivel: int = 6            # meses para el "nivel" de la serie (escalado)
    min_periodos_nivel: int = 3
    lookback_lstm: int = 6
    # Umbral del target binario de alerta (tasa de descarte del mes).
    # "mediana_train": umbral = mediana de la tasa en el tramo de entrenamiento de cada
    # dataset (clases ~balanceadas, AUC informativo). Alternativa: un float fijo (ej. 0.5).
    umbral_alerta: object = "mediana_train"
    holdout_frac: float = 0.5         # cronograma: Holdout Test 50 %
    n_folds_wf: int = 3               # cronograma: Walk-Forward 3-Fold


@dataclass
class ConfigModelos:
    # Grillas chicas (rango sugerido en Hito2_Resumen_y_Parametros.md). Se elige por
    # RMSE promedio de Walk-Forward CV sobre BCM (preentrenamiento).
    xgb_grid: list = field(default_factory=lambda: [
        dict(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, reg_lambda=1.0),
        dict(n_estimators=500, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, reg_lambda=3.0),
        dict(n_estimators=200, max_depth=6, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8, min_child_weight=10, reg_lambda=5.0),
    ])
    cat_grid: list = field(default_factory=lambda: [
        dict(iterations=300, depth=4, learning_rate=0.05, l2_leaf_reg=3),
        dict(iterations=500, depth=6, learning_rate=0.05, l2_leaf_reg=3),
        dict(iterations=400, depth=5, learning_rate=0.05, l2_leaf_reg=10),
    ])
    lgbm_grid: list = field(default_factory=lambda: [
        dict(n_estimators=300, num_leaves=15, max_depth=4, learning_rate=0.05, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0),
        dict(n_estimators=400, num_leaves=31, max_depth=6, learning_rate=0.05, min_child_samples=10, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=3.0),
        dict(n_estimators=200, num_leaves=7, max_depth=3, learning_rate=0.05, min_child_samples=20, subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0),
    ])
    lstm_grid: list = field(default_factory=lambda: [
        dict(hidden=32, layers=1, dropout=0.2, lr=1e-3, epochs=100, batch_size=32, patience=15),
        dict(hidden=64, layers=2, dropout=0.2, lr=1e-3, epochs=100, batch_size=32, patience=15),
    ])
    # Fine-tuning: mas conservador (menos arboles nuevos, learning rate menor)
    ft_boost_rounds: int = 60
    ft_learning_rate: float = 0.02
    ft_lstm_lr: float = 3e-4
    ft_lstm_epochs: int = 60
    ft_lstm_patience: int = 10


PROBLEMA = ConfigProblema()
MODELOS = ConfigModelos()


def set_seeds(seed: int = SEED) -> None:
    import random
    import numpy as np
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass
