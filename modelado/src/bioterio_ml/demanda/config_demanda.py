"""
Configuracion del Hito 2 - ENFOQUE DEMANDA (version 2 del Experimento 2).

Cambia el target respecto de la version 1: en lugar de predecir NACIMIENTOS se pronostica la
DEMANDA de animales (animales que efectivamente se usan) con un rango de incertidumbre
(cuantiles). Motivo: el objetivo especifico del Experimento 2 es "desarrollar modelos
predictivos de demanda animal", y el analisis de pedidos de BCM mostro que la
sobreproduccion se origina en que los pedidos llegan con dias de anticipacion mientras que
producir un animal lleva semanas (ver docs/Hito2_Demanda_Documentacion_y_Guia.md).

El protocolo de validacion es el del cronograma: Walk-Forward 3-Fold + Holdout 50 %, en BCM
(preentrenamiento) y en FCQ (fine-tuning / entrenamiento final).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .. import config as C

# Carpetas propias (no pisan los resultados de la version 1 del Hito 2)
DEM_PROCESSED = C.PROCESSED_DIR / "hito2_demanda"
DEM_OUTPUTS = C.OUTPUTS_DIR / "hito2_demanda"
DEM_METRICAS = DEM_OUTPUTS / "metricas"
DEM_FIGURAS = DEM_OUTPUTS / "figuras"
DEM_MODELOS = DEM_OUTPUTS / "modelos"
for _d in (DEM_PROCESSED, DEM_METRICAS, DEM_FIGURAS, DEM_MODELOS):
    _d.mkdir(parents=True, exist_ok=True)

MLFLOW_EXPERIMENT_DEM = "Hito2_v2_Demanda_Preentrenamiento_FineTuning"


@dataclass
class ConfigDemanda:
    # --- Horizonte ---------------------------------------------------------------
    # Un apareamiento decidido en el mes t da crias en t+1 (gestacion ~21 dias) que recien
    # se pueden usar desde t+2 (destete ~3 semanas). Para que el pronostico sirva para
    # decidir cuanto criar, hay que pronosticar la demanda de t+2: horizonte L = 2 meses.
    horizonte: int = 2

    # --- Pronostico probabilistico -----------------------------------------------
    # q50 = pronostico puntual (metricas del cronograma); q10-q90 = intervalo del 80 %.
    cuantiles: tuple = (0.1, 0.3, 0.5, 0.7, 0.9)
    ventana_nivel: int = 6
    lookback_lstm: int = 6

    # --- Validacion (cronograma) -------------------------------------------------
    holdout_frac: float = 0.5
    n_folds_wf: int = 3

    # --- FCQ -------------------------------------------------------------------------
    # El uso de animales solo esta registrado entre may-2024 y abr-2025; despues hay
    # nacimientos pero ningun uso cargado (no se sabe si no hubo uso o no se digitalizo).
    # Escenario principal = ventana con uso registrado. Sensibilidad = ventana completa
    # (supone que los meses sin uso cargado tuvieron demanda cero).
    fcq_fin_ventana_uso: str = "2025-04-01"

    # Minimos de datos para entrenar con FCQ (3 meses x 3 cepas). Con menos filas el ajuste
    # es inestable (en pruebas el LSTM diverge con 3 filas): se usa el modelo preentrenado y
    # queda registrado en la columna "fallback".
    min_filas_fine_tuning: int = 9
    min_filas_desde_cero: int = 9


@dataclass
class ConfigModelosDemanda:
    # Mismas grillas que la version 1 (rangos de Hito2_Resumen_y_Parametros.md). Se elige
    # la configuracion con menor perdida pinball promedio en Walk-Forward CV sobre BCM.
    grids: dict = field(default_factory=lambda: {
        "xgboost": C.MODELOS.xgb_grid,
        "catboost": C.MODELOS.cat_grid,
        "lightgbm": C.MODELOS.lgbm_grid,
        "lstm": C.MODELOS.lstm_grid,
    })
    # Fine-tuning: mas conservador que el preentrenamiento
    ft_boost_rounds: int = 60
    ft_learning_rate: float = 0.02
    ft_lstm_lr: float = 3e-4
    ft_lstm_epochs: int = 60
    ft_lstm_patience: int = 10


CFG = ConfigDemanda()
MOD = ConfigModelosDemanda()
