"""
Validacion temporal y metricas (Seccion 6 del cronograma).

Esquema de particion (para cada dataset), respetando el orden cronologico:

    |<------------- desarrollo (50 %) ------------->|<-------- holdout (50 %) -------->|
    | bloque 0 | bloque 1 | bloque 2 | bloque 3      |   evaluacion final ciega         |
      fold 1: train = b0            -> valid = b1
      fold 2: train = b0..b1        -> valid = b2
      fold 3: train = b0..b2        -> valid = b3

Walk-Forward con ventana expansiva (Tashman, 2000; Bergmeir & Benitez, 2012;
Hyndman & Athanasopoulos, 2021 cap. 5.10). La particion se hace por MES, no por fila,
para que todas las cepas de un mismo mes caigan del mismo lado (sin leakage cruzado).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             roc_auc_score)


def split_holdout(df: pd.DataFrame, frac: float = 0.5, gap: int = 0):
    """`gap` = meses que se eliminan al final del tramo de desarrollo (purga). Con
    horizonte h > 1 el target de los ultimos h-1 meses de desarrollo se solaparia con
    el holdout, asi que se usa gap = h - 1 (de Prado, 2018, cap. 7)."""
    meses = np.sort(df["periodo"].unique())
    i = int(np.floor(len(meses) * (1 - frac)))
    corte = meses[i]
    dev_meses = meses[:max(1, i - gap)]
    return df[df["periodo"].isin(dev_meses)].copy(), df[df["periodo"] >= corte].copy()


def walk_forward_folds(df_dev: pd.DataFrame, n_folds: int = 3, gap: int = 0):
    """Genera (train_idx, valid_idx) con ventana expansiva sobre los meses de desarrollo."""
    meses = np.sort(df_dev["periodo"].unique())
    bloques = np.array_split(meses, n_folds + 1)
    for k in range(1, n_folds + 1):
        tr_meses = np.concatenate(bloques[:k])
        if gap > 0 and len(tr_meses) > gap:
            tr_meses = tr_meses[:-gap]
        va_meses = bloques[k]
        yield (df_dev.index[df_dev["periodo"].isin(tr_meses)],
               df_dev.index[df_dev["periodo"].isin(va_meses)])


# ---------------------------------------------------------------------------
def mape(y, p):
    """MAPE sobre meses con y > 0 (con y = 0 el error porcentual no esta definido;
    Hyndman & Koehler, 2006). Por eso se reporta tambien WAPE."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    m = y > 0
    return float(np.mean(np.abs((y[m] - p[m]) / y[m])) * 100) if m.any() else np.nan


def wape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.sum(np.abs(y - p)) / np.sum(np.abs(y)) * 100) if np.sum(np.abs(y)) > 0 else np.nan


def metricas_regresion(y, p, prefijo: str = "") -> dict:
    y, p = np.asarray(y, float), np.asarray(p, float)
    return {
        f"{prefijo}R2": float(r2_score(y, p)) if len(y) > 1 else np.nan,
        f"{prefijo}RMSE": float(np.sqrt(mean_squared_error(y, p))),
        f"{prefijo}MAE": float(mean_absolute_error(y, p)),
        f"{prefijo}MAPE": mape(y, p),
        f"{prefijo}WAPE": wape(y, p),
    }


MIN_POR_CLASE_AUC = 3


def auc(y_bin, score, min_por_clase: int = MIN_POR_CLASE_AUC) -> float:
    """AUC-ROC (Fawcett, 2006). Devuelve NaN si alguna clase tiene menos de
    `min_por_clase` casos: con 1 o 2 ejemplos de una clase el AUC solo puede tomar
    unos pocos valores (0, 0.5, 1, ...) y no es una estimacion confiable."""
    y_bin, score = np.asarray(y_bin, float), np.asarray(score, float)
    m = ~np.isnan(y_bin)
    if m.sum() < 2 or len(np.unique(y_bin[m])) < 2:
        return np.nan
    if min(np.sum(y_bin[m] == 1), np.sum(y_bin[m] == 0)) < min_por_clase:
        return np.nan
    return float(roc_auc_score(y_bin[m], score[m]))


def conteo_clases(y_bin) -> tuple[int, int]:
    y = np.asarray(y_bin, float)
    return int(np.sum(y == 1)), int(np.sum(y == 0))


CRITERIOS = {"R2": (">", 0.70), "MAPE": ("<", 20.0), "AUC": (">", 0.75), "dR2": ("<", 0.15)}


def cumple(nombre: str, valor: float) -> str:
    if valor is None or (isinstance(valor, float) and np.isnan(valor)):
        return "n/d"
    op, lim = CRITERIOS[nombre]
    ok = valor > lim if op == ">" else valor < lim
    return "Si" if ok else "No"
