"""
Metricas del pronostico probabilistico.

- Puntuales (criterios del cronograma), sobre la mediana q50: R2, RMSE, MAE, MAPE, WAPE.
- Probabilisticas: perdida pinball promedio (regla de puntaje propia para cuantiles;
  Gneiting & Raftery, 2007) y cobertura del intervalo q10-q90, que deberia rondar el 80 %
  si el pronostico esta calibrado (Gneiting, Balabdaoui & Raftery, 2007).
- Alerta (AUC-ROC): probabilidad estimada de que la demanda del mes objetivo sea MENOR que
  la produccion ya en curso (crias nacidas en T-1). Se obtiene interpolando la funcion de
  distribucion predictiva definida por los cuantiles.
"""
from __future__ import annotations

import numpy as np

from ..evaluation import auc, conteo_clases, metricas_regresion
from .modelos import Q, pinball


def prob_menor_que(qpred: np.ndarray, umbral: np.ndarray, quantiles=Q) -> np.ndarray:
    """P(demanda <= umbral) a partir de los cuantiles predichos (interpolacion lineal)."""
    out = np.empty(len(qpred))
    for i, (qs, u) in enumerate(zip(qpred, umbral)):
        if np.isnan(u):
            out[i] = np.nan
            continue
        xs = np.concatenate([[0.0], qs, [qs[-1] * 2 + 1]])
        ps = np.concatenate([[0.0], quantiles, [1.0]])
        xs = np.maximum.accumulate(xs + np.arange(len(xs)) * 1e-9)   # estrictamente creciente
        out[i] = float(np.interp(u, xs, ps))
    return out


def metricas_pronostico(df, qpred, prefijo="") -> dict:
    y = df["y"].to_numpy(float)
    i50 = list(Q).index(0.5)
    m = metricas_regresion(y, qpred[:, i50], prefijo)
    m[f"{prefijo}pinball"] = pinball(y, qpred)
    lo, hi = qpred[:, list(Q).index(0.1)], qpred[:, list(Q).index(0.9)]
    m[f"{prefijo}cobertura_80"] = float(np.mean((y >= lo) & (y <= hi)) * 100)
    m[f"{prefijo}ancho_intervalo_80"] = float(np.mean(hi - lo))
    score = prob_menor_que(qpred, df["plan_en_curso"].to_numpy(float))
    m[f"{prefijo}AUC_alerta"] = auc(df["y_alerta"].to_numpy(float), score)
    m[f"{prefijo}n_alerta_1"], m[f"{prefijo}n_alerta_0"] = conteo_clases(df["y_alerta"])
    m[f"{prefijo}pct_meses_cero"] = float((y == 0).mean() * 100)
    m[f"{prefijo}n"] = int(len(y))
    return m
