"""
Ingenieria de variables sobre el panel mensual (mismo codigo para BCM y FCQ).

Idea central: ESCALADO POR NIVEL.
BCM (Fiocruz-PR) y FCQ (UNA) son bioterios de tamanio muy distinto. Si el modelo
aprende "en BCM nacen ~70 Balb/c por mes", ese conocimiento no sirve en FCQ. Lo que
SI se puede transferir son patrones relativos: "si el mes pasado nacio el doble de lo
habitual, el mes siguiente suele volver al nivel"; "si hubo mucho descarte, la
produccion se reduce". Por eso todas las variables y el target se expresan en escala
logaritmica RELATIVA al nivel reciente de cada serie (media movil de 6 meses), igual
que el escalado por serie de DeepAR (Salinas et al., 2020):

    z_t = log(1 + y_t) - log(1 + nivel_t),   nivel_t = media(y_{t-6} .. y_{t-1})

El modelo predice z_t y luego se des-transforma: y_hat = exp(z_hat + log(1+nivel)) - 1.
Todas las metricas se calculan en la escala original (animales/mes).

Solo se usa informacion hasta t-1 para predecir t (todas las variables tienen shift >= 1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

# Variables tabulares (XGBoost, CatBoost, LightGBM)
FEATURES_NUM = [
    "nac_lag1_rel", "nac_lag2_rel", "nac_lag3_rel", "nac_r3_rel", "nac_cv6", "frac_ceros6",
    "camadas_lag1_rel",
    "uso_lag1_rel", "uso_r3_rel", "desc_lag1_rel", "desc_r3_rel",
    "tasa_desc_lag1", "tasa_desc_r3",
    "mes_sin", "mes_cos",
    "es_rata", "es_exocriada",
]
FEATURES_CAT = ["especie", "tipo_genetico"]          # usadas de forma nativa por CatBoost

# Variables por paso de tiempo para la secuencia del LSTM (se re-escalan respecto
# al nivel del momento de prediccion, ver construir_secuencias)
SEQ_BASE = ["log_nac", "log_uso", "log_desc", "tasa_desc_f", "mes_sin", "mes_cos"]
SEQ_STATIC = ["es_rata", "es_exocriada"]


def _tasa(desc, uso):
    tot = desc + uso
    return np.where(tot > 0, desc / np.where(tot > 0, tot, 1), np.nan)


def construir_features(panel: pd.DataFrame, cfg: C.ConfigProblema = C.PROBLEMA,
                       filtrar: bool = True) -> pd.DataFrame:
    """Devuelve el dataset de modelado: features + targets, una fila por (cepa, mes)."""
    out = []
    for (ds, cepa), d in panel.groupby(["dataset", "cepa"], sort=False):
        d = d.sort_values("periodo").copy()
        nac, uso, desc, cam = d["nacimientos"], d["uso"], d["descarte"], d["n_camadas"]

        nivel = nac.shift(1).rolling(cfg.ventana_nivel, min_periods=cfg.min_periodos_nivel).mean()
        log_nivel = np.log1p(nivel)
        d["nivel"] = nivel

        for k in cfg.lags:
            d[f"nac_lag{k}_rel"] = np.log1p(nac.shift(k)) - log_nivel
        d["nac_r3_rel"] = np.log1p(nac.shift(1).rolling(3, min_periods=2).mean()) - log_nivel
        r6 = nac.shift(1).rolling(6, min_periods=3)
        d["nac_cv6"] = (r6.std() / r6.mean().replace(0, np.nan)).fillna(0)
        d["frac_ceros6"] = (nac.shift(1) == 0).astype(float).rolling(6, min_periods=3).mean()

        cam_nivel = cam.shift(1).rolling(6, min_periods=3).mean()
        d["camadas_lag1_rel"] = np.log1p(cam.shift(1)) - np.log1p(cam_nivel)

        d["uso_lag1_rel"] = np.log1p(uso.shift(1)) - log_nivel
        d["uso_r3_rel"] = np.log1p(uso.shift(1).rolling(3, min_periods=2).mean()) - log_nivel
        d["desc_lag1_rel"] = np.log1p(desc.shift(1)) - log_nivel
        d["desc_r3_rel"] = np.log1p(desc.shift(1).rolling(3, min_periods=2).mean()) - log_nivel

        tasa = pd.Series(_tasa(desc.values, uso.values), index=d.index)
        d["tasa_desc"] = tasa                                   # tasa del mes t (para el target binario)
        d["tasa_desc_lag1"] = tasa.shift(1)
        d["tasa_desc_r3"] = pd.Series(_tasa(desc.shift(1).rolling(3, min_periods=1).sum().values,
                                            uso.shift(1).rolling(3, min_periods=1).sum().values), index=d.index)

        mes = d["periodo"].dt.month
        d["mes_sin"], d["mes_cos"] = np.sin(2 * np.pi * mes / 12), np.cos(2 * np.pi * mes / 12)
        d["es_rata"] = (d["especie"] == "rata").astype(float)
        d["es_exocriada"] = (d["tipo_genetico"] == "exocriada").astype(float)

        # Componentes de secuencia (LSTM)
        d["log_nac"], d["log_uso"], d["log_desc"] = np.log1p(nac), np.log1p(uso), np.log1p(desc)
        d["tasa_desc_f"] = tasa.fillna(tasa.expanding().mean()).fillna(0.5)

        # Targets
        h = cfg.horizonte
        y = nac.rolling(h).sum().shift(-(h - 1)) / h if h > 1 else nac
        d["y"] = y
        d["z"] = np.log1p(y) - log_nivel
        out.append(d)

    df = pd.concat(out, ignore_index=True)
    if not filtrar:            # version completa (para mirar historia en las secuencias LSTM)
        return df.sort_values(["periodo", "cepa"]).reset_index(drop=True)
    # Filas utilizables: nivel definido y target disponible
    df = df[df["nivel"].notna() & df["y"].notna()].copy()
    # Las tasas pueden ser NaN si en el mes no hubo salidas: se imputan con la mediana
    # del propio dataset (no usa informacion futura relevante: es una constante global)
    for c in ["tasa_desc_lag1", "tasa_desc_r3"]:
        df[c] = df.groupby("dataset")[c].transform(lambda s: s.fillna(s.median()))
    for c in FEATURES_NUM:
        df[c] = df[c].replace([np.inf, -np.inf], np.nan)
    df[FEATURES_NUM] = df[FEATURES_NUM].fillna(0.0)
    return df.sort_values(["periodo", "cepa"]).reset_index(drop=True)


def target_binario(df: pd.DataFrame, umbral: float) -> pd.Series:
    """1 = mes con riesgo de sobreproduccion (tasa de descarte > umbral). NaN si no hubo salidas."""
    return pd.Series(np.where(df["tasa_desc"].isna(), np.nan, (df["tasa_desc"] > umbral).astype(float)), index=df.index)


def destransformar(z_hat: np.ndarray, nivel: np.ndarray) -> np.ndarray:
    return np.clip(np.expm1(z_hat + np.log1p(nivel)), 0, None)


# ---------------------------------------------------------------------------
# Secuencias para el LSTM
# ---------------------------------------------------------------------------
def construir_secuencias(df_full: pd.DataFrame, filas: pd.DataFrame, lookback: int):
    """Para cada fila objetivo (cepa, mes t) arma la ventana [t-lookback, t-1].

    `df_full` es el panel con features de TODO el dataset (para poder mirar hacia atras
    aunque esos meses esten fuera del conjunto de entrenamiento: son informacion pasada,
    por lo que no hay leakage). Las magnitudes se expresan relativas al nivel en t.
    """
    X_seq, X_static = [], []
    grupos = {k: g.set_index("periodo").sort_index() for k, g in df_full.groupby(["dataset", "cepa"])}
    for _, r in filas.iterrows():
        g = grupos[(r["dataset"], r["cepa"])]
        hist = g.loc[:r["periodo"]].iloc[:-1].tail(lookback)          # meses < t
        base = hist[SEQ_BASE].to_numpy(dtype=float, copy=True)
        ln = np.log1p(r["nivel"])
        base[:, 0:3] = base[:, 0:3] - ln                               # relativo al nivel
        if len(base) < lookback:                                       # padding al inicio
            pad = np.zeros((lookback - len(base), base.shape[1]))
            base = np.vstack([pad, base])
        X_seq.append(base)
        X_static.append(r[SEQ_STATIC].to_numpy(dtype=float))
    return np.stack(X_seq).astype(np.float32), np.stack(X_static).astype(np.float32)
