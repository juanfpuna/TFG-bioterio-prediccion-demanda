"""
Variables para pronosticar la demanda del mes T con informacion disponible en T - L
(L = horizonte de decision = 2 meses; ver config_demanda.py).

Igual que en el Hito 2, todo se expresa relativo al NIVEL reciente de la serie
(escalado por serie, Salinas et al., 2020), para poder transferir de BCM a FCQ. Ventaja
adicional en regresion cuantilica: los cuantiles son equivariantes ante transformaciones
monotonas (Koenker, 2005, sec. 2.2), asi que el cuantil q de z = log(1+y) - log(1+nivel)
se des-transforma exactamente al cuantil q de y.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config_demanda import CFG

FEATURES_DEM = [
    "dem_lagL_rel", "dem_lagL1_rel", "dem_lagL2_rel", "dem_r3_rel", "dem_cv6", "dem_ceros6",
    "nac_lagL_rel", "nac_r3_rel", "desc_lagL_rel", "tasa_desc_r3",
    "mes_sin", "mes_cos", "es_rata", "es_exocriada",
]
FEATURES_CAT = ["especie", "tipo_genetico"]
SEQ_COLS = ["log_dem", "log_nac", "log_desc", "tasa_f", "mes_sin_obs", "mes_cos_obs"]
STATIC_COLS = ["es_rata", "es_exocriada", "mes_sin", "mes_cos"]


def construir_features_demanda(panel: pd.DataFrame, L: int = CFG.horizonte, filtrar: bool = True) -> pd.DataFrame:
    out = []
    for (_, _), d in panel.groupby(["dataset", "cepa"], sort=False):
        d = d.sort_values("periodo").copy()
        dem, nac, desc = d["uso"], d["nacimientos"], d["descarte"]
        conocido = dem.shift(L)                                     # ultimo mes observable en t = T - L
        nivel = conocido.rolling(CFG.ventana_nivel, min_periods=1).mean()
        ln = np.log1p(nivel)
        d["nivel"] = nivel

        d["dem_lagL_rel"] = np.log1p(dem.shift(L)) - ln
        d["dem_lagL1_rel"] = np.log1p(dem.shift(L + 1)) - ln
        d["dem_lagL2_rel"] = np.log1p(dem.shift(L + 2)) - ln
        d["dem_r3_rel"] = np.log1p(conocido.rolling(3, min_periods=1).mean()) - ln
        r6 = conocido.rolling(6, min_periods=2)
        d["dem_cv6"] = (r6.std() / r6.mean().replace(0, np.nan)).fillna(0)
        d["dem_ceros6"] = (conocido == 0).astype(float).where(conocido.notna()).rolling(6, min_periods=1).mean()
        d["nac_lagL_rel"] = np.log1p(nac.shift(L)) - ln
        d["nac_r3_rel"] = np.log1p(nac.shift(L).rolling(3, min_periods=1).mean()) - ln
        d["desc_lagL_rel"] = np.log1p(desc.shift(L)) - ln
        tot = (desc.shift(L) + dem.shift(L)).rolling(3, min_periods=1).sum()
        d["tasa_desc_r3"] = (desc.shift(L).rolling(3, min_periods=1).sum() / tot.replace(0, np.nan))

        mes = d["periodo"].dt.month                                 # mes OBJETIVO (conocido de antemano)
        d["mes_sin"], d["mes_cos"] = np.sin(2 * np.pi * mes / 12), np.cos(2 * np.pi * mes / 12)
        d["es_rata"] = (d["especie"] == "rata").astype(float)
        d["es_exocriada"] = (d["tipo_genetico"] == "exocriada").astype(float)

        # historia cruda para la linea base ingenua (cuantil empirico de los ultimos 6 meses observables)
        for k in range(6):
            d[f"hist_dem_{k}"] = dem.shift(L + k)

        # columnas por mes para las secuencias del LSTM (se usan desplazadas, ver secuencias())
        d["log_dem"], d["log_nac"], d["log_desc"] = np.log1p(dem), np.log1p(nac), np.log1p(desc)
        t_obs = desc / (desc + dem).replace(0, np.nan)
        d["tasa_f"] = t_obs.fillna(t_obs.expanding().mean()).fillna(0.5)
        d["mes_sin_obs"], d["mes_cos_obs"] = np.sin(2 * np.pi * mes / 12), np.cos(2 * np.pi * mes / 12)

        # targets
        d["y"] = dem
        d["z"] = np.log1p(dem) - ln
        # alerta: la produccion ya en curso al decidir (crias que nacen en T-1, concebidas en t)
        # supera a la demanda realizada en T  ->  riesgo de sobreproduccion
        prod = d["produccion"] if "produccion" in d else nac
        d["plan_en_curso"] = prod.shift(1)
        d["y_alerta"] = np.where(d["plan_en_curso"] > 0, (dem < d["plan_en_curso"]).astype(float), np.nan)
        out.append(d)

    df = pd.concat(out, ignore_index=True)
    if not filtrar:
        return df.sort_values(["periodo", "cepa"]).reset_index(drop=True)
    df = df[df["nivel"].notna()].copy()
    df["tasa_desc_r3"] = df.groupby("dataset")["tasa_desc_r3"].transform(lambda s: s.fillna(s.median())).fillna(0.5)
    df[FEATURES_DEM] = df[FEATURES_DEM].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return df.sort_values(["periodo", "cepa"]).reset_index(drop=True)


def destransformar(zq: np.ndarray, nivel: np.ndarray) -> np.ndarray:
    """zq: (n, Q) cuantiles en escala z  ->  (n, Q) cuantiles en animales/mes, sin cruces."""
    y = np.expm1(zq + np.log1p(nivel)[:, None])
    y = np.clip(y, 0, None)
    return np.sort(y, axis=1)        # reordenamiento (Chernozhukov et al., 2010): evita cruces de cuantiles


def secuencias(df_full: pd.DataFrame, filas: pd.DataFrame, L: int, lookback: int):
    """Ventana de `lookback` meses que termina en T-L (lo observable al decidir)."""
    grupos = {k: g.set_index("periodo").sort_index() for k, g in df_full.groupby(["dataset", "cepa"])}
    xs, xst = [], []
    for _, r in filas.iterrows():
        g = grupos[(r["dataset"], r["cepa"])]
        pos = g.index.get_loc(r["periodo"])
        fin = max(0, pos - L + 1)
        hist = g.iloc[max(0, fin - lookback): fin]
        base = hist[SEQ_COLS].to_numpy(dtype=float, copy=True)
        ln = np.log1p(r["nivel"])
        base[:, 0:3] -= ln
        if len(base) < lookback:
            base = np.vstack([np.zeros((lookback - len(base), base.shape[1])), base])
        xs.append(base)
        xst.append(r[STATIC_COLS].to_numpy(dtype=float))
    return np.stack(xs).astype(np.float32), np.stack(xst).astype(np.float32)
