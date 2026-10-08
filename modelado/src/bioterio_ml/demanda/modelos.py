"""
Modelos de PRONOSTICO PROBABILISTICO de demanda (regresion cuantilica).

En lugar de un solo numero ("la demanda sera 30"), cada modelo entrega varios cuantiles
de la distribucion de la demanda futura (q10, q30, q50, q70, q90):
  - q50 (mediana) es el pronostico puntual con el que se calculan R2, RMSE, MAE y MAPE.
  - q10-q90 es un intervalo del 80 % que cuantifica la incertidumbre.
  - Los cuantiles altos son los que despues necesita una politica de produccion: producir
    el cuantil alfa de la demanda es la solucion optima del problema "newsvendor" (Arrow,
    Harris & Marschak, 1951; Khouja, 1999; Ban & Rudin, 2019). Esa politica y su
    simulacion corresponden a la Etapa 4 (Hito 3); aca se deja el pronostico listo.

- Boosting: se entrena un modelo por cuantil minimizando la perdida pinball (Koenker &
  Bassett, 1978), con el objetivo cuantilico nativo de cada libreria.
- LSTM: una sola red con una salida por cuantil y perdida pinball promedio (enfoque
  multi-cuantil de Wen et al., 2017).
- Naive: cuantil empirico de los ultimos 6 meses observables (linea base obligatoria).

Fine-tuning: igual que en el Hito 2 (continuacion del boosting con init_model / xgb_model;
re-entrenamiento del LSTM con learning rate menor).
"""
from __future__ import annotations

import copy
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config as C
from ..models import ajustar_a_n
from .config_demanda import CFG, MOD
from .features import FEATURES_CAT, FEATURES_DEM, SEQ_COLS, STATIC_COLS, destransformar, secuencias

Q = np.array(CFG.cuantiles)


def pinball(y, qpred, quantiles=Q) -> float:
    """Perdida pinball promedio sobre cuantiles (Koenker & Bassett, 1978)."""
    y = np.asarray(y, float)[:, None]
    e = y - qpred
    return float(np.mean(np.maximum(quantiles * e, (quantiles - 1) * e)))


class CuantilBoosting:
    def __init__(self, nombre: str, params: dict, quantiles=Q):
        self.nombre, self.params, self.quantiles = nombre, dict(params), list(quantiles)
        self.modelos = {}

    def _X(self, df):
        if self.nombre == "catboost":
            return df[[c for c in FEATURES_DEM if c not in ("es_rata", "es_exocriada")] + FEATURES_CAT]
        return df[FEATURES_DEM]

    def _est(self, q, params, n_rounds=None, lr=None):
        p = dict(params)
        if n_rounds is not None:
            p["n_estimators" if self.nombre != "catboost" else "iterations"] = n_rounds
        if lr is not None:
            p["learning_rate"] = lr
        if self.nombre == "lightgbm":
            import lightgbm as lgb
            return lgb.LGBMRegressor(objective="quantile", alpha=q, random_state=C.SEED, n_jobs=2, verbose=-1, **p)
        if self.nombre == "xgboost":
            import xgboost as xgb
            return xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=q, random_state=C.SEED, n_jobs=2, **p)
        if self.nombre == "catboost":
            from catboost import CatBoostRegressor
            return CatBoostRegressor(loss_function=f"Quantile:alpha={q}", random_seed=C.SEED, verbose=0,
                                     allow_writing_files=False, thread_count=2, cat_features=FEATURES_CAT, **p)
        raise ValueError(self.nombre)

    def fit(self, df, df_full=None, pequeno=False):
        params = ajustar_a_n(self.nombre, self.params, len(df)) if pequeno else self.params
        X = self._X(df)
        for q in self.quantiles:
            self.modelos[q] = self._est(q, params).fit(X, df["z"])
        return self

    def finetune(self, df, df_full=None):
        ft = copy.deepcopy(self)
        params = ajustar_a_n(self.nombre, self.params, len(df))
        X = ft._X(df)
        for q in self.quantiles:
            nuevo = ft._est(q, params, MOD.ft_boost_rounds, MOD.ft_learning_rate)
            base = self.modelos[q]
            if self.nombre == "xgboost":
                nuevo.fit(X, df["z"], xgb_model=base.get_booster())
            elif self.nombre == "lightgbm":
                nuevo.fit(X, df["z"], init_model=base.booster_)
            else:
                nuevo.fit(X, df["z"], init_model=base)
            ft.modelos[q] = nuevo
        return ft

    def predict(self, df, df_full=None) -> np.ndarray:
        X = self._X(df)
        zq = np.column_stack([self.modelos[q].predict(X) for q in self.quantiles])
        return destransformar(zq, df["nivel"].to_numpy())

    def guardar(self, path: Path):
        with open(path, "wb") as f:
            pickle.dump(self, f)


class CuantilLSTM:
    nombre = "lstm"

    def __init__(self, params: dict, quantiles=Q, L: int = CFG.horizonte, lookback: int = CFG.lookback_lstm):
        self.params, self.quantiles, self.L, self.lookback = dict(params), np.array(quantiles), L, lookback
        self.red = None

    def _red(self):
        import torch.nn as nn
        p, nq = self.params, len(self.quantiles)

        class Red(nn.Module):
            def __init__(s):
                super().__init__()
                s.lstm = nn.LSTM(len(SEQ_COLS), p["hidden"], num_layers=p["layers"], batch_first=True,
                                 dropout=p["dropout"] if p["layers"] > 1 else 0.0)
                s.drop = nn.Dropout(p["dropout"])
                s.cab = nn.Sequential(nn.Linear(p["hidden"] + len(STATIC_COLS), p["hidden"]), nn.ReLU(),
                                      nn.Dropout(p["dropout"]), nn.Linear(p["hidden"], nq))

            def forward(s, xs, xst):
                import torch
                _, (h, _) = s.lstm(xs)
                return s.cab(torch.cat([s.drop(h[-1]), xst], dim=1))
        return Red()

    def _T(self, df, df_full):
        import torch
        xs, xst = secuencias(df_full, df, self.L, self.lookback)
        return torch.tensor(xs), torch.tensor(xst), torch.tensor(df["z"].to_numpy(np.float32))

    def _pin(self, pred, z):
        import torch
        qs = torch.tensor(self.quantiles, dtype=torch.float32)
        e = z[:, None] - pred
        return torch.mean(torch.maximum(qs * e, (qs - 1) * e))

    def _entrenar(self, df, df_full, lr, epochs, patience):
        import torch
        torch.manual_seed(C.SEED)
        meses = np.sort(df["periodo"].unique())
        n_val = max(1, int(round(len(meses) * 0.15)))
        tr, va = df[df["periodo"].isin(meses[:-n_val])], df[df["periodo"].isin(meses[-n_val:])]
        if len(tr) < 4:
            tr, va = df, df
        Ttr, Tva = self._T(tr, df_full), self._T(va, df_full)
        opt = torch.optim.Adam(self.red.parameters(), lr=lr, weight_decay=1e-4)
        g = torch.Generator().manual_seed(C.SEED)
        bs = int(self.params.get("batch_size", 32))
        mejor, estado, sin = np.inf, copy.deepcopy(self.red.state_dict()), 0
        for _ in range(epochs):
            self.red.train()
            perm = torch.randperm(len(Ttr[0]), generator=g)
            for i in range(0, len(perm), bs):
                idx = perm[i:i + bs]
                opt.zero_grad()
                loss = self._pin(self.red(Ttr[0][idx], Ttr[1][idx]), Ttr[2][idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.red.parameters(), 1.0)
                opt.step()
            self.red.eval()
            with torch.no_grad():
                lv = float(self._pin(self.red(Tva[0], Tva[1]), Tva[2]))
            if lv < mejor - 1e-5:
                mejor, estado, sin = lv, copy.deepcopy(self.red.state_dict()), 0
            else:
                sin += 1
                if sin >= patience:
                    break
        self.red.load_state_dict(estado)
        return self

    def fit(self, df, df_full, pequeno=False):
        self.red = self._red()
        p = self.params
        return self._entrenar(df, df_full, p["lr"], p["epochs"], p["patience"])

    def finetune(self, df, df_full):
        ft = copy.deepcopy(self)
        return ft._entrenar(df, df_full, MOD.ft_lstm_lr, MOD.ft_lstm_epochs, MOD.ft_lstm_patience)

    def predict(self, df, df_full) -> np.ndarray:
        import torch
        xs, xst, _ = self._T(df, df_full)
        self.red.eval()
        with torch.no_grad():
            zq = self.red(xs, xst).numpy()
        return destransformar(zq, df["nivel"].to_numpy())

    def guardar(self, path: Path):
        import torch
        torch.save({"state_dict": self.red.state_dict(), "params": self.params,
                    "quantiles": self.quantiles.tolist()}, path)


class CuantilNaive:
    """Cuantiles empiricos de los ultimos 6 meses de demanda observables en T-L."""
    nombre = "naive_cuantil"

    def __init__(self, params=None, quantiles=Q):
        self.quantiles = np.array(quantiles)

    def fit(self, df, df_full=None, pequeno=False): return self
    def finetune(self, df, df_full=None): return self

    def predict(self, df, df_full=None) -> np.ndarray:
        H = df[[f"hist_dem_{k}" for k in range(6)]].to_numpy(float)
        out = np.zeros((len(df), len(self.quantiles)))
        for i, h in enumerate(H):
            h = h[~np.isnan(h)]
            out[i] = np.quantile(h, self.quantiles) if len(h) else 0.0
        return out


def crear_modelo_demanda(nombre: str, params: dict | None = None):
    if nombre in ("xgboost", "lightgbm", "catboost"):
        return CuantilBoosting(nombre, params)
    if nombre == "lstm":
        return CuantilLSTM(params)
    if nombre == "naive_cuantil":
        return CuantilNaive()
    raise ValueError(nombre)
