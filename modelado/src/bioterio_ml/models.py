"""
Modelos del Experimento 2 con una interfaz comun:

    m = crear_modelo("lightgbm", params)
    m.fit(df_train, df_full)            # preentrenamiento o entrenamiento desde cero
    m.finetune(df_train, df_full)       # ajuste fino sobre datos nuevos (FCQ)
    y_hat, p_alerta = m.predict(df, df_full)

Cada modelo tiene DOS cabezas:
  - regresion: predice z (nacimientos en escala log relativa al nivel, ver features.py)
  - clasificacion: probabilidad de "mes con riesgo de sobreproduccion" (para AUC-ROC)

Como se hace el fine-tuning en cada familia
-------------------------------------------
* XGBoost / LightGBM / CatBoost (gradient boosting): CONTINUACION DEL BOOSTING.
  El ensamble preentrenado en BCM se conserva tal cual y se le AGREGAN arboles nuevos
  entrenados sobre los residuos que deja en FCQ, con learning rate menor. Es el
  mecanismo nativo de las tres librerias (xgb_model / init_model) y la forma estandar
  de transferencia en modelos de arboles: la prediccion final es
  F_FCQ(x) = F_BCM(x) + sum(arboles nuevos).
* LSTM: se cargan los pesos preentrenados y se sigue entrenando toda la red con un
  learning rate ~3x menor y early stopping (Yosinski et al., 2014; Howard & Ruder, 2018).
"""
from __future__ import annotations

import copy
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C
from .features import (FEATURES_CAT, FEATURES_NUM, SEQ_BASE, SEQ_STATIC,
                       construir_secuencias, destransformar)


# ===========================================================================
def ajustar_a_n(nombre: str, params: dict, n: int) -> dict:
    """Regularizacion minima por hoja proporcional al tamanio del dataset.
    Con FCQ (decenas de filas) un min_child_samples=20 pensado para BCM impediria
    cualquier division; se escala a ~10 % de las filas (minimo 3)."""
    p = dict(params)
    hoja = int(max(3, min(20, n // 10)))
    if nombre == "lightgbm":
        p["min_child_samples"] = min(p.get("min_child_samples", 20), hoja)
    elif nombre == "xgboost":
        p["min_child_weight"] = min(p.get("min_child_weight", 5), hoja)
    elif nombre == "catboost":
        p["min_data_in_leaf"] = hoja
    return p


class _Constante:
    """Clasificador de respaldo cuando el tramo de entrenamiento tiene una sola clase."""
    def __init__(self, p): self.p = float(p)
    def predict_proba(self, X): return np.column_stack([1 - np.full(len(X), self.p), np.full(len(X), self.p)])


def _xy_cls(df):
    m = df["y_bin"].notna().to_numpy()
    return m, df.loc[m, "y_bin"].astype(int).to_numpy()


# ===========================================================================
class ModeloBoosting:
    def __init__(self, nombre: str, params: dict):
        self.nombre, self.params = nombre, dict(params)
        self.reg = self.cls = None
        self.n_trees_pre = None

    # --- construccion de estimadores ------------------------------------
    def _X(self, df):
        if self.nombre == "catboost":
            cols = [c for c in FEATURES_NUM if c not in ("es_rata", "es_exocriada")] + FEATURES_CAT
            return df[cols]
        return df[FEATURES_NUM]

    def _estimadores(self, params, n_rounds=None, lr=None):
        p = dict(params)
        if n_rounds is not None:
            p["n_estimators" if self.nombre != "catboost" else "iterations"] = n_rounds
        if lr is not None:
            p["learning_rate"] = lr
        if self.nombre == "xgboost":
            import xgboost as xgb
            return (xgb.XGBRegressor(objective="reg:squarederror", random_state=C.SEED, n_jobs=2, **p),
                    xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss", random_state=C.SEED, n_jobs=2, **p))
        if self.nombre == "lightgbm":
            import lightgbm as lgb
            return (lgb.LGBMRegressor(objective="regression", random_state=C.SEED, n_jobs=2, verbose=-1, **p),
                    lgb.LGBMClassifier(objective="binary", random_state=C.SEED, n_jobs=2, verbose=-1, **p))
        if self.nombre == "catboost":
            from catboost import CatBoostClassifier, CatBoostRegressor
            kw = dict(random_seed=C.SEED, verbose=0, allow_writing_files=False, thread_count=2,
                      cat_features=FEATURES_CAT)
            return CatBoostRegressor(loss_function="RMSE", **kw, **p), CatBoostClassifier(loss_function="Logloss", **kw, **p)
        raise ValueError(self.nombre)

    # --- API --------------------------------------------------------------
    def fit(self, df, df_full=None, pequeno: bool = False):
        params = ajustar_a_n(self.nombre, self.params, len(df)) if pequeno else self.params
        self.reg, cls = self._estimadores(params)
        X = self._X(df)
        self.reg.fit(X, df["z"])
        m, yb = _xy_cls(df)
        if len(np.unique(yb)) < 2:
            self.cls = _Constante(yb.mean() if len(yb) else 0.5)
        else:
            cls.fit(X[m], yb)
            self.cls = cls
        return self

    def finetune(self, df, df_full=None):
        """Continua el boosting del modelo preentrenado con arboles nuevos sobre `df`."""
        ft = copy.deepcopy(self)
        mc = C.MODELOS
        params = ajustar_a_n(self.nombre, self.params, len(df))
        reg_new, cls_new = ft._estimadores(params, n_rounds=mc.ft_boost_rounds, lr=mc.ft_learning_rate)
        X = ft._X(df)
        m, yb = _xy_cls(df)
        if self.nombre == "xgboost":
            reg_new.fit(X, df["z"], xgb_model=self.reg.get_booster())
            if not isinstance(self.cls, _Constante) and len(np.unique(yb)) == 2:
                cls_new.fit(X[m], yb, xgb_model=self.cls.get_booster()); ft.cls = cls_new
        elif self.nombre == "lightgbm":
            reg_new.fit(X, df["z"], init_model=self.reg.booster_)
            if not isinstance(self.cls, _Constante) and len(np.unique(yb)) == 2:
                cls_new.fit(X[m], yb, init_model=self.cls.booster_); ft.cls = cls_new
        elif self.nombre == "catboost":
            reg_new.fit(X, df["z"], init_model=self.reg)
            if not isinstance(self.cls, _Constante) and len(np.unique(yb)) == 2:
                cls_new.fit(X[m], yb, init_model=self.cls); ft.cls = cls_new
        ft.reg = reg_new
        return ft

    def predict(self, df, df_full=None):
        X = self._X(df)
        z = self.reg.predict(X)
        return destransformar(z, df["nivel"].to_numpy()), self.cls.predict_proba(X)[:, 1]

    def importancias(self) -> pd.Series:
        cols = list(self._X(pd.DataFrame(columns=FEATURES_NUM + FEATURES_CAT)).columns)
        if self.nombre == "catboost":
            imp = self.reg.get_feature_importance()
        else:
            imp = self.reg.feature_importances_
        return pd.Series(imp, index=cols).sort_values(ascending=False)

    def guardar(self, path: Path):
        with open(path, "wb") as f:
            pickle.dump(self, f)


# ===========================================================================
class _RedLSTM:
    """Se construye en forma diferida para no importar torch si no se usa el LSTM."""
    @staticmethod
    def crear(n_feat, n_static, hidden, layers, dropout):
        import torch.nn as nn

        class Red(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(n_feat, hidden, num_layers=layers, batch_first=True,
                                    dropout=dropout if layers > 1 else 0.0)
                self.drop = nn.Dropout(dropout)
                self.cabeza = nn.Sequential(nn.Linear(hidden + n_static, hidden), nn.ReLU(),
                                            nn.Dropout(dropout), nn.Linear(hidden, 2))

            def forward(self, x_seq, x_static):
                import torch
                _, (h, _) = self.lstm(x_seq)
                z = torch.cat([self.drop(h[-1]), x_static], dim=1)
                out = self.cabeza(z)
                return out[:, 0], out[:, 1]          # (z_regresion, logit_alerta)
        return Red()


class ModeloLSTM:
    """LSTM multitarea (regresion + alerta) sobre ventanas de `lookback` meses."""
    nombre = "lstm"

    def __init__(self, params: dict, lookback: int = C.PROBLEMA.lookback_lstm):
        self.params, self.lookback = dict(params), lookback
        self.red = None

    def _tensores(self, df, df_full):
        import torch
        xs, xst = construir_secuencias(df_full, df, self.lookback)
        z = df["z"].to_numpy(np.float32) if "z" in df else np.zeros(len(df), np.float32)
        yb = df["y_bin"].to_numpy(np.float32) if "y_bin" in df else np.full(len(df), np.nan, np.float32)
        return (torch.tensor(xs), torch.tensor(xst), torch.tensor(z), torch.tensor(yb))

    def _entrenar(self, df, df_full, lr, epochs, patience):
        import torch
        torch.manual_seed(C.SEED)
        # validacion interna = ultimos ~15 % de meses del tramo de entrenamiento (temporal)
        meses = np.sort(df["periodo"].unique())
        n_val = max(1, int(round(len(meses) * 0.15)))
        tr = df[df["periodo"].isin(meses[:-n_val])]
        va = df[df["periodo"].isin(meses[-n_val:])]
        if len(tr) < 4:
            tr, va = df, df
        Ttr, Tva = self._tensores(tr, df_full), self._tensores(va, df_full)
        opt = torch.optim.Adam(self.red.parameters(), lr=lr, weight_decay=1e-4)
        mse, bce = torch.nn.MSELoss(), torch.nn.BCEWithLogitsLoss()
        bs = int(self.params.get("batch_size", 32))
        g = torch.Generator().manual_seed(C.SEED)

        def perdida(T, idx=None):
            xs, xst, z, yb = (t if idx is None else t[idx] for t in T)
            zh, logit = self.red(xs, xst)
            l = mse(zh, z)
            m = ~torch.isnan(yb)
            if m.any():
                l = l + 0.5 * bce(logit[m], yb[m])
            return l

        mejor, mejor_estado, sin_mejora = np.inf, copy.deepcopy(self.red.state_dict()), 0
        for ep in range(epochs):
            self.red.train()
            perm = torch.randperm(len(Ttr[0]), generator=g)
            for i in range(0, len(perm), bs):
                opt.zero_grad()
                l = perdida(Ttr, perm[i:i + bs])
                l.backward()
                torch.nn.utils.clip_grad_norm_(self.red.parameters(), 1.0)
                opt.step()
            self.red.eval()
            with torch.no_grad():
                lv = float(perdida(Tva))
            if lv < mejor - 1e-5:
                mejor, mejor_estado, sin_mejora = lv, copy.deepcopy(self.red.state_dict()), 0
            else:
                sin_mejora += 1
                if sin_mejora >= patience:
                    break
        self.red.load_state_dict(mejor_estado)
        self.epocas_entrenadas = ep + 1
        return self

    def fit(self, df, df_full, pequeno: bool = False):
        p = self.params
        self.red = _RedLSTM.crear(len(SEQ_BASE), len(SEQ_STATIC), p["hidden"], p["layers"], p["dropout"])
        return self._entrenar(df, df_full, p["lr"], p["epochs"], p["patience"])

    def finetune(self, df, df_full):
        ft = copy.deepcopy(self)
        mc = C.MODELOS
        return ft._entrenar(df, df_full, mc.ft_lstm_lr, mc.ft_lstm_epochs, mc.ft_lstm_patience)

    def predict(self, df, df_full):
        import torch
        xs, xst, _, _ = self._tensores(df, df_full)
        self.red.eval()
        with torch.no_grad():
            zh, logit = self.red(xs, xst)
        return destransformar(zh.numpy(), df["nivel"].to_numpy()), torch.sigmoid(logit).numpy()

    def guardar(self, path: Path):
        import torch
        torch.save({"state_dict": self.red.state_dict(), "params": self.params, "lookback": self.lookback}, path)


# ===========================================================================
class ModeloNaive:
    """Lineas base obligatorias en pronostico (Hyndman & Athanasopoulos, 2021):
    - naive_nivel: el proximo mes = media de los ultimos 6 meses
    - naive_lag1 : el proximo mes = el mes anterior (persistencia)
    Score de alerta: tasa de descarte del mes anterior."""
    def __init__(self, tipo: str = "naive_nivel"):
        self.nombre = self.tipo = tipo

    def fit(self, df, df_full=None, pequeno=False): return self
    def finetune(self, df, df_full=None): return self

    def predict(self, df, df_full=None):
        if self.tipo == "naive_nivel":
            y = df["nivel"].to_numpy()
        else:
            y = destransformar(df["nac_lag1_rel"].to_numpy(), df["nivel"].to_numpy())
        return y, df["tasa_desc_lag1"].to_numpy()


def crear_modelo(nombre: str, params: dict | None = None):
    if nombre in ("xgboost", "lightgbm", "catboost"):
        return ModeloBoosting(nombre, params)
    if nombre == "lstm":
        return ModeloLSTM(params)
    if nombre.startswith("naive"):
        return ModeloNaive(nombre)
    raise ValueError(nombre)
