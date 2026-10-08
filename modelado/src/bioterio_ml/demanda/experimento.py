"""
Orquestacion del Hito 2 - enfoque demanda (protocolo del cronograma).

ETAPA 1 - PREENTRENAMIENTO (BCM)
  1. Para cada modelo y cada configuracion de su grilla: Walk-Forward 3-Fold sobre el 50 %
     inicial de BCM; se elige la de menor perdida pinball promedio.
  2. Con esa configuracion: entrenar en el 50 % inicial y evaluar en el holdout (50 % final).
  3. Re-entrenar con todo BCM -> modelo preentrenado que se transfiere a FCQ.

ETAPA 2 - FINE-TUNING / ENTRENAMIENTO FINAL (FCQ, datos reales)
  Para cada modelo se comparan tres estrategias (misma ablacion que la version 1):
    solo_preentrenado | desde_cero | fine_tuning
  Cada una con Walk-Forward 3-Fold sobre el 50 % inicial de FCQ y evaluacion final ciega en
  el holdout (50 % final). Escenarios: ventana con uso registrado (principal) y ventana
  completa (sensibilidad).
"""
from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd

from .. import config as C
from ..evaluation import split_holdout, walk_forward_folds
from .config_demanda import (CFG, DEM_METRICAS, DEM_MODELOS, DEM_PROCESSED,
                             MLFLOW_EXPERIMENT_DEM, MOD)
from .datos import cargar_paneles, validar_proxy_demanda_bcm
from .features import construir_features_demanda
from .metricas import metricas_pronostico
from .modelos import Q, crear_modelo_demanda

warnings.filterwarnings("ignore")
MODELOS = ["xgboost", "catboost", "lightgbm", "lstm"]
BASE = "naive_cuantil"
COLS_Q = [f"q{int(q * 100)}" for q in Q]


# ---------------------------------------------------------------------------
def _mlflow():
    import mlflow
    C.MLFLOW_DIR.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{C.MLFLOW_DIR / 'mlflow.db'}")
    mlflow.set_experiment(MLFLOW_EXPERIMENT_DEM)
    return mlflow


def _numericas(d: dict) -> dict:
    return {k: v for k, v in d.items()
            if isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, (bool, np.bool_))}


def _log(mlf, nombre, tags, params, metrics):
    if mlf is None:
        return
    with mlf.start_run(run_name=nombre):
        mlf.set_tags({k: str(v) for k, v in tags.items()})
        mlf.log_params({k: (json.dumps(v) if isinstance(v, (dict, list, tuple)) else v) for k, v in params.items()})
        mlf.log_metrics({k: float(v) for k, v in _numericas(metrics).items() if pd.notna(v)})


def _pred_df(df, qpred, **extra) -> pd.DataFrame:
    out = df[["dataset", "cepa", "periodo", "y", "plan_en_curso", "y_alerta"]].copy()
    for k, c in enumerate(COLS_Q):
        out[c] = qpred[:, k]
    for k, v in extra.items():
        out[k] = v
    return out


# ===========================================================================
# ETAPA 1 - BCM
# ===========================================================================
def etapa1_bcm(dfb, dfb_full, mlf=None, log=print):
    dev, hold = split_holdout(dfb, CFG.holdout_frac)
    filas_grid, filas, preds, pre = [], [], [], {}
    for nombre in MODELOS + [BASE]:
        t0 = time.time()
        resultados = []
        for i, params in enumerate(MOD.grids.get(nombre, [{}])):
            folds = []
            for itr, iva in walk_forward_folds(dev, CFG.n_folds_wf):
                m = crear_modelo_demanda(nombre, params).fit(dev.loc[itr], dfb_full)
                folds.append(metricas_pronostico(dev.loc[iva], m.predict(dev.loc[iva], dfb_full), "cv_"))
            cv = pd.DataFrame(folds).mean(numeric_only=True).to_dict()
            resultados.append((cv["cv_pinball"], i, params, cv))
            filas_grid.append({"modelo": nombre, "config": i, "params": json.dumps(params), **cv})
            if nombre != BASE:
                _log(mlf, f"{nombre}__BCM__grid_cfg{i}", {"modelo": nombre, "etapa": "busqueda_hiperparametros",
                     "dataset": "BCM", "target": "demanda"}, params, cv)
        _, i_best, params, cv = min(resultados, key=lambda r: r[0])
        m = crear_modelo_demanda(nombre, params).fit(dev, dfb_full)
        q_tr, q_ho = m.predict(dev, dfb_full), m.predict(hold, dfb_full)
        mt, mh = metricas_pronostico(dev, q_tr, "train_"), metricas_pronostico(hold, q_ho, "holdout_")
        fila = {"modelo": nombre, "dataset": "BCM", "estrategia": "preentrenamiento", "config": i_best,
                "params": json.dumps(params), **cv, **mt, **mh, "dR2": mt["train_R2"] - mh["holdout_R2"],
                "segundos": round(time.time() - t0, 1)}
        filas.append(fila)
        preds.append(_pred_df(hold, q_ho, modelo=nombre, estrategia="preentrenamiento"))
        pre[nombre] = crear_modelo_demanda(nombre, params).fit(dfb, dfb_full)       # -> se transfiere a FCQ
        if nombre != BASE:
            ext = "pt" if nombre == "lstm" else "pkl"
            pre[nombre].guardar(DEM_MODELOS / f"demanda_{nombre}_preentrenado_BCM.{ext}")
        _log(mlf, f"{nombre}__BCM__preentrenamiento", {"modelo": nombre, "etapa": "preentrenamiento",
             "dataset": "BCM", "target": "demanda"}, {**params, "horizonte": CFG.horizonte, "cuantiles": list(Q)}, fila)
        log(f"[BCM] {nombre:13s} CV pinball={cv['cv_pinball']:.2f} | holdout MAE={mh['holdout_MAE']:.1f} "
            f"R2={mh['holdout_R2']:.3f} MAPE={mh['holdout_MAPE']:.0f}% pinball={mh['holdout_pinball']:.2f} "
            f"cob80={mh['holdout_cobertura_80']:.0f}% AUC={mh['holdout_AUC_alerta']:.3f} dR2={fila['dR2']:.2f}")
    return pd.DataFrame(filas), pd.DataFrame(filas_grid), pd.concat(preds, ignore_index=True), pre, dev, hold


# ===========================================================================
# ETAPA 2 - FCQ
# ===========================================================================
def _modelo_estrategia(nombre, est, pre, tr, df_full):
    """Devuelve (modelo, fallback) para la estrategia `est` entrenando con `tr`."""
    if est in ("solo_preentrenado", "linea_base"):
        return pre[nombre], False
    if est == "fine_tuning":
        if len(tr) >= CFG.min_filas_fine_tuning:
            return pre[nombre].finetune(tr, df_full), False
        return pre[nombre], True                       # muy pocos datos: se usa el preentrenado
    if len(tr) >= CFG.min_filas_desde_cero:
        return crear_modelo_demanda(nombre, pre[nombre].params).fit(tr, df_full, pequeno=True), False
    return pre[BASE], True                             # desde cero sin datos suficientes: linea base


def etapa2_fcq(dff, dff_full, pre, escenario, fin, mlf=None, log=print, guardar_modelos=False):
    datos = dff[dff["periodo"] <= pd.Timestamp(fin)].copy()
    dev, hold = split_holdout(datos, CFG.holdout_frac)
    filas, filas_folds, preds = [], [], []
    for nombre in MODELOS + [BASE]:
        estrategias = ["solo_preentrenado", "desde_cero", "fine_tuning"] if nombre != BASE else ["linea_base"]
        for est in estrategias:
            t0 = time.time()
            folds = []
            for k, (itr, iva) in enumerate(walk_forward_folds(dev, CFG.n_folds_wf), 1):
                tr, va = dev.loc[itr], dev.loc[iva]
                m, fb = _modelo_estrategia(nombre, est, pre, tr, dff_full)
                met = metricas_pronostico(va, m.predict(va, dff_full), "cv_")
                met.update({"fold": k, "n_train": len(tr), "fallback": fb})
                folds.append(met)
                filas_folds.append({"escenario": escenario, "modelo": nombre, "estrategia": est, **met})
            cv = pd.DataFrame(folds).drop(columns=["fold", "fallback"]).mean(numeric_only=True).to_dict()
            m, fb = _modelo_estrategia(nombre, est, pre, dev, dff_full)
            q_tr, q_ho = m.predict(dev, dff_full), m.predict(hold, dff_full)
            mt, mh = metricas_pronostico(dev, q_tr, "train_"), metricas_pronostico(hold, q_ho, "holdout_")
            fila = {"escenario": escenario, "modelo": nombre, "dataset": "FCQ", "estrategia": est, **cv, **mt, **mh,
                    "dR2": mt["train_R2"] - mh["holdout_R2"], "folds_con_fallback": int(sum(f["fallback"] for f in folds)),
                    "final_con_fallback": bool(fb), "segundos": round(time.time() - t0, 1)}
            filas.append(fila)
            preds.append(_pred_df(hold, q_ho, modelo=nombre, estrategia=est, escenario=escenario))
            if guardar_modelos and est == "fine_tuning" and nombre != BASE:
                ext = "pt" if nombre == "lstm" else "pkl"
                m.guardar(DEM_MODELOS / f"demanda_{nombre}_finetuned_FCQ.{ext}")
            _log(mlf, f"{nombre}__FCQ__{est}__{escenario}", {"modelo": nombre, "etapa": "entrenamiento_final",
                 "dataset": "FCQ", "estrategia": est, "escenario": escenario, "target": "demanda"},
                 {"horizonte": CFG.horizonte, "ft_boost_rounds": MOD.ft_boost_rounds,
                  "ft_learning_rate": MOD.ft_learning_rate, "fin_ventana": str(pd.Timestamp(fin).date())}, fila)
            log(f"[FCQ {escenario}] {nombre:13s} {est:17s} CV pinball={cv['cv_pinball']:.2f} | holdout "
                f"MAE={mh['holdout_MAE']:.1f} R2={mh['holdout_R2']:.3f} MAPE={mh['holdout_MAPE']:.0f}% "
                f"pinball={mh['holdout_pinball']:.2f} cob80={mh['holdout_cobertura_80']:.0f}% dR2={fila['dR2']:.2f}")
    info = {"filas": len(datos), "dev": len(dev), "holdout": len(hold), "meses": int(datos["periodo"].nunique()),
            "inicio": str(datos["periodo"].min().date()), "corte_holdout": str(hold["periodo"].min().date()),
            "fin": str(datos["periodo"].max().date()), "pct_meses_cero_holdout": float((hold["y"] == 0).mean() * 100)}
    return pd.DataFrame(filas), pd.DataFrame(filas_folds), pd.concat(preds, ignore_index=True), info, dev, hold


# ===========================================================================
def correr(usar_mlflow=True, verbose=True):
    C.set_seeds()
    log = print if verbose else (lambda *a, **k: None)
    mlf = _mlflow() if usar_mlflow else None

    pb, pf = cargar_paneles()
    proxy, ped_vs_ent = validar_proxy_demanda_bcm(pb)
    dfb, dfb_full = construir_features_demanda(pb), construir_features_demanda(pb, filtrar=False)
    dff, dff_full = construir_features_demanda(pf), construir_features_demanda(pf, filtrar=False)

    met_bcm, grid_bcm, pred_bcm, pre, dev_b, hold_b = etapa1_bcm(dfb, dfb_full, mlf, log)

    escenarios = {"FCQ_ventana_uso": CFG.fcq_fin_ventana_uso, "FCQ_ventana_completa": str(pf["periodo"].max().date())}
    mets, folds, preds, infos, splits = [], [], [], {}, {}
    for esc, fin in escenarios.items():
        m, f, p, info, dev, hold = etapa2_fcq(dff, dff_full, pre, esc, fin, mlf, log,
                                              guardar_modelos=(esc == "FCQ_ventana_uso"))
        mets.append(m); folds.append(f); preds.append(p); infos[esc] = info; splits[esc] = (dev, hold)

    info_datos = {"BCM": {"filas": len(dfb), "dev": len(dev_b), "holdout": len(hold_b),
                          "meses": int(dfb["periodo"].nunique()), "inicio": str(dfb["periodo"].min().date()),
                          "corte_holdout": str(hold_b["periodo"].min().date()), "fin": str(dfb["periodo"].max().date()),
                          "pct_meses_cero_holdout": float((hold_b["y"] == 0).mean() * 100)},
                  **infos, "horizonte_meses": CFG.horizonte, "cuantiles": list(Q)}
    res = {"proxy": proxy, "pedidos_vs_entregas": ped_vs_ent, "info_datos": info_datos,
           "met_bcm": met_bcm, "grid_bcm": grid_bcm, "pred_bcm": pred_bcm,
           "met_fcq": pd.concat(mets, ignore_index=True), "folds_fcq": pd.concat(folds, ignore_index=True),
           "pred_fcq": pd.concat(preds, ignore_index=True), "preentrenados": pre,
           "datos": {"dfb": dfb, "dfb_full": dfb_full, "dff": dff, "dff_full": dff_full, "pb": pb, "pf": pf,
                     "dev_bcm": dev_b, "hold_bcm": hold_b, "splits_fcq": splits}}
    guardar(res, mlf)
    return res


def guardar(res, mlf=None):
    d = DEM_METRICAS
    res["met_bcm"].to_csv(d / "metricas_preentrenamiento_BCM.csv", index=False)
    res["grid_bcm"].to_csv(d / "busqueda_hiperparametros_BCM.csv", index=False)
    res["pred_bcm"].to_csv(d / "predicciones_holdout_BCM.csv", index=False)
    res["met_fcq"].to_csv(d / "metricas_entrenamiento_final_FCQ.csv", index=False)
    res["folds_fcq"].to_csv(d / "metricas_walkforward_folds_FCQ.csv", index=False)
    res["pred_fcq"].to_csv(d / "predicciones_holdout_FCQ.csv", index=False)
    with open(d / "info_datos.json", "w") as f:
        json.dump(res["info_datos"], f, indent=2)
    with open(d / "validacion_proxy_demanda_BCM.json", "w") as f:
        json.dump(res["proxy"], f, indent=2)
    res["datos"]["dfb"].to_csv(DEM_PROCESSED / "bcm_dataset_demanda.csv", index=False)
    res["datos"]["dff"].to_csv(DEM_PROCESSED / "fcq_dataset_demanda.csv", index=False)
    if mlf is not None:
        mlf.search_runs(experiment_names=[MLFLOW_EXPERIMENT_DEM]).to_csv(d / "mlflow_export_runs.csv", index=False)
