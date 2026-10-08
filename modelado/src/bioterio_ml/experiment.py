"""
Orquestacion del Experimento 2: preentrenamiento (BCM) -> fine-tuning (FCQ), con
Walk-Forward 3-Fold + Holdout 50 % y registro de todo en MLflow.

Etapa 1 - PREENTRENAMIENTO (BCM)
  1. Para cada modelo y cada configuracion de su grilla: Walk-Forward CV sobre el 50 %
     inicial de BCM. Se elige la configuracion con menor RMSE promedio.
  2. Con esa configuracion: entrenar en el 50 % inicial y evaluar en el holdout de BCM
     (metricas de referencia del preentrenamiento, y Delta R2 = R2_train - R2_holdout).
  3. Re-entrenar con TODO BCM -> modelo preentrenado que se transfiere a FCQ.

Etapa 2 - FINE-TUNING / ENTRENAMIENTO FINAL (FCQ, datos reales)
  Para cada modelo se comparan tres estrategias (ablacion del aporte del preentrenamiento):
    - solo_preentrenado : el modelo de BCM aplicado directo a FCQ (zero-shot)
    - desde_cero        : entrenado solo con FCQ (sin BCM)
    - fine_tuning       : preentrenado en BCM + ajuste fino con FCQ   <- estrategia del proyecto
  Cada estrategia se evalua con Walk-Forward 3-Fold sobre el 50 % inicial de FCQ y luego
  en el Holdout (50 % final) como evaluacion ciega. Las metricas que exige el cronograma
  son las del Holdout de FCQ.
"""
from __future__ import annotations

import json
import time
import warnings

import numpy as np
import pandas as pd

from . import config as C
from .datasets import construir_panel_bcm, construir_panel_fcq
from .evaluation import (auc, conteo_clases, metricas_regresion,
                         split_holdout, walk_forward_folds)
from .features import construir_features, target_binario
from .models import crear_modelo

warnings.filterwarnings("ignore", category=UserWarning)
MODELOS_ML = ["xgboost", "catboost", "lightgbm", "lstm"]
BASELINES = ["naive_nivel", "naive_lag1"]


# ===========================================================================
# Datos
# ===========================================================================
def preparar(panel: pd.DataFrame, cfg=C.PROBLEMA):
    """panel -> (df_dev, df_hold, df_full, umbral). Agrega y_bin con umbral del tramo dev."""
    df = construir_features(panel, cfg)
    df_full = construir_features(panel, cfg, filtrar=False)
    dev, hold = split_holdout(df, cfg.holdout_frac, gap=cfg.horizonte - 1)
    umbral = float(dev["tasa_desc"].median()) if cfg.umbral_alerta == "mediana_train" else float(cfg.umbral_alerta)
    for d in (df, dev, hold):
        d["y_bin"] = target_binario(d, umbral)
    return df, dev, hold, df_full, umbral


def cargar_todo(path_fcq_xlsx=None, guardar=True):
    panel_bcm = construir_panel_bcm()
    panel_fcq = construir_panel_fcq(path_fcq_xlsx)
    if guardar:
        panel_bcm.to_csv(C.PROCESSED_DIR / "bcm_panel_mensual.csv", index=False)
        panel_fcq.to_csv(C.PROCESSED_DIR / "fcq_panel_mensual.csv", index=False)
    return panel_bcm, panel_fcq


# ===========================================================================
# Evaluacion
# ===========================================================================
def _evaluar(modelo, df, df_full, prefijo):
    y_hat, p = modelo.predict(df, df_full)
    met = metricas_regresion(df["y"], y_hat, prefijo)
    met[f"{prefijo}AUC"] = auc(df["y_bin"], p)
    met[f"{prefijo}n_pos"], met[f"{prefijo}n_neg"] = conteo_clases(df["y_bin"])
    met[f"{prefijo}pct_meses_cero"] = float((df["y"] == 0).mean() * 100)
    return met, y_hat, p


def _promediar(lista):
    claves = lista[0].keys()
    return {k: float(np.nanmean([d[k] for d in lista])) if any(pd.notna(d[k]) for d in lista) else np.nan
            for k in claves}


def walk_forward(nombre, params, dev, df_full, estrategia="desde_cero", pre=None, pequeno=False, gap=0):
    """Metricas promedio (y por fold) de Walk-Forward CV sobre `dev`."""
    folds = []
    for k, (itr, iva) in enumerate(walk_forward_folds(dev, C.PROBLEMA.n_folds_wf, gap=gap), 1):
        tr, va = dev.loc[itr], dev.loc[iva]
        if estrategia == "solo_preentrenado":
            m = pre
        elif estrategia == "fine_tuning":
            m = pre.finetune(tr, df_full)
        else:
            m = crear_modelo(nombre, params).fit(tr, df_full, pequeno=pequeno)
        met, _, _ = _evaluar(m, va, df_full, "cv_")
        met["fold"] = k
        folds.append(met)
    prom = _promediar([{k: v for k, v in f.items() if k != "fold"} for f in folds])
    return prom, folds


# ===========================================================================
# MLflow
# ===========================================================================
def _mlflow():
    import mlflow
    C.MLFLOW_DIR.mkdir(exist_ok=True)
    mlflow.set_tracking_uri(f"sqlite:///{C.MLFLOW_DIR / 'mlflow.db'}")
    mlflow.set_experiment(C.MLFLOW_EXPERIMENT)
    return mlflow


def _log_run(mlflow, nombre_run, tags, params, metrics, artefactos=()):
    with mlflow.start_run(run_name=nombre_run):
        mlflow.set_tags(tags)
        mlflow.log_params({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in params.items()})
        mlflow.log_metrics({k: float(v) for k, v in metrics.items() if v is not None and pd.notna(v)})
        for a in artefactos:
            mlflow.log_artifact(str(a))


# ===========================================================================
# Pipeline completo
# ===========================================================================
def correr_experimento(panel_bcm, panel_fcq, modelos=MODELOS_ML, usar_mlflow=True, verbose=True,
                       cfg=C.PROBLEMA, variante: str = "principal"):
    """`variante` identifica la corrida (ej. 'principal', 'horizonte3') en archivos y en MLflow."""
    C.set_seeds()
    suf = "" if variante == "principal" else f"_{variante}"
    gap = cfg.horizonte - 1
    mlf = _mlflow() if usar_mlflow else None
    log = print if verbose else (lambda *a, **k: None)

    bcm, bcm_dev, bcm_hold, bcm_full, umb_bcm = preparar(panel_bcm, cfg)
    fcq, fcq_dev, fcq_hold, fcq_full, umb_fcq = preparar(panel_fcq, cfg)
    info_datos = {
        "bcm_filas": len(bcm), "bcm_dev": len(bcm_dev), "bcm_holdout": len(bcm_hold),
        "bcm_meses": bcm["periodo"].nunique(), "bcm_umbral_alerta": umb_bcm,
        "fcq_filas": len(fcq), "fcq_dev": len(fcq_dev), "fcq_holdout": len(fcq_hold),
        "fcq_meses": fcq["periodo"].nunique(), "fcq_umbral_alerta": umb_fcq,
        "bcm_corte_holdout": str(bcm_hold["periodo"].min().date()),
        "fcq_corte_holdout": str(fcq_hold["periodo"].min().date()),
    }
    log("Datos:", json.dumps(info_datos, indent=1))

    grids = {"xgboost": C.MODELOS.xgb_grid, "catboost": C.MODELOS.cat_grid,
             "lightgbm": C.MODELOS.lgbm_grid, "lstm": C.MODELOS.lstm_grid}
    filas_pre, filas_ft, filas_cv, filas_grid, predicciones = [], [], [], [], []
    preentrenados = {}

    # ------------------------- Etapa 1: BCM ------------------------------
    for nombre in list(modelos) + BASELINES:
        t0 = time.time()
        if nombre in BASELINES:
            mejor_params, cv_mejor = {}, walk_forward(nombre, {}, bcm_dev, bcm_full, gap=gap)[0]
        else:
            resultados = []
            for i, params in enumerate(grids[nombre]):
                cv, folds = walk_forward(nombre, params, bcm_dev, bcm_full, gap=gap)
                resultados.append((cv["cv_RMSE"], i, params, cv))
                filas_grid.append({"modelo": nombre, "config": i, "params": json.dumps(params), **cv})
                if mlf:
                    _log_run(mlf, f"{nombre}__BCM__grid_cfg{i}{suf}",
                             {"modelo": nombre, "etapa": "busqueda_hiperparametros", "dataset": "BCM",
                              "variante": variante, "horizonte": cfg.horizonte},
                             params, {k: v for k, v in cv.items()})
                log(f"  [BCM-CV] {nombre} cfg{i}: RMSE={cv['cv_RMSE']:.2f} R2={cv['cv_R2']:.3f}")
            _, _, mejor_params, cv_mejor = min(resultados, key=lambda r: r[0])

        m = crear_modelo(nombre, mejor_params).fit(bcm_dev, bcm_full)
        met_tr, _, _ = _evaluar(m, bcm_dev, bcm_full, "train_")
        met_ho, yh, ph = _evaluar(m, bcm_hold, bcm_full, "holdout_")
        fila = {"modelo": nombre, "dataset": "BCM", "estrategia": "preentrenamiento",
                **cv_mejor, **met_tr, **met_ho,
                "dR2": met_tr["train_R2"] - met_ho["holdout_R2"], "params": json.dumps(mejor_params),
                "segundos": round(time.time() - t0, 1)}
        filas_pre.append(fila)
        predicciones.append(bcm_hold[["dataset", "cepa", "periodo", "y", "y_bin"]].assign(
            modelo=nombre, estrategia="preentrenamiento", y_hat=yh, p_alerta=ph))

        # modelo preentrenado final: TODO BCM
        pre = crear_modelo(nombre, mejor_params).fit(bcm, bcm_full)
        preentrenados[nombre] = pre
        if nombre not in BASELINES:
            ext = ".pt" if nombre == "lstm" else ".pkl"
            pre.guardar(C.MODELOS_DIR / f"{nombre}_preentrenado_BCM{suf}{ext}")
        if mlf:
            _log_run(mlf, f"{nombre}__BCM__preentrenamiento{suf}",
                     {"modelo": nombre, "etapa": "preentrenamiento", "dataset": "BCM", "variante": variante, "horizonte": cfg.horizonte},
                     {**mejor_params, **{k: v for k, v in info_datos.items() if k.startswith("bcm")}},
                     {k: v for k, v in fila.items() if isinstance(v, (int, float)) and k != "segundos"})
        log(f"[BCM] {nombre}: holdout R2={met_ho['holdout_R2']:.3f} RMSE={met_ho['holdout_RMSE']:.2f} "
            f"AUC={met_ho['holdout_AUC']:.3f}  ({time.time()-t0:.0f}s)")

    # ------------------------- Etapa 2: FCQ ------------------------------
    for nombre in list(modelos) + BASELINES:
        pre = preentrenados[nombre]
        params = json.loads(next(f["params"] for f in filas_pre if f["modelo"] == nombre))
        estrategias = ["solo_preentrenado", "desde_cero", "fine_tuning"] if nombre not in BASELINES else ["desde_cero"]
        for est in estrategias:
            t0 = time.time()
            cv, folds = walk_forward(nombre, params, fcq_dev, fcq_full, estrategia=est, pre=pre, pequeno=True, gap=gap)
            for f in folds:
                filas_cv.append({"modelo": nombre, "estrategia": est, **f})
            if est == "solo_preentrenado":
                m = pre
            elif est == "fine_tuning":
                m = pre.finetune(fcq_dev, fcq_full)
            else:
                m = crear_modelo(nombre, params).fit(fcq_dev, fcq_full, pequeno=True)
            met_tr, _, _ = _evaluar(m, fcq_dev, fcq_full, "train_")
            met_ho, yh, ph = _evaluar(m, fcq_hold, fcq_full, "holdout_")
            fila = {"modelo": nombre if nombre not in BASELINES else nombre, "dataset": "FCQ",
                    "estrategia": est if nombre not in BASELINES else "linea_base",
                    **cv, **met_tr, **met_ho, "dR2": met_tr["train_R2"] - met_ho["holdout_R2"],
                    "params": json.dumps(params), "segundos": round(time.time() - t0, 1)}
            filas_ft.append(fila)
            predicciones.append(fcq_hold[["dataset", "cepa", "periodo", "y", "y_bin"]].assign(
                modelo=nombre, estrategia=fila["estrategia"], y_hat=yh, p_alerta=ph))
            if est == "fine_tuning" and nombre not in BASELINES:
                ext = ".pt" if nombre == "lstm" else ".pkl"
                m.guardar(C.MODELOS_DIR / f"{nombre}_finetuned_FCQ{suf}{ext}")
            if mlf:
                _log_run(mlf, f"{nombre}__FCQ__{fila['estrategia']}{suf}",
                         {"modelo": nombre, "etapa": "entrenamiento_final", "dataset": "FCQ",
                          "estrategia": fila["estrategia"], "variante": variante, "horizonte": cfg.horizonte},
                         {**params, "ft_boost_rounds": C.MODELOS.ft_boost_rounds,
                          "ft_learning_rate": C.MODELOS.ft_learning_rate,
                          **{k: v for k, v in info_datos.items() if k.startswith("fcq")}},
                         {k: v for k, v in fila.items() if isinstance(v, (int, float)) and k != "segundos"})
            log(f"[FCQ] {nombre:9s} {fila['estrategia']:17s}: CV R2={cv['cv_R2']:.3f} | holdout R2={met_ho['holdout_R2']:.3f} "
                f"RMSE={met_ho['holdout_RMSE']:.2f} MAPE={met_ho['holdout_MAPE']:.1f} AUC={met_ho['holdout_AUC']:.3f}")

    res = {
        "info_datos": info_datos,
        "preentrenamiento": pd.DataFrame(filas_pre),
        "fcq": pd.DataFrame(filas_ft),
        "fcq_folds": pd.DataFrame(filas_cv),
        "grid_bcm": pd.DataFrame(filas_grid),
        "predicciones": pd.concat(predicciones, ignore_index=True),
        "preentrenados": preentrenados, "variante": variante, "cfg": cfg,
        "datos": {"bcm": bcm, "bcm_dev": bcm_dev, "bcm_hold": bcm_hold, "bcm_full": bcm_full,
                  "fcq": fcq, "fcq_dev": fcq_dev, "fcq_hold": fcq_hold, "fcq_full": fcq_full},
    }
    guardar_resultados(res, mlf, suf)
    return res


def guardar_resultados(res, mlf=None, suf=""):
    d = C.METRICAS_DIR
    res["preentrenamiento"].to_csv(d / f"metricas_preentrenamiento_BCM{suf}.csv", index=False)
    res["fcq"].to_csv(d / f"metricas_entrenamiento_final_FCQ{suf}.csv", index=False)
    res["fcq_folds"].to_csv(d / f"metricas_walkforward_folds_FCQ{suf}.csv", index=False)
    res["grid_bcm"].to_csv(d / f"busqueda_hiperparametros_BCM{suf}.csv", index=False)
    res["predicciones"].to_csv(d / f"predicciones_holdout{suf}.csv", index=False)
    with open(d / f"info_datos{suf}.json", "w") as f:
        json.dump(res["info_datos"], f, indent=2)
    for k in ("bcm", "fcq"):
        res["datos"][k].to_csv(C.PROCESSED_DIR / f"{k}_dataset_modelado{suf}.csv", index=False)
    if mlf is not None:
        runs = mlf.search_runs(experiment_names=[C.MLFLOW_EXPERIMENT])
        runs.to_csv(d / "mlflow_export_runs.csv", index=False)
