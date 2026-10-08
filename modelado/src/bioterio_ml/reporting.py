"""
Figuras y tablas resumen del Experimento 2 (se guardan en outputs/figuras y outputs/metricas).

Paleta categorica fija (orden validado para daltonismo): azul, naranja, aqua, amarillo.
Las lineas base (naive) van en gris para que se lean como referencia, no como modelo.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from . import config as C  # noqa: E402
from .evaluation import cumple  # noqa: E402

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300"]
GRIS, TINTA, TINTA2 = "#8c8c8c", "#0b0b0b", "#52514e"
COLOR_MODELO = {"xgboost": SERIES[0], "catboost": SERIES[1], "lightgbm": SERIES[2], "lstm": SERIES[3],
                "naive_nivel": GRIS, "naive_lag1": "#b5b5b5"}
COLOR_ESTRATEGIA = {"solo_preentrenado": SERIES[0], "desde_cero": SERIES[1], "fine_tuning": SERIES[2]}
NOMBRE = {"xgboost": "XGBoost (ref.)", "catboost": "CatBoost", "lightgbm": "LightGBM", "lstm": "LSTM",
          "naive_nivel": "Naive (media 6m)", "naive_lag1": "Naive (mes anterior)"}


def _estilo():
    plt.rcParams.update({
        "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
        "axes.edgecolor": "#d0cfca", "axes.labelcolor": TINTA2, "xtick.color": TINTA2, "ytick.color": TINTA2,
        "axes.grid": True, "grid.color": "#ebeae6", "grid.linewidth": 0.8, "axes.spines.top": False,
        "axes.spines.right": False, "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
        "axes.titlecolor": TINTA, "legend.frameon": False, "lines.linewidth": 2,
    })


def _guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(C.FIGURAS_DIR / nombre, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
def fig_series(res):
    _estilo()
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5))
    for ax, k, titulo in [(axes[0], "bcm", "BCM (Fiocruz-PR) - preentrenamiento"),
                          (axes[1], "fcq", "FCQ (UNA) - fine-tuning y evaluacion final")]:
        d = res["datos"][f"{k}_full"]
        hold_ini = res["datos"][f"{k}_hold"]["periodo"].min()
        for i, (cepa, g) in enumerate(d.groupby("cepa")):
            ax.plot(g["periodo"], g["nacimientos"], color=SERIES[i % len(SERIES)], lw=1.6, label=cepa)
        ax.axvspan(hold_ini, d["periodo"].max(), color="#ebeae6", alpha=0.6, lw=0)
        ax.text(hold_ini, ax.get_ylim()[1] * 0.95, "  holdout (50 %)", color=TINTA2, va="top", fontsize=9)
        ax.set_title(titulo, loc="left")
        ax.set_ylabel("Nacimientos / mes")
        ax.legend(ncol=5, loc="upper left", bbox_to_anchor=(0, -0.08), fontsize=9)
    _guardar(fig, "01_series_nacimientos.png")


def fig_comparacion_fcq(res):
    """RMSE y MAE en el holdout de FCQ por modelo y estrategia (dos paneles, misma escala de unidad)."""
    _estilo()
    df = res["fcq"].copy()
    modelos = [m for m in ["xgboost", "catboost", "lightgbm", "lstm"] if m in df["modelo"].unique()]
    estr = ["solo_preentrenado", "desde_cero", "fine_tuning"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6), sharey=False)
    for ax, met in zip(axes, ["holdout_RMSE", "holdout_MAE"]):
        x = np.arange(len(modelos)); w = 0.26
        for j, e in enumerate(estr):
            vals = [df[(df.modelo == m) & (df.estrategia == e)][met].mean() for m in modelos]
            ax.bar(x + (j - 1) * w, vals, width=w - 0.03, color=COLOR_ESTRATEGIA[e], label=e.replace("_", " "))
        for b, ls in [("naive_nivel", "--"), ("naive_lag1", ":")]:
            v = df[df.modelo == b][met]
            if len(v):
                ax.axhline(v.iloc[0], color=GRIS, ls=ls, lw=1.2)
                ax.text(len(modelos) - 0.5, v.iloc[0], f" {NOMBRE[b]}", color=TINTA2, fontsize=8, va="bottom", ha="right")
        ax.set_xticks(x, [NOMBRE[m] for m in modelos])
        ax.set_title(f"{met.split('_')[1]} en holdout FCQ (animales/mes, menor es mejor)", loc="left")
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.1), ncol=3)
    _guardar(fig, "02_comparacion_holdout_FCQ.png")


def fig_ablacion_cv(res):
    _estilo()
    f = res["fcq_folds"]
    f = f[f["modelo"].isin(["xgboost", "catboost", "lightgbm", "lstm"])]
    piv = f.groupby(["modelo", "estrategia"])["cv_RMSE"].agg(["mean", "std"]).reset_index()
    modelos = [m for m in ["xgboost", "catboost", "lightgbm", "lstm"] if m in piv.modelo.unique()]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    x = np.arange(len(modelos)); w = 0.26
    for j, e in enumerate(["solo_preentrenado", "desde_cero", "fine_tuning"]):
        sub = piv[piv.estrategia == e].set_index("modelo").reindex(modelos)
        ax.bar(x + (j - 1) * w, sub["mean"], yerr=sub["std"], width=w - 0.03, color=COLOR_ESTRATEGIA[e],
               label=e.replace("_", " "), error_kw=dict(ecolor=TINTA2, lw=1, capsize=3))
    ax.set_xticks(x, [NOMBRE[m] for m in modelos])
    ax.set_ylabel("RMSE (media +- d.e. de 3 folds)")
    ax.set_title("Walk-Forward 3-Fold en FCQ: aporte del preentrenamiento", loc="left")
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.1))
    _guardar(fig, "03_ablacion_walkforward_FCQ.png")


def fig_pred_vs_real(res, modelo=None, estrategia="fine_tuning"):
    _estilo()
    p = res["predicciones"]
    p = p[(p["dataset"] == "FCQ")]
    if modelo is None:
        t = res["fcq"][res["fcq"].estrategia == estrategia]
        modelo = t.sort_values("holdout_RMSE").iloc[0]["modelo"]
    sub = p[(p.modelo == modelo) & (p.estrategia == estrategia)]
    base = p[(p.modelo == "naive_nivel")]
    cepas = sorted(sub["cepa"].unique())
    fig, axes = plt.subplots(len(cepas), 1, figsize=(11, 2.6 * len(cepas)), sharex=True, squeeze=False)
    for ax, cepa in zip(axes[:, 0], cepas):
        s = sub[sub.cepa == cepa]; b = base[base.cepa == cepa]
        ax.plot(s["periodo"], s["y"], color=TINTA, lw=2, marker="o", ms=4, label="Real")
        ax.plot(s["periodo"], s["y_hat"], color=SERIES[0], lw=2, marker="o", ms=4, label=f"{NOMBRE[modelo]} ({estrategia.replace('_', ' ')})")
        ax.plot(b["periodo"], b["y_hat"], color=GRIS, lw=1.4, ls="--", label=NOMBRE["naive_nivel"])
        ax.set_title(cepa, loc="left", fontsize=10)
        ax.set_ylabel("Nac./mes")
    axes[-1, 0].legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.25), fontsize=9)
    fig.suptitle("Holdout FCQ: prediccion vs. real", x=0.01, ha="left", fontweight="bold")
    _guardar(fig, "04_prediccion_vs_real_FCQ.png")


def fig_importancias(res):
    _estilo()
    pre = res.get("preentrenados", {})
    mods = [m for m in ["catboost", "lightgbm", "xgboost"] if m in pre]
    if not mods:
        return
    fig, axes = plt.subplots(1, len(mods), figsize=(5 * len(mods), 5), squeeze=False)
    for ax, m in zip(axes[0], mods):
        imp = pre[m].importancias()
        imp = (imp / imp.sum()).sort_values().tail(12)
        ax.barh(imp.index, imp.values, color=COLOR_MODELO[m], height=0.6)
        ax.set_title(f"{NOMBRE[m]} (preentrenado BCM)", loc="left", fontsize=11)
        ax.set_xlabel("Importancia relativa")
    _guardar(fig, "05_importancia_variables.png")


def fig_shap(res, modelo="lightgbm"):
    """Resumen SHAP (Lundberg & Lee, 2017) del modelo preentrenado sobre el holdout de FCQ."""
    try:
        import shap
    except ImportError:
        return
    pre = res.get("preentrenados", {}).get(modelo)
    if pre is None:
        return
    X = pre._X(res["datos"]["fcq"])
    sv = shap.TreeExplainer(pre.reg).shap_values(X)
    _estilo()
    plt.figure(figsize=(8, 5.5))
    shap.summary_plot(sv, X, show=False, max_display=12, plot_size=None)
    plt.title(f"SHAP - {NOMBRE[modelo]} preentrenado, aplicado a FCQ", loc="left", fontsize=11)
    fig = plt.gcf()
    _guardar(fig, "06_shap_resumen.png")


def fig_roc_bcm(res):
    """ROC del componente de alertas en el holdout de BCM (preentrenamiento), donde si
    hay suficientes casos de ambas clases para que el AUC sea informativo."""
    from sklearn.metrics import roc_curve
    _estilo()
    p = res["predicciones"]
    p = p[(p.dataset == "BCM") & p["y_bin"].notna()]
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    for m in ["xgboost", "catboost", "lightgbm", "lstm", "naive_nivel"]:
        s = p[p.modelo == m]
        if len(s) and s["y_bin"].nunique() == 2:
            fpr, tpr, _ = roc_curve(s["y_bin"], s["p_alerta"])
            a = res["preentrenamiento"].query("modelo == @m")["holdout_AUC"].iloc[0]
            ax.plot(fpr, tpr, color=COLOR_MODELO[m], lw=2 if m != "naive_nivel" else 1.4,
                    ls="-" if m != "naive_nivel" else "--", label=f"{NOMBRE[m] if m != 'naive_nivel' else 'Tasa mes anterior'} (AUC {a:.2f})")
    ax.plot([0, 1], [0, 1], color="#cfcfcf", ls=":", lw=1)
    npos, nneg = int((s["y_bin"] == 1).sum()), int((s["y_bin"] == 0).sum())
    ax.set_xlabel("Tasa de falsos positivos"); ax.set_ylabel("Tasa de verdaderos positivos")
    ax.set_title(f"ROC alertas (holdout BCM; {npos} pos / {nneg} neg)", loc="left", fontsize=11)
    ax.legend(loc="lower right", fontsize=8.5)
    _guardar(fig, "08_roc_alertas_BCM.png")


def fig_roc(res, estrategia="fine_tuning"):
    from sklearn.metrics import roc_curve
    _estilo()
    p = res["predicciones"]
    p = p[(p.dataset == "FCQ") & p["y_bin"].notna()]
    fig, ax = plt.subplots(figsize=(5.6, 5.2))
    for m in ["xgboost", "catboost", "lightgbm", "lstm"]:
        s = p[(p.modelo == m) & (p.estrategia == estrategia)]
        if len(s) and s["y_bin"].nunique() == 2:
            fpr, tpr, _ = roc_curve(s["y_bin"], s["p_alerta"])
            a = res["fcq"].query("modelo == @m and estrategia == @estrategia")["holdout_AUC"].iloc[0]
            et = f"AUC {a:.2f}" if pd.notna(a) else "AUC n/d"
            ax.plot(fpr, tpr, color=COLOR_MODELO[m], lw=2, label=f"{NOMBRE[m]} ({et})")
    ax.plot([0, 1], [0, 1], color=GRIS, ls="--", lw=1)
    ax.set_xlabel("Tasa de falsos positivos"); ax.set_ylabel("Tasa de verdaderos positivos")
    npos, nneg = int((s["y_bin"] == 1).sum()), int((s["y_bin"] == 0).sum())
    ax.set_title(f"ROC alertas de sobreproduccion\n(holdout FCQ, fine-tuning; {npos} pos / {nneg} neg)", loc="left", fontsize=11)
    ax.legend(loc="lower right", fontsize=9)
    _guardar(fig, "07_roc_alertas_FCQ.png")


# ---------------------------------------------------------------------------
def tabla_resumen(res) -> pd.DataFrame:
    """Tabla comparativa final (holdout FCQ) con el chequeo de criterios del cronograma."""
    df = res["fcq"].copy()
    df["Modelo"] = df["modelo"].map(NOMBRE)
    df["Estrategia"] = df["estrategia"].str.replace("_", " ")
    out = df[["Modelo", "Estrategia", "holdout_R2", "holdout_RMSE", "holdout_MAE", "holdout_MAPE",
              "holdout_WAPE", "holdout_AUC", "holdout_n_pos", "holdout_n_neg", "dR2", "cv_RMSE", "cv_MAE"]].rename(columns={
        "holdout_R2": "R2", "holdout_RMSE": "RMSE", "holdout_MAE": "MAE", "holdout_MAPE": "MAPE %",
        "holdout_WAPE": "WAPE %", "holdout_AUC": "AUC-ROC", "holdout_n_pos": "n alerta=1", "holdout_n_neg": "n alerta=0", "dR2": "Delta R2",
        "cv_RMSE": "RMSE WF-CV", "cv_MAE": "MAE WF-CV"})
    out["R2>0.70"] = [cumple("R2", v) for v in out["R2"]]
    out["MAPE<20%"] = [cumple("MAPE", v) for v in out["MAPE %"]]
    out["AUC>0.75"] = [cumple("AUC", v) for v in out["AUC-ROC"]]
    out["dR2<0.15"] = [cumple("dR2", v) for v in out["Delta R2"]]
    return out.round(3)


def tabla_preentrenamiento(res) -> pd.DataFrame:
    df = res["preentrenamiento"].copy()
    df["Modelo"] = df["modelo"].map(NOMBRE)
    return df[["Modelo", "cv_R2", "cv_RMSE", "cv_MAE", "holdout_R2", "holdout_RMSE", "holdout_MAE",
               "holdout_MAPE", "holdout_WAPE", "holdout_AUC", "holdout_n_pos", "holdout_n_neg", "dR2"]].round(3)


def generar_todo(res, sufijo: str = ""):
    if not sufijo:
        for f in (fig_series, fig_comparacion_fcq, fig_ablacion_cv, fig_pred_vs_real, fig_importancias, fig_shap, fig_roc, fig_roc_bcm):
            try:
                f(res)
            except Exception as ex:          # una figura que falla no debe frenar el reporte
                print(f"[reporting] {f.__name__} fallo: {ex}")
    tabla_resumen(res).to_csv(C.METRICAS_DIR / f"tabla_comparativa_FCQ{sufijo}.csv", index=False)
    tabla_preentrenamiento(res).to_csv(C.METRICAS_DIR / f"tabla_preentrenamiento_BCM{sufijo}.csv", index=False)
