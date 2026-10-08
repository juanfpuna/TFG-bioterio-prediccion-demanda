"""Figuras y tablas del Hito 2 - enfoque demanda (outputs/hito2_demanda/{figuras,metricas})."""
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from .. import config as C  # noqa: E402
from ..evaluation import cumple  # noqa: E402
from ..reporting import GRIS, SERIES, TINTA, TINTA2, _estilo  # noqa: E402
from .config_demanda import CFG, DEM_FIGURAS, DEM_METRICAS  # noqa: E402
from .modelos import Q  # noqa: E402

NOMBRE = {"xgboost": "XGBoost", "catboost": "CatBoost", "lightgbm": "LightGBM", "lstm": "LSTM",
          "naive_cuantil": "Naive (cuantil 6 meses)"}
COLOR = {"xgboost": SERIES[0], "catboost": SERIES[1], "lightgbm": SERIES[2], "lstm": SERIES[3], "naive_cuantil": GRIS}
COLOR_EST = {"solo_preentrenado": SERIES[0], "desde_cero": SERIES[1], "fine_tuning": SERIES[2]}
MODELOS = ["xgboost", "catboost", "lightgbm", "lstm"]
COLS_Q = [f"q{int(q * 100)}" for q in Q]


def _guardar(fig, nombre):
    fig.tight_layout()
    fig.savefig(DEM_FIGURAS / nombre, dpi=150)
    plt.close(fig)


def _mejor_fcq(res, esc="FCQ_ventana_uso"):
    m = res["met_fcq"].query("escenario == @esc and modelo != 'naive_cuantil' and estrategia == 'fine_tuning'")
    return m.sort_values("holdout_MAE").iloc[0]["modelo"]


def _mejor_bcm(res):
    return res["met_bcm"].query("modelo != 'naive_cuantil'").sort_values("holdout_pinball").iloc[0]["modelo"]


# ---------------------------------------------------------------------------
def fig_validacion_proxy(res):
    _estilo()
    m = res["pedidos_vs_entregas"]
    ped = pd.read_csv(C.BCM_LIMPIEZA_DIR / "pedidos_model_clean.csv", parse_dates=["data_solic", "data_inicio"])
    ant = (ped["data_inicio"] - ped["data_solic"]).dt.days
    ant = ant[(ant >= 0) & (ant <= 120)]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    ax[0].scatter(m["pedidos"], m["entregados"], s=22, color=SERIES[0], alpha=0.75, edgecolor="white", linewidth=0.5)
    lim = max(m["pedidos"].max(), m["entregados"].max()) * 1.05
    ax[0].plot([0, lim], [0, lim], color=GRIS, ls="--", lw=1)
    ax[0].set_xlabel("Animales pedidos (cepa, mes)"); ax[0].set_ylabel("Animales entregados (cepa, mes)")
    ax[0].set_title(f"BCM: lo entregado sigue a lo pedido (r = {res['proxy']['corr_mensual_pedidos_entregados']:.2f})",
                    loc="left", fontsize=11)
    ax[1].hist(ant, bins=np.arange(0, 121, 5), color=SERIES[1], edgecolor="white")
    ax[1].axvline(42, color=TINTA, lw=1.5, ls="--")
    ax[1].text(44, ax[1].get_ylim()[1] * 0.92, "6 semanas: tiempo minimo\npara producir un animal",
               fontsize=8.5, color=TINTA2, va="top")
    ax[1].set_xlabel("Dias entre el pedido y el inicio del protocolo"); ax[1].set_ylabel("Pedidos")
    ax[1].set_title(f"Anticipacion de los pedidos (mediana {res['proxy']['anticipacion_pedido_dias_mediana']:.0f} dias)",
                    loc="left", fontsize=11)
    _guardar(fig, "d01_validacion_proxy_y_anticipacion.png")


def fig_series(res):
    _estilo()
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.5))
    pb, pf = res["datos"]["pb"], res["datos"]["pf"]
    hb = res["datos"]["hold_bcm"]["periodo"].min()
    hf = res["datos"]["splits_fcq"]["FCQ_ventana_uso"][1]["periodo"].min()
    fin_uso = pd.Timestamp(CFG.fcq_fin_ventana_uso)
    for ax, p, titulo, h in [(axes[0], pb, "BCM - demanda (uso) por cepa - preentrenamiento", hb),
                             (axes[1], pf, "FCQ - demanda (uso) por cepa - fine-tuning", hf)]:
        for i, (cepa, g) in enumerate(p.groupby("cepa")):
            ax.plot(g["periodo"], g["uso"], color=SERIES[i % len(SERIES)], lw=1.6, label=cepa)
        fin = fin_uso if p is pf else p["periodo"].max()
        ax.axvspan(h, fin, color="#ebeae6", alpha=0.7, lw=0)
        ax.text(h, ax.get_ylim()[1] * 0.95, "  holdout (50 %)", color=TINTA2, va="top", fontsize=9)
        if p is pf:
            ax.axvspan(fin_uso + pd.DateOffset(days=15), p["periodo"].max(), color="#f6dcdc", alpha=0.6, lw=0)
            ax.text(fin_uso + pd.DateOffset(days=25), ax.get_ylim()[1] * 0.95,
                    "sin uso registrado\n(solo escenario de sensibilidad)", color=TINTA2, va="top", fontsize=8.5)
        ax.set_title(titulo, loc="left"); ax.set_ylabel("Animales usados / mes")
        ax.legend(ncol=5, loc="upper left", bbox_to_anchor=(0, -0.08), fontsize=9)
    _guardar(fig, "d02_series_demanda.png")


def _banda(ax, g, titulo, color):
    g = g.sort_values("periodo")
    ax.fill_between(g["periodo"], g["q10"], g["q90"], color=color, alpha=0.2, lw=0, label="Intervalo 80 % (q10-q90)")
    ax.plot(g["periodo"], g["q50"], color=color, lw=2, label="Mediana pronosticada (q50)")
    ax.plot(g["periodo"], g["y"], color=TINTA, lw=1.6, marker="o", ms=3.5, label="Demanda real")
    ax.set_title(titulo, loc="left", fontsize=10.5); ax.set_ylabel("Animales / mes")
    ax.tick_params(axis="x", rotation=30)


def fig_intervalos(res):
    _estilo()
    mb, mf = _mejor_bcm(res), _mejor_fcq(res)
    pb = res["pred_bcm"]; pf = res["pred_fcq"].query("escenario == 'FCQ_ventana_uso'")
    fig, ax = plt.subplots(2, 2, figsize=(13, 7))
    for k, cepa in enumerate(["Balb/c", "C57BL/6"]):
        _banda(ax[0, k], pb[(pb.modelo == mb) & (pb.cepa == cepa)], f"BCM holdout - {cepa} - {NOMBRE[mb]}", COLOR[mb])
    for k, cepa in enumerate(["Albinos Suizos (SW)", "Balb-c (BA)"]):
        g = pf[(pf.modelo == mf) & (pf.estrategia == "fine_tuning") & (pf.cepa == cepa)]
        _banda(ax[1, k], g, f"FCQ holdout - {cepa} - {NOMBRE[mf]} fine-tuning", COLOR[mf])
    ax[0, 0].legend(loc="upper left", fontsize=8.5)
    _guardar(fig, "d03_intervalos_pronostico.png")


def fig_comparacion_fcq(res, esc="FCQ_ventana_uso"):
    _estilo()
    m = res["met_fcq"].query("escenario == @esc")
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.6))
    x = np.arange(len(MODELOS)); w = 0.26
    for ax, met, tit in [(axes[0], "holdout_MAE", "MAE en holdout FCQ (animales/mes)"),
                         (axes[1], "holdout_pinball", "Perdida pinball en holdout FCQ")]:
        for j, est in enumerate(["solo_preentrenado", "desde_cero", "fine_tuning"]):
            v = [m[(m.modelo == mm) & (m.estrategia == est)][met].mean() for mm in MODELOS]
            b = ax.bar(x + (j - 1) * w, v, width=w - 0.03, color=COLOR_EST[est], label=est.replace("_", " "))
            ax.bar_label(b, fmt="%.1f", fontsize=7, padding=1)
        nv = m[m.modelo == "naive_cuantil"][met].iloc[0]
        ax.axhline(nv, color=GRIS, ls="--", lw=1.2)
        ax.text(len(MODELOS) - 0.5, nv, " Naive", color=TINTA2, fontsize=8.5, va="bottom", ha="right")
        ax.set_yscale("log"); ax.set_xticks(x, [NOMBRE[mm] for mm in MODELOS])
        ax.set_title(tit + " - escala log, menor es mejor", loc="left", fontsize=10.5)
    axes[0].legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.1))
    _guardar(fig, "d04_comparacion_holdout_FCQ.png")


def fig_ablacion(res, esc="FCQ_ventana_uso"):
    _estilo()
    f = res["folds_fcq"].query("escenario == @esc and modelo != 'naive_cuantil'")
    piv = f.groupby(["modelo", "estrategia"])["cv_pinball"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(10, 4.4))
    x = np.arange(len(MODELOS)); w = 0.26
    for j, est in enumerate(["solo_preentrenado", "desde_cero", "fine_tuning"]):
        s = piv[piv.estrategia == est].set_index("modelo").reindex(MODELOS)
        ax.bar(x + (j - 1) * w, s["mean"], yerr=s["std"], width=w - 0.03, color=COLOR_EST[est],
               label=est.replace("_", " "), error_kw=dict(ecolor=TINTA2, lw=1, capsize=3))
    ax.set_xticks(x, [NOMBRE[mm] for mm in MODELOS]); ax.set_ylabel("Pinball (media +- d.e., 3 folds)")
    ax.set_title("Walk-Forward 3-Fold en FCQ: aporte del preentrenamiento", loc="left", fontsize=11)
    ax.legend(ncol=3, loc="upper left", bbox_to_anchor=(0, -0.1))
    _guardar(fig, "d05_ablacion_walkforward_FCQ.png")


def fig_calibracion(res):
    _estilo()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8))
    pb = res["pred_bcm"]; pf = res["pred_fcq"].query("escenario == 'FCQ_ventana_uso' and estrategia in ['fine_tuning', 'linea_base']")
    for ax, p, tit in [(axes[0], pb, "BCM holdout"), (axes[1], pf, "FCQ holdout (fine-tuning)")]:
        for mm in MODELOS + ["naive_cuantil"]:
            g = p[p.modelo == mm]
            if g.empty:
                continue
            obs = [np.mean(g["y"] <= g[c]) for c in COLS_Q]
            ax.plot(Q, obs, marker="o", ms=4, lw=1.8 if mm != "naive_cuantil" else 1.2,
                    ls="-" if mm != "naive_cuantil" else "--", color=COLOR[mm], label=NOMBRE[mm])
        ax.plot([0, 1], [0, 1], color="#cfcfcf", ls=":", lw=1)
        ax.set_xlabel("Cuantil nominal"); ax.set_ylabel("Frecuencia observada (y <= cuantil)")
        ax.set_title(f"Calibracion - {tit}", loc="left", fontsize=11)
    axes[0].legend(fontsize=8.5, loc="upper left")
    _guardar(fig, "d06_calibracion_cuantiles.png")


def fig_roc_bcm(res):
    from sklearn.metrics import roc_curve
    from .metricas import prob_menor_que
    _estilo()
    p = res["pred_bcm"].dropna(subset=["y_alerta"])
    fig, ax = plt.subplots(figsize=(5.8, 5.3))
    for mm in MODELOS + ["naive_cuantil"]:
        g = p[p.modelo == mm]
        s = prob_menor_que(g[COLS_Q].to_numpy(), g["plan_en_curso"].to_numpy(float))
        fpr, tpr, _ = roc_curve(g["y_alerta"], s)
        a = res["met_bcm"].query("modelo == @mm")["holdout_AUC_alerta"].iloc[0]
        ax.plot(fpr, tpr, color=COLOR[mm], lw=2 if mm != "naive_cuantil" else 1.4,
                ls="-" if mm != "naive_cuantil" else "--", label=f"{NOMBRE[mm]} (AUC {a:.2f})")
    ax.plot([0, 1], [0, 1], color="#cfcfcf", ls=":", lw=1)
    n1, n0 = int((p.query("modelo == 'lstm'")["y_alerta"] == 1).sum()), int((p.query("modelo == 'lstm'")["y_alerta"] == 0).sum())
    ax.set_xlabel("Tasa de falsos positivos"); ax.set_ylabel("Tasa de verdaderos positivos")
    ax.set_title(f"ROC alerta de sobreproduccion\n(holdout BCM; {n1} pos / {n0} neg)", loc="left", fontsize=11)
    ax.legend(loc="lower right", fontsize=8.5)
    _guardar(fig, "d07_roc_alerta_BCM.png")


def fig_importancia(res):
    _estilo()
    pre = res["preentrenados"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for ax, mm in zip(axes, ["catboost", "lightgbm", "xgboost"]):
        mod = pre[mm].modelos[0.5]
        cols = list(pre[mm]._X(res["datos"]["dfb"].head(2)).columns)
        imp = mod.get_feature_importance() if mm == "catboost" else mod.feature_importances_
        s = pd.Series(imp, index=cols); s = (s / s.sum()).sort_values().tail(12)
        ax.barh(s.index, s.values, color=COLOR[mm], height=0.6)
        ax.set_title(f"{NOMBRE[mm]} (q50, preentrenado BCM)", loc="left", fontsize=11); ax.set_xlabel("Importancia relativa")
    _guardar(fig, "d08_importancia_variables.png")


def fig_shap(res):
    try:
        import shap
    except ImportError:
        return
    m = res["preentrenados"]["lightgbm"]
    X = m._X(res["datos"]["dff"])
    sv = shap.TreeExplainer(m.modelos[0.5]).shap_values(X)
    _estilo()
    plt.figure(figsize=(8, 5.5))
    shap.summary_plot(sv, X, show=False, max_display=12, plot_size=None)
    plt.title("SHAP - LightGBM q50 preentrenado, aplicado a FCQ", loc="left", fontsize=11)
    _guardar(plt.gcf(), "d09_shap_lightgbm_FCQ.png")


# ---------------------------------------------------------------------------
def _criterios(df):
    df["R2>0.70"] = [cumple("R2", v) for v in df["R2"]]
    df["MAPE<20%"] = [cumple("MAPE", v) for v in df["MAPE %"]]
    df["AUC>0.75"] = [cumple("AUC", v) for v in df["AUC alerta"]]
    df["dR2<0.15"] = [cumple("dR2", v) for v in df["Delta R2"]]
    return df


def tablas(res):
    mb = res["met_bcm"]
    tb = _criterios(pd.DataFrame({
        "Modelo": mb["modelo"].map(NOMBRE), "Pinball WF-CV": mb["cv_pinball"], "MAE WF-CV": mb["cv_MAE"],
        "R2": mb["holdout_R2"], "RMSE": mb["holdout_RMSE"], "MAE": mb["holdout_MAE"], "MAPE %": mb["holdout_MAPE"],
        "WAPE %": mb["holdout_WAPE"], "Pinball": mb["holdout_pinball"], "Cobertura 80 %": mb["holdout_cobertura_80"],
        "AUC alerta": mb["holdout_AUC_alerta"], "n alerta=1": mb["holdout_n_alerta_1"],
        "n alerta=0": mb["holdout_n_alerta_0"], "Delta R2": mb["dR2"]}))
    tb.round(3).to_csv(DEM_METRICAS / "tabla_preentrenamiento_BCM.csv", index=False)
    mf = res["met_fcq"]
    tf = _criterios(pd.DataFrame({
        "Escenario": mf["escenario"], "Modelo": mf["modelo"].map(NOMBRE), "Estrategia": mf["estrategia"].str.replace("_", " "),
        "Pinball WF-CV": mf["cv_pinball"], "MAE WF-CV": mf["cv_MAE"],
        "R2": mf["holdout_R2"], "RMSE": mf["holdout_RMSE"], "MAE": mf["holdout_MAE"], "MAPE %": mf["holdout_MAPE"],
        "WAPE %": mf["holdout_WAPE"], "Pinball": mf["holdout_pinball"], "Cobertura 80 %": mf["holdout_cobertura_80"],
        "AUC alerta": mf["holdout_AUC_alerta"], "n alerta=1": mf["holdout_n_alerta_1"],
        "n alerta=0": mf["holdout_n_alerta_0"], "Delta R2": mf["dR2"],
        "Folds con fallback": mf["folds_con_fallback"]}))
    tf.round(3).to_csv(DEM_METRICAS / "tabla_comparativa_FCQ.csv", index=False)
    return tb, tf


def generar_todo(res):
    for f in (fig_validacion_proxy, fig_series, fig_intervalos, fig_comparacion_fcq, fig_ablacion,
              fig_calibracion, fig_roc_bcm, fig_importancia, fig_shap):
        try:
            f(res)
        except Exception as ex:
            print(f"[reportes] {f.__name__} fallo: {type(ex).__name__}: {ex}")
    return tablas(res)
