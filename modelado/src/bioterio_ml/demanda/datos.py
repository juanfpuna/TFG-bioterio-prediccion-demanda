"""
Datos del Hito 2 - enfoque demanda.

1. Paneles mensuales (cepa x mes) de BCM y FCQ: se reutilizan los del Hito 2
   (`datasets.construir_panel_*`). La columna `uso` es la DEMANDA OBSERVADA: animales
   que salieron de la colonia con destino util (protocolos + reproduccion).
2. Validacion del proxy de demanda en BCM: BCM tiene la tabla de pedidos, FCQ no. Antes de
   usar "uso" como sustituto de "demanda" se verifica en BCM que lo entregado sigue a lo
   pedido (literatura de *unconstraining*: la demanda real solo es observable a traves de
   lo atendido, y el sesgo aparece cuando hubo faltantes; Weatherford & Polt, 2002;
   Guo et al., 2012).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .. import config as C
from ..datasets import (_grupo_cepa_bcm, cargar_fcq_digitalizado, construir_panel_bcm,
                        construir_panel_fcq, limpiar_fcq, uso_descarte_por_fila)
from .config_demanda import DEM_PROCESSED


def produccion_fcq_por_filas() -> pd.DataFrame:
    """Produccion mensual de FCQ con la misma contabilidad del EDA FCQ v4 (seccion 8):
    produccion = cantidad_inicial de cada fila valida (= uso + descarte de esa fila),
    fechada por nacimiento (o registro si falta). Es la unica medida de produccion que
    queda en las MISMAS unidades que el uso y el descarte de FCQ; los nacimientos
    consolidados (una fila por codigo) subestiman la produccion porque la limpieza dejo
    190 de 509 camadas, mientras que el uso se cuenta sobre todas las filas validas."""
    crudo, titulos = cargar_fcq_digitalizado(C.FCQ_RAW_DIR / "FCQ_Digitalizado.xlsx")
    fcq, _ = limpiar_fcq(crudo, titulos)
    filas = uso_descarte_por_fila(fcq)
    u = filas[filas["uso_calc"].notna()].copy()
    u["f"] = u["fecha_nacimiento_parsed"].fillna(u["fecha_registro_parsed"])
    u = u.dropna(subset=["f", "cepa_norm"])
    u["periodo"] = u["f"].dt.to_period("M").dt.to_timestamp()
    return u.groupby(["cepa_norm", "periodo"])["cantidad_inicial"].sum().rename("produccion") \
            .rename_axis(["cepa", "periodo"]).reset_index()


def cargar_paneles(guardar: bool = True):
    """Paneles del Hito 2 + columna `produccion` (lo que entra al simulador).
    BCM: produccion = nacimientos (eventos nasc). FCQ: produccion por filas (ver arriba)."""
    pb = construir_panel_bcm()
    pf = construir_panel_fcq(guardar_intermedios=False)
    pb["produccion"] = pb["nacimientos"]
    pf = pf.merge(produccion_fcq_por_filas(), on=["cepa", "periodo"], how="left")
    pf["produccion"] = pf["produccion"].fillna(0.0)
    if guardar:
        pb.to_csv(DEM_PROCESSED / "bcm_panel_mensual.csv", index=False)
        pf.to_csv(DEM_PROCESSED / "fcq_panel_mensual.csv", index=False)
    return pb, pf


def validar_proxy_demanda_bcm(panel_bcm: pd.DataFrame | None = None, guardar: bool = True) -> dict:
    """Compara pedidos (demanda real) con entregas (lo atendido) en BCM."""
    ped = pd.read_csv(C.BCM_LIMPIEZA_DIR / "pedidos_model_clean.csv",
                      parse_dates=["data_solic", "data_inicio", "data_forn"])
    est = pd.read_csv(C.BCM_LIMPIEZA_DIR / "est_clean.csv", low_memory=False,
                      parse_dates=["date_hoje", "date_nasc"])
    est = est[~est["ling"].isin(C.BCM_LINHAGENS_EXCLUIDAS)]
    ped["cepa"] = ped["ling"].map(_grupo_cepa_bcm)
    est["cepa"] = est["ling"].map(_grupo_cepa_bcm)
    ped = ped[~ped["cepa"].isin(C.BCM_GRUPOS_EXCLUIDOS)]
    est = est[~est["cepa"].isin(C.BCM_GRUPOS_EXCLUIDOS)]

    ped["periodo"] = ped["data_solic"].dt.to_period("M").dt.to_timestamp()
    est["periodo"] = est["date_hoje"].dt.to_period("M").dt.to_timestamp()
    m_ped = ped.groupby(["cepa", "periodo"])["num_ani"].sum().rename("pedidos")
    m_forn = est[est["util"] == "forn"].groupby(["cepa", "periodo"])["num_ani"].sum().rename("entregados")
    mensual = pd.concat([m_ped, m_forn], axis=1).fillna(0).reset_index()
    ultimo = est["date_hoje"].max().to_period("M").to_timestamp()
    mensual = mensual[mensual["periodo"] < ultimo]

    anticip = (ped["data_inicio"] - ped["data_solic"]).dt.days
    anticip = anticip[(anticip >= -30) & (anticip <= 365)]          # descarta fechas mal cargadas
    entrega = (ped["data_forn"] - ped["data_solic"]).dt.days.dropna()
    edades = {}
    for u in ("forn", "acas", "desc"):
        d = (est.loc[est["util"] == u, "date_hoje"] - est.loc[est["util"] == u, "date_nasc"]).dt.days
        d = d[(d >= 0) & (d < 1000)]
        edades[u] = np.percentile(d, [10, 25, 50, 75, 90]).round(0).tolist()

    res = {
        "pedidos_n": int(len(ped)),
        "animales_pedidos": float(ped["num_ani"].sum()),
        "pct_animales_pedidos_entregados": float(ped.loc[ped["data_forn"].notna(), "num_ani"].sum() / ped["num_ani"].sum() * 100),
        "corr_mensual_pedidos_entregados": float(mensual["pedidos"].corr(mensual["entregados"])),
        "anticipacion_pedido_dias_mediana": float(anticip.median()),
        "anticipacion_pedido_dias_p75": float(anticip.quantile(0.75)),
        "pct_pedidos_anticipacion_>=42d": float((anticip >= 42).mean() * 100),
        "dias_pedido_a_entrega_mediana": float(entrega.median()),
        "edad_dias_entrega_p10_25_50_75_90": edades["forn"],
        "edad_dias_apareamiento_p10_25_50_75_90": edades["acas"],
        "edad_dias_descarte_p10_25_50_75_90": edades["desc"],
    }
    if guardar:
        mensual.to_csv(DEM_PROCESSED / "bcm_pedidos_vs_entregas_mensual.csv", index=False)
        pd.Series(res).to_json(DEM_PROCESSED / "bcm_validacion_proxy_demanda.json", indent=2)
    return res, mensual
