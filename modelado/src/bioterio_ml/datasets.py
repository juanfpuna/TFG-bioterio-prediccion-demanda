"""
Construccion de los paneles mensuales (una fila = una cepa en un mes) para BCM y FCQ.

Ambos datasets terminan con EXACTAMENTE el mismo esquema, para que los modelos
preentrenados en BCM se puedan ajustar (fine-tuning) sobre FCQ sin cambiar nada:

    dataset | cepa | especie | tipo_genetico | periodo | nacimientos | n_camadas | uso | descarte

- nacimientos : animales nacidos en el mes (TARGET de regresion).
- n_camadas   : cantidad de camadas/partos del mes.
- uso         : animales que salieron de la colonia con un destino util en el mes
                (entrega a protocolos + destinados a reproduccion + uso experimental).
- descarte    : animales que salieron sin uso (sobreproduccion / descarte evitable).

Las fechas de uso y descarte son las del EVENTO (cuando ocurrio la salida), no la del
nacimiento de los animales: asi, al usarlas como variables con rezago (lag >= 1) solo
se usa informacion que ya era conocida al momento de predecir (sin data leakage).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import config as C

PANEL_COLS = ["dataset", "cepa", "especie", "tipo_genetico", "periodo",
              "nacimientos", "n_camadas", "uso", "descarte"]


# ===========================================================================
# BCM
# ===========================================================================
def _grupo_cepa_bcm(ling: str) -> str:
    s = str(ling)
    for clave, grupo in C.BCM_GRUPOS_CEPA.items():
        if clave == "129":
            if "129" in s and "AG" not in s:
                return grupo
        elif clave in s:
            return grupo
    return "Otras"


def construir_panel_bcm(path_est_clean: Path | None = None) -> pd.DataFrame:
    """Agrega la tabla de eventos limpia de BCM (est_clean.csv, Hito 1) a un panel mensual."""
    path_est_clean = path_est_clean or (C.BCM_LIMPIEZA_DIR / "est_clean.csv")
    est = pd.read_csv(path_est_clean, low_memory=False, parse_dates=["date_hoje"])
    est = est[~est["ling"].isin(C.BCM_LINHAGENS_EXCLUIDAS)].copy()
    est["cepa"] = est["ling"].map(_grupo_cepa_bcm)
    est = est[~est["cepa"].isin(C.BCM_GRUPOS_EXCLUIDOS)]
    est["periodo"] = est["date_hoje"].dt.to_period("M").dt.to_timestamp()

    # El ultimo mes del export (jun-2019) esta incompleto (export del 18/06): se excluye
    ultimo = est["date_hoje"].max()
    if ultimo.day < 28:
        est = est[est["periodo"] < ultimo.to_period("M").to_timestamp()]

    meses = pd.date_range(est["periodo"].min(), est["periodo"].max(), freq=C.PROBLEMA.frecuencia)
    idx = pd.MultiIndex.from_product([sorted(est["cepa"].unique()), meses], names=["cepa", "periodo"])

    def suma(mask):
        return est[mask].groupby(["cepa", "periodo"])["num_ani"].sum().reindex(idx, fill_value=0)

    u = est["util"]
    tipo = est["tipo_descarte"]
    panel = pd.DataFrame({
        "nacimientos": suma(u == "nasc"),
        "n_camadas": est[u == "nasc"].groupby(["cepa", "periodo"]).size().reindex(idx, fill_value=0),
        # uso = entregas a protocolos (forn) + animales destinados a apareamiento (acas)
        #       + descartes registrados como uso experimental
        "uso": suma(u == "forn") + suma(u == "acas") + suma((u == "desc") & tipo.isin(C.BCM_DESCARTE_ES_USO)),
        "descarte": suma((u == "desc") & tipo.isin(C.BCM_DESCARTE_EVITABLE)),
    }).reset_index()
    panel["dataset"] = "BCM"
    return _completar_atributos(panel)


# ===========================================================================
# FCQ  (port fiel de la logica de FCQ_Limpieza_EDA_Consolidacion_v4.ipynb)
# ===========================================================================
FCQ_COLS = ["codigo", "fecha_nacimiento", "fecha_registro", "cepa", "sexo", "motivo",
            "caja", "cantidad_inicial", "cantidad_final", "cantidad_uso",
            "encargado", "origen", "uso", "observacion"]
CEPA_BA, CEPA_SW, CEPA_WI = "Balb-c (BA)", "Albinos Suizos (SW)", "Wistar (WI)"
PREFIJO_CEPA = {"BA": CEPA_BA, "SW": CEPA_SW, "WI": CEPA_WI}
_PATRON_CODIGO = re.compile(r"^(BA|SW|WI)?\s*(\d{3})\s*-\s*(\d{2})$", re.IGNORECASE)
_NOTAS_INVALIDAS = re.compile(r"tachad|ilegible|incierta|sin datos|nota suelta|marca roja|\?", re.IGNORECASE)
_MESES = {"ene": 1, "feb": 2, "mar": 3, "abr": 4, "may": 5, "jun": 6, "jul": 7, "ago": 8,
          "sep": 9, "set": 9, "oct": 10, "nov": 11, "dic": 12}
_ANIO_MIN, _ANIO_MAX = 2020, 2027


def cargar_fcq_digitalizado(path: Path):
    import openpyxl
    wb = openpyxl.load_workbook(path, data_only=True)
    frames, titulos = [], {}
    for hoja in [h for h in wb.sheetnames if h.lower() != "indice"]:
        filas = list(wb[hoja].iter_rows(values_only=True))
        idx_h = next((i for i, f in enumerate(filas)
                      if "codigo" in [str(v).strip().lower() if v is not None else "" for v in f]), None)
        if idx_h is None:
            continue
        titulos[hoja] = " | ".join(str(v).strip() for f in filas[:idx_h] for v in f if v is not None and str(v).strip())
        header = [str(h).strip().lower().replace(" ", "_") if h else f"col_{i}" for i, h in enumerate(filas[idx_h])]
        df = pd.DataFrame(filas[idx_h + 1:], columns=header)
        presentes = [c for c in FCQ_COLS if c in df.columns]
        df = df[presentes].dropna(how="all", subset=presentes)
        df["hoja_origen"] = hoja
        if not df.empty:
            frames.append(df)
    fcq = pd.concat(frames, ignore_index=True)
    for c in FCQ_COLS:
        if c not in fcq.columns:
            fcq[c] = np.nan
    return fcq, titulos


def _evaluar_codigo(valor):
    if pd.isna(valor) or str(valor).strip() == "":
        return None, "Sin codigo"
    texto = str(valor).strip()
    if _NOTAS_INVALIDAS.search(texto):
        return None, "Codigo tachado / ilegible / lectura incierta"
    m = _PATRON_CODIGO.match(re.sub(r"\(.*?\)", "", texto).strip())
    if not m:
        return None, "Codigo con formato invalido"
    pref, num, anio = m.groups()
    return f"{(pref or '').upper()}{num}-{anio}", None


def _normaliza_cepa(valor):
    if pd.isna(valor):
        return np.nan
    t = str(valor).strip().lower()
    if "balb" in t or re.search(r"\bba\b", t):
        return CEPA_BA
    if "suiz" in t or "swiss" in t or re.search(r"\bsw\b", t):
        return CEPA_SW
    if "wist" in t or re.search(r"\bwi\b", t):
        return CEPA_WI
    return np.nan


def _cepa_desde_codigo(codigo):
    return PREFIJO_CEPA.get(str(codigo)[:2].upper(), np.nan) if pd.notna(codigo) else np.nan


def _armar_fecha(d, m, a):
    try:
        a = int(a); a = a if a >= 100 else 2000 + a
        f = pd.Timestamp(year=a, month=int(m), day=int(d))
    except (ValueError, TypeError):
        return pd.NaT
    return f if _ANIO_MIN <= f.year <= _ANIO_MAX else pd.NaT


def parse_fecha(valor):
    if valor is None or (isinstance(valor, float) and np.isnan(valor)):
        return pd.NaT
    if isinstance(valor, pd.Timestamp) or (hasattr(valor, "year") and not isinstance(valor, str)):
        f = pd.Timestamp(valor)
        return f if _ANIO_MIN <= f.year <= _ANIO_MAX else pd.NaT
    if isinstance(valor, (int, float)):
        return pd.Timestamp("1899-12-30") + pd.Timedelta(days=int(valor)) if 40000 < valor < 50000 else pd.NaT
    t = re.sub(r"\s+", " ", str(valor).strip().lower())
    if (m := re.match(r"^(\d{4})-(\d{1,2})-(\d{1,2})", t)):
        return _armar_fecha(m.group(3), m.group(2), m.group(1))
    if (m := re.match(r"^(\d{1,2}) ?(?:-|al|a|y) ?\d{1,2} ?[/.-] ?(\d{1,2}) ?[/.-] ?(\d{2,4})$", t)):
        return _armar_fecha(*m.groups())
    if (m := re.match(r"^(\d{1,2}) ?[/.-] ?(\d{1,2}) ?[/.-] ?(\d{2,4})$", t)):
        return _armar_fecha(*m.groups())
    if (m := re.match(r"^([a-z]{3})[a-z]*\.? ?[-/ ] ?(\d{2,4})$", t)) and m.group(1) in _MESES:
        return _armar_fecha(1, _MESES[m.group(1)], m.group(2))
    return pd.NaT


def limpiar_fcq(fcq: pd.DataFrame, titulos: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Limpieza de FCQ (secciones 2.1-2.6 del notebook v4). Devuelve (fcq_limpio, log_descartes)."""
    log = []

    def descartar(mask, motivo):
        if mask.any():
            log.append(fcq[mask].assign(motivo_descarte=motivo))

    fantasma = fcq["codigo"].isna() & fcq["cantidad_inicial"].isna() & fcq["cantidad_final"].isna()
    descartar(fantasma, "Fila fantasma (vacia)")
    fcq = fcq[~fantasma].copy()

    ev = fcq["codigo"].apply(_evaluar_codigo)
    fcq["codigo_original"], fcq["codigo"], motivo_cod = fcq["codigo"], ev.str[0], ev.str[1]
    for mot in motivo_cod.dropna().unique():
        descartar(motivo_cod == mot, mot)
    fcq = fcq[motivo_cod.isna()].copy()

    # Cepa: normalizar y rellenar con la cepa de la hoja (titulo > moda > prefijo del codigo)
    fcq["cepa_norm"] = fcq["cepa"].apply(_normaliza_cepa)
    cepa_hoja = {}
    for hoja, g in fcq.groupby("hoja_origen"):
        c_tit = _normaliza_cepa(titulos.get(hoja, ""))
        moda = g["cepa_norm"].dropna()
        pref = g["codigo"].apply(_cepa_desde_codigo).dropna()
        cepa_hoja[hoja] = (c_tit if pd.notna(c_tit) else
                           moda.mode().iloc[0] if not moda.empty else
                           pref.mode().iloc[0] if not pref.empty else np.nan)
    fcq["cepa_imputada"] = fcq["cepa_norm"].isna()
    fcq["cepa_norm"] = fcq["cepa_norm"].fillna(fcq["hoja_origen"].map(cepa_hoja))

    fcq["motivo_norm"] = fcq["motivo"].apply(lambda v: np.nan if pd.isna(v) else str(v).strip().title())

    fcq["fecha_nacimiento_parsed"] = fcq["fecha_nacimiento"].apply(parse_fecha)
    fcq["fecha_registro_parsed"] = fcq["fecha_registro"].apply(parse_fecha)
    mal_nac = fcq["fecha_nacimiento"].notna() & fcq["fecha_nacimiento_parsed"].isna()
    mal_reg = fcq["fecha_registro"].notna() & fcq["fecha_registro_parsed"].isna()
    descartar(mal_nac, "Fecha de nacimiento con formato invalido")
    descartar(mal_reg & ~mal_nac, "Fecha de registro con formato invalido")
    fcq = fcq[~(mal_nac | mal_reg)].copy()

    invalido = pd.Series(False, index=fcq.index)
    for col in ["cantidad_inicial", "cantidad_final", "cantidad_uso"]:
        crudo = fcq[col]
        num = pd.to_numeric(crudo, errors="coerce")
        invalido |= (crudo.notna() & (crudo.astype(str).str.strip() != "") & num.isna()) | (num < 0)
        fcq[col] = num
    descartar(invalido, "Cantidad no numerica o negativa")
    fcq = fcq[~invalido].copy()

    log_df = pd.concat(log, ignore_index=True) if log else pd.DataFrame(columns=["motivo_descarte"])
    return fcq, log_df


def consolidar_fcq(fcq: pd.DataFrame) -> pd.DataFrame:
    """Una fila por codigo de camada; cantidad_inicial de la fila mas antigua (seccion 4 del v4)."""
    df = fcq.copy()
    df["_orden"] = df["fecha_registro_parsed"].fillna(df["fecha_nacimiento_parsed"])
    regs = []
    for codigo, g in df.groupby("codigo"):
        primera = g.sort_values("_orden", na_position="last").iloc[0]
        moda = g["cepa_norm"].dropna()
        regs.append({
            "codigo": codigo,
            "cepa_norm": moda.mode().iloc[0] if not moda.empty else np.nan,
            "fecha_nacimiento_parsed": primera["fecha_nacimiento_parsed"],
            "fecha_registro_parsed": primera["fecha_registro_parsed"],
            "cantidad_inicial": primera["cantidad_inicial"],
            "n_filas_origen": len(g),
        })
    return pd.DataFrame(regs)


def uso_descarte_por_fila(fcq: pd.DataFrame) -> pd.DataFrame:
    """Regla de uso/descarte por fila segun columnas cargadas (seccion 8.1 del v4)."""
    claves = ["codigo", "fecha_nacimiento_parsed", "fecha_registro_parsed", "sexo",
              "cantidad_inicial", "cantidad_final", "cantidad_uso"]
    base = fcq.drop_duplicates(subset=claves).copy()

    def regla(f):
        I, F, U = f["cantidad_inicial"], f["cantidad_final"], f["cantidad_uso"]
        if pd.isna(I):
            return pd.Series({"caso": "Sin cantidad_inicial", "uso_calc": np.nan, "descarte_calc": np.nan})
        if pd.isna(F) and pd.isna(U):
            caso, uso = "Solo inicial", 0.0
        elif pd.notna(U) and pd.isna(F):
            caso, uso = "Inicial + uso", U
        elif pd.notna(F) and pd.isna(U):
            caso, uso = "Inicial + final", I - F
        else:
            caso, uso = "Completo", U
        if uso > I or uso < 0:
            return pd.Series({"caso": "Inconsistente (uso > inicial)", "uso_calc": np.nan, "descarte_calc": np.nan})
        return pd.Series({"caso": caso, "uso_calc": float(uso), "descarte_calc": float(I - uso)})

    return pd.concat([base, base.apply(regla, axis=1)], axis=1)


def construir_panel_fcq(path_xlsx: Path | None = None, guardar_intermedios: bool = True) -> pd.DataFrame:
    path_xlsx = path_xlsx or (C.FCQ_RAW_DIR / "FCQ_Digitalizado.xlsx")
    crudo, titulos = cargar_fcq_digitalizado(path_xlsx)
    fcq, log = limpiar_fcq(crudo, titulos)
    cons = consolidar_fcq(fcq)
    filas = uso_descarte_por_fila(fcq)

    # Nacimientos: camadas consolidadas por mes de nacimiento
    cons = cons.dropna(subset=["fecha_nacimiento_parsed", "cepa_norm"]).copy()
    cons["periodo"] = cons["fecha_nacimiento_parsed"].dt.to_period("M").dt.to_timestamp()

    # Uso / descarte: fecha del evento = fecha de registro de la fila (cuando se anoto
    # la salida); si falta, fecha de nacimiento.
    ud = filas[filas["uso_calc"].notna()].copy()
    ud["fecha_evento"] = ud["fecha_registro_parsed"].fillna(ud["fecha_nacimiento_parsed"])
    ud = ud.dropna(subset=["fecha_evento", "cepa_norm"])
    ud["periodo"] = ud["fecha_evento"].dt.to_period("M").dt.to_timestamp()

    ini = min(cons["periodo"].min(), ud["periodo"].min())
    fin = max(cons["periodo"].max(), ud["periodo"].max())
    meses = pd.date_range(ini, fin, freq=C.PROBLEMA.frecuencia)
    idx = pd.MultiIndex.from_product([sorted(cons["cepa_norm"].unique()), meses], names=["cepa", "periodo"])

    panel = pd.DataFrame({
        "nacimientos": cons.groupby(["cepa_norm", "periodo"])["cantidad_inicial"].sum().rename_axis(["cepa", "periodo"]).reindex(idx, fill_value=0),
        "n_camadas": cons.groupby(["cepa_norm", "periodo"]).size().rename_axis(["cepa", "periodo"]).reindex(idx, fill_value=0),
        "uso": ud.groupby(["cepa_norm", "periodo"])["uso_calc"].sum().rename_axis(["cepa", "periodo"]).reindex(idx, fill_value=0),
        "descarte": ud.groupby(["cepa_norm", "periodo"])["descarte_calc"].sum().rename_axis(["cepa", "periodo"]).reindex(idx, fill_value=0),
    }).reset_index()
    panel["dataset"] = "FCQ"

    if guardar_intermedios:
        cons.to_csv(C.PROCESSED_DIR / "fcq_consolidado.csv", index=False)
        filas.to_csv(C.PROCESSED_DIR / "fcq_uso_descarte_filas.csv", index=False)
        log.to_csv(C.PROCESSED_DIR / "fcq_log_descartes.csv", index=False)
    return _completar_atributos(panel)


# ===========================================================================
def _completar_atributos(panel: pd.DataFrame) -> pd.DataFrame:
    attrs = panel["cepa"].map(C.ATRIBUTOS_CEPA)
    if attrs.isna().any():
        faltan = panel.loc[attrs.isna(), "cepa"].unique()
        raise ValueError(f"Cepas sin atributos definidos en config.ATRIBUTOS_CEPA: {faltan}")
    panel["especie"] = attrs.str[0]
    panel["tipo_genetico"] = attrs.str[1]
    for c in ["nacimientos", "n_camadas", "uso", "descarte"]:
        panel[c] = panel[c].astype(float)
    return panel[PANEL_COLS].sort_values(["cepa", "periodo"]).reset_index(drop=True)
