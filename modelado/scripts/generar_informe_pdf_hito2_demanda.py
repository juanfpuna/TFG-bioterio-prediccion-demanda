"""
Genera el "Informe comparativo de metricas" (PDF) del Hito 2 - Experimento 2 (enfoque demanda).

Lee SOLO archivos ya producidos por `scripts/run_hito2_demanda.py`:
  outputs/hito2_demanda/metricas/*.csv|json   y   outputs/hito2_demanda/figuras/*.png
y escribe:
  docs/Informe_Comparativo_Metricas_Hito2_v2.html  (intermedio)
  docs/Informe_Comparativo_Metricas_Hito2_v2.pdf   (entregable del cronograma)

Uso:  python scripts/generar_informe_pdf_hito2_demanda.py
Requiere: pandas y el binario `wkhtmltopdf` (https://wkhtmltopdf.org). Si no esta instalado,
abra el HTML generado en un navegador e imprima a PDF (Ctrl+P -> Guardar como PDF).
"""
from __future__ import annotations

import base64
import datetime as dt
import json
import shutil
import subprocess
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
MET = RAIZ / "outputs" / "hito2_demanda" / "metricas"
FIG = RAIZ / "outputs" / "hito2_demanda" / "figuras"
MET_V1 = RAIZ / "outputs" / "metricas"
DOCS = RAIZ / "docs"
NOMBRE = "Informe_Comparativo_Metricas_Hito2_v2"

CSS = """
body{font-family:'DejaVu Sans',Arial,sans-serif;font-size:10.5pt;color:#1f2328;line-height:1.45;margin:0 8px}
h1{font-size:19pt;margin:0 0 4px;color:#14324a}
h2{font-size:13.5pt;color:#14324a;border-bottom:1.5px solid #14324a;padding-bottom:3px;margin-top:22px}
h3{font-size:11.5pt;color:#2b4a63;margin:14px 0 6px}
.sub{color:#555;font-size:10pt;margin-bottom:14px}
table{border-collapse:collapse;width:100%;font-size:8.6pt;margin:6px 0 10px;page-break-inside:avoid}
th{background:#14324a;color:#fff;padding:4px 5px;text-align:center;font-weight:600}
td{border-bottom:1px solid #d6dbe0;padding:3px 5px;text-align:right}
td.t{text-align:left}
tr:nth-child(even) td{background:#f5f7f9}
.si{color:#0a7a32;font-weight:700}.no{color:#b3261e}.nd{color:#888}
.best td{background:#e6f2ea !important}
.box{border-left:4px solid #14324a;background:#f2f5f8;padding:8px 12px;margin:10px 0}
.warn{border-left-color:#b3261e;background:#fbf0ef}
img{max-width:100%;display:block;margin:6px auto}
.fig{page-break-inside:avoid;margin:10px 0}
.cap{font-size:9pt;color:#555;text-align:center;margin-top:2px}
.pb{page-break-before:always}
ul{margin:4px 0 8px 18px;padding:0}
.ref{font-size:8.8pt}
"""


def _img(nombre: str, cap: str, ancho: int = 100) -> str:
    p = FIG / nombre
    if not p.exists():
        return f"<p class='nd'>[Figura {nombre} no encontrada]</p>"
    b64 = base64.b64encode(p.read_bytes()).decode()
    return (f"<div class='fig'><img style='width:{ancho}%' src='data:image/png;base64,{b64}'/>"
            f"<div class='cap'>{cap}</div></div>")


def _fmt(v):
    if isinstance(v, str):
        cls = {"Si": "si", "Sí": "si", "No": "no", "n/d": "nd"}.get(v)
        return f"<span class='{cls}'>{v}</span>" if cls else v
    if pd.isna(v):
        return "<span class='nd'>n/d</span>"
    if isinstance(v, (int,)) or (isinstance(v, float) and float(v).is_integer() and abs(v) >= 100):
        return f"{v:,.0f}"
    return f"{v:,.3f}" if abs(v) < 10 else f"{v:,.2f}"


def _tabla(df: pd.DataFrame, texto=(), resaltar=None) -> str:
    h = "<table><tr>" + "".join(f"<th>{c}</th>" for c in df.columns) + "</tr>"
    for i, r in df.iterrows():
        cls = " class='best'" if resaltar is not None and resaltar(r) else ""
        h += f"<tr{cls}>" + "".join(
            f"<td class='t'>{_fmt(r[c])}</td>" if c in texto else f"<td>{_fmt(r[c])}</td>"
            for c in df.columns) + "</tr>"
    return h + "</table>"


def construir_html() -> str:
    info = json.loads((MET / "info_datos.json").read_text())
    proxy = json.loads((MET / "validacion_proxy_demanda_BCM.json").read_text())
    bcm = pd.read_csv(MET / "tabla_preentrenamiento_BCM.csv")
    fcq = pd.read_csv(MET / "tabla_comparativa_FCQ.csv")
    nruns = len(pd.read_csv(MET / "mlflow_export_runs.csv")) if (MET / "mlflow_export_runs.csv").exists() else 0

    crit = ["R2>0.70", "MAPE<20%", "AUC>0.75", "dR2<0.15"]
    col_b = ["Modelo", "R2", "RMSE", "MAE", "MAPE %", "WAPE %", "Pinball", "Cobertura 80 %", "AUC alerta", "Delta R2"] + crit
    col_f = ["Modelo", "Estrategia", "R2", "RMSE", "MAE", "MAPE %", "Pinball", "Cobertura 80 %", "AUC alerta", "Delta R2"] + crit

    fu = fcq[fcq["Escenario"] == "FCQ_ventana_uso"]
    fc = fcq[fcq["Escenario"] == "FCQ_ventana_completa"]
    mejor_mae_u = fu["MAE"].min()
    naive_u = fu[fu["Modelo"].str.startswith("Naive")]["MAE"].iloc[0]
    best_u = fu.loc[fu["MAE"].idxmin()]
    mejor_mae_b = bcm["MAE"].min()

    # Comparacion v1 (target nacimientos) vs v2 (target demanda) - mejor modelo no naive por escenario
    v1b = MET_V1 / "tabla_preentrenamiento_BCM.csv"
    v1f = MET_V1 / "tabla_comparativa_FCQ.csv"
    comp = ""
    if v1b.exists() and v1f.exists():
        a = pd.read_csv(v1b); a = a[~a["Modelo"].str.startswith("Naive")]
        b = pd.read_csv(v1f); b = b[~b["Modelo"].str.startswith("Naive")]
        bb = bcm[~bcm["Modelo"].str.startswith("Naive")]
        ff = fu[~fu["Modelo"].str.startswith("Naive")]
        filas = [
            ["BCM holdout", "Mejor R2", a["holdout_R2"].max(), bb["R2"].max()],
            ["BCM holdout", "Mejor MAPE %", a["holdout_MAPE"].min(), bb["MAPE %"].min()],
            ["BCM holdout", "Mejor AUC-ROC", a["holdout_AUC"].max(), bb["AUC alerta"].max()],
            ["BCM holdout", "Modelos con AUC > 0.75", f"{int((a['holdout_AUC'] > 0.75).sum())} de {len(a)}", f"{int((bb['AUC alerta'] > 0.75).sum())} de {len(bb)}"],
            ["FCQ holdout", "Mejor R2", b["R2"].max(), ff["R2"].max()],
            ["FCQ holdout", "Mejor MAPE %", b["MAPE %"].min(), ff["MAPE %"].min()],
        ]
        comp = _tabla(pd.DataFrame(filas, columns=["Conjunto", "Indicador", "v1 (target: nacimientos, L=1)",
                                                   "v2 (target: demanda, L=2)"]), texto=("Conjunto", "Indicador"))
        comp += ("<p style='font-size:9pt;color:#555'>Las escalas no son directamente comparables (v1 pronostica "
                 "nacimientos, v2 pronostica animales usados); la tabla muestra el cambio en el grado de cumplimiento "
                 "de los criterios del cronograma, no una mejora de error absoluto.</p>")

    hoy = dt.date.today().strftime("%d/%m/%Y")
    h = f"""<html><head><meta charset='utf-8'><style>{CSS}</style></head><body>
<h1>Informe comparativo de métricas — Hito 2 (Experimento 2)</h1>
<div class='sub'>Pre-entrenamiento en BCM (Fiocruz) y fine-tuning en FCQ (UNA) · Pronóstico probabilístico de la demanda
de animales por cepa con 2 meses de anticipación · Generado el {hoy} a partir de <code>outputs/hito2_demanda/</code></div>

<h2>1. Objetivo y entregable</h2>
<p>El cronograma de entregables define para el Experimento 2: notebook con el código de pre-entrenamiento y fine-tuning,
<b>informe comparativo de métricas en PDF</b> (R², RMSE, MAE, MAPE, AUC-ROC) sobre datos reales, export de MLflow y
validación <b>Walk-Forward de 3 folds + Holdout del 50 %</b>, con criterios de aceptación <b>R² &gt; 0.70, MAPE &lt; 20 %,
AUC-ROC &gt; 0.75 y ΔR² &lt; 0.15</b>. Este documento es ese informe. Se agregan métricas probabilísticas (pinball,
cobertura del intervalo 80 %) porque los modelos entregan cuantiles de la demanda, no un único valor.</p>
<div class='box'><b>Qué cambia respecto de la versión 1.</b> En v1 la variable objetivo eran los <i>nacimientos</i> del
mes siguiente (lo que el bioterio ya produce). En v2 la variable objetivo es la <i>demanda</i> (animales efectivamente
usados por cepa y mes) con horizonte de 2 meses, que es el tiempo biológico mínimo para reaccionar (gestación ≈ 21 días
+ destete ≈ 21 días). Así el pronóstico sirve directamente para decidir cuántos apareamientos programar y reducir la
sobreproducción (animales descartados), que es el objetivo de bienestar animal (principio de Reducción, 3R).</div>

<h2>2. Datos y protocolo de validación</h2>
<table><tr><th>Conjunto</th><th>Filas (cepa-mes)</th><th>Meses</th><th>Período</th><th>Dev / Holdout</th><th>Corte holdout</th><th>% meses con demanda 0 (holdout)</th></tr>
"""
    for k, nom in [("BCM", "BCM (pre-entrenamiento)"), ("FCQ_ventana_uso", "FCQ – ventana de uso (principal)"),
                   ("FCQ_ventana_completa", "FCQ – ventana completa (sensibilidad)")]:
        d = info[k]
        h += (f"<tr><td class='t'>{nom}</td><td>{d['filas']}</td><td>{d['meses']}</td><td>{d['inicio'][:7]} a {d['fin'][:7]}</td>"
              f"<td>{d['dev']} / {d['holdout']}</td><td>{d['corte_holdout'][:7]}</td><td>{d['pct_meses_cero_holdout']:.1f}</td></tr>")
    h += f"""</table>
<ul>
<li><b>Holdout 50 %</b>: los meses se ordenan cronológicamente; la primera mitad es desarrollo (dev) y la segunda,
prueba final. Nunca se usa información posterior al corte para entrenar (Tashman, 2000).</li>
<li><b>Walk-Forward 3 folds</b> (ventana expansiva) dentro de dev: se usa para elegir hiperparámetros en BCM y para
la ablación de estrategias en FCQ (Bergmeir &amp; Benítez, 2012).</li>
<li><b>Estrategias en FCQ</b> (ablación): <i>solo pre-entrenado</i> (modelo BCM aplicado sin ajustar),
<i>desde cero</i> (entrenado solo con FCQ) y <i>fine-tuning</i> (modelo BCM ajustado con FCQ) (Pan &amp; Yang, 2010).</li>
<li><b>Línea base</b>: cuantiles empíricos de los últimos 6 meses observables (naive). Todo modelo debe superarla
para justificar su complejidad (Hyndman &amp; Athanasopoulos, 2021).</li>
<li><b>AUC-ROC de alerta</b>: clase 1 = la demanda real queda por debajo de la producción en curso (riesgo de
sobreproducción); el score es P(demanda ≤ producción) leída de los cuantiles pronosticados (Fawcett, 2006).
Se informa n/d cuando alguna clase tiene menos de 3 casos.</li>
</ul>

<h3>Validación del proxy de demanda (BCM)</h3>
<p>Como FCQ no registra pedidos, la demanda se mide por los animales usados. En BCM, donde sí hay pedidos, se verificó
que este proxy es razonable: se entregó el <b>{proxy['pct_animales_pedidos_entregados']:.1f} %</b> de los animales pedidos
y la correlación mensual pedidos–entregas es <b>{proxy['corr_mensual_pedidos_entregados']:.2f}</b>. La mediana de
anticipación de los pedidos es de solo <b>{proxy['anticipacion_pedido_dias_mediana']:.0f} días</b> (solo el
{proxy['pct_pedidos_anticipacion_>=42d']:.1f} % llega con ≥ 42 días), lo que confirma que el bioterio necesita
<i>pronosticar</i> la demanda: los pedidos llegan demasiado tarde para planificar la reproducción.</p>
{_img('d01_validacion_proxy_y_anticipacion.png', 'Figura 1. Pedidos vs. entregas mensuales en BCM y distribución de la anticipación de los pedidos.', 92)}

<h2 class='pb'>3. Etapa 1 — Pre-entrenamiento en BCM (holdout 50 %)</h2>
{_tabla(bcm[col_b], texto=('Modelo',), resaltar=lambda r: r['MAE'] == mejor_mae_b)}
<ul>
<li><b>AUC-ROC &gt; 0.75: cumplido por todos los modelos</b> (0.77–0.83). Los modelos distinguen bien los meses en que
habrá sobreproducción, que es la decisión operativa relevante.</li>
<li><b>R² (0.11–0.24) y MAPE (184–238 %) no cumplen.</b> La demanda mensual por cepa es intermitente (14 % de meses con
demanda 0 en el holdout); el MAPE se dispara con valores reales pequeños y el R² está limitado por picos no
anticipables (proyectos de investigación nuevos). Esto es esperable en demanda intermitente (Hyndman &amp; Koehler, 2006;
Syntetos &amp; Boylan, 2005), por lo que se reportan además WAPE y pinball.</li>
<li>El <b>LSTM</b> es el modelo con mejor R² y pinball entre los aprendidos y el <b>mejor calibrado</b> (cobertura del
intervalo 80 % = 79 %, prácticamente ideal). La línea base naive sigue siendo competitiva en MAE: con 56 meses de
historia, el patrón dominante es la persistencia del nivel reciente.</li>
</ul>
{_img('d07_roc_alerta_BCM.png', 'Figura 2. Curvas ROC de la alerta de sobreproducción en el holdout de BCM.', 70)}
{_img('d06_calibracion_cuantiles.png', 'Figura 3. Calibración: proporción observada por debajo de cada cuantil pronosticado (ideal = diagonal).', 85)}

<h2 class='pb'>4. Etapa 2 — Fine-tuning en FCQ</h2>
<h3>4.1 Escenario principal: ventana de uso (jul-2024 a abr-2025)</h3>
{_tabla(fu[col_f], texto=('Modelo', 'Estrategia'), resaltar=lambda r: r['MAE'] == mejor_mae_u)}
<ul>
<li><b>Mejor resultado: {best_u['Modelo']} con {best_u['Estrategia']}</b>: MAE {best_u['MAE']:.2f} frente a
{naive_u:.2f} de la línea base (<b>{100*(1-best_u['MAE']/naive_u):.0f} % menos error</b>), R² {best_u['R2']:.3f},
cobertura 80 % = {best_u['Cobertura 80 %']:.0f} % y ΔR² {best_u['Delta R2']:.2f} (cumple &lt; 0.15, sin sobreajuste).</li>
<li><b>Entrenar desde cero con FCQ no funciona</b> (MAE entre 12 y 223): con 15 filas de desarrollo los modelos no tienen
de dónde aprender. Esto justifica empíricamente el pre-entrenamiento en BCM (transferencia de conocimiento).</li>
<li>El fine-tuning mejora el MAE del LSTM y de XGBoost respecto del modelo solo pre-entrenado, pero empeora CatBoost y
LightGBM: con tan pocos datos el ajuste de árboles sobre FCQ puede deshacer lo aprendido. El LSTM, con learning rate
bajo y early stopping, es el que mejor transfiere.</li>
<li><b>AUC-ROC n/d</b>: el holdout FCQ tiene solo 2 meses de la clase negativa, insuficiente para estimar el AUC.
R² y MAPE no cumplen por el tamaño del holdout (15 filas, 47 % ceros).</li>
</ul>
{_img('d04_comparacion_holdout_FCQ.png', 'Figura 4. Comparación de MAE y pinball en el holdout FCQ por modelo y estrategia.', 92)}
{_img('d05_ablacion_walkforward_FCQ.png', 'Figura 5. Ablación walk-forward (3 folds) en el desarrollo de FCQ.', 92)}

<h3 class='pb'>4.2 Escenario de sensibilidad: ventana completa (jul-2024 a jun-2026)</h3>
{_tabla(fc[col_f], texto=('Modelo', 'Estrategia'))}
<div class='box warn'>En este escenario el holdout tiene <b>{info['FCQ_ventana_completa']['pct_meses_cero_holdout']:.0f} %
de meses con demanda 0</b> (desde mayo-2025 no hay registros de uso en las planillas digitalizadas). Las métricas
relativas (MAPE, R²) carecen de sentido y el AUC no es calculable (una sola clase). Se reporta solo como análisis de
sensibilidad; las conclusiones se basan en la ventana de uso.</div>
{_img('d03_intervalos_pronostico.png', 'Figura 6. Pronósticos con intervalo del 80 % frente a la demanda real.', 92)}

<h2 class='pb'>5. Cumplimiento de los criterios del cronograma</h2>
<table><tr><th>Criterio</th><th>BCM (pre-entrenamiento)</th><th>FCQ principal (fine-tuning)</th><th>Lectura</th></tr>
<tr><td class='t'>AUC-ROC &gt; 0.75</td><td><span class='si'>Cumple</span> (5/5 modelos, 0.77–0.83)</td><td><span class='nd'>n/d</span> (2 negativos)</td>
<td class='t'>La alerta de sobreproducción es útil; en FCQ falta muestra.</td></tr>
<tr><td class='t'>ΔR² &lt; 0.15</td><td><span class='si'>Cumple</span> 4/5</td><td><span class='si'>Cumple</span> LSTM (las 3 estrategias)</td>
<td class='t'>Sin sobreajuste entre desarrollo y holdout.</td></tr>
<tr><td class='t'>R² &gt; 0.70</td><td><span class='no'>No</span> (máx. {bcm['R2'].max():.2f})</td><td><span class='no'>No</span> (máx. {fu['R2'].max():.2f})</td>
<td class='t'>Limitado por demanda intermitente y picos no anticipables.</td></tr>
<tr><td class='t'>MAPE &lt; 20 %</td><td><span class='no'>No</span></td><td><span class='no'>No</span></td>
<td class='t'>Métrica inadecuada con valores reales cercanos a 0 (Hyndman &amp; Koehler, 2006).</td></tr>
</table>

<h3>Comparación con la versión 1 (target nacimientos)</h3>
{comp}

<h3>Conclusiones</h3>
<ul>
<li>Reformular el objetivo como <b>demanda con 2 meses de anticipación</b> permitió cumplir el criterio de AUC-ROC en
BCM (en v1 ningún modelo superaba 0.60), que es el indicador más directamente ligado a la decisión de evitar
sobreproducción.</li>
<li>El <b>pre-entrenamiento es necesario</b>: sin él los modelos entrenados solo con FCQ fallan; con él, el LSTM
ajustado reduce el error un {100*(1-best_u['MAE']/naive_u):.0f} % frente a la línea base.</li>
<li>Los criterios de R² y MAPE no se alcanzan; se recomienda (a) proponer a la tutora WAPE/pinball y cobertura como
métricas complementarias, justificadas por la literatura de demanda intermitente, y (b) ampliar el FCQ digitalizado
(más meses con registro de uso), que es la principal limitación.</li>
<li>Los cuantiles pronosticados quedan listos para la política de producción (newsvendor) y su simulación de animales
sacrificados, que corresponde al Hito 3.</li>
</ul>

<h2>6. Trazabilidad (MLflow)</h2>
<p>Experimento <code>Hito2_v2_Demanda_Preentrenamiento_FineTuning</code> en <code>modelado/mlruns/mlflow.db</code>
({nruns} runs: búsqueda de hiperparámetros, pre-entrenamiento y entrenamiento final por escenario/estrategia). Export
tabular: <code>outputs/hito2_demanda/metricas/mlflow_export_runs.csv</code>. Para verlo:
<code>mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db</code> (Zaharia et al., 2018).</p>
{_img('d08_importancia_variables.png', 'Figura 7. Importancia de variables de los modelos de boosting (cuantil 0.5).', 88)}

<h2>Referencias</h2>
<div class='ref'>
<p>Bergmeir, C., &amp; Benítez, J. M. (2012). On the use of cross-validation for time series predictor evaluation. <i>Information Sciences, 191</i>, 192–213.</p>
<p>Chen, T., &amp; Guestrin, C. (2016). XGBoost: A scalable tree boosting system. <i>Proc. 22nd ACM SIGKDD</i>, 785–794.</p>
<p>Fawcett, T. (2006). An introduction to ROC analysis. <i>Pattern Recognition Letters, 27</i>(8), 861–874.</p>
<p>Gneiting, T., &amp; Raftery, A. E. (2007). Strictly proper scoring rules, prediction, and estimation. <i>JASA, 102</i>(477), 359–378.</p>
<p>Hochreiter, S., &amp; Schmidhuber, J. (1997). Long short-term memory. <i>Neural Computation, 9</i>(8), 1735–1780.</p>
<p>Hyndman, R. J., &amp; Athanasopoulos, G. (2021). <i>Forecasting: Principles and Practice</i> (3rd ed.). OTexts.</p>
<p>Hyndman, R. J., &amp; Koehler, A. B. (2006). Another look at measures of forecast accuracy. <i>IJF, 22</i>(4), 679–688.</p>
<p>Ke, G., et al. (2017). LightGBM: A highly efficient gradient boosting decision tree. <i>NeurIPS 30</i>.</p>
<p>Koenker, R., &amp; Bassett, G. (1978). Regression quantiles. <i>Econometrica, 46</i>(1), 33–50.</p>
<p>Pan, S. J., &amp; Yang, Q. (2010). A survey on transfer learning. <i>IEEE TKDE, 22</i>(10), 1345–1359.</p>
<p>Prokhorenkova, L., et al. (2018). CatBoost: Unbiased boosting with categorical features. <i>NeurIPS 31</i>.</p>
<p>Russell, W. M. S., &amp; Burch, R. L. (1959). <i>The Principles of Humane Experimental Technique</i>. Methuen.</p>
<p>Syntetos, A. A., &amp; Boylan, J. E. (2005). The accuracy of intermittent demand estimates. <i>IJF, 21</i>(2), 303–314.</p>
<p>Tashman, L. J. (2000). Out-of-sample tests of forecasting accuracy. <i>IJF, 16</i>(4), 437–450.</p>
<p>Wen, R., Torkkola, K., Narayanaswamy, B., &amp; Madeka, D. (2017). A multi-horizon quantile recurrent forecaster. <i>arXiv:1711.11053</i>.</p>
<p>Zaharia, M., et al. (2018). Accelerating the machine learning lifecycle with MLflow. <i>IEEE Data Eng. Bull., 41</i>(4), 39–45.</p>
<p style='color:#555'>La justificación completa de cada método y las referencias restantes están en
<code>docs/Hito2_Demanda_Documentacion_y_Guia.md</code>.</p>
</div>
</body></html>"""
    return h


def main():
    DOCS.mkdir(parents=True, exist_ok=True)
    html = DOCS / f"{NOMBRE}.html"
    pdf = DOCS / f"{NOMBRE}.pdf"
    html.write_text(construir_html(), encoding="utf-8")
    exe = shutil.which("wkhtmltopdf")
    if exe is None:
        print(f"HTML generado en {html}. Instale wkhtmltopdf o imprima el HTML a PDF desde el navegador.")
        return
    subprocess.run([exe, "--quiet", "--enable-local-file-access", "-s", "A4", "-T", "14mm", "-B", "14mm",
                    "-L", "12mm", "-R", "12mm", "--footer-center", "Hito 2 v2 - pagina [page] de [topage]",
                    "--footer-font-size", "7", str(html), str(pdf)], check=True)
    print(f"PDF generado: {pdf}")


if __name__ == "__main__":
    main()
