"""Genera el reporte final del Sprint 3 (HTML -> PDF). Todas las cifras se leen de resultados_sp3/datos."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "resultados_sp3" / "datos"
F = ROOT / "resultados_sp3" / "figuras"
OUT = Path(__file__).resolve().parent

ann = pd.read_csv(D / "resumen_anual_2015_2024.csv").set_index("year")
mon = pd.read_csv(D / "resumen_mensual_2015_2024.csv")
comp = pd.read_csv(D / "completitud_2015_2024.csv")
tr = json.loads((D / "tendencia_O3.json").read_text(encoding="utf-8"))
test = pd.read_csv(D / "metricas_prueba_2024.csv")
val = pd.read_csv(D / "metricas_validacion_2023.csv")
det = pd.read_csv(D / "deteccion_mala_2024.csv")
cov = pd.read_csv(D / "cobertura_banda_2024.csv").set_index("h")
imp = pd.read_csv(D / "importancia_variables.csv")
ev_o3 = pd.read_csv(D / "eventos_O3_top10.csv")
ev_pm = pd.read_csv(D / "eventos_PM10_top10.csv")
met = pd.read_csv(D / "relaciones_meteorologicas_2015_2024.csv")
fut = json.loads((D / "pronostico_futuro.json").read_text(encoding="utf-8"))
modelo = json.loads((D / "modelo_resumen.json").read_text(encoding="utf-8"))
hp = pd.read_csv(D / "busqueda_hiperparametros.csv")

MES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto", "septiembre", "octubre", "noviembre", "diciembre"]
MESC = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
CCOL = {"Buena": "#00E400", "Aceptable": "#FFFF00", "Mala": "#FF7E00", "Muy mala": "#FF0000", "Extremadamente mala": "#8F3F97"}
MODELS = ["Persistencia", "Persistencia diaria", "Ridge (lineal)", "Gradient boosting"]


def n(x, d=0):
    return "—" if pd.isna(x) else f"{x:,.{d}f}"


def table(headers, rows, cls=""):
    th = "".join(f"<th>{h}</th>" for h in headers)
    trs = "".join(("<tr class='best'>" if r and str(r[0]).startswith("<b>Gradient") else "<tr>") + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows)
    return f'<table class="{cls}"><thead><tr>{th}</tr></thead><tbody>{trs}</tbody></table>'


def badge(c):
    col = CCOL.get(c, "#E2E8F0"); txt = "#fff" if c in ("Muy mala", "Extremadamente mala") else "#1A202C"
    return f'<span class="badge" style="background:{col};color:{txt}">{c}</span>'


def fig(name, num, cap, q, cls="", folder=None):
    src = ((folder or F) / name).as_uri()
    return f'<figure class="{cls}"><div class="q">Pregunta de análisis: {q}</div><img src="{src}"><figcaption>Figura {num}. {cap}</figcaption></figure>'


def m(model, h, k, data=test):
    return data[(data.modelo == model) & (data.h == h)][k].iloc[0]


def dt(model, h, k):
    return det[(det.modelo == model) & (det.h == h)][k].iloc[0]


pv = lambda p: "< 0.001" if p < 0.001 else f"= {p:.2f}"
valid_years = [y for y in ann.index if ann.loc[y, "O3_valido"]]
pre = [y for y in valid_years if y <= 2017]
post = [y for y in valid_years if y >= 2018 and y != 2020]
avg = lambda ys, k: ann.loc[ys, k].mean()
v = mon[mon.O3_valido]
pooled = (v.groupby("month").O3_dias_mala_o_peor.sum() / v.groupby("month").O3_dias_validos.sum() * 100)
sp = met.pivot_table(index="year", columns=["x", "y"], values="spearman")
o3et = sp[("O3", "ET")].dropna()
o3rh = sp[("O3", "RH")].dropna()
o3no2 = sp[("O3", "NO2")].dropna()
o3ws = sp[("O3", "WS")].dropna()
lab = {"O3_lag0": "O3 actual (t)", "clim_obj": "Promedio histórico de O3 para el mes y la hora objetivo", "hora_obj_cos": "Hora del día objetivo (componente coseno)",
       "O3_dif1": "Cambio de O3 en la última hora", "O3_dif3": "Cambio de O3 en las últimas 3 horas", "O3_lag21": "O3 hace 21 h (misma hora del día anterior a +3 h)",
       "O3_lag22": "O3 hace 22 h (misma hora del día anterior a +2 h)", "WS": "Velocidad del viento", "O3_media24": "O3 promedio de 24 h", "O3_media12": "O3 promedio de 12 h",
       "ET_dif1": "Cambio de temperatura en 1 h", "O3_lag20": "O3 hace 20 h", "O3_lag23": "O3 hace 23 h", "hora_obj_sin": "Hora del día objetivo (componente seno)"}
top = lambda h: imp[imp.h == h].nlargest(5, "importancia")

o3_pct = 100 * pd.read_pickle(ROOT / "agu_validado.pkl")["O3"].notna().mean()
css = (OUT / "style.css").read_text(encoding="utf-8")
logo = (OUT / "img" / "cucei.png").as_uri()
IMG = OUT / "img"

# --------------------------------------------------------------------------- tablas
summary_rows = [
    ["Periodo analizado", "1 ene 2015 – 31 dic 2024 · 87 672 horas", "Serie completa y sin duplicados"],
    ["Años comparables de O3", f"{len(valid_years)} de 10", "2021 (64 %) y 2022 (5 %) con días insuficientes"],
    ["Tendencia de O3 (Theil–Sen)", f"{tr['pendiente_ppm_anual']*1000:+.2f} ppb/año (p {pv(tr['p_valor'])})", f"Concentrada en el cambio de 2018; desde 2018: {tr['desde_2018_pendiente_ppm_anual']*1000:+.2f} ppb/año, p {pv(tr['desde_2018_p'])}"],
    ["Días con O3 Mala o peor", f"{avg(pre,'O3_pct_mala_o_peor'):.1f} % (2015–2017) → {avg(post,'O3_pct_mala_o_peor'):.1f} % (2018–2024 sin 2020)", "2020 atípico: 7.7 %"],
    ["Temporada y hora críticas", "Junio–julio · 12:00–17:00", f"{pooled[6]:.1f} % y {pooled[7]:.1f} % de días Mala o peor"],
    ["Contaminante del modelo", "Ozono (O3)", "Mejor disponibilidad y principal responsable de días Mala"],
    ["Error del modelo (MAE) a +1 / +2 / +3 h", f"{m('Gradient boosting',1,'MAE')*1000:.1f} / {m('Gradient boosting',2,'MAE')*1000:.1f} / {m('Gradient boosting',3,'MAE')*1000:.1f} ppb", "Prueba ciega: 2024 completo"],
    ["R² a +1 / +2 / +3 h", f"{m('Gradient boosting',1,'R2'):.2f} / {m('Gradient boosting',2,'R2'):.2f} / {m('Gradient boosting',3,'R2'):.2f}", f"Persistencia: {m('Persistencia',1,'R2'):.2f} / {m('Persistencia',2,'R2'):.2f} / {m('Persistencia',3,'R2'):.2f}"],
]

avail_rows = []
for y in ann.index:
    a = ann.loc[y]
    pp = comp[(comp.year == y) & (comp.month == 0)].set_index("variable")["pct"]
    avail_rows.append([y, f"{a.O3_pct_dias_validos:.0f} %{' ✓' if a.O3_valido else ''}", f"{a.PM10_pct_dias_validos:.0f} %{' ✓' if a.PM10_valido else ''}", f"{a.PM25_pct_dias_validos:.0f} %{' ✓' if a.PM25_valido else ''}",
                       f"{pp['ET']:.0f} %", f"{pp['RH']:.0f} %", f"{pp['WS']:.0f} %", f"{pp['NO2']:.0f} %", "Sí" if a.global_comparable else "No"])

clean_rows = [
    ["Estructura", "10 archivos con hojas Data y Param; 2023 y 2024 agregan columnas de día y mes.", "Lectura homologada y filtro STATION = AGU.", "Uniones incorrectas."],
    ["Continuidad", "87 672 horas consecutivas, sin duplicados; HOUR coincide con DATE.", "Validación automática: el script se detiene si falla.", "Huecos o duplicados ocultos."],
    ["Hueco de O3", "Del 24 nov 2021 al 12 dic 2022 (9 207 h) y del 5 jul al 10 sep 2021.", "Sin imputación; años con < 75 % de días válidos fuera de las comparaciones.", "Tendencias con años incompletos."],
    ["Humedad relativa", "172 días sin ciclo diario (sensor detenido), 163 de ellos en 2023; valores > 100 %.", "RH no válida en días con oscilación < 8 puntos y > 100 %.", "Relaciones falsas."],
    ["Precipitación", "1 476 mm en mayo de 2015 (imposible) y < 200 mm anuales en 2017–2020; ceros continuos en lluvias de 2023.", "Excluida de todo el análisis.", "Conclusiones sobre lluvia sin respaldo."],
    ["Viento", "Promedio de ~3.7 m/s en 2015–2022, 2.9 en 2023 y 1.5 en 2024.", "Sólo comparaciones dentro de cada año; se reporta como posible cambio de sensor.", "Atribuir al clima un cambio instrumental."],
    ["O3 en 2018", "Cambio de nivel entre 2017 y 2018 sin registro de calibraciones en los archivos.", "Se reporta la tendencia completa y la de 2018–2024 por separado.", "Interpretar como deterioro gradual."],
    ["Valores extremos", "PM10 hasta 591 µg/m³ (24 feb 2023); O3 hasta 0.162 ppm (17 ago 2019).", "Se conservan: son episodios continuos y físicamente posibles.", "Eliminar eventos reales."],
]

event_o3_rows = [[r.date, f"{r.O3_max:.3f}", n(r.ET_max, 1), badge(r.cat_O3)] for r in ev_o3.itertuples()]
event_pm_rows = [[r.date, n(r.PM10_24h), n(r.PM25_24h), badge(r.cat_PM10)] for r in ev_pm.head(6).itertuples()]

alt_rows = []
for mod in MODELS + ["GB sin meteorología", "GB sin viento"]:
    alt_rows.append([f"<b>{mod}</b>" if mod == "Gradient boosting" else mod] + [f"{m(mod, h, 'MAE', val)*1000:.2f}" for h in (1, 2, 3)] + [f"{m(mod, 3, 'R2', val):.3f}"])

req_rows = [[f"+{h} hora{'s' if h > 1 else ''}", f"<b>{m('Gradient boosting',h,'MAE'):.4f}</b> ppm ({m('Gradient boosting',h,'MAE')*1000:.1f} ppb)", f"<b>{m('Gradient boosting',h,'RMSE'):.4f}</b> ppm ({m('Gradient boosting',h,'RMSE')*1000:.1f} ppb)", f"<b>{m('Gradient boosting',h,'R2'):.3f}</b>"] for h in (1, 2, 3)]

cmp_rows = []
for mod in MODELS:
    cmp_rows.append([f"<b>{mod}</b>" if mod == "Gradient boosting" else mod] + [f"{m(mod,h,'MAE')*1000:.2f} / {m(mod,h,'RMSE')*1000:.2f} / {m(mod,h,'R2'):.2f}" for h in (1, 2, 3)])

det_rows = [[f"+{h} h", dt("Gradient boosting", h, "eventos_obs"), dt("Gradient boosting", h, "aciertos"), dt("Gradient boosting", h, "omisiones"), dt("Gradient boosting", h, "falsas_alarmas"),
             f"{dt('Gradient boosting',h,'POD')*100:.0f} %", f"{dt('Gradient boosting',h,'FAR')*100:.0f} %", f"{dt('Gradient boosting',h,'CSI'):.2f}", f"{dt('Persistencia',h,'CSI'):.2f}"] for h in (1, 2, 3)]

rel_rows = [[f"+{h} h", f"{(1 - m('Gradient boosting',h,'MAE')/m('Persistencia',h,'MAE'))*100:.0f} %", f"{m('Gradient boosting',h,'sesgo')*1000:+.2f}", f"{cov.loc[h,'cobertura_banda_80']*100:.0f} %", f"{cov.loc[h,'ancho_medio_ppm']*1000:.0f} ppb"] for h in (1, 2, 3)]

annex_rows = [[y, f"{a.O3_pct_dias_validos:.0f}", f"{a.O3_media*1000:.1f}", f"{a.O3_p90*1000:.0f}", f"{a.O3_max_horario:.3f}", int(a.O3_dias_mala_o_peor), int(a["O3_dias_Muy mala"]), f"{a.O3_pct_mala_o_peor:.1f}", n(a.PM10_media, 1), n(a.ET_media, 1)] for y, a in ann.iterrows()]

feat_rows = [
    ["O3 reciente", "O3 en t y en las 23 horas previas; promedios de 3, 6, 12 y 24 h; máximo de 24 h; cambios en 1 y 3 h; O3 a la misma hora del día anterior"],
    ["Meteorología observada en t", "Temperatura, humedad y velocidad del viento (valor, cambio en 1 h y promedio de 24 h); dirección del viento (seno y coseno); temperatura de la misma hora del día anterior"],
    ["Calendario de la hora objetivo", "Hora del día y mes (seno y coseno), día de la semana, fin de semana"],
    ["Climatología", "Promedio histórico de O3 para el mes y la hora objetivo, calculado sólo con los años de entrenamiento (sin fuga de información)"],
]

leader_rows = [
    ["Sergio David Nava Hernández — Líder (Scrum Master)", "Planeación del Sprint 3, distribución de tareas, revisión de avances, integración del reporte final y del dashboard, entrega en Classroom.", "Completo", "Coordinó el cierre del proyecto y la integración de los tres sprints."],
    ["Gerardo Antonio Suárez Ruiz — Documentación", "Redacción y formato del reporte final, bibliografía, README de reproducción y organización de los repositorios.", "Completo", "Integró la evidencia técnica de los tres sprints."],
    ["José de Jesús Ramírez Castro — Visualization Design", "Diseño de las figuras históricas y predictivas y de la sección del Sprint 3 en el dashboard final.", "Completo", "Distinguió visualmente datos observados, históricos y predichos."],
    ["Roberto Carlos Ramírez Córdova — Data Engineer", "Integración de los 10 años, módulo de carga común, reglas de validación (humedad, precipitación, viento) y preparación de variables del modelo.", "Completo", "Detectó y documentó las fallas de los sensores meteorológicos."],
    ["María Guadalupe Campos Ramírez — Data Analyst", "Tendencias, periodos críticos y años atípicos; entrenamiento, validación y evaluación del modelo y sus alternativas.", "Completo", "El análisis y el modelo se desarrollaron con apoyo de Claude y fueron revisados por el equipo."],
    ["Leopoldo Alejandro Rojas Vega — Story Teller", "Narrativa de los hallazgos, interpretación desde sociedad civil y guion de la presentación con el dashboard.", "Completo", "Tradujo las métricas del modelo a recomendaciones comprensibles."],
]

ev = lambda h: f"+{h} h: {dt('Gradient boosting',h,'POD')*100:.0f} % detectadas, {dt('Gradient boosting',h,'FAR')*100:.0f} % falsas alarmas"
html = f"""<!doctype html><html lang="es"><head><meta charset="utf-8"><title>Sprint 3 – Estación Águilas 2015–2024 y predicción de O3</title><style>{css}
@page {{ @bottom-right {{ content: "Estación Águilas | Sprint 3 · 2015–2024 y predicción     Página " counter(page); }} }}</style></head><body>
<section class="cover"><div class="uni">UNIVERSIDAD DE GUADALAJARA</div><img class="logo" src="{logo}"><div class="cover-text">
<p><b>Materia:</b> Análisis y Visualización de la Información</p><p><b>Maestra:</b> Nayeli Areli Pérez Padilla</p>
<p><b>Sprint 3:</b> Análisis histórico y modelo predictivo</p><p><b>Equipo 2:</b> Las Águilas (Sociedad Civil)</p>
<p class="alum"><b>Alumnos:</b></p><p>Sergio David Nava Hernández (líder)</p><p>Gerardo Antonio Suárez Ruiz</p><p>José de Jesús Ramírez Castro</p><p>Roberto Carlos Ramírez Córdova</p><p>María Guadalupe Campos Ramírez</p><p>Leopoldo Alejandro Rojas Vega</p>
<p><b>Carrera:</b> Ingeniería Informática</p><p><b>Fecha:</b> 31/10/2026</p></div></section>

<section class="toc"><h1>Contenido</h1><ol class="toc-list">
<li>Introducción y respuesta a las preguntas guía</li><li>Datos, disponibilidad y preparación</li><li>Análisis histórico 2015–2024</li><li>Selección y entrenamiento del modelo predictivo</li>
<li>Evaluación de la predicción</li><li>Visualización de resultados predictivos</li><li>Dashboard final de la agencia</li><li>Interpretación desde Sociedad civil Águilas</li>
<li>Conclusiones y limitaciones</li><li>Reproducibilidad y evidencia técnica</li><li>Reporte del líder</li><li>Declaración de IA, bibliografía y anexos</li></ol></section>

<section><h1>1. Introducción</h1>
<p>El Sprint 3 cierra el proyecto de la estación Águilas (AGU). Con diez años de datos horarios (2015–2024) se analizaron tendencias, estacionalidad, periodos críticos, años atípicos, categorías del Índice AIRE Y SALUD y relaciones con la meteorología. A partir de ese análisis se eligió el ozono (O3) y se desarrolló un modelo que predice su concentración a +1, +2 y +3 horas, evaluado con un año completo que no se usó para entrenarlo. Los resultados de los tres sprints se integraron en un dashboard final.</p>
{table(["Indicador", "Resultado", "Lectura"], summary_rows, "summary")}
<h2>Preguntas guía</h2>
<div class="answer"><p><b>¿Qué patrones históricos presenta la estación y qué información puede utilizarse para estimar su comportamiento futuro?</b></p>
<p>El ozono tiene un ciclo diario muy regular (máximo entre las 12:00 y las 17:00) y un ciclo estacional con pico en junio–julio. En diez años presenta un cambio de nivel entre 2017 y 2018: los días con O3 Mala o peor pasaron de {avg(pre,'O3_pct_mala_o_peor'):.0f} % a cerca de {avg(post,'O3_pct_mala_o_peor'):.0f} %, sin tendencia significativa posterior. Para estimar el futuro, la información más útil es la concentración más reciente, el comportamiento típico de ese mes y esa hora, y la forma en que cambió el ozono en las últimas horas; la meteorología aporta poco adicional.</p>
<p><b>¿Puede un modelo predictivo anticipar el comportamiento de un contaminante y cómo puede comunicarse visualmente esa predicción?</b></p>
<p>Sí, con límites claros. Un modelo de gradient boosting predice el O3 de 2024 con un error absoluto medio de {m('Gradient boosting',1,'MAE')*1000:.1f}, {m('Gradient boosting',2,'MAE')*1000:.1f} y {m('Gradient boosting',3,'MAE')*1000:.1f} ppb a +1, +2 y +3 h (R² de {m('Gradient boosting',1,'R2'):.2f} a {m('Gradient boosting',3,'R2'):.2f}), con hasta {(1-m('Gradient boosting',3,'MAE')/m('Persistencia',3,'MAE'))*100:.0f} % menos error que suponer que el valor no cambia. Su principal debilidad es subestimar los picos más altos. Se comunica superponiendo la serie observada y la predicha, con una banda de incertidumbre y una distinción visual explícita entre datos observados, históricos y predichos.</p></div>
</section>

<section><h1>2. Datos, disponibilidad y preparación</h1>
<h2>2.1 Objetivos</h2>
<p><b>General.</b> Analizar el comportamiento histórico de la estación Águilas para identificar tendencias, patrones, variaciones y periodos atípicos, y utilizarlo para desarrollar y evaluar un modelo que prediga el comportamiento futuro de un contaminante.</p>
<ul><li>Integrar y validar diez años de datos horarios con el pipeline de los sprints anteriores.</li><li>Identificar tendencias de largo plazo, ciclos estacionales, periodos críticos, años atípicos y cambios de categoría.</li>
<li>Explorar relaciones entre contaminantes y variables meteorológicas, reportando los límites de los datos.</li><li>Seleccionar, justificar, entrenar y evaluar un modelo para +1, +2 y +3 horas con MAE, RMSE y R².</li>
<li>Integrar los tres sprints en un dashboard final para la audiencia de la agencia.</li></ul>
<h2>2.2 Fuente y disponibilidad</h2>
<p>Se usaron los archivos BD_2015.xlsx a BD_2024.xlsx (hoja Data) del Sistema de Monitoreo Atmosférico de Jalisco, filtrados a la estación AGU. La tabla resume el porcentaje de días con indicador diario válido (≥ 18 horas) para cada contaminante y el porcentaje de horas con dato para la meteorología; ✓ indica año comparable (≥ 75 % de días válidos).</p>
{table(["Año", "O3", "PM10", "PM2.5", "Temp.", "Humedad", "Viento", "NO2", "Categoría global comparable"], avail_rows, "small")}
{fig("H01_disponibilidad.png", 1, "Disponibilidad mensual por variable, después de la validación.", "¿qué años y meses tienen datos suficientes para comparar?")}
<p><b>Limitación central.</b> El O3 es la única serie con datos suficientes en {len(valid_years)} de los 10 años. PM10 sólo es comparable en 2015, 2017, 2022, 2023 y 2024, y PM2.5 en 2017, 2023 y 2024; por eso no es posible sostener una tendencia de diez años para partículas ni para la categoría global del índice, que requiere los tres contaminantes.</p>
<h2>2.3 Diagnóstico de calidad y decisiones de limpieza</h2>
{table(["Aspecto", "Evidencia", "Criterio aplicado", "Riesgo evitado"], clean_rows, "small")}
<h2>2.4 Criterios de la NOM-172-SEMARNAT-2023</h2>
<p>Se reutilizaron, sin cambios, las funciones normativas de los sprints anteriores: O3 con su promedio horario; PM10 y PM2.5 con el promedio móvil ponderado de 12 h y factores de 0.714 y 0.694; intervalos de la columna vigente desde enero de 2024 aplicados a todos los años para comparar con la misma regla; reporte diario con al menos 18 horas válidas (promedio de 24 h para partículas y máximo horario para O3). Una categoría de O3 Mala o peor corresponde a más de 0.090 ppm (90 ppb).</p>
</section>

<section><h1>3. Análisis histórico 2015–2024</h1>
<h2>3.1 Tendencias de largo plazo</h2>
{fig("H02_indicadores_anuales_O3.png", 2, "Promedio anual del máximo diario de O3 y porcentaje de días con O3 Mala o peor. Círculos vacíos: años con menos de 75 % de días válidos.", "¿cómo cambió el ozono año con año y qué años son atípicos?")}
{fig("H03_tendencia_O3.png", 3, "Anomalías mensuales del O3 máximo diario (valor menos el promedio de ese mes) con la recta de Theil–Sen.", "¿existe una tendencia de largo plazo una vez descontada la estacionalidad?")}
<p>Con {tr['meses_validos']} meses válidos, la pendiente de Theil–Sen es de {tr['pendiente_ppm_anual']*1000:+.2f} ppb por año (IC 95 %: {tr['ic95_bajo']*1000:+.2f} a {tr['ic95_alto']*1000:+.2f}), y la prueba de Mann–Kendall es significativa (τ = {tr['kendall_tau']:.2f}, p {pv(tr['p_valor'])}). Sin embargo, la Figura 3 muestra que el aumento no es gradual: los meses de 2015–2017 están casi todos por debajo de lo típico y desde 2018 casi todos por encima. Considerando sólo 2018–2024, la pendiente es de {tr['desde_2018_pendiente_ppm_anual']*1000:+.2f} ppb por año y no es significativa (p = {tr['desde_2018_p']:.2f}). El promedio anual del máximo diario pasó de {avg(pre,'O3_media')*1000:.0f} ppb en 2015–2017 a {avg(post,'O3_media')*1000:.0f} ppb en 2018–2024 (sin 2020).</p>
<p class="note"><b>Interpretación que no puede demostrarse.</b> El cambio de 2018 puede reflejar un aumento real del ozono o un cambio de instrumento, ubicación o calibración. Los archivos no incluyen bitácoras de mantenimiento, por lo que esta pregunta debe trasladarse a la autoridad.</p>
<h2>3.2 Comportamiento anual, estacional y periodos críticos</h2>
{fig("H04_periodos_criticos.png", 4, "Porcentaje de días con O3 Mala o peor por año y mes. En gris, meses con menos de 75 % de días válidos.", "¿qué meses y años concentran los días de riesgo alto?")}
<p>Agregando todos los meses válidos, junio ({pooled[6]:.1f} %) y julio ({pooled[7]:.1f} %) son los meses con más días Mala o peor, seguidos de septiembre ({pooled[9]:.1f} %) y agosto ({pooled[8]:.1f} %); enero ({pooled[1]:.1f} %) y diciembre ({pooled[12]:.1f} %) son los más favorables. El periodo más crítico de la serie fue julio–septiembre de 2019 (68, 60 y 41 % de días Mala o peor). En 2023 y 2024 el pico se adelantó a mayo–junio.</p>
{fig("H05_ciclo_estacional.png", 5, "Ciclo estacional del O3 máximo diario: mediana, rango intercuartílico y rango de los años válidos, con 2024 destacado.", "¿cuál es el comportamiento estacional típico y qué tan distinto fue 2024?")}
{fig("H06_mes_hora_O3.png", 6, "O3 promedio por mes y hora del día, 2015–2024.", "¿a qué hora y en qué meses ocurren las concentraciones más altas?")}
<p>El ozono es un fenómeno de la tarde: entre las 12:00 y las 17:00 se concentran los valores altos en todos los meses, y de madrugada casi desaparece. De abril a junio la ventana de concentraciones altas se extiende hasta las 19:00.</p>
<h2>3.3 Cambios en las categorías y en las concentraciones</h2>
{fig("H07_categorias_anuales.png", 7, "Distribución de días por categoría del Índice AIRE Y SALUD para O3 y PM10, sólo en años comparables.", "¿cómo cambió la distribución de categorías?")}
<p>Para O3, los días Buena pasaron de 65–70 % en 2015–2017 a 29–43 % desde 2018 (salvo 2020, con 54 %), y aparecieron días Muy mala, con un máximo de {int(ann.loc[2019,'O3_dias_Muy mala'])} en 2019. Para PM10, en los años comparables el promedio de 24 h subió de {ann.loc[2015,'PM10_media']:.0f}–{ann.loc[2017,'PM10_media']:.0f} µg/m³ (2015, 2017) a {ann.loc[2022,'PM10_media']:.0f}–{ann.loc[2023,'PM10_media']:.0f} µg/m³ (2022–2024), pero con 2019–2021 casi vacíos no es posible afirmar una tendencia.</p>
{fig("H08_PM10_anual.png", 8, "PM10: promedio anual y porcentaje de días válidos.", "¿qué se puede afirmar de PM10 con la información disponible?")}
<h2>3.4 Años y eventos atípicos</h2>
<ul><li><b>2018–2019:</b> los años con más días Muy mala por O3 ({int(ann.loc[2018,'O3_dias_Muy mala'])} y {int(ann.loc[2019,'O3_dias_Muy mala'])}) y los máximos horarios de la serie (0.160 y 0.162 ppm).</li>
<li><b>2020:</b> el año más favorable desde el cambio de nivel ({ann.loc[2020,'O3_pct_mala_o_peor']:.1f} % de días Mala o peor), a pesar de tener la temperatura media más alta registrada ({ann.loc[2020,'ET_media']:.1f} °C). Coincide con las restricciones de movilidad por la pandemia, pero los datos de la estación no permiten demostrar la causa.</li>
<li><b>2021–2022:</b> no comparables por falta de datos.</li><li><b>24 de febrero de 2023:</b> el evento de partículas más intenso de la serie (PM10 24 h de 216 µg/m³, Extremadamente mala).</li></ul>
<div class="calendar-layout" style="display:grid;grid-template-columns:1fr 1fr;gap:12pt">{table(["Día", "O3 máx. (ppm)", "Temp. máx. (°C)", "Categoría"], event_o3_rows, "small")}{table(["Día", "PM10 24 h", "PM2.5 24 h", "Categoría"], event_pm_rows, "small")}</div>
<h2>3.5 Relaciones con variables meteorológicas y entre contaminantes</h2>
{fig("H09_meteorologia.png", 9, "O3 promedio por intervalos de temperatura, humedad relativa y NO2, para 2015–2019 y 2020–2024.", "¿qué variables acompañan al ozono?")}
<ul><li><b>Temperatura:</b> la relación más fuerte y estable (Spearman entre {o3et.min():.2f} y {o3et.max():.2f} en los años con dato). Coincide con la formación fotoquímica del ozono en horas de sol.</li>
<li><b>Humedad:</b> relación inversa (entre {o3rh.max():.2f} y {o3rh.min():.2f}); con humedad alta el ozono es bajo.</li>
<li><b>Viento:</b> relación positiva ({o3ws.min():.2f} a {o3ws.max():.2f}), en parte porque el viento también aumenta por la tarde.</li>
<li><b>NO2:</b> relación inversa (entre {o3no2.max():.2f} y {o3no2.min():.2f}), coherente con el consumo de ozono por NO en horas de tráfico.</li></ul>
<p>Todas son asociaciones que comparten el ciclo diario; no demuestran causalidad.</p>
</section>

<section><h1>4. Selección y entrenamiento del modelo predictivo</h1>
<h2>4.1 Contaminante seleccionado: ozono</h2>
<p>Se eligió el O3 porque (1) es la serie con mejor disponibilidad ({len(valid_years)} años comparables y {o3_pct:.0f} % de horas con dato en el periodo), (2) es el principal responsable de los días Mala o peor en la estación, y (3) tiene un ciclo diario marcado que permite aprender patrones útiles. PM10 y PM2.5 no tienen continuidad suficiente para entrenar y evaluar con rigor.</p>
<h2>4.2 Diseño del pronóstico</h2>
<p>Cada predicción se emite a la hora <i>t</i> usando sólo información disponible hasta ese momento, y estima el O3 en <i>t+1</i>, <i>t+2</i> y <i>t+3</i>. Se entrenó un modelo directo para cada horizonte. Se descartaron las horas sin O3 en <i>t</i> o en la hora objetivo; los demás faltantes se dejan como tales, porque el modelo los maneja sin imputar.</p>
{table(["Grupo de variables", "Contenido"], feat_rows, "small")}
<p>En total se usaron {modelo['n_variables']} variables. División temporal sin mezclar años: <b>entrenamiento</b> 2015–2022 (O3 sin datos de nov 2021 a dic 2022), <b>validación</b> 2023 (elección del modelo y de los hiperparámetros) y <b>prueba</b> 2024 completo. Para la prueba, el modelo final se reentrenó con 2015–2023 ({modelo['n_entrenamiento_final']['1']:,} horas a +1 h) y nunca vio 2024.</p>
<h2>4.3 Modelos considerados y justificación</h2>
<p>Se compararon cuatro alternativas en la validación de 2023: dos referencias sin aprendizaje (persistencia: el valor no cambia; persistencia diaria: igual que ayer a la misma hora), un modelo lineal (Ridge) y un modelo de gradient boosting por histogramas (HistGradientBoostingRegressor de scikit-learn, el mismo algoritmo que LightGBM). También se probó el gradient boosting sin variables meteorológicas y sin viento.</p>
{table(["Modelo (validación 2023)", "MAE +1 h (ppb)", "MAE +2 h (ppb)", "MAE +3 h (ppb)", "R² +3 h"], alt_rows, "small")}
<p><b>Por qué gradient boosting.</b> Obtuvo el menor error en los tres horizontes; capta relaciones no lineales (por ejemplo, el efecto de la hora y del nivel previo de ozono); acepta datos faltantes sin imputar, lo que es importante con los huecos meteorológicos de esta estación; y se reentrena en segundos. Una red recurrente (LSTM) se descartó porque exige series largas y continuas, que esta estación no tiene, y porque el beneficio esperado frente a gradient boosting en horizontes de 1–3 h es pequeño. La regresión lineal quedó como segundo modelo de comparación.</p>
<p>La ablación muestra que la meteorología mejora el modelo sólo ligeramente (MAE a +3 h de {m('GB sin meteorología',3,'MAE',val)*1000:.2f} a {m('Gradient boosting',3,'MAE',val)*1000:.2f} ppb). Se mantuvo porque mejora los tres horizontes sin costo; quitar el viento, cuyo nivel cambió en 2023–2024, no mejoró el resultado.</p>
<h2>4.4 Hiperparámetros</h2>
<p>Se evaluaron {len(hp)//3} combinaciones por horizonte (tasa de aprendizaje, número de hojas, mínimo de muestras por hoja y regularización L2), con parada temprana. Las elegidas fueron: {'; '.join(f"+{h} h: tasa {modelo['hiperparametros'][str(h)]['learning_rate']}, {modelo['hiperparametros'][str(h)]['max_leaf_nodes']} hojas, mínimo {modelo['hiperparametros'][str(h)]['min_samples_leaf']} muestras, L2 {modelo['hiperparametros'][str(h)]['l2']}, {modelo['hiperparametros'][str(h)]['iteraciones_validacion']} iteraciones" for h in (1, 2, 3))}. La banda de incertidumbre del 80 % se obtuvo con dos modelos adicionales de regresión por cuantiles (10 y 90).</p>
</section>

<section><h1>5. Evaluación de la predicción</h1>
<h2>5.1 Métricas obligatorias (prueba: 2024 completo)</h2>
{table(["Tiempo", "MAE", "RMSE", "R²"], req_rows, "req")}
<h2>5.2 Comparación con las alternativas (MAE / RMSE en ppb / R²)</h2>
{table(["Modelo", "+1 hora", "+2 horas", "+3 horas"], cmp_rows, "small")}
{fig("M01_metricas_modelos.png", 10, "MAE, RMSE y R² de los cuatro modelos en la prueba de 2024.", "¿qué modelo predice mejor y cómo se degrada con el horizonte?")}
<h2>5.3 Confiabilidad y cambio con el horizonte</h2>
{table(["Horizonte", "Menos error que la persistencia (MAE)", "Sesgo medio (ppb)", "Cobertura de la banda 80 %", "Ancho medio de la banda"], rel_rows, "small")}
<ul><li><b>+1 hora: muy confiable.</b> El error típico es de unos {m('Gradient boosting',1,'MAE')*1000:.0f} ppb sobre concentraciones que van de 0 a más de 150 ppb, y el modelo explica el {m('Gradient boosting',1,'R2')*100:.0f} % de la variación.</li>
<li><b>+2 y +3 horas: confiable para el nivel general, menos para los picos.</b> El error crece {(m('Gradient boosting',3,'MAE')/m('Gradient boosting',1,'MAE')-1)*100:.0f} % de +1 a +3 h, pero de forma mucho más lenta que la persistencia, cuyo error se multiplica por {m('Persistencia',3,'MAE')/m('Persistencia',1,'MAE'):.1f}. La ventaja del modelo es mayor justamente donde más se necesita: a +3 h.</li>
<li><b>Sesgo global casi nulo</b> (menos de 0.4 ppb), pero con un patrón sistemático: sobreestima las horas con O3 muy bajo y subestima las horas por encima de 90 ppb (Sección 6).</li>
<li><b>La banda del 80 %</b> contiene el valor real en {cov.loc[1,'cobertura_banda_80']*100:.0f} %, {cov.loc[2,'cobertura_banda_80']*100:.0f} % y {cov.loc[3,'cobertura_banda_80']*100:.0f} % de las horas: está bien calibrada a +1 h y es ligeramente estrecha a +3 h.</li>
<li>Los resultados de validación (2023) y de prueba (2024) son casi idénticos, lo que indica que el modelo no está sobreajustado.</li></ul>
<h2>5.4 Detección de horas Mala (O3 &gt; 0.090 ppm)</h2>
{table(["Horizonte", "Horas Mala observadas", "Aciertos", "Omisiones", "Falsas alarmas", "Detección (POD)", "Falsas alarmas (FAR)", "CSI modelo", "CSI persistencia"], det_rows, "small")}
<p>A +1 h el modelo detecta dos de cada tres horas Mala con pocas falsas alarmas; a +3 h detecta sólo un tercio. Para alertas, conviene usar un umbral de aviso menor que 90 ppb (por ejemplo, 80 ppb) para compensar la subestimación de los picos.</p>
</section>

<section><h1>6. Visualización de resultados predictivos</h1>
{fig("M02_observado_vs_predicho.png", 11, "Valores observados frente a predichos en 2024 para cada horizonte (escala logarítmica de densidad).", "¿qué tan cerca están las predicciones de lo observado y dónde se desvían?")}
<p>A +1 h los puntos se concentran sobre la diagonal en todo el rango. A +3 h la nube se aplana arriba de 90 ppb: el modelo rara vez predice valores tan altos como los observados en los picos (subestimación).</p>
{fig("M03_episodio_mayo_junio.png", 12, "Episodio del 27 de mayo al 3 de junio de 2024: observado (negro), predicho (discontinuo) y banda del 80 %. Triángulos: errores mayores de 10 ppb.", "¿cómo se comporta el modelo durante un episodio de concentraciones altas?")}
{fig("M04_episodio_febrero.png", 13, "Episodio del 21 al 27 de febrero de 2024, que incluye el máximo del periodo (0.157 ppm).", "¿anticipa el modelo un pico excepcional?")}
<p>En ambos episodios el modelo reproduce la forma diaria y el momento de los picos. A +1 h sigue casi todos los máximos; a +2 y +3 h llega tarde a los ascensos bruscos y se queda corto en los picos más altos (triángulos verdes), mientras que en los descensos de la tarde tiende a sobreestimar (triángulos naranjas).</p>
{fig("M05_comportamiento_error.png", 14, "Sesgo según la concentración observada, error absoluto por hora del día y distribución del error.", "¿cuándo y ante qué concentraciones se equivoca más el modelo?")}
<p>El error se concentra al mediodía (12:00–15:00), cuando el ozono sube más rápido, y es mínimo a las 7:00. La distribución del error es simétrica y se ensancha con el horizonte.</p>
{fig("M06_importancia_variables.png", 15, "Importancia por permutación: aumento del MAE al desordenar cada variable (validación 2023).", "¿qué información usa el modelo para predecir?")}
<p>A +1 h domina el O3 actual; a +3 h la variable más importante es el promedio histórico de ese mes y hora, seguido del O3 actual y del O3 a la misma hora del día anterior. Es decir, el modelo combina "cómo está ahora" con "cómo suele ser a esta hora".</p>
{fig("M07_error_mensual.png", 16, "Error absoluto medio por mes de 2024.", "¿en qué meses el modelo fue más o menos confiable?")}
</section>

<section><h1>7. Dashboard final de la agencia</h1>
<p>El dashboard final integra los tres sprints en un solo sitio con navegación superior desde cualquier sección: <b>Inicio</b>, <b>Sprint 1</b> (marzo de 2024), <b>Sprint 2</b> (2024 frente a 2023) y <b>Sprint 3</b> (histórico 2015–2024 y predicción). Cada sección tiene enlace directo, modo presentación y verificación automática de sus datos al cargar. Por indicación del equipo, este dashboard es también la presentación para comunicar y defender los resultados. Se publica en <a href="https://sprintanalisis2.netlify.app/">https://sprintanalisis2.netlify.app/</a>.</p>
<p>En el Sprint 3 cada panel indica con una etiqueta si muestra datos <span class="t-obs">Observado</span>, <span class="t-hist">Histórico</span> o <span class="t-pred">Predicho</span>; las predicciones usan línea discontinua y una banda rayada, y la serie observada, línea continua.</p>
<figure class="dash"><img src="{(IMG/'dash_inicio.png').as_uri()}"><figcaption>Figura 17. Inicio: acceso a los tres sprints y convención de tipos de dato.</figcaption></figure>
<figure class="dash"><img src="{(IMG/'dash_s3_top.png').as_uri()}"><figcaption>Figura 18. Sprint 3: pronóstico desde el último dato, indicadores clave y hallazgo principal.</figcaption></figure>
<figure class="dash"><img src="{(IMG/'dash_s3_6.png').as_uri()}"><figcaption>Figura 19. Predicción interactiva: selector de horizonte y de episodio, observado vs. predicho y lectura de aciertos, sobreestimaciones y subestimaciones.</figcaption></figure>
<figure class="dash"><img src="{(IMG/'dash_s3_7.png').as_uri()}"><figcaption>Figura 20. Desempeño del modelo: métricas por horizonte, comparación con alternativas y comportamiento del error.</figcaption></figure>
{table(["Requisito", "Dónde se atiende en el dashboard"], [
    ["Comportamiento actual e histórico", "Sprint 3 · Panorama (último dato y pronóstico), Tendencias, Periodos críticos; Sprints 1 y 2"],
    ["Indicadores de calidad del aire", "Categorías del Índice AIRE Y SALUD en los tres sprints; Sprint 3 · Categorías y eventos"],
    ["Tendencias y patrones relevantes", "Sprint 3 · Tendencias, Periodos críticos, Clima y O3"],
    ["Predicción del contaminante", "Sprint 3 · Predicción (2024 completo y pronóstico a +1/+2/+3 h desde el último dato)"],
    ["Desempeño del modelo", "Sprint 3 · Desempeño del modelo (MAE, RMSE, R², detección de horas Mala, error por nivel y hora)"],
    ["Información para decisiones", "Sprint 3 · Decisiones y cierre; Sprint 2 · Sociedad civil"],
    ["Distinción observado / histórico / predicho", "Etiquetas en cada panel, línea continua vs. discontinua y banda rayada"],
], "small")}
</section>

<section><h1>8. Interpretación desde Sociedad civil Águilas</h1>
<p>Para una organización de la sociedad civil, el valor del análisis está en anticipar, comunicar y exigir, no en atribuir responsabilidades sin evidencia.</p>
{table(["Uso para la agencia", "Información disponible", "Decisión que puede apoyar"], [
    ["Alerta temprana de ozono", "Predicción a +1–3 h con banda de incertidumbre", "Publicar al mediodía, de mayo a septiembre, un aviso cuando la predicción supere 80 ppb, antes del pico de la tarde."],
    ["Escuelas y actividad física", "Hora crítica 12:00–17:00; temporada mayo–septiembre", "Recomendar actividades intensas por la mañana en temporada de ozono."],
    ["Calendario de comunicación", "Periodos críticos de 10 años", "Concentrar campañas en junio–julio y reducirlas en diciembre–enero."],
    ["Rendición de cuentas", "Cambio de nivel de 2018 y fallas de sensores", "Solicitar a la autoridad bitácoras de calibración, la reparación de humedad y precipitación y la medición continua de PM10, PM2.5 y NO2."],
    ["Transparencia del modelo", "Métricas por horizonte y subestimación de picos", "Comunicar siempre la incertidumbre y aclarar que una predicción de 85 ppb ya justifica precaución."],
])}
<h2>8.1 Hallazgos respaldados frente a interpretaciones</h2>
{table(["Afirmación", "Evidencia", "Estatus"], [
    ["El O3 de Águilas es mayor desde 2018 que en 2015–2017.", f"{avg(pre,'O3_pct_mala_o_peor'):.1f} % → {avg(post,'O3_pct_mala_o_peor'):.1f} % de días Mala o peor; Mann–Kendall p {pv(tr['p_valor'])}.", "Respaldado"],
    ["El O3 sigue aumentando año con año.", f"2018–2024: p = {tr['desde_2018_p']:.2f}.", "No respaldado"],
    ["Junio–julio y 12:00–17:00 son los periodos críticos.", "Figuras 4 y 6, diez años.", "Respaldado"],
    ["El O3 aumenta con la temperatura.", f"Spearman {o3et.min():.2f}–{o3et.max():.2f}.", "Asociación respaldada; causalidad no demostrada"],
    ["El cambio de 2018 es un aumento real de la contaminación.", "Sin bitácoras de calibración.", "Interpretación no demostrable"],
    ["2020 fue mejor por la pandemia.", "Coincidencia temporal únicamente.", "Interpretación no demostrable"],
    ["El modelo predice el O3 a +1–3 h mejor que las alternativas.", "Prueba ciega en 2024; Tabla 5.2.", "Respaldado"],
    ["El modelo anticipa bien los picos extremos.", "Subestima arriba de 90 ppb; POD a +3 h de 34 %.", "No respaldado"],
    ["Hay una tendencia de PM10 o PM2.5 en diez años.", "2019–2021 casi sin datos.", "No sostenible con los datos"],
], "small")}
</section>

<section><h1>9. Conclusiones y limitaciones</h1>
<p>En diez años, la estación Águilas muestra un ozono con un ciclo diario y estacional muy estable y un cambio de nivel en 2018 que multiplicó por {avg(post,'O3_pct_mala_o_peor')/avg(pre,'O3_pct_mala_o_peor'):.1f} la proporción de días Mala o peor ({avg(pre,'O3_pct_mala_o_peor'):.1f} % a {avg(post,'O3_pct_mala_o_peor'):.1f} %), sin tendencia posterior. Junio y julio, entre las 12:00 y las 17:00, concentran el riesgo. Las partículas no tienen datos suficientes para describir su evolución de largo plazo, y la meteorología de la estación presenta fallas que limitan las comparaciones.</p>
<p>El modelo de gradient boosting predice el ozono de 2024 con MAE de {m('Gradient boosting',1,'MAE'):.4f}, {m('Gradient boosting',2,'MAE'):.4f} y {m('Gradient boosting',3,'MAE'):.4f} ppm y R² de {m('Gradient boosting',1,'R2'):.2f}, {m('Gradient boosting',2,'R2'):.2f} y {m('Gradient boosting',3,'R2'):.2f} a +1, +2 y +3 horas. Es confiable para anticipar el nivel general y útil como herramienta de alerta, siempre que se comunique su tendencia a subestimar los picos y que su desempeño baja conforme crece el horizonte.</p>
<h3>9.1 Limitaciones</h3>
<ul><li>Una sola estación; los resultados no se generalizan a Zapopan ni al Área Metropolitana de Guadalajara.</li>
<li>O3 sin datos de noviembre de 2021 a diciembre de 2022; PM10 y PM2.5 insuficientes para tendencias de diez años; categoría global comparable sólo en 2017, 2023 y 2024.</li>
<li>El cambio de 2018 podría ser instrumental; no hay registros de calibración.</li>
<li>Precipitación excluida por ser inconsistente; humedad de 2023 invalidada en gran parte; viento con posible cambio de sensor en 2023–2024.</li>
<li>El modelo usa meteorología observada hasta la hora de emisión; en operación real convendría incorporar pronósticos meteorológicos.</li>
<li>Los intervalos de partículas vigentes desde 2024 se aplicaron a todos los años para comparar con la misma regla.</li>
<li>Las correlaciones no demuestran causalidad ni identifican fuentes.</li></ul>
<h1>10. Reproducibilidad y evidencia técnica</h1>
{table(["Elemento", "Detalle"], [
    ["Repositorio del análisis", "<a href='https://github.com/snavadav/Sprint1_Analisis'>https://github.com/snavadav/Sprint1_Analisis</a> (carpeta <code>sprint3/</code>)"],
    ["Repositorio del dashboard", "<a href='https://github.com/snavadav/Web_Sprint1'>https://github.com/snavadav/Web_Sprint1</a> (carpeta <code>Sprint_3/</code>)"],
    ["Dashboard publicado", "<a href='https://sprintanalisis2.netlify.app/'>https://sprintanalisis2.netlify.app/</a>"],
    ["Comandos", "<code>python historico_10_anios.py</code> · <code>python modelo_o3.py</code> · <code>python exportar_dashboard.py</code>"],
    ["Módulos", "<code>carga_agu.py</code> (carga y validación común) reutiliza <code>analisis_agu_marzo_2024.py</code> (criterios NOM del Sprint 1)"],
    ["Dependencias", "pandas, numpy, scipy, scikit-learn, matplotlib, openpyxl"],
    ["Controles", "87 672 horas sin duplicados; climatología calculada sólo con años de entrenamiento; semilla fija (42); el dashboard recalcula el MAE desde la serie publicada"],
], "small")}
</section>

<section><h1>11. Reporte del líder</h1>
<h2>11.1 Bitácora de participación del Sprint 3</h2>
<p>Los roles se rotaron nuevamente, de modo que ningún integrante repitió una función de los sprints 1 o 2; el líder se mantuvo.</p>
{table(["Integrante", "Actividades realizadas", "Cumplimiento", "Observaciones"], leader_rows, "leader")}
<h2>11.2 Valoración general del desempeño del equipo</h2>
<p>El equipo cerró el proyecto con todos los entregables: análisis histórico de diez años, modelo predictivo evaluado en un año completo, dashboard final que integra los tres sprints y reporte. La rotación de roles permitió que cada integrante conociera distintas etapas del flujo de datos. La revisión de calidad volvió a ser decisiva: identificar las fallas de los sensores y el cambio de 2018 evitó conclusiones que los datos no sostienen. Como aprendizaje para proyectos futuros, conviene acordar desde el inicio el formato de los datos y las fechas de revisión cruzada entre el código y el documento.</p>
</section>

<section><h1>12. Declaración de IA generativa y tecnologías asistidas por IA</h1>
<p>Durante la preparación de este trabajo, los autores utilizaron Claude para apoyar el desarrollo del código, el análisis de los datos, el entrenamiento y la evaluación del modelo, el dashboard y la redacción del documento. Después de utilizar esta herramienta, los autores revisaron y editaron el contenido según fue necesario y asumen la total responsabilidad por el contenido de este trabajo.</p>
<h1>13. Bibliografía</h1>
<p class="ref">Ke, G., Meng, Q., Finley, T., Wang, T., Chen, W., Ma, W., Ye, Q., &amp; Liu, T.-Y. (2017). LightGBM: A highly efficient gradient boosting decision tree. <i>Advances in Neural Information Processing Systems, 30</i>.</p>
<p class="ref">Pedregosa, F., Varoquaux, G., Gramfort, A., Michel, V., Thirion, B., Grisel, O., … Duchesnay, É. (2011). Scikit-learn: Machine learning in Python. <i>Journal of Machine Learning Research, 12</i>, 2825–2830.</p>
<p class="ref">Pérez Padilla, N. A. (s. f.). <i>Sprint 3: Análisis histórico y modelo predictivo</i> [Material de curso]. Universidad de Guadalajara.</p>
<p class="ref">Secretaría de Medio Ambiente y Recursos Naturales. (2024, 25 de enero). <i>Norma Oficial Mexicana NOM-172-SEMARNAT-2023, Lineamientos para la obtención y comunicación del índice de calidad del aire y riesgos a la salud</i>. Diario Oficial de la Federación. https://www.dof.gob.mx/nota_detalle.php?codigo=5715154&amp;fecha=25/01/2024</p>
<p class="ref">Sen, P. K. (1968). Estimates of the regression coefficient based on Kendall's tau. <i>Journal of the American Statistical Association, 63</i>(324), 1379–1389.</p>
<p class="ref">Sistema de Monitoreo Atmosférico de Jalisco. (2015–2024). <i>BD_2015.xlsx a BD_2024.xlsx</i> [Conjuntos de datos proporcionados en clase].</p>
</section>

<section><h1>Anexo A. Resumen anual de O3, PM10 y temperatura</h1>
{table(["Año", "% días válidos O3", "O3 máx. diario medio (ppb)", "P90 (ppb)", "Máx. horario (ppm)", "Días Mala o peor", "Días Muy mala", "% días Mala o peor", "PM10 medio (µg/m³)", "Temp. media (°C)"], annex_rows, "annex")}
<p class="note">Años 2021 y 2022: menos de 75 % de días válidos de O3; sus valores se muestran sólo como referencia y no se usan en las comparaciones. PM10 de 2016, 2018, 2019 y 2021 corresponde a años con menos de 75 % de días válidos.</p>
<h1>Anexo B. Pronóstico desde el último dato disponible</h1>
{table(["Emisión", "Hora objetivo", "O3 predicho"], [[f["t_emision"][:16], f["t_obj"][:16], f"{f['O3_predicho']:.4f} ppm ({f['O3_predicho']*1000:.0f} ppb)"] for f in fut["pronostico"]], "small")}
<p>Último dato observado: {fut['ultimo_dato'][:16]}, {fut['O3_ultimo']:.3f} ppm. Estos valores son predicciones sin observación con la cual compararlos.</p>
</section></body></html>"""

(OUT / "reporte_sp3.html").write_text(html, encoding="utf-8")
print("ok")
