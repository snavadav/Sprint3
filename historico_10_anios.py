#!/usr/bin/env python3
"""Sprint 3 · Análisis histórico 2015–2024 de la estación Águilas (AGU).

Uso:
    python historico_10_anios.py --data data --output resultados_sp3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap
import numpy as np
import pandas as pd
from scipy import stats

from analisis_agu_marzo_2024 import CATEGORY_COLOR, CATEGORY_ORDER, configure_plotting
import carga_agu as ca

MONTHS = ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"]
BAD = {"Mala", "Muy mala", "Extremadamente mala"}
VALID = 0.75  # suficiencia de días válidos por año o mes
INK, ACCENT, GREY = "#263A46", "#1F5F8B", "#A3ADB3"


def save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


# ----------------------------------------------------------------- tablas
def completeness(d: pd.DataFrame) -> pd.DataFrame:
    vars_ = ["O3", "PM10", "PM2.5", "NO2", "CO", "ET", "RH", "WS", "WD", "PP_original"]
    rows = []
    for (y, m), g in d.groupby(["year", "month"]):
        for v in vars_:
            rows.append({"year": y, "month": m, "variable": v.replace("_original", ""), "pct": round(100 * g[v].notna().mean(), 1)})
    for y, g in d.groupby("year"):
        for v in vars_:
            rows.append({"year": y, "month": 0, "variable": v.replace("_original", ""), "pct": round(100 * g[v].notna().mean(), 1)})
    return pd.DataFrame(rows)


def annual(dd: pd.DataFrame, d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for y, g in dd.groupby("year"):
        h = d[d["year"] == y]
        r = {"year": y, "dias": len(g)}
        for p, col, cat in [("O3", "O3_max", "cat_O3"), ("PM10", "PM10_24h", "cat_PM10"), ("PM25", "PM25_24h", "cat_PM25")]:
            v = g[col].dropna()
            r[f"{p}_dias_validos"] = len(v)
            r[f"{p}_pct_dias_validos"] = round(100 * len(v) / len(g), 1)
            r[f"{p}_valido"] = len(v) / len(g) >= VALID
            r[f"{p}_media"] = round(v.mean(), 4) if len(v) else np.nan
            r[f"{p}_p90"] = round(v.quantile(0.9), 4) if len(v) else np.nan
            r[f"{p}_max_diario"] = v.max() if len(v) else np.nan
            for c in CATEGORY_ORDER:
                r[f"{p}_dias_{c}"] = int((g[cat] == c).sum())
            nb = int(g[cat].isin(BAD).sum())
            r[f"{p}_dias_mala_o_peor"] = nb
            r[f"{p}_pct_mala_o_peor"] = round(100 * nb / len(v), 1) if len(v) else np.nan
        r["O3_max_horario"] = h["O3"].max()
        r["O3_horas_mala_o_peor"] = int(h["cat_O3_h"].isin(BAD).sum())
        r["O3_media_horaria"] = round(h["O3"].mean(), 4)
        r["PM10_max_horario"] = h["PM10"].max()
        r["ET_media"] = round(h["ET"].mean(), 2)
        r["ET_pct"] = round(100 * h["ET"].notna().mean(), 1)
        r["WS_media"] = round(h["WS"].mean(), 2)
        r["global_comparable"] = bool(r["O3_valido"] and r["PM10_valido"] and r["PM25_valido"])
        rows.append(r)
    return pd.DataFrame(rows)


def monthly(dd: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (y, m), g in dd.groupby(["year", "month"]):
        v = g["O3_max"].dropna()
        valid = len(v) / len(g) >= VALID
        rows.append({
            "year": y, "month": m, "dias": len(g), "O3_dias_validos": len(v), "O3_valido": valid,
            "O3_max_medio": round(v.mean(), 4) if len(v) else np.nan,
            "O3_pct_mala_o_peor": round(100 * g["cat_O3"].isin(BAD).sum() / len(v), 1) if len(v) else np.nan,
            "O3_dias_mala_o_peor": int(g["cat_O3"].isin(BAD).sum()),
            "PM10_24h_medio": round(g["PM10_24h"].mean(), 1) if g["PM10_24h"].notna().sum() else np.nan,
            "PM10_valido": g["PM10_24h"].notna().sum() / len(g) >= VALID,
            "ET_max_medio": round(g["ET_max"].mean(), 1) if g["ET_max"].notna().sum() else np.nan,
        })
    return pd.DataFrame(rows)


def trend(mon: pd.DataFrame, ann: pd.DataFrame) -> dict:
    """Tendencia de O3 con Theil–Sen y prueba de Mann–Kendall (tau de Kendall), meses válidos."""
    m = mon[mon["O3_valido"]].copy()
    clim = m.groupby("month")["O3_max_medio"].mean()
    m["anom"] = m["O3_max_medio"] - m["month"].map(clim)
    m["t"] = m["year"] + (m["month"] - 0.5) / 12
    s = stats.theilslopes(m["anom"], m["t"], alpha=0.95)
    tau, p = stats.kendalltau(m["t"], m["anom"])
    a = ann[ann["O3_valido"]]
    s_bad = stats.theilslopes(a["O3_pct_mala_o_peor"], a["year"])
    tau_b, p_b = stats.kendalltau(a["year"], a["O3_pct_mala_o_peor"])
    # Sensibilidad: sólo 2018 en adelante (posible cambio de nivel en 2018).
    m2 = m[m["year"] >= 2018]
    s2 = stats.theilslopes(m2["anom"], m2["t"])
    tau2, p2 = stats.kendalltau(m2["t"], m2["anom"])
    return {
        "meses_validos": int(len(m)),
        "pendiente_ppm_anual": round(float(s.slope), 5), "ic95_bajo": round(float(s.low_slope), 5), "ic95_alto": round(float(s.high_slope), 5),
        "kendall_tau": round(float(tau), 3), "p_valor": float(p),
        "pendiente_pct_dias_mala_anual": round(float(s_bad.slope), 2), "tau_dias_mala": round(float(tau_b), 3), "p_dias_mala": float(p_b),
        "desde_2018_pendiente_ppm_anual": round(float(s2.slope), 5), "desde_2018_tau": round(float(tau2), 3), "desde_2018_p": float(p2),
        "climatologia_mensual": {int(k): round(float(v), 4) for k, v in clim.items()},
        "serie": m[["year", "month", "O3_max_medio", "anom"]].round(4).to_dict(orient="records"),
        "intercepto_medio": round(float(s.intercept), 5),
    }


def meteo(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for y, g in d.groupby("year"):
        for a, b in [("O3", "ET"), ("O3", "RH"), ("O3", "WS"), ("O3", "NO2"), ("PM10", "WS"), ("PM10", "RH")]:
            sub = g[[a, b]].dropna()
            rows.append({"year": y, "x": a, "y": b, "n": len(sub), "spearman": round(sub[a].corr(sub[b], method="spearman"), 2) if len(sub) >= 500 else np.nan})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------- figuras
def fig_completeness(comp, out):
    """¿Qué años y meses tienen datos suficientes?"""
    vars_ = ["O3", "PM10", "PM2.5", "ET", "RH", "WS"]
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6.2), sharex=True, sharey=True, gridspec_kw={"hspace": 0.28, "wspace": 0.06})
    cmap = LinearSegmentedColormap.from_list("c", ["#F4F6F8", "#9CC3DE", "#1F5F8B"])
    for ax, v in zip(axes.flat, vars_):
        mat = comp[(comp.variable == v) & (comp.month > 0)].pivot(index="year", columns="month", values="pct")
        im = ax.imshow(mat.values, cmap=cmap, vmin=0, vmax=100, aspect="auto")
        ax.set_title(v, fontweight="bold", fontsize=10)
        ax.set_yticks(range(len(mat)), mat.index)
        ax.set_xticks(range(12), [m[0] for m in MONTHS], fontsize=7.5)
        ax.tick_params(length=0)
        for s in ax.spines.values():
            s.set_visible(False)
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.02)
    cb.set_label("% de horas con dato")
    fig.suptitle("Disponibilidad de datos por año y mes (2015–2024)", fontsize=12)
    save(fig, out)


def fig_annual(ann, tr, out):
    """¿Cómo cambió el O3 año con año y cuáles años son atípicos?"""
    fig, axes = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True, gridspec_kw={"hspace": 0.18})
    a = ann.set_index("year")
    yrs = a.index.values
    ok = a["O3_valido"].values
    for ax, col, lab in [(axes[0], "O3_media", "O3 máximo diario\npromedio (ppm)"), (axes[1], "O3_pct_mala_o_peor", "% de días con O3\nMala o peor")]:
        vals = a[col].values
        ax.plot(yrs[ok], vals[ok], color=ACCENT, lw=2, marker="o", ms=6, zorder=3)
        ax.scatter(yrs[~ok], vals[~ok], facecolor="white", edgecolor=GREY, s=50, zorder=4, lw=1.5, label="Año con < 75 % de días válidos")
        for x, v_, o in zip(yrs, vals, ok):
            if not np.isnan(v_):
                ax.annotate(f"{v_:.3f}" if "media" in col else f"{v_:.0f}%", (x, v_), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7.5, color=INK if o else GREY)
        ax.set_ylabel(lab)
        ax.grid(axis="y")
    # Recta Theil–Sen (anomalía) referida al promedio de años válidos.
    base = a.loc[ok, "O3_media"].mean()
    t = np.array([2015, 2024.99])
    mid = a.index[ok].values.mean() + 0.5
    axes[0].plot(t, base + tr["pendiente_ppm_anual"] * (t - mid), color="#B86013", ls="--", lw=1.2, label=f"Tendencia Theil–Sen: {tr['pendiente_ppm_anual']*1000:+.2f} ppb/año")
    axes[0].legend(frameon=False, loc="upper left", fontsize=8)
    axes[1].set_xticks(yrs)
    axes[0].set_title("Indicadores anuales de O3, 2015–2024", fontsize=12)
    save(fig, out)


def fig_trend(tr, out):
    """¿Existe una tendencia de largo plazo una vez descontada la estacionalidad?"""
    s = pd.DataFrame(tr["serie"])
    s["t"] = s["year"] + (s["month"] - 0.5) / 12
    fig, ax = plt.subplots(figsize=(10.5, 3.6))
    ax.axhline(0, color="#4A5568", lw=0.8)
    ax.bar(s["t"], s["anom"] * 1000, width=0.07, color=np.where(s["anom"] > 0, "#C8743B", "#5B87A6"))
    t = np.linspace(s["t"].min(), s["t"].max(), 10)
    mid = s["t"].median()
    ax.plot(t, (tr["pendiente_ppm_anual"] * (t - s["t"].mean()) + np.median(s["anom"] - tr["pendiente_ppm_anual"] * (s["t"] - s["t"].mean()))) * 1000, color=INK, lw=2, label=f"Theil–Sen {tr['pendiente_ppm_anual']*1000:+.2f} ppb/año (IC95 {tr['ic95_bajo']*1000:+.2f} a {tr['ic95_alto']*1000:+.2f}); Mann–Kendall p {'< 0.001' if tr['p_valor'] < 0.001 else f'= {tr['p_valor']:.3f}'}")
    ax.axvspan(2021 + 10.8 / 12, 2022 + 11.4 / 12, color="#E2E8F0", zorder=0)
    ax.text(2022.4, ax.get_ylim()[1] * 0.85, "sin datos\nnov 2021–dic 2022", ha="center", fontsize=7.5, color="#4A5568")
    ax.text(2015.05, ax.get_ylim()[1] * 0.9, f"El aumento se concentra en el cambio de nivel de 2018.\nSólo 2018–2024: {tr['desde_2018_pendiente_ppm_anual']*1000:+.2f} ppb/año, p = {tr['desde_2018_p']:.2f} (no significativa).", fontsize=8, color=INK, va="top")
    ax.set_ylabel("Anomalía mensual de O3\nmáx. diario (ppb)")
    ax.set_xticks(range(2015, 2025))
    ax.legend(frameon=False, loc="lower right", fontsize=8)
    ax.grid(axis="y")
    ax.set_title("Tendencia de largo plazo de O3 sin efecto estacional", fontsize=12)
    save(fig, out)


def fig_critical(mon, out):
    """¿Qué meses y años concentran los días de riesgo alto por O3?"""
    mat = mon.pivot(index="year", columns="month", values="O3_pct_mala_o_peor")
    valid = mon.pivot(index="year", columns="month", values="O3_valido")
    mat = mat.where(valid.astype(bool))
    fig, ax = plt.subplots(figsize=(10, 5))
    cmap = LinearSegmentedColormap.from_list("b", ["#FFFFFF", "#FDD9B5", "#FF7E00", "#9C3D0B"])
    cmap.set_bad("#E2E8F0")
    im = ax.imshow(np.ma.masked_invalid(mat.values), cmap=cmap, vmin=0, vmax=70, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            if not np.isnan(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5, color="white" if v > 40 else INK)
    ax.set_xticks(range(12), MONTHS)
    ax.set_yticks(range(len(mat)), mat.index)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("% de días con O3 Mala o peor")
    ax.set_title("Periodos críticos: % de días con O3 Mala o peor por año y mes\n(gris: mes con < 75 % de días válidos)", fontsize=11)
    save(fig, out)


def fig_season(mon, out):
    """¿Cuál es el comportamiento estacional típico y qué tan estable es entre años?"""
    v = mon[mon["O3_valido"]]
    piv = v.pivot(index="year", columns="month", values="O3_max_medio")
    fig, ax = plt.subplots(figsize=(10, 4))
    x = np.arange(12)
    q1, med, q3 = piv.quantile(0.25), piv.median(), piv.quantile(0.75)
    ax.fill_between(x, piv.min(), piv.max(), color="#DCE5E9", label="Rango 2015–2024 (años válidos)")
    ax.fill_between(x, q1, q3, color="#9CC3DE", label="Rango intercuartílico")
    ax.plot(x, med, color=INK, lw=2, label="Mediana")
    if 2024 in piv.index:
        ax.plot(x, piv.loc[2024], color="#B86013", lw=1.8, marker="o", ms=4, label="2024")
    ax.axhline(0.090, color="#B86013", ls="--", lw=0.8)
    ax.text(11.4, 0.0905, "Inicio Mala (0.090)", fontsize=7.5, color="#B86013", ha="right", va="bottom")
    ax.set_xticks(x, MONTHS)
    ax.set_ylabel("O3 máximo diario promedio (ppm)")
    ax.legend(frameon=False, ncol=2, fontsize=8, loc="upper left")
    ax.grid(axis="y")
    ax.set_title("Ciclo estacional de O3 en 10 años", fontsize=12)
    save(fig, out)


def fig_hour_month(d, out):
    """¿A qué hora y en qué meses ocurren las concentraciones más altas?"""
    mat = d.pivot_table(index="month", columns="hour", values="O3", aggfunc="mean") * 1000
    fig, ax = plt.subplots(figsize=(10.5, 4.2))
    cmap = LinearSegmentedColormap.from_list("o", ["#F4F6F8", "#9CC3DE", "#1F5F8B", "#0B2A3C"])
    im = ax.imshow(mat.values, cmap=cmap, aspect="auto")
    ax.set_xticks(range(0, 24, 2), [f"{h:02d}" for h in range(0, 24, 2)])
    ax.set_yticks(range(12), MONTHS)
    ax.set_xlabel("Hora del día")
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    cb.set_label("O3 promedio (ppb)")
    ax.set_title("O3 promedio por mes y hora, 2015–2024", fontsize=12)
    save(fig, out)


def fig_categories(ann, out):
    """¿Cómo cambió la distribución de categorías de O3 y PM10 en los años con datos suficientes?"""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, p, title in [(axes[0], "O3", "O3 (máximo diario)"), (axes[1], "PM10", "PM10 (promedio 24 h)")]:
        a = ann.set_index("year")
        for i, (y, r) in enumerate(a.iterrows()):
            tot = r[f"{p}_dias_validos"]
            left = 0.0
            if not r[f"{p}_valido"]:
                ax.text(1, i, f"{r[f'{p}_pct_dias_validos']:.0f} % de días válidos: no comparable", va="center", fontsize=7.5, color="#718096")
                continue
            for c in CATEGORY_ORDER:
                w = 100 * r[f"{p}_dias_{c}"] / tot
                if w > 0:
                    ax.barh(i, w, left=left, color=CATEGORY_COLOR[c], edgecolor="white", lw=1, height=0.72)
                    if w >= 7:
                        ax.text(left + w / 2, i, f"{w:.0f}", ha="center", va="center", fontsize=7, color="white" if c in ("Muy mala", "Extremadamente mala") else INK)
                    left += w
        ax.set_yticks(range(len(a)), a.index)
        ax.invert_yaxis()
        ax.set_xlim(0, 100)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("% de días válidos")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=CATEGORY_COLOR[c]) for c in CATEGORY_ORDER]
    fig.legend(handles, CATEGORY_ORDER, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.05), fontsize=8)
    fig.suptitle("Categorías diarias del Índice AIRE Y SALUD por año", fontsize=12)
    save(fig, out)


def fig_meteo(d, out):
    """¿Qué relación tiene el O3 con la temperatura, la humedad y el NO2?"""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), gridspec_kw={"wspace": 0.32})
    groups = [("2015–2019", d["year"].between(2015, 2019), GREY), ("2020–2024", d["year"].between(2020, 2024), ACCENT)]
    panels = [("ET", np.arange(6, 40, 2), "Temperatura (°C)"), ("RH", np.arange(0, 105, 10), "Humedad relativa (%)"), ("NO2", np.array([0, .005, .01, .015, .02, .025, .03, .04, .05, .07, .1]), "NO2 (ppm)")]
    for ax, (xv, bins, xl) in zip(axes, panels):
        for lab, mask, col in groups:
            sub = d.loc[mask, [xv, "O3"]].dropna()
            if len(sub) < 1000:
                continue
            sub["b"] = pd.cut(sub[xv], bins)
            g = sub.groupby("b", observed=True).agg(x=(xv, "median"), y=("O3", "mean"), n=("O3", "size"))
            g = g[g["n"] >= 50]
            ax.plot(g["x"], g["y"], marker="o", ms=4, lw=1.8, color=col, label=lab)
        ax.set_xlabel(xl)
        ax.set_ylabel("O3 medio (ppm)")
        ax.grid(axis="y")
    axes[0].legend(frameon=False, fontsize=8)
    axes[2].set_title("NO2 sólo 2015–2021 y sep–dic 2024", fontsize=8, color="#4A5568")
    fig.suptitle("O3 frente a variables meteorológicas y NO2 (promedios por intervalo, n ≥ 50 h)", fontsize=11, y=1.03)
    save(fig, out)


def fig_pm10(ann, mon, out):
    """¿Qué se puede decir de PM10 con la información disponible?"""
    fig, ax = plt.subplots(figsize=(10, 3.4))
    a = ann.set_index("year")
    ok = a["PM10_valido"]
    ax.bar(a.index[ok], a.loc[ok, "PM10_media"], color="#C8743B", width=0.6, label="Años con ≥ 75 % de días válidos")
    ax.bar(a.index[~ok], a.loc[~ok, "PM10_media"].fillna(0), color="#E2E8F0", width=0.6, label="Años no comparables")
    for y, r in a.iterrows():
        txt = f"{r['PM10_media']:.0f}" if not np.isnan(r["PM10_media"]) else "sin dato"
        ax.text(y, (r["PM10_media"] if not np.isnan(r["PM10_media"]) else 0) + 1, txt + f"\n({r['PM10_pct_dias_validos']:.0f} %)", ha="center", fontsize=7.5)
    ax.axhline(45, color="#8A7A21", ls="--", lw=0.8)
    ax.set_ylabel("PM10 24 h promedio\n(µg/m³)")
    ax.set_xticks(a.index)
    ax.set_ylim(0, max(60, a["PM10_media"].max() + 12))
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.grid(axis="y")
    ax.set_title("PM10: promedio anual y % de días válidos", fontsize=12)
    save(fig, out)


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--output", default="resultados_sp3")
    ap.add_argument("--cache", default="agu_validado.pkl")
    args = ap.parse_args()
    out = Path(args.output)
    dd_dir, fig_dir = out / "datos", out / "figuras"
    dd_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)
    configure_plotting()

    d = ca.add_categories(ca.load(Path(args.data), Path(args.cache)))
    dd = ca.daily(d)
    comp = completeness(d)
    ann = annual(dd, d)
    mon = monthly(dd)
    tr = trend(mon, ann)
    met = meteo(d)
    events_o3 = dd.nlargest(10, "O3_max")[["date", "O3_max", "ET_max", "cat_O3"]]
    events_pm = dd.nlargest(10, "PM10_24h")[["date", "PM10_24h", "PM25_24h", "cat_PM10"]]
    climat = d.pivot_table(index="month", columns="hour", values="O3", aggfunc="mean").round(4)

    comp.to_csv(dd_dir / "completitud_2015_2024.csv", index=False, encoding="utf-8-sig")
    ann.to_csv(dd_dir / "resumen_anual_2015_2024.csv", index=False, encoding="utf-8-sig")
    mon.to_csv(dd_dir / "resumen_mensual_2015_2024.csv", index=False, encoding="utf-8-sig")
    dd.to_csv(dd_dir / "resumen_diario_2015_2024.csv", index=False, encoding="utf-8-sig")
    met.to_csv(dd_dir / "relaciones_meteorologicas_2015_2024.csv", index=False, encoding="utf-8-sig")
    events_o3.to_csv(dd_dir / "eventos_O3_top10.csv", index=False, encoding="utf-8-sig")
    events_pm.to_csv(dd_dir / "eventos_PM10_top10.csv", index=False, encoding="utf-8-sig")
    climat.to_csv(dd_dir / "climatologia_O3_mes_hora.csv", encoding="utf-8-sig")
    (dd_dir / "tendencia_O3.json").write_text(json.dumps(tr, ensure_ascii=False, indent=1), encoding="utf-8")

    fig_completeness(comp, fig_dir / "H01_disponibilidad.png")
    fig_annual(ann, tr, fig_dir / "H02_indicadores_anuales_O3.png")
    fig_trend(tr, fig_dir / "H03_tendencia_O3.png")
    fig_critical(mon, fig_dir / "H04_periodos_criticos.png")
    fig_season(mon, fig_dir / "H05_ciclo_estacional.png")
    fig_hour_month(d, fig_dir / "H06_mes_hora_O3.png")
    fig_categories(ann, fig_dir / "H07_categorias_anuales.png")
    fig_pm10(ann, mon, fig_dir / "H08_PM10_anual.png")
    fig_meteo(d, fig_dir / "H09_meteorologia.png")

    print(ann[["year", "O3_pct_dias_validos", "O3_valido", "O3_media", "O3_p90", "O3_pct_mala_o_peor", "O3_dias_Muy mala", "PM10_pct_dias_validos", "PM10_media", "PM25_pct_dias_validos", "global_comparable", "ET_media", "WS_media"]].to_string())
    print({k: v for k, v in tr.items() if k not in ("serie", "climatologia_mensual")})


if __name__ == "__main__":
    main()
