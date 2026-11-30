#!/usr/bin/env python3
"""Sprint 3 · Exporta sprint3_data.json para el dashboard final (React).

Lee las salidas de historico_10_anios.py y modelo_o3.py; no recalcula nada del modelo.
Uso: python exportar_dashboard.py --output resultados_sp3
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import carga_agu as ca


def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if np.isnan(o) else round(float(o), 5)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, pd.Timestamp):
        return o.strftime("%Y-%m-%d %H:%M")
    return o


def binned(d, x, y, bins, groups):
    out = []
    for lab, mask in groups:
        sub = d.loc[mask, [x, y]].dropna()
        sub["b"] = pd.cut(sub[x], bins)
        g = sub.groupby("b", observed=True).agg(x=(x, "median"), y=(y, "mean"), n=(y, "size"))
        g = g[g["n"] >= 50]
        out.append({"grupo": lab, "puntos": [{"x": float(a), "y": float(b)} for a, b in zip(g["x"], g["y"])]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", default="resultados_sp3")
    ap.add_argument("--cache", default="agu_validado.pkl")
    args = ap.parse_args()
    D = Path(args.output) / "datos"

    d = pd.read_pickle(args.cache)
    ann = pd.read_csv(D / "resumen_anual_2015_2024.csv")
    mon = pd.read_csv(D / "resumen_mensual_2015_2024.csv")
    comp = pd.read_csv(D / "completitud_2015_2024.csv")
    tr = json.loads((D / "tendencia_O3.json").read_text(encoding="utf-8"))
    clim = pd.read_csv(D / "climatologia_O3_mes_hora.csv", index_col=0)
    ev_o3 = pd.read_csv(D / "eventos_O3_top10.csv")
    ev_pm = pd.read_csv(D / "eventos_PM10_top10.csv")
    test = pd.read_csv(D / "metricas_prueba_2024.csv")
    val = pd.read_csv(D / "metricas_validacion_2023.csv")
    det = pd.read_csv(D / "deteccion_mala_2024.csv")
    cov = pd.read_csv(D / "cobertura_banda_2024.csv")
    imp = pd.read_csv(D / "importancia_variables.csv")
    pred = pd.read_csv(D / "predicciones_2024.csv", parse_dates=["t_emision", "t_obj"])
    fut = json.loads((D / "pronostico_futuro.json").read_text(encoding="utf-8"))
    modelo = json.loads((D / "modelo_resumen.json").read_text(encoding="utf-8"))

    # Serie horaria 2024 alineada por hora objetivo: observado + predicción y banda por horizonte.
    axis = pd.date_range("2024-01-01 00:00", "2024-12-31 23:00", freq="h")
    obs = d.set_index("timestamp")["O3"].reindex(axis)
    series = {"inicio": "2024-01-01 00:00", "obs": [None if np.isnan(v) else round(float(v), 4) for v in obs.values]}
    for h in (1, 2, 3):
        p = pred[pred.h == h].set_index("t_obj").reindex(axis)
        series[f"h{h}"] = [None if np.isnan(v) else round(float(v), 4) for v in p["gb"].values]
        series[f"q10_{h}"] = [None if np.isnan(v) else round(float(v), 4) for v in p["q10"].values]
        series[f"q90_{h}"] = [None if np.isnan(v) else round(float(v), 4) for v in p["q90"].values]

    # Error por nivel de concentración y por hora (modelo final).
    bins = np.array([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 170]) / 1000
    err_lvl, err_hr = [], []
    for h in (1, 2, 3):
        p = pred[pred.h == h].copy()
        p["e"] = p["gb"] - p["y"]
        p["b"] = pd.cut(p["y"], bins)
        g = p.groupby("b", observed=True).agg(x=("y", "median"), e=("e", "mean"), mae=("e", lambda s: s.abs().mean()), n=("e", "size"))
        g = g[g.n >= 30]
        err_lvl += [{"h": h, "x": float(r.x), "sesgo": float(r.e), "mae": float(r.mae), "n": int(r.n)} for r in g.itertuples()]
        hh = p.groupby(p["t_obj"].dt.hour)["e"].agg(lambda s: s.abs().mean())
        err_hr += [{"h": h, "hora": int(k), "mae": float(v)} for k, v in hh.items()]
        mm = p.groupby(p["t_obj"].dt.month).apply(lambda q: float((q["gb"] - q["y"]).abs().mean()))
        err_hr += [{"h": h, "mes": int(k), "mae_mes": float(v)} for k, v in mm.items()]

    groups = [("2015–2019", d["year"].between(2015, 2019)), ("2020–2024", d["year"].between(2020, 2024))]
    meteo = {
        "ET": binned(d, "ET", "O3", np.arange(6, 40, 2), groups),
        "RH": binned(d, "RH", "O3", np.arange(0, 105, 10), groups),
        "NO2": binned(d, "NO2", "O3", np.array([0, .005, .01, .015, .02, .025, .03, .04, .05, .07, .1]), groups),
    }
    sp = []
    for y, g in d.groupby("year"):
        for v in ("ET", "RH", "WS", "NO2"):
            sub = g[["O3", v]].dropna()
            sp.append({"year": int(y), "variable": v, "n": int(len(sub)), "spearman": round(float(sub["O3"].corr(sub[v], method="spearman")), 2) if len(sub) >= 500 else None})

    out = {
        "estacion": "Águilas (AGU)",
        "periodo": "2015–2024",
        "anual": ann.to_dict(orient="records"),
        "mensual": mon[["year", "month", "O3_valido", "O3_max_medio", "O3_pct_mala_o_peor", "O3_dias_mala_o_peor", "PM10_24h_medio", "PM10_valido"]].to_dict(orient="records"),
        "completitud": comp[comp.month > 0][comp.variable.isin(["O3", "PM10", "PM2.5", "ET", "RH", "WS"])].to_dict(orient="records"),
        "completitud_anual": comp[comp.month == 0].to_dict(orient="records"),
        "tendencia": tr,
        "mes_hora": [{"month": int(m), "hour": int(h), "o3": float(clim.loc[m, str(h)])} for m in clim.index for h in range(24)],
        "eventos_o3": ev_o3.assign(date=pd.to_datetime(ev_o3["date"]).dt.strftime("%Y-%m-%d")).to_dict(orient="records"),
        "eventos_pm10": ev_pm.assign(date=pd.to_datetime(ev_pm["date"]).dt.strftime("%Y-%m-%d")).to_dict(orient="records"),
        "meteo_curvas": meteo,
        "meteo_spearman": sp,
        "modelo": {
            "contaminante": "O3",
            "algoritmo": "HistGradientBoostingRegressor (scikit-learn), un modelo directo por horizonte",
            "resumen": modelo,
            "metricas_prueba": test.to_dict(orient="records"),
            "metricas_validacion": val.to_dict(orient="records"),
            "deteccion_mala": det.to_dict(orient="records"),
            "cobertura": cov.to_dict(orient="records"),
            "importancia": imp.sort_values("importancia", ascending=False).groupby("h").head(10).to_dict(orient="records"),
            "error_nivel": err_lvl,
            "error_hora_mes": err_hr,
            "pronostico_futuro": fut,
        },
        "serie_2024": series,
    }
    path = D / "sprint3_data.json"
    path.write_text(json.dumps(clean(out), ensure_ascii=False, allow_nan=False, separators=(",", ":")), encoding="utf-8")
    print(path, round(path.stat().st_size / 1024), "KB")


if __name__ == "__main__":
    main()
