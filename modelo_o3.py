#!/usr/bin/env python3
"""Sprint 3 · Modelo predictivo de O3 a +1, +2 y +3 horas, estación Águilas (AGU).

Esquema de pronóstico realista: cada predicción emitida a la hora t usa sólo información
disponible hasta t. Un modelo directo por horizonte h ∈ {1, 2, 3}.

    Entrenamiento: 2015-01 → 2022-12 (O3 sin datos de nov 2021 a dic 2022)
    Validación:    2023 (selección de modelo e hiperparámetros, calibración)
    Prueba:        2024 completo (el modelo final se reentrena con 2015–2023)

Uso:
    python modelo_o3.py --data data --output resultados_sp3
"""
from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from analisis_agu_marzo_2024 import configure_plotting
import carga_agu as ca

H = [1, 2, 3]
MALA = 0.090
SEED = 42
HCOL = {1: "#1F5F8B", 2: "#C8743B", 3: "#6B5BA7"}
INK, GREY = "#263A46", "#A3ADB3"
LABELS = {"O3_lag0": "O3 actual", "clim_obj": "Promedio histórico mes-hora", "hora_obj_cos": "Hora del día (cos)", "hora_obj_sin": "Hora del día (sen)",
          "O3_dif1": "Cambio de O3 en 1 h", "O3_dif3": "Cambio de O3 en 3 h", "WS": "Velocidad del viento", "ET_dif1": "Cambio de temperatura en 1 h",
          "O3_media12": "O3 media 12 h", "O3_media24": "O3 media 24 h", "O3_lag23": "O3 hace 23 h", "O3_lag22": "O3 hace 22 h",
          "O3_lag21": "O3 hace 21 h", "O3_lag20": "O3 hace 20 h", "O3_lag1": "O3 hace 1 h", "ET": "Temperatura", "RH": "Humedad"}


# ----------------------------------------------------------------- variables
def features(d: pd.DataFrame, clim: pd.DataFrame) -> pd.DataFrame:
    """Variables explicativas en el instante de emisión t (sin información futura)."""
    s = d.set_index("timestamp")
    o3 = s["O3"]
    X = pd.DataFrame(index=s.index)
    for k in range(24):
        X[f"O3_lag{k}"] = o3.shift(k)
    for w in (3, 6, 12, 24):
        X[f"O3_media{w}"] = o3.rolling(w, min_periods=max(2, w // 2)).mean()
    X["O3_max24"] = o3.rolling(24, min_periods=12).max()
    X["O3_dif1"] = o3 - o3.shift(1)
    X["O3_dif3"] = o3 - o3.shift(3)
    for v in ("ET", "RH", "WS"):
        X[v] = s[v]
        X[f"{v}_dif1"] = s[v] - s[v].shift(1)
        X[f"{v}_media24"] = s[v].rolling(24, min_periods=12).mean()
    for k in (21, 22, 23):  # misma hora del día anterior que el objetivo (t+h-24)
        X[f"ET_lag{k}"] = s["ET"].shift(k)
    wd = np.deg2rad(s["WD"])
    X["WD_sin"], X["WD_cos"] = np.sin(wd), np.cos(wd)
    return X


def target_frame(d: pd.DataFrame, X: pd.DataFrame, clim: pd.DataFrame, h: int) -> pd.DataFrame:
    """Agrega objetivo O3(t+h) y variables de calendario de la hora objetivo."""
    s = d.set_index("timestamp")
    F = X.copy()
    tt = F.index + pd.Timedelta(hours=h)
    F["y"] = s["O3"].shift(-h)
    F["hora_obj_sin"], F["hora_obj_cos"] = np.sin(2 * np.pi * tt.hour / 24), np.cos(2 * np.pi * tt.hour / 24)
    F["mes_sin"], F["mes_cos"] = np.sin(2 * np.pi * (tt.month - 1) / 12), np.cos(2 * np.pi * (tt.month - 1) / 12)
    F["dia_semana"] = tt.dayofweek
    F["fin_semana"] = (tt.dayofweek >= 5).astype(int)
    F["clim_obj"] = [clim.loc[m, hh] for m, hh in zip(tt.month, tt.hour)]
    F["O3_mismahora_ayer"] = s["O3"].shift(24 - h)
    F["t_obj"] = tt
    F["persistencia"] = s["O3"]
    return F


def metrics(y, p) -> dict:
    return {"MAE": mean_absolute_error(y, p), "RMSE": float(np.sqrt(mean_squared_error(y, p))), "R2": r2_score(y, p), "sesgo": float(np.mean(p - y)), "n": int(len(y))}


def event_skill(y, p, thr=MALA) -> dict:
    """Detección de horas con O3 > 0.090 ppm (categoría Mala o peor)."""
    obs, pre = y > thr, p > thr
    hits = int((obs & pre).sum()); miss = int((obs & ~pre).sum()); fa = int((~obs & pre).sum())
    return {"eventos_obs": int(obs.sum()), "aciertos": hits, "omisiones": miss, "falsas_alarmas": fa,
            "POD": hits / max(1, hits + miss), "FAR": fa / max(1, hits + fa), "CSI": hits / max(1, hits + miss + fa)}


# ----------------------------------------------------------------- figuras
def save(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def fig_metrics(tab, out):
    """¿Qué modelo predice mejor y cómo se degrada con el horizonte?"""
    models = ["Persistencia", "Persistencia diaria", "Ridge (lineal)", "Gradient boosting"]
    cols = {"Persistencia": "#C9D1D6", "Persistencia diaria": "#A3ADB3", "Ridge (lineal)": "#7C93A3", "Gradient boosting": "#1F5F8B"}
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), gridspec_kw={"wspace": 0.32})
    w = 0.2
    for ax, m, lab in zip(axes, ["MAE", "RMSE", "R2"], ["MAE (ppb)", "RMSE (ppb)", "R²"]):
        for i, mod in enumerate(models):
            vals = [tab[(tab.modelo == mod) & (tab.h == h)][m].iloc[0] * (1000 if m != "R2" else 1) for h in H]
            ax.bar(np.arange(3) + (i - 1.5) * w, vals, width=w - 0.02, color=cols[mod], label=mod)
            if mod == "Gradient boosting":
                for x, v in zip(np.arange(3) + (i - 1.5) * w, vals):
                    ax.text(x, v, f"{v:.2f}" if m == "R2" else f"{v:.1f}", ha="center", va="bottom", fontsize=7, color=INK)
        ax.set_xticks(range(3), [f"+{h} h" for h in H])
        ax.set_title(lab, fontsize=10)
        ax.grid(axis="y")
        if m == "R2":
            ax.set_ylim(min(0, ax.get_ylim()[0]), 1)
    axes[0].legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.suptitle("Desempeño en el periodo de prueba (2024 completo)", fontsize=12, y=1.03)
    save(fig, out)


def fig_scatter(pred, out):
    """¿Qué tan cerca están las predicciones de lo observado y dónde se desvían?"""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.8), sharey=True, gridspec_kw={"wspace": 0.08})
    for ax, h in zip(axes, H):
        p = pred[pred.h == h]
        hb = ax.hexbin(p["y"] * 1000, p["gb"] * 1000, gridsize=45, cmap="Blues", mincnt=1, bins="log", extent=(0, 160, 0, 160))
        ax.plot([0, 160], [0, 160], color="#B86013", lw=1)
        ax.axvline(90, color="#8A7A21", ls=":", lw=0.8)
        ax.axhline(90, color="#8A7A21", ls=":", lw=0.8)
        r2 = r2_score(p["y"], p["gb"])
        ax.set_title(f"+{h} h · R² = {r2:.2f}", fontsize=10)
        ax.set_xlabel("O3 observado (ppb)")
        ax.text(150, 8, "sobreestima ↖\n↘ subestima", ha="right", fontsize=7, color="#4A5568")
    axes[0].set_ylabel("O3 predicho (ppb)")
    fig.colorbar(hb, ax=axes, fraction=0.02, pad=0.02).set_label("horas (escala log)")
    fig.suptitle("Observado vs. predicho, 2024 (línea: predicción perfecta; punteada: inicio de Mala)", fontsize=11, y=1.03)
    save(fig, out)


def fig_episode(pred, start, end, title, out):
    """¿Cómo se comporta el modelo durante un episodio de concentraciones altas?"""
    fig, axes = plt.subplots(3, 1, figsize=(10.5, 7), sharex=True, gridspec_kw={"hspace": 0.12})
    for ax, h in zip(axes, H):
        p = pred[(pred.h == h) & (pred.t_obj >= start) & (pred.t_obj < end)].sort_values("t_obj")
        ax.fill_between(p["t_obj"], p["q10"] * 1000, p["q90"] * 1000, color=HCOL[h], alpha=0.13, lw=0, label="Banda 80 %")
        ax.plot(p["t_obj"], p["y"] * 1000, color=INK, lw=1.6, label="Observado")
        ax.plot(p["t_obj"], p["gb"] * 1000, color=HCOL[h], lw=1.6, ls="--", label=f"Predicho +{h} h")
        over = p["gb"] - p["y"] > 0.010
        under = p["y"] - p["gb"] > 0.010
        ax.scatter(p.loc[over, "t_obj"], p.loc[over, "gb"] * 1000, marker="v", s=14, color="#B86013", zorder=5, label="Sobreestima > 10 ppb")
        ax.scatter(p.loc[under, "t_obj"], p.loc[under, "gb"] * 1000, marker="^", s=14, color="#2E7D4F", zorder=5, label="Subestima > 10 ppb")
        ax.axhline(90, color="#B86013", ls=":", lw=0.9)
        ax.set_ylabel("O3 (ppb)")
        ax.grid(axis="y")
        ax.legend(frameon=False, fontsize=7, ncol=5, loc="upper left")
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    axes[0].set_title(title, fontsize=11.5)
    save(fig, out)


def fig_errors(pred, out):
    """¿Cuándo y ante qué concentraciones se equivoca más el modelo?"""
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 3.7), gridspec_kw={"wspace": 0.33})
    bins = np.array([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 170]) / 1000
    for h in H:
        p = pred[pred.h == h].copy()
        p["e"] = (p["gb"] - p["y"]) * 1000
        p["b"] = pd.cut(p["y"], bins)
        g = p.groupby("b", observed=True).agg(x=("y", "median"), e=("e", "mean"), n=("e", "size"))
        g = g[g.n >= 30]
        axes[0].plot(g["x"] * 1000, g["e"], marker="o", ms=4, color=HCOL[h], label=f"+{h} h")
        hh = p.groupby(p["t_obj"].dt.hour)["e"].apply(lambda s: s.abs().mean())
        axes[1].plot(hh.index, hh.values, color=HCOL[h], lw=1.8, label=f"+{h} h")
        axes[2].hist(p["e"].clip(-40, 40), bins=60, histtype="step", lw=1.6, color=HCOL[h], density=True, label=f"+{h} h")
    axes[0].axhline(0, color="#4A5568", lw=0.8)
    axes[0].axvline(90, color="#8A7A21", ls=":", lw=0.8)
    axes[0].set_xlabel("O3 observado (ppb)"); axes[0].set_ylabel("Error medio (predicho − observado, ppb)")
    axes[0].set_title("Sesgo según concentración", fontsize=10)
    axes[1].set_xlabel("Hora del día (objetivo)"); axes[1].set_ylabel("MAE (ppb)"); axes[1].set_xticks(range(0, 24, 4))
    axes[1].set_title("Error absoluto por hora", fontsize=10)
    axes[2].set_xlabel("Error (ppb)"); axes[2].set_ylabel("Densidad")
    axes[2].set_title("Distribución del error", fontsize=10)
    for ax in axes:
        ax.grid(axis="y")
    axes[1].legend(frameon=False, fontsize=8)
    fig.suptitle("Comportamiento del error del modelo, 2024", fontsize=12, y=1.03)
    save(fig, out)


def fig_importance(imp, out):
    """¿Qué información usa el modelo para predecir?"""
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 4.2), gridspec_kw={"wspace": 0.9})
    for ax, h in zip(axes, H):
        t = imp[imp.h == h].nlargest(10, "importancia").iloc[::-1]
        ax.barh([LABELS.get(v, v) for v in t["variable"]], t["importancia"] * 1000, color=HCOL[h])
        ax.set_title(f"+{h} h", fontsize=10)
        ax.set_xlabel("Aumento del MAE al permutar (ppb)")
        ax.tick_params(axis="y", labelsize=7.5)
        ax.grid(axis="x")
    fig.suptitle("Importancia por permutación (validación 2023)", fontsize=12, y=1.02)
    save(fig, out)


def fig_monthly_error(pred, out):
    """¿En qué meses de 2024 el modelo fue más o menos confiable?"""
    fig, ax = plt.subplots(figsize=(10, 3.2))
    for h in H:
        p = pred[pred.h == h]
        g = p.groupby(p["t_obj"].dt.month).apply(lambda q: mean_absolute_error(q["y"], q["gb"]) * 1000)
        ax.plot(g.index, g.values, marker="o", color=HCOL[h], lw=1.8, label=f"+{h} h")
    ax.set_xticks(range(1, 13), ["Ene", "Feb", "Mar", "Abr", "May", "Jun", "Jul", "Ago", "Sep", "Oct", "Nov", "Dic"])
    ax.set_ylabel("MAE (ppb)")
    ax.grid(axis="y")
    ax.legend(frameon=False, ncol=3)
    ax.set_title("Error absoluto medio por mes, 2024", fontsize=12)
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
    dd_dir.mkdir(parents=True, exist_ok=True); fig_dir.mkdir(parents=True, exist_ok=True)
    configure_plotting()

    d = ca.load(Path(args.data), Path(args.cache))
    year = d.set_index("timestamp")["year"]
    # Climatología mes-hora calculada SÓLO con años de entrenamiento (evita fuga de información).
    clim_train = d[d["year"] <= 2022].pivot_table(index="month", columns="hour", values="O3", aggfunc="mean")
    clim_full = d[d["year"] <= 2023].pivot_table(index="month", columns="hour", values="O3", aggfunc="mean")
    X_base = features(d, clim_train)

    frames = {}
    for h in H:
        F = target_frame(d, X_base, clim_train, h)
        F["year"] = year
        frames[h] = F[F["persistencia"].notna() & F["y"].notna()]
    feat_cols = [c for c in frames[1].columns if c not in ("y", "t_obj", "persistencia", "year")]
    feat_nomet = [c for c in feat_cols if not any(c.startswith(v) for v in ("ET", "RH", "WS", "WD"))]
    feat_nows = [c for c in feat_cols if not c.startswith("WS") and not c.startswith("WD")]

    # ------------------------------------------- selección de hiperparámetros (validación 2023)
    grid = list(itertools.product([0.05, 0.1], [31, 63], [40, 120], [0.0, 1.0]))
    val_rows, best = [], {}
    for h in H:
        F = frames[h]; tr, va = F[F.year <= 2022], F[F.year == 2023]
        scores = []
        for lr, leaves, msl, l2 in grid:
            m = HistGradientBoostingRegressor(learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=msl, l2_regularization=l2,
                                              max_iter=1500, early_stopping=True, validation_fraction=0.1, n_iter_no_change=40, random_state=SEED)
            m.fit(tr[feat_cols], tr["y"])
            scores.append((mean_absolute_error(va["y"], m.predict(va[feat_cols])), (lr, leaves, msl, l2), m.n_iter_))
        scores.sort(key=lambda s: s[0])
        best[h] = scores[0]
        for sc, prm, it in scores:
            val_rows.append({"h": h, "learning_rate": prm[0], "max_leaf_nodes": prm[1], "min_samples_leaf": prm[2], "l2": prm[3], "iteraciones": it, "MAE_validacion": sc})
    pd.DataFrame(val_rows).to_csv(dd_dir / "busqueda_hiperparametros.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------- comparación en validación 2023 (modelos y ablación)
    def hgb(prm, n_iter=None):
        lr, leaves, msl, l2 = prm
        return HistGradientBoostingRegressor(learning_rate=lr, max_leaf_nodes=leaves, min_samples_leaf=msl, l2_regularization=l2,
                                             max_iter=n_iter or 1500, early_stopping=n_iter is None, validation_fraction=0.1, n_iter_no_change=40, random_state=SEED)
    def ridge():
        return make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), Ridge(alpha=1.0))

    val_tab, imp_rows = [], []
    for h in H:
        F = frames[h]; tr, va = F[F.year <= 2022], F[F.year == 2023]
        prm, iters = best[h][1], best[h][2]
        cand = {
            "Persistencia": va["persistencia"].values,
            "Persistencia diaria": va["O3_mismahora_ayer"].fillna(va["persistencia"]).values,
            "Ridge (lineal)": ridge().fit(tr[feat_cols], tr["y"]).predict(va[feat_cols]),
        }
        gb = hgb(prm, iters).fit(tr[feat_cols], tr["y"])
        cand["Gradient boosting"] = gb.predict(va[feat_cols])
        cand["GB sin meteorología"] = hgb(prm, iters).fit(tr[feat_nomet], tr["y"]).predict(va[feat_nomet])
        cand["GB sin viento"] = hgb(prm, iters).fit(tr[feat_nows], tr["y"]).predict(va[feat_nows])
        for k, p in cand.items():
            val_tab.append({"h": h, "modelo": k, **metrics(va["y"].values, p)})
        # Importancia por permutación sobre una muestra de validación.
        sample = va.sample(min(4000, len(va)), random_state=SEED)
        pi = permutation_importance(gb, sample[feat_cols], sample["y"], scoring="neg_mean_absolute_error", n_repeats=4, random_state=SEED, n_jobs=1)
        for c, v in zip(feat_cols, pi.importances_mean):
            imp_rows.append({"h": h, "variable": c, "importancia": v})
    val_tab = pd.DataFrame(val_tab)
    imp = pd.DataFrame(imp_rows)
    val_tab.to_csv(dd_dir / "metricas_validacion_2023.csv", index=False, encoding="utf-8-sig")
    imp.to_csv(dd_dir / "importancia_variables.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------- modelo final: reentrenar 2015–2023, probar en 2024
    # Climatología recalculada con 2015–2023 (sigue sin usar 2024).
    X_full = features(d, clim_full)
    test_tab, preds, events, cover = [], [], [], []
    final_models = {}
    for h in H:
        F = target_frame(d, X_full, clim_full, h); F["year"] = year
        F = F[F["persistencia"].notna() & F["y"].notna()]
        tr, te = F[F.year <= 2023], F[F.year == 2024]
        prm, iters = best[h][1], best[h][2]
        n_final = int(iters * 1.1)  # más datos de entrenamiento: 10 % más iteraciones que en validación
        gb = hgb(prm, n_final).fit(tr[feat_cols], tr["y"])
        final_models[h] = gb
        q = {}
        for a in (0.1, 0.9):
            qm = HistGradientBoostingRegressor(loss="quantile", quantile=a, learning_rate=prm[0], max_leaf_nodes=prm[1], min_samples_leaf=prm[2],
                                               l2_regularization=prm[3], max_iter=n_final, early_stopping=False, random_state=SEED)
            q[a] = qm.fit(tr[feat_cols], tr["y"]).predict(te[feat_cols])
        cand = {
            "Persistencia": te["persistencia"].values,
            "Persistencia diaria": te["O3_mismahora_ayer"].fillna(te["persistencia"]).values,
            "Ridge (lineal)": ridge().fit(tr[feat_cols], tr["y"]).predict(te[feat_cols]),
            "Gradient boosting": np.clip(gb.predict(te[feat_cols]), 0, None),
        }
        for k, p in cand.items():
            test_tab.append({"h": h, "modelo": k, **metrics(te["y"].values, p)})
            events.append({"h": h, "modelo": k, **event_skill(te["y"].values, p)})
        lo, hi = np.minimum(q[0.1], q[0.9]), np.maximum(q[0.1], q[0.9])
        cover.append({"h": h, "cobertura_banda_80": float(np.mean((te["y"].values >= lo) & (te["y"].values <= hi))), "ancho_medio_ppm": float(np.mean(hi - lo))})
        preds.append(pd.DataFrame({"h": h, "t_emision": te.index, "t_obj": te["t_obj"].values, "y": te["y"].values,
                                   "gb": cand["Gradient boosting"], "q10": np.clip(lo, 0, None), "q90": hi,
                                   "persistencia": te["persistencia"].values, "ridge": cand["Ridge (lineal)"]}))
    test_tab = pd.DataFrame(test_tab); events = pd.DataFrame(events); cover = pd.DataFrame(cover)
    pred = pd.concat(preds, ignore_index=True)
    test_tab.to_csv(dd_dir / "metricas_prueba_2024.csv", index=False, encoding="utf-8-sig")
    events.to_csv(dd_dir / "deteccion_mala_2024.csv", index=False, encoding="utf-8-sig")
    cover.to_csv(dd_dir / "cobertura_banda_2024.csv", index=False, encoding="utf-8-sig")
    pred.round(5).to_csv(dd_dir / "predicciones_2024.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------- pronóstico más allá de los datos (después del último dato)
    last_t = d.loc[d["O3"].notna(), "timestamp"].max()
    future = []
    for h in H:
        F = target_frame(d, X_full, clim_full, h)
        row = F.loc[[last_t], feat_cols]
        future.append({"h": h, "t_emision": str(last_t), "t_obj": str(last_t + pd.Timedelta(hours=h)), "O3_predicho": round(float(max(0, final_models[h].predict(row)[0])), 4)})
    (dd_dir / "pronostico_futuro.json").write_text(json.dumps({"ultimo_dato": str(last_t), "O3_ultimo": float(d.set_index("timestamp").loc[last_t, "O3"]), "pronostico": future}, ensure_ascii=False, indent=1), encoding="utf-8")

    summary = {
        "hiperparametros": {h: {"learning_rate": best[h][1][0], "max_leaf_nodes": best[h][1][1], "min_samples_leaf": best[h][1][2], "l2": best[h][1][3], "iteraciones_validacion": int(best[h][2])} for h in H},
        "n_variables": len(feat_cols), "variables": feat_cols,
        "n_entrenamiento_final": {h: int(((frames[h].year <= 2023)).sum()) for h in H},
    }
    (dd_dir / "modelo_resumen.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    fig_metrics(test_tab, fig_dir / "M01_metricas_modelos.png")
    fig_scatter(pred, fig_dir / "M02_observado_vs_predicho.png")
    fig_episode(pred, "2024-05-26", "2024-06-05", "Episodio 27 may – 3 jun 2024: observado vs. predicho a +1, +2 y +3 h", fig_dir / "M03_episodio_mayo_junio.png")
    fig_episode(pred, "2024-02-19", "2024-02-29", "Episodio 21–27 feb 2024 (máximo del periodo, 0.157 ppm)", fig_dir / "M04_episodio_febrero.png")
    fig_errors(pred, fig_dir / "M05_comportamiento_error.png")
    fig_importance(imp, fig_dir / "M06_importancia_variables.png")
    fig_monthly_error(pred, fig_dir / "M07_error_mensual.png")

    pd.set_option("display.width", 200)
    print(val_tab.pivot_table(index="modelo", columns="h", values=["MAE", "RMSE", "R2"]).round(4))
    print(test_tab.pivot_table(index="modelo", columns="h", values=["MAE", "RMSE", "R2", "sesgo"]).round(4))
    print(events[events.modelo == "Gradient boosting"].round(2).to_string())
    print(cover.round(3).to_string())
    print(summary["hiperparametros"])
    print((dd_dir / "pronostico_futuro.json").read_text())


if __name__ == "__main__":
    main()
