"""Carga y validación común de la estación Águilas (AGU), 2015–2024 (Sprint 3).

Reutiliza las funciones normativas del Sprint 1 (analisis_agu_marzo_2024.py):
NowCast de 12 h, factores de ajuste, redondeo e intervalos de la NOM-172-SEMARNAT-2023.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from analisis_agu_marzo_2024 import ADJUSTMENT_FACTOR, category_o3, category_pm10, category_pm25, nowcast, round_half_up

YEARS = list(range(2015, 2025))
POLL = ["O3", "PM10", "PM2.5", "NO2", "CO"]
MET = ["ET", "RH", "WS", "WD", "PP"]


def load(data_dir: Path, cache: Path | None = None) -> pd.DataFrame:
    """Lee BD_<año>.xlsx (hoja Data), filtra AGU y valida continuidad horaria."""
    if cache is not None and cache.exists():
        return pd.read_pickle(cache)
    frames = []
    for year in YEARS:
        df = pd.read_excel(data_dir / f"BD_{year}.xlsx", sheet_name="Data")
        df.columns = [str(c).strip() for c in df.columns]
        df = df[df["STATION"].astype(str).str.strip().eq("AGU")].copy()
        df["timestamp"] = pd.to_datetime(df["DATE"], errors="coerce")
        df = df[df["timestamp"].dt.year.eq(year)]
        for col in POLL + MET:
            df[col] = pd.to_numeric(df[col], errors="coerce") if col in df else np.nan
        frames.append(df[["timestamp", "HOUR"] + POLL + MET])
    data = pd.concat(frames).sort_values("timestamp").reset_index(drop=True)
    expected = pd.date_range(f"{YEARS[0]}-01-01", f"{YEARS[-1]}-12-31 23:00", freq="h")
    if data["timestamp"].duplicated().any():
        raise ValueError("Marcas de tiempo duplicadas en AGU.")
    if len(data) != len(expected) or not data["timestamp"].eq(expected).all():
        raise ValueError("La serie horaria 2015–2024 no es completa y consecutiva.")
    if not (data["timestamp"].dt.hour == data["HOUR"]).all():
        raise ValueError("HOUR no coincide con la hora de DATE.")
    data = validate(data)
    if cache is not None:
        data.to_pickle(cache)
    return data


def validate(data: pd.DataFrame) -> pd.DataFrame:
    """Reglas de validación con evidencia física; ningún faltante se imputa."""
    d = data.copy()
    d.loc[d["RH"] > 100, "RH"] = np.nan
    # RH sin ciclo diario (sensor detenido): oscilación diaria < 8 puntos con >= 18 h de dato.
    day = d["timestamp"].dt.normalize()
    rng = d.groupby(day)["RH"].transform(lambda s: s.max() - s.min() if s.notna().sum() >= 18 else np.nan)
    d["flag_RH_sin_ciclo"] = rng < 8
    d.loc[d["flag_RH_sin_ciclo"], "RH"] = np.nan
    # Precipitación no confiable en todo el periodo (totales imposibles en 2015, casi nulos en 2017–2020,
    # ceros continuos en temporada de lluvias de 2023): se excluye del análisis.
    d["PP_original"] = d["PP"]
    d["PP"] = np.nan
    d["year"] = d["timestamp"].dt.year
    d["month"] = d["timestamp"].dt.month
    d["hour"] = d["timestamp"].dt.hour
    d["date"] = day
    return d


def add_categories(d: pd.DataFrame) -> pd.DataFrame:
    """Categorías horarias por contaminante (NowCast continuo para partículas)."""
    d = d.copy()
    d["PM10_NowCast"], _, _ = nowcast(d["PM10"], ADJUSTMENT_FACTOR["PM10"])
    d["PM2.5_NowCast"], _, _ = nowcast(d["PM2.5"], ADJUSTMENT_FACTOR["PM2.5"])
    d["cat_O3_h"] = d["O3"].map(category_o3)
    d["cat_PM10_h"] = d["PM10_NowCast"].map(category_pm10)
    d["cat_PM25_h"] = d["PM2.5_NowCast"].map(category_pm25)
    return d


def daily(d: pd.DataFrame) -> pd.DataFrame:
    """Indicadores diarios con suficiencia de 18 h (75 %), como en el Sprint 2."""
    g = d.groupby("date")
    out = pd.DataFrame({
        "n_O3": g["O3"].count(), "n_PM10": g["PM10"].count(), "n_PM25": g["PM2.5"].count(),
        "O3_max": g["O3"].max(), "PM10_24h": g["PM10"].mean(), "PM25_24h": g["PM2.5"].mean(),
        "ET_max": g["ET"].max(), "ET_media": g["ET"].mean(), "RH_media": g["RH"].mean(), "WS_media": g["WS"].mean(),
        "n_ET": g["ET"].count(),
    })
    out.loc[out["n_O3"] < 18, "O3_max"] = np.nan
    out.loc[out["n_PM10"] < 18, "PM10_24h"] = np.nan
    out.loc[out["n_PM25"] < 18, "PM25_24h"] = np.nan
    out.loc[out["n_ET"] < 18, ["ET_max", "ET_media"]] = np.nan
    out["O3_max"] = out["O3_max"].map(lambda v: round_half_up(v, 3))
    out["PM10_24h"] = out["PM10_24h"].map(lambda v: round_half_up(v, 0))
    out["PM25_24h"] = out["PM25_24h"].map(lambda v: round_half_up(v, 0))
    out["cat_O3"] = out["O3_max"].map(category_o3)
    out["cat_PM10"] = out["PM10_24h"].map(category_pm10)
    out["cat_PM25"] = out["PM25_24h"].map(category_pm25)
    out = out.reset_index()
    out["year"] = out["date"].dt.year
    out["month"] = out["date"].dt.month
    return out
