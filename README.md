# Sprint 3 · Estación Águilas (AGU): análisis histórico 2015–2024 y predicción de O3

## Ejecución
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python historico_10_anios.py --data data --output resultados_sp3     # análisis histórico y figuras H01–H09
python modelo_o3.py --data data --output resultados_sp3              # modelo +1/+2/+3 h, métricas y figuras M01–M07 (~5 min)
python exportar_dashboard.py --output resultados_sp3                 # sprint3_data.json para el dashboard
```
La primera ejecución crea `agu_validado.pkl` (caché de la carga validada).

## Módulos
- `carga_agu.py`: carga los 10 archivos, valida continuidad (87 672 h) y aplica las reglas de calidad.
- `analisis_agu_marzo_2024.py`: funciones normativas del Sprint 1 (NOM-172-SEMARNAT-2023), reutilizadas sin cambios.
- `historico_10_anios.py`: disponibilidad, tendencias (Theil–Sen, Mann–Kendall), periodos críticos, categorías, eventos y meteorología.
- `modelo_o3.py`: gradient boosting (HistGradientBoostingRegressor) directo por horizonte; comparación con persistencia,
  persistencia diaria y Ridge; entrenamiento 2015–2022, validación 2023, prueba 2024; banda 80 % por cuantiles.
- `exportar_dashboard.py`: datos para el dashboard final (repositorio Web_Sprint1, carpeta `Sprint_3`).

## Decisiones principales
- Años comparables: ≥ 75 % de días con indicador válido (≥ 18 h). O3: 8 de 10 años (sin 2021 y 2022).
- Humedad no válida en días sin ciclo diario (oscilación < 8 puntos) y > 100 %; precipitación excluida por inconsistente.
- La climatología mes-hora usada como variable se calcula sólo con años de entrenamiento (sin fuga de información).
- Semilla fija (42). Ningún faltante se imputa.

## Resultados (prueba 2024)
| Horizonte | MAE (ppm) | RMSE (ppm) | R² |
|---|---|---|---|
| +1 h | 0.0048 | 0.0067 | 0.928 |
| +2 h | 0.0069 | 0.0094 | 0.857 |
| +3 h | 0.0079 | 0.0106 | 0.815 |
# Sprint3
