# Air Quality and Pollution Analysis of Indian Cities (MCA Sem III Mini Project)

Cleans CPCB air-quality data, ranks states and cities, studies trends/seasons, forecasts next-day AQI and serves it all in a Streamlit dashboard.

## Dataset (all real CPCB-derived data, 2015-01-01 -> 2026-11-22)
~490,000 daily city records, 337 cities, 27 of 28 states + 6 of 8 union territories (no stations in the sources for Goa, Lakshadweep, Dadra & Nagar Haveli and Daman & Diu).

| Period | Source | Kind |
|---|---|---|
| 2015-01 .. 2020-04 | Kaggle "Air Quality Data in India" (CPCB daily city data), 22 cities | official daily AQI + 12 pollutant concentrations |
| 2023-10 .. today | [athulvis/AQI_scraper](https://github.com/athulvis/AQI_scraper) - CPCB daily AQI bulletin, ~340 cities | official daily AQI + dominant pollutant |
| 2017 .. 2023-12 (gaps only) | [Vonter/india-cpcb-aqi](https://github.com/Vonter/india-cpcb-aqi) - CPCB hourly AQI per station, ODbL | **derived**: daily mean of hourly AQI |

The derived series fills the 2020-2023 gap and adds cities. On ~18,000 city-days where it overlaps the official bulletin it correlates 0.97 and differs by +1.7 AQI on average. The dashboard has a *Data source* filter to exclude it.
Priority per city-day: Kaggle > bulletin > derived. Pollutant concentrations (PM2.5, PM10, ...) exist only for the 2015-2020 file.
States for ~100 bulletin cities were assigned from the hourly dataset plus a manual list in `src/build_dataset.py` (`STATE_FIX`); city coordinates come from OpenStreetMap Nominatim (`src/geocode.py`), with state-centroid fallback.

## Run
```
pip install -r requirements.txt
# raw files (already in data/downloads/ and data/raw/ if you got the project with data)
python -m src.clean            # Kaggle file -> data/processed/city_day_clean.csv
python -m src.build_dataset    # combine all sources -> data/processed/aqi_daily_all.csv
python -m src.geocode          # only needed once (~6 min), writes data/city_coords.csv
python -m src.analysis         # figures + tables in reports/
python -m pytest -q tests
streamlit run app.py
```
To refresh with newer data, re-download `AQI.csv` from the scraper repo into `data/downloads/athulvis_AQI.csv` and rerun `build_dataset`.

## Modules -> files
| Synopsis module | File |
|---|---|
| 1 Acquisition | `data/raw/`, `data/downloads/` |
| 2 Preparation | `src/clean.py`, `src/build_dataset.py` (dedupe, ranges, name/state normalisation, source priority) |
| 3-5 EDA, comparison, trends | `src/analysis.py` -> `reports/` |
| 6 Forecasting | `src/forecast.py` (persistence and 7-day MA baselines, Linear Regression, Random Forest; chronological 80/20 split; holes longer than 5 days are never filled) |
| 7 Dashboard | `app.py` |
| 8 Testing | `tests/`, MAE/RMSE/R2 in `reports/forecast_metrics.csv` |

## Limits
- The bulletin source has holes, the largest 18 Jun - 5 Aug 2026; charts show them as breaks.
- Descriptive only: no claims about pollution sources. Forecasts are estimates.
- Number of reporting cities grows from 9 (2015) to ~320 (2026), so all-India yearly means are not like-for-like; compare same-city trends.
- AQI above 500 is treated as invalid and set to missing; AQI is never imputed.
- Dominant-pollutant text in the bulletin PDFs is sometimes garbled; those days are left blank rather than guessed.
