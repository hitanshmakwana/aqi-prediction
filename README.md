# Air Quality Index (AQI) Prediction in India

## Objective
This project builds a regression pipeline to predict **next-day AQI** for major Indian cities using historical pollutant readings and engineered time features. The project compares classical ML models and culminates in a deployed Streamlit demo.

## Target Leakage Warning & Framing
A critical design decision in this project is the target framing.
The `AQI` column in this dataset is **not an independent measurement** — it is calculated by the CPCB using a formula based on sub-indices of pollutant columns (PM2.5, PM10, NO2, etc.).

**We do NOT build a model that predicts same-day AQI from same-day pollutant readings.** Doing so would be target leakage, as the model would essentially reverse-engineer a known formula, producing artificially near-perfect R² scores (~0.99), which is an immediate red flag to any technically literate interviewer.

**Our Framing:** We predict **AQI at time t+1** using only features available **up to time t**:
- Lagged AQI and PM2.5 values (t-1, t-2, t-7)
- Rolling statistics (3-day, 7-day mean/std) of past readings
- Time-based features (cyclical month/day of week, Indian season indicator)

This frames the problem as genuine **time-series forecasting**, not formula reconstruction.

---

## Data & Cities Chosen

**Dataset:** "Air Quality Data in India (2015–2020)" from Kaggle (`city_day.csv`).
- Raw: **29,531 rows**, 26 cities, daily granularity, 2015–2020.
- After cleaning and feature engineering: **7,675 rows** across 4 selected cities.

We evaluated AQI data completeness across all 26 cities and selected the **top 4 by AQI completeness**:

| City | AQI Completeness | Data Span |
|---|---|---|
| **Delhi** | 99.5% | 2015–2020 |
| **Bengaluru** | 95.1% | 2015–2020 |
| **Chennai** | ~94% | 2015–2020 |
| **Hyderabad** | ~94% | 2015–2020 |

---

## Feature Engineering

Per city, per date (target = **next-day AQI**):
- **Lag features:** `AQI_lag_1`, `AQI_lag_2`, `AQI_lag_7`, `PM2.5_lag_1`
- **Rolling statistics:** 3-day and 7-day rolling mean and std of AQI
- **Cyclical time encoding:** `month_sin/cos`, `dayofweek_sin/cos`
- **Season indicator:** Winter/Summer/Monsoon/Post-Monsoon (India-specific)
- **City encoding:** OneHotEncoded in the sklearn pipeline

All same-day sub-pollutant columns were explicitly dropped to prevent leakage.

---

## Train/Test Split — Chronological (Non-Random)

Random splitting on time-series data leaks future information. We use a strict **chronological 80/20 split per city**:

| City | Train Range | Train Rows | Test Range | Test Rows |
|---|---|---|---|---|
| Delhi | 2015-01-08 → 2019-05-27 | 1,600 | 2019-05-28 → 2020-06-30 | 400 |
| Bengaluru | 2015-03-28 → 2019-06-18 | 1,509 | 2019-06-19 → 2020-06-30 | 378 |
| Chennai | 2015-03-31 → 2019-06-17 | 1,516 | 2019-06-18 → 2020-06-30 | 379 |
| Hyderabad | 2015-04-08 → 2019-06-17 | 1,514 | 2019-06-18 → 2020-06-30 | 379 |
| **Total** | | **6,139** | | **1,536** |

Hyperparameter tuning used `TimeSeriesSplit` (3-fold), not standard k-fold.

---

## Results — All Models

| Model | RMSE | MAE | R² |
|---|---|---|---|
| Naive Persistence (baseline) | 28.14 | 16.62 | 0.883 |
| Mean Baseline | 91.88 | 77.70 | −0.244 |
| Linear Regression | 24.75 | 16.01 | 0.910 |
| Ridge Regression | 24.76 | 16.01 | 0.910 |
| SVR (RBF) | 37.79 | 22.01 | 0.789 |
| Decision Tree | 37.05 | 23.70 | 0.798 |
| **Random Forest** | **23.63** | **14.94** | **0.918** |
| XGBoost | 25.47 | 16.17 | 0.904 |
| **XGBoost (Tuned — Final)** | **23.70** | **14.83** | **0.917** |

Best model: **XGBoost (Tuned)** with `n_estimators=300, max_depth=3, learning_rate=0.05`.
13.8% RMSE improvement over the naive persistence baseline (28.14 → 23.70).

All results are traceable to `experiments/experiments_log.csv`.

---

## Interpretability (SHAP)
- Global SHAP summary plot generated on the 1,536-sample test set.
- Individual waterfall plots for specific predictions included in the Streamlit app.
- Top drivers: `AQI_lag_1`, `AQI_roll_mean_7`, `AQI_roll_std_3`.

---

## How to Run Locally

```bash
python -m venv .venv
.\.venv\Scripts\activate   # Windows
pip install -r requirements.txt

python src/data_prep.py
python src/features.py
python src/train.py
python src/interpret.py

streamlit run app/streamlit_app.py
```

Place `city_day.csv` in `data/raw/` before running.

---

## Live Deployment
🔗 **https://aqi-prediction-b2s2vczff5ojfdxzxzr5ac.streamlit.app/**

Deployed on Streamlit Community Cloud — no setup required, open in browser.
