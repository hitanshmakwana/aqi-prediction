# Air Quality Index (AQI) Prediction in India

## Objective
This project builds a regression pipeline to predict **next-day AQI** for major Indian cities using historical pollutant readings and engineered time features. The project compares classical ML models and culminates in a deployed Streamlit demo.

## Target Leakage Warning & Framing
A critical design decision in this project is the target framing. 
The `AQI` column in this dataset is **not an independent measurement** — it is calculated by the CPCB using a formula based on sub-indices of pollutant columns (PM2.5, PM10, NO2, etc.).

**We do NOT build a model that predicts same-day AQI from same-day pollutant readings.** Doing so would be target leakage, as the model would essentially reverse-engineer a known formula, producing artificially near-perfect R² scores.

**Our Framing:** We predict **AQI at time t+1** using only features available **up to time t**:
- Lagged AQI and PM2.5 values (t-1, t-2, t-7)
- Rolling statistics (3-day, 7-day mean/std) of past readings
- Time-based features (cyclical month/day of week, season)

This frames the problem as a genuine time-series forecasting task.

## Data & Cities Chosen
**Dataset:** "Air Quality Data in India (2015–2020)" from Kaggle.
We evaluated the data coverage of all cities to select those with the least missing AQI values and the longest continuous date ranges.

**Selected Cities:**
- Delhi
- Bengaluru
- Chennai
- Hyderabad

*These cities were selected because they demonstrated >90% AQI completeness and extensive historical data compared to others in the raw dataset.*

## Methodology
1. **Data Cleaning:** Gaps ≤3 days were forward-filled. Long missing stretches were dropped. Outliers were clipped to plausible domain ranges.
2. **Feature Engineering:** We generated lags, rolling stats, and cyclical time encodings. Same-day pollutant variables were explicitly dropped to prevent leakage.
3. **Train/Test Split:** We used a strict chronological split (first 80% train, last 20% test per city) to avoid future data leakage into the training set.
4. **Modeling:** We evaluated Naive Persistence and Mean Baselines against Linear Regression, Ridge, SVR, Decision Tree, Random Forest, and XGBoost. The best model was tuned using `TimeSeriesSplit`.

## Results
(Refer to the deployed Streamlit App or `experiments/experiments_log.csv` for the full results table).

## How to Run Locally

1. Create a virtual environment and install dependencies:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows: .\.venv\Scripts\activate
   pip install -r requirements.txt
   ```
2. Place the Kaggle dataset (`city_day.csv`) in `data/raw/`.
3. Run the data preparation and feature engineering scripts:
   ```bash
   python src/data_prep.py
   python src/features.py
   ```
4. Train the models and generate interpretability plots:
   ```bash
   python src/train.py
   python src/interpret.py
   ```
5. Run the Streamlit app:
   ```bash
   streamlit run app/streamlit_app.py
   ```
