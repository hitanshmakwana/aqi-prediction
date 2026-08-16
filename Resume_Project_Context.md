# Air Quality Index (AQI) Prediction in India - Project Context for Resume

This document contains all the necessary context, technical details, and design decisions for this project. Feed this directly into Claude to generate strong, technically rigorous resume points.

## 1. Project Overview & Objective
* **Goal:** Built a regression pipeline to predict **next-day AQI (Air Quality Index)** for major Indian cities.
* **Why it stands out:** Most amateur projects on this dataset commit *target leakage* by predicting same-day AQI using same-day pollutant sub-indices (PM2.5, NO2, etc.). Since AQI is mathematically derived from these exact sub-indices, this is just reverse-engineering a formula. This project correctly frames the problem as a **time-series forecasting task**, predicting AQI at time *t+1* using only features available up to time *t*.
* **End Product:** An end-to-end machine learning pipeline culminating in an interactive Streamlit web application.

## 2. Dataset & Data Processing
* **Dataset:** "Air Quality Data in India (2015–2020)" from Kaggle (~29,000+ daily records).
* **City Selection Strategy:** Instead of randomly pooling all cities, evaluated data coverage and selected 4 cities (Delhi, Bengaluru, Chennai, Hyderabad) that had >90% AQI completeness and the longest continuous date ranges.
* **Data Cleaning:**
  * Parsed dates and handled temporal sorting.
  * Forward-filled short gaps (≤3 days) due to temporal autocorrelation of pollution.
  * Dropped long missing stretches.
  * Handled outliers using domain-plausible range clipping (AQI between 0 and 500) rather than blindly removing extreme pollution events (like Diwali spikes) which represent genuine signal.

## 3. Feature Engineering
* **Lag Features:** Extracted historical pollutant and AQI values at *t-1*, *t-2*, and *t-7* days.
* **Rolling Statistics:** Computed 3-day and 7-day rolling means and standard deviations to capture recent pollution momentum.
* **Time Features:** 
  * **Cyclical Encoding:** Encoded months and days of the week using sine/cosine transformations (rather than one-hot encoding) to preserve the continuous, cyclical nature of time.
  * **Seasonal Indicators:** Added categorical features for seasons (winter, summer, monsoon, post-monsoon), recognizing that winter inversion effects significantly spike Indian pollution levels.

## 4. Modeling Strategy & Validation
* **Strict Validation Split:** Used a strict chronological split (first 80% train, last 20% test per city). Never used random splitting, which would leak future information into the training set.
* **Cross-Validation:** Tuned hyperparameters using `TimeSeriesSplit` rather than standard k-fold cross-validation.
* **Baselines:** Always compared models against strong, non-ML baselines:
  * *Naive Persistence Baseline* (Predicting tomorrow's AQI will be exactly the same as today's).
  * *Mean Baseline*.
* **Models Trained & Compared:** 
  * Linear Regression
  * Ridge Regression
  * Support Vector Regression (SVR - RBF kernel)
  * Decision Tree Regressor
  * Random Forest Regressor
  * Gradient Boosting (XGBoost)
* **Evaluation Metrics:** Evaluated models using RMSE, MAE, and R².
* **Experiment Tracking:** Logged every single experiment (hyperparameters, date ranges, metrics) into a structured CSV file (`experiments_log.csv`) for full reproducibility and traceability.

## 5. Interpretability & Explainability
* **SHAP Integration:** Used SHAP (SHapley Additive exPlanations) to crack open the "black box" of the best-performing tree models.
* Generated global summary plots for overall feature importance.
* Generated specific **waterfall/force plots** for individual predictions to explain exactly *why* the model predicted a specific AQI on a specific day (a key differentiator for interviews).

## 6. Deployment & Architecture
* **Web App:** Built and deployed an interactive dashboard using **Streamlit**.
* **Features:** 
  * Interactive historical trend charts using Plotly.
  * A forecast panel allowing users to select historical dates and see the model's next-day prediction vs. the actual recorded value.
  * Side-by-side SHAP waterfall plots explaining the live prediction.
  * Leaderboard of model performance.
* **Serialization:** Model pipelines and feature schemas were serialized using `joblib` and JSON to ensure the deployed app validates inputs against the exact schema used during training.
* **Environment:** Fully containerized virtual environment with `requirements.txt`.

## Key Technical Keywords for Resume:
Time-Series Forecasting, Target Leakage Prevention, XGBoost, Random Forest, Scikit-Learn, Pandas, Feature Engineering, Cyclical Time Encoding, TimeSeriesSplit, SHAP, Model Interpretability, Streamlit, Plotly, Python.
