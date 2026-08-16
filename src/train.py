import pandas as pd
import numpy as np
import os
import json
from datetime import datetime
import joblib

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.model_selection import TimeSeriesSplit, RandomizedSearchCV

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor


def evaluate_metrics(y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    return rmse, mae, r2


def log_experiment(
    log_path, model_name, hyperparams, train_dates, test_dates, rmse, mae, r2
):
    log_file = log_path

    entry = {
        "model_name": model_name,
        "hyperparameters": json.dumps(hyperparams),
        "train_date_range": train_dates,
        "test_date_range": test_dates,
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }

    df = pd.DataFrame([entry])
    if not os.path.exists(log_file):
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        df.to_csv(log_file, index=False)
    else:
        df.to_csv(log_file, mode="a", header=False, index=False)


def main():
    print("Loading features...")
    df = pd.read_csv("data/processed/features.csv")
    df["Date"] = pd.to_datetime(df["Date"])

    # Sort just to be absolutely sure
    df = df.sort_values(by=["City", "Date"]).reset_index(drop=True)

    # 1. Train/Test Split (Chronological per city)
    train_frames = []
    test_frames = []

    train_date_ranges = []
    test_date_ranges = []

    for city, group in df.groupby("City"):
        split_idx = int(len(group) * 0.8)  # 80-20 split
        train_group = group.iloc[:split_idx]
        test_group = group.iloc[split_idx:]

        train_frames.append(train_group)
        test_frames.append(test_group)

        train_date_ranges.append(
            f"{train_group['Date'].min().date()} to {train_group['Date'].max().date()}"
        )
        test_date_ranges.append(
            f"{test_group['Date'].min().date()} to {test_group['Date'].max().date()}"
        )

    train_df = pd.concat(train_frames, ignore_index=True)
    test_df = pd.concat(test_frames, ignore_index=True)

    train_dates_str = " | ".join(train_date_ranges)
    test_dates_str = " | ".join(test_date_ranges)

    print(f"Train size: {len(train_df)}, Test size: {len(test_df)}")

    target_col = "Target_AQI"
    # Drop Date and Target from features
    X_train = train_df.drop(columns=["Date", target_col])
    y_train = train_df[target_col]
    X_test = test_df.drop(columns=["Date", target_col])
    y_test = test_df[target_col]

    # Save feature schema
    schema = {
        "columns": list(X_train.columns),
        "dtypes": {col: str(X_train[col].dtype) for col in X_train.columns},
    }
    os.makedirs("models", exist_ok=True)
    with open("models/feature_schema.json", "w") as f:
        json.dump(schema, f, indent=4)

    log_path = "experiments/experiments_log.csv"

    # 2. Baselines
    # Naive Persistence: Predict Target_AQI = AQI (which is today's AQI)
    print("Evaluating Baselines...")
    naive_pred = X_test["AQI"]
    n_rmse, n_mae, n_r2 = evaluate_metrics(y_test, naive_pred)
    log_experiment(
        log_path,
        "Naive Persistence",
        {},
        train_dates_str,
        test_dates_str,
        n_rmse,
        n_mae,
        n_r2,
    )

    # Mean Baseline: Predict mean of training target
    mean_pred = np.full(len(y_test), y_train.mean())
    m_rmse, m_mae, m_r2 = evaluate_metrics(y_test, mean_pred)
    log_experiment(
        log_path,
        "Mean Baseline",
        {},
        train_dates_str,
        test_dates_str,
        m_rmse,
        m_mae,
        m_r2,
    )

    # 3. Models Setup
    categorical_cols = ["City", "Season"]
    numeric_cols = [col for col in X_train.columns if col not in categorical_cols]

    num_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="mean")),
            ("scaler", StandardScaler()),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", num_pipeline, numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ]
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Ridge Regression": Ridge(),
        "SVR": SVR(kernel="rbf"),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, random_state=42, n_jobs=-1
        ),
        "XGBoost": XGBRegressor(n_estimators=100, random_state=42, n_jobs=-1),
    }

    # 4. Train Models
    best_base_model_name = None
    best_base_r2 = -np.inf

    for name, model in models.items():
        print(f"Training {name}...")
        pipeline = Pipeline(
            steps=[("preprocessor", preprocessor), ("regressor", model)]
        )
        pipeline.fit(X_train, y_train)

        y_pred = pipeline.predict(X_test)
        rmse, mae, r2 = evaluate_metrics(y_test, y_pred)
        print(f"{name} -> RMSE: {rmse:.2f}, MAE: {mae:.2f}, R2: {r2:.3f}")

        log_experiment(
            log_path, name, {}, train_dates_str, test_dates_str, rmse, mae, r2
        )

        if r2 > best_base_r2:
            best_base_r2 = r2
            best_base_model_name = name

    print(f"\nBest Base Model: {best_base_model_name} (R2: {best_base_r2:.3f})")

    # 5. Hyperparameter Tuning
    # Let's tune XGBoost specifically as it's usually top performing and faster than RF to tune
    print("Tuning XGBoost with TimeSeriesSplit...")
    xgb_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", XGBRegressor(random_state=42, n_jobs=-1)),
        ]
    )

    param_distributions = {
        "regressor__n_estimators": [100, 200, 300],
        "regressor__max_depth": [3, 5, 7],
        "regressor__learning_rate": [0.01, 0.05, 0.1],
        "regressor__subsample": [0.8, 1.0],
        "regressor__colsample_bytree": [0.8, 1.0],
    }

    tscv = TimeSeriesSplit(n_splits=3)
    random_search = RandomizedSearchCV(
        xgb_pipeline,
        param_distributions=param_distributions,
        n_iter=10,
        cv=tscv,
        scoring="neg_mean_squared_error",
        random_state=42,
        n_jobs=-1,
    )

    random_search.fit(X_train, y_train)
    best_pipeline = random_search.best_estimator_
    best_params = random_search.best_params_

    print("Best params:", best_params)

    y_pred_tuned = best_pipeline.predict(X_test)
    tuned_rmse, tuned_mae, tuned_r2 = evaluate_metrics(y_test, y_pred_tuned)

    log_experiment(
        log_path,
        "XGBoost (Tuned)",
        best_params,
        train_dates_str,
        test_dates_str,
        tuned_rmse,
        tuned_mae,
        tuned_r2,
    )

    print(
        f"Tuned Model -> RMSE: {tuned_rmse:.2f}, MAE: {tuned_mae:.2f}, R2: {tuned_r2:.3f}"
    )

    # 6. Save final model
    joblib.dump(best_pipeline, "models/final_pipeline.joblib")
    print("Saved final_pipeline.joblib")


if __name__ == "__main__":
    main()
