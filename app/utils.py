import json
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt
import os


def load_model():
    return joblib.load("models/final_pipeline.joblib")


def load_schema():
    with open("models/feature_schema.json", "r") as f:
        return json.load(f)


def load_data():
    df = pd.read_csv("data/processed/features.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def load_experiments_log():
    if os.path.exists("experiments/experiments_log.csv"):
        return pd.read_csv("experiments/experiments_log.csv")
    return pd.DataFrame()


def generate_shap_waterfall(pipeline, df_sample):
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["regressor"]

    # Process the single sample
    X_transformed = preprocessor.transform(df_sample)

    # Get feature names
    num_cols = preprocessor.transformers_[0][2]
    cat_cols = preprocessor.transformers_[1][1].get_feature_names_out(
        preprocessor.transformers_[1][2]
    )
    feature_names = list(num_cols) + list(cat_cols)

    # Initialize SHAP explainer
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_transformed)
    shap_values.feature_names = feature_names

    fig, ax = plt.subplots(figsize=(10, 6))
    shap.plots.waterfall(shap_values[0], show=False)
    plt.tight_layout()
    return fig
