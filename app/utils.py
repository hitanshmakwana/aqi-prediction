import json
import os
import joblib
import pandas as pd
import shap
import matplotlib.pyplot as plt

# Resolve all paths relative to the repo root, regardless of where the
# script is invoked from (local, Streamlit Cloud, etc.)
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_model():
    return joblib.load(os.path.join(REPO_ROOT, "models", "final_pipeline.joblib"))


def load_schema():
    with open(os.path.join(REPO_ROOT, "models", "feature_schema.json"), "r") as f:
        return json.load(f)


def load_data():
    path = os.path.join(REPO_ROOT, "data", "processed", "features.csv")
    df = pd.read_csv(path)
    df["Date"] = pd.to_datetime(df["Date"])
    return df


def load_experiments_log():
    path = os.path.join(REPO_ROOT, "experiments", "experiments_log.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    return pd.DataFrame()


def generate_shap_waterfall(pipeline, df_sample):
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["regressor"]

    X_transformed = preprocessor.transform(df_sample)

    num_cols = preprocessor.transformers_[0][2]
    cat_cols = preprocessor.transformers_[1][1].get_feature_names_out(
        preprocessor.transformers_[1][2]
    )
    feature_names = list(num_cols) + list(cat_cols)

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X_transformed)
    shap_values.feature_names = feature_names

    fig, ax = plt.subplots(figsize=(10, 6))
    shap.plots.waterfall(shap_values[0], show=False)
    plt.tight_layout()
    return fig
