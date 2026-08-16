import pandas as pd
import os
import joblib
import shap
import matplotlib.pyplot as plt


def main():
    print("Loading model and data...")
    pipeline = joblib.load("models/final_pipeline.joblib")

    df = pd.read_csv("data/processed/features.csv")
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(by=["City", "Date"]).reset_index(drop=True)

    # Reconstruct test set
    test_frames = []
    for city, group in df.groupby("City"):
        split_idx = int(len(group) * 0.8)
        test_frames.append(group.iloc[split_idx:])

    test_df = pd.concat(test_frames, ignore_index=True)

    X_test = test_df.drop(columns=["Date", "Target_AQI"])

    # The pipeline has a preprocessor and a regressor
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["regressor"]

    # Transform data
    X_test_transformed = preprocessor.transform(X_test)

    # Get feature names from preprocessor
    num_cols = preprocessor.transformers_[0][2]
    cat_cols = preprocessor.transformers_[1][1].get_feature_names_out(
        preprocessor.transformers_[1][2]
    )
    feature_names = list(num_cols) + list(cat_cols)

    # Initialize SHAP explainer
    print("Computing SHAP values...")
    explainer = shap.TreeExplainer(model)

    # For speed and clarity in global plot, we can take a sample of test set if it's too large, but 1500 rows is fine.
    shap_values = explainer(X_test_transformed)
    shap_values.feature_names = feature_names

    os.makedirs("experiments/plots", exist_ok=True)

    # Summary plot
    plt.figure()
    shap.summary_plot(
        shap_values, X_test_transformed, feature_names=feature_names, show=False
    )
    plt.savefig("experiments/plots/shap_summary.png", bbox_inches="tight")
    plt.close()

    # Waterfall plot for 2 specific predictions
    for i in [0, 100]:
        plt.figure()
        shap.plots.waterfall(shap_values[i], show=False)
        plt.savefig(f"experiments/plots/shap_waterfall_{i}.png", bbox_inches="tight")
        plt.close()

    print("SHAP analysis complete. Plots saved in experiments/plots/")


if __name__ == "__main__":
    main()
