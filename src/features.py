import pandas as pd
import numpy as np
import os


def create_features(input_path, output_path):
    print("Loading cleaned data from:", input_path)
    df = pd.read_csv(input_path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(by=["City", "Date"]).reset_index(drop=True)

    featured_frames = []

    for city, group in df.groupby("City"):
        # Sort just in case
        group = group.sort_values(by="Date")

        # We want to predict Next Day AQI
        group["Target_AQI"] = group["AQI"].shift(-1)

        # Lag features
        group["AQI_lag_1"] = group["AQI"].shift(1)
        group["AQI_lag_2"] = group["AQI"].shift(2)
        group["AQI_lag_7"] = group["AQI"].shift(7)

        # PM2.5 lags
        group["PM2.5_lag_1"] = group["PM2.5"].shift(1)

        # Rolling stats (includes current day 't')
        # rolling(3).mean() for row 't' is mean of 't', 't-1', 't-2'
        group["AQI_roll_mean_3"] = group["AQI"].rolling(window=3).mean()
        group["AQI_roll_std_3"] = group["AQI"].rolling(window=3).std()
        group["AQI_roll_mean_7"] = group["AQI"].rolling(window=7).mean()
        group["AQI_roll_std_7"] = group["AQI"].rolling(window=7).std()

        # Cyclical time encoding
        group["Month"] = group["Date"].dt.month
        group["DayOfWeek"] = group["Date"].dt.dayofweek

        group["month_sin"] = np.sin(2 * np.pi * group["Month"] / 12.0)
        group["month_cos"] = np.cos(2 * np.pi * group["Month"] / 12.0)

        group["dayofweek_sin"] = np.sin(2 * np.pi * group["DayOfWeek"] / 7.0)
        group["dayofweek_cos"] = np.cos(2 * np.pi * group["DayOfWeek"] / 7.0)

        # Season Indicator for India
        # Winter: Dec-Feb (12, 1, 2)
        # Summer: Mar-May (3, 4, 5)
        # Monsoon: Jun-Sep (6, 7, 8, 9)
        # Post-Monsoon: Oct-Nov (10, 11)
        conditions = [
            group["Month"].isin([12, 1, 2]),
            group["Month"].isin([3, 4, 5]),
            group["Month"].isin([6, 7, 8, 9]),
            group["Month"].isin([10, 11]),
        ]
        choices = ["Winter", "Summer", "Monsoon", "Post-Monsoon"]
        group["Season"] = np.select(conditions, choices, default="Unknown")

        featured_frames.append(group)

    final_df = pd.concat(featured_frames, ignore_index=True)

    # Drop rows with NaN (these will be the first few days of each city where lags/rolling are undefined,
    # and the last day of each city where Target_AQI is undefined)
    print(f"Shape before dropping NaNs: {final_df.shape}")
    final_df = final_df.dropna(
        subset=[
            "Target_AQI",
            "AQI_lag_1",
            "AQI_lag_2",
            "AQI_lag_7",
            "AQI_roll_mean_3",
            "AQI_roll_std_3",
            "AQI_roll_mean_7",
            "AQI_roll_std_7",
            "PM2.5_lag_1",
        ]
    )
    print(f"Shape after dropping NaNs: {final_df.shape}")

    # Drop original pollutant sub-indices to explicitly PREVENT leakage
    leakage_cols = [
        "PM10",
        "NO",
        "NO2",
        "NOx",
        "NH3",
        "CO",
        "SO2",
        "O3",
        "Benzene",
        "Toluene",
        "Xylene",
        "AQI_Bucket",
    ]
    final_df = final_df.drop(
        columns=[col for col in leakage_cols if col in final_df.columns]
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    final_df.to_csv(output_path, index=False)
    print("Feature engineering complete. Saved to", output_path)


if __name__ == "__main__":
    create_features("data/processed/cleaned.csv", "data/processed/features.csv")
