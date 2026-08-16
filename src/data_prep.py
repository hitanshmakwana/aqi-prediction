import pandas as pd
import os


def load_and_clean_data(input_path, output_path):
    print("Loading data from:", input_path)
    df = pd.read_csv(input_path)

    print(f"Original dataset shape: {df.shape}")

    # 1. Parse Date and sort
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(by=["City", "Date"]).reset_index(drop=True)

    # 2. Drop duplicates
    df = df.drop_duplicates()
    print(f"Shape after dropping duplicates: {df.shape}")

    # 3. Evaluate city data coverage
    # We want cities with least missing AQI and longest continuous date range.
    city_stats = []
    for city, group in df.groupby("City"):
        total_days = (group["Date"].max() - group["Date"].min()).days + 1
        actual_rows = len(group)
        missing_aqi = group["AQI"].isna().sum()
        missing_pm25 = group["PM2.5"].isna().sum()

        city_stats.append(
            {
                "City": city,
                "Start_Date": group["Date"].min(),
                "End_Date": group["Date"].max(),
                "Total_Days_Span": total_days,
                "Rows": actual_rows,
                "Missing_AQI": missing_aqi,
                "Missing_PM25": missing_pm25,
                "AQI_Completeness": 1 - (missing_aqi / actual_rows),
            }
        )

    stats_df = pd.DataFrame(city_stats)
    stats_df = stats_df.sort_values(by="AQI_Completeness", ascending=False)
    print("\nTop cities by AQI Completeness:")
    print(stats_df.head(10).to_string())

    # Selecting top 4 cities with good data
    # Candidates: Delhi, Bengaluru, Mumbai, Chennai (as per spec, let's verify if they are good)
    candidates = ["Delhi", "Bengaluru", "Mumbai", "Chennai", "Hyderabad"]
    selected_cities = (
        stats_df[stats_df["City"].isin(candidates)].head(4)["City"].tolist()
    )
    print(f"\nSelected cities: {selected_cities}")

    df_selected = df[df["City"].isin(selected_cities)].copy()

    cleaned_frames = []

    # 4. Handle missing values and outliers per city
    for city, group in df_selected.groupby("City"):
        # Forward fill short gaps (<= 3 days)
        # To do this correctly, we should first ensure we have a continuous date range
        # Let's reindex to have every single day between min and max date
        min_date = group["Date"].min()
        max_date = group["Date"].max()
        all_dates = pd.date_range(start=min_date, end=max_date, freq="D")

        group = group.set_index("Date").reindex(all_dates).reset_index()
        group = group.rename(columns={"index": "Date"})
        group["City"] = city  # Fill the City column for newly added rows

        # Forward fill up to 3 days limit
        group = group.ffill(limit=3)

        # 5. Drop segments with long missing stretches (if AQI is still NaN)
        group = group.dropna(subset=["AQI"])

        # 6. Handle outliers (domain clipping for AQI and PM2.5)
        # AQI is bounded [0, 500] in CPCB scale.
        # Actually it can go higher technically in "Severe+" but CPCB caps at 500 in many displays.
        # We will clip AQI to [0, 600] to be safe and PM2.5 to [0, 1000]
        group["AQI"] = group["AQI"].clip(lower=0, upper=800)
        group["PM2.5"] = group["PM2.5"].clip(lower=0, upper=1000)

        cleaned_frames.append(group)

    final_df = pd.concat(cleaned_frames, ignore_index=True)

    print(f"\nFinal cleaned dataset shape: {final_df.shape}")
    print("Saving to", output_path)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    final_df.to_csv(output_path, index=False)
    print("Data cleaning complete.")


if __name__ == "__main__":
    load_and_clean_data("data/raw/city_day.csv", "data/processed/cleaned.csv")
