import streamlit as st
import plotly.express as px
import sys
import os

# Ensure we can import utils
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
import utils

st.set_page_config(page_title="AQI Forecaster", layout="wide")

st.title("Air Quality Index (AQI) Forecaster for Indian Cities")

st.markdown("""
## About this Project
This project predicts **next-day AQI** (time t+1) for Indian cities using historical pollutant readings and engineered time features up to time t. 

**Why this framing? (Avoiding Target Leakage)**
Many amateur projects on this dataset attempt to predict same-day AQI using same-day pollutant sub-indices (PM2.5, NO2, etc.). However, AQI is explicitly *calculated* via a formula from these exact sub-indices by the CPCB. Predicting AQI from its formula inputs is reverse-engineering, leading to artificial ~0.99 R² scores (target leakage).

By shifting the target to **next-day AQI**, we reframe this as a genuine time-series forecasting problem, which is both technically rigorous and practically useful. 
""")

st.divider()


# Load Data and Model
@st.cache_resource
def get_model():
    return utils.load_model()


@st.cache_data
def get_data():
    return utils.load_data()


@st.cache_data
def get_logs():
    return utils.load_experiments_log()


try:
    model = get_model()
    df = get_data()
    logs_df = get_logs()
except Exception as e:
    st.error(
        f"Failed to load necessary files. Ensure you have run the training scripts. Error: {e}"
    )
    st.stop()

# --- 1. Historical Trends ---
st.header("1. Historical AQI Trends")
cities = df["City"].unique().tolist()
selected_city = st.selectbox("Select a City:", cities)

city_data = df[df["City"] == selected_city].copy()

fig = px.line(
    city_data,
    x="Date",
    y="AQI",
    title=f"Historical AQI for {selected_city}",
    labels={"AQI": "Air Quality Index"},
)
st.plotly_chart(fig, use_container_width=True)

st.divider()

# --- 2. Forecast Panel ---
st.header("2. Next-Day AQI Forecast")
st.markdown(
    "Select a historical date to see what the model would predict for the *following* day."
)

# Select a specific date for prediction
# We need dates where we have both features and a valid Target_AQI
available_dates = city_data["Date"].dt.date.tolist()
selected_date = st.selectbox("Select a Date:", available_dates)

if st.button("Generate Forecast"):
    # Extract the row for this date
    # Format selected_date back to datetime for comparison
    target_row = city_data[city_data["Date"].dt.date == selected_date].iloc[0:1]

    actual_next_day_aqi = target_row["Target_AQI"].values[0]

    # We need to drop Date and Target_AQI for prediction
    features = target_row.drop(columns=["Date", "Target_AQI"])

    pred_aqi = model.predict(features)[0]

    st.subheader("Forecast Results")
    col1, col2, col3 = st.columns(3)
    col1.metric("Date (t)", str(selected_date))
    col2.metric("Predicted Next-Day AQI (t+1)", f"{pred_aqi:.2f}")
    col3.metric("Actual Next-Day AQI (t+1)", f"{actual_next_day_aqi:.2f}")

    error = abs(pred_aqi - actual_next_day_aqi)
    st.write(f"Absolute Error: **{error:.2f}**")

    # SHAP Explanation
    st.subheader("Why did the model predict this? (SHAP Explanation)")
    with st.spinner("Generating SHAP waterfall plot..."):
        fig_shap = utils.generate_shap_waterfall(model, features)
        st.pyplot(fig_shap)

st.divider()

# --- 3. Model Comparison ---
st.header("3. Model Performance Comparison")
st.markdown(
    "Metrics evaluated on the hold-out chronological test set (last 20% of the timeline)."
)

if not logs_df.empty:
    st.dataframe(
        logs_df[["model_name", "rmse", "mae", "r2"]].sort_values(
            by="r2", ascending=False
        ),
        use_container_width=True,
    )
else:
    st.info("No experiment logs found.")
