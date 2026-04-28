"""
Streamlit dashboard for the Beverage Sales Forecasting System.

Reads pre-computed results from:
  models/model_selection_results.json
  models/forecasts.json

Fetches live forecast charts from the FastAPI service at localhost:8000.

Run with:
    streamlit run app.py
"""

import json
import os
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

st.set_page_config(
    page_title="Beverage Sales Forecasting Dashboard",
    page_icon="📈",
    layout="wide",
)

_ROOT = Path(__file__).resolve().parent
_RESULTS_PATH = _ROOT / "models" / "model_selection_results.json"
_FORECASTS_PATH = _ROOT / "models" / "forecasts.json"
_API_BASE = "http://localhost:8000"

# ---------------------------------------------------------------------------
# Data loaders
# ---------------------------------------------------------------------------

@st.cache_data
def load_results() -> dict:
    with open(_RESULTS_PATH) as fh:
        return json.load(fh)


@st.cache_data
def load_forecasts() -> dict:
    with open(_FORECASTS_PATH) as fh:
        return json.load(fh)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

with st.sidebar:
    st.title("🗺️ State Selector")
    st.divider()

    results = load_results()
    forecasts = load_forecasts()
    states = sorted(results.keys())

    selected_state = st.selectbox("Select a state", states)

    st.divider()
    st.caption("API running at localhost:8000")

# ---------------------------------------------------------------------------
# Pull data for selected state
# ---------------------------------------------------------------------------

state_result = results.get(selected_state, {})
state_forecast = forecasts.get(selected_state, {})

best_model = state_result.get("best_model", "—")
scores = state_result.get("scores", {})
mae_value = scores.get(best_model, {}).get("mae", 0)
predictions = state_forecast.get("predictions", [])

# ---------------------------------------------------------------------------
# SECTION 1 — Header + metrics
# ---------------------------------------------------------------------------

st.header(selected_state)

col1, col2, col3 = st.columns(3)
col1.metric("Best Model", best_model.upper())
col2.metric("MAE", f"${mae_value:,.0f}")
col3.metric("Forecast Horizon", "8 Weeks")

st.divider()

# ---------------------------------------------------------------------------
# SECTION 2 — Forecast chart (fetched from API)
# ---------------------------------------------------------------------------

st.subheader("📈 Forecast Chart")

plot_url = f"{_API_BASE}/forecast/{selected_state}/plot"
try:
    resp = requests.get(plot_url, timeout=15)
    if resp.status_code == 200:
        st.image(
            resp.content,
            caption="Last 52 weeks of historical sales + 8-week forecast",
            use_container_width=True,
        )
    else:
        st.warning("⚠️ Start the API first: uvicorn api.main:app --reload")
except requests.exceptions.ConnectionError:
    st.warning("⚠️ Start the API first: uvicorn api.main:app --reload")

st.divider()

# ---------------------------------------------------------------------------
# SECTION 3 — Two columns: forecast table + model competition
# ---------------------------------------------------------------------------

left_col, right_col = st.columns(2)

# --- Left: 8-week forecast table ---
with left_col:
    st.subheader("📊 8-Week Forecast Data")

    if not predictions:
        st.error("No forecast data for this state")
    else:
        fc_df = pd.DataFrame(predictions).rename(
            columns={"date": "Date", "forecast": "Forecasted Sales"}
        )
        fc_df["Forecasted Sales"] = fc_df["Forecasted Sales"].astype(int)
        st.dataframe(
            fc_df.style.format({"Forecasted Sales": "{:,}"}),
            use_container_width=True,
            hide_index=True,
        )

# --- Right: model competition table ---
with right_col:
    st.subheader("🏆 Model Competition Results")

    if not scores:
        st.error("No model scores for this state")
    else:
        comp_df = pd.DataFrame(
            [
                {"Model": model, "MAE": int(s["mae"]), "RMSE": int(s["rmse"])}
                for model, s in scores.items()
            ]
        ).sort_values("MAE").reset_index(drop=True)

        def _highlight_winner(row):
            """Green background for the row with the lowest MAE (first row after sort)."""
            if row.name == 0:
                return ["background-color: #d4edda; color: #155724"] * len(row)
            return [""] * len(row)

        styled = (
            comp_df.style
            .apply(_highlight_winner, axis=1)
            .format({"MAE": "{:,}", "RMSE": "{:,}"})
        )
        st.dataframe(styled, use_container_width=True, hide_index=True)

st.divider()

# ---------------------------------------------------------------------------
# SECTION 4 — Footer
# ---------------------------------------------------------------------------

st.caption(
    "Models: ARIMA · Prophet · XGBoost · LSTM  |  "
    "Data: 2019–2023  |  Forecast: Dec 2023 → Jan 2024"
)
