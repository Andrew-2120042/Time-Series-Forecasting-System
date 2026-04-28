"""
FastAPI REST service for the beverage sales forecasting system.

All endpoints for /forecast/{state} read from pre-computed forecasts.json
(no live training).  The /forecast/{state}/model/{model_name} endpoint
retrains the requested model on demand — note that ARIMA may take 2-5
minutes per state.

Run with:
    uvicorn api.main:app --reload
"""

import io
import json
import logging
import os
import sys
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")  # non-interactive backend — safe for server use
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response

# Ensure the project root is on sys.path when uvicorn runs from any cwd
_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Beverage Sales Forecasting API",
    description=(
        "8-week ahead US state-level beverage sales forecasts. "
        "Run `python train.py` first to generate the model artefacts."
    ),
    version="1.0.0",
)

_MODELS_DIR = _ROOT / "models"
_DATA_PATH = _ROOT / "data" / "Forecasting_Case-_Study.xlsx"
_FORECASTS_PATH = _MODELS_DIR / "forecasts.json"
_RESULTS_PATH = _MODELS_DIR / "model_selection_results.json"

VALID_MODELS = {"arima", "prophet", "xgboost", "lstm"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _require_artefacts() -> None:
    """Raise a 503 if the training artefacts haven't been generated yet."""
    if not _FORECASTS_PATH.exists() or not _RESULTS_PATH.exists():
        raise HTTPException(
            status_code=503,
            detail=(
                "Model artefacts not found. "
                "Please run `python train.py` from the project root first."
            ),
        )


def _load_forecasts() -> Dict[str, Any]:
    with open(_FORECASTS_PATH) as fh:
        return json.load(fh)


def _load_results() -> Dict[str, Any]:
    with open(_RESULTS_PATH) as fh:
        return json.load(fh)


def _find_state(mapping: Dict[str, Any], state: str) -> str:
    """Case-insensitive key lookup; raises 404 if not found."""
    key = next((k for k in mapping if k.lower() == state.lower()), None)
    if key is None:
        raise HTTPException(
            status_code=404,
            detail=f"State '{state}' not found. GET /states for the full list.",
        )
    return key


# ---------------------------------------------------------------------------
# Startup
# ---------------------------------------------------------------------------

@app.on_event("startup")
async def startup_event() -> None:
    if _FORECASTS_PATH.exists() and _RESULTS_PATH.exists():
        logger.info("Forecasting API started — artefacts found.")
    else:
        logger.warning(
            "Model artefacts not found. "
            "Run `python train.py` before serving real traffic."
        )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get("/health", summary="Health check")
def health() -> Dict[str, str]:
    """Return service status."""
    return {"status": "ok", "message": "Forecasting API is running"}


@app.get("/states", summary="List all available states")
def get_states() -> Dict[str, List[str]]:
    """Return alphabetically sorted list of all 43 states with forecasts."""
    _require_artefacts()
    forecasts = _load_forecasts()
    return {"states": sorted(forecasts.keys())}


@app.get("/models", summary="Model distribution and per-state best models")
def get_models() -> Dict[str, Any]:
    """Return model distribution across states and per-state best-model info."""
    _require_artefacts()
    results = _load_results()

    distribution: Dict[str, int] = {}
    states_info: Dict[str, Any] = {}

    for state, data in results.items():
        best = data["best_model"]
        distribution[best] = distribution.get(best, 0) + 1
        states_info[state] = {
            "best_model": best,
            "mae": data["scores"][best]["mae"],
        }

    return {
        "total_states": len(results),
        "model_distribution": distribution,
        "states": states_info,
    }


@app.get("/forecast/{state}", summary="Get 8-week forecast using best model")
def get_forecast(state: str) -> Dict[str, Any]:
    """Return the pre-computed 8-week forecast for the requested state.

    State name lookup is case-insensitive.

    Returns 404 if the state is not found.
    """
    _require_artefacts()
    forecasts = _load_forecasts()
    state_key = _find_state(forecasts, state)
    data = forecasts[state_key]

    return {
        "state": state_key,
        "best_model": data["best_model"],
        "forecast_weeks": len(data["predictions"]),
        "predictions": data["predictions"],
    }


@app.get(
    "/forecast/{state}/model/{model_name}",
    summary="Get 8-week forecast using a specific model",
)
def get_forecast_by_model(state: str, model_name: str) -> Dict[str, Any]:
    """Force a specific model for the 8-week forecast.

    This endpoint retrains the chosen model on demand.
    **ARIMA may take 2–5 minutes** per request due to seasonal auto-search.

    Args:
        state:      US state name (case-insensitive).
        model_name: One of ``arima``, ``prophet``, ``xgboost``, ``lstm``.

    Returns 400 for an invalid model name, 404 if the state is not found.
    """
    _require_artefacts()

    if model_name.lower() not in VALID_MODELS:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Invalid model '{model_name}'. "
                f"Valid options: {sorted(VALID_MODELS)}"
            ),
        )

    results = _load_results()
    state_key = _find_state(results, state)

    from src.data_preprocessing import load_and_preprocess
    from src.forecaster import forecast_state

    try:
        state_data = load_and_preprocess(str(_DATA_PATH))
    except Exception as exc:
        raise HTTPException(
            status_code=500, detail=f"Failed to load data: {exc}"
        )

    if state_key not in state_data:
        raise HTTPException(
            status_code=404, detail=f"Data for '{state_key}' could not be loaded."
        )

    try:
        predictions = forecast_state(
            state_key, state_data[state_key], model_name.lower()
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Forecasting failed for {state_key} with {model_name}: {exc}",
        )

    return {
        "state": state_key,
        "best_model": model_name.lower(),
        "forecast_weeks": len(predictions),
        "predictions": predictions,
    }


@app.get(
    "/forecast/{state}/plot",
    summary="PNG chart — last 52 weeks of history + 8-week forecast",
    response_class=Response,
)
def get_forecast_plot(state: str) -> Response:
    """Return a PNG chart showing historical sales and the 8-week forecast.

    Only the last 52 weeks of historical data are shown so the forecast
    window is clearly visible.  State lookup is case-insensitive.

    Returns 404 if the state is not found.
    """
    _require_artefacts()
    forecasts = _load_forecasts()
    state_key = _find_state(forecasts, state)

    # --- historical data ---
    from src.data_preprocessing import load_and_preprocess

    state_data = load_and_preprocess(str(_DATA_PATH))
    hist_df = state_data[state_key].copy()
    hist_df["ds"] = pd.to_datetime(hist_df["ds"])
    hist_df = hist_df.sort_values("ds").tail(52)  # last 52 weeks only

    # --- forecast data ---
    preds = forecasts[state_key]["predictions"]
    best_model = forecasts[state_key]["best_model"]
    fc_dates = pd.to_datetime([p["date"] for p in preds])
    fc_values = [p["forecast"] for p in preds]

    # --- plot ---
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(hist_df["ds"], hist_df["y"], color="#1f77b4", linewidth=2,
            label="Historical Sales")
    ax.plot(fc_dates, fc_values, color="#ff7f0e", linewidth=2,
            linestyle="--", marker="o", markersize=4, label="Forecast")

    # vertical separator at the boundary
    cutoff = hist_df["ds"].iloc[-1]
    ax.axvline(cutoff, color="#666666", linewidth=1, linestyle="--")

    ax.set_title(
        f"{state_key} — Beverage Sales Forecast (Next 8 Weeks)",
        fontsize=14, fontweight="bold", pad=12,
    )
    ax.set_xlabel("Date", fontsize=11)
    ax.set_ylabel("Sales", fontsize=11)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{x:,.0f}"))
    ax.legend(loc="upper left", fontsize=10)
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png", dpi=130)
    plt.close(fig)
    buf.seek(0)

    return Response(content=buf.getvalue(), media_type="image/png")
