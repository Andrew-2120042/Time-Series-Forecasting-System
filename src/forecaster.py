"""
Forecaster: retrains the best-selected model on the full series and
generates an 8-week ahead forecast.

Pre-computed forecasts are persisted to models/forecasts.json so the
REST API can serve them without any live training.
"""

import json
import logging
import os
from typing import Any, Dict, List

import pandas as pd

logger = logging.getLogger(__name__)

FORECAST_WEEKS: int = 8
_VALID_MODELS = {"arima", "prophet", "xgboost", "lstm"}


def _get_registry() -> dict:
    """Lazy import of model classes so this module can be imported without all ML libs."""
    from src.models.arima_model import ARIMAModel
    from src.models.lstm_model import LSTMModel
    from src.models.prophet_model import ProphetModel
    from src.models.xgboost_model import XGBoostModel

    return {
        "arima": ARIMAModel,
        "prophet": ProphetModel,
        "xgboost": XGBoostModel,
        "lstm": LSTMModel,
    }


def _validate_model_name(name: str) -> None:
    if name not in _VALID_MODELS:
        raise ValueError(
            f"Unknown model '{name}'. Valid options: {sorted(_VALID_MODELS)}"
        )


def forecast_state(
    state: str,
    state_df: pd.DataFrame,
    model_name: str,
    n_weeks: int = FORECAST_WEEKS,
) -> List[Dict[str, Any]]:
    """Retrain *model_name* on the full series and forecast *n_weeks* ahead.

    Args:
        state:      State name (used for logging).
        state_df:   Full [ds, y] DataFrame for the state.
        model_name: One of 'arima', 'prophet', 'xgboost', 'lstm'.
        n_weeks:    Number of future weekly periods.

    Returns:
        List of dicts: [{"date": "YYYY-MM-DD", "forecast": <float>}, ...]
    """
    _validate_model_name(model_name)
    logger.info(f"Forecasting {state} with {model_name} ({n_weeks} weeks)")

    model = _get_registry()[model_name]()
    raw_preds = model.fit_and_forecast(state_df, n_weeks)

    last_date: pd.Timestamp = state_df["ds"].max()
    future_dates = pd.date_range(
        start=last_date + pd.Timedelta(weeks=1), periods=n_weeks, freq="W"
    )

    return [
        {"date": d.strftime("%Y-%m-%d"), "forecast": round(float(p), 2)}
        for d, p in zip(future_dates, raw_preds)
    ]


def generate_all_forecasts(
    state_data: Dict[str, pd.DataFrame],
    model_results: Dict[str, Any],
    output_path: str = "models/forecasts.json",
    n_weeks: int = FORECAST_WEEKS,
) -> Dict[str, Any]:
    """Generate forecasts for every state using its best model.

    Retrains on the full dataset (train + val) for maximum accuracy.

    Args:
        state_data:    Output of load_and_preprocess().
        model_results: Output of select_models_for_all_states().
        output_path:   Path to write forecasts.json.
        n_weeks:       Forecast horizon in weeks.

    Returns:
        Dict mapping state → {"best_model": ..., "predictions": [...]}.
    """
    all_forecasts: Dict[str, Any] = {}

    for state in sorted(state_data):
        if state not in model_results:
            logger.warning(f"No model results for {state} — skipping")
            continue

        best_model = model_results[state]["best_model"]
        try:
            preds = forecast_state(state, state_data[state], best_model, n_weeks)
            all_forecasts[state] = {"best_model": best_model, "predictions": preds}
        except Exception as exc:
            logger.error(f"Forecast failed for {state}: {exc}")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as fh:
        json.dump(all_forecasts, fh, indent=2)

    logger.info(f"Saved forecasts → {output_path}")
    return all_forecasts


def forecast_single_state(
    state: str,
    state_data: Dict[str, pd.DataFrame],
    model_results: Dict[str, Any],
    forecasts_path: str = "models/forecasts.json",
    n_weeks: int = FORECAST_WEEKS,
) -> List[Dict[str, Any]]:
    """Re-run forecast for one state and update forecasts.json in-place.

    Useful for refreshing a single state without retraining everything.

    Args:
        state:          Target state name.
        state_data:     Full preprocessed state data dict.
        model_results:  Loaded model_selection_results dict.
        forecasts_path: Path to the existing forecasts JSON to update.
        n_weeks:        Forecast horizon.

    Returns:
        List of forecast dicts for the requested state.
    """
    if state not in state_data:
        raise ValueError(f"State '{state}' not found in state_data")

    best_model = model_results[state]["best_model"]
    preds = forecast_state(state, state_data[state], best_model, n_weeks)

    # Load existing forecasts and patch
    if os.path.exists(forecasts_path):
        with open(forecasts_path) as fh:
            existing = json.load(fh)
    else:
        existing = {}

    existing[state] = {"best_model": best_model, "predictions": preds}

    with open(forecasts_path, "w") as fh:
        json.dump(existing, fh, indent=2)

    logger.info(f"Updated forecast for {state} in {forecasts_path}")
    return preds


def load_forecasts(path: str = "models/forecasts.json") -> Dict[str, Any]:
    """Load pre-computed forecasts from JSON.

    Args:
        path: Path to forecasts.json.

    Returns:
        Forecasts dict.
    """
    with open(path) as fh:
        return json.load(fh)


def load_model_results(path: str = "models/model_selection_results.json") -> Dict[str, Any]:
    """Load model selection results from JSON.

    Args:
        path: Path to model_selection_results.json.

    Returns:
        Model results dict.
    """
    with open(path) as fh:
        return json.load(fh)
