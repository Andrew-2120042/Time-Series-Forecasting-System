"""
Model selection: trains all four models per state, evaluates on the
held-out validation window, picks the winner by lowest MAE, and
persists results to models/model_selection_results.json.
"""

import json
import logging
import os
from typing import Any, Dict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

VAL_WEEKS: int = 8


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


def _mae(actual: np.ndarray, predicted: list) -> float:
    return float(np.mean(np.abs(actual - np.array(predicted, dtype=float))))


def _rmse(actual: np.ndarray, predicted: list) -> float:
    return float(np.sqrt(np.mean((actual - np.array(predicted, dtype=float)) ** 2)))


def evaluate_state(
    state: str,
    df: pd.DataFrame,
    val_weeks: int = VAL_WEEKS,
) -> Dict[str, Any]:
    """Train all models for one state and return their validation scores.

    Any model that raises an exception is logged and skipped; if every
    model fails a RuntimeError is raised.

    Args:
        state:     State name (used only for logging).
        df:        Full [ds, y] DataFrame for the state.
        val_weeks: Number of most-recent weeks used as validation.

    Returns:
        Dict with keys ``best_model`` and ``scores`` in the format::

            {
                "best_model": "prophet",
                "scores": {
                    "arima":   {"mae": 123.4, "rmse": 145.6},
                    "prophet": {"mae":  98.2, "rmse": 112.3},
                    ...
                }
            }
    """
    train_df = df.iloc[:-val_weeks].copy().reset_index(drop=True)
    val_df = df.iloc[-val_weeks:].copy().reset_index(drop=True)
    val_y = val_df["y"].values

    scores: Dict[str, Dict[str, float]] = {}

    for model_name, ModelClass in _get_registry().items():
        try:
            model = ModelClass()
            preds = model.get_val_predictions(train_df, val_df)
            scores[model_name] = {
                "mae": round(_mae(val_y, preds), 2),
                "rmse": round(_rmse(val_y, preds), 2),
            }
            logger.debug(
                f"  {state}/{model_name}: MAE={scores[model_name]['mae']:,.0f}"
            )
        except Exception as exc:
            logger.warning(f"  {state}/{model_name} failed — {exc}")

    if not scores:
        raise RuntimeError(f"All models failed for state '{state}'")

    best_model = min(scores, key=lambda k: scores[k]["mae"])
    logger.info(
        f"{state}: best={best_model}  MAE={scores[best_model]['mae']:,.0f}"
    )
    return {"best_model": best_model, "scores": scores}


def select_models_for_all_states(
    state_data: Dict[str, pd.DataFrame],
    output_path: str = "models/model_selection_results.json",
    val_weeks: int = VAL_WEEKS,
) -> Dict[str, Any]:
    """Run evaluate_state for every state and persist results to JSON.

    Args:
        state_data:  Output of data_preprocessing.load_and_preprocess().
        output_path: File path for the JSON results file.
        val_weeks:   Validation window size (passed to evaluate_state).

    Returns:
        Full results dict (same content as the saved JSON).
    """
    results: Dict[str, Any] = {}

    for state, df in sorted(state_data.items()):
        try:
            results[state] = evaluate_state(state, df, val_weeks)
        except Exception as exc:
            logger.error(f"Skipping {state}: {exc}")

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as fh:
        json.dump(results, fh, indent=2)

    logger.info(f"Saved model selection results → {output_path}")
    return results
