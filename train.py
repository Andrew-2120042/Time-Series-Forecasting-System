"""
End-to-end training pipeline for the beverage sales forecasting system.

Usage:
    python train.py

Pipeline:
    1. Load and preprocess the Excel dataset
    2. For every state: train all four models, evaluate on an 8-week
       held-out validation window, pick the best by MAE
    3. Retrain the winning model on ALL data for each state
    4. Save model_selection_results.json and forecasts.json
    5. Print a summary table
"""

import json
import logging
import os
import sys
import time
from typing import Any, Dict

import numpy as np
from tqdm import tqdm

# Ensure imports resolve when run from the project root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.data_preprocessing import load_and_preprocess
from src.forecaster import generate_all_forecasts

logging.basicConfig(
    level=logging.WARNING,          # keep library chatter quiet
    format="%(levelname)s  %(name)s  %(message)s",
)
_log = logging.getLogger("train")
_log.setLevel(logging.INFO)

DATA_PATH = os.path.join("data", "Forecasting_Case-_Study.xlsx")
MODEL_RESULTS_PATH = os.path.join("models", "model_selection_results.json")
FORECASTS_PATH = os.path.join("models", "forecasts.json")
VAL_WEEKS = 8

def _get_registry() -> dict:
    """Lazy model imports — avoids loading TF/pmdarima at module parse time."""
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


def _train_state(state: str, state_data: dict) -> Dict[str, Any]:
    """Train all models for one state and return their validation scores."""
    df = state_data[state]
    train_df = df.iloc[:-VAL_WEEKS].copy().reset_index(drop=True)
    val_df = df.iloc[-VAL_WEEKS:].copy().reset_index(drop=True)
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
        except Exception as exc:
            tqdm.write(f"  ⚠  {state}/{model_name} — {exc}")

    if not scores:
        raise RuntimeError(f"All models failed for {state}")

    best = min(scores, key=lambda k: scores[k]["mae"])
    return {"best_model": best, "scores": scores}


def main() -> None:
    banner = "  BEVERAGE SALES FORECASTING SYSTEM — TRAINING PIPELINE  "
    print("\n" + "=" * len(banner))
    print(banner)
    print("=" * len(banner) + "\n")

    # ------------------------------------------------------------------ #
    # Step 1: Load data                                                    #
    # ------------------------------------------------------------------ #
    print("▶  Step 1 — Loading and preprocessing data …")
    t0 = time.time()
    state_data = load_and_preprocess(DATA_PATH)
    sample_len = next(iter(state_data.values())).shape[0]
    print(
        f"   {len(state_data)} states loaded  |  ~{sample_len} weekly records each  "
        f"({time.time() - t0:.1f}s)\n"
    )

    # ------------------------------------------------------------------ #
    # Step 2: Model selection                                              #
    # ------------------------------------------------------------------ #
    print("▶  Step 2 — Training & evaluating all four models per state …")
    print("   (ARIMA auto-search with m=52 is the slow step — ~1-3 min/state)\n")

    model_results: Dict[str, Any] = {}
    states = sorted(state_data.keys())

    for state in tqdm(states, desc="States", unit="state"):
        try:
            result = _train_state(state, state_data)
            model_results[state] = result
            best = result["best_model"]
            mae_val = result["scores"][best]["mae"]
            tqdm.write(f"   ✓  {state:<22}  best={best:<9}  MAE={mae_val:>14,.0f}")
        except Exception as exc:
            tqdm.write(f"   ✗  {state} — SKIPPED ({exc})")

    os.makedirs("models", exist_ok=True)
    with open(MODEL_RESULTS_PATH, "w") as fh:
        json.dump(model_results, fh, indent=2)
    print(f"\n   Saved → {MODEL_RESULTS_PATH}\n")

    # ------------------------------------------------------------------ #
    # Step 3: Generate 8-week forecasts                                    #
    # ------------------------------------------------------------------ #
    print("▶  Step 3 — Generating 8-week forecasts (retraining on full data) …\n")
    generate_all_forecasts(state_data, model_results, FORECASTS_PATH)
    print(f"   Saved → {FORECASTS_PATH}\n")

    # ------------------------------------------------------------------ #
    # Step 4: Summary table                                                #
    # ------------------------------------------------------------------ #
    print("=" * 60)
    print("  SUMMARY")
    print("=" * 60)
    print(f"{'State':<25} {'Best Model':<12} {'Val MAE':>14}  {'Val RMSE':>14}")
    print("-" * 67)

    for state in sorted(model_results.keys()):
        r = model_results[state]
        best = r["best_model"]
        mae_v = r["scores"][best]["mae"]
        rmse_v = r["scores"][best]["rmse"]
        print(f"{state:<25} {best:<12} {mae_v:>14,.2f}  {rmse_v:>14,.2f}")

    # Model distribution
    distribution: Dict[str, int] = {}
    for r in model_results.values():
        b = r["best_model"]
        distribution[b] = distribution.get(b, 0) + 1

    print("\nModel win distribution:")
    for model_name, count in sorted(distribution.items(), key=lambda x: -x[1]):
        bar = "█" * count
        print(f"  {model_name:<10} {count:>3}  {bar}")

    total_time = time.time() - t0
    print(
        f"\nTotal training time: {total_time / 60:.1f} min  "
        f"({total_time:.0f}s)\n"
        f"Run the API with:  uvicorn api.main:app --reload\n"
    )


if __name__ == "__main__":
    main()
