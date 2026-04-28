"""
Feature engineering for the XGBoost (and any tree-based) model.

All features are computed without data leakage: rolling statistics
use shift(1) so they depend only on values strictly before the
current timestep.
"""

import logging
from typing import Tuple

import holidays
import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

VAL_WEEKS = 8

FEATURE_COLS = [
    "lag_1",
    "lag_4",
    "lag_8",
    "rolling_mean_4",
    "rolling_mean_8",
    "rolling_std_4",
    "day_of_week",
    "month",
    "week_of_year",
    "holiday_flag",
]

_US_HOLIDAYS = holidays.US()


def _week_has_holiday(date: pd.Timestamp) -> int:
    """Return 1 if any day in the 7-day week starting at *date* is a US federal holiday."""
    return int(any((date + pd.Timedelta(days=i)) in _US_HOLIDAYS for i in range(7)))


def create_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add lag, rolling, and calendar features to a weekly [ds, y] DataFrame.

    All lag and rolling features are computed on *past* values only (no leakage).
    NaN rows introduced by the window operations are dropped.

    Args:
        df: DataFrame with columns [ds, y], sorted by date.

    Returns:
        Feature-enriched DataFrame with FEATURE_COLS appended; NaN rows removed.
    """
    d = df.copy().sort_values("ds").reset_index(drop=True)

    # Lag features (weekly lags)
    d["lag_1"] = d["y"].shift(1)
    d["lag_4"] = d["y"].shift(4)
    d["lag_8"] = d["y"].shift(8)

    # Rolling statistics — shift(1) ensures we only look at past values
    past = d["y"].shift(1)
    d["rolling_mean_4"] = past.rolling(4).mean()
    d["rolling_mean_8"] = past.rolling(8).mean()
    d["rolling_std_4"] = past.rolling(4).std()

    # Calendar features
    d["day_of_week"] = d["ds"].dt.dayofweek
    d["month"] = d["ds"].dt.month
    d["week_of_year"] = d["ds"].dt.isocalendar().week.astype(int)

    # Holiday flag for the week containing each date
    d["holiday_flag"] = d["ds"].apply(_week_has_holiday)

    d = d.dropna().reset_index(drop=True)
    return d


def train_val_split(
    df: pd.DataFrame, val_weeks: int = VAL_WEEKS
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Time-ordered split: last *val_weeks* rows become the validation set.

    Args:
        df: Feature DataFrame (output of create_features).
        val_weeks: Number of most-recent rows held out.

    Returns:
        (train_df, val_df) — no shuffling, strict chronological order.
    """
    train = df.iloc[:-val_weeks].copy().reset_index(drop=True)
    val = df.iloc[-val_weeks:].copy().reset_index(drop=True)
    return train, val


def build_future_feature_row(
    history_y: list,
    future_date: pd.Timestamp,
) -> pd.DataFrame:
    """Build a single-row feature DataFrame for a future date during recursive forecasting.

    Args:
        history_y: List of all y values known so far (most-recent last).
        future_date: The date to forecast.

    Returns:
        Single-row DataFrame with FEATURE_COLS ready for model.predict().
    """
    n = len(history_y)

    lag_1 = history_y[-1]
    lag_4 = history_y[-4] if n >= 4 else history_y[0]
    lag_8 = history_y[-8] if n >= 8 else history_y[0]

    window4 = history_y[-4:] if n >= 4 else history_y
    window8 = history_y[-8:] if n >= 8 else history_y

    rolling_mean_4 = float(np.mean(window4))
    rolling_mean_8 = float(np.mean(window8))
    rolling_std_4 = float(np.std(window4)) if len(window4) > 1 else 0.0

    row = {
        "lag_1": lag_1,
        "lag_4": lag_4,
        "lag_8": lag_8,
        "rolling_mean_4": rolling_mean_4,
        "rolling_mean_8": rolling_mean_8,
        "rolling_std_4": rolling_std_4,
        "day_of_week": future_date.dayofweek,
        "month": future_date.month,
        "week_of_year": int(future_date.isocalendar()[1]),
        "holiday_flag": _week_has_holiday(future_date),
    }
    return pd.DataFrame([row])
