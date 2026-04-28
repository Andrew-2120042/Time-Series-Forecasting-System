"""
Data loading and preprocessing for US state-level beverage sales.

Loads the Excel file, groups by state, resamples to a uniform weekly
frequency, fills missing values, and returns a clean {state: DataFrame}
mapping with Prophet-compatible [ds, y] columns.
"""

import logging
from typing import Dict

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def load_and_preprocess(filepath: str) -> Dict[str, pd.DataFrame]:
    """Load Excel file and return per-state weekly time series.

    Args:
        filepath: Path to the Excel workbook.

    Returns:
        Dict mapping state name to a DataFrame with columns [ds, y],
        resampled to weekly (Sunday) frequency and gap-filled.
    """
    logger.info(f"Loading data from {filepath}")
    raw = pd.read_excel(filepath)

    raw["Date"] = pd.to_datetime(raw["Date"])
    raw = raw.rename(columns={"Date": "ds", "Total": "y"})
    raw = raw.sort_values("ds")

    result: Dict[str, pd.DataFrame] = {}
    for state, group in raw.groupby("State"):
        state_df = (
            group[["ds", "y"]]
            .set_index("ds")
            .sort_index()
        )

        # Aggregate duplicate dates (same-week entries) then resample to strict weekly
        state_df = state_df.resample("W").mean()

        # Forward-fill gaps, then backward-fill any leading NaNs
        state_df = state_df.ffill().bfill()

        state_df = state_df.reset_index().rename(columns={"ds": "ds"})
        state_df.columns = ["ds", "y"]

        result[str(state)] = state_df
        logger.debug(f"  {state}: {len(state_df)} weeks  "
                     f"({state_df['ds'].min().date()} → {state_df['ds'].max().date()})")

    logger.info(f"Preprocessed {len(result)} states")
    return result


def get_train_val(df: pd.DataFrame, val_weeks: int = 8):
    """Strict time-ordered train / validation split.

    Args:
        df: State DataFrame with [ds, y].
        val_weeks: Number of most-recent weeks held out for validation.

    Returns:
        Tuple (train_df, val_df), no shuffling.
    """
    train = df.iloc[:-val_weeks].copy().reset_index(drop=True)
    val = df.iloc[-val_weeks:].copy().reset_index(drop=True)
    return train, val
