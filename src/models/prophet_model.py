"""
Facebook Prophet model with yearly and weekly seasonality.
Expects Prophet-convention [ds, y] DataFrames throughout.
"""

import logging
import warnings
from typing import List

import pandas as pd

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)


class ProphetModel:
    """Prophet wrapper for weekly beverage sales forecasting."""

    def __init__(self) -> None:
        self._model = None
        self.fitted: bool = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _fit(self, df: pd.DataFrame) -> None:
        """Fit Prophet on a [ds, y] DataFrame."""
        from prophet import Prophet  # lazy import so callers can catch ImportError

        self._model = Prophet(
            yearly_seasonality=True,
            weekly_seasonality=True,
            daily_seasonality=False,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self._model.fit(df[["ds", "y"]])

        self.fitted = True

    # ------------------------------------------------------------------
    # Public interface
    # ------------------------------------------------------------------

    def get_val_predictions(
        self, train_df: pd.DataFrame, val_df: pd.DataFrame
    ) -> List[float]:
        """Fit on *train_df* and predict the validation period.

        Prophet extends its internal future DataFrame by *n* periods, so
        the last len(val_df) rows of the forecast correspond to the
        validation window.

        Args:
            train_df: Training DataFrame with [ds, y].
            val_df:   Validation DataFrame with [ds, y] (not used for fitting).

        Returns:
            List of len(val_df) yhat values.
        """
        self._fit(train_df)
        future = self._model.make_future_dataframe(periods=len(val_df), freq="W")
        forecast = self._model.predict(future)
        return forecast["yhat"].tail(len(val_df)).tolist()

    def fit_and_forecast(
        self, full_df: pd.DataFrame, n_weeks: int = 8
    ) -> List[float]:
        """Fit on all available data and forecast *n_weeks* ahead.

        Args:
            full_df: Full state DataFrame with [ds, y].
            n_weeks: Number of future weekly periods to predict.

        Returns:
            List of n_weeks yhat values.
        """
        self._fit(full_df)
        future = self._model.make_future_dataframe(periods=n_weeks, freq="W")
        forecast = self._model.predict(future)
        return forecast["yhat"].tail(n_weeks).tolist()
